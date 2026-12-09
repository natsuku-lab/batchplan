//! Where batched work runs. A [`Device`] owns an immutable copy of the robot (uploaded once on
//! the GPU) and evaluates independent items in parallel. Worlds are uploaded once as [`Worlds`],
//! and items reference them by index.
//!
//! The CPU and GPU implementations sit behind a crate-private `Backend` trait and are kept
//! numerically interchangeable, so code written against a `Device` runs unchanged on either.
//! Every batch is checked here before it reaches either one, so malformed input is an `Err` on
//! both rather than a panic on one and a plausible wrong answer on the other.

use std::any::Any;
use std::fmt;
use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "plan")]
use std::time::Instant;

use rayon::ThreadPool;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[cfg(feature = "plan")]
use crate::constraint::Region;
use crate::cpu::{CpuBackend, CpuWorlds};
#[cfg(feature = "plan")]
use crate::edges::Search;
use crate::error::{Result, ensure_input, input};
#[cfg(feature = "gpu")]
use crate::gpu::GpuBackend;
use crate::held::{self, Fits, Held, Holders};
#[cfg(feature = "plan")]
use crate::ik::{IkBatch, IkOptions, IkProblem, IkSettings};
#[cfg(feature = "plan")]
use crate::meshes::Clearance;
use crate::robot::Robot;
use crate::sdf::{DepthImage, Layout, Occupancy, RobotMask, Weighing};
#[cfg(feature = "plan")]
use crate::trajopt::{self, PlanSettings};
use crate::types::{Hand, ObstacleId, WorldId};
#[cfg(feature = "plan")]
use crate::types::{JointPaths, Pose};
use crate::world::{self, World};

/// The collision cost IK and trajectory optimization lower: each clearance's shortfall below its
/// margin, weighted. The default, [`CollisionWeights::NONE`], weighs nothing.
#[derive(Clone, Copy, Debug)]
pub struct CollisionWeights {
    /// Weight of the world cost.
    pub world: f32,
    /// Weight of the self-collision cost.
    pub self_collision: f32,
    /// Obstacle clearance below which the world cost activates (meters).
    pub margin: f32,
    /// Self clearance below which the self-collision cost activates (meters).
    pub self_margin: f32,
}

impl CollisionWeights {
    /// Zero weights: evaluate clearances only.
    pub const NONE: Self = Self {
        world: 0.0,
        self_collision: 0.0,
        margin: 0.0,
        self_margin: 0.0,
    };

    /// An `Error::Input` for weights and margins that make a cost not a number: a weight that is
    /// not finite, a margin that is not a number, or an infinite margin with a weight on it. An
    /// infinite margin without one asks for exact clearances at any distance. `what` names the
    /// call or the options they are in.
    pub(crate) fn check(&self, what: &str) -> Result<()> {
        let costs = [
            (self.world, self.margin),
            (self.self_collision, self.self_margin),
        ];
        let usable = |&(weight, margin): &(f32, f32)| {
            weight.is_finite() && !margin.is_nan() && (weight == 0.0 || margin < f32::INFINITY)
        };
        ensure_input!(
            costs.iter().all(usable),
            "{what} needs finite collision weights, and margins that are numbers and finite \
             where they are weighted, got {self:?}"
        );
        Ok(())
    }
}

impl Default for CollisionWeights {
    fn default() -> Self {
        Self::NONE
    }
}

/// Per-configuration collision evaluation, indexed by item. Clearances are 1e30 when there is
/// nothing to check (an empty world, or no self-collision pairs).
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Evaluation {
    /// Signed distance from the robot spheres to the nearest obstacle (negative = penetrating).
    /// Exact up to the margin (or zero, if larger); above it, a lower bound that is still above
    /// it, because a link whose bounding sphere is that far from an obstacle is not checked
    /// sphere by sphere.
    pub world_clearance: Vec<f32>,
    /// Signed distance between the closest checked pair of robot spheres. Exact up to the self
    /// margin (or zero, if larger); above it, a lower bound that is still above it, as for
    /// `world_clearance` with pairs of links.
    pub self_clearance: Vec<f32>,
    /// The collision cost the weights define.
    pub cost: Vec<f32>,
    /// d(cost)/dq, `[items, dof]`.
    pub gradient: Vec<f32>,
}

impl Evaluation {
    /// Whether item `item` clears the world and itself.
    #[must_use]
    pub fn collision_free(&self, item: usize) -> bool {
        collision_free([self.world_clearance[item], self.self_clearance[item]])
    }
}

/// A part of the robot that a contact names, or that may touch something: one of its links, or
/// what a hand holds ([`Held`]), which the robot carries as a part of its own. A world saves a
/// link as its name and what a hand holds as `{"held": hand}`. What a hand holds is only ever
/// `Held`: a `Link` by the name the robot gives that part, wherever it is taken in (an upload's
/// touches, a hold's `touch_links`), is an input error.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(from = "SavedPart", into = "SavedPart")]
pub enum RobotPart {
    /// A link of the robot, by name.
    Link(String),
    /// What the hand holds.
    Held(Hand),
}

/// A [`RobotPart`] as a world saves it.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum SavedPart {
    Link(String),
    Held { held: usize },
}

impl From<SavedPart> for RobotPart {
    fn from(saved: SavedPart) -> Self {
        match saved {
            SavedPart::Link(name) => RobotPart::Link(name),
            SavedPart::Held { held } => RobotPart::Held(Hand(held)),
        }
    }
}

impl From<RobotPart> for SavedPart {
    fn from(part: RobotPart) -> Self {
        match part {
            RobotPart::Link(name) => SavedPart::Link(name),
            RobotPart::Held(hand) => SavedPart::Held { held: hand.0 },
        }
    }
}

impl From<&str> for RobotPart {
    fn from(link: &str) -> Self {
        RobotPart::Link(link.to_owned())
    }
}

impl From<String> for RobotPart {
    fn from(link: String) -> Self {
        RobotPart::Link(link)
    }
}

impl From<&String> for RobotPart {
    fn from(link: &String) -> Self {
        RobotPart::Link(link.clone())
    }
}

impl fmt::Display for RobotPart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RobotPart::Link(name) => write!(f, "{name}"),
            RobotPart::Held(hand) => write!(f, "what {hand} holds"),
        }
    }
}

/// What a part of the robot comes near in a contact's world.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorldPart {
    /// An obstacle of the world.
    Obstacle(ObstacleId),
    /// What a task sets down or hands over, where it is let go or changes hands: its
    /// [`Held::object`] (`part` none) or [`Held::parts`]`[part]`.
    Object {
        /// Which of its shapes: none for the object, else one of its parts.
        part: Option<usize>,
    },
    /// What rides on that object, set down or handed over with it: its [`Held::carries`]`[k]`.
    Rider(usize),
    /// What rides on the hold a place sets its object onto
    /// ([`Place::onto`](crate::Place::onto)): that hold's [`Held::carries`]`[k]`.
    OntoRider(usize),
}

impl fmt::Display for WorldPart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WorldPart::Obstacle(obstacle) => write!(f, "{obstacle}"),
            WorldPart::Object { part: None } => write!(f, "the object"),
            WorldPart::Object { part: Some(k) } => write!(f, "part {k} of the object"),
            WorldPart::Rider(k) => write!(f, "rider {k} of the object"),
            WorldPart::OntoRider(k) => write!(f, "rider {k} of what it is set on"),
        }
    }
}

/// A part of the robot near something of the world, or two of its parts near each other: one of
/// a configuration's [`Device::contacts`].
#[derive(Clone, Debug, PartialEq)]
pub enum Contact {
    /// A part of the robot and something of the world.
    World {
        /// The robot's part: a link, or what a hand holds.
        part: RobotPart,
        /// What it comes near: an obstacle of the world, or in a task's stop
        /// ([`CandidateStop`](crate::CandidateStop)), the object it sets down or hands over, or
        /// what rides on it or on what it is set on.
        against: WorldPart,
        /// Signed distance from the part's spheres to it (meters): negative where they overlap.
        distance: f32,
    },
    /// Two parts of the robot that are checked against each other.
    SelfCollision {
        /// The two parts.
        parts: [RobotPart; 2],
        /// Signed distance between their spheres (meters), self-collision buffers included.
        distance: f32,
    },
}

impl Contact {
    /// The signed distance between the two (meters): negative where they overlap.
    #[must_use]
    pub fn distance(&self) -> f32 {
        match *self {
            Contact::World { distance, .. } | Contact::SelfCollision { distance, .. } => distance,
        }
    }
}

impl fmt::Display for Contact {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (mm, overlap) = (self.distance().abs() * 1e3, self.distance() < 0.0);
        match self {
            Contact::World { part, against, .. } if overlap => {
                write!(f, "{part} is {mm:.1} mm into {against}")
            }
            Contact::World { part, against, .. } => {
                write!(f, "{part} is {mm:.1} mm from {against}")
            }
            Contact::SelfCollision { parts: [a, b], .. } if overlap => {
                write!(f, "{a} and {b} overlap by {mm:.1} mm")
            }
            Contact::SelfCollision { parts: [a, b], .. } => {
                write!(f, "{a} and {b} are {mm:.1} mm apart")
            }
        }
    }
}

/// Contacts in words after what they explain, a colon first: the nearest, and how many more.
/// Nothing where none are named.
#[cfg(feature = "plan")]
pub(crate) struct Nearest<'a>(pub(crate) &'a [Contact]);

#[cfg(feature = "plan")]
impl fmt::Display for Nearest<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            [] => Ok(()),
            [one] => write!(f, ": {one}"),
            [first, rest @ ..] => write!(f, ": {first}, and {} more", rest.len()),
        }
    }
}

/// Whether a `[world, self]` clearance from a backend's `clearance`, as [`Device::clearance`]
/// gives it and IK screens seeds by, is collision-free.
pub(crate) fn collision_free(c: [f32; 2]) -> bool {
    c[0] >= 0.0 && c[1] >= 0.0
}

/// Runs batched IK, planning, optimization and grid building on a GPU or on CPU threads: the
/// only way to run batched work. Each device owns its threads.
pub struct Device {
    /// The hardware it runs on, which the devices made from it share and its worlds name.
    id: u64,
    /// This device alone, among those that share its hardware.
    instance: u64,
    backend: Arc<dyn Backend>,
    /// Held objects' spheres, shared with the devices made from this one.
    fits: Arc<Fits>,
    /// Devices for its robots holding sets of objects, shared with the devices made from this one.
    holders: Arc<Holders>,
}

/// A device's own part, kept to make it again on its hardware ([`Device::again`]): its number and
/// its backend, which hold its robot and what the backend built for it, without the caches it
/// shares with the devices made from it, so a cache can keep it.
#[derive(Clone)]
pub(crate) struct Kept {
    instance: u64,
    backend: Arc<dyn Backend>,
}

/// Numbers the devices: the hardware each one starts, and every device.
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("name", &self.name())
            .finish_non_exhaustive()
    }
}

/// Worlds prepared for one [`Device`] by [`Device::upload`]. On a GPU their obstacles and distance
/// grids stay in device memory, so every call that takes them reuses one upload. They deref to the
/// worlds uploaded, as `&[World]`.
pub struct Worlds {
    device: u64,
    worlds: Vec<World>,
    prepared: Box<dyn Any + Send + Sync>,
    /// The uploading robot's links, by name, when a world lets some touch: the touch sets hold
    /// their indices. After them, what hands come to hold where a world names it
    /// (`Touch::held`), in hand order: the links a problem's `holding` adds.
    links: Vec<String>,
}

impl fmt::Debug for Worlds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Worlds")
            .field("worlds", &self.worlds.len())
            .finish_non_exhaustive()
    }
}

impl Worlds {
    #[cfg(feature = "plan")]
    pub(crate) fn check(&self, world: WorldId, what: impl fmt::Display) -> Result<&World> {
        self.get(world.0)
            .ok_or_else(|| input!("{what} references {world} of {}", self.len()))
    }

    /// The name link `link` had on the robot these worlds were uploaded for, where a world lets
    /// links touch obstacles and the robot had that link, or the worlds name it as what a hand
    /// comes to hold.
    pub(crate) fn link_name(&self, link: usize) -> Option<&str> {
        self.links.get(link).map(String::as_str)
    }
}

impl Deref for Worlds {
    type Target = [World];

    fn deref(&self) -> &[World] {
        &self.worlds
    }
}

impl Worlds {
    /// The backend's form of the worlds; `Device` checks they were prepared by that backend.
    pub(crate) fn prepared<T: 'static>(&self) -> &T {
        self.prepared
            .downcast_ref()
            .expect("Device checks that worlds were uploaded to it")
    }
}

impl Device {
    /// One thread per CPU core.
    pub fn cpu(robot: &Robot) -> Result<Self> {
        Self::cpu_threads(robot, 0)
    }

    /// `threads` worker threads (0: one per core), started now and owned by the device: batched
    /// work never runs on rayon's global pool or on threads the device did not start.
    pub fn cpu_threads(robot: &Robot, threads: usize) -> Result<Self> {
        Ok(Self::new(Box::new(CpuBackend::new(robot, threads)?)))
    }

    /// The fastest GPU wgpu finds, or an error when built without the default `gpu` feature:
    /// Vulkan on Linux and Windows, Metal on macOS, DX12 as fallback. Software renderers
    /// (llvmpipe, SwiftShader, WARP) only through [`Device::gpu_named`].
    pub fn gpu(robot: &Robot) -> Result<Self> {
        Self::gpu_adapter(robot, None)
    }

    /// The first adapter whose name contains `name` (case-insensitive), e.g. `"radv"` or
    /// `"llvmpipe"`.
    pub fn gpu_named(robot: &Robot, name: &str) -> Result<Self> {
        Self::gpu_adapter(robot, Some(name))
    }

    #[cfg(feature = "gpu")]
    fn gpu_adapter(robot: &Robot, name: Option<&str>) -> Result<Self> {
        Ok(Self::new(Box::new(GpuBackend::new(robot, name)?)))
    }

    #[cfg(not(feature = "gpu"))]
    fn gpu_adapter(_: &Robot, _: Option<&str>) -> Result<Self> {
        Err(crate::error::Error::Gpu(
            "batchplan was built without the `gpu` feature".into(),
        ))
    }

    pub(crate) fn new(backend: Box<dyn Backend>) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            id,
            instance: id,
            backend: backend.into(),
            fits: Arc::default(),
            holders: Arc::default(),
        }
    }

    /// A device for `robot` on the same hardware: it shares this device's GPU or threads, and
    /// worlds uploaded to either work on both, except that worlds with touches need the links
    /// both robots have to match by name ([`Device::upload`]). Use it when the robot changes, as
    /// when it picks up an object ([`Robot::attach`]) or a locked joint moves ([`Robot::relock`]),
    /// without starting a device or uploading worlds again. A GPU device builds kernels for a robot
    /// of a shape it has not seen; a relocked robot keeps its shape.
    pub fn with_robot(&self, robot: &Robot) -> Result<Self> {
        Ok(Self {
            id: self.id,
            instance: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            backend: self.backend.with_robot(robot)?.into(),
            fits: self.fits.clone(),
            holders: self.holders.clone(),
        })
    }

    /// This device's own part, to make it again ([`Device::again`]).
    pub(crate) fn kept(&self) -> Kept {
        Kept {
            instance: self.instance,
            backend: self.backend.clone(),
        }
    }

    /// The device `kept` was kept from, on this one's hardware, sharing its caches: the same
    /// instance and backend, so what it built for its robot is not built again.
    pub(crate) fn again(&self, kept: &Kept) -> Self {
        Self {
            id: self.id,
            instance: kept.instance,
            backend: kept.backend.clone(),
            fits: self.fits.clone(),
            holders: self.holders.clone(),
        }
    }

    /// Prepares `worlds` for this device: the [`Worlds`] every batched call takes, which deref to
    /// the worlds uploaded. Calls on other devices refuse the result. When a world
    /// lets links touch obstacles, so do devices made with [`Device::with_robot`] whose links
    /// differ by name from this one's where both have links: attaching an object, detaching the
    /// last one attached, or holding another of the same name keeps the worlds valid; an object of
    /// another name at the same link does not. Errors if an obstacle has non-finite or negative
    /// sizes or a rotation that is not a unit quaternion, or if a touch names a link the robot
    /// lacks. What hands come to hold ([`Touch::held`](crate::Touch::held)) are links the robot
    /// gains with them, numbered after its own in hand order: a problem holding one of those the
    /// worlds name holds those named before it too, and one holding an object they do not name
    /// holds every one they name.
    pub fn upload(&self, worlds: &[World]) -> Result<Worlds> {
        for (i, w) in worlds.iter().enumerate() {
            w.check().map_err(|e| input!("world {i}: {e}"))?;
        }
        let touching = worlds.iter().any(World::touches);
        // The hands whose held objects the worlds let touch something, where the robot holds none.
        let held = world::held_touches(worlds, self.robot());
        let own = self.robot().links.iter().map(|l| l.name.clone());
        Ok(Worlds {
            device: self.id,
            worlds: worlds.to_vec(),
            prepared: self.backend.upload(worlds)?,
            links: if touching {
                own.chain(held.into_iter().map(held::held_link)).collect()
            } else {
                vec![]
            },
        })
    }

    /// Pays now what the first calls would: builds the kernels a GPU builds when first needed (for
    /// constrained trajectory optimization, for distance grids and for IK's tool offsets), then
    /// runs one small call of each kind on the device's threads and GPU: a collision check, IK and
    /// a step of trajectory optimization. Call it once after making the device and before timing
    /// anything. A device made with [`Device::with_robot`] for a robot of the same shape (the same
    /// one, or one relocked) shares what it built; one for a robot of another shape, such as one
    /// holding an object, builds kernels of its own, so warm it up too. Buffers grow to the largest
    /// batch they have carried, so warm up with batches the size of those you time too.
    pub fn warmup(&self) -> Result<()> {
        self.backend.build_all()?;
        let robot = self.robot();
        let worlds = self.upload(&[World::default()])?;
        let q = robot.default_q();
        self.evaluate(&worlds, &[WorldId(0)], q, &CollisionWeights::NONE)?;
        #[cfg(feature = "plan")]
        {
            let n = robot.dof();
            let target = (0..robot.hands())
                .map(|h| Some(robot.ee_pose(q, Hand(h))))
                .collect();
            let problem = IkProblem {
                targets: target,
                ..IkProblem::new(Pose::IDENTITY)
            };
            let ik = IkOptions {
                seeds: 1,
                iterations: 1,
                ..IkOptions::default()
            };
            crate::solve_ik(self, &worlds, &[problem], &ik)?;
            let points = 7;
            let mut paths = JointPaths::zeros(1, points, n);
            for p in 0..points {
                paths.path_mut(0)[p * n..(p + 1) * n].copy_from_slice(q);
            }
            let o = PlanSettings {
                iterations: 1,
                control_points: points,
                ..PlanSettings::default()
            };
            self.trajopt(&worlds, &[WorldId(0)], &[None], &mut paths, &o, None)?;
        }
        Ok(())
    }

    /// What runs the batches: the GPU adapter and its API, or the CPU's thread count.
    #[must_use]
    pub fn name(&self) -> String {
        self.backend.name()
    }

    /// The robot it plans for.
    #[must_use]
    pub fn robot(&self) -> &Robot {
        self.backend.robot()
    }

    /// Collision cost, its gradient and clearances for each configuration in `q` (`[items, dof]`)
    /// against `worlds[item_world[item]]`. Errors if `q` does not hold `dof` finite values per
    /// item, an item names a world outside `worlds`, `worlds` were uploaded to another device, or
    /// the weights make the cost not a number (a weight not finite, a margin not a number, or an
    /// infinite margin with a weight on it).
    pub fn evaluate(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        q: &[f32],
        w: &CollisionWeights,
    ) -> Result<Evaluation> {
        self.check_batch(worlds, item_world, q.len(), self.robot().dof())?;
        finite(q, self.robot().dof())?;
        w.check("evaluate")?;
        self.backend.evaluate(worlds, item_world, q, w)
    }

    /// What each configuration in `q` (`[items, dof]`) comes within `within` meters of in
    /// `worlds[item_world[item]]`, nearest first: every link and obstacle, and every pair of links
    /// checked against each other, whose spheres come that close. `within` 0 lists what collides,
    /// to say why a start or a goal is in collision. The checks' rules hold: links touch what the
    /// world lets them, links no joint moves are not checked against the world, and pairs the
    /// collision model ignores are left out. Distances are exact to primitives and interpolated in
    /// distance grids, as the checks see them, computed on the device's CPU threads from the copy
    /// of the worlds searches check, so both devices list the same. `holding` is what each item
    /// holds ([`Held`]s, as a problem's `holding`; empty, none holds anything): what a held object
    /// comes near is listed as [`RobotPart::Held`], and what it may touch is the worlds'
    /// [`Touch::held`](crate::Touch::held). Items that hold alike are measured together,
    /// each lot on a device holding its objects, as [`crate::plan`] groups its problems; on a
    /// GPU, the first call that holds in a hand builds the kernels of the robot holding there, as
    /// any call holding there does, though contacts are measured on the CPU threads. Errors as
    /// [`Device::evaluate`] does, for a `within` or a configuration value that is not finite, and
    /// where `holding` is not empty or one per item, or holds what the robot cannot, naming its
    /// item.
    pub fn contacts(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        q: &[f32],
        within: f32,
        holding: &[&[Held]],
    ) -> Result<Vec<Vec<Contact>>> {
        ensure_input!(
            within.is_finite(),
            "contacts within a finite distance, got {within}"
        );
        if !holding.is_empty() {
            return self.each_holding(worlds, item_world, q, holding, |on, item_world, q| {
                on.contacts(worlds, item_world, q, within, &[])
            });
        }
        let robot = self.robot();
        self.check_batch(worlds, item_world, q.len(), robot.dof())?;
        finite(q, robot.dof())?;
        let checked = self.backend.checked(worlds);
        let contacts = |(q, world): (&[f32], &WorldId)| {
            crate::cpu::contacts(robot, &checked[world.0], &robot.fk(q), within)
        };
        let configurations = q.chunks(robot.dof()).zip(item_world);
        if item_world.len() <= 1 {
            return Ok(configurations.map(contacts).collect());
        }
        Ok(self.install(|| {
            q.par_chunks(robot.dof())
                .zip(item_world.par_iter())
                .map(contacts)
                .collect()
        }))
    }

    /// The spheres fitted to held objects on this device's hardware.
    pub(crate) fn fits(&self) -> &Fits {
        &self.fits
    }

    /// Whether world `world` of `worlds` has a touch that keeps a clearance
    /// ([`Touch::clearance`](crate::Touch::clearance)), as its upload prepared it.
    #[cfg(feature = "plan")]
    pub(crate) fn guarded(&self, worlds: &Worlds, world: WorldId) -> bool {
        self.backend.checked(worlds)[world.0].touch.has_guards()
    }

    /// The devices kept for its robots holding sets of objects.
    pub(crate) fn holders(&self) -> &Holders {
        &self.holders
    }

    /// `each` (a batch check of configurations: [`Device::contacts`], [`Device::clearance`]) for
    /// configurations that hold objects, `holding[item]` what item `item` holds: items that hold
    /// alike checked together, each lot on a device holding its objects, the answers in the items'
    /// order.
    fn each_holding<R: Clone + Send>(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        q: &[f32],
        holding: &[&[Held]],
        each: impl Fn(&Device, &[WorldId], &[f32]) -> Result<Vec<R>> + Sync,
    ) -> Result<Vec<R>> {
        let dof = self.robot().dof();
        self.check_batch(worlds, item_world, q.len(), dof)?;
        ensure_input!(
            holding.len() == item_world.len(),
            "{} items need a hold each, got {} holds",
            item_world.len(),
            holding.len()
        );
        finite(q, dof)?;
        for (item, held) in holding.iter().enumerate() {
            held::check_holding(self.robot(), worlds, held, || format!("item {item}"))?;
        }
        let parts = held::by_hold(self, worlds, holding, |on, items| {
            if items.len() == item_world.len() {
                return each(on, item_world, q);
            }
            let item_world: Vec<WorldId> = items.iter().map(|&i| item_world[i]).collect();
            let rows = items.iter().flat_map(|&i| &q[i * dof..(i + 1) * dof]);
            let q: Vec<f32> = rows.copied().collect();
            each(on, &item_world, &q)
        })?;
        let mut answers = vec![None; item_world.len()];
        for (items, part) in parts {
            for (item, found) in items.into_iter().zip(part) {
                answers[item] = Some(found);
            }
        }
        let answered = answers
            .into_iter()
            .map(|a| a.expect("`by_hold` gives every item a group"));
        Ok(answered.collect())
    }

    /// A number no other device has, those made from this one with [`Device::with_robot`]
    /// included: what is built for one device and its robot is kept by it.
    pub(crate) fn instance(&self) -> u64 {
        self.instance
    }

    /// Runs `op` on this device's threads, so that the parallel loops in it (rayon's) run there
    /// too and not on the global pool: how work done beside the device's own, as a crate built
    /// on this one does, keeps to the threads the device was given. The calling thread waits.
    pub fn install<R: Send>(&self, op: impl FnOnce() -> R + Send) -> R {
        self.backend.pool().install(op)
    }

    /// Runs `each` on every one of `items` (with its index) on this device's threads, no more
    /// at a time than it has threads, and gives what they return, in order; of several errors,
    /// the first item's. For items that each run calls of the device, as the candidates of each
    /// held object do: such a call waits for work it hands these threads, and a thread that
    /// waits takes up another item on top of its own, so all at once they stack its calls as
    /// deep as there are items, and a few hundred overflow its stack. More items than threads
    /// are taken one at a time by each thread as it finishes one (`par_bridge`).
    pub(crate) fn in_turns<T: Send, R: Send>(
        &self,
        items: &mut [T],
        each: impl Fn(usize, &mut T) -> Result<R> + Sync,
    ) -> Result<Vec<R>> {
        let threads = self.backend.pool().current_num_threads();
        let each = |(i, item)| (i, each(i, item));
        let mut done: Vec<(usize, Result<R>)> = self.install(|| match items.len() <= threads {
            true => items.par_iter_mut().enumerate().map(each).collect(),
            false => items
                .iter_mut()
                .enumerate()
                .par_bridge()
                .map(each)
                .collect(),
        });
        done.sort_by_key(|(i, _)| *i);
        done.into_iter().map(|(_, result)| result).collect()
    }

    /// Runs every search to its end, or to `deadline` (see `edges`).
    #[cfg(feature = "plan")]
    pub(crate) fn search(
        &self,
        worlds: &Worlds,
        searches: &mut [&mut dyn Search],
        deadline: Option<Instant>,
    ) -> Result<()> {
        self.check_worlds(worlds)?;
        self.backend.search(worlds, searches, deadline);
        Ok(())
    }

    /// The world and self clearance of each configuration in `q` (`[items, dof]`) against
    /// `worlds[item_world[item]]`, on the robot's spheres: what a check of which configurations are
    /// free needs, without the cost and gradient [`Device::evaluate`] computes, on each device's
    /// fastest way to it (the CPU's SIMD lanes, a GPU kernel that writes two values an item).
    /// Negative where spheres overlap; exact up to zero, and above it a lower bound that stays
    /// above it, as [`Evaluation`]'s are with no margin: a configuration is free where both are
    /// at least zero. `holding` is what each item holds, as for [`Device::contacts`] (empty, none
    /// holds anything). Errors as [`Device::evaluate`] does, and as [`Device::contacts`] does for
    /// `holding`.
    #[cfg(feature = "plan")]
    pub fn clearance(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        q: &[f32],
        holding: &[&[Held]],
    ) -> Result<Vec<Clearance>> {
        if !holding.is_empty() {
            return self.each_holding(worlds, item_world, q, holding, |on, item_world, q| {
                on.clearance(worlds, item_world, q, &[])
            });
        }
        self.check_batch(worlds, item_world, q.len(), self.robot().dof())?;
        finite(q, self.robot().dof())?;
        let clearances = self.backend.clearance(worlds, item_world, q)?;
        Ok(clearances
            .into_iter()
            .map(|[world, self_collision]| Clearance {
                world,
                self_collision,
            })
            .collect())
    }

    /// The stored values of the distance grid over `grid` whose occupancy is given, or seen in a
    /// checked depth image.
    pub(crate) fn grid_values(&self, grid: &Layout, occupancy: Occupancy) -> Result<Vec<u16>> {
        if let Occupancy::Given(occupied) = occupancy {
            ensure_input!(
                occupied.len() == grid.points(),
                "{} occupancies for {} points",
                occupied.len(),
                grid.points()
            );
        }
        self.backend.grid_values(grid, occupancy)
    }

    /// Fuses a checked `image` into a map's log-odds, one per point of `grid`, weighed as
    /// `weighing` says.
    pub(crate) fn integrate(
        &self,
        grid: &Layout,
        log_odds: &mut [i8],
        image: &DepthImage,
        robot: Option<&RobotMask>,
        weighing: Weighing,
    ) -> Result<()> {
        ensure_input!(
            log_odds.len() == grid.points(),
            "{} log-odds for {} points",
            log_odds.len(),
            grid.points()
        );
        self.backend
            .integrate(grid, log_odds, image, robot, weighing)
    }

    #[cfg(feature = "plan")]
    pub(crate) fn ik(
        &self,
        worlds: &Worlds,
        batch: IkBatch<'_>,
        q: &mut [f32],
        o: &IkSettings,
    ) -> Result<Vec<[f32; 4]>> {
        self.check_batch(worlds, batch.item_world, q.len(), self.robot().dof())?;
        let (items, hands) = (batch.item_world.len(), self.robot().hands());
        let problems = batch.targets.len() / hands;
        ensure_input!(
            batch.targets.len() == problems * hands
                && (items == 0) == (problems == 0)
                && items % problems.max(1) == 0,
            "{} IK targets for {items} items of {hands} hands",
            batch.targets.len()
        );
        ensure_input!(
            batch.held.is_empty() || batch.held.len() == q.len(),
            "{} held flags for {} joint values",
            batch.held.len(),
            q.len()
        );
        debug_assert!(
            batch.frozen.is_empty() || batch.frozen.len() == problems,
            "IK freezes a call's problems by a flag for each, or passes none"
        );
        self.backend.ik(worlds, batch, q, o)
    }

    /// Optimizes `paths` in place, each in its world, keeping its constraints (`Region::inset`) if
    /// it has any; stops early once `deadline` passes.
    #[cfg(feature = "plan")]
    pub(crate) fn trajopt(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        item_region: &[Option<Arc<Region>>],
        paths: &mut JointPaths,
        o: &PlanSettings,
        deadline: Option<Instant>,
    ) -> Result<()> {
        ensure_input!(
            paths.dof == self.robot().dof(),
            "paths have {} joints, the robot has {}",
            paths.dof,
            self.robot().dof()
        );
        ensure_input!(paths.points >= 7, "paths need at least 7 control points");
        ensure_input!(
            trajopt::path_state(paths.points, paths.dof, o).is_some(),
            "{} control points of {} samples per span and {} joints are more than a path's \
             optimization holds ({} values)",
            paths.points,
            o.samples_per_span,
            paths.dof,
            i32::MAX
        );
        self.check_batch(
            worlds,
            item_world,
            paths.positions.len(),
            paths.points * paths.dof,
        )?;
        debug_assert_eq!(
            item_region.len(),
            item_world.len(),
            "callers give each item a region"
        );
        self.backend
            .trajopt(worlds, item_world, item_region, paths, o, deadline)
    }

    #[cfg(feature = "plan")]
    pub(crate) fn contact_world<'a>(
        &self,
        worlds: &'a Worlds,
        world: WorldId,
    ) -> &'a crate::cpu::CpuWorld {
        &self.backend.checked(worlds)[world.0]
    }

    /// Whether `worlds` were uploaded to this device, for links named as this robot's: their
    /// touch sets hold link indices.
    pub(crate) fn check_worlds(&self, worlds: &Worlds) -> Result<()> {
        ensure_input!(
            worlds.device == self.id,
            "these worlds were uploaded to a different device"
        );
        let links = &self.robot().links;
        if let Some((i, (was, is))) = worlds
            .links
            .iter()
            .zip(links)
            .enumerate()
            .find(|(_, (was, is))| **was != is.name)
        {
            return Err(input!(
                "these worlds let links touch obstacles, and name link {i} '{was}', which is \
                 '{}' on this robot: upload them again for this robot",
                is.name
            ));
        }
        Ok(())
    }

    /// The device, shape and index invariants every batch must satisfy before it reaches a backend.
    fn check_batch(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        values: usize,
        per_item: usize,
    ) -> Result<()> {
        self.check_worlds(worlds)?;
        let items = item_world.len();
        ensure_input!(
            values == items * per_item,
            "{items} items need {} values ({per_item} each), got {values}",
            items * per_item
        );
        if let Some((item, &world)) = item_world
            .iter()
            .enumerate()
            .find(|&(_, w)| w.0 >= worlds.len())
        {
            return Err(input!(
                "item {item} references world {}, but only {} worlds were given",
                world.0,
                worlds.len()
            ));
        }
        Ok(())
    }
}

/// Whether a batch of `problems` with `each` seeds or paths apiece is no more items than the
/// kernels' 32-bit indices count.
#[cfg(feature = "plan")]
pub(crate) fn fits_batch(problems: usize, each: usize) -> bool {
    let items = problems.checked_mul(each);
    items.is_some_and(|items| u32::try_from(items).is_ok())
}

/// That every value of the configurations `q` (`[items, dof]`) is finite: a NaN compares as clear
/// of everything.
fn finite(q: &[f32], dof: usize) -> Result<()> {
    if let Some(i) = q.iter().position(|v| !v.is_finite()) {
        return Err(input!(
            "item {} has a configuration value that is not finite: {}",
            i / dof,
            q[i]
        ));
    }
    Ok(())
}

/// The parallel inner loops each device implements. Algorithm modules own seeding, validation
/// and selection so both implementations see identical inputs.
pub(crate) trait Backend: Send + Sync {
    fn name(&self) -> String;
    fn robot(&self) -> &Robot;
    /// The threads the backend's batched work runs on.
    fn pool(&self) -> &ThreadPool;
    /// The backend's own form of `worlds`, which [`Worlds::prepared`] hands back to it.
    fn upload(&self, worlds: &[World]) -> Result<Box<dyn Any + Send + Sync>>;
    /// The same backend for another robot, sharing the hardware and the form of worlds.
    fn with_robot(&self, robot: &Robot) -> Result<Box<dyn Backend>>;
    /// `worlds` as the CPU checks them: what searches run against on either backend.
    fn checked<'w>(&self, worlds: &'w Worlds) -> &'w CpuWorlds;
    /// Builds every kernel the backend would otherwise build the first time it is needed.
    fn build_all(&self) -> Result<()>;
    fn evaluate(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        q: &[f32],
        w: &CollisionWeights,
    ) -> Result<Evaluation>;
    /// `[world, self]` clearance per configuration, computed as `evaluate` does with zero weights
    /// and margins, without the gradient.
    #[cfg(feature = "plan")]
    fn clearance(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        q: &[f32],
    ) -> Result<Vec<[f32; 2]>>;
    /// Runs every search to its end, or to `deadline`, each on one CPU thread (see `edges`).
    #[cfg(feature = "plan")]
    fn search(&self, worlds: &Worlds, searches: &mut [&mut dyn Search], deadline: Option<Instant>);
    /// Runs IK in place on `q` (`[items, dof]`) toward `batch.targets` (`[problems, hands]`,
    /// `None` for a hand held still; each problem's consecutive items, as many to every problem,
    /// share its targets, each pairing the hand's IK-frame pose with the tool offset position at
    /// which position error is measured), the joints `batch.held` marks (`[items, dof]`, or empty
    /// for none) staying put; problems `batch.frozen` marks (`[problems]`, or empty for none) take
    /// no steps and are measured where they start, as with `iterations: 0`. Returns each item's
    /// largest position and rotation errors over its targeted hands, then the `[world, self]`
    /// clearance of its final configuration (as `clearance` gives it): `[position error, rotation
    /// error, world clearance, self clearance]`. Where the options screen (`IkSettings::screens`),
    /// items are `IkSettings::seeds` to a problem, and past the screening only `kept` of each
    /// stepping problem's take steps (`IkSettings::standing`), collisions counting in the choice
    /// where the steps push away from them (`IkSettings::pushes`).
    #[cfg(feature = "plan")]
    fn ik(
        &self,
        worlds: &Worlds,
        batch: IkBatch<'_>,
        q: &mut [f32],
        o: &IkSettings,
    ) -> Result<Vec<[f32; 4]>>;
    /// Optimizes each path's control points in place, holding the three at each end fixed, and
    /// stops between rounds once `deadline` passes.
    #[cfg(feature = "plan")]
    fn trajopt(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        item_region: &[Option<Arc<Region>>],
        paths: &mut JointPaths,
        o: &PlanSettings,
        deadline: Option<Instant>,
    ) -> Result<()>;
    /// The stored values of a distance grid over `grid` (`sdf::depth_occupancy` for images, then
    /// `sdf::squared_edt` and `sdf::finish`).
    fn grid_values(&self, grid: &Layout, occupancy: Occupancy) -> Result<Vec<u16>>;
    /// Fuses `image` into a map's log-odds, weighed as `weighing` says (`sdf::integrate`).
    fn integrate(
        &self,
        grid: &Layout,
        log_odds: &mut [i8],
        image: &DepthImage,
        robot: Option<&RobotMask>,
        weighing: Weighing,
    ) -> Result<()>;
}
