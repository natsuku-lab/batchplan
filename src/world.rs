//! Collision worlds: obstacles and their signed distance functions. Batched queries reference
//! worlds by index, so one call can cover thousands of different environments.

use std::ops::{Index, IndexMut};
use std::path::Path;
use std::sync::Arc;

use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::description::{self, Geometry};
use crate::device::RobotPart;
use crate::error::{Error, Result, input};
use crate::held;
use crate::rng::Rng;
use crate::robot::Robot;
use crate::sdf::{self, SdfGrid, SdfOptions};
use crate::types::{Hand, ObstacleId, Pose};

/// A solid's shape in its own frame (meters), centred on the frame's origin along its axes: what
/// an [`Obstacle`] places.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
#[expect(
    missing_docs,
    reason = "the enum's doc gives every field's units and frame"
)]
pub enum Shape {
    /// A box.
    Cuboid {
        /// Half the box's size along each of its axes.
        half_extents: Vec3,
    },
    /// A ball.
    Sphere { radius: f32 },
    /// Solid cylinder along its z axis.
    Cylinder {
        radius: f32,
        /// Half its length along its axis.
        half_height: f32,
    },
    /// Capsule around the z segment from `-half_length` to `half_length`.
    Capsule { radius: f32, half_length: f32 },
    /// A signed distance grid, its frame the shape's. Worlds can share a grid; a device uploads it
    /// once.
    Sdf { grid: Arc<SdfGrid> },
}

/// A solid a robot must not touch: a shape placed by a pose, what it is called and what may
/// touch it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Obstacle {
    /// Its shape, in its own frame.
    #[serde(flatten)]
    pub shape: Shape,
    /// Its frame (centre and rotation) in the frame it is given in: the world's for an obstacle of
    /// a world, a held object's or a body's for their shapes. A sphere has no axes to turn:
    /// [`Obstacle::new`], [`Obstacle::placed`], [`Obstacle::transformed`] and the loaders give it
    /// no rotation.
    pub pose: Pose,
    /// What it is called, as a scene's named objects are: several may share a name, as the parts
    /// of one body do. [`World::named`] finds them; [`World::load`] names each by the file's body
    /// (or the geom or prim of the world's own), and [`World::bodies`] each body's by the body.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// What may touch it, in a world, as fingers touch what they grasp: contact between them is
    /// not a collision, anywhere batchplan checks one. It means nothing for a held object's,
    /// an attached object's or a body's shapes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub touch: Vec<Touch>,
}

/// One scene to plan in. Problems name their world by its index in the batch uploaded with
/// [`Device::upload`](crate::Device::upload); obstacles are named by the [`ObstacleId`]
/// [`World::add`] gives them, which no other obstacle's removal changes: `world[id]`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct World {
    /// Each obstacle at its id: `None` where one was removed. Uploading checks each is well
    /// formed.
    obstacles: Vec<Option<Obstacle>>,
}

/// Parts of the robot that may touch an obstacle ([`Obstacle::touch`]), or keep a per-pair
/// clearance bound against it. Their links are resolved when the world is uploaded, against the
/// robot of the device it is uploaded to; devices made from that one with
/// [`Device::with_robot`](crate::Device::with_robot) for an attached object keep them. What a
/// problem's held object may touch is named with [`Touch::held`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Touch {
    /// Parts of the robot: its links, such as a hand's
    /// ([`Robot::hand_links`](crate::Robot::hand_links)), or what a hand holds.
    pub links: Vec<RobotPart>,
    /// Minimum allowed signed distance (meters) between `links` and the obstacle, or `None` to
    /// ignore contact between them altogether (binary allowed contact, as [`Touch::new`]
    /// creates).
    ///
    /// With `Some(clearance)`:
    /// - `clearance <= 0.0` (e.g. `0.0` or `-0.004` for guarded surface sliding, letting spheres
    ///   graze 4 mm into a tabletop or rack divider without plunging through it): the pair
    ///   bypasses the planner's global standoff clearance and soft margin so the link can slide
    ///   along the surface without repulsion, while still colliding and repelling if spheres go
    ///   deeper than `clearance`.
    /// - `clearance > 0.0` (e.g. `0.02`): requires at least `clearance` meters of separation
    ///   everywhere (IK, planning, `follow`, `evaluate`, `contacts`).
    ///
    /// `Touch { clearance: Some(-0.004), ..Touch::new(fingers) }` guards a link set, and
    /// `..Touch::held(hand)` what a hand holds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clearance: Option<f32>,
}

impl Touch {
    /// Lets `links` touch the obstacle freely:
    /// `world[table].touch.push(Touch::new(robot.hand_links(Hand(0))))`.
    #[must_use]
    pub fn new<S: Into<RobotPart>>(links: impl IntoIterator<Item = S>) -> Touch {
        Touch {
            links: links.into_iter().map(Into::into).collect(),
            clearance: None,
        }
    }

    /// Lets what hand `hand` holds touch the obstacle freely, as an object rests on what it is
    /// set down on: the object of a problem's `holding` ([`Held`](crate::Held)). The same touch as
    /// `Touch::new([RobotPart::Held(hand)])`.
    #[must_use]
    pub fn held(hand: Hand) -> Touch {
        Touch {
            links: vec![RobotPart::Held(hand)],
            clearance: None,
        }
    }
}

/// A signed distance to a surface, and its gradient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Distance {
    /// Meters: negative inside.
    pub value: f32,
    /// How the distance grows with the point: the unit outward direction, except inside
    /// distance grids, where it is the interpolation's gradient.
    pub gradient: Vec3,
}

/// Random configurations [`World::add_always_touching`] tests besides the default one, and their
/// seed.
const ALWAYS_SAMPLES: usize = 1000;
const ALWAYS_SEED: u64 = 11;

/// Value returned for clearances when there is nothing to collide with.
pub(crate) const FAR: f32 = 1e30;

/// Half thickness of the slab a plane becomes, and its half extent when the file gives none.
const PLANE_SLAB: f32 = 0.05;
const PLANE_EXTENT: f32 = 50.0;

impl World {
    /// A world of `obstacles`, their ids `0..` in order.
    #[must_use]
    pub fn new(obstacles: Vec<Obstacle>) -> World {
        World {
            obstacles: obstacles.into_iter().map(Some).collect(),
        }
    }

    /// Adds `obstacle` and gives its id: one no obstacle of this world had.
    pub fn add(&mut self, obstacle: Obstacle) -> ObstacleId {
        self.obstacles.push(Some(obstacle));
        ObstacleId(self.obstacles.len() - 1)
    }

    /// Takes obstacle `id` out of the world, as a hand picking it up does, and returns it, with
    /// its name and touches. Every other obstacle keeps its id. An `Error::Input` for an id the
    /// world does not have. Ids are never reused, and each removed one stays an empty place that
    /// iterating, uploading and exporting the world still walk: a world changed over many ticks is
    /// built again ([`World::new`], or Python's `World.sync_from_mujoco`), not kept.
    pub fn remove(&mut self, id: ObstacleId) -> Result<Obstacle> {
        let slot = self.obstacles.get_mut(id.0).and_then(Option::take);
        slot.ok_or_else(|| input!("obstacle {} is not in the world", id.0))
    }

    /// Obstacle `id`, where the world has it.
    #[must_use]
    pub fn get(&self, id: ObstacleId) -> Option<&Obstacle> {
        self.obstacles.get(id.0)?.as_ref()
    }

    /// Obstacle `id`, to change, where the world has it.
    pub fn get_mut(&mut self, id: ObstacleId) -> Option<&mut Obstacle> {
        self.obstacles.get_mut(id.0)?.as_mut()
    }

    /// Every obstacle with its id, in the order of their ids.
    pub fn iter(&self) -> impl Iterator<Item = (ObstacleId, &Obstacle)> {
        let slots = self.obstacles.iter().enumerate();
        slots.filter_map(|(k, o)| Some((ObstacleId(k), o.as_ref()?)))
    }

    /// The obstacles named `name`, in order: empty where none is.
    #[must_use]
    pub fn named(&self, name: &str) -> Vec<ObstacleId> {
        let named = self.iter().filter(|(_, o)| o.name.as_deref() == Some(name));
        named.map(|(id, _)| id).collect()
    }

    /// Adds `body`'s shapes with its frame at `pose` ([`Body::at`]), named for the body, as a
    /// simulator's body where it is now, and gives their ids.
    pub fn add_body(&mut self, body: &Body, pose: Pose) -> Vec<ObstacleId> {
        let shapes = body.at(pose).into_iter();
        shapes.map(|shape| self.add(shape)).collect()
    }

    /// Lets the links of `robot` that touch an obstacle in every configuration touch it, as the
    /// links just above a robot's base rest on the table it stands on: from rest there, every
    /// plan's start would collide. MoveIt's setup assistant finds link pairs that always collide
    /// the same way, by sampling: a link counts where its spheres overlap the obstacle at the
    /// default configuration and at each of 1,000 random ones within the joint limits. Links no
    /// joint moves are never checked against the world, so they are left out; so are links the
    /// obstacle already lets touch it. One [`Touch::new`] added to each obstacle that has any.
    pub fn add_always_touching(&mut self, robot: &Robot) {
        let mut rng = Rng::new(ALWAYS_SEED);
        // Within `lower` and `upper`: a continuous joint's are the turn it samples from.
        let samples =
            std::iter::once(robot.default_q.clone()).chain((0..ALWAYS_SAMPLES).map(|_| {
                (0..robot.dof())
                    .map(|j| rng.range(robot.lower[j], robot.upper[j]))
                    .collect::<Vec<f32>>()
            }));
        let allowed = |obstacle: &Obstacle, link: &str| {
            let free = obstacle.touch.iter().filter(|t| t.clearance.is_none());
            free.flat_map(|t| &t.links)
                .any(|l| held::link_of(l) == link)
        };
        // Per obstacle, the moving links with spheres that touch it in every sample so far.
        let mut touching: Vec<(ObstacleId, Vec<usize>)> = self
            .iter()
            .map(|(id, o)| {
                let links = (0..robot.links.len())
                    .filter(|&l| robot.sphere_ranges[l][1] > 0 && !robot.links[l].chain.is_empty())
                    .filter(|&l| !allowed(o, &robot.links[l].name));
                (id, links.collect())
            })
            .collect();
        for q in samples {
            if touching.iter().all(|(_, links)| links.is_empty()) {
                break;
            }
            let fk = robot.fk(&q);
            for (id, links) in &mut touching {
                let obstacle = &self[*id];
                links.retain(|&link| {
                    let [first, count] = robot.sphere_ranges[link];
                    robot.spheres[first as usize..(first + count) as usize]
                        .iter()
                        .any(|s| {
                            let center = fk.rot[link] * s.center + fk.pos[link];
                            obstacle.distance(center).value < s.radius
                        })
                });
            }
        }
        for (id, links) in touching {
            if !links.is_empty() {
                let names = links.into_iter().map(|l| robot.links[l].name.clone());
                self[id].touch.push(Touch::new(names));
            }
        }
    }

    /// The static collision geometry of a scene file: what the file fixes in place. MJCF (`.xml`,
    /// `.mjcf`) geoms in the world body and in bodies without joints, but for named mocap bodies,
    /// which move ([`World::bodies`] reads them), or OpenUSD (`.usd*`, feature `usd`) colliders
    /// outside rigid bodies. Planes become slabs below their surface; ellipsoids become their
    /// bounding boxes; meshes become distance grids laid out by `grids`, as convex hulls where the
    /// format collides them that way (MJCF always, USD with `physics:approximation =
    /// "convexHull"`). Robots in the same file are left out. With [`World::bodies`], every
    /// colliding shape of the file but the robot's, each once. Each is named
    /// ([`Obstacle::name`]) for the body it belongs to, or a geom or prim of the world's own by
    /// its own name, so a table is `world.named("table")`.
    pub fn load(path: impl AsRef<Path>, grids: &SdfOptions) -> Result<World> {
        let path = path.as_ref();
        Self::read(path, grids).map_err(|e| Error::Load {
            path: path.to_path_buf(),
            message: format!("{e:#}"),
        })
    }

    fn read(path: &Path, grids: &SdfOptions) -> anyhow::Result<World> {
        let scene = description::load_scene(path)?;
        let obstacles = scene
            .iter()
            .map(|(name, s)| Ok(named(obstacle(s, grids)?, name)))
            .collect::<anyhow::Result<_>>()?;
        Ok(World::new(obstacles))
    }
}

/// `obstacle` called `name`, but for `""`, which names nothing.
fn named(obstacle: Obstacle, name: &str) -> Obstacle {
    match name.is_empty() {
        true => obstacle,
        false => obstacle.named(name),
    }
}

impl Index<ObstacleId> for World {
    type Output = Obstacle;

    /// Obstacle `id`. Panics where the world does not have it ([`World::get`] does not).
    fn index(&self, id: ObstacleId) -> &Obstacle {
        self.get(id)
            .unwrap_or_else(|| panic!("obstacle {} is not in the world", id.0))
    }
}

impl IndexMut<ObstacleId> for World {
    /// Obstacle `id`, to change. Panics where the world does not have it.
    fn index_mut(&mut self, id: ObstacleId) -> &mut Obstacle {
        self.get_mut(id)
            .unwrap_or_else(|| panic!("obstacle {} is not in the world", id.0))
    }
}

impl World {
    /// The id its next [`World::add`] gives: one past the last it has given, removed or not.
    /// What a task sets in its world in its own right is numbered from it: the object a place
    /// sets down, the object a handover changes hands over, and what rides on each.
    pub(crate) fn next_id(&self) -> ObstacleId {
        ObstacleId(self.obstacles.len())
    }

    /// Why these obstacles cannot be collision-checked, if they cannot.
    pub(crate) fn check(&self) -> Result<()> {
        for (id, o) in self.iter() {
            o.check()
                .map_err(|e| Error::Input(format!("obstacle {}: {e}", id.0)))?;
            for (k, t) in o.touch.iter().enumerate() {
                if let Some(c) = t.clearance
                    && (!c.is_finite() || c.abs() >= 1e10)
                {
                    return Err(Error::Input(format!(
                        "obstacle {}, touch {k}: clearance must be finite, got {c}",
                        id.0
                    )));
                }
            }
        }
        Ok(())
    }

    /// Whether any obstacle lets a link touch it.
    pub(crate) fn touches(&self) -> bool {
        self.iter().any(|(_, o)| !o.touch.is_empty())
    }

    /// The links allowed to touch each obstacle, by index in `robot`'s links and then, past them,
    /// what each hand of `held` comes to hold, in that order: `words` 64-bit words per obstacle
    /// slot for binary touches, plus `guards` (`links` floats per slot, `FAR` where unguarded)
    /// when any touch sets a per-pair `clearance`. Empty when no link may touch anything.
    pub(crate) fn touch_sets(&self, robot: &Robot, held: &[Hand]) -> Result<LinkSets> {
        let touches = || {
            let each = self
                .iter()
                .map(|(id, o)| o.touch.iter().map(move |t| (id, t)));
            each.flatten()
        };
        if touches().next().is_none() {
            return Ok(LinkSets::default());
        }
        let n_links = robot.links.len() + held.len();
        let has_binary = touches().any(|(_, t)| t.clearance.is_none());
        let has_guards = touches().any(|(_, t)| t.clearance.is_some());
        let words = if has_binary { n_links.div_ceil(64) } else { 0 };
        let slots = self.next_id().0;
        let mut bits = vec![0u64; slots * words];
        let links = if has_guards { n_links } else { 0 };
        let mut guards = vec![FAR; slots * links];
        for (id, t) in touches() {
            for part in &t.links {
                held::spelled(part, &format!("{id}'s touch"))?;
                let name = held::link_of(part);
                let own = robot.links.iter().position(|l| l.name == name);
                let holds = || held.iter().position(|&hand| *part == RobotPart::Held(hand));
                let link = own
                    .or_else(|| Some(robot.links.len() + holds()?))
                    .ok_or_else(|| {
                        Error::Input(format!(
                            "obstacle {}: robot '{}' has no link '{name}'",
                            id.0,
                            robot.name()
                        ))
                    })?;
                match t.clearance {
                    None => bits[id.0 * words + link / 64] |= 1 << (link % 64),
                    Some(c) => {
                        let slot = &mut guards[id.0 * links + link];
                        *slot = slot.min(c);
                    }
                }
            }
        }
        Ok(LinkSets {
            bits,
            words,
            guards,
            links,
        })
    }
}

/// The hands whose held objects the touches of `worlds` name ([`Touch::held`]) though `robot`
/// holds nothing in them, in hand order: the links after the robot's own that uploading them for
/// it numbers, in every world alike.
pub(crate) fn held_touches(worlds: &[World], robot: &Robot) -> Vec<Hand> {
    let named = |hand: Hand| {
        let touches = worlds
            .iter()
            .flat_map(|w| w.iter())
            .flat_map(|(_, o)| &o.touch);
        touches
            .flat_map(|t| &t.links)
            .any(|l| *l == RobotPart::Held(hand))
    };
    let hands = (0..robot.hands()).map(Hand);
    let held = hands.filter(|&hand| named(hand) && !held::holds(robot, hand));
    held.collect()
}

/// The links allowed to touch each obstacle of a world ([`World::touch_sets`]), and any per-pair
/// guarded clearance bounds (`guards`, `FAR` where unguarded).
#[derive(Clone, Debug, Default)]
pub(crate) struct LinkSets {
    bits: Vec<u64>,
    words: usize,
    guards: Vec<f32>,
    links: usize,
}

impl LinkSets {
    /// Obstacle `obstacle`'s binary touch set: link `l` is bit `l % 64` of word `l / 64`. Empty
    /// when no link may touch anything.
    #[cfg(feature = "gpu")]
    pub(crate) fn row(&self, obstacle: usize) -> &[u64] {
        &self.bits[obstacle * self.words..(obstacle + 1) * self.words]
    }

    /// Obstacle `obstacle`'s per-link guarded clearance row (`FAR` where unguarded). Empty when
    /// no obstacle in the world has guarded clearances.
    #[cfg(feature = "gpu")]
    pub(crate) fn guard_row(&self, obstacle: usize) -> &[f32] {
        &self.guards[obstacle * self.links..(obstacle + 1) * self.links]
    }

    /// Whether any obstacle in this set has a guarded clearance bound.
    #[inline]
    pub(crate) fn has_guards(&self) -> bool {
        !self.guards.is_empty()
    }

    /// Whether `link` may touch obstacle `obstacle` freely (binary touch). Links beyond those the
    /// sets were built for, such as an object attached since, touch nothing. In line, as
    /// [`sphere_distance`] says.
    #[inline(always)]
    pub(crate) fn contains(&self, obstacle: usize, link: usize) -> bool {
        let word = link / 64;
        word < self.words && self.bits[obstacle * self.words + word] >> (link % 64) & 1 == 1
    }

    /// The per-pair minimum allowed signed distance between `link` and `obstacle`, if guarded.
    #[inline]
    pub(crate) fn guard(&self, obstacle: usize, link: usize) -> Option<f32> {
        if link >= self.links {
            return None;
        }
        let v = self.guards[obstacle * self.links + link];
        (v < 1e20).then_some(v)
    }

    /// The sets of `obstacles`, in that order: obstacle `obstacles[j]`'s is set `j`.
    pub(crate) fn of(&self, obstacles: &[usize]) -> Self {
        let words = self.words;
        let rows = obstacles
            .iter()
            .flat_map(|&k| &self.bits[k * words..(k + 1) * words]);
        let links = self.links;
        let guard_rows = obstacles
            .iter()
            .flat_map(|&k| &self.guards[k * links..(k + 1) * links]);
        Self {
            bits: rows.copied().collect(),
            words,
            guards: guard_rows.copied().collect(),
            links,
        }
    }
}

impl From<SdfGrid> for Obstacle {
    /// The grid in world coordinates (its frame the world's), where grids built from points and
    /// depth images belong.
    fn from(grid: SdfGrid) -> Self {
        Obstacle::new(
            Shape::Sdf {
                grid: Arc::new(grid),
            },
            Pose::IDENTITY,
        )
    }
}

impl Obstacle {
    /// `shape` with its frame at `pose`, unnamed, touched by nothing; a sphere's keeps no
    /// rotation.
    #[must_use]
    pub fn new(shape: Shape, pose: Pose) -> Obstacle {
        Obstacle {
            pose: frame_of(&shape, pose),
            shape,
            name: None,
            touch: vec![],
        }
    }

    /// The grid in world coordinates, as `Obstacle::from` makes it.
    #[must_use]
    pub fn from_grid(grid: SdfGrid) -> Obstacle {
        Obstacle::from(grid)
    }

    /// An axis-aligned box; [`Obstacle::placed`] moves and turns it.
    #[must_use]
    pub fn cuboid(center: Vec3, half_extents: Vec3) -> Obstacle {
        Obstacle::new(
            Shape::Cuboid { half_extents },
            Pose::new(center, Quat::IDENTITY),
        )
    }

    /// A ball.
    #[must_use]
    pub fn sphere(center: Vec3, radius: f32) -> Obstacle {
        Obstacle::new(Shape::Sphere { radius }, Pose::new(center, Quat::IDENTITY))
    }

    /// A cylinder along the z axis; [`Obstacle::placed`] moves and turns it.
    #[must_use]
    pub fn cylinder(center: Vec3, radius: f32, half_height: f32) -> Obstacle {
        let shape = Shape::Cylinder {
            radius,
            half_height,
        };
        Obstacle::new(shape, Pose::new(center, Quat::IDENTITY))
    }

    /// A capsule along the z axis; [`Obstacle::placed`] moves and turns it.
    #[must_use]
    pub fn capsule(center: Vec3, radius: f32, half_length: f32) -> Obstacle {
        let shape = Shape::Capsule {
            radius,
            half_length,
        };
        Obstacle::new(shape, Pose::new(center, Quat::IDENTITY))
    }

    /// The obstacle called `name` ([`Obstacle::name`]):
    /// `Obstacle::cuboid(center, half_extents).named("table")`.
    #[must_use]
    pub fn named(self, name: impl Into<String>) -> Obstacle {
        Obstacle {
            name: Some(name.into()),
            ..self
        }
    }

    /// The obstacle's shape and pose alone, unnamed and touched by nothing: a held object's,
    /// which has no touches where it stands in a world but those the call that sets it there gives
    /// it, and whose holds are alike whatever the obstacle it was is called.
    pub(crate) fn bare(self) -> Obstacle {
        Obstacle::new(self.shape, self.pose)
    }

    /// The rotation that turns its shape: its pose's, but for a sphere, which nothing turns.
    pub(crate) fn shape_rotation(&self) -> Quat {
        match self.shape {
            Shape::Sphere { .. } => Quat::IDENTITY,
            Shape::Cuboid { .. }
            | Shape::Cylinder { .. }
            | Shape::Capsule { .. }
            | Shape::Sdf { .. } => self.pose.rotation,
        }
    }

    /// Why this obstacle cannot be collision-checked, if it cannot.
    pub(crate) fn check(&self) -> Result<()> {
        let size = |v: f32| v.is_finite() && v >= 0.0;
        let Pose { position, rotation } = self.pose;
        let posed =
            position.is_finite() && rotation.is_finite() && (rotation.length() - 1.0).abs() < 1e-3;
        let sized = match self.shape {
            Shape::Cuboid { half_extents } => half_extents.to_array().into_iter().all(size),
            Shape::Sphere { radius } => size(radius),
            Shape::Cylinder {
                radius,
                half_height: half,
            }
            | Shape::Capsule {
                radius,
                half_length: half,
            } => size(radius) && size(half),
            // A grid is checked when it is made (`SdfGrid::checked`), and nothing changes one
            // after.
            Shape::Sdf { .. } => true,
        };
        if posed && sized {
            Ok(())
        } else {
            Err(Error::Input(
                "needs finite, non-negative sizes and a unit-quaternion rotation".into(),
            ))
        }
    }

    /// The obstacle moved so that its frame (centre and rotation) is `pose`, replacing the frame it
    /// has; a sphere's keeps no rotation. To compose `pose` on top of the obstacle's current frame
    /// (such as placing a local geom by its body's pose), use [`Obstacle::transformed`].
    #[must_use]
    pub fn placed(&self, pose: Pose) -> Obstacle {
        Obstacle {
            pose: frame_of(&self.shape, pose),
            ..self.clone()
        }
    }

    /// The obstacle moved by `pose`, composing on top of its current frame
    /// (`self.placed(pose.mul_pose(self.pose))`): for a shape given in a body's frame,
    /// `shape.transformed(body_pose)` places it in the world while keeping its local offset and
    /// rotation. Unlike [`Obstacle::placed`], which replaces the frame. A sphere keeps no rotation.
    #[must_use]
    pub fn transformed(&self, pose: Pose) -> Obstacle {
        self.placed(pose.mul_pose(self.pose))
    }

    /// A single collision obstacle enclosing every position on a vertical fall at fixed attitude.
    #[cfg(feature = "plan")]
    pub(crate) fn falling(self, distance: f32) -> Self {
        if distance == 0.0 {
            return self;
        }
        let half = distance * 0.5;
        let pose = self.pose.rigid();
        let middle = Pose::new(pose.position - Vec3::Z * half, pose.rotation);
        let delta = (pose.rotation.conjugate() * Vec3::Z).abs() * half;
        let swept = match self.shape {
            Shape::Sphere { radius } => Self::capsule(middle.position, radius, half),
            Shape::Cuboid { half_extents } => {
                Self::cuboid(Vec3::ZERO, half_extents + delta).placed(middle)
            }
            Shape::Cylinder {
                radius,
                half_height,
            } => Self::cylinder(
                Vec3::ZERO,
                radius + delta.truncate().length(),
                half_height + delta.z,
            )
            .placed(middle),
            Shape::Capsule {
                radius,
                half_length,
            } => Self::capsule(
                Vec3::ZERO,
                radius + delta.truncate().length(),
                half_length + delta.z,
            )
            .placed(middle),
            Shape::Sdf { .. } => {
                // The local grid bounds include the part of its field that extends past its faces.
                let (lo, hi) = self.placed(Pose::IDENTITY).corners();
                let center = middle.position + middle.rotation * ((hi + lo) * 0.5);
                Self::cuboid(Vec3::ZERO, (hi - lo) * 0.5 + delta)
                    .placed(Pose::new(center, middle.rotation))
            }
        };
        Obstacle {
            name: self.name,
            touch: self.touch,
            ..swept
        }
    }

    /// The smallest box that holds the obstacle along the axes of the frame its pose is in, not
    /// its own: for an obstacle of a world, a box along the world's axes. Every point the
    /// obstacle holds lies within it. A distance grid's is that of its points'
    /// box, grown by how far the grid reads solid past it.
    #[must_use]
    pub fn bounds(&self) -> Bounds {
        let Pose {
            position: center,
            rotation,
        } = self.pose;
        let (lower_corner, upper_corner) = match self.shape {
            // A cylinder reaches across its axis by its radius times what the frame's other two
            // axes give: one less the axis's own square loses its digits where the cylinder
            // stands almost along a frame axis, and a rim would stick out of the box.
            Shape::Cylinder {
                radius,
                half_height,
            } => {
                let r = frame(rotation);
                let across = (r.x_axis * r.x_axis + r.y_axis * r.y_axis).map(f32::sqrt);
                let half = r.z_axis.abs() * half_height + across * radius;
                (center - half, center + half)
            }
            Shape::Cuboid { .. }
            | Shape::Sphere { .. }
            | Shape::Capsule { .. }
            | Shape::Sdf { .. } => self.corners(),
        };
        Bounds {
            lower_corner,
            upper_corner,
        }
    }

    /// [`Obstacle::bounds`]'s corners.
    pub(crate) fn corners(&self) -> (Vec3, Vec3) {
        let turned = |rotation: Quat, half: Vec3| {
            let r = frame(rotation);
            Mat3::from_cols(r.x_axis.abs(), r.y_axis.abs(), r.z_axis.abs()) * half
        };
        let Pose {
            position: center,
            rotation,
        } = self.pose;
        let (center, half) = match self.shape {
            Shape::Cuboid { half_extents } => (center, turned(rotation, half_extents)),
            Shape::Sphere { radius } => (center, Vec3::splat(radius)),
            Shape::Cylinder {
                radius,
                half_height,
            } => {
                // Along each axis, its caps reach their radius times the sine of the angle
                // between that axis and the cylinder's.
                let axis = frame(rotation).z_axis;
                let across = (Vec3::ONE - axis * axis).max(Vec3::ZERO).map(f32::sqrt);
                (center, axis.abs() * half_height + across * radius)
            }
            Shape::Capsule {
                radius,
                half_length,
            } => (center, frame(rotation).z_axis.abs() * half_length + radius),
            Shape::Sdf { ref grid } => {
                // Past its box a grid reads the value on its nearest face and the distance to
                // it, so one solid on a face stays solid that far out.
                let half = grid.half_extent();
                let middle = center + frame(rotation) * (grid.lower_corner() + half);
                (middle, turned(rotation, half) - grid.sunk())
            }
        };
        (center - half, center + half)
    }

    /// Signed distance from `p` to the obstacle surface, and its gradient.
    #[must_use]
    pub fn distance(&self, p: Vec3) -> Distance {
        let Pose {
            position: center,
            rotation,
        } = self.pose;
        let (value, gradient) = match self.shape {
            Shape::Cuboid { half_extents } => {
                box_distance(frame(rotation), center, half_extents, p)
            }
            Shape::Sphere { radius } => sphere_distance(center, radius, p),
            Shape::Cylinder {
                radius,
                half_height,
            } => cylinder_distance(frame(rotation), center, radius, half_height, p),
            Shape::Capsule {
                radius,
                half_length,
            } => capsule_distance(frame(rotation), center, radius, half_length, p),
            Shape::Sdf { ref grid } => sdf_distance(frame(rotation), center, grid, p),
        };
        Distance { value, gradient }
    }
}

// In line, as the checks' other lookups are (the distances below, `contains` here and
// `sdf::grid_value`), measured together. With all of them left to the compiler, one thread's
// `Device::clearance` among tabletops and a distance grid, which reaches `contains` and
// `grid_value`, took 0.5% to 1.9% longer on a Ryzen AI Max+ 395 at one codegen unit and at
// sixteen, and up to 4% on an M3 Max, its builds unrecorded; `Device::contacts` there, which
// reaches the distances below but `sdf_distance` too, took 1.8 times as long on the Ryzen and 1.3
// times on the M3 Max at sixteen units, and on the Ryzen 5% less at one. `sdf::grid_distance`,
// which IK and `evaluate` reach through `sdf_distance`, and `cpu::rot_log` carry their own.
#[inline(always)]
pub(crate) fn sphere_distance(center: Vec3, radius: f32, p: Vec3) -> (f32, Vec3) {
    let v = p - center;
    let len = v.length();
    (len - radius, if len > 1e-9 { v / len } else { Vec3::Z })
}

/// Must stay in sync with `obstacle_distance` in kernels.wgsl. In line, as [`sphere_distance`]
/// says.
#[inline(always)]
pub(crate) fn box_distance(r: Mat3, center: Vec3, half: Vec3, p: Vec3) -> (f32, Vec3) {
    let lp = r.transpose() * (p - center);
    let sgn = Vec3::select(lp.cmpge(Vec3::ZERO), Vec3::ONE, Vec3::NEG_ONE);
    let qd = lp.abs() - half;
    let outside = qd.max(Vec3::ZERO);
    let olen = outside.length();
    let (d, gl) = if olen > 0.0 {
        (olen, sgn * outside / olen)
    } else if qd.x >= qd.y && qd.x >= qd.z {
        (qd.x, Vec3::new(sgn.x, 0.0, 0.0))
    } else if qd.y >= qd.z {
        (qd.y, Vec3::new(0.0, sgn.y, 0.0))
    } else {
        (qd.z, Vec3::new(0.0, 0.0, sgn.z))
    };
    (d, r * gl)
}

/// Must stay in sync with `obstacle_distance` in kernels.wgsl. In line, as [`sphere_distance`]
/// says.
#[inline(always)]
pub(crate) fn cylinder_distance(
    r: Mat3,
    center: Vec3,
    radius: f32,
    half_height: f32,
    p: Vec3,
) -> (f32, Vec3) {
    let lp = r.transpose() * (p - center);
    let rho = (lp.x * lp.x + lp.y * lp.y).sqrt();
    let radial = if rho > 1e-9 {
        Vec3::new(lp.x / rho, lp.y / rho, 0.0)
    } else {
        Vec3::X
    };
    let axial = Vec3::new(0.0, 0.0, if lp.z >= 0.0 { 1.0 } else { -1.0 });
    let (dr, dz) = (rho - radius, lp.z.abs() - half_height);
    let (d, gl) = if dr > 0.0 && dz > 0.0 {
        let d = (dr * dr + dz * dz).sqrt();
        (d, (radial * dr + axial * dz) / d)
    } else if dr >= dz {
        (dr, radial)
    } else {
        (dz, axial)
    };
    (d, r * gl)
}

/// A rotation the checks accept, made unit. They accept a quaternion a thousandth off unit, and
/// as it stands that one scales what it turns: by up to 0.2% applied to a vector, 0.4% as a
/// matrix. Every distance, bounding sphere and gate measures in the frame it gives an obstacle, a
/// held shape or a camera, so those take it from here. One that is unit to rounding is returned
/// as it is.
#[inline]
pub(crate) fn unit(rotation: Quat) -> Quat {
    let off = (rotation.length_squared() - 1.0).abs();
    if off > 1e-6 {
        rotation.normalize()
    } else {
        rotation
    }
}

/// An obstacle's rotation as a matrix that keeps lengths ([`unit`]).
#[inline]
pub(crate) fn frame(rotation: Quat) -> Mat3 {
    Mat3::from_quat(unit(rotation))
}

/// Must stay in sync with `obstacle_distance` in kernels.wgsl. In line with
/// [`sdf::grid_distance`], which it wraps; unmeasured on its own.
#[inline(always)]
pub(crate) fn sdf_distance(r: Mat3, center: Vec3, grid: &SdfGrid, p: Vec3) -> (f32, Vec3) {
    let (d, g) = sdf::grid_distance(grid, r.transpose() * (p - center));
    (d, r * g)
}

/// Must stay in sync with `obstacle_distance` in kernels.wgsl. In line, as [`sphere_distance`]
/// says.
#[inline(always)]
pub(crate) fn capsule_distance(
    r: Mat3,
    center: Vec3,
    radius: f32,
    half_length: f32,
    p: Vec3,
) -> (f32, Vec3) {
    let lp = r.transpose() * (p - center);
    let v = lp - Vec3::new(0.0, 0.0, lp.z.clamp(-half_length, half_length));
    let len = v.length();
    (len - radius, r * if len > 1e-9 { v / len } else { Vec3::X })
}

/// The corners of a box along the frame's axes ([`Obstacle::bounds`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    /// Its least corner, each coordinate the least the box holds (meters).
    pub lower_corner: Vec3,
    /// Its greatest corner.
    pub upper_corner: Vec3,
}

impl World {
    /// What a scene file moves as one piece, by name, each body with its collision shapes in its
    /// own frame, for a caller that knows where each is now, as a simulator does: `body.at(pose)`
    /// gives a world its obstacles. [`World::load`] reads what the file fixes in place; together
    /// they hold every colliding shape of the file but the robot's, each once.
    ///
    /// In MJCF (`.xml`, `.mjcf`), a body is a named body directly in the world body whose subtree
    /// has no joint but a free joint of the body's own (`<freejoint>`, or `type="free"` from its
    /// class too), or none on a mocap body (`mocap="true"`). Its shapes are the colliding geoms of
    /// its whole subtree, nested bodies included, translated as [`World::load`] translates them,
    /// meshes as distance grids of their convex hulls laid out by `grids`. A body whose subtree
    /// has any other joint (a door, a robot) is not one; jointless bodies that are not mocap
    /// bodies, and geoms placed in the world body itself, are [`World::load`]'s. An unnamed mocap
    /// body is [`World::load`]'s too, since nothing could place it, and an unnamed free body fails
    /// the load, as it fails [`World::load`]. A body without colliding geoms is returned with no
    /// shapes. In file order.
    ///
    /// A free body without children whose frame MuJoCo moves to its inertial frame (`<compiler
    /// alignfree="true"/>` or `<freejoint align="true"/>`) is refused with [`Error::Load`] naming
    /// it: its shapes, placed by the frame MuJoCo reports, would be misplaced.
    ///
    /// In OpenUSD (`.usd*`, feature `usd`), a body is a rigid body (`PhysicsRigidBodyAPI`) that no
    /// joint names as `physics:body0` or `physics:body1`, free or kinematic, named as
    /// [`Robot::load`](crate::Robot::load) names its link (which keeps it fixed where it is
    /// authored); its shapes are the colliders it owns.
    pub fn bodies(path: impl AsRef<Path>, grids: &SdfOptions) -> Result<Vec<Body>> {
        let path = path.as_ref();
        Self::read_bodies(path, grids).map_err(|e| Error::Load {
            path: path.to_path_buf(),
            message: format!("{e:#}"),
        })
    }

    fn read_bodies(path: &Path, grids: &SdfOptions) -> anyhow::Result<Vec<Body>> {
        use anyhow::Context;

        let bodies = description::load_bodies(path)?;
        bodies
            .into_iter()
            .map(|b| {
                let shapes = b
                    .shapes
                    .iter()
                    .map(|s| Ok(named(obstacle(s, grids)?, &b.name)));
                let shapes = shapes
                    .collect::<anyhow::Result<_>>()
                    .with_context(|| format!("body '{}'", b.name))?;
                Ok(Body {
                    pose: Pose::new(b.frame.trans, Quat::from_mat3(&b.frame.rot)),
                    name: b.name,
                    shapes,
                })
            })
            .collect()
    }
}

/// `pose` as `shape`'s frame: a sphere, which has no axes to turn, keeps its position alone.
fn frame_of(shape: &Shape, pose: Pose) -> Pose {
    match shape {
        Shape::Sphere { .. } => Pose::new(pose.position, Quat::IDENTITY),
        Shape::Cuboid { .. }
        | Shape::Cylinder { .. }
        | Shape::Capsule { .. }
        | Shape::Sdf { .. } => pose,
    }
}

/// A shape of a scene file as an obstacle in the frame its origin is given in.
fn obstacle(s: &description::Shape, grids: &SdfOptions) -> anyhow::Result<Obstacle> {
    use anyhow::Context;

    let (center, rotation) = (s.origin.trans, Quat::from_mat3(&s.origin.rot));
    let shape = match &s.geometry {
        Geometry::Box { half } => Shape::Cuboid {
            half_extents: *half,
        },
        Geometry::Sphere { radius } => Shape::Sphere { radius: *radius },
        Geometry::Cylinder {
            radius,
            half_length,
        } => Shape::Cylinder {
            radius: *radius,
            half_height: *half_length,
        },
        Geometry::Capsule {
            radius,
            half_length,
        } => Shape::Capsule {
            radius: *radius,
            half_length: *half_length,
        },
        Geometry::Ellipsoid { radii } => Shape::Cuboid {
            half_extents: *radii,
        },
        Geometry::Plane => {
            let below = center - s.origin.rot * Vec3::Z * PLANE_SLAB;
            let half_extents = Vec3::new(PLANE_EXTENT, PLANE_EXTENT, PLANE_SLAB);
            return Ok(Obstacle::new(
                Shape::Cuboid { half_extents },
                Pose::new(below, rotation),
            ));
        }
        Geometry::Mesh { .. } | Geometry::TriMesh(_) | Geometry::ConvexHull(_) => {
            let mesh = s.geometry.mesh()?;
            let grid = SdfGrid::from_mesh(&mesh.vertices, &mesh.triangles, grids)
                .with_context(|| format!("the scene mesh at {center}"))?;
            Shape::Sdf {
                grid: Arc::new(grid),
            }
        }
    };
    Ok(Obstacle::new(shape, Pose::new(center, rotation)))
}

/// A rigid body of a scene file, by name ([`World::bodies`]): its collision shapes in its own
/// frame, to place wherever it is now.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Body {
    /// Its name in the file.
    pub name: String,
    /// Its frame where the file places it, in the file's world frame.
    pub pose: Pose,
    /// Its collision shapes, each placed in the body's frame and named for the body.
    pub shapes: Vec<Obstacle>,
}

impl Body {
    /// Its shapes with the body's frame at `pose`, named for the body: obstacles for a world.
    /// `at(self.pose)` places them where the file has them.
    #[must_use]
    pub fn at(&self, pose: Pose) -> Vec<Obstacle> {
        self.shapes.iter().map(|s| s.transformed(pose)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "plan")]
    #[test]
    fn a_vertical_fall_encloses_every_translated_body() {
        let span = 0.14;
        let q = Quat::from_rotation_x(0.56) * Quat::from_rotation_y(0.91);
        let at = Pose::new(Vec3::new(0.38, -0.14, 0.21), q * 0.9991);
        let half = Vec3::new(0.012, 0.025, 0.033);
        let grid = SdfGrid::try_new([2, 2, 2], 0.02, half, &[-0.01; 8]).unwrap();
        let shapes = [
            Obstacle::cuboid(Vec3::ZERO, half),
            Obstacle::sphere(Vec3::ZERO, 0.025),
            Obstacle::cylinder(Vec3::ZERO, 0.025, 0.033),
            Obstacle::capsule(Vec3::ZERO, 0.025, 0.033),
            Obstacle::from_grid(grid),
        ];
        for shape in shapes {
            let body = shape.placed(at);
            assert_eq!(body.clone().falling(0.0), body);
            let sweep = body.clone().falling(span);
            // Project probes onto each original surface in world coordinates. A collision at
            // that position of the released body must also collide with the departure envelope.
            for x in -2..=2 {
                for y in -2..=2 {
                    for z in -2..=2 {
                        let p = at.position + Vec3::new(x as f32, y as f32, z as f32) * 0.045;
                        let d = body.distance(p);
                        let surface = p - d.value * d.gradient;
                        if body.distance(surface).value.abs() > 1e-6 {
                            continue;
                        }
                        for t in [0.0, 0.2, 0.5, 0.8, 1.0] {
                            let hit = sweep.distance(surface - Vec3::Z * (span * t));
                            assert!(hit.value < 1e-6, "{body:?} at {t}: {hit:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn transformed_composes_local_frame_unlike_placed() {
        let local = Pose::new(
            Vec3::new(0.1, -0.05, 0.02),
            Quat::from_rotation_x(0.4) * Quat::from_rotation_z(-0.7),
        );
        let body = Pose::new(Vec3::new(0.4, 0.2, 0.3), Quat::from_rotation_y(0.6));
        let composed = body.mul_pose(local);
        let grid = SdfGrid::try_new([2, 2, 2], 0.02, Vec3::ZERO, &[-0.01; 8]).unwrap();
        let shapes = [
            Obstacle::cuboid(Vec3::ZERO, Vec3::new(0.02, 0.03, 0.04)),
            Obstacle::sphere(Vec3::ZERO, 0.03),
            Obstacle::cylinder(Vec3::ZERO, 0.02, 0.05),
            Obstacle::capsule(Vec3::ZERO, 0.02, 0.05),
            Obstacle::from_grid(grid),
        ];
        for shape in shapes.map(|s| s.placed(local)) {
            let moved = shape.transformed(body);
            assert!(
                moved.pose.position.distance(composed.position) < 1e-6,
                "{shape:?}: {:?} vs {:?}",
                moved.pose.position,
                composed.position
            );
            // A sphere keeps no rotation.
            let turned = match shape.shape {
                Shape::Sphere { .. } => Quat::IDENTITY,
                Shape::Cuboid { .. }
                | Shape::Cylinder { .. }
                | Shape::Capsule { .. }
                | Shape::Sdf { .. } => composed.rotation,
            };
            assert!(
                moved.pose.rotation.angle_between(turned) < 1e-6,
                "{shape:?}"
            );
            // `placed` replaces the frame instead of composing.
            assert!(shape.placed(body).pose.position.distance(body.position) < 1e-6);
        }
    }
}
