//! Robot model: a kinematic tree with collision spheres, built from a robot description file.

use std::borrow::Cow;
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Result, anyhow, bail, ensure};
use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::constraint::{self, HandConstraint};
use crate::description::{
    self, Curve, FrameDesc, Geometry, JointDesc, JointType, LinkDesc, LinkMass, RobotDescription,
    Shape, TriMesh,
};
use crate::dynamics::{self, Dynamics, Inertial, TorqueOptions};
use crate::error::{self, Error, ensure_input, input};
use crate::gripper::{Gripper, GripperCalibration};
use crate::spheres::{self, LinkQualification, Qualification, SphereBudget, SphereOptions};
use crate::timing::JointState;
use crate::types::{Hand, Pose};
use crate::world::{self, Obstacle};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Transform {
    pub(crate) rot: Mat3,
    pub(crate) trans: Vec3,
}

impl Transform {
    pub(crate) const IDENTITY: Self = Self {
        rot: Mat3::IDENTITY,
        trans: Vec3::ZERO,
    };

    /// URDF convention: R = Rz(yaw) * Ry(pitch) * Rx(roll).
    pub(crate) fn from_xyz_rpy(xyz: [f64; 3], rpy: [f64; 3]) -> Self {
        let [r, p, y] = rpy.map(|v| v as f32);
        Self {
            rot: Mat3::from_rotation_z(y) * Mat3::from_rotation_y(p) * Mat3::from_rotation_x(r),
            trans: Vec3::from_array(xyz.map(|v| v as f32)),
        }
    }

    pub(crate) fn mul(&self, other: &Self) -> Self {
        Self {
            rot: self.rot * other.rot,
            trans: self.rot * other.trans + self.trans,
        }
    }
}

/// How a link moves relative to its parent. A moving joint is driven by actuated joint `dof`:
/// its value is `curve(q[dof])` (`q[dof]` itself unless it mimics another joint).
#[derive(Clone, Copy, Debug)]
pub(crate) enum JointKind {
    Fixed,
    Revolute {
        dof: usize,
        axis: Vec3,
        curve: Curve,
    },
    Prismatic {
        dof: usize,
        axis: Vec3,
        curve: Curve,
    },
}

impl JointKind {
    /// The actuated joint that drives this one, and how.
    #[inline]
    pub(crate) fn actuation(&self) -> Option<(usize, Curve)> {
        match *self {
            JointKind::Fixed => None,
            JointKind::Revolute { dof, curve, .. } | JointKind::Prismatic { dof, curve, .. } => {
                Some((dof, curve))
            }
        }
    }
}

/// Where a link's frame can be, for [`Robot::reach`]: the frame of the nearest moving joint at
/// or above it (or the root) lies in the box from `lo` to `hi`, grown by `carried` in every
/// direction; that joint's frame turns by `turn` in every configuration, or by different turns
/// (`None`); and the link's frame is `frame` in it.
#[derive(Clone, Copy)]
struct Reachable {
    lo: Vec3,
    hi: Vec3,
    carried: f32,
    turn: Option<Mat3>,
    frame: Transform,
}

impl Reachable {
    const ROOT: Reachable = Reachable {
        lo: Vec3::ZERO,
        hi: Vec3::ZERO,
        carried: 0.0,
        turn: Some(Mat3::IDENTITY),
        frame: Transform::IDENTITY,
    };

    /// Where the point `p` of the moving joint's frame can be, as the joint's own frame can.
    fn place(&self, p: Vec3) -> Reachable {
        match self.turn {
            Some(turn) => Reachable {
                lo: self.lo + turn * p,
                hi: self.hi + turn * p,
                frame: Transform::IDENTITY,
                ..*self
            },
            None => Reachable {
                carried: self.carried + p.length(),
                frame: Transform::IDENTITY,
                ..*self
            },
        }
    }
}

/// Points of a prismatic joint's range at which [`Robot::reach`] measures its travel: a mimic
/// joint's travel is a polynomial of its leader's value, whose largest magnitude may lie inside
/// the range.
const PRISMATIC_SAMPLES: usize = 64;

#[derive(Clone, Debug)]
pub(crate) struct Link {
    pub(crate) name: String,
    /// Parent link index; parents always precede children. `None` for the root.
    pub(crate) parent: Option<usize>,
    /// Joint frame relative to the parent link frame.
    pub(crate) origin: Transform,
    pub(crate) joint: JointKind,
    /// The links at or above this one with a moving joint, root first.
    pub(crate) chain: Vec<usize>,
    /// The link's collision geometry in its frame; mesh files are read only when something needs
    /// the meshes.
    pub(crate) shapes: Vec<Shape>,
}

impl Link {
    /// Source geometry for pair proofs. The sphere fit keeps its usual triangulated hull.
    pub(crate) fn proof_meshes<'a>(&self, fitted: &'a [TriMesh]) -> Option<Cow<'a, [TriMesh]>> {
        let mut source = Cow::Borrowed(fitted);
        for (i, shape) in self.shapes.iter().enumerate() {
            if let Some(raw) = shape.hull_source() {
                source.to_mut()[i] = raw.ok()?;
            }
        }
        Some(source)
    }

    pub(crate) fn mesh_error(&self) -> f64 {
        self.shapes
            .iter()
            .map(|s| s.geometry.mesh_error())
            .fold(0.0, f64::max)
    }
}

/// A link a locked joint moves (`RobotOptions::lock_joints`), its own joint folded into its
/// origin: what [`Robot::relock`] folds in again at another value.
#[derive(Clone, Debug)]
struct LockedLink {
    /// The locked joint: the link's joint, or the joint it mimics.
    joint: String,
    /// The link's own joint, which follows `joint` where it is another.
    own: String,
    link: usize,
    /// The link's joint frame before its motion.
    origin: Transform,
    axis: Vec3,
    prismatic: bool,
    /// The driver value folded into this robot and the range of the joint it drives.
    value: f32,
    limits: [f32; 2],
    /// The link's joint's value from the locked joint's.
    curve: Curve,
}

impl LockedLink {
    /// The link's origin with the locked joint at `value`.
    fn origin(&self, value: f32) -> Transform {
        let value = self.curve.value(value);
        let motion = if self.prismatic {
            Transform {
                rot: Mat3::IDENTITY,
                trans: self.axis * value,
            }
        } else {
            Transform {
                rot: Mat3::from_axis_angle(self.axis, value),
                trans: Vec3::ZERO,
            }
        };
        self.origin.mul(&motion)
    }
}

/// A pair of links checked for self-collision: sphere pairs `first..first + count` of
/// `Robot::self_pairs`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinkPair {
    pub(crate) a: u32,
    pub(crate) b: u32,
    pub(crate) first: u32,
    pub(crate) count: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CollisionSphere {
    pub(crate) link: usize,
    pub(crate) center: Vec3,
    pub(crate) radius: f32,
    /// Extra radius used only for self-collision.
    pub(crate) self_buffer: f32,
}

/// A robot's collision spheres and self-collision settings, keyed by link name. Generated from the
/// robot's geometry when not given; save it to commit and hand-tune it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CollisionModel {
    /// Where the spheres came from (provenance, licence).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Per link: spheres as `[x, y, z, radius]` in the link frame.
    pub spheres: BTreeMap<String, Vec<[f32; 4]>>,
    /// Per link: extra radius used only for self-collision.
    #[serde(default)]
    pub self_collision_buffer: BTreeMap<String, f32>,
    /// Link pairs never checked against each other, each stored under one of its two links (as
    /// the file stores them), so a link's entry need not list every link it is paired with:
    /// ask [`CollisionModel::ignores`], or list the pairs with
    /// [`CollisionModel::ignored_pairs`]. Names of links the robot lacks are skipped.
    #[serde(default)]
    pub self_collision_ignore: BTreeMap<String, Vec<String>>,
    /// Joints locked while fitting, at their values. The fit found the pairs it ignores with them
    /// there alone, so a robot loaded with the model must lock them there, and [`Robot::relock`]
    /// leaves them. Models saved before batchplan 0.8.0 have none: refit them for joints that move.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub locked_joints: BTreeMap<String, f32>,
}

impl CollisionModel {
    /// Reads a model written by [`CollisionModel::save`].
    pub fn load(path: impl AsRef<Path>) -> error::Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| Error::load(path, e))?;
        serde_json::from_str(&text).map_err(|e| Error::load(path, e))
    }

    /// Writes the model as JSON, to commit and hand-tune.
    pub fn save(&self, path: impl AsRef<Path>) -> error::Result<()> {
        let path = path.as_ref();
        std::fs::write(path, self.to_json())
            .map_err(|e| Error::Write(format!("writing {}: {e}", path.display())))
    }

    /// The model as the JSON text [`CollisionModel::save`] writes, to send where no file goes.
    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self)
            .expect("its keys are strings and a number that is not finite is written as null")
    }

    /// The model in JSON text, as [`CollisionModel::to_json`] and [`CollisionModel::save`] write
    /// it.
    pub fn from_json(text: &str) -> error::Result<Self> {
        serde_json::from_str(text).map_err(|e| input!("the collision model's JSON: {e}"))
    }

    /// The model of a robot made with [`Robot::assemble`], from each part's own model and the
    /// prefix its names take: two arms fitted once share one model. Links of different parts are
    /// always checked against each other.
    #[must_use]
    pub fn assemble(parts: &[(&str, &CollisionModel)]) -> CollisionModel {
        let mut out = CollisionModel::default();
        let sources: Vec<String> = parts
            .iter()
            .filter_map(|(prefix, m)| m.source.as_ref().map(|s| format!("{prefix}: {s}")))
            .collect();
        out.source = (!sources.is_empty()).then(|| sources.join("; "));
        for (prefix, m) in parts {
            let named = |link: &String| format!("{prefix}{link}");
            out.spheres
                .extend(m.spheres.iter().map(|(link, s)| (named(link), s.clone())));
            out.self_collision_buffer.extend(
                m.self_collision_buffer
                    .iter()
                    .map(|(link, b)| (named(link), *b)),
            );
            out.self_collision_ignore.extend(
                m.self_collision_ignore
                    .iter()
                    .map(|(link, others)| (named(link), others.iter().map(named).collect())),
            );
            out.locked_joints
                .extend(m.locked_joints.iter().map(|(j, v)| (named(j), *v)));
        }
        out
    }

    /// Whether links `a` and `b` are never checked against each other, in either order:
    /// `self_collision_ignore` stores the pair under one of them.
    #[must_use]
    pub fn ignores(&self, a: &str, b: &str) -> bool {
        let listed = |a: &str, b: &str| {
            self.self_collision_ignore
                .get(a)
                .is_some_and(|with| with.iter().any(|w| w == b))
        };
        listed(a, b) || listed(b, a)
    }

    /// Every pair of links never checked against each other, once each, its names in order, the
    /// pairs sorted.
    #[must_use]
    pub fn ignored_pairs(&self) -> Vec<[String; 2]> {
        let each = self.self_collision_ignore.iter().flat_map(|(a, others)| {
            others.iter().map(move |b| {
                let mut pair = [a.clone(), b.clone()];
                pair.sort();
                pair
            })
        });
        let pairs: BTreeSet<[String; 2]> = each.collect();
        pairs.into_iter().collect()
    }
}

/// Limits replacing a joint's own: its description's, or the defaults in [`RobotOptions`] where
/// the description gives none. Each is optional, as in MoveIt's `joint_limits.yaml`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointLimits {
    /// `[lower, upper]`; giving them makes a continuous joint an ordinary one.
    pub position: Option<[f32; 2]>,
    /// rad/s or m/s.
    pub velocity: Option<f32>,
    /// rad/s² or m/s².
    pub acceleration: Option<f32>,
    /// rad/s³ or m/s³.
    pub jerk: Option<f32>,
    /// N m or N, each way: replaces the description's torque (or force) limit, for
    /// [`RobotOptions::torque`].
    pub torque: Option<f32>,
}

/// How [`Robot::load`] and [`Robot::assemble`] build a robot from its description.
#[derive(Clone, Debug)]
pub struct RobotOptions {
    /// IK target frames, one per hand (end effector): links by name, an MJCF's named `<site>`s
    /// on the robot's bodies, or `frames`. Defaults to the link with the most actuated joints
    /// above it. Set it for robots with grippers, and name each hand of a robot with several. A
    /// hand's frame has its z axis out of the hand, along its fingers, and they open along its y
    /// axis: grasps approach along z, and [`Robot::tip`] measures along it.
    /// [`Qualification::finger_directions`] says which way a hand's fingers point in its frame.
    pub ee_links: Vec<String>,
    /// Named frames fixed to links, as an MJCF's `<site>`s are, for a description of any format:
    /// a tool frame the description lacks, or one of its frames turned so its z axis points along
    /// the fingers. A frame is a link of the robot where `ee_links` names it, and only there.
    pub frames: Vec<Frame>,
    /// Per hand, by its link in `ee_links`: the links it grips with, for a hand whose fingers are
    /// not the links below its palm, as a gripper whose fixed jaw is part of the palm's link
    /// (then name the palm too). [`Robot::finger_links`] returns them; hands left out keep the
    /// links below their palm.
    pub finger_links: HashMap<String, Vec<String>>,
    /// Where the robot rests by default ([`Robot::default_q`]), by joint name, as an SRDF's
    /// `group_state` names them: no order to know before the robot loads. A joint not named rests
    /// at zero where its limits contain zero, else in the middle of its range. A name that is no
    /// joint the robot plans with ([`Robot::joint_names`]: a locked joint's value is its lock's),
    /// or a value outside the joint's limits, is a load error naming it.
    pub default_q: HashMap<String, f32>,
    /// Joints held at a value and removed from planning (mimics of a locked joint follow it). A
    /// joint that follows another is locked through its leader: it may be named with the leader,
    /// at the value the leader gives it, and is an error named alone or at another value.
    pub lock_joints: HashMap<String, f32>,
    /// Limits by joint name, replacing the description's; mimic joints may be named too. The
    /// scales below apply on top. Planar, ball and floating joints become joints named
    /// `<joint>_x`, `_y`, `_z` (translations, which need position limits from here) and
    /// `_theta` or `_rx`, `_ry`, `_rz` (rotations).
    pub joint_limits: HashMap<String, JointLimits>,
    /// How far past a joint's limit a start, supplied IK seed or live measurement may read
    /// (radians, or meters for a prismatic joint): 1 mrad, as a joint held at its stop reads a
    /// hair past it. The position is clamped onto the limit before planning, solving IK or
    /// computing a live command. A reading farther out is an input error naming the joint, its
    /// value and its limits. 0 is strict. Continuous joints have no limit to read past. It
    /// forgives joint limits, not contacts.
    pub limit_tolerance: f32,
    /// Directories searched for `package://` packages: each is a package or holds packages.
    /// Directories above the description file are searched after these.
    pub package_dirs: Vec<PathBuf>,
    /// Collision spheres; fitted to the description's geometry with `spheres` when `None`.
    pub collision_model: Option<CollisionModel>,
    /// How spheres are fitted when there is no `collision_model`, and the `max_overhang` one
    /// given is held to; checked either way.
    pub spheres: SphereOptions,
    /// Per link, by name: how far its spheres may reach beyond its geometry (meters), in place of
    /// `spheres.tolerance`, as fingers fitted tighter than the arm so they can grasp small objects.
    /// A tolerance named here is kept: these links take the spheres their tolerances need first,
    /// and the links not named share what the budget leaves, at `spheres.tolerance` scaled up by
    /// one factor where it is short, so a tighter named link costs the others overhang. To give a
    /// hand the budget first, name its links. A kept tolerance bounds a link's overhang at up to
    /// twice it, and a tighter one takes the link more spheres: name the links that need it, at the
    /// loosest tolerance the task allows. A budget that cannot hold the named links, with one
    /// sphere for each other link with geometry, is an `Error::Load` that says how many spheres
    /// they take and which take the most, the budget at which the robot fits as asked (every other
    /// link at `spheres.tolerance`), and the least budget that loads at all, with one sphere for
    /// each other link. Naming every link asks for all of them. [`LinkQualification::tolerance`]
    /// reports what each link got.
    pub sphere_tolerances: HashMap<String, f32>,
    /// A MoveIt SRDF's text, whose disabled collision pairs are added to the collision model's.
    pub srdf: Option<String>,
    /// OpenUSD variant selections, as (variant set, variant), used where the file authors none.
    pub variants: Vec<(String, String)>,
    /// Velocity limit (rad/s or m/s) for joints whose description gives none (MJCF has none).
    pub max_velocity: f32,
    /// Acceleration limit (rad/s² or m/s²) for joints whose description gives none.
    pub max_acceleration: f32,
    /// Jerk limit (rad/s³ or m/s³) for joints whose description gives none.
    pub max_jerk: f32,
    /// Scales every joint's velocity limit, its description's or `max_velocity`, in (0, 1], as
    /// MoveIt's velocity scaling factor does. Plans, timings and checks all keep within the scaled
    /// limits, so a robot slowed here replans mid-motion at its own pace. To slow every motion by
    /// `s`, as `Timing::speed_scale` does, scale velocity by `s`, acceleration by `s²` and jerk
    /// by `s³`.
    pub velocity_scale: f32,
    /// Scales every joint's acceleration limit, in (0, 1].
    pub acceleration_scale: f32,
    /// Scales every joint's jerk limit, in (0, 1].
    pub jerk_scale: f32,
    /// Keeps every joint's torque within its limit wherever a trajectory is timed, stopped or
    /// checked, from the links' masses and the joints' torque limits the description gives
    /// ([`JointLimits::torque`] replaces one) under this gravity. Opt-in: timing a path takes 1.3
    /// to 2.6 times as long with it ([`Trajectory`](crate::Trajectory)). An object held
    /// ([`Held::payload`](crate::Held::payload)) or attached
    /// ([`AttachedObject::inertial`]) without a mass weighs nothing: the arm keeps its own
    /// limits only. Loading fails where a moving link's mass is unknown
    /// ([`Qualification::massless`] lists those, and the links with geometry and no mass), the
    /// description gives no mass, or no joint a torque limit. `None`: torque is not kept.
    pub torque: Option<TorqueOptions>,
}

impl RobotOptions {
    fn check(&self) -> error::Result<()> {
        ensure_input!(
            self.limit_tolerance.is_finite() && self.limit_tolerance >= 0.0,
            "RobotOptions::limit_tolerance must be finite and not negative, got {}",
            self.limit_tolerance
        );
        self.spheres.check().map_err(Error::Input)
    }
}

impl Default for RobotOptions {
    fn default() -> Self {
        Self {
            ee_links: vec![],
            frames: vec![],
            finger_links: HashMap::new(),
            default_q: HashMap::new(),
            lock_joints: HashMap::new(),
            joint_limits: HashMap::new(),
            limit_tolerance: 1e-3,
            package_dirs: vec![],
            collision_model: None,
            spheres: SphereOptions::default(),
            sphere_tolerances: HashMap::new(),
            srdf: None,
            variants: vec![],
            max_velocity: 2.0,
            max_acceleration: 5.0,
            max_jerk: 50.0,
            velocity_scale: 1.0,
            acceleration_scale: 1.0,
            jerk_scale: 1.0,
            torque: None,
        }
    }
}

/// Maximum spheres per spatial bounding cluster on a link (four `SHARED_LANES` GPU passes per full
/// cluster). Of 8, 16, 32 and 64, 32 gave the fastest GPU IK on a Radeon 8060S (RADV) and an M3
/// Max (Metal), taking 2 to 20% less time than the others at 1 to 100 targets with one hand aimed
/// and with two, and its CPU IK of 100 targets with one hand aimed took within 2% of 16's on both
/// machines: on a two-arm robot outside the repository of 1,050 spheres, up to 235 on a link, best
/// of three alternated rounds.
pub(crate) const CLUSTER_SIZE: usize = 32;
/// Links with at most this many spheres stay a single un-reordered cluster, so small robots keep
/// their exact sphere order and results, and medium links no small trailing cluster: with links of
/// 33 to 64 spheres split in two (a minimum of 32), the same robot's GPU IK, whose links include
/// one of 34 spheres, took up to 5.5% longer on RADV and 0 to 0.9% longer on Metal.
pub(crate) const CLUSTER_MIN: usize = 2 * CLUSTER_SIZE;

/// Spatially partitions `spheres` in place into balanced `CLUSTER_SIZE`-aligned chunks by
/// recursive median split along the longest centre span.
fn sort_spatial(spheres: &mut [CollisionSphere]) {
    let n = spheres.len();
    if n <= CLUSTER_SIZE {
        return;
    }
    let (lo, hi) = spheres.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), s| (lo.min(s.center), hi.max(s.center)),
    );
    let span = hi - lo;
    let axis = if span.y > span.x && span.y >= span.z {
        1
    } else if span.z > span.x && span.z > span.y {
        2
    } else {
        0
    };
    let blocks = n.div_ceil(CLUSTER_SIZE);
    let mid = (blocks / 2) * CLUSTER_SIZE;
    spheres.select_nth_unstable_by(mid, |a, b| {
        a.center[axis]
            .total_cmp(&b.center[axis])
            .then_with(|| a.center.x.total_cmp(&b.center.x))
            .then_with(|| a.center.y.total_cmp(&b.center.y))
            .then_with(|| a.center.z.total_cmp(&b.center.z))
            .then_with(|| a.radius.total_cmp(&b.radius))
    });
    let (left, right) = spheres.split_at_mut(mid);
    sort_spatial(left);
    sort_spatial(right);
}

/// Sphere around all of `spheres` and their self-collision buffers where positive, in their
/// link's frame (`[x, y, z, radius]`).
fn bounding_sphere(spheres: &[CollisionSphere]) -> [f32; 4] {
    let center = spheres.iter().map(|s| s.center).sum::<Vec3>() / spheres.len().max(1) as f32;
    let radius = spheres
        .iter()
        .map(|s| (s.center - center).length() + s.radius + s.self_buffer.max(0.0))
        .fold(0.0, f32::max);
    [center.x, center.y, center.z, radius]
}

/// A robot's kinematic tree and collision-sphere model. Immutable once loaded.
#[derive(Clone, Debug)]
pub struct Robot {
    pub(crate) name: String,
    pub(crate) links: Vec<Link>,
    pub(crate) dof_names: Vec<String>,
    pub(crate) lower: Vec<f32>,
    pub(crate) upper: Vec<f32>,
    /// Joints that turn without limit; their values wrap every 2π.
    pub(crate) continuous: Vec<bool>,
    /// Joints whose values a whole turn apart a search may take as one pose. A sliding joint is
    /// none, nor is any joint while a routed stop's legs are searched: a stop keeps its turn.
    #[cfg_attr(
        not(feature = "plan"),
        expect(dead_code, reason = "read by trajectory optimization under `plan`")
    )]
    pub(crate) turns: Vec<bool>,
    /// `RobotOptions::limit_tolerance`: how far past a limit a start is clamped onto it.
    #[cfg_attr(
        not(feature = "plan"),
        expect(dead_code, reason = "read where starts are taken, under `plan`")
    )]
    pub(crate) limit_tolerance: f32,
    pub(crate) max_velocity: Vec<f32>,
    pub(crate) max_acceleration: Vec<f32>,
    pub(crate) max_jerk: Vec<f32>,
    pub(crate) spheres: Vec<CollisionSphere>,
    /// Sphere index pairs checked for self-collision, grouped by `self_link_pairs`.
    pub(crate) self_pairs: Vec<[u32; 2]>,
    pub(crate) self_link_pairs: Vec<LinkPair>,
    /// Per link: a sphere around all its collision spheres and their self buffers (link frame
    /// centre, radius).
    pub(crate) link_bounds: Vec<[f32; 4]>,
    /// Per link: its collision spheres, `first..first + count` of `spheres`.
    pub(crate) sphere_ranges: Vec<[u32; 2]>,
    /// Spatial sub-clusters of each link's spheres (at most [`CLUSTER_SIZE`] spheres per cluster,
    /// link frame centre and radius), indexed by `cluster_ranges`.
    pub(crate) link_clusters: Vec<[f32; 4]>,
    /// Per link: its spatial clusters, `first..first + count` of `link_clusters`.
    pub(crate) cluster_ranges: Vec<[u32; 2]>,
    /// Whether any link spans more than one spatial cluster (`> CLUSTER_MIN` spheres).
    pub(crate) has_clusters: bool,
    /// Links whose frames are the IK target frames, one per hand.
    pub(crate) ee_links: Vec<usize>,
    #[cfg(feature = "plan")]
    pub(crate) independent_arms: Option<Arc<[Vec<usize>]>>,
    #[cfg(feature = "plan")]
    pub(crate) sweep_model: std::sync::OnceLock<Arc<crate::together::SweepModel>>,
    /// Per hand, the finger links `RobotOptions::finger_links` names, if it names any.
    fingers: Vec<Option<Vec<usize>>>,
    pub(crate) default_q: Vec<f32>,
    collision_model: CollisionModel,
    /// How spheres are fitted to its links (`RobotOptions::spheres`), which `qualify` samples by.
    sphere_options: SphereOptions,
    /// Per link with geometry, the tolerance its spheres were fitted to as it loaded: none where
    /// the options gave the collision model.
    fitted_tolerances: HashMap<String, f32>,
    /// The budget those spheres were fitted within: none where the options gave the collision
    /// model.
    fitted_budget: Option<SphereBudget>,
    /// Why the collision model ignores each pair it does, by the pair's sorted names, where this
    /// robot's loading knows: the fit's rules, an SRDF, the description, an attached object. The
    /// pairs a given model lists for no reason known here are its own
    /// ([`spheres::IgnoreReason::Model`]).
    ignore_reasons: BTreeMap<[String; 2], spheres::IgnoreReason>,
    /// Names of attached objects, each a fixed link at the end of `links`.
    pub(crate) attached: Vec<String>,
    /// The links locked joints move.
    locked: Vec<LockedLink>,
    /// The descriptions it was loaded from.
    parts: Vec<Part>,
    /// Its masses and torque limits.
    pub(crate) dynamics: dynamics::Model,
    /// Prebuilt rigid-body tree for zero-rebuild inverse dynamics (`Robot::torque` / `torque_into`)
    /// and trajectory torque checks; `None` when loaded without `RobotOptions::torque`.
    pub(crate) cached_dynamics: Option<Arc<Dynamics>>,
    /// Per hand, its reach bound ([`Robot::hand_reach`]), found as the robot loads. A robot made
    /// from this one keeps it: an attached object is a leaf off every hand's chain, and relocking
    /// moves only locked joints' links, which leave a hand whose chain has one without a bound.
    #[cfg(feature = "plan")]
    pub(crate) reach: Vec<Option<crate::HandReach>>,
}

/// A robot description placed in a robot made of several (see [`Robot::assemble`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// The description file: URDF, MJCF or OpenUSD.
    pub path: PathBuf,
    /// Prefixed to every link and joint name of the description, such as `left_`.
    pub prefix: String,
    /// Where the description's root link sits in the robot's frame.
    pub base: Pose,
}

/// An object the robot holds, attached the way MoveIt attaches one: it becomes a frame fixed to
/// `link` with spheres fitted to its shapes, collides with the world and the rest of the robot,
/// and never with `link` or `touch_links` (such as the fingers holding it).
#[derive(Clone, Debug)]
pub struct AttachedObject {
    /// The object's frame name, which must not name a link of the robot.
    pub name: String,
    /// The link holding it.
    pub link: String,
    /// The object's shapes, placed in `link`'s frame. Distance grids are not supported.
    pub shapes: Vec<Obstacle>,
    /// Other links it may touch.
    pub touch_links: Vec<String>,
    /// How spheres cover the shapes: they hold all of them and reach no more than `tolerance` past
    /// them, however many spheres that takes, which `budget` does not cap. A single shape is fitted
    /// in its own frame, so where it sits on `link` does not change its spheres.
    pub spheres: SphereOptions,
    /// Its mass in `link`'s frame, which a robot that keeps torque limits
    /// ([`RobotOptions::torque`]) carries. `None`: it weighs nothing, and the arm keeps its own
    /// limits only.
    pub inertial: Option<Inertial>,
}

/// How far to one side of the hand's IK frame the middle of a finger's spheres lies, at least,
/// for the finger to stand on that side (meters).
const SIDED: f32 = 1e-3;

/// One of a hand's collision spheres, in the hand's IK frame ([`Robot::hand_spheres`]).
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct HandSphere {
    /// Its center in the hand's IK frame (meters).
    pub center: Vec3,
    /// Its radius (meters).
    pub radius: f32,
    /// Whether its link is one of [`Robot::finger_links`] for the hand: a finger's, or, where the
    /// fingers are found rather than named (`RobotOptions::finger_links`), a held object's too.
    pub finger: bool,
    /// For a sphere whose link is one of [`Robot::finger_links`], which way along the frame's y
    /// axis its link's spheres stand from the frame, 1 or -1: the way a finger moves as the
    /// fingers open. 0 for any other sphere, and for one of such a link that stands to neither
    /// side.
    pub side: f32,
}

/// World-frame kinematic state for one configuration, per link. Hot loops reuse one per thread
/// through [`Robot::fk_into`].
#[derive(Clone, Default)]
pub(crate) struct Fk {
    pub(crate) rot: Vec<Mat3>,
    pub(crate) pos: Vec<Vec3>,
    /// World axis of each link's joint (zero for fixed joints).
    pub(crate) axis: Vec<Vec3>,
    /// Whether each link slides on a prismatic joint.
    pub(crate) slides: Vec<bool>,
    /// Each moving link's joint motion per unit of its actuated joint: its curve's slope there.
    /// Read through [`Fk::rate`].
    rate: Vec<f32>,
}

impl Fk {
    pub(crate) fn new(links: usize) -> Self {
        Self {
            rot: vec![Mat3::IDENTITY; links],
            pos: vec![Vec3::ZERO; links],
            axis: vec![Vec3::ZERO; links],
            slides: vec![false; links],
            rate: vec![0.0; links],
        }
    }

    pub(crate) fn ensure(&mut self, links: usize) {
        if self.rot.len() < links {
            self.rot.resize(links, Mat3::IDENTITY);
            self.pos.resize(links, Vec3::ZERO);
            self.axis.resize(links, Vec3::ZERO);
            self.slides.resize(links, false);
            self.rate.resize(links, 0.0);
        }
    }

    /// Link `i`'s joint motion per unit of its actuated joint: the multiplier of a linear curve,
    /// the slope at this configuration for others (only those are recorded).
    #[inline]
    pub(crate) fn rate(&self, i: usize, curve: &Curve) -> f32 {
        if curve.is_linear() {
            curve.0[1]
        } else {
            self.rate[i]
        }
    }

    /// Derivative of a point rigidly attached downstream of link `i`'s joint, per unit of joint
    /// motion.
    #[inline]
    pub(crate) fn dpoint(&self, i: usize, p: Vec3) -> Vec3 {
        if self.slides[i] {
            self.axis[i]
        } else {
            self.axis[i].cross(p - self.pos[i])
        }
    }
}

impl Robot {
    /// Loads a robot from URDF, MJCF (`.xml`, `.mjcf`) or OpenUSD (`.usd*`, feature `usd`).
    pub fn load(path: impl AsRef<Path>, o: &RobotOptions) -> error::Result<Self> {
        o.check()?;
        let path = path.as_ref();
        let part = Part {
            path: path.to_path_buf(),
            prefix: String::new(),
            base: Pose::IDENTITY,
        };
        let load = |e: anyhow::Error| Error::load(path, e);
        let description = description::load_robot(path, &o.package_dirs, &o.variants);
        let description = with_frames(description.map_err(load)?, &o.frames)?;
        Self::from_description(&description, o)
            .map(|robot| Robot {
                parts: vec![part],
                ..robot
            })
            .map_err(load)
    }

    /// Loads a robot from a URDF's text, as ROS publishes it on `/robot_description`. Its mesh
    /// paths must be `package://` (found through [`RobotOptions::package_dirs`]), `file://` or
    /// absolute.
    pub fn from_urdf(urdf: &str, o: &RobotOptions) -> error::Result<Self> {
        o.check()?;
        let urdf_error = |e: anyhow::Error| input!("URDF: {e:#}");
        let description = crate::urdf::from_text(urdf, None, &o.package_dirs);
        let description = with_frames(description.map_err(urdf_error)?, &o.frames)?;
        Self::from_description(&description, o).map_err(urdf_error)
    }

    /// A robot made of several descriptions, such as two arms at a table: each part's link and
    /// joint names get its prefix, its root link is fixed at its base, and the parts hang from one
    /// root link, `world`. The options name links and joints with their prefixes; give each arm's
    /// hand in `ee_links`.
    pub fn assemble(parts: &[Part], o: &RobotOptions) -> error::Result<Self> {
        o.check()?;
        let mut descriptions = vec![];
        for part in parts {
            let description = description::load_robot(&part.path, &o.package_dirs, &o.variants)
                .map_err(|e| Error::load(&part.path, e))?;
            part.base
                .check(format_args!("part '{}': its base", part.prefix))?;
            let base = Transform {
                rot: world::frame(part.base.rotation),
                trans: part.base.position,
            };
            descriptions.push((description, part.prefix.clone(), base));
        }
        let first = parts.first().map_or_else(PathBuf::new, |p| p.path.clone());
        let description =
            description::assemble(descriptions).map_err(|e| Error::load(&first, e))?;
        let description = with_frames(description, &o.frames)?;
        Self::from_description(&description, o)
            .map(|robot| Robot {
                parts: parts.to_vec(),
                ..robot
            })
            .map_err(|e| Error::load(&first, e))
    }

    /// The descriptions the robot was loaded from: one for [`Robot::load`], its parts for
    /// [`Robot::assemble`].
    #[must_use]
    pub fn parts(&self) -> &[Part] {
        &self.parts
    }

    fn from_description(desc: &RobotDescription, o: &RobotOptions) -> Result<Self> {
        let framed;
        let desc = match with_named_frames(desc, o) {
            Some(with) => {
                framed = with;
                &framed
            }
            None => desc,
        };
        let closed;
        let desc = if desc.loops.is_empty() {
            desc
        } else {
            // Loops are solved on the tree they leave open, with every joint planned.
            let open = RobotOptions {
                lock_joints: HashMap::new(),
                default_q: HashMap::new(),
                ..o.clone()
            };
            closed = crate::loops::close_loops(desc, &kinematics(desc, &open)?)?;
            &closed
        };
        let mut robot = kinematics(desc, o)?;
        for link in &mut robot.links {
            if let Some(l) = desc.links.iter().find(|l| l.name == link.name) {
                link.shapes.clone_from(&l.collision);
            }
        }
        let mut model = match &o.collision_model {
            Some(model) => {
                let moved = model
                    .locked_joints
                    .iter()
                    .find(|&(joint, value)| o.lock_joints.get(joint) != Some(value));
                if let Some((joint, value)) = moved {
                    bail!(
                        "the collision model was fitted with joint '{joint}' locked at {value}, so \
                         the pairs it ignores were found there alone: lock it there, or fit the \
                         model with it free"
                    );
                }
                if let Some(limit) = o.spheres.max_overhang {
                    robot.held_within(model, limit)?;
                }
                model.clone()
            }
            None => {
                let mut model = robot.fit_collision_model(&o.spheres, &o.sphere_tolerances)?;
                // The joints that lead: one that follows is where its leader has it.
                let leads = |joint: &String| robot.locked.iter().any(|l| l.joint == *joint);
                let led = o.lock_joints.iter().filter(|(joint, _)| leads(joint));
                model.locked_joints = led.map(|(j, v)| (j.clone(), *v)).collect();
                model
            }
        };
        if let Some(srdf) = &o.srdf {
            for (a, b) in crate::urdf::srdf_disabled_pairs(srdf)? {
                // A list says why before the fit's samples and spheres do.
                let pair = spheres::sorted(&a, &b);
                robot
                    .ignore_reasons
                    .insert(pair, spheres::IgnoreReason::Srdf);
                model.self_collision_ignore.entry(a).or_default().push(b);
            }
        }
        // Pairs the description rules out, which a model saved with them has already: those
        // that name no link of the robot's, as a body of the scene, drop out with the model's.
        for [a, b] in &desc.ignore {
            let pair = spheres::sorted(a, b);
            robot
                .ignore_reasons
                .insert(pair, spheres::IgnoreReason::Excluded);
            if !model.ignores(a, b) {
                let ignored = &mut model.self_collision_ignore;
                ignored.entry(a.clone()).or_default().push(b.clone());
            }
        }
        robot.set_collision_model(model)?;
        robot.dynamics = dynamics::Model::new(desc, &robot, o)?;
        robot.refresh_dynamics();
        #[cfg(feature = "plan")]
        {
            if robot.hands() > 2 && !robot.hands_share_joints() {
                robot.independent_arms = Some(
                    (0..robot.hands())
                        .map(|h| robot.hand_joints(Hand(h)))
                        .collect(),
                );
            }
            robot.reach = (0..robot.hands()).map(|h| robot.chain_reach(h)).collect();
        }
        Ok(robot)
    }

    /// That every sphere `model` gives a link reaches no more than `limit` past the link's
    /// geometry ([`SphereOptions::max_overhang`]), naming the first that does, or the link whose
    /// geometry has no inside to measure it in.
    fn held_within(&self, model: &CollisionModel, limit: f32) -> Result<()> {
        for link in &self.links {
            let Some(spheres) = model.spheres.get(&link.name).filter(|s| !s.is_empty()) else {
                continue;
            };
            ensure!(
                !link.shapes.is_empty(),
                "link '{}' has spheres in the collision model and no geometry to hold them within \
                 `max_overhang` of",
                link.name
            );
            let meshes: Vec<TriMesh> =
                link.shapes.iter().map(Shape::mesh).collect::<Result<_>>()?;
            spheres::closed(&meshes)
                .and_then(|()| spheres::within(&meshes, spheres, limit))
                .map_err(|e| anyhow!("link '{}': {e}", link.name))?;
        }
        Ok(())
    }

    /// Fits spheres to every link's geometry, then finds the link pairs not worth checking.
    fn fit_collision_model(
        &mut self,
        o: &SphereOptions,
        tolerances: &HashMap<String, f32>,
    ) -> Result<CollisionModel> {
        if let Some(name) = tolerances
            .keys()
            .find(|n| !self.links.iter().any(|l| &l.name == *n))
        {
            bail!("sphere_tolerances names '{name}', which is not a link of the robot");
        }
        if let Some((name, t)) = tolerances
            .iter()
            .find(|(_, t)| !(t.is_finite() && **t > 0.0))
        {
            bail!("the sphere tolerance of '{name}' must be positive, got {t}");
        }
        let meshes: Vec<Vec<TriMesh>> = self
            .links
            .iter()
            .map(|link| link.shapes.iter().map(|s| s.mesh()).collect())
            .collect::<Result<_>>()?;
        let with_geometry = meshes.iter().filter(|m| !m.is_empty()).count();
        let moving = (self.links.iter().zip(&meshes))
            .filter(|(link, meshes)| !link.chain.is_empty() && !meshes.is_empty())
            .count();
        let budget = o.budget_for(moving, self.ee_links.len());
        let budget_named = if budget.derived {
            format!(
                "the budget of {} spheres derived from the robot's {moving} links a joint moves \
                 with geometry and its {} hands (SphereOptions::budget None)",
                budget.spheres,
                self.ee_links.len()
            )
        } else {
            format!("the budget of {} spheres", budget.spheres)
        };
        ensure!(
            budget.spheres >= with_geometry,
            "{budget_named} cannot cover {with_geometry} links with geometry"
        );
        let kept: Vec<Option<f32>> = (self.links.iter())
            .map(|link| tolerances.get(&link.name).copied())
            .collect();
        if o.max_overhang.is_some() {
            for (link, meshes) in self.links.iter().zip(&meshes) {
                spheres::closed(meshes).map_err(|e| {
                    anyhow!(
                        "link '{}': {e}, so it has no inside to hold spheres within \
                         `max_overhang` of",
                        link.name
                    )
                })?;
            }
        }
        let fitted = spheres::fit(
            &meshes,
            &kept,
            budget.spheres,
            o,
            /* parallel */ true,
            /* surface */ None,
        )
        .map_err(|short| {
            let named: usize = short.taken.iter().sum();
            let mut most: Vec<(usize, &str)> = (short.taken.iter().copied())
                .zip(self.links.iter().map(|l| l.name.as_str()))
                .filter(|&(taken, _)| taken > 0)
                .collect();
            most.sort_by_key(|&(taken, name)| (Reverse(taken), name));
            let most: Vec<String> = (most.iter().take(3))
                .map(|(taken, name)| format!("'{name}' {taken}"))
                .collect();
            let as_asked = named + short.others_as_asked;
            let lines = if short.others == 0 {
                format!("\n- the robot fits as asked with a budget of {as_asked}")
            } else {
                format!(
                    "\n- the robot fits as asked with a budget of {as_asked}, every other link \
                     with geometry ({}) at SphereOptions::tolerance\n- it loads at all with a \
                     budget of {}, one sphere for each other link, which then reaches far past \
                     its geometry",
                    short.others,
                    named + short.others
                )
            };
            anyhow!(
                "the links sphere_tolerances names do not fit {budget_named}:\n- they take \
                 {named} spheres at their tolerances, the most {}{lines}\n- or loosen a named \
                 tolerance, or name fewer links",
                most.join(", ")
            )
        })?;
        if let Some(limit) = o.max_overhang {
            let bare = self
                .links
                .iter()
                .zip(&meshes)
                .zip(&fitted.spheres)
                .find(|((_, meshes), spheres)| !meshes.is_empty() && spheres.is_empty());
            if let Some(((link, _), _)) = bare {
                bail!(
                    "link '{}': no sphere fits within `max_overhang` ({limit} m) of its \
                     geometry, which is too thin for a center inside it: allow more",
                    link.name
                );
            }
        }
        let held = o.max_overhang.map_or_else(String::new, |limit| {
            format!(", each held to {:.1} mm beyond it", limit * 1e3)
        });
        // The tolerances `sphere_tolerances` names are kept; the others share one scale.
        let scaled = match tolerances.len() {
            0 => "every tolerance".to_string(),
            1 => "the tolerance sphere_tolerances names kept and every other".to_string(),
            n => format!("the {n} tolerances sphere_tolerances names kept and every other"),
        };
        let source = format!(
            "fitted by batchplan: spheres reach up to {:.1} mm beyond the geometry and up to {:.2} \
             times their link's tolerance, with {scaled} scaled by {:.2} for the budget{held}",
            fitted.overhang * 1e3,
            fitted.relative_overhang,
            fitted.scale
        );
        let links = self.links.iter().zip(&kept).zip(&meshes);
        self.fitted_tolerances = links
            .filter(|(_, meshes)| !meshes.is_empty())
            .map(|((link, kept), _)| {
                let tolerance = kept.unwrap_or(o.tolerance * fitted.scale);
                (link.name.clone(), tolerance)
            })
            .collect();
        self.fitted_budget = Some(budget);
        let mut model = CollisionModel {
            source: Some(source),
            ..Default::default()
        };
        for (link, fitted) in self.links.iter().zip(fitted.spheres) {
            if !fitted.is_empty() {
                model.spheres.insert(link.name.clone(), fitted);
            }
        }
        self.set_collision_model(model.clone())?;
        (model.self_collision_ignore, self.ignore_reasons) =
            spheres::ignore_pairs(self, &meshes, o);
        Ok(model)
    }

    pub(crate) fn set_collision_model(&mut self, model: CollisionModel) -> Result<()> {
        let index: HashMap<&str, usize> = self
            .links
            .iter()
            .enumerate()
            .map(|(i, l)| (l.name.as_str(), i))
            .collect();
        if let Some(name) = model
            .spheres
            .keys()
            .find(|n| !index.contains_key(n.as_str()))
        {
            bail!("collision spheres given for link '{name}', which is not part of the robot");
        }
        let malformed = model.spheres.iter().find_map(|(name, spheres)| {
            let bad = |s: &&[f32; 4]| !(s.iter().all(|v| v.is_finite()) && s[3] >= 0.0);
            spheres.iter().find(bad).map(|s| (name, s))
        });
        if let Some((name, s)) = malformed {
            bail!(
                "collision sphere {s:?} of link '{name}' (given, or fitted to its geometry) needs a \
                 finite center and a finite radius of at least 0"
            );
        }
        // A buffer may shrink a link's spheres for self-collision, but not below nothing.
        for (name, &b) in &model.self_collision_buffer {
            let smallest = model
                .spheres
                .get(name)
                .into_iter()
                .flatten()
                .map(|s| s[3])
                .fold(f32::INFINITY, f32::min);
            ensure!(
                b.is_finite() && (smallest.is_infinite() || b >= -smallest),
                "the self-collision buffer of link '{name}' must be finite and at least minus its \
                 smallest sphere's radius ({smallest}), got {b}"
            );
        }
        let mut spheres = vec![];
        let mut sphere_ranges = Vec::with_capacity(self.links.len());
        let mut link_bounds = Vec::with_capacity(self.links.len());
        let mut link_clusters = vec![];
        let mut cluster_ranges = Vec::with_capacity(self.links.len());
        for (li, link) in self.links.iter().enumerate() {
            let buffer = model
                .self_collision_buffer
                .get(&link.name)
                .copied()
                .unwrap_or(0.0);
            let first = spheres.len();
            for s in model.spheres.get(&link.name).into_iter().flatten() {
                spheres.push(CollisionSphere {
                    link: li,
                    center: Vec3::new(s[0], s[1], s[2]),
                    radius: s[3],
                    self_buffer: buffer,
                });
            }
            let own = &mut spheres[first..];
            let count = own.len();
            if count > CLUSTER_MIN {
                sort_spatial(own);
            }
            sphere_ranges.push([if count > 0 { first as u32 } else { 0 }, count as u32]);
            let bound = bounding_sphere(own);
            link_bounds.push(bound);
            let first_cluster = link_clusters.len() as u32;
            if count > CLUSTER_MIN {
                for chunk in own.chunks(CLUSTER_SIZE) {
                    link_clusters.push(bounding_sphere(chunk));
                }
            } else if count > 0 {
                link_clusters.push(bound);
            }
            let n_clusters = link_clusters.len() as u32 - first_cluster;
            cluster_ranges.push([first_cluster, n_clusters]);
        }
        let mut ignore = HashSet::new();
        for (a, others) in &model.self_collision_ignore {
            for b in others {
                if let (Some(&ia), Some(&ib)) = (index.get(a.as_str()), index.get(b.as_str())) {
                    ignore.insert((ia.min(ib), ia.max(ib)));
                }
            }
        }
        // Sphere pairs grouped by link pair, so a pair of links whose bounding spheres are apart
        // skips all of them.
        let (mut self_pairs, mut self_link_pairs) = (vec![], vec![]);
        for (la, &[fa, ca]) in sphere_ranges.iter().enumerate() {
            if ca == 0 {
                continue;
            }
            for (lb, &[fb, cb]) in sphere_ranges.iter().enumerate().skip(la + 1) {
                if cb == 0 || ignore.contains(&(la, lb)) {
                    continue;
                }
                let first = self_pairs.len();
                for a in fa..fa + ca {
                    self_pairs.extend((fb..fb + cb).map(|b| [a, b]));
                }
                let count = (self_pairs.len() - first) as u32;
                self_link_pairs.push(LinkPair {
                    a: la as u32,
                    b: lb as u32,
                    first: first as u32,
                    count,
                });
            }
        }
        self.has_clusters = cluster_ranges.iter().any(|&[_, n]| n > 1);
        self.link_bounds = link_bounds;
        self.sphere_ranges = sphere_ranges;
        self.link_clusters = link_clusters;
        self.cluster_ranges = cluster_ranges;
        self.spheres = spheres;
        self.self_pairs = self_pairs;
        self.self_link_pairs = self_link_pairs;
        self.collision_model = model;
        #[cfg(feature = "plan")]
        {
            self.sweep_model = std::sync::OnceLock::new();
        }
        Ok(())
    }

    /// Whether any non-attached link spans multiple spatial clusters (`> CLUSTER_MIN` spheres).
    /// Checked independently of attached objects so attaching an object of any size never flips a
    /// robot between unrolled and stored-frame GPU kernels.
    #[cfg(feature = "gpu")]
    pub(crate) fn has_robot_clusters(&self) -> bool {
        let own = self.links.len() - self.attached.len();
        self.cluster_ranges[..own].iter().any(|&[_, n]| n > 1)
    }

    /// This robot holding `object`, fixed to one of its links ([`Robot::detach`] lets go). Errors
    /// if the link is unknown or an attached object, the name is taken, a shape is a distance grid,
    /// has a size that is negative or not finite, or a rotation that is not a unit quaternion (as
    /// [`Device::upload`](crate::Device::upload) refuses it), or the robot would exceed the kernel
    /// limits.
    pub fn attach(&self, object: &AttachedObject) -> error::Result<Robot> {
        self.attach_with(object, || object_spheres(&object.shapes, &object.spheres))
    }

    /// [`Robot::attach`], with `spheres` giving the object's spheres in `link`'s frame once the
    /// object checks out: [`Held`](crate::Held) fits its object once for every grasp of it.
    pub(crate) fn attach_with(
        &self,
        object: &AttachedObject,
        spheres: impl FnOnce() -> error::Result<Vec<[f32; 4]>>,
    ) -> error::Result<Robot> {
        let link = |name: &str| self.links.iter().position(|l| l.name == name);
        let parent = link(&object.link).ok_or_else(|| input!("unknown link '{}'", object.link))?;
        ensure_input!(
            !self.attached.contains(&object.link),
            "objects attach to robot links, not to '{}'",
            object.link
        );
        ensure_input!(
            link(&object.name).is_none(),
            "'{}' already names a link",
            object.name
        );
        if let Some(t) = object.touch_links.iter().find(|t| link(t).is_none()) {
            return Err(input!("unknown touch link '{t}'"));
        }
        object.spheres.check().map_err(Error::Input)?;
        // Distance grids are refused first, so a shape's error never prints a grid.
        let shapes = object
            .shapes
            .iter()
            .map(attached_shape)
            .collect::<error::Result<Vec<Shape>>>()?;
        for (k, shape) in object.shapes.iter().enumerate() {
            shape
                .check()
                .map_err(|e| input!("'{}' shape {k}: {e}, got {shape:?}", object.name))?;
        }
        ensure_input!(!shapes.is_empty(), "'{}' has no shapes", object.name);
        if let Some(fault) = object.inertial.as_ref().and_then(Inertial::fault) {
            return Err(input!("'{}' has {fault}", object.name));
        }
        let fitted = spheres().map_err(|e| match e {
            Error::Input(message) => input!("'{}': {message}", object.name),
            other @ (Error::Load { .. }
            | Error::Gpu(_)
            | Error::Threads(_)
            | Error::Unsafe(_)
            | Error::Write(_)) => other,
        })?;
        if let Some(limit) = object.spheres.max_overhang {
            ensure_input!(
                !fitted.is_empty(),
                "'{}': no sphere fits within `max_overhang` ({limit} m) of its shapes, which are \
                 too thin for a center inside them: allow more",
                object.name
            );
        }
        let mut robot = self.clone();
        let chain = robot.links[parent].chain.clone();
        robot.links.push(Link {
            name: object.name.clone(),
            parent: Some(parent),
            origin: Transform::IDENTITY,
            joint: JointKind::Fixed,
            chain,
            shapes,
        });
        robot.attached.push(object.name.clone());
        let mass = object.inertial.map_or(LinkMass::Massless, LinkMass::Given);
        robot.dynamics.links.push(mass);
        robot.dynamics.armature.push(0.0);
        let mut model = self.collision_model.clone();
        model.spheres.insert(object.name.clone(), fitted);
        let ignored = model
            .self_collision_ignore
            .entry(object.name.clone())
            .or_default();
        ignored.push(object.link.clone());
        ignored.extend(object.touch_links.iter().cloned());
        let touching = std::iter::once(&object.link).chain(&object.touch_links);
        for link in touching {
            let pair = spheres::sorted(&object.name, link);
            robot
                .ignore_reasons
                .insert(pair, spheres::IgnoreReason::Attached);
        }
        robot
            .set_collision_model(model)
            .map_err(|e| input!("{e:#}"))?;
        robot.refresh_dynamics();
        #[cfg(feature = "plan")]
        {
            robot.sweep_model = std::sync::OnceLock::new();
        }
        Ok(robot)
    }

    /// This robot without the attached object `name`.
    pub fn detach(&self, name: &str) -> error::Result<Robot> {
        let index = self
            .attached
            .iter()
            .position(|a| a == name)
            .ok_or_else(|| input!("nothing named '{name}' is attached"))?;
        let mut robot = self.clone();
        robot.attached.remove(index);
        // Attached objects are leaves after every robot link, so no other link refers to this one.
        if let Some(link) = robot.links.iter().position(|l| l.name == name) {
            robot.dynamics.links.remove(link);
            robot.dynamics.armature.remove(link);
        }
        robot.links.retain(|l| l.name != name);
        let mut model = self.collision_model.clone();
        model.spheres.remove(name);
        model.self_collision_ignore.remove(name);
        robot
            .ignore_reasons
            .retain(|pair, _| !pair.iter().any(|l| l == name));
        robot
            .set_collision_model(model)
            .map_err(|e| input!("{e:#}"))?;
        robot.refresh_dynamics();
        #[cfg(feature = "plan")]
        {
            robot.sweep_model = std::sync::OnceLock::new();
        }
        Ok(robot)
    }

    /// This robot with joints it was loaded with locked (`RobotOptions::lock_joints`) held at
    /// new values, as a torso that has moved: the links they carry move, and nothing else changes,
    /// as if loaded there with the same collision model.
    /// [`Device::with_robot`](crate::Device::with_robot) makes a device for it without building
    /// anything, so worlds uploaded stay valid. Joints not named keep their values. A model fitted
    /// with a joint locked found the pairs it ignores at that joint's value alone, so pairs that
    /// meet only at others would go unchecked: for joints that will move, fit the model with them
    /// free and load with it ([`RobotOptions::collision_model`]). A joint that follows a locked
    /// one may be named with it, at the value the leader gives it. Errors if a joint was not locked
    /// (or follows one at another value than its leader gives it),
    /// is moved from where it was locked when the collision model was fitted
    /// ([`CollisionModel::locked_joints`]), or a value is not finite.
    pub fn relock(&self, joints: &HashMap<String, f32>) -> error::Result<Robot> {
        self.check_locks(joints)?;
        self.check_fitted(joints)?;
        let mut robot = self.clone();
        for held in &mut robot.locked {
            if let Some(&value) = joints.get(&held.joint) {
                held.value = value;
                robot.links[held.link].origin = held.origin(value);
            }
        }
        robot.refresh_dynamics();
        #[cfg(feature = "plan")]
        {
            robot.sweep_model = std::sync::OnceLock::new();
        }
        Ok(robot)
    }

    fn check_locks(&self, joints: &HashMap<String, f32>) -> error::Result<()> {
        for (name, &value) in joints {
            let follows = (self.locked.iter()).find(|l| l.own == *name && l.joint != *name);
            ensure_input!(
                follows.is_some() || self.locked.iter().any(|l| l.joint == *name),
                "joint '{name}' was not locked when the robot was loaded"
            );
            // A joint that follows a locked one may be named with it, where the one leads it.
            if let Some(held) = follows {
                let led = joints.get(&held.joint).copied().unwrap_or(held.value);
                let at = held.curve.value(led);
                ensure_input!(
                    follows_at(value, at),
                    "joint '{name}' follows '{}', which locked at {led} has it at {at}, not \
                     {value}: name '{}' alone",
                    held.joint,
                    held.joint
                );
            }
            ensure_input!(
                value.is_finite(),
                "joint '{name}' locked at {value}, not a finite value"
            );
        }
        Ok(())
    }

    /// Refuses to move a joint from where it was locked when the collision model was fitted
    /// ([`CollisionModel::locked_joints`]): the pairs the model ignores were found there alone.
    fn check_fitted(&self, joints: &HashMap<String, f32>) -> error::Result<()> {
        for (name, &value) in joints {
            if let Some(&fitted) = self.collision_model.locked_joints.get(name) {
                ensure_input!(
                    value == fitted,
                    "joint '{name}' was locked at {fitted} when the collision model was fitted, so \
                     the pairs it ignores were found there alone: fit it with the joint free, then \
                     load with that model (RobotOptions::collision_model)"
                );
            }
        }
        Ok(())
    }

    /// The hand whose IK frame `joint`, locked when the robot was loaded, carries, if it carries
    /// one: as a torso or a turntable does, and fingers do not.
    pub(crate) fn hand_carried_by(&self, joint: &str) -> Option<usize> {
        let links: Vec<usize> = self
            .locked
            .iter()
            .filter(|l| l.joint == joint)
            .map(|l| l.link)
            .collect();
        (0..self.hands()).find(|&h| {
            let mut at = Some(self.ee_links[h]);
            while let Some(i) = at {
                if links.contains(&i) {
                    return true;
                }
                at = self.links[i].parent;
            }
            false
        })
    }

    /// The robot name from its description.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The number of actuated joints: the length of every configuration.
    #[must_use]
    #[inline]
    pub fn dof(&self) -> usize {
        self.dof_names.len()
    }

    /// The actuated joints' names, in the order configurations hold them.
    #[must_use]
    pub fn joint_names(&self) -> &[String] {
        &self.dof_names
    }

    /// Every link of the robot, by name, in tree order.
    #[must_use]
    pub fn link_names(&self) -> Vec<&str> {
        self.links.iter().map(|l| l.name.as_str()).collect()
    }

    /// Each joint's lower position limit (radians, or meters for prismatic joints).
    #[must_use]
    pub fn lower(&self) -> &[f32] {
        &self.lower
    }

    /// Each joint's upper position limit.
    #[must_use]
    pub fn upper(&self) -> &[f32] {
        &self.upper
    }

    /// Which joints are continuous: they turn without limit and their values wrap every 2π. For
    /// them, [`Robot::lower`] and [`Robot::upper`] give the turn (−π to π) that seeds and samples
    /// come from, not limits.
    #[must_use]
    pub fn continuous(&self) -> &[bool] {
        &self.continuous
    }

    /// Joint `j`'s position limits, `[lower, upper]`: [`Robot::lower`] and [`Robot::upper`], but
    /// unbounded for a continuous joint, which turns without limit. What a configuration is checked
    /// and clamped against.
    #[must_use]
    #[inline]
    pub fn bounds(&self, j: usize) -> [f32; 2] {
        if self.continuous[j] {
            [f32::NEG_INFINITY, f32::INFINITY]
        } else {
            [self.lower[j], self.upper[j]]
        }
    }

    /// `q` with each continuous joint turned by whole turns to lie within half a turn of `from`.
    #[cfg(feature = "plan")]
    pub(crate) fn turn_toward(&self, from: &[f32], q: &mut [f32]) {
        for (j, v) in q.iter_mut().enumerate().filter(|&(j, _)| self.wraps(j)) {
            *v = turned_toward(from[j], *v);
        }
    }

    /// The configurations equivalent to `goal` that a path from `start` may end at, nearest first:
    /// `goal` with continuous joints turned the short way (see [`Robot::turn_toward`]) and each
    /// joint whose range spans more than a turn at its value nearest `start`, then, for each such
    /// joint, the same with it a turn further either way where its limits allow. All are one pose.
    #[cfg(feature = "plan")]
    pub(crate) fn goal_variants(&self, start: &[f32], goal: &[f32]) -> Vec<Vec<f32>> {
        let base: Vec<f32> = (0..goal.len())
            .map(|j| self.nearest_turn(j, start[j], goal[j]))
            .collect();
        let mut variants = vec![base.clone()];
        let distance = |q: &[f32]| {
            q.iter()
                .zip(start)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
        };
        let mut flips = vec![];
        for j in (0..goal.len()).filter(|&j| !self.continuous[j]) {
            // The joint's other turns within its limits, nearest the start first.
            let mut others: Vec<f32> = self
                .turns_within(j, goal[j])
                .filter(|&v| v != base[j])
                .collect();
            others.sort_by(|a, b| (a - start[j]).abs().total_cmp(&(b - start[j]).abs()));
            for v in others {
                let mut q = base.clone();
                q[j] = v;
                flips.push(q);
            }
        }
        flips.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
        variants.extend(flips);
        variants
    }

    /// The squared joint-space distance from `start` to the first of
    /// [`Robot::goal_variants`]`(start, goal)`, the nearest, without building the others.
    #[cfg(feature = "plan")]
    pub(crate) fn nearest_turn_distance(&self, start: &[f32], goal: &[f32]) -> f32 {
        let nearest = (0..goal.len()).map(|j| self.nearest_turn(j, start[j], goal[j]));
        nearest.zip(start).map(|(a, b)| (a - b).powi(2)).sum()
    }

    /// Whether a search may join joint `j`'s values a whole turn apart: a continuous joint whose
    /// turn no routed stop fixes.
    #[cfg(feature = "plan")]
    pub(crate) fn wraps(&self, j: usize) -> bool {
        self.continuous[j] && self.turns[j]
    }

    /// Joint `j` at `goal` as the nearest of [`Robot::goal_variants`] has it: a continuous joint
    /// turned the short way ([`Robot::turn_toward`]), any other at the first of its whole turns
    /// within its limits nearest `start`, or as given where none is.
    #[cfg(feature = "plan")]
    fn nearest_turn(&self, j: usize, start: f32, goal: f32) -> f32 {
        if self.wraps(j) {
            return turned_toward(start, goal);
        }
        let mut nearest = None::<f32>;
        for v in self.turns_within(j, goal) {
            if nearest.is_none_or(|n| (v - start).abs() < (n - start).abs()) {
                nearest = Some(v);
            }
        }
        nearest.unwrap_or(goal)
    }

    /// Joint `j`'s value `goal` and, for a joint that turns, its turns two either way, those
    /// within its limits.
    #[cfg(feature = "plan")]
    fn turns_within(&self, j: usize, goal: f32) -> impl Iterator<Item = f32> {
        let (lower, upper) = (self.lower[j], self.upper[j]);
        let most = if self.turns[j] { 2 } else { 0 };
        (-most..=most)
            .map(move |k| goal + k as f32 * std::f32::consts::TAU)
            .filter(move |v| (lower..=upper).contains(v))
    }

    pub(crate) fn check_hand(&self, hand: Hand, what: impl std::fmt::Display) -> error::Result<()> {
        ensure_input!(hand.0 < self.hands(), "{what}{hand} of {}", self.hands());
        Ok(())
    }

    /// A batch's starts with each joint within `RobotOptions::limit_tolerance` past a limit
    /// clamped onto it, keeping the original batch when none change: what every call that takes a
    /// start plans from. A start farther out is an input error naming the joint, its value and its
    /// limits.
    #[cfg(feature = "plan")]
    pub(crate) fn correct_starts<'a, T: Clone>(
        &self,
        items: &'a [T],
        what: &str,
        start: impl Fn(&T) -> &[f32],
        start_mut: impl Fn(&mut T) -> &mut [f32],
    ) -> error::Result<Cow<'a, [T]>> {
        let mut corrected = Cow::Borrowed(items);
        for (i, item) in items.iter().enumerate() {
            self.correct_position(
                start(item),
                format_args!("{what} {i}: a start"),
                |j, value| {
                    start_mut(&mut corrected.to_mut()[i])[j] = value;
                },
            )?;
        }
        Ok(corrected)
    }

    /// Checks a position in one pass, passing only joints that need correction to the caller.
    #[cfg(feature = "plan")]
    pub(crate) fn correct_position(
        &self,
        q: &[f32],
        what: impl std::fmt::Display,
        mut correct: impl FnMut(usize, f32),
    ) -> error::Result<()> {
        ensure_input!(
            q.len() == self.dof(),
            "{what} of {} joints, not {}",
            q.len(),
            self.dof()
        );
        let tolerance = self.limit_tolerance;
        for (j, &value) in q.iter().enumerate() {
            let [lower, upper] = self.bounds(j);
            if (lower..=upper).contains(&value) && value.is_finite() {
                continue;
            }
            let excess = (lower - value).max(value - upper);
            ensure_input!(
                value.is_finite() && excess <= tolerance,
                "{what} joint {j} ({}) at {value} leaves the joint limits \
                 [{lower}, {upper}] by more than {tolerance}",
                self.dof_names[j]
            );
            correct(j, value.clamp(lower, upper));
        }
        Ok(())
    }

    /// Whether every joint of `q` is within its [`Robot::bounds`]: any value of a continuous joint
    /// is.
    #[must_use]
    pub fn within(&self, q: &[f32]) -> bool {
        q.iter().enumerate().all(|(j, &v)| {
            let [lo, hi] = self.bounds(j);
            v >= lo && v <= hi
        })
    }

    /// Each joint's velocity limit (per second), with `RobotOptions::velocity_scale` applied.
    #[must_use]
    pub fn max_velocity(&self) -> &[f32] {
        &self.max_velocity
    }

    /// Each joint's acceleration limit, with `RobotOptions::acceleration_scale` applied.
    #[must_use]
    pub fn max_acceleration(&self) -> &[f32] {
        &self.max_acceleration
    }

    /// Each joint's jerk limit, with `RobotOptions::jerk_scale` applied.
    #[must_use]
    pub fn max_jerk(&self) -> &[f32] {
        &self.max_jerk
    }

    /// The configuration plans start from by default and IK's first seed starts at.
    #[must_use]
    pub fn default_q(&self) -> &[f32] {
        &self.default_q
    }

    /// The collision spheres in use, generated or as given.
    #[must_use]
    pub fn collision_model(&self) -> &CollisionModel {
        &self.collision_model
    }

    /// The number of hands: IK target frames (`RobotOptions::ee_links`).
    #[must_use]
    pub fn hands(&self) -> usize {
        self.ee_links.len()
    }

    /// World pose of hand `hand`'s IK target frame at configuration `q`.
    #[must_use]
    pub fn ee_pose(&self, q: &[f32], hand: Hand) -> Pose {
        self.pose_of(&self.fk(q), self.ee_links[hand.0])
    }

    /// An outer bound for hand `hand`'s IK targets. None for an absent hand, a chain with a
    /// prismatic or relockable joint, or fewer than two moving joints. The bound allows the
    /// full circle at every revolute joint, including joints with restricted travel.
    #[cfg(feature = "plan")]
    #[must_use]
    pub fn hand_reach(&self, hand: Hand) -> Option<crate::HandReach> {
        self.reach.get(hand.0).cloned().flatten()
    }

    /// [`Robot::hand_reach`], found from hand `hand`'s chain.
    #[cfg(feature = "plan")]
    fn chain_reach(&self, hand: usize) -> Option<crate::HandReach> {
        let mut path = Vec::new();
        let mut at = Some(self.ee_links[hand]);
        while let Some(i) = at {
            if self.locked.iter().any(|joint| joint.link == i) {
                return None;
            }
            path.push(&self.links[i]);
            at = self.links[i].parent;
        }
        crate::HandReach::of(path.into_iter().rev())
    }

    /// The name of hand `hand`'s IK frame: the link [`RobotOptions::ee_links`] names for it, with
    /// its part's prefix on a robot made of parts, as [`Robot::link_pose`] takes it.
    #[must_use]
    pub fn ee_link(&self, hand: Hand) -> &str {
        &self.links[self.ee_links[hand.0]].name
    }

    /// Names of the links on the way to hand `hand`'s IK frame that a joint of their own moves,
    /// root first, as [`Robot::link_pose`] takes them; [`Robot::hand_joints`] lists the joints that
    /// move them. The first is the link the root-most of those joints moves: an arm's shoulder
    /// where the arm stands on a fixed base, but a torso the hands share, or a mobile base, where
    /// a joint moves those.
    #[must_use]
    pub fn hand_chain(&self, hand: Hand) -> Vec<&str> {
        let chain = self.chain(self.ee_links[hand.0]);
        chain
            .map(|(link, _)| self.links[link].name.as_str())
            .collect()
    }

    /// The joints that move hand `hand`, root first: the actuated joints of its chain (a mimic
    /// joint counts as its leader).
    #[must_use]
    pub fn hand_joints(&self, hand: Hand) -> Vec<usize> {
        let mut joints = vec![];
        for (_, dof) in self.chain(self.ee_links[hand.0]) {
            if !joints.contains(&dof) {
                joints.push(dof);
            }
        }
        joints
    }

    /// Whether two hands share a joint, as the arms on a mobile base or a torso do: IK then
    /// solves their targets as one system.
    #[cfg(feature = "plan")]
    pub(crate) fn hands_share_joints(&self) -> bool {
        self.ee_links.iter().enumerate().any(|(h, &a)| {
            self.ee_links[h + 1..].iter().any(|&b| {
                self.chain(a)
                    .any(|(_, j)| self.chain(b).any(|(_, k)| k == j))
            })
        })
    }

    /// Names of the links of hand `hand`, for [`Touch`](crate::Touch): the first link at or
    /// above its frame that has collision spheres (the Panda's `panda_hand`, above its tool frame)
    /// and every link below that one, its fingers and any object it holds, with the fingers
    /// [`RobotOptions::finger_links`] names. Links, not bodies: an MJCF body whose joint sits off
    /// its origin, or that has several joints, loads as a link named `body/joint` for each such
    /// joint, without geometry, then the body's own; those names are no MuJoCo body's.
    #[must_use]
    pub fn hand_links(&self, hand: Hand) -> Vec<&str> {
        let below = self.below_hand(hand.0, /* with_palm */ true);
        let named = self.fingers[hand.0].iter().flatten();
        let links =
            (0..self.links.len()).filter(|i| below.contains(i) || named.clone().any(|f| f == i));
        links.map(|i| self.links[i].name.as_str()).collect()
    }

    /// Names of the links hand `hand` grips with: those [`RobotOptions::finger_links`] names for
    /// it, or else the links below the first of [`Robot::hand_links`] that have collision spheres,
    /// its fingers (and any object it holds) without its palm. Empty for a hand with none, such as
    /// a suction cup or a bare flange, whose frames below the palm are only frames.
    #[must_use]
    pub fn finger_links(&self, hand: Hand) -> Vec<&str> {
        let links = match &self.fingers[hand.0] {
            Some(named) => named.clone(),
            None => self.below_hand(hand.0, /* with_palm */ false),
        };
        links
            .into_iter()
            .map(|i| self.links[i].name.as_str())
            .collect()
    }

    fn below_hand(&self, hand: usize, with_palm: bool) -> Vec<usize> {
        let ancestors = |link: usize| std::iter::successors(Some(link), |&l| self.links[l].parent);
        let spheres = |link: usize| self.sphere_ranges[link][1] > 0;
        let frame = self.ee_links[hand];
        let palm = ancestors(frame).find(|&l| spheres(l)).unwrap_or(frame);
        (0..self.links.len())
            .filter(|&i| ancestors(i).any(|a| a == palm))
            .filter(|&i| with_palm || (i != palm && spheres(i)))
            .collect()
    }

    /// The joints other hands move and hand `hand` does not, sorted: they wait while it works.
    #[cfg(feature = "plan")]
    pub(crate) fn idle_joints(&self, hand: Hand) -> Vec<usize> {
        let mine = self.hand_joints(hand);
        let mut others: Vec<usize> = (0..self.hands())
            .map(Hand)
            .filter(|&h| h != hand)
            .flat_map(|h| self.hand_joints(h))
            .filter(|j| !mine.contains(j))
            .collect();
        others.sort_unstable();
        others.dedup();
        others
    }

    /// World pose of the named link at configuration `q`.
    #[must_use]
    pub fn link_pose(&self, q: &[f32], link: &str) -> Option<Pose> {
        let i = self.links.iter().position(|l| l.name == link)?;
        Some(self.pose_of(&self.fk(q), i))
    }

    /// How far hand `hand`'s spheres reach past its IK frame along the frame's z axis at the
    /// default configuration (meters): how much deeper than a grasp the fingertips go, as a
    /// shape's grasps take it ([`grasps`](crate::grasps)). Negative where every sphere stays
    /// short of the frame. Along z, as a hand's frame points out of the hand
    /// ([`RobotOptions::ee_links`]): for a frame whose fingers point another way
    /// ([`Qualification::finger_directions`]) it measures something else, such as a camera
    /// bracket's reach, until a frame turned to fit stands in ([`RobotOptions::frames`]).
    #[must_use]
    pub fn tip(&self, hand: Hand) -> f32 {
        self.hand_spheres(hand)
            .iter()
            .map(|sphere| sphere.center.z + sphere.radius)
            .fold(f32::NEG_INFINITY, f32::max)
    }

    /// How well the collision spheres fit the robot's geometry, link by link, how far each hand's
    /// reach past its frame, which way its fingers point in it, and the pairs of links never
    /// checked and why: what to check before planning with a new robot or a hand-tuned collision
    /// model ([`Qualification`]). Measured against the geometry spheres are fitted to
    /// ([`RobotOptions::spheres`]), with its seed; reads mesh files, so it takes about as long as
    /// fitting. With `pair_meshes`, also what the meshes of each ignored pair can do within the
    /// joint limits, but adjacent and attached pairs, which touch by design
    /// ([`IgnoredPair::meshes`](spheres::IgnoredPair::meshes)): seconds more for an arm, and longer
    /// for denser meshes and more pairs. A pair a model or a description lists that meets is
    /// information, not an error: their author may ignore it on purpose, as where the collision
    /// meshes overstate the links. An `Error::Load` where a mesh cannot be read.
    pub fn qualify(&self, pair_meshes: bool) -> error::Result<Qualification> {
        let path = self
            .parts
            .first()
            .map_or_else(|| Path::new(""), |p| p.path.as_path());
        let meshes_of = |link: &Link| {
            let meshes = link.shapes.iter().map(Shape::mesh);
            meshes
                .collect::<Result<Vec<TriMesh>>>()
                .map_err(|e| Error::load(path, e.context(format!("link '{}'", link.name))))
        };
        let mut links = vec![];
        for (i, link) in self.links.iter().enumerate() {
            let [first, count] = self.sphere_ranges[i];
            if count == 0 || link.shapes.is_empty() {
                continue;
            }
            let meshes = meshes_of(link)?;
            let own = &self.spheres[first as usize..(first + count) as usize];
            let spheres: Vec<[f32; 4]> = own
                .iter()
                .map(|s| [s.center.x, s.center.y, s.center.z, s.radius])
                .collect();
            let measured = spheres::measure(&link.name, &meshes, &spheres, &self.sphere_options);
            links.extend(measured.map(|measured| LinkQualification {
                tolerance: self.fitted_tolerances.get(&link.name).copied(),
                ..measured
            }));
        }
        let massless = self.links.iter().zip(&self.dynamics.links);
        let massless = massless.filter(|(link, mass)| match mass.resolved() {
            LinkMass::Given(inertial) => inertial.mass <= 0.0 && !link.shapes.is_empty(),
            LinkMass::Massless | LinkMass::Solids { .. } => !link.shapes.is_empty(),
            LinkMass::Unknown(_) => true,
        });
        Ok(Qualification {
            links,
            tips: (0..self.hands()).map(|h| self.tip(Hand(h))).collect(),
            finger_directions: (0..self.hands())
                .map(|h| self.finger_direction(Hand(h)))
                .collect(),
            massless: massless.map(|(link, _)| link.name.clone()).collect(),
            ignored: self.ignored_pairs(pair_meshes, meshes_of)?,
            budget: self.fitted_budget,
        })
    }

    /// Every pair the collision model ignores that names two of the robot's links, with why
    /// ([`Qualification::ignored`]), and with `pair_meshes`, what the meshes of each can do but
    /// those of adjacent links, attached objects and links without geometry (`meshes_of` reads a
    /// link's).
    fn ignored_pairs(
        &self,
        pair_meshes: bool,
        meshes_of: impl Fn(&Link) -> error::Result<Vec<TriMesh>>,
    ) -> error::Result<Vec<spheres::IgnoredPair>> {
        use spheres::IgnoreReason;

        let index = |name: &str| self.links.iter().position(|l| l.name == name);
        // Each link's nearest ancestor with geometry, as the fit pairs adjacent links.
        let solid = |l: usize| !self.links[l].shapes.is_empty();
        let ancestor = |l: usize| {
            let mut above = std::iter::successors(self.links[l].parent, |&p| self.links[p].parent);
            above.find(|&p| solid(p))
        };
        let adjacent = |a: usize, b: usize| {
            solid(a) && solid(b) && (ancestor(a) == Some(b) || ancestor(b) == Some(a))
        };
        let named = self.collision_model.ignored_pairs().into_iter();
        let mut ignored: Vec<spheres::IgnoredPair> = named
            .filter_map(|links| {
                let (a, b) = (index(&links[0])?, index(&links[1])?);
                let known = self.ignore_reasons.get(&links).cloned();
                let reason = match known {
                    Some(IgnoreReason::Attached) => IgnoreReason::Attached,
                    _ if adjacent(a, b) => IgnoreReason::Adjacent,
                    known => known.unwrap_or(IgnoreReason::Model),
                };
                Some(spheres::IgnoredPair {
                    reason,
                    links,
                    meshes: None,
                })
            })
            .collect();
        if !pair_meshes {
            return Ok(ignored);
        }
        // A link and its parent, or an object and what holds it, touch by design.
        let by_design = |p: &spheres::IgnoredPair| {
            matches!(p.reason, IgnoreReason::Adjacent | IgnoreReason::Attached)
        };
        let geometry = self
            .links
            .iter()
            .map(meshes_of)
            .collect::<error::Result<Vec<_>>>()?;
        // The pairs to measure, as link indices: those with geometry on both links.
        let solid = |name: &str| index(name).filter(|&l| !geometry[l].is_empty());
        let mut measured = vec![];
        let mut pairs = vec![];
        for (k, pair) in ignored.iter().enumerate().filter(|(_, p)| !by_design(p)) {
            if let (Some(a), Some(b)) = (solid(&pair.links[0]), solid(&pair.links[1])) {
                measured.push(k);
                pairs.push((a, b));
            }
        }
        let found = crate::pairs::measure(self, &geometry, &pairs, spheres::FIT_SEED);
        for (k, meshes) in measured.into_iter().zip(found) {
            ignored[k].meshes = Some(meshes);
        }
        Ok(ignored)
    }

    /// Hand `hand` as a parallel-jaw gripper ([`Gripper`]) with the widths, finger joints and
    /// friction a caller measured of it, for every call that grasps with it. Build it once; joint
    /// commands between closed and loaded interpolate linearly between the calibration's closed
    /// joints and the robot's locked ones ([`Gripper::locked_at`]). Its grasps are checked with the
    /// hand's spheres as they are now, so build it from the robot the device runs, after any
    /// [`attach`](Robot::attach) or [`relock`](Robot::relock).
    ///
    /// Whether its jaws slide ([`Gripper::sliding`]), as fingers that come in narrower
    /// ([`SurfaceGraspOptions::narrow`](crate::SurfaceGraspOptions::narrow)) need: the driving
    /// joints and their limits (including mimics), both jaws, and the hand spheres move as opposed
    /// jaws, each half the change in gap along the hand's y axis, over the stroke from the loaded
    /// joints to `closed`, and the closed gap is no wider than the smallest contact or preshape
    /// generated. That describes their modeled motion over this stroke; physical contact depends on
    /// the observed object and the gripper. Where the loaded gap and capacity differ by one
    /// floating-point step, the gripper's [`opening`](Gripper::opening) is the capacity, so
    /// generation, projection and commands share its exact representation. A calibration that
    /// contradicts itself or the model (a capacity past the loaded gap or not past the closed one,
    /// a joint the robot was not loaded with locked) is an `Error::Input`. A `closed` joint may be
    /// one the collision model was fitted with locked ([`CollisionModel::locked_joints`]): the
    /// calibration moves nothing, and grasps at the loaded opening keep the fingers there; a hold
    /// at another opening relocks them, which [`Robot::relock`] refuses for such a model.
    pub fn gripper(&self, hand: Hand, calibration: &GripperCalibration) -> error::Result<Gripper> {
        let GripperCalibration {
            loaded_gap,
            closed_gap,
            capacity,
            ref closed,
            friction,
        } = *calibration;
        let capacity = capacity.unwrap_or(loaded_gap);
        self.check_hand(hand, "the gripper hand argument names ")?;
        ensure_input!(
            loaded_gap.is_finite() && loaded_gap > closed_gap && closed_gap >= 0.0,
            "expected a loaded gap above the nonnegative closed gap, got {loaded_gap} and {closed_gap} m"
        );
        ensure_input!(
            capacity > 0.0 && capacity.is_finite(),
            "expected a finite positive grasp capacity, got {capacity} m"
        );
        let gap = if loaded_gap.to_bits().abs_diff(capacity.to_bits()) <= 1 {
            capacity
        } else {
            loaded_gap
        };
        ensure_input!(
            capacity <= gap,
            "grasp capacity {capacity} m exceeds the loaded gap {gap} m"
        );
        ensure_input!(
            capacity > closed_gap,
            "grasp capacity {capacity} m must exceed the closed gap {closed_gap} m"
        );
        ensure_input!(
            friction > 0.0 && friction.is_finite(),
            "expected a finite positive pad friction, got {friction}"
        );
        self.check_locks(closed)?;
        let mut joints: Vec<(String, [f32; 2])> = closed
            .iter()
            .filter_map(|(name, &value)| {
                let held = self.locked.iter().find(|l| l.joint == *name)?;
                (value != held.value).then(|| (name.clone(), [value, held.value]))
            })
            .collect();
        joints.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(Gripper {
            hand,
            opening: gap,
            closed_gap,
            capacity,
            friction,
            sliding: self.slides(hand, loaded_gap, capacity, closed_gap, closed),
            spheres: self.hand_spheres(hand),
            tip: self.tip(hand),
            joints,
        })
    }

    /// Whether hand `hand`'s jaws slide between `closed_gap` at the locks `closed` and
    /// `loaded_gap` as loaded, as [`Robot::gripper`] says.
    fn slides(
        &self,
        hand: Hand,
        loaded_gap: f32,
        capacity: f32,
        closed_gap: f32,
        closed: &HashMap<String, f32>,
    ) -> bool {
        if closed_gap > crate::gripper::smallest_gap(capacity) {
            return false;
        }
        let frame = &self.links[self.ee_links[hand.0]];
        let links = self.hand_links(hand);
        if self.links.iter().enumerate().any(|(i, link)| {
            self.sphere_ranges[i][1] > 0
                && links.contains(&link.name.as_str())
                && link.chain != frame.chain
        }) {
            return false;
        }
        // With only affine translations, agreement at both ends holds throughout the stroke.
        // A lock that carries the IK frame would also change the pose commanded to the arm.
        let ancestors = |i| std::iter::successors(Some(i), |&i: &usize| self.links[i].parent);
        let hand_links = self
            .links
            .iter()
            .enumerate()
            .filter(|(_, link)| links.contains(&link.name.as_str()));
        let moving_hand: HashSet<_> = hand_links.flat_map(|(i, _)| ancestors(i)).collect();
        let fk = self.fk(&self.default_q);
        let into_hand = fk.rot[self.ee_links[hand.0]].transpose();
        let mut displacement = vec![Vec3::ZERO; self.links.len()];
        for link in &self.locked {
            let Some(&end) = closed.get(&link.joint) else {
                continue;
            };
            if end == link.value {
                continue;
            }
            let [lo, hi] = link.limits;
            let within = |q| (lo..=hi).contains(&link.curve.value(q));
            if !link.curve.is_linear() || !within(link.value) || !within(end) {
                return false;
            }
            if !moving_hand.contains(&link.link) {
                continue;
            }
            if !link.prismatic || ancestors(self.ee_links[hand.0]).any(|i| i == link.link) {
                return false;
            }
            let stroke = (end - link.value) * link.curve.0[1];
            displacement[link.link] = into_hand * (fk.rot[link.link] * link.axis) * stroke;
        }
        for (i, link) in self.links.iter().enumerate() {
            if let Some(parent) = link.parent {
                let carried = displacement[parent];
                displacement[i] += carried;
            }
        }
        let open = self.hand_spheres_by_link(hand, &fk);
        if !open.iter().any(|(_, s)| s.side < 0.0) || !open.iter().any(|(_, s)| s.side > 0.0) {
            return false;
        }
        // Compare displacement vectors directly. Subtracting world positions can lose a jaw's
        // entire transverse motion on a robot whose base is far from the origin.
        let travel = (loaded_gap - closed_gap) * 0.5;
        open.iter().all(|(link, sphere)| {
            let expected = Vec3::NEG_Y * (sphere.side * travel);
            expected.distance(displacement[*link]) <= travel * 1e-4
        })
    }

    /// Hand `hand`'s collision spheres at the default configuration, in its IK frame: its palm's
    /// and its fingers', as the locked joints hold them, and those of any object it holds
    /// ([`Robot::hand_links`]). Placed by a pose of the frame, they are the hand there, whatever
    /// the arm does: what a [`Gripper`]'s grasps hold the hand against ([`Gripper::spheres`]).
    #[must_use]
    pub fn hand_spheres(&self, hand: Hand) -> Vec<HandSphere> {
        self.hand_spheres_by_link(hand, &self.fk(&self.default_q))
            .into_iter()
            .map(|(_, sphere)| sphere)
            .collect()
    }

    fn hand_spheres_by_link(&self, hand: Hand, fk: &Fk) -> Vec<(usize, HandSphere)> {
        let frame = self.ee_links[hand.0];
        let (rot, pos) = (fk.rot[frame], fk.pos[frame]);
        let links = self.hand_links(hand);
        let fingers = self.finger_links(hand);
        let of = |link: usize| self.links[link].name.as_str();
        let hand_spheres = self.spheres.iter().filter(|s| links.contains(&of(s.link)));
        let mut spheres: Vec<(usize, HandSphere)> = hand_spheres
            .map(|s| {
                let center = fk.rot[s.link] * s.center + fk.pos[s.link] - pos;
                let sphere = HandSphere {
                    center: Vec3::new(
                        rot.x_axis.dot(center),
                        rot.y_axis.dot(center),
                        rot.z_axis.dot(center),
                    ),
                    radius: s.radius,
                    finger: fingers.contains(&of(s.link)),
                    side: 0.0,
                };
                (s.link, sphere)
            })
            .collect();
        // A finger stands to the side its spheres' middle does.
        let middles: Vec<f32> = spheres
            .iter()
            .map(|&(link, _)| {
                let its = spheres.iter().filter(|(other, _)| *other == link);
                let (sum, count) = its.fold((0.0, 0), |(sum, count), (_, sphere)| {
                    (sum + sphere.center.y, count + 1)
                });
                sum / count as f32
            })
            .collect();
        for ((_, sphere), middle) in spheres.iter_mut().zip(middles) {
            if sphere.finger && middle.abs() > SIDED {
                sphere.side = middle.signum();
            }
        }
        spheres
    }

    /// Every collision sphere at configuration `q`, in the robot's frame, as `[x, y, z, radius]`,
    /// link by link: what the world is checked against, to mask the robot out of a camera's view
    /// or draw it. Within a link of more than 64 spheres they come in the order of its clusters,
    /// not `collision_model()`'s: do not pair the two by index.
    #[must_use]
    pub fn spheres(&self, q: &[f32]) -> Vec<[f32; 4]> {
        let fk = self.fk(q);
        self.spheres
            .iter()
            .map(|s| {
                let c = fk.rot[s.link] * s.center + fk.pos[s.link];
                [c.x, c.y, c.z, s.radius]
            })
            .collect()
    }

    /// How far from the origin of its frame the robot reaches (meters): a bound on its collision
    /// spheres' farthest points over every configuration within the joint limits, to leave out
    /// what a camera sees beyond it. Joint by joint down each chain, the bound keeps a box that
    /// holds every place a joint's frame can be and how far a revolute joint above it can carry
    /// it: translations along fixed directions (a mobile base's) grow the box, and a turn carries
    /// what lies past it as far as it lies from the turning joint.
    #[must_use]
    pub fn reach(&self) -> f32 {
        let mut places: Vec<Reachable> = Vec::with_capacity(self.links.len());
        for link in &self.links {
            let above = link.parent.map_or(Reachable::ROOT, |p| places[p]);
            let joint = above.frame.mul(&link.origin);
            let at = above.place(joint.trans);
            places.push(match link.joint {
                JointKind::Fixed => Reachable {
                    frame: joint,
                    ..above
                },
                JointKind::Revolute { .. } => Reachable { turn: None, ..at },
                JointKind::Prismatic { dof, axis, curve } => {
                    let (lo, hi) = (self.lower[dof], self.upper[dof]);
                    let (least, most) = (0..=PRISMATIC_SAMPLES)
                        .map(|k| curve.value(lo + (hi - lo) * k as f32 / PRISMATIC_SAMPLES as f32))
                        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| {
                            (a.min(v), b.max(v))
                        });
                    match at.turn {
                        Some(turn) => {
                            let turn = turn * joint.rot;
                            let ends = [turn * axis * least, turn * axis * most];
                            Reachable {
                                lo: at.lo + ends[0].min(ends[1]),
                                hi: at.hi + ends[0].max(ends[1]),
                                turn: Some(turn),
                                ..at
                            }
                        }
                        None => Reachable {
                            carried: at.carried + least.abs().max(most.abs()),
                            ..at
                        },
                    }
                }
            });
        }
        self.spheres
            .iter()
            .map(|s| {
                let place = places[s.link];
                let at = place.place(place.frame.rot * s.center + place.frame.trans);
                at.lo.abs().max(at.hi.abs()).length() + at.carried + s.radius
            })
            .fold(0.0, f32::max)
    }

    /// Why configuration `q` breaks `constraints`, if it does: the constraint, the bound and by how
    /// much, in words. Bounds below IK's precision count as [`crate::plan`] counts them, so this is
    /// the constraint test a plan's start and goals must pass. An `Error::Input` for constraints
    /// the robot can't keep, as `plan` refuses them, or a `q` without one finite value per joint.
    pub fn breach(
        &self,
        constraints: &[HandConstraint],
        q: &[f32],
    ) -> error::Result<Option<String>> {
        ensure_input!(
            q.len() == self.dof() && q.iter().all(|v| v.is_finite()),
            "a configuration needs {} finite values, got {q:?}",
            self.dof()
        );
        constraint::check(self, constraints, "the constraints")?;
        Ok(constraint::breach(self, constraints, q))
    }

    pub(crate) fn pose_of(&self, fk: &Fk, link: usize) -> Pose {
        Pose::new(fk.pos[link], Quat::from_mat3(&fk.rot[link]))
    }

    /// The moving joints at or above `link`, root first: (link index, actuated joint).
    #[inline]
    pub(crate) fn chain(&self, link: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.links[link].chain.iter().map(|&i| {
            let (dof, _) = self.links[i]
                .joint
                .actuation()
                .expect("chain links have moving joints");
            (i, dof)
        })
    }

    /// Hand `hand`'s linear and angular velocity at the configuration `fk` holds, with the joints
    /// moving at `dq`.
    pub(crate) fn hand_velocity(&self, fk: &Fk, hand: usize, dq: &[f32]) -> [Vec3; 2] {
        let ee = self.ee_links[hand];
        let (mut linear, mut angular) = (Vec3::ZERO, Vec3::ZERO);
        for (i, dof) in self.chain(ee) {
            let curve = &self.links[i]
                .joint
                .actuation()
                .expect("chain links have moving joints")
                .1;
            let rate = fk.rate(i, curve) * dq[dof];
            linear += rate * fk.dpoint(i, fk.pos[ee]);
            if !fk.slides[i] {
                angular += rate * fk.axis[i];
            }
        }
        [linear, angular]
    }

    /// Into `out`, per joint, hand `hand`'s linear and angular velocity per unit of that joint's
    /// velocity at the configuration `fk` holds: its Jacobian's columns.
    #[inline]
    pub(crate) fn hand_jacobian(&self, fk: &Fk, hand: usize, out: &mut [[Vec3; 2]]) {
        let ee = self.ee_links[hand];
        out.fill([Vec3::ZERO; 2]);
        for (i, dof) in self.chain(ee) {
            let curve = &self.links[i]
                .joint
                .actuation()
                .expect("chain links have moving joints")
                .1;
            let rate = fk.rate(i, curve);
            out[dof][0] += rate * fk.dpoint(i, fk.pos[ee]);
            if !fk.slides[i] {
                out[dof][1] += rate * fk.axis[i];
            }
        }
    }

    pub(crate) fn fk(&self, q: &[f32]) -> Fk {
        let mut fk = Fk::new(self.links.len());
        self.fk_into(q, &mut fk);
        fk
    }

    /// Forward kinematics for `links` (in topological parent-before-child order), assuming all
    /// ancestor links not in `links` already hold their transforms in `fk`.
    #[cfg(feature = "plan")]
    pub(crate) fn fk_subset(&self, q: &[f32], links: &[usize], fk: &mut Fk) {
        let (rot, pos, axes) = (&mut fk.rot[..], &mut fk.pos[..], &mut fk.axis[..]);
        let (slides, rates) = (&mut fk.slides[..], &mut fk.rate[..]);
        for &i in links {
            let link = &self.links[i];
            let (prot, ppos) = link
                .parent
                .map_or((Mat3::IDENTITY, Vec3::ZERO), |p| (rot[p], pos[p]));
            let jrot = prot * link.origin.rot;
            let jpos = prot * link.origin.trans + ppos;
            (rot[i], pos[i], axes[i], slides[i], rates[i]) = match link.joint {
                JointKind::Fixed => (jrot, jpos, Vec3::ZERO, false, 0.0),
                JointKind::Revolute { dof, axis, curve } => {
                    let (angle, rate) = curve.value_and_slope(q[dof]);
                    (
                        jrot * Mat3::from_axis_angle(axis, angle),
                        jpos,
                        jrot * axis,
                        false,
                        rate,
                    )
                }
                JointKind::Prismatic { dof, axis, curve } => {
                    let a = jrot * axis;
                    let (offset, rate) = curve.value_and_slope(q[dof]);
                    (jrot, jpos + a * offset, a, true, rate)
                }
            };
        }
    }

    /// Forward kinematics into `fk`, which must have one entry per link.
    // Hot in the CPU backend's inner loops: `#[inline]` keeps it inlinable whichever codegen unit
    // the caller lands in (a 20% swing on the CPU benchmark otherwise).
    #[inline]
    pub(crate) fn fk_into(&self, q: &[f32], fk: &mut Fk) {
        let (rot, pos, axes) = (&mut fk.rot[..], &mut fk.pos[..], &mut fk.axis[..]);
        let (slides, rates) = (&mut fk.slides[..], &mut fk.rate[..]);
        for (i, link) in self.links.iter().enumerate() {
            let (prot, ppos) = link
                .parent
                .map_or((Mat3::IDENTITY, Vec3::ZERO), |p| (rot[p], pos[p]));
            let jrot = prot * link.origin.rot;
            let jpos = prot * link.origin.trans + ppos;
            (rot[i], pos[i], axes[i], slides[i], rates[i]) = match link.joint {
                JointKind::Fixed => (jrot, jpos, Vec3::ZERO, false, 0.0),
                JointKind::Revolute { dof, axis, curve } => {
                    let (angle, rate) = curve.value_and_slope(q[dof]);
                    (
                        jrot * Mat3::from_axis_angle(axis, angle),
                        jpos,
                        jrot * axis,
                        false,
                        rate,
                    )
                }
                JointKind::Prismatic { dof, axis, curve } => {
                    let a = jrot * axis;
                    let (offset, rate) = curve.value_and_slope(q[dof]);
                    (jrot, jpos + a * offset, a, true, rate)
                }
            };
        }
    }
}

/// Whether `value`, given for a joint that follows another, is where that one has it, to
/// rounding.
fn follows_at(value: f32, at: f32) -> bool {
    (value - at).abs() <= 8.0 * f32::EPSILON * value.abs().max(at.abs()).max(1.0)
}

/// `desc` with each frame `o` names as a hand's ([`RobotOptions::ee_links`]) made a link fixed
/// where the frame is, unless a link has its name: none where no frame is named.
fn with_named_frames(desc: &RobotDescription, o: &RobotOptions) -> Option<RobotDescription> {
    let is_link = |name: &str| desc.links.iter().any(|l| l.name == name);
    let named = |f: &&FrameDesc| o.ee_links.contains(&f.name) && !is_link(&f.name);
    let mut frames = desc.frames.iter().filter(named).peekable();
    frames.peek()?;
    let mut out = desc.clone();
    for frame in frames {
        out.links.push(LinkDesc {
            name: frame.name.clone(),
            ..Default::default()
        });
        let joint = format!("{}_site", frame.name);
        out.joints.push(JointDesc::fixed(
            &joint,
            &frame.link,
            &frame.name,
            frame.origin,
        ));
    }
    Some(out)
}

/// `desc` with planar, ball and floating joints written as chains of prismatic and revolute joints
/// on massless links, so kinematics and both devices see only one-axis joints:
/// - planar: `<joint>_x` and `<joint>_y` slide in the plane (`_x` along the joint frame's x axis
///   projected into it), `<joint>_theta` turns about its normal;
/// - ball: `<joint>_rx`, `<joint>_ry`, `<joint>_rz` turn about the joint frame's axes in that order
///   (intrinsic x-y-z angles), which reach every rotation with `_ry` in [-π/2, π/2] and lose a
///   direction of motion (gimbal lock) at its ends;
/// - floating: `<joint>_x`, `<joint>_y`, `<joint>_z` slide along the joint frame's axes, then a
///   ball.
///
/// Translations get no limits here: they come from `RobotOptions::joint_limits`.
fn expand_compound_joints(desc: &RobotDescription) -> Result<RobotDescription> {
    use std::f32::consts::{FRAC_PI_2, PI};
    let mut out = RobotDescription {
        name: desc.name.clone(),
        links: desc.links.clone(),
        joints: vec![],
        loops: desc.loops.clone(),
        frames: desc.frames.clone(),
        ignore: desc.ignore.clone(),
    };
    for j in &desc.joints {
        let ball = |range: f32| {
            let r = if range.is_finite() && range > 0.0 {
                range.min(PI)
            } else {
                PI
            };
            [
                ("rx", Vec3::X, r),
                ("ry", Vec3::Y, r.min(FRAC_PI_2)),
                ("rz", Vec3::Z, r),
            ]
            .map(|(name, axis, r)| (name, JointType::Revolute, axis, -r, r))
        };
        let slide = |name, axis| (name, JointType::Prismatic, axis, f32::NAN, f32::NAN);
        let parts: Vec<(&str, JointType, Vec3, f32, f32)> = match j.kind {
            JointType::Planar => {
                // `_x` follows the joint frame's x axis, projected into the plane (y if x is
                // normal).
                let inplane = |v: Vec3| v - j.axis * j.axis.dot(v);
                let u = inplane(Vec3::X)
                    .try_normalize()
                    .unwrap_or_else(|| inplane(Vec3::Y).normalize());
                vec![
                    slide("x", u),
                    slide("y", j.axis.cross(u)),
                    ("theta", JointType::Continuous, j.axis, 0.0, 0.0),
                ]
            }
            JointType::Ball => ball(j.upper).to_vec(),
            JointType::Floating => [
                slide("x", Vec3::X),
                slide("y", Vec3::Y),
                slide("z", Vec3::Z),
            ]
            .into_iter()
            .chain(ball(PI))
            .collect(),
            JointType::Fixed
            | JointType::Revolute
            | JointType::Continuous
            | JointType::Prismatic => {
                out.joints.push(j.clone());
                continue;
            }
        };
        ensure!(
            j.mimic.is_none(),
            "{:?} joint '{}' cannot mimic another joint",
            j.kind,
            j.name
        );
        let mut parent = j.parent.clone();
        for (k, &(suffix, kind, axis, lower, upper)) in parts.iter().enumerate() {
            let name = format!("{}_{suffix}", j.name);
            let child = if k + 1 == parts.len() {
                j.child.clone()
            } else {
                format!("{}/{name}", j.child)
            };
            if child != j.child {
                out.links.push(LinkDesc {
                    name: child.clone(),
                    ..Default::default()
                });
            }
            let origin = if k == 0 {
                j.origin
            } else {
                Transform::IDENTITY
            };
            out.joints.push(JointDesc {
                name,
                kind,
                parent,
                child: child.clone(),
                origin,
                axis,
                lower,
                upper,
                ..j.clone()
            });
            parent = child;
        }
    }
    Ok(out)
}

/// The part of `range` (a leader's) over which `curve` stays within `limits` (a mimic's): exact for
/// linear curves; for others, the longest such stretch among 1,024 samples. `None` if there is
/// none.
fn within(curve: &Curve, range: (f32, f32), limits: (f32, f32)) -> Option<(f32, f32)> {
    if curve.is_linear() {
        let (m, off) = (curve.0[1], curve.0[0]);
        let (a, b) = ((limits.0 - off) / m, (limits.1 - off) / m);
        return Some((range.0.max(a.min(b)), range.1.min(a.max(b))));
    }
    const N: usize = 1024;
    let at = |k: usize| range.0 + (range.1 - range.0) * k as f32 / N as f32;
    let ok = |k: usize| (limits.0..=limits.1).contains(&curve.value(at(k)));
    let (mut best, mut start) = (None::<(usize, usize)>, None);
    for k in 0..=N {
        match (ok(k), start) {
            (true, None) => start = Some(k),
            (false, Some(s)) => {
                if best.is_none_or(|(a, b)| k - 1 - s > b - a) {
                    best = Some((s, k - 1));
                }
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start
        && best.is_none_or(|(a, b)| N - s > b - a)
    {
        best = Some((s, N));
    }
    best.map(|(a, b)| (at(a), at(b)))
}

/// The kinematic tree below the base link, with actuated joints numbered in breadth-first order.
fn kinematics(desc: &RobotDescription, o: &RobotOptions) -> Result<Robot> {
    use anyhow::Context;

    let expanded = expand_compound_joints(desc)?;
    let desc = &expanded;
    for (name, limits) in &o.joint_limits {
        ensure!(
            desc.joints.iter().any(|j| &j.name == name),
            "joint_limits names '{name}', which is not a joint of the robot"
        );
        if let Some([lo, hi]) = limits.position {
            ensure!(
                lo.is_finite() && hi.is_finite() && lo <= hi,
                "joint_limits gives '{name}' the range [{lo}, {hi}]"
            );
        }
        for (what, limit) in [
            ("velocity", limits.velocity),
            ("acceleration", limits.acceleration),
            ("jerk", limits.jerk),
        ] {
            if let Some(limit) = limit {
                ensure!(
                    limit.is_finite() && limit > 0.0,
                    "joint_limits gives '{name}' a {what} limit of {limit}"
                );
            }
        }
    }
    let given = |joint: &JointDesc| o.joint_limits.get(&joint.name).copied().unwrap_or_default();
    let joint_index: HashMap<&str, usize> = desc
        .joints
        .iter()
        .enumerate()
        .map(|(i, j)| (j.name.as_str(), i))
        .collect();
    let children: HashSet<&str> = desc.joints.iter().map(|j| j.child.as_str()).collect();
    let roots: Vec<&str> = desc
        .links
        .iter()
        .map(|l| l.name.as_str())
        .filter(|n| !children.contains(n))
        .collect();
    let base = match roots[..] {
        [root] => root.to_string(),
        _ => bail!(
            "the description has {} root links {roots:?}, where a robot has one",
            roots.len()
        ),
    };
    for (name, value) in &o.lock_joints {
        let j = joint_index
            .get(name.as_str())
            .with_context(|| format!("cannot lock unknown joint '{name}'"))?;
        ensure!(
            desc.joints[*j].kind != JointType::Fixed,
            "cannot lock fixed joint '{name}'"
        );
        ensure!(
            value.is_finite(),
            "cannot lock joint '{name}' at {value}, not a finite value"
        );
    }
    // Each moving joint resolved to the joint that drives it, and the curve from that joint's value
    // to its own.
    let driver = |start: usize| -> Result<(usize, Curve)> {
        let (mut j, mut curve) = (start, Curve::IDENTITY);
        for _ in 0..desc.joints.len() {
            let Some(mimic) = &desc.joints[j].mimic else {
                return Ok((j, curve));
            };
            let leader = *joint_index.get(mimic.joint.as_str()).with_context(|| {
                format!(
                    "joint '{}' mimics unknown joint '{}'",
                    desc.joints[j].name, mimic.joint
                )
            })?;
            curve = curve.after(&mimic.curve).with_context(|| {
                format!(
                    "joint '{}' follows its driver by a polynomial of degree above four",
                    desc.joints[start].name
                )
            })?;
            j = leader;
        }
        bail!(
            "mimic joints form a cycle through '{}'",
            desc.joints[start].name
        )
    };

    // A joint that follows another is locked through the one that leads it, and may be named
    // with it at the value that gives it.
    for (name, &value) in &o.lock_joints {
        let (leader, curve) = driver(joint_index[name.as_str()])?;
        let leading = &desc.joints[leader].name;
        if leading == name {
            continue;
        }
        let Some(&led) = o.lock_joints.get(leading) else {
            bail!("cannot lock joint '{name}' alone, which follows '{leading}': lock '{leading}'");
        };
        let at = curve.value(led);
        ensure!(
            follows_at(value, at),
            "cannot lock joint '{name}' at {value}: it follows '{leading}', which locked at {led} \
             has it at {at}; lock '{leading}' alone"
        );
    }

    // Breadth-first so parents precede children.
    let mut order = vec![];
    let mut queue = VecDeque::from([base.clone()]);
    let mut seen = HashSet::from([base.clone()]);
    while let Some(link) = queue.pop_front() {
        let children = desc
            .joints
            .iter()
            .enumerate()
            .filter(|(_, j)| j.parent == link);
        for (j, joint) in children {
            ensure!(
                seen.insert(joint.child.clone()),
                "link '{}' is reached twice; the description is not a tree",
                joint.child
            );
            order.push(j);
            queue.push_back(joint.child.clone());
        }
    }
    let moving = |j: usize| desc.joints[j].kind != JointType::Fixed;
    let mut dof_of: HashMap<usize, usize> = HashMap::new();
    let (mut dof_names, mut lower, mut upper, mut continuous) = (vec![], vec![], vec![], vec![]);
    let mut turns = vec![];
    let (mut max_velocity, mut max_acceleration, mut max_jerk) = (vec![], vec![], vec![]);
    let or_default = |v: f32, default: f32| if v.is_finite() { v } else { default };
    let actuated = order
        .iter()
        .filter(|&&j| moving(j) && desc.joints[j].mimic.is_none());
    for &j in actuated {
        let joint = &desc.joints[j];
        if o.lock_joints.contains_key(&joint.name) {
            continue;
        }
        dof_of.insert(j, dof_names.len());
        dof_names.push(joint.name.clone());
        let limits = given(joint);
        let (lo, hi) = match (limits.position, joint.kind) {
            (Some([lo, hi]), _) => (lo, hi),
            (None, JointType::Continuous) => (-std::f32::consts::PI, std::f32::consts::PI),
            (None, _) => (joint.lower, joint.upper),
        };
        continuous.push(joint.kind == JointType::Continuous && limits.position.is_none());
        turns.push(joint.kind != JointType::Prismatic);
        ensure!(
            lo.is_finite() && hi.is_finite(),
            "joint '{}' has no position limits; give them in RobotOptions::joint_limits",
            joint.name
        );
        lower.push(lo);
        upper.push(hi);
        max_velocity.push(
            limits
                .velocity
                .unwrap_or_else(|| or_default(joint.max_velocity, o.max_velocity)),
        );
        max_acceleration.push(
            limits
                .acceleration
                .unwrap_or_else(|| or_default(joint.max_acceleration, o.max_acceleration)),
        );
        max_jerk.push(
            limits
                .jerk
                .unwrap_or_else(|| or_default(joint.max_jerk, o.max_jerk)),
        );
    }
    ensure!(
        !dof_names.is_empty(),
        "the robot has no actuated joints to plan with"
    );

    let root = Link {
        name: base.clone(),
        parent: None,
        origin: Transform::IDENTITY,
        joint: JointKind::Fixed,
        chain: vec![],
        shapes: vec![],
    };
    let mut links = vec![root];
    let mut locked = vec![];
    let mut link_index: HashMap<String, usize> = HashMap::from([(base, 0)]);
    for &j in &order {
        let joint = &desc.joints[j];
        let parent = link_index[&joint.parent];
        let mut origin = joint.origin;
        let kind = if moving(j) {
            let (leader, curve) = driver(j)?;
            let prismatic = joint.kind == JointType::Prismatic;
            if let Some(&value) = o.lock_joints.get(&desc.joints[leader].name) {
                let held = LockedLink {
                    joint: desc.joints[leader].name.clone(),
                    own: joint.name.clone(),
                    link: links.len(),
                    origin,
                    axis: joint.axis,
                    prismatic,
                    value,
                    limits: given(joint).position.unwrap_or(match joint.kind {
                        JointType::Continuous => [f32::NEG_INFINITY, f32::INFINITY],
                        JointType::Fixed
                        | JointType::Revolute
                        | JointType::Prismatic
                        | JointType::Planar
                        | JointType::Ball
                        | JointType::Floating => [joint.lower, joint.upper],
                    }),
                    curve,
                };
                origin = held.origin(value);
                locked.push(held);
                JointKind::Fixed
            } else {
                let dof = *dof_of.get(&leader).with_context(|| {
                    format!(
                        "joint '{}' mimics '{}', which is not below the base link",
                        joint.name, desc.joints[leader].name
                    )
                })?;
                if leader != j {
                    let limits = given(joint);
                    // The leader's range keeps the mimic joint within its own limits too.
                    if joint.kind != JointType::Continuous || limits.position.is_some() {
                        let own = limits
                            .position
                            .map_or((joint.lower, joint.upper), |[lo, hi]| (lo, hi));
                        (lower[dof], upper[dof]) = within(&curve, (lower[dof], upper[dof]), own)
                            .with_context(|| {
                                format!(
                                    "joint '{}' leaves its limits for every value of '{}'",
                                    joint.name, desc.joints[leader].name
                                )
                            })?;
                    }
                    // Its derivatives scale by the curve's steepest slope over the leader's range
                    // (exactly, for linear mimics; acceleration ignores the curvature term).
                    let steepest = (0..=64)
                        .map(|k| {
                            curve
                                .slope(lower[dof] + (upper[dof] - lower[dof]) * k as f32 / 64.0)
                                .abs()
                        })
                        .fold(0.0f32, f32::max);
                    max_velocity[dof] = max_velocity[dof]
                        .min(limits.velocity.unwrap_or(joint.max_velocity) / steepest);
                    max_acceleration[dof] = max_acceleration[dof]
                        .min(limits.acceleration.unwrap_or(joint.max_acceleration) / steepest);
                    max_jerk[dof] =
                        max_jerk[dof].min(limits.jerk.unwrap_or(joint.max_jerk) / steepest);
                }
                let axis = joint.axis;
                if prismatic {
                    JointKind::Prismatic { dof, axis, curve }
                } else {
                    JointKind::Revolute { dof, axis, curve }
                }
            }
        } else {
            JointKind::Fixed
        };
        let mut chain = links[parent].chain.clone();
        if kind.actuation().is_some() {
            chain.push(links.len());
        }
        link_index.insert(joint.child.clone(), links.len());
        links.push(Link {
            name: joint.child.clone(),
            parent: Some(parent),
            origin,
            joint: kind,
            chain,
            shapes: vec![],
        });
    }
    if let Some(dof) = (0..dof_names.len())
        .find(|&d| lower[d] > upper[d] || !(lower[d].is_finite() && upper[d].is_finite()))
    {
        bail!(
            "joint '{}' has an empty range once its mimic joints' limits apply",
            dof_names[dof]
        );
    }

    let ee_links = if o.ee_links.is_empty() {
        let mut depth = vec![0usize; links.len()];
        for i in 1..links.len() {
            let p = links[i].parent.expect("non-root links have parents");
            depth[i] = depth[p] + usize::from(links[i].joint.actuation().is_some());
        }
        vec![
            (0..links.len())
                .max_by_key(|&i| (depth[i], Reverse(i)))
                .expect("the base link"),
        ]
    } else {
        o.ee_links
            .iter()
            .map(|name| {
                link_index
                    .get(name)
                    .copied()
                    .with_context(|| format!("unknown ee_link '{name}'"))
            })
            .collect::<anyhow::Result<_>>()?
    };
    let mut fingers = vec![None; ee_links.len()];
    for (hand, named) in &o.finger_links {
        let at = ee_links
            .iter()
            .position(|&e| links[e].name == *hand)
            .with_context(|| {
                format!("finger_links names '{hand}', which is not a hand's ee_link")
            })?;
        let found = named
            .iter()
            .map(|name| {
                link_index
                    .get(name)
                    .copied()
                    .with_context(|| format!("unknown finger link '{name}' of hand '{hand}'"))
            })
            .collect::<anyhow::Result<Vec<usize>>>()?;
        fingers[at] = Some(found);
    }
    let mut unknown: Vec<&String> = (o.default_q.keys())
        .filter(|name| !dof_names.contains(name))
        .collect();
    unknown.sort();
    ensure!(
        unknown.is_empty(),
        "default_q names {unknown:?}, which the robot does not plan with: its joints are \
         {dof_names:?}"
    );
    let default_q = (0..dof_names.len())
        .map(|j| match o.default_q.get(&dof_names[j]) {
            Some(&q) => {
                // A continuous joint takes any angle, whatever turn its limits name.
                ensure!(
                    q.is_finite() && (continuous[j] || (lower[j]..=upper[j]).contains(&q)),
                    "default_q puts joint '{}' at {q} outside [{}, {}]",
                    dof_names[j],
                    lower[j],
                    upper[j]
                );
                Ok(q)
            }
            None if (lower[j]..=upper[j]).contains(&0.0) => Ok(0.0),
            None => Ok(0.5 * (lower[j] + upper[j])),
        })
        .collect::<Result<Vec<f32>>>()?;
    for (limits, scale, what) in [
        (&mut max_velocity, o.velocity_scale, "velocity_scale"),
        (
            &mut max_acceleration,
            o.acceleration_scale,
            "acceleration_scale",
        ),
        (&mut max_jerk, o.jerk_scale, "jerk_scale"),
    ] {
        ensure!(
            scale > 0.0 && scale <= 1.0,
            "RobotOptions::{what} must be in (0, 1], got {scale}"
        );
        for l in limits.iter_mut() {
            *l *= scale;
        }
    }
    Ok(Robot {
        name: desc.name.clone(),
        links,
        dof_names,
        lower,
        upper,
        continuous,
        turns,
        limit_tolerance: o.limit_tolerance,
        max_velocity,
        max_acceleration,
        max_jerk,
        spheres: vec![],
        self_pairs: vec![],
        self_link_pairs: vec![],
        link_bounds: vec![],
        sphere_ranges: vec![],
        link_clusters: vec![],
        cluster_ranges: vec![],
        has_clusters: false,
        ee_links,
        #[cfg(feature = "plan")]
        independent_arms: None,
        #[cfg(feature = "plan")]
        sweep_model: std::sync::OnceLock::new(),
        fingers,
        default_q,
        collision_model: CollisionModel::default(),
        sphere_options: o.spheres,
        fitted_tolerances: HashMap::new(),
        fitted_budget: None,
        ignore_reasons: BTreeMap::new(),
        attached: vec![],
        locked,
        parts: vec![],
        dynamics: dynamics::Model::default(),
        cached_dynamics: None,
        #[cfg(feature = "plan")]
        reach: vec![],
    })
}

/// Spheres for an attached object's `shapes`, in their frame: boxes and spheres covered directly,
/// other shapes fitted. One shape is covered in its own frame and its spheres placed by its pose,
/// so where it sits on its link does not change them.
pub(crate) fn object_spheres(
    shapes: &[Obstacle],
    o: &SphereOptions,
) -> error::Result<Vec<[f32; 4]>> {
    o.check().map_err(Error::Input)?;
    if let [shape] = shapes {
        let own = covered(std::slice::from_ref(&shape.placed(Pose::IDENTITY)), o)?;
        return Ok(placed_spheres(&own, shape.pose));
    }
    covered(shapes, o)
}

/// `spheres` (`[x, y, z, radius]`) moved from a frame into the one `pose` is given in.
pub(crate) fn placed_spheres(spheres: &[[f32; 4]], pose: Pose) -> Vec<[f32; 4]> {
    let rotation = world::unit(pose.rotation);
    let place = |s: &[f32; 4]| {
        let c = pose.position + rotation * Vec3::new(s[0], s[1], s[2]);
        [c.x, c.y, c.z, s[3]]
    };
    spheres.iter().map(place).collect()
}

/// The budget that chooses an object's direct cover where its options give none
/// ([`SphereOptions::budget`]): the 64 it has always had, which the robot's rule does not change.
const OBJECT_BUDGET: usize = 64;

/// [`object_spheres`] for `shapes` as they are placed: spheres that hold all of them and reach no
/// farther past them than the tolerance, however many that takes. Covered directly where the
/// budget has a cover within it, which holds them by construction, or by their surfaces' tiles
/// where those take fewer spheres or the budget has none: thin cylinders, capsules and balls
/// ([`spheres::cover_tiles`]). Of two covers that hold them within the tolerance the one of fewer
/// spheres is taken, so a bigger budget never costs more. Else fitted with no budget to points of
/// their surfaces no
/// farther apart than holding each with a margin holds the rest ([`spheres::surface_grid`]), from
/// candidates the samples' medial balls join, unless a direct cover within the tolerance takes no
/// more spheres than that fit. Under a limit on overhang the fit's spheres are held to it instead,
/// which leaves some of the shapes outside them. Attaching happens inside control processes: fit
/// on the caller's rayon pool if it has one, otherwise on the calling thread alone, never on the
/// global pool. (A one-thread pool on the calling thread would leave it registered with rayon for
/// good, and every parallel loop it started afterwards would run on that one thread.)
fn covered(shapes: &[Obstacle], o: &SphereOptions) -> error::Result<Vec<[f32; 4]>> {
    let budget = o.budget.unwrap_or(OBJECT_BUDGET);
    // A direct cover within the budget of no more spheres than the tiles, else the tiles.
    let tiles = spheres::cover_tiles(shapes, o);
    let direct = tiles
        .as_ref()
        .map_or(budget, |tiles| budget.min(tiles.len()));
    if let Some(covered) = spheres::cover_primitives(shapes, direct, o) {
        return Ok(covered);
    }
    if let Some(tiles) = tiles {
        return Ok(tiles);
    }
    // Every point of the shapes' surfaces lies within `apart` of a point of `surface`: spheres that
    // hold each of those with `apart` to spare hold all of it, and fitted within the tolerance less
    // that, reach no farther past it than the tolerance. A limit holds them back instead.
    let (surface, apart) = spheres::surface_grid(shapes, o.tolerance);
    let spare = if o.max_overhang.is_none() { apart } else { 0.0 };
    // Fitted to meshes that lie within half of that inside the shapes, so a sphere inside one
    // reaches every point of `surface` within the tolerance left.
    let mesh = |shape| attached_shape(shape)?.mesh_within(0.5 * apart);
    let meshes = shapes
        .iter()
        .map(|shape| mesh(shape).map_err(|e| input!("{e:#}")))
        .collect::<error::Result<Vec<TriMesh>>>()?;
    let links = [meshes];
    let parallel = rayon::current_thread_index().is_some();
    let unbounded = SphereOptions {
        tolerance: o.tolerance - spare,
        ..*o
    };
    let fitted = spheres::fit(
        &links,
        &[None],
        usize::MAX,
        &unbounded,
        parallel,
        Some(&surface),
    )
    .expect("a surface's cover has no budget to fall short of");
    let spared = |[x, y, z, radius]: [f32; 4]| [x, y, z, radius + spare];
    let fitted: Vec<[f32; 4]> = fitted.spheres.into_iter().flatten().map(spared).collect();
    // A direct cover within the tolerance of no more spheres than the fit's, as a disc's one layer.
    Ok(spheres::cover_primitives(shapes, fitted.len(), o).unwrap_or(fitted))
}

/// An attached object's shape, placed in its link's frame.
fn attached_shape(shape: &Obstacle) -> error::Result<Shape> {
    use crate::world::Shape as Solid;
    let (center, rotation) = (shape.pose.position, shape.pose.rotation);
    let placed = |center: Vec3, rotation: Quat, geometry: Geometry| Shape {
        origin: Transform {
            rot: world::frame(rotation),
            trans: center,
        },
        geometry,
    };
    Ok(match shape.shape {
        Solid::Cuboid { half_extents } => {
            placed(center, rotation, Geometry::Box { half: half_extents })
        }
        Solid::Sphere { radius } => placed(center, Quat::IDENTITY, Geometry::Sphere { radius }),
        Solid::Cylinder {
            radius,
            half_height,
        } => placed(
            center,
            rotation,
            Geometry::Cylinder {
                radius,
                half_length: half_height,
            },
        ),
        Solid::Capsule {
            radius,
            half_length,
        } => placed(
            center,
            rotation,
            Geometry::Capsule {
                radius,
                half_length,
            },
        ),
        Solid::Sdf { .. } => return Err(input!("attached objects cannot be distance grids")),
    })
}

/// A named frame fixed to a link, or to another frame, as an MJCF `<site>` is
/// ([`RobotOptions::frames`]): a hand's IK frame where the description has none that keeps the
/// convention [`RobotOptions::ee_links`] states, such as a tool frame turned so its z axis points
/// along the fingers.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    /// Its name, which no link and no other frame of the robot has.
    pub name: String,
    /// What it is fixed to: a link, a frame of the description (an MJCF `<site>`), or another of
    /// [`RobotOptions::frames`]. A name that is a link's and a site's means the link.
    pub parent: String,
    /// Its pose in its parent's frame.
    pub pose: Pose,
}

impl Frame {
    /// The frame `name` fixed to `parent` at `pose`.
    #[must_use]
    pub fn new(name: impl Into<String>, parent: impl Into<String>, pose: Pose) -> Self {
        Self {
            name: name.into(),
            parent: parent.into(),
            pose,
        }
    }
}

/// `desc` with `frames` among its own, each fixed to the link its parents lead to with the poses
/// between composed: an `Error::Input` naming a frame that has the name of a link or of another
/// frame, a pose that is not one, or parents that are no link or frame or lead back to it.
fn with_frames(mut desc: RobotDescription, frames: &[Frame]) -> error::Result<RobotDescription> {
    let is_link = |name: &str| desc.links.iter().any(|l| l.name == name);
    let its = |name: &str| desc.frames.iter().find(|f| f.name == name);
    for (k, frame) in frames.iter().enumerate() {
        let name = &frame.name;
        ensure_input!(
            !is_link(name),
            "frame '{name}' has the name of a link of the robot"
        );
        ensure_input!(
            its(name).is_none(),
            "frame '{name}' has the name of a frame of the description"
        );
        ensure_input!(
            frames[..k].iter().all(|f| f.name != *name),
            "two frames are named '{name}'"
        );
        frame.pose.check(format_args!("frame '{name}': its pose"))?;
    }
    let mut resolved = vec![];
    for frame in frames {
        // Up its parents to a link, or to a frame of the description, which is fixed to one.
        let (mut at, mut origin, mut seen) = (frame, Transform::IDENTITY, vec![&frame.name]);
        let (link, origin) = loop {
            let pose = Transform {
                rot: world::frame(at.pose.rotation),
                trans: at.pose.position,
            };
            origin = pose.mul(&origin);
            if is_link(&at.parent) {
                break (at.parent.clone(), origin);
            }
            if let Some(site) = its(&at.parent) {
                break (site.link.clone(), site.origin.mul(&origin));
            }
            let parent = frames.iter().find(|f| f.name == at.parent).ok_or_else(|| {
                input!(
                    "frame '{}': its parent '{}' is no link or frame of the robot",
                    frame.name,
                    at.parent
                )
            })?;
            ensure_input!(
                !seen.contains(&&parent.name),
                "frame '{}': its parents lead back to '{}'",
                frame.name,
                parent.name
            );
            seen.push(&parent.name);
            at = parent;
        };
        resolved.push(FrameDesc {
            name: frame.name.clone(),
            link,
            origin,
        });
    }
    desc.frames.extend(resolved);
    Ok(desc)
}

impl Robot {
    /// Which way hand `hand`'s fingers point in its IK frame
    /// ([`Qualification::finger_directions`]): from the origin of its palm, the first link at or
    /// above its frame with spheres, which is where the hand is fixed to the arm, to the middle of
    /// its finger links' spheres, each link weighed alike, at the default configuration. From the
    /// palm rather than the frame, which may lie between the pads at the fingers' middle; and not
    /// along the fingers' longest extent, which for fingers that stand wider apart than they are
    /// long is the way they open.
    fn finger_direction(&self, hand: Hand) -> Option<Vec3> {
        let fk = self.fk(&self.default_q);
        let frame = self.ee_links[hand.0];
        let has_spheres = |link: usize| self.sphere_ranges[link][1] > 0;
        let ancestors = |link: usize| std::iter::successors(Some(link), |&l| self.links[l].parent);
        let palm = ancestors(frame).find(|&l| has_spheres(l)).unwrap_or(frame);
        // The robot's own fingers: an object a hand holds points nowhere.
        let names = self.finger_links(hand);
        let own = self.links.len() - self.attached.len();
        let finger = |l: &usize| has_spheres(*l) && names.contains(&self.links[*l].name.as_str());
        let fingers = (0..own).filter(finger);
        let middles: Vec<Vec3> = fingers
            .map(|link| {
                let [first, count] = self.sphere_ranges[link];
                let spheres = &self.spheres[first as usize..(first + count) as usize];
                let centers = spheres
                    .iter()
                    .map(|s| fk.rot[link] * s.center + fk.pos[link]);
                let sum: Vec3 = centers.sum();
                sum / count as f32
            })
            .collect();
        if middles.is_empty() {
            return None;
        }
        let middle = middles.iter().sum::<Vec3>() / middles.len() as f32;
        (fk.rot[frame].transpose() * (middle - fk.pos[palm])).try_normalize()
    }
}

/// `v` turned by whole turns to lie within half a turn of `from`.
#[cfg(feature = "plan")]
fn turned_toward(from: f32, v: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    if from == v {
        // Turning by zero must preserve a held joint's exact angle.
        v
    } else {
        from + (v - from + PI).rem_euclid(TAU) - PI
    }
}

impl Robot {
    /// Rebuilds the cached rigid-body dynamics tree after loading, attaching, detaching, or
    /// relocking joints.
    fn refresh_dynamics(&mut self) {
        self.cached_dynamics = Dynamics::new(self, None).map(Arc::new);
    }

    /// Each joint's least and greatest torque (force, for a prismatic joint), N m or N: its
    /// description's or [`JointLimits::torque`]; infinite where there is none. A joint that
    /// others follow (mimics, a loop's passive joints) bears their torques too.
    #[must_use]
    pub fn torque_limits(&self) -> &[[f32; 2]] {
        &self.dynamics.torque
    }

    /// Writes the torques (forces, for prismatic joints) that move the robot through `state`'s
    /// position at its velocities and accelerations, under the gravity of
    /// [`RobotOptions::torque`], into `out`: its inverse dynamics by the recursive Newton-Euler
    /// algorithm, with each joint's armature. Reuses the prebuilt rigid-body tree and a
    /// thread-local workspace so steady-state calls in a fixed-rate control loop make no heap
    /// allocations. An `Error::Input` where the robot was loaded without torque limits, or
    /// `state` or `out` does not match the robot's joints.
    pub fn torque_into(&self, state: &JointState, out: &mut [f32]) -> error::Result<()> {
        let n = self.dof();
        ensure_input!(
            [&state.position, &state.velocity, &state.acceleration]
                .iter()
                .all(|v| v.len() == n),
            "a state needs {n} positions, velocities and accelerations"
        );
        ensure_input!(
            out.len() == n,
            "torque output has {} entries, expected {n}",
            out.len()
        );
        let dynamics = self.cached_dynamics.as_deref().ok_or_else(|| {
            input!("the robot was loaded without torque limits: set RobotOptions::torque")
        })?;
        thread_local! {
            static WORKSPACE: RefCell<dynamics::InverseWorkspace> =
                RefCell::new(dynamics::InverseWorkspace::default());
        }
        WORKSPACE.with(|cell| {
            let mut ws = cell.borrow_mut();
            dynamics.inverse(
                self,
                &state.position,
                &state.velocity,
                &state.acceleration,
                &mut ws,
                out,
            );
        });
        Ok(())
    }

    /// The torques (forces, for prismatic joints) that move the robot through `state`'s
    /// position at its velocities and accelerations, under the gravity of
    /// [`RobotOptions::torque`]: its inverse dynamics, by the recursive Newton-Euler algorithm,
    /// with each joint's armature. An `Error::Input` where the robot was loaded without torque
    /// limits, or the state's sizes are not the robot's joints.
    pub fn torque(&self, state: &JointState) -> error::Result<Vec<f32>> {
        let mut out = vec![0.0; self.dof()];
        self.torque_into(state, &mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    #[test]
    fn self_collision_pairs_skip_same_and_ignored_links() {
        let options = RobotOptions {
            ee_links: vec!["ee_link".into()],
            ..fixtures::panda_options()
        };
        let robot = Robot::load(fixtures::PANDA, &options).unwrap();
        assert_eq!(robot.spheres.len(), 61);
        let link = |name: &str| robot.links.iter().position(|l| l.name == name).unwrap();
        let pairs_between = |a: usize, b: usize| {
            robot
                .self_pairs
                .iter()
                .filter(|&&[x, y]| {
                    let (lx, ly) = (
                        robot.spheres[x as usize].link,
                        robot.spheres[y as usize].link,
                    );
                    (lx, ly) == (a, b) || (lx, ly) == (b, a)
                })
                .count()
        };
        assert_eq!(pairs_between(link("panda_link1"), link("panda_link2")), 0);
        assert_eq!(
            pairs_between(link("panda_link0"), link("panda_link5")),
            2 * 13
        );
        assert!(
            robot
                .self_pairs
                .iter()
                .all(|&[a, b]| robot.spheres[a as usize].link != robot.spheres[b as usize].link)
        );
    }
}
