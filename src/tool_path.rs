//! Moving a hand along a set path: straight lines between poses and the shortest rotation between
//! their rotations, followed from a start configuration by inverse kinematics a few millimeters at
//! a time. Each path is a search (`edges`): one of the device's threads steps along the path,
//! fits a spline to its configurations and asks for the spline to be checked
//! for collision, cutting it back to where it collides. Where the hand holds an object with other
//! hands ([`Held::also`]), each step takes them along, kept at their grasps (`Partners`).

use std::f32::consts::PI;
use std::fmt;

use glam::{Mat3, Quat, Vec3};

use crate::cpu::{self, Reach, TaskRow};
use crate::device::{Contact, Device, Nearest, Worlds};
use crate::edges::{self, Deferred, EdgeQuery, Search};
use crate::error::{Result, ensure_input};
use crate::held::{self, Held};
use crate::ik::{HandResidual, IkOptions, Missing};
use crate::lanes::LANES;
use crate::robot::{Fk, Robot};
use crate::spline;
use crate::types::{Hand, Pose, WorldId};

/// Per-axis pose tolerances for [`ToolPath`] and [`HandPath`]: how far the tracked frame may
/// stray from each interpolated pose along the path.
///
/// An infinite component (`f32::INFINITY`, or `>= PI` for a rotation axis) leaves that axis
/// unconstrained:
/// - [`PoseTolerance::axis_aligned`] constrains position and the tool's z axis while letting the
///   hand spin freely about z (downward descent, sweep, insertion).
/// - [`PoseTolerance::position_only`] constrains position alone.
/// - Setting one rotation axis to `f32::INFINITY` constrains the direction of that axis to the
///   target's without gimbal lock or branch cuts at π; setting finite per-axis slack (e.g.
///   `rotation: Vec3::new(0.02, 0.02, 0.4)`) allows free motion inside the slack band while
///   keeping the pose within the tolerance everywhere along the spline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseTolerance {
    /// Allowed position error along each axis (meters: x, y, z). `f32::INFINITY` leaves an axis
    /// free.
    pub position: Vec3,
    /// Allowed rotation error about each axis of the target pose (radians: x, y, z).
    /// `f32::INFINITY` (or `>= PI`) leaves that axis free.
    pub rotation: Vec3,
    /// Whether `position` is measured along the world's axes (`true`) or the target pose's local
    /// axes (`false`, default).
    pub world_position: bool,
}

impl PoseTolerance {
    /// Per-axis tolerances in the target pose's frame.
    #[must_use]
    pub const fn new(position: Vec3, rotation: Vec3) -> Self {
        Self {
            position,
            rotation,
            world_position: false,
        }
    }

    /// Tight isotropic tolerances on all 6 DoF (meters and radians).
    #[must_use]
    pub const fn exact(position: f32, rotation: f32) -> Self {
        Self {
            position: Vec3::splat(position),
            rotation: Vec3::splat(rotation),
            world_position: false,
        }
    }

    /// Constrains position within `position` (meters) along all three axes and leaves orientation
    /// completely free.
    #[must_use]
    pub const fn position_only(position: f32) -> Self {
        Self {
            position: Vec3::splat(position),
            rotation: Vec3::INFINITY,
            world_position: false,
        }
    }

    /// Constrains position within `position` (meters) and the tool's z axis within `tilt`
    /// (radians) of the target's z axis, leaving spin about z completely free.
    #[must_use]
    pub const fn axis_aligned(position: f32, tilt: f32) -> Self {
        Self {
            position: Vec3::splat(position),
            rotation: Vec3::new(tilt, tilt, f32::INFINITY),
            world_position: false,
        }
    }

    /// Validates that every component is positive (finite or `+INFINITY`).
    pub(crate) fn check(&self, what: &str) -> Result<()> {
        let valid = |v: f32| !v.is_nan() && v > 0.0;
        ensure_input!(
            self.position.to_array().into_iter().all(valid)
                && self.rotation.to_array().into_iter().all(valid),
            "{what}: pose tolerances must be positive (or infinity), got position {} m, rotation {} rad",
            self.position,
            self.rotation
        );
        Ok(())
    }
}

/// Another hand's synchronized path in a multi-hand [`ToolPath`]: its waypoints run in lockstep
/// with the primary hand's, each waypoint `k` reached at the same phase as the primary hand's
/// waypoint `k`.
#[derive(Clone, Debug, PartialEq)]
pub struct HandPath {
    /// The hand (`RobotOptions::ee_links`).
    pub hand: Hand,
    /// Poses this hand passes through after its start, in the robot's frame; must have the same
    /// length as the primary [`ToolPath::waypoints`].
    pub waypoints: Vec<Pose>,
    /// Optional frame fixed in `hand`'s IK frame that `waypoints` target (in `hand`'s frame):
    /// `None` targets `hand`'s IK frame itself.
    pub tool_offset: Option<Pose>,
    /// Optional per-axis pose tolerances for this hand; `None` tracks all 6 DoF within
    /// [`ToolPathOptions::precision`] and [`ToolPathOptions::rotation_precision`].
    pub tolerance: Option<PoseTolerance>,
}

impl HandPath {
    /// Hand `hand` through `waypoints`, targeting its IK frame with full 6-DoF precision.
    #[must_use]
    pub fn new(hand: Hand, waypoints: Vec<Pose>) -> Self {
        Self {
            hand,
            waypoints,
            tool_offset: None,
            tolerance: None,
        }
    }
}

/// A path for one or more hands to follow synchronously from a start configuration.
#[derive(Clone, Debug)]
pub struct ToolPath {
    /// The world in the batch: the first by default.
    pub world: WorldId,
    /// Where the robot starts; each hand's path starts at its tracked frame's pose there.
    pub start: Vec<f32>,
    /// The primary hand that follows `waypoints`. Only the joints that move it (and any hands in
    /// `also`, plus those that keep other hands on what it holds with them in `holding`) move.
    pub hand: Hand,
    /// Poses the primary hand (or its `tool_offset` frame) passes through after its start, in the
    /// robot's frame.
    pub waypoints: Vec<Pose>,
    /// Additional hands that follow independent synchronized paths at the same time as `hand`,
    /// waypoint by waypoint, in a single collision-checked full-robot trajectory. Hands that
    /// share joints solve as one coupled damped-least-squares system; independent arms solve
    /// simultaneously in the same configuration and are checked against each other and the world.
    pub also: Vec<HandPath>,
    /// Joints that stay where `start` has them along the whole path, as an arm that holds an
    /// object another hand reaches for (`Robot::hand_joints` lists an arm's) where the two share
    /// joints. The hand follows the path with the joints left; where they cannot keep it on the
    /// path, its motion stops there.
    pub hold: Vec<usize>,
    /// An object a hand holds, as a pick leaves it: checked as part of the robot, as attaching it
    /// ([`Held::attachment`]) would check it. `None` holds nothing. Where `hand` holds it with
    /// other hands ([`Held::also`]), they move with it, the object rigid between them: `start`
    /// must have each at its grasp, to what a pin allows, and each keeps the place in `hand`'s
    /// frame it has there, at every step and along the motion within the path's precisions, on
    /// the joints of its own chain that `hand` does not move. The motion stops where one cannot
    /// keep up. A hand that does not hold it follows no path on joints that move one that does,
    /// unless the path holds them.
    pub holding: Option<Held>,
    /// Optional frame fixed in `hand`'s IK frame that `waypoints` target (in `hand`'s frame):
    /// `None` targets `hand`'s IK frame itself. Straight moves, turns, precisions and tolerances
    /// are tracked at this frame (for example, rotating about a held mug's spout keeps the spout
    /// fixed while the hand arcs around it).
    pub tool_offset: Option<Pose>,
    /// Optional per-axis pose tolerances for `hand`; `None` tracks all 6 DoF within
    /// [`ToolPathOptions::precision`] and [`ToolPathOptions::rotation_precision`].
    pub tolerance: Option<PoseTolerance>,
}

impl ToolPath {
    /// One hand from `start` through `waypoints` in the first world, holding nothing.
    #[must_use]
    pub fn new(start: impl Into<Vec<f32>>, hand: Hand, waypoints: Vec<Pose>) -> Self {
        Self {
            world: WorldId::default(),
            start: start.into(),
            hand,
            waypoints,
            also: vec![],
            hold: vec![],
            holding: None,
            tool_offset: None,
            tolerance: None,
        }
    }

    /// Follows `waypoints` directly on `held`'s object frame in the first world, holding `held`.
    #[must_use]
    pub fn for_held(start: impl Into<Vec<f32>>, held: Held, waypoints: Vec<Pose>) -> Self {
        Self::for_held_offset(start, held, Pose::IDENTITY, waypoints)
    }

    /// Follows `waypoints` directly on a feature at `in_object` (in `held`'s object frame, such
    /// as a mug's spout or a brush's tip) in the first world, holding `held`.
    #[must_use]
    pub fn for_held_offset(
        start: impl Into<Vec<f32>>,
        held: Held,
        in_object: Pose,
        waypoints: Vec<Pose>,
    ) -> Self {
        let hand = held.hand;
        let offset = held.offset_in_hand(in_object);
        Self {
            world: WorldId::default(),
            start: start.into(),
            hand,
            waypoints,
            also: vec![],
            hold: vec![],
            holding: Some(held),
            tool_offset: Some(offset),
            tolerance: None,
        }
    }
}

/// How [`follow`] tracks a path.
#[derive(Clone, Debug)]
pub struct ToolPathOptions {
    /// Largest start-position violation to clamp to a joint's limit, in radians (meters for
    /// prismatic joints): 0, strict. Must be finite and nonnegative. Larger violations are input
    /// errors; continuous joints are unchanged. The hand's path and collision checks start from
    /// the corrected configuration. It forgives joint limits, not contacts: a start against what a hand holds stops as [`ToolPathStop::Collision`],
    /// which says what to do.
    pub start_limit_tolerance: f32,
    /// Largest step of the hand between configurations (meters): 5 mm, at least 10 µm.
    pub step: f32,
    /// Largest turn of the hand between configurations (radians): 0.05, at least 1e-5.
    pub rotation_step: f32,
    /// Default position accuracy along the path, in meters (0.001). This also scales IK
    /// convergence. Set per-axis contact allowances on the tracked hand with `PoseTolerance`.
    pub precision: f32,
    /// Default orientation accuracy along the path, in radians (0.01). This also scales IK
    /// convergence. Give a hand intentional roll or yaw freedom with `PoseTolerance`.
    pub rotation_precision: f32,
    /// Joint-space spacing of collision checks, as [`RrtOptions::resolution`](crate::RrtOptions).
    pub resolution: f32,
    /// Damped-least-squares iterations per step at most: 30. Each configuration is held to a
    /// tenth of the precisions.
    pub iterations: u32,
}

impl Default for ToolPathOptions {
    fn default() -> Self {
        Self {
            start_limit_tolerance: 0.0,
            step: 0.005,
            rotation_step: 0.05,
            precision: 0.001,
            rotation_precision: 0.01,
            resolution: 1.0 / 32.0,
            iterations: 30,
        }
    }
}

/// The finest `step` and `rotation_step` [`follow`] takes (meters and radians): 10 µm, a tenth of
/// an arm's repeatability. A step near zero would split a path into unbounded poses.
const MIN_STEP: f32 = 1e-5;

/// What [`follow`] did with each path: one answer per path, in the order given
/// ([`ToolPathResult::get`]).
#[derive(Clone, Debug)]
pub struct ToolPathResult {
    /// Each path's answer, in order.
    pub(crate) followed: Vec<Followed>,
}

/// How far the hand followed one path ([`ToolPathResult::get`]).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Followed {
    /// The motion from the start to the last pose it reaches, as B-spline control points
    /// (`[points, dof]`, three equal at each end) for
    /// [`Trajectory::try_new`](crate::Trajectory::try_new). It stops only where it must to keep
    /// the precision, as at a sharp turn. Empty where it reaches nothing past the start.
    pub path: Vec<f32>,
    /// How much of the path the motion covers, from 0 to 1, in steps: each stretch between poses
    /// counts its length over `step` or its turn over `rotation_step`, whichever is more. A path
    /// that does not move the hand is covered, unless its start collides.
    pub fraction: f32,
    /// Why the motion stops short, where it does.
    pub stopped: Option<ToolPathStop>,
}

impl ToolPathResult {
    /// How many paths it answers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.followed.len()
    }

    /// Whether it answers none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.followed.is_empty()
    }

    /// Path `path`'s answer: how far the hand followed it. Panics past the last path, as indexing
    /// does.
    #[must_use]
    pub fn get(&self, path: usize) -> &Followed {
        &self.followed[path]
    }

    /// Each path's answer, in order.
    pub fn iter(&self) -> std::slice::Iter<'_, Followed> {
        self.followed.iter()
    }

    /// The results for `paths` paths in groups (`parts`, each with its paths' indices), as one.
    fn gather(paths: usize, parts: Vec<(Vec<usize>, Self)>) -> Self {
        let mut parts = parts;
        if parts.len() == 1 && parts[0].0.len() == paths {
            let (_, whole) = parts.remove(0);
            return whole;
        }
        let mut followed: Vec<Option<Followed>> = vec![None; paths];
        for (mine, part) in parts {
            for (i, answer) in mine.into_iter().zip(part.followed) {
                followed[i] = Some(answer);
            }
        }
        let each = followed
            .into_iter()
            .map(|f| f.expect("every path is in one group"));
        Self {
            followed: each.collect(),
        }
    }
}

/// Why a tool path's motion stops short.
#[derive(Clone, Debug, PartialEq)]
pub enum ToolPathStop {
    /// No configuration near the last one reaches this pose: it lies beyond the arm's reach or at
    /// joint limits the other joints cannot make up for, at a singularity the arm cannot step
    /// through, or where the joints a path holds ([`ToolPath::hold`]) leave too few to keep the
    /// hand on it; or another hand that holds the object with it ([`ToolPath::holding`]) cannot
    /// reach its place there.
    Unreachable {
        /// The target of the first hand outside its IK tolerances at the final attempt. For a
        /// task's IK at the grasp or release, that pose of the task's hand.
        at: Pose,
        /// Zero-based input waypoint the step was moving toward. Absent for task IK outside a path.
        waypoint: Option<usize>,
        /// Tracks in request order followed by any rigidly held partners, each measured where its
        /// own solve of the step left it ([`HandResidual`]): hands that share no joint are each
        /// solved for the step, from where it began, even after one misses, and hands that share
        /// one are solved together. The partners are solved one after another once every track
        /// reached its pose, up to the first that misses: one not solved stands where the step
        /// began. For a task's IK, each hand it targets, in hand order, each entry naming its
        /// hand (a handover's giver and taker, both hands of a pick by two), as
        /// [`IkFailure::Unreachable`](crate::IkFailure) gives them. What the errors of a hand
        /// under a [`PoseTolerance`] count is in [`HandResidual`]'s doc.
        hands: Vec<HandResidual>,
    },
    /// The hand's next step collides, or the start does: then the motion covers none of the path,
    /// as a plan from it fails with [`PlanFailure::StartCollides`](crate::PlanFailure). At the
    /// start, a link against what a hand holds ([`RobotPart::Held`](crate::RobotPart)) may be of a
    /// hand that has let go of it and backs off, or one that works on it: name that hand's links
    /// ([`Robot::hand_links`]) in the hold's [`Held::touch_links`], and they may touch it.
    Collision {
        /// The pose it stops before.
        at: Pose,
        /// What the hand's next step, or the start, collides with
        /// ([`Device::contacts`](crate::Device::contacts)), nearest first. In a task's stop
        /// ([`CandidateStop`](crate::CandidateStop)), what its configuration collides with at the
        /// step it stops at.
        contacts: Vec<Contact>,
    },
    /// Configurations reach the poses on either side of this one, but the joints would jump
    /// between them, as a wrist spins half a turn at a singularity: no motion between them keeps
    /// the hand within the precision of the path, or another hand that holds the object with it
    /// within that of its place.
    Jump {
        /// The pose it stops before.
        at: Pose,
    },
}

impl fmt::Display for ToolPathStop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ToolPathStop::Unreachable { hands, .. } => {
                write!(f, "the next pose is out of reach: {}", Missing(hands))
            }
            ToolPathStop::Collision { contacts, .. } if contacts.is_empty() => {
                write!(f, "going on would collide")
            }
            ToolPathStop::Collision { contacts, .. } => {
                write!(f, "going on would collide: {}", Nearest(contacts))
            }
            ToolPathStop::Jump { .. } => {
                write!(f, "the arm would have to jump between configurations")
            }
        }
    }
}

impl ToolPathStop {
    fn unreachable(waypoint: usize, hands: Vec<HandResidual>) -> Self {
        let missed = hands.iter().find(|hand| !hand.converged);
        let at = missed.unwrap_or(&hands[0]).target;
        Self::Unreachable {
            at,
            waypoint: Some(waypoint),
            hands,
        }
    }
}

/// Follows each path from its start as far as it goes ([`ToolPathResult`]), its steps checked for
/// collision in its world. Paths run in parallel on the device's threads. Paths that hold an object
/// ([`ToolPath::holding`]) run as a batch for each object and grasp, in parallel, on the device's
/// hardware; `device` must not hold one in that hand already.
pub fn follow(
    device: &Device,
    worlds: &Worlds,
    paths: &[ToolPath],
    o: &ToolPathOptions,
) -> Result<ToolPathResult> {
    let robot = device.robot();
    let corrected = robot.correct_starts(
        paths,
        o.start_limit_tolerance,
        "path",
        |p| &p.start,
        |p| &mut p.start,
    )?;
    let paths = corrected.as_ref();
    check(robot, worlds, paths, o)?;
    let holds: Vec<Option<&Held>> = paths.iter().map(|p| p.holding.as_ref()).collect();
    let parts = held::by_hold(device, &holds, |on, items| {
        followed(on, worlds, &held::subset(paths, items), o)
    })?;
    Ok(ToolPathResult::gather(paths.len(), parts))
}

impl ToolPathOptions {
    /// An `Error::Input` naming the first option [`follow`] cannot run with, as the call itself
    /// returns it: for a host to refuse options when they are set.
    pub fn check(&self) -> Result<()> {
        Robot::check_start_limit_tolerance(self.start_limit_tolerance)?;
        let steps = MIN_STEP..f32::INFINITY;
        ensure_input!(
            steps.contains(&self.step) && steps.contains(&self.rotation_step),
            "steps must be finite and at least {MIN_STEP}, got {} m and {} rad",
            self.step,
            self.rotation_step
        );
        ensure_input!(
            self.precision > 0.0 && self.rotation_precision > 0.0,
            "precisions must be positive, got {} m and {} rad",
            self.precision,
            self.rotation_precision
        );
        edges::check_resolution("the resolution", self.resolution)?;
        ensure_input!(self.iterations > 0, "the IK needs at least one iteration");
        Ok(())
    }
}

/// Whether `paths` and `o` can be followed by `robot` in `worlds`.
fn check(robot: &Robot, worlds: &Worlds, paths: &[ToolPath], o: &ToolPathOptions) -> Result<()> {
    let n = robot.dof();
    o.check()?;
    for (i, p) in paths.iter().enumerate() {
        ensure_input!(
            p.start.len() == n,
            "path {i}: a start of {} joints, not {n}",
            p.start.len()
        );
        ensure_input!(
            robot.within(&p.start),
            "path {i}: the start {:?} leaves the joint limits",
            p.start
        );
        ensure_input!(
            p.hand.0 < robot.hands(),
            "path {i}: hand {} of {}",
            p.hand.0,
            robot.hands()
        );
        ensure_input!(
            p.world.0 < worlds.len(),
            "path {i}: world {} of {}",
            p.world.0,
            worlds.len()
        );
        ensure_input!(!p.waypoints.is_empty(), "path {i} has no waypoints");
        if let Some(&j) = p.hold.iter().find(|&&j| j >= n) {
            return Err(crate::error::input!(
                "path {i}: holds joint {j} of a robot with {n}"
            ));
        }
        ensure_input!(
            p.start.iter().all(|v| v.is_finite()),
            "path {i} start is not finite"
        );
        if let Some(pose) = p.waypoints.iter().find(|w| !w.is_unit()) {
            return Err(crate::error::input!(
                "path {i}: waypoint must be finite with a unit rotation, got {pose:?}"
            ));
        }
        if let Some(off) = &p.tool_offset {
            ensure_input!(
                off.is_unit(),
                "path {i}: tool_offset must be finite with a unit rotation, got {off:?}"
            );
        }
        if let Some(tol) = &p.tolerance {
            tol.check(&format!("path {i}"))?;
        }
        for (k, hp) in p.also.iter().enumerate() {
            ensure_input!(
                hp.hand.0 < robot.hands(),
                "path {i}: also[{k}] names hand {} of {}",
                hp.hand.0,
                robot.hands()
            );
            ensure_input!(
                hp.hand != p.hand && p.also[..k].iter().all(|other| other.hand != hp.hand),
                "path {i}: also[{k}] repeats hand {}",
                hp.hand.0
            );
            ensure_input!(
                hp.waypoints.len() == p.waypoints.len(),
                "path {i}: also[{k}] has {} waypoints, expected {} to match the primary hand",
                hp.waypoints.len(),
                p.waypoints.len()
            );
            if let Some(pose) = hp.waypoints.iter().find(|w| !w.is_unit()) {
                return Err(crate::error::input!(
                    "path {i}: also[{k}] waypoint must be finite with a unit rotation, got {pose:?}"
                ));
            }
            if let Some(off) = &hp.tool_offset {
                ensure_input!(
                    off.is_unit(),
                    "path {i}: also[{k}] tool_offset must be finite with a unit rotation, got {off:?}"
                );
            }
            if let Some(tol) = &hp.tolerance {
                tol.check(&format!("path {i}: also[{k}]"))?;
            }
        }
        if let Some(held) = &p.holding {
            held.check(robot, worlds, &format!("path {i}"))?;
            held.check_moved_by(robot, p.hand, &p.hold, &format!("path {i}"))?;
            for (k, hp) in p.also.iter().enumerate() {
                if !held.also.is_empty() && held.hands().any(|(h, _)| h == hp.hand) {
                    return Err(crate::error::input!(
                        "path {i}: also[{k}] names hand {}, which holds the object together with \
                         another hand (lead with one of the holding hands instead)",
                        hp.hand.0
                    ));
                }
                held.check_moved_by(robot, hp.hand, &p.hold, &format!("path {i}: also[{k}]"))?;
            }
            if let Some(off) = held.off_its_grasps(robot, &p.start) {
                return Err(crate::error::input!("path {i}: at the start, {off}"));
            }
        }
    }
    Ok(())
}

/// [`follow`] for `paths`, checked, holding what `device` holds. Plain single-hand paths run the
/// specialized fast path (`Follow<()>` or `Follow<Partners>`); paths with additional independent
/// hands (`also`), a custom `tool_offset` or partial-DoF `tolerance` run [`FollowGeneral`].
// The plain search is a twin of the general one, kept for speed: sent through `FollowGeneral`,
// plain paths covered what they cover here and the `tool_paths` example's moves and pours took 18%
// to 29% longer, `turns`' 7% to 18% and `tasks`' picks and places from none to 13%, on a Ryzen AI
// Max+ 395 and an M3 Max, at one codegen unit and at sixteen.
// `the_general_follower_follows_a_plain_path_as_the_plain_one_does` holds the two together.
pub(crate) fn followed(
    device: &Device,
    worlds: &Worlds,
    paths: &[ToolPath],
    o: &ToolPathOptions,
) -> Result<ToolPathResult> {
    let robot = device.robot();
    let is_general = |path: &ToolPath| {
        !path.also.is_empty() || path.tool_offset.is_some() || path.tolerance.is_some()
    };
    let together = |path: &ToolPath| {
        let held = path.holding.as_ref();
        held.is_some_and(|held| held.partners(path.hand).next().is_some())
    };
    if !paths.iter().any(is_general) {
        let with_others = |path| Partners::of(robot, path);
        if !paths.iter().any(together) {
            return searched(device, worlds, paths, o, |_| ());
        }
        if paths.iter().all(together) {
            return searched(device, worlds, paths, o, with_others);
        }
        let (holding, alone): (Vec<usize>, Vec<usize>) =
            (0..paths.len()).partition(|&i| together(&paths[i]));
        let lone = searched(device, worlds, &held::subset(paths, &alone), o, |_| ())?;
        let held = searched(
            device,
            worlds,
            &held::subset(paths, &holding),
            o,
            with_others,
        )?;
        let parts = vec![(alone, lone), (holding, held)];
        return Ok(ToolPathResult::gather(paths.len(), parts));
    }
    if paths.iter().all(is_general) {
        return searched_general(device, worlds, paths, o);
    }
    let (general, plain): (Vec<usize>, Vec<usize>) =
        (0..paths.len()).partition(|&i| is_general(&paths[i]));
    let plain_res = followed(device, worlds, &held::subset(paths, &plain), o)?;
    let general_res = searched_general(device, worlds, &held::subset(paths, &general), o)?;
    Ok(ToolPathResult::gather(
        paths.len(),
        vec![(plain, plain_res), (general, general_res)],
    ))
}

/// [`followed`] for paths of one kind, `others` giving each its search's.
fn searched<'a, O: Others>(
    device: &'a Device,
    worlds: &Worlds,
    paths: &'a [ToolPath],
    o: &'a ToolPathOptions,
    others: impl Fn(&'a ToolPath) -> O + Copy + Send,
) -> Result<ToolPathResult> {
    let robot = device.robot();
    let n = robot.dof();
    let mut searches: Vec<_> = paths
        .iter()
        .map(|path| Deferred::new(None, move || Follow::new(robot, path, o, others(path))))
        .collect();
    let mut running: Vec<&mut dyn Search> =
        searches.iter_mut().map(|s| s as &mut dyn Search).collect();
    device.search(worlds, &mut running, None)?;
    let mut result = ToolPathResult {
        followed: Vec::with_capacity(paths.len()),
    };
    // Each collided path's group of samples, checked whole: its first contacts are the collision's.
    let (mut collided, mut item_world, mut q) = (vec![], vec![], vec![]);
    for (i, search) in searches.into_iter().enumerate() {
        let done = search.into_inner();
        if matches!(done.stop, Some(ToolPathStop::Collision { .. })) {
            let samples = done.collided.len() / n;
            collided.push((i, item_world.len()..item_world.len() + samples));
            item_world.extend(std::iter::repeat_n(paths[i].world, samples));
            q.extend_from_slice(&done.collided);
        }
        result.followed.push(Followed {
            path: done.control,
            fraction: done.covered,
            stopped: done.stop,
        });
    }
    let mut contacts = device.contacts(worlds, &item_world, &q, 0.0)?;
    for (i, group) in collided {
        if let Some(first) = contacts[group].iter_mut().find(|c| !c.is_empty())
            && let Some(ToolPathStop::Collision {
                contacts: named, ..
            }) = &mut result.followed[i].stopped
        {
            *named = std::mem::take(first);
        }
    }
    Ok(result)
}

/// Halvings of a step, at most, before the joints' motion between configurations is called a jump:
/// the hand then strays from the path over less than a 256th of a step.
const MAX_SPLITS: u32 = 8;

/// Spline samples per span checked against the path's precision, ends excluded.
const PRECISION_SAMPLES: usize = 4;

/// The share of a step's motion, in precisions, below which its turn does not place a sample
/// along it, which saves an arccosine per sample of a step that only moves.
const TURN_SHARE: f32 = 1e-3;

/// The share of the precisions each configuration is held to by its IK.
const TOLERANCE: f32 = 0.1;

/// How far past a joint limit a control point may lie, for rounding: well inside the slack
/// `Trajectory::check` allows.
const LIMIT_SLACK: f32 = 1e-6;

/// Spline samples per span for its collision check, at least.
const CHECK_SAMPLES: usize = 4;

/// A pose along the path and how far along it lies, from 0 to 1.
#[derive(Clone, Copy, Debug)]
struct Point {
    position: Vec3,
    rotation: Quat,
    along: f32,
}

impl Point {
    fn at(pose: Pose, along: f32) -> Point {
        Point {
            position: pose.position,
            rotation: pose.rotation,
            along,
        }
    }

    fn between(a: &Point, b: &Point, t: f32) -> Point {
        Point {
            position: a.position.lerp(b.position, t),
            rotation: a.rotation.slerp(b.rotation, t),
            along: a.along + (b.along - a.along) * t,
        }
    }

    fn target(&self) -> (Vec3, Mat3) {
        (self.position, Mat3::from_quat(self.rotation))
    }

    fn pose(&self) -> Pose {
        Pose::new(self.position, self.rotation)
    }

    /// How far `pose` strays from the path between `self` and `to`, from the point of it `pose`
    /// is nearest and from the path's rotation there (meters, radians). Nearest weighs position
    /// and rotation each by its precision, so a step that mostly turns is placed by its turn.
    /// Pinned into each kind of search (`Others`), as [`points`] is: shared by two, x86 builds
    /// left them out of line of the search of one hand, which had them inline as their one caller.
    // Left to the compiler, with `points` and `()`'s `Others` too, 64 moves of 10 cm took 2% to 3%
    // longer on one thread of a Ryzen AI Max+ 395 at one codegen unit and paths of a bar two hands
    // hold 2%; at sixteen, and on an M3 Max, none.
    #[inline(always)]
    fn deviation(&self, to: &Point, pose: &Pose, o: &ToolPathOptions) -> [f32; 2] {
        let span = to.position - self.position;
        let turn = self.rotation.angle_between(to.rotation);
        // How far along the step `pose` lies by its position and by its turn, each weighed by
        // how many precisions the step moves it; a turn that weighs next to nothing is not read.
        let (moved, turned) = (
            span.length_squared() / (o.precision * o.precision),
            (turn / o.rotation_precision).powi(2),
        );
        let share = if moved + turned > 0.0 {
            turned / (moved + turned)
        } else {
            0.0
        };
        let along_span = if span.length_squared() > 1e-12 {
            (pose.position - self.position).dot(span) / span.length_squared()
        } else {
            0.0
        };
        let along_turn = if share > TURN_SHARE && turn > 1e-6 {
            self.rotation.angle_between(pose.rotation) / turn
        } else {
            along_span
        };
        let t = along_span + share * (along_turn - along_span);
        let on = Point::between(self, to, t.clamp(0.0, 1.0));
        [
            on.position.distance(pose.position),
            on.rotation.angle_between(pose.rotation),
        ]
    }
}

/// What a path's search does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    /// Step along the path.
    Steps,
    /// Fit the spline through the steps and ask for it to be checked.
    Spline,
    /// Wait for the spline's answer.
    Checking,
    /// Wait for the answer for the start alone, which a motion that reaches no pose past it has no
    /// spline to check with.
    Start,
    Done,
}

/// One path's search, with what it does for the other hands that hold its hand's object (`O`).
struct Follow<'a, O> {
    robot: &'a Robot,
    o: &'a ToolPathOptions,
    world: usize,
    hand: usize,
    n: usize,
    /// The path's poses a step apart, the start's first.
    points: Vec<Point>,
    path: &'a ToolPath,
    reach: Reach,
    /// Each step's IK, holding configurations to a tenth of the precisions.
    ik: IkOptions,
    /// With joints held ([`ToolPath::hold`]), the joints that may move: every other one.
    free: Option<Vec<bool>>,
    /// Each joint's range ([`Robot::bounds`]), which the spline's control points keep.
    bounds: Vec<[f32; 2]>,
    /// Configurations along the path (`[k, dof]`), the start's first, the point each reaches, and
    /// whether the spline stops there.
    q: Vec<f32>,
    reached: Vec<Point>,
    pinned: Vec<bool>,
    /// The spline's control points, and for each of its spans the configuration it starts from:
    /// it runs from there to the next.
    control: Vec<f32>,
    spans: Vec<usize>,
    /// Where each span's samples start in the last spline check, then the end's.
    starts: Vec<usize>,
    stop: Option<ToolPathStop>,
    /// Where the last collision that cut the motion back was found: the group of the spline's
    /// check samples (`[k, dof]`, at most `LANES`) that holds the first that collides, as the
    /// check answers in groups. Empty until one is.
    collided: Vec<f32>,
    stage: Stage,
    /// How much of the path the motion covers, once the search is done (`fraction`).
    covered: f32,
    /// Working memory, reused by every query: a configuration being stepped to and one between
    /// two, whether each control point lies past a joint limit, the poses still to reach before
    /// the next point, the pinned configurations, and the fit's solves.
    next: Vec<f32>,
    between: Vec<f32>,
    clipped: Vec<bool>,
    pending: Vec<(Point, u32)>,
    pins: Vec<usize>,
    rhs: Vec<f32>,
    scratch: Vec<f32>,
    solved: Vec<f32>,
    others: O,
    /// Whether a pose was reached by the retry within the joints' ranges ([`Follow::walk`]).
    retried: bool,
}

impl<'a, O: Others> Follow<'a, O> {
    fn new(robot: &'a Robot, path: &'a ToolPath, o: &'a ToolPathOptions, others: O) -> Self {
        let points = points(robot.ee_pose(&path.start, path.hand), &path.waypoints, o);
        Self {
            robot,
            o,
            world: path.world.0,
            hand: path.hand.0,
            n: robot.dof(),
            points,
            path,
            reach: Reach::new(robot),
            ik: IkOptions {
                iterations: o.iterations,
                position_tolerance: o.precision * TOLERANCE,
                rotation_tolerance: o.rotation_precision * TOLERANCE,
                ..IkOptions::default()
            },
            free: (!path.hold.is_empty())
                .then(|| (0..robot.dof()).map(|j| !path.hold.contains(&j)).collect()),
            bounds: (0..robot.dof()).map(|j| robot.bounds(j)).collect(),
            q: path.start.clone(),
            reached: vec![],
            pinned: vec![],
            control: vec![],
            spans: vec![],
            starts: vec![],
            stop: None,
            collided: Vec::with_capacity(LANES * robot.dof()),
            stage: Stage::Steps,
            covered: 0.0,
            next: path.start.clone(),
            between: vec![0.0; robot.dof()],
            clipped: vec![],
            pending: vec![],
            pins: vec![],
            rhs: vec![],
            scratch: vec![],
            solved: vec![],
            others,
            retried: false,
        }
    }

    /// Ends the search. It keeps what `follow` reads and frees the rest of its memory here, on the
    /// thread that allocated it: freed later by the caller, a batch's buffers all return to one
    /// thread, and glibc frees memory from another thread's arena slowly.
    fn finish(&mut self) {
        self.covered = self.fraction();
        trim_stationary_ends(&mut self.control, self.n);
        self.stage = Stage::Done;
        (self.points, self.reached, self.pending) = Default::default();
        (
            self.q,
            self.next,
            self.between,
            self.rhs,
            self.scratch,
            self.solved,
        ) = Default::default();
        (
            self.pinned,
            self.clipped,
            self.pins,
            self.spans,
            self.starts,
        ) = Default::default();
        self.bounds = vec![];
        self.free = None;
    }

    fn fraction(&self) -> f32 {
        if self.points.len() < 2 && self.stop.is_none() {
            return 1.0;
        }
        self.reached.last().map_or(0.0, |p| p.along)
    }

    /// Steps from the start along every point, halving a step where the joints' motion would take
    /// the hand off the path, until the path ends or a pose cannot be reached.
    fn walk(&mut self) {
        let n = self.n;
        self.reached.push(self.points[0]);
        self.pinned.push(true);
        for p in 1..self.points.len() {
            // Poses still to reach before this point is, the next one last, with how often their
            // step was halved.
            self.pending.clear();
            self.pending.push((self.points[p], 0));
            while let Some(&(to, splits)) = self.pending.last() {
                let k = self.reached.len() - 1;
                // Clamped steps first; where they fail with a step clamped, the pose again from
                // the same configuration, solved within the ranges. A path that has taken that
                // retry solves within them from then on: it has left the clamped steps' motion.
                let reached = if self.retried {
                    self.reaches(k, &to, /* within */ true)
                } else {
                    let clamped = self.reaches(k, &to, /* within */ false);
                    let retried = !clamped
                        && self.reach.clamped()
                        && self.reaches(k, &to, /* within */ true);
                    self.retried = retried;
                    clamped || retried
                };
                if !reached {
                    let fk = self.reach.last_fk();
                    let mut hands = vec![HandResidual::measured(
                        self.robot,
                        fk,
                        self.hand,
                        None,
                        to.pose(),
                        &self.ik,
                    )];
                    partner_residuals(
                        self.others.partners(),
                        self.robot,
                        fk,
                        self.hand,
                        &self.ik,
                        &mut hands,
                    );
                    let goals = &self.path.waypoints;
                    let waypoint = source_waypoint(goals.len(), p, |w| {
                        let start = if w == 0 {
                            self.points[0].pose()
                        } else {
                            goals[w - 1]
                        };
                        exact_steps(&start, &goals[w], self.o)
                    });
                    self.stop = Some(ToolPathStop::unreachable(waypoint, hands));
                    return;
                }
                let from = self.reached[k];
                let at = &self.q[k * n..(k + 1) * n];
                for ((b, a), z) in self.between.iter_mut().zip(at).zip(&self.next) {
                    *b = 0.5 * (a + z);
                }
                let halfway = Point::between(&from, &to, 0.5);
                let [position, rotation] =
                    self.reach
                        .error(self.robot, self.hand, &halfway.target(), &self.between);
                let on_path = position <= self.o.precision
                    && rotation <= self.o.rotation_precision
                    && self.others.kept(
                        self.robot,
                        &mut self.reach,
                        self.hand,
                        &self.between,
                        self.o,
                    );
                if on_path {
                    self.pending.pop();
                    self.q.extend_from_slice(&self.next);
                    self.reached.push(to);
                    self.pinned.push(false);
                } else if splits == MAX_SPLITS {
                    self.stop = Some(ToolPathStop::Jump { at: to.pose() });
                    return;
                } else {
                    let top = self.pending.len() - 1;
                    self.pending[top].1 = splits + 1;
                    self.pending.push((halfway, splits + 1));
                }
            }
        }
    }

    /// Steps configuration `k` on to `to` (into `next`), with the other hands that hold the object,
    /// their steps clamped to the joints' ranges or, `within`, solved within them
    /// ([`Reach::reach`]). Whether every hand got there.
    fn reaches(&mut self, k: usize, to: &Point, within: bool) -> bool {
        let n = self.n;
        self.next.copy_from_slice(&self.q[k * n..(k + 1) * n]);
        self.reach.clamped();
        self.reach.reach(
            self.robot,
            self.hand,
            &to.target(),
            &mut self.next,
            &self.ik,
            self.free.as_deref(),
            within,
        ) && self.others.reach(
            self.robot,
            &mut self.reach,
            self.hand,
            &mut self.next,
            &self.ik,
            within,
        )
    }

    /// Keeps the first `k` configurations, the next of which was found to collide.
    fn truncate(&mut self, k: usize) {
        self.stop = Some(ToolPathStop::Collision {
            at: self.reached[k].pose(),
            contacts: vec![],
        });
        self.q.truncate(k * self.n);
        self.reached.truncate(k);
        self.pinned.truncate(k);
        if let Some(last) = self.pinned.last_mut() {
            *last = true;
        }
    }

    /// Fits a bounded spline to the IK configurations, resting at the pinned ones.
    /// A span that strays from the requested path pins a nearby configuration and is refitted.
    fn fit(&mut self) {
        let n = self.n;
        if self.reached.len() == 2 {
            // One step: its middle as a configuration of its own, for a spline of seven points.
            for ((b, x), y) in self
                .between
                .iter_mut()
                .zip(&self.q[..n])
                .zip(&self.q[n..2 * n])
            {
                *b = 0.5 * (x + y);
            }
            let point = Point::between(&self.reached[0], &self.reached[1], 0.5);
            self.q.splice(n..n, self.between.iter().copied());
            self.reached.insert(1, point);
            self.pinned.insert(1, false);
        }
        pin_stationary_ends(&self.q, n, &mut self.pinned);
        loop {
            self.interpolate();
            match self.stray() {
                Some(k) => self.pinned[k] = true,
                None => return,
            }
        }
    }

    /// Control points through every configuration: between consecutive pinned ones `a` and `b`,
    /// `[a, a, a, P.., b, b, b]` with `P` solving `P[i-1] + 4 P[i] + P[i+1] = 6 q[i]` over the
    /// configurations between them (`P[-1] = a`, `P[r] = b`), so the spline passes through each.
    fn interpolate(&mut self) {
        let n = self.n;
        self.control.clear();
        self.spans.clear();
        for _ in 0..3 {
            self.control.extend_from_slice(&self.q[..n]);
        }
        self.pins.clear();
        let pinned = (0..self.reached.len()).filter(|&k| self.pinned[k]);
        self.pins.extend(pinned);
        for pair in self.pins.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let r = b - a - 1;
            self.solved.clear();
            self.solved.resize(r * n, 0.0);
            for j in 0..n {
                self.rhs.clear();
                let between = (a + 1..b).map(|k| 6.0 * self.q[k * n + j]);
                self.rhs.extend(between);
                if r > 0 {
                    self.rhs[0] -= self.q[a * n + j];
                    self.rhs[r - 1] -= self.q[b * n + j];
                }
                solve_one_four_one(&mut self.rhs, &mut self.scratch);
                for (i, x) in self.rhs.iter().enumerate() {
                    self.solved[i * n + j] = *x;
                }
            }
            // A held joint is the same in every configuration; the solve would round it.
            if let Some(free) = &self.free {
                let held = (0..n).filter(|&j| !free[j]);
                for j in held {
                    for i in 0..r {
                        self.solved[i * n + j] = self.q[j];
                    }
                }
            }
            self.control.extend_from_slice(&self.solved);
            for _ in 0..3 {
                self.control.extend_from_slice(&self.q[b * n..(b + 1) * n]);
            }
            // The stretch's `r + 3` spans: two on the way to the first configuration after `a`,
            // one from each configuration after that to the next, two on the way into `b`.
            if r == 0 {
                self.spans.extend([a; 3]);
            } else {
                self.spans.extend([a, a]);
                self.spans.extend(a + 1..b - 1);
                self.spans.extend([b - 1, b - 1]);
            }
        }
    }

    /// Bounds the controls, then finds a nearby free configuration to pin if a knot or span
    /// strays from the requested path.
    fn stray(&mut self) -> Option<usize> {
        let n = self.n;
        // Each control point checked once, then each span by its four.
        bound_controls(&mut self.control, &self.bounds, &mut self.clipped);
        bound_end_directions(&mut self.control, &self.q, n, &self.pins, &mut self.clipped);
        for (span, &k) in self.spans.iter().enumerate() {
            // A clipped control may shift the interpolated knot at the start of this step.
            let check_knot = span > 0
                && self.spans[span - 1] != k
                && self.clipped[span..span + 3].contains(&true);
            for s in usize::from(!check_knot)..PRECISION_SAMPLES {
                let u = s as f32 / PRECISION_SAMPLES as f32;
                spline::blend(&self.control, n, span, spline::basis(u), &mut self.between);
                let pose = self.reach.pose(self.robot, self.hand, &self.between);
                let [position, rotation] = if s == 0 {
                    [
                        self.reached[k].position.distance(pose.position),
                        self.reached[k].rotation.angle_between(pose.rotation),
                    ]
                } else {
                    self.reached[k].deviation(&self.reached[k + 1], &pose, self.o)
                };
                if position <= self.o.precision
                    && rotation <= self.o.rotation_precision
                    && self.others.kept(
                        self.robot,
                        &mut self.reach,
                        self.hand,
                        &self.between,
                        self.o,
                    )
                {
                    continue;
                }
                let ends = if u <= 0.5 { [k, k + 1] } else { [k + 1, k] };
                if let Some(pin) = ends.into_iter().find(|&e| !self.pinned[e]) {
                    return Some(pin);
                }
            }
        }
        None
    }
}

/// Nominal poses can all fit the tolerance at the start. Represent that constant motion
/// once. Every collision sample then maps to the start, while success retains the full
/// progress recorded by the IK walk.
fn fit_stationary(q: &[f32], n: usize, control: &mut Vec<f32>, spans: &mut Vec<usize>) -> bool {
    let first = &q[..n];
    if q[n..].chunks_exact(n).any(|p| p != first) {
        return false;
    }
    control.clear();
    for _ in 0..7 {
        control.extend_from_slice(first);
    }
    spans.clear();
    spans.resize(4, 0);
    true
}

/// Interpolating through the same endpoint twice can give the first moving span a tangent
/// pointing backwards. Keep exactly stationary endpoint steps at rest while fitting.
fn pin_stationary_ends(q: &[f32], n: usize, pinned: &mut [bool]) {
    let points = q.chunks_exact(n);
    for (point, pin) in points.clone().zip(pinned.iter_mut()).skip(1) {
        if point != &q[..n] {
            break;
        }
        *pin = true;
    }
    let last = &q[q.len() - n..];
    for (point, pin) in points.rev().zip(pinned.iter_mut().rev()).skip(1) {
        if point != last {
            break;
        }
        *pin = true;
    }
}

/// A span with four identical controls is constant. Only discard endpoint spans after
/// checking collisions so the reported fraction still refers to the original IK steps.
fn trim_stationary_ends(control: &mut Vec<f32>, n: usize) {
    let points = control.chunks_exact(n);
    if control.is_empty() {
        return;
    }
    let head = points
        .clone()
        .skip(3)
        .take_while(|&p| p == &control[..n])
        .count();
    if head + 3 == points.len() {
        control.truncate(7 * n);
        return;
    }
    let last = &control[control.len() - n..];
    let tail = points.rev().skip(3).take_while(|&p| p == last).count();
    control.truncate(control.len() - tail * n);
    control.drain(..head * n);
    // A single moving edge can leave just its two endpoint triples. Subdivision gives
    // the timing code at least seven controls without changing the checked motion.
    if control.len() == 6 * n {
        *control = spline::split(control, n);
    }
}

/// The first free control fixes the direction out of a rest. Where the first two
/// IK steps agree on a joint's direction, prevent that control from pointing behind
/// the endpoint. Read the other end in reverse for the direction into its rest.
fn bound_end_directions(
    control: &mut [f32],
    q: &[f32],
    n: usize,
    pins: &[usize],
    clipped: &mut [bool],
) {
    let mut first = 3;
    for pair in pins.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let free = b - a - 1;
        if free > 0 {
            for (c, anchor, near, far) in [
                (first, a, a + 1, a + 2),
                (first + free - 1, b, b - 1, b - 2),
            ] {
                for (j, value) in control[c * n..(c + 1) * n].iter_mut().enumerate() {
                    let (x, y, z) = (q[anchor * n + j], q[near * n + j], q[far * n + j]);
                    if (x <= y && y <= z && *value < x) || (x >= y && y >= z && *value > x) {
                        *value = x;
                        clipped[c] = true;
                    }
                }
            }
        }
        first += free + 3;
    }
}

/// A cubic B-spline stays in the convex hull of its controls. Keep each joint inside its
/// interval without making the other joints rest where that one reaches a limit.
fn bound_controls(control: &mut [f32], bounds: &[[f32; 2]], clipped: &mut Vec<bool>) {
    clipped.clear();
    for point in control.chunks_exact_mut(bounds.len()) {
        let mut changed = false;
        for (value, &[lo, hi]) in point.iter_mut().zip(bounds) {
            if *value < lo - LIMIT_SLACK || *value > hi + LIMIT_SLACK {
                *value = value.clamp(lo, hi);
                changed = true;
            }
        }
        clipped.push(changed);
    }
}

/// Progress of a spline sample along the chord between two IK configurations.
fn chord_fraction(from: &[f32], to: &[f32], sample: &[f32]) -> f32 {
    let (mut projection, mut length_sq) = (0.0, 0.0);
    for ((&a, &b), &x) in from.iter().zip(to).zip(sample) {
        let delta = b - a;
        projection += (x - a) * delta;
        length_sq += delta * delta;
    }
    if length_sq > 0.0 {
        (projection / length_sq).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Solves `x[i-1] + 4 x[i] + x[i+1] = d[i]` (`x[-1] = x[r] = 0`) for `x` in place of `d`, by
/// Thomas's algorithm; `scratch` is working memory. The system is diagonally dominant, so this is
/// stable.
fn solve_one_four_one(d: &mut [f32], scratch: &mut Vec<f32>) {
    let r = d.len();
    scratch.clear();
    scratch.resize(r, 0.0);
    // Forward: each row's multiplier on the next unknown, and its right-hand side, after
    // elimination.
    let mut c = 0.0;
    for i in 0..r {
        let m = 4.0 - c;
        c = 1.0 / m;
        scratch[i] = c;
        d[i] = (d[i] - if i > 0 { d[i - 1] } else { 0.0 }) / m;
    }
    for i in (0..r.saturating_sub(1)).rev() {
        d[i] -= scratch[i] * d[i + 1];
    }
}

fn exact_steps(a: &Pose, b: &Pose, o: &ToolPathOptions) -> f32 {
    let turn = a.rotation.angle_between(b.rotation) / o.rotation_step;
    (a.position.distance(b.position) / o.step).max(turn)
}

/// Recover an input waypoint only after a failure, counting the same steps as the path sampler.
/// The final waypoint needs no count, so single-waypoint requests return immediately.
fn source_waypoint(count: usize, point: usize, steps: impl Fn(usize) -> f32) -> usize {
    let mut end = 0;
    (0..count - 1)
        .find(|&w| {
            end += steps(w).ceil() as usize;
            point <= end
        })
        .unwrap_or(count - 1)
}

/// The path's poses a step apart, from `start` through each waypoint. A path that does not move the
/// hand is its start alone. Pinned, as [`Point::deviation`] says.
#[inline(always)]
fn points(start: Pose, waypoints: &[Pose], o: &ToolPathOptions) -> Vec<Point> {
    let poses: Vec<Pose> = std::iter::once(start)
        .chain(waypoints.iter().copied())
        .collect();
    let steps = |a: &Pose, b: &Pose| exact_steps(a, b, o);
    let total: f32 = poses.windows(2).map(|w| steps(&w[0], &w[1])).sum();
    let mut points = vec![Point::at(start, 0.0)];
    if total == 0.0 {
        return points;
    }
    let mut along = 0.0;
    for pair in poses.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let length = steps(&a, &b);
        if length == 0.0 {
            continue;
        }
        let from = Point::at(a, along / total);
        along += length;
        let to = Point::at(b, along / total);
        let count = length.ceil() as usize;
        points.extend((1..=count).map(|i| Point::between(&from, &to, i as f32 / count as f32)));
    }
    points
}

impl<O: Others> Search for Follow<'_, O> {
    fn request(&mut self, buffer: &mut Vec<f32>) -> Option<EdgeQuery> {
        if self.stage == Stage::Steps {
            if self.points.len() > 1 {
                self.walk();
            }
            // The motion rests wherever it ends, short of the path's end too.
            if let Some(last) = self.pinned.last_mut() {
                *last = true;
            }
            self.stage = Stage::Spline;
        }
        if self.stage != Stage::Spline {
            return None;
        }
        if self.reached.len() < 2 {
            self.control.clear();
            // A start the spline's check has not found colliding is checked as its samples are.
            if !matches!(self.stop, Some(ToolPathStop::Collision { .. })) {
                let mut samples = edges::reuse(buffer);
                samples.extend_from_slice(&self.q[..self.n]);
                self.stage = Stage::Start;
                return Some(EdgeQuery {
                    world: self.world,
                    edges: samples,
                    wanted: None,
                    spacing: 0.0,
                    keep: None,
                    region: None,
                });
            }
            self.finish();
            return None;
        }
        if !fit_stationary(&self.q, self.n, &mut self.control, &mut self.spans) {
            self.fit();
        }
        let mut samples = edges::reuse(buffer);
        spline::checked(
            &self.control,
            self.n,
            CHECK_SAMPLES,
            self.o.resolution,
            &mut samples,
            &mut self.starts,
        );
        self.stage = Stage::Checking;
        Some(EdgeQuery {
            world: self.world,
            edges: samples,
            wanted: None,
            spacing: 0.0,
            keep: None,
            region: None,
        })
    }

    fn answer(&mut self, answer: usize) {
        if self.stage == Stage::Start {
            if answer == 0 {
                self.collided.clear();
                self.collided.extend_from_slice(&self.q[..self.n]);
                self.stop = Some(ToolPathStop::Collision {
                    at: self.points[0].pose(),
                    contacts: vec![],
                });
            }
            self.finish();
            return;
        }
        let samples = *self.starts.last().expect("a spline has an end sample") + 1;
        if answer >= samples {
            self.finish();
            return;
        }
        // The span of a sample, and where along it the sample lies.
        let last = self.spans.len() - 1;
        let at = |sample: usize| {
            let span = self
                .starts
                .partition_point(|&s| s <= sample)
                .saturating_sub(1)
                .min(last);
            let (first, next) = (self.starts[span], self.starts[span + 1]);
            (span, (sample - first) as f32 / (next - first) as f32)
        };
        let n = self.n;
        self.collided.clear();
        for sample in answer..(answer + LANES).min(samples) {
            let (span, along) = at(sample);
            let row = self.collided.len();
            self.collided.resize(row + n, 0.0);
            let weights = spline::basis(along);
            spline::blend(&self.control, n, span, weights, &mut self.collided[row..]);
        }
        // The configurations before the span of the first sample that may collide.
        self.truncate(self.spans[at(answer).0] + 1);
        self.stage = Stage::Spline;
    }
}

/// What a path's search does for the other hands that hold its hand's object ([`Held::also`]):
/// nothing for a path whose hand holds alone or holds nothing (`()`), and [`Partners`] for the
/// rest. Each kind is compiled into a search of its own, so a path of one hand is followed by the
/// code that follows it without this.
// With every plain path followed as one whose hand others hold (`Partners`, none of them), 64
// moves of 10 cm and 64 pours took 1% to 3% longer on one thread and 5% to 13% on every thread of a
// Ryzen AI Max+ 395 and of an M3 Max, at one codegen unit and at sixteen.
trait Others: Send {
    fn partners(&self) -> &[Partner] {
        &[]
    }

    /// Steps `q`, which has hand `hand` where its path does, on to where each other hand keeps
    /// its grasp, `within` the joints' ranges as [`Reach::reach`] takes it. Whether each got
    /// there.
    fn reach(
        &self,
        robot: &Robot,
        reach: &mut Reach,
        hand: usize,
        q: &mut [f32],
        ik: &IkOptions,
        within: bool,
    ) -> bool;

    /// Whether each other hand keeps its grasp at `q`, within the path's precisions.
    fn kept(
        &self,
        robot: &Robot,
        reach: &mut Reach,
        hand: usize,
        q: &[f32],
        o: &ToolPathOptions,
    ) -> bool;
}

// Its methods pinned in line, as `Point::deviation` says.
impl Others for () {
    #[inline(always)]
    fn reach(
        &self,
        _: &Robot,
        _: &mut Reach,
        _: usize,
        _: &mut [f32],
        _: &IkOptions,
        _: bool,
    ) -> bool {
        true
    }

    #[inline(always)]
    fn kept(&self, _: &Robot, _: &mut Reach, _: usize, _: &[f32], _: &ToolPathOptions) -> bool {
        true
    }
}

/// The other hands that hold the object a path's hand holds.
struct Partners(Vec<Partner>);

/// One of them: its place in the path's hand's frame, as the start has it, and the joints it
/// keeps it on, those of its own chain that neither the path's hand nor a hand before it moves
/// and that the path does not hold.
struct Partner {
    hand: usize,
    place: Pose,
    moving: Vec<bool>,
}

impl Partners {
    fn of(robot: &Robot, path: &ToolPath) -> Self {
        let held = path.holding.as_ref();
        let holding = held.into_iter().flat_map(|held| held.partners(path.hand));
        let mut taken = robot.hand_joints(path.hand);
        taken.extend_from_slice(&path.hold);
        // Each keeps the place the start has it at, which is its grasp to what a pin allows
        // (`check`, or the IK that solved both hands there): held to its grasp as given, a start
        // a millimeter off would stray past the path's precision before its first step.
        let from = robot.ee_pose(&path.start, path.hand).inverse();
        let mut partners = vec![];
        for (hand, _) in holding {
            let place = from.mul_pose(robot.ee_pose(&path.start, hand));
            let own = robot.hand_joints(hand);
            let moving = (0..robot.dof())
                .map(|j| own.contains(&j) && !taken.contains(&j))
                .collect();
            taken.extend(own);
            partners.push(Partner {
                hand: hand.0,
                place,
                moving,
            });
        }
        Self(partners)
    }

    /// Where `partner` keeps its grasp with hand `hand` where `q` has it.
    fn target(
        robot: &Robot,
        reach: &mut Reach,
        hand: usize,
        partner: &Partner,
        q: &[f32],
    ) -> (Vec3, Mat3) {
        let there = reach.pose(robot, hand, q).mul_pose(partner.place);
        (there.position, Mat3::from_quat(there.rotation))
    }
}

fn partner_residuals(
    partners: &[Partner],
    robot: &Robot,
    fk: &Fk,
    hand: usize,
    ik: &IkOptions,
    hands: &mut Vec<HandResidual>,
) {
    if partners.is_empty() {
        return;
    }
    let primary = robot.pose_of(fk, robot.ee_links[hand]);
    for partner in partners {
        let target = primary.mul_pose(partner.place);
        hands.push(HandResidual::measured(
            robot,
            fk,
            partner.hand,
            None,
            target,
            ik,
        ));
    }
}

impl Others for Partners {
    fn partners(&self) -> &[Partner] {
        &self.0
    }

    fn reach(
        &self,
        robot: &Robot,
        reach: &mut Reach,
        hand: usize,
        q: &mut [f32],
        ik: &IkOptions,
        within: bool,
    ) -> bool {
        self.0.iter().all(|partner| {
            let target = Self::target(robot, reach, hand, partner, q);
            reach.reach(
                robot,
                partner.hand,
                &target,
                q,
                ik,
                Some(&partner.moving),
                within,
            )
        })
    }

    fn kept(
        &self,
        robot: &Robot,
        reach: &mut Reach,
        hand: usize,
        q: &[f32],
        o: &ToolPathOptions,
    ) -> bool {
        self.0.iter().all(|partner| {
            let target = Self::target(robot, reach, hand, partner, q);
            let [position, rotation] = reach.error(robot, partner.hand, &target, q);
            position <= o.precision && rotation <= o.rotation_precision
        })
    }
}

/// [`followed`] for paths with multiple independent hands (`also`), a custom `tool_offset` or
/// per-axis `tolerance`.
fn searched_general(
    device: &Device,
    worlds: &Worlds,
    paths: &[ToolPath],
    o: &ToolPathOptions,
) -> Result<ToolPathResult> {
    let robot = device.robot();
    let n = robot.dof();
    let mut searches: Vec<_> = paths
        .iter()
        .map(|path| Deferred::new(None, move || FollowGeneral::new(robot, path, o)))
        .collect();
    let mut running: Vec<&mut dyn Search> =
        searches.iter_mut().map(|s| s as &mut dyn Search).collect();
    device.search(worlds, &mut running, None)?;
    let mut result = ToolPathResult {
        followed: Vec::with_capacity(paths.len()),
    };
    let (mut collided, mut item_world, mut q) = (vec![], vec![], vec![]);
    for (i, search) in searches.into_iter().enumerate() {
        let done = search.into_inner();
        if matches!(done.stop, Some(ToolPathStop::Collision { .. })) {
            let samples = done.collided.len() / n;
            collided.push((i, item_world.len()..item_world.len() + samples));
            item_world.extend(std::iter::repeat_n(paths[i].world, samples));
            q.extend_from_slice(&done.collided);
        }
        result.followed.push(Followed {
            path: done.control,
            fraction: done.covered,
            stopped: done.stop,
        });
    }
    let mut contacts = device.contacts(worlds, &item_world, &q, 0.0)?;
    for (i, group) in collided {
        if let Some(first) = contacts[group].iter_mut().find(|c| !c.is_empty())
            && let Some(ToolPathStop::Collision {
                contacts: named, ..
            }) = &mut result.followed[i].stopped
        {
            *named = std::mem::take(first);
        }
    }
    Ok(result)
}

/// How an axis's tolerance splits into a free deadband and an IK convergence tolerance.
fn axis_band(tol: f32, default_tol: f32) -> (f32, f32) {
    if !tol.is_finite() {
        (f32::INFINITY, f32::INFINITY)
    } else if tol <= default_tol {
        (0.0, tol * TOLERANCE)
    } else {
        let deadband = (tol - default_tol).min(0.9 * tol);
        (deadband, default_tol * TOLERANCE)
    }
}

/// Signed distance past `[-deadband, deadband]`, or `0.0` inside it.
#[inline]
fn deadband_excess(err: f32, deadband: f32) -> f32 {
    if err > deadband {
        err - deadband
    } else if err < -deadband {
        err + deadband
    } else {
        0.0
    }
}

/// How rotation tolerances are decomposed so free or slack axes never hit gimbal lock or π cuts.
#[derive(Clone, Copy, Debug)]
enum RotMode {
    /// Orientation completely unconstrained.
    Free,
    /// One axis `free` unconstrained; the other two axes `(i, j)` align `axis[free]`.
    AxisAlign {
        free: usize,
        i: usize,
        j: usize,
        isotropic: bool,
    },
    /// All three axes bounded, with `slack` significantly looser than `(i, j)`: swing-twist about
    /// `slack`.
    SwingTwist {
        slack: usize,
        i: usize,
        j: usize,
        isotropic_swing: bool,
    },
    /// Only one axis `only` bounded; the other two free.
    SingleAxis { only: usize, i: usize, j: usize },
    /// All three axes bounded comparably via `rot_log(R_c^T R_t)`.
    Full,
}

/// Prepared per-axis tolerances for one tracked hand.
#[derive(Clone, Copy, Debug)]
struct ActiveTolerance {
    pos_tol: Vec3,
    pos_deadband: Vec3,
    pos_ik: Vec3,
    rot_tol: Vec3,
    rot_deadband: Vec3,
    rot_ik: Vec3,
    world_position: bool,
    rot_mode: RotMode,
}

impl ActiveTolerance {
    fn new(tol: Option<PoseTolerance>, o: &ToolPathOptions) -> Self {
        let raw = tol.unwrap_or_else(|| PoseTolerance::exact(o.precision, o.rotation_precision));
        let mut pos_deadband = Vec3::ZERO;
        let mut pos_ik = Vec3::ZERO;
        for a in 0..3 {
            let (db, ik) = axis_band(raw.position[a], o.precision);
            pos_deadband[a] = db;
            pos_ik[a] = ik;
        }
        let mut rot_tol = raw.rotation;
        let mut rot_deadband = Vec3::ZERO;
        let mut rot_ik = Vec3::ZERO;
        let mut free = [false; 3];
        for a in 0..3 {
            if !rot_tol[a].is_finite() || rot_tol[a] >= PI {
                rot_tol[a] = f32::INFINITY;
                rot_deadband[a] = f32::INFINITY;
                rot_ik[a] = f32::INFINITY;
                free[a] = true;
            } else {
                let (db, ik) = axis_band(rot_tol[a], o.rotation_precision);
                rot_deadband[a] = db;
                rot_ik[a] = ik;
            }
        }
        let n_free = free.iter().filter(|&&f| f).count();
        let rot_mode = match n_free {
            3 => RotMode::Free,
            1 => {
                let k = free.iter().position(|&f| f).expect("one free axis");
                let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                RotMode::AxisAlign {
                    free: k,
                    i,
                    j,
                    isotropic: (rot_tol[i] - rot_tol[j]).abs() < 1e-6,
                }
            }
            2 => {
                let k = free.iter().position(|&f| !f).expect("one bounded axis");
                let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                RotMode::SingleAxis { only: k, i, j }
            }
            _ => {
                // Use swing-twist when one axis has noticeably more slack than the other two.
                let k = (0..3)
                    .max_by(|&a, &b| rot_tol[a].total_cmp(&rot_tol[b]))
                    .expect("three axes");
                let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                if rot_deadband[k] > 0.0 && rot_tol[k] > 2.0 * rot_tol[i].max(rot_tol[j]) {
                    RotMode::SwingTwist {
                        slack: k,
                        i,
                        j,
                        isotropic_swing: (rot_tol[i] - rot_tol[j]).abs() < 1e-6,
                    }
                } else {
                    RotMode::Full
                }
            }
        };
        Self {
            pos_tol: raw.position,
            pos_deadband,
            pos_ik,
            rot_tol,
            rot_deadband,
            rot_ik,
            world_position: raw.world_position,
            rot_mode,
        }
    }

    /// Shortest world rotation vector bringing `R_c.col(k)` onto `R_t.col(k)`, its angle `alpha`,
    /// and the signed twist of `R_c` past `R_t` about `R_t.col(k)` after removing the swing.
    fn swing_twist(r_t: Mat3, r_c: Mat3, k: usize, i: usize, j: usize) -> (Vec3, f32, f32) {
        let (u, a) = (r_t.col(k), r_c.col(k));
        let cross = a.cross(u);
        let sin_a = cross.length();
        let cos_a = a.dot(u);
        let alpha = sin_a.atan2(cos_a);
        let (swing, q_swing) = if sin_a > 1e-6 {
            let axis = cross / sin_a;
            (axis * alpha, Quat::from_axis_angle(axis, alpha))
        } else if cos_a > 0.0 {
            (Vec3::ZERO, Quat::IDENTITY)
        } else {
            let axis = r_t.col(i);
            (axis * PI, Quat::from_axis_angle(axis, PI))
        };
        let aligned_i = q_swing * r_c.col(i);
        let twist = r_t.col(j).dot(aligned_i).atan2(r_t.col(i).dot(aligned_i));
        (swing, alpha, twist)
    }

    /// Appends a [`TaskRow`] for each constrained axis of tracked frame `(ee, p_c, r_c)` toward
    /// `(p_t, r_t)`, its deadband as its band (a swing past its cone: toward the cone's edge, band
    /// zero; inside it: a disk pair), and returns whether every constrained axis is within its IK
    /// tolerance.
    #[expect(
        clippy::too_many_arguments,
        reason = "tracked frame, target frame, rotation weight and output rows"
    )]
    fn build_rows(
        &self,
        ee: usize,
        p_c: Vec3,
        r_c: Mat3,
        p_t: Vec3,
        r_t: Mat3,
        rw: f32,
        rows: &mut Vec<TaskRow>,
    ) -> bool {
        let mut converged = true;
        // Position rows.
        let basis = if self.world_position {
            Mat3::IDENTITY
        } else {
            r_t
        };
        let dp = p_t - p_c;
        for a in 0..3 {
            if !self.pos_tol[a].is_finite() {
                continue;
            }
            let dir = basis.col(a);
            let e = dir.dot(dp);
            let db = self.pos_deadband[a];
            let excess = deadband_excess(e, db);
            if excess.abs() >= self.pos_ik[a] {
                converged = false;
            }
            rows.push(TaskRow {
                ee,
                point: p_c,
                direction: dir,
                residual: e,
                band: db,
                angular: false,
                disk: false,
            });
        }
        // Helper to push a 2-axis swing constraint along `r_t.col(i)` and `r_t.col(j)`.
        let push_swing = |swing: Vec3,
                          alpha: f32,
                          i: usize,
                          j: usize,
                          isotropic: bool,
                          converged: &mut bool,
                          rows: &mut Vec<TaskRow>| {
            if isotropic {
                let db = self.rot_deadband[i];
                let excess = (alpha - db).max(0.0);
                if excess >= self.rot_ik[i] {
                    *converged = false;
                }
                // Past the cone, toward its edge; inside, within it.
                let (vec, band) = if db == 0.0 {
                    (swing, 0.0)
                } else if excess > 0.0 {
                    (swing * (excess / alpha), 0.0)
                } else {
                    (swing, db * rw)
                };
                let residual = |axis: usize| r_t.col(axis).dot(vec) * rw;
                // Inside the cone the two rows bound the swing together, within a disk: each
                // alone within the band would let a diagonal step leave the cone.
                let disk = band > 0.0 && residual(i).abs() <= band && residual(j).abs() <= band;
                for (axis, disk) in [(i, disk), (j, false)] {
                    rows.push(TaskRow {
                        ee,
                        point: p_c,
                        direction: r_t.col(axis),
                        residual: residual(axis),
                        band,
                        angular: true,
                        disk,
                    });
                }
            } else {
                for axis in [i, j] {
                    let dir = r_t.col(axis);
                    let e = dir.dot(swing);
                    let db = self.rot_deadband[axis];
                    let excess = deadband_excess(e, db);
                    if excess.abs() >= self.rot_ik[axis] {
                        *converged = false;
                    }
                    rows.push(TaskRow {
                        ee,
                        point: p_c,
                        direction: dir,
                        residual: e * rw,
                        band: db * rw,
                        angular: true,
                        disk: false,
                    });
                }
            }
        };
        match self.rot_mode {
            RotMode::Free => {}
            RotMode::AxisAlign {
                free: k,
                i,
                j,
                isotropic,
            } => {
                let (swing, alpha, _) = Self::swing_twist(r_t, r_c, k, i, j);
                push_swing(swing, alpha, i, j, isotropic, &mut converged, rows);
            }
            RotMode::SwingTwist {
                slack: k,
                i,
                j,
                isotropic_swing,
            } => {
                let (swing, alpha, twist) = Self::swing_twist(r_t, r_c, k, i, j);
                push_swing(swing, alpha, i, j, isotropic_swing, &mut converged, rows);
                let e = -twist;
                let db = self.rot_deadband[k];
                let excess = deadband_excess(e, db);
                if excess.abs() >= self.rot_ik[k] {
                    converged = false;
                }
                rows.push(TaskRow {
                    ee,
                    point: p_c,
                    direction: r_t.col(k),
                    residual: e * rw,
                    band: db * rw,
                    angular: true,
                    disk: false,
                });
            }
            RotMode::SingleAxis { only: k, i, j } => {
                let (_, _, twist) = Self::swing_twist(r_t, r_c, k, i, j);
                let e = -twist;
                let db = self.rot_deadband[k];
                let excess = deadband_excess(e, db);
                if excess.abs() >= self.rot_ik[k] {
                    converged = false;
                }
                rows.push(TaskRow {
                    ee,
                    point: p_c,
                    direction: r_t.col(k),
                    residual: e * rw,
                    band: db * rw,
                    angular: true,
                    disk: false,
                });
            }
            RotMode::Full => {
                let (eo, _) = cpu::rot_log(r_c.transpose() * r_t);
                for a in 0..3 {
                    let e = eo[a];
                    let db = self.rot_deadband[a];
                    let excess = deadband_excess(e, db);
                    if excess.abs() >= self.rot_ik[a] {
                        converged = false;
                    }
                    rows.push(TaskRow {
                        ee,
                        point: p_c,
                        direction: r_t.col(a),
                        residual: e * rw,
                        band: db * rw,
                        angular: true,
                        disk: false,
                    });
                }
            }
        }
        converged
    }

    /// Whether `current` satisfies all constrained tolerances relative to `target`.
    fn within(&self, target: &(Vec3, Mat3), current: &Pose) -> bool {
        let (p_t, r_t) = *target;
        let basis = if self.world_position {
            Mat3::IDENTITY
        } else {
            r_t
        };
        let dp = p_t - current.position;
        for a in 0..3 {
            if self.pos_tol[a].is_finite() && basis.col(a).dot(dp).abs() > self.pos_tol[a] {
                return false;
            }
        }
        let r_c = Mat3::from_quat(current.rotation);
        let check_swing = |swing: Vec3, alpha: f32, i: usize, j: usize, isotropic: bool| {
            if isotropic {
                alpha <= self.rot_tol[i]
            } else {
                r_t.col(i).dot(swing).abs() <= self.rot_tol[i]
                    && r_t.col(j).dot(swing).abs() <= self.rot_tol[j]
            }
        };
        match self.rot_mode {
            RotMode::Free => true,
            RotMode::AxisAlign {
                free: k,
                i,
                j,
                isotropic,
            } => {
                let (swing, alpha, _) = Self::swing_twist(r_t, r_c, k, i, j);
                check_swing(swing, alpha, i, j, isotropic)
            }
            RotMode::SwingTwist {
                slack: k,
                i,
                j,
                isotropic_swing,
            } => {
                let (swing, alpha, twist) = Self::swing_twist(r_t, r_c, k, i, j);
                check_swing(swing, alpha, i, j, isotropic_swing) && twist.abs() <= self.rot_tol[k]
            }
            RotMode::SingleAxis { only: k, i, j } => {
                let (_, _, twist) = Self::swing_twist(r_t, r_c, k, i, j);
                twist.abs() <= self.rot_tol[k]
            }
            RotMode::Full => {
                let (eo, _) = cpu::rot_log(r_c.transpose() * r_t);
                (0..3).all(|a| eo[a].abs() <= self.rot_tol[a])
            }
        }
    }

    /// How many steps a stretch from `a` to `b` takes along this hand's constrained axes.
    fn steps(&self, a: &Pose, b: &Pose, o: &ToolPathOptions) -> f32 {
        let basis = if self.world_position {
            Mat3::IDENTITY
        } else {
            Mat3::from_quat(a.rotation)
        };
        let span = b.position - a.position;
        let mut pos_sq = 0.0;
        for axis in 0..3 {
            if self.pos_tol[axis].is_finite() {
                let d = basis.col(axis).dot(span);
                pos_sq += d * d;
            }
        }
        let pos_steps = pos_sq.sqrt() / o.step;
        let turn = match self.rot_mode {
            RotMode::Free => 0.0,
            RotMode::AxisAlign { free: k, .. } => {
                let axis = Vec3::AXES[k];
                (a.rotation * axis).angle_between(b.rotation * axis)
            }
            RotMode::SingleAxis { only: k, i, j } => Self::swing_twist(
                Mat3::from_quat(a.rotation),
                Mat3::from_quat(b.rotation),
                k,
                i,
                j,
            )
            .2
            .abs(),
            RotMode::SwingTwist { .. } | RotMode::Full => a.rotation.angle_between(b.rotation),
        };
        pos_steps.max(turn / o.rotation_step)
    }

    /// Whether `current` stays within this hand's tolerances of the segment from `from` to `to`.
    fn on_segment(&self, from: &Pose, to: &Pose, current: &Pose) -> bool {
        let basis = if self.world_position {
            Mat3::IDENTITY
        } else {
            Mat3::from_quat(from.rotation)
        };
        let span = to.position - from.position;
        let cur = current.position - from.position;
        let (mut num_p, mut den_p) = (0.0, 0.0);
        for a in 0..3 {
            if self.pos_tol[a].is_finite() {
                let w = 1.0 / (self.pos_tol[a] * self.pos_tol[a]);
                let ds = basis.col(a).dot(span);
                let dc = basis.col(a).dot(cur);
                num_p += w * ds * dc;
                den_p += w * ds * ds;
            }
        }
        let along_span = if den_p > 1e-12 { num_p / den_p } else { 0.0 };
        let (turned, along_turn) = match self.rot_mode {
            RotMode::Free => (0.0, along_span),
            RotMode::AxisAlign { free: k, i, j, .. } => {
                let axis = Vec3::AXES[k];
                let a0 = from.rotation * axis;
                let a1 = to.rotation * axis;
                let turn = a0.angle_between(a1);
                let tol = self.rot_tol[i].min(self.rot_tol[j]);
                let turned = (turn / tol).powi(2);
                let along = if turn > 1e-6 {
                    a0.angle_between(current.rotation * axis) / turn
                } else {
                    along_span
                };
                (turned, along)
            }
            RotMode::SingleAxis { only: k, i, j } => {
                let r0 = Mat3::from_quat(from.rotation);
                let (_, _, turn) = Self::swing_twist(r0, Mat3::from_quat(to.rotation), k, i, j);
                let (_, _, cur) = Self::swing_twist(r0, Mat3::from_quat(current.rotation), k, i, j);
                let tol = self.rot_tol[k];
                let turned = (turn / tol).powi(2);
                let along = if turn.abs() > 1e-6 {
                    cur / turn
                } else {
                    along_span
                };
                (turned, along)
            }
            RotMode::SwingTwist { slack: k, i, j, .. } => {
                let r0 = Mat3::from_quat(from.rotation);
                let (s_to, swing_turn, twist_turn) =
                    Self::swing_twist(r0, Mat3::from_quat(to.rotation), k, i, j);
                let (s_cur, _, twist_cur) =
                    Self::swing_twist(r0, Mat3::from_quat(current.rotation), k, i, j);
                let swing_tol = self.rot_tol[i].min(self.rot_tol[j]);
                let twist_tol = self.rot_tol[k];
                let w_swing = (swing_turn / swing_tol).powi(2);
                let w_twist = (twist_turn / twist_tol).powi(2);
                let turned = w_swing + w_twist;
                let along = if turned > 1e-12 {
                    let a_swing = if swing_turn > 1e-6 {
                        s_to.dot(s_cur) / (swing_turn * swing_turn)
                    } else {
                        along_span
                    };
                    let a_twist = if twist_turn.abs() > 1e-6 {
                        twist_cur / twist_turn
                    } else {
                        along_span
                    };
                    (w_swing * a_swing + w_twist * a_twist) / turned
                } else {
                    along_span
                };
                (turned, along)
            }
            RotMode::Full => {
                let turn = from.rotation.angle_between(to.rotation);
                let tol = self.rot_tol.x.min(self.rot_tol.y).min(self.rot_tol.z);
                let turned = (turn / tol).powi(2);
                let along = if turn > 1e-6 {
                    from.rotation.angle_between(current.rotation) / turn
                } else {
                    along_span
                };
                (turned, along)
            }
        };
        let total = den_p + turned;
        let share = if total > 0.0 { turned / total } else { 0.0 };
        let t = (along_span + share * (along_turn - along_span)).clamp(0.0, 1.0);
        let on = Pose::new(
            from.position.lerp(to.position, t),
            from.rotation.slerp(to.rotation, t),
        );
        self.within(&(on.position, Mat3::from_quat(on.rotation)), current)
    }
}

/// One tracked hand of a [`FollowGeneral`] search.
struct Track {
    hand: usize,
    ee: usize,
    offset: Pose,
    offset_rot: Mat3,
    tol: ActiveTolerance,
    /// Joints of this hand's chain not held by `ToolPath::hold`.
    free: Vec<bool>,
}

impl Track {
    fn new(
        robot: &Robot,
        hand: usize,
        offset: Option<Pose>,
        tol: Option<PoseTolerance>,
        hold: &[usize],
        o: &ToolPathOptions,
    ) -> Self {
        let offset = offset.unwrap_or(Pose::IDENTITY).rigid();
        let own = robot.hand_joints(Hand(hand));
        let free = (0..robot.dof())
            .map(|j| own.contains(&j) && !hold.contains(&j))
            .collect();
        Self {
            hand,
            ee: robot.ee_links[hand],
            offset,
            offset_rot: Mat3::from_quat(offset.rotation),
            tol: ActiveTolerance::new(tol, o),
            free,
        }
    }

    #[inline]
    fn frame_at(&self, fk: &Fk) -> (Vec3, Mat3) {
        let p = fk.pos[self.ee] + fk.rot[self.ee] * self.offset.position;
        let r = fk.rot[self.ee] * self.offset_rot;
        (p, r)
    }

    #[inline]
    fn pose_at(&self, fk: &Fk) -> Pose {
        let (p, r) = self.frame_at(fk);
        Pose::new(p, Quat::from_mat3(&r))
    }

    /// Steps `q` toward `target` by this hand's own joints alone, from where `reach`'s FK has
    /// it ([`Reach::reach_rows`]). Whether it got there.
    fn reach(
        &self,
        robot: &Robot,
        reach: &mut Reach,
        q: &mut [f32],
        ik: &IkOptions,
        target: &Pose,
        within: bool,
    ) -> bool {
        let (p_t, r_t) = (target.position, Mat3::from_quat(target.rotation));
        let rw = ik.rotation_weight;
        reach.reach_rows(robot, q, ik, Some(&self.free), within, |fk, rows| {
            let (p_c, r_c) = self.frame_at(fk);
            self.tol.build_rows(self.ee, p_c, r_c, p_t, r_t, rw, rows)
        })
    }
}

/// One synchronized step across all tracked hands.
#[derive(Clone, Debug)]
struct MultiPoint {
    poses: Vec<Pose>,
    along: f32,
}

impl MultiPoint {
    fn between(a: &Self, b: &Self, t: f32) -> Self {
        let poses = a
            .poses
            .iter()
            .zip(&b.poses)
            .map(|(pa, pb)| {
                Pose::new(
                    pa.position.lerp(pb.position, t),
                    pa.rotation.slerp(pb.rotation, t),
                )
            })
            .collect();
        Self {
            poses,
            along: a.along + (b.along - a.along) * t,
        }
    }
}

/// General tool-path search supporting multiple synchronized independent hands (`ToolPath::also`),
/// custom tool offsets (`ToolPath::tool_offset`), and per-axis pose tolerances
/// (`ToolPath::tolerance`), plus any rigidly coupled [`Held::also`] partners.
struct FollowGeneral<'a> {
    robot: &'a Robot,
    o: &'a ToolPathOptions,
    world: usize,
    hand: usize,
    n: usize,
    tracks: Vec<Track>,
    /// True when any two tracks share a free joint and must solve as one coupled DLS system.
    coupled: bool,
    /// Union of all tracks' free joints (used when `coupled` is true and for holding fixed joints).
    free: Vec<bool>,
    points: Vec<MultiPoint>,
    path: &'a ToolPath,
    reach: Reach,
    ik: IkOptions,
    bounds: Vec<[f32; 2]>,
    q: Vec<f32>,
    reached: Vec<MultiPoint>,
    pinned: Vec<bool>,
    control: Vec<f32>,
    spans: Vec<usize>,
    starts: Vec<usize>,
    stop: Option<ToolPathStop>,
    collided: Vec<f32>,
    stage: Stage,
    covered: f32,
    next: Vec<f32>,
    between: Vec<f32>,
    clipped: Vec<bool>,
    pending: Vec<(MultiPoint, u32)>,
    pins: Vec<usize>,
    rhs: Vec<f32>,
    scratch: Vec<f32>,
    solved: Vec<f32>,
    partners: Option<Partners>,
    retried: bool,
    /// Where the last step's hands, solved one after another as they share no joint, stopped at
    /// one that missed: the first hand after it, which went unsolved, and whether the step solved
    /// within the joints' ranges. [`FollowGeneral::unreachable`] solves the rest.
    unsolved: Option<(usize, bool)>,
}

impl<'a> FollowGeneral<'a> {
    fn new(robot: &'a Robot, path: &'a ToolPath, o: &'a ToolPathOptions) -> Self {
        let n = robot.dof();
        let mut tracks = Vec::with_capacity(1 + path.also.len());
        tracks.push(Track::new(
            robot,
            path.hand.0,
            path.tool_offset,
            path.tolerance,
            &path.hold,
            o,
        ));
        for hp in &path.also {
            tracks.push(Track::new(
                robot,
                hp.hand.0,
                hp.tool_offset,
                hp.tolerance,
                &path.hold,
                o,
            ));
        }
        let mut free = vec![false; n];
        let mut coupled = false;
        for track in &tracks {
            for (used, &moves) in free.iter_mut().zip(&track.free) {
                if moves {
                    if *used {
                        coupled = true;
                    }
                    *used = true;
                }
            }
        }
        let partners = path
            .holding
            .as_ref()
            .filter(|held| held.partners(path.hand).next().is_some())
            .map(|_| Partners::of(robot, path));
        if let Some(partners) = &partners {
            for p in &partners.0 {
                for (used, &moves) in free.iter_mut().zip(&p.moving) {
                    *used |= moves;
                }
            }
        }
        let points = multi_points(robot, path, &tracks, o);
        Self {
            robot,
            o,
            world: path.world.0,
            hand: path.hand.0,
            n,
            tracks,
            coupled,
            free,
            points,
            path,
            reach: Reach::new(robot),
            ik: IkOptions {
                iterations: o.iterations,
                position_tolerance: o.precision * TOLERANCE,
                rotation_tolerance: o.rotation_precision * TOLERANCE,
                ..IkOptions::default()
            },
            bounds: (0..n).map(|j| robot.bounds(j)).collect(),
            q: path.start.clone(),
            reached: vec![],
            pinned: vec![],
            control: vec![],
            spans: vec![],
            starts: vec![],
            stop: None,
            collided: Vec::with_capacity(LANES * n),
            stage: Stage::Steps,
            covered: 0.0,
            next: path.start.clone(),
            between: vec![0.0; n],
            clipped: vec![],
            pending: vec![],
            pins: vec![],
            rhs: vec![],
            scratch: vec![],
            solved: vec![],
            partners,
            retried: false,
            unsolved: None,
        }
    }

    fn finish(&mut self) {
        self.covered = self.fraction();
        trim_stationary_ends(&mut self.control, self.n);
        self.stage = Stage::Done;
        (self.points, self.reached, self.pending) = Default::default();
        (
            self.q,
            self.next,
            self.between,
            self.rhs,
            self.scratch,
            self.solved,
        ) = Default::default();
        (
            self.pinned,
            self.clipped,
            self.pins,
            self.spans,
            self.starts,
        ) = Default::default();
        self.bounds = vec![];
        self.free = vec![];
    }

    fn fraction(&self) -> f32 {
        if self.points.len() < 2 && self.stop.is_none() {
            return 1.0;
        }
        self.reached.last().map_or(0.0, |p| p.along)
    }

    fn walk(&mut self) {
        let n = self.n;
        self.reached.push(self.points[0].clone());
        self.pinned.push(true);
        for p in 1..self.points.len() {
            self.pending.clear();
            self.pending.push((self.points[p].clone(), 0));
            while let Some((to, splits)) = self.pending.last().cloned() {
                let k = self.reached.len() - 1;
                let reached = if self.retried {
                    self.reaches(k, &to, /* within */ true)
                } else {
                    let clamped = self.reaches(k, &to, /* within */ false);
                    let retried = !clamped
                        && self.reach.clamped()
                        && self.reaches(k, &to, /* within */ true);
                    self.retried = retried;
                    clamped || retried
                };
                if !reached {
                    self.stop = Some(self.unreachable(p, &to));
                    return;
                }
                let from = &self.reached[k];
                let at = &self.q[k * n..(k + 1) * n];
                for ((b, a), z) in self.between.iter_mut().zip(at).zip(&self.next) {
                    *b = 0.5 * (a + z);
                }
                let halfway = MultiPoint::between(from, &to, 0.5);
                let tracks = &self.tracks;
                let on_tracks = self.reach.with_fk(self.robot, &self.between, |fk| {
                    tracks.iter().zip(&halfway.poses).all(|(track, target)| {
                        let cur = track.pose_at(fk);
                        track
                            .tol
                            .within(&(target.position, Mat3::from_quat(target.rotation)), &cur)
                    })
                });
                let on_partners = self.partners.as_ref().is_none_or(|partners| {
                    partners.kept(
                        self.robot,
                        &mut self.reach,
                        self.hand,
                        &self.between,
                        self.o,
                    )
                });
                if on_tracks && on_partners {
                    self.pending.pop();
                    self.q.extend_from_slice(&self.next);
                    self.reached.push(to);
                    self.pinned.push(false);
                } else if splits == MAX_SPLITS {
                    self.stop = Some(ToolPathStop::Jump { at: to.poses[0] });
                    return;
                } else {
                    let top = self.pending.len() - 1;
                    self.pending[top].1 = splits + 1;
                    self.pending.push((halfway, splits + 1));
                }
            }
        }
    }

    /// The stop at point `point`, whose poses `to` the last step missed: each hand measured where
    /// its own solve of the step left it. Hands left unsolved after one that missed are solved
    /// here, from the configuration the step started at, so a hand that could have gone on reads
    /// as converged.
    fn unreachable(&mut self, point: usize, to: &MultiPoint) -> ToolPathStop {
        if let Some((first, within)) = self.unsolved.take() {
            let from = (self.reached.len() - 1) * self.n;
            let rest = self.tracks.iter().zip(&to.poses).skip(first);
            for (track, target) in rest {
                let (robot, ik, next) = (self.robot, &self.ik, &mut self.next);
                self.reach.clamped();
                // As `walk` takes a step: a solve that a joint's limit clamped and left short runs
                // again from where the step began, within the joints' ranges. No other track
                // moves this one's joints.
                if !track.reach(robot, &mut self.reach, next, ik, target, within)
                    && !within
                    && self.reach.clamped()
                {
                    let moved = track.free.iter().enumerate().filter(|&(_, &moves)| moves);
                    for (j, _) in moved {
                        next[j] = self.q[from + j];
                    }
                    self.reach.set_fk(robot, next);
                    track.reach(
                        robot,
                        &mut self.reach,
                        next,
                        ik,
                        target,
                        /* within */ true,
                    );
                }
            }
        }
        let mut rows = Vec::new();
        let fk = self.reach.last_fk();
        let mut hands = self
            .tracks
            .iter()
            .zip(&to.poses)
            .map(|(track, &target)| {
                let (p, r) = track.frame_at(fk);
                let desired = Mat3::from_quat(target.rotation);
                rows.clear();
                let converged = track.tol.build_rows(
                    track.ee,
                    p,
                    r,
                    target.position,
                    desired,
                    self.ik.rotation_weight,
                    &mut rows,
                );
                HandResidual {
                    hand: Hand(track.hand),
                    target,
                    position_error: p.distance(target.position),
                    rotation_error: cpu::rot_log(desired * r.transpose()).1,
                    converged,
                }
            })
            .collect();
        if let Some(partners) = &self.partners {
            partner_residuals(&partners.0, self.robot, fk, self.hand, &self.ik, &mut hands);
        }
        let waypoint = source_waypoint(self.path.waypoints.len(), point, |w| {
            self.tracks
                .iter()
                .enumerate()
                .map(|(t, track)| {
                    let start = if w == 0 {
                        self.points[0].poses[t]
                    } else {
                        track_waypoint(self.path, t, w - 1)
                    };
                    track
                        .tol
                        .steps(&start, &track_waypoint(self.path, t, w), self.o)
                })
                .fold(0.0f32, f32::max)
        });
        ToolPathStop::unreachable(waypoint, hands)
    }

    fn reaches(&mut self, k: usize, to: &MultiPoint, within: bool) -> bool {
        let n = self.n;
        self.next.copy_from_slice(&self.q[k * n..(k + 1) * n]);
        self.reach.clamped();
        self.unsolved = None;
        self.reach.set_fk(self.robot, &self.next);
        let rw = self.ik.rotation_weight;
        let ok = if self.coupled {
            let targets: Vec<(Vec3, Mat3)> = to
                .poses
                .iter()
                .map(|p| (p.position, Mat3::from_quat(p.rotation)))
                .collect();
            let tracks = &self.tracks;
            self.reach.reach_rows(
                self.robot,
                &mut self.next,
                &self.ik,
                Some(&self.free),
                within,
                |fk, rows| {
                    let mut converged = true;
                    for (track, &(p_t, r_t)) in tracks.iter().zip(&targets) {
                        let (p_c, r_c) = track.frame_at(fk);
                        converged &= track.tol.build_rows(track.ee, p_c, r_c, p_t, r_t, rw, rows);
                    }
                    converged
                },
            )
        } else {
            let mut all = true;
            for (t, (track, target)) in self.tracks.iter().zip(&to.poses).enumerate() {
                let (robot, ik) = (self.robot, &self.ik);
                if !track.reach(robot, &mut self.reach, &mut self.next, ik, target, within) {
                    self.unsolved = Some((t + 1, within));
                    all = false;
                    break;
                }
            }
            all
        };
        if !ok {
            return false;
        }
        self.partners.as_ref().is_none_or(|partners| {
            partners.reach(
                self.robot,
                &mut self.reach,
                self.hand,
                &mut self.next,
                &self.ik,
                within,
            )
        })
    }

    fn truncate(&mut self, k: usize) {
        self.stop = Some(ToolPathStop::Collision {
            at: self.reached[k].poses[0],
            contacts: vec![],
        });
        self.q.truncate(k * self.n);
        self.reached.truncate(k);
        self.pinned.truncate(k);
        if let Some(last) = self.pinned.last_mut() {
            *last = true;
        }
    }

    fn fit(&mut self) {
        let n = self.n;
        if self.reached.len() == 2 {
            for ((b, x), y) in self
                .between
                .iter_mut()
                .zip(&self.q[..n])
                .zip(&self.q[n..2 * n])
            {
                *b = 0.5 * (x + y);
            }
            let point = MultiPoint::between(&self.reached[0], &self.reached[1], 0.5);
            self.q.splice(n..n, self.between.iter().copied());
            self.reached.insert(1, point);
            self.pinned.insert(1, false);
        }
        pin_stationary_ends(&self.q, n, &mut self.pinned);
        loop {
            self.interpolate();
            match self.stray() {
                Some(k) => self.pinned[k] = true,
                None => return,
            }
        }
    }

    fn interpolate(&mut self) {
        let n = self.n;
        self.control.clear();
        self.spans.clear();
        for _ in 0..3 {
            self.control.extend_from_slice(&self.q[..n]);
        }
        self.pins.clear();
        let pinned = (0..self.reached.len()).filter(|&k| self.pinned[k]);
        self.pins.extend(pinned);
        for pair in self.pins.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let r = b - a - 1;
            self.solved.clear();
            self.solved.resize(r * n, 0.0);
            for j in 0..n {
                self.rhs.clear();
                let between = (a + 1..b).map(|k| 6.0 * self.q[k * n + j]);
                self.rhs.extend(between);
                if r > 0 {
                    self.rhs[0] -= self.q[a * n + j];
                    self.rhs[r - 1] -= self.q[b * n + j];
                }
                solve_one_four_one(&mut self.rhs, &mut self.scratch);
                for (i, x) in self.rhs.iter().enumerate() {
                    self.solved[i * n + j] = *x;
                }
            }
            let held = (0..n).filter(|&j| !self.free[j]);
            for j in held {
                for i in 0..r {
                    self.solved[i * n + j] = self.q[j];
                }
            }
            self.control.extend_from_slice(&self.solved);
            for _ in 0..3 {
                self.control.extend_from_slice(&self.q[b * n..(b + 1) * n]);
            }
            if r == 0 {
                self.spans.extend([a; 3]);
            } else {
                self.spans.extend([a, a]);
                self.spans.extend(a + 1..b - 1);
                self.spans.extend([b - 1, b - 1]);
            }
        }
    }

    fn stray(&mut self) -> Option<usize> {
        let n = self.n;
        bound_controls(&mut self.control, &self.bounds, &mut self.clipped);
        bound_end_directions(&mut self.control, &self.q, n, &self.pins, &mut self.clipped);
        for (span, &k) in self.spans.iter().enumerate() {
            // A clipped control may shift the interpolated knot at the start of this step.
            let check_knot = span > 0
                && self.spans[span - 1] != k
                && self.clipped[span..span + 3].contains(&true);
            for s in usize::from(!check_knot)..PRECISION_SAMPLES {
                let u = s as f32 / PRECISION_SAMPLES as f32;
                spline::blend(&self.control, n, span, spline::basis(u), &mut self.between);
                let tracks = &self.tracks;
                let (from, to) = (&self.reached[k], &self.reached[k + 1]);
                let on_tracks = self.reach.with_fk(self.robot, &self.between, |fk| {
                    let mut poses = tracks.iter().zip(&from.poses).zip(&to.poses);
                    if s > 0
                        && poses
                            .clone()
                            .all(|((track, a), b)| track.tol.on_segment(a, b, &track.pose_at(fk)))
                    {
                        return true;
                    }
                    // The closest weighted pose may miss a per-axis band. The joint-space
                    // chord supplies another phase to test against the same Cartesian limits.
                    let t = if s == 0 {
                        0.0
                    } else {
                        chord_fraction(
                            &self.q[k * n..(k + 1) * n],
                            &self.q[(k + 1) * n..(k + 2) * n],
                            &self.between,
                        )
                    };
                    poses.all(|((track, a), b)| {
                        let target = (
                            a.position.lerp(b.position, t),
                            Mat3::from_quat(a.rotation.slerp(b.rotation, t)),
                        );
                        track.tol.within(&target, &track.pose_at(fk))
                    })
                });
                let on_partners = self.partners.as_ref().is_none_or(|partners| {
                    partners.kept(
                        self.robot,
                        &mut self.reach,
                        self.hand,
                        &self.between,
                        self.o,
                    )
                });
                if on_tracks && on_partners {
                    continue;
                }
                let ends = if u <= 0.5 { [k, k + 1] } else { [k + 1, k] };
                if let Some(pin) = ends.into_iter().find(|&e| !self.pinned[e]) {
                    return Some(pin);
                }
            }
        }
        None
    }
}

fn track_waypoint(path: &ToolPath, t: usize, w: usize) -> Pose {
    if t == 0 {
        path.waypoints[w].rigid()
    } else {
        path.also[t - 1].waypoints[w].rigid()
    }
}

/// Synchronized step waypoints across all tracked hands of `path`, starting at each track's frame
/// at `path.start`.
fn multi_points(
    robot: &Robot,
    path: &ToolPath,
    tracks: &[Track],
    o: &ToolPathOptions,
) -> Vec<MultiPoint> {
    let fk = robot.fk(&path.start);
    let starts: Vec<Pose> = tracks.iter().map(|t| t.pose_at(&fk)).collect();
    let segs = path.waypoints.len();
    let mut seq: Vec<Vec<Pose>> = Vec::with_capacity(segs + 1);
    seq.push(starts);
    for w in 0..segs {
        seq.push(
            (0..tracks.len())
                .map(|t| track_waypoint(path, t, w))
                .collect(),
        );
    }
    let seg_steps = |a: &[Pose], b: &[Pose]| {
        tracks
            .iter()
            .enumerate()
            .map(|(t, track)| track.tol.steps(&a[t], &b[t], o))
            .fold(0.0f32, f32::max)
    };
    let total: f32 = seq.windows(2).map(|w| seg_steps(&w[0], &w[1])).sum();
    let mut out = vec![MultiPoint {
        poses: seq[0].clone(),
        along: 0.0,
    }];
    if total == 0.0 {
        return out;
    }
    let mut along = 0.0;
    for pair in seq.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let length = seg_steps(a, b);
        if length == 0.0 {
            continue;
        }
        let from = MultiPoint {
            poses: a.clone(),
            along: along / total,
        };
        along += length;
        let to = MultiPoint {
            poses: b.clone(),
            along: along / total,
        };
        let count = length.ceil() as usize;
        out.extend((1..=count).map(|i| MultiPoint::between(&from, &to, i as f32 / count as f32)));
    }
    out
}

impl Search for FollowGeneral<'_> {
    fn request(&mut self, buffer: &mut Vec<f32>) -> Option<EdgeQuery> {
        if self.stage == Stage::Steps {
            if self.points.len() > 1 {
                self.walk();
            }
            if let Some(last) = self.pinned.last_mut() {
                *last = true;
            }
            self.stage = Stage::Spline;
        }
        if self.stage != Stage::Spline {
            return None;
        }
        if self.reached.len() < 2 {
            self.control.clear();
            if !matches!(self.stop, Some(ToolPathStop::Collision { .. })) {
                let mut samples = edges::reuse(buffer);
                samples.extend_from_slice(&self.q[..self.n]);
                self.stage = Stage::Start;
                return Some(EdgeQuery {
                    world: self.world,
                    edges: samples,
                    wanted: None,
                    spacing: 0.0,
                    keep: None,
                    region: None,
                });
            }
            self.finish();
            return None;
        }
        if !fit_stationary(&self.q, self.n, &mut self.control, &mut self.spans) {
            self.fit();
        }
        let mut samples = edges::reuse(buffer);
        spline::checked(
            &self.control,
            self.n,
            CHECK_SAMPLES,
            self.o.resolution,
            &mut samples,
            &mut self.starts,
        );
        self.stage = Stage::Checking;
        Some(EdgeQuery {
            world: self.world,
            edges: samples,
            wanted: None,
            spacing: 0.0,
            keep: None,
            region: None,
        })
    }

    fn answer(&mut self, answer: usize) {
        if self.stage == Stage::Start {
            if answer == 0 {
                self.collided.clear();
                self.collided.extend_from_slice(&self.q[..self.n]);
                self.stop = Some(ToolPathStop::Collision {
                    at: self.points[0].poses[0],
                    contacts: vec![],
                });
            }
            self.finish();
            return;
        }
        let samples = *self.starts.last().expect("a spline has an end sample") + 1;
        if answer >= samples {
            self.finish();
            return;
        }
        let last = self.spans.len() - 1;
        let at = |sample: usize| {
            let span = self
                .starts
                .partition_point(|&s| s <= sample)
                .saturating_sub(1)
                .min(last);
            let (first, next) = (self.starts[span], self.starts[span + 1]);
            (span, (sample - first) as f32 / (next - first) as f32)
        };
        let n = self.n;
        self.collided.clear();
        for sample in answer..(answer + LANES).min(samples) {
            let (span, along) = at(sample);
            let row = self.collided.len();
            self.collided.resize(row + n, 0.0);
            let weights = spline::basis(along);
            spline::blend(&self.control, n, span, weights, &mut self.collided[row..]);
        }
        self.truncate(self.spans[at(answer).0] + 1);
        self.stage = Stage::Spline;
    }
}
