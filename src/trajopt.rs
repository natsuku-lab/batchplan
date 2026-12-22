//! Batched motion planning. Each problem is searched first: the straight line to its goal, else
//! RRT-Connect toward every equivalent goal, then shortcut and smoothed (see `rrt` and
//! `shortcut`). The path becomes a uniform cubic B-spline whose first three and last three control
//! points are pinned to the start and goal, so it starts and ends at rest: the control points
//! spread along the path by arc length (smooth, cutting its corners) or, where that is not
//! collision-free, traced through the corners nearest the collisions, then eased off each where a
//! blend around it stays collision-free, so it stops only at corners no blend clears. Optionally,
//! trajectory optimization then polishes it and
//! further seeds: L-BFGS on smoothness plus collision cost sampled along the curve, each step
//! pricing four fractions of its direction at once and taking the cheapest. Every candidate is
//! validated by sampling its curve densely; the shortest valid one is the result.

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::constraint::{self, HandConstraint, Projector, Region};
use crate::cpu::PathOptimizer;
use crate::device::{self, CollisionWeights, Contact, Device, Nearest, Worlds};
use crate::edges::{self, Deferred, EdgeQuery, Keep, Optimize, Search};
use crate::error::{Result, ensure_input, input};
use crate::held::{self, Held};
use crate::ik::{self, HandResidual, IkProblem, IkResult, IkSettings, Missing, Seeds, Verdict};
use crate::rng::Rng;
use crate::robot::{Fk, Robot};
use crate::rrt::{self, Ahead, Connect, End, Priority, RrtOptions, RrtProblem, Sampling};
use crate::shortcut::{self, ShortcutOptions, Simplify};
use crate::timing::{JointState, Trajectory};
use crate::types::{Hand, JointPaths, Pose, StartMotion, WorldId};
use crate::{placing, spline};

/// How [`plan`] searches, shortens, fits and optimizes paths.
#[derive(Clone, Copy, Debug)]
pub struct PlanOptions {
    /// Seeds trajectory optimization runs per problem, besides the searched path: its spline, the
    /// straight lines to the goal and its equivalents, then bends through random via points.
    /// Problems searched to within 2% of the straight line are not optimized (their seeds stay
    /// invalid), unless their spline needed more control points than `control_points`.
    /// Constrained problems' seeds keep their constraints as a cost, and are kept only where every
    /// sample keeps them. 0 keeps the searched path as it is.
    pub seeds: usize,
    /// B-spline control points per path, including the three pinned at each end (at least 7). A
    /// searched path that no spline this size follows, fitted or repaired, is fitted again with
    /// twice as many while fewer are free than the path has waypoints. A search near the straight
    /// line can also retry over the joint ranges. Optimized seeds keep this count.
    pub control_points: usize,
    /// Requested distance from world obstacles (meters), 1 cm by default. The search first tries
    /// 1.5 times this distance and shortcuts try the requested distance. If a spline cannot keep
    /// it, its samples must still clear the world by 2 mm, or the requested distance if smaller.
    /// These margins taper to zero within 0.5 joint-space distance of the start and goals.
    /// On cuRobo's Panda spheres, which leave up to 18 mm of mesh uncovered, 1 cm clears the
    /// meshes on 93% of the benchmark paths and zero on 57% (see the benchmarks).
    pub clearance: f32,
    /// Samples per search without clearance, 10,000 by default. An arm order and its composite
    /// continuation share the allowance. Each joint-range sample costs one, and each arm probe or
    /// move costs at least one. The initial clearance search gets up to `min(max_samples, 500)`
    /// additional samples. Samples near the straight line are extra. Zero tries only straight lines
    /// and bends. A joint-range retry after failed fitting starts a fresh search.
    pub max_samples: usize,
    /// Seed of the plan's random choices: where the search's samples start in their Halton
    /// sequence, the optimization seeds' random via points, and the starting configurations of
    /// IK for pose goals, so a retry with another seed varies all three. Each problem draws its
    /// own via points from it and its start and goal, so a problem's plan does not depend on the
    /// others in its batch, except that a GPU's IK for pose goals rounds by the batch's size (as
    /// `solve_ik` there does).
    pub rng_seed: u64,
    /// Stop optimizing and searching once this much time has passed, and return the best valid
    /// paths so far. The budget is checked between rounds (on a GPU, between submissions of
    /// several rounds), and validation still runs after it; optimization does not start once it
    /// has passed. With [`Self::timed`], the paths it leaves are still timed, as
    /// [`Trajectory::time`] times them. Pose goals' first round of IK counts toward it and always
    /// runs; their later rounds do not start once it has passed. Results then depend on machine speed; without a
    /// budget they are the same on every run. A budget longer than the clock can count is none.
    pub time_budget: Option<Duration>,
    /// Times each path too, so that every answer carries a trajectory ([`Planned::trajectory`]) at
    /// full speed: where it is quicker, on control points placed along the path where the motion
    /// passes them at even times (on the benchmark's Panda problems about 9% less time than
    /// [`Trajectory::time`] of the path). That cuts the path's corners a little, so it is checked
    /// as the path was, and kept only where it keeps the clearance the path keeps; elsewhere, and
    /// from a moving start, the trajectory is `Trajectory::time`'s. An answer has none where gravity
    /// alone breaks a torque limit along its path. A quicker motion leaves less room to brake, so
    /// [`Trajectory::stop`] refuses more often, most of all on short moves. A problem's answer is
    /// then its quickest seed, not its shortest. False by default: timing adds to the planning time.
    pub timed: bool,
}

impl Default for PlanOptions {
    fn default() -> Self {
        Self {
            seeds: 0,
            control_points: 24,
            clearance: 0.01,
            max_samples: 10_000,
            rng_seed: 0,
            time_budget: None,
            timed: false,
        }
    }
}

/// How much more clearance the search keeps than the shortcuts ([`PlanOptions::clearance`]): 1.5
/// cm to 1 cm by default. On the benchmark's Panda, 1.5 / 1 cleared the meshes as often as 2 / 1
/// and 2 / 2 within a point, and kept paths as short as the tightest (benchmarks, "Spheres and
/// meshes").
const SEARCH_CLEARANCE: f32 = 1.5;

/// What the optimizer's draws add to [`PlanOptions::rng_seed`], so its via points and the search's
/// samples do not follow one sequence.
const OPTIMIZER_SEED: u64 = 2;
/// What IK for pose goals adds to [`PlanOptions::rng_seed`]: at the default seed, 1, the seed
/// [`IkOptions::rng_seed`](crate::IkOptions::rng_seed) has by default.
const GOAL_IK_SEED: u64 = 1;

/// Collision samples per span during optimization.
const SAMPLES_PER_SPAN: usize = 3;
/// L-BFGS steps of trajectory optimization. More shorten optimized seeds further, at proportional
/// cost.
const ITERATIONS: u32 = 100;
/// Collision cost of the optimization. Repairs of stuck splines keep their own weights and a 2 cm
/// margin.
const COLLISION: CollisionWeights = CollisionWeights {
    world: 1000.0,
    self_collision: 1000.0,
    margin: 0.012,
    self_margin: 0.01,
};
/// Steps L-BFGS remembers (1 to [`MAX_HISTORY`]).
const HISTORY: usize = 6;
/// Largest joint change of a step without history: the first, and any after a reset.
const INITIAL_STEP: f32 = 0.1;
/// Weight of squared second differences of control points.
const ACCELERATION_WEIGHT: f32 = 5.0;
/// Weight of squared differences of control points (path length).
const VELOCITY_WEIGHT: f32 = 10.0;
/// Samples per span splines are checked at, at least: more where samples would lie farther apart
/// than the shortcuts' resolution.
const VALIDATE_SUBSTEPS: usize = 8;

impl PlanOptions {
    /// An `Error::Input` naming the first option [`plan`] cannot run with, as the call itself
    /// returns it: for a host to refuse options when they are set.
    pub fn check(&self) -> Result<()> {
        ensure_input!(
            self.clearance.is_finite() && self.clearance >= 0.0,
            "the clearance must be finite and not negative, got {} m",
            self.clearance
        );
        self.settings().check()
    }

    /// What the planner runs with: these options and the constants they leave out.
    pub(crate) fn settings(&self) -> PlanSettings {
        PlanSettings {
            seeds: self.seeds,
            control_points: self.control_points,
            samples_per_span: SAMPLES_PER_SPAN,
            iterations: ITERATIONS,
            history: HISTORY,
            initial_step: INITIAL_STEP,
            acceleration_weight: ACCELERATION_WEIGHT,
            velocity_weight: VELOCITY_WEIGHT,
            collision: COLLISION,
            validate_substeps: VALIDATE_SUBSTEPS,
            rng_seed: self.rng_seed.wrapping_add(OPTIMIZER_SEED),
            rrt: RrtOptions {
                max_iterations: self.max_samples,
                rng_seed: self.rng_seed,
                clearance: self.clearance * SEARCH_CLEARANCE,
                ..RrtOptions::default()
            },
            shortcut: ShortcutOptions {
                clearance: self.clearance,
                ..ShortcutOptions::default()
            },
            goal_ik: IkSettings {
                rng_seed: self.rng_seed.wrapping_add(GOAL_IK_SEED),
                ..IkSettings::default()
            },
            time_budget: self.time_budget,
        }
    }
}

/// What [`plan`] runs with: [`PlanOptions`] and the constants it fills in, which calls inside the
/// library vary (a repair's optimization, a warm-up's).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlanSettings {
    pub(crate) seeds: usize,
    pub(crate) control_points: usize,
    pub(crate) samples_per_span: usize,
    pub(crate) iterations: u32,
    pub(crate) history: usize,
    pub(crate) initial_step: f32,
    pub(crate) acceleration_weight: f32,
    pub(crate) velocity_weight: f32,
    pub(crate) collision: CollisionWeights,
    pub(crate) validate_substeps: usize,
    /// Seed of the optimization seeds' random via points.
    pub(crate) rng_seed: u64,
    /// Searching for each path: RRT-Connect after the straight line.
    pub(crate) rrt: RrtOptions,
    /// Shortening and smoothing the path found.
    pub(crate) shortcut: ShortcutOptions,
    /// IK for pose goals. Problems it finds no collision-free solution for are solved again with
    /// four times the seeds, up to sixteen times.
    pub(crate) goal_ik: IkSettings,
    pub(crate) time_budget: Option<Duration>,
}

impl Default for PlanSettings {
    fn default() -> Self {
        PlanOptions::default().settings()
    }
}

/// Fractions of the L-BFGS direction each line search tries, in order of preference on ties.
pub(crate) const LINE_SEARCH: [f32; 4] = [1.0, 0.5, 0.25, 0.1];
/// The most steps L-BFGS can remember.
pub(crate) const MAX_HISTORY: usize = 8;

impl PlanSettings {
    /// An `Error::Input` naming the first setting [`plan`] cannot run with: those a caller gives.
    pub(crate) fn check(&self) -> Result<()> {
        ensure_input!(
            self.seeds
                .checked_add(1)
                .is_some_and(|each| device::fits_batch(1, each)),
            "need at most {} optimization seeds, got {}",
            u32::MAX - 1,
            self.seeds
        );
        ensure_input!(
            self.control_points >= 7,
            "need at least 7 control points, got {}",
            self.control_points
        );
        ensure_input!(
            u32::try_from(self.control_points).is_ok(),
            "{} control points are more than a path holds ({})",
            self.control_points,
            u32::MAX
        );
        Ok(())
    }
}

/// Floats of optimizer state a GPU keeps for one path of `points` control points (`lbfgs_stride` in
/// kernels.wgsl): the collision gradient per sample, the line search's costs, the L-BFGS vectors
/// and six scalars. `None` past half of what a `u32` indexes: the kernels index it by `u32`, and
/// their loops that step a workgroup at a time end only while their bounds stay that far below
/// where a counter wraps.
pub(crate) fn path_state(points: usize, dof: usize, o: &PlanSettings) -> Option<usize> {
    let samples = points.checked_sub(3)?.checked_mul(o.samples_per_span)?;
    let per_sample = dof.checked_add(LINE_SEARCH.len())?;
    let vectors = (4 + 2 * o.history).checked_mul(points)?.checked_mul(dof)?;
    let floats = samples
        .checked_mul(per_sample)?
        .checked_add(vectors)?
        .checked_add(6)?;
    (floats <= i32::MAX as usize).then_some(floats)
}

/// A path from a start to a goal, in one world.
#[derive(Clone, Debug)]
pub struct PlanProblem {
    /// The world in the batch: the first by default.
    pub world: WorldId,
    /// Where the path starts.
    pub start: Vec<f32>,
    /// A joint goal, hand poses to solve IK for, or ordered stops for each hand.
    pub goal: Goal,
    /// How the robot is already moving at `start`, to replan mid-motion; `None` starts at rest.
    /// Held joints are at rest, or may supply the derivatives of their [`Self::ongoing`] motion.
    /// The path's first three control points then continue that motion, and
    /// [`crate::Trajectory::time`] times it from there ([`crate::Timing::start`]).
    pub start_motion: Option<StartMotion>,
    /// Joints that stay where `start` has them, as an arm that waits while another moves
    /// (`Robot::hand_joints` lists an arm's); `goal` has the same values there. Searching,
    /// shortening and optimizing all leave them still.
    pub hold: Vec<usize>,
    /// An already running trajectory and elapsed seconds on its clock. Joints in `hold` follow
    /// that trajectory unchanged and then stay at its endpoint. Their positions in `start` must
    /// equal the recording there, and their joint goals still equal `start`. Other joints take
    /// the new path. Read the combined motion from [`Planned::trajectory`].
    pub ongoing: Option<(Trajectory, f32)>,
    /// Where the hands must stay along the whole path, as a tray carried upright; `start` and
    /// `goal` must keep them. Every state the path is checked at keeps them.
    pub constraints: Vec<HandConstraint>,
    /// Objects the hands hold along the path, as a pick leaves them: each checked as part of the
    /// robot, as attaching it ([`Held::attachment`]) would check it, an object in each hand an
    /// entry each. Empty: nothing. Where more hands than one hold one ([`Held::also`]), the path
    /// keeps each at its grasp, as under `constraints` that pin them, `start` and a configuration
    /// `goal` must have them there, and a pose goal for one of them places the others.
    pub holding: Vec<Held>,
    /// Optional per-hand tool frame offset in each hand's IK frame (empty, or one `Option<Pose>`
    /// per hand): for [`Goal::Poses`], each targeted hand's pose targets that offset frame (such as
    /// a held object's frame, a mug's spout or a brush's tip) instead of the hand's IK frame, and
    /// IK's default tolerances ([`IkOptions`](crate::IkOptions)) are met there. Its steps drive the
    /// hand's IK frame toward the target moved back by the offset, so where an arm cannot cancel a
    /// turn left at the tool (one of five joints, or with a joint at its limit), a tool pose it can
    /// reach may still be reported unreachable.
    pub tool_offsets: Vec<Option<Pose>>,
}

impl PlanProblem {
    /// Per joint, whether [`Self::hold`] holds it; `None` where it holds none.
    pub(crate) fn held_joints(&self, dof: usize) -> Option<Arc<[bool]>> {
        (!self.hold.is_empty()).then(|| (0..dof).map(|j| self.hold.contains(&j)).collect())
    }

    /// From `start` at rest to `goal` in the first world, every joint free to move, holding
    /// nothing: a configuration (`Vec<f32>`, `&[f32]`) or one hand's pose (`Pose`).
    pub fn new(start: impl Into<Vec<f32>>, goal: impl Into<Goal>) -> Self {
        Self {
            world: WorldId::default(),
            start: start.into(),
            goal: goal.into(),
            start_motion: None,
            hold: Vec::new(),
            ongoing: None,
            constraints: Vec::new(),
            holding: Vec::new(),
            tool_offsets: Vec::new(),
        }
    }

    /// Adds a vertical column around each targeted hand origin in a pose-goal problem.
    /// Its x/y half-width is in world meters. In z the column spans start to goal with
    /// `half_width` beyond both. Tilt and twist (radians) refer to the goal rotation.
    /// `plan` checks the start and the path against these and any existing constraints.
    /// Tool offsets target a different frame and need a Cartesian tool path.
    pub fn with_vertical_approach(
        mut self,
        robot: &Robot,
        half_width: f32,
        tilt: f32,
        twist: f32,
    ) -> Result<Self> {
        let Goal::Poses(goals) = &self.goal else {
            return Err(crate::error::input!(
                "a vertical approach needs hand pose goals",
            ));
        };
        ensure_input!(
            goals.len() == robot.hands() && goals.iter().any(Option::is_some),
            "a vertical approach needs one goal per hand and at least one target"
        );
        ensure_input!(
            self.tool_offsets.iter().all(Option::is_none),
            "a vertical approach measures hand origins; tool offsets need a tool path"
        );
        ensure_input!(
            self.start.len() == robot.dof() && self.start.iter().all(|x| x.is_finite()),
            "a vertical approach needs {} finite start joint positions",
            robot.dof()
        );
        ensure_input!(
            half_width.is_finite() && half_width >= constraint::POSITION_FLOOR,
            "column half-width {half_width} m must be finite and at least 1 mm"
        );
        ensure_input!(
            tilt >= constraint::ROTATION_FLOOR && twist >= constraint::ROTATION_FLOOR,
            "tilt {tilt} rad and twist {twist} rad must each be at least 0.01 rad"
        );
        let fk = robot.fk(&self.start);
        for (hand, goal) in goals.iter().enumerate() {
            let Some(goal) = goal else { continue };
            let start_z = fk.pos[robot.ee_links[hand]].z;
            let mut center = *goal;
            center.position.z = start_z.midpoint(goal.position.z);
            self.constraints.push(HandConstraint {
                position: glam::Vec3::new(
                    half_width,
                    half_width,
                    (start_z - goal.position.z).abs() * 0.5 + half_width,
                ),
                tilt,
                twist,
                ..HandConstraint::new(Hand(hand), center)
            });
        }
        constraint::check(robot, &self.constraints, "vertical approach")?;
        Ok(self)
    }
}

/// One stop on a hand's route ([`Goal::Stops`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Stop {
    /// Where the hand's own joints rest, at the requested turns, in [`Robot::hand_joints`]' order.
    pub joints: Vec<f32>,
    /// Seconds the hand stays at rest here before it may leave, as a weld or a scan takes.
    pub dwell: f32,
    /// The leg to here from the stop before, where the caller has it already: the hand's joints
    /// of a path [`plan`] returned, from the last stop (the start, for the first) to `joints`.
    /// The fitter times this route on the common knot grid and checks the resulting spline.
    /// With `None`, `plan` routes the leg.
    pub path: Option<Vec<f32>>,
}

/// Where a path ends.
#[derive(Clone, Debug, PartialEq)]
pub enum Goal {
    /// A configuration, reached up to whole turns: continuous joints turn the short way (or the
    /// long way, if that is the one that is free), and a joint whose range spans more than a turn
    /// may end a turn away from this value when that is nearer or free. Every such end is the same
    /// pose.
    Joints(Vec<f32>),
    /// Each hand's pose (see `RobotOptions::ee_links`), or `None` for an untargeted hand. IK leaves
    /// its exclusive joints at their start values. List them in [`PlanProblem::hold`] to keep
    /// them still along the path. `plan` solves IK from `start`, its other seeds drawn around it
    /// at spreads growing to the joints' whole ranges
    /// ([`IkOptions::default`](crate::IkOptions::default)'s seeds, iterations and tolerances, with
    /// more seeds where those find nothing collision-free), and the path ends at the collision-free
    /// solution nearest `start`, up to whole turns, that keeps the problem's constraints.
    Poses(Vec<Option<Pose>>),
    /// Each hand's stops in the order it visits them: one list per hand, empty for a hand that
    /// stays where `start` has it. `plan` routes every leg against the world and the hand's own
    /// arm, then times all the routes together. A hand rests at each stop for at least its dwell
    /// and leaves as soon as its next leg keeps clear of where the other hands are by then, the
    /// hand with the most time left first. [`Planned::trajectory`] is the whole schedule, checked
    /// collision-free continuously. The hands' joints are disjoint, and the problem starts at
    /// rest with no ongoing motion, constraints or held objects.
    ///
    /// Who stops where, and in which order, is the caller's choice: a leg that cannot be routed
    /// fails as its own plan would. A witnessed collision gives [`PlanFailure::MotionConflict`],
    /// and a fit that cannot be certified can give [`PlanFailure::NoSpline`].
    Stops(Vec<Vec<Stop>>),
}

impl Goal {
    /// The configuration of a joint goal, or `None` for pose goals and stops.
    #[must_use]
    pub fn joints(&self) -> Option<&[f32]> {
        match self {
            Goal::Joints(q) => Some(q),
            Goal::Poses(_) | Goal::Stops(_) => None,
        }
    }
}

/// What `plan`'s internals say of a goal they plan to: every pose goal is a configuration by then.
const RESOLVED: &str = "plan solves pose goals into configurations before it plans";

impl From<Vec<f32>> for Goal {
    fn from(q: Vec<f32>) -> Self {
        Goal::Joints(q)
    }
}

impl From<&[f32]> for Goal {
    fn from(q: &[f32]) -> Self {
        Goal::Joints(q.to_vec())
    }
}

impl From<&Vec<f32>> for Goal {
    fn from(q: &Vec<f32>) -> Self {
        Goal::Joints(q.clone())
    }
}

impl<const N: usize> From<[f32; N]> for Goal {
    fn from(q: [f32; N]) -> Self {
        Goal::Joints(q.to_vec())
    }
}

impl<const N: usize> From<&[f32; N]> for Goal {
    fn from(q: &[f32; N]) -> Self {
        Goal::Joints(q.to_vec())
    }
}

impl From<Pose> for Goal {
    fn from(pose: Pose) -> Self {
        Goal::Poses(vec![Some(pose)])
    }
}

/// Why a problem of a [`PlanResult`] has no valid path, the first thing that stopped it.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanFailure {
    /// The start collides ([`Device::contacts`] says with what): plan from a free state. A link
    /// against what a hand holds ([`RobotPart::Held`](crate::RobotPart)) may be of a hand that has
    /// let go of it and has still to back off, or of one that works on it: name that hand's links
    /// ([`Robot::hand_links`]) in the hold's [`Held::touch_links`], and they may touch it.
    StartCollides {
        /// What it collides with, nearest first.
        contacts: Vec<Contact>,
    },
    /// The goal collides, and so does every equivalent of it a whole turn away; for a pose goal,
    /// IK reaches the poses only in collision, at the solution with the most clearance.
    GoalCollides {
        /// What the goal collides with, nearest first.
        contacts: Vec<Contact>,
    },
    /// No configuration IK finds reaches the goal's poses within its tolerances, keeping the
    /// problem's held joints and constraints: they lie beyond the arm's reach or its joint limits,
    /// or need more seeds or iterations than [`IkOptions::default`](crate::IkOptions::default)
    /// gives.
    GoalUnreachable {
        /// Each targeted hand as [`ik::IkFailure::Unreachable`] measures it, from the last goal IK
        /// round or its retry. With the collision push on, the retry draws seeds after the start
        /// over the whole joint range. With it off, a round that took no steps because of a
        /// hand's reach bound retries its own seeds.
        ///
        /// When IK misses the poses, the hands show where the final solve fell short. When the
        /// round or its retry finds free solutions but all break the constraints, the hands are
        /// measured at the reaching seed nearest the poses in that solve and all read `converged`.
        hands: Vec<HandResidual>,
    },
    /// The search exhausted its samples or the arm orders it could connect without finding a
    /// collision-free route from start to goal (see [`PlanOptions::max_samples`]).
    NoPath,
    /// A path was found, but no spline along it (fitted, repaired, or with more control points)
    /// checked collision-free, or followed the start's motion.
    NoSpline,
    /// While timing a hand against other motion a continuous collision check found penetration.
    MotionConflict {
        /// The hand and the time on the proposed trajectory's clock.
        hand: Hand,
        /// Seconds since the problem started.
        time: f32,
        /// The penetrating contacts at that time, nearest first.
        contacts: Vec<Contact>,
    },
    /// The time budget ran out first.
    OutOfTime,
}

impl fmt::Display for PlanFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlanFailure::StartCollides { contacts } => {
                write!(f, "the start collides{}", Nearest(contacts))
            }
            PlanFailure::GoalCollides { contacts } => {
                write!(f, "the goal collides{}", Nearest(contacts))
            }
            PlanFailure::GoalUnreachable { hands } if hands.iter().all(|h| h.converged) => {
                write!(f, "the goal's poses are reached only off the constraints")
            }
            PlanFailure::GoalUnreachable { hands } => {
                write!(f, "the goal is out of reach: {}", Missing(hands))
            }
            PlanFailure::NoPath => write!(
                f,
                "no collision-free path found: the way is blocked, or too narrow for the samples \
                 given"
            ),
            PlanFailure::NoSpline => write!(
                f,
                "a path was found, but no spline along it checked valid or kept the start's motion"
            ),
            PlanFailure::MotionConflict {
                hand,
                time,
                contacts,
            } => write!(
                f,
                "hand {} collides at {time} s{}",
                hand.0,
                Nearest(contacts)
            ),
            PlanFailure::OutOfTime => write!(f, "the time budget ran out"),
        }
    }
}

/// What [`plan`] found: each problem's answer by its place in the batch ([`PlanResult::at`],
/// which panics past the last problem), and each seed's path ([`PlanResult::seeds`]). Seed 0 is
/// the searched path; optimized seeds follow, invalid where a problem was not optimized. Its seeds
/// are stored flat, problem by problem.
#[derive(Clone, Debug)]
pub struct PlanResult {
    pub(crate) timed: Vec<Option<Trajectory>>,
    /// Seeds per problem: the searched path, then [`PlanOptions::seeds`] optimized ones.
    pub(crate) seeds: usize,
    /// Every seed's path as B-spline control points (`[points, dof]`): as many as
    /// [`PlanOptions::control_points`], or more where the searched path needed them; empty where a
    /// seed has none.
    pub(crate) paths: Vec<Vec<f32>>,
    /// Per seed: whether its path passed validation, collision-free along it.
    pub(crate) valid: Vec<bool>,
    /// Joint-space length of the path [`PlanResult::seed`] gives. Written only in this module,
    /// with the geometry it measures.
    length: Vec<f32>,
    /// Per problem: why it has no valid seed, or `None` where it has one.
    pub(crate) failures: Vec<Option<PlanFailure>>,
}

/// A planned path: a problem's answer ([`PlanResult::at`]), or one of its seeds
/// ([`PlanResult::seeds`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Planned<'a> {
    /// The path as B-spline control points (`[points, dof]`, three equal at each end), as
    /// [`Trajectory::time`] times one: as many as [`PlanOptions::control_points`], or more
    /// where the searched path needed them, and as many as its motion takes time for where the
    /// planner placed them ([`PlanOptions::timed`]). Separate arm clocks can retain the searched geometry
    /// here. Follow [`Self::trajectory`] when present. An ongoing motion or a seed without
    /// a path has no control points here.
    pub path: &'a [f32],
    /// Executable timing, when the planner coordinates several arms, follows an ongoing motion or
    /// was asked for one ([`PlanOptions::timed`]).
    pub trajectory: Option<&'a Trajectory>,
    /// Whether it passed validation, collision-free along it: always, for a problem's answer.
    pub valid: bool,
    /// Joint-space arc length sampled along [`Self::path`], or infinity when it is empty.
    pub length: f32,
}

impl PlanResult {
    /// How many problems it answers.
    pub(crate) fn problems(&self) -> usize {
        self.failures.len()
    }

    /// The best valid seed, ranked by duration where the planner timed its paths ([`Planned::trajectory`])
    /// and by path length otherwise.
    /// Returns the failure if none passed. Panics past the last problem.
    pub fn at(&self, problem: usize) -> std::result::Result<Planned<'_>, &PlanFailure> {
        match self.best(problem) {
            Some(item) => Ok(self.seed(item)),
            None => Err(self.failures[problem]
                .as_ref()
                .expect("plan gives every problem without a valid seed its failure")),
        }
    }

    /// Each problem's answer, in order, as [`PlanResult::at`] gives it.
    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = std::result::Result<Planned<'_>, &PlanFailure>> {
        (0..self.problems()).map(|problem| self.at(problem))
    }

    /// Every seed of problem `problem`, in order: the searched path, then the optimized ones.
    /// If the start or every equivalent goal is in collision, optimization is skipped. All
    /// slots remain present with an empty path, `valid == false` and infinite length. Through
    /// 0.19.1, optimization could return invalid paths with measured lengths for these ends.
    /// Panics past the last problem.
    pub fn seeds(&self, problem: usize) -> impl ExactSizeIterator<Item = Planned<'_>> {
        assert!(
            problem < self.problems(),
            "problem {problem} of {}",
            self.problems()
        );
        (problem * self.seeds..(problem + 1) * self.seeds).map(|item| self.seed(item))
    }

    /// Seed `item`, problem by problem.
    fn seed(&self, item: usize) -> Planned<'_> {
        Planned {
            path: self.fitted_path(item).unwrap_or(&self.paths[item]),
            trajectory: self.timed.get(item).and_then(Option::as_ref),
            valid: self.valid[item],
            length: self.length[item],
        }
    }

    /// A coordinated trajectory supplies replacement geometry only if one spline drives all joints.
    fn fitted_path(&self, item: usize) -> Option<&[f32]> {
        let t = self.timed.get(item)?.as_ref()?;
        t.remaining.is_none().then_some(&t.control_points)
    }

    /// Measure replacement splines on the validation grid once each seed's final geometry is known.
    pub(crate) fn measure_fitted_paths(&mut self, dof: usize, o: &PlanSettings) {
        let (mut samples, mut starts) = (Vec::new(), Vec::new());
        for item in 0..self.timed.len() {
            let Some(path) = self.fitted_path(item) else {
                continue;
            };
            let sections = spline::moving_sections(path, dof);
            let mut length = 0.0;
            for section in sections {
                spline::checked(
                    section,
                    dof,
                    o.validate_substeps,
                    o.shortcut.resolution,
                    &mut samples,
                    &mut starts,
                );
                length += shortcut::length(&samples, dof);
            }
            self.length[item] = length;
        }
    }

    /// No problem has a path yet: `failures` holds, per problem, what is already known to fail.
    pub(crate) fn unsolved(seeds: usize, failures: Vec<Option<PlanFailure>>) -> Self {
        let items = failures.len() * seeds;
        Self {
            timed: Vec::new(),
            seeds,
            paths: vec![Vec::new(); items],
            valid: vec![false; items],
            length: vec![f32::INFINITY; items],
            failures,
        }
    }

    /// Seed `item` as a valid path of joint-space length `length`.
    pub(crate) fn put(&mut self, item: usize, path: Vec<f32>, length: f32) {
        self.paths[item] = path;
        self.valid[item] = true;
        self.length[item] = length;
    }

    /// Seed `item` as a clock alone, valid: an ongoing motion's answer, which has no geometry.
    pub(crate) fn follow(&mut self, item: usize, clock: Trajectory) {
        self.paths[item].clear();
        self.length[item] = f32::INFINITY;
        self.timed[item] = Some(clock);
        self.valid[item] = true;
    }

    /// The results of groups of problems (`parts`, each with its problems' indices) as one, the
    /// problems in no group keeping their place in `failures`.
    pub(crate) fn gather(
        seeds: usize,
        failures: Vec<Option<PlanFailure>>,
        parts: Vec<(Vec<usize>, Self)>,
    ) -> Self {
        let mut parts = parts;
        if parts.len() == 1 && parts[0].0.len() == failures.len() {
            let (_, whole) = parts.remove(0);
            return whole;
        }
        let items = failures.len() * seeds;
        let mut out = Self::unsolved(seeds, failures);
        for (mine, mut part) in parts {
            if !part.timed.is_empty() {
                out.timed.resize_with(items, || None);
            }
            for (k, &pi) in mine.iter().enumerate() {
                for s in 0..seeds {
                    let (to, from) = (pi * seeds + s, k * seeds + s);
                    if let Some(timed) = part.timed.get_mut(from) {
                        out.timed[to] = timed.take();
                    }
                    out.paths[to] = std::mem::take(&mut part.paths[from]);
                    out.valid[to] = part.valid[from];
                    out.length[to] = part.length[from];
                }
                out.failures[pi] = part.failures[k].take();
            }
        }
        out
    }

    /// The item of the shortest valid seed of `problem`.
    pub(crate) fn best(&self, problem: usize) -> Option<usize> {
        if !self.timed.is_empty() {
            let timed = (problem * self.seeds..(problem + 1) * self.seeds)
                .filter(|&ix| self.valid[ix])
                .filter_map(|ix| Some((ix, self.timed[ix].as_ref()?.duration())))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((ix, _)) = timed {
                return Some(ix);
            }
        }
        (problem * self.seeds..(problem + 1) * self.seeds)
            .filter(|&i| self.valid[i])
            .min_by(|&a, &b| self.length[a].total_cmp(&self.length[b]))
    }
}

/// Plans a collision-free path for each problem, all in one batch: a search, shortcuts and
/// smoothing, then a B-spline fitted along it and checked; with [`PlanOptions::seeds`], trajectory
/// optimization too. [`PlanResult::at`] gives the selected valid seed or the problem's failure.
/// Problems that hold objects ([`PlanProblem::holding`]) run as a batch for each set of objects
/// and grasps, in parallel, on the device's hardware; `device` must not hold one in those hands
/// already.
pub fn plan(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    o: &PlanOptions,
) -> Result<PlanResult> {
    o.check()?;
    let settings = o.settings();
    let deadline = o.time_budget.and_then(|b| Instant::now().checked_add(b));
    let mut result = if device.robot().hands() < 2
        && problems
            .iter()
            .all(|p| p.ongoing.is_none() && !matches!(p.goal, Goal::Stops(_)))
    {
        plan_with(device, worlds, problems, &settings)?
    } else {
        crate::together::plan_coordinated(device, worlds, problems, o, &settings, deadline)?
    };
    if o.timed {
        placing::time_plans(device, worlds, problems, &mut result, &settings, deadline)?;
        result.measure_fitted_paths(device.robot().dof(), &settings);
    }
    Ok(result)
}

/// [`plan`] with the settings `o` fills in, the constants a caller cannot change among them.
pub(crate) fn plan_with(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    o: &PlanSettings,
) -> Result<PlanResult> {
    // A budget past what the clock counts is no deadline.
    let deadline = o
        .time_budget
        .and_then(|budget| Instant::now().checked_add(budget));
    let problems = corrected_starts(device.robot(), problems)?;
    plan_from_starts(device, worlds, &problems, o, deadline)
}

pub(crate) fn corrected_starts<'a>(
    robot: &Robot,
    problems: &'a [PlanProblem],
) -> Result<Cow<'a, [PlanProblem]>> {
    let mut corrected =
        robot.correct_starts(problems, "problem", |p| &p.start, |p| &mut p.start)?;
    // When `RobotOptions::limit_tolerance` clamped a held joint in `start`, a joint goal copied
    // from the raw `start` carries that same out-of-limit value on the held joint: clamp it to
    // match.
    if let Cow::Owned(ref mut probs) = corrected {
        let n = robot.dof();
        for (raw, p) in problems.iter().zip(probs.iter_mut()) {
            if let Goal::Joints(goal) = &mut p.goal
                && goal.len() == n
            {
                for &j in &p.hold {
                    if j < n && p.start[j] != raw.start[j] && goal[j] == raw.start[j] {
                        goal[j] = p.start[j];
                    }
                }
            }
        }
    }
    Ok(corrected)
}

pub(crate) fn check_problems<'a>(
    robot: &Robot,
    worlds: &Worlds,
    problems: &'a [PlanProblem],
    o: &PlanSettings,
) -> Result<Cow<'a, [PlanProblem]>> {
    check_problems_with_stops(robot, worlds, problems, o, |pi, _| {
        Err(input!(
            "problem {pi}: only `plan` itself takes a goal of stops"
        ))
    })
}

pub(crate) fn plan_from_starts(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    o: &PlanSettings,
    deadline: Option<Instant>,
) -> Result<PlanResult> {
    let pinned = check_problems(device.robot(), worlds, problems, o)?;
    plan_checked(device, worlds, pinned.as_ref(), o, deadline)
}

pub(crate) fn plan_checked(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    o: &PlanSettings,
    deadline: Option<Instant>,
) -> Result<PlanResult> {
    let goals = resolve(device, worlds, problems, o, deadline)?;
    // Problems whose pose goals IK found no way to reach fail before planning.
    let planning: Vec<usize> = (0..problems.len())
        .filter(|&pi| goals.failures[pi].is_none())
        .collect();
    let resolved = held::subset(&goals.problems, &planning);
    let holds: Vec<&[Held]> = resolved.iter().map(|p| &p.holding[..]).collect();
    let parts = held::by_hold(device, worlds, &holds, |on, items| {
        planned(on, worlds, &held::subset(&resolved, items), o, deadline)
    })?;
    let parts = parts.into_iter().map(|(items, part)| {
        let items = items.into_iter().map(|i| planning[i]).collect();
        (items, part)
    });
    Ok(PlanResult::gather(
        1 + o.seeds,
        goals.failures,
        parts.collect(),
    ))
}

/// `problems` with, where more hands than one hold a problem's object ([`Held::also`]), the pins
/// that keep each at its grasp among its constraints, once the hold and its ends are checked: a
/// start or a configuration goal with a hand off its grasp, or a pose goal that puts one off it,
/// is an `Error::Input` of this problem's. Out of line, so that `plan` is the code it is without
/// hands that hold together, which few calls have, as `ik::hands_placed` says.
#[inline(never)]
fn hands_pinned<'a>(robot: &Robot, problems: &'a [PlanProblem]) -> Result<Cow<'a, [PlanProblem]>> {
    let together = |p: &PlanProblem| p.holding.iter().any(|held| !held.also.is_empty());
    if !problems.iter().any(together) {
        return Ok(Cow::Borrowed(problems));
    }
    let mut pinned = problems.to_vec();
    for (pi, p) in pinned.iter_mut().enumerate() {
        if !together(p) {
            continue;
        }
        let shared = p.holding.iter().filter(|held| !held.also.is_empty());
        for held in shared {
            let ends = [("start", Some(&p.start[..])), ("goal", p.goal.joints())];
            for (end, q) in ends {
                if let Some(off) = q.and_then(|q| held.off_its_grasps(robot, q)) {
                    return Err(crate::error::input!("problem {pi}: at the {end}, {off}"));
                }
            }
            if let Goal::Poses(targets) = &p.goal {
                let mut adjusted = targets.clone();
                ik::apply_tool_offsets(&mut adjusted, &p.tool_offsets);
                held.place_hands(robot, &mut adjusted, &format!("problem {pi}"))?;
            }
        }
        if let Cow::Owned(constraints) = held::pinned(&p.holding, &p.constraints) {
            constraint::check(
                robot,
                &constraints[p.constraints.len()..],
                &format!("problem {pi}"),
            )?;
            p.constraints = constraints;
        }
    }
    Ok(Cow::Owned(pinned))
}

/// Problems with every goal a configuration, and why those whose pose goals IK found no way to
/// reach have none.
struct Resolved<'a> {
    problems: Cow<'a, [PlanProblem]>,
    failures: Vec<Option<PlanFailure>>,
}

/// Each round of goal IK that leaves problems without a collision-free solution solves those again
/// with four times the seeds, up to sixteen times `IkOptions::default`'s.
const GOAL_SEED_GROWTH: usize = 4;
const GOAL_SEED_LIMIT: usize = 16;

/// Turns each pose goal of `problems` into the configuration it ends at: IK in one batch from the
/// start, its other seeds drawn around it (`ik::solve_ik_near`), keeping the problem's held joints
/// and what it holds, and of the solutions that keep its constraints, the nearest the start up to
/// whole turns, as the path ends at the nearest of each solution's turns (`search_goals`).
/// Problems IK finds nothing collision-free for are solved again with more seeds, until
/// `deadline`; those still without one fail, as `GoalCollides` where IK reached the poses in
/// collision and `GoalUnreachable` otherwise, or `OutOfTime`.
fn resolve<'a>(
    device: &Device,
    worlds: &Worlds,
    problems: &'a [PlanProblem],
    o: &PlanSettings,
    deadline: Option<Instant>,
) -> Result<Resolved<'a>> {
    let robot = device.robot();
    let mut out = Resolved {
        problems: Cow::Borrowed(problems),
        failures: vec![None; problems.len()],
    };
    let mut open: Vec<usize> = (0..problems.len())
        .filter(|&pi| matches!(problems[pi].goal, Goal::Poses(_)))
        .collect();
    let mut seeds = o.goal_ik.seeds;
    while !open.is_empty() {
        let ik_options = IkSettings { seeds, ..o.goal_ik };
        let ik_problems: Vec<IkProblem> = open
            .iter()
            .map(|&pi| {
                let p = &problems[pi];
                let Goal::Poses(targets) = &p.goal else {
                    unreachable!("only pose goals are open")
                };
                IkProblem {
                    world: p.world,
                    targets: targets.clone(),
                    seed: Some(p.start.clone()),
                    hold: p.hold.clone(),
                    holding: p.holding.clone(),
                    tool_offsets: p.tool_offsets.clone(),
                }
            })
            .collect();
        let (solved, placed) = ik::solve_ik_near(device, worlds, &ik_problems, &ik_options)?;
        let mut still = vec![];
        for (k, &pi) in open.iter().enumerate() {
            if !accept_goal(robot, &mut out.problems.to_mut()[pi], &solved, k) {
                still.push((k, pi));
            }
        }
        if still.is_empty() {
            break;
        }
        if deadline.is_some_and(|d| Instant::now() >= d) {
            for (_, pi) in still {
                out.failures[pi] = Some(PlanFailure::OutOfTime);
            }
            break;
        }
        if seeds >= o.goal_ik.seeds * GOAL_SEED_LIMIT {
            let mut diagnosis = ik::diagnose(
                device,
                worlds,
                &placed,
                &solved,
                &ik_options,
                Seeds::AroundTheSeed,
            )?;
            for (k, pi) in still {
                out.failures[pi] = Some(match diagnosis.verdicts[k].take() {
                    Some(Verdict::Collides(contacts)) => PlanFailure::GoalCollides { contacts },
                    Some(Verdict::Unreachable(hands)) => PlanFailure::GoalUnreachable { hands },
                    Some(Verdict::FreeRetry(item)) => {
                        let retry = diagnosis
                            .retry
                            .as_ref()
                            .expect("`FreeRetry` is set only where `diagnose` ran the retry");
                        let at = item / retry.seeds;
                        if accept_goal(robot, &mut out.problems.to_mut()[pi], retry, at) {
                            continue;
                        }
                        PlanFailure::GoalUnreachable {
                            hands: ik::nearest_hands(robot, &placed[k], retry, at, &ik_options),
                        }
                    }
                    // Solved in the original round, but no solution keeps the constraints.
                    None => PlanFailure::GoalUnreachable {
                        hands: ik::nearest_hands(robot, &placed[k], &solved, k, &ik_options),
                    },
                });
            }
            break;
        }
        open = still.into_iter().map(|(_, pi)| pi).collect();
        seeds *= GOAL_SEED_GROWTH;
    }
    Ok(out)
}

/// Resolves the goal to the nearest free solution that keeps the problem's constraints.
fn accept_goal(robot: &Robot, p: &mut PlanProblem, solved: &IkResult, k: usize) -> bool {
    // Each solution's distance once: seeds drawn near the start arrive by the thousands.
    let nearest = (solved.items(k))
        .filter(|&i| solved.success[i])
        .map(|i| solved.solution(i))
        .filter(|q| constraint::breach(robot, &p.constraints, q).is_none())
        .map(|q| (robot.nearest_turn_distance(&p.start, q), q))
        .min_by(|a, b| a.0.total_cmp(&b.0));
    let Some((_, q)) = nearest else { return false };
    p.goal = Goal::Joints(q.to_vec());
    p.tool_offsets.clear();
    true
}

/// Whether `problems` and `o` can be planned for `robot` in `worlds`.
pub(crate) fn check_problems_with_stops<'a>(
    robot: &Robot,
    worlds: &Worlds,
    problems: &'a [PlanProblem],
    o: &PlanSettings,
    mut stops: impl FnMut(usize, &'a PlanProblem) -> Result<()>,
) -> Result<Cow<'a, [PlanProblem]>> {
    let n = robot.dof();
    // `o.check` has passed: neither product of the options alone overflows.
    ensure_input!(
        device::fits_batch(problems.len(), o.seeds + 1),
        "{} problems of {} optimization seeds each are more items than a batch holds ({}); plan \
         them in several calls",
        problems.len(),
        o.seeds,
        u32::MAX
    );
    let posed = problems.iter().filter(|p| matches!(p.goal, Goal::Poses(_)));
    let posed = posed.count();
    if posed != 0 {
        o.goal_ik.check_as("goal IK")?;
    }
    ensure_input!(
        device::fits_batch(posed, GOAL_SEED_LIMIT * o.goal_ik.seeds),
        "{posed} pose goals of {} goal IK seeds each, tried with up to {GOAL_SEED_LIMIT} times as \
         many, are more items than a batch holds ({}); plan them in several calls",
        o.goal_ik.seeds,
        u32::MAX
    );
    for (pi, p) in problems.iter().enumerate() {
        worlds.check(p.world, format_args!("problem {pi}"))?;
        // A pose goal's IK keeps the held joints where the start has them.
        let goal = match &p.goal {
            Goal::Joints(q) => {
                ensure_input!(
                    q.len() == n && q.iter().all(|v| v.is_finite()) && robot.within(q),
                    "problem {pi}: the goal must have {n} finite values within the joint limits"
                );
                q
            }
            Goal::Poses(_) => &p.start,
            Goal::Stops(_) => {
                stops(pi, p)?;
                continue;
            }
        };
        ensure_input!(
            crate::rrt::holds(&p.start, goal, &p.hold),
            "problem {pi}: held joints must be joints of the robot, with the start's values in the goal"
        );
        if let Goal::Poses(targets) = &p.goal {
            ensure_input!(
                targets.len() == robot.hands() && targets.iter().any(Option::is_some),
                "problem {pi}: a pose goal needs a pose or None for each of the robot's {} hands, \
                 and at least one pose, got {}",
                robot.hands(),
                targets.len()
            );
            let goals = targets.iter().flatten();
            for pose in goals {
                pose.check(format_args!("problem {pi}: goal pose"))?;
            }
        }
        check_tool_offsets(robot, pi, &p.goal, &p.tool_offsets)?;
        if !p.constraints.is_empty() {
            constraint::check(robot, &p.constraints, &format!("problem {pi}"))?;
            let mut ends = vec![("start", &p.start)];
            if let Goal::Joints(q) = &p.goal {
                ends.push(("goal", q));
            }
            for (end, q) in ends {
                if let Some(why) = constraint::breach(robot, &p.constraints, q) {
                    return Err(crate::error::input!(
                        "problem {pi}: the {end} breaks its constraints: {why}"
                    ));
                }
            }
        }
        if let Some(m) = &p.start_motion {
            ensure_input!(
                m.velocity.len() == n && m.acceleration.len() == n,
                "problem {pi}: the start motion needs {n} velocities and accelerations"
            );
            for &j in &p.hold {
                ensure_input!(
                    m.velocity[j] == 0.0 && m.acceleration[j] == 0.0,
                    "problem {pi}: held joint {j} ({}) has start velocity {} and acceleration {}",
                    robot.joint_names()[j],
                    m.velocity[j],
                    m.acceleration[j]
                );
            }
            let within = |v: &[f32], limits: &[f32]| {
                v.iter()
                    .zip(limits)
                    .all(|(x, l)| x.is_finite() && x.abs() <= *l)
            };
            ensure_input!(
                within(&m.velocity, robot.max_velocity())
                    && within(&m.acceleration, robot.max_acceleration()),
                "problem {pi}: the start motion exceeds the velocity or acceleration limits"
            );
        }
        held::check_holding(robot, worlds, &p.holding, || format!("problem {pi}"))?;
        if p.ongoing.is_some() {
            crate::together::check_ongoing(robot, p, pi)?;
        }
    }
    hands_pinned(robot, problems)
}

/// Validates `tool_offsets` for problem `pi` against `robot` and `goal`.
pub(crate) fn check_tool_offsets(
    robot: &Robot,
    pi: usize,
    goal: &Goal,
    offsets: &[Option<Pose>],
) -> Result<()> {
    if offsets.is_empty() {
        return Ok(());
    }
    ensure_input!(
        offsets.len() == robot.hands(),
        "problem {pi}: tool_offsets must be empty or have one entry per hand ({}), got {}",
        robot.hands(),
        offsets.len()
    );
    let poses = offsets.iter().flatten();
    for pose in poses {
        pose.check(format_args!("problem {pi}: tool_offsets"))?;
    }
    if !matches!(goal, Goal::Poses(_)) {
        ensure_input!(
            offsets.iter().all(Option::is_none),
            "problem {pi}: tool_offsets apply only to pose goals"
        );
    }
    Ok(())
}

/// [`plan`] for `problems`, checked and with joint goals, holding what `device` holds, to
/// `deadline`.
fn planned(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    o: &PlanSettings,
    deadline: Option<Instant>,
) -> Result<PlanResult> {
    let robot = device.robot();
    let seeds = 1 + o.seeds;
    let mut result = PlanResult::unsolved(seeds, vec![None; problems.len()]);
    let mut plannings: Vec<_> = problems
        .iter()
        .map(|p| {
            let ahead = Arc::<Ahead>::default();
            // Helpers forecast unconstrained extensions: a constrained search takes no help.
            let help = p.constraints.is_empty().then(|| ahead.clone());
            Deferred::new(help, move || Planning::new(robot, p, o, ahead))
        })
        .collect();
    let mut running: Vec<&mut dyn Search> =
        plannings.iter_mut().map(|p| p as &mut dyn Search).collect();
    device.search(worlds, &mut running, deadline)?;
    let mut searched = Vec::with_capacity(problems.len());
    let mut stopped = Vec::with_capacity(problems.len());
    let built = plannings.into_iter().map(Deferred::into_inner);
    for (pi, planning) in built.enumerate() {
        stopped.push(planning.stopped());
        if let Some((spline, length)) = planning.chosen {
            result.put(pi * seeds, spline, length);
        }
        searched.push(planning.start);
    }
    confirm_blocked_ends(device, worlds, problems, &stopped, &mut result)?;
    if o.seeds > 0 && deadline.is_none_or(|d| Instant::now() < d) {
        optimize(
            device,
            worlds,
            problems,
            &mut result,
            &searched,
            o,
            deadline,
        )?;
    }
    // The searched paths run from their moving starts; optimized seeds are checked the same way.
    let optimized: Vec<usize> = (0..problems.len() * seeds)
        .filter(|&item| item % seeds > 0 && result.valid[item])
        .filter(|&item| problems[item / seeds].start_motion.is_some())
        .collect();
    let stuck: Vec<usize> = device.install(|| {
        optimized
            .into_par_iter()
            .filter(|&item| {
                !runs_from_start(
                    robot,
                    &problems[item / seeds],
                    &result.paths[item],
                    /* thorough */ true,
                )
            })
            .collect()
    });
    for item in stuck {
        result.valid[item] = false;
    }
    for (pi, stop) in stopped.into_iter().enumerate() {
        if result.failures[pi].is_none() && result.best(pi).is_none() {
            result.failures[pi] = Some(match stop {
                Stopped::Blocked(_) | Stopped::NoPath => PlanFailure::NoPath,
                Stopped::NoSpline => PlanFailure::NoSpline,
                Stopped::OutOfTime => PlanFailure::OutOfTime,
            });
        }
    }
    Ok(result)
}

/// An empty search tree alone does not prove a collision. Confirm the start or every retained
/// goal turn before skipping optimization, and report the contacts at the requested endpoint.
fn confirm_blocked_ends(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    stopped: &[Stopped],
    result: &mut PlanResult,
) -> Result<()> {
    let (mut ends, mut q, mut item_world) = (vec![], vec![], vec![]);
    for (pi, stop) in stopped.iter().enumerate() {
        let Stopped::Blocked(end) = *stop else {
            continue;
        };
        let p = &problems[pi];
        let first = item_world.len();
        let requested = match end {
            End::Start => &p.start,
            End::Goal => p.goal.joints().expect(RESOLVED),
        };
        q.extend_from_slice(requested);
        item_world.push(p.world);
        if end == End::Goal {
            for goal in search_goals(device.robot(), p) {
                if goal != requested {
                    q.extend_from_slice(&goal);
                    item_world.push(p.world);
                }
            }
        }
        ends.push((pi, end, first..item_world.len()));
    }
    if ends.is_empty() {
        return Ok(());
    }
    let mut contacts = device.contacts(worlds, &item_world, &q, 0.0, &[])?;
    for (pi, end, range) in ends {
        if contacts[range.clone()].iter().all(|hits| !hits.is_empty()) {
            let contacts = std::mem::take(&mut contacts[range.start]);
            result.failures[pi] = Some(match end {
                End::Start => PlanFailure::StartCollides { contacts },
                End::Goal => PlanFailure::GoalCollides { contacts },
            });
        }
    }
    Ok(())
}

/// Where a problem's planning stopped without a valid spline.
#[derive(Clone, Copy, Debug)]
enum Stopped {
    /// An end of its search collides.
    Blocked(End),
    /// Its search found no path.
    NoPath,
    /// No spline along the path it found checked valid.
    NoSpline,
    /// The deadline passed first.
    OutOfTime,
}

/// Whether `path` can run from `problem`'s start: from rest, or from its moving start timed by
/// `Trajectory::time` from exactly that state, keeping every limit and joint range there as
/// `Trajectory::check` from it checks. Momentum can carry a joint out of its range in the first
/// span. Without `thorough`, the timing's first pass alone decides (see `topp::time_map`).
fn runs_from_start(robot: &Robot, problem: &PlanProblem, path: &[f32], thorough: bool) -> bool {
    let Some(m) = &problem.start_motion else {
        return true;
    };
    let start = JointState {
        position: problem.start.clone(),
        velocity: m.velocity.clone(),
        acceleration: m.acceleration.clone(),
    };
    // A robot holding an object has it as a link, with its mass. The timing keeps the torques, so
    // the check leaves them out.
    Trajectory::moving_by(robot, path, m, thorough, None)
        .is_ok_and(|t| t.check_start(robot, &start).is_ok())
}

/// Iterations RRT-Connect gets to find a path keeping the clearance before it searches without.
/// Few searches that find one need more, and every search that relaxes spends them all first.
const KEEP_ITERATIONS: usize = 500;

/// One problem's planning, run whole on a device thread: RRT-Connect toward every equivalent goal,
/// simplification, then splines along the path checked shortest first. If none is valid (one cuts
/// a corner into an obstacle, or cannot follow the start motion), the first is optimized for
/// `REPAIR_ITERATIONS` steps on the same thread and checked again. If that fails too, a path found
/// near the straight line is searched again without the tube, and the last path's splines get
/// twice the control points, both running again (`Fitting::grow`). For an ordered path at full
/// density, the joint-range retry can supply a different route before the last repair.
struct Planning<'call> {
    robot: &'call Robot,
    problem: &'call PlanProblem,
    o: &'call PlanSettings,
    phase: Phase<'call>,
    /// The last ordered fit and its optimizer seed, resumed if the joint-range search also fails.
    deferred: Option<(Box<Fitting<'call>>, Option<Vec<f32>>)>,
    /// The shortest valid spline and its length.
    chosen: Option<(Vec<f32>, f32)>,
    /// The spline optimization starts from, with its seeds' control points: the chosen one if it
    /// has as many, else the smoothed path spread out.
    start: Option<Vec<f32>>,
    /// Whether the search found its path after sampling the tube around the straight line; if no
    /// spline follows that path, the problem is searched again without the tube.
    near_line: bool,
    /// Whether the waypoints came from the disjoint arms moving in turn.
    ordered: bool,
    /// Probe count when the robot-only interference probe already cleared every move.
    interference_clear: Option<usize>,
    /// Whether the straight line between the path's ends, if simplification leaves only that, has
    /// been checked keeping what a spline along it must; that spline then needs no check.
    line_checked: bool,
    /// What its searches share with threads that help them along.
    ahead: Arc<Ahead>,
    /// The problem's constraints, which every check keeps.
    region: Option<Arc<Region>>,
    /// Held-joint mask shared by simplification, spline fitting, and repair checks.
    held: Option<Arc<[bool]>>,
    /// Whether a search found a path, and which end of the last search, if any, kept it from
    /// starting.
    found: bool,
    blocked: Option<End>,
}

enum Phase<'call> {
    /// RRT-Connect keeping the clearance first (if any), then without it.
    Search(Box<Connect<'call>>, bool),
    /// Disjoint arms moved in turn, keeping the interrupted search to resume if no order works.
    Order(Box<Order<'call>>),
    Simplify(Box<Simplify<'call>>),
    Fitting(Box<Fitting<'call>>),
    Repair(Box<Repair<'call>>),
    Done,
}

struct Order<'call> {
    connect: Box<Connect<'call>>,
    priority: Box<Priority<'call>>,
    keeping: bool,
}

/// A stuck spline under repair: optimized a round at a time, its held joints put back and checked
/// after each round, keeping the splines' last clearance (`keep`), and after the last round
/// without. It keeps the fit it repairs, to grow if the repair fails.
struct Repair<'call> {
    fit: Box<Fitting<'call>>,
    spline: Vec<f32>,
    optimizer: PathOptimizer,
    /// Rounds handed to the optimizer.
    rounds: u32,
    keep: Arc<Keep>,
    /// Whether a round has run since the last check.
    optimized: bool,
    /// The spline under check and its dense samples.
    checking: Option<(Vec<f32>, Vec<f32>)>,
}

impl<'call> Planning<'call> {
    fn new(
        robot: &'call Robot,
        problem: &'call PlanProblem,
        o: &'call PlanSettings,
        ahead: Arc<Ahead>,
    ) -> Self {
        let phase = searching(robot, problem, o, Sampling::NearLine, &ahead);
        Self {
            robot,
            problem,
            o,
            phase,
            deferred: None,
            chosen: None,
            start: None,
            near_line: false,
            ordered: false,
            interference_clear: None,
            line_checked: false,
            ahead,
            region: (!problem.constraints.is_empty())
                .then(|| Arc::new(Region::new(robot, &problem.constraints))),
            held: problem.held_joints(robot.dof()),
            found: false,
            blocked: None,
        }
    }

    fn repair(&mut self, fit: Box<Fitting<'call>>) {
        let points = fit.first.len() / self.robot.dof();
        let region = self
            .region
            .as_ref()
            .map(|_| Arc::new(Region::inset(self.robot, &self.problem.constraints)));
        let optimizer = if self.problem.hold.is_empty() {
            PathOptimizer::new(self.robot, points, &repairing(self.o), region)
        } else {
            PathOptimizer::new_held(
                self.robot,
                points,
                &repairing(self.o),
                region,
                &self.problem.hold,
                &self.problem.start,
            )
        };
        self.phase = Phase::Repair(Box::new(Repair {
            optimizer,
            spline: fit.first.clone(),
            rounds: 0,
            keep: fit.keeps.last().expect("splines keep a clearance").clone(),
            optimized: false,
            checking: None,
            fit,
        }));
    }

    fn finish_search(&mut self, path: Option<Vec<f32>>, keeping: bool, blocked: Option<End>) {
        // Simplification cuts a path down to the straight line between its ends only once that
        // line is free keeping the shortcuts' clearance, which splines keep first. A straight line
        // the search found covers it while keeping a clearance that covers the shortcuts', from
        // the same ends (a single goal).
        self.line_checked = path.as_ref().is_some_and(|path| {
            path.len() > 2 * self.robot.dof()
                || (keeping
                    && covers_splines(&self.o.rrt, &self.o.shortcut)
                    && search_goals(self.robot, self.problem).len() == 1)
        });
        self.ahead.finish();
        self.found |= path.is_some();
        self.blocked = blocked;
        self.phase = match path {
            Some(path) => Phase::Simplify(Box::new(Simplify::new(
                self.problem.world.0,
                self.robot.dof(),
                path,
                &self.o.shortcut,
                self.region.is_some().then(|| {
                    Projector::new(self.robot, &self.problem.constraints, &self.problem.hold)
                }),
                self.held.clone(),
            ))),
            None => Phase::Done,
        };
    }

    /// Where planning stopped, for a problem left without a valid spline: still running when the
    /// deadline passed, or done.
    fn stopped(&self) -> Stopped {
        if !matches!(self.phase, Phase::Done) {
            Stopped::OutOfTime
        } else if self.found {
            Stopped::NoSpline
        } else if let Some(end) = self.blocked {
            Stopped::Blocked(end)
        } else {
            Stopped::NoPath
        }
    }
}

/// RRT-Connect for `problem`. Keeping the clearance can make narrow passages impassable, so that
/// search is short; it continues without the clearance if it fails.
fn searching<'call>(
    robot: &'call Robot,
    problem: &PlanProblem,
    o: &'call PlanSettings,
    sampling: Sampling,
    ahead: &Arc<Ahead>,
) -> Phase<'call> {
    let goals = search_goals(robot, problem);
    let search = RrtProblem {
        world: problem.world.0,
        start: problem.start.clone(),
        goals,
        hold: problem.hold.clone(),
        constraints: problem.constraints.clone(),
    };
    let keeping = o.rrt.clearance > 0.0;
    let first = RrtOptions {
        max_iterations: o.rrt.max_iterations.min(KEEP_ITERATIONS),
        ..o.rrt
    };
    let options = if keeping { &first } else { &o.rrt };
    let mut connect = Connect::new(robot, &search, options, sampling, ahead.clone());
    if robot.independent_arms.is_some() {
        connect.pause_before_sample();
    }
    Phase::Search(Box::new(connect), keeping)
}

/// Whether an edge the search checks keeping its clearance also keeps what the shortcuts' does: at
/// least as much, as far from the ends, at most as far apart.
fn covers_splines(rrt: &RrtOptions, shortcut: &ShortcutOptions) -> bool {
    rrt.clearance >= shortcut.clearance
        && rrt.clearance_ramp <= shortcut.clearance_ramp
        && rrt.resolution <= shortcut.resolution
}

/// Every equivalent of `problem`'s goal a whole turn away (`Robot::goal_variants`) that leaves its
/// held joints where they start.
fn search_goals(robot: &Robot, problem: &PlanProblem) -> Vec<Vec<f32>> {
    let goal = problem.goal.joints().expect(RESOLVED);
    let mut goals = robot.goal_variants(&problem.start, goal);
    goals.retain(|g| crate::rrt::holds(&problem.start, g, &problem.hold));
    goals
}

/// The next spline `fit` checks for `problem`, or `None` once every path and round is tried.
fn next_fit(
    robot: &Robot,
    problem: &PlanProblem,
    o: &PlanSettings,
    fit: &mut Fitting,
    buffer: &mut Vec<f32>,
) -> Option<EdgeQuery> {
    let (n, k) = (robot.dof(), o.validate_substeps.max(1));
    loop {
        if fit.path == fit.paths.len() {
            (fit.round, fit.path) = (fit.round + 1, 0);
            fit.restart();
        }
        if fit.round == fit.keeps.len() {
            return None;
        }
        let path = &fit.paths[fit.path];
        let through = fit.projector.as_mut();
        if !fit_spline(path, n, &fit.pins, through, &mut fit.spline, &mut fit.at) {
            fit.path += 1;
            fit.restart();
            continue;
        }
        if let Some(m) = &problem.start_motion {
            // A spline that cannot follow the start motion may at a longer knot interval, or once
            // it stops at every waypoint.
            let goal = &path[path.len() - n..];
            // The retry that stops at every waypoint gets the timing's second pass at its first
            // knot interval alone: that pass costs most of a refusal, and where it times a retry
            // it does so there.
            let stops = fit.pins.iter().all(|&p| p == EXACT);
            let mut knots = START_KNOTS.iter().enumerate();
            let follows = knots.any(|(k, &longer)| {
                continue_motion(robot, &problem.start, goal, m, longer, &mut fit.spline);
                runs_from_start_once(
                    robot,
                    problem,
                    &fit.spline,
                    /* thorough */ !stops || k == 0,
                    &mut fit.timed,
                )
            });
            if !follows {
                // Stopping at every waypoint changes the spline only where an inner waypoint is
                // not pinned so already: the ends' pins are not read.
                let mut inner = fit.pins.iter().skip(1).rev().skip(1);
                if inner.all(|&p| p == EXACT) {
                    fit.path += 1;
                    fit.restart();
                } else {
                    fit.pins.fill(EXACT);
                }
                continue;
            }
        }
        let resolution = fit.spacing(o, Some(&fit.keeps[fit.round]));
        spline::checked(
            &fit.spline,
            n,
            k,
            resolution,
            &mut fit.dense,
            &mut fit.starts,
        );
        // A span depends only on its four control points, so the samples before the first span a
        // changed control point reaches are as the last check found them.
        let changed = if fit.checked.len() == fit.spline.len() {
            fit.spline
                .chunks(n)
                .zip(fit.checked.chunks(n))
                .position(|(a, b)| a != b)
                .unwrap_or(fit.at.len())
        } else {
            0
        };
        fit.from = fit
            .clear
            .min(fit.starts[changed.saturating_sub(3).min(fit.starts.len() - 1)]);
        fit.checked.clone_from(&fit.spline);
        let keep = Some(fit.keeps[fit.round].clone());
        let mut edges = edges::reuse(buffer);
        edges.extend_from_slice(&fit.dense[fit.from * n..]);
        return Some(EdgeQuery {
            keep,
            region: fit.region.clone(),
            held: fit.held.clone(),
            ..EdgeQuery::states(problem.world.0, edges)
        });
    }
}

/// Clearance every spline keeps from the world away from its ends, so it cannot graze an obstacle
/// between the samples it is checked at; at most the shortcuts' clearance. Splines keep it between
/// the robot's links too, for the same reason ([`spline_keeps`]): a curve cutting a corner past a
/// link, or past what a hand holds, would pass into it between its samples.
pub(crate) const SPLINE_MARGIN: f32 = 0.002;

/// What a searched spline keeps away from `ends`, round by round, each clearance ramped to nothing
/// over `o.clearance_ramp` toward them: from the world, the shortcuts' clearance, then
/// `SPLINE_MARGIN` where that is less (never more than the shortcuts kept, or no spline could
/// follow them), each keeping `SPLINE_MARGIN` between the robot's links; then a last round that
/// keeps the last world margin and nothing between links, as splines kept before, for a path the
/// shortcuts pulled against the robot itself, which they keep nothing from, or a moving start's
/// curve, whose first spans follow the motion. Such a spline can still dip micrometres into the
/// robot, or what it holds, between its samples. Optimized seeds are held to the last round that
/// keeps links apart (`validate`), and have no round without it. Searched splines are checked on
/// the device's CPU threads (`Lanes`), optimized seeds by `Device::evaluate`, on the CPU or GPU.
fn spline_keeps(o: &ShortcutOptions, ends: &[Vec<f32>]) -> Vec<Keep> {
    let keep = |clearance, apart| Keep {
        clearance,
        apart,
        ramp: o.clearance_ramp,
        ends: ends.to_vec(),
    };
    let mut keeps = vec![keep(o.clearance, SPLINE_MARGIN)];
    if o.clearance > SPLINE_MARGIN {
        keeps.push(keep(SPLINE_MARGIN, SPLINE_MARGIN));
    }
    keeps.push(keep(o.clearance.min(SPLINE_MARGIN), 0.0));
    keeps
}

/// Maximum waypoints pinned per path before the next path is tried.
const MAX_PINS: usize = 6;

/// Blends a pinned waypoint is passed within before the spline stops at it (see `fit_spline`).
const BLENDS: u8 = 3;

/// The pin of a waypoint the spline passes through, stopping there.
const EXACT: u8 = BLENDS + 1;

/// Knot intervals a moving start's spline is tried at, as multiples of `continue_motion`'s.
const START_KNOTS: [f32; 3] = [1.0, 1.5, 2.25];

/// Splines along the simplified path, then along the shortcut one. Each starts spread along its
/// path by arc length (smooth, cutting corners); where a check fails, the waypoint nearest the
/// failure is pinned, so the spline passes through it, stopping there, and the spline checked
/// again. Both paths are tried in each of the rounds `spline_keeps` gives: the shortcuts' clearance
/// from the world, then `SPLINE_MARGIN`, each keeping links `SPLINE_MARGIN` apart, then that last
/// world margin keeping nothing between links. A valid spline's stops are then replaced by blends
/// where the spline stays valid, each stop's widest first (`BLENDS` of them), as OpenRAVE's
/// smoother takes a path that stops at its waypoints and removes the stops, and as TOTG passes
/// corners within a deviation, which it does not check. Each check after the first starts at the
/// first span a change reaches. Where no spline is valid and neither is its repair, the splines get
/// twice the control points and all of it runs again (`grow`), as FITPACK adds knots until its fit
/// holds, while fewer are free than the longer path has waypoints, the density of TOPP-RA's spline
/// through every waypoint.
struct Fitting<'call> {
    paths: [Vec<f32>; 2],
    /// What the splines keep from the world and between links, round by round (`spline_keeps`).
    keeps: Vec<Arc<Keep>>,
    round: usize,
    path: usize,
    /// Each waypoint's pin: 0 free, `1..=BLENDS` passed within a blend, `EXACT` passed through.
    pins: Vec<u8>,
    /// The spline under check, its dense samples and where each span's begin, and each control
    /// point's distance along the path.
    spline: Vec<f32>,
    dense: Vec<f32>,
    starts: Vec<usize>,
    at: Vec<f32>,
    /// The spline last checked, how many of its samples from the first were collision-free, and
    /// the first sample the check under way began at.
    checked: Vec<f32>,
    clear: usize,
    from: usize,
    /// The stop of a valid spline that blends are being tried at.
    relaxing: Option<usize>,
    /// The problem's constraints, and the projection that puts the points a constrained spline
    /// passes through inside them.
    region: Option<Arc<Region>>,
    held: Option<Arc<[bool]>>,
    projector: Option<Projector<'call>>,
    /// The first spline at the current count, the smoothed path spread out, which a repair starts
    /// from.
    first: Vec<f32>,
    /// An ordered path can bring waiting arms into motion together during smoothing. With zero
    /// inter-link margin the fourfold density catches a 23 µm graze on the eight-Panda rig.
    ordered: bool,
    /// Each spline a moving start's fit has timed, with whether that timing was thorough and
    /// whether the spline runs from the start (`runs_from_start_once`).
    timed: Vec<(Vec<u32>, bool, bool)>,
}

impl Fitting<'_> {
    /// With no inter-link margin the fit and its repair need the same dense collision check.
    fn spacing(&self, o: &PlanSettings, keep: Option<&Keep>) -> f32 {
        if self.ordered && keep.is_none_or(|k| k.apart == 0.0) {
            o.shortcut.resolution / 4.0
        } else {
            o.shortcut.resolution
        }
    }

    /// The smoothed path spread out at the current count, continuing `problem`'s start motion if it
    /// has one, as the spline under check and `first`, no waypoint pinned.
    fn spread(&mut self, robot: &Robot, problem: &PlanProblem) {
        let n = robot.dof();
        self.restart();
        let path = &self.paths[0];
        fit_spline(
            path,
            n,
            &self.pins,
            self.projector.as_mut(),
            &mut self.spline,
            &mut self.at,
        );
        if let Some(m) = &problem.start_motion {
            let goal = &path[path.len() - n..];
            continue_motion(robot, &problem.start, goal, m, 1.0, &mut self.spline);
        }
        self.first.clone_from(&self.spline);
    }

    fn can_grow(&self, n: usize) -> bool {
        self.at.len() - 6 < self.paths[0].len().max(self.paths[1].len()) / n
    }

    /// Twice the control points, from the first round and path on, while fewer are free (between
    /// the three at each end) than the longer path has waypoints; false once as many are.
    fn grow(&mut self, robot: &Robot, problem: &PlanProblem) -> bool {
        let (n, points) = (robot.dof(), self.at.len());
        if !self.can_grow(n) {
            return false;
        }
        self.spline = vec![0.0; 2 * points * n];
        self.at = vec![0.0; 2 * points];
        (self.round, self.path) = (0, 0);
        self.spread(robot, problem);
        true
    }

    /// No waypoint of the current path pinned.
    fn restart(&mut self) {
        let n = self.spline.len() / self.at.len();
        let waypoints = self.paths.get(self.path).map_or(0, |p| p.len() / n);
        self.pins.clear();
        self.pins.resize(waypoints, 0);
        self.clear = 0;
        self.relaxing = None;
    }

    /// Pins the unpinned interior waypoint nearest the spline's dense sample `sample`, so the
    /// spline stops there; false if `MAX_PINS` are pinned or none is left.
    fn pin_near(&mut self, sample: usize) -> bool {
        if self.pins.iter().filter(|&&p| p > 0).count() >= MAX_PINS {
            return false;
        }
        let n = self.spline.len() / self.at.len();
        let span = self
            .starts
            .partition_point(|&s| s <= sample)
            .saturating_sub(1)
            .min(self.at.len() - 4);
        let along = 0.5 * (self.at[span + 1] + self.at[span + 2]);
        let path = &self.paths[self.path];
        let mut walked = 0.0;
        let mut nearest = None;
        for (w, pair) in path.chunks(n).zip(path.chunks(n).skip(1)).enumerate() {
            let w = w + 1;
            walked += rrt::distance(pair.0, pair.1);
            if w + 1 < self.pins.len() && self.pins[w] == 0 {
                let gap = (walked - along).abs();
                if nearest.is_none_or(|(_, g)| gap < g) {
                    nearest = Some((w, gap));
                }
            }
        }
        let Some((w, _)) = nearest else { return false };
        self.pins[w] = EXACT;
        true
    }

    /// The next blend to try in place of a valid spline's stops, after a check that `passed` of the
    /// last one (or of the valid spline, which starts this): the next level at the stop under way,
    /// else the widest at the next stop, restoring the stop where no blend passed. False once every
    /// stop has been tried.
    fn relax(&mut self, passed: bool) -> bool {
        let next = match self.relaxing {
            Some(w) if !passed && self.pins[w] < BLENDS => {
                self.pins[w] += 1;
                return true;
            }
            Some(w) => {
                if !passed {
                    self.pins[w] = EXACT;
                }
                w + 1
            }
            None => 1,
        };
        self.relaxing = (next..self.pins.len().saturating_sub(1)).find(|&w| self.pins[w] == EXACT);
        if let Some(w) = self.relaxing {
            self.pins[w] = 1;
        }
        self.relaxing.is_some()
    }
}

impl Search for Planning<'_> {
    fn help(&self) -> Option<Arc<Ahead>> {
        Some(self.ahead.clone())
    }

    fn request(&mut self, buffer: &mut Vec<f32>) -> Option<EdgeQuery> {
        loop {
            match &mut self.phase {
                Phase::Search(connect, keeping) => {
                    if let Some(query) = connect.request(buffer) {
                        return Some(query);
                    }
                    if connect.awaiting_order() {
                        if let Some(count) = self.interference_clear {
                            let budget = connect.remaining_iterations();
                            let spent = if budget < 2 {
                                0
                            } else {
                                count.min(budget - budget.div_ceil(3))
                            };
                            connect.resume_sampling(spent);
                            continue;
                        }
                        if let Some(priority) =
                            Priority::new(self.robot, connect, self.o.rrt.rng_seed)
                        {
                            let Phase::Search(connect, keeping) =
                                std::mem::replace(&mut self.phase, Phase::Done)
                            else {
                                unreachable!()
                            };
                            self.phase = Phase::Order(Box::new(Order {
                                connect,
                                priority,
                                keeping,
                            }));
                            continue;
                        }
                        connect.resume_sampling(0);
                        continue;
                    }
                    if connect.path.is_none() && *keeping {
                        connect.relax(self.o.rrt.max_iterations);
                        *keeping = false;
                        continue;
                    }
                    self.ordered = false;
                    self.near_line = connect.path.is_some() && connect.sampled_tube();
                    let keeping = *keeping;
                    let path = connect.path.take();
                    let blocked = connect.blocked();
                    self.finish_search(path, keeping, blocked);
                }
                Phase::Order(order) => {
                    if let Some(query) = order.priority.request(buffer) {
                        return Some(query);
                    }
                    let Phase::Order(mut order) = std::mem::replace(&mut self.phase, Phase::Done)
                    else {
                        unreachable!()
                    };
                    if let Some(path) = order.priority.take_path() {
                        self.ordered = true;
                        self.near_line =
                            order.connect.sampled_tube() || order.priority.sampled_tube();
                        let blocked = order.connect.blocked();
                        self.finish_search(Some(path), order.keeping, blocked);
                    } else {
                        if order.keeping {
                            self.interference_clear = order.priority.interference_clear();
                        }
                        order.connect.resume_sampling(order.priority.spent());
                        self.phase = Phase::Search(order.connect, order.keeping);
                    }
                }
                Phase::Simplify(simplify) => {
                    if let Some(query) = simplify.request(buffer) {
                        return Some(query);
                    }
                    let Phase::Simplify(simplify) = std::mem::replace(&mut self.phase, Phase::Done)
                    else {
                        unreachable!()
                    };
                    let (smooth, short, projector) = simplify.into_paths();
                    let (n, points) = (self.robot.dof(), self.o.control_points);
                    let ends = vec![short[..n].to_vec(), short[short.len() - n..].to_vec()];
                    let keeps = spline_keeps(&self.o.shortcut, &ends)
                        .into_iter()
                        .map(Arc::new)
                        .collect();
                    let mut fit = Fitting {
                        paths: [smooth, short],
                        ordered: self.ordered,
                        keeps,
                        round: 0,
                        path: 0,
                        pins: vec![],
                        spline: vec![0.0; points * n],
                        dense: vec![],
                        starts: vec![],
                        at: vec![0.0; points],
                        checked: vec![],
                        clear: 0,
                        from: 0,
                        relaxing: None,
                        region: self.region.clone(),
                        held: self.held.clone(),
                        projector,
                        first: vec![],
                        timed: vec![],
                    };
                    // Optimization, if any, starts from the smoothed path spread out.
                    fit.spread(self.robot, self.problem);
                    self.start = Some(fit.first.clone());
                    // A spline along a straight line runs on it.
                    if self.line_checked
                        && fit.paths[0].len() == 2 * n
                        && self.problem.start_motion.is_none()
                    {
                        spline::checked(
                            &fit.spline,
                            n,
                            self.o.validate_substeps.max(1),
                            self.o.shortcut.resolution,
                            &mut fit.dense,
                            &mut fit.starts,
                        );
                        self.chosen = Some((fit.spline, shortcut::length(&fit.dense, n)));
                        continue;
                    }
                    self.phase = Phase::Fitting(Box::new(fit));
                }
                Phase::Fitting(fit) => {
                    if let Some(query) = next_fit(self.robot, self.problem, self.o, fit, buffer) {
                        return Some(query);
                    }
                    let Phase::Fitting(fit) = std::mem::replace(&mut self.phase, Phase::Done)
                    else {
                        unreachable!()
                    };
                    if fit.ordered && self.near_line && !fit.can_grow(self.robot.dof()) {
                        self.deferred = Some((fit, self.start.take()));
                        continue;
                    }
                    self.repair(fit);
                }
                // Not yet optimized: `optimize` hands the spline over first.
                Phase::Repair(repair) if !repair.optimized => return None,
                Phase::Repair(repair) => {
                    let (n, k) = (self.robot.dof(), self.o.validate_substeps.max(1));
                    repair.optimized = false;
                    let mut spline = repair.spline.clone();
                    hold_still(&mut spline, &self.problem.start, &self.problem.hold);
                    // The last round's spline is free enough without the margin: the repair's
                    // collision cost keeps 2 cm.
                    let keep = (!repair.optimizer.finished()).then(|| repair.keep.clone());
                    let (mut dense, mut starts) = (vec![], vec![]);
                    spline::checked(
                        &spline,
                        n,
                        k,
                        repair.fit.spacing(self.o, keep.as_deref()),
                        &mut dense,
                        &mut starts,
                    );
                    let mut edges = edges::reuse(buffer);
                    edges.extend_from_slice(&dense);
                    repair.checking = Some((spline, dense));
                    return Some(EdgeQuery {
                        keep,
                        region: self.region.clone(),
                        held: self.held.clone(),
                        ..EdgeQuery::states(self.problem.world.0, edges)
                    });
                }
                // A path found near the straight line that no spline follows: the search a planner
                // without the tube would run.
                Phase::Done if self.chosen.is_none() && self.near_line => {
                    self.near_line = false;
                    self.interference_clear = None;
                    self.phase = searching(
                        self.robot,
                        self.problem,
                        self.o,
                        Sampling::JointRanges,
                        &self.ahead,
                    );
                }
                Phase::Done if self.chosen.is_none() => {
                    let (fit, start) = self.deferred.take()?;
                    self.start = start;
                    self.repair(fit);
                }
                Phase::Done => return None,
            }
        }
    }

    fn answer(&mut self, answer: usize) {
        match &mut self.phase {
            Phase::Search(connect, _) => connect.answer(answer),
            Phase::Order(order) => order.priority.answer(answer),
            Phase::Simplify(simplify) => simplify.answer(answer),
            Phase::Fitting(fit) => {
                let n = self.robot.dof();
                let answer = fit.from + answer;
                let passed = answer == fit.dense.len() / n;
                fit.clear = answer;
                if passed {
                    if fit.spline.len() == self.o.control_points * n {
                        self.start = Some(fit.spline.clone());
                    }
                    self.chosen = Some((fit.spline.clone(), shortcut::length(&fit.dense, n)));
                }
                if passed || fit.relaxing.is_some() {
                    // A moving start keeps its stops: its first spans are fitted to the motion.
                    if self.problem.start_motion.is_some() || !fit.relax(passed) {
                        self.phase = Phase::Done;
                    }
                } else if !fit.pin_near(answer) {
                    fit.path += 1;
                    fit.restart();
                }
            }
            Phase::Repair(repair) => {
                let n = self.robot.dof();
                let (spline, dense) = repair.checking.take().expect("answers follow checks");
                if answer == dense.len() / n
                    && runs_from_start(self.robot, self.problem, &spline, /* thorough */ true)
                {
                    self.chosen = Some((spline, shortcut::length(&dense, n)));
                    self.phase = Phase::Done;
                } else if repair.optimizer.finished() {
                    let Phase::Repair(repair) = std::mem::replace(&mut self.phase, Phase::Done)
                    else {
                        unreachable!()
                    };
                    // An ordered path may need extra controls for the turns between arms.
                    let mut fit = repair.fit;
                    if (!self.near_line || fit.ordered) && fit.grow(self.robot, self.problem) {
                        self.phase = Phase::Fitting(fit);
                    }
                }
            }
            Phase::Done => unreachable!("answers follow requests"),
        }
    }

    fn optimize(&mut self) -> Option<Optimize<'_>> {
        let Phase::Repair(repair) = &mut self.phase else {
            return None;
        };
        if repair.optimized || repair.optimizer.finished() {
            return None;
        }
        repair.optimized = true;
        repair.rounds += 1;
        Some(Optimize {
            world: self.problem.world.0,
            path: &mut repair.spline,
            optimizer: &mut repair.optimizer,
            through: repair.rounds,
        })
    }
}

/// Most L-BFGS steps that repair a stuck spline: a few push it off the obstacles, and many more
/// trade that clearance back for length, leaving fewer valid.
const REPAIR_ITERATIONS: u32 = 10;

/// Repairs weigh smoothness over length and keep a 2 cm margin whatever the options say: their
/// job is a spline clear of the obstacles, which the weights for shortening seeds solve
/// fewer of.
fn repairing(o: &PlanSettings) -> PlanSettings {
    let collision = CollisionWeights {
        margin: 0.02,
        ..o.collision
    };
    PlanSettings {
        iterations: REPAIR_ITERATIONS,
        acceleration_weight: 50.0,
        velocity_weight: 2.0,
        collision,
        ..*o
    }
}

/// Searched paths within this fraction of the straight line between their ends are not optimized:
/// no seed could be much shorter.
const OPTIMIZE_SLACK: f32 = 0.02;

/// Trajectory optimization of `o.seeds` seeds per problem into seeds 1 onward: the searched
/// spline where there is one, straight lines to the goal and its equivalents, and bends through
/// random via points. Problems whose searched spline is within `OPTIMIZE_SLACK` of straight keep
/// it, unless it grew: they were optimized before it could. Problems whose start or goal is
/// confirmed in collision are skipped: their endpoints stay pinned, so no optimized
/// seed can clear them.
fn optimize(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    result: &mut PlanResult,
    searched: &[Option<Vec<f32>>],
    o: &PlanSettings,
    deadline: Option<Instant>,
) -> Result<()> {
    let robot = device.robot();
    let (n, points) = (robot.dof(), o.control_points);
    let near_straight = |pi: usize| {
        let item = pi * result.seeds;
        let searched = &result.paths[item];
        result.valid[item]
            && searched.len() == points * n
            // From the start itself: a moving start's first control point lies behind it.
            && result.length[item]
                <= rrt::distance(&problems[pi].start, &searched[searched.len() - n..])
                    * (1.0 + OPTIMIZE_SLACK)
    };
    let wanted: Vec<usize> = (0..problems.len())
        .filter(|&pi| result.failures[pi].is_none() && !near_straight(pi))
        .collect();
    if wanted.is_empty() {
        return Ok(());
    }
    let mut paths = JointPaths::zeros(wanted.len() * o.seeds, points, n);
    let mut item_world = Vec::with_capacity(paths.len());
    // A constrained problem's seeds keep its constraints as a cost, inset as projection lands, and
    // are checked against them as given.
    let (mut item_inset, mut item_bounds) = (vec![], vec![]);
    for (w, &pi) in wanted.iter().enumerate() {
        let p = &problems[pi];
        let constrained = !p.constraints.is_empty();
        let inset = constrained.then(|| Arc::new(Region::inset(robot, &p.constraints)));
        let bounds = constrained.then(|| Arc::new(Region::new(robot, &p.constraints)));
        item_inset.extend(std::iter::repeat_n(inset, o.seeds));
        item_bounds.extend(std::iter::repeat_n(bounds, o.seeds));
        let goal = p.goal.joints().expect(RESOLVED);
        let goals = robot.goal_variants(&p.start, goal);
        let lines_from = usize::from(searched[pi].is_some());
        let mut rng = Rng::for_problem(o.rng_seed, p.start.iter().chain(goal).copied());
        for s in 0..o.seeds {
            let path = paths.path_mut(w * o.seeds + s);
            match &searched[pi] {
                Some(spline) if s == 0 => path.copy_from_slice(spline),
                _ => {
                    let line = s - lines_from;
                    let (goal, straight) = match goals.get(line) {
                        Some(goal) => (goal, true),
                        None => (&goals[0], false),
                    };
                    seed_path(robot, &p.start, goal, straight, &mut rng, path);
                    if let Some(m) = &p.start_motion {
                        continue_motion(robot, &p.start, goal, m, 1.0, path);
                    }
                }
            }
            item_world.push(p.world);
        }
    }
    device.trajopt(worlds, &item_world, &item_inset, &mut paths, o, deadline)?;
    for (w, &pi) in wanted.iter().enumerate() {
        for s in 0..o.seeds {
            hold_still(
                paths.path_mut(w * o.seeds + s),
                &problems[pi].start,
                &problems[pi].hold,
            );
        }
    }
    let (clearance, lengths) = validate(device, worlds, &paths, &item_world, &item_bounds, o)?;
    for (w, &pi) in wanted.iter().enumerate() {
        for s in 0..o.seeds {
            let (from, to) = (w * o.seeds + s, pi * result.seeds + 1 + s);
            result.paths[to] = paths.path(from).to_vec();
            result.valid[to] = clearance[from] >= 0.0;
            result.length[to] = lengths[from];
        }
    }
    Ok(())
}

/// The smallest clearance along each path past what it must keep, at the samples searched splines
/// are checked at (`spline::checked`): from the world, the least margin searched splines keep
/// (`shortcut.clearance`, at most `SPLINE_MARGIN`), ramped from the curve's ends as the shortcuts
/// ramp theirs; between its links, `SPLINE_MARGIN`, ramped alike. NaN where a sample breaks the
/// path's constraints (`item_bounds`). And each path's length at those samples, as searched
/// splines' are measured.
fn validate(
    device: &Device,
    worlds: &Worlds,
    paths: &JointPaths,
    item_world: &[WorldId],
    item_bounds: &[Option<Arc<Region>>],
    o: &PlanSettings,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (n, items) = (paths.dof, paths.len());
    let k = o.validate_substeps.max(1);
    let (mut dense, mut dense_world, mut from) = (vec![], vec![], vec![0]);
    let (mut samples, mut starts) = (vec![], vec![]);
    for (item, &world) in item_world.iter().enumerate() {
        let (cp, spacing) = (paths.path(item), o.shortcut.resolution);
        spline::checked(cp, n, k, spacing, &mut samples, &mut starts);
        dense.extend_from_slice(&samples);
        dense_world.extend(std::iter::repeat_n(world, samples.len() / n));
        from.push(dense.len() / n);
    }
    let item = |i: usize| &dense[from[i] * n..from[i + 1] * n];
    // The last round that keeps links apart.
    let rounds = spline_keeps(&o.shortcut, &[]);
    let rule = rounds[rounds.len() - 2].clone();
    // Clearances exact up to what it keeps: past that, a link's bounding sphere's gap stands in.
    let gated = CollisionWeights {
        margin: rule.clearance,
        self_margin: rule.apart,
        ..CollisionWeights::NONE
    };
    let clear = device.evaluate(worlds, &dense_world, &dense, &gated)?;
    let robot = device.robot();
    let keeps: Vec<bool> = device.install(|| {
        (0..items)
            .into_par_iter()
            .map(|i| {
                item_bounds[i].as_ref().is_none_or(|b| {
                    let mut fk = Fk::new(robot.links.len());
                    item(i).chunks(n).all(|q| {
                        robot.fk_into(q, &mut fk);
                        b.contains(&fk)
                    })
                })
            })
            .collect()
    });
    let mut guard_checks: Vec<(usize, f32, GuardCheck)> = vec![];
    let mut min_clearance: Vec<f32> = (0..items)
        .map(|i| {
            if !keeps[i] {
                return f32::NAN;
            }
            let q = item(i);
            let keep = Keep {
                ends: vec![q[..n].to_vec(), q[q.len() - n..].to_vec()],
                ..rule.clone()
            };
            let guarded = device.guarded(worlds, item_world[i]);
            let mut raw_min = f32::INFINITY;
            let min = (from[i]..from[i + 1])
                .map(|s| {
                    let q = &dense[s * n..(s + 1) * n];
                    let self_gap = clear.self_clearance[s] - keep.apart_margin(q);
                    raw_min = raw_min.min(clear.world_clearance[s]).min(self_gap);
                    let world = clear.world_clearance[s] - keep.margin(q);
                    world.min(self_gap)
                })
                // NaN marks the path invalid rather than vanishing in a minimum.
                .fold(f32::INFINITY, |m, c| {
                    if m.is_nan() || c.is_nan() {
                        f32::NAN
                    } else {
                        m.min(c)
                    }
                });
            // In a guarded world, a sample with `0 <= world_clearance < keep.margin(q)` may pass
            // per-pair guard margins even though subtracting `keep.margin(q)` from the minimum
            // makes it negative: verify against `Lanes::keeps_with` via `device.search`.
            if guarded && min < 0.0 && raw_min >= 0.0 {
                guard_checks.push((
                    i,
                    raw_min,
                    GuardCheck {
                        query: Some(EdgeQuery {
                            keep: Some(Arc::new(keep)),
                            ..EdgeQuery::states(item_world[i].0, q.to_vec())
                        }),
                        total: from[i + 1] - from[i],
                        ok: false,
                    },
                ));
            }
            min
        })
        .collect();
    if !guard_checks.is_empty() {
        let mut refs: Vec<&mut dyn Search> = guard_checks
            .iter_mut()
            .map(|(_, _, check)| check as &mut dyn Search)
            .collect();
        device.search(worlds, &mut refs, None)?;
        for (i, raw_min, check) in guard_checks {
            if check.ok {
                min_clearance[i] = raw_min;
            }
        }
    }
    let lengths = (0..items).map(|i| shortcut::length(item(i), n)).collect();
    Ok((min_clearance, lengths))
}

/// Checks one path's dense samples against `Lanes::keeps_with` for worlds with guarded touches.
struct GuardCheck {
    query: Option<EdgeQuery>,
    total: usize,
    ok: bool,
}

impl Search for GuardCheck {
    fn request(&mut self, _buffer: &mut Vec<f32>) -> Option<EdgeQuery> {
        self.query.take()
    }

    fn answer(&mut self, answer: usize) {
        self.ok = answer == self.total;
    }
}

/// Sets every control point's `hold` joints to `start`'s values: optimization moves every joint,
/// and the check that follows decides whether the path still holds.
fn hold_still(path: &mut [f32], start: &[f32], hold: &[usize]) {
    for point in path.chunks_mut(start.len()) {
        for &j in hold {
            point[j] = start[j];
        }
    }
}

/// B-spline control points along a waypoint path, three at each of its ends and of its `pinned`
/// waypoints, and the rest spread along it by arc length between them (the curve cuts the corners
/// there). A waypoint pinned at level `1..=BLENDS` gets its three on the path a blend before it, at
/// it and a blend after it, so the curve turns within the blend without stopping: the first blend
/// is the free control points' spacing, or half the shorter edge at the waypoint if less (as TOTG's
/// blends use at most half of either edge), and each level a quarter of the last. At the ends and
/// at `EXACT` the three coincide: the curve passes through, stopping there. `at` gets each control
/// point's distance along the path. With nothing pinned the control points spread along the whole
/// path; with every waypoint pinned `EXACT` the curve runs exactly along it. With `through`, a
/// constrained path's projection, the free control points move so that the curve passes through
/// the points they were placed at, within the robot's joint limits (`through_knots`); under tight
/// constraints (`Projector::tight`), which a point between waypoints, on the straight edge, can
/// leave, those points are projected into them first. False if the pins need more control points
/// than `out` holds.
fn fit_spline(
    path: &[f32],
    n: usize,
    pinned: &[u8],
    mut through: Option<&mut Projector<'_>>,
    out: &mut [f32],
    at: &mut [f32],
) -> bool {
    let (waypoints, count) = (path.len() / n, out.len() / n);
    let point = |w: usize| &path[w * n..(w + 1) * n];
    let mut along = vec![0.0; waypoints];
    for w in 1..waypoints {
        along[w] = along[w - 1] + rrt::distance(point(w - 1), point(w));
    }
    let last = waypoints - 1;
    let spacing = along[last] / count.saturating_sub(5).max(1) as f32;
    let blend = |w: usize| {
        if w == 0 || w == last || pinned[w] >= EXACT {
            return 0.0;
        }
        let room = 0.5 * (along[w] - along[w - 1]).min(along[w + 1] - along[w]);
        spacing.min(room) * 0.25f32.powi(i32::from(pinned[w]) - 1)
    };
    let pins: Vec<(usize, f32)> = (0..waypoints)
        .filter(|&w| w == 0 || w == last || pinned[w] > 0)
        .map(|w| (w, blend(w)))
        .collect();
    let Some(free) = count.checked_sub(3 * pins.len()) else {
        return false;
    };
    // Free control points per stretch between pins' blends, in proportion to its length (largest
    // remainders, so the counts add up).
    let stretch: Vec<f32> = pins
        .windows(2)
        .map(|p| (along[p[1].0] - p[1].1) - (along[p[0].0] + p[0].1))
        .collect();
    let total = stretch.iter().sum::<f32>().max(1e-9);
    let share = |i: usize| free as f32 * stretch[i] / total;
    let mut counts: Vec<usize> = (0..stretch.len()).map(|i| share(i) as usize).collect();
    while counts.iter().sum::<usize>() < free {
        let i = (0..stretch.len()).max_by(|&a, &b| {
            (share(a) - counts[a] as f32).total_cmp(&(share(b) - counts[b] as f32))
        });
        counts[i.expect("a path has two ends")] += 1;
    }
    let mut t = 0;
    let (mut q, mut projected) = (vec![0.0; n], vec![0.0; n]);
    let mut put = |q: &[f32], s: f32, t: &mut usize| {
        out[*t * n..(*t + 1) * n].copy_from_slice(q);
        at[*t] = s;
        *t += 1;
    };
    let mut free = vec![];
    for (i, &(pin, blend)) in pins.iter().enumerate() {
        // Without a blend, the three are the waypoint itself, copied bit-exact.
        for offset in [-blend, 0.0, blend] {
            if offset == 0.0 {
                put(point(pin), along[pin], &mut t);
            } else {
                shortcut::locate(path, n, along[pin] + offset, &mut q);
                put(&q, along[pin] + offset, &mut t);
            }
        }
        let first = t;
        for c in 1..=counts.get(i).copied().unwrap_or(0) {
            let s = along[pin] + blend + stretch[i] * c as f32 / (counts[i] + 1) as f32;
            shortcut::locate(path, n, s, &mut q);
            if let Some(projector) = through.as_mut().filter(|p| p.tight()) {
                projected.clone_from(&q);
                if projector.project(&mut projected) {
                    q.clone_from(&projected);
                }
            }
            put(&q, s, &mut t);
        }
        if through.is_some() {
            free.push(first..t);
        }
    }
    if let Some(projector) = through {
        for stretch in free {
            through_knots(out, n, stretch, projector.robot());
        }
    }
    true
}

/// Moves the control points `free` (between fixed ones) so that the curve passes, at each one's
/// knot, through where it was: a uniform cubic B-spline is at `(c[k-1] + 4 c[k] + c[k+1]) / 6`
/// there, a tridiagonal system solved per joint (Thomas' algorithm). A curve through points on a
/// path strays from it between them by the fourth power of their spacing, against the square for
/// control points on the path, which cut its corners. A joint that does not change over the
/// stretch keeps its values bit for bit, and solved control points past a joint's limits in `robot`
/// are clamped to them: the curve stays within the range of its control points.
fn through_knots(out: &mut [f32], n: usize, free: std::ops::Range<usize>, robot: &Robot) {
    let (a, b) = (free.start, free.end);
    if a == b {
        return;
    }
    let m = b - a;
    let (mut upper, mut rhs) = (vec![0.0; m], vec![0.0; m]);
    for j in 0..n {
        let value = |k: usize| out[k * n + j];
        if (a - 1..=b).all(|k| value(k) == value(a)) {
            continue;
        }
        // Forward sweep over 4 c[k] + c[k+1] + c[k-1] = 6 d[k], the fixed neighbours moved right.
        let mut previous = (0.0, 0.0);
        for i in 0..m {
            let k = a + i;
            let mut d = 6.0 * value(k);
            if i == 0 {
                d -= value(a - 1);
            }
            if i + 1 == m {
                d -= value(b);
            }
            let diagonal = 4.0 - previous.0;
            upper[i] = if i + 1 < m { 1.0 / diagonal } else { 0.0 };
            rhs[i] = (d - previous.1) / diagonal;
            previous = (upper[i], rhs[i]);
        }
        for i in (0..m).rev() {
            let next = if i + 1 < m {
                out[(a + i + 1) * n + j]
            } else {
                0.0
            };
            out[(a + i) * n + j] = rhs[i] - upper[i] * next;
        }
        let [lo, hi] = robot.bounds(j);
        for k in a..b {
            out[k * n + j] = out[k * n + j].clamp(lo, hi);
        }
    }
}

/// Pins `path`'s first three control points so the spline leaves `start` with `motion`'s velocity
/// and acceleration at the knot interval uniform timing gives a straight path to `goal` (see
/// [`crate::Timing::start`]), at `longer` times the knot interval chosen for it.
fn continue_motion(
    robot: &Robot,
    start: &[f32],
    goal: &[f32],
    motion: &StartMotion,
    longer: f32,
    path: &mut [f32],
) {
    let n = start.len();
    let mut straight = vec![0.0; path.len()];
    for (t, q) in straight.chunks_mut(n).enumerate() {
        let u = (t.saturating_sub(2) as f32 / (path.len() / n - 5) as f32).min(1.0);
        for (j, v) in q.iter_mut().enumerate() {
            *v = start[j] + (goal[j] - start[j]) * u;
        }
    }
    // A quarter slower than the straight path allows, leaving room for the bends optimization adds;
    // a straight path that does not move still needs a time scale to leave its start with. A fast
    // start needs longer: changing its velocity takes about |v| / a, and the spline's first spans
    // must last that long to turn within the jerk limit (jerk grows with the cube of the speed
    // through them).
    let (v, a) = (&motion.velocity, &motion.acceleration);
    let turn = (0..n)
        .map(|j| v[j].abs() / robot.max_acceleration[j])
        .fold(0.0, f32::max);
    let h0 = longer
        * (1.25 * crate::timing::uniform_knot(robot, &straight))
            .max(turn)
            .max(1e-2);
    for j in 0..n {
        path[j] = start[j] - v[j] * h0 + a[j] * h0 * h0 / 3.0;
        path[n + j] = start[j] - a[j] * h0 * h0 / 6.0;
        path[2 * n + j] = start[j] + v[j] * h0 + a[j] * h0 * h0 / 3.0;
    }
}

/// [`runs_from_start`] for a fit's spline, timing each spline once: the fit's later rounds, and its
/// second path where it matches the first, try the same splines again, and their timing decides the
/// same. `timed` holds the splines decided so far, as bits.
fn runs_from_start_once(
    robot: &Robot,
    problem: &PlanProblem,
    spline: &[f32],
    thorough: bool,
    timed: &mut Vec<(Vec<u32>, bool, bool)>,
) -> bool {
    let bits = || spline.iter().map(|v| v.to_bits());
    let seen = timed
        .iter()
        .find(|(s, t, _)| *t == thorough && s.iter().copied().eq(bits()));
    if let Some(&(_, _, runs)) = seen {
        return runs;
    }
    let runs = runs_from_start(robot, problem, spline, thorough);
    timed.push((bits().collect(), thorough, runs));
    runs
}

/// Control points on the straight line from `start` to `goal`, or bent through a random via point.
/// The first three and last three are the start and goal.
fn seed_path(
    robot: &Robot,
    start: &[f32],
    goal: &[f32],
    straight: bool,
    rng: &mut Rng,
    out: &mut [f32],
) {
    let n = start.len();
    let t_count = out.len() / n;
    let (via_u, via): (f32, Vec<f32>) = if straight {
        (0.5, (0..n).map(|j| 0.5 * (start[j] + goal[j])).collect())
    } else {
        let u = rng.range(0.3, 0.7);
        let alpha = rng.range(0.2, 0.6);
        let via = (0..n)
            .map(|j| {
                let mid = start[j] + u * (goal[j] - start[j]);
                mid + alpha * (rng.range(robot.lower[j], robot.upper[j]) - mid)
            })
            .collect();
        (u, via)
    };
    // Free control points 3..t_count - 3 spread evenly along the seed between the pinned ends.
    for t in 3..t_count - 3 {
        let u = (t - 2) as f32 / (t_count - 5) as f32;
        for j in 0..n {
            out[t * n + j] = if u <= via_u {
                start[j] + (via[j] - start[j]) * (u / via_u)
            } else {
                via[j] + (goal[j] - via[j]) * ((u - via_u) / (1.0 - via_u))
            };
        }
    }
    // Copied, not interpolated, so they stay bit-exact.
    for t in 0..3 {
        out[t * n..(t + 1) * n].copy_from_slice(start);
        out[(t_count - 1 - t) * n..(t_count - t) * n].copy_from_slice(goal);
    }
}

#[cfg(test)]
mod tests {

    use glam::{Quat, Vec3};

    use super::*;
    use crate::robot::RobotOptions;
    use crate::types::ObstacleId;
    use crate::{Obstacle, Timing, World, common, fixtures};

    /// The control points pass through the ends and every pinned waypoint, and with every
    /// waypoint pinned the curve runs along the path; without pins they spread evenly along it.
    #[test]
    fn splines_pass_through_their_pinned_waypoints() {
        let n = 2;
        let path = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0];
        let (mut out, mut at) = (vec![0.0; 24 * n], vec![0.0; 24]);
        let k = 16;
        let mut dense = vec![0.0; (21 * k + 1) * n];
        let near = |dense: &[f32], q: &[f32]| dense.chunks(n).any(|d| rrt::distance(d, q) < 1e-4);
        for pinned in [[0, EXACT, 0, EXACT, 0], [0, 0, EXACT, 0, 0]] {
            assert!(fit_spline(&path, n, &pinned, None, &mut out, &mut at));
            spline::dense(&out, n, k, &mut dense);
            for (w, q) in path.chunks(n).enumerate() {
                let must = w == 0 || w == 4 || pinned[w] == EXACT;
                assert!(
                    !must || near(&dense, q),
                    "the spline misses pinned waypoint {w} ({pinned:?})"
                );
            }
            assert!(
                at.windows(2).all(|a| a[0] <= a[1]),
                "control points out of order along the path"
            );
        }
        // Every waypoint pinned: each dense sample lies on the path.
        assert!(fit_spline(&path, n, &[EXACT; 5], None, &mut out, &mut at));
        spline::dense(&out, n, k, &mut dense);
        let on_path = |d: &[f32]| {
            (0..4).any(|e| {
                let (a, b) = (&path[e * n..(e + 1) * n], &path[(e + 1) * n..(e + 2) * n]);
                ((d[0] - a[0]) * (b[1] - a[1]) - (d[1] - a[1]) * (b[0] - a[0])).abs() < 1e-5
                    && (0..n)
                        .all(|j| d[j] >= a[j].min(b[j]) - 1e-5 && d[j] <= a[j].max(b[j]) + 1e-5)
            })
        };
        assert!(
            dense.chunks(n).all(on_path),
            "a fully pinned spline leaves its path"
        );
        // No pins: the free control points are evenly spaced along the path, cutting its corners.
        assert!(fit_spline(&path, n, &[0; 5], None, &mut out, &mut at));
        let gaps: Vec<f32> = at[3..21].windows(2).map(|a| a[1] - a[0]).collect();
        assert!(
            gaps.iter().all(|g| (g - gaps[0]).abs() < 1e-5),
            "free control points not even: {gaps:?}"
        );
        // Too many pins for the control points.
        assert!(!fit_spline(
            &path,
            n,
            &[EXACT; 5],
            None,
            &mut vec![0.0; 12 * n],
            &mut [0.0; 12]
        ));
    }

    /// A constrained spline passes through points inside its constraints, its free control points
    /// placed along the path and projected before the curve is solved through them: on three
    /// waypoints the pinned right hand of two Pandas follows (`pinned_pandas`), whose straight
    /// edges leave the 2 mm floor, the curve keeps it at every free control point's knot.
    #[test]
    fn constrained_splines_pass_through_points_inside_their_constraints() {
        let (robot, pinned, start) = crate::constraint::pinned_pandas();
        let mut projector = Projector::new(&robot, &[pinned], &[]);
        let n = robot.dof();
        let mut path = start.clone();
        let mut q = start;
        for turn in 1..=10 {
            q[0] += 0.15;
            assert!(projector.project(&mut q), "the right arm follows the left");
            if turn % 5 == 0 {
                path.extend_from_slice(&q);
            }
        }
        let middle: Vec<f32> = (0..n).map(|j| 0.5 * (path[j] + path[n + j])).collect();
        assert!(!projector.keeps(&middle), "the first edge keeps the bounds");
        let points = 12;
        let (mut out, mut at) = (vec![0.0; points * n], vec![0.0; points]);
        assert!(fit_spline(
            &path,
            n,
            &[0; 3],
            Some(&mut projector),
            &mut out,
            &mut at
        ));
        for k in 3..points - 3 {
            let c = |i: usize| &out[i * n..(i + 1) * n];
            let knot: Vec<f32> = (0..n)
                .map(|j| (c(k - 1)[j] + 4.0 * c(k)[j] + c(k + 1)[j]) / 6.0)
                .collect();
            assert!(
                projector.keeps(&knot),
                "the curve leaves the bounds at knot {k}"
            );
        }
    }

    /// Validation refuses a path clear of the world where a sample breaks its constraints: the
    /// Panda's hand tilted 0.6 rad on the way between two states that keep it level.
    #[test]
    fn validation_refuses_paths_that_break_their_constraints() {
        use crate::constraint::HandConstraint;
        use crate::world::World;

        let robot = fitted_panda();
        let device = Device::cpu(&robot).unwrap();
        let worlds = device.upload(&[World::default()]).unwrap();
        let (n, start) = (robot.dof(), robot.default_q().to_vec());
        let mut tilted = start.clone();
        tilted[5] += 0.6;
        let mut paths = JointPaths::zeros(1, 11, n);
        for (k, point) in paths.path_mut(0).chunks_mut(n).enumerate() {
            point.copy_from_slice(if (3..8).contains(&k) { &tilted } else { &start });
        }
        let level = HandConstraint {
            tilt: 0.1,
            ..HandConstraint::new(Hand(0), robot.ee_pose(&start, Hand(0)))
        };
        let bounds = Some(Arc::new(Region::new(&robot, &[level])));
        let o = PlanSettings::default();
        let (free, _) = validate(&device, &worlds, &paths, &[WorldId(0)], &[None], &o).unwrap();
        let (kept, _) = validate(&device, &worlds, &paths, &[WorldId(0)], &[bounds], &o).unwrap();
        assert!(free[0] >= 0.0, "the path is clear of the world");
        assert!(kept[0].is_nan(), "the tilted path is valid: {}", kept[0]);
    }

    /// Validation accepts a path sliding 1 mm above a negative guard (less than `SPLINE_MARGIN =
    /// 2 mm`) while still rejecting an unguarded obstacle 1 mm away.
    #[test]
    fn validation_accepts_guarded_sliding_paths_below_spline_margin() {
        use glam::Vec3;

        use crate::world::{Obstacle, Touch, World};

        let robot = fitted_panda();
        let device = Device::cpu(&robot).unwrap();
        let (n, start) = (robot.dof(), robot.default_q().to_vec());
        let hand = robot.ee_pose(&start, Hand(0));
        let tip_z = robot
            .hand_spheres(Hand(0))
            .iter()
            .map(|s| (hand.position + hand.rotation * s.center).z - s.radius)
            .fold(f32::INFINITY, f32::min);
        let half_z = 0.02;
        // Pure base-yaw motion keeps Z constant along the entire path; 1.0 rad travel puts the
        // midpoint past `clearance_ramp` so `keep.margin(q)` reaches full `SPLINE_MARGIN` (2 mm).
        let mut end = start.clone();
        end[0] += 1.0;
        let mut mid = start.clone();
        mid[0] += 0.5;
        let mid_hand = robot.ee_pose(&mid, Hand(0));
        // World 0: pad 6 mm above tip_z with guard -7 mm (+1 mm past guard, < 2 mm SPLINE_MARGIN).
        let mut guarded = World::new(vec![Obstacle::cuboid(
            Vec3::new(
                mid_hand.position.x,
                mid_hand.position.y,
                tip_z + 0.006 - half_z,
            ),
            Vec3::new(0.25, 0.25, half_z),
        )]);
        guarded[ObstacleId(0)].touch.push(Touch {
            clearance: Some(-0.007),
            ..Touch::new(robot.hand_links(Hand(0)))
        });
        // World 1: unguarded pad 1 mm below tip_z (+1 mm clearance, < 2 mm SPLINE_MARGIN).
        let unguarded = World::new(vec![Obstacle::cuboid(
            Vec3::new(
                mid_hand.position.x,
                mid_hand.position.y,
                tip_z - 0.001 - half_z,
            ),
            Vec3::new(0.25, 0.25, half_z),
        )]);
        let worlds = device.upload(&[guarded, unguarded]).unwrap();
        let mut paths = JointPaths::zeros(2, 11, n);
        for item in 0..2 {
            for (k, point) in paths.path_mut(item).chunks_mut(n).enumerate() {
                let t = k as f32 / 10.0;
                for j in 0..n {
                    point[j] = start[j] + (end[j] - start[j]) * t;
                }
            }
        }
        let o = PlanSettings::default();
        let (clear, _) = validate(
            &device,
            &worlds,
            &paths,
            &[WorldId(0), WorldId(1)],
            &[None, None],
            &o,
        )
        .unwrap();
        assert!(
            clear[0] >= 0.0,
            "guarded slide at +1 mm must validate: {}",
            clear[0]
        );
        assert!(
            clear[1] < 0.0,
            "unguarded obstacle at +1 mm (< 2 mm spline margin) must fail: {}",
            clear[1]
        );
    }

    /// A problem searched to within `OPTIMIZE_SLACK` of its straight line keeps its spline without
    /// optimization, unless the spline grew: no spline at the seeds' count followed the path, and
    /// the seeds were optimized before splines grew.
    #[test]
    fn grown_splines_near_the_straight_line_are_optimized() {
        use crate::world::World;

        let robot = fitted_panda();
        let device = Device::cpu(&robot).unwrap();
        let worlds = device.upload(&[World::default()]).unwrap();
        let (n, start) = (robot.dof(), robot.default_q().to_vec());
        let mut goal = start.clone();
        goal[0] += 1.0;
        let o = PlanSettings {
            seeds: 2,
            ..PlanSettings::default()
        };
        let straight = |points: usize| {
            let mut path = vec![0.0; points * n];
            seed_path(&robot, &start, &goal, true, &mut Rng::new(0), &mut path);
            path
        };
        let base = straight(o.control_points);
        for (searched, optimized) in [
            (base.clone(), false),
            (straight(2 * o.control_points), true),
        ] {
            let mut result = PlanResult {
                timed: Vec::new(),
                seeds: 1 + o.seeds,
                paths: vec![searched, vec![], vec![]],
                valid: vec![true, false, false],
                length: vec![1.0, f32::INFINITY, f32::INFINITY],
                failures: vec![None],
            };
            optimize(
                &device,
                &worlds,
                &[PlanProblem::new(start.clone(), goal.clone())],
                &mut result,
                &[Some(base.clone())],
                &o,
                None,
            )
            .unwrap();
            let seeded = result.paths[1..].iter().filter(|p| !p.is_empty()).count();
            assert_eq!(
                seeded,
                if optimized { o.seeds } else { 0 },
                "a straight spline of {} control points",
                result.paths[0].len() / n
            );
        }
    }

    /// A joint whose range spans more than a turn may end a turn away, unless it is held.
    #[test]
    fn search_goals_never_turn_held_joints() {
        let ur5e = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/ur5e/ur_description/urdf/ur5e.urdf"
        );
        let robot = Robot::load(ur5e, &RobotOptions::default()).unwrap();
        let start = vec![0.2; 6];
        let goal = vec![1.0, 0.2, 0.5, 0.2, -1.0, 0.2];
        let hold = vec![1, 3, 5];
        let problem = |hold: &[usize]| PlanProblem {
            hold: hold.to_vec(),
            ..PlanProblem::new(start.clone(), goal.clone())
        };
        let (held, free) = (
            search_goals(&robot, &problem(&hold)),
            search_goals(&robot, &problem(&[])),
        );
        assert!(
            held.len() > 1,
            "the moving joints should have variants a turn away"
        );
        assert!(
            free.len() > held.len(),
            "turning held joints should add variants"
        );
        for g in &held {
            assert!(
                hold.iter().all(|&j| g[j] == start[j]),
                "a goal turns a held joint: {g:?}"
            );
        }
    }

    /// After a change, a check starts no later than the first dense sample that changed, and runs
    /// to the end: the samples before it are ones the last check passed.
    #[test]
    fn rechecks_start_where_the_spline_changed() {
        let robot = fixtures::panda();
        let n = robot.dof();
        let path: Vec<f32> = (0..6)
            .flat_map(|w| (0..n).map(move |j| 0.5 * ((j + 1) as f32 * w as f32 * 0.5).sin()))
            .collect();
        let (start, goal) = (path[..n].to_vec(), path[path.len() - n..].to_vec());
        let problem = PlanProblem::new(start, goal);
        let o = PlanSettings::default();
        let keep = Arc::new(Keep {
            clearance: 0.0,
            apart: 0.0,
            ramp: 1.0,
            ends: vec![],
        });
        let points = o.control_points;
        let mut fit = Fitting {
            ordered: false,
            paths: [path.clone(), path],
            keeps: vec![keep],
            round: 0,
            path: 0,
            pins: vec![],
            spline: vec![0.0; points * n],
            dense: vec![],
            starts: vec![],
            at: vec![0.0; points],
            checked: vec![],
            clear: 0,
            from: 0,
            relaxing: None,
            region: None,
            held: None,
            projector: None,
            first: vec![],
            timed: vec![],
        };
        fit.restart();
        let mut buffer = vec![];
        let query = next_fit(&robot, &problem, &o, &mut fit, &mut buffer).unwrap();
        assert_eq!(
            (fit.from, query.edges.len()),
            (0, fit.dense.len()),
            "the first check covers every sample"
        );
        // A stop, then blends in its place, then another stop, each after a check that passed.
        for (w, pin) in [(3, EXACT), (3, 1), (3, 2), (2, EXACT), (4, EXACT), (4, 1)] {
            let before = fit.dense.clone();
            fit.clear = before.len() / n;
            fit.pins[w] = pin;
            let query = next_fit(&robot, &problem, &o, &mut fit, &mut buffer).unwrap();
            let changed = before
                .chunks(n)
                .zip(fit.dense.chunks(n))
                .position(|(a, b)| a != b);
            let changed = changed.unwrap_or_else(|| before.len().min(fit.dense.len()) / n);
            assert!(
                fit.from <= changed,
                "pin {pin} at {w}: the check starts at {} past a change at {changed}",
                fit.from
            );
            assert_eq!(
                query.edges,
                fit.dense[fit.from * n..],
                "pin {pin} at {w}: the check stops short"
            );
        }
        fit.ordered = true;
        fit.spread(&robot, &problem);
        let expected = next_fit(&robot, &problem, &o, &mut fit, &mut buffer)
            .unwrap()
            .edges;
        let mut coarse = vec![];
        spline::checked(
            &fit.first,
            n,
            o.validate_substeps,
            o.shortcut.resolution,
            &mut coarse,
            &mut vec![],
        );
        assert!(
            expected.len() > coarse.len(),
            "the fit must test points between ordinary samples"
        );
        let mut planning = Planning::new(&robot, &problem, &o, Arc::default());
        planning.near_line = true;
        planning.phase = Phase::Fitting(Box::new(fit));
        let mut retried = false;
        while planning.request(&mut buffer).is_some() {
            retried |= matches!(planning.phase, Phase::Search(..));
            planning.answer(0);
        }
        assert!(
            retried,
            "the sampled path must try joint ranges before its last repair"
        );
        assert!(
            planning.optimize().is_some(),
            "failed fits must reach repair"
        );
        let repaired = planning
            .request(&mut buffer)
            .expect("repair checks the optimizer's spline");
        assert!(
            repaired.edges == expected,
            "repair of the same spline lost margin-free samples"
        );
    }

    /// The splines double their control points while fewer are free than the longer of the two
    /// paths has waypoints, each time starting over spread along the smoothed path, unpinned.
    #[test]
    fn splines_grow_until_as_dense_as_their_waypoints() {
        let robot = fitted_panda();
        let n = robot.dof();
        let zigzag = |waypoints: usize| -> Vec<f32> {
            (0..waypoints)
                .flat_map(|w| (0..n).map(move |j| 0.1 * w as f32 + 0.05 * ((w + j) % 2) as f32))
                .collect()
        };
        // Either path may be the longer one.
        for (smoothed, shortcut) in [(20, 25), (25, 20)] {
            let (smooth, short) = (zigzag(smoothed), zigzag(shortcut));
            let problem =
                PlanProblem::new(smooth[..n].to_vec(), smooth[smooth.len() - n..].to_vec());
            let mut fit = Fitting {
                ordered: false,
                paths: [smooth.clone(), short],
                keeps: vec![],
                round: 1,
                path: 1,
                pins: vec![],
                spline: vec![0.0; 7 * n],
                dense: vec![],
                starts: vec![],
                at: vec![0.0; 7],
                checked: vec![],
                clear: 0,
                from: 0,
                relaxing: None,
                region: None,
                held: None,
                projector: None,
                first: vec![],
                timed: vec![],
            };
            let mut counts = vec![fit.at.len()];
            while counts.len() < 8 && fit.grow(&robot, &problem) {
                counts.push(fit.at.len());
                assert_eq!((fit.round, fit.path), (0, 0), "growing starts over");
                assert!(
                    fit.pins.len() == smoothed && fit.pins.iter().all(|&p| p == 0),
                    "growing unpins every waypoint of the smoothed path"
                );
                let (mut spread, mut at) = (vec![0.0; fit.spline.len()], vec![0.0; fit.at.len()]);
                assert!(fit_spline(
                    &smooth,
                    n,
                    &fit.pins,
                    None,
                    &mut spread,
                    &mut at
                ));
                assert!(
                    fit.spline == spread && fit.first == spread,
                    "the grown spline is not the smoothed path spread out"
                );
            }
            // 1, 8 and 22 free control points are fewer than 25 waypoints; 50 are not.
            assert_eq!(
                counts,
                [7, 14, 28, 56],
                "{smoothed} and {shortcut} waypoints"
            );
        }
    }

    /// A blended pin draws the curve in around its corner without stopping it there, closer at each
    /// level; only `EXACT` passes through, stopping.
    #[test]
    fn blended_pins_turn_without_stopping() {
        let n = 2;
        let path = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let (mut out, mut at) = (vec![0.0; 24 * n], vec![0.0; 24]);
        let k = 64;
        let mut dense = vec![0.0; (21 * k + 1) * n];
        let mut gaps = vec![];
        for level in 0..=EXACT {
            assert!(fit_spline(
                &path,
                n,
                &[0, level, 0],
                None,
                &mut out,
                &mut at
            ));
            assert!(
                at.windows(2).all(|a| a[0] <= a[1]),
                "control points out of order at level {level}"
            );
            spline::dense(&out, n, k, &mut dense);
            gaps.push(
                dense
                    .chunks(n)
                    .map(|d| rrt::distance(d, &path[2..4]))
                    .fold(f32::INFINITY, f32::min),
            );
            // The curve stops where three control points in a row coincide: at both ends, and at
            // an `EXACT` pin.
            let points: Vec<&[f32]> = out.chunks(n).collect();
            let stops = (1..points.len() - 1)
                .filter(|&t| points[t - 1] == points[t] && points[t] == points[t + 1])
                .count();
            assert_eq!(
                stops,
                if level == EXACT { 3 } else { 2 },
                "stops at level {level}"
            );
        }
        assert!(
            gaps.windows(2).all(|g| g[1] < g[0]),
            "each level should pass the corner closer: {gaps:?}"
        );
        assert!(
            gaps[EXACT as usize] < 1e-6,
            "an exact pin misses its waypoint by {}",
            gaps[EXACT as usize]
        );
    }

    /// A fit that timed a spline by the timing's first pass alone times it again where it asks for
    /// the second pass too, which can find a timing the first does not: a UR5e replan from a fast
    /// start among posts (`a_replan_keeps_the_start_only_the_timings_second_pass_fits`), on the
    /// spline it plans, which stops at every waypoint.
    #[test]
    fn a_fit_times_a_spline_again_for_the_second_pass() {
        let ur5e = "assets/ur5e/ur_description/urdf/ur5e.urdf";
        let robot = Robot::load(ur5e, &RobotOptions::default()).unwrap();
        let motion = StartMotion {
            velocity: vec![
                0.057526644,
                0.38948536,
                -0.08450991,
                -0.8712345,
                -0.8916578,
                -0.41459402,
            ],
            acceleration: vec![0.0; 6],
        };
        let start = [
            -6.0853887, -1.1014895, 0.9422271, -6.1463857, -4.681736, -3.8040044,
        ];
        let goal = [
            -3.190817, -0.8632021, -0.5299742, -0.4094267, -4.2962, -4.6207695,
        ];
        let problem = PlanProblem {
            start_motion: Some(motion),
            ..PlanProblem::new(start.to_vec(), goal.to_vec())
        };
        #[rustfmt::skip] // one control point per row
        let spline = [
            -6.10306, -1.2211306, 0.9681867, -5.8787622, -4.407839, -3.6766505,
            -6.0853887, -1.1014895, 0.9422271, -6.1463857, -4.681736, -3.8040044,
            -6.0677176, -0.9818485, 0.9162676, -6.414009, -4.955633, -3.9313583,
            -5.865877, -1.0834188, 0.8305819, -5.7113204, -4.685888, -3.8659441,
            -5.6463656, -1.0653483, 0.7189367, -5.2762547, -4.69004, -3.927884,
            -5.426854, -1.0472776, 0.6072915, -4.8411894, -4.694192, -3.9898238,
            -5.426854, -1.0472776, 0.6072915, -4.8411894, -4.694192, -3.9898238,
            -5.426854, -1.0472776, 0.6072915, -4.8411894, -4.694192, -3.9898238,
            -5.2073426, -1.0292069, 0.4956463, -4.406124, -4.698344, -4.0517635,
            -4.9878316, -1.0111363, 0.38400114, -3.9710586, -4.702496, -4.1137037,
            -4.76832, -0.9930656, 0.2723559, -3.535993, -4.7066483, -4.1756434,
            -4.76832, -0.9930656, 0.2723559, -3.535993, -4.7066483, -4.1756434,
            -4.76832, -0.9930656, 0.2723559, -3.535993, -4.7066483, -4.1756434,
            -4.571132, -0.9768326, 0.1720646, -3.145172, -4.655342, -4.231284,
            -4.3739443, -0.9605997, 0.07177335, -2.7543514, -4.604036, -4.2869253,
            -4.1767564, -0.9443668, -0.028517902, -2.3635306, -4.55273, -4.342566,
            -3.9795685, -0.92813385, -0.12880915, -1.9727099, -4.501424, -4.3982067,
            -3.9795685, -0.92813385, -0.12880915, -1.9727099, -4.501424, -4.3982067,
            -3.9795685, -0.92813385, -0.12880915, -1.9727099, -4.501424, -4.3982067,
            -3.7166512, -0.9064899, -0.26253086, -1.4516153, -4.433016, -4.4723945,
            -3.4537344, -0.88484603, -0.39625248, -0.93052137, -4.364608, -4.5465817,
            -3.190817, -0.8632021, -0.5299742, -0.4094267, -4.2962, -4.6207695,
            -3.190817, -0.8632021, -0.5299742, -0.4094267, -4.2962, -4.6207695,
            -3.190817, -0.8632021, -0.5299742, -0.4094267, -4.2962, -4.6207695,
        ];
        assert!(
            !runs_from_start(&robot, &problem, &spline, /* thorough */ false),
            "the first pass times the spline: it does not tell the passes apart"
        );
        assert!(
            runs_from_start(&robot, &problem, &spline, /* thorough */ true),
            "the second pass does not time the spline"
        );
        let mut timed = vec![];
        assert!(!runs_from_start_once(
            &robot, &problem, &spline, /* thorough */ false, &mut timed
        ));
        assert!(
            runs_from_start_once(
                &robot, &problem, &spline, /* thorough */ true, &mut timed
            ),
            "the first pass's verdict was kept for the second"
        );
    }

    fn fitted_panda() -> Robot {
        let options = RobotOptions {
            lock_joints: fixtures::panda_fingers(),
            ..Default::default()
        };
        Robot::load(fixtures::PANDA, &options).unwrap()
    }

    /// The Panda as the examples load it: its hand `ee_link`, its fingers held open 8 cm apart, at
    /// its ready pose, on its shipped spheres.
    fn panda() -> Robot {
        let ready = [0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8].iter().enumerate();
        let options = RobotOptions {
            ee_links: vec!["ee_link".into()],
            default_q: ready
                .map(|(k, &q)| (format!("panda_joint{}", k + 1), q))
                .collect(),
            ..fixtures::panda_options()
        };
        Robot::load(fixtures::PANDA, &options).unwrap()
    }

    /// The hand pointing down, `position` in front of the robot.
    fn down(position: Vec3) -> Pose {
        Pose::new(position, Quat::from_rotation_x(std::f32::consts::PI))
    }

    /// Joint-space distance.
    fn apart(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt()
    }

    /// Each joint of `q` at its value nearest `from` among whole turns within its limits.
    fn nearest_turn(robot: &Robot, from: &[f32], q: &[f32]) -> Vec<f32> {
        let turns = |j: usize| (-2..=2).map(move |k| q[j] + k as f32 * std::f32::consts::TAU);
        (0..q.len())
            .map(|j| {
                let within = turns(j).filter(|v| (robot.lower()[j]..=robot.upper()[j]).contains(v));
                within
                    .min_by(|a, b| (a - from[j]).abs().total_cmp(&(b - from[j]).abs()))
                    .unwrap_or(q[j])
            })
            .collect()
    }

    #[test]
    fn sixteen_times_the_seeds_solve_what_four_times_miss() {
        // One seed of ten iterations, then four, then sixteen: only the last reaches this pose.
        let robot = panda();
        let device = Device::cpu(&robot).unwrap();
        let worlds = device.upload(&[World::default()]).unwrap();
        let start = robot.default_q().to_vec();
        let target = down(Vec3::new(-0.3, -0.28, 0.39));
        let few = IkSettings {
            seeds: 1,
            iterations: 10,
            ..IkSettings::default()
        };
        let solves = |seeds: usize| {
            let problem = IkProblem {
                seed: Some(start.clone()),
                ..IkProblem::new(target)
            };
            let o = IkSettings { seeds, ..few };
            let ik = ik::solve_with(&device, &worlds, &[problem], &o).unwrap();
            ik.at(0).is_some()
        };
        assert!(
            !solves(4) && solves(16),
            "four times the seeds miss, sixteen reach"
        );
        let o = PlanSettings {
            goal_ik: few,
            ..PlanSettings::default()
        };
        let problem = PlanProblem::new(start.clone(), target);
        let result = plan_with(&device, &worlds, &[problem], &o).unwrap();
        assert!(result.at(0).is_ok(), "{:?}", result.at(0).err());
    }

    #[test]
    fn a_pose_goal_ends_at_the_nearest_turn_of_its_solutions() {
        // The UR5e's joints span two turns, and the path ends at a solution's nearest turn: the
        // solution nearest the start counts there, not where IK left it. With two seeds, goal IK's
        // second spans the joints' whole ranges, drawn as `solve_ik` draws it, so `solve_ik` shows
        // the two solutions `plan` chooses between: the start's is nearer as IK leaves them, the
        // other's nearer turned.
        let robot = Robot::load(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ur5e/ur_description/urdf/ur5e.urdf"
            ),
            &RobotOptions::default(),
        )
        .unwrap();
        let device = Device::cpu(&robot).unwrap();
        let table = Obstacle::cuboid(Vec3::new(0.0, 0.0, -0.02), Vec3::new(1.0, 1.0, 0.02));
        let worlds = device.upload(&[World::new(vec![table])]).unwrap();
        let start = robot.default_q().to_vec();
        let target = down(Vec3::new(0.3, -0.3, 0.2));
        let o = PlanSettings {
            goal_ik: IkSettings {
                seeds: 2,
                rng_seed: 18,
                ..IkSettings::default()
            },
            ..PlanSettings::default()
        };
        let problem = IkProblem {
            seed: Some(start.clone()),
            ..IkProblem::new(target)
        };
        let ik = ik::solve_with(&device, &worlds, &[problem], &o.goal_ik).unwrap();
        let seeds: Vec<_> = ik.seeds(0).collect();
        assert!(
            seeds.iter().all(|seed| seed.success),
            "both seeds reach the pose"
        );
        let turned = |q: &[f32]| apart(&nearest_turn(&robot, &start, q), &start);
        let (raw, at_turns) = (
            [0, 1].map(|i| apart(seeds[i].q, &start)),
            [0, 1].map(|i| turned(seeds[i].q)),
        );
        assert!(
            raw[0] < raw[1] && at_turns[1] < at_turns[0],
            "the start's solution is nearer as IK leaves it ({raw:?} rad), the other turned \
             ({at_turns:?} rad)"
        );
        let result = plan_with(
            &device,
            &worlds,
            &[PlanProblem::new(start.clone(), target)],
            &o,
        );
        let path = result.unwrap().at(0).unwrap().path.to_vec();
        let end = &path[path.len() - robot.dof()..];
        let ends = apart(end, &start);
        assert!(
            (ends - at_turns[1]).abs() < 1e-4,
            "ends {ends} rad away, against {}",
            at_turns[1]
        );
    }

    #[test]
    fn trajopt_smoothness_gradient_matches_its_cost() {
        // Collision off: the trajectory cost is pure smoothness,
        //   J = acceleration_weight * sum |q[t+1] - 2 q[t] + q[t-1]|^2 + velocity_weight * sum |q[t+1] - q[t]|^2,
        // whose gradient sets the direction of the first L-BFGS step (see
        // `gpu::trajopt_directions_match_cpu_element_wise`).
        let robot = common::panda().unwrap();
        let n = robot.dof();
        // Start extended away from the base axis so the midpoint obstacle blocks the straight line
        // without colliding with either endpoint.
        let start = vec![0.0, -0.3, 0.0, -1.8, 0.0, 1.5, 0.8];
        let mut goal = start.clone();
        goal[0] += 1.0;
        goal[2] += 0.7;
        // A ball on the straight line, so the searched path detours and the problem is optimized.
        let middle: Vec<f32> = start
            .iter()
            .zip(&goal)
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let ball = Obstacle::sphere(robot.ee_pose(&middle, Hand(0)).position, 0.08);
        let problems = vec![PlanProblem::new(start, goal)];
        let scene = vec![World::new(vec![ball])];
        let o = PlanSettings {
            collision: CollisionWeights::NONE,
            seeds: 8,
            ..PlanSettings::default()
        };
        let cost = |path: &[f64]| {
            let t_count = path.len() / n;
            let q = |t: usize, j: usize| path[t * n + j];
            let mut c = 0.0;
            for j in 0..n {
                for t in 0..t_count - 1 {
                    c += f64::from(VELOCITY_WEIGHT) * (q(t + 1, j) - q(t, j)).powi(2);
                }
                for t in 1..t_count - 1 {
                    c += f64::from(ACCELERATION_WEIGHT)
                        * (q(t + 1, j) - 2.0 * q(t, j) + q(t - 1, j)).powi(2);
                }
            }
            c
        };
        for d in common::devices(&robot) {
            let worlds = d.upload(&scene).unwrap();
            let seed =
                plan_with(&d, &worlds, &problems, &PlanSettings { iterations: 0, ..o }).unwrap();
            let stepped =
                plan_with(&d, &worlds, &problems, &PlanSettings { iterations: 1, ..o }).unwrap();
            // Optimized seed 2's path, bent through a via point (seed 0 is the searched path, seed
            // 1 the straight line), after the searched path. Only control points 3..points - 3
            // move.
            let points = o.control_points;
            let (seed, stepped) = (
                seed.seeds(0).nth(3).unwrap().path,
                stepped.seeds(0).nth(3).unwrap().path,
            );
            let path: Vec<f64> = seed.iter().map(|&v| f64::from(v)).collect();
            let free = 3 * n..(points - 3) * n;
            let fd: Vec<f64> = free
                .clone()
                .map(|i| {
                    let h = 1e-5;
                    let (mut up, mut down) = (path.clone(), path.clone());
                    up[i] += h;
                    down[i] -= h;
                    (cost(&up) - cost(&down)) / (2.0 * h)
                })
                .collect();
            // Without history the step is steepest descent: -gradient times a positive scale.
            let step: Vec<f64> = free.map(|i| f64::from(seed[i] - stepped[i])).collect();
            let largest = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let (fd_max, step_max) = (largest(&fd), largest(&step));
            assert!(
                fd_max > 0.1,
                "{}: test path is too straight to exercise the gradient ({fd_max})",
                d.name()
            );
            assert!(
                step_max > 0.0,
                "{}: the step did not move the path",
                d.name()
            );
            let worst = fd
                .iter()
                .zip(&step)
                .map(|(f, s)| (f / fd_max - s / step_max).abs())
                .fold(0.0, f64::max);
            assert!(
                worst < 1e-2,
                "{}: the step's direction is off the smoothness gradient by {worst:.2e}",
                d.name()
            );
        }
    }

    /// Weights of a uniform cubic B-spline span's control points at `u` (same as the planner's).
    fn basis(u: f64) -> [f64; 4] {
        let v = 1.0 - u;
        [
            v * v * v / 6.0,
            (3.0 * u * u * u - 6.0 * u * u + 4.0) / 6.0,
            (-3.0 * u * u * u + 3.0 * u * u + 3.0 * u + 1.0) / 6.0,
            u * u * u / 6.0,
        ]
    }

    #[test]
    fn trajopt_collision_gradient_matches_its_cost() {
        // The full trajectory cost: smoothness on the control points plus the collision cost at
        // `samples_per_span` points of every span, at u = (s + 0.5) / samples_per_span.
        let robot = common::panda().unwrap();
        let n = robot.dof();
        // Start extended away from the base axis so the midpoint post blocks the straight line
        // without colliding with either endpoint.
        let start = vec![0.0, 0.0, 0.0, -2.0, 0.0, 1.5, 0.8];
        let mut goal = start.clone();
        goal[0] += 1.2;
        // A post between start and goal that the straight seed sweeps through.
        let middle: Vec<f32> = start
            .iter()
            .zip(&goal)
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let center = robot.ee_pose(&middle, Hand(0)).position;
        let post = Obstacle::cylinder(center, 0.05, 0.3);
        let scene = vec![World::new(vec![post])];
        let problems = vec![PlanProblem::new(start, goal)];
        // No search beyond the straight line, which the post blocks, so optimized seed 0 is that
        // line.
        let o = PlanOptions {
            seeds: 8,
            max_samples: 0,
            ..PlanOptions::default()
        }
        .settings();
        let (points, k) = (o.control_points, SAMPLES_PER_SPAN);
        let samples_of = |cp: &[f64]| -> Vec<f32> {
            let mut out = vec![];
            for span in 0..points - 3 {
                for s in 0..k {
                    let w = basis((s as f64 + 0.5) / k as f64);
                    out.extend((0..n).map(|j| {
                        (0..4).map(|i| w[i] * cp[(span + i) * n + j]).sum::<f64>() as f32
                    }));
                }
            }
            out
        };
        let smoothness = |cp: &[f64]| {
            let q = |t: usize, j: usize| cp[t * n + j];
            let mut c = 0.0;
            for j in 0..n {
                for t in 0..points - 1 {
                    c += f64::from(VELOCITY_WEIGHT) * (q(t + 1, j) - q(t, j)).powi(2);
                }
                for t in 1..points - 1 {
                    c += f64::from(ACCELERATION_WEIGHT)
                        * (q(t + 1, j) - 2.0 * q(t, j) + q(t - 1, j)).powi(2);
                }
            }
            c
        };
        let cpu = Device::cpu(&robot).unwrap();
        let on_cpu = cpu.upload(&scene).unwrap();
        for d in common::devices(&robot) {
            let worlds = d.upload(&scene).unwrap();
            let seed =
                plan_with(&d, &worlds, &problems, &PlanSettings { iterations: 0, ..o }).unwrap();
            let stepped =
                plan_with(&d, &worlds, &problems, &PlanSettings { iterations: 1, ..o }).unwrap();
            // The straight-line optimized seed through the post (seed 1 when search found no
            // path, seed 2 when bend found a detour and occupied optimized seed 0).
            let line = 1 + usize::from(!seed.seeds(0).next().unwrap().path.is_empty());
            let (seed, stepped) = (
                seed.seeds(0).nth(line).unwrap().path,
                stepped.seeds(0).nth(line).unwrap().path,
            );
            let path: Vec<f64> = seed.iter().map(|&v| f64::from(v)).collect();
            let free: Vec<usize> = (3 * n..(points - 3) * n).collect();
            // Central differences at two step sizes: the cost is only piecewise smooth (obstacle
            // edges, hinge activation) and evaluated in f32, so take the closer of the two.
            let fd_at = |h: f64| -> Vec<f64> {
                let mut perturbed = vec![];
                for &i in &free {
                    for sign in [1.0, -1.0] {
                        let mut p = path.clone();
                        p[i] += sign * h;
                        perturbed.extend(samples_of(&p));
                    }
                }
                let per_path = (points - 3) * k;
                let items = perturbed.len() / n;
                let costs = cpu
                    .evaluate(&on_cpu, &vec![WorldId(0); items], &perturbed, &o.collision)
                    .unwrap()
                    .cost;
                let collision = |p: usize| {
                    costs[p * per_path..(p + 1) * per_path]
                        .iter()
                        .map(|&c| f64::from(c))
                        .sum::<f64>()
                };
                free.iter()
                    .enumerate()
                    .map(|(f, &i)| {
                        let (mut up, mut down) = (path.clone(), path.clone());
                        up[i] += h;
                        down[i] -= h;
                        (collision(2 * f) - collision(2 * f + 1) + smoothness(&up)
                            - smoothness(&down))
                            / (2.0 * h)
                    })
                    .collect()
            };
            let (fine, coarse) = (fd_at(2e-4), fd_at(1e-3));
            // Without history the step is steepest descent: -gradient times a positive scale, so
            // gradients are compared scaled to their largest entries.
            let step: Vec<f64> = free
                .iter()
                .map(|&i| f64::from(seed[i] - stepped[i]))
                .collect();
            let largest = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let (fine_max, coarse_max, step_max) =
                (largest(&fine), largest(&coarse), largest(&step));
            assert!(
                step_max > 0.0,
                "{}: the step did not move the path",
                d.name()
            );
            let mut worst = 0.0f64;
            for f in 0..free.len() {
                let s = step[f] / step_max;
                let err = (fine[f] / fine_max - s)
                    .abs()
                    .min((coarse[f] / coarse_max - s).abs());
                worst = worst.max(err / (fine[f].abs() / fine_max).max(0.05));
            }
            eprintln!(
                "{}: largest gradient {fine_max:.1}, worst relative error {worst:.2e}",
                d.name()
            );
            let seed_samples = samples_of(&path);
            let items = seed_samples.len() / n;
            let touching = cpu
                .evaluate(
                    &on_cpu,
                    &vec![WorldId(0); items],
                    &seed_samples,
                    &o.collision,
                )
                .unwrap()
                .cost;
            assert!(
                touching.iter().filter(|&&c| c > 1.0).count() > 3,
                "{}: the straight seed misses the post",
                d.name()
            );
            assert!(
                worst < 2e-2,
                "{}: trajectory gradient off by {worst:.2e} relative",
                d.name()
            );
        }
    }

    /// Reaches under a slab from the Panda's default configuration, as MotionBenchMaker's picks
    /// under a table: the slab's world and the problems.
    fn reaches_under_a_slab(robot: &Robot) -> (World, Vec<PlanProblem>) {
        let slab = Obstacle::cuboid(Vec3::new(0.6, 0.0, 0.35), Vec3::new(0.25, 0.5, 0.02));
        let floor = Obstacle::cuboid(Vec3::new(0.5, 0.0, -0.02), Vec3::new(0.7, 0.8, 0.02));
        let start = robot.default_q().to_vec();
        let mut rng = Rng::new(3);
        let side = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let under = (0..64)
            .map(|_| {
                let at = Vec3::new(
                    rng.range(0.45, 0.75),
                    rng.range(-0.35, 0.35),
                    rng.range(0.12, 0.23),
                );
                PlanProblem::new(start.clone(), Pose::new(at, side))
            })
            .collect();
        (World::new(vec![slab, floor]), under)
    }

    /// An optimized seed no step moves is valid where the searched spline it copies is, and as
    /// long: optimized seeds are validated at the samples searched splines are checked at, keeping
    /// the margin they keep (2 mm, or none with `shortcut.clearance` 0), ramped from the curve's
    /// ends (where a moving start is, not its first control point).
    #[test]
    fn unmoved_optimized_seeds_are_valid_where_their_searched_splines_are() {
        let robot = common::panda().unwrap();
        let n = robot.dof();
        let (slab, under) = reaches_under_a_slab(&robot);
        let start = robot.default_q().to_vec();
        let mut velocity = vec![0.0; n];
        velocity[0] = 2.0;
        // A sphere 0.3 mm behind the hand as it starts moving away.
        let hand = robot.ee_pose(&start, Hand(0)).position;
        let ahead: Vec<f32> = start
            .iter()
            .zip(&velocity)
            .map(|(q, v)| q + 1e-3 * v)
            .collect();
        let away = (robot.ee_pose(&ahead, Hand(0)).position - hand).normalize();
        let behind =
            |gap: f32| World::new(vec![Obstacle::sphere(hand - away * (0.03 + gap), 0.03)]);
        let cpu = Device::cpu(&robot).unwrap();
        let near = CollisionWeights {
            margin: 0.01,
            ..CollisionWeights::NONE
        };
        let clearance = |gap: f32| {
            let worlds = cpu.upload(&[behind(gap)]).unwrap();
            cpu.evaluate(&worlds, &[WorldId(0)], &start, &near)
                .unwrap()
                .world_clearance[0]
        };
        let (mut lo, mut hi) = (-0.1, 0.2);
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if clearance(mid) < 3e-4 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        assert!(
            clearance(hi) < 1e-3,
            "the start is {} m from the sphere",
            clearance(hi)
        );
        let sphere = behind(hi);
        let mut goal = start.clone();
        goal[0] += 1.5;
        goal[3] += 0.3;
        let moving = PlanProblem {
            start_motion: Some(StartMotion {
                velocity,
                acceleration: vec![0.0; n],
            }),
            ..PlanProblem::new(start, goal)
        };
        let unmoved = |clearance: f32| PlanSettings {
            iterations: 0,
            ..PlanOptions {
                seeds: 1,
                clearance,
                ..PlanOptions::default()
            }
            .settings()
        };
        let (unmoved, loose) = (unmoved(PlanOptions::default().clearance), unmoved(0.0));
        let cases = [
            ("under a slab", &slab, &under[..], &unmoved),
            ("under a slab, no clearance", &slab, &under[..], &loose),
            (
                "moving away from a sphere",
                &sphere,
                std::slice::from_ref(&moving),
                &unmoved,
            ),
        ];
        for d in common::devices(&robot) {
            for (case, world, problems, o) in cases {
                let worlds = d.upload(std::slice::from_ref(world)).unwrap();
                let result = plan_with(&d, &worlds, problems, o).unwrap();
                let mut compared = 0;
                for p in 0..problems.len() {
                    let (spline, seed) = (
                        result.seeds(p).next().unwrap(),
                        result.seeds(p).nth(1).unwrap(),
                    );
                    // Problems searched straight are not optimized.
                    if !spline.valid || seed.path.is_empty() {
                        continue;
                    }
                    compared += 1;
                    assert!(
                        seed.path == spline.path && seed.valid && seed.length == spline.length,
                        "{}, {case}: problem {p}'s searched spline is valid at {} rad; its unmoved copy \
                         valid {} at {} rad",
                        d.name(),
                        spline.length,
                        seed.valid,
                        seed.length
                    );
                }
                assert!(compared > 0, "{}, {case}: nothing optimized", d.name());
            }
        }
    }

    /// The spline through control points `cp` (`[points, n]`) sampled as searched splines are
    /// checked: every span at `per_span` evenly spaced points, or at more where it moves farther,
    /// so that neighbouring samples lie at most `spacing` apart; then its end.
    fn checked_samples(cp: &[f32], n: usize, per_span: usize, spacing: f32) -> Vec<f32> {
        let point = |i: usize| &cp[i * n..(i + 1) * n];
        let mut out = vec![];
        for span in 0..cp.len() / n - 3 {
            // At most three times the span's Bezier control polygon's longest edge per unit of u.
            let speed = (0.5 * apart(point(span), point(span + 2)))
                .max(apart(point(span + 1), point(span + 2)))
                .max(0.5 * apart(point(span + 1), point(span + 3)));
            let count = per_span.max((speed / spacing).ceil() as usize);
            for s in 0..count {
                let w = basis(s as f64 / count as f64);
                let q = (0..n).map(|j| {
                    (0..4)
                        .map(|i| w[i] as f32 * cp[(span + i) * n + j])
                        .sum::<f32>()
                });
                out.extend(q);
            }
        }
        out.extend_from_slice(point(cp.len() / n - 1));
        out
    }

    /// Optimized seeds are valid exactly where they keep the spline margin from the world (2 mm,
    /// ramped from the curve's ends) and are clear of themselves, at the samples searched splines
    /// are checked at. Optimization pulls seeds to reaches under a slab taut along its edge, and
    /// the margin alone rejects some.
    #[test]
    fn optimized_seeds_are_valid_where_they_keep_the_spline_margin() {
        const MARGIN: f32 = 0.002;
        let robot = common::panda().unwrap();
        let n = robot.dof();
        let (slab, under) = reaches_under_a_slab(&robot);
        let o = PlanSettings {
            seeds: 8,
            // Part way, more of them sit within the margin.
            iterations: 30,
            ..PlanSettings::default()
        };
        // `plan` checks splines at least 8 samples a span, and at most 1/32 apart.
        let (k, spacing) = (8, 1.0 / 32.0);
        let near = CollisionWeights {
            margin: 0.01,
            ..CollisionWeights::NONE
        };
        for d in common::devices(&robot) {
            let worlds = d.upload(std::slice::from_ref(&slab)).unwrap();
            let result = plan_with(&d, &worlds, &under, &o).unwrap();
            let (mut kept, mut short) = (0, 0);
            for p in 0..under.len() {
                // Seed 0 is the searched path.
                let optimized =
                    (result.seeds(p).enumerate().skip(1)).filter(|(_, seed)| !seed.path.is_empty());
                for (index, seed) in optimized {
                    let q = checked_samples(seed.path, n, k, spacing);
                    let items = q.len() / n;
                    let e = d
                        .evaluate(&worlds, &vec![WorldId(0); items], &q, &near)
                        .unwrap();
                    let ends = [&q[..n], &q[q.len() - n..]];
                    let (mut excess, mut clear) = (f32::INFINITY, true);
                    for (i, s) in q.chunks(n).enumerate() {
                        let from_end = apart(s, ends[0]).min(apart(s, ends[1]));
                        let margin = MARGIN * (from_end / 0.5).min(1.0);
                        let (world, own) = (e.world_clearance[i], e.self_clearance[i]);
                        excess = excess.min((world - margin).min(own));
                        clear &= world >= 0.0 && own >= 0.0;
                    }
                    // Rounding decides within a hundredth of a millimeter.
                    if excess.abs() < 1e-5 {
                        continue;
                    }
                    assert_eq!(
                        seed.valid,
                        excess > 0.0,
                        "{}: problem {p}'s seed {index} keeps {excess} m past the margin",
                        d.name()
                    );
                    kept += usize::from(excess > 0.0);
                    short += usize::from(excess < 0.0 && clear);
                }
            }
            assert!(
                kept > 0 && short > 0,
                "{}: {kept} seeds keep the margin, {short} clear of the world do not",
                d.name()
            );
        }
    }

    /// Optimized seeds that break their constraints are not valid: stopped after one step, the
    /// straight lines optimization starts from still tilt the gripper past its bound, and every
    /// seed still valid keeps it at 1 kHz.
    #[test]
    fn optimized_seeds_that_break_their_constraints_are_invalid() {
        let robot = common::panda().unwrap();
        let device = Device::cpu(&robot).unwrap();
        let worlds = device.upload(&[common::pillar_scene()]).unwrap();
        let (start, goals) =
            common::upright_reaches(&device, &worlds, 16, &mut Rng::new(5)).unwrap();
        let down = common::upright(0.0);
        let bound = 5f32.to_radians();
        let upright = HandConstraint {
            tilt: bound,
            ..HandConstraint::new(Hand(0), Pose::new(Vec3::ZERO, down))
        };
        let problems: Vec<PlanProblem> = goals
            .iter()
            .map(|g| PlanProblem {
                constraints: vec![upright],
                ..PlanProblem::new(start.clone(), g.clone())
            })
            .collect();
        let o = PlanSettings {
            seeds: 4,
            iterations: 1,
            ..PlanSettings::default()
        };
        let result = plan_with(&device, &worlds, &problems, &o).unwrap();
        // How far the hand's z axis is from straight down at `q` (radians).
        let tilt = |q: &[f32]| {
            let relative = down.inverse() * robot.ee_pose(q, Hand(0)).rotation;
            (relative * Vec3::Z).angle_between(Vec3::Z)
        };
        let (mut kept, mut refused) = (0, 0);
        for p in 0..problems.len() {
            // Seed 0 is the searched path; the optimized seeds follow it.
            let optimized = result.seeds(p).enumerate().skip(1);
            for (seed, planned) in optimized {
                if !planned.valid {
                    refused += 1;
                    continue;
                }
                // The path's configurations at 1 kHz once timed, far denser than the planner
                // checks it.
                let path = planned.path;
                let trajectory = Trajectory::time(&robot, path, &Timing::default()).unwrap();
                trajectory.check(&robot, None).unwrap();
                let timed = trajectory.sample(1000.0).unwrap();
                let most = timed
                    .positions
                    .chunks(timed.dof)
                    .map(tilt)
                    .fold(0.0, f32::max);
                assert!(
                    most <= bound + 1e-4,
                    "problem {p}, seed {seed} is valid and tilts {:.2}°",
                    most.to_degrees()
                );
                kept += 1;
            }
        }
        assert!(kept > 0 && refused > 0, "{kept} kept, {refused} refused");
    }

    #[test]
    fn blocked_joint_goals_skip_trajectory_optimization() {
        let panda = fixtures::panda();
        let cpu = Device::cpu(&panda).unwrap();
        let ready = [0.0f32, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785];
        let mut blocked = ready;
        blocked[0] += 1.5;
        let ball = Obstacle::sphere(panda.ee_pose(&blocked, Hand(0)).position, 0.08);
        let worlds = cpu.upload(&[World::new(vec![ball])]).unwrap();
        assert!(
            cpu.contacts(&worlds, &[WorldId(0)], &ready, 0.0, &[])
                .unwrap()[0]
                .is_empty(),
            "the opposite end must be free"
        );
        let problems = [
            PlanProblem::new(ready.as_slice(), blocked.as_slice()),
            PlanProblem::new(blocked.as_slice(), ready.as_slice()),
        ];
        let o = PlanOptions {
            seeds: 4,
            ..PlanOptions::default()
        };
        let res = plan(&cpu, &worlds, &problems, &o).unwrap();
        assert!(
            matches!(res.at(0), Err(PlanFailure::GoalCollides { contacts }) if !contacts.is_empty()),
            "the goal at the ball must have a collision witness"
        );
        assert!(
            matches!(res.at(1), Err(PlanFailure::StartCollides { contacts }) if !contacts.is_empty()),
            "the start at the ball must have a collision witness"
        );
        for pi in 0..2 {
            assert!(
                res.seeds(pi).len() == 1 + o.seeds
                    && res
                        .seeds(pi)
                        .all(|s| s.path.is_empty() && !s.valid && s.length == f32::INFINITY),
                "problem {pi}: blocked end must not run trajectory optimization"
            );
        }
    }

    /// Trajectory optimization on a GPU against the CPU's, step by step: each needs the
    /// optimization stopped after a given step.
    #[cfg(feature = "gpu")]
    mod gpu {
        use glam::UVec3;

        use super::*;
        use crate::{IkOptions, SdfGrid, Shape};

        /// The Panda, a GPU device and a CPU device for it; `None` without an adapter, unless
        /// `BATCHPLAN_REQUIRE_GPU` is set.
        fn setup() -> Option<(Robot, Device, Device)> {
            let robot = common::panda().unwrap();
            match common::gpu(&robot) {
                Ok(gpu) => {
                    eprintln!("using {}", gpu.name());
                    let cpu = Device::cpu(&robot).unwrap();
                    Some((robot, gpu, cpu))
                }
                Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
                    eprintln!("skipping GPU test: {e}");
                    None
                }
                Err(e) => panic!("no GPU: {e}"),
            }
        }

        /// `n` tabletops (`common::tabletop`) drawn from `seed`.
        fn tabletops(n: usize, seed: u64) -> Vec<World> {
            let mut rng = Rng::new(seed);
            (0..n).map(|_| common::tabletop(&mut rng)).collect()
        }

        /// A grasp target in each world of `worlds`, drawn from `seed`.
        fn ik_problems(worlds: &[World], seed: u64) -> Vec<IkProblem> {
            let mut rng = Rng::new(seed);
            worlds
                .iter()
                .enumerate()
                .map(|(i, s)| IkProblem {
                    world: WorldId(i),
                    ..IkProblem::new(common::grasp_target(s, &mut rng))
                })
                .collect()
        }

        /// A configuration of `robot` within `spread` of its default and 0.05 of its limits in
        /// each world of `scene`, free of collision there.
        fn free_near_default(
            robot: &Robot,
            cpu: &Device,
            scene: &[World],
            spread: f32,
            seed: u64,
        ) -> Vec<Vec<f32>> {
            let worlds = cpu.upload(scene).unwrap();
            let mut rng = Rng::new(seed);
            let n = robot.dof();
            (0..scene.len())
                .map(WorldId)
                .map(|world| {
                    loop {
                        // Short of the limits, where optimized paths would be clamped.
                        let q: Vec<f32> = (0..n)
                            .map(|j| {
                                let (lower, upper) =
                                    (robot.lower()[j] + 0.05, robot.upper()[j] - 0.05);
                                let near = robot.default_q()[j];
                                rng.range(lower.max(near - spread), upper.min(near + spread))
                            })
                            .collect();
                        let e = cpu
                            .evaluate(&worlds, &[world], &q, &CollisionWeights::NONE)
                            .unwrap();
                        if e.collision_free(0) {
                            break q;
                        }
                    }
                })
                .collect()
        }

        /// Reaches from the Panda's default to IK solutions of grasps in `worlds`.
        fn reaches(
            cpu: &Device,
            worlds: &[World],
            targets: u64,
            ik: &IkOptions,
        ) -> Vec<PlanProblem> {
            let robot = cpu.robot();
            let goals = ik_problems(worlds, targets);
            let solved = crate::solve_ik(cpu, &cpu.upload(worlds).unwrap(), &goals, ik).unwrap();
            (goals.iter().zip(solved.iter()))
                .filter_map(|(goal, solutions)| {
                    Some(PlanProblem {
                        world: goal.world,
                        ..PlanProblem::new(robot.default_q(), solutions?.best())
                    })
                })
                .collect()
        }

        /// A ball where each of each problem's hands passes halfway along its straight line, so
        /// every search detours and the problem is optimized; problems whose ends a ball touches
        /// are dropped. Each problem has a world of its own. `ball` places the ball's obstacle at
        /// a hand's point.
        fn block_straight_lines(
            robot: &Robot,
            scene: &mut [World],
            problems: Vec<PlanProblem>,
            hands: usize,
            ball: impl Fn(Vec3) -> Obstacle,
        ) -> Vec<PlanProblem> {
            for p in &problems {
                let middle: Vec<f32> = p
                    .start
                    .iter()
                    .zip(p.goal.joints().unwrap())
                    .map(|(a, b)| 0.5 * (a + b))
                    .collect();
                for hand in 0..hands {
                    let center = robot.ee_pose(&middle, Hand(hand)).position;
                    scene[p.world.0].add(ball(center));
                }
            }
            let cpu = Device::cpu(robot).unwrap();
            let worlds = cpu.upload(scene).unwrap();
            let free = |p: &PlanProblem| {
                let ends = [&p.start[..], p.goal.joints().unwrap()].concat();
                let e = cpu
                    .evaluate(&worlds, &[p.world, p.world], &ends, &CollisionWeights::NONE)
                    .unwrap();
                e.collision_free(0) && e.collision_free(1)
            };
            problems.into_iter().filter(free).collect()
        }

        /// A ball 10 cm across at each hand (`block_straight_lines`).
        fn ball(center: Vec3) -> Obstacle {
            Obstacle::sphere(center, 0.1)
        }

        /// Plans from `robot`'s default to a configuration anywhere in each of `scene`'s worlds,
        /// the straight line of each hand blocked by a ball (`block_straight_lines`).
        fn two_hand_reaches(
            robot: &Robot,
            cpu: &Device,
            scene: &mut [World],
            seed: u64,
        ) -> Vec<PlanProblem> {
            let goals = free_near_default(robot, cpu, scene, std::f32::consts::TAU, seed);
            let reaches = goals
                .into_iter()
                .enumerate()
                .map(|(world, goal)| PlanProblem {
                    world: WorldId(world),
                    ..PlanProblem::new(robot.default_q(), goal)
                })
                .collect();
            block_straight_lines(robot, scene, reaches, robot.hands(), ball)
        }

        /// `shape`, an obstacle at the origin, as a distance grid 1 cm apart reaching 3 cm past
        /// it, placed at `pose`.
        fn grid_of(shape: &Obstacle, half: Vec3, pose: Pose) -> Obstacle {
            let voxel = 0.01;
            let lo = -half - Vec3::splat(0.03);
            let dims = ((2.0 * (half + 0.03)) / voxel).ceil().as_uvec3() + UVec3::ONE;
            let mut distances = vec![];
            for k in 0..dims.z {
                for j in 0..dims.y {
                    for i in 0..dims.x {
                        let p = lo + Vec3::new(i as f32, j as f32, k as f32) * voxel;
                        distances.push(shape.distance(p).value);
                    }
                }
            }
            let grid = SdfGrid::try_new(dims.to_array(), voxel, lo, &distances).unwrap();
            Obstacle::from_grid(grid).placed(pose)
        }

        /// Tabletops whose boxes are each a distance grid of itself, as turned as the box.
        fn gridded_tabletops(n: usize, seed: u64) -> Vec<World> {
            let mut rng = Rng::new(seed);
            #[expect(
                clippy::wildcard_enum_match_arm,
                reason = "only boxes become grids: every other obstacle stays as it is"
            )]
            let gridded = |o: Obstacle| match o.shape {
                Shape::Cuboid { half_extents } => grid_of(
                    &Obstacle::cuboid(Vec3::ZERO, half_extents),
                    half_extents,
                    o.pose,
                ),
                _ => o,
            };
            let tabletop = |rng: &mut Rng| {
                let scene = common::tabletop(rng);
                let mut obstacles = scene.iter().map(|(_, o)| o.clone());
                let table = obstacles.next().expect("a table first");
                World::new(
                    std::iter::once(table)
                        .chain(obstacles.map(gridded))
                        .collect(),
                )
            };
            (0..n).map(|_| tabletop(&mut rng)).collect()
        }

        /// Reaches from the default configuration to IK solutions among grids, each blocked by a
        /// distance grid of a ball 10 cm across, turned, where the hand passes halfway along its
        /// straight line.
        fn reaches_past_grids(
            cpu: &Device,
            worlds: &mut [World],
            targets: u64,
        ) -> Vec<PlanProblem> {
            let reaches = reaches(cpu, worlds, targets, &common::fixture_ik());
            let ball = Obstacle::sphere(Vec3::ZERO, 0.1);
            let gridded = |center: Vec3| {
                let turned = Pose::new(
                    center,
                    Quat::from_rotation_z(0.7) * Quat::from_rotation_x(0.4),
                );
                grid_of(&ball, Vec3::splat(0.1), turned)
            };
            block_straight_lines(cpu.robot(), worlds, reaches, 1, gridded)
        }

        /// Every seed's control points back to back, problem by problem, `per_path` values each,
        /// a seed without a path as zeros: the layout the step and cost comparisons index. No
        /// searched path here needs more control points than the settings give.
        fn back_to_back(result: &PlanResult, per_path: usize) -> Vec<f32> {
            let mut all = Vec::new();
            let seeds = (0..result.iter().len()).flat_map(|p| result.seeds(p));
            for seed in seeds {
                if seed.path.is_empty() {
                    all.resize(all.len() + per_path, 0.0);
                } else {
                    assert_eq!(seed.path.len(), per_path, "a searched path grew");
                    all.extend_from_slice(seed.path);
                }
            }
            all
        }

        /// Each path's step `step` of the optimizer, scaled to its largest entry. The line search
        /// scales each L-BFGS step, so steps compare by direction, not position: step 1 is the
        /// negative gradient, later steps the two-loop recursion. Also a mask of values a joint
        /// limit clamped (those carry no direction). Outcomes compare through the full trajectory
        /// cost (`trajopt_lowers_the_cost_as_far_as_the_cpu`).
        fn step_directions(
            d: &Device,
            worlds: &[World],
            problems: &[PlanProblem],
            o: &PlanSettings,
            step: u32,
        ) -> (Vec<f32>, Vec<bool>) {
            let worlds = d.upload(worlds).unwrap();
            let robot = d.robot();
            let n = robot.dof();
            let after = |iterations: u32| {
                let result =
                    plan_with(d, &worlds, problems, &PlanSettings { iterations, ..*o }).unwrap();
                back_to_back(&result, o.control_points * n)
            };
            let (seed, stepped) = (after(step - 1), after(step));
            let clamped = stepped
                .iter()
                .enumerate()
                .map(|(i, &q)| q <= robot.lower()[i % n] || q >= robot.upper()[i % n])
                .collect();
            let mut gradients: Vec<f32> = seed.iter().zip(&stepped).map(|(a, b)| a - b).collect();
            for path in gradients.chunks_mut(o.control_points * n) {
                let largest = path.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                if largest > 0.0 {
                    for v in path.iter_mut() {
                        *v /= largest;
                    }
                }
            }
            (gradients, clamped)
        }

        /// How far apart the CPU's and the GPU's `step`-th directions are (`step_directions`): the
        /// largest difference of their entries over the paths no joint limit clamped, how many
        /// paths those are, and the paths optimized.
        fn directions_apart(
            cpu: &Device,
            gpu: &Device,
            worlds: &[World],
            problems: &[PlanProblem],
            o: &PlanSettings,
            step: u32,
        ) -> (f32, usize, usize) {
            let per_path = o.control_points * cpu.robot().dof();
            let (a, clamped_a) = step_directions(cpu, worlds, problems, o, step);
            let (b, clamped_b) = step_directions(gpu, worlds, problems, o, step);
            let (mut worst, mut compared) = (0.0f32, 0);
            let moved = |g: &[f32]| g.iter().any(|&v| v != 0.0);
            for (p, (ga, gb)) in a.chunks(per_path).zip(b.chunks(per_path)).enumerate() {
                if (0..per_path).any(|i| clamped_a[p * per_path + i] || clamped_b[p * per_path + i])
                    || !moved(ga)
                {
                    continue;
                }
                worst = ga
                    .iter()
                    .zip(gb)
                    .fold(worst, |m, (x, y)| m.max((x - y).abs()));
                compared += 1;
            }
            // Problems searched to within a few percent of the straight line are not optimized.
            let optimized = a.chunks(per_path).filter(|g| moved(g)).count();
            eprintln!(
                "step {step}: worst |cpu-gpu| of directions scaled to their largest entry, \
                 {compared} of {optimized} optimized paths: {worst:.2e}"
            );
            (worst, compared, optimized)
        }

        #[test]
        fn trajopt_directions_match_cpu_element_wise() {
            let Some((robot, gpu, cpu)) = setup() else {
                return;
            };
            let mut worlds = tabletops(64, 8);
            let reaches = reaches(&cpu, &worlds, 9, &common::fixture_ik());
            let problems = block_straight_lines(&robot, &mut worlds, reaches, 1, ball);
            // Two Pandas, whose kernels keep their links' frames in memory: all their paths a lane
            // a sample, and the first seven problems' eight lanes a sample (`lanes_for`).
            let (two, mut two_worlds) = (common::two_pandas().unwrap(), tabletops(64, 8));
            let (two_gpu, two_cpu) = (common::gpu(&two).unwrap(), Device::cpu(&two).unwrap());
            let two_problems = two_hand_reaches(&two, &two_cpu, &mut two_worlds, 9);
            let o = PlanSettings {
                seeds: 8,
                ..PlanSettings::default()
            };
            let cases = [
                (&cpu, &gpu, &worlds, &problems[..], 48),
                (&two_cpu, &two_gpu, &two_worlds, &two_problems[..], 48),
                (&two_cpu, &two_gpu, &two_worlds, &two_problems[..7], 24),
            ];
            // Step 1 follows the gradient; step 4 the two-loop recursion over three remembered
            // steps.
            for (cpu, gpu, worlds, problems, least) in cases {
                for step in [1, 4] {
                    let (worst, compared, optimized) =
                        directions_apart(cpu, gpu, worlds, problems, &o, step);
                    assert!(
                        optimized >= least,
                        "step {step}: only {optimized} paths optimized"
                    );
                    assert!(
                        compared > optimized / 2,
                        "step {step}: only {compared} of {optimized} paths moved without clamping"
                    );
                    assert!(
                        worst < 1e-2,
                        "step {step}: directions differ by {worst} of their largest entry"
                    );
                }
            }
        }

        /// Constrained problems' directions match the CPU's too, their constraints' cost and
        /// gradient twins of each other: the gripper within 5° of straight down on reaches past a
        /// pillar, and two arms carrying a tray level, the right hand pinned in the left's frame,
        /// whose gradient runs through both hands' Jacobians.
        #[test]
        fn constrained_trajopt_directions_match_cpu_element_wise() {
            let Some((_, gpu, cpu)) = setup() else {
                return;
            };
            let o = PlanSettings {
                seeds: 4,
                ..PlanSettings::default()
            };
            let scene = vec![common::pillar_scene()];
            let reaching = cpu.upload(&scene).unwrap();
            let (start, goals) =
                common::upright_reaches(&cpu, &reaching, 48, &mut Rng::new(6)).unwrap();
            let upright = HandConstraint {
                tilt: 5f32.to_radians(),
                ..HandConstraint::new(Hand(0), Pose::new(Vec3::ZERO, common::upright(0.0)))
            };
            let uprights: Vec<PlanProblem> = goals
                .into_iter()
                .map(|g| PlanProblem {
                    constraints: vec![upright],
                    ..PlanProblem::new(start.clone(), g)
                })
                .collect();
            let two = common::two_pandas().unwrap();
            let (two_cpu, two_gpu) = (Device::cpu(&two).unwrap(), common::gpu(&two).unwrap());
            let tray = vec![common::tray_scene()];
            let carrying = two_cpu.upload(&tray).unwrap();
            let common::TrayCarries {
                start,
                place,
                goals,
            } = common::tray_carries(&two_cpu, &carrying).unwrap();
            let carried = common::carried_level(place, 5f32.to_radians()).to_vec();
            let carries: Vec<PlanProblem> = goals
                .into_iter()
                .map(|g| PlanProblem {
                    constraints: carried.clone(),
                    ..PlanProblem::new(start.clone(), g)
                })
                .collect();
            // Step 1 checks the constraints' gradient. A step's direction doesn't show how far its
            // line search went, so their cost there shows from the next step on: the first
            // search's at step 2, the third's at step 4. Each step also turns on where the last
            // landed, and an upright reach's first step can cancel a constraint gradient of
            // thousands down to a few: the constraint's stiffness then turns f32 differences in
            // where steps land into thousandths of the next gradient, compounding. By step 4 the
            // CPU against itself, its gradients perturbed by 1e-5, is 1.1e-2 apart on the M4 Pro
            // and 8.6e-3 on the Ryzen, and RADV (Mesa 26.0.8) against the CPU 1.9e-2, so the
            // reaches stop at step 2. The carries, 2.5e-4 apart by that measure at step 5, go on to
            // step 4.
            let cases = [
                (&cpu, &gpu, &scene, &uprights, 48, 2),
                (&two_cpu, &two_gpu, &tray, &carries, 12, 4),
            ];
            for (cpu, gpu, worlds, problems, least, last) in cases {
                let steps = [(1, 1e-3), (2, 1e-2), (4, 1e-2)];
                for (step, bound) in steps.into_iter().filter(|&(step, _)| step <= last) {
                    let (worst, compared, optimized) =
                        directions_apart(cpu, gpu, worlds, problems, &o, step);
                    assert!(
                        optimized >= least && compared > optimized / 2,
                        "step {step}: {compared} of {optimized} paths compared"
                    );
                    assert!(
                        worst < bound,
                        "step {step}: directions differ by {worst} of their largest entry"
                    );
                }
            }
        }

        /// Trajectory optimization on the GPU steps as the CPU's does past grids, element by
        /// element: step 1 follows the gradient, the grids' included; step 4 the two-loop
        /// recursion over three remembered steps.
        #[test]
        fn trajopt_directions_match_cpu_element_wise_past_grids() {
            let Some((_, gpu, cpu)) = setup() else {
                return;
            };
            let mut scene = gridded_tabletops(64, 8);
            let problems = reaches_past_grids(&cpu, &mut scene, 9);
            let o = PlanSettings {
                seeds: 8,
                ..PlanSettings::default()
            };
            for step in [1, 4] {
                let (worst, compared, optimized) =
                    directions_apart(&cpu, &gpu, &scene, &problems, &o, step);
                assert!(
                    optimized >= 48,
                    "step {step}: only {optimized} paths optimized"
                );
                assert!(
                    compared >= 48,
                    "step {step}: only {compared} of {optimized} paths moved without clamping"
                );
                assert!(
                    worst < 1e-2,
                    "step {step}: directions differ by {worst} of their largest entry"
                );
            }
        }

        #[test]
        fn trajopt_lowers_the_cost_as_far_as_the_cpu() {
            // The optimizers' line searches and directions, checked through what they achieve:
            // the full trajectory cost after optimization, computed independently on the CPU.
            let Some((robot, gpu, cpu)) = setup() else {
                return;
            };
            // Two sets of scenes, pooled: one alone leaves the bound below little room.
            let sets = [(12, 13), (22, 23)].map(|(obstacles, targets)| {
                let mut scene = tabletops(32, obstacles);
                let reaches = reaches(&cpu, &scene, targets, &IkOptions::default());
                let problems = block_straight_lines(&robot, &mut scene, reaches, 1, ball);
                (scene, problems)
            });
            let (start, a, b) = costs_after_optimizing(&cpu, &gpu, &sets);
            assert!(
                a < 0.2 * start && b < 0.2 * start,
                "optimization barely lowered the cost: {start} -> {a}, {b}"
            );
            // The devices round differently, and a rounding's worth of change moves a set's total
            // by up to 1.7% either way; over both sets the GPU ended at most 0.3% above the CPU
            // through such changes. A GPU that ended a path's optimization at any search that
            // found nothing better, where only a steepest-descent one ends it, ended 13% above.
            assert!(
                b - a < 0.02 * a,
                "the GPU ends at a higher cost than the CPU: {b} against {a}"
            );
            // Two Pandas, whose kernels keep their links' frames in memory.
            let two = common::two_pandas().unwrap();
            let (two_gpu, two_cpu) = (common::gpu(&two).unwrap(), Device::cpu(&two).unwrap());
            let mut scene = tabletops(32, 12);
            let problems = two_hand_reaches(&two, &two_cpu, &mut scene, 13);
            let (start, a, b) = costs_after_optimizing(&two_cpu, &two_gpu, &[(scene, problems)]);
            assert!(
                a < 0.2 * start && b < 0.2 * start,
                "two Pandas: optimization barely lowered the cost: {start} -> {a}, {b}"
            );
            assert!(
                b - a < 0.02 * a,
                "two Pandas: the GPU ends at a higher cost than the CPU: {b} against {a}"
            );
        }

        /// The optimizers' line searches and directions past grids, checked through what they
        /// achieve: the full trajectory cost after optimization, computed independently on the
        /// CPU.
        #[test]
        fn trajopt_lowers_the_cost_past_grids_as_far_as_the_cpu() {
            let Some((_, gpu, cpu)) = setup() else {
                return;
            };
            // On the RTX 4090, perturbing one seed's free joints by one ULP reversed its
            // GPU-minus-CPU cost difference (from +78 to -66). Across eight sets the GPU
            // finished 1.4% above the CPU. Ending optimization on any failed line search
            // instead of retrying with steepest descent raised that to 2.8%.
            let sets = [12, 22, 32, 42, 52, 62, 72, 82].map(|obstacles| {
                let targets = obstacles + 1;
                let mut scene = gridded_tabletops(32, obstacles);
                let problems = reaches_past_grids(&cpu, &mut scene, targets);
                (scene, problems)
            });
            let (start, a, b) = costs_after_optimizing(&cpu, &gpu, &sets);
            assert!(
                a < 0.2 * start && b < 0.2 * start,
                "optimization barely lowered the cost: {start} -> {a}, {b}"
            );
            assert!(
                b - a < 0.02 * a,
                "the GPU ends at a higher cost than the CPU: {b} against {a}"
            );
        }

        /// The full trajectory cost, summed over `sets` of worlds and problems, of the paths
        /// seeded, optimized on `cpu` and optimized on `gpu`.
        fn costs_after_optimizing(
            cpu: &Device,
            gpu: &Device,
            sets: &[(Vec<World>, Vec<PlanProblem>)],
        ) -> (f64, f64, f64) {
            let robot = cpu.robot();
            let n = robot.dof();
            let (mut start, mut a, mut b, mut paths) = (0.0, 0.0, 0.0, 0);
            for (scene, problems) in sets {
                let on_cpu = cpu.upload(scene).unwrap();
                let o = PlanSettings {
                    seeds: 8,
                    ..PlanSettings::default()
                };
                let (points, k) = (o.control_points, o.samples_per_span);
                // Each path's world, as `back_to_back` lays out each problem's seeds.
                let path_world: Vec<WorldId> = (problems.iter())
                    .flat_map(|p| std::iter::repeat_n(p.world, 1 + o.seeds))
                    .collect();
                let cost = |paths: &[f32]| -> f64 {
                    let (mut q, mut item_world, mut smooth) = (vec![], vec![], 0.0f64);
                    for (item, cp) in paths.chunks(points * n).enumerate() {
                        for span in 0..points - 3 {
                            for s in 0..k {
                                let w = spline::basis((s as f32 + 0.5) / k as f32);
                                q.extend((0..n).map(|j| {
                                    (0..4).map(|i| w[i] * cp[(span + i) * n + j]).sum::<f32>()
                                }));
                                item_world.push(path_world[item]);
                            }
                        }
                        let p = |t: usize, j: usize| f64::from(cp[t * n + j]);
                        for j in 0..n {
                            smooth += (0..points - 1)
                                .map(|t| {
                                    f64::from(o.velocity_weight) * (p(t + 1, j) - p(t, j)).powi(2)
                                })
                                .sum::<f64>();
                            smooth += (1..points - 1)
                                .map(|t| {
                                    f64::from(o.acceleration_weight)
                                        * (p(t + 1, j) - 2.0 * p(t, j) + p(t - 1, j)).powi(2)
                                })
                                .sum::<f64>();
                        }
                    }
                    let e = cpu
                        .evaluate(&on_cpu, &item_world, &q, &o.collision)
                        .unwrap();
                    e.cost.iter().map(|&c| f64::from(c)).sum::<f64>() + smooth
                };
                let per_path = points * n;
                let unmoved = PlanSettings { iterations: 0, ..o };
                let seeds = plan_with(cpu, &on_cpu, problems, &unmoved).unwrap();
                let seeds = back_to_back(&seeds, per_path);
                let on_cpu_paths = plan_with(cpu, &on_cpu, problems, &o).unwrap();
                let on_cpu_paths = back_to_back(&on_cpu_paths, per_path);
                let on_gpu = gpu.upload(scene).unwrap();
                let on_gpu_paths = plan_with(gpu, &on_gpu, problems, &o).unwrap();
                let on_gpu_paths = back_to_back(&on_gpu_paths, per_path);
                start += cost(&seeds);
                a += cost(&on_cpu_paths);
                b += cost(&on_gpu_paths);
                paths += seeds.len() / per_path;
            }
            eprintln!(
                "{}: trajectory cost of {paths} paths: seeds {start:.0}, CPU {a:.0}, GPU {b:.0}",
                robot.name()
            );
            (start, a, b)
        }
    }
}
