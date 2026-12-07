//! Batched collision-aware inverse kinematics: damped least squares from many seeds per target,
//! with the collision gradient projected into the Jacobian null space. A problem gives each hand of
//! the robot a target or none: each step solves every targeted hand's 6 x 6 system where the
//! hands are on separate arms, and their targets as one stacked system where the hands share
//! joints (a mobile base, a torso), and joints no targeted hand moves stay where the seed has
//! them.

use std::borrow::Cow;
use std::fmt;
use std::ops::Range;

use glam::{Mat3, Vec3};

use crate::cpu;
use crate::device::{self, CollisionWeights, Contact, Device, Nearest, Worlds};
use crate::error::{Result, ensure_input, input};
use crate::held::{self, Held};
use crate::rng::Rng;
use crate::robot::{Fk, Robot};
use crate::types::{Hand, Pose, WorldId};

/// How [`solve_ik`] searches.
#[derive(Clone, Copy, Debug)]
pub struct IkOptions {
    /// Starting configurations per problem: the problem's seed or the robot's default
    /// configuration, then random ones within the joint limits.
    pub seeds: usize,
    /// Damped-least-squares steps per seed, at most: one that has come to rest takes no more.
    pub iterations: u32,
    /// Seeds per problem that go on past the first 8 steps, which every seed takes: those not yet
    /// at their targets within the tolerances, the nearest first, then seeds that have arrived,
    /// most of which stay at rest. On a robot with collision spheres, collision-free seeds go
    /// before the others, and a seed in collision has not arrived. The others are returned as
    /// those steps left them. `seeds` (or more) for every seed to take every step, as they do with
    /// more than 32,768 seeds per problem or with `iterations` of 8 or fewer. Most seeds that will
    /// arrive have by then, and the rest of the steps go to the few that are closing in.
    pub kept: usize,
    /// Largest joint change per iteration (radians).
    pub max_step: f32,
    /// Largest position error of a successful seed (meters), measured at the hand's IK frame or,
    /// where [`IkProblem::tool_offsets`] gives one, at the tool frame. The steps drive the hand's
    /// IK frame either way, so where an arm cannot cancel a turn left at the tool (one of five
    /// joints, or with a joint at its limit), a tool pose it can reach may still be reported
    /// missed.
    pub position_tolerance: f32,
    /// Largest rotation error of a successful seed (radians).
    pub rotation_tolerance: f32,
    /// Seed of the random starting configurations. Each problem draws its own from it and its
    /// targets and seed, so a problem's starting configurations do not depend on the others in its
    /// batch.
    pub rng_seed: u64,
}

impl Default for IkOptions {
    fn default() -> Self {
        Self {
            seeds: 64,
            iterations: 30,
            kept: 4,
            max_step: 1.0,
            position_tolerance: 1e-3,
            rotation_tolerance: 1e-2,
            rng_seed: 1,
        }
    }
}

/// The steps every seed takes before only `kept` of each problem's go on.
const SCREENING: u32 = 8;
/// Meters of position error equivalent to one radian of rotation error.
const ROTATION_WEIGHT: f32 = 0.5;
/// Damped-least-squares damping (lambda).
const DAMPING: f32 = 0.02;
/// Step along the null-space-projected collision gradient.
const COLLISION_STEP: f32 = 0.05;
/// The collision cost that gradient comes from.
const COLLISION: CollisionWeights = CollisionWeights {
    world: 100.0,
    self_collision: 100.0,
    margin: IkOptions::COLLISION_MARGIN,
    self_margin: 0.005,
};

impl IkOptions {
    /// How far from the world IK's push away from collisions reaches (meters): 1 cm. A seed's
    /// spheres nearer an obstacle than this are pushed off it, so a distance grid IK reads must be
    /// exact this far past the robot's spheres.
    pub const COLLISION_MARGIN: f32 = 0.01;

    /// What the solver runs with: these options and the steps' constants.
    pub(crate) fn settings(&self) -> IkSettings {
        IkSettings {
            seeds: self.seeds,
            iterations: self.iterations,
            screening: SCREENING,
            kept: self.kept,
            damping: DAMPING,
            rotation_weight: ROTATION_WEIGHT,
            max_step: self.max_step,
            collision_step: COLLISION_STEP,
            collision: COLLISION,
            position_tolerance: self.position_tolerance,
            rotation_tolerance: self.rotation_tolerance,
            rng_seed: self.rng_seed,
        }
    }
}

/// What the solver runs with: [`IkOptions`] and the constants it fills in, which calls inside the
/// library vary (a screening of 0, as a GPU's chunks finish, or no push, as a retry without it).
#[derive(Clone, Copy, Debug)]
pub(crate) struct IkSettings {
    pub(crate) seeds: usize,
    pub(crate) iterations: u32,
    /// Of `iterations`, the steps every seed takes before only `kept` of each problem's go on; 0
    /// (or `iterations` and more) for every seed to take them all.
    pub(crate) screening: u32,
    pub(crate) kept: usize,
    pub(crate) damping: f32,
    pub(crate) rotation_weight: f32,
    pub(crate) max_step: f32,
    /// Where it is above 0, for a robot with collision spheres, the steps push away from
    /// collisions, and the seeds chosen after the screening count them.
    pub(crate) collision_step: f32,
    pub(crate) collision: CollisionWeights,
    pub(crate) position_tolerance: f32,
    pub(crate) rotation_tolerance: f32,
    pub(crate) rng_seed: u64,
}

impl Default for IkSettings {
    fn default() -> Self {
        IkOptions::default().settings()
    }
}

/// Seeds per problem past which none are screened: a GPU ranks each of a problem's seeds against
/// all of them, which past this many costs more than the steps it saves (one target's 65,536
/// seeds took an M4 Pro's GPU 80 ms screened and 66 ms not; 32,768 took 30 and 36).
pub(crate) const SCREENED_SEEDS: usize = 1 << 15;
/// The error a seed without one (not a number) is ranked by, as the kernels rank it.
const FAR: f32 = 1e30;

impl IkSettings {
    /// Whether a configuration `position` meters and `rotation` radians from its target is within
    /// both tolerances: IK's test of having reached it.
    pub(crate) fn within(&self, position: f32, rotation: f32) -> bool {
        position < self.position_tolerance && rotation < self.rotation_tolerance
    }

    /// Whether only `kept` of a problem's seeds go on past the `screening`.
    pub(crate) fn screens(&self) -> bool {
        self.screening > 0
            && self.screening < self.iterations
            && self.kept < self.seeds
            && self.seeds <= SCREENED_SEEDS
    }

    /// Whether the steps push away from collisions: only then does the choice after the
    /// screening count them.
    pub(crate) fn pushes(&self) -> bool {
        self.collision_step > 0.0
    }

    /// Where a seed stands after the screening, from its `[position error, rotation error, world
    /// clearance, self clearance]` (the clearances zero where the steps do not push): the smaller
    /// goes on first. Seeds still on their way come before those in collision, and those that
    /// have arrived last (most would stay at rest); within each, the nearest first.
    pub(crate) fn standing(&self, seed: &[f32; 4]) -> (u8, f32) {
        let clear = device::collision_free([seed[2], seed[3]]);
        let arrived = clear && self.within(seed[0], seed[1]);
        let error = seed[0] + self.rotation_weight * seed[1];
        let class = if arrived { 2 } else { u8::from(!clear) };
        (class, if error < FAR { error } else { FAR })
    }
}

/// Target poses for a robot's hands, in one world.
#[derive(Clone, Debug)]
pub struct IkProblem {
    /// The world in the batch: the first by default.
    pub world: WorldId,
    /// Each hand's target pose (see `RobotOptions::ee_links`), or `None` to hold the joints only
    /// that hand moves where the seed has them, as an arm that waits.
    pub targets: Vec<Option<Pose>>,
    /// Where seed 0 starts instead of the robot's default configuration: the current state, for a
    /// target close to it (see [`IkSolutions::nearest`]). Every seed starts held joints here. The seed
    /// follows the start joint limits (`RobotOptions::limit_tolerance`).
    pub seed: Option<Vec<f32>>,
    /// Joints that stay where the seed has them, in every seed, even where a targeted hand moves
    /// on them: a mobile base placed beside a table while its arms reach.
    pub hold: Vec<usize>,
    /// Objects the hands hold, as a pick leaves them: each checked as part of the robot, as
    /// attaching it ([`Held::attachment`]) would check it, an object in each hand an entry each.
    /// Empty: nothing. Where more hands than one hold one ([`Held::also`]), a target for one of
    /// them places the others at their grasps, and the result's problem has their targets.
    pub holding: Vec<Held>,
    /// Optional per-hand tool frame offset in each hand's IK frame (empty, or one `Option<Pose>`
    /// per hand): each targeted hand's pose in `targets` targets that offset frame (such as a held
    /// object's frame, a mug's spout or a brush's tip) instead of the hand's IK frame itself, and
    /// [`IkOptions::position_tolerance`] and [`IkOptions::rotation_tolerance`] are met there. The
    /// steps drive the hand's IK frame toward the target moved back by the offset, so where an arm
    /// cannot cancel a turn left at the tool (one of five joints, or with a joint at its limit), a
    /// tool pose it can reach may still be reported missed.
    pub tool_offsets: Vec<Option<Pose>>,
}

impl IkProblem {
    /// A one-handed robot's hand at `target` in the first world, seeded from its default
    /// configuration, holding nothing.
    #[must_use]
    pub fn new(target: Pose) -> Self {
        Self {
            world: WorldId::default(),
            targets: vec![Some(target)],
            seed: None,
            hold: Vec::new(),
            holding: Vec::new(),
            tool_offsets: Vec::new(),
        }
    }
}

/// What [`solve_ik`] found: each problem's solutions by its place in the batch
/// ([`IkResult::at`], which panics past the last problem), and how each seed ended
/// ([`IkResult::seeds`]). Its seeds are stored flat, problem by problem.
#[derive(Clone, Debug)]
pub struct IkResult {
    /// Joints per configuration.
    pub(crate) dof: usize,
    /// Seeds per problem.
    pub(crate) seeds: usize,
    /// Each seed's final configuration, `[problems, seeds, dof]`.
    pub(crate) q: Vec<f32>,
    /// Per item: meters from the target, the worst over the targeted hands.
    pub(crate) position_error: Vec<f32>,
    /// Per item: radians from the target, the worst over the targeted hands.
    pub(crate) rotation_error: Vec<f32>,
    /// Per item: meters from the nearest obstacle.
    pub(crate) world_clearance: Vec<f32>,
    /// Per item: meters between the nearest checked pair of the robot's links.
    pub(crate) self_clearance: Vec<f32>,
    /// Per item: within both tolerances, and collision-free.
    pub(crate) success: Vec<bool>,
}

/// A problem's solutions ([`IkResult::at`]): the configurations of its seeds that reached its
/// targets within the tolerances, collision-free; [`IkResult::seeds`] gives each, its `success`
/// set.
#[derive(Clone, Copy)]
pub struct IkSolutions<'a> {
    result: &'a IkResult,
    problem: usize,
    /// The item of the solution with the most obstacle clearance.
    best: usize,
}

impl<'a> IkSolutions<'a> {
    /// The solution with the most obstacle clearance.
    #[must_use]
    pub fn best(&self) -> &'a [f32] {
        self.result.solution(self.best)
    }

    /// The solution nearest `q` (Euclidean in joint space), which keeps a small move on the same
    /// IK branch: from the robot's current state, the one to go to.
    #[must_use]
    pub fn nearest(&self, q: &[f32]) -> &'a [f32] {
        self.result
            .nearest(self.problem, q)
            .expect("a problem with solutions has one nearest any configuration")
    }
}

impl fmt::Debug for IkSolutions<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IkSolutions")
            .field("problem", &self.problem)
            .field("best", &self.best())
            .finish_non_exhaustive()
    }
}

/// How one seed of a problem ended ([`IkResult::seeds`]), whether or not it reached the targets.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct IkSeed<'a> {
    /// Its final configuration.
    pub q: &'a [f32],
    /// Meters from the target, the worst over the targeted hands.
    pub position_error: f32,
    /// Radians from the target, the worst over the targeted hands.
    pub rotation_error: f32,
    /// Meters from the nearest obstacle (see
    /// [`Evaluation::world_clearance`](crate::Evaluation::world_clearance)).
    pub world_clearance: f32,
    /// Meters between the nearest checked pair of the robot's links.
    pub self_clearance: f32,
    /// Within both tolerances, and collision-free: a solution.
    pub success: bool,
}

impl IkResult {
    /// How many problems it answers.
    pub(crate) fn problems(&self) -> usize {
        self.success.len() / self.seeds
    }

    /// Problem `problem`'s solutions, the seeds that reached its targets collision-free: none
    /// where no seed did. Why it has none costs another solve, so it is not kept here:
    /// [`failures`] says. One pass over its seeds. Panics past the last problem.
    #[must_use]
    pub fn at(&self, problem: usize) -> Option<IkSolutions<'_>> {
        let best = self.best(problem)?;
        Some(IkSolutions {
            result: self,
            problem,
            best,
        })
    }

    /// Each problem's solutions, in order, as [`IkResult::at`] gives them.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Option<IkSolutions<'_>>> {
        (0..self.problems()).map(|problem| self.at(problem))
    }

    /// How each seed of problem `problem` ended, in order: seed 0 from the problem's seed or the
    /// robot's default configuration. Panics past the last problem.
    pub fn seeds(&self, problem: usize) -> impl ExactSizeIterator<Item = IkSeed<'_>> {
        let items = self.items(problem);
        assert!(
            items.end <= self.success.len(),
            "problem {problem} of {}",
            self.problems()
        );
        items.map(|i| IkSeed {
            q: self.solution(i),
            position_error: self.position_error[i],
            rotation_error: self.rotation_error[i],
            world_clearance: self.world_clearance[i],
            self_clearance: self.self_clearance[i],
            success: self.success[i],
        })
    }

    /// Problem `problem`'s items: its seeds, problem by problem.
    pub(crate) fn items(&self, problem: usize) -> Range<usize> {
        problem * self.seeds..(problem + 1) * self.seeds
    }

    /// The results for `problems` problems in groups (`parts`, each with its problems' indices),
    /// as one.
    fn gather(problems: usize, dof: usize, seeds: usize, parts: Vec<(Vec<usize>, Self)>) -> Self {
        let mut parts = parts;
        if parts.len() == 1 && parts[0].0.len() == problems {
            let (_, whole) = parts.remove(0);
            return whole;
        }
        let items = problems * seeds;
        let mut out = Self {
            dof,
            seeds,
            q: vec![0.0; items * dof],
            position_error: vec![0.0; items],
            rotation_error: vec![0.0; items],
            world_clearance: vec![0.0; items],
            self_clearance: vec![0.0; items],
            success: vec![false; items],
        };
        for (mine, part) in parts {
            for (k, &p) in mine.iter().enumerate() {
                let (to, from) = (p * seeds..(p + 1) * seeds, k * seeds..(k + 1) * seeds);
                out.q[to.start * dof..to.end * dof]
                    .copy_from_slice(&part.q[from.start * dof..from.end * dof]);
                out.position_error[to.clone()].copy_from_slice(&part.position_error[from.clone()]);
                out.rotation_error[to.clone()].copy_from_slice(&part.rotation_error[from.clone()]);
                out.world_clearance[to.clone()]
                    .copy_from_slice(&part.world_clearance[from.clone()]);
                out.self_clearance[to.clone()].copy_from_slice(&part.self_clearance[from.clone()]);
                out.success[to].copy_from_slice(&part.success[from]);
            }
        }
        out
    }

    /// Item `item`'s configuration.
    pub(crate) fn solution(&self, item: usize) -> &[f32] {
        &self.q[item * self.dof..(item + 1) * self.dof]
    }

    /// The item of the successful seed of `problem` with the most obstacle clearance.
    fn best(&self, problem: usize) -> Option<usize> {
        self.items(problem)
            .filter(|&i| self.success[i])
            .max_by(|&a, &b| self.world_clearance[a].total_cmp(&self.world_clearance[b]))
    }

    /// The successful seed of `problem` nearest `q` (Euclidean in joint space), which keeps a small
    /// move on the same IK branch.
    pub(crate) fn nearest(&self, problem: usize, q: &[f32]) -> Option<&[f32]> {
        let distance = |i: usize| {
            self.solution(i)
                .iter()
                .zip(q)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
        };
        self.items(problem)
            .filter(|&i| self.success[i])
            .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
            .map(|i| self.solution(i))
    }
}

/// A targeted hand and its errors at the configuration that came nearest. On a tool path's step
/// ([`ToolPathStop::Unreachable`](crate::ToolPathStop)), that configuration is, for a tracked
/// hand, the last iterate of its own solve, or of the solve of the tracked hands that share joints
/// with it, solved together; a hand that holds the object with the path's hand is solved only
/// once every tracked hand reached its pose, and one not solved stands where the step began.
/// Otherwise it is a seed of IK ([`IkFailure::Unreachable`], [`IkFailure::ReachedWithoutPush`],
/// [`PlanFailure::GoalUnreachable`](crate::PlanFailure), and a task's candidate stopped at
/// [`TaskStep::Reach`](crate::TaskStep)): the seed nearest all the targets, or for a hand that
/// misses there, other than the one of those that misses most, the seed nearest its own target of
/// those where it converges, where any does, so the hands of one failure need not be measured at
/// one configuration.
///
/// For a hand under a tool path's [`PoseTolerance`](crate::PoseTolerance), both errors count the
/// slack of its bands and the whole of its free axes, so a hand within its bands can read far from
/// its target: `converged` is the test, each constrained axis within its band to the IK's
/// tolerances.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct HandResidual {
    /// The hand.
    pub hand: Hand,
    /// The target of the frame measured: the hand's IK frame, or its tool offset where one is
    /// given. On a tool path, interpolated between its waypoints.
    pub target: Pose,
    /// Full Euclidean position error in meters, including unconstrained axes.
    pub position_error: f32,
    /// Full angular distance in radians, including unconstrained axes.
    pub rotation_error: f32,
    /// Whether the constrained axes (every axis, but where a tool path's [`PoseTolerance`]
    /// frees some) meet the IK's tolerances there. On a tool path, a tracked hand that converged
    /// could have taken the step: its own solve got there, or, solved together with hands it
    /// shares joints with, it was there where that solve stopped for another's miss. A hand that
    /// holds the object with the path's hand and was not solved for the step is measured where
    /// the step began, so it can read short without having been tried.
    ///
    /// [`PoseTolerance`]: crate::PoseTolerance
    pub converged: bool,
}

impl HandResidual {
    /// Hand `hand`'s IK frame, moved by `offset` where one is given, where `fk` has it, against
    /// `target`: converged within `o`'s tolerances on every axis.
    pub(crate) fn measured(
        robot: &Robot,
        fk: &Fk,
        hand: usize,
        offset: Option<Pose>,
        target: Pose,
        o: &IkSettings,
    ) -> Self {
        let ee = robot.ee_links[hand];
        let (mut position, mut rotation) = (fk.pos[ee], fk.rot[ee]);
        if let Some(offset) = offset {
            position += rotation * offset.position;
            rotation *= Mat3::from_quat(offset.rotation);
        }
        let position_error = position.distance(target.position);
        let rotation_error =
            cpu::rot_log(Mat3::from_quat(target.rotation) * rotation.transpose()).1;
        Self {
            hand: Hand(hand),
            target,
            position_error,
            rotation_error,
            converged: o.within(position_error, rotation_error),
        }
    }
}

/// Hands in words: each that misses its target, and by how much.
pub(crate) struct Missing<'a>(pub(crate) &'a [HandResidual]);

impl fmt::Display for Missing<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut missing = self.0.iter().filter(|hand| !hand.converged).peekable();
        if missing.peek().is_none() {
            return write!(f, "every hand reaches its pose");
        }
        for (k, hand) in missing.enumerate() {
            let separator = if k == 0 { "" } else { ", " };
            write!(
                f,
                "{separator}{} misses by {:.1} mm and {:.3} rad",
                hand.hand,
                1e3 * hand.position_error,
                hand.rotation_error
            )?;
        }
        Ok(())
    }
}

/// Why a problem of an [`IkResult`] has no solution ([`failures`]).
#[derive(Clone, Debug, PartialEq)]
pub enum IkFailure {
    /// No seed reaches the targets within the tolerances, even without the push away from
    /// obstacles. A target may be beyond the arm's reach or a joint limit, or need more seeds
    /// or iterations.
    Unreachable {
        /// Each hand the problem targets, in hand order (those [`Held::also`] places at their
        /// grasps among them), measured on the host by forward kinematics of a seed of
        /// [`failures`]' solve without the push, at the frame its target names. It takes the seed
        /// nearest the targets, whose largest position error over these hands plus half a meter
        /// per radian of its largest rotation error is least (its errors in [`IkResult::seeds`]),
        /// the first on a tie. A hand not `converged` there, other than the one of those that
        /// misses most (the largest position error plus half a meter per radian of rotation error,
        /// the first on a tie), is measured at the seed nearest its target of those where it is
        /// `converged`, where any is. So at least one hand is not `converged`, and
        /// those not `converged` miss, the one with the largest error of those that miss at the
        /// seed nearest all the targets and any other at every seed, and a hand `converged` reaches
        /// its pose at some seed: the hands' residuals need not be of one configuration.
        hands: Vec<HandResidual>,
    },
    /// Seeds reach the targets, but only in collision: what the one with the most clearance
    /// collides with ([`Device::contacts`]). A link against what a hand holds
    /// ([`RobotPart::Held`](crate::RobotPart)) may be of a hand that works on it: name that hand's
    /// links ([`Robot::hand_links`]) in the hold's [`Held::touch_links`], and they may touch it.
    Collides {
        /// Its contacts, nearest first.
        contacts: Vec<Contact>,
    },
    /// No seed in the result reached the targets, but a seed reached them collision-free without
    /// the push away from obstacles. Use its configuration as a joint goal or IK seed.
    ReachedWithoutPush {
        /// Each targeted hand's residual in the original result, measured as for
        /// [`Self::Unreachable`].
        hands: Vec<HandResidual>,
        /// Joint values in robot order of the reaching seed with the greatest minimum of world
        /// and self clearance in the solve without the push.
        configuration: Vec<f32>,
    },
}

impl fmt::Display for IkFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IkFailure::Unreachable { hands } => write!(f, "out of reach: {}", Missing(hands)),
            IkFailure::Collides { contacts } => {
                write!(f, "reached only in collision{}", Nearest(contacts))
            }
            IkFailure::ReachedWithoutPush { .. } => write!(
                f,
                "reached only without the push away from obstacles: its configuration is a joint \
                 goal or a seed"
            ),
        }
    }
}

/// Why each of `problems`, solved by [`solve_ik`] with `o` into `result`, has no solution: `None`
/// where it has one. The push away from obstacles can hold every seed off a pose that collides,
/// so problems no seed reached are solved once more without it. A retry that reaches only in
/// collision supplies the contacts. [`IkFailure::ReachedWithoutPush`] gives a free solution and
/// the original hand errors when the retry finds one. That solve costs what theirs did, so it runs
/// only when asked for, here. A problem past a hand's reach bound took no steps in [`solve_ik`] and
/// is solved here without the bound or the push, to measure how near each hand comes.
pub fn failures(
    device: &Device,
    worlds: &Worlds,
    problems: &[IkProblem],
    result: &IkResult,
    o: &IkOptions,
) -> Result<Vec<Option<IkFailure>>> {
    failures_with(device, worlds, problems, result, &o.settings())
}

/// [`failures`] with the settings `o` fills in.
pub(crate) fn failures_with(
    device: &Device,
    worlds: &Worlds,
    problems: &[IkProblem],
    result: &IkResult,
    o: &IkSettings,
) -> Result<Vec<Option<IkFailure>>> {
    ensure_input!(
        problems.len() == result.problems(),
        "{} IK problems for a result of {}",
        problems.len(),
        result.problems()
    );
    // As the solve saw them: each hand that holds an object with one given a pose placed.
    let placed = checked(device.robot(), worlds, problems, o)?;
    let problems = placed.reported.as_ref();
    let diagnosis = diagnose(device, worlds, problems, result, o, Seeds::Uniform)?;
    let verdicts = diagnosis.verdicts.into_iter().enumerate();
    Ok(verdicts
        .map(|(p, verdict)| {
            Some(match verdict? {
                Verdict::Unreachable(hands) => IkFailure::Unreachable { hands },
                Verdict::Collides(contacts) => IkFailure::Collides { contacts },
                Verdict::FreeRetry(item) => {
                    let retry = diagnosis
                        .retry
                        .as_ref()
                        .expect("`FreeRetry` is set only where `diagnose` ran the retry");
                    IkFailure::ReachedWithoutPush {
                        hands: nearest_hands(device.robot(), &problems[p], result, p, o),
                        configuration: retry.solution(item).to_vec(),
                    }
                }
            })
        })
        .collect())
}

/// What diagnosis found for a problem with no solution in the original result.
#[derive(Clone)]
pub(crate) enum Verdict {
    Unreachable(Vec<HandResidual>),
    Collides(Vec<Contact>),
    /// The item index of the reaching seed with the most clearance in the retry.
    FreeRetry(usize),
}

pub(crate) struct Diagnosis {
    /// One verdict per problem, `None` where the original solve succeeded.
    pub(crate) verdicts: Vec<Option<Verdict>>,
    /// The solve without the push, of the problems that needed one, in their order.
    pub(crate) retry: Option<IkResult>,
}

/// Diagnoses the result of `problems`, as their solve placed them (`hands_placed`), drawn as
/// `seeds` says, and keeps any solutions found without the push. Where the result's solve pushed,
/// that solve draws its seeds over the whole joint range; where it did not, as `seeds` says.
pub(crate) fn diagnose(
    device: &Device,
    worlds: &Worlds,
    problems: &[IkProblem],
    result: &IkResult,
    o: &IkSettings,
    seeds: Seeds,
) -> Result<Diagnosis> {
    o.check_as("IK")?;
    ensure_input!(
        result.seeds == o.seeds,
        "a result of {} seeds per problem, from options with {}",
        result.seeds,
        o.seeds
    );
    let failed: Vec<usize> = (0..result.problems())
        .filter(|&p| result.best(p).is_none())
        .collect();
    let unreached: Vec<usize> = failed
        .iter()
        .copied()
        .filter(|&p| reaching(result, p, o).is_none())
        .collect();
    // With the push, every problem out of reach is solved again without it. Without, those beyond
    // a hand's reach took no steps, so they take them here; with no steps to take, they are as
    // their solve left them.
    let again: Vec<usize> = if o.collision_step != 0.0 {
        unreached
    } else if unreached.is_empty() || o.iterations == 0 {
        vec![]
    } else {
        let unreached_problems = held::subset(problems, &unreached);
        let placed = hands_placed(device.robot(), unreached_problems)?;
        let beyond = beyond_reach(device.robot(), placed.solving(), o);
        (unreached.iter().zip(beyond))
            .filter_map(|(&p, beyond)| beyond.then_some(p))
            .collect()
    };
    let unpushed = IkSettings {
        collision_step: 0.0,
        ..*o
    };
    let retried = if again.is_empty() {
        None
    } else {
        let again = held::subset(problems, &again);
        let spread = if o.collision_step == 0.0 {
            seeds
        } else {
            Seeds::Uniform
        };
        let placed = hands_placed(device.robot(), again)?;
        let unbounded = seeded(
            device, worlds, placed, &unpushed, spread, /* bounded */ false,
        );
        Some(unbounded?.0)
    };
    // Per failed problem, the reaching configuration whose contacts it reports, if any; else the
    // solve that found it out of reach, and its place there.
    let mut colliding: Vec<(usize, WorldId, &[f32])> = vec![];
    let mut out_of_reach: Vec<(usize, &IkResult, usize)> = vec![];
    let mut verdicts = vec![None; result.problems()];
    for &p in &failed {
        let world = problems[p].world;
        if let Some(item) = reaching(result, p, o) {
            colliding.push((p, world, result.solution(item)));
        } else if let Some((solved, k)) = (retried.as_ref()).zip(again.iter().position(|&u| u == p))
        {
            match reaching(solved, k, &unpushed) {
                Some(item) if solved.success[item] => verdicts[p] = Some(Verdict::FreeRetry(item)),
                Some(item) => colliding.push((p, world, solved.solution(item))),
                None => out_of_reach.push((p, solved, k)),
            }
        } else {
            out_of_reach.push((p, result, p));
        }
    }
    // What each collides with, holding what its problem holds.
    let holds: Vec<&[Held]> = colliding
        .iter()
        .map(|&(p, _, _)| &problems[p].holding[..])
        .collect();
    let item_world: Vec<WorldId> = colliding.iter().map(|&(_, world, _)| world).collect();
    let q: Vec<f32> = colliding.iter().flat_map(|&(_, _, q)| q).copied().collect();
    let contacts = device.contacts(worlds, &item_world, &q, 0.0, &holds)?;
    for (&(p, _, _), contacts) in colliding.iter().zip(contacts) {
        verdicts[p] = Some(Verdict::Collides(contacts));
    }
    for (p, solved, k) in out_of_reach {
        let hands = nearest_hands(device.robot(), &problems[p], solved, k, o);
        verdicts[p] = Some(Verdict::Unreachable(hands));
    }
    Ok(Diagnosis {
        verdicts,
        retry: retried,
    })
}

/// Each hand problem `problem` of `result` targets, as [`IkFailure::Unreachable`] says: at the
/// seed nearest the targets, but a hand that misses there, other than the one of those that misses
/// most, at the seed nearest its own target. A seed within the tolerances, of all the targets or of
/// the hand's, comes before any that is not: [`PlanFailure::GoalUnreachable`](crate::PlanFailure)
/// measures hands at seeds that reached them where no solution kept the constraints.
pub(crate) fn nearest_hands(
    robot: &Robot,
    p: &IkProblem,
    result: &IkResult,
    problem: usize,
    o: &IkSettings,
) -> Vec<HandResidual> {
    let error = |position: f32, rotation: f32| {
        let error = position + o.rotation_weight * rotation;
        if error < FAR { error } else { FAR }
    };
    let off = |hand: &HandResidual| error(hand.position_error, hand.rotation_error);
    // Within both tolerances first, then by the weighted error, which alone can put a seed just
    // past one tolerance before one within both.
    let rank = |within: bool, position: f32, rotation: f32| (!within, error(position, rotation));
    let nearer = |a: (bool, f32), b: (bool, f32)| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1));
    let seeds = result.items(problem);
    let seed_rank = |k: usize| {
        let (position, rotation) = (result.position_error[k], result.rotation_error[k]);
        rank(o.within(position, rotation), position, rotation)
    };
    let nearest = (seeds.clone())
        .min_by(|&a, &b| nearer(seed_rank(a), seed_rank(b)))
        .expect("options that pass `check` give every problem a seed");
    let targeted = p.targets.iter().enumerate();
    let targeted: Vec<(usize, Pose, Option<Pose>)> = targeted
        .filter_map(|(hand, target)| {
            let offset = p.tool_offsets.get(hand).copied().flatten();
            Some((hand, (*target)?, offset))
        })
        .collect();
    let mut fk = robot.fk(result.solution(nearest));
    let mut hands: Vec<HandResidual> = (targeted.iter())
        .map(|&(hand, target, offset)| HandResidual::measured(robot, &fk, hand, offset, target, o))
        .collect();
    // Of the hands that miss where all the targets come nearest, the one that misses most is
    // measured there, so that one at least reads short (a hand within its tolerances there can
    // miss by more), and only the others are looked for at every seed: searching every hand made
    // a handover of 336 candidates, most stopped out of reach, take 179 ms where it took 172 on
    // the CPU.
    let most = (0..hands.len())
        .filter(|&h| !hands[h].converged)
        .min_by(|&a, &b| off(&hands[b]).total_cmp(&off(&hands[a])));
    let short: Vec<usize> = (0..hands.len())
        .filter(|&h| !hands[h].converged && Some(h) != most)
        .collect();
    if short.is_empty() {
        return hands;
    }
    let hand_rank =
        |hand: &HandResidual| rank(hand.converged, hand.position_error, hand.rotation_error);
    for k in seeds {
        robot.fk_into(result.solution(k), &mut fk);
        for &h in &short {
            let (hand, target, offset) = targeted[h];
            let here = HandResidual::measured(robot, &fk, hand, offset, target, o);
            if nearer(hand_rank(&here), hand_rank(&hands[h])).is_lt() {
                hands[h] = here;
            }
        }
    }
    hands
}

/// The seed of `problem` with the most clearance among those within `o`'s tolerances,
/// collision-free or not.
fn reaching(result: &IkResult, problem: usize, o: &IkSettings) -> Option<usize> {
    let clearance = |k: usize| result.world_clearance[k].min(result.self_clearance[k]);
    (result.items(problem))
        .filter(|&k| o.within(result.position_error[k], result.rotation_error[k]))
        .max_by(|&a, &b| clearance(a).total_cmp(&clearance(b)))
}

/// Collision-free IK for each problem from [`IkOptions::seeds`] seeds at once, in one
/// [`IkResult`]: each problem's solutions, and every seed's configuration, errors and clearances.
///
/// Seed 0 starts from the problem's seed or else the robot's default configuration, the rest with
/// the joints the targeted hands move drawn uniformly within joint limits. Problems that hold
/// objects ([`IkProblem::holding`]) run as a batch for each set of objects and grasps, in
/// parallel, on the device's hardware; `device` must not hold one in those hands already.
///
/// A problem with a target that a hand's reach bound rules out ([`Robot::hand_reach`],
/// [`HandReach::excludes_at`](crate::HandReach::excludes_at) with `o`, at the hand's tool where it
/// has one) takes no steps: no configuration brings that hand within the tolerances of it. Its
/// seeds come back where they start, as with `iterations: 0`, their errors (the position error at
/// the tool, as for every problem with one) and clearances measured there, and none succeeds;
/// [`failures`] solves it without the bound to say how near each hand comes. The other problems
/// solve as they would without it.
pub fn solve_ik(
    device: &Device,
    worlds: &Worlds,
    problems: &[IkProblem],
    o: &IkOptions,
) -> Result<IkResult> {
    solve_with(device, worlds, problems, &o.settings())
}

/// [`solve_ik`] with the settings `o` fills in.
pub(crate) fn solve_with(
    device: &Device,
    worlds: &Worlds,
    problems: &[IkProblem],
    o: &IkSettings,
) -> Result<IkResult> {
    let (result, _) = seeded(
        device,
        worlds,
        checked(device.robot(), worlds, problems, o)?,
        o,
        Seeds::Uniform,
        /* bounded */ true,
    )?;
    Ok(result)
}

/// Converts tool-frame targets in `targets` to hand IK-frame targets using `tool_offsets`.
pub(crate) fn apply_tool_offsets(targets: &mut [Option<Pose>], offsets: &[Option<Pose>]) {
    for (target, offset) in targets.iter_mut().zip(offsets.iter()) {
        if let (Some(t), Some(off)) = (target, offset) {
            *t = t.rigid().mul_pose(off.rigid().inverse());
        }
    }
}

/// One hand's IK-frame target paired with the tool offset's position in the hand's IK frame
/// (`Vec3::ZERO` when targeting the hand's IK frame), where position error is measured.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IkTarget {
    pub(crate) pose: Pose,
    pub(crate) tool_position: Vec3,
}

/// Prepared IK problems: the solving copy (with tool offsets applied and partners placed) and the
/// reported copy that diagnosis reads ([`diagnose`]).
struct PlacedProblems<'a> {
    solving: Option<Vec<IkProblem>>,
    reported: Cow<'a, [IkProblem]>,
}

impl PlacedProblems<'_> {
    fn solving(&self) -> &[IkProblem] {
        self.solving.as_deref().unwrap_or(&self.reported)
    }
}

/// `problems` prepared for solving: each problem's `tool_offsets` folded into its `targets` (and
/// retained only for hands that had a target, so error measurement sees the offset), and a pose
/// placed for every hand that holds a problem's object together with one given a pose
/// ([`Held::also`]). Out of line, so that `solve_ik` is the code it is without either, which few
/// calls have.
// Inlined, with `trajopt::hands_pinned` and the paths of two hands' tasks in `task.rs` that are
// out of line as this is, the `tasks` example's places on the CPU took 2% to 7% longer on an M3
// Max at one codegen unit; unmeasured at sixteen and on x86.
#[inline(never)]
fn hands_placed<'a>(robot: &Robot, problems: Cow<'a, [IkProblem]>) -> Result<PlacedProblems<'a>> {
    let needs_work = |p: &IkProblem| {
        p.tool_offsets.iter().any(Option::is_some)
            || p.holding.iter().any(|held| !held.also.is_empty())
    };
    if !problems.iter().any(needs_work) {
        return Ok(PlacedProblems {
            solving: None,
            reported: problems,
        });
    }
    let mut solving = problems.to_vec();
    let mut reported = problems.into_owned();
    for (i, (solve, report)) in solving.iter_mut().zip(reported.iter_mut()).enumerate() {
        apply_tool_offsets(&mut solve.targets, &solve.tool_offsets);
        let pairs = solve.targets.iter().zip(&mut solve.tool_offsets);
        for (target, offset) in pairs {
            if target.is_none() {
                *offset = None;
            }
        }
        for held in &solve.holding {
            held.place_hands(robot, &mut solve.targets, &format!("IK problem {i}"))?;
            // The reported problem takes each placed target, at the hand's IK frame where the
            // caller gave the hand no target, as the solve measures it; a tool-frame target given
            // with an offset stays as given, so that solving the report again (`failures`) solves
            // the same.
            for (h, (rt, st)) in report.targets.iter_mut().zip(&solve.targets).enumerate() {
                let offset = report.tool_offsets.get_mut(h);
                if rt.is_none() {
                    *rt = *st;
                    if let Some(offset) = offset {
                        *offset = None;
                    }
                } else if offset.is_none_or(|offset| offset.is_none()) {
                    *rt = *st;
                }
            }
        }
    }
    Ok(PlacedProblems {
        solving: Some(solving),
        reported: Cow::Owned(reported),
    })
}

impl IkOptions {
    /// An `Error::Input` naming the first option [`solve_ik`] cannot run with, as the call itself
    /// returns it: for a host to refuse options when they are set.
    pub fn check(&self) -> Result<()> {
        self.settings().check_as("IK")
    }
}

impl IkSettings {
    /// [`IkOptions::check`], where `what` names the options (`IK`, or a task's).
    pub(crate) fn check_as(&self, what: &str) -> Result<()> {
        ensure_input!(self.seeds > 0, "{what} needs at least one seed");
        ensure_input!(
            device::fits_batch(1, self.seeds),
            "{what} needs at most {} seeds, got {}",
            u32::MAX,
            self.seeds
        );
        ensure_input!(
            self.kept > 0,
            "{what} needs at least one seed kept past the screening"
        );
        ensure_input!(
            self.max_step.is_finite() && self.max_step > 0.0,
            "{what} needs a positive max_step, got {}",
            self.max_step
        );
        ensure_input!(
            self.position_tolerance > 0.0 && self.rotation_tolerance > 0.0,
            "{what} needs positive tolerances, which no seed meets otherwise, got {} m and {} rad",
            self.position_tolerance,
            self.rotation_tolerance
        );
        Ok(())
    }
}

/// The problems ready to solve, with their seeds corrected and hands placed.
fn checked<'a>(
    robot: &Robot,
    worlds: &Worlds,
    problems: &'a [IkProblem],
    o: &IkSettings,
) -> Result<PlacedProblems<'a>> {
    let mut corrected = Cow::Borrowed(problems);
    let n = robot.dof();
    o.check_as("IK")?;
    ensure_input!(
        device::fits_batch(problems.len(), o.seeds),
        "{} IK problems of {} seeds each are more items than a batch holds ({}); solve them in \
         several calls",
        problems.len(),
        o.seeds,
        u32::MAX
    );
    let hands = robot.hands();
    for (i, p) in problems.iter().enumerate() {
        ensure_input!(
            p.targets.len() == hands && p.targets.iter().any(Option::is_some),
            "IK problem {i}: needs a target, or None, for each of the robot's {hands} hands, and at least one target"
        );
        worlds.check(p.world, format_args!("IK problem {i}"))?;
        let poses = p.targets.iter().flatten();
        for pose in poses {
            pose.check(format_args!("IK problem {i}: target"))?;
        }
        ensure_input!(
            p.tool_offsets.is_empty() || p.tool_offsets.len() == hands,
            "IK problem {i}: tool_offsets must be empty or have one entry per hand ({hands}), got {}",
            p.tool_offsets.len()
        );
        let poses = p.tool_offsets.iter().flatten();
        for pose in poses {
            pose.check(format_args!("IK problem {i}: tool_offsets"))?;
        }
        if let Some(seed) = &p.seed {
            robot.correct_position(seed, format_args!("IK problem {i}: seed"), |j, value| {
                let seed = corrected.to_mut()[i]
                    .seed
                    .as_mut()
                    .expect("the cloned problem has a seed");
                seed[j] = value;
            })?;
        }
        if let Some(&j) = p.hold.iter().find(|&&j| j >= n) {
            return Err(input!(
                "IK problem {i}: holds joint {j} of a robot with {n}"
            ));
        }
        held::check_holding(robot, worlds, &p.holding, || format!("IK problem {i}"))?;
    }
    hands_placed(robot, corrected)
}

/// Seeds (items) under which a batch is seeded on the calling thread: handing fewer to the
/// device's pool costs more than it saves.
const SEEDED_ALONE: usize = 4096;

/// Per problem, whether a hand's reach bound ([`Robot::hand_reach`]) rules out its target there:
/// no configuration brings that hand within `o`'s tolerances of it, so no seed can solve the
/// problem. The targets are of the hands' IK frames and the tolerances met at their tools, as
/// [`hands_placed`] leaves them.
fn beyond_reach(robot: &Robot, problems: &[IkProblem], o: &IkSettings) -> Vec<bool> {
    let rules_out = |p: &IkProblem| {
        let mut hands = robot.reach.iter().zip(&p.targets).enumerate();
        hands.any(|(h, pair)| {
            let tool = p.tool_offsets.get(h).copied().flatten();
            let tool = tool.map_or(Vec3::ZERO, |offset| offset.position);
            matches!(pair, (Some(bound), Some(target)) if bound.excludes_within(*target, tool, o.position_tolerance, o.rotation_tolerance))
        })
    };
    problems.iter().map(rules_out).collect()
}

/// One batched IK call's per-item and per-problem slices passed to [`Device::ik`]: each item's
/// world, each problem's hand targets (`[problems, hands]`), the held joints (`[items, dof]`, or
/// empty for none), and which problems take no steps (`[problems]`, or empty for none).
#[derive(Clone, Copy)]
pub(crate) struct IkBatch<'a> {
    pub(crate) item_world: &'a [WorldId],
    pub(crate) targets: &'a [Option<IkTarget>],
    pub(crate) held: &'a [bool],
    pub(crate) frozen: &'a [bool],
}

/// [`solve_ik`] for `problems`, checked, holding what `device` holds, seeded as `spread` says.
/// Those `beyond` marks take no steps: their seeds are measured where they start, as with no
/// iterations, and the others solve as they would without them.
fn solved(
    device: &Device,
    worlds: &Worlds,
    problems: &[IkProblem],
    o: &IkSettings,
    spread: Seeds,
    beyond: &[bool],
) -> Result<IkResult> {
    let robot = device.robot();
    let n = robot.dof();
    let hands = robot.hands();
    let items = problems.len() * o.seeds;
    // Each problem's targets once: its seeds share them, each paired with its tool offset
    // position (`Vec3::ZERO` when targeting the hand's IK frame).
    let targets: Vec<Option<IkTarget>> = problems
        .iter()
        .flat_map(|p| {
            p.targets.iter().enumerate().map(move |(h, &t)| {
                let offset = p.tool_offsets.get(h).copied().flatten();
                let tool_position = offset.map_or(Vec3::ZERO, |off| off.position);
                t.map(|pose| IkTarget {
                    pose,
                    tool_position,
                })
            })
        })
        .collect();
    let item_world: Vec<WorldId> = problems
        .iter()
        .flat_map(|p| std::iter::repeat_n(p.world, o.seeds))
        .collect();
    // Per item and joint, whether it is held; empty when no problem holds one.
    let holding = problems.iter().any(|p| !p.hold.is_empty());
    let flags = problems
        .iter()
        .flat_map(|p| (0..o.seeds * n).map(|i| p.hold.contains(&(i % n))));
    let held: Vec<bool> = if holding { flags.collect() } else { vec![] };
    let hand_joints: Vec<Vec<usize>> = (0..hands).map(|h| robot.hand_joints(Hand(h))).collect();
    // A problem's seeds: its own start, then random configurations of the joints its targets
    // move, drawn from its own generator, so they do not depend on where it is in the batch.
    // Drawn around the start, seed `s` of `o.seeds` takes each joint within `s / (o.seeds - 1)`
    // of its range of the start (a continuous joint within that of half a turn), so the spreads
    // grow evenly to the whole range, which the last seed is drawn from as uniform seeds are.
    let seed = |p: &IkProblem, seeds: &mut [f32]| {
        let mut moved = vec![false; n];
        let targeted = p.targets.iter().enumerate().filter(|(_, t)| t.is_some());
        for (h, _) in targeted {
            for &j in &hand_joints[h] {
                moved[j] = true;
            }
        }
        for &j in &p.hold {
            moved[j] = false;
        }
        let start = p.seed.as_deref().unwrap_or(&robot.default_q);
        let aims = p.targets.iter().flat_map(|t| match t {
            Some(Pose {
                position: v,
                rotation: r,
            }) => [1.0, v.x, v.y, v.z, r.x, r.y, r.z, r.w],
            None => [0.0; 8],
        });
        let mut rng = Rng::for_problem(o.rng_seed, aims.chain(start.iter().copied()));
        for (s, q) in seeds.chunks_mut(n).enumerate() {
            q.copy_from_slice(start);
            if s > 0 {
                let drawn = (0..n).filter(|&j| moved[j]);
                for j in drawn {
                    let (lo, hi) = (robot.lower[j], robot.upper[j]);
                    q[j] = match spread {
                        Seeds::Uniform => rng.range(lo, hi),
                        Seeds::AroundTheSeed => {
                            let f = s as f32 / (o.seeds - 1) as f32;
                            if robot.continuous[j] {
                                let r = 0.5 * f * (hi - lo);
                                rng.range(start[j] - r, start[j] + r)
                            } else {
                                let r = f * (hi - lo);
                                rng.range((start[j] - r).max(lo), (start[j] + r).min(hi))
                            }
                        }
                    };
                }
            }
        }
    };
    let mut q = vec![0.0; items * n];
    let each = q.chunks_mut(o.seeds * n).zip(problems);
    if items < SEEDED_ALONE {
        for (seeds, p) in each {
            seed(p, seeds);
        }
    } else {
        use rayon::prelude::*;
        device.install(|| {
            let each = q.par_chunks_mut(o.seeds * n).zip(problems);
            each.for_each(|(seeds, p)| seed(p, seeds));
        });
    }
    // A robot without collision spheres has nothing to push away from: its push is zero, and
    // leaving the step out leaves out its solve.
    let unpushed = IkSettings {
        collision_step: 0.0,
        ..*o
    };
    let stepped = if robot.spheres.is_empty() {
        &unpushed
    } else {
        o
    };
    let frozen = if beyond.contains(&true) { beyond } else { &[] };
    let batch = IkBatch {
        item_world: &item_world,
        targets: &targets,
        held: &held,
        frozen,
    };
    let solved = device.ik(worlds, batch, &mut q, stepped)?;
    let column = |c: usize| solved.iter().map(|seed| seed[c]).collect();
    let arrived =
        |seed: &[f32; 4]| o.within(seed[0], seed[1]) && device::collision_free([seed[2], seed[3]]);
    Ok(IkResult {
        dof: n,
        seeds: o.seeds,
        q,
        position_error: column(0),
        rotation_error: column(1),
        world_clearance: column(2),
        self_clearance: column(3),
        success: solved.iter().map(arrived).collect(),
    })
}

/// How a problem's seeds after its first are drawn.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Seeds {
    /// Uniformly within the joint limits.
    Uniform,
    /// Around the problem's seed, at spreads growing to the whole range (see `solved`).
    AroundTheSeed,
}

/// [`solve_ik`] with each problem's seeds drawn around its seed, as `plan` solves pose goals: the
/// path ends at the solution nearest the start, and where the seed from the start falls short of
/// the targets, seeds drawn near it still come to solutions near it, an arm whose hand is at its
/// target already mostly where it was, which seeds drawn over the whole range leave far. The
/// problems' seeds must be within the joint limits. With the result, the problems as the solve
/// placed them, for [`diagnose`].
pub(crate) fn solve_ik_near<'a>(
    device: &Device,
    worlds: &Worlds,
    problems: &'a [IkProblem],
    o: &IkSettings,
) -> Result<(IkResult, Cow<'a, [IkProblem]>)> {
    seeded(
        device,
        worlds,
        hands_placed(device.robot(), Cow::Borrowed(problems))?,
        o,
        Seeds::AroundTheSeed,
        /* bounded */ true,
    )
}

/// [`solve_ik`], its seeds drawn as `seeds` says; with `bounded`, problems beyond a hand's reach
/// take no steps ([`solved`]). With the result, the problems as the solve placed them
/// (`hands_placed`), which [`diagnose`] reads.
fn seeded<'a>(
    device: &Device,
    worlds: &Worlds,
    placed: PlacedProblems<'a>,
    o: &IkSettings,
    seeds: Seeds,
    bounded: bool,
) -> Result<(IkResult, Cow<'a, [IkProblem]>)> {
    let solving = placed.solving();
    // Of the targets IK solves for: a tool offset folded in, a hold's other hand placed. Holding
    // an object leaves the hands' chains, and so their bounds, as they are.
    let beyond = if bounded && o.iterations > 0 {
        let beyond = beyond_reach(device.robot(), solving, o);
        if beyond.contains(&true) {
            beyond
        } else {
            vec![]
        }
    } else {
        vec![]
    };
    let holds: Vec<&[Held]> = solving.iter().map(|p| &p.holding[..]).collect();
    let parts = held::by_hold(device, worlds, &holds, |on, items| {
        let these = held::subset(solving, items);
        if beyond.is_empty() {
            solved(on, worlds, &these, o, seeds, &[])
        } else {
            let frozen = held::subset(&beyond, items);
            solved(on, worlds, &these, o, seeds, &frozen)
        }
    })?;
    let result = IkResult::gather(solving.len(), device.robot().dof(), o.seeds, parts);
    Ok((result, placed.reported))
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;
    use crate::trajopt::{PlanSettings, plan_with};
    use crate::{
        CollisionModel, Goal, HandConstraint, Obstacle, PlanFailure, PlanProblem, RobotOptions,
        World, common,
    };

    /// A CPU device for `robot`, and a GPU device where there is an adapter: without one, the GPU
    /// is skipped unless `BATCHPLAN_REQUIRE_GPU` is set.
    fn devices(robot: &Robot) -> Vec<Device> {
        let mut devices = vec![Device::cpu(robot).expect("the CPU device starts")];
        let gpu =
            Device::gpu(robot).or_else(|e| match e.to_string().contains("software renderer") {
                true => Device::gpu_named(robot, "llvmpipe"),
                false => Err(e),
            });
        match gpu {
            Ok(gpu) => devices.push(gpu),
            Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
                eprintln!("skipping GPU: {e}");
            }
            Err(e) => panic!("no GPU: {e}"),
        }
        devices
    }

    /// The collision gradient pushes a slide off its target throughout its travel. At the target
    /// its sphere is still 5 mm clear of the obstacle, so the solve without the push finds a free
    /// end. The plan's goal IK takes those settings too, which a caller cannot give it.
    #[test]
    fn a_free_solution_found_without_the_push_can_end_a_plan() {
        let robot = Robot::from_urdf(
            r#"<robot name="slide"><link name="base"/><link name="tip"/>
              <joint name="slide" type="prismatic"><parent link="base"/><child link="tip"/>
                <axis xyz="1 0 0"/><limit lower="-0.02" upper="0" velocity="1" effort="1"/></joint>
            </robot>"#,
            &RobotOptions {
                collision_model: Some(CollisionModel {
                    spheres: [("tip".into(), vec![[0.0, 0.0, 0.0, 0.01]])].into(),
                    ..Default::default()
                }),
                ..RobotOptions::default()
            },
        )
        .unwrap();
        let target = robot.ee_pose(&[0.0], Hand(0));
        let start = vec![-0.02];
        let to = PlanProblem::new(start.clone(), target);
        let kept = PlanProblem {
            constraints: vec![HandConstraint {
                position: Vec3::new(0.001, f32::INFINITY, f32::INFINITY),
                ..HandConstraint::new(Hand(0), robot.ee_pose(&start, Hand(0)))
            }],
            ..to.clone()
        };
        let goals = [to, kept];
        let problem = IkProblem {
            seed: Some(start),
            ..IkProblem::new(target)
        };
        let o = IkSettings {
            seeds: 1,
            damping: 0.5,
            collision: CollisionWeights {
                margin: 0.1,
                ..IkSettings::default().collision
            },
            ..IkSettings::default()
        };
        let options = PlanSettings {
            goal_ik: o,
            ..PlanSettings::default()
        };
        for d in devices(&robot) {
            let ball = Obstacle::sphere(target.position + 0.025 * Vec3::X, 0.01);
            let worlds = d.upload(&[World::new(vec![ball])]).unwrap();
            let problems = std::slice::from_ref(&problem);
            let pushed = solve_with(&d, &worlds, problems, &o).unwrap();
            let free = IkSettings {
                collision_step: 0.0,
                ..o
            };
            let unpushed = solve_with(&d, &worlds, problems, &free).unwrap();
            let stopped = pushed.seeds(0).next().unwrap();
            assert!(
                pushed.at(0).is_none() && stopped.position_error > 0.015,
                "the pushed seed stops at least 15 mm short"
            );
            let reached = unpushed.seeds(0).next().unwrap();
            assert!(
                reached.success
                    && reached.position_error < 0.0001
                    && reached.world_clearance > 0.004,
                "the same seed reaches within 0.1 mm with more than 4 mm clearance"
            );
            let planned = plan_with(&d, &worlds, &goals, &options).unwrap();
            let end = planned
                .at(0)
                .unwrap_or_else(|why| panic!("free goal: {why}"))
                .path;
            assert!(
                end.last().unwrap().abs() < o.position_tolerance,
                "the path ends within tolerance of the target"
            );
            assert!(
                matches!(planned.at(1), Err(PlanFailure::GoalUnreachable { hands })
                    if hands.len() == 1 && hands[0].converged),
                "the free end breaches the constraint: {:?}",
                planned.at(1).err()
            );
            let why = failures_with(&d, &worlds, problems, &pushed, &o).unwrap();
            let Some(IkFailure::ReachedWithoutPush {
                hands,
                configuration,
            }) = &why[0]
            else {
                panic!("a free solution exists without the push: {:?}", why[0]);
            };
            assert!(
                hands.len() == 1 && !hands[0].converged && hands[0].position_error > 0.015,
                "the hands report where the pushed seed stopped: {hands:?}"
            );
            assert_eq!(
                configuration, reached.q,
                "the configuration is the single seed verified within tolerance and clear"
            );
        }
    }

    /// A hand within both tolerances at a seed reads converged, though a seed past one of them is
    /// nearer its pose by the weighted sum: on a robot whose left hand turns on a 30 cm arm, out of
    /// reach of a pose 1.7 m off, and whose right slides up to 4 mm and turns up to 0.02 rad on the
    /// spot, its pose where both are zero. Without IK steps the seeds stay where they are drawn,
    /// and a rotation weight of 0.001 ranks them by position alone: the right's nearest seed by it
    /// is past the rotation tolerance about half the time, where an eighth of the seeds meet both
    /// (a weight a caller cannot give). Planned to the right's pose alone and kept more than a
    /// millimetre from it, where every solution breaks the constraint, the right reads converged
    /// too.
    #[test]
    fn a_hand_within_its_tolerances_at_a_seed_reads_converged() {
        let urdf = r#"<robot name="turn_and_slide">
          <link name="base"/><link name="l1"/><link name="l_ee"/><link name="r1"/><link name="r_ee"/>
          <joint name="l_turn" type="revolute"><parent link="base"/><child link="l1"/>
            <origin xyz="0 0.3 0"/><axis xyz="0 0 1"/>
            <limit lower="-1" upper="1" velocity="1" effort="1"/></joint>
          <joint name="l_tip" type="fixed"><parent link="l1"/><child link="l_ee"/>
            <origin xyz="0.3 0 0"/></joint>
          <joint name="r_slide" type="prismatic"><parent link="base"/><child link="r1"/>
            <origin xyz="0 -0.3 0"/><axis xyz="1 0 0"/>
            <limit lower="0" upper="0.004" velocity="1" effort="1"/></joint>
          <joint name="r_turn" type="revolute"><parent link="r1"/><child link="r_ee"/>
            <axis xyz="0 0 1"/><limit lower="0" upper="0.02" velocity="1" effort="1"/></joint>
        </robot>"#;
        let options = RobotOptions {
            ee_links: vec!["l_ee".into(), "r_ee".into()],
            ..RobotOptions::default()
        };
        let robot = Robot::from_urdf(urdf, &options).unwrap();
        let joint = |name: &str| robot.joint_names().iter().position(|n| n == name).unwrap();
        let (left, slide, turn) = (joint("l_turn"), joint("r_slide"), joint("r_turn"));
        let mut corner = vec![0.0; robot.dof()];
        (corner[slide], corner[turn]) = (0.004, 0.02);
        let right = robot.ee_pose(&vec![0.0; robot.dof()], Hand(1));
        let o = IkSettings {
            iterations: 0,
            rotation_weight: 0.001,
            collision_step: 0.0,
            ..IkSettings::default()
        };
        let within = |q: &[f32]| q[slide] < o.position_tolerance && q[turn] < o.rotation_tolerance;
        let weighted = |q: &[f32]| q[slide] + o.rotation_weight * q[turn];
        // Seeded from the corner farthest from the right's pose; each far pose draws its own seeds.
        let problems: Vec<IkProblem> = (0..32)
            .map(|i| {
                let far = Pose::new(Vec3::new(2.0, 0.3, 0.01 * i as f32), right.rotation);
                IkProblem {
                    targets: vec![Some(far), Some(right)],
                    seed: Some(corner.clone()),
                    ..IkProblem::new(right)
                }
            })
            .collect();
        let kept = HandConstraint {
            position: Vec3::new(0.0025, f32::INFINITY, f32::INFINITY),
            ..HandConstraint::new(Hand(1), robot.ee_pose(&corner, Hand(1)))
        };
        // Each started at another turn of the left arm, which draws other seeds.
        let plans: Vec<PlanProblem> = (0..16)
            .map(|i| {
                let mut start = corner.clone();
                start[left] = 0.05 * i as f32;
                PlanProblem {
                    constraints: vec![kept],
                    ..PlanProblem::new(start, Goal::Poses(vec![None, Some(right)]))
                }
            })
            .collect();
        let plan_options = PlanSettings {
            goal_ik: o,
            ..PlanSettings::default()
        };
        for d in devices(&robot) {
            let name = d.name();
            let worlds = d.upload(&[World::default()]).unwrap();
            let result = solve_with(&d, &worlds, &problems, &o).unwrap();
            let failures = failures_with(&d, &worlds, &problems, &result, &o).unwrap();
            let mut passed_over = 0;
            for (p, failure) in failures.iter().enumerate() {
                let Some(IkFailure::Unreachable { hands }) = failure else {
                    panic!("{name}: the left hand's pose is out of reach: {failure:?}");
                };
                let seeds = || result.seeds(p).map(|seed| seed.q);
                let reaches = seeds().any(within);
                let all = result
                    .seeds(p)
                    .min_by(|a, b| {
                        let error = |seed: &IkSeed<'_>| {
                            seed.position_error + o.rotation_weight * seed.rotation_error
                        };
                        error(a).total_cmp(&error(b))
                    })
                    .unwrap();
                let own = seeds()
                    .min_by(|a, b| weighted(a).total_cmp(&weighted(b)))
                    .unwrap();
                passed_over += usize::from(reaches && !within(all.q) && !within(own));
                assert!(
                    !hands[0].converged && hands[1].converged == reaches,
                    "{name}: problem {p}, where a seed reaches the right's pose: {reaches}: {hands:?}"
                );
            }
            assert!(
                passed_over > 3,
                "{name}: {passed_over} problems whose seeds nearest by the weighted sum miss the \
                 right's pose where another reaches it"
            );
            let planned = plan_with(&d, &worlds, &plans, &plan_options).unwrap();
            let failures = planned.iter().map(std::result::Result::err);
            for failure in failures {
                assert!(
                    matches!(failure, Some(PlanFailure::GoalUnreachable { hands })
                        if hands.len() == 1 && hands[0].hand == Hand(1) && hands[0].converged),
                    "{name}: IK reaches the pose, and the constraint is what fails: {failure:?}"
                );
            }
            // Of the same seeds, the one nearest the right's pose by the weighted sum alone is past
            // the rotation tolerance in some plans: what a rotation tolerance past the turn's
            // range, where the slide alone decides, reports there.
            let loose = PlanSettings {
                goal_ik: IkSettings {
                    rotation_tolerance: 1.0,
                    ..o
                },
                ..plan_options
            };
            let loosely = plan_with(&d, &worlds, &plans, &loose).unwrap();
            let passed_over = (loosely.iter())
                .filter(|answer| {
                    matches!(answer, Err(PlanFailure::GoalUnreachable { hands })
                        if hands[0].rotation_error >= o.rotation_tolerance)
                })
                .count();
            assert!(
                passed_over > 4,
                "{name}: {passed_over} plans whose seed nearest by the weighted sum misses the right's \
                 pose"
            );
        }
    }

    /// IK reports the clearances `evaluate` finds, with the push and without it (as `failures`
    /// solves again), which finds them once at the end; a few problems after a call that pushed,
    /// whose buffers a GPU uses again, and many.
    #[test]
    fn ik_reports_the_clearances_evaluate_finds() {
        let robot = common::panda().unwrap();
        let scene = [common::tabletop(&mut Rng::new(4))];
        let mut rng = Rng::new(9);
        let problems: Vec<IkProblem> = (0..48)
            .map(|_| IkProblem::new(common::grasp_target(&scene[0], &mut rng)))
            .collect();
        let pushed = IkSettings::default();
        let unpushed = IkSettings {
            collision_step: 0.0,
            ..pushed
        };
        for d in common::devices(&robot) {
            let worlds = d.upload(&scene).unwrap();
            for (o, count) in [(pushed, 16), (unpushed, 16), (unpushed, 48), (pushed, 48)] {
                let ik = solve_with(&d, &worlds, &problems[..count], &o).unwrap();
                let q = configurations(&ik);
                let items = q.len() / robot.dof();
                let e = d
                    .evaluate(
                        &worlds,
                        &vec![WorldId(0); items],
                        &q,
                        &CollisionWeights::NONE,
                    )
                    .unwrap();
                let (world, own): (Vec<f32>, Vec<f32>) = every_seed(&ik)
                    .map(|seed| (seed.world_clearance, seed.self_clearance))
                    .unzip();
                let close =
                    |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-6);
                let call = format!("{}, {count} problems, step {}", d.name(), o.collision_step);
                assert!(close(&world, &e.world_clearance), "{call}: world clearance");
                assert!(close(&own, &e.self_clearance), "{call}: self clearance");
                assert!(
                    !close(&world, &own),
                    "world and self clearance should differ"
                );
            }
        }
    }

    /// Past the screening only each problem's nearest seeds go on: the others stay as the
    /// screening left them, those that go on were the nearest then, and what every seed taking
    /// every step solves is still solved. Without the push away from collisions, as `failures`
    /// solves again, the seeds that go on are the nearest by their errors alone, in collision or
    /// not.
    #[test]
    fn ik_refines_the_seeds_nearest_after_the_screening() {
        refines_the_nearest(IkSettings::default());
        refines_the_nearest(IkSettings {
            collision_step: 0.0,
            ..IkSettings::default()
        });
    }

    /// A small call's buffers are the last call's on a GPU: IK without the push solves alike after
    /// a call that pushed, whose clearances are still in them, and on a device that has solved
    /// nothing.
    #[test]
    fn ik_without_the_push_reads_nothing_of_the_call_before() {
        let robot = common::panda().unwrap();
        let scene = [common::tabletop(&mut Rng::new(4))];
        let mut rng = Rng::new(9);
        let problems: Vec<IkProblem> = (0..16)
            .map(|_| IkProblem::new(common::grasp_target(&scene[0], &mut rng)))
            .collect();
        let unpushed = IkSettings {
            collision_step: 0.0,
            ..IkSettings::default()
        };
        for (used, fresh) in common::devices(&robot)
            .into_iter()
            .zip(common::devices(&robot))
        {
            let solve = |d: &Device, o: &IkSettings| {
                let worlds = d.upload(&scene).unwrap();
                solve_with(d, &worlds, &problems, o).unwrap()
            };
            let pushed = solve(&used, &IkSettings::default());
            // Collisions the choice would count, were it to read them.
            let colliding = every_seed(&pushed)
                .filter(|seed| seed.world_clearance < 0.0 || seed.self_clearance < 0.0);
            assert!(colliding.count() > problems.len(), "{}", used.name());
            let (after, alone) = (solve(&used, &unpushed), solve(&fresh, &unpushed));
            assert_eq!(
                configurations(&after),
                configurations(&alone),
                "{}",
                used.name()
            );
        }
    }

    /// Every seed of every problem of `ik`, in order.
    fn every_seed(ik: &IkResult) -> impl Iterator<Item = IkSeed<'_>> {
        (0..ik.iter().len()).flat_map(move |p| ik.seeds(p))
    }

    /// Every seed's configuration, back to back.
    fn configurations(ik: &IkResult) -> Vec<f32> {
        every_seed(ik).flat_map(|seed| seed.q).copied().collect()
    }

    /// Solves grasps on cluttered tabletops with `o` on every device and checks which seeds went
    /// on past the screening.
    fn refines_the_nearest(o: IkSettings) {
        let robot = common::panda().unwrap();
        let mut rng = Rng::new(4);
        let scene: Vec<World> = (0..48).map(|_| common::tabletop(&mut rng)).collect();
        let problems: Vec<IkProblem> = scene
            .iter()
            .enumerate()
            .map(|(i, world)| IkProblem {
                world: WorldId(i),
                ..IkProblem::new(common::grasp_target(world, &mut rng))
            })
            .collect();
        assert!(o.screens(), "the first steps screen");
        let pushes = o.pushes();
        for d in common::devices(&robot) {
            let worlds = d.upload(&scene).unwrap();
            let solve = |o: &IkSettings| solve_with(&d, &worlds, &problems, o).unwrap();
            let every = |iterations: u32| IkSettings {
                iterations,
                kept: o.seeds,
                ..o
            };
            let (screened, staged, full) = (
                solve(&every(o.screening)),
                solve(&o),
                solve(&every(o.iterations)),
            );
            let clear = |s: IkSeed<'_>| s.world_clearance >= 0.0 && s.self_clearance >= 0.0;
            let error = |s: IkSeed<'_>| s.position_error + o.rotation_weight * s.rotation_error;
            // How near a seed that had not arrived was after the screening, as the choice ranks
            // them: where IK pushes, any collision-free seed before any that is not.
            let cost = |s: IkSeed<'_>| {
                if pushes && !clear(s) {
                    1e6 + error(s)
                } else {
                    error(s)
                }
            };
            // Arrived, as the choice sees it: collisions count where IK pushes away from them.
            let arrived = |s: IkSeed<'_>| {
                o.within(s.position_error, s.rotation_error) && (clear(s) || !pushes)
            };
            let (mut went_on, mut colliding) = (0, 0);
            for p in 0..problems.len() {
                // Each seed as the screening left it; those that went on moved since.
                let seeds: Vec<_> = screened.seeds(p).collect();
                let moved = staged
                    .seeds(p)
                    .zip(&seeds)
                    .map(|(after, at)| after.q != at.q);
                let refined: Vec<usize> = moved
                    .enumerate()
                    .filter_map(|(s, moved)| moved.then_some(s))
                    .collect();
                assert!(
                    refined.len() <= o.kept,
                    "{}: problem {p} refined {refined:?}",
                    d.name()
                );
                assert!(
                    refined.iter().all(|&s| !seeds[s].success),
                    "{}: problem {p} sends on a seed that had arrived",
                    d.name()
                );
                let farthest = refined.iter().map(|&s| cost(seeds[s])).fold(0.0, f32::max);
                let left = (0..seeds.len()).filter(|s| !refined.contains(s) && !arrived(seeds[*s]));
                // A seed stuck short of its target does not move when sent on either: only seeds
                // left behind while nearer than one that went on would be a wrong choice.
                let nearer = left.filter(|&s| cost(seeds[s]) < farthest).count();
                assert!(
                    nearer + refined.len() <= o.kept,
                    "{}: problem {p} left {nearer} seeds nearer than one it refined",
                    d.name()
                );
                went_on += refined.len();
                colliding += refined.iter().filter(|&&s| !clear(seeds[s])).count();
            }
            assert!(
                went_on > problems.len(),
                "{}: only {went_on} seeds went on",
                d.name()
            );
            // Without the push, seeds in collision go on too: counting collisions would send
            // others.
            assert!(
                pushes || colliding > 4,
                "{}: only {colliding} of the seeds that went on were in collision",
                d.name()
            );
            // The seeds left behind rarely cost a problem its solution.
            let solved = |ik: &IkResult| ik.iter().filter(Option::is_some).count();
            let (staged, full) = (solved(&staged), solved(&full));
            assert!(
                staged + 1 >= full && staged > problems.len() / 2,
                "{}: {staged} problems solved, {full} when every seed takes every step",
                d.name()
            );
        }
    }
}
