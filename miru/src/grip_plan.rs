//! Planning on measured closing regions, one bounded batch of worlds at a time.
use std::collections::HashMap;

use batchplan::{
    CandidateStop, Device, Grasp, Gripper, Held, Hold, Obstacle, ObstacleId, Pick, Pose, Pull,
    Screw, TaskFailure, TaskOptions, TaskPlan, TaskStep, Touch, Turn, WorldId, Worlds,
};
use glam::Vec3;

use crate::error::{Result, ensure_input, input};
use crate::{GripWorlds, Gripped, Of, Planned};

/// A measured point the fingers should close on, or a caller-specified neighborhood.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum GripTarget {
    /// The point lies inside the opposing pads' closing region at the chosen opening.
    Point(Vec3),
    /// The measured contact midpoint is within the caller's radius.
    Near {
        /// Point in the observation's frame (meters).
        point: Vec3,
        /// Maximum distance from the point (meters).
        radius: f32,
    },
}

impl GripTarget {
    fn accepts(self, source: &GripWorlds<'_>, candidate: &Grasp) -> bool {
        match self {
            Self::Point(point) => source.closes_on(candidate, point),
            Self::Near { point, radius } => {
                candidate.contacts[0]
                    .midpoint(candidate.contacts[1])
                    .distance(point)
                    <= radius
            }
        }
    }
}

/// Which grasps to plan on, how many complete plans will do, and how much to keep in flight.
#[derive(Clone, Copy, Debug)]
pub struct GripSearch {
    /// Select by measured position, preserving the input order.
    pub target: Option<GripTarget>,
    /// How many complete plans will do; `None` tries every eligible candidate.
    pub enough: Option<usize>,
    /// Maximum projected worlds in an in-flight batch. Winners requested with `enough` are
    /// additionally retained. Choose this for available memory; fine grids can be tens of MB.
    pub batch: usize,
}

impl Default for GripSearch {
    fn default() -> Self {
        Self {
            target: None,
            enough: Some(1),
            batch: 1,
        }
    }
}

/// The original measured candidate and its projected world, provided while configuring a task.
#[derive(Debug)]
#[non_exhaustive]
pub struct GripCandidate<'a> {
    /// Original index in the supplied ordered grasps.
    pub index: usize,
    /// Original grasp, including its finger opening in meters.
    pub candidate: &'a Grasp,
    /// The owner of each obstacle in the projection, by its id (`of[id.0]`).
    pub of: &'a [Of],
    /// Touches `configure` may add to obstacles of the projected world, each with the obstacle it
    /// is added to: the cell's own, such as a mounted robot's base on its table. Empty at first.
    pub touches: &'a mut Vec<(ObstacleId, Touch)>,
    split: &'a Gripped,
    world: WorldId,
    gripper: &'a Gripper,
}

impl GripCandidate<'_> {
    /// The candidate's one hold: its projected pose with the fingers at its opening, as loaded
    /// where that is the loaded gap ([`Hold::new`]), at cost 0.
    fn hold(&self) -> Hold {
        Hold::new(self.split.grasp, self.candidate.opening, self.gripper)
    }

    /// A split pick in the candidate's world, with the whole movable body selected.
    #[must_use]
    pub fn pick(&self, start: &[f32]) -> Pick {
        Pick {
            hand: self.gripper.hand(),
            body: self.split.body.clone(),
            world: self.world,
            ..Pick::new(start, self.split.part, [self.hold()])
        }
    }

    /// A turn about the supplied screw with the measured part fixed in the world. Choose
    /// `None` explicitly for rotation about the hand's z axis through the grasp.
    #[must_use]
    pub fn turn(&self, start: &[f32], screw: Option<Screw>, angle: f32) -> Turn {
        Turn {
            hand: self.gripper.hand(),
            stays: true,
            screw,
            world: self.world,
            ..Turn::new(start, self.split.part, [self.hold()], angle)
        }
    }

    /// A straight draw with the measured part fixed in the world.
    #[must_use]
    pub fn pull(&self, start: &[f32], direction: Vec3, distance: f32) -> Pull {
        Pull {
            hand: self.gripper.hand(),
            world: self.world,
            ..Pull::new(start, self.split.part, [self.hold()], direction, distance)
        }
    }
}

/// A complete candidate and its collision worlds, `E` what its task's plan changes ([`GripTask`]).
/// Keep this result to execute its trajectories.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GripPlan<E> {
    /// The measured grasp in the look's frame, including the opening used for the plan.
    pub grasp: Grasp,
    /// The trajectories. The candidate index is the original index in the supplied slice.
    pub plan: TaskPlan<E>,
    /// Exact locked joint values configured for this candidate, including asymmetric fingers:
    /// empty where the fingers are as loaded.
    pub locked: HashMap<String, f32>,
    /// Source for `Observed::picked` and the original collision world.
    pub grip: Gripped,
    contact: Planned,
    lift: Option<Planned>,
}

impl<E> GripPlan<E> {
    /// The world checked for this motion, with its original obstacle attribution and touches.
    /// For a pick's departure, use the returned hold and the closed finger values as well.
    #[must_use]
    pub fn world(&self, stage: TaskStep) -> &Planned {
        match stage {
            TaskStep::Start | TaskStep::Transit => &self.grip.scene,
            TaskStep::Depart => self.lift.as_ref().unwrap_or(&self.contact),
            TaskStep::Reach
            | TaskStep::Turn
            | TaskStep::Pull
            | TaskStep::Approach
            | TaskStep::Timing => &self.contact,
        }
    }
}

/// Why a measured candidate yielded no complete motions.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum GripStop {
    /// The requested hand pose is provably outside the loaded chain's reach, even allowing
    /// the IK tolerances. No world was projected for this candidate.
    OutsideReach {
        /// Requested hand pose in the look's frame.
        at: Pose,
    },
    /// The look could not isolate a contact part.
    NoPart,
    /// A batchplan motion stopped. Its contact indices name obstacles in `of`; the dense
    /// collision grids have already been dropped.
    Motion {
        /// The failed stage, reason, contacts and any partial turn/draw.
        stop: CandidateStop,
        /// Source attribution for the obstacle numbers in the stop.
        of: Vec<Of>,
    },
}

/// A stopped candidate in the original input's numbering.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GripFailure {
    /// Original candidate index.
    pub candidate: usize,
    /// The projection or motion failure.
    pub reason: GripStop,
}

/// The perceived objects that would be displaced by picking their support.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SupportedObjects {
    /// The proposed pick target's ID.
    pub object: u32,
    /// Other perceived IDs standing on the target, directly or transitively, in memory order.
    pub supports: Vec<u32>,
}

/// The requested prefix of feasible candidates and diagnostics for attempted failures.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GripPlans<E> {
    /// A pick was refused before projection because another perceived object stands on its target.
    /// Set once for the whole search, when at least one supplied grasp meets its target selector.
    pub blocked: Option<SupportedObjects>,
    /// Actual calls to a batched motion solver, excluding projection-only batches.
    pub batches: usize,
    /// Least cost first, the quickest among equals, ties in original input order.
    pub plans: Vec<GripPlan<E>>,
    /// Eligible candidates that failed, in original order.
    pub failures: Vec<GripFailure>,
}

impl<E> Default for GripPlans<E> {
    fn default() -> Self {
        Self {
            blocked: None,
            batches: 0,
            plans: vec![],
            failures: vec![],
        }
    }
}

/// An interruption stays distinct from a completed search, even when a plan was already found.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum GripOutcome<E> {
    /// The requested number of plans or the end of the input was reached.
    Complete(GripPlans<E>),
    /// The caller stopped the search; holds the completed work.
    Interrupted(GripPlans<E>),
}

/// An ordinary [`Pick`], [`Turn`] or [`Pull`] for a measured grasp. Its plans' effect
/// ([`TaskPlan::effect`]) is a pick's [`Held`], a turn's or a pull's [`Obstacle`].
pub trait GripTask: sealed::Task {}
impl GripTask for Pick {}
impl GripTask for Turn {}
impl GripTask for Pull {}

mod sealed {
    use super::{
        Device, GripCandidate, Gripped, Held, Hold, Obstacle, Pick, Planned, Pull, Result,
        TaskFailure, TaskOptions, TaskPlan, Turn, Worlds,
    };

    /// Each task's answer, in order, as `batchplan::pick` gives them.
    type Outcomes<E> = Vec<std::result::Result<Vec<TaskPlan<E>>, TaskFailure>>;

    pub trait Task: Clone {
        /// What a plan of the task changes.
        type Effect;
        const PICK: bool = false;
        fn run(
            device: &Device,
            worlds: &Worlds,
            tasks: &[Self],
            o: &TaskOptions,
        ) -> Result<Outcomes<Self::Effect>>;
        fn matches(&self, c: &GripCandidate<'_>) -> bool;
        fn holds(&self) -> &[Hold];
        fn lift(&self, _split: &Gripped) -> Result<Option<Planned>> {
            Ok(None)
        }
    }

    impl Task for Pick {
        type Effect = Held;
        const PICK: bool = true;
        fn run(d: &Device, w: &Worlds, t: &[Self], o: &TaskOptions) -> Result<Outcomes<Held>> {
            batchplan::pick(d, w, t, o)
        }
        fn holds(&self) -> &[Hold] {
            &self.grasps
        }
        fn matches(&self, c: &GripCandidate<'_>) -> bool {
            self.world == c.world
                && self.hand == c.gripper.hand()
                && self.object == c.split.part
                && self.grasps.len() == 1
                && self.grasps[0].pose == c.split.grasp
                && self.transit_world.is_none()
                && self.depart_world.is_none()
                && self.body == c.split.body
        }
        fn lift(&self, split: &Gripped) -> Result<Option<Planned>> {
            // The lift's world keeps the split's ids, and so what each stands for.
            Ok(Some(Planned {
                world: self.lift_world(&split.scene.world)?,
                of: split.scene.of.clone(),
            }))
        }
    }
    impl Task for Pull {
        type Effect = Obstacle;
        fn run(d: &Device, w: &Worlds, t: &[Self], o: &TaskOptions) -> Result<Outcomes<Obstacle>> {
            batchplan::pull(d, w, t, o)
        }
        fn holds(&self) -> &[Hold] {
            &self.grasps
        }
        fn matches(&self, c: &GripCandidate<'_>) -> bool {
            self.world == c.world
                && self.hand == c.gripper.hand()
                && self.object == c.split.part
                && self.grasps.len() == 1
                && self.grasps[0].pose == c.split.grasp
                && self.transit_world.is_none()
        }
    }
    impl Task for Turn {
        type Effect = Obstacle;
        fn run(d: &Device, w: &Worlds, t: &[Self], o: &TaskOptions) -> Result<Outcomes<Obstacle>> {
            batchplan::turn(d, w, t, o)
        }
        fn holds(&self) -> &[Hold] {
            &self.grasps
        }
        fn matches(&self, c: &GripCandidate<'_>) -> bool {
            self.world == c.world
                && self.hand == c.gripper.hand()
                && self.object == c.split.part
                && self.grasps.len() == 1
                && self.grasps[0].pose == c.split.grasp
                && self.transit_world.is_none()
                && self.stays
        }
    }
}

impl GripWorlds<'_> {
    /// Tries an ordered slice on its per-grasp worlds. Configure one ordinary task with the
    /// candidate's constructor, setting the cell's static touches and motion options, and the
    /// hold's locked finger positions or cost where they are the caller's: the constructor holds
    /// the grasp with the fingers at its opening ([`Hold::new`]). It owns the single grasp's
    /// pose, the world, the hand and the contact geometry.
    /// All stages start from the projected world. A pick may additionally name measured support
    /// indices. Its returned departure world has these permissions confined to the held body.
    ///
    /// The first `enough` candidates that succeed in input order are returned least cost first, the
    /// quickest among equals. Each batch is checked by the corresponding batched batchplan
    /// primitive; IK on the GPU can round differently at different batch sizes. `should_stop` is
    /// polled before projection, before planning a batch, and after batch completion. A pick that
    /// would take another object with it checks candidate inputs and selection, records the
    /// supported IDs once in [`GripPlans::blocked`], and projects no candidate worlds.
    pub fn plan<T: GripTask>(
        &self,
        grasps: &[Grasp],
        search: &GripSearch,
        options: &TaskOptions,
        mut should_stop: impl FnMut() -> bool,
        mut configure: impl FnMut(&mut GripCandidate<'_>) -> T,
    ) -> Result<GripOutcome<T::Effect>> {
        ensure_input!(
            search.batch > 0 && search.enough != Some(0),
            "grip search needs a positive batch and plan count, got {search:?}"
        );
        if let Some(target) = search.target {
            let valid = match target {
                GripTarget::Point(point) => point.is_finite(),
                GripTarget::Near { point, radius } => {
                    point.is_finite() && radius.is_finite() && radius >= 0.0
                }
            };
            ensure_input!(valid, "invalid grip target {target:?}");
        }
        if self.reach.is_some() {
            options.check()?;
        }
        let mut result = GripPlans::default();
        let mut candidates = grasps.iter().enumerate();
        let blocked = if T::PICK { self.blocked.as_ref() } else { None };
        let enough = search.enough.unwrap_or(usize::MAX);
        let mut window = None;
        let interrupted = loop {
            let mut batch = vec![];
            let mut tasks = vec![];
            let mut stopped = false;
            for (index, candidate) in candidates.by_ref() {
                if should_stop() {
                    stopped = true;
                    break;
                }
                if blocked.is_some() || search.target.is_some() {
                    self.validate(candidate)?;
                }
                if search
                    .target
                    .is_some_and(|target| !target.accepts(self, candidate))
                {
                    continue;
                }
                if let Some(blocked) = blocked {
                    result.blocked.get_or_insert_with(|| blocked.clone());
                    continue;
                }
                if self
                    .reach
                    .as_ref()
                    .is_some_and(|reach| reach.excludes(candidate.pose, &options.ik))
                {
                    self.validate(candidate)?;
                    result.failures.push(GripFailure {
                        candidate: index,
                        reason: GripStop::OutsideReach { at: candidate.pose },
                    });
                    continue;
                }
                let Some(mut split) = self.project_in(candidate, &mut window)? else {
                    result.failures.push(GripFailure {
                        candidate: index,
                        reason: GripStop::NoPart,
                    });
                    continue;
                };
                let world = WorldId(batch.len());
                let mut touches = vec![];
                let mut c = GripCandidate {
                    index,
                    candidate,
                    of: &split.scene.of,
                    touches: &mut touches,
                    split: &split,
                    world,
                    gripper: self.gripper,
                };
                let task = configure(&mut c);
                ensure_input!(
                    task.matches(&c),
                    "grip task {index} changed the source hand, world, grasp or collision body"
                );
                for (id, touch) in touches {
                    let obstacle = split.scene.world.get_mut(id);
                    let obstacle = obstacle.ok_or_else(|| {
                        input!(
                            "grip task {index} lets obstacle {} be touched, which its world lacks",
                            id.0
                        )
                    })?;
                    obstacle.touch.push(touch);
                }
                tasks.push(task);
                batch.push((index, *candidate, split));
                if batch.len() == search.batch {
                    break;
                }
            }
            if stopped || should_stop() {
                break true;
            }
            if batch.is_empty() {
                break false;
            }
            let worlds: Vec<_> = batch
                .iter()
                .map(|(_, _, g)| g.scene.world.clone())
                .collect();
            let uploaded = self.device.upload(&worlds)?;
            result.batches += 1;
            let solved = T::run(self.device, &uploaded, &tasks, options)?;
            let answered = batch.into_iter().zip(tasks).zip(solved);
            for (((index, grasp, grip), task), outcome) in answered {
                match outcome {
                    Ok(mut plans) => {
                        if result.plans.len() < enough {
                            let mut plan =
                                plans.pop().expect("a successful single grasp has one plan");
                            plan.candidate = index;
                            let mut contact = grip.scene.clone();
                            let fingers = self.device.robot().finger_links(self.gripper.hand());
                            contact.world[grip.part].touch.push(Touch::new(fingers));
                            let lift = task.lift(&grip)?;
                            result.plans.push(GripPlan {
                                grasp,
                                plan,
                                locked: task.holds()[0].locked.clone(),
                                grip,
                                contact,
                                lift,
                            });
                        }
                    }
                    Err(mut failure) => {
                        let stop = failure
                            .candidates
                            .pop()
                            .expect("a failed single grasp has one stop");
                        result.failures.push(GripFailure {
                            candidate: index,
                            reason: GripStop::Motion {
                                stop,
                                of: grip.scene.of,
                            },
                        });
                    }
                }
            }
            if should_stop() {
                break true;
            }
            if result.plans.len() >= enough || candidates.len() == 0 {
                break false;
            }
        };
        // Least cost first, the quickest among equals, as a task's plans come.
        result.plans.sort_by(|a, b| {
            let cost = a.plan.cost.partial_cmp(&b.plan.cost);
            let quicker = || a.plan.duration().total_cmp(&b.plan.duration());
            cost.expect("batchplan refuses a cost that is not finite")
                .then_with(quicker)
        });
        result.failures.sort_by_key(|f| f.candidate);
        Ok(if interrupted {
            GripOutcome::Interrupted(result)
        } else {
            GripOutcome::Complete(result)
        })
    }
}
