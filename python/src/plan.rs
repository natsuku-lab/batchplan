//! Planning paths.

use std::time::Duration;

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString};

use crate::device::{Device, Worlds};
use crate::error::OrRaise;
use crate::field::{
    self, Deferred, Either, Field, In, Out, Tuple, mirror_enum, tuple_field, value_class,
};
use crate::ik::HandResidual;
use crate::world::Pose;

value_class! {
    /// How `plan` searches, shortens, fits and optimizes paths.
    PlanOptions(batchplan::PlanOptions) {
        /// Seeds trajectory optimization runs per problem, besides the searched path: its spline,
        /// the straight lines to the goal and its equivalents, then bends through random via
        /// points. 0 keeps the searched path as it is.
        seeds: usize,
        /// B-spline control points per path, including the three pinned at each end (at least 7).
        /// A searched path that no spline this size follows is fitted again with twice as many.
        control_points: usize,
        /// Requested distance from world obstacles (meters), 1 cm by default. The search first
        /// tries 1.5 times this distance and shortcuts try the requested distance. If a spline
        /// cannot keep it, its samples must still clear the world by 2 mm, or the requested
        /// distance if smaller. These margins taper to zero within 0.5 joint-space distance of the
        /// start and goals.
        clearance: f32,
        /// Samples drawn from the joint ranges without clearance, 10,000 by default. The initial
        /// clearance search gets up to `min(max_samples, 500)` additional samples. Samples near the
        /// straight line are extra. Zero tries only straight lines and their bends.
        max_samples: usize,
        /// Seed of the plan's random choices: where the search's samples start in their Halton
        /// sequence, the optimization seeds' random via points, and the starting configurations of
        /// IK for pose goals, so a retry with another seed varies all three. Each problem draws its
        /// own via points from it and its start and goal, so a problem's plan does not depend on
        /// the others in its batch, except that a GPU's IK for pose goals rounds by the batch's
        /// size (as `solve_ik` there does).
        rng_seed: u64,
        /// Seconds after which optimizing and searching stop and the best valid paths so far are
        /// returned; validation still runs after it, and so does timing the paths with `timed`.
        /// Pose goals' first round of IK counts toward it and always runs; their later rounds do
        /// not start once it has passed. Results then depend on machine speed; without a budget
        /// they are the same on every run.
        time_budget: Option<Duration>,
        /// Times each path too, so that every answer carries a `trajectory` at full speed: where it
        /// is quicker, on control points placed along the path where the motion passes them at even
        /// times. It is checked as the path was and kept only where it keeps the clearance the path
        /// keeps. An answer has none where gravity alone breaks a torque limit along its path. A
        /// quicker motion leaves less room to brake, so `Trajectory.stop` refuses more often, most
        /// of all on short moves. An answer is then its problem's quickest seed, not its shortest.
        timed: bool,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }

        /// Raises the `InputError` the call raises for these options, naming the first one it
        /// cannot run with: for a host to refuse options when they are set.
        fn check(&self) -> PyResult<()> {
            self.0.check().or_raise()
        }
    }
}

value_class! {
    /// How the robot is already moving where a plan starts: joint velocity and acceleration.
    StartMotion(batchplan::StartMotion) {
        /// Per joint, rad/s (m/s for prismatic joints).
        velocity: Vec<f32>,
        /// Per joint, rad/s² (m/s²).
        acceleration: Vec<f32>,
    }
    methods {
        #[new]
        fn new(velocity: In<Vec<f32>>, acceleration: In<Vec<f32>>) -> PyResult<Self> {
            Ok(Self(batchplan::StartMotion {
                velocity: velocity.0,
                acceleration: acceleration.0,
            }))
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

value_class! {
    /// One stop on a hand's route, for a `PlanProblem` whose goal is each hand's stops.
    Stop(batchplan::Stop) {
        /// Where the hand's own joints rest, at the requested turns, in `Robot.hand_joints`' order.
        joints: Vec<f32>,
        /// Seconds the hand stays at rest here before it may leave, as a weld or a scan takes.
        dwell: f32,
        /// The leg to here from the stop before, where the caller has it already: the hand's
        /// joints of a path `plan` returned, from the last stop (the start, for the first) to
        /// `joints`. The fitter times the route on the common knot grid and checks the
        /// resulting spline. With `None`, `plan` routes the leg.
        path: Option<Vec<f32>>,
    }
    methods {
        #[new]
        #[pyo3(signature = (joints, dwell = 0.0, path = None))]
        fn new(joints: In<Vec<f32>>, dwell: f32, path: Option<In<Vec<f32>>>) -> Self {
            Self(batchplan::Stop {
                joints: joints.0,
                dwell,
                path: path.map(|path| path.0),
            })
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

tuple_field!(batchplan::Stop, Vec<batchplan::Stop>);

value_class! {
    /// A path from a start to a joint goal, hand poses or ordered stops in one world.
    PlanProblem(batchplan::PlanProblem) {
        /// The world's index in the batch.
        world: batchplan::WorldId,
        /// Where the path starts.
        start: Vec<f32>,
        /// A joint configuration, hand poses or an ordered list of stops per hand.
        ///
        /// A configuration is reached up to whole turns: continuous joints turn the short way (or
        /// the long way, if that is the one that is free), and a joint whose range spans more than
        /// a turn may end a turn away from this value when that is nearer or free.
        ///
        /// Give a single hand a `Pose`, or give a `Pose` or `None` per hand. Pose goals come back
        /// as a tuple. For `None`, IK leaves that hand's exclusive joints at their start values.
        /// List them in `hold` to keep them still along the path. `plan` solves IK from `start`,
        /// its other seeds drawn around it at spreads growing to the joints' whole ranges
        /// (`IkOptions()`'s, with more seeds where those find nothing collision-free). The path
        /// ends at the nearest free solution to `start`, up to whole turns, that keeps the
        /// problem's constraints.
        ///
        /// Give each hand's `Stop`s in the order it visits them, a sequence per hand (empty for a
        /// hand that stays), to send several arms each through its own stops: `plan` routes
        /// every leg against the world and the hand's own arm, then times all the routes
        /// together. A hand rests at each stop for its dwell and leaves as soon as its next leg
        /// keeps clear of where the other hands are by then, the hand with the most time left
        /// first. `Planned.trajectory` is the whole schedule, checked collision-free
        /// continuously. The hands' joints are disjoint, and the problem starts at rest with no
        /// ongoing motion, constraints or held objects. A witnessed collision gives
        /// `PlanFailure.MotionConflict`. An uncertified fit can give `PlanFailure.NoSpline`.
        goal: batchplan::Goal,
        /// How the robot is already moving at `start`, to replan mid-motion; `None` starts at
        /// rest.
        start_motion: Option<batchplan::StartMotion>,
        /// Joints that stay where `start` has them, as an arm that waits while another moves;
        /// `goal` has the same values there.
        hold: Vec<usize>,
        /// Previous trajectory and elapsed seconds. Its joints listed in `hold` keep moving
        /// on their original clock. Read the combined executable motion from `Planned.trajectory`.
        ongoing: Option<(batchplan::Trajectory, f32)>,
        /// Where the hands must stay along the whole path, as a tray carried upright; `start` and
        /// `goal` must keep them. Every state the path is checked at keeps them.
        constraints: Vec<batchplan::HandConstraint>,
        /// Objects the hands hold along the path (`Held`s), as a pick leaves them: each checked
        /// as part of the robot, as attaching it (`Held.attachment`) would check it, an object in
        /// each hand an entry each. Empty: nothing.
        holding: Vec<batchplan::Held>,
        /// Optional per-hand tool frame offset in each hand's IK frame (empty, a single `Pose`,
        /// or a `Pose` or `None` per hand): for a pose goal, each targeted hand's pose targets
        /// that offset frame instead of the hand's IK frame, and `IkOptions()`'s tolerances are met
        /// there. Its steps drive the hand's IK frame toward the target moved back by the offset,
        /// so where an arm cannot cancel a turn left at the tool (one of five joints, or with a
        /// joint at its limit), a tool pose it can reach may still be reported unreachable.
        tool_offsets: Vec<Option<batchplan::Pose>>,
    }
    methods {
        /// Plan from rest to a configuration, poses or stops, with every joint free to move.
        #[new]
        #[pyo3(signature = (world, start, goal, **changes))]
        fn new(
            world: usize,
            start: In<Vec<f32>>,
            goal: In<batchplan::Goal>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let problem = batchplan::PlanProblem {
                world: batchplan::WorldId(world),
                ..batchplan::PlanProblem::new(
                    start.0,
                    goal.0,
                )
            };
            Ok(Self(Self::changed(problem, changes)?))
        }

        /// Bound each targeted hand origin to a vertical column about its goal, preserving the
        /// problem's other constraints. Half-width is in world meters, tilt and twist in radians.
        #[pyo3(signature = (robot, *, half_width, tilt, twist))]
        fn with_vertical_approach(
            &self, robot: &crate::robot::Robot, half_width: f32, tilt: f32, twist: f32,
        ) -> PyResult<Self> {
            self.0.clone().with_vertical_approach(&robot.0, half_width, tilt, twist)
                .map(Self).or_raise()
        }
    }
}

tuple_field!(batchplan::PlanProblem);

/// A configuration from any array-like, or poses: a `Pose`, or a sequence holding a `Pose` or
/// `None` per hand, which is how poses go out; or stops, a sequence of `Stop`s per hand.
impl Field for batchplan::Goal {
    crate::field::hints!(
        crate::field::union_hint!(
            crate::field::ARRAY_LIKE,
            Vec::<Option<batchplan::Pose>>::INPUT,
            Vec::<Vec<batchplan::Stop>>::INPUT
        ),
        crate::field::union_hint!(
            crate::field::FLOAT_ARRAY,
            Vec::<Option<batchplan::Pose>>::OUTPUT,
            Vec::<Vec<batchplan::Stop>>::OUTPUT
        )
    );

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            batchplan::Goal::Joints(q) => q.to_py(py),
            batchplan::Goal::Poses(targets) => targets.to_py(py),
            batchplan::Goal::Stops(routes) => routes.to_py(py),
        }
    }

    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        type Poses = Vec<Option<batchplan::Pose>>;
        if value.is_instance_of::<Pose>() {
            return Ok(batchplan::Goal::Poses(Poses::from_py(value)?));
        }
        // A scalar, a configuration of one joint, has no items.
        let Ok(items) = field::items(value) else {
            return Ok(batchplan::Goal::Joints(field::flat::<f32>(value)?));
        };
        let py = value.py();
        if items
            .iter()
            .any(|v| v.is_none() || v.is_instance_of::<Pose>())
        {
            return Ok(batchplan::Goal::Poses(Poses::from_py(
                PyList::new(py, items)?.as_any(),
            )?));
        }
        // A nested iterable can be either an array-like configuration or one route per hand.
        // Materialize each row once, since looking for a Stop consumes a generator.
        let mut items = items;
        if items.first().is_some_and(|v| {
            !v.is_instance_of::<PyString>()
                && !v.is_instance_of::<PyBytes>()
                && v.try_iter().is_ok()
        }) {
            let mut stops = false;
            for hand in &mut items {
                let row = field::items(hand)?;
                stops |= row.iter().any(|s| s.is_instance_of::<Stop>());
                *hand = PyList::new(py, row)?.into_any();
            }
            if stops {
                return Ok(batchplan::Goal::Stops(Field::from_py(
                    PyList::new(py, items)?.as_any(),
                )?));
            }
        }
        Ok(batchplan::Goal::Joints(field::flat::<f32>(
            PyList::new(py, items)?.as_any(),
        )?))
    }
}

mirror_enum! {
    /// Why a problem of a `PlanResult` has no valid path, the first thing that stopped it.
    #[pyclass(module = "batchplan", frozen)]
    pub(crate) enum PlanFailure {
        /// The start collides, with `contacts`, nearest first: plan from a free state. A link
        /// against what a hand holds (`RobotPart.Held`) may be of a hand that has let go of it and
        /// has still to back off, or of one that works on it: name that hand's links
        /// (`Robot.hand_links`) in the hold's `Held.touch_links`, and they may touch it.
        StartCollides { contacts: Out<Vec<batchplan::Contact>> },
        /// The goal collides, and so does every equivalent of it a whole turn away; for a pose
        /// goal, IK reaches the poses only in collision, at the solution with the most clearance.
        /// `contacts` says with what, nearest first.
        GoalCollides { contacts: Out<Vec<batchplan::Contact>> },
        /// No configuration IK finds reaches the goal's poses within its tolerances, keeping the
        /// problem's held joints and constraints: they lie beyond the arm's reach or its joint
        /// limits, or need more seeds or iterations than `IkOptions()` gives. `hands` gives each
        /// hand the goal's IK targets as `IkFailure.Unreachable` does, from the last round or its
        /// retry without the collision push. The hands not `converged` miss, the one with the
        /// largest error at the seed nearest all the poses and any other at every seed. Where every
        /// hand has converged, IK reached the poses, but none of its solutions keeps the problem's
        /// constraints.
        GoalUnreachable { hands: Tuple<HandResidual> },
        /// The search drew every sample it may (`PlanOptions.max_samples`) without joining the
        /// start to the goal: the way is blocked, or too narrow for the samples given.
        NoPath(),
        /// A path was found, but no spline along it (fitted, repaired, or with more control points)
        /// checked collision-free, or followed the start's motion.
        NoSpline(),
        /// The moving hand and time, with the penetrating contacts on the proposed trajectory.
        MotionConflict {
            hand: Out<batchplan::Hand>,
            time: Out<f32>,
            contacts: Out<Vec<batchplan::Contact>>,
        },
        /// The time budget ran out first.
        OutOfTime(),
    }
    mirrors batchplan::PlanFailure;
    from(py); to(py);
    /// The failure in words, as batchplan prints it.
    display(py); representation(py);
}

impl Field for batchplan::PlanFailure {
    crate::field::hints!(class PlanFailure);
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PlanFailure::new(py, self)?.into_pyobject(py)?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        value.cast::<PlanFailure>()?.get().native(value.py())
    }
}

/// Read problem `i`'s selected motion or failure with `result[i]`. Coordinated candidates are
/// ranked by duration, other paths by joint-space length. Inspect every seed with `seeds(i)`.
#[pyclass(module = "batchplan", frozen, sequence)]
pub(crate) struct PlanResult {
    pub(crate) result: batchplan::PlanResult,
    dof: usize,
}

impl PlanResult {
    fn path(&self, py: Python<'_>, points: &[f32]) -> PyResult<Py<numpy::PyArrayDyn<f32>>> {
        Ok(field::ndarray(py, points, &[points.len() / self.dof, self.dof])?.unbind())
    }

    /// Problem `problem`, counted from the end where negative, as a sequence counts.
    fn problem(&self, problem: isize) -> PyResult<usize> {
        field::index(problem, self.result.iter().len(), "problem")
    }
}

#[pymethods]
impl PlanResult {
    fn __len__(&self) -> usize {
        self.result.iter().len()
    }

    /// Problem `problem`'s selected motion or the reason it failed.
    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        problem: isize,
    ) -> PyResult<Either<Planned, PlanFailure>> {
        match self.result.at(self.problem(problem)?) {
            Ok(planned) => Ok(Either::Left(Planned {
                path: self.path(py, planned.path)?,
                trajectory: planned
                    .trajectory
                    .cloned()
                    .map(super::timing::Trajectory)
                    .map(|t| Py::new(py, t))
                    .transpose()?,
                valid: planned.valid,
                length: field::shortest(planned.length),
            })),
            Err(why) => Ok(Either::Right(PlanFailure::new(py, why)?)),
        }
    }

    /// Every seed of problem `problem`, in order (`PlanSeed`s): the searched path, then
    /// `PlanOptions.seeds` optimized ones.
    fn seeds<'py>(&self, py: Python<'py>, problem: isize) -> PyResult<Tuple<PlanSeed>> {
        let seeds = self.result.seeds(self.problem(problem)?);
        let seeds = seeds.map(|seed| {
            Ok(PlanSeed {
                path: (!seed.path.is_empty())
                    .then(|| self.path(py, seed.path))
                    .transpose()?,
                trajectory: seed
                    .trajectory
                    .cloned()
                    .map(super::timing::Trajectory)
                    .map(|t| Py::new(py, t))
                    .transpose()?,
                valid: seed.valid,
                length: field::shortest(seed.length),
            })
        });
        Tuple::new(py, seeds.collect::<PyResult<Vec<_>>>()?)
    }

    fn __repr__(&self) -> String {
        let solved = self.result.iter().filter(Result::is_ok).count();
        format!(
            "PlanResult({} problems, {solved} solved)",
            self.result.iter().len()
        )
    }
}

crate::field::data_class! {
    /// A selected path. Use `trajectory` when present, otherwise time the control points in `path`.
    #[pyclass(module = "batchplan", frozen, get_all)]
    pub(crate) struct Planned {
        path: Py<numpy::PyArrayDyn<f32>>,
        trajectory: Option<Py<super::timing::Trajectory>>,
        valid: bool,
        length: f64,
    }
    repr(valid, length);
}

crate::field::data_class! {
    /// A search or optimization seed. Its path contains control points where the seed found a
    /// path, including one that failed validation. Its length is in joint space.
    #[pyclass(module = "batchplan", frozen, get_all)]
    pub(crate) struct PlanSeed {
        path: Option<Py<numpy::PyArrayDyn<f32>>>,
        trajectory: Option<Py<super::timing::Trajectory>>,
        valid: bool,
        length: f64,
    }
    repr(valid, length);
}

/// Plans a collision-free path for each problem, all in one batch: a search, shortcuts and
/// smoothing, then a B-spline fitted along it and checked; with `PlanOptions.seeds`, trajectory
/// optimization too. `result[i]` gives the best valid `Planned` by duration for coordinated
/// motions or by path length otherwise, or the reason planning failed.
#[pyfunction]
#[pyo3(signature = (device, worlds, problems, options = None))]
pub(crate) fn plan(
    py: Python<'_>,
    device: &Device,
    worlds: &Worlds,
    problems: Deferred<'_, '_, In<Vec<batchplan::PlanProblem>>>,
    options: Option<&PlanOptions>,
) -> PyResult<PlanResult> {
    let problems = problems.read()?;
    let options = options.map(|o| o.0).unwrap_or_default();
    let result = py
        .detach(|| batchplan::plan(&device.device, &worlds.0, &problems.0, &options))
        .or_raise()?;
    Ok(PlanResult {
        result,
        dof: device.device.robot().dof(),
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PlanOptions>()?;
    m.add_class::<StartMotion>()?;
    m.add_class::<Stop>()?;
    m.add_class::<PlanProblem>()?;
    m.add_class::<PlanFailure>()?;
    m.add_class::<PlanResult>()?;
    m.add_class::<Planned>()?;
    m.add_class::<PlanSeed>()?;
    m.add_function(wrap_pyfunction!(plan, m)?)?;
    Ok(())
}
