//! Planning paths.

use std::time::Duration;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::device::{Device, Worlds};
use crate::error::OrRaise;
use crate::field::{self, Deferred, Either, Field, In, Out, Tuple, tuple_field, value_class};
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
        /// returned; validation still runs after it. Pose goals' first round of IK counts toward
        /// it and always runs; their later rounds do not start once it has passed. Results then
        /// depend on machine speed; without a budget they are the same on every run.
        time_budget: Option<Duration>,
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
    /// A path from a start to a goal, a configuration or a pose per hand, in one world.
    PlanProblem(batchplan::PlanProblem) {
        /// The world's index in the batch.
        world: batchplan::WorldId,
        /// Where the path starts.
        start: Vec<f32>,
        /// Where the path ends: a configuration, or a pose per hand.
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
        goal: batchplan::Goal,
        /// How the robot is already moving at `start`, to replan mid-motion; `None` starts at
        /// rest.
        start_motion: Option<batchplan::StartMotion>,
        /// Joints that stay where `start` has them, as an arm that waits while another moves;
        /// `goal` has the same values there.
        hold: Vec<usize>,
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
        /// From `start` at rest to `goal` (a configuration or poses) in world `world`, every joint
        /// free to move.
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
/// `None` per hand, which is how poses go out.
impl Field for batchplan::Goal {
    crate::field::hints!(
        crate::field::union_hint!(
            crate::field::ARRAY_LIKE,
            Vec::<Option<batchplan::Pose>>::INPUT
        ),
        crate::field::union_hint!(
            crate::field::FLOAT_ARRAY,
            Vec::<Option<batchplan::Pose>>::OUTPUT
        )
    );

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            batchplan::Goal::Joints(q) => q.to_py(py),
            batchplan::Goal::Poses(targets) => targets.to_py(py),
        }
    }

    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        type Poses = Vec<Option<batchplan::Pose>>;
        if value.is_instance_of::<Pose>() {
            return Ok(batchplan::Goal::Poses(Poses::from_py(value)?));
        }
        // A scalar, a configuration of one joint, has no items.
        let Ok(items) = field::items(value) else {
            return Ok(batchplan::Goal::Joints(field::floats(value)?));
        };
        // From the items, since an iterator has given them up.
        let items = PyList::new(value.py(), items)?;
        if items
            .iter()
            .any(|v| v.is_none() || v.is_instance_of::<Pose>())
        {
            return Ok(batchplan::Goal::Poses(Poses::from_py(items.as_any())?));
        }
        Ok(batchplan::Goal::Joints(field::floats(items.as_any())?))
    }
}

/// Why a problem of a `PlanResult` has no valid path, the first thing that stopped it.
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum PlanFailure {
    /// The start collides, with `contacts`, nearest first: plan from a free state. A link
    /// against what a hand holds (`RobotPart.Held`) may be of a hand that has let go of it and
    /// has still to back off, or of one that works on it: name that hand's links
    /// (`Robot.hand_links`) in the hold's `Held.touch_links`, and they may touch it.
    StartCollides {
        contacts: Out<Vec<batchplan::Contact>>,
    },
    /// The goal collides, and so does every equivalent of it a whole turn away; for a pose
    /// goal, IK reaches the poses only in collision, at the solution with the most clearance.
    /// `contacts` says with what, nearest first.
    GoalCollides {
        contacts: Out<Vec<batchplan::Contact>>,
    },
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
    /// The time budget ran out first.
    OutOfTime(),
}

impl PlanFailure {
    pub(crate) fn new(py: Python<'_>, value: &batchplan::PlanFailure) -> PyResult<Self> {
        use batchplan::PlanFailure as Native;
        Ok(match value {
            Native::StartCollides { contacts } => Self::StartCollides {
                contacts: <Out<Vec<batchplan::Contact>> as crate::field::Mirror>::from_native(
                    py, contacts,
                )?,
            },
            Native::GoalCollides { contacts } => Self::GoalCollides {
                contacts: <Out<Vec<batchplan::Contact>> as crate::field::Mirror>::from_native(
                    py, contacts,
                )?,
            },
            Native::GoalUnreachable { hands } => Self::GoalUnreachable {
                hands: <Tuple<HandResidual> as crate::field::Mirror>::from_native(py, hands)?,
            },
            Native::NoPath => Self::NoPath(),
            Native::NoSpline => Self::NoSpline(),
            Native::OutOfTime => Self::OutOfTime(),
        })
    }
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::PlanFailure> {
        use batchplan::PlanFailure as Native;
        Ok(match self {
            Self::StartCollides { contacts } => Native::StartCollides {
                contacts: crate::field::Mirror::native(contacts, py)?,
            },
            Self::GoalCollides { contacts } => Native::GoalCollides {
                contacts: crate::field::Mirror::native(contacts, py)?,
            },
            Self::GoalUnreachable { hands } => Native::GoalUnreachable {
                hands: crate::field::Mirror::native(hands, py)?,
            },
            Self::NoPath() => Native::NoPath,
            Self::NoSpline() => Native::NoSpline,
            Self::OutOfTime() => Native::OutOfTime,
        })
    }
}

#[pymethods]
impl PlanFailure {
    /// The failure in words, as batchplan prints it.
    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.native(py)?.to_string())
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(match self {
            Self::StartCollides { contacts } => format!(
                "PlanFailure.StartCollides(contacts={})",
                crate::field::Mirror::repr(contacts, py)?
            ),
            Self::GoalCollides { contacts } => format!(
                "PlanFailure.GoalCollides(contacts={})",
                crate::field::Mirror::repr(contacts, py)?
            ),
            Self::GoalUnreachable { hands } => format!(
                "PlanFailure.GoalUnreachable(hands={})",
                crate::field::Mirror::repr(hands, py)?
            ),
            Self::NoPath() => "PlanFailure.NoPath()".to_owned(),
            Self::NoSpline() => "PlanFailure.NoSpline()".to_owned(),
            Self::OutOfTime() => "PlanFailure.OutOfTime()".to_owned(),
        })
    }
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

/// What `plan` found: problem `i`'s answer, `result[i]`, its shortest valid path (a `Planned`:
/// `path`, `valid` and `length`), or a `PlanFailure` saying why it has none. `seeds(i)` gives each
/// seed's path: the searched one, then the optimized ones.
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

    /// Problem `problem`'s shortest valid path (a `Planned`), or why it has none.
    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        problem: isize,
    ) -> PyResult<Either<Planned, PlanFailure>> {
        match self.result.at(self.problem(problem)?) {
            Ok(planned) => Ok(Either::Left(Planned {
                path: self.path(py, planned.path)?,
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

/// A problem's shortest valid path as B-spline control points `(points, dof)`.
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct Planned {
    path: Py<numpy::PyArrayDyn<f32>>,
    valid: bool,
    length: f64,
}

#[pymethods]
impl Planned {
    fn __repr__(&self) -> String {
        format!("Planned(valid={}, length={})", self.valid, self.length)
    }
}

/// A search or optimization seed. Its path contains control points where the seed found a
/// path, including one that failed validation. Its length is in joint space.
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct PlanSeed {
    path: Option<Py<numpy::PyArrayDyn<f32>>>,
    valid: bool,
    length: f64,
}

#[pymethods]
impl PlanSeed {
    fn __repr__(&self) -> String {
        format!("PlanSeed(valid={}, length={})", self.valid, self.length)
    }
}

/// Plans a collision-free path for each problem, all in one batch: a search, shortcuts and
/// smoothing, then a B-spline fitted along it and checked; with `PlanOptions.seeds`, trajectory
/// optimization too. `result[i]` is problem `i`'s shortest path (a `Planned`), or why it has
/// none.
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
    m.add_class::<PlanProblem>()?;
    m.add_class::<PlanFailure>()?;
    m.add_class::<PlanResult>()?;
    m.add_class::<Planned>()?;
    m.add_class::<PlanSeed>()?;
    m.add_function(wrap_pyfunction!(plan, m)?)?;
    Ok(())
}
