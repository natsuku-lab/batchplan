//! Inverse kinematics.

use numpy::PyArrayDyn;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::device::{CollisionWeights, Device, Worlds};
use crate::error::OrRaise;
use crate::field::{self, ArrayLike, Deferred, In, Out, Tuple, tuple_field, value_class};

value_class! {
    /// How `solve_ik` searches.
    IkOptions(batchplan::IkOptions) {
        /// Starting configurations per problem: the problem's seed or the robot's default
        /// configuration, then random ones within the joint limits.
        seeds: usize,
        /// Damped-least-squares steps per seed, at most: one that has come to rest takes no more.
        iterations: u32,
        /// Seeds per problem that go on past the first 8 steps, which every seed takes: those not
        /// yet at their targets, the nearest first, then seeds that have arrived; collision-free
        /// seeds before the others on a robot with collision spheres. The others are returned as
        /// those steps left them. `seeds` (or more) for every seed to take every step.
        kept: usize,
        /// Largest joint change per iteration (radians).
        max_step: f32,
        /// Largest position error of a successful seed (meters), at the hand's IK frame or,
        /// where `IkProblem.tool_offsets` gives one, at the tool frame. The steps drive the
        /// hand's IK frame either way, so where an arm cannot cancel a turn left at the tool (one
        /// of five joints, or with a joint at its limit), a tool pose it can reach may still be
        /// reported missed.
        position_tolerance: f32,
        /// Largest rotation error of a successful seed (radians).
        rotation_tolerance: f32,
        /// Seed of the random starting configurations. Each problem draws its own from it and its
        /// targets and seed, so a problem's starting configurations do not depend on the others in
        /// its batch.
        rng_seed: u64,
    }
    methods {
        /// World clearance below which IK pushes a seed away from an obstacle (meters).
        #[classattr]
        #[pyo3(name = "COLLISION_MARGIN")]
        fn collision_margin() -> f64 {
            crate::field::shortest(batchplan::IkOptions::COLLISION_MARGIN)
        }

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
    /// Target poses for a robot's hands, in one world.
    IkProblem(batchplan::IkProblem) {
        /// The world's index in the batch.
        world: batchplan::WorldId,
        /// Each hand's target pose (see `RobotOptions.ee_links`), or `None` to hold the joints
        /// only that hand moves where the seed has them, as an arm that waits: a `Pose` for a
        /// robot with one hand, or a `Pose` or `None` per hand, as a `PlanProblem`'s goal takes
        /// poses. They come back as that tuple.
        targets: Vec<Option<batchplan::Pose>>,
        /// Where seed 0 starts instead of the robot's default configuration: the current state,
        /// for a target close to it (see `IkResult.nearest`). Every seed starts held joints here.
        seed: Option<Vec<f32>>,
        /// Joints that stay where the seed has them, in every seed, even where a targeted hand
        /// moves on them: a mobile base placed beside a table while its arms reach.
        hold: Vec<usize>,
        /// Objects the hands hold (`Held`s), as a pick leaves them: each checked as part of the
        /// robot, as attaching it (`Held.attachment`) would check it, an object in each hand an
        /// entry each. Empty: nothing.
        holding: Vec<batchplan::Held>,
        /// Optional per-hand tool frame offset in each hand's IK frame (empty, a single `Pose`,
        /// or a `Pose` or `None` per hand): each targeted hand's pose targets that offset frame
        /// instead of the hand's IK frame, and the IK tolerances are met there. The steps drive
        /// the hand's IK frame toward the target moved back by the offset, so where an arm cannot
        /// cancel a turn left at the tool (one of five joints, or with a joint at its limit), a
        /// tool pose it can reach may still be reported missed.
        tool_offsets: Vec<Option<batchplan::Pose>>,
    }
    methods {
        /// The hands at `target` in world `world`: a `Pose` for a robot with one hand, or a
        /// `Pose` or `None` per hand, as `targets` takes them.
        #[new]
        #[pyo3(signature = (world, target = None, **changes))]
        fn new(
            world: usize,
            target: Option<Deferred<'_, '_, In<Vec<Option<batchplan::Pose>>>>>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let targets_too = changes.is_some_and(|c| c.contains("targets").unwrap_or(false));
            let both = target.is_some() && targets_too;
            if both {
                return Err(PyTypeError::new_err(
                    "give the targets as `target` or as `targets`, not both",
                ));
            }
            let mut problem = batchplan::IkProblem {
                world: batchplan::WorldId(world),
                ..batchplan::IkProblem::new(batchplan::Pose::IDENTITY)
            };
            problem.targets = match target {
                Some(t) => t.read()?.0,
                None => vec![],
            };
            Ok(Self(Self::changed(problem, changes)?))
        }
    }
}

tuple_field!(batchplan::IkProblem);

/// What `solve_ik` found: problem `i`'s solutions, `result[i]`, an `IkSolutions`, or `None` where
/// no seed reached the targets collision-free (why costs another solve: `ik_failures`).
/// `seeds(i)` says how each seed of problem `i` ended.
#[pyclass(module = "batchplan", frozen, sequence)]
pub(crate) struct IkResult {
    pub(crate) result: batchplan::IkResult,
}

impl IkResult {
    /// Problem `problem`, counted from the end where negative, as a sequence counts.
    fn problem(&self, problem: isize) -> PyResult<usize> {
        field::index(problem, self.result.iter().len(), "problem")
    }
}

#[pymethods]
impl IkResult {
    fn __len__(&self) -> usize {
        self.result.iter().len()
    }

    /// Problem `problem`'s solutions, or `None` where no seed reached its targets.
    fn __getitem__(slf: &Bound<'_, Self>, problem: isize) -> PyResult<Option<IkSolutions>> {
        let problem = slf.get().problem(problem)?;
        let solved = slf.get().result.at(problem).is_some();
        Ok(solved.then(|| IkSolutions {
            result: slf.clone().unbind(),
            problem,
        }))
    }

    /// How each seed of problem `problem` ended, in order (`IkSeed`s): seed 0 from the
    /// problem's seed or the robot's default configuration.
    fn seeds<'py>(&self, py: Python<'py>, problem: isize) -> PyResult<Tuple<IkSeed>> {
        let seeds = self.result.seeds(self.problem(problem)?).map(|seed| {
            Ok(IkSeed {
                q: field::ndarray(py, seed.q, &[seed.q.len()])?.unbind(),
                position_error: field::shortest(seed.position_error),
                rotation_error: field::shortest(seed.rotation_error),
                world_clearance: field::shortest(seed.world_clearance),
                self_clearance: field::shortest(seed.self_clearance),
                success: seed.success,
            })
        });
        Tuple::new(py, seeds.collect::<PyResult<Vec<_>>>()?)
    }

    fn __repr__(&self) -> String {
        let solved = self.result.iter().flatten().count();
        format!(
            "IkResult({} problems, {solved} solved)",
            self.result.iter().len()
        )
    }
}

/// A problem's solutions (`IkResult[i]`): the configurations of its seeds that reached its
/// targets within the tolerances, collision-free; `IkResult.seeds(i)` gives each, its `success`
/// set.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct IkSolutions {
    result: Py<IkResult>,
    problem: usize,
}

impl IkSolutions {
    fn of(&self) -> batchplan::IkSolutions<'_> {
        self.result
            .get()
            .result
            .at(self.problem)
            .expect("an `IkSolutions` is made only for a problem that has some")
    }
}

#[pymethods]
impl IkSolutions {
    /// The solution with the most obstacle clearance.
    #[getter]
    fn best<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let q = self.of().best();
        field::ndarray(py, q, &[q.len()])
    }

    /// The solution nearest `q` (Euclidean in joint space), which keeps a small move on the same
    /// IK branch: from the robot's current state, the one to go to.
    fn nearest<'py>(
        &self,
        py: Python<'py>,
        q: ArrayLike<'_, '_>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let q = &q.0;
        let solutions = self.of();
        let q = field::floats_of(q, solutions.best().len(), "a configuration")?;
        let nearest = solutions.nearest(&q);
        field::ndarray(py, nearest, &[nearest.len()])
    }

    fn __repr__(&self) -> String {
        let seeds = self.result.get().result.seeds(self.problem);
        let solutions = seeds.filter(|seed| seed.success).count();
        format!(
            "IkSolutions(problem {}, {solutions} solutions)",
            self.problem
        )
    }
}

/// How one seed of a problem ended (`IkResult.seeds`): its configuration `q`, its errors from
/// the targets (meters and radians, the worst over the targeted hands), its clearances from the
/// world and between the robot's own links (meters), and whether it is a solution (`success`:
/// within both tolerances, collision-free).
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct IkSeed {
    q: Py<PyArrayDyn<f32>>,
    position_error: f64,
    rotation_error: f64,
    world_clearance: f64,
    self_clearance: f64,
    success: bool,
}

#[pymethods]
impl IkSeed {
    fn __repr__(&self) -> String {
        format!(
            "IkSeed(position_error={}, rotation_error={}, world_clearance={}, success={})",
            self.position_error, self.rotation_error, self.world_clearance, self.success
        )
    }
}

/// A targeted hand and its errors at the configuration that came nearest. For a tracked hand on
/// a tool path, this is the last iterate of its solve, together with the tracked hands it
/// shares joints with. A hand that holds the object with the path's hand stays where the step
/// began unless every tracked hand reached its pose. For IK, the nearest seeds are chosen as
/// `IkFailure.Unreachable` describes. For a hand under a tool path's `PoseTolerance`, both
/// errors count the slack of its bands and the whole of its free axes, so a hand within its
/// bands can read far from its target: `converged` is the test, each constrained axis within
/// its band to the IK's tolerances.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct HandResidual(batchplan::HandResidual);

#[pymethods]
impl HandResidual {
    /// Index in the robot's end effectors.
    #[getter]
    fn hand(&self) -> usize {
        self.0.hand.0
    }

    /// The target of the frame measured: the hand's IK frame, or its tool offset where one is
    /// given. On a tool path, interpolated between its waypoints.
    #[getter]
    fn target(&self) -> crate::world::Pose {
        crate::world::Pose(self.0.target)
    }

    /// Euclidean position error in meters over all axes.
    #[getter]
    fn position_error(&self) -> f32 {
        self.0.position_error
    }

    /// Angular distance in radians over all axes.
    #[getter]
    fn rotation_error(&self) -> f32 {
        self.0.rotation_error
    }

    /// Whether the constrained axes meet the IK's tolerances: on a tool path, for a tracked
    /// hand, whether it could have taken the step.
    #[getter]
    fn converged(&self) -> bool {
        self.0.converged
    }

    fn __repr__(&self) -> String {
        let h = &self.0;
        format!(
            "HandResidual(hand={}, position_error={}, rotation_error={}, converged={})",
            h.hand.0, h.position_error, h.rotation_error, h.converged
        )
    }
}

impl HandResidual {
    /// The hands of `tuple` as batchplan has them.
    pub(crate) fn native(tuple: &Bound<'_, PyTuple>) -> PyResult<Vec<batchplan::HandResidual>> {
        let hands = tuple.iter().map(|h| Ok(h.cast::<Self>()?.get().0.clone()));
        hands.collect()
    }
}

impl crate::field::Mirror for Tuple<HandResidual> {
    type Native = Vec<batchplan::HandResidual>;

    fn from_native(py: Python<'_>, value: &Self::Native) -> PyResult<Self> {
        Tuple::new(py, value.iter().cloned().map(HandResidual))
    }
    fn native(&self, py: Python<'_>) -> PyResult<Self::Native> {
        HandResidual::native(self.bind(py))
    }
    fn repr(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.bind(py).repr()?.to_string())
    }
}

/// Why a problem of an `IkResult` has no solution.
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum IkFailure {
    /// No seed reaches the targets within the tolerances, even without the push away from
    /// obstacles. A target may be beyond the arm's reach or a joint limit, or need more seeds
    /// or iterations. The seeds of diagnosis's solve without the push give the errors. `hands`
    /// gives each targeted hand, in hand order, at the seed nearest the targets (the least
    /// largest position error over the hands plus half a meter per radian of largest rotation
    /// error), but a hand not `converged` there, other than the one of those that misses most,
    /// at the seed nearest its own target of those where it is `converged`, where any is. So at
    /// least one hand is not `converged`, and those not `converged` miss, the one with the
    /// largest error of those that miss at the seed nearest all the targets and any other at
    /// every seed.
    Unreachable { hands: Tuple<HandResidual> },
    /// Seeds reach the targets, but only in collision: what the one with the most clearance
    /// collides with, nearest first. A link against what a hand holds (`RobotPart.Held`) may
    /// be of a hand that works on it: name that hand's links (`Robot.hand_links`) in the hold's
    /// `Held.touch_links`, and they may touch it.
    Collides {
        contacts: Out<Vec<batchplan::Contact>>,
    },
    /// No seed in the result reached the targets, but a seed reached them collision-free
    /// without the push away from obstacles. `hands` gives the original hand errors as for
    /// `Unreachable`. `configuration` gives the joint values in robot order of the reaching
    /// seed with the greatest minimum world and self clearance. Use it as a joint goal or IK
    /// seed.
    ReachedWithoutPush {
        hands: Tuple<HandResidual>,
        configuration: Out<Vec<f32>>,
    },
}

impl IkFailure {
    pub(crate) fn new(py: Python<'_>, value: &batchplan::IkFailure) -> PyResult<Self> {
        use batchplan::IkFailure as Native;
        Ok(match value {
            Native::Unreachable { hands } => Self::Unreachable {
                hands: <Tuple<HandResidual> as crate::field::Mirror>::from_native(py, hands)?,
            },
            Native::Collides { contacts } => Self::Collides {
                contacts: <Out<Vec<batchplan::Contact>> as crate::field::Mirror>::from_native(
                    py, contacts,
                )?,
            },
            Native::ReachedWithoutPush {
                hands,
                configuration,
            } => Self::ReachedWithoutPush {
                hands: <Tuple<HandResidual> as crate::field::Mirror>::from_native(py, hands)?,
                configuration: <Out<Vec<f32>> as crate::field::Mirror>::from_native(
                    py,
                    configuration,
                )?,
            },
        })
    }
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::IkFailure> {
        use batchplan::IkFailure as Native;
        Ok(match self {
            Self::Unreachable { hands } => Native::Unreachable {
                hands: crate::field::Mirror::native(hands, py)?,
            },
            Self::Collides { contacts } => Native::Collides {
                contacts: crate::field::Mirror::native(contacts, py)?,
            },
            Self::ReachedWithoutPush {
                hands,
                configuration,
            } => Native::ReachedWithoutPush {
                hands: crate::field::Mirror::native(hands, py)?,
                configuration: crate::field::Mirror::native(configuration, py)?,
            },
        })
    }
}

#[pymethods]
impl IkFailure {
    /// The failure in words, as batchplan prints it.
    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.native(py)?.to_string())
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(match self {
            Self::Unreachable { hands } => format!(
                "IkFailure.Unreachable(hands={})",
                crate::field::Mirror::repr(hands, py)?
            ),
            Self::Collides { contacts } => format!(
                "IkFailure.Collides(contacts={})",
                crate::field::Mirror::repr(contacts, py)?
            ),
            Self::ReachedWithoutPush {
                hands,
                configuration,
            } => format!(
                "IkFailure.ReachedWithoutPush(hands={}, configuration={})",
                crate::field::Mirror::repr(hands, py)?,
                crate::field::Mirror::repr(configuration, py)?
            ),
        })
    }
}

/// Collision-free IK from many seeds per problem, all in one batch. A problem with a target past
/// a hand's reach bound (an outer bound on the poses the hand can reach, allowing IK's
/// tolerances) takes no steps: its seeds come back where they start, as with `iterations=0`, their
/// errors and clearances measured there, and none succeeds; `ik_failures` solves it without the
/// bound to say how near each hand comes. The other problems solve as they would without it.
#[pyfunction]
#[pyo3(signature = (device, worlds, problems, options = None))]
pub(crate) fn solve_ik(
    py: Python<'_>,
    device: &Device,
    worlds: &Worlds,
    problems: Deferred<'_, '_, In<Vec<batchplan::IkProblem>>>,
    options: Option<&IkOptions>,
) -> PyResult<IkResult> {
    let problems = problems.read()?;
    let options = options.map(|o| o.0).unwrap_or_default();
    let result = py
        .detach(|| batchplan::solve_ik(&device.device, &worlds.0, &problems.0, &options))
        .or_raise()?;
    Ok(IkResult { result })
}

/// Why each of `problems`, solved with `options` into `result`, has no solution: `None` where it
/// has one. Problems no seed reached are solved once more without the push away from obstacles.
/// A retry that reaches only in collision supplies the contacts. If it finds a free solution,
/// `ReachedWithoutPush` gives its configuration and the original hand errors. That solve costs
/// what theirs did, so it runs only when asked for, here. A problem past a hand's reach bound
/// takes no steps in `solve_ik` and is solved here without the bound or the push, to measure how
/// near each hand comes.
#[pyfunction]
#[pyo3(name = "ik_failures", signature = (device, worlds, problems, result, options = None))]
pub(crate) fn failures<'py>(
    py: Python<'py>,
    device: &Device,
    worlds: &Worlds,
    problems: Deferred<'_, 'py, In<Vec<batchplan::IkProblem>>>,
    result: &IkResult,
    options: Option<&IkOptions>,
) -> PyResult<Tuple<Option<IkFailure>>> {
    let problems = problems.read()?;
    let options = options.map(|o| o.0).unwrap_or_default();
    let (device, worlds, result) = (&device.device, &worlds.0, &result.result);
    let failures = py
        .detach(|| batchplan::ik::failures(device, worlds, &problems.0, result, &options))
        .or_raise()?;
    let mirrored = failures
        .iter()
        .map(|f| f.as_ref().map(|f| IkFailure::new(py, f)).transpose());
    Tuple::new(py, mirrored.collect::<PyResult<Vec<_>>>()?)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<IkOptions>()?;
    m.add_class::<IkProblem>()?;
    m.add_class::<IkResult>()?;
    m.add_class::<IkSolutions>()?;
    m.add_class::<IkSeed>()?;
    m.add_class::<HandResidual>()?;
    m.add_class::<IkFailure>()?;
    m.add_class::<CollisionWeights>()?;
    m.add_function(wrap_pyfunction!(solve_ik, m)?)?;
    m.add_function(wrap_pyfunction!(failures, m)?)?;
    Ok(())
}
