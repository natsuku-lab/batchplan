//! Inverse kinematics.

use pyo3::exceptions::{PyIndexError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::device::{CollisionWeights, Device, Worlds};
use crate::error::OrRaise;
use crate::field::{self, Field, tuple_field, value_class};

value_class! {
    /// How `solve_ik` searches.
    IkOptions(batchplan::IkOptions) {
        /// Starting configurations per problem: the problem's seed or the robot's default
        /// configuration, then random ones within the joint limits.
        seeds: usize,
        /// Damped-least-squares steps per seed, at most: one that has come to rest takes no more.
        iterations: u32,
        /// Of `iterations`, the steps every seed takes before only `kept` of each problem's go
        /// on; 0 (or `iterations` and more) for every seed to take them all, as they do with
        /// more than 32,768 seeds per problem.
        screening: u32,
        /// Seeds per problem that go on past `screening`: those not yet at their targets, the
        /// nearest first, then seeds that have arrived; collision-free seeds before the others
        /// where the steps push away from collisions. The others are returned as the screening
        /// left them.
        kept: usize,
        /// Damped-least-squares damping (lambda).
        damping: f32,
        /// Meters of position error equivalent to one radian of rotation error.
        rotation_weight: f32,
        /// Largest joint change per iteration (radians).
        max_step: f32,
        /// Step along the null-space-projected collision gradient.
        collision_step: f32,
        /// The collision cost that gradient comes from.
        collision: batchplan::CollisionWeights,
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
        /// An object a hand holds, as a pick leaves it: checked as part of the robot, as
        /// attaching it (`Held.attachment`) would check it. `None` holds nothing.
        holding: Option<batchplan::Held>,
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
            target: Option<&Bound<'_, PyAny>>,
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
                Some(t) => Vec::from_py(t)?,
                None => vec![],
            };
            Ok(Self(Self::changed(problem, changes)?))
        }

        /// Targets `held`'s object frame (or a feature at `offset` in the object's frame) at
        /// `target` in world `world`, holding `held`.
        #[staticmethod]
        #[pyo3(signature = (robot, world, held, target, offset = None, **changes))]
        fn for_held(
            robot: &crate::robot::Robot,
            world: usize,
            held: &crate::held::Held,
            target: &crate::world::Pose,
            offset: Option<&crate::world::Pose>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let in_object = offset.map(|p| p.0).unwrap_or(batchplan::Pose::IDENTITY);
            let problem = batchplan::IkProblem {
                world: batchplan::WorldId(world),
                ..batchplan::IkProblem::for_held_offset(
                    &robot.0,
                    held.0.clone(),
                    in_object,
                    target.0,
                )
            };
            Ok(Self(Self::changed(problem, changes)?))
        }
    }
}

tuple_field!(batchplan::IkProblem);

/// What `solve_ik` found: one answer per problem, `result[i]`, in the order given: an
/// `IkSolutions`, or `None` where no seed reached the targets collision-free (`ik_failures` says
/// why). `seeds(i)` says how each seed of problem `i` ended.
#[pyclass(module = "batchplan", frozen, sequence)]
pub(crate) struct IkResult {
    pub(crate) result: batchplan::IkResult,
}

impl IkResult {
    /// Problem `problem`, counted from the end where negative, as a sequence counts.
    fn problem(&self, problem: isize) -> PyResult<usize> {
        let n = self.result.len();
        let from_end = problem.checked_add_unsigned(n).filter(|_| problem < 0);
        usize::try_from(from_end.unwrap_or(problem))
            .ok()
            .filter(|&p| p < n)
            .ok_or_else(|| PyIndexError::new_err(format!("problem {problem} of {n}")))
    }
}

#[pymethods]
impl IkResult {
    fn __len__(&self) -> usize {
        self.result.len()
    }

    /// Problem `problem`'s solutions, or `None` where no seed reached its targets.
    fn __getitem__(slf: &Bound<'_, Self>, problem: isize) -> PyResult<Option<IkSolutions>> {
        let problem = slf.get().problem(problem)?;
        let solved = slf.get().result.get(problem).is_some();
        Ok(solved.then(|| IkSolutions {
            result: slf.clone().unbind(),
            problem,
        }))
    }

    /// How each seed of problem `problem` ended, in order (`IkSeed`s): seed 0 from the
    /// problem's seed or the robot's default configuration.
    fn seeds<'py>(&self, py: Python<'py>, problem: isize) -> PyResult<Bound<'py, PyTuple>> {
        let seeds = self.result.seeds(self.problem(problem)?).map(|seed| {
            Ok(IkSeed {
                q: field::array(py, seed.q, &[seed.q.len()])?.unbind(),
                position_error: field::shortest(seed.position_error),
                rotation_error: field::shortest(seed.rotation_error),
                world_clearance: field::shortest(seed.world_clearance),
                self_clearance: field::shortest(seed.self_clearance),
                success: seed.success,
            })
        });
        PyTuple::new(py, seeds.collect::<PyResult<Vec<_>>>()?)
    }

    fn __repr__(&self) -> String {
        let solved = self.result.iter().flatten().count();
        format!("IkResult({} problems, {solved} solved)", self.result.len())
    }
}

/// A problem's solutions (`IkResult[i]`): the configurations of its seeds that reached its
/// targets within the tolerances, collision-free, in seed order as it iterates.
#[pyclass(module = "batchplan", frozen, sequence)]
pub(crate) struct IkSolutions {
    result: Py<IkResult>,
    problem: usize,
}

impl IkSolutions {
    fn of(&self) -> batchplan::IkSolutions<'_> {
        self.result
            .get()
            .result
            .get(self.problem)
            .expect("an `IkSolutions` is made only for a problem that has some")
    }
}

#[pymethods]
impl IkSolutions {
    /// The solution with the most obstacle clearance.
    #[getter]
    fn best<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let q = self.of().best();
        field::array(py, q, &[q.len()])
    }

    /// The solution nearest `q` (Euclidean in joint space), which keeps a small move on the same
    /// IK branch: from the robot's current state, the one to go to.
    fn nearest<'py>(&self, py: Python<'py>, q: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let solutions = self.of();
        let q = field::floats_of(q, solutions.best().len(), "a configuration")?;
        let nearest = solutions.nearest(&q);
        field::array(py, nearest, &[nearest.len()])
    }

    fn __len__(&self) -> usize {
        self.of().iter().count()
    }

    /// Solution `k`, in seed order.
    fn __getitem__<'py>(&self, py: Python<'py>, k: isize) -> PyResult<Bound<'py, PyAny>> {
        let solutions = self.of();
        let n = solutions.iter().count();
        let from_end = k.checked_add_unsigned(n).filter(|_| k < 0);
        let index = usize::try_from(from_end.unwrap_or(k))
            .ok()
            .filter(|&i| i < n);
        let q = index
            .and_then(|i| solutions.iter().nth(i))
            .ok_or_else(|| PyIndexError::new_err(format!("solution {k} of {n}")))?;
        field::array(py, q, &[q.len()])
    }

    fn __repr__(&self) -> String {
        format!(
            "IkSolutions(problem {}, {} solutions)",
            self.problem,
            self.__len__()
        )
    }
}

/// How one seed of a problem ended (`IkResult.seeds`): its configuration `q`, its errors from
/// the targets (meters and radians, the worst over the targeted hands), its clearances from the
/// world and between the robot's own links (meters), and whether it is a solution (`success`:
/// within both tolerances, collision-free).
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct IkSeed {
    q: Py<PyAny>,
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

/// A targeted hand and its errors at the configuration that came nearest. For a tracked hand
/// on a tool path, this is the last iterate of its solve, together with the tracked hands it
/// shares joints with. A hand that holds the object with the path's hand stays where the step
/// began unless every tracked hand reached its pose. For IK, the nearest seeds are chosen as
/// `IkFailure.Unreachable` describes. For a hand under a tool path's
/// `PoseTolerance`, both errors count the slack of its bands and the whole of its free axes, so a
/// hand within its bands can read far from its target: `converged` is the test, each constrained
/// axis within its band to the IK's tolerances.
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

    /// Whether the constrained axes meet the IK's tolerances: on a tool path, for a tracked hand,
    /// whether it could have taken the step.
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
    /// `hands` as a tuple.
    pub(crate) fn tuple(
        py: Python<'_>,
        hands: &[batchplan::HandResidual],
    ) -> PyResult<Py<PyTuple>> {
        Ok(PyTuple::new(py, hands.iter().cloned().map(Self))?.unbind())
    }

    /// The hands of `tuple` as batchplan has them.
    pub(crate) fn native(tuple: &Bound<'_, PyTuple>) -> PyResult<Vec<batchplan::HandResidual>> {
        let hands = tuple.iter().map(|h| Ok(h.cast::<Self>()?.get().0.clone()));
        hands.collect()
    }
}

/// Why a problem of an `IkResult` has no solution.
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum IkFailure {
    /// No seed reaches the targets within the tolerances, even without the push away from
    /// obstacles. A target may be beyond the arm's reach or a joint limit, or need more seeds
    /// or iterations. When diagnosis solves without the push, its seeds give the errors.
    /// Otherwise the original seeds give them. `hands` gives each targeted hand,
    /// in hand order, at the seed nearest the targets (the least largest position error over the
    /// hands plus `rotation_weight` times largest rotation error), but a hand not `converged`
    /// there, other than the one of those that misses most, at the seed nearest its own target of
    /// those where it is `converged`, where any is. So at least one hand is not `converged`, and
    /// those not `converged` miss, the one with the largest error of those that miss at the seed
    /// nearest all the targets and any other at every seed.
    Unreachable { hands: Py<PyTuple> },
    /// Seeds reach the targets, but only in collision: what the one with the most clearance
    /// collides with, nearest first. A link against what a hand holds (`RobotPart.Held`) may
    /// be of a hand that works on it: name that hand's links (`Robot.hand_links`) in the hold's
    /// `Held.touch_links`, and they may touch it.
    Collides { contacts: Py<PyAny> },
    /// No seed in the result reached the targets, but a seed reached them collision-free without
    /// the push away from obstacles. `hands` gives the original hand errors as for `Unreachable`.
    /// `configuration` gives the joint values in robot order of the reaching seed with the greatest
    /// minimum world and self clearance. Use it as a joint goal or IK seed, or lower
    /// `collision_step` or the collision margin to help `solve_ik` reach such poses itself.
    ReachedWithoutPush {
        hands: Py<PyTuple>,
        configuration: Py<PyAny>,
    },
}

impl IkFailure {
    /// The failure as batchplan has it.
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::IkFailure> {
        Ok(match self {
            Self::Unreachable { hands } => batchplan::IkFailure::Unreachable {
                hands: HandResidual::native(hands.bind(py))?,
            },
            Self::Collides { contacts } => batchplan::IkFailure::Collides {
                contacts: Field::from_py(contacts.bind(py))?,
            },
            Self::ReachedWithoutPush {
                hands,
                configuration,
            } => batchplan::IkFailure::ReachedWithoutPush {
                hands: HandResidual::native(hands.bind(py))?,
                configuration: field::floats(configuration.bind(py))?,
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
            Self::Unreachable { hands } => {
                format!("IkFailure.Unreachable(hands={})", hands.bind(py).repr()?)
            }
            Self::Collides { contacts } => {
                format!("IkFailure.Collides(contacts={})", contacts.bind(py).repr()?)
            }
            Self::ReachedWithoutPush {
                hands,
                configuration,
            } => format!(
                "IkFailure.ReachedWithoutPush(hands={}, configuration={})",
                hands.bind(py).repr()?,
                configuration.bind(py).repr()?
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
    problems: &Bound<'_, PyAny>,
    options: Option<&IkOptions>,
) -> PyResult<IkResult> {
    let problems = Vec::<batchplan::IkProblem>::from_py(problems)?;
    let options = options.map(|o| o.0).unwrap_or_default();
    let result = py
        .detach(|| batchplan::solve_ik(&device.device, &worlds.0, &problems, &options))
        .or_raise()?;
    Ok(IkResult { result })
}

/// Why each of `problems`, solved with `options` into `result`, has no solution: `None` where it
/// has one. Problems no seed reached are solved once more without the push away from obstacles.
/// A retry that reaches only in collision supplies the contacts. If it finds a free solution,
/// `ReachedWithoutPush` gives its configuration and the original hand errors. That solve costs
/// what theirs did, so it runs only when asked for, here. A problem past a hand's reach bound
/// takes no steps in `solve_ik` and is solved here without the bound or the push, whatever
/// `collision_step`, to measure how near each hand comes.
#[pyfunction]
#[pyo3(name = "ik_failures", signature = (device, worlds, problems, result, options = None))]
pub(crate) fn failures<'py>(
    py: Python<'py>,
    device: &Device,
    worlds: &Worlds,
    problems: &Bound<'_, PyAny>,
    result: &IkResult,
    options: Option<&IkOptions>,
) -> PyResult<Bound<'py, PyTuple>> {
    let problems = Vec::<batchplan::IkProblem>::from_py(problems)?;
    let options = options.map(|o| o.0).unwrap_or_default();
    let (device, worlds, result) = (&device.device, &worlds.0, &result.result);
    let failures = py
        .detach(|| batchplan::ik::failures(device, worlds, &problems, result, &options))
        .or_raise()?;
    let mirrored = failures.into_iter().map(|f| {
        f.map(|f| {
            Ok(match f {
                batchplan::IkFailure::Unreachable { hands } => IkFailure::Unreachable {
                    hands: HandResidual::tuple(py, &hands)?,
                },
                batchplan::IkFailure::Collides { contacts } => IkFailure::Collides {
                    contacts: contacts.to_py(py)?.unbind(),
                },
                batchplan::IkFailure::ReachedWithoutPush {
                    hands,
                    configuration,
                } => IkFailure::ReachedWithoutPush {
                    hands: HandResidual::tuple(py, &hands)?,
                    configuration: field::array(py, &configuration, &[configuration.len()])?
                        .unbind(),
                },
            })
        })
        .transpose()
    });
    PyTuple::new(py, mirrored.collect::<PyResult<Vec<_>>>()?)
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
