//! Planner output as policy-training demonstrations: nominal motions plus recoveries from perturbed
//! states, timed within the robot's limits at randomized speeds. Bound as the submodule
//! `batchplan.datagen`, as Rust calls its functions through `datagen::`.

use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::device::{Device, Worlds};
use crate::error::{InputError, OrRaise};
use crate::field::{self, Field, tuple_field, value_class};
use crate::plan::PlanResult;
use crate::world::Pose;

value_class! {
    /// How `recovery_problems` and `reset_states` perturb planned paths.
    RecoveryOptions(batchplan_data::datagen::RecoveryOptions) in "batchplan.datagen" {
        /// Perturbed states drawn per solved path; those that collide are dropped: 2.
        per_trajectory: usize,
        /// Standard deviation of the joint-space perturbation (radians): 0.15.
        sigma: f32,
        /// Range of path fractions where perturbations happen: (0.2, 0.8).
        phase: (f32, f32),
        /// Seed of the perturbations.
        rng_seed: u64,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }
    }
}

/// A planning problem that starts from a perturbed state of a planned path.
#[pyclass(module = "batchplan.datagen", frozen)]
pub(crate) struct Recovery(batchplan_data::datagen::Recovery);

#[pymethods]
impl Recovery {
    /// The index in the batch of the problem whose best path was perturbed.
    #[getter]
    fn parent(&self) -> usize {
        self.0.parent
    }

    /// Fraction of the nominal path where the perturbation happened.
    #[getter]
    fn phase(&self) -> f64 {
        field::shortest(self.0.phase)
    }

    /// From the perturbed state to the parent's goal (`PlanProblem`).
    #[getter]
    fn problem<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.problem.to_py(py)
    }

    fn __repr__(&self) -> String {
        format!("Recovery(parent={}, phase={})", self.0.parent, self.0.phase)
    }
}

/// Where a demonstration starts.
#[pyclass(module = "batchplan.datagen", frozen)]
pub(crate) enum Origin {
    /// From a start state toward the goal.
    Nominal(),
    /// From a perturbed state of demonstration `parent`, `phase` of the way along it: a replanned
    /// recovery (`parent` an index into the same output), or that state alone (`reset_states`,
    /// `parent` an index into the demonstrations it perturbs).
    Recovery { parent: usize, phase: f64 },
    /// An origin these bindings don't know yet, as batchplan describes it.
    Other { description: String },
}

#[pymethods]
impl Origin {
    fn __repr__(&self) -> String {
        match self {
            Self::Nominal() => "Origin.Nominal()".to_owned(),
            Self::Recovery { parent, phase } => {
                format!("Origin.Recovery(parent={parent}, phase={phase})")
            }
            Self::Other { description } => format!("Origin.Other({description:?})"),
        }
    }
}

impl Field for batchplan_data::datagen::Origin {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match *self {
            batchplan_data::datagen::Origin::Nominal => Origin::Nominal(),
            batchplan_data::datagen::Origin::Recovery { parent, phase } => Origin::Recovery {
                parent,
                phase: field::shortest(phase),
            },
            other => Origin::Other {
                description: format!("{other:?}"),
            },
        }
        .into_bound_py_any(py)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        match value.cast::<Origin>()?.get() {
            Origin::Nominal() => Ok(Self::Nominal),
            #[expect(
                clippy::cast_possible_truncation,
                reason = "batchplan computes in f32; the nearest f32 is the value meant"
            )]
            Origin::Recovery { parent, phase } => Ok(Self::Recovery {
                parent: *parent,
                phase: *phase as f32,
            }),
            Origin::Other { description } => Err(PyTypeError::new_err(format!(
                "an origin these bindings don't know can't be passed back: {description}"
            ))),
        }
    }
}

value_class! {
    /// An obstacle that moves during an episode: its index among the world's obstacles and its
    /// pose (the obstacle's own frame) at each sample.
    Carried(batchplan_data::datagen::Carried) in "batchplan.datagen" {
        /// Its index among the world's obstacles.
        obstacle: batchplan::ObstacleId,
        /// Its pose at each sample of the trajectory.
        poses: Vec<batchplan::Pose>,
    }
    methods {
        #[new]
        fn new(obstacle: usize, poses: &Bound<'_, PyAny>) -> PyResult<Self> {
            Ok(Self(batchplan_data::datagen::Carried {
                obstacle: batchplan::ObstacleId(obstacle),
                poses: Vec::from_py(poses)?,
            }))
        }
    }
}

/// One time-parameterized episode in `worlds[world]`, as `demonstrations`, `pick_and_place` and
/// `handover` make them and `npy.export` and `lerobot.export` write them.
#[pyclass(module = "batchplan.datagen", frozen)]
#[derive(Clone)]
pub(crate) struct Demonstration(batchplan_data::datagen::Demonstration);

impl Demonstration {
    /// Names every field, so a new one fails to build until it is covered.
    #[expect(dead_code, reason = "only compiled, to check the fields are all named")]
    fn every_field(v: &batchplan_data::datagen::Demonstration) {
        let batchplan_data::datagen::Demonstration {
            origin: _,
            world: _,
            task: _,
            goal: _,
            trajectory: _,
            gripper: _,
            carried: _,
        } = v;
    }

    /// This demonstration with `changes` (field name to value) applied.
    fn changed(mut self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let d = &mut self.0;
        for (key, value) in changes.into_iter().flatten() {
            let key: String = key.extract()?;
            match key.as_str() {
                "origin" => d.origin = Field::from_py(&value)?,
                "world" => d.world = batchplan::WorldId(value.extract()?),
                "task" => d.task = value.extract()?,
                "goal" => d.goal = Field::from_py(&value)?,
                "trajectory" => d.trajectory = Field::from_py(&value)?,
                "gripper" => d.gripper = field::floats(&value)?,
                "carried" => d.carried = Field::from_py(&value)?,
                _ => {
                    return Err(PyTypeError::new_err(format!(
                        "Demonstration has no field '{key}'"
                    )));
                }
            }
        }
        // As many openings per sample as there are hands: at least one, the same at every one.
        let samples = d.trajectory.positions.len() / d.trajectory.dof.max(1);
        if samples == 0 || d.gripper.is_empty() || !d.gripper.len().is_multiple_of(samples) {
            return Err(InputError::new_err(format!(
                "a demonstration needs a gripper opening per hand at each of its {samples} \
                 samples, got {} values",
                d.gripper.len()
            )));
        }
        Ok(self)
    }
}

#[pymethods]
impl Demonstration {
    /// An episode `trajectory` (`JointTrajectory`) in world `world` toward `goal`, doing `task`,
    /// each hand's gripper opening per sample in `gripper` `(samples, hands)` (1 open, 0 closed),
    /// starting as `origin` says (`Origin.Nominal()`), moving nothing but for what `changes`
    /// names.
    #[new]
    #[pyo3(signature = (world, task, goal, trajectory, gripper, **changes))]
    fn new(
        world: usize,
        task: String,
        goal: &Pose,
        trajectory: &Bound<'_, PyAny>,
        gripper: &Bound<'_, PyAny>,
        changes: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let demonstration = batchplan_data::datagen::Demonstration {
            origin: batchplan_data::datagen::Origin::Nominal,
            world: batchplan::WorldId(world),
            task,
            goal: goal.0,
            trajectory: Field::from_py(trajectory)?,
            gripper: field::floats(gripper)?,
            carried: None,
        };
        Self(demonstration).changed(changes)
    }

    /// How the episode starts (`Origin`).
    #[getter]
    fn origin<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.origin.to_py(py)
    }

    /// The world the episode happens in.
    #[getter]
    fn world(&self) -> usize {
        self.0.world.0
    }

    /// What the episode does, in words; exporters index the distinct tasks.
    #[getter]
    fn task(&self) -> &str {
        &self.0.task
    }

    /// The pose the episode drives toward: the IK frame's for a reach, the object's for
    /// pick-and-place.
    #[getter]
    fn goal(&self) -> Pose {
        Pose(self.0.goal)
    }

    /// The robot's joints, sampled every `trajectory.dt` seconds (`JointTrajectory`).
    #[getter]
    fn trajectory<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.trajectory.to_py(py)
    }

    /// Each hand's gripper opening at each sample, `(samples, hands)`: 1 open, 0 closed.
    #[getter]
    fn gripper<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let samples = self.0.trajectory.len();
        let hands = self.0.gripper.len() / samples.max(1);
        field::array(py, &self.0.gripper, &[samples, hands])
    }

    /// An obstacle of the world that moves during the episode, such as a carried object
    /// (`Carried`), or `None`.
    #[getter]
    fn carried<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.carried.to_py(py)
    }

    /// A copy with the fields given changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        self.clone().changed(changes)
    }

    fn __repr__(&self) -> String {
        format!(
            "Demonstration({:?}, world={}, task={:?}, {} samples)",
            self.0.origin,
            self.0.world.0,
            self.0.task,
            self.0.trajectory.len()
        )
    }
}

impl Field for batchplan_data::datagen::Demonstration {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Bound::new(py, Demonstration(self.clone()))?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(value.cast::<Demonstration>()?.get().0.clone())
    }
}

tuple_field!(
    batchplan_data::datagen::Demonstration,
    batchplan_data::datagen::PickPlace,
    batchplan_data::datagen::Handover
);

value_class! {
    /// How `demonstrations` solves, plans, perturbs and times its episodes.
    DemoOptions(batchplan_data::datagen::DemoOptions) in "batchplan.datagen" {
        /// IK for the goals.
        ik: batchplan::IkOptions,
        /// Planning, nominal and recovery.
        plan: batchplan::PlanOptions,
        /// Perturbations for the recoveries.
        recovery: batchplan_data::datagen::RecoveryOptions,
        /// Standard deviation of the joint noise added to the default pose for start states
        /// (radians): 0.3. Starts that collide fall back to the default pose.
        start_noise: f32,
        /// Each demonstration's speed scale, a fraction of the fastest timing within the robot's
        /// limits, is drawn uniformly from this range: (0.6, 1.0).
        speed_scale: (f32, f32),
        /// Sample period of the trajectories (seconds): 0.05.
        dt: f32,
        /// Seed of the start noise and speed scales.
        rng_seed: u64,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }
    }
}

value_class! {
    /// One pick-and-place task: pick up the cuboid `object` of `worlds[world]` from above and set
    /// it down with its centre and rotation at `place`, or turned onto itself where it cannot be
    /// set down so. Both must be upright.
    PickPlace(batchplan_data::datagen::PickPlace) in "batchplan.datagen" {
        /// The world holding the object.
        world: batchplan::WorldId,
        /// The object's index among the world's obstacles: a cuboid.
        object: batchplan::ObstacleId,
        /// Where the object's centre and rotation end up, or turned onto itself about its z axis.
        place: batchplan::Pose,
        /// Obstacles the object rests on where it lies and where it is set down, by index: it may
        /// touch them as it is lifted off and as it is set down.
        support: Vec<batchplan::ObstacleId>,
    }
    methods {
        /// `object` of world `world` set down at `place`, resting on nothing, but for what
        /// `changes` names.
        #[new]
        #[pyo3(signature = (world, object, place, **changes))]
        fn new(
            world: usize,
            object: usize,
            place: &Pose,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let task = batchplan_data::datagen::PickPlace {
                world: batchplan::WorldId(world),
                object: batchplan::ObstacleId(object),
                place: place.0,
                support: vec![],
            };
            Ok(Self(Self::changed(task, changes)?))
        }
    }
}

value_class! {
    /// How `pick_and_place` and `handover` grasp, move and time their episodes.
    PickPlaceOptions(batchplan_data::datagen::PickPlaceOptions) in "batchplan.datagen" {
        /// Picking the object up and setting it down (`pick`, `place`): by default the hand is
        /// uncapped on the straight moves, and a move in or away may be shortened to 30% of its
        /// length where an obstacle blocks the rest.
        task: batchplan::TaskOptions,
        /// How far above the grasp and the place pose the gripper moves in from and backs off to
        /// (meters): 0.1.
        approach: f32,
        /// How far below the object's top the gripper holds it (meters): 0.02.
        grasp_depth: f32,
        /// The widest object the gripper closes on (meters): 0.08.
        max_width: f32,
        /// How long closing or opening the gripper takes (seconds): 0.5.
        gripper_time: f32,
        /// Each motion is slowed by a speed scale drawn uniformly from this range: (0.6, 1.0).
        speed_scale: (f32, f32),
        /// Sample period of the trajectories (seconds): 0.05.
        dt: f32,
        /// Seed of the speed scales.
        rng_seed: u64,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }
    }
}

value_class! {
    /// One handover: hand `from_` picks up the cuboid `object` of `worlds[world]` and brings it
    /// to `meet`, where hand `to` takes it; then hand `to` sets it down at `place`. The object,
    /// `meet` and `place` must be upright.
    Handover(batchplan_data::datagen::Handover) in "batchplan.datagen" {
        /// The world holding the object.
        world: batchplan::WorldId,
        /// The object's index among the world's obstacles: a cuboid.
        object: batchplan::ObstacleId,
        /// The hand that picks the object up. `from` in Rust.
        from as "from_": batchplan::Hand,
        /// The hand that takes it and sets it down.
        to: batchplan::Hand,
        /// Where the object is handed over (its centre and rotation), held by both hands.
        meet: batchplan::Pose,
        /// Where the taker sets it down, or turned onto itself about its z axis where it cannot
        /// set it down so.
        place: batchplan::Pose,
        /// Obstacles the object rests on where it lies and where it is set down, by index.
        support: Vec<batchplan::ObstacleId>,
    }
    methods {
        /// `object` of world `world` passed from hand `from_` to hand `to` at `meet` and set down
        /// at `place`, resting on nothing, but for what `changes` names.
        #[new]
        #[pyo3(signature = (world, object, from_, to, meet, place, **changes))]
        fn new(
            world: usize,
            object: usize,
            from_: usize,
            to: usize,
            meet: &Pose,
            place: &Pose,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let task = batchplan_data::datagen::Handover {
                world: batchplan::WorldId(world),
                object: batchplan::ObstacleId(object),
                from: batchplan::Hand(from_),
                to: batchplan::Hand(to),
                meet: meet.0,
                place: place.0,
                support: vec![],
            };
            Ok(Self(Self::changed(task, changes)?))
        }
    }
}

/// Reach-to-pose demonstrations for each goal (`IkProblem`s, each targeting the first hand),
/// followed by recoveries from perturbed states of those demonstrations: a tuple of
/// `Demonstration`. Goals without a collision-free IK solution or plan are skipped.
/// `DemoOptions()` if not given.
#[pyfunction]
#[pyo3(signature = (device, worlds, goals, options = None))]
fn demonstrations<'py>(
    py: Python<'py>,
    device: &Device,
    worlds: &Worlds,
    goals: &Bound<'_, PyAny>,
    options: Option<&DemoOptions>,
) -> PyResult<Bound<'py, PyAny>> {
    let goals = Vec::<batchplan::IkProblem>::from_py(goals)?;
    let options = options.map(|o| o.0).unwrap_or_default();
    let demos = py
        .detach(|| {
            batchplan_data::datagen::demonstrations(&device.device, &worlds.0, &goals, &options)
        })
        .or_raise()?;
    demos.to_py(py)
}

/// Simulates policy mistakes: perturbs states along the best path of each of `problems` that
/// `result` (a `PlanResult` of them) solved and keeps the collision-free ones as problems toward
/// the same goal, a tuple of `Recovery`. Planning them yields demonstrations of recovering from
/// off-nominal states. `RecoveryOptions()` if not given.
#[pyfunction]
#[pyo3(signature = (device, worlds, problems, result, options = None))]
fn recovery_problems<'py>(
    py: Python<'py>,
    device: &Device,
    worlds: &Worlds,
    problems: &Bound<'_, PyAny>,
    result: &PlanResult,
    options: Option<&RecoveryOptions>,
) -> PyResult<Bound<'py, PyAny>> {
    let problems = Vec::<batchplan::PlanProblem>::from_py(problems)?;
    let options = options.map(|o| o.0).unwrap_or_default();
    let recoveries = py
        .detach(|| {
            batchplan_data::datagen::recovery_problems(
                &device.device,
                &worlds.0,
                &problems,
                &result.result,
                &options,
            )
        })
        .or_raise()?;
    let recoveries = recoveries.into_iter().map(Recovery);
    Ok(pyo3::types::PyTuple::new(py, recoveries)?.into_any())
}

/// States to start episodes from, such as a reinforcement learner's reset bank: samples of `demos`
/// with the joint noise of `options`, at rest, kept where they are collision-free in `worlds` (the
/// `World`s the demonstrations name). Each is a one-sample `Demonstration` whose origin is
/// `Origin.Recovery` with `parent` an index into `demos`. `RecoveryOptions()` if not given.
#[pyfunction]
#[pyo3(signature = (device, worlds, demos, options = None))]
fn reset_states<'py>(
    py: Python<'py>,
    device: &Device,
    worlds: &Bound<'_, PyAny>,
    demos: &Bound<'_, PyAny>,
    options: Option<&RecoveryOptions>,
) -> PyResult<Bound<'py, PyAny>> {
    let worlds = Vec::<batchplan::World>::from_py(worlds)?;
    let demos = Vec::<batchplan_data::datagen::Demonstration>::from_py(demos)?;
    let options = options.map(|o| o.0).unwrap_or_default();
    let states = py
        .detach(|| batchplan_data::datagen::reset_states(&device.device, &worlds, &demos, &options))
        .or_raise()?;
    states.to_py(py)
}

/// Pick-and-place demonstrations, one per task (`PickPlace`) that every step succeeds for, in
/// `worlds` (`World`s, uploaded by the call): a pick by the first hand from the default
/// configuration, then a place, each motion slowed by its own speed scale. The robot's IK frame
/// is the grasp point, its z axis out of the gripper and its y axis along the closing direction.
/// `PickPlaceOptions()` if not given.
#[pyfunction]
#[pyo3(signature = (device, worlds, tasks, options = None))]
fn pick_and_place<'py>(
    py: Python<'py>,
    device: &Device,
    worlds: &Bound<'_, PyAny>,
    tasks: &Bound<'_, PyAny>,
    options: Option<&PickPlaceOptions>,
) -> PyResult<Bound<'py, PyAny>> {
    let worlds = Vec::<batchplan::World>::from_py(worlds)?;
    let tasks = Vec::<batchplan_data::datagen::PickPlace>::from_py(tasks)?;
    let options = options.map(|o| o.0.clone()).unwrap_or_default();
    let demos = py
        .detach(|| {
            batchplan_data::datagen::pick_and_place(&device.device, &worlds, &tasks, &options)
        })
        .or_raise()?;
    demos.to_py(py)
}

/// Handover demonstrations between two hands, one per task (`Handover`) that every step succeeds
/// for, in `worlds` (`World`s): the giver picks the object up, both arms bring it to `meet`, the
/// taker takes it and sets it down. `PickPlaceOptions()` if not given.
#[pyfunction]
#[pyo3(signature = (device, worlds, tasks, options = None))]
fn handover<'py>(
    py: Python<'py>,
    device: &Device,
    worlds: &Bound<'_, PyAny>,
    tasks: &Bound<'_, PyAny>,
    options: Option<&PickPlaceOptions>,
) -> PyResult<Bound<'py, PyAny>> {
    let worlds = Vec::<batchplan::World>::from_py(worlds)?;
    let tasks = Vec::<batchplan_data::datagen::Handover>::from_py(tasks)?;
    let options = options.map(|o| o.0.clone()).unwrap_or_default();
    let demos = py
        .detach(|| batchplan_data::datagen::handover(&device.device, &worlds, &tasks, &options))
        .or_raise()?;
    demos.to_py(py)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let datagen = PyModule::new(m.py(), "datagen")?;
    datagen.add_class::<RecoveryOptions>()?;
    datagen.add_class::<Recovery>()?;
    datagen.add_class::<Origin>()?;
    datagen.add_class::<Carried>()?;
    datagen.add_class::<Demonstration>()?;
    datagen.add_class::<DemoOptions>()?;
    datagen.add_class::<PickPlace>()?;
    datagen.add_class::<PickPlaceOptions>()?;
    datagen.add_class::<Handover>()?;
    datagen.add("REACH_TASK", batchplan_data::datagen::REACH_TASK)?;
    datagen.add_function(wrap_pyfunction!(demonstrations, &datagen)?)?;
    datagen.add_function(wrap_pyfunction!(recovery_problems, &datagen)?)?;
    datagen.add_function(wrap_pyfunction!(reset_states, &datagen)?)?;
    datagen.add_function(wrap_pyfunction!(pick_and_place, &datagen)?)?;
    datagen.add_function(wrap_pyfunction!(handover, &datagen)?)?;
    m.add_submodule(&datagen)?;
    Ok(())
}
