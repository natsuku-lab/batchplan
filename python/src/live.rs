//! Live motion: following a trajectory while the world changes, and servoing a hand toward a
//! target that moves.

use std::sync::{Mutex, MutexGuard};

use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::device::{Device, Worlds};
use crate::error::OrRaise;
use crate::field::{self, Field, value_class};
use crate::robot::Robot;
use crate::timing::{JointState, Trajectory};
use crate::world::Pose;

value_class! {
    /// A detour a `Follower` may take from a trajectory that joins a motion whose path may change
    /// with one whose path must not: a way joined into the straight move to a grasp, or a move
    /// away joined into the next way.
    Detour(batchplan::Detour) {
        /// When the window opens, on the trajectory's own clock (seconds): before it the path is
        /// kept, as along a move away joined into what follows. `from` in Rust.
        from as "from_": f32,
        /// When it closes (seconds): from then on the path is kept, as along the move in a way is
        /// joined into.
        until: f32,
        /// What follows a detour, from rest at its first state, its path kept: the motion whose
        /// path must not change, as planned apart (a task's move in, without its transit). It
        /// must pass `Trajectory.check`, so it starts at rest.
        then: batchplan::Trajectory,
    }
    methods {
        #[new]
        fn new(from_: f32, until: f32, then: &Trajectory) -> Self {
            Self(batchplan::Detour {
                from: from_,
                until,
                then: then.0.clone(),
            })
        }
    }
}

value_class! {
    /// How a `Follower` checks and replans.
    FollowerOptions(batchplan::FollowerOptions) {
        /// The time a replan may take (seconds): 50 ms. It starts from where the robot will be
        /// once this and `lead` have passed, or with a `Detour`, no sooner than its window opens.
        budget: f32,
        /// The time a replan has after its budget to reach the robot before it takes over
        /// (seconds): 0, for a controller in the same process. A controller elsewhere, sent each
        /// replan as `FollowStatus.Replanned` hands it over, needs about as long as sending takes.
        /// Only replans and the start of a detour's `then` (`FollowStatus.Resumed`) wait for it: a
        /// stop, a re-anchor and a collision take effect at the tick that reports them, and each
        /// drops a replan sent before. On `Stopping`, `Collides` or `Blocked` such a controller
        /// stops the robot itself; on `Reanchored` it takes up `Follower.trajectory` from
        /// `Follower.began` as soon as it can.
        lead: f32,
        /// Spacing in time of the checks along the rest of the motion (seconds), at least 1 ms:
        /// 20 ms.
        check_every: f32,
        /// How replans are planned; their time budget is `budget`.
        plan: batchplan::PlanOptions,
        /// Where the hands must stay along replans (`HandConstraint`), as the trajectory was
        /// planned to keep them. A replan that would start where they break stops instead.
        constraints: Vec<batchplan::HandConstraint>,
        /// An object a hand holds along the motion (`Held`), as the trajectory was planned holding
        /// it: `None`, nothing. The rest of the motion is checked with the object in the hand, and
        /// replans carry it. As for a problem's `holding`, the robot and the devices its ticks are
        /// given are those that do not hold it, and what it may touch is named with `Touch.held`.
        /// The first tick on a device builds the device that holds it, which later ticks on that
        /// device reuse; a tick on another device builds one for it. On a GPU that builds kernels
        /// too where no call there has held an object in that hand yet, as the plan the
        /// trajectory came from has. Where more hands than one hold it (`Held.also`), replans keep
        /// each at its grasp, as under `constraints` that pin them.
        holding: Option<batchplan::Held>,
        /// How far a joint of the measured state a tick is given may be from where the trajectory
        /// has it at that tick (radians, or meters for a prismatic joint) before the follower
        /// plans again from the measured state, or holds the robot there without `replan`: 0.2.
        /// Set it above how far the robot lags its commands at speed. Within it, as a servo
        /// settles short under load, plans continue from the trajectory's own states, so commands
        /// do not step.
        tolerance: f32,
        /// Whether it plans a new motion to the goal where the rest of its motion collides or the
        /// robot is measured past `tolerance`: on. Off, it keeps the trajectory's path, as a
        /// motion along a tool path (`follow`) must, which a replan would leave: where the rest
        /// collides, it stops on the path (`FollowStatus.Stopping`), and past `tolerance` it holds
        /// the robot where it is measured (`FollowStatus.Blocked`). `budget`, `lead`, `plan` and
        /// `constraints` shape replans only.
        replan: bool,
        /// Where the path may change, for a trajectory that joins a motion whose path may change
        /// to one whose path must not: `None`, all of it, as `replan` says. With a `Detour`, the
        /// follower replans only where the rest of its motion collides within the detour's window,
        /// or anywhere along a detour, takes the replan over no sooner than the window opens,
        /// plans it to the first state of the detour's `then`, and takes up `then` from rest there
        /// (`FollowStatus.Resumed`). Elsewhere, and along `then`, it keeps the path, as without
        /// `replan`; a robot measured past `tolerance` is planned from likewise. It needs `replan`
        /// on.
        detour: Option<batchplan::Detour>,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }
    }
}

/// What a `Follower` did at a tick.
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum FollowStatus {
    /// On its trajectory, the rest of it clear.
    Following(),
    /// The rest of the motion collided; `trajectory` takes over at `at` (seconds, on the caller's
    /// clock), from the state the old one reaches then. Until then the follower keeps commanding
    /// the old one, and `Follower.trajectory` is still it. A replan that collides before it takes
    /// over is dropped: a later `Replanned` replaces it, and a `Following` before `at` keeps the
    /// old trajectory, which is then clear.
    Replanned { at: f64, trajectory: Py<PyAny> },
    /// No way around in time, or none sought without `FollowerOptions.replan`: stopping on its
    /// path, the stop clear. `contacts` is what the rest of the motion collided with where it was
    /// first found to, as `Device.contacts` lists it: nearest first, its obstacles numbered as in
    /// the worlds given to the tick the stop began at. The same at every tick of the stop while
    /// the stop is clear. Where a GPU device's check finds a graze its CPU threads put a hair
    /// outside, the nearest contact, less than 0.1 mm away.
    Stopping { contacts: Py<PyAny> },
    /// The motion it is on collides at `at` (seconds, on the caller's clock) and no stop within
    /// the limits ends short of it: stop the robot some other way. `contacts` is what it collides
    /// with then, its obstacles numbered as in the worlds given to this tick; at a graze, as for
    /// `Stopping`.
    Collides { at: f64, contacts: Py<PyAny> },
    /// At rest at the end of a detour (`FollowerOptions.detour`): `trajectory`, the detour's
    /// `then`, takes over at `at` (seconds, on the caller's clock), from rest, its path kept.
    /// From then `Follower.trajectory` is it.
    Resumed { at: f64, trajectory: Py<PyAny> },
    /// At the goal, at rest.
    Arrived(),
    /// At rest short of the goal after a stop: plan again from here, or give up. A follower that
    /// cannot or does not plan from a measured state past its tolerance holds the robot there,
    /// blocked.
    Blocked(),
    /// The measured state was farther from the trajectory than `FollowerOptions.tolerance`, by
    /// `off` at its farthest joint (radians or meters), as an arm held back or pushed: a new
    /// trajectory from the measured state takes over now.
    Reanchored { off: f64 },
    /// A status these bindings don't know yet, as batchplan describes it.
    Other { description: String },
}

#[pymethods]
impl FollowStatus {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(match self {
            Self::Following() => "FollowStatus.Following()".to_owned(),
            Self::Replanned { at, trajectory } => format!(
                "FollowStatus.Replanned(at={at}, trajectory={})",
                trajectory.bind(py).repr()?
            ),
            Self::Stopping { contacts } => {
                format!(
                    "FollowStatus.Stopping(contacts={})",
                    contacts.bind(py).repr()?
                )
            }
            Self::Collides { at, contacts } => format!(
                "FollowStatus.Collides(at={at}, contacts={})",
                contacts.bind(py).repr()?
            ),
            Self::Resumed { at, trajectory } => format!(
                "FollowStatus.Resumed(at={at}, trajectory={})",
                trajectory.bind(py).repr()?
            ),
            Self::Arrived() => "FollowStatus.Arrived()".to_owned(),
            Self::Blocked() => "FollowStatus.Blocked()".to_owned(),
            Self::Reanchored { off } => format!("FollowStatus.Reanchored(off={off})"),
            Self::Other { description } => format!("FollowStatus.Other({description:?})"),
        })
    }
}

impl FollowStatus {
    fn new(py: Python<'_>, s: &batchplan::FollowStatus) -> PyResult<Self> {
        Ok(match s {
            batchplan::FollowStatus::Following => Self::Following(),
            batchplan::FollowStatus::Replanned { at, trajectory } => Self::Replanned {
                at: field::shortest(*at),
                trajectory: trajectory.to_py(py)?.unbind(),
            },
            batchplan::FollowStatus::Stopping { contacts } => Self::Stopping {
                contacts: contacts.to_py(py)?.unbind(),
            },
            batchplan::FollowStatus::Collides { at, contacts } => Self::Collides {
                at: field::shortest(*at),
                contacts: contacts.to_py(py)?.unbind(),
            },
            batchplan::FollowStatus::Resumed { at, trajectory } => Self::Resumed {
                at: field::shortest(*at),
                trajectory: trajectory.to_py(py)?.unbind(),
            },
            batchplan::FollowStatus::Arrived => Self::Arrived(),
            batchplan::FollowStatus::Blocked => Self::Blocked(),
            batchplan::FollowStatus::Reanchored { off } => Self::Reanchored {
                off: field::shortest(*off),
            },
            other => Self::Other {
                description: format!("{other:?}"),
            },
        })
    }
}

/// The state to command at a tick, and what the follower did.
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct Tick {
    /// Position, velocity and acceleration to command (`JointState`).
    state: Py<PyAny>,
    /// What happened at this tick (`FollowStatus`).
    status: Py<PyAny>,
}

#[pymethods]
impl Tick {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Tick(state={}, status={})",
            self.state.bind(py).repr()?,
            self.status.bind(py).repr()?
        ))
    }
}

/// Follows a trajectory and replans it as the world changes: each `tick` gives the state to
/// command and checks the rest of the motion against the worlds it is given, which are uploaded
/// again as the scene changes. Ticks from several threads take turns.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Follower(Mutex<batchplan::Follower>);

impl Follower {
    /// The follower, once no other thread's tick holds it. Call it with the interpreter let go,
    /// so a tick that replans keeps no other thread waiting for it.
    fn lock(&self) -> PyResult<MutexGuard<'_, batchplan::Follower>> {
        self.0.lock().map_err(|_| {
            PyRuntimeError::new_err("a tick of this follower panicked, leaving it unusable")
        })
    }
}

#[pymethods]
impl Follower {
    /// Follows `trajectory` in world `world` of the worlds each tick is given, from time `now`,
    /// toward where it ends, or with a detour, toward the start of its `then` and along it. Plan
    /// options that `plan` refuses raise `InputError` here, before a replan would fail with the
    /// robot moving, and so, where it replans, do constraints the goal of its replans breaks.
    /// Times are seconds in single precision: count them from a recent origin, as
    /// `time.monotonic() - t0`, since they hold a millisecond only below about 16,000 s (4.5 h).
    #[new]
    #[pyo3(signature = (robot, world, trajectory, now, options = None))]
    fn new(
        py: Python<'_>,
        robot: &Robot,
        world: u32,
        trajectory: &Trajectory,
        now: f32,
        options: Option<&FollowerOptions>,
    ) -> PyResult<Self> {
        let trajectory = trajectory.0.clone();
        let options = options.map(|o| o.0.clone()).unwrap_or_default();
        py.detach(|| batchplan::Follower::try_new(&robot.0, world, trajectory, now, options))
            .or_raise()
            .map(|follower| Self(Mutex::new(follower)))
    }

    /// The state to command at `now`, given the `JointState` the robot was `measured` in, if
    /// known. First, when the measured state is farther from the trajectory than the tolerance,
    /// a new trajectory from it (`FollowStatus.Reanchored`), or a hold there where it does not
    /// replan; then, when the rest of the motion collides in `worlds`, a replan from the state the
    /// robot will be in at `now + budget + lead` (with a `Detour`, no sooner than its window
    /// opens), or a controlled stop when none is found in time, the collision comes sooner or it
    /// does not replan. A tick that replans takes as long as the plan does, up to `budget`.
    /// `device` is one for the robot the follower was made with, not holding what it holds.
    /// `now` is on the clock the follower was made with: seconds from a recent origin.
    #[pyo3(signature = (device, worlds, now, measured = None))]
    fn tick(
        &self,
        py: Python<'_>,
        device: &Device,
        worlds: &Worlds,
        now: f32,
        measured: Option<&JointState>,
    ) -> PyResult<Tick> {
        let measured = measured.map(|m| &m.0);
        let tick = py.detach(|| {
            let mut follower = self.lock()?;
            follower
                .tick(&device.device, &worlds.0, now, measured)
                .or_raise()
        })?;
        Ok(Tick {
            state: tick.state.to_py(py)?.unbind(),
            status: FollowStatus::new(py, &tick.status)?
                .into_bound_py_any(py)?
                .unbind(),
        })
    }

    /// The trajectory it follows now.
    #[getter]
    fn trajectory(&self, py: Python<'_>) -> PyResult<Trajectory> {
        py.detach(|| Ok(Trajectory(self.lock()?.trajectory().clone())))
    }

    /// When the trajectory it follows now began (seconds, on the caller's clock).
    #[getter]
    fn began(&self, py: Python<'_>) -> PyResult<f64> {
        py.detach(|| Ok(field::shortest(self.lock()?.began())))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let follower = self.lock()?;
            Ok(format!(
                "Follower(a trajectory of {} s, begun at {} s)",
                follower.trajectory().duration(),
                follower.began()
            ))
        })
    }
}

value_class! {
    /// How `servo` moves the hand.
    ServoOptions(batchplan::ServoOptions) {
        /// The hand that moves.
        hand: usize,
        /// The control period (seconds): 10 ms.
        dt: f32,
        /// Gain from the pose's error to the hand's velocity (1/s): 4.
        gain: f32,
        /// Cap on the hand's speed (m/s): 0.1.
        linear: f32,
        /// Cap on how fast it turns (rad/s): 0.5.
        angular: f32,
        /// Clearance where it would come to rest, braking from the state it commands, below which
        /// it slows (meters): 2 cm, as MoveIt Servo's scene threshold.
        slow_within: f32,
        /// Clearance where it would come to rest at which it brakes to rest instead (meters):
        /// 2 mm.
        halt_within: f32,
        /// The least damping of the least-squares solve: 0.05. Along a direction the arm moves the
        /// hand in weakly, with singular value `s`, the solve gives the hand
        /// `s² / (s² + damping²)` of the motion asked, so more damping reads steps near a singular
        /// pose as `ServoStatus.Stalled` sooner, with the hand still creeping on. The hand's
        /// weakest direction is damped by more where the joints could not follow what this much
        /// asks along it. With none at all the status changes back and forth at a singular pose.
        damping: f32,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }
    }
}

/// What a servo step did.
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum ServoStatus {
    /// Moving toward the target at the speed the gain and caps allow.
    Normal(),
    /// Slowed because braking would bring it near an obstacle: `clearance` where it would rest
    /// (meters).
    Slowing { clearance: f64 },
    /// Braking to rest short of an obstacle: `clearance`, the least along the way (meters). At
    /// zero or below, no stop within the limits ends short of contact.
    Halted { clearance: f64 },
    /// At the target (within a millimeter and a hundredth of a radian) and nearly at rest.
    Arrived(),
    /// Short of the target, with the joints free to move giving the hand less than a hundredth
    /// of the motion asked of it: a target out of reach, one a singularity keeps the hand from,
    /// or one only joints at the ends of their ranges could bring it to. It is about this step's
    /// command, not about being at rest: a robot still coasting down is stalled where it can no
    /// longer approach the target.
    Stalled(),
    /// A status these bindings don't know yet, as batchplan describes it.
    Other { description: String },
}

#[pymethods]
impl ServoStatus {
    fn __repr__(&self) -> String {
        match self {
            Self::Normal() => "ServoStatus.Normal()".to_owned(),
            Self::Slowing { clearance } => format!("ServoStatus.Slowing(clearance={clearance})"),
            Self::Halted { clearance } => format!("ServoStatus.Halted(clearance={clearance})"),
            Self::Arrived() => "ServoStatus.Arrived()".to_owned(),
            Self::Stalled() => "ServoStatus.Stalled()".to_owned(),
            Self::Other { description } => format!("ServoStatus.Other({description:?})"),
        }
    }
}

impl ServoStatus {
    fn new(s: &batchplan::ServoStatus) -> Self {
        match s {
            batchplan::ServoStatus::Normal => Self::Normal(),
            batchplan::ServoStatus::Slowing { clearance } => Self::Slowing {
                clearance: field::shortest(*clearance),
            },
            batchplan::ServoStatus::Halted { clearance } => Self::Halted {
                clearance: field::shortest(*clearance),
            },
            batchplan::ServoStatus::Arrived => Self::Arrived(),
            batchplan::ServoStatus::Stalled => Self::Stalled(),
            other => Self::Other {
                description: format!("{other:?}"),
            },
        }
    }
}

/// One servo step: the state to command next, what the step did, how far the hand is from the
/// target, and what it slows or halts for.
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct ServoStep {
    /// Position, velocity and acceleration to command for the next `dt` (`JointState`): the
    /// state the next step starts from.
    state: Py<PyAny>,
    /// What the step did (`ServoStatus`).
    status: Py<PyAny>,
    /// The hand's distance from the target's position before the step (meters).
    error: f64,
    /// What it slows or halts for, nearest first, as `Device.contacts` lists it: what the robot
    /// comes within `slow_within` of at the configuration that comes nearest on the braking path
    /// that decided it, from the state it would command at full speed; at a graze, within 0.1 mm
    /// more, as a GPU device's clearances and its CPU threads' may differ. Pairs of the robot's
    /// own links only where they halted it, at contact; otherwise only the world's obstacles.
    /// Empty for a step that does neither.
    contacts: Py<PyAny>,
}

#[pymethods]
impl ServoStep {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "ServoStep(state={}, status={}, error={}, contacts={})",
            self.state.bind(py).repr()?,
            self.status.bind(py).repr()?,
            self.error,
            self.contacts.bind(py).repr()?
        ))
    }
}

/// One control step from `state` toward the hand at `target`, in world `world` of `worlds`: the
/// joint state that best follows the hand velocity the pose's error asks for, within the joints'
/// velocity, acceleration and jerk limits. It is slowed where braking from that state would bring
/// the robot near an obstacle and braked to rest where it would bring it within
/// `ServoOptions.halt_within`, and each joint brakes in time to rest within its range. A step that
/// slows or halts lists what for (`ServoStep.contacts`); one whose free joints give the hand under
/// a hundredth of the motion asked is `ServoStatus.Stalled`. A caller
/// holds the `JointState` between steps: each step starts from the one the last returned
/// (`ServoStep.state`), its velocity and acceleration with it, and the first from where the robot
/// is, at rest.
#[pyfunction]
#[pyo3(signature = (device, worlds, world, state, target, options = None))]
pub(crate) fn servo(
    py: Python<'_>,
    device: &Device,
    worlds: &Worlds,
    world: u32,
    state: &JointState,
    target: &Pose,
    options: Option<&ServoOptions>,
) -> PyResult<ServoStep> {
    let options = options.map(|o| o.0.clone()).unwrap_or_default();
    let step = py
        .detach(|| {
            batchplan::servo(
                &device.device,
                &worlds.0,
                world,
                &state.0,
                target.0,
                &options,
            )
        })
        .or_raise()?;
    Ok(ServoStep {
        state: step.state.to_py(py)?.unbind(),
        status: ServoStatus::new(&step.status)
            .into_bound_py_any(py)?
            .unbind(),
        error: field::shortest(step.error),
        contacts: step.contacts.to_py(py)?.unbind(),
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Detour>()?;
    m.add_class::<FollowerOptions>()?;
    m.add_class::<FollowStatus>()?;
    m.add_class::<Tick>()?;
    m.add_class::<Follower>()?;
    m.add_class::<ServoOptions>()?;
    m.add_class::<ServoStatus>()?;
    m.add_class::<ServoStep>()?;
    m.add_function(wrap_pyfunction!(servo, m)?)?;
    Ok(())
}
