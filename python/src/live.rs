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
    /// How a `Follower` checks and replans.
    FollowerOptions(batchplan::FollowerOptions) {
        /// The time a replan may take (seconds): 50 ms. It starts from where the robot will be
        /// once this and `lead` have passed.
        budget: f32,
        /// The time a replan has after its budget to reach the robot before it takes over
        /// (seconds): 0, for a controller in the same process. A controller elsewhere, sent each
        /// replan as `FollowStatus.Replanned` hands it over, needs about as long as sending takes.
        /// Only replans wait for it: a stop, a re-anchor and a collision take effect at the tick
        /// that reports them, and each drops a replan sent before. On `Stopping`, `Collides` or
        /// `Blocked` such a controller stops the robot itself; on `Reanchored` it takes up
        /// `Follower.trajectory` from `Follower.began` as soon as it can.
        lead: f32,
        /// Spacing in time of the checks along the rest of the motion (seconds), at least 1 ms:
        /// 20 ms.
        check_every: f32,
        /// How replans are planned; their time budget is `budget`.
        plan: batchplan::PlanOptions,
        /// Where the hands must stay along replans (`HandConstraint`), as the trajectory was
        /// planned to keep them. A replan that would start where they break stops instead.
        constraints: Vec<batchplan::HandConstraint>,
        /// Objects the hands hold along the motion (`Held`s), as the trajectory was planned
        /// holding them: empty, nothing. The rest of the motion is checked with them in the hands,
        /// and replans carry them; at most one of them has a mass to time. As for a problem's
        /// `holding`, the robot and the devices its ticks are given are those that do not hold
        /// them, and what they may touch is named with `Touch.held`. The first tick on a device
        /// builds the device that holds them, which later ticks on that device reuse; a tick on
        /// another device builds one for it. On a GPU that builds kernels too where no call there
        /// has held so yet, as the plan the trajectory came from has. Where more hands than one
        /// hold one (`Held.also`), replans keep each at its grasp, as under `constraints` that pin
        /// them.
        holding: Vec<batchplan::Held>,
        /// How far a joint of the measured state a tick is given may be from where the trajectory
        /// has it at that tick (radians, or meters for a prismatic joint) before the follower
        /// holds the robot there, or with `Keeps.Goal` plans again from the measured state: 0.2.
        /// Set it above how far the robot lags its commands at speed. Within it, as a servo
        /// settles short under load, plans continue from the trajectory's own states, so commands
        /// do not step.
        tolerance: f32,
        /// What it keeps where the rest of its motion collides or the robot is measured past
        /// `tolerance` (`Keeps`): `Keeps.Path`.
        keeps: batchplan::Keeps,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }
    }
}

/// What a `Follower` keeps where the rest of its motion collides, or the robot is measured past
/// `FollowerOptions.tolerance`: the trajectory's path, or only its goal. `Path` is right for any
/// trajectory; `Goal` only for one from `plan`, whose path was the planner's choice. A tool path
/// (`follow`) or a joined motion (`join`) must keep its path, as the hand's straight move to a
/// grasp or away from it must, and the follower cannot tell where a trajectory came from: the
/// caller says.
#[pyclass(module = "batchplan", frozen, eq, eq_int, hash)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Keeps {
    /// The trajectory's path: it stops on it where the rest collides (`FollowStatus.Stopping`),
    /// and holds the robot where it is measured past `tolerance` (`FollowStatus.Blocked`). Right
    /// for any trajectory.
    Path,
    /// The trajectory's goal: it plans a new free-space motion to where the trajectory ends, from
    /// the path (`FollowStatus.Replanned`) or from where the robot is measured
    /// (`FollowStatus.Reanchored`), and stops on the path where none is found in time. For a
    /// trajectory from `plan` only, as the new motion leaves the path. `budget`, `lead`, `plan`
    /// and `constraints` shape these plans only.
    Goal,
}

impl Field for batchplan::Keeps {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Self::Path => Keeps::Path,
            Self::Goal => Keeps::Goal,
        }
        .into_bound_py_any(py)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(match *value.cast::<Keeps>()?.get() {
            Keeps::Path => Self::Path,
            Keeps::Goal => Self::Goal,
        })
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
    /// No way around in time, or none sought (`Keeps.Path`): stopping on its path, the stop
    /// clear. `contacts` is what the rest of the motion collided with where it was first found
    /// to, as `Device.contacts` lists it: nearest first, its obstacles numbered as in the worlds
    /// given to the tick the stop began at. The same at every tick of the stop while the stop is
    /// clear. Where a GPU device's check finds a graze its CPU threads put a hair outside, the
    /// nearest contact, less than 0.1 mm away.
    Stopping { contacts: Py<PyAny> },
    /// The motion it is on collides at `at` (seconds, on the caller's clock) and no stop within
    /// the limits ends short of it: stop the robot some other way. `contacts` is what it collides
    /// with then, its obstacles numbered as in the worlds given to this tick; at a graze, as for
    /// `Stopping`.
    Collides { at: f64, contacts: Py<PyAny> },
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
}

#[pymethods]
impl FollowStatus {
    /// What the follower did, in words, as batchplan prints it.
    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.native(py)?.to_string())
    }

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
            Self::Arrived() => "FollowStatus.Arrived()".to_owned(),
            Self::Blocked() => "FollowStatus.Blocked()".to_owned(),
            Self::Reanchored { off } => format!("FollowStatus.Reanchored(off={off})"),
        })
    }
}

impl FollowStatus {
    /// The status as batchplan has it.
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::FollowStatus> {
        Ok(match self {
            Self::Following() => batchplan::FollowStatus::Following,
            Self::Replanned { at, trajectory } => batchplan::FollowStatus::Replanned {
                at: field::narrow(*at),
                trajectory: Field::from_py(trajectory.bind(py))?,
            },
            Self::Stopping { contacts } => batchplan::FollowStatus::Stopping {
                contacts: Field::from_py(contacts.bind(py))?,
            },
            Self::Collides { at, contacts } => batchplan::FollowStatus::Collides {
                at: field::narrow(*at),
                contacts: Field::from_py(contacts.bind(py))?,
            },
            Self::Arrived() => batchplan::FollowStatus::Arrived,
            Self::Blocked() => batchplan::FollowStatus::Blocked,
            Self::Reanchored { off } => batchplan::FollowStatus::Reanchored {
                off: field::narrow(*off),
            },
        })
    }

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
            batchplan::FollowStatus::Arrived => Self::Arrived(),
            batchplan::FollowStatus::Blocked => Self::Blocked(),
            batchplan::FollowStatus::Reanchored { off } => Self::Reanchored {
                off: field::shortest(*off),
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

/// Follows a trajectory as the world changes, stopping on its path, or replanning it, where the
/// rest collides: each `tick` gives the state to command and checks the rest of the motion
/// against the worlds it is given, which are uploaded again as the scene changes. Ticks from
/// several threads take turns.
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
    /// toward where it ends. Plan options that `plan` refuses raise `InputError` here, before a
    /// replan would fail with the robot moving, and so, where it replans, do constraints the goal
    /// of its replans breaks.
    /// Times are seconds in single precision: count them from a recent origin, as
    /// `time.monotonic() - t0`, since they hold a millisecond only below about 16,000 s (4.5 h).
    #[new]
    #[pyo3(signature = (robot, world, trajectory, now, options = None))]
    fn new(
        py: Python<'_>,
        robot: &Robot,
        world: usize,
        trajectory: &Trajectory,
        now: f32,
        options: Option<&FollowerOptions>,
    ) -> PyResult<Self> {
        let trajectory = trajectory.0.clone();
        let options = options.map(|o| o.0.clone()).unwrap_or_default();
        let world = batchplan::WorldId(world);
        py.detach(|| batchplan::Follower::try_new(&robot.0, world, trajectory, now, options))
            .or_raise()
            .map(|follower| Self(Mutex::new(follower)))
    }

    /// The state to command at `now`, given the `JointState` the robot was `measured` in, if
    /// known. First, when the measured state is farther from the trajectory than the tolerance,
    /// a new trajectory from it (`FollowStatus.Reanchored`), or a hold there where it does not
    /// replan; then, when the rest of the motion collides in `worlds`, a replan from the state the
    /// robot will be in at `now + budget + lead`, or a controlled stop when none is found in time,
    /// the collision comes sooner or it does not replan. A tick that replans takes as long as the
    /// plan does, up to `budget`.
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
        hand: batchplan::Hand,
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
}

#[pymethods]
impl ServoStatus {
    /// What the step did, in words, as batchplan prints it.
    fn __str__(&self) -> String {
        let clearance = |c: f64| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the clearance came from an f32, which it gives back exactly"
            )]
            let c = c as f32;
            c
        };
        match *self {
            Self::Normal() => batchplan::ServoStatus::Normal,
            Self::Slowing { clearance: c } => batchplan::ServoStatus::Slowing {
                clearance: clearance(c),
            },
            Self::Halted { clearance: c } => batchplan::ServoStatus::Halted {
                clearance: clearance(c),
            },
            Self::Arrived() => batchplan::ServoStatus::Arrived,
            Self::Stalled() => batchplan::ServoStatus::Stalled,
        }
        .to_string()
    }

    fn __repr__(&self) -> String {
        match self {
            Self::Normal() => "ServoStatus.Normal()".to_owned(),
            Self::Slowing { clearance } => format!("ServoStatus.Slowing(clearance={clearance})"),
            Self::Halted { clearance } => format!("ServoStatus.Halted(clearance={clearance})"),
            Self::Arrived() => "ServoStatus.Arrived()".to_owned(),
            Self::Stalled() => "ServoStatus.Stalled()".to_owned(),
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
    world: usize,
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
                batchplan::WorldId(world),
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
    m.add_class::<FollowerOptions>()?;
    m.add_class::<Keeps>()?;
    m.add_class::<FollowStatus>()?;
    m.add_class::<Tick>()?;
    m.add_class::<Follower>()?;
    m.add_class::<ServoOptions>()?;
    m.add_class::<ServoStatus>()?;
    m.add_class::<ServoStep>()?;
    m.add_function(wrap_pyfunction!(servo, m)?)?;
    Ok(())
}
