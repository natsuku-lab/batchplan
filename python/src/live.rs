//! Live motion: following a trajectory while the world changes, and servoing a hand toward a
//! target that moves.

use std::sync::{Mutex, MutexGuard};

use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::device::{Device, Worlds};
use crate::error::OrRaise;
use crate::field::{self, Field, Out, value_class};
use crate::robot::Robot;
use crate::timing::{JointState, Trajectory};
use crate::world::Pose;

value_class! {
    /// How a `Follower` checks and replans.
    FollowerOptions(batchplan::FollowerOptions) {
        /// The time a replan may take (seconds): 50 ms. It starts from where the robot will be
        /// once this and `lead` have passed. A replan of a carry around what is in the way from
        /// rest may need more, as half a second.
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
    /// trajectory from `plan` only, as the new motion leaves the path, with the default
    /// `PlanOptions`. `budget`, `lead` and `constraints` shape these plans only.
    /// The new motion uses full joint speed scale and no hand-speed caps.
    Goal,
}

impl Field for batchplan::Keeps {
    crate::field::hints!(class Keeps);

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
    /// The remaining motion is clear. Before takeover this can mean the pending replan is
    /// still clear, or that it was dropped and the original trajectory is clear.
    Following(),
    /// The rest of the motion collided; `trajectory` takes over at `at` (seconds, on the caller's
    /// clock), from the state the old one reaches then. Until then the follower keeps commanding
    /// the old one, and `Follower.trajectory` is still it. A later `Replanned` replaces this one.
    Replanned {
        at: f64,
        trajectory: Out<batchplan::Trajectory>,
    },
    /// No way around in time, or none sought (`Keeps.Path`): stopping on its path, the stop
    /// clear. `contacts` is what the rest of the motion collided with where it was first found
    /// to, as `Device.contacts` lists it: nearest first, its obstacles numbered as in the
    /// worlds given to the tick the stop began at. The same at every tick of the stop while the
    /// stop is clear. Where a GPU device's check finds a graze its CPU threads put a hair
    /// outside, the nearest contact, less than 0.1 mm away.
    Stopping {
        contacts: Out<Vec<batchplan::Contact>>,
    },
    /// The motion it is on collides at `at` (seconds, on the caller's clock) and no stop within
    /// the limits ends short of it: stop the robot some other way. `contacts` is what it
    /// collides with then, its obstacles numbered as in the worlds given to this tick; at a
    /// graze, as for `Stopping`.
    Collides {
        at: f64,
        contacts: Out<Vec<batchplan::Contact>>,
    },
    /// At the goal, at rest.
    Arrived(),
    /// At rest short of the goal after a stop: plan again from here, or give up. A follower
    /// that cannot or does not plan from a measured state past its tolerance holds the robot
    /// there, blocked.
    Blocked(),
    /// The measured state was farther from the trajectory than `FollowerOptions.tolerance`, by
    /// `off` at its farthest joint (radians or meters), as an arm held back or pushed: a new
    /// trajectory from the measured state takes over now.
    Reanchored { off: f64 },
}

impl FollowStatus {
    pub(crate) fn new(py: Python<'_>, value: &batchplan::FollowStatus) -> PyResult<Self> {
        use batchplan::FollowStatus as Native;
        Ok(match value {
            Native::Following => Self::Following(),
            Native::Replanned { at, trajectory } => Self::Replanned {
                at: <f64 as crate::field::Mirror>::from_native(py, at)?,
                trajectory: <Out<batchplan::Trajectory> as crate::field::Mirror>::from_native(
                    py, trajectory,
                )?,
            },
            Native::Stopping { contacts } => Self::Stopping {
                contacts: <Out<Vec<batchplan::Contact>> as crate::field::Mirror>::from_native(
                    py, contacts,
                )?,
            },
            Native::Collides { at, contacts } => Self::Collides {
                at: <f64 as crate::field::Mirror>::from_native(py, at)?,
                contacts: <Out<Vec<batchplan::Contact>> as crate::field::Mirror>::from_native(
                    py, contacts,
                )?,
            },
            Native::Arrived => Self::Arrived(),
            Native::Blocked => Self::Blocked(),
            Native::Reanchored { off } => Self::Reanchored {
                off: <f64 as crate::field::Mirror>::from_native(py, off)?,
            },
        })
    }
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::FollowStatus> {
        use batchplan::FollowStatus as Native;
        Ok(match self {
            Self::Following() => Native::Following,
            Self::Replanned { at, trajectory } => Native::Replanned {
                at: crate::field::Mirror::native(at, py)?,
                trajectory: crate::field::Mirror::native(trajectory, py)?,
            },
            Self::Stopping { contacts } => Native::Stopping {
                contacts: crate::field::Mirror::native(contacts, py)?,
            },
            Self::Collides { at, contacts } => Native::Collides {
                at: crate::field::Mirror::native(at, py)?,
                contacts: crate::field::Mirror::native(contacts, py)?,
            },
            Self::Arrived() => Native::Arrived,
            Self::Blocked() => Native::Blocked,
            Self::Reanchored { off } => Native::Reanchored {
                off: crate::field::Mirror::native(off, py)?,
            },
        })
    }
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
                "FollowStatus.Replanned(at={}, trajectory={})",
                crate::field::Mirror::repr(at, py)?,
                crate::field::Mirror::repr(trajectory, py)?
            ),
            Self::Stopping { contacts } => format!(
                "FollowStatus.Stopping(contacts={})",
                crate::field::Mirror::repr(contacts, py)?
            ),
            Self::Collides { at, contacts } => format!(
                "FollowStatus.Collides(at={}, contacts={})",
                crate::field::Mirror::repr(at, py)?,
                crate::field::Mirror::repr(contacts, py)?
            ),
            Self::Arrived() => "FollowStatus.Arrived()".to_owned(),
            Self::Blocked() => "FollowStatus.Blocked()".to_owned(),
            Self::Reanchored { off } => format!(
                "FollowStatus.Reanchored(off={})",
                crate::field::Mirror::repr(off, py)?
            ),
        })
    }
}

/// The state to command at a tick, and what the follower did.
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct Tick {
    /// Position, velocity and acceleration to command (`JointState`).
    state: Py<JointState>,
    /// What happened at this tick (`FollowStatus`).
    status: Py<FollowStatus>,
}

#[pymethods]
impl Tick {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Tick(state={}, status={})",
            self.state.bind(py).repr()?,
            self.status.bind(py).as_any().repr()?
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
            state: Py::new(py, JointState(tick.state))?,
            status: FollowStatus::new(py, &tick.status)?
                .into_pyobject(py)?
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
    /// or one only joints at the ends of their ranges could bring it to. It is about this
    /// step's command, not about being at rest: a robot still coasting down is stalled where it
    /// can no longer approach the target.
    Stalled(),
}

impl ServoStatus {
    pub(crate) fn new(py: Python<'_>, value: &batchplan::ServoStatus) -> PyResult<Self> {
        use batchplan::ServoStatus as Native;
        Ok(match value {
            Native::Normal => Self::Normal(),
            Native::Slowing { clearance } => Self::Slowing {
                clearance: <f64 as crate::field::Mirror>::from_native(py, clearance)?,
            },
            Native::Halted { clearance } => Self::Halted {
                clearance: <f64 as crate::field::Mirror>::from_native(py, clearance)?,
            },
            Native::Arrived => Self::Arrived(),
            Native::Stalled => Self::Stalled(),
        })
    }
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::ServoStatus> {
        use batchplan::ServoStatus as Native;
        Ok(match self {
            Self::Normal() => Native::Normal,
            Self::Slowing { clearance } => Native::Slowing {
                clearance: crate::field::Mirror::native(clearance, py)?,
            },
            Self::Halted { clearance } => Native::Halted {
                clearance: crate::field::Mirror::native(clearance, py)?,
            },
            Self::Arrived() => Native::Arrived,
            Self::Stalled() => Native::Stalled,
        })
    }
}

#[pymethods]
impl ServoStatus {
    /// What the step did, in words, as batchplan prints it.
    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.native(py)?.to_string())
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(match self {
            Self::Normal() => "ServoStatus.Normal()".to_owned(),
            Self::Slowing { clearance } => format!(
                "ServoStatus.Slowing(clearance={})",
                crate::field::Mirror::repr(clearance, py)?
            ),
            Self::Halted { clearance } => format!(
                "ServoStatus.Halted(clearance={})",
                crate::field::Mirror::repr(clearance, py)?
            ),
            Self::Arrived() => "ServoStatus.Arrived()".to_owned(),
            Self::Stalled() => "ServoStatus.Stalled()".to_owned(),
        })
    }
}

/// One servo step: the state to command next, what the step did, how far the hand is from the
/// target, and what it slows or halts for.
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct ServoStep {
    /// Position, velocity and acceleration to command for the next `dt` (`JointState`): the
    /// state the next step starts from.
    state: Py<JointState>,
    /// What the step did (`ServoStatus`).
    status: Py<ServoStatus>,
    /// The hand's distance from the target's position before the step (meters).
    error: f64,
    /// What it slows or halts for, nearest first, as `Device.contacts` lists it: what the robot
    /// comes within 2 cm of at the configuration that comes nearest on the braking path that
    /// decided it, from the state it would command at full speed; at a graze, within 0.1 mm
    /// more, as a GPU device's clearances and its CPU threads' may differ. Pairs of the robot's
    /// own links only where they halted it, at contact; otherwise only the world's obstacles.
    /// Empty for a step that does neither.
    contacts: Out<Vec<batchplan::Contact>>,
}

#[pymethods]
impl ServoStep {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "ServoStep(state={}, status={}, error={}, contacts={})",
            self.state.bind(py).repr()?,
            self.status.bind(py).as_any().repr()?,
            self.error,
            self.contacts.bind(py).repr()?
        ))
    }
}

/// One control step of hand `hand` from `state` toward `target`, in world `world` of `worlds`:
/// the joint state to command for the next `dt` seconds that best follows the hand velocity the
/// pose's error asks for, within the joints' velocity, acceleration and jerk limits. `dt` is the
/// period the caller's loop runs at: a step takes its joints that far along, so a loop that runs
/// more often than it says moves the hand faster than its caps. The hand moves at 4 times the
/// pose's error per second, within 0.1 m/s and 0.5 rad/s. It is slowed where braking from that
/// state would bring the robot within 2 cm of an obstacle and braked to rest where it would bring
/// it within 2 mm, and each joint brakes in time to rest within its range. A step that slows or
/// halts lists what for (`ServoStep.contacts`); one whose free joints give the hand under a
/// hundredth of the motion asked is `ServoStatus.Stalled`. A caller holds the `JointState` between
/// steps: each step starts from the one the last returned (`ServoStep.state`), its velocity and
/// acceleration with it, and the first from where the robot is, at rest.
#[pyfunction]
#[expect(
    clippy::too_many_arguments,
    reason = "servo's seven arguments and the interpreter's token"
)]
pub(crate) fn servo(
    py: Python<'_>,
    device: &Device,
    worlds: &Worlds,
    world: usize,
    state: &JointState,
    hand: usize,
    target: &Pose,
    dt: f32,
) -> PyResult<ServoStep> {
    let step = py
        .detach(|| {
            batchplan::servo(
                &device.device,
                &worlds.0,
                batchplan::WorldId(world),
                &state.0,
                batchplan::Hand(hand),
                target.0,
                dt,
            )
        })
        .or_raise()?;
    Ok(ServoStep {
        state: Py::new(py, JointState(step.state))?,
        status: ServoStatus::new(py, &step.status)?
            .into_pyobject(py)?
            .unbind(),
        error: field::shortest(step.error),
        contacts: step.contacts.out(py)?,
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FollowerOptions>()?;
    m.add_class::<Keeps>()?;
    m.add_class::<FollowStatus>()?;
    m.add_class::<Tick>()?;
    m.add_class::<Follower>()?;
    m.add_class::<ServoStatus>()?;
    m.add_class::<ServoStep>()?;
    m.add_function(wrap_pyfunction!(servo, m)?)?;
    Ok(())
}
