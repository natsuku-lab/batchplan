//! Moving a hand along a path of poses.

use batchplan::glam::Vec3;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::device::{Device, Worlds};
use crate::error::OrRaise;
use crate::field::{self, Deferred, Field, In, Out, Tuple, tuple_field, value_class};
use crate::ik::HandResidual;

value_class! {
    /// Per-axis pose tolerances for `ToolPath` and `HandPath`.
    ///
    /// An infinite component (`float("inf")`, or `>= pi` for a rotation axis) leaves that axis
    /// unconstrained: `PoseTolerance.axis_aligned` constrains position and the tool's z axis
    /// while letting the hand spin freely about z; `PoseTolerance.position_only` constrains
    /// position alone.
    PoseTolerance(batchplan::PoseTolerance) {
        /// Allowed position error along each axis (meters: x, y, z). `inf` leaves an axis free.
        position: Vec3,
        /// Allowed rotation error about each axis of the target pose (radians: x, y, z).
        /// `inf` (or `>= pi`) leaves that axis free.
        rotation: Vec3,
        /// Whether `position` is measured along the world's axes (`True`) or the target pose's
        /// local axes (`False`, default).
        world_position: bool,
    }
    methods {
        /// Per-axis tolerances: `position` (meters) and `rotation` (radians), each a 3-vector.
        #[new]
        #[pyo3(signature = (position, rotation, *, world_position = false))]
        fn new(
            position: Deferred<'_, '_, In<Vec3>>,
            rotation: Deferred<'_, '_, In<Vec3>>,
            world_position: bool,
        ) -> PyResult<Self> {
            let position = position.read()?;
            let rotation = rotation.read()?;
            Ok(Self(batchplan::PoseTolerance {
                position: position.0,
                rotation: rotation.0,
                world_position,
            }))
        }

        /// Tight isotropic tolerances on all 6 DoF (meters and radians).
        #[staticmethod]
        fn exact(position: f32, rotation: f32) -> Self {
            Self(batchplan::PoseTolerance::exact(position, rotation))
        }

        /// Constrains position within `position` (meters) and leaves orientation free.
        #[staticmethod]
        fn position_only(position: f32) -> Self {
            Self(batchplan::PoseTolerance::position_only(position))
        }

        /// Constrains position within `position` (meters) and the tool's z axis within `tilt`
        /// (radians), leaving spin about z completely free.
        #[staticmethod]
        fn axis_aligned(position: f32, tilt: f32) -> Self {
            Self(batchplan::PoseTolerance::axis_aligned(position, tilt))
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

value_class! {
    /// Another hand's synchronized path in a multi-hand `ToolPath`: its waypoints run in
    /// lockstep with the primary hand's.
    HandPath(batchplan::HandPath) {
        /// The hand (`RobotOptions.ee_links`).
        hand: batchplan::Hand,
        /// Poses this hand passes through after its start, in the robot's frame; must have the
        /// same length as the primary `ToolPath.waypoints`.
        waypoints: Vec<batchplan::Pose>,
        /// Optional frame fixed in `hand`'s IK frame that `waypoints` target (in `hand`'s frame).
        tool_offset: Option<batchplan::Pose>,
        /// Optional per-axis pose tolerances for this hand.
        tolerance: Option<batchplan::PoseTolerance>,
    }
    methods {
        /// Hand `hand` through `waypoints`, targeting its IK frame with full 6-DoF precision.
        #[new]
        #[pyo3(signature = (hand, waypoints, **changes))]
        fn new(
            hand: usize,
            waypoints: In<Vec<batchplan::Pose>>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let path = batchplan::HandPath::new(batchplan::Hand(hand), waypoints.0);
            Ok(Self(Self::changed(path, changes)?))
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

tuple_field!(batchplan::HandPath);

value_class! {
    /// How `follow` tracks a path.
    ToolPathOptions(batchplan::ToolPathOptions) {
        /// Largest step of the hand between configurations (meters): 5 mm, at least 10 µm.
        step: f32,
        /// Default position accuracy along the path, in meters (0.001). This also scales IK
        /// convergence. Set per-axis contact allowances on the tracked hand with `PoseTolerance`.
        precision: f32,
        /// Default orientation accuracy along the path, in radians (0.01). This also scales IK
        /// convergence. Give a hand intentional roll or yaw freedom with `PoseTolerance`.
        rotation_precision: f32,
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
    /// A path for one or more hands to follow synchronously from a start configuration.
    ToolPath(batchplan::ToolPath) {
        /// Index of its world in the uploaded batch.
        world: batchplan::WorldId,
        /// Where the robot starts; each hand's path starts at its tracked frame's pose there.
        start: Vec<f32>,
        /// The primary hand that follows `waypoints`.
        hand: batchplan::Hand,
        /// Poses the primary hand (or its `tool_offset` frame) passes through after its start.
        waypoints: Vec<batchplan::Pose>,
        /// Additional hands that follow independent synchronized paths at the same time as
        /// `hand`, waypoint by waypoint, in a single collision-checked trajectory.
        also: Vec<batchplan::HandPath>,
        /// Joints that stay where `start` has them along the whole path.
        hold: Vec<usize>,
        /// Objects the hands hold (`Held`s), as a pick leaves them: each checked as part of the
        /// robot, as attaching it (`Held.attachment`) would check it, an object in each hand an
        /// entry each. Empty: nothing.
        holding: Vec<batchplan::Held>,
        /// Optional frame fixed in `hand`'s IK frame that `waypoints` target (in `hand`'s frame).
        tool_offset: Option<batchplan::Pose>,
        /// Optional per-axis pose tolerances for `hand`.
        tolerance: Option<batchplan::PoseTolerance>,
    }
    methods {
        /// Hand 0 from `start` through `waypoints` in world `world`, holding nothing.
        #[new]
        #[pyo3(signature = (world, start, waypoints, **changes))]
        fn new(
            world: usize,
            start: In<Vec<f32>>,
            waypoints: In<Vec<batchplan::Pose>>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let path = batchplan::ToolPath {
                world: batchplan::WorldId(world),
                ..batchplan::ToolPath::new(
                    start.0,
                    batchplan::Hand(0),
                    waypoints.0,
                )
            };
            Ok(Self(Self::changed(path, changes)?))
        }
    }
}

tuple_field!(batchplan::ToolPath);

/// Why a tool path's motion stops short, and the pose it stops before (`at`).
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum ToolPathStop {
    /// A task’s stroke or straight move rounded to its start.
    Stationary(),
    /// No configuration near the last one reaches this pose: it lies beyond the arm's reach or
    /// its joint limits, at a singularity the arm cannot step through, or where the joints a
    /// path holds (`ToolPath.hold`) leave too few to keep the hand on it.
    #[pyo3(constructor = (at, waypoint = None, hands = Python::attach(|py| {
            Tuple::empty(py)
        })))]
    Unreachable {
        at: Out<batchplan::Pose>,
        waypoint: Option<usize>,
        hands: Tuple<HandResidual>,
    },
    /// The hand's next step collides, or the start does, with `contacts`, nearest first. At the
    /// start (`fraction` 0), a link against what a hand holds (`RobotPart.Held`) may be of a
    /// hand that has let go of it and backs off, or of one that works on it: name that hand's
    /// links (`Robot.hand_links`) in the hold's `Held.touch_links`, and they may touch it.
    #[pyo3(constructor = (at, contacts = Python::attach(|py| Tuple::empty(py))))]
    Collision {
        at: Out<batchplan::Pose>,
        contacts: Tuple<Out<batchplan::Contact>>,
    },
    /// Configurations reach the poses on either side of this one, but the joints would jump
    /// between them, as a wrist spins half a turn at a singularity.
    Jump { at: Out<batchplan::Pose> },
}

impl ToolPathStop {
    pub(crate) fn new(py: Python<'_>, value: &batchplan::ToolPathStop) -> PyResult<Self> {
        use batchplan::ToolPathStop as Native;
        Ok(match value {
            Native::Stationary => Self::Stationary(),
            Native::Unreachable {
                at,
                waypoint,
                hands,
            } => Self::Unreachable {
                at: <Out<batchplan::Pose> as crate::field::Mirror>::from_native(py, at)?,
                waypoint: <Option<usize> as crate::field::Mirror>::from_native(py, waypoint)?,
                hands: <Tuple<HandResidual> as crate::field::Mirror>::from_native(py, hands)?,
            },
            Native::Collision { at, contacts } => Self::Collision {
                at: <Out<batchplan::Pose> as crate::field::Mirror>::from_native(py, at)?,
                contacts: <Tuple<Out<batchplan::Contact>> as crate::field::Mirror>::from_native(
                    py, contacts,
                )?,
            },
            Native::Jump { at } => Self::Jump {
                at: <Out<batchplan::Pose> as crate::field::Mirror>::from_native(py, at)?,
            },
        })
    }
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::ToolPathStop> {
        use batchplan::ToolPathStop as Native;
        Ok(match self {
            Self::Stationary() => Native::Stationary,
            Self::Unreachable {
                at,
                waypoint,
                hands,
            } => Native::Unreachable {
                at: crate::field::Mirror::native(at, py)?,
                waypoint: crate::field::Mirror::native(waypoint, py)?,
                hands: crate::field::Mirror::native(hands, py)?,
            },
            Self::Collision { at, contacts } => Native::Collision {
                at: crate::field::Mirror::native(at, py)?,
                contacts: crate::field::Mirror::native(contacts, py)?,
            },
            Self::Jump { at } => Native::Jump {
                at: crate::field::Mirror::native(at, py)?,
            },
        })
    }
}

#[pymethods]
impl ToolPathStop {
    /// The stop in words, as batchplan prints it.
    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.native(py)?.to_string())
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(match self {
            Self::Stationary() => "ToolPathStop.Stationary()".to_owned(),
            Self::Unreachable {
                at,
                waypoint,
                hands,
            } => format!(
                "ToolPathStop.Unreachable(at={}, waypoint={}, hands={})",
                crate::field::Mirror::repr(at, py)?,
                crate::field::Mirror::repr(waypoint, py)?,
                crate::field::Mirror::repr(hands, py)?
            ),
            Self::Collision { at, contacts } => format!(
                "ToolPathStop.Collision(at={}, contacts={})",
                crate::field::Mirror::repr(at, py)?,
                crate::field::Mirror::repr(contacts, py)?
            ),
            Self::Jump { at } => format!(
                "ToolPathStop.Jump(at={})",
                crate::field::Mirror::repr(at, py)?
            ),
        })
    }
}

impl Field for batchplan::ToolPathStop {
    crate::field::hints!(class ToolPathStop);
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(ToolPathStop::new(py, self)?.into_pyobject(py)?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        value.cast::<ToolPathStop>()?.get().native(value.py())
    }
}

impl crate::field::Mirror for Tuple<Out<batchplan::Contact>> {
    type Native = Vec<batchplan::Contact>;
    fn from_native(py: Python<'_>, contacts: &Self::Native) -> PyResult<Self> {
        let items = contacts
            .iter()
            .map(|contact| contact.out(py))
            .collect::<PyResult<Vec<_>>>()?;
        Self::new(py, items)
    }
    fn native(&self, py: Python<'_>) -> PyResult<Self::Native> {
        Field::from_py(self.bind(py).as_any())
    }
    fn repr(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.bind(py).repr()?.to_string())
    }
}

tuple_field!(Option<batchplan::ToolPathStop>, Vec<batchplan::Contact>);

/// How far the hand followed one path (`follow(..)[i]`): the motion from the start to the last
/// pose it reaches, as B-spline control points `(points, dof)` for `Trajectory`, or `None`
/// where it reaches nothing past the start (`path`); how much of the path it covers, from 0 to
/// 1, in steps, a path that does not move the hand covered (`fraction`); and why it stops
/// short, where it does (`stopped`, a `ToolPathStop`).
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct Followed {
    path: Option<Py<numpy::PyArrayDyn<f32>>>,
    fraction: f64,
    stopped: Out<Option<batchplan::ToolPathStop>>,
}

#[pymethods]
impl Followed {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Followed(fraction={}, stopped={})",
            self.fraction,
            self.stopped.bind(py).repr()?
        ))
    }
}

impl Followed {
    fn new(py: Python<'_>, followed: batchplan::Followed, dof: usize) -> PyResult<Self> {
        Ok(Followed {
            path: match &followed.path[..] {
                [] => None,
                cp => Some(field::ndarray(py, cp, &[cp.len() / dof, dof])?.unbind()),
            },
            fraction: field::shortest(followed.fraction),
            stopped: followed.stopped.out(py)?,
        })
    }
}

/// Follows each path from its start as far as it goes, its steps checked for collision in its
/// world: a list of one `Followed` per path, in order. Paths run in parallel on the device's
/// threads. Paths that hold an object run as a batch for each object and grasp; `device` must not
/// hold one in that hand already.
#[pyfunction]
#[pyo3(signature = (device, worlds, paths, options = None))]
pub(crate) fn follow(
    py: Python<'_>,
    device: &Device,
    worlds: &Worlds,
    paths: Deferred<'_, '_, In<Vec<batchplan::ToolPath>>>,
    options: Option<&ToolPathOptions>,
) -> PyResult<Vec<Followed>> {
    let paths = paths.read()?;
    let options = options.map(|o| o.0.clone()).unwrap_or_default();
    let result = py
        .detach(|| batchplan::follow(&device.device, &worlds.0, &paths.0, &options))
        .or_raise()?;
    let dof = device.device.robot().dof();
    let followed = result.into_iter().map(|f| Followed::new(py, f, dof));
    followed.collect()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PoseTolerance>()?;
    m.add_class::<HandPath>()?;
    m.add_class::<ToolPathOptions>()?;
    m.add_class::<ToolPath>()?;
    m.add_class::<ToolPathStop>()?;
    m.add_class::<Followed>()?;
    m.add_function(wrap_pyfunction!(follow, m)?)?;
    Ok(())
}
