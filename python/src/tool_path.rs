//! Moving a hand along a path of poses.

use batchplan::glam::Vec3;
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::device::{Device, Worlds};
use crate::error::OrRaise;
use crate::field::{self, Field, tuple_field, value_class};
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
            position: &Bound<'_, PyAny>,
            rotation: &Bound<'_, PyAny>,
            world_position: bool,
        ) -> PyResult<Self> {
            Ok(Self(batchplan::PoseTolerance {
                position: Vec3::from_py(position)?,
                rotation: Vec3::from_py(rotation)?,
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
            waypoints: &Bound<'_, PyAny>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let path = batchplan::HandPath::new(batchplan::Hand(hand), Vec::from_py(waypoints)?);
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
        /// Largest start-position violation to clamp, in radians (meters for prismatic joints).
        /// Default 0 is strict. Larger violations are errors; continuous joints stay unchanged.
        /// The path begins at the corrected configuration. It forgives joint limits, not
        /// contacts: see `ToolPathStop.Collision`.
        start_limit_tolerance: f32,
        /// Largest step of the hand between configurations (meters): 5 mm, at least 10 µm.
        step: f32,
        /// Largest turn of the hand between configurations (radians): 0.05, at least 1e-5.
        rotation_step: f32,
        /// Default position accuracy along the path, in meters (0.001). This also scales IK
        /// convergence. Set per-axis contact allowances on the tracked hand with `PoseTolerance`.
        precision: f32,
        /// Default orientation accuracy along the path, in radians (0.01). This also scales IK
        /// convergence. Give a hand intentional roll or yaw freedom with `PoseTolerance`.
        rotation_precision: f32,
        /// Joint-space spacing of collision checks, as `RrtOptions.resolution`.
        resolution: f32,
        /// Damped-least-squares iterations per step at most: 30. Each configuration is held to a
        /// tenth of the precisions.
        iterations: u32,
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
        /// An object a hand holds, as a pick leaves it: checked as part of the robot, as
        /// attaching it (`Held.attachment`) would check it. `None` holds nothing.
        holding: Option<batchplan::Held>,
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
            start: &Bound<'_, PyAny>,
            waypoints: &Bound<'_, PyAny>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let path = batchplan::ToolPath {
                world: batchplan::WorldId(world),
                ..batchplan::ToolPath::new(
                    Vec::from_py(start)?,
                    batchplan::Hand(0),
                    Vec::from_py(waypoints)?,
                )
            };
            Ok(Self(Self::changed(path, changes)?))
        }

        /// Follows `waypoints` directly on `held`'s object frame (or a feature at `offset` in the
        /// object's frame, such as a mug's spout or a brush's tip) in world `world`.
        #[staticmethod]
        #[pyo3(signature = (world, start, held, waypoints, offset = None, **changes))]
        fn for_held(
            world: usize,
            start: &Bound<'_, PyAny>,
            held: &crate::held::Held,
            waypoints: &Bound<'_, PyAny>,
            offset: Option<&crate::world::Pose>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let in_object = offset.map(|p| p.0).unwrap_or(batchplan::Pose::IDENTITY);
            let path = batchplan::ToolPath {
                world: batchplan::WorldId(world),
                ..batchplan::ToolPath::for_held_offset(
                    Vec::from_py(start)?,
                    held.0.clone(),
                    in_object,
                    Vec::from_py(waypoints)?,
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
    /// No configuration near the last one reaches this pose: it lies beyond the arm's reach or
    /// its joint limits, at a singularity the arm cannot step through, or where the joints a path
    /// holds (`ToolPath.hold`) leave too few to keep the hand on it.
    #[pyo3(constructor = (at, waypoint = None, hands = Python::attach(|py| {
        PyTuple::empty(py).unbind()
    })))]
    Unreachable {
        at: Py<PyAny>,
        waypoint: Option<usize>,
        hands: Py<PyTuple>,
    },
    /// The hand's next step collides, or the start does, with `contacts`, nearest first. At the
    /// start (`fraction` 0), a link against what a hand holds (`RobotPart.Held`) may be of a
    /// hand that has let go of it and backs off, or of one that works on it: name that hand's
    /// links (`Robot.hand_links`) in the hold's `Held.touch_links`, and they may touch it.
    #[pyo3(constructor = (at, contacts = Python::attach(|py| PyTuple::empty(py).unbind())))]
    Collision {
        at: Py<PyAny>,
        contacts: Py<PyTuple>,
    },
    /// Configurations reach the poses on either side of this one, but the joints would jump
    /// between them, as a wrist spins half a turn at a singularity.
    Jump { at: Py<PyAny> },
}

impl ToolPathStop {
    /// The stop as batchplan has it.
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::ToolPathStop> {
        Ok(match self {
            Self::Unreachable {
                at,
                waypoint,
                hands,
            } => batchplan::ToolPathStop::Unreachable {
                at: Field::from_py(at.bind(py))?,
                waypoint: *waypoint,
                hands: HandResidual::native(hands.bind(py))?,
            },
            Self::Collision { at, contacts } => batchplan::ToolPathStop::Collision {
                at: Field::from_py(at.bind(py))?,
                contacts: Field::from_py(contacts.bind(py))?,
            },
            Self::Jump { at } => batchplan::ToolPathStop::Jump {
                at: Field::from_py(at.bind(py))?,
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
            Self::Unreachable {
                at,
                waypoint,
                hands,
            } => {
                format!(
                    "ToolPathStop.Unreachable(at={}, waypoint={}, hands={})",
                    at.bind(py).repr()?,
                    waypoint.into_pyobject(py)?.repr()?,
                    hands.bind(py).repr()?
                )
            }
            Self::Collision { at, contacts } => format!(
                "ToolPathStop.Collision(at={}, contacts={})",
                at.bind(py).repr()?,
                contacts.bind(py).repr()?
            ),
            Self::Jump { at } => format!("ToolPathStop.Jump(at={})", at.bind(py).repr()?),
        })
    }
}

impl Field for batchplan::ToolPathStop {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        use pyo3::IntoPyObjectExt;
        let mirror = match self {
            batchplan::ToolPathStop::Unreachable {
                at,
                waypoint,
                hands,
            } => ToolPathStop::Unreachable {
                at: at.to_py(py)?.unbind(),
                waypoint: *waypoint,
                hands: HandResidual::tuple(py, hands)?,
            },
            batchplan::ToolPathStop::Collision { at, contacts } => ToolPathStop::Collision {
                at: at.to_py(py)?.unbind(),
                contacts: contacts.to_py(py)?.cast_into::<PyTuple>()?.unbind(),
            },
            batchplan::ToolPathStop::Jump { at } => ToolPathStop::Jump {
                at: at.to_py(py)?.unbind(),
            },
        };
        mirror.into_bound_py_any(py)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        value.cast::<ToolPathStop>()?.get().native(value.py())
    }
}

tuple_field!(Option<batchplan::ToolPathStop>, Vec<batchplan::Contact>);

/// What `follow` did with each path: one answer per path, `result[i]`, in the order given, a
/// `Followed`.
#[pyclass(module = "batchplan", frozen, sequence)]
pub(crate) struct ToolPathResult {
    result: batchplan::ToolPathResult,
    dof: usize,
}

#[pymethods]
impl ToolPathResult {
    fn __len__(&self) -> usize {
        self.result.len()
    }

    /// How far the hand followed path `path`.
    fn __getitem__(&self, py: Python<'_>, path: isize) -> PyResult<Followed> {
        let n = self.result.len();
        let from_end = path.checked_add_unsigned(n).filter(|_| path < 0);
        let index = usize::try_from(from_end.unwrap_or(path))
            .ok()
            .filter(|&i| i < n);
        let index = index.ok_or_else(|| PyIndexError::new_err(format!("path {path} of {n}")))?;
        let followed = self.result.get(index);
        Ok(Followed {
            path: match &followed.path[..] {
                [] => py.None(),
                cp => field::array(py, cp, &[cp.len() / self.dof, self.dof])?.unbind(),
            },
            fraction: field::shortest(followed.fraction),
            stopped: followed.stopped.to_py(py)?.unbind(),
        })
    }

    fn __repr__(&self) -> String {
        let covered = self.result.iter().filter(|f| f.stopped.is_none()).count();
        format!(
            "ToolPathResult({} paths, {covered} covered)",
            self.result.len()
        )
    }
}

/// How far the hand followed one path (`ToolPathResult[i]`): the motion from the start to the
/// last pose it reaches, as B-spline control points `(points, dof)` for `Trajectory`, or `None`
/// where it reaches nothing past the start (`path`); how much of the path it covers, from 0 to 1,
/// in steps, a path that does not move the hand covered (`fraction`); and why it stops short,
/// where it does (`stopped`, a `ToolPathStop`).
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct Followed {
    path: Py<PyAny>,
    fraction: f64,
    stopped: Py<PyAny>,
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

/// Follows each path from its start as far as it goes, its steps checked for collision in its
/// world. Paths run in parallel on the device's threads. Paths that hold an object run as a batch
/// for each object and grasp; `device` must not hold one in that hand already.
#[pyfunction]
#[pyo3(signature = (device, worlds, paths, options = None))]
pub(crate) fn follow(
    py: Python<'_>,
    device: &Device,
    worlds: &Worlds,
    paths: &Bound<'_, PyAny>,
    options: Option<&ToolPathOptions>,
) -> PyResult<ToolPathResult> {
    let paths = Vec::<batchplan::ToolPath>::from_py(paths)?;
    let options = options.map(|o| o.0.clone()).unwrap_or_default();
    let result = py
        .detach(|| batchplan::follow(&device.device, &worlds.0, &paths, &options))
        .or_raise()?;
    Ok(ToolPathResult {
        result,
        dof: device.device.robot().dof(),
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PoseTolerance>()?;
    m.add_class::<HandPath>()?;
    m.add_class::<ToolPathOptions>()?;
    m.add_class::<ToolPath>()?;
    m.add_class::<ToolPathStop>()?;
    m.add_class::<ToolPathResult>()?;
    m.add_class::<Followed>()?;
    m.add_function(wrap_pyfunction!(follow, m)?)?;
    Ok(())
}
