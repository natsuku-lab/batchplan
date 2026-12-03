//! Moving a hand along a path of poses.

use batchplan::glam::Vec3;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::device::{Device, Worlds};
use crate::error::OrRaise;
use crate::field::{self, Field, tuple_field, value_class};
use crate::solved::Cached;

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
        hand: usize,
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
            let path = batchplan::HandPath::new(hand, Vec::from_py(waypoints)?);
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
        world: u32,
        /// Where the robot starts; each hand's path starts at its tracked frame's pose there.
        start: Vec<f32>,
        /// The primary hand that follows `waypoints`.
        hand: usize,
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
            world: u32,
            start: &Bound<'_, PyAny>,
            waypoints: &Bound<'_, PyAny>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let path = batchplan::ToolPath::new(
                world,
                Vec::from_py(start)?,
                0,
                Vec::from_py(waypoints)?,
            );
            Ok(Self(Self::changed(path, changes)?))
        }

        /// Follows `waypoints` directly on `held`'s object frame (or a feature at `offset` in the
        /// object's frame, such as a mug's spout or a brush's tip) in world `world`.
        #[staticmethod]
        #[pyo3(signature = (world, start, held, waypoints, offset = None, **changes))]
        fn for_held(
            world: u32,
            start: &Bound<'_, PyAny>,
            held: &crate::held::Held,
            waypoints: &Bound<'_, PyAny>,
            offset: Option<&crate::world::Pose>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let in_object = offset.map(|p| p.0).unwrap_or(batchplan::Pose::IDENTITY);
            let path = batchplan::ToolPath::for_held_offset(
                world,
                Vec::from_py(start)?,
                held.0.clone(),
                in_object,
                Vec::from_py(waypoints)?,
            );
            Ok(Self(Self::changed(path, changes)?))
        }
    }
}

tuple_field!(batchplan::ToolPath);

/// Errors of one tracked frame at the last IK iterate of an unreachable Cartesian step.
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct HandResidual {
    /// Index in the robot's end effectors.
    hand: usize,
    /// Interpolated target of the tracked frame, including its tool offset.
    target: crate::world::Pose,
    /// Euclidean position error in meters over all axes.
    position_error: f32,
    /// Angular distance in radians over all axes.
    rotation_error: f32,
    /// Whether the constrained axes meet the step's IK tolerances.
    converged: bool,
}

#[pymethods]
impl HandResidual {
    fn __repr__(&self) -> String {
        format!(
            "HandResidual(hand={}, position_error={}, rotation_error={}, converged={})",
            self.hand, self.position_error, self.rotation_error, self.converged
        )
    }
}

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
    /// The hand's next step collides. At the start (`fraction` 0), a link against what a hand
    /// holds (`"held by hand 1"` among `ToolPathResult.contacts`) may be of a hand that has let
    /// go of it and backs off, or of one that works on it: name that hand's links
    /// (`Robot.hand_links`) in the hold's `Held.touch_links`, and they may touch it.
    Collision { at: Py<PyAny> },
    /// Configurations reach the poses on either side of this one, but the joints would jump
    /// between them, as a wrist spins half a turn at a singularity.
    Jump { at: Py<PyAny> },
    /// A reason these bindings don't know yet, as batchplan describes it.
    Other { description: String },
}

#[pymethods]
impl ToolPathStop {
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
            Self::Collision { at } => {
                format!("ToolPathStop.Collision(at={})", at.bind(py).repr()?)
            }
            Self::Jump { at } => format!("ToolPathStop.Jump(at={})", at.bind(py).repr()?),
            Self::Other { description } => format!("ToolPathStop.Other({description:?})"),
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
            } => {
                let hands = hands.iter().map(|h| HandResidual {
                    hand: h.hand,
                    target: crate::world::Pose(h.target),
                    position_error: h.position_error,
                    rotation_error: h.rotation_error,
                    converged: h.converged,
                });
                ToolPathStop::Unreachable {
                    at: at.to_py(py)?.unbind(),
                    waypoint: *waypoint,
                    hands: PyTuple::new(py, hands)?.unbind(),
                }
            }
            batchplan::ToolPathStop::Collision { at } => ToolPathStop::Collision {
                at: at.to_py(py)?.unbind(),
            },
            batchplan::ToolPathStop::Jump { at } => ToolPathStop::Jump {
                at: at.to_py(py)?.unbind(),
            },
            other => ToolPathStop::Other {
                description: format!("{other:?}"),
            },
        };
        mirror.into_bound_py_any(py)
    }
    fn from_py(_: &Bound<'_, PyAny>) -> PyResult<Self> {
        Err(PyTypeError::new_err(
            "stops are what batchplan reports, not something to pass it",
        ))
    }
}

tuple_field!(Option<batchplan::ToolPathStop>, Vec<batchplan::Contact>);

/// What `follow` did with each path.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct ToolPathResult {
    result: batchplan::ToolPathResult,
    dof: usize,
    problems: Cached,
    fraction: Cached,
    stopped: Cached,
    paths: Cached,
    contacts: Cached,
}

#[pymethods]
impl ToolPathResult {
    /// The paths, in order.
    #[getter]
    fn problems<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.problems.get(py, || self.result.problems.to_py(py))
    }

    /// Per path: how much of it the motion covers, from 0 to 1, in steps. A path that does not
    /// move the hand is covered.
    #[getter]
    fn fraction<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.fraction.get(py, || self.result.fraction.to_py(py))
    }

    /// Per path: why the motion stops short, where it does.
    #[getter]
    fn stopped<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.stopped.get(py, || self.result.stopped.to_py(py))
    }

    /// Per path: the motion from the start to the last pose it reaches, as B-spline control
    /// points `(points, dof)` for `Trajectory`, or `None` where it reaches nothing past the start.
    #[getter]
    fn paths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.paths.get(py, || {
            let paths = self.result.paths.iter().map(|cp| {
                if cp.is_empty() {
                    Ok(py.None().into_bound(py))
                } else {
                    field::array(py, cp, &[cp.len() / self.dof, self.dof])
                }
            });
            let paths: Vec<Bound<'py, PyAny>> = paths.collect::<PyResult<_>>()?;
            Ok(PyTuple::new(py, paths)?.into_any())
        })
    }

    /// Per path stopped by a collision: what the hand's next step collides with, nearest first.
    /// Empty for the rest.
    #[getter]
    fn contacts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.contacts.get(py, || self.result.contacts.to_py(py))
    }

    fn __len__(&self) -> usize {
        self.result.problems.len()
    }

    fn __repr__(&self) -> String {
        let covered = self.result.stopped.iter().filter(|s| s.is_none()).count();
        format!(
            "ToolPathResult({} paths, {covered} covered)",
            self.result.problems.len()
        )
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
        problems: Cached::default(),
        fraction: Cached::default(),
        stopped: Cached::default(),
        paths: Cached::default(),
        contacts: Cached::default(),
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PoseTolerance>()?;
    m.add_class::<HandPath>()?;
    m.add_class::<HandResidual>()?;
    m.add_class::<ToolPathOptions>()?;
    m.add_class::<ToolPath>()?;
    m.add_class::<ToolPathStop>()?;
    m.add_class::<ToolPathResult>()?;
    m.add_function(wrap_pyfunction!(follow, m)?)?;
    Ok(())
}
