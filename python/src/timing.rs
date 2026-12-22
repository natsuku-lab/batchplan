//! Timing paths into trajectories.

use batchplan::glam::Vec3;
use numpy::{PyArray1, PyArrayDyn, PyArrayMethods};
use pyo3::prelude::*;

use crate::device::Device;
use crate::error::{Error, InputError, OrRaise};
use crate::field::{self, ArrayLike, Deferred, Either, Field, In, Out, Tuple, value_class};
use crate::plan::StartMotion;
use crate::robot::Robot;
use crate::world::Pose;

value_class! {
    /// Joint position, velocity and acceleration at one instant.
    JointState(batchplan::JointState) {
        /// Per joint, radians (meters for prismatic joints).
        position: Vec<f32>,
        /// Per joint, per second.
        velocity: Vec<f32>,
        /// Per joint, per second squared.
        acceleration: Vec<f32>,
    }
    methods {
        /// The state at `position`, with velocity and acceleration zero where not given.
        #[new]
        #[pyo3(signature = (position, velocity = None, acceleration = None))]
        fn new(
            position: In<Vec<f32>>,
            velocity: Option<In<Vec<f32>>>,
            acceleration: Option<In<Vec<f32>>>,
        ) -> PyResult<Self> {
            let position = position.0;
            let zeros = || vec![0.0; position.len()];
            Ok(Self(batchplan::JointState {
                velocity: velocity.map(|v| v.0).unwrap_or_else(zeros),
                acceleration: acceleration.map(|v| v.0).unwrap_or_else(zeros),
                position,
            }))
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

value_class! {
    /// The part of a path a `HandSpeed` holds on: where its capped frame
    /// (`HandSpeed.tool_offset`) is within `radius` of `point`.
    Near(batchplan::Near) {
        /// The point, in the robot's frame.
        point: Vec3,
        /// How far from it the caps reach, meters.
        radius: f32,
    }
    methods {
        #[new]
        fn new(point: Deferred<'_, '_, In<Vec3>>, radius: f32) -> PyResult<Self> {
            let point = point.read()?;
            Ok(Self(batchplan::Near {
                point: point.0,
                radius,
            }))
        }
    }
}

value_class! {
    /// Caps on how fast a hand moves, on top of the joints' limits, for `Trajectory` and `time`.
    HandSpeed(batchplan::HandSpeed) {
        /// The hand, as `Robot.ee_pose` numbers them.
        hand: batchplan::Hand,
        /// The largest speed of the capped frame (`tool_offset`), meters per second: `None`,
        /// uncapped.
        linear: Option<f32>,
        /// The largest rate at which it turns, radians per second: `None`, uncapped.
        angular: Option<f32>,
        /// Where the caps hold: while the capped frame is this near a point, as on the last
        /// centimeters to a grasp, with the rest of the path as fast as the joints allow.
        /// `None` caps the whole path.
        near: Option<batchplan::Near>,
        /// The capped frame, fixed in the hand's IK frame, as `ToolPath.tool_offset` and
        /// `Held.offset_in_hand` give it: a held tool's tip. Its position alone counts. `None`:
        /// the hand's IK frame.
        tool_offset: Option<batchplan::Pose>,
    }
    methods {
        #[new]
        #[pyo3(signature = (hand, linear = None, angular = None, near = None, tool_offset = None))]
        fn new(
            hand: usize,
            linear: Option<f32>,
            angular: Option<f32>,
            near: Option<&Near>,
            tool_offset: Option<&Pose>,
        ) -> Self {
            Self(batchplan::HandSpeed {
                hand: batchplan::Hand(hand),
                linear,
                angular,
                near: near.map(|near| near.0),
                tool_offset: tool_offset.map(|pose| pose.0),
            })
        }
    }
}

/// Hand speeds given as one speed or an iterable, just as each list in a batch is.
pub(crate) struct HandSpeeds(Vec<batchplan::HandSpeed>);

impl<'a, 'py> FromPyObject<'a, 'py> for HandSpeeds {
    type Error = PyErr;
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr = crate::field::union_hint!(
        <HandSpeed as pyo3::PyTypeInfo>::TYPE_HINT,
        pyo3::type_hint_subscript!(
            pyo3::type_hint_identifier!("collections.abc", "Iterable"),
            <HandSpeed as pyo3::PyTypeInfo>::TYPE_HINT
        )
    );

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(one) = value.cast::<HandSpeed>() {
            return Ok(Self(vec![one.get().0]));
        }
        let each = value
            .try_iter()?
            .map(|speed| Ok(speed?.cast::<HandSpeed>()?.get().0));
        each.collect::<PyResult<_>>().map(Self)
    }
}

/// One trajectory sampled every `dt` seconds: arrays are `(samples, dof)`.
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct JointTrajectory {
    /// Joints per sample.
    dof: usize,
    /// Seconds between samples.
    dt: f64,
    /// Seconds from the first sample to the last, which lands exactly on the motion's end (so the
    /// last interval may be shorter than `dt`).
    duration: f64,
    /// `(samples, dof)`, radians (meters for prismatic joints).
    positions: Py<numpy::PyArray2<f32>>,
    /// `(samples, dof)`, per second.
    velocities: Py<numpy::PyArray2<f32>>,
    /// `(samples, dof)`, per second squared.
    accelerations: Py<numpy::PyArray2<f32>>,
}

impl JointTrajectory {
    /// Moves the samples into arrays, without copying them.
    fn new(py: Python<'_>, j: batchplan::JointTrajectory) -> PyResult<Self> {
        let rows = j.len();
        let batchplan::JointTrajectory {
            dof,
            dt,
            duration,
            positions,
            velocities,
            accelerations,
        } = j;
        let shaped = |v: Vec<f32>| -> PyResult<Py<numpy::PyArray2<f32>>> {
            let flat = PyArray1::from_vec(py, v);
            Ok(field::read_only(flat.reshape([rows, dof])?)?.unbind())
        };
        Ok(Self {
            dof,
            dt: field::shortest(dt),
            duration: field::shortest(duration),
            positions: shaped(positions)?,
            velocities: shaped(velocities)?,
            accelerations: shaped(accelerations)?,
        })
    }
}

#[pymethods]
impl JointTrajectory {
    /// Samples `dt` seconds apart, `duration` seconds from the first to the last, of `positions`,
    /// `velocities` and `accelerations` `(samples, dof)` each: a demonstration's joints, for one
    /// recorded elsewhere.
    #[new]
    fn py_new(
        py: Python<'_>,
        dt: f32,
        duration: f32,
        positions: ArrayLike<'_, '_>,
        velocities: ArrayLike<'_, '_>,
        accelerations: ArrayLike<'_, '_>,
    ) -> PyResult<Self> {
        let accelerations = &accelerations.0;
        let velocities = &velocities.0;
        let positions = &positions.0;
        let shape: Vec<usize> = py
            .import("numpy")?
            .call_method1("shape", (positions,))?
            .extract()?;
        let &[_, dof] = shape.as_slice() else {
            return Err(crate::error::InputError::new_err(format!(
                "positions need the shape (samples, dof), got {shape:?}"
            )));
        };
        if dof == 0 {
            return Err(crate::error::InputError::new_err(
                "positions need at least one joint, got the shape (samples, 0)",
            ));
        }
        let rows = |v: &Bound<'_, PyAny>| field::rows(v, dof, "a trajectory's samples");
        let trajectory = batchplan::JointTrajectory {
            dof,
            dt,
            duration,
            positions: rows(positions)?,
            velocities: rows(velocities)?,
            accelerations: rows(accelerations)?,
        };
        Self::new(py, trajectory)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.positions.bind(py).len()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "JointTrajectory({} samples every {} s, {} s)",
            self.positions.bind(py).len()?,
            self.dt,
            self.duration
        ))
    }
}

/// A rest-to-rest joint trajectory: a path whose first three and last three control points are
/// equal, and the time map that runs along it. A trajectory from a moving start (`start`) starts
/// with the motion its first control points encode; a controlled stop
/// (`Trajectory.stop`) starts partway along its path and comes to rest before its end.
/// `Trajectory.check` verifies one before it runs. Joints can run on clocks of their own, in a plan
/// of several arms, around an ongoing motion and in a stop that goes on for a moment before it
/// brakes: `control_points` and `time_points` then hold the motion of the other joints alone, so
/// read such a trajectory with `at` or `sample`.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Trajectory(pub(crate) batchplan::Trajectory);

#[pymethods]
impl Trajectory {
    /// Times a planned path (control points `(points, dof)`, at least 7) as fast as the robot's
    /// velocity, acceleration and jerk limits allow, and the hands' caps, then slows it:
    /// `speed_scale`, in (0, 1], keeps every joint within its velocity limit times it, its
    /// acceleration limit times its square and its jerk limit times its cube, as MoveIt's scaling
    /// factors slow a motion, the hands still under their caps. `hand_speeds` (one `HandSpeed` or
    /// several) caps the hands along the whole path, as a tool moved along one may need, or only
    /// near a point (`HandSpeed.near`), as a motion joined into the move to a grasp needs to
    /// arrive slowly; `check` checks the joints' limits only. A path planned from a moving start
    /// (`PlanProblem.start_motion`) starts with exactly that motion (`start`), timed at full speed
    /// without caps, and raises `UnsafeError` where no timing of it keeps the limits. Where the
    /// robot keeps torque limits, it is timed carrying `holding`'s payload.
    #[new]
    #[pyo3(signature = (
        robot, control_points, speed_scale = 1.0, hand_speeds = None, start = None, holding = None
    ))]
    fn new(
        py: Python<'_>,
        robot: &Robot,
        control_points: Deferred<'_, '_, In<Vec<f32>>>,
        speed_scale: f32,
        hand_speeds: Option<Deferred<'_, '_, HandSpeeds>>,
        start: Option<&StartMotion>,
        holding: Option<Deferred<'_, '_, In<batchplan::Held>>>,
    ) -> PyResult<Self> {
        let control_points = control_points.read()?;
        let hand_speeds = hand_speeds.map(Deferred::read).transpose()?;
        let holding = holding.map(Deferred::read).transpose()?;
        let cp = control_points.0;
        let timing = batchplan::Timing {
            speed_scale,
            hand_speeds: hand_speeds.map(|s| s.0).unwrap_or_default(),
            start: start.map(|motion| motion.0.clone()),
            holding: holding.map(|v| v.0),
        };
        py.detach(|| batchplan::Trajectory::time(&robot.0, &cp, &timing))
            .or_raise()
            .map(Self)
    }

    /// Joints per configuration.
    #[getter]
    fn dof(&self) -> usize {
        self.0.dof
    }

    /// The path, `(points, dof)`: a uniform cubic B-spline over `s` from 0 to `points - 3` spans.
    #[getter]
    fn control_points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let cp = &self.0.control_points;
        field::ndarray(py, cp, &[cp.len() / self.0.dof, self.0.dof])
    }

    /// Seconds per span of the time map.
    #[getter]
    fn knot_interval(&self) -> f64 {
        field::shortest(self.0.knot_interval)
    }

    /// The time map's control points: a uniform cubic B-spline in `s`, from 0 at the start to the
    /// path's span count at the end (or from and to where a stop starts and ends).
    #[getter]
    fn time_points(&self, py: Python<'_>) -> PyResult<Out<Vec<f32>>> {
        self.0.time_points.out(py)
    }

    /// Seconds from its start to where it comes to rest.
    #[getter]
    fn duration(&self) -> f64 {
        field::shortest(self.0.duration())
    }

    /// The configuration it starts at: its first control point, or where a stop begins along its
    /// path.
    #[getter]
    fn start(&self, py: Python<'_>) -> PyResult<Out<Vec<f32>>> {
        self.0.start().out(py)
    }

    /// The configuration it comes to rest at: its last control point, or where a stop ends,
    /// short of its path's end. The start of the motion that follows.
    #[getter]
    fn end(&self, py: Python<'_>) -> PyResult<Out<Vec<f32>>> {
        self.0.end().out(py)
    }

    /// The state at time `t` (clamped to the trajectory).
    fn at(&self, t: f32) -> JointState {
        let mut out = batchplan::JointState::new(self.0.dof);
        self.0.at(t, &mut out);
        JointState(out)
    }

    /// This trajectory from time `t` on, braking to rest along its path: a controlled stop, for
    /// when the motion must not go on. It starts in exactly the state at `t`; verify it with
    /// `check` from that state. Joints on clocks of their own, as arms planned together can be,
    /// slow as one, so they pass through the configurations they were checked at. Raises
    /// `UnsafeError` if it finds none that ends before the path does, where this trajectory comes
    /// to rest anyway.
    fn stop(&self, py: Python<'_>, robot: &Robot, t: f32) -> PyResult<Self> {
        py.detach(|| self.0.stop(&robot.0, t)).or_raise().map(Self)
    }

    /// The trajectory sampled `hz` times per second, from its start to its exact end.
    fn sample(&self, py: Python<'_>, hz: f32) -> PyResult<JointTrajectory> {
        let sampled = py.detach(|| self.0.sample(hz)).or_raise()?;
        JointTrajectory::new(py, sampled)
    }

    /// Verifies the trajectory is safe to run on `robot`: finite, at rest at both ends (or at
    /// `start`, the `JointState` a trajectory that starts in motion starts in), within every
    /// position limit, and within every velocity, acceleration and jerk limit, and where the
    /// robot keeps torque limits, every torque limit. Raises `UnsafeError` if not.
    #[pyo3(signature = (robot, start = None))]
    fn check(&self, robot: &Robot, start: Option<&JointState>) -> PyResult<()> {
        self.0.check(&robot.0, start.map(|s| &s.0)).or_raise()
    }

    /// Each joint's largest torque along the trajectory as a share of its limit on that side:
    /// 1 at the limit, 0 for a joint without one. For a robot loaded with `RobotOptions.torque`.
    fn torque_load(&self, py: Python<'_>, robot: &Robot) -> PyResult<Out<Vec<f32>>> {
        self.0.torque_load(&robot.0).or_raise()?.out(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "Trajectory({} s, {} control points)",
            self.0.duration(),
            self.0.control_points.len() / self.0.dof
        )
    }
}

crate::field::wrapper_field!(Trajectory(batchplan::Trajectory));

/// A `JointTrajectory`, for the classes that hold one (a demonstration's joints).
impl Field for batchplan::JointTrajectory {
    crate::field::hints!(class JointTrajectory);

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Bound::new(py, JointTrajectory::new(py, self.clone())?)?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = value.py();
        let t = value.cast::<JointTrajectory>()?.get();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the times went out as the shortest decimal of an f32, which reads back as it"
        )]
        Ok(batchplan::JointTrajectory {
            dof: t.dof,
            dt: t.dt as f32,
            duration: t.duration as f32,
            positions: field::flat::<f32>(t.positions.bind(py).as_any())?,
            velocities: field::flat::<f32>(t.velocities.bind(py).as_any())?,
            accelerations: field::flat::<f32>(t.accelerations.bind(py).as_any())?,
        })
    }
}

/// Times each of `paths` (control points, `(points, dof)` each) as `Trajectory` times one, on the
/// device's threads: the paths a call planned, timed in one call. `speed_scale` slows the paths as
/// `Trajectory`'s does: one number for every path, or one per path. With `hand_speeds`, one list
/// of `HandSpeed` per path, each path keeps its hands under its list's caps; with `start`, one
/// `StartMotion` or `None` per path, each path planned from a moving start starts with that
/// motion; and with `holding`, one `Held` or `None` per path, each is timed carrying what it holds
/// where the robot keeps torque limits. The lists given hold one entry per path. A tuple holding
/// each path's trajectory, or the error it would raise alone, in the paths' order.
#[pyfunction]
#[pyo3(signature = (
    device, paths, speed_scale = None, hand_speeds = None, start = None, holding = None
))]
pub(crate) fn time<'py>(
    py: Python<'py>,
    device: &Device,
    paths: crate::field::Items<In<Vec<f32>>, true>,
    speed_scale: Option<&Bound<'py, PyAny>>,
    hand_speeds: Option<Deferred<'_, 'py, crate::field::Items<HandSpeeds, true>>>,
    start: Option<Deferred<'_, 'py, In<Vec<Option<batchplan::StartMotion>>>>>,
    holding: Option<Deferred<'_, 'py, In<Vec<Option<batchplan::Held>>>>>,
) -> PyResult<Tuple<Either<Trajectory, Bound<'py, Error>>>> {
    let slices: Vec<_> = paths.0.iter().map(|path| path.0.as_slice()).collect();
    // One scale for every path, or a list of one per path.
    let (scale, scales) = match speed_scale {
        None => (1.0, None),
        Some(given) if given.try_iter().is_ok() => (1.0, Some(field::flat::<f32>(given)?)),
        Some(given) => (given.extract::<f32>()?, None),
    };
    let speeds = hand_speeds.map(Deferred::read).transpose()?.map(|s| s.0);
    let starts = start
        .map(Deferred::read)
        .transpose()?
        .map(|values| values.0);
    let holds = holding
        .map(Deferred::read)
        .transpose()?
        .map(|values| values.0);
    let lists = [
        ("speed scales", scales.as_ref().map(Vec::len)),
        ("lists of hand speeds", speeds.as_ref().map(Vec::len)),
        ("starts", starts.as_ref().map(Vec::len)),
        ("holds", holds.as_ref().map(Vec::len)),
    ];
    for (what, len) in lists {
        if let Some(len) = len
            && len != slices.len()
        {
            return Err(InputError::new_err(format!(
                "{len} {what} for {} paths: give one per path",
                slices.len()
            )));
        }
    }
    let count = if scale == 1.0 && lists.iter().all(|(_, len)| len.is_none()) {
        0
    } else {
        slices.len()
    };
    let speeds = speeds.unwrap_or_default();
    let starts = starts.unwrap_or_default();
    let holds = holds.unwrap_or_default();
    let scales = scales.unwrap_or_default();
    let each: Vec<batchplan::Timing> = (0..count)
        .map(|i| batchplan::Timing {
            speed_scale: scales.get(i).copied().unwrap_or(scale),
            hand_speeds: speeds.get(i).map(|s| s.0.clone()).unwrap_or_default(),
            start: starts.get(i).cloned().flatten(),
            holding: holds.get(i).cloned().flatten(),
        })
        .collect();
    let timed = py
        .detach(|| batchplan::time(&device.device, &slices, &each))
        .or_raise()?;
    let each = timed.into_iter().map(|timed| match timed.or_raise() {
        Ok(trajectory) => Ok(Either::Left(Trajectory(trajectory))),
        Err(error) => Ok(Either::Right(
            error.into_value(py).into_bound(py).cast_into::<Error>()?,
        )),
    });
    Tuple::new(py, each.collect::<PyResult<Vec<_>>>()?)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<JointState>()?;
    m.add_class::<Near>()?;
    m.add_class::<HandSpeed>()?;
    m.add_class::<JointTrajectory>()?;
    m.add_class::<Trajectory>()?;
    m.add_function(wrap_pyfunction!(time, m)?)?;
    Ok(())
}
