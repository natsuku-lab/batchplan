//! Joining motions without stopping, as MoveIt's Pilz planner blends a motion sequence.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::device::{Device, Worlds};
use crate::error::{InputError, OrRaise};
use crate::field::{self, Field, value_class};

/// Paths of control points, each `(points, dof)`, as one flat list each and their joints.
fn paths(value: &Bound<'_, PyAny>) -> PyResult<(Vec<Vec<f32>>, usize)> {
    let numpy = value.py().import("numpy")?;
    let mut dof = None;
    let mut flat = vec![];
    for (k, path) in field::items(value)?.iter().enumerate() {
        let shape: Vec<usize> = numpy.call_method1("shape", (path,))?.extract()?;
        let &[_, width] = shape.as_slice() else {
            return Err(InputError::new_err(format!(
                "path {k} needs the shape (points, dof), got {shape:?}"
            )));
        };
        if dof.is_some_and(|dof| dof != width) {
            return Err(InputError::new_err(format!(
                "path {k} has {width} joints, the paths before it {}",
                dof.unwrap_or_default()
            )));
        }
        dof = Some(width);
        flat.push(field::floats(path)?);
    }
    Ok((flat, dof.unwrap_or_default()))
}

/// Motions to run one after another in one world, each path starting where the one before ends.
#[pyclass(module = "batchplan", frozen)]
#[derive(Clone)]
pub(crate) struct Sequence {
    inner: batchplan::Sequence,
    /// Joints per control point of its paths.
    dof: usize,
}

impl Sequence {
    /// Names every field, so a new one fails to build until it is covered.
    #[expect(dead_code, reason = "only compiled, to check the fields are all named")]
    fn every_field(v: &batchplan::Sequence) {
        let batchplan::Sequence {
            world: _,
            paths: _,
            blends: _,
            constraints: _,
            holding: _,
        } = v;
    }

    /// `paths` as `(points, dof)` arrays.
    fn shaped<'py>(py: Python<'py>, paths: &[Vec<f32>], dof: usize) -> PyResult<Bound<'py, PyAny>> {
        let paths = paths
            .iter()
            .map(|cp| field::array(py, cp, &[cp.len() / dof.max(1), dof]));
        Ok(PyTuple::new(py, paths.collect::<PyResult<Vec<_>>>()?)?.into_any())
    }

    /// This sequence with `changes` (field name to value) applied.
    fn changed(mut self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        for (key, value) in changes.into_iter().flatten() {
            let key: String = key.extract()?;
            let s = &mut self.inner;
            match key.as_str() {
                "world" => s.world = batchplan::WorldId(value.extract()?),
                "paths" => (s.paths, self.dof) = paths(&value)?,
                "blends" => s.blends = Vec::from_py(&value)?,
                "constraints" => s.constraints = Vec::from_py(&value)?,
                "holding" => s.holding = Option::from_py(&value)?,
                _ => {
                    return Err(PyTypeError::new_err(format!(
                        "Sequence has no field '{key}'"
                    )));
                }
            }
        }
        Ok(self)
    }
}

#[pymethods]
impl Sequence {
    /// The motions of `paths` (control points `(points, dof)` each, as `plan` and `follow` return
    /// them) in world `world`, with a blend radius per join (`blends`, one fewer than the paths;
    /// 0 stops there), keeping no constraints and holding nothing, but for what `changes` names.
    #[new]
    #[pyo3(signature = (world, paths, blends, **changes))]
    fn new(
        world: usize,
        paths: &Bound<'_, PyAny>,
        blends: &Bound<'_, PyAny>,
        changes: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let (paths, dof) = self::paths(paths)?;
        let sequence = Self {
            inner: batchplan::Sequence {
                world: batchplan::WorldId(world),
                paths,
                blends: Vec::from_py(blends)?,
                constraints: vec![],
                holding: None,
            },
            dof,
        };
        sequence.changed(changes)
    }

    /// Index of its world in the uploaded batch.
    #[getter]
    fn world(&self) -> usize {
        self.inner.world.0
    }

    /// The motions' paths in order: rest-to-rest B-spline control points `(points, dof)` each.
    #[getter]
    fn paths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Self::shaped(py, &self.inner.paths, self.dof)
    }

    /// Per join, one fewer than the paths, its blend radius (meters): near it, the joined path
    /// leaves the paths only while every hand is within this distance of where it is at the
    /// join. 0 stops there.
    #[getter]
    fn blends<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner.blends.to_py(py)
    }

    /// Where the hands must stay (`HandConstraint`): every blend keeps them, and a join whose
    /// blends all break them stops.
    #[getter]
    fn constraints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner.constraints.to_py(py)
    }

    /// An object a hand holds through the sequence (`Held`), as a pick leaves it: every blend is
    /// checked with it. `None` holds nothing.
    #[getter]
    fn holding<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner.holding.to_py(py)
    }

    /// A copy with the fields given changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        self.clone().changed(changes)
    }

    fn __repr__(&self) -> String {
        format!(
            "Sequence(world={}, {} paths, blends={:?})",
            self.inner.world.0,
            self.inner.paths.len(),
            self.inner.blends
        )
    }
}

value_class! {
    /// How `join` checks its blends.
    JoinOptions(batchplan::JoinOptions) {
        /// Joint-space spacing of collision checks, as `RrtOptions.resolution`: 1/32.
        resolution: f32,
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

/// What `join` did with each sequence: one answer per sequence, `result[i]`, in the order given,
/// a `Joined`.
#[pyclass(module = "batchplan", frozen, sequence)]
pub(crate) struct JoinResult {
    joined: Py<PyTuple>,
}

#[pymethods]
impl JoinResult {
    fn __len__(&self, py: Python<'_>) -> usize {
        self.joined.bind(py).len()
    }

    /// Sequence `sequence`'s motions as joined.
    fn __getitem__<'py>(&self, py: Python<'py>, sequence: isize) -> PyResult<Bound<'py, PyAny>> {
        self.joined.bind(py).as_any().get_item(sequence)
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!("JoinResult({} sequences)", self.joined.bind(py).len())
    }
}

/// One sequence's motions as joined (`JoinResult[i]`): one rest-to-rest path (control points
/// `(points, dof)`, for `Trajectory`) for each stretch the robot moves without stopping, in order,
/// every join blended giving one path and every stop starting another (`paths`); and per join, the
/// radius its blend turns within (meters), no more than its `Sequence.blends` radius, or `None`
/// where the motion stops (`blends`).
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct Joined {
    paths: Py<PyAny>,
    blends: Py<PyTuple>,
}

#[pymethods]
impl Joined {
    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "Joined({} paths, {} joins)",
            self.paths.bind(py).len().unwrap_or(0),
            self.blends.bind(py).len()
        )
    }
}

/// Joins each sequence's motions into one path that passes each join without stopping, within the
/// blend radius of it, where that is sooner and collision-free in the sequence's world. Sequences
/// run on the device's threads; those that hold an object run as a batch for each object and
/// grasp, on a device holding it, and `device` must not hold one in that hand already.
/// `JoinOptions()` if not given.
#[pyfunction]
#[pyo3(signature = (device, worlds, sequences, options = None))]
pub(crate) fn join(
    py: Python<'_>,
    device: &Device,
    worlds: &Worlds,
    sequences: &Bound<'_, PyAny>,
    options: Option<&JoinOptions>,
) -> PyResult<JoinResult> {
    let sequences = field::items(sequences)?.into_iter().map(|s| {
        let s = s.cast::<Sequence>()?;
        Ok(s.get().inner.clone())
    });
    let sequences: Vec<batchplan::Sequence> = sequences.collect::<PyResult<_>>()?;
    let options = options.map(|o| o.0.clone()).unwrap_or_default();
    let result = py
        .detach(|| batchplan::join(&device.device, &worlds.0, &sequences, &options))
        .or_raise()?;
    let dof = device.device.robot().dof();
    let joined = result.iter().map(|joined| {
        let blends = joined.blends.iter().map(|b| b.map(field::shortest));
        Ok(Joined {
            paths: Sequence::shaped(py, joined.paths, dof)?.unbind(),
            blends: PyTuple::new(py, blends)?.unbind(),
        })
    });
    Ok(JoinResult {
        joined: PyTuple::new(py, joined.collect::<PyResult<Vec<_>>>()?)?.unbind(),
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Sequence>()?;
    m.add_class::<JoinOptions>()?;
    m.add_class::<JoinResult>()?;
    m.add_class::<Joined>()?;
    m.add_function(wrap_pyfunction!(join, m)?)?;
    Ok(())
}
