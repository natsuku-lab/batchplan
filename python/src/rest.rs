//! Where an object rests on what cameras see of a support, and where to let go of it over a hollow
//! that holds it in.

use batchplan::glam::{Quat, Vec3};
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::device::Device;
use crate::error::OrRaise;
use crate::field::{self, Field, tuple_field, value_class};
use crate::world::{Obstacle, Pose};

value_class! {
    /// One object `rests_on` or `falls_into` sets down, on one of the call's surfaces.
    RestProblem(batchplan::RestProblem) {
        /// The object: its shape in its own frame, as `Held.object` has it (its pose is not
        /// read), its centre of mass at its middle. A box, ball, cylinder or capsule; not a
        /// distance grid.
        object: batchplan::Obstacle,
        /// The surface it is set down on, by its index among the call's.
        surface: usize,
        /// How it is turned at its first rests, in the surface's frame: no rotation, upright as it
        /// stands in its own frame.
        rotation: Quat,
        /// Where the caller would have it set down, if it rests near there: a point in the
        /// surface's frame, its height not read. The rests and falls then come nearest it first,
        /// each costing that distance. `None`.
        near: Option<Vec3>,
    }
    methods {
        /// `object` set down upright, as it stands in its own frame, on surface `surface`, but
        /// for what `changes` names.
        #[new]
        #[pyo3(signature = (object, surface, **changes))]
        fn new(
            object: &Obstacle,
            surface: usize,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let problem = batchplan::RestProblem::new(object.0.clone(), surface);
            Ok(Self(Self::changed(problem, changes)?))
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

tuple_field!(batchplan::RestProblem);

value_class! {
    /// How `rests_on` and `falls_into` set objects down. The surfaces' frame has its z axis up,
    /// against gravity.
    RestOptions(batchplan::RestOptions) {
        /// The turns about the vertical each spot is tried at, from a problem's `rotation` round a
        /// whole turn: 8.
        turns: usize,
        /// How far apart the spots its middle is set down over lie, seen from above (meters):
        /// 1 cm.
        spacing: f32,
        /// How near under the object a support point counts as touching it (meters): 2 mm.
        touching: f32,
        /// How far every point that is not the support's stays from the object (meters): 1 cm,
        /// so that `place` checks it clear where it was found clear.
        clearance: f32,
        /// How far the object's weight must be able to tip, any way, with its contacts still
        /// holding it (radians), in [0, π/2): 5°.
        tipping: f32,
        /// The friction between the object and what it rests on: 0.5.
        friction: f32,
        /// Whether a rest narrower than the spots are apart is looked for closer about one place
        /// a turn: `True`.
        look_closer: bool,
        /// Whether a support point whose normal faces down holds the object up where it was seen
        /// from above: `True`, since the normals of a top read with noise can face down in
        /// places.
        seen_from_above_holds: bool,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }
    }
}

/// A rest `rests_on` found. `Release.from_(rest)` sets the object down there, at the rest's cost.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Rest(pub(crate) batchplan::Rest);

#[pymethods]
impl Rest {
    /// The object's frame where it rests, in the surface's frame.
    #[getter]
    fn pose(&self) -> Pose {
        Pose(self.0.pose)
    }

    /// What it touches, `(n, 3)`: the corners of the convex hull, seen from above, of the
    /// support's points that touch it, anticlockwise from above, each at its height.
    #[getter]
    fn support<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.support.to_py(py)
    }

    /// How far its weight can be tipped, any way, before its contacts no longer hold it
    /// (radians): at least `RestOptions.tipping`.
    #[getter]
    fn tipping(&self) -> f64 {
        field::shortest(self.0.tipping)
    }

    /// How far it rests from the problem's `near`, in x and y (meters): 0 where the problem has
    /// none. A place's release takes it as its cost.
    #[getter]
    fn cost(&self) -> f64 {
        field::shortest(self.0.cost)
    }

    fn __repr__(&self) -> String {
        format!(
            "Rest(pose={:?}, tipping={} rad, cost={})",
            self.0.pose, self.0.tipping, self.0.cost
        )
    }
}

impl Field for batchplan::Rest {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Bound::new(py, Rest(self.clone()))?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(value.cast::<Rest>()?.get().0.clone())
    }
}

/// A place `falls_into` found to let go at. `Release.from_(fall)` lets go there, to drop as it
/// does, at the fall's cost.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Fall(pub(crate) batchplan::Fall);

#[pymethods]
impl Fall {
    /// The object's frame where it is let go, in the surface's frame.
    #[getter]
    fn pose(&self) -> Pose {
        Pose(self.0.pose)
    }

    /// How far it drops from `pose`, straight down, to where it lands as it is (meters): a
    /// place's `Release.drop`.
    #[getter]
    fn drop(&self) -> f64 {
        field::shortest(self.0.drop)
    }

    /// How far under the lowest of the hollow's rim the object's bottom lands (meters): what it
    /// would have to be lifted by to leave.
    #[getter]
    fn sunk(&self) -> f64 {
        field::shortest(self.0.sunk)
    }

    /// How far it is let go from the problem's `near`, in x and y (meters): 0 where the problem
    /// has none.
    #[getter]
    fn cost(&self) -> f64 {
        field::shortest(self.0.cost)
    }

    fn __repr__(&self) -> String {
        format!(
            "Fall(pose={:?}, drop={} m, sunk={} m, cost={})",
            self.0.pose, self.0.drop, self.0.sunk, self.0.cost
        )
    }
}

impl Field for batchplan::Fall {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Bound::new(py, Fall(self.clone()))?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(value.cast::<Fall>()?.get().0.clone())
    }
}

tuple_field!(
    batchplan::Rest,
    Vec<batchplan::Rest>,
    batchplan::Fall,
    Vec<batchplan::Fall>
);

/// A point in the way of an object set down: within `RestOptions.clearance` of it, or over it.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Blocking(batchplan::Blocking);

#[pymethods]
impl Blocking {
    /// The point, the first the check meets.
    #[getter]
    fn point<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.point.to_py(py)
    }

    /// Whether it is the support's own, an underside of it that faces down, and not a reading
    /// left unflagged.
    #[getter]
    fn support(&self) -> bool {
        self.0.support
    }

    fn __repr__(&self) -> String {
        format!(
            "Blocking(point={}, support={})",
            self.0.point, self.0.support
        )
    }
}

impl Field for batchplan::Blocking {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Bound::new(py, Blocking(*self))?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(value.cast::<Blocking>()?.get().0)
    }
}

/// Why a problem of `rests_on` has no rest (`rest_failures`): how near the search came.
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum RestFailure {
    /// Nothing of the support lies under the object anywhere it was set down.
    Unsupported(),
    /// Set down at `pose`, it touches the support (`support`, as `Rest.support`) and that does
    /// not hold it. `push` is the unit mean of the directions the support pushes it along there,
    /// zero where it touches nothing; `blocked` what would be in its way there even if it were
    /// held (`Blocking`), or `None`.
    Unheld {
        pose: Py<PyAny>,
        support: Py<PyAny>,
        push: Py<PyAny>,
        blocked: Py<PyAny>,
    },
    /// It is held at `pose`, but its weight can be tipped only by `tipping` (radians), less than
    /// `RestOptions.tipping`; `blocked` what would be in its way there even if it held.
    Tips {
        pose: Py<PyAny>,
        support: Py<PyAny>,
        tipping: f64,
        blocked: Py<PyAny>,
    },
    /// It rests (`rest`, a `Rest`), but for a point in its way (`by`, a `Blocking`).
    Blocked { rest: Py<PyAny>, by: Py<PyAny> },
}

impl RestFailure {
    fn new(py: Python<'_>, f: &batchplan::RestFailure) -> PyResult<Self> {
        Ok(match f {
            batchplan::RestFailure::Unsupported => Self::Unsupported(),
            batchplan::RestFailure::Unheld {
                pose,
                support,
                push,
                blocked,
            } => Self::Unheld {
                pose: pose.to_py(py)?.unbind(),
                support: support.to_py(py)?.unbind(),
                push: push.to_py(py)?.unbind(),
                blocked: blocked.to_py(py)?.unbind(),
            },
            batchplan::RestFailure::Tips {
                pose,
                support,
                tipping,
                blocked,
            } => Self::Tips {
                pose: pose.to_py(py)?.unbind(),
                support: support.to_py(py)?.unbind(),
                tipping: field::shortest(*tipping),
                blocked: blocked.to_py(py)?.unbind(),
            },
            batchplan::RestFailure::Blocked { rest, by } => Self::Blocked {
                rest: rest.to_py(py)?.unbind(),
                by: by.to_py(py)?.unbind(),
            },
        })
    }
}

impl RestFailure {
    /// The failure as batchplan has it.
    fn native(&self, py: Python<'_>) -> PyResult<batchplan::RestFailure> {
        Ok(match self {
            Self::Unsupported() => batchplan::RestFailure::Unsupported,
            Self::Unheld {
                pose,
                support,
                push,
                blocked,
            } => batchplan::RestFailure::Unheld {
                pose: Field::from_py(pose.bind(py))?,
                support: Field::from_py(support.bind(py))?,
                push: Field::from_py(push.bind(py))?,
                blocked: Field::from_py(blocked.bind(py))?,
            },
            Self::Tips {
                pose,
                support,
                tipping,
                blocked,
            } => batchplan::RestFailure::Tips {
                pose: Field::from_py(pose.bind(py))?,
                support: Field::from_py(support.bind(py))?,
                tipping: field::narrow(*tipping),
                blocked: Field::from_py(blocked.bind(py))?,
            },
            Self::Blocked { rest, by } => batchplan::RestFailure::Blocked {
                rest: Field::from_py(rest.bind(py))?,
                by: Field::from_py(by.bind(py))?,
            },
        })
    }
}

#[pymethods]
impl RestFailure {
    /// How near the search came, in words, as batchplan prints it.
    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.native(py)?.to_string())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(match self {
            Self::Unsupported() => "RestFailure.Unsupported()".to_owned(),
            Self::Unheld { pose, blocked, .. } => format!(
                "RestFailure.Unheld(pose={}, blocked={})",
                pose.bind(py).repr()?,
                blocked.bind(py).repr()?
            ),
            Self::Tips {
                pose,
                tipping,
                blocked,
                ..
            } => format!(
                "RestFailure.Tips(pose={}, tipping={tipping}, blocked={})",
                pose.bind(py).repr()?,
                blocked.bind(py).repr()?
            ),
            Self::Blocked { rest, by } => format!(
                "RestFailure.Blocked(rest={}, by={})",
                rest.bind(py).repr()?,
                by.bind(py).repr()?
            ),
        })
    }
}

/// Rests of each of `problems` (`RestProblem`s) on `surfaces` (`Surface`s), in their order: per
/// problem, a tuple of `Rest`, poses of its object where it rests on its surface's `object`
/// points (the support; empty flags: every point is), clear of every other point by
/// `RestOptions.clearance` and under none. They come at every turn, the first few spread over the
/// support, or nearest the problem's `near` first. The problems run on the device's threads.
/// `RestOptions()` if not given.
#[pyfunction]
#[pyo3(signature = (device, problems, surfaces, options = None))]
pub(crate) fn rests_on<'py>(
    py: Python<'py>,
    device: &Device,
    problems: &Bound<'_, PyAny>,
    surfaces: &Bound<'_, PyAny>,
    options: Option<&RestOptions>,
) -> PyResult<Bound<'py, PyAny>> {
    let problems = Vec::<batchplan::RestProblem>::from_py(problems)?;
    let surfaces = Vec::<batchplan::Surface>::from_py(surfaces)?;
    let options = options.map(|o| o.0).unwrap_or_default();
    let rests = py
        .detach(|| batchplan::rests_on(&device.device, &problems, &surfaces, &options))
        .or_raise()?;
    rests.to_py(py)
}

/// For each of `problems`, in their order, a tuple of `Fall`: poses to let go of its object at
/// from which it falls into a hollow of its surface's support and is held in, over a basket, a
/// bin, an open drawer. The object is not followed as it falls; what is found is that it cannot
/// leave. Problems and options are read as `rests_on` reads them. `RestOptions()` if not given.
#[pyfunction]
#[pyo3(signature = (device, problems, surfaces, options = None))]
pub(crate) fn falls_into<'py>(
    py: Python<'py>,
    device: &Device,
    problems: &Bound<'_, PyAny>,
    surfaces: &Bound<'_, PyAny>,
    options: Option<&RestOptions>,
) -> PyResult<Bound<'py, PyAny>> {
    let problems = Vec::<batchplan::RestProblem>::from_py(problems)?;
    let surfaces = Vec::<batchplan::Surface>::from_py(surfaces)?;
    let options = options.map(|o| o.0).unwrap_or_default();
    let falls = py
        .detach(|| batchplan::falls_into(&device.device, &problems, &surfaces, &options))
        .or_raise()?;
    falls.to_py(py)
}

/// Why each of `problems` has no rest, given `rests`, what `rests_on` found for them with
/// `options`: per problem a `RestFailure`, or `None` where it has one. The search runs again as
/// `rests_on` ran it, so pass the options the rests were found with. It costs one to two more
/// searches of the problems with no rest.
#[pyfunction]
#[pyo3(signature = (device, problems, surfaces, rests, options = None))]
pub(crate) fn rest_failures<'py>(
    py: Python<'py>,
    device: &Device,
    problems: &Bound<'_, PyAny>,
    surfaces: &Bound<'_, PyAny>,
    rests: &Bound<'_, PyAny>,
    options: Option<&RestOptions>,
) -> PyResult<Bound<'py, PyAny>> {
    let problems = Vec::<batchplan::RestProblem>::from_py(problems)?;
    let surfaces = Vec::<batchplan::Surface>::from_py(surfaces)?;
    let rests = Vec::<Vec<batchplan::Rest>>::from_py(rests)?;
    let options = options.map(|o| o.0).unwrap_or_default();
    let failures = py
        .detach(|| batchplan::rest_failures(&device.device, &problems, &surfaces, &rests, &options))
        .or_raise()?;
    let failures = failures.iter().map(|f| match f {
        Some(f) => RestFailure::new(py, f)?.into_bound_py_any(py),
        None => Ok(py.None().into_bound(py)),
    });
    let failures: Vec<Bound<'py, PyAny>> = failures.collect::<PyResult<_>>()?;
    Ok(pyo3::types::PyTuple::new(py, failures)?.into_any())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RestProblem>()?;
    m.add_class::<RestOptions>()?;
    m.add_class::<Rest>()?;
    m.add_class::<Fall>()?;
    m.add_class::<Blocking>()?;
    m.add_class::<RestFailure>()?;
    m.add_function(wrap_pyfunction!(rests_on, m)?)?;
    m.add_function(wrap_pyfunction!(falls_into, m)?)?;
    m.add_function(wrap_pyfunction!(rest_failures, m)?)?;
    Ok(())
}
