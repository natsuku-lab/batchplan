//! Coordinating independent paths in time.

use pyo3::prelude::*;

use crate::device::{Device, Worlds};
use crate::error::{InputError, OrRaise};
use crate::field::{self, ArrayLike, Arrays, Either, Field, In, Items, Out, Tuple};
use crate::timing::Trajectory;

/// One rest-to-rest path with a minimum dwell before departure.
#[pyclass(module = "batchplan", frozen)]
#[derive(Clone)]
pub(crate) struct PathStep {
    step: batchplan::PathStep,
    width: usize,
}

#[pymethods]
impl PathStep {
    #[new]
    #[pyo3(signature = (path, dwell = 0.0))]
    fn new(py: Python<'_>, path: ArrayLike<'_, '_>, dwell: f32) -> PyResult<Self> {
        let (mut paths, width) = crate::join::paths(py, Arrays(vec![path.0.to_owned()]))?;
        Ok(Self {
            step: batchplan::PathStep {
                path: paths.remove(0),
                dwell,
            },
            width,
        })
    }

    /// The path's control points, shaped (points, dof).
    #[getter]
    fn path(&self, py: Python<'_>) -> PyResult<Py<numpy::PyArrayDyn<f32>>> {
        let cp = &self.step.path;
        Ok(field::ndarray(py, cp, &[cp.len() / self.width.max(1), self.width])?.unbind())
    }

    /// Minimum seconds at rest before starting this step.
    #[getter]
    fn dwell(&self) -> f32 {
        self.step.dwell
    }
}

/// Several independent routes in a world, earlier routes taking priority at conflicts.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Together {
    problem: batchplan::Together,
    width: usize,
}

#[pymethods]
impl Together {
    /// One control-point array per participant, each leaving the common start at once if clear.
    #[new]
    #[pyo3(signature = (paths, *, world = 0, holding = None))]
    fn new(
        py: Python<'_>,
        paths: Arrays<'_>,
        world: usize,
        holding: Option<In<Vec<batchplan::Held>>>,
    ) -> PyResult<Self> {
        let (paths, width) = crate::join::paths(py, paths)?;
        Ok(Self {
            problem: batchplan::Together {
                world: batchplan::WorldId(world),
                holding: holding.map(|h| h.0).unwrap_or_default(),
                ..batchplan::Together::new(paths)
            },
            width,
        })
    }

    /// One sequence of steps per participant, including dwells between successive moves.
    #[staticmethod]
    #[pyo3(signature = (paths, *, world = 0, holding = None))]
    fn from_steps(
        paths: Items<Items<Py<PathStep>>>,
        world: usize,
        holding: Option<In<Vec<batchplan::Held>>>,
    ) -> PyResult<Self> {
        let mut width = None;
        let mut routes = Vec::new();
        for route in paths.0 {
            let mut steps = Vec::new();
            for s in route.0 {
                let s = s.get();
                if *width.get_or_insert(s.width) != s.width {
                    return Err(InputError::new_err("paths have different joint counts"));
                }
                steps.push(s.step.clone());
            }
            routes.push(steps);
        }
        Ok(Self {
            problem: batchplan::Together {
                world: batchplan::WorldId(world),
                paths: routes,
                holding: holding.map(|h| h.0).unwrap_or_default(),
            },
            width: width.unwrap_or_default(),
        })
    }

    #[getter]
    fn world(&self) -> usize {
        self.problem.world.0
    }

    #[getter]
    fn holding(&self, py: Python<'_>) -> PyResult<Out<Vec<batchplan::Held>>> {
        self.problem.holding.out(py)
    }

    #[getter]
    fn paths(&self) -> Vec<Vec<PathStep>> {
        self.problem
            .paths
            .iter()
            .map(|route| {
                route
                    .iter()
                    .map(|step| PathStep {
                        step: step.clone(),
                        width: self.width,
                    })
                    .collect()
            })
            .collect()
    }
}

crate::field::data_class! {
    /// One checked trajectory and its per-participant departure and arrival times in seconds.
    #[pyclass(module = "batchplan", frozen, get_all)]
    pub(crate) struct Coordinated {
        trajectory: Py<Trajectory>,
        starts: Tuple<Out<Vec<f32>>>,
        finishes: Tuple<Out<Vec<f32>>>,
    }
    repr(this, py) -> String {
        format!("Coordinated({} routes)", this.starts.bind(py).len())
    }
}

crate::field::data_class! {
    /// Contacts at a failed placement and the progress of each route in steps.
    #[pyclass(module = "batchplan", frozen, get_all)]
    pub(crate) struct Conflict {
        contacts: Out<Vec<batchplan::Contact>>,
        at: Out<Vec<f32>>,
    }
    repr(this, py) -> PyResult<String> {
        Ok(format!("Conflict(contacts={})", this.contacts.bind(py).repr()?))
    }
}

/// Fit each problem's independent paths in time. Returns one Coordinated or Conflict per problem.
#[pyfunction]
pub(crate) fn together(
    py: Python<'_>,
    device: &Device,
    worlds: &Worlds,
    problems: Items<Py<Together>>,
) -> PyResult<Vec<Either<Coordinated, Conflict>>> {
    let mut requests = Vec::new();
    for p in problems.0 {
        let p = p.get();
        if p.width != device.device.robot().dof() {
            return Err(InputError::new_err(format!(
                "path has {} joints, robot has {}",
                p.width,
                device.device.robot().dof()
            )));
        }
        requests.push(p.problem.clone());
    }
    let answers = py
        .detach(|| batchplan::together(&device.device, &worlds.0, &requests))
        .or_raise()?;
    let times = |rows: &[Vec<f32>]| {
        Tuple::new(
            py,
            rows.iter()
                .map(|r| r.out(py))
                .collect::<PyResult<Vec<_>>>()?,
        )
    };
    answers
        .into_iter()
        .map(|answer| match answer {
            Ok(plan) => Ok(Either::Left(Coordinated {
                trajectory: Py::new(py, Trajectory(plan.trajectory))?,
                starts: times(&plan.starts)?,
                finishes: times(&plan.finishes)?,
            })),
            Err(why) => Ok(Either::Right(Conflict {
                contacts: why.contacts.out(py)?,
                at: why.at.out(py)?,
            })),
        })
        .collect()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PathStep>()?;
    m.add_class::<Together>()?;
    m.add_class::<Coordinated>()?;
    m.add_class::<Conflict>()?;
    m.add_function(wrap_pyfunction!(together, m)?)?;
    Ok(())
}
