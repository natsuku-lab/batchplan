//! Checking configurations against the robot's own geometry rather than its collision spheres.

use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::error::OrRaise;
use crate::field::{self, Field};
use crate::robot::Robot;

/// A configuration's clearances in meters, 1e30 where there is nothing to measure: the meshes' from
/// `MeshModel.clearance`, zero where they touch or overlap; the collision spheres' from
/// `Device.clearance`, negative where they overlap.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct Clearance(pub(crate) batchplan::Clearance);

#[pymethods]
impl Clearance {
    /// From the links to the world's obstacles.
    #[getter]
    fn world(&self) -> f64 {
        field::shortest(self.0.world)
    }

    /// Between the link pairs checked for self-collision.
    #[getter]
    fn self_collision(&self) -> f64 {
        field::shortest(self.0.self_collision)
    }

    fn __repr__(&self) -> String {
        format!(
            "Clearance(world={}, self_collision={})",
            self.0.world, self.0.self_collision
        )
    }
}

/// A robot's links as triangle meshes, for clearances measured against its geometry, as MoveIt
/// checks a planning scene with FCL: for finished trajectories, not for inner loops. Meshes are
/// surfaces; links no joint moves are not checked against the world; primitive obstacles are
/// solid, and against a distance grid a link's clearance is the grid's distance at points covering
/// its surface to within 5 mm, less 5 mm.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct MeshModel {
    model: batchplan::MeshModel,
    /// The robot's joints, per configuration.
    dof: usize,
}

#[pymethods]
impl MeshModel {
    /// Loads the meshes of `robot`'s links: their collision geometry. Links without geometry are
    /// not checked. Raises `LoadError` naming a mesh that cannot be read.
    #[new]
    fn new(py: Python<'_>, robot: &Robot) -> PyResult<Self> {
        let model = py
            .detach(|| batchplan::MeshModel::try_new(&robot.0))
            .or_raise()?;
        Ok(Self {
            model,
            dof: robot.0.dof(),
        })
    }

    /// The clearances of each configuration, `q` `(items, dof)`, from the obstacles of
    /// `worlds[item_world[i]]` (`World`s) its links may not touch, and between its links: a tuple
    /// of `Clearance`, one per item. Runs on rayon's global thread pool, not on a device's
    /// threads.
    fn clearance<'py>(
        &self,
        py: Python<'py>,
        worlds: &Bound<'_, PyAny>,
        item_world: &Bound<'_, PyAny>,
        q: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let worlds = Vec::<batchplan::World>::from_py(worlds)?;
        let item_world = Vec::<batchplan::WorldId>::from_py(item_world)?;
        let q = field::rows(q, self.dof, "q")?;
        let clearances = py
            .detach(|| self.model.clearance(&worlds, &item_world, &q))
            .or_raise()?;
        PyTuple::new(py, clearances.into_iter().map(Clearance))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.model)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Clearance>()?;
    m.add_class::<MeshModel>()?;
    Ok(())
}
