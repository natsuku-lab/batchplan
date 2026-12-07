//! Demonstrations as LeRobot v3.0 datasets: the submodule `batchplan.lerobot`.

use std::path::PathBuf;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::OrRaise;
use crate::field::{Deferred, In, value_class};
use crate::robot::Robot;

value_class! {
    /// How `lerobot.export` writes a dataset.
    ExportOptions(batchplan_data::lerobot::ExportOptions) in "batchplan.lerobot" {
        /// `robot_type` in `meta/info.json`; the URDF robot name when `None`.
        robot_type: Option<String>,
        /// Frame data and episode metadata start a new file past this size, as LeRobot's own
        /// `data_files_size_in_mb`: 100.
        data_files_size_in_mb: usize,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }
    }
}

/// Writes `demos` (`datagen.Demonstration`s) of `robot` in `worlds` (the `World`s they name) as a
/// LeRobot v3.0 dataset under `root`, which must not already hold one. All demonstrations must
/// share a sample period that is a whole number of frames per second. It holds no camera images:
/// for those, replay the episodes in a simulator. `ExportOptions()` if not given.
#[pyfunction]
#[pyo3(signature = (root, robot, worlds, demos, options = None))]
fn export(
    py: Python<'_>,
    root: PathBuf,
    robot: &Robot,
    worlds: Deferred<'_, '_, In<Vec<batchplan::World>>>,
    demos: Deferred<'_, '_, In<Vec<batchplan_data::datagen::Demonstration>>>,
    options: Option<&ExportOptions>,
) -> PyResult<()> {
    let worlds = worlds.read()?;
    let demos = demos.read()?;
    let options = options.map(|o| o.0.clone()).unwrap_or_default();
    py.detach(|| batchplan_data::lerobot::export(root, &robot.0, &worlds.0, &demos.0, &options))
        .or_raise()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let lerobot = PyModule::new(m.py(), "lerobot")?;
    lerobot.add_class::<ExportOptions>()?;
    lerobot.add_function(wrap_pyfunction!(export, &lerobot)?)?;
    m.add_submodule(&lerobot)?;
    Ok(())
}
