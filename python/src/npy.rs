//! Demonstrations as plain NumPy arrays, one `.npy` file per field: the submodule
//! `batchplan.npy`.

use std::path::PathBuf;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde_json::{Map, Value};

use crate::error::OrRaise;
use crate::field::{Deferred, Field, In, value_class};
use crate::robot::Robot;

/// A JSON object: a read-only view of a dict out, any mapping `json.dumps` writes in.
impl Field for Map<String, Value> {
    crate::field::hints!(
        pyo3::type_hint_subscript!(
            pyo3::type_hint_identifier!("collections.abc", "Mapping"),
            String::OUTPUT_TYPE,
            pyo3::type_hint_identifier!("batchplan._types", "JsonValue")
        ),
        pyo3::type_hint_subscript!(
            pyo3::type_hint_identifier!("types", "MappingProxyType"),
            String::OUTPUT_TYPE,
            pyo3::type_hint_identifier!("batchplan._types", "JsonValue")
        )
    );

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let text = serde_json::to_string(self).map_err(|e| PyTypeError::new_err(e.to_string()))?;
        let dict = py.import("json")?.call_method1("loads", (text,))?;
        py.import("types")?
            .getattr("MappingProxyType")?
            .call1((dict,))
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = value.py();
        let dict = py.import("builtins")?.getattr("dict")?.call1((value,))?;
        let text: String = py
            .import("json")?
            .call_method1("dumps", (dict,))?
            .extract()?;
        serde_json::from_str(&text).map_err(|e| PyTypeError::new_err(e.to_string()))
    }
}

value_class! {
    /// How `npy.export` writes the arrays.
    ExportOptions(batchplan_data::npy::ExportOptions) in "batchplan.npy" {
        /// Extra entries merged into `meta.json`, e.g. generation parameters: any mapping JSON
        /// can hold.
        metadata: Map<String, Value>,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }
    }
}

/// Writes `demos` (`datagen.Demonstration`s) of `robot` in `worlds` (the `World`s they name)
/// under `root`, which must not already hold a dataset:
/// - `positions.npy`, `velocities.npy`: `(episodes, steps, dof)` float32, padded past each
///   episode's `length` with its final position and zero velocity;
/// - `gripper.npy`: `(episodes, steps, hands)` float32, each hand's gripper opening, padded with
///   its final value;
/// - `carried.npy` (int32, `(episodes,)`: the obstacle it moves, -1 if none) and
///   `carried_pose.npy`: `(episodes, steps, 7)` float32, that obstacle's position and quaternion
///   xyzw;
/// - `task.npy`, `length.npy`, `parent.npy` (-1 for nominal), `world.npy` (int32) and `kind.npy`
///   (uint8: 0 nominal, 1 recovery), `(episodes,)` each;
/// - `goal_pose.npy`: `(episodes, 7)` float32;
/// - `worlds.json` and `meta.json`.
///
/// All demonstrations must share one sample period. `ExportOptions()` if not given.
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
    py.detach(|| batchplan_data::npy::export(root, &robot.0, &worlds.0, &demos.0, &options))
        .or_raise()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let npy = PyModule::new(m.py(), "npy")?;
    npy.add_class::<ExportOptions>()?;
    npy.add_function(wrap_pyfunction!(export, &npy)?)?;
    m.add_submodule(&npy)?;
    Ok(())
}
