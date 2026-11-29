//! Masses and torque limits.

use batchplan::glam::{Mat3, Vec3};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::OrRaise;
use crate::field::{Field, value_class};
use crate::world::Obstacle;

value_class! {
    /// How `Robot.load` keeps joint torques within their limits (`RobotOptions.torque`).
    TorqueOptions(batchplan::TorqueOptions) {
        /// Gravity's acceleration in the robot's frame, m/s²: `(0, 0, -9.81)` for a robot
        /// standing upright.
        gravity: Vec3,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

value_class! {
    /// A rigid body's mass and how it is spread, in a frame: `Held.payload`,
    /// `AttachedObject.inertial`, `Pick.payload`.
    Inertial(batchplan::Inertial) {
        /// Kilograms.
        mass: f32,
        /// Meters, in the frame.
        centre_of_mass: Vec3,
        /// About the centre of mass, in the frame's axes, kg m²: `(3, 3)`, symmetric.
        inertia: Mat3,
    }
    methods {
        /// `mass` kg at `centre_of_mass` (the frame's origin where not given), with `inertia`
        /// about it (none where not given: a point mass).
        #[new]
        #[pyo3(signature = (mass, centre_of_mass = None, inertia = None))]
        fn new(
            mass: f32,
            centre_of_mass: Option<&Bound<'_, PyAny>>,
            inertia: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            let centre = centre_of_mass.map(Vec3::from_py).transpose()?;
            Ok(Self(batchplan::Inertial {
                mass,
                centre_of_mass: centre.unwrap_or(Vec3::ZERO),
                inertia: inertia.map(Mat3::from_py).transpose()?.unwrap_or(Mat3::ZERO),
            }))
        }

        /// A solid of `mass` kg filling `shape` evenly, in the frame `shape` is given in.
        #[staticmethod]
        fn solid(mass: f32, shape: &Obstacle) -> PyResult<Self> {
            batchplan::Inertial::solid(mass, &shape.0).or_raise().map(Self)
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TorqueOptions>()?;
    m.add_class::<Inertial>()?;
    Ok(())
}
