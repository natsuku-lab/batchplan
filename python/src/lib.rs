//! Python bindings for batchplan: the `batchplan._native` module the `batchplan` package
//! re-exports. Each module here binds the library module of its name; `datagen`, `npy` and
//! `lerobot` bind those of the crate `batchplan-data`.

mod cached;
mod datagen;
mod device;
mod dynamics;
mod error;
mod field;
mod held;
mod ik;
mod join;
mod lerobot;
mod live;
mod meshes;
mod npy;
mod plan;
mod rest;
mod robot;
mod sdf;
mod surface;
mod task;
mod timing;
mod together;
mod tool_path;
mod world;

use pyo3::prelude::*;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.setattr("_field_hints", wrap_pyfunction!(field::_field_hints, m)?)?;
    error::register(m)?;
    m.add_class::<world::Pose>()?;
    m.add_class::<world::Screw>()?;
    m.add_class::<world::Bounds>()?;
    m.add_class::<world::Distance>()?;
    m.add_class::<world::Obstacle>()?;
    m.add_class::<world::Touch>()?;
    m.add_class::<world::SdfOptions>()?;
    m.add_class::<world::World>()?;
    m.add_class::<world::Body>()?;
    m.add_class::<robot::JointLimits>()?;
    m.add_class::<robot::SphereOptions>()?;
    m.add_class::<robot::CollisionModel>()?;
    m.add_class::<robot::Part>()?;
    m.add_class::<robot::Frame>()?;
    m.add_class::<robot::HandSphere>()?;
    m.add_class::<robot::GripperCalibration>()?;
    m.add_class::<robot::Gripper>()?;
    m.add_class::<robot::RobotOptions>()?;
    m.add_class::<robot::Robot>()?;
    m.add_class::<robot::HandReach>()?;
    m.add_class::<robot::Qualification>()?;
    m.add_class::<robot::SphereBudget>()?;
    m.add_class::<robot::LinkQualification>()?;
    m.add_class::<robot::IgnoredPair>()?;
    m.add_class::<robot::IgnoreReason>()?;
    m.add_class::<robot::PairMeshes>()?;
    m.add_class::<device::RobotPart>()?;
    m.add_class::<device::WorldPart>()?;
    m.add_class::<device::Contact>()?;
    m.add_class::<device::Device>()?;
    m.add_class::<device::Worlds>()?;
    m.add_class::<device::Evaluation>()?;
    ik::register(m)?;
    plan::register(m)?;
    timing::register(m)?;
    held::register(m)?;
    dynamics::register(m)?;
    tool_path::register(m)?;
    live::register(m)?;
    task::register(m)?;
    sdf::register(m)?;
    surface::register(m)?;
    rest::register(m)?;
    join::register(m)?;
    together::register(m)?;
    meshes::register(m)?;
    datagen::register(m)?;
    npy::register(m)?;
    lerobot::register(m)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
