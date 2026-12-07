//! The robot the crate's unit tests share.
#![cfg(test)]

use std::collections::HashMap;

#[cfg(feature = "plan")]
use crate::robot::Robot;
use crate::robot::{CollisionModel, RobotOptions};

/// The Panda's URDF.
pub(crate) const PANDA: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/assets/franka/franka_panda.urdf"
);

/// Both Panda fingers locked fully open.
pub(crate) fn panda_fingers() -> HashMap<String, f32> {
    HashMap::from(["panda_finger_joint1", "panda_finger_joint2"].map(|j| (j.to_string(), 0.04)))
}

/// The Panda as the examples hold it: its fingers locked fully open, with cuRobo's spheres.
pub(crate) fn panda_options() -> RobotOptions {
    let spheres = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/assets/franka/panda_collision.json"
    );
    RobotOptions {
        lock_joints: panda_fingers(),
        collision_model: Some(CollisionModel::load(spheres).expect("the Panda's spheres")),
        ..Default::default()
    }
}

/// The Panda with [`panda_options`].
#[cfg(feature = "plan")]
pub(crate) fn panda() -> Robot {
    Robot::load(PANDA, &panda_options()).expect("the Panda loads")
}
