//! The repository's robots and tabletop worlds, from the library's own fixtures
//! (`examples/common/` at the repository's root: one source, so numbers measured on them move
//! together), and the scenes of this crate's examples and tests.
#![expect(dead_code, reason = "each example and test uses part of it")]

use std::f32::consts::{FRAC_PI_2, PI};

use batchplan::rng::Rng;
use batchplan::{
    CollisionWeights, Contact, Device, Hand, HandConstraint, IkOptions, IkProblem, Obstacle,
    ObstacleId, PlanProblem, Pose, Robot, Shape, ToolPathStop, World, WorldId,
};
use batchplan_data::datagen::PickPlace;
use glam::{Quat, Vec3};

// The library's `mod.rs` includes its fixtures that plan under its own feature `plan`, which this
// crate has none of; batchplan always has it here, so they are included below as they are.
#[expect(
    unexpected_cfgs,
    reason = "the library's feature `plan` is not this crate's"
)]
#[path = "../../../examples/common/mod.rs"]
mod library;

pub use library::*;

include!("../../../examples/common/plan.rs");

/// A table with its top at z = 0, two tall boxes, and a small box to move across the table: the
/// world and the task. The small box is the world's last obstacle.
pub fn pick_place_scene(world: WorldId, rng: &mut Rng) -> (World, PickPlace) {
    let table = Obstacle::cuboid(Vec3::new(0.4, 0.0, -0.02), Vec3::new(0.7, 0.8, 0.02));
    let mut obstacles = vec![table];
    for side in [-1.0, 1.0] {
        obstacles.push(Obstacle::new(
            Shape::Cuboid {
                half_extents: Vec3::new(0.04, 0.04, 0.15),
            },
            Pose::new(
                Vec3::new(rng.range(0.6, 0.7), side * rng.range(0.3, 0.45), 0.15),
                Quat::from_rotation_z(rng.range(0.0, 3.0)),
            ),
        ));
    }
    let half = Vec3::new(
        rng.range(0.015, 0.03),
        rng.range(0.025, 0.04),
        rng.range(0.02, 0.04),
    );
    let spot = |rng: &mut Rng, side: f32| {
        Vec3::new(rng.range(0.35, 0.55), side * rng.range(0.1, 0.3), half.z)
    };
    let side = if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
    obstacles.push(Obstacle::new(
        Shape::Cuboid { half_extents: half },
        Pose::new(spot(rng, side), Quat::from_rotation_z(rng.range(-1.2, 1.2))),
    ));
    let place = Pose::new(
        spot(rng, -side),
        Quat::from_rotation_z(rng.range(-1.2, 1.2)),
    );
    let object = obstacles.len() - 1;
    (
        World::new(obstacles),
        PickPlace {
            world,
            object: ObstacleId(object),
            place,
            support: vec![ObstacleId(0)],
        },
    )
}
