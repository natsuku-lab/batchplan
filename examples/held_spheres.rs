//! How spheres cover what a hand holds, and what covering or fitting it costs: a plate, a bowl, a
//! can and a capsule held by the Panda, within the default 5 mm with the default 64 spheres and
//! with 256 to spend, which do not cap them, and within 2 and 1 mm. For each, how many spheres it
//! takes and how far they reach past its side and past its ends.
//!
//! cargo run --release --example held_spheres

#[path = "common/mod.rs"]
mod common;

use std::time::Instant;

use anyhow::Result;
use batchplan::{Hand, Held, Obstacle, Pose, SphereOptions};
use glam::{Quat, Vec3};

fn main() -> Result<()> {
    let robot = common::panda()?;
    let q = robot.default_q().to_vec();
    let hand = robot.ee_pose(&q, Hand(0));
    let own = robot.spheres(&q).len();
    let round = |radius: f32, half: f32, capsule: bool| match capsule {
        true => Obstacle::Capsule {
            center: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            radius,
            half_length: half,
        },
        false => Obstacle::Cylinder {
            center: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            radius,
            half_height: half,
        },
    };
    let shapes = [
        ("a plate 13.9 cm across, 18 mm thick", 0.0695, 0.009, false),
        (
            "a bowl 11.2 cm across, 5.1 cm deep",
            0.05603,
            0.02537,
            false,
        ),
        ("a can 6.6 cm across, 12 cm tall", 0.033, 0.06, false),
        ("a capsule 4 cm across, 14 cm long", 0.02, 0.05, true),
    ];
    for (name, radius, half, capsule) in shapes {
        let options = [(64, 0.005), (256, 0.005), (64, 0.002), (64, 0.001)];
        for (budget, tolerance) in options {
            let held = Held {
                parts: vec![],
                carries: vec![],
                touch_links: vec![],
                also: vec![],
                hand: Hand(0),
                object: round(radius, half, capsule),
                grasp: Pose::IDENTITY,
                locked: Default::default(),
                spheres: SphereOptions {
                    budget: Some(budget),
                    tolerance,
                    ..Default::default()
                },
                payload: None,
            };
            let start = Instant::now();
            let holding = robot.attach(&held.attachment(&robot)?)?;
            let took = start.elapsed().as_secs_f64() * 1e3;
            let spheres = &holding.spheres(&q)[own..];
            // In the object's frame, which the grasp puts at the hand's.
            let (mut side, mut ends) = (f32::MIN, f32::MIN);
            for s in spheres {
                let c = hand.rotation.inverse() * (Vec3::new(s[0], s[1], s[2]) - hand.position);
                side = side.max(c.truncate().length() + s[3] - radius);
                let end = if capsule { half + radius } else { half };
                ends = ends.max(c.z.abs() + s[3] - end);
            }
            println!(
                "{name}, {budget} to spend, within {:.0} mm: {} spheres in {took:.2} ms, {:.1} mm past its side, {:.1} mm past its ends",
                tolerance * 1e3,
                spheres.len(),
                side * 1e3,
                ends * 1e3
            );
        }
    }
    Ok(())
}
