//! Times single servo steps of the Panda on a CPU device, each call timed on its own: a `Normal`
//! step without collision spheres and one with them, 30 steps into a 10 cm reach among a table
//! and two boxes none of the arm comes near, and the first `Slowing` step toward a wall. Prints
//! the best, the lower quartile and the median of `calls` calls of each (4000), at a damping
//! (0.05), on a device of `threads` threads (0, one per core, as `Device::cpu`): a step's collision
//! check is handed to the device's threads, which costs a device of one thread per core several
//! times what the step's own work does. `only` (`bare`, `spheres` or `slowing`) times one of them,
//! as for counting a step's instructions: the difference between two runs of different `calls`.
//!
//!   cargo run --release --example servo_step [-- damping [threads [calls [only]]]]

#[path = "common/mod.rs"]
mod common;

use std::time::Instant;

use batchplan::glam::Vec3;
use batchplan::{
    CollisionModel, Device, Hand, JointState, Obstacle, Pose, Robot, RobotOptions, ServoOptions,
    ServoStatus, World, WorldId, Worlds,
};

type Result<T> = std::result::Result<T, batchplan::Error>;

/// The best, lower quartile and median time of `calls` steps from `state` (microseconds).
fn timed(
    calls: usize,
    device: &Device,
    worlds: &Worlds,
    state: &JointState,
    target: Pose,
    o: &ServoOptions,
) -> Result<[f64; 3]> {
    let mut times = Vec::with_capacity(calls);
    for _ in 0..calls {
        let started = Instant::now();
        let step = batchplan::servo(device, worlds, WorldId(0), state, target, o)?;
        times.push(started.elapsed().as_secs_f64() * 1e6);
        drop(step);
    }
    times.sort_by(f64::total_cmp);
    Ok([times[0], times[calls / 4], times[calls / 2]])
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let damping = args.get(1).map_or(0.05, |d| d.parse().expect("a damping"));
    let threads = args
        .get(2)
        .map_or(0, |t| t.parse().expect("a number of threads"));
    let calls = args
        .get(3)
        .map_or(4000, |c| c.parse().expect("a number of calls"));
    let only = args.get(4).map(String::as_str);
    let timing = |case: &str| only.is_none_or(|only| only == case);
    let o = ServoOptions {
        damping,
        ..Default::default()
    };
    let bare = Robot::load(
        common::asset("franka/franka_panda.urdf"),
        &RobotOptions {
            collision_model: Some(CollisionModel::default()),
            ..common::panda_options()
        },
    )?;
    let panda = common::panda()?;
    let print = |what: &str, [best, quartile, median]: [f64; 3]| {
        println!(
            "{what:<18} best {best:6.2} us  lower quartile {quartile:6.2} us  median {median:6.2} us"
        );
    };
    for (kind, robot) in [("no spheres", &bare), ("spheres", &panda)] {
        let device = Device::cpu_threads(robot, threads)?;
        let start = JointState {
            position: robot.default_q().to_vec(),
            ..JointState::new(robot.dof())
        };
        let hand = robot.ee_pose(&start.position, Hand(0));
        let scene = World::new(vec![
            Obstacle::cuboid(Vec3::new(0.4, 0.0, -0.05), Vec3::new(0.5, 0.6, 0.02)),
            Obstacle::cuboid(Vec3::new(0.3, 0.5, 0.3), Vec3::splat(0.05)),
            Obstacle::cuboid(Vec3::new(0.3, -0.5, 0.3), Vec3::splat(0.05)),
        ]);
        let worlds = device.upload(&[scene])?;
        let target = Pose::new(hand.position + Vec3::new(0.0, 0.1, 0.0), hand.rotation);
        let mut state = start.clone();
        for _ in 0..30 {
            state = batchplan::servo(&device, &worlds, WorldId(0), &state, target, &o)?.state;
        }
        let status = batchplan::servo(&device, &worlds, WorldId(0), &state, target, &o)?.status;
        assert_eq!(
            status,
            ServoStatus::Normal,
            "a step in motion, nothing near"
        );
        if timing(if kind == "spheres" { "spheres" } else { "bare" }) {
            print(
                &format!("normal, {kind}"),
                timed(calls, &device, &worlds, &state, target, &o)?,
            );
        }
        if kind != "spheres" || !timing("slowing") {
            continue;
        }
        // Toward a wall 25 cm ahead of the hand: the first step that slows.
        let wall = Obstacle::cuboid(
            hand.position + Vec3::new(0.25, 0.0, 0.0),
            Vec3::new(0.01, 0.12, 0.12),
        );
        let walled = device.upload(&[World::new(vec![wall])])?;
        let toward = Pose::new(hand.position + Vec3::new(0.4, 0.0, 0.0), hand.rotation);
        let mut state = start;
        let slowing = loop {
            let step = batchplan::servo(&device, &walled, WorldId(0), &state, toward, &o)?;
            if matches!(step.status, ServoStatus::Slowing { .. }) {
                break state;
            }
            assert!(
                step.status == ServoStatus::Normal,
                "normal until it slows for the wall: {:?}",
                step.status
            );
            state = step.state;
        };
        print(
            &format!("slowing, {kind}"),
            timed(calls, &device, &walled, &slowing, toward, &o)?,
        );
    }
    Ok(())
}
