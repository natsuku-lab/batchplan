//! How long timing takes and how long the trajectories it gives last, on the Panda, by kind of
//! path: paths planned from rest, paths replanned from halfway along them while moving, and the
//! hand's straight moves; then the planned motions stopped a quarter of the way along
//! (`Trajectory::stop`). Timing runs on the calling thread; each kind is timed five times and the
//! fastest pass kept. With `--torque`, the Panda keeps its joints' torque limits
//! (`RobotOptions::torque`), and with `--payload KG` too, every path is timed carrying a block of
//! that many kilograms 6 cm out from the palm.
//!
//!   cargo run --release --example timing [-- --torque] [-- --payload 3]

#[path = "common/mod.rs"]
mod common;

use std::time::Instant;

use anyhow::{Context, Result};
use batchplan::glam::{Quat, Vec3};
use batchplan::rng::Rng;
use batchplan::{
    Device, Error, Hand, Held, Inertial, JointState, Obstacle, PlanOptions, PlanProblem, Pose,
    Robot, StartMotion, Timing, ToolPath, ToolPathOptions, TorqueOptions, Trajectory, World,
    WorldId,
};

/// Passes over each kind, the fastest kept.
const PASSES: usize = 5;

/// The trajectories' mean duration (s), the fastest pass's time per path (µs), and how many paths
/// no timing keeps within the limits (`Error::Unsafe`, as a payload's torques may), which the mean
/// leaves out.
fn timed(
    paths: &[Vec<f32>],
    mut time: impl FnMut(usize, &[f32]) -> batchplan::error::Result<Trajectory>,
) -> Result<(f64, f64, usize)> {
    let (mut fastest, mut total, mut refused) = (f64::INFINITY, 0.0, 0);
    for _ in 0..PASSES {
        let start = Instant::now();
        (total, refused) = (0.0, 0);
        for (i, path) in paths.iter().enumerate() {
            match time(i, path) {
                Ok(trajectory) => total += f64::from(trajectory.duration()),
                Err(Error::Unsafe(_)) => refused += 1,
                Err(other) => return Err(other.into()),
            }
        }
        fastest = fastest.min(start.elapsed().as_secs_f64());
    }
    let count = paths.len() as f64;
    let timed = (paths.len() - refused).max(1) as f64;
    Ok((total / timed, 1e6 * fastest / count, refused))
}

/// What a row adds where paths were refused.
fn note(refused: usize) -> String {
    match refused {
        0 => String::new(),
        k => format!("  ({k} refused)"),
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let payload: Option<f32> = match args.iter().position(|a| a == "--payload") {
        Some(k) => Some(
            args.get(k + 1)
                .context("--payload needs kilograms")?
                .parse()?,
        ),
        None => None,
    };
    let mut options = common::panda_options();
    if payload.is_some() || args.iter().any(|a| a == "--torque") {
        options.torque = Some(TorqueOptions::default());
    }
    let planner = Robot::load(common::asset("franka/franka_panda.urdf"), &options)?;
    // What times every path: the Panda, or the Panda holding the block.
    let robot: Robot = match payload {
        None => planner.clone(),
        Some(mass) => {
            let object = Obstacle::cuboid(Vec3::ZERO, Vec3::new(0.04, 0.04, 0.06));
            let held = Held {
                hand: Hand(0),
                grasp: Pose::new(Vec3::new(0.0, 0.0, -0.06), Quat::IDENTITY),
                payload: Some(Inertial::solid(mass, &object)?),
                object,
                also: vec![],
                touch_links: vec![],
                locked: Default::default(),
                spheres: Default::default(),
                parts: vec![],
                carries: vec![],
            };
            planner.attach(&held.attachment(&planner)?)?
        }
    };
    let n = robot.dof();
    let device = Device::cpu(&planner)?;
    let worlds = device.upload(&[World::default()])?;
    let mut rng = Rng::new(7);
    let mut random = || common::random_q(&robot, &mut rng);
    let problems: Vec<PlanProblem> = (0..512)
        .map(|_| PlanProblem::new(random(), random()))
        .collect();
    let plans = batchplan::plan(&device, &worlds, &problems, &PlanOptions::default())?;
    let planned: Vec<Vec<f32>> = plans
        .iter()
        .flatten()
        .map(|each| each.path.to_vec())
        .collect();

    // Halfway along the first 64, moving, replanned to a new goal.
    let mut state = JointState::new(n);
    let mut moving = vec![];
    let mut motions = vec![];
    for path in planned.iter().take(64) {
        let Ok(trajectory) = Trajectory::time(&robot, path, &Timing::default()) else {
            continue;
        };
        trajectory.at(0.5 * trajectory.duration(), &mut state);
        let motion = StartMotion {
            velocity: state.velocity.clone(),
            acceleration: state.acceleration.clone(),
        };
        let problem = PlanProblem {
            start_motion: Some(motion.clone()),
            ..PlanProblem::new(state.position.clone(), random())
        };
        let replanned = batchplan::plan(&device, &worlds, &[problem], &PlanOptions::default())?;
        if let Ok(found) = replanned.at(0) {
            moving.push(found.path.to_vec());
            motions.push(motion);
        }
    }

    // Straight moves of the hand from the planned paths' ends: 5 to 20 cm in random directions.
    let mut rng = Rng::new(8);
    let moves: Vec<ToolPath> = planned
        .iter()
        .take(128)
        .map(|p| {
            let start = p[p.len() - n..].to_vec();
            let pose = robot.ee_pose(&start, Hand(0));
            let direction = Vec3::new(
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            );
            let to = pose.position + direction.normalize() * rng.range(0.05, 0.2);
            ToolPath {
                world: WorldId(0),
                start,
                hand: Hand(0),
                waypoints: vec![Pose::new(to, pose.rotation)],
                hold: vec![],
                holding: vec![],
                also: vec![],
                tool_offset: None,
                tolerance: None,
            }
        })
        .collect();
    let followed = batchplan::follow(&device, &worlds, &moves, &ToolPathOptions::default())?;
    let straight: Vec<Vec<f32>> = followed
        .into_iter()
        .filter(|f| f.path.len() / n >= 7)
        .map(|f| f.path)
        .collect();

    let rest = |_: usize, p: &[f32]| Trajectory::time(&robot, p, &Timing::default());
    println!(
        "{:<34}{:>8}{:>14}{:>12}",
        "", "paths", "duration s", "µs each"
    );
    for (kind, paths) in [
        ("planned from rest", &planned),
        ("straight moves of the hand", &straight),
    ] {
        let (duration, cost, refused) = timed(paths, rest)?;
        println!(
            "{kind:<34}{:>8}{duration:>14.4}{cost:>12.1}{}",
            paths.len(),
            note(refused)
        );
    }
    let (duration, cost, refused) = timed(&moving, |i, p| {
        Trajectory::time(
            &robot,
            p,
            &Timing {
                start: Some(motions[i].clone()),
                ..Timing::default()
            },
        )
    })?;
    println!(
        "{:<34}{:>8}{duration:>14.4}{cost:>12.1}{}",
        "replanned while moving",
        moving.len(),
        note(refused)
    );
    // Stops: how long each takes to come to rest, and to find. Those refused are left out.
    let trajectories: Vec<Trajectory> = planned
        .iter()
        .filter_map(|p| Trajectory::time(&robot, p, &Timing::default()).ok())
        .collect();
    let (mut fastest, mut total, mut stopped) = (f64::INFINITY, 0.0, 0);
    for _ in 0..PASSES {
        let start = Instant::now();
        (total, stopped) = (0.0, 0);
        for trajectory in &trajectories {
            if let Ok(stop) = trajectory.stop(&robot, 0.25 * trajectory.duration()) {
                total += f64::from(stop.duration());
                stopped += 1;
            }
        }
        fastest = fastest.min(start.elapsed().as_secs_f64());
    }
    println!(
        "{:<34}{stopped:>8}{:>14.4}{:>12.1}",
        "stopped a quarter of the way",
        total / f64::from(stopped.max(1)),
        1e6 * fastest / trajectories.len() as f64
    );
    Ok(())
}
