//! One-shot planning for two seven-joint Franka Pandas on the xECBS table. By default the 50
//! crossing queries are ours. To use the published configurations, run
//! `scripts/fetch_two_arm_queries.sh` and pass `--queries data/xecbs/queries.json`.
//! JSON is an array of 50 objects with `start` and `goal` in radians (panda0 then panda1).
//!
//! cuArms Appendix B, Table VI, “Two Robots”: on an RTX Pro 6000, 100% solved, median first
//! plan 26 ms (scene roadmap construction of 2.9–16.5 s excluded), median summed L1 travel
//! 12.5 rad after 10 s of refinement. VAMP-MR RRT on a Core Ultra 9 285K: 98%, 0.2 ms,
//! 12.5 rad. https://cuarms.github.io/assets/paper/cuarms-appendix.pdf
//!
//! The 50/50 published queries solved here use our Panda spheres, open fingers and hand mounts
//! at −45° yaw on both wrists. The published mounts are at 0° on both wrists. Each elapsed time
//! covers a warmed, blocking plan call returning a replay-valid path, excluding independent replay.
//! All answers in a batch become available together. Cost is the median over solved queries.
//!
//!   cargo run --release --example two_arm_queries -- [--cpu] [--queries file.json]

#[path = "common/mod.rs"]
mod common;

use std::f32::consts::PI;
use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use batchplan::glam::{Quat, Vec3};
use batchplan::rng::Rng;
use batchplan::{
    Device, Hand, Obstacle, PlanOptions, PlanProblem, Pose, Robot, Timing, Trajectory, World,
    WorldId, Worlds,
};
use serde::Deserialize;

// xECBS has 50 independent start/goal queries per scene (cuArms Appendix B).
const QUERIES: usize = 50;
// cuArms Appendix D checks configurations at most 0.02 rad apart in each joint.
const REPLAY_STEP: f32 = 0.02;

fn scene() -> Result<(Robot, World)> {
    // The mounts and table dimensions in scalability-2/panda_two_circle.urdf.xacro. The first
    // arm faces -x, the second +x. Both stand on the top face of the 2 m square table.
    let bases = [
        Pose::new(Vec3::new(0.4, 0.0, 0.1), Quat::from_rotation_z(PI)),
        Pose::new(Vec3::new(-0.4, 0.0, 0.1), Quat::IDENTITY),
    ];
    let robot = common::two_pandas_at(bases, &["left_ee_link", "right_ee_link"])?;
    let table = Obstacle::cuboid(Vec3::new(0.0, 0.0, 0.05), Vec3::new(1.0, 1.0, 0.05));
    let mut world = World::new(vec![table]);
    world.add_always_touching(&robot);
    Ok((robot, world))
}

fn generated(cpu: &Device, worlds: &Worlds) -> Result<Vec<PlanProblem>> {
    let robot = cpu.robot();
    // Use the tasks example's reproducible sequence. The table centre divides the arms' sides.
    let mut rng = Rng::new(7);
    let mut endpoint = |side: f32| -> Result<Vec<f32>> {
        loop {
            let q = common::random_q(robot, &mut rng);
            if side * robot.ee_pose(&q, Hand(0)).position.x > 0.0
                && side * robot.ee_pose(&q, Hand(1)).position.x < 0.0
            {
                let c = cpu.clearance(worlds, &[WorldId(0)], &q, &[])?[0];
                if c.world >= 0.0 && c.self_collision >= 0.0 {
                    return Ok(q);
                }
            }
        }
    };
    (0..QUERIES)
        .map(|_| Ok(PlanProblem::new(endpoint(1.0)?, endpoint(-1.0)?)))
        .collect()
}

#[derive(Deserialize)]
struct Query {
    start: [f32; 14],
    goal: [f32; 14],
}

fn judge(cpu: &Device, worlds: &Worlds, path: &[f32]) -> Result<Option<f64>> {
    let robot = cpu.robot();
    let trajectory = Trajectory::time(robot, path, &Timing::default())?;
    // Timing enforces every joint's speed limit, so even the fastest joint moves at most one
    // replay step between samples. Evaluate the actual spline, including its exact ends.
    let speed = robot.max_velocity().iter().copied().fold(0.0, f32::max);
    let trace = trajectory.sample(speed / REPLAY_STEP)?;
    let ids = vec![WorldId(0); trace.len()];
    let clearances = cpu.clearance(worlds, &ids, &trace.positions, &[])?;
    if clearances
        .iter()
        .any(|c| c.self_collision < 0.0 || c.world < 0.0)
    {
        return Ok(None);
    }
    // The two arms have disjoint joints. Summing their L1 travel is the L1 sum over all columns.
    let distance = trace
        .positions
        .iter()
        .zip(trace.positions.iter().skip(robot.dof()))
        .map(|(&a, &b)| (f64::from(b) - f64::from(a)).abs())
        .sum();
    Ok(Some(distance))
}

fn median(sorted: &[f64]) -> f64 {
    (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) / 2.0
}

fn measure(
    device: &Device,
    worlds: &Worlds,
    judge_cpu: &Device,
    judge_worlds: &Worlds,
    problems: &[PlanProblem],
    options: &PlanOptions,
    batch: usize,
) -> Result<()> {
    // A straight path can skip optimization. Warm every group so detours exercise it too.
    for group in problems.chunks(batch) {
        batchplan::plan(device, worlds, group, options)?;
    }
    let mut times = Vec::new();
    let mut costs = Vec::new();
    for group in problems.chunks(batch) {
        let (ms, plans) = common::quickest(1, || batchplan::plan(device, worlds, group, options));
        let plans = plans?;
        for i in 0..group.len() {
            if let Ok(plan) = plans.at(i)
                && let Some(cost) = judge(judge_cpu, judge_worlds, plan.path)?
            {
                times.push(ms);
                costs.push(cost);
            }
        }
    }
    times.sort_by(f64::total_cmp);
    costs.sort_by(f64::total_cmp);
    let seeds = options.seeds;
    let solved = costs.len();
    let total = problems.len();
    if let Some(worst) = times.last() {
        println!(
            "| {seeds} | {batch} | {solved}/{total} | {:.3} | {worst:.3} | {:.2} |",
            median(&times),
            median(&costs)
        );
    } else {
        println!("| {seeds} | {batch} | 0/{total} | - | - | - |");
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut cpu = false;
    let mut file = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cpu" => cpu = true,
            "--queries" => {
                file = Some(PathBuf::from(
                    args.next().context("--queries needs a JSON file")?,
                ))
            }
            _ => bail!("unknown argument {arg}"),
        }
    }
    let (robot, world) = scene()?;
    let judge_cpu = Device::cpu(&robot)?;
    let judge_worlds = judge_cpu.upload(std::slice::from_ref(&world))?;
    let problems = if let Some(path) = &file {
        let rows: Vec<Query> = serde_json::from_reader(std::fs::File::open(path)?)?;
        ensure!(
            rows.len() == QUERIES,
            "expected {QUERIES} queries, got {}",
            rows.len()
        );
        // The file groups each arm's seven joints, the assembled robot numbers them breadth first.
        let joints: Vec<_> = [Hand(0), Hand(1)]
            .into_iter()
            .flat_map(|h| robot.hand_joints(h))
            .collect();
        let ordered = |arm_order: [f32; 14]| {
            let mut q = vec![0.0; robot.dof()];
            for (&j, value) in joints.iter().zip(arm_order) {
                q[j] = value;
            }
            q
        };
        rows.into_iter()
            .map(|q| PlanProblem::new(ordered(q.start), ordered(q.goal)))
            .collect()
    } else {
        generated(&judge_cpu, &judge_worlds)?
    };
    let device = if cpu {
        &judge_cpu
    } else {
        &common::gpu(&robot)?
    };
    device.warmup()?;
    let worlds = device.upload(&[world])?;
    let source = if file.is_some() {
        "file"
    } else {
        "seeded crossings"
    };
    println!("{} ({source})", device.name());
    println!("| opt seeds | queries/call | solved | median ms | worst ms | median rad |");
    println!("|---:|---:|---:|---:|---:|---:|");
    let defaults = PlanOptions::default();
    // Four optimization seeds match the two-arm carry measurement in the planning guide.
    for options in [
        defaults,
        PlanOptions {
            seeds: 4,
            ..defaults
        },
    ] {
        for batch in [1, problems.len()] {
            measure(
                device,
                &worlds,
                &judge_cpu,
                &judge_worlds,
                &problems,
                &options,
                batch,
            )?;
        }
    }
    Ok(())
}

#[test]
fn judge_rejects_a_crossing_and_sums_both_arms_travel() -> Result<()> {
    use batchplan::{Contact, RobotPart};

    let (robot, world) = scene()?;
    let cpu = Device::cpu(&robot)?;
    let worlds = cpu.upload(&[world])?;

    // A measured configuration where turning only the first shoulder sweeps through the other arm.
    let mid = vec![
        -0.4902215,
        2.418379,
        1.2529404,
        0.005752802,
        2.0687044,
        1.8664653,
        -0.7906265,
        -0.5082898,
        -0.11137295,
        1.71857,
        3.0663426,
        0.3799183,
        1.4319456,
        0.06526041,
    ];
    let mut start = mid.clone();
    let mut goal = mid.clone();
    start[0] -= 0.6;
    goal[0] += 0.6;
    let ends = cpu.clearance(
        &worlds,
        &[WorldId(0); 2],
        &[&start[..], &goal].concat(),
        &[],
    )?;
    assert!(
        ends.iter()
            .all(|c| c.world >= 0.0 && c.self_collision >= 0.0),
        "both ends of the shoulder sweep are free"
    );
    let contacts = cpu.contacts(&worlds, &[WorldId(0)], &mid, 0.0, &[])?;
    assert!(
        contacts[0]
            .iter()
            .any(|contact| matches!(contact, Contact::SelfCollision {
        parts: [RobotPart::Link(a), RobotPart::Link(b)], ..
    } if a.starts_with("left_") != b.starts_with("left_"))),
        "the arms meet midway: {contacts:?}"
    );
    // The spline is straight with three pinned control points at each end.
    let line = [&start[..], &start, &start, &mid, &goal, &goal, &goal].concat();
    assert!(
        judge(&cpu, &worlds, &line)?.is_none(),
        "replay must refuse the crossing"
    );

    // Binary fractions give exact wrist displacements. Travel out is 1/4 + 1/2 rad,
    // the second leg is 1/8 + 1/4. Four equal control points hold the turn for one full spline span.
    let home = robot.default_q();
    let wrist = |h| *robot.hand_joints(h).last().expect("a Panda has a wrist");
    let mut via = home.to_vec();
    via[wrist(Hand(0))] += 0.25;
    via[wrist(Hand(1))] -= 0.5;
    let mut back = via.clone();
    back[wrist(Hand(0))] += 0.125;
    back[wrist(Hand(1))] += 0.25;
    let bend = [
        home, home, home, &via, &via, &via, &via, &back, &back, &back,
    ]
    .concat();
    let cost = judge(&cpu, &worlds, &bend)?.expect("both wrist moves are clear");
    assert!(
        (cost - 1.125).abs() < 1e-5,
        "two arms travel 1.125 rad, got {cost}"
    );
    Ok(())
}
