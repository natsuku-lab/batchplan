//! Several inward-facing Franka Pandas on a circle of radius 0.55 m. At this radius each Panda's
//! reach bound (`Robot::hand_reach`) includes the centre above the workpiece with the tool down.
//! These are our seeded instances. The published scenes and queries differ.
//!
//! `cargo run --release --example many_arms -- [--cpu] [--arms N] [--targets 10|40] [--seeds K]`
//!
//! Reach draws clear joint goals for all arms. Weld assigns targets in draw order to the nearest
//! base. Each arm waits during the other arms' serial moves. Each parallel round moves every
//! arm with a target left. `alone_s` is the longest time any arm accumulates in the serial
//! schedule. The composite plan can take different, faster paths, so this is not a lower bound.
//! Reach repeats the same endpoints with ten times the samples and a 10 s deadline.
//! First-plan times exclude the independent replay. Makespans use the robot's motion limits.
//! Each invocation is one trial. GPU build time covers device construction before warmup.
//!
//! On one RTX Pro 6000, cuArms solved 150/150 weld episodes in each row of
//! [Table II](https://cuarms.github.io/assets/paper/cuarms-paper.pdf).
//! First plan and refined makespan were 0.20 s and 5.64 s
//! (4 arms, 10 targets), 0.41 s and 16.56 s (4, 40), and 0.87 s and 14.87 s (8, 40).
//! Their makespans precede a 1.49–1.66× slowdown for execution. On one-shot queries, Two, Four and
//! Eight Robots solved 100%, 100% and 98% in 26, 52 and 130 ms, excluding roadmap construction
//! ([appendix Table VI](https://cuarms.github.io/assets/paper/cuarms-appendix.pdf)).

mod common;

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use batchplan::rng::Rng;
use batchplan::{
    CollisionModel, CollisionWeights, Contact, Device, Goal, Hand, IkOptions, Obstacle, Part,
    PlanFailure, PlanOptions, PlanProblem, Pose, Robot, RobotOptions, Timing, Trajectory, World,
    WorldId, Worlds,
};
use glam::{Quat, Vec3};

// The base radius puts the workpiece within every chain's reach bound, checked below.
const RADIUS: f32 = 0.55;
// Appendix B uses 50 queries with a one-minute limit and its validator steps by 0.02 rad.
const QUERIES: usize = 50;
const LIMIT: Duration = Duration::from_secs(60);
const STEP: f32 = 0.02;
// Throughput and device parity sample sizes of this benchmark.
const CONFIGS: usize = 100_000;
const PARITY: usize = 1_000;

fn base(arm: usize, count: usize) -> Pose {
    let angle = TAU * arm as f32 / count as f32;
    Pose::new(
        RADIUS * Vec3::new(angle.cos(), angle.sin(), 0.0),
        Quat::from_rotation_z(angle + PI),
    )
}

fn rig(count: usize) -> Result<Robot> {
    let one = common::panda_options();
    let parts: Vec<_> = (0..count)
        .map(|arm| Part {
            path: common::asset("franka/franka_panda.urdf").into(),
            prefix: format!("arm{arm}_"),
            base: base(arm, count),
        })
        .collect();
    let prefixed = |map: &HashMap<String, f32>| {
        parts
            .iter()
            .flat_map(|p| {
                map.iter()
                    .map(move |(j, v)| (format!("{}{j}", p.prefix), *v))
            })
            .collect()
    };
    let spheres = one
        .collision_model
        .as_ref()
        .expect("panda_options loads saved spheres");
    let models: Vec<_> = parts.iter().map(|p| (p.prefix.as_str(), spheres)).collect();
    let options = RobotOptions {
        ee_links: parts
            .iter()
            .map(|p| format!("{}ee_link", p.prefix))
            .collect(),
        default_q: prefixed(&one.default_q),
        lock_joints: prefixed(&one.lock_joints),
        collision_model: Some(CollisionModel::assemble(&models)),
        ..Default::default()
    };
    Ok(Robot::assemble(&parts, &options)?)
}

// A low circular workpiece, half the base radius, with the floor level with the bases.
fn scene() -> World {
    let radius = RADIUS / 2.0;
    let half_height = radius / 4.0;
    World::new(vec![
        Obstacle::cuboid(
            -Vec3::Z * half_height,
            Vec3::new(3.0 * RADIUS, 3.0 * RADIUS, half_height),
        ),
        Obstacle::cylinder(Vec3::Z * half_height, radius, half_height),
    ])
}

fn replay_hz(robot: &Robot) -> f32 {
    // The norm of the joint velocity limits bounds speed in composite configuration space.
    robot
        .max_velocity()
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt()
        / STEP
}

fn sample(robot: &Robot, trajectory: &Trajectory) -> Result<Vec<f32>> {
    Ok(trajectory.sample(replay_hz(robot))?.positions)
}

fn clear(device: &Device, worlds: &Worlds, q: &[f32]) -> Result<bool> {
    let items = vec![WorldId(0); q.len() / device.robot().dof()];
    Ok(device
        .clearance(worlds, &items, q, &[])?
        .iter()
        .all(|c| c.world >= 0.0 && c.self_collision >= 0.0))
}

/// Assemble each query endpoint one arm at a time. Rejection samples joint limits conditional
/// on the other arms' current configurations. The CPU draws the same endpoints for both devices.
fn endpoint(cpu: &Device, worlds: &Worlds, rng: &mut Rng) -> Result<Vec<f32>> {
    let robot = cpu.robot();
    let mut q = robot.default_q().to_vec();
    'arms: for arm in 0..robot.hands() {
        let chain = robot.hand_joints(Hand(arm));
        // Allow the same number of draws as a default planner search.
        for _ in 0..PlanOptions::default().max_samples {
            let draw = common::random_q(robot, rng);
            for &j in &chain {
                q[j] = draw[j];
            }
            if clear(cpu, worlds, &q)? {
                continue 'arms;
            }
        }
        anyhow::bail!("could not draw a clear query endpoint for arm {arm}");
    }
    Ok(q)
}

fn cost(samples: &[f32], robot: &Robot) -> f32 {
    let chains: Vec<_> = (0..robot.hands())
        .map(|arm| robot.hand_joints(Hand(arm)))
        .collect();
    let n = robot.dof();
    let steps = samples.chunks_exact(n).zip(samples[n..].chunks_exact(n));
    steps
        .map(|(a, b)| {
            chains
                .iter()
                .map(|chain| {
                    chain
                        .iter()
                        .map(|&j| (b[j] - a[j]).powi(2))
                        .sum::<f32>()
                        .sqrt()
                })
                .sum::<f32>()
        })
        .sum()
}

#[derive(Default)]
struct Failures {
    start_collides: usize,
    goal_collides: usize,
    goal_unreachable: usize,
    no_path: usize,
    no_spline: usize,
    out_of_time: usize,
}

impl Failures {
    fn record(&mut self, reason: &PlanFailure) {
        match reason {
            PlanFailure::StartCollides { .. } => self.start_collides += 1,
            PlanFailure::GoalCollides { .. } => self.goal_collides += 1,
            PlanFailure::GoalUnreachable { .. } => self.goal_unreachable += 1,
            PlanFailure::NoPath => self.no_path += 1,
            PlanFailure::NoSpline => self.no_spline += 1,
            PlanFailure::OutOfTime => self.out_of_time += 1,
        }
    }

    fn print(&self, arms: usize, run: &str) {
        println!(
            "failures {arms} {run} start_collides={} goal_collides={} goal_unreachable={} \
             no_path={} no_spline={} out_of_time={}",
            self.start_collides,
            self.goal_collides,
            self.goal_unreachable,
            self.no_path,
            self.no_spline,
            self.out_of_time
        );
    }
}

fn reach(device: &Device, worlds: &Worlds, cpu: &Device, reference: &Worlds) -> Result<()> {
    let mut rng = Rng::new(0);
    let mut queries = Vec::with_capacity(QUERIES);
    for _ in 0..QUERIES {
        queries.push(PlanProblem::new(
            endpoint(cpu, reference, &mut rng)?,
            endpoint(cpu, reference, &mut rng)?,
        ));
    }
    let samples = PlanOptions::default().max_samples;
    println!("reach arms max_samples budget_s solved late median_ms worst_ms median_cost_rad");
    for (max_samples, limit) in [(samples, LIMIT), (10 * samples, Duration::from_secs(10))] {
        let options = PlanOptions {
            time_budget: Some(limit),
            max_samples,
            ..Default::default()
        };
        let mut failures = Failures::default();
        let mut times = vec![];
        let mut costs = vec![];
        let mut late = 0;
        for p in &queries {
            let clock = Instant::now();
            let plans = batchplan::plan(device, worlds, std::slice::from_ref(p), &options)?;
            let elapsed = clock.elapsed();
            // Count late returns even when the planner also reports a failure.
            if elapsed > limit {
                late += 1;
            }
            match plans.at(0) {
                Err(reason) => failures.record(reason),
                Ok(planned) if elapsed <= limit => {
                    let t = Trajectory::time(device.robot(), planned.path, &Timing::default())?;
                    let states = sample(device.robot(), &t)?;
                    ensure!(
                        clear(cpu, reference, &states)?,
                        "Reach plan collided on replay"
                    );
                    times.push(elapsed.as_secs_f64() * 1e3);
                    costs.push(cost(&states, device.robot()));
                }
                Ok(_) => {}
            }
        }
        times.sort_by(f64::total_cmp);
        costs.sort_by(f32::total_cmp);
        let n = times.len();
        let arms = device.robot().hands();
        let budget = limit.as_secs();
        if n == 0 {
            println!("reach {arms} {max_samples} {budget} 0/{QUERIES} {late} - - -");
        } else {
            let (lo, hi) = ((n - 1) / 2, n / 2);
            println!(
                "reach {arms} {max_samples} {budget} {n}/{QUERIES} {late} {:.3} {:.3} {:.3}",
                (times[lo] + times[hi]) / 2.0,
                times[n - 1],
                (costs[lo] + costs[hi]) / 2.0
            );
        }
        failures.print(arms, &format!("reach_{max_samples}"));
    }
    Ok(())
}

fn targets(robot: &Robot, count: usize, seed: u64) -> Vec<Vec<Pose>> {
    let mut rng = Rng::new(seed);
    let mut queues = vec![vec![]; robot.hands()];
    for _ in 0..count {
        let angle = rng.range(0.0, TAU);
        // Tool centres lie on a ring over the workpiece's rim, one open finger span above it.
        let at = Vec3::new(
            RADIUS / 2.0 * angle.cos(),
            RADIUS / 2.0 * angle.sin(),
            RADIUS / 4.0 + 0.08,
        );
        let arm = (0..queues.len())
            .min_by(|&a, &b| {
                let distance = |arm| base(arm, robot.hands()).position.distance_squared(at);
                distance(a).total_cmp(&distance(b))
            })
            .expect("the rig has hands");
        queues[arm].push(Pose::new(
            at,
            base(arm, robot.hands()).rotation * Quat::from_rotation_x(PI),
        ));
    }
    queues
}

struct Weld {
    stopped: Option<PlanFailure>,
    reached: usize,
    planning: Duration,
    makespan: f32,
    per_arm: Vec<f32>,
}

fn weld(
    device: &Device,
    worlds: &Worlds,
    cpu: &Device,
    reference: &Worlds,
    queues: &[Vec<Pose>],
    simultaneous: bool,
) -> Result<Weld> {
    let robot = device.robot();
    let mut start = robot.default_q().to_vec();
    let mut result = Weld {
        stopped: None,
        reached: 0,
        planning: Duration::ZERO,
        makespan: 0.0,
        per_arm: vec![0.0; queues.len()],
    };
    let rounds = queues.iter().map(Vec::len).max().unwrap_or(0);
    for round in 0..rounds {
        let goals: Vec<_> = queues.iter().map(|q| q.get(round).copied()).collect();
        let groups = if simultaneous { 1 } else { goals.len() };
        for arm in 0..groups {
            let clock = Instant::now();
            let (problem, visiting) = if simultaneous {
                (
                    PlanProblem::new(start.as_slice(), Goal::Poses(goals.clone())),
                    goals.iter().flatten().count(),
                )
            } else {
                let Some(target) = goals[arm] else { continue };
                let chain = robot.hand_joints(Hand(arm));
                let hold: Vec<_> = (0..robot.dof()).filter(|j| !chain.contains(j)).collect();
                let mut wanted = vec![None; queues.len()];
                wanted[arm] = Some(target);
                (
                    PlanProblem {
                        hold,
                        ..PlanProblem::new(start.as_slice(), Goal::Poses(wanted))
                    },
                    1,
                )
            };
            let paths = batchplan::plan(device, worlds, &[problem], &PlanOptions::default())?;
            let planned = match paths.at(0) {
                Ok(planned) => planned,
                Err(reason) => {
                    result.stopped = Some(reason.clone());
                    return Ok(result);
                }
            };
            let t = Trajectory::time(robot, planned.path, &Timing::default())?;
            result.planning += clock.elapsed();
            ensure!(
                clear(cpu, reference, &sample(robot, &t)?)?,
                "weld plan collided on replay"
            );
            start = t.end();
            result.reached += visiting;
            result.makespan += t.duration();
            if !simultaneous {
                result.per_arm[arm] += t.duration();
            }
        }
    }
    Ok(result)
}

fn measure(arms: usize, target_count: usize, seeds: u64, on_cpu: bool) -> Result<bool> {
    let clock = Instant::now();
    let robot = rig(arms)?;
    let load = clock.elapsed().as_secs_f64() * 1e3;
    let cpu = Device::cpu(&robot)?;
    let scene = scene();
    let reference = cpu.upload(std::slice::from_ref(&scene))?;
    ensure!(
        clear(&cpu, &reference, robot.default_q())?,
        "the ready configuration collides"
    );
    for arm in 0..arms {
        let target = Pose::new(
            Vec3::Z * (RADIUS / 4.0 + 0.08),
            base(arm, arms).rotation * Quat::from_rotation_x(PI),
        );
        let reach = robot
            .hand_reach(Hand(arm))
            .expect("the Panda has a revolute chain");
        assert!(
            !reach.excludes(target, &IkOptions::default()),
            "the workpiece centre must be inside each reach bound"
        );
    }
    // A finite radius larger than the cell lists every checked pair of links once.
    let contacts = cpu.contacts(&reference, &[WorldId(0)], robot.default_q(), f32::MAX, &[])?;
    let pairs = contacts[0]
        .iter()
        .filter(|c| matches!(c, Contact::SelfCollision { .. }))
        .count();
    let spheres = robot.spheres(robot.default_q()).len();
    println!("robot arms load_ms spheres pairs joints");
    println!("robot {arms} {load:.3} {spheres} {pairs} {}", robot.dof());

    let clock = Instant::now();
    let gpu;
    let device = if on_cpu {
        &cpu
    } else {
        gpu = common::gpu(&robot)?;
        &gpu
    };
    let build = if on_cpu {
        "-".to_string()
    } else {
        format!("{:.3}", clock.elapsed().as_secs_f64() * 1e3)
    };
    println!(
        "device {} | arms {arms} | first_build_ms {build}",
        device.name()
    );

    let worlds = device.upload(&[scene])?;
    device.warmup()?;
    let mut rng = Rng::new(1); // A separate stream from Reach.
    let q: Vec<_> = (0..CONFIGS)
        .flat_map(|_| common::random_q(&robot, &mut rng))
        .collect();
    let items = vec![WorldId(0); CONFIGS];
    if !on_cpu {
        let states = &q[..PARITY * robot.dof()];
        let a = cpu.clearance(&reference, &items[..PARITY], states, &[])?;
        let b = device.clearance(&worlds, &items[..PARITY], states, &[])?;
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            for (x, y) in [(a.world, b.world), (a.self_collision, b.self_collision)] {
                // The GPU parity tests compare sphere gaps to 0.1 mm.
                assert!(
                    (x - y).abs() < 1e-4,
                    "clearance of configuration {i}: CPU {x} GPU {y}"
                );
            }
        }
    }
    let (ms, evaluation) = common::quickest(1, || {
        device.evaluate(&worlds, &items, &q, &CollisionWeights::default())
    });
    evaluation?;
    println!("evaluate {arms} {CONFIGS} {ms:.3} ms");
    reach(device, &worlds, &cpu, &reference)?;
    println!(
        "weld arms targets seed serial_reached parallel_reached serial_plan_s parallel_plan_s serial_s parallel_s alone_s"
    );
    let mut ordered = true;
    let mut serial_failures = Failures::default();
    let mut parallel_failures = Failures::default();
    for seed in 0..seeds {
        let queues = targets(&robot, target_count, seed);
        let serial = weld(
            device, &worlds, &cpu, &reference, &queues, /* simultaneous */ false,
        )?;
        let parallel = weld(
            device, &worlds, &cpu, &reference, &queues, /* simultaneous */ true,
        )?;
        if let Some(reason) = &serial.stopped {
            serial_failures.record(reason);
        }
        if let Some(reason) = &parallel.stopped {
            parallel_failures.record(reason);
        }
        let alone = serial.per_arm.iter().copied().fold(0.0, f32::max);
        let full = |result: &Weld, seconds: f64| {
            if result.reached == target_count {
                format!("{seconds:.3}")
            } else {
                "-".into()
            }
        };
        println!(
            "weld {arms} {target_count} {seed} {} {} {} {} {} {} {}",
            serial.reached,
            parallel.reached,
            full(&serial, serial.planning.as_secs_f64()),
            full(&parallel, parallel.planning.as_secs_f64()),
            full(&serial, f64::from(serial.makespan)),
            full(&parallel, f64::from(parallel.makespan)),
            full(&serial, f64::from(alone))
        );
        if serial.reached == target_count
            && parallel.reached == target_count
            && parallel.makespan > serial.makespan
        {
            println!("order failed at {arms} arms, {target_count} targets, seed {seed}");
            ordered = false;
        }
    }
    serial_failures.print(arms, "weld_serial");
    parallel_failures.print(arms, "weld_parallel");
    Ok(ordered)
}

fn main() -> Result<()> {
    let mut arms = vec![2, 4, 8]; // Published comparison sizes, including the two-arm baseline.
    let mut count = 10; // The smaller of the two published target counts.
    let mut seeds = 1; // One reproducible weld episode per row unless more are requested.
    let mut cpu = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| anyhow::anyhow!("{arg} takes a value"))
        };
        match arg.as_str() {
            "--cpu" => cpu = true,
            "--arms" => arms = vec![value()?.parse()?],
            "--targets" => count = value()?.parse()?,
            "--seeds" => seeds = value()?.parse()?,
            _ => anyhow::bail!("unknown argument {arg}"),
        }
    }
    ensure!(
        arms.iter().all(|a| (2..=8).contains(a)) && matches!(count, 10 | 40) && seeds > 0,
        "expected 2 to 8 arms, 10 or 40 targets, and at least one seed"
    );
    let mut ordered = true;
    for n in arms {
        match measure(n, count, seeds, cpu) {
            Ok(order) => ordered &= order,
            Err(error)
                if matches!(
                    error.downcast_ref::<batchplan::Error>(),
                    Some(batchplan::Error::Gpu(_))
                ) =>
            {
                println!("error {n} {error:#}");
            }
            Err(error) => return Err(error),
        }
    }
    ensure!(ordered, "a completed schedule violated parallel <= serial");
    Ok(())
}

#[cfg(test)]
mod tests {
    use batchplan::{IkProblem, JointState, RobotPart};

    use super::*;

    #[test]
    fn four_arms_cross_the_middle() -> Result<()> {
        let robot = rig(4)?;
        let device = Device::cpu(&robot)?;
        let worlds = device.upload(&[scene()])?;
        let chains: Vec<_> = (0..robot.hands())
            .map(|arm| robot.hand_joints(Hand(arm)))
            .collect();
        let start = robot.default_q().to_vec();
        // Recorded from seeded joint-limit draws with each hand on the far side of the centre.
        // The fixture keeps the four poses that expose the collision in the independent merge.
        let recorded = [
            [
                0.40142107,
                0.3629744,
                -0.32022166,
                -2.3878336,
                2.4070728,
                1.3067571,
                -0.6477604,
            ],
            [
                -2.2894752,
                -0.58284473,
                1.684313,
                -0.90497184,
                1.4302952,
                1.4127938,
                2.0238092,
            ],
            [
                -2.3337893,
                -0.048732996,
                2.4903672,
                -2.5831501,
                -2.8184755,
                1.4310714,
                -1.7060189,
            ],
            [
                -1.2703395,
                -0.0045747757,
                1.2647307,
                -1.9726702,
                2.3068779,
                2.0386147,
                -0.89477015,
            ],
        ];
        let mut q = start.clone();
        for (chain, angles) in chains.iter().zip(recorded) {
            for (&j, angle) in chain.iter().zip(angles) {
                q[j] = angle;
            }
        }
        let targets = (0..robot.hands())
            .map(|arm| Some(robot.ee_pose(&q, Hand(arm))))
            .collect();
        // A seed rounded to centiradians selects the measured IK branches for both schedules.
        let seed: Vec<_> = q.iter().map(|v| (v * 100.0).round() / 100.0).collect();
        let ik = IkProblem {
            targets,
            seed: Some(seed.clone()),
            ..IkProblem::new(Pose::IDENTITY)
        };
        let solved = batchplan::solve_ik(&device, &worlds, &[ik], &IkOptions::default())?;
        let goal = solved
            .at(0)
            .expect("the recorded poses have a clear joint goal")
            .nearest(&seed);
        for arm in 0..chains.len() {
            let radial = base(arm, chains.len()).position;
            assert!(
                robot.ee_pose(&start, Hand(arm)).position.dot(radial) > 0.0
                    && robot.ee_pose(goal, Hand(arm)).position.dot(radial) < 0.0,
                "hand {arm} must pass to the far side"
            );
        }
        let mut motions = vec![];
        for chain in &chains {
            let mut end = start.clone();
            for &j in chain {
                end[j] = goal[j];
            }
            let p = PlanProblem {
                hold: (0..robot.dof()).filter(|j| !chain.contains(j)).collect(),
                ..PlanProblem::new(start.as_slice(), end)
            };
            let plans = batchplan::plan(&device, &worlds, &[p], &PlanOptions::default())?;
            let path = plans
                .at(0)
                .expect("each arm clears the three parked at their starts")
                .path;
            let t = Trajectory::time(&robot, path, &Timing::default())?;
            assert!(
                clear(&device, &worlds, &sample(&robot, &t)?)?,
                "each separate plan replays clear"
            );
            motions.push(t);
        }
        // Merge at equal fractions of each arm's duration, keeping its own path.
        let duration = motions.iter().map(Trajectory::duration).fold(0.0, f32::max);
        let steps = (duration * replay_hz(&robot)).ceil() as usize;
        let mut merged = vec![];
        let mut state = JointState::new(robot.dof());
        for k in 0..=steps {
            let mut q = start.clone();
            for (t, chain) in motions.iter().zip(&chains) {
                t.at(t.duration() * k as f32 / steps as f32, &mut state);
                for &j in chain {
                    q[j] = state.position[j];
                }
            }
            merged.extend(q);
        }
        let hits = device.contacts(&worlds, &vec![WorldId(0); steps + 1], &merged, 0.0, &[])?;
        let between_arms = |contact: &Contact| {
            matches!(contact, Contact::SelfCollision {
                parts: [RobotPart::Link(a), RobotPart::Link(b)], ..
            } if a.split('_').next() != b.split('_').next())
        };
        assert!(
            hits.iter().flatten().any(between_arms),
            "the independent moves must collide between arms"
        );
        let p = PlanProblem::new(start.as_slice(), goal);
        let plans = batchplan::plan(&device, &worlds, &[p], &PlanOptions::default())?;
        let path = plans
            .at(0)
            .expect("one composite plan crosses the middle")
            .path;
        let combined = Trajectory::time(&robot, path, &Timing::default())?;
        let states = sample(&robot, &combined)?;
        assert!(
            clear(&device, &worlds, &states)?,
            "the composite crossing must replay clear"
        );
        Ok(())
    }
}
