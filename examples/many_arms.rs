//! Several inward-facing Franka Pandas on a circle of radius 0.55 m. At this radius each Panda's
//! reach bound (`Robot::hand_reach`) includes the centre above the workpiece with the tool down.
//! These are our seeded instances. The published scenes and queries differ.
//!
//! `cargo run --release --example many_arms -- [--cpu] [--arms N] [--targets 10|40] [--seeds K]`
//!
//! Reach draws clear joint goals for all arms and sums absolute joint travel on replay. The same
//! endpoints run again with ten times the samples and a 10 s deadline. Weld assigns targets in
//! draw order to the nearest base. Each visit starts and ends at the checked ready configuration.
//! Both schedules use the same individual joint goals from CPU IK, prepared outside their timers.
//! Serial visits one target at a time. Parallel greedily adds each arm's next target in arm order
//! if the combined goal is clear, and holds all waiting joints throughout the round trip.
//! A time-coordinated planner could overlap withdrawals and approaches across these round barriers.
//! `alone_s` is the longest time any arm accumulates in the serial schedule. The composite plan
//! can take different, faster paths, so this is not a lower bound.
//! First-plan times exclude the independent replay. Makespans use the robot's motion limits.
//! Each invocation is one trial. GPU build time covers device construction before warmup.
//!
//! On one RTX Pro 6000, cuArms solved 150/150 weld episodes in each row of
//! [Table II](https://cuarms.github.io/assets/paper/cuarms-paper.pdf).
//! First plan and refined makespan were 0.20 s and 5.64 s
//! (4 arms, 10 targets), 0.41 s and 16.56 s (4, 40), and 0.87 s and 14.87 s (8, 40).
//! On one-shot queries, Two, Four and Eight Robots solved 100%, 100% and 98% in 26, 52 and 130 ms,
//! excluding roadmap construction
//! ([appendix Table VI](https://cuarms.github.io/assets/paper/cuarms-appendix.pdf)).
//!
//! Reach on 50 joint-goal queries per rig at the default sample budget. Times are first-plan
//! milliseconds for successful queries on warmed devices, taking the median of six run
//! medians. Every query has a replayed solution. The cuArms scenes differ.
//!
//! | Arms | Solved | Ryzen AI Max+ 395 CPU | Radeon 8060S | M4 Pro CPU | Metal | cuArms RTX |
//! |---:|---:|---:|---:|---:|---:|---:|
//! | 2 | 50/50 | 0.08 | 0.08 | 0.08 | 0.09 | 26 |
//! | 4 | 50/50 | 3.31 | 3.32 | 4.48 | 4.39 | 52 |
//! | 8 | 50/50 | 68.07 | 69.16 | 95.87 | 96.10 | 130 |

mod common;

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use batchplan::rng::Rng;
use batchplan::{
    CollisionModel, CollisionWeights, Contact, Device, Hand, IkOptions, IkProblem, Obstacle, Part,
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
    assemble(
        count,
        (0..count).map(|arm| format!("arm{arm}_ee_link")).collect(),
    )
}

fn assemble(count: usize, ee_links: Vec<String>) -> Result<Robot> {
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
        ee_links,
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
                    costs.push(common::joint_travel(&states, device.robot().dof()));
                }
                Ok(_) => {}
            }
        }
        times.sort_by(f64::total_cmp);
        costs.sort_by(f64::total_cmp);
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

/// Resolve the fixture once with all other arms withdrawn. Both schedules plan to these same
/// configurations, so the goal screened for a conflict is the goal the planner receives.
fn weld_goals(cpu: &Device, worlds: &Worlds, queues: &[Vec<Pose>]) -> Result<Vec<Vec<Vec<f32>>>> {
    let robot = cpu.robot();
    let mut problems = vec![];
    for (arm, queue) in queues.iter().enumerate() {
        for &target in queue {
            let mut wanted = vec![None; queues.len()];
            wanted[arm] = Some(target);
            problems.push(IkProblem {
                targets: wanted,
                ..IkProblem::new(target)
            });
        }
    }
    let solutions = batchplan::solve_ik(cpu, worlds, &problems, &IkOptions::default())?;
    let mut goals = vec![vec![]; queues.len()];
    let mut i = 0;
    for (arm, queue) in queues.iter().enumerate() {
        for (visit, _) in queue.iter().enumerate() {
            let solved = solutions.at(i).ok_or_else(|| {
                anyhow::anyhow!(
                    "no clear weld IK for arm {arm}, visit {visit}, with others withdrawn"
                )
            })?;
            goals[arm].push(solved.nearest(robot.default_q()).to_vec());
            i += 1;
        }
    }
    Ok(goals)
}

#[derive(Default)]
struct Weld {
    stopped: Option<PlanFailure>,
    reached: usize,
    rounds: usize,
    deferred: usize,
    planning: Duration,
    makespan: f32,
    per_arm: Vec<f32>,
}

fn weld(
    device: &Device,
    worlds: &Worlds,
    cpu: &Device,
    reference: &Worlds,
    goals: &[Vec<Vec<f32>>],
    simultaneous: bool,
) -> Result<Weld> {
    let robot = device.robot();
    let withdrawn = robot.default_q();
    let chains: Vec<_> = (0..goals.len())
        .map(|a| robot.hand_joints(Hand(a)))
        .collect();
    let mut start = withdrawn.to_vec();
    let mut next = vec![0; goals.len()];
    let mut result = Weld {
        per_arm: vec![0.0; goals.len()],
        ..Default::default()
    };
    while next.iter().zip(goals).any(|(&n, queue)| n < queue.len()) {
        let clock = Instant::now();
        let mut goal = withdrawn.to_vec();
        let mut active = vec![];
        for (arm, queue) in goals.iter().enumerate() {
            let Some(target) = queue.get(next[arm]) else {
                continue;
            };
            let mut candidate = goal.clone();
            for &j in &chains[arm] {
                candidate[j] = target[j];
            }
            if clear(cpu, reference, &candidate)? {
                goal = candidate;
                active.push(arm);
                if !simultaneous {
                    break;
                }
            } else {
                result.deferred += 1;
                ensure!(
                    !active.is_empty(),
                    "arm {arm}'s individual weld goal collides"
                );
            }
        }
        let hold: Vec<_> = chains
            .iter()
            .enumerate()
            .filter(|(arm, _)| !active.contains(arm))
            .flat_map(|(_, chain)| chain.iter().copied())
            .collect();
        result.planning += clock.elapsed();
        for destination in [goal.as_slice(), withdrawn] {
            let clock = Instant::now();
            let problem = PlanProblem {
                hold: hold.clone(),
                ..PlanProblem::new(start.as_slice(), destination)
            };
            let paths = batchplan::plan(device, worlds, &[problem], &PlanOptions::default())?;
            let planned = match paths.at(0) {
                Ok(planned) => planned,
                Err(reason) => {
                    result.stopped = Some(reason.clone());
                    result.planning += clock.elapsed();
                    return Ok(result);
                }
            };
            let t = Trajectory::time(robot, planned.path, &Timing::default())?;
            result.planning += clock.elapsed();
            let states = sample(robot, &t)?;
            ensure!(
                clear(cpu, reference, &states)?,
                "weld plan collided on replay"
            );
            // The spline evaluates its pinned controls in f32.
            ensure!(
                states
                    .chunks_exact(robot.dof())
                    .all(|q| hold.iter().all(|&j| (q[j] - withdrawn[j]).abs() < 1e-5)),
                "a waiting arm moved on replay"
            );
            start = t.end();
            ensure!(
                start
                    .iter()
                    .zip(destination)
                    .all(|(a, b)| (a - b).abs() < 1e-5),
                "weld leg missed its joint goal"
            );
            result.makespan += t.duration();
            if !simultaneous {
                result.per_arm[active[0]] += t.duration();
            }
        }
        result.rounds += 1;
        result.reached += active.len();
        for arm in active {
            next[arm] += 1;
        }
    }
    Ok(result)
}

fn measure(arms: usize, target_count: usize, seeds: u64, on_cpu: bool) -> Result<()> {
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
        "weld arms targets seed serial_reached parallel_reached serial_plan_s parallel_plan_s serial_s parallel_s parallel_rounds deferred order alone_s"
    );
    let mut serial_failures = Failures::default();
    let mut parallel_failures = Failures::default();
    for seed in 0..seeds {
        let queues = targets(&robot, target_count, seed);
        let goals = weld_goals(&cpu, &reference, &queues)?;
        let serial = weld(
            device, &worlds, &cpu, &reference, &goals, /* simultaneous */ false,
        )?;
        if let Some(reason) = &serial.stopped {
            serial_failures.record(reason);
            serial_failures.print(arms, "weld_serial");
            anyhow::bail!(
                "invalid weld fixture: serial replay reached {}/{target_count}: {reason}",
                serial.reached
            );
        }
        ensure!(
            serial.reached == target_count,
            "serial replay did not complete every visit"
        );
        println!(
            "baseline {arms} {target_count} {seed} reached={} makespan_s={:.3}",
            serial.reached, serial.makespan
        );
        let parallel = weld(
            device, &worlds, &cpu, &reference, &goals, /* simultaneous */ true,
        )?;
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
        let order = if parallel.reached < target_count {
            "incomplete"
        } else if parallel.makespan > serial.makespan {
            "slower"
        } else if parallel.makespan < serial.makespan {
            "faster"
        } else {
            "equal"
        };
        println!(
            "weld {arms} {target_count} {seed} {} {} {} {} {} {} {} {} {order} {}",
            serial.reached,
            parallel.reached,
            full(&serial, serial.planning.as_secs_f64()),
            full(&parallel, parallel.planning.as_secs_f64()),
            full(&serial, f64::from(serial.makespan)),
            full(&parallel, f64::from(parallel.makespan)),
            parallel.rounds,
            parallel.deferred,
            full(&serial, f64::from(alone))
        );
    }
    serial_failures.print(arms, "weld_serial");
    parallel_failures.print(arms, "weld_parallel");
    Ok(())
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
    for n in arms {
        match measure(n, count, seeds, cpu) {
            Ok(()) => {}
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use batchplan::{JointState, RobotPart};

    use super::*;

    fn reach_query(cpu: &Device, worlds: &Worlds, index: usize) -> Result<PlanProblem> {
        let mut rng = Rng::new(0);
        let mut query = || -> Result<_> {
            Ok(PlanProblem::new(
                endpoint(cpu, worlds, &mut rng)?,
                endpoint(cpu, worlds, &mut rng)?,
            ))
        };
        for _ in 0..index {
            query()?;
        }
        query()
    }

    fn seeded_crossing(arms: usize, index: usize) -> Result<()> {
        let robot = rig(arms)?;
        let cpu = Device::cpu(&robot)?;
        let reference = cpu.upload(&[scene()])?;
        let problem = reach_query(&cpu, &reference, index)?;
        let goal = problem.goal.joints().expect("Reach draws joint goals");
        let mut q = problem.start.clone();
        // Withdraw in reverse draw order and approach in draw order. Every leg is an independent
        // witness, with all other joints held. Together these legs connect the original endpoints.
        let order = (0..arms).rev().chain(0..arms);
        for (leg, arm) in order.enumerate() {
            let chain = robot.hand_joints(Hand(arm));
            let mut next = q.clone();
            let toward = if leg < arms { robot.default_q() } else { goal };
            for &j in &chain {
                next[j] = toward[j];
            }
            let step = PlanProblem {
                hold: (0..q.len()).filter(|j| !chain.contains(j)).collect(),
                ..PlanProblem::new(q, &next)
            };
            let plans = batchplan::plan(&cpu, &reference, &[step], &PlanOptions::default())?;
            let path = plans
                .at(0)
                .expect("a single arm can complete the witness leg");
            let t = Trajectory::time(&robot, path.path, &Timing::default())?;
            assert!(
                clear(&cpu, &reference, &sample(&robot, &t)?)?,
                "the witness leg must replay clear"
            );
            q = next;
        }
        let wrist = *robot
            .hand_joints(Hand(0))
            .last()
            .expect("the Panda wrist turns");
        let mut held_goal = goal.to_vec();
        held_goal[wrist] = problem.start[wrist];
        let held = PlanProblem {
            hold: vec![wrist],
            ..PlanProblem::new(problem.start.as_slice(), held_goal)
        };
        for device in common::devices(&robot) {
            let worlds = device.upload(&[scene()])?;
            let plan = |problems: &[PlanProblem]| {
                batchplan::plan(&device, &worlds, problems, &PlanOptions::default())
            };
            let alone = plan(std::slice::from_ref(&problem))?;
            let result = alone
                .at(0)
                .expect("one call must find the witnessed crossing");
            let batch = plan(&[held.clone(), problem.clone()])?;
            let fixed = batch.at(0).expect("the crossing with one wrist held");
            assert!(
                fixed
                    .path
                    .chunks_exact(robot.dof())
                    .all(|q| q[wrist] == problem.start[wrist]),
                "all controls must keep the held joint"
            );
            assert_eq!(
                batch.at(1).expect("the crossing in a batch").path,
                result.path,
                "neighbours cannot change a joint-goal plan"
            );
            let t = Trajectory::time(&robot, result.path, &Timing::default())?;
            assert!(
                clear(&cpu, &reference, &sample(&robot, &t)?)?,
                "the composite plan must replay clear"
            );
            assert_eq!(t.end(), goal, "every arm reaches its specified joint goal");
        }
        let options = PlanOptions {
            rng_seed: 17,
            ..Default::default()
        };
        let mut reference_path = None;
        for threads in [1, 3] {
            let device = Device::cpu_threads(&robot, threads)?;
            let worlds = device.upload(&[scene()])?;
            let alone =
                batchplan::plan(&device, &worlds, std::slice::from_ref(&problem), &options)?;
            let batch =
                batchplan::plan(&device, &worlds, &[held.clone(), problem.clone()], &options)?;
            let path = alone.at(0).expect("the seeded crossing must solve").path;
            assert_eq!(
                batch.at(1).expect("the seeded batch must solve").path,
                path,
                "batch neighbours changed the seeded path"
            );
            assert_eq!(
                reference_path
                    .get_or_insert_with(|| path.to_vec())
                    .as_slice(),
                path,
                "the thread count changed the seeded path"
            );
        }
        Ok(())
    }

    #[test]
    fn four_arm_reach_with_a_sequential_witness() -> Result<()> {
        seeded_crossing(4, 34)
    }

    #[test]
    fn eight_arm_reach_with_a_sequential_witness() -> Result<()> {
        seeded_crossing(8, 44)
    }

    #[test]
    fn an_ordered_fit_can_retry_without_the_tube() -> Result<()> {
        let robot = rig(8)?;
        let cpu = Device::cpu_threads(&robot, 1)?;
        let worlds = cpu.upload(&[scene()])?;
        let problem = reach_query(&cpu, &worlds, 43)?;
        let result = batchplan::plan(&cpu, &worlds, &[problem], &PlanOptions::default())?;
        let path = result
            .at(0)
            .expect("joint-range legs must recover the failed tube fit")
            .path;
        let trajectory = Trajectory::time(&robot, path, &Timing::default())?;
        assert!(
            clear(&cpu, &worlds, &sample(&robot, &trajectory)?)?,
            "the retry must replay clear"
        );
        Ok(())
    }

    #[test]
    fn shared_hand_joints_keep_the_composite_search() -> Result<()> {
        let reference = rig(4)?;
        let cpu = Device::cpu(&reference)?;
        let worlds = cpu.upload(&[scene()])?;
        let mut rng = Rng::new(0);
        let start = endpoint(&cpu, &worlds, &mut rng)?;
        let goal = endpoint(&cpu, &worlds, &mut rng)?;
        let problem = PlanProblem::new(start, goal);
        let one = vec![reference.ee_link(Hand(0)).to_owned()];
        let mut shared: Vec<_> = (0..4)
            .map(|arm| reference.ee_link(Hand(arm)).to_owned())
            .collect();
        shared.push("arm0_panda_link4".into());
        let solve = |links| -> Result<Vec<f32>> {
            let robot = assemble(4, links)?;
            let device = Device::cpu(&robot)?;
            let worlds = device.upload(&[scene()])?;
            let plan = batchplan::plan(
                &device,
                &worlds,
                std::slice::from_ref(&problem),
                &PlanOptions::default(),
            )?;
            Ok(plan
                .at(0)
                .expect("the composite search solves the first four-arm query")
                .path
                .to_vec())
        };
        assert_eq!(
            solve(shared)?,
            solve(one)?,
            "adding hand frames on shared joints must preserve the composite joint-goal plan"
        );
        Ok(())
    }

    #[test]
    fn conflicting_weld_goals_wait_and_all_visits_finish() -> Result<()> {
        let robot = rig(8)?;
        let cpu = Device::cpu(&robot)?;
        let worlds = cpu.upload(&[scene()])?;
        let goals = weld_goals(&cpu, &worlds, &targets(&robot, 10, 0))?;
        let serial = weld(
            &cpu, &worlds, &cpu, &worlds, &goals, /* simultaneous */ false,
        )?;
        assert_eq!(
            serial.reached, 10,
            "every visit must work with others withdrawn"
        );
        let parallel = weld(
            &cpu, &worlds, &cpu, &worlds, &goals, /* simultaneous */ true,
        )?;
        assert_eq!(
            parallel.reached, serial.reached,
            "waiting arms must finish their visits"
        );
        assert!(
            parallel.deferred > 0,
            "the fixture must present conflicting goals"
        );
        assert!(
            parallel.rounds < serial.rounds,
            "some visits must also share a round"
        );
        Ok(())
    }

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
