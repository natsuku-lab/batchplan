//! What a sphere budget costs on the robots the default one raises past 64: two UR5e arms a metre
//! apart, two Pandas 70 cm apart with their fingers held open, and a UR5e carrying the 2F-85. Each
//! is fitted at the budget given, a sphere count or the one derived (`SphereOptions::budget`
//! `None`), and reports its spheres, the most on a link, how far they reach past the meshes
//! (`qualify`; with `--pairs`, also the pairs ignored for overlapping at rest and how many of
//! those meet), the share of 100,000 configurations drawn uniformly within the joint limits that
//! its spheres call free of self-collision, and the time to load. Then, on the CPU and on a GPU
//! when there is one, the best of five runs after one: `evaluate` of those 100,000
//! configurations, IK with the default options (the push away from collisions among them) for 100
//! targets of every hand, each its pose at a configuration of the draw free both at the budget
//! given and at a second one (the derived budget, or 64 when the derived is given), and plans of
//! 16 between such configurations, so that either budget solves the same problems. Every world is
//! empty, so what is checked is the robot against itself. Compare two budgets, or two builds at
//! one budget, by running them in turn.
//!
//!   cargo run --release --example sphere_budget -- <derived|N> [robot] [--pairs]
//!
//! Budgets: `derived` (SphereOptions::budget None) or any positive sphere count `N` (such as `64`,
//! or `1024` to put multiple spatial clusters on each arm's links).
//! Robots: two_ur5e, two_pandas, ur5e_2f85; without one, each in turn.

#[path = "common/mod.rs"]
mod common;

use std::collections::HashMap;
use std::fmt::Write;
use std::time::Instant;

use anyhow::Result;
use batchplan::glam::{Quat, Vec3};
use batchplan::{
    CollisionWeights, Device, Goal, Hand, IgnoreReason, IkOptions, IkProblem, PairMeshes, Part,
    PlanOptions, PlanProblem, Pose, QualifyOptions, Robot, RobotOptions, SphereOptions, World,
    WorldId,
};

const CONFIGURATIONS: usize = 100_000;
const TARGETS: usize = 100;
const PLANS: usize = 16;
const RUNS: usize = 5;

fn load(name: &str, budget: Option<usize>) -> Result<Robot> {
    let mut options = RobotOptions {
        spheres: SphereOptions {
            budget,
            ..Default::default()
        },
        ..Default::default()
    };
    let robot = match name {
        "two_ur5e" => {
            options.ee_links = vec!["left_tool0".into(), "right_tool0".into()];
            let arm = |prefix: &str, y: f32| Part {
                path: common::asset("ur5e/ur_description/urdf/ur5e.urdf").into(),
                prefix: prefix.into(),
                base: Pose::new(Vec3::new(0.0, y, 0.0), Quat::IDENTITY),
            };
            Robot::assemble(&[arm("left_", 0.5), arm("right_", -0.5)], &options)?
        }
        "two_pandas" => {
            let fingers = [("panda_finger_joint1", 0.04), ("panda_finger_joint2", 0.04)];
            let fingers: HashMap<String, f32> = fingers.map(|(j, v)| (j.to_string(), v)).into();
            let prefixed = |map: &HashMap<String, f32>| -> HashMap<String, f32> {
                let sides = ["left_", "right_"].iter();
                sides
                    .flat_map(|p| map.iter().map(move |(j, v)| (format!("{p}{j}"), *v)))
                    .collect()
            };
            options.ee_links = vec!["left_ee_link".into(), "right_ee_link".into()];
            options.lock_joints = prefixed(&fingers);
            options.default_q = prefixed(&common::panda_ready());
            let arm = |prefix: &str, y: f32| Part {
                path: common::asset("franka/franka_panda.urdf").into(),
                prefix: prefix.into(),
                base: Pose::new(Vec3::new(0.0, y, 0.0), Quat::IDENTITY),
            };
            Robot::assemble(&[arm("left_", 0.35), arm("right_", -0.35)], &options)?
        }
        "ur5e_2f85" => {
            // The gripper's root, its own `world`, fixed to the arm's flange.
            let arm = std::fs::read_to_string(common::asset("ur5e/ur_description/urdf/ur5e.urdf"))?;
            let gripper = std::fs::read_to_string(common::asset(
                "robotiq_2f85/robotiq_description/urdf/robotiq_2f_85.urdf",
            ))?;
            let open = "<robot name=\"robotiq_gripper\">";
            let links = gripper
                .split_once(open)
                .and_then(|(_, rest)| rest.rsplit_once("</robot>"))
                .map(|(links, _)| links)
                .ok_or_else(|| anyhow::anyhow!("the 2F-85's description has no robot element"))?;
            let links = links
                .replace("<link name=\"world\"/>", "")
                .replace("<parent link=\"world\"/>", "<parent link=\"tool0\"/>");
            let (arm, _) = arm
                .rsplit_once("</robot>")
                .ok_or_else(|| anyhow::anyhow!("the UR5e's description has no robot element"))?;
            options.ee_links = vec!["tool0".into()];
            options.package_dirs = vec![
                common::asset("ur5e").into(),
                common::asset("robotiq_2f85").into(),
            ];
            Robot::from_urdf(&format!("{arm}{links}</robot>"), &options)?
        }
        _ => anyhow::bail!("unknown robot {name}: two_ur5e, two_pandas or ur5e_2f85"),
    };
    Ok(robot)
}

/// The same uniform configurations for either budget (splitmix64).
fn configurations(robot: &Robot) -> Vec<f32> {
    let mut state = 0x05ee_df17u64;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    };
    let (lo, hi) = (robot.lower(), robot.upper());
    let mut q = Vec::with_capacity(CONFIGURATIONS * robot.dof());
    for _ in 0..CONFIGURATIONS {
        for j in 0..robot.dof() {
            q.push(lo[j] + (hi[j] - lo[j]) * next());
        }
    }
    q
}

/// The best of `RUNS` runs of `call` after one, in milliseconds.
fn best(mut call: impl FnMut() -> Result<()>) -> Result<f64> {
    call()?;
    let mut best = f64::INFINITY;
    for _ in 0..RUNS {
        let started = Instant::now();
        call()?;
        best = best.min(started.elapsed().as_secs_f64() * 1e3);
    }
    Ok(best)
}

/// `evaluate`, IK and plans on `device`, as `device=...` fields.
fn timings(
    device: &Device,
    label: &str,
    robot: &Robot,
    q: &[f32],
    free: &[usize],
) -> Result<String> {
    let worlds = device.upload(&[World::default()])?;
    let items = vec![WorldId(0); CONFIGURATIONS];
    let evaluate = best(|| {
        device.evaluate(&worlds, &items, q, &CollisionWeights::NONE)?;
        Ok(())
    })?;
    let n = robot.dof();
    let at = |i: usize| q[i * n..(i + 1) * n].to_vec();
    let targets: Vec<IkProblem> = (free.iter().take(TARGETS))
        .map(|&i| IkProblem {
            world: WorldId(0),
            targets: (0..robot.hands())
                .map(|h| Some(robot.ee_pose(&at(i), Hand(h))))
                .collect(),
            seed: None,
            hold: vec![],
            holding: vec![],
            tool_offsets: vec![],
        })
        .collect();
    let mut solved = 0;
    let ik = best(|| {
        solved = batchplan::solve_ik(device, &worlds, &targets, &IkOptions::default())?
            .iter()
            .flatten()
            .count();
        Ok(())
    })?;
    let (pairs, _) = free[TARGETS..].as_chunks::<2>();
    let plans: Vec<PlanProblem> = (pairs.iter().take(PLANS))
        .map(|&[start, goal]| PlanProblem::new(at(start), Goal::Joints(at(goal))))
        .collect();
    let mut planned = 0;
    let plan = best(|| {
        planned = batchplan::plan(device, &worlds, &plans, &PlanOptions::default())?
            .iter()
            .flatten()
            .count();
        Ok(())
    })?;
    Ok(format!(
        "{label}_evaluate_ms={evaluate:.2} {label}_ik_ms={ik:.2} {label}_ik_solved={solved}/{} \
         {label}_plans_ms={plan:.2} {label}_planned={planned}/{}",
        targets.len(),
        plans.len()
    ))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let budget = match args.first().map(String::as_str) {
        Some("derived") => None,
        Some(n) => {
            let parsed: usize = n
                .parse()
                .map_err(|_| anyhow::anyhow!("the first argument is the budget: derived or a positive sphere count, got '{n}'"))?;
            anyhow::ensure!(parsed > 0, "the sphere budget must be positive");
            Some(parsed)
        }
        None => {
            anyhow::bail!("the first argument is the budget: derived or a positive sphere count")
        }
    };
    let pairs = args.iter().any(|a| a == "--pairs");
    let named: Vec<&str> = args[1..]
        .iter()
        .map(String::as_str)
        .filter(|a| *a != "--pairs")
        .collect();
    let robots = if named.is_empty() {
        vec!["two_ur5e", "two_pandas", "ur5e_2f85"]
    } else {
        named
    };
    let load_average = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    for name in robots {
        let started = Instant::now();
        let robot = load(name, budget)?;
        let load_ms = started.elapsed().as_secs_f64() * 1e3;
        let q = robot.qualify(&QualifyOptions { pair_meshes: pairs })?;
        let derived = q
            .budget
            .ok_or_else(|| anyhow::anyhow!("a fitted robot has a budget"))?;
        let mut overhangs: Vec<f32> = q.links.iter().map(|l| l.overhang).collect();
        overhangs.sort_by(f32::total_cmp);
        let spheres: usize = q.links.iter().map(|l| l.spheres).sum();
        let max_link: usize = q.links.iter().map(|l| l.spheres).max().unwrap_or(0);
        let mut line = format!(
            "budget {name} budget={} derived={} spheres={spheres} max_link={max_link} overhang_max_mm={:.1} \
             overhang_median_mm={:.1} load_ms={load_ms:.0}",
            derived.spheres,
            derived.derived,
            overhangs.last().copied().unwrap_or(0.0) * 1e3,
            overhangs.get(overhangs.len() / 2).copied().unwrap_or(0.0) * 1e3,
        );
        if pairs {
            let resting = q
                .ignored
                .iter()
                .filter(|p| matches!(p.reason, IgnoreReason::OverlapAtDefault));
            let meeting: Vec<f32> = (resting.clone())
                .filter_map(|p| match p.meshes {
                    Some(PairMeshes::Meet { depth }) => Some(depth),
                    _ => None,
                })
                .collect();
            write!(
                line,
                " overlap_at_rest={} meeting={} deepest_mm={:.1}",
                resting.count(),
                meeting.len(),
                meeting.iter().copied().fold(0.0f32, f32::max) * 1e3
            )?;
        }
        let configurations = configurations(&robot);
        let free_of = |robot: &Robot| -> Result<Vec<bool>> {
            let cpu = Device::cpu(robot)?;
            let worlds = cpu.upload(&[World::default()])?;
            let items = vec![WorldId(0); CONFIGURATIONS];
            let e = cpu.evaluate(&worlds, &items, &configurations, &CollisionWeights::NONE)?;
            Ok((0..CONFIGURATIONS).map(|i| e.collision_free(i)).collect())
        };
        let own = free_of(&robot)?;
        let share = own.iter().filter(|&&f| f).count() as f64 / CONFIGURATIONS as f64;
        // Targets and plans from configurations free at both budgets, the same for either.
        let other = free_of(&load(name, if budget.is_some() { None } else { Some(64) })?)?;
        let free: Vec<usize> = (0..CONFIGURATIONS)
            .filter(|&i| own[i] && other[i])
            .collect();
        anyhow::ensure!(
            free.len() >= TARGETS + 2 * PLANS,
            "{name}: only {} configurations free at both budgets",
            free.len()
        );
        let cpu = Device::cpu(&robot)?;
        let cpu_times = timings(&cpu, "cpu", &robot, &configurations, &free)?;
        write!(line, " free={share:.4} {cpu_times}")?;
        match Device::gpu(&robot) {
            Ok(gpu) => {
                gpu.warmup()?;
                let gpu_times = timings(&gpu, "gpu", &robot, &configurations, &free)?;
                write!(line, " {gpu_times}")?;
            }
            Err(e) => write!(line, " gpu=none ({e})")?,
        }
        println!("{line} load={}", load_average.trim());
    }
    Ok(())
}
