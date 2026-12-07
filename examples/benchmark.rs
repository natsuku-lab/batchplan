//! The MotionBenchMaker and MπNets Panda problem sets (2,600 problems, as packaged by robometrics).
//! Fetch them first with `scripts/fetch_benchmark.sh`.
//!
//! cargo run --release --example benchmark -- [data_dir=data/robometrics] [--latency N=20]
//!     [--device gpu|cpu|all]
//!     [--points N]                 (B-spline control points)
//!     [--optimize S]               (also run trajectory optimization on S seeds per problem)
//!     [--clearance M] [--ramp R]   (clearance paths keep, and how far from their ends it ramps)
//!     [--passes N] [--min-change D] (shortcut and smoothing passes, smallest smoothing move)
//!     [--rrt-seed N]               (where RRT-Connect's Halton samples start)
//!     [--no-straighten]            (shortcuts without straightening each joint)
//!     [--search-clearance M] [--shortcut-clearance M] (either clearance alone)
//!     [--meshes]                   (also check successful plans against the Panda's meshes)
//!     [--spheres curobo|vamp|fitted] (the Panda's collision spheres: cuRobo's hand-tuned
//!                                    ones, VAMP's, or fitted to the meshes)
//!
//! For every set and device it reports two modes:
//! - **plan**: plan from the start to the set's first IK solution (planning only);
//! - **ik+plan**: plan to the goal pose, which `plan` solves IK for from the start.
//!
//! A problem succeeds when the final `panda_hand` position is within 1 cm of the goal, every joint
//! is within its limits, and an independent CPU check at 4x the planner's validation density finds
//! no collision. Batch-1 latency is measured on the first N problems of each set; everything else
//! runs each set as one batch. With `--meshes`, "meshes ok" counts the successes whose dense
//! samples also clear the obstacles and each other on the Panda's collision meshes (`MeshModel`).

#[path = "common/mod.rs"]
mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use batchplan::{
    Clearance, CollisionModel, CollisionWeights, Device, Hand, IkOptions, IkProblem, MeshModel,
    Obstacle, PlanOptions, PlanProblem, PlanResult, Pose, Robot, RobotOptions, Shape, Trajectory,
    World, WorldId, Worlds,
};
use glam::{EulerRot, Quat, Vec3};
use serde::Deserialize;

#[derive(Deserialize)]
struct Problem {
    start: Vec<f32>,
    goal_pose: GoalPose,
    goal_ik: Vec<Vec<f32>>,
    obstacles: Obstacles,
    world_frame: String,
}

#[derive(Deserialize)]
struct GoalPose {
    frame: String,
    position_xyz: [f32; 3],
    quaternion_wxyz: [f32; 4],
}

#[derive(Deserialize)]
struct Obstacles {
    cuboid: Option<BTreeMap<String, Cuboid>>,
    cylinder: Option<BTreeMap<String, Cylinder>>,
}

#[derive(Deserialize)]
struct Cuboid {
    dims: [f32; 3],
    pose: [f32; 7],
}

#[derive(Deserialize)]
struct Cylinder {
    height: f32,
    radius: f32,
    pose: [f32; 7],
}

/// `[x, y, z, qw, qx, qy, qz]`.
fn pose(p: &[f32; 7]) -> (Vec3, Quat) {
    (
        Vec3::new(p[0], p[1], p[2]),
        Quat::from_xyzw(p[4], p[5], p[6], p[3]).normalize(),
    )
}

impl Problem {
    fn world(&self) -> World {
        let mut obstacles = vec![];
        let cuboids = self.obstacles.cuboid.iter().flat_map(|m| m.values());
        for c in cuboids {
            let (center, rotation) = pose(&c.pose);
            let half_extents = Vec3::from(c.dims) * 0.5;
            obstacles.push(Obstacle::new(
                Shape::Cuboid { half_extents },
                Pose::new(center, rotation),
            ));
        }
        let cylinders = self.obstacles.cylinder.iter().flat_map(|m| m.values());
        for c in cylinders {
            let (center, rotation) = pose(&c.pose);
            let shape = Shape::Cylinder {
                radius: c.radius,
                half_height: c.height * 0.5,
            };
            obstacles.push(Obstacle::new(shape, Pose::new(center, rotation)));
        }
        World::new(obstacles)
    }

    fn hand_goal(&self) -> Pose {
        let [w, x, y, z] = self.goal_pose.quaternion_wxyz;
        Pose::new(
            Vec3::from(self.goal_pose.position_xyz),
            Quat::from_xyzw(x, y, z, w).normalize(),
        )
    }
}

fn load(path: &PathBuf) -> Result<BTreeMap<String, Vec<Problem>>> {
    let text = std::fs::read_to_string(path).with_context(|| {
        format!(
            "reading {} (run scripts/fetch_benchmark.sh first)",
            path.display()
        )
    })?;
    // The files are large but checksummed by the fetch script, so the parser's size budget is off.
    let sets: BTreeMap<String, Vec<Problem>> =
        serde_saphyr::from_str_with_options(&text, serde_saphyr::options! { budget: None })
            .with_context(|| format!("parsing {}", path.display()))?;
    for p in sets.values().flatten() {
        ensure!(
            p.goal_pose.frame == "panda_hand" && p.world_frame == "panda_link0",
            "unexpected frames"
        );
    }
    Ok(sets)
}

/// VAMP's Panda spheres (`panda_spherized.urdf` from VAMP 0.6.4, fetched by
/// `scripts/fetch_benchmark.sh`), on this URDF's links. VAMP fixes the fingers 6.5 cm from the
/// hand's axis, where this URDF holds them 4 cm out, so the spheres of every link VAMP fixes are
/// placed where VAMP places them relative to the link's parent.
fn vamp_spheres(robot: &Robot, data: &Path) -> Result<CollisionModel> {
    let urdf = urdf_rs::read_file(data.join("vamp_panda_spherized.urdf"))?;
    let pose = |o: &urdf_rs::Pose| {
        let [r, p, y] = o.rpy.0.map(|v| v as f32);
        Pose::new(
            Vec3::from(o.xyz.0.map(|v| v as f32)),
            Quat::from_euler(EulerRot::ZYX, y, p, r),
        )
    };
    let at = |link: &str| {
        robot
            .link_pose(robot.default_q(), link)
            .with_context(|| format!("no link {link}"))
    };
    let source =
        "Collision spheres of KavrakiLab/vamp resources/panda/panda_spherized.urdf (Apache-2.0).";
    let mut model = CollisionModel {
        source: Some(source.into()),
        ..Default::default()
    };
    for link in &urdf.links {
        let spheres: Vec<(Vec3, f32)> = link
            .collision
            .iter()
            .filter_map(|c| match c.geometry {
                urdf_rs::Geometry::Sphere { radius } => {
                    Some((pose(&c.origin).position, radius as f32))
                }
                urdf_rs::Geometry::Box { .. }
                | urdf_rs::Geometry::Cylinder { .. }
                | urdf_rs::Geometry::Capsule { .. }
                | urdf_rs::Geometry::Mesh { .. } => None,
            })
            .collect();
        if spheres.is_empty() {
            continue;
        }
        let mut to_ours = Pose::IDENTITY;
        if let Some(j) = urdf.joints.iter().find(|j| j.child.link == link.name)
            && matches!(j.joint_type, urdf_rs::JointType::Fixed)
        {
            to_ours = at(&link.name)?
                .inverse()
                .mul_pose(at(&j.parent.link)?)
                .mul_pose(pose(&j.origin));
        }
        let placed = spheres.iter().map(|&(c, r)| {
            (to_ours.position + to_ours.rotation * c)
                .extend(r)
                .to_array()
        });
        model.spheres.insert(link.name.clone(), placed.collect());
    }
    Ok(model)
}

/// Samples per spline span the judge checks: 4x the planner's default validation density.
const JUDGE_PER_SPAN: usize = 32;

struct Args {
    data: PathBuf,
    latency: usize,
    device: String,
    plan: PlanOptions,
    meshes: bool,
    spheres: String,
}

fn args() -> Result<Args> {
    let mut a = Args {
        data: PathBuf::from("data/robometrics"),
        latency: 20,
        device: "all".into(),
        plan: PlanOptions::default(),
        meshes: false,
        spheres: "curobo".into(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--latency" => a.latency = it.next().context("--latency N")?.parse()?,
            "--device" => a.device = it.next().context("--device gpu|cpu|all")?,
            "--points" => a.plan.control_points = it.next().context("--points N")?.parse()?,
            "--optimize" => a.plan.seeds = it.next().context("--optimize S")?.parse()?,
            "--clearance" => {
                let m = it.next().context("--clearance M")?.parse()?;
                (a.plan.rrt.clearance, a.plan.shortcut.clearance) = (m, m);
            }
            "--passes" => a.plan.shortcut.passes = it.next().context("--passes N")?.parse()?,
            "--no-straighten" => a.plan.shortcut.straighten = false,
            "--rrt-seed" => a.plan.rrt.rng_seed = it.next().context("--rrt-seed N")?.parse()?,
            "--substeps" => {
                a.plan.validate_substeps = it.next().context("--substeps K")?.parse()?
            }
            "--search-clearance" => {
                a.plan.rrt.clearance = it.next().context("--search-clearance M")?.parse()?
            }
            "--shortcut-clearance" => {
                a.plan.shortcut.clearance = it.next().context("--shortcut-clearance M")?.parse()?
            }
            "--min-change" => {
                a.plan.shortcut.min_change = it.next().context("--min-change D")?.parse()?
            }
            "--ramp" => {
                let r = it.next().context("--ramp R")?.parse()?;
                (a.plan.rrt.clearance_ramp, a.plan.shortcut.clearance_ramp) = (r, r);
            }
            "--meshes" => a.meshes = true,
            "--spheres" => a.spheres = it.next().context("--spheres curobo|vamp|fitted")?,
            s if s.starts_with("--") => bail!("unknown flag {s}"),
            s => a.data = PathBuf::from(s),
        }
    }
    Ok(a)
}

#[derive(Default)]
struct Outcome {
    success: usize,
    /// Successes that also clear everything on the meshes.
    on_meshes: usize,
    seconds: f64,
    path_length: Vec<f32>,
    motion_time: Vec<f32>,
    peak_acceleration: Vec<f32>,
    peak_jerk: Vec<f32>,
}

/// Successful problems under the independent check, plus path metrics of the successful paths.
fn score(
    robot: &Robot,
    cpu: &Device,
    worlds: &Worlds,
    meshes: Option<&MeshModel>,
    problems: &[Problem],
    result: &PlanResult,
) -> Result<Outcome> {
    let n = robot.dof();
    let per_span = JUDGE_PER_SPAN as f32;
    let mut out = Outcome::default();
    // Problem i plans in world i (`ik_and_plan`, and the plans to the IK goals in `main`).
    for (i, planned) in result.iter().enumerate() {
        let Ok(planned) = planned else { continue };
        let world = WorldId(i);
        // Check the timed trajectory a controller would run, sampled denser per span than the
        // planner validates by default.
        let trajectory = Trajectory::try_new(robot, planned.path, 1.0)?;
        let dense = trajectory
            .sample(per_span / trajectory.knot_interval)?
            .positions;
        let items = dense.len() / n;
        let eval = cpu.evaluate(worlds, &vec![world; items], &dense, &CollisionWeights::NONE)?;
        let collision_free = (0..items).all(|i| eval.collision_free(i));
        let within_limits = trajectory.check(robot).is_ok();
        let goal = problems[i].hand_goal();
        let hand = robot
            .link_pose(&dense[(items - 1) * n..], "panda_hand")
            .expect("panda_hand");
        let reached = (hand.position - goal.position).length() < 0.01;
        if !(collision_free && within_limits && reached) {
            continue;
        }
        out.success += 1;
        if let Some(meshes) = meshes {
            let clear = meshes.clearance(worlds, &vec![world; items], &dense)?;
            out.on_meshes += usize::from(clear.iter().all(
                |&Clearance {
                     world,
                     self_collision,
                     ..
                 }| world > 0.0 && self_collision > 0.0,
            ));
        }
        let q = |i: usize| &dense[i * n..(i + 1) * n];
        out.path_length.push(
            (0..items - 1)
                .map(|i| {
                    q(i).iter()
                        .zip(q(i + 1))
                        .map(|(a, b)| (b - a).powi(2))
                        .sum::<f32>()
                        .sqrt()
                })
                .sum(),
        );
        let dt = 0.01;
        let traj = trajectory.sample(1.0 / dt)?;
        out.motion_time.push(traj.duration);
        let v = &traj.velocities;
        let acc: Vec<f32> = (0..v.len().saturating_sub(n))
            .map(|i| (v[i + n] - v[i]) / dt)
            .collect();
        let jerk: Vec<f32> = (0..acc.len().saturating_sub(n))
            .map(|i| (acc[i + n] - acc[i]) / dt)
            .collect();
        out.peak_acceleration
            .push(acc.iter().fold(0.0, |m: f32, a| m.max(a.abs())));
        out.peak_jerk
            .push(jerk.iter().fold(0.0, |m: f32, a| m.max(a.abs())));
    }
    Ok(out)
}

fn median(v: &[f32]) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    let mut v = v.to_vec();
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

/// NaN for an empty set (no latency runs).
fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        f64::NAN
    } else {
        v[((v.len() - 1) as f64 * p).round() as usize]
    }
}

/// A plan from each start to its goal pose.
fn ik_and_plan(
    device: &Device,
    worlds: &Worlds,
    problems: &[Problem],
    o: &PlanOptions,
) -> Result<PlanResult> {
    let plans: Vec<PlanProblem> = problems
        .iter()
        .enumerate()
        .map(|(i, p)| PlanProblem {
            world: WorldId(i),
            ..PlanProblem::new(p.start.clone(), p.hand_goal())
        })
        .collect();
    Ok(batchplan::plan(device, worlds, &plans, o)?)
}

fn main() -> Result<()> {
    let args = args()?;
    // Goals are poses of the hand frame.
    let mut options = RobotOptions {
        ee_links: vec!["panda_hand".into()],
        ..common::panda_options()
    };
    let urdf = common::asset("franka/franka_panda.urdf");
    match args.spheres.as_str() {
        "curobo" => {}
        "vamp" => {
            options.collision_model =
                Some(vamp_spheres(&Robot::load(&urdf, &options)?, &args.data)?);
            let srdf = args.data.join("vamp_panda.srdf");
            options.srdf = Some(
                std::fs::read_to_string(&srdf)
                    .with_context(|| format!("reading {}", srdf.display()))?,
            );
        }
        "fitted" => options.collision_model = None,
        s => bail!("unknown spheres {s}"),
    }
    let robot = Robot::load(&urdf, &options)?;
    let cpu = Device::cpu(&robot)?;
    let meshes = args
        .meshes
        .then(|| MeshModel::try_new(&robot))
        .transpose()?;
    let mut devices = vec![];
    if args.device != "cpu" {
        devices.push(Device::gpu(&robot)?);
    }
    if args.device != "gpu" {
        devices.push(Device::cpu(&robot)?);
    }
    let files = ["mb_set.yaml", "mpinets_set.yaml"];
    let mut sets = vec![];
    for f in files {
        sets.extend(load(&args.data.join(f))?);
    }
    println!(
        "{} sets, {} problems; batch-1 latency on the first {} problems of each set\n",
        sets.len(),
        sets.iter().map(|(_, p)| p.len()).sum::<usize>(),
        args.latency
    );

    for device in &devices {
        println!("{}", device.name());
        println!(
            "{:<28} {:>5} {:>10} {:>11} {:>11} {:>9} {:>29} {:>7} {:>7} {:>8} {:>9}",
            "set",
            "n",
            "free ends",
            "plan ok",
            "ik+plan ok",
            "prob/s",
            "ik+plan batch-1 ms mean/75/98",
            "length",
            "time s",
            "acc",
            "jerk"
        );
        let mut total_meshes = 0;
        // Planning only, start to the set's first IK goal: what other planners are compared with.
        let (mut plan_latency, mut plan_seconds, mut plan_meshes, mut plan_lengths) =
            (vec![], 0.0, 0, vec![]);
        let (mut total, mut total_free, mut total_plan, mut total_full, mut total_time) =
            (0, 0, 0, 0, 0.0);
        let mut all_latency = vec![];
        batchplan::solve_ik(
            device,
            &device.upload(&[World::default()])?,
            &[IkProblem::new(robot.ee_pose(robot.default_q(), Hand(0)))],
            &IkOptions::default(),
        )?;
        for (name, problems) in &sets {
            // Timings include uploading the worlds.
            let scene: Vec<World> = problems.iter().map(Problem::world).collect();
            let on_cpu = cpu.upload(&scene)?;
            let to_ik: Vec<PlanProblem> = problems
                .iter()
                .enumerate()
                .map(|(i, p)| PlanProblem {
                    world: WorldId(i),
                    ..PlanProblem::new(p.start.clone(), p.goal_ik[0].clone())
                })
                .collect();
            let t = Instant::now();
            let planned = batchplan::plan(device, &device.upload(&scene)?, &to_ik, &args.plan)?;
            let plan_only = Outcome {
                seconds: t.elapsed().as_secs_f64(),
                ..score(&robot, &cpu, &on_cpu, meshes.as_ref(), problems, &planned)?
            };

            let t = Instant::now();
            let full_result = ik_and_plan(device, &device.upload(&scene)?, problems, &args.plan)?;
            let full = Outcome {
                seconds: t.elapsed().as_secs_f64(),
                ..score(
                    &robot,
                    &cpu,
                    &on_cpu,
                    meshes.as_ref(),
                    problems,
                    &full_result,
                )?
            };

            // Problems whose start and given IK goal are collision-free under this robot model.
            let ends: Vec<f32> = problems
                .iter()
                .flat_map(|p| p.start.iter().chain(&p.goal_ik[0]).copied())
                .collect();
            let end_world: Vec<WorldId> =
                (0..problems.len()).flat_map(|i| [WorldId(i); 2]).collect();
            let eval = cpu.evaluate(&on_cpu, &end_world, &ends, &CollisionWeights::NONE)?;
            let free_ends = (0..problems.len())
                .filter(|&i| eval.collision_free(2 * i) && eval.collision_free(2 * i + 1))
                .count();
            total_free += free_ends;

            let mut latency = vec![];
            for i in 0..args.latency.min(problems.len()) {
                let t = Instant::now();
                ik_and_plan(
                    device,
                    &device.upload(&scene[i..i + 1])?,
                    &problems[i..i + 1],
                    &args.plan,
                )?;
                latency.push(t.elapsed().as_secs_f64() * 1e3);
                let one = [PlanProblem {
                    world: WorldId(0),
                    ..to_ik[i].clone()
                }];
                let t = Instant::now();
                batchplan::plan(device, &device.upload(&scene[i..i + 1])?, &one, &args.plan)?;
                plan_latency.push(t.elapsed().as_secs_f64() * 1e3);
            }
            plan_seconds += plan_only.seconds;
            plan_meshes += plan_only.on_meshes;
            plan_lengths.extend(plan_only.path_length.iter().copied());
            all_latency.extend(&latency);
            let mean = latency.iter().sum::<f64>() / latency.len() as f64;
            let n = problems.len();
            println!(
                "{:<28} {:>5} {:>9.1}% {:>10.1}% {:>10.1}% {:>9.1} {:>13.0} {:>7.0} {:>7.0} {:>7.2} {:>7.2} {:>8.1} {:>9.0}",
                name,
                n,
                100.0 * free_ends as f64 / n as f64,
                100.0 * plan_only.success as f64 / n as f64,
                100.0 * full.success as f64 / n as f64,
                n as f64 / full.seconds,
                mean,
                percentile(&mut latency, 0.75),
                percentile(&mut latency, 0.98),
                median(&full.path_length),
                median(&full.motion_time),
                median(&full.peak_acceleration),
                median(&full.peak_jerk),
            );
            total += n;
            total_plan += plan_only.success;
            total_full += full.success;
            total_time += full.seconds;
            if meshes.is_some() {
                println!(
                    "{:<28} meshes ok {:>5.1}% ({} of {} successes)",
                    "",
                    100.0 * full.on_meshes as f64 / n as f64,
                    full.on_meshes,
                    full.success
                );
                total_meshes += full.on_meshes;
            }
        }
        let mean = all_latency.iter().sum::<f64>() / all_latency.len() as f64;
        println!(
            "{:<28} {:>5} {:>9.1}% {:>10.1}% {:>10.1}% {:>9.1} {:>13.0} {:>7.0} {:>7.0}\n",
            "all",
            total,
            100.0 * total_free as f64 / total as f64,
            100.0 * total_plan as f64 / total as f64,
            100.0 * total_full as f64 / total as f64,
            total as f64 / total_time,
            mean,
            percentile(&mut all_latency, 0.75),
            percentile(&mut all_latency, 0.98),
        );
        let on_meshes = if meshes.is_some() {
            format!(
                ", {:.1}% clear on meshes",
                100.0 * plan_meshes as f64 / total as f64
            )
        } else {
            String::new()
        };
        println!(
            "plan only: {:.1}% solved{on_meshes}, {:.1} problems/s batched, batch-1 {:.1} / {:.1} / {:.1} ms (median / p75 / p98), median length {:.2} rad\n",
            100.0 * total_plan as f64 / total as f64,
            total as f64 / plan_seconds,
            percentile(&mut plan_latency, 0.5),
            percentile(&mut plan_latency, 0.75),
            percentile(&mut plan_latency, 0.98),
            median(&plan_lengths),
        );
        if meshes.is_some() {
            println!(
                "{:<28} meshes ok {:>5.1}%\n",
                "all",
                100.0 * total_meshes as f64 / total as f64
            );
        }
    }
    Ok(())
}
