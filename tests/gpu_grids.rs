//! The GPU's IK and trajectory optimization against the CPU's over worlds whose obstacles are
//! distance grids: tabletops whose boxes are grids of themselves, turned, and grids of balls
//! across the straight lines plans would take. Skipped when no adapter is available unless
//! `BATCHPLAN_REQUIRE_GPU=1`.
#![cfg(feature = "gpu")]

#[path = "../examples/common/mod.rs"]
mod common;

use batchplan::rng::Rng;
use batchplan::{
    CollisionWeights, Contact, Device, Hand, IkOptions, IkProblem, IkResult, IkSeed, Obstacle,
    ObstacleId, PlanOptions, PlanProblem, PlanResult, Pose, Robot, SdfGrid, Shape, World, WorldId,
    WorldPart,
};
use glam::{Quat, UVec3, Vec3};

/// The smoothness cost trajectory optimization lowers beside the collision cost, as `plan` weighs
/// it: its samples per span, and the weights of control points' squared differences (length) and
/// second differences.
const SAMPLES_PER_SPAN: usize = 3;
const VELOCITY_WEIGHT: f32 = 10.0;
const ACCELERATION_WEIGHT: f32 = 5.0;

fn setup() -> Option<(Robot, Device, Device)> {
    let robot = common::panda().unwrap();
    match common::gpu(&robot) {
        Ok(gpu) => {
            eprintln!("using {}", gpu.name());
            let cpu = Device::cpu(&robot).unwrap();
            Some((robot, gpu, cpu))
        }
        Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
            eprintln!("skipping GPU test: {e}");
            None
        }
        Err(e) => panic!("no GPU: {e}"),
    }
}

/// `shape`, an obstacle at the origin, as a distance grid 1 cm apart reaching 3 cm past it, placed
/// at `pose`.
fn grid_of(shape: &Obstacle, half: Vec3, pose: Pose) -> Obstacle {
    let voxel = 0.01;
    let lo = -half - Vec3::splat(0.03);
    let dims = ((2.0 * (half + 0.03)) / voxel).ceil().as_uvec3() + UVec3::ONE;
    let mut distances = vec![];
    for k in 0..dims.z {
        for j in 0..dims.y {
            for i in 0..dims.x {
                let p = lo + Vec3::new(i as f32, j as f32, k as f32) * voxel;
                distances.push(shape.distance(p).value);
            }
        }
    }
    let grid = SdfGrid::try_new(dims.to_array(), voxel, lo, &distances).unwrap();
    Obstacle::from_grid(grid).placed(pose)
}

/// Tabletops whose boxes are each a distance grid of itself, as turned as the box.
fn worlds(n: usize, seed: u64) -> Vec<World> {
    let mut rng = Rng::new(seed);
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "`Shape` is non-exhaustive: a match on it outside its crate needs a wildcard"
    )]
    let gridded = |o: Obstacle| match o.shape {
        Shape::Cuboid { half_extents } => grid_of(
            &Obstacle::cuboid(Vec3::ZERO, half_extents),
            half_extents,
            o.pose,
        ),
        _ => o,
    };
    let tabletop = |rng: &mut Rng| {
        let scene = common::tabletop(rng);
        let mut obstacles = scene.iter().map(|(_, o)| o.clone());
        let table = obstacles.next().expect("a table first");
        World::new(
            std::iter::once(table)
                .chain(obstacles.map(gridded))
                .collect(),
        )
    };
    (0..n).map(|_| tabletop(&mut rng)).collect()
}

fn ik_problems(worlds: &[World], seed: u64) -> Vec<IkProblem> {
    let mut rng = Rng::new(seed);
    worlds
        .iter()
        .enumerate()
        .map(|(i, s)| IkProblem {
            world: WorldId(i),
            ..IkProblem::new(common::grasp_target(s, &mut rng))
        })
        .collect()
}

/// IK on the GPU solves the seeds the CPU solves among grids, and its successes are real.
#[test]
fn ik_matches_cpu_among_grids() {
    let Some((robot, gpu, cpu)) = setup() else {
        return;
    };
    let scene = worlds(64, 4);
    let problems = ik_problems(&scene, 5);
    let o = IkOptions::default();
    let (on_cpu, on_gpu) = (cpu.upload(&scene).unwrap(), gpu.upload(&scene).unwrap());
    let a = batchplan::solve_ik(&cpu, &on_cpu, &problems, &o).unwrap();
    let b = batchplan::solve_ik(&gpu, &on_gpu, &problems, &o).unwrap();
    let (a, b) = (every_seed(&a), every_seed(&b));
    let item_problem: Vec<&IkProblem> = (problems.iter())
        .flat_map(|p| std::iter::repeat_n(p, o.seeds))
        .collect();
    let item_world: Vec<WorldId> = item_problem.iter().map(|p| p.world).collect();
    let q = |seeds: &[IkSeed]| -> Vec<f32> { seeds.iter().flat_map(|s| s.q).copied().collect() };
    // The grids are in the way: seeds end within 2 cm of them on the CPU.
    let near = cpu
        .contacts(&on_cpu, &item_world, &q(&a), 0.02, &[])
        .unwrap();
    let grids = |contacts: &Vec<Contact>| {
        (contacts.iter())
            .any(|c| matches!(c, Contact::World { against: WorldPart::Obstacle(obstacle), .. } if *obstacle > ObstacleId(0)))
    };
    let by_grids = near.iter().filter(|c| grids(c)).count();
    let agree = a
        .iter()
        .zip(&b)
        .filter(|(x, y)| x.success == y.success)
        .count();
    let (sa, sb) = (
        a.iter().filter(|s| s.success).count(),
        b.iter().filter(|s| s.success).count(),
    );
    eprintln!(
        "seed successes cpu {sa} gpu {sb}, agreement {agree}/{}, {by_grids} seeds near a grid",
        a.len()
    );
    assert!(by_grids > 100, "only {by_grids} seeds end near a grid");
    assert!(
        sa as f32 > 0.2 * a.len() as f32,
        "too few IK successes ({sa}) to compare"
    );
    assert!(agree as f32 >= 0.97 * a.len() as f32);
    // Every GPU success must be a real solution according to the CPU model.
    let eval = cpu
        .evaluate(&on_cpu, &item_world, &q(&b), &CollisionWeights::NONE)
        .unwrap();
    let successes = (item_problem.iter().zip(&b).enumerate()).filter(|(_, (_, s))| s.success);
    for (i, (problem, seed)) in successes {
        let target = problem.targets[0].expect("one hand");
        assert!(
            (robot.ee_pose(seed.q, Hand(0)).position - target.position).length()
                < o.position_tolerance * 1.01
        );
        assert!(eval.collision_free(i));
    }
}

/// Every seed of `result`, problem by problem.
fn every_seed(result: &IkResult) -> Vec<IkSeed<'_>> {
    (0..result.iter().len())
        .flat_map(|p| result.seeds(p))
        .collect()
}

/// A distance grid of a ball 10 cm across, where each problem's hand passes halfway along its
/// straight line, so every search detours and the problem is optimized; problems whose ends it
/// touches are dropped. Each problem has a world of its own.
fn block_straight_lines(
    robot: &Robot,
    scene: &mut [World],
    problems: Vec<PlanProblem>,
) -> Vec<PlanProblem> {
    let ball = Obstacle::sphere(Vec3::ZERO, 0.1);
    for p in &problems {
        let middle: Vec<f32> = p
            .start
            .iter()
            .zip(p.goal.joints().unwrap())
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let center = robot.ee_pose(&middle, Hand(0)).position;
        let turned = Pose::new(
            center,
            Quat::from_rotation_z(0.7) * Quat::from_rotation_x(0.4),
        );
        scene[p.world.0].add(grid_of(&ball, Vec3::splat(0.1), turned));
    }
    let cpu = Device::cpu(robot).unwrap();
    let worlds = cpu.upload(scene).unwrap();
    let free = |p: &PlanProblem| {
        let ends = [&p.start[..], p.goal.joints().unwrap()].concat();
        let e = cpu
            .evaluate(&worlds, &[p.world, p.world], &ends, &CollisionWeights::NONE)
            .unwrap();
        e.collision_free(0) && e.collision_free(1)
    };
    problems.into_iter().filter(free).collect()
}

/// Reaches from the default configuration to IK solutions among grids, each blocked by a grid.
fn blocked_reaches(cpu: &Device, worlds: &mut [World], targets: u64) -> Vec<PlanProblem> {
    let robot = cpu.robot();
    let problems = ik_problems(worlds, targets);
    let ik = batchplan::solve_ik(
        cpu,
        &cpu.upload(worlds).unwrap(),
        &problems,
        &common::fixture_ik(),
    )
    .unwrap();
    let reaches: Vec<PlanProblem> = (problems.iter().zip(ik.iter()))
        .filter_map(|(problem, solutions)| {
            Some(PlanProblem {
                world: problem.world,
                ..PlanProblem::new(robot.default_q(), solutions?.best())
            })
        })
        .collect();
    block_straight_lines(robot, worlds, reaches)
}

/// Every seed's control points back to back, problem by problem, `per_path` values each, a seed
/// without a path as zeros: the layout the step and cost comparisons index.
fn back_to_back(result: &PlanResult, per_path: usize) -> Vec<f32> {
    let mut all = Vec::new();
    let seeds = (0..result.iter().len()).flat_map(|p| result.seeds(p));
    for seed in seeds {
        if seed.path.is_empty() {
            all.resize(all.len() + per_path, 0.0);
        } else {
            assert_eq!(seed.path.len(), per_path, "a searched path grew");
            all.extend_from_slice(seed.path);
        }
    }
    all
}

/// The direction of each path's `step`-th L-BFGS step, scaled to its largest entry (the line
/// search only scales it), and a mask of values a joint limit clamped (those carry no direction).
fn step_directions(
    d: &Device,
    worlds: &[World],
    problems: &[PlanProblem],
    o: &PlanOptions,
    step: u32,
) -> (Vec<f32>, Vec<bool>) {
    let worlds = d.upload(worlds).unwrap();
    let robot = d.robot();
    let n = robot.dof();
    let after = |iterations: u32| {
        let result =
            batchplan::plan(d, &worlds, problems, &PlanOptions { iterations, ..*o }).unwrap();
        back_to_back(&result, o.control_points * n)
    };
    let (seed, stepped) = (after(step - 1), after(step));
    let clamped = stepped
        .iter()
        .enumerate()
        .map(|(i, &q)| q <= robot.lower()[i % n] || q >= robot.upper()[i % n])
        .collect();
    let mut gradients: Vec<f32> = seed.iter().zip(&stepped).map(|(a, b)| a - b).collect();
    for path in gradients.chunks_mut(o.control_points * n) {
        let largest = path.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        if largest > 0.0 {
            for v in path.iter_mut() {
                *v /= largest;
            }
        }
    }
    (gradients, clamped)
}

/// Trajectory optimization on the GPU steps as the CPU's does past grids, element by element:
/// step 1 follows the gradient, the grids' included; step 4 the two-loop recursion over three
/// remembered steps.
#[test]
fn trajopt_directions_match_cpu_element_wise_past_grids() {
    let Some((_, gpu, cpu)) = setup() else {
        return;
    };
    let mut scene = worlds(64, 8);
    let problems = blocked_reaches(&cpu, &mut scene, 9);
    let o = PlanOptions {
        seeds: 8,
        ..Default::default()
    };
    let per_path = o.control_points * cpu.robot().dof();
    for step in [1, 4] {
        let (a, clamped_a) = step_directions(&cpu, &scene, &problems, &o, step);
        let (b, clamped_b) = step_directions(&gpu, &scene, &problems, &o, step);
        let (mut worst, mut compared) = (0.0f32, 0);
        let moved = |g: &[f32]| g.iter().any(|&v| v != 0.0);
        for (p, (ga, gb)) in a.chunks(per_path).zip(b.chunks(per_path)).enumerate() {
            let clamped =
                (0..per_path).any(|i| clamped_a[p * per_path + i] || clamped_b[p * per_path + i]);
            if clamped || !moved(ga) {
                continue;
            }
            worst = (ga.iter().zip(gb)).fold(worst, |m, (x, y)| m.max((x - y).abs()));
            compared += 1;
        }
        let optimized = a.chunks(per_path).filter(|g| moved(g)).count();
        eprintln!("step {step}: {compared} of {optimized} optimized paths, worst {worst:.2e}");
        assert!(
            optimized >= 48,
            "step {step}: only {optimized} paths optimized"
        );
        assert!(
            compared >= 48,
            "step {step}: only {compared} of {optimized} paths moved without clamping"
        );
        assert!(
            worst < 1e-2,
            "step {step}: directions differ by {worst} of their largest entry"
        );
    }
}

/// Weights of a uniform cubic B-spline span's control points at `u` (same as the planner's).
fn basis(u: f32) -> [f32; 4] {
    let v = 1.0 - u;
    [
        v * v * v / 6.0,
        (3.0 * u * u * u - 6.0 * u * u + 4.0) / 6.0,
        (-3.0 * u * u * u + 3.0 * u * u + 3.0 * u + 1.0) / 6.0,
        u * u * u / 6.0,
    ]
}

/// The optimizers' line searches and directions past grids, checked through what they achieve:
/// the full trajectory cost after optimization, computed independently on the CPU.
#[test]
fn trajopt_lowers_the_cost_past_grids_as_far_as_the_cpu() {
    let Some((robot, gpu, cpu)) = setup() else {
        return;
    };
    let n = robot.dof();
    let (mut start, mut a, mut b, mut paths) = (0.0, 0.0, 0.0, 0);
    for (obstacles, targets) in [(12, 13), (22, 23)] {
        let mut scene = worlds(32, obstacles);
        let problems = blocked_reaches(&cpu, &mut scene, targets);
        let on_cpu = cpu.upload(&scene).unwrap();
        let o = PlanOptions {
            seeds: 8,
            ..Default::default()
        };
        let (points, k) = (o.control_points, SAMPLES_PER_SPAN);
        // Each path's world, as `back_to_back` lays out each problem's seeds.
        let path_world: Vec<WorldId> = (problems.iter())
            .flat_map(|p| std::iter::repeat_n(p.world, 1 + o.seeds))
            .collect();
        let cost =
            |paths: &[f32]| -> f64 {
                let (mut q, mut item_world, mut smooth) = (vec![], vec![], 0.0f64);
                for (item, cp) in paths.chunks(points * n).enumerate() {
                    for span in 0..points - 3 {
                        for s in 0..k {
                            let w = basis((s as f32 + 0.5) / k as f32);
                            q.extend((0..n).map(|j| {
                                (0..4).map(|i| w[i] * cp[(span + i) * n + j]).sum::<f32>()
                            }));
                            item_world.push(path_world[item]);
                        }
                    }
                    let p = |t: usize, j: usize| f64::from(cp[t * n + j]);
                    for j in 0..n {
                        smooth += (0..points - 1)
                            .map(|t| f64::from(VELOCITY_WEIGHT) * (p(t + 1, j) - p(t, j)).powi(2))
                            .sum::<f64>();
                        smooth += (1..points - 1)
                            .map(|t| {
                                f64::from(ACCELERATION_WEIGHT)
                                    * (p(t + 1, j) - 2.0 * p(t, j) + p(t - 1, j)).powi(2)
                            })
                            .sum::<f64>();
                    }
                }
                let e = cpu
                    .evaluate(&on_cpu, &item_world, &q, &o.collision)
                    .unwrap();
                e.cost.iter().map(|&c| f64::from(c)).sum::<f64>() + smooth
            };
        let per_path = points * n;
        let unmoved = PlanOptions { iterations: 0, ..o };
        let seeds = batchplan::plan(&cpu, &on_cpu, &problems, &unmoved).unwrap();
        let seeds = back_to_back(&seeds, per_path);
        let on_cpu_paths = batchplan::plan(&cpu, &on_cpu, &problems, &o).unwrap();
        let on_cpu_paths = back_to_back(&on_cpu_paths, per_path);
        let on_gpu = gpu.upload(&scene).unwrap();
        let on_gpu_paths = batchplan::plan(&gpu, &on_gpu, &problems, &o).unwrap();
        let on_gpu_paths = back_to_back(&on_gpu_paths, per_path);
        start += cost(&seeds);
        a += cost(&on_cpu_paths);
        b += cost(&on_gpu_paths);
        paths += seeds.len() / per_path;
    }
    eprintln!(
        "trajectory cost of {paths} paths past grids: seeds {start:.0}, CPU {a:.0}, GPU {b:.0}"
    );
    assert!(
        a < 0.2 * start && b < 0.2 * start,
        "optimization barely lowered the cost: {start} -> {a}, {b}"
    );
    assert!(
        b - a < 0.02 * a,
        "the GPU ends at a higher cost than the CPU: {b} against {a}"
    );
}
