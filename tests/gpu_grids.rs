//! The GPU's IK against the CPU's over worlds whose obstacles are distance grids: tabletops whose
//! boxes are grids of themselves, turned. Skipped when no adapter is available unless
//! `BATCHPLAN_REQUIRE_GPU=1`.
#![cfg(feature = "gpu")]

#[path = "../examples/common/mod.rs"]
mod common;

use batchplan::rng::Rng;
use batchplan::{
    CollisionWeights, Contact, Device, Hand, IkOptions, IkProblem, IkResult, IkSeed, Obstacle,
    ObstacleId, Pose, Robot, SdfGrid, Shape, World, WorldId, WorldPart,
};
use glam::{UVec3, Vec3};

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
