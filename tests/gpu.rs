//! The GPU device against the CPU device, plus end-to-end validity of GPU plans.
//! Skipped when no adapter is available unless `BATCHPLAN_REQUIRE_GPU=1`.
#![cfg(feature = "gpu")]

#[path = "../examples/common/mod.rs"]
mod common;

use std::sync::Arc;

use batchplan::rng::Rng;
use batchplan::{
    AttachedObject, CollisionModel, CollisionWeights, Contact, Device, Error, Hand, HandConstraint,
    IkOptions, IkProblem, IkResult, IkSeed, Obstacle, Part, PlanOptions, PlanProblem, PlanResult,
    Pose, Robot, RobotOptions, RobotPart, SdfGrid, Shape, SphereOptions, Touch, Trajectory, World,
    WorldId,
};
use glam::{EulerRot, Quat, Vec2, Vec3};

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

#[test]
fn unknown_adapter_is_a_clear_error() {
    let robot = common::panda().unwrap();
    let err = Device::gpu_named(&robot, "no-such-gpu").expect_err("should fail");
    assert!(
        matches!(&err, Error::Gpu(m) if m.contains("no-such-gpu")),
        "{err:?}"
    );
}

fn worlds(n: usize, seed: u64) -> Vec<World> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| common::tabletop(&mut rng)).collect()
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

#[test]
fn evaluate_matches_cpu() {
    let Some((robot, gpu, cpu)) = setup() else {
        return;
    };
    let n = robot.dof();
    let scene = worlds(16, 3);
    let (on_cpu, on_gpu) = (cpu.upload(&scene).unwrap(), gpu.upload(&scene).unwrap());
    let mut rng = Rng::new(9);
    let items = 20_000;
    let q: Vec<f32> = (0..items)
        .flat_map(|_| {
            (0..n)
                .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
                .collect::<Vec<_>>()
        })
        .collect();
    let item_world: Vec<WorldId> = (0..items).map(|i| WorldId(i % 16)).collect();
    let w = CollisionWeights {
        world: 1000.0,
        self_collision: 1000.0,
        margin: 0.02,
        self_margin: 0.01,
    };
    let a = cpu.evaluate(&on_cpu, &item_world, &q, &w).unwrap();
    let b = gpu.evaluate(&on_gpu, &item_world, &q, &w).unwrap();
    let mut worst = [0.0f32; 4];
    for i in 0..items {
        worst[0] = worst[0].max((a.world_clearance[i] - b.world_clearance[i]).abs());
        worst[1] = worst[1].max((a.self_clearance[i] - b.self_clearance[i]).abs());
        worst[2] = worst[2].max((a.cost[i] - b.cost[i]).abs() / a.cost[i].abs().max(1.0));
        // Gradient error relative to the gradient's norm (components cancel in f32).
        let row = |g: &[f32]| g[i * n..(i + 1) * n].to_vec();
        let (ga, gb) = (row(&a.gradient), row(&b.gradient));
        let norm = ga.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.0);
        let diff = ga
            .iter()
            .zip(&gb)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt();
        worst[3] = worst[3].max(diff / norm);
    }
    eprintln!(
        "max |cpu-gpu|: world {:.2e} self {:.2e} cost(rel) {:.2e} grad(rel) {:.2e}",
        worst[0], worst[1], worst[2], worst[3]
    );
    let colliding = a.cost.iter().filter(|&&c| c > 0.0).count();
    assert!(
        colliding > items / 10,
        "only {colliding} of {items} configurations carry collision cost"
    );
    assert!(worst[0] < 1e-4 && worst[1] < 1e-4 && worst[2] < 1e-3 && worst[3] < 1e-3);
    // `Device::clearance`, each device's own way to the clearances alone, measures what `evaluate`
    // does: the same where spheres overlap, and free where it finds them free, but within 1e-4 m
    // of touching.
    for (device, uploaded, e) in [(&cpu, &on_cpu, &a), (&gpu, &on_gpu, &b)] {
        let clear = device.clearance(uploaded, &item_world, &q, &[]).unwrap();
        for (i, c) in clear.iter().enumerate() {
            for (got, want) in [
                (c.world, e.world_clearance[i]),
                (c.self_collision, e.self_clearance[i]),
            ] {
                assert!(
                    (got - want).abs() < 1e-4 || (got > 0.0 && want > 0.0),
                    "{}: item {i}: clearance {got} where evaluate measures {want}",
                    device.name()
                );
            }
        }
    }
}

#[test]
fn evaluate_matches_cpu_for_every_obstacle_kind() {
    let Some((robot, gpu, cpu)) = setup() else {
        return;
    };
    let n = robot.dof();
    let rotation = Quat::from_euler(EulerRot::XYZ, 0.4, -0.7, 1.1);
    let center = Vec3::new(0.45, 0.0, 0.4);
    // Distance grids: a torus with an odd number of points (its last word holds one value) and a
    // box after it in the grid buffer; the last world places both, one grid shared with world 4.
    let sampled = |dims: [u32; 3], origin: Vec3, f: &dyn Fn(Vec3) -> f32| {
        let mut values = vec![];
        for k in 0..dims[2] {
            for j in 0..dims[1] {
                for i in 0..dims[0] {
                    values.push(f(origin + Vec3::new(i as f32, j as f32, k as f32) * 0.01));
                }
            }
        }
        Arc::new(SdfGrid::try_new(dims, 0.01, origin, &values).unwrap())
    };
    let torus = sampled([41, 41, 21], Vec3::new(-0.2, -0.2, -0.1), &|p| {
        Vec2::new(p.truncate().length() - 0.15, p.z).length() - 0.05
    });
    let block = Obstacle::cuboid(Vec3::ZERO, Vec3::new(0.1, 0.05, 0.04));
    let boxed = sampled([30, 20, 16], Vec3::new(-0.15, -0.1, -0.08), &|p| {
        block.distance(p).value
    });
    let grid = |grid: &Arc<SdfGrid>, center: Vec3| {
        Obstacle::new(
            Shape::Sdf { grid: grid.clone() },
            Pose::new(center, rotation),
        )
    };
    let worlds: Vec<World> = [
        vec![Obstacle::new(
            Shape::Cuboid {
                half_extents: Vec3::new(0.1, 0.2, 0.08),
            },
            Pose::new(center, rotation),
        )],
        vec![Obstacle::sphere(center, 0.15)],
        vec![Obstacle::new(
            Shape::Cylinder {
                radius: 0.1,
                half_height: 0.2,
            },
            Pose::new(center, rotation),
        )],
        vec![Obstacle::new(
            Shape::Capsule {
                radius: 0.08,
                half_length: 0.15,
            },
            Pose::new(center, rotation),
        )],
        vec![grid(&torus, center)],
        vec![
            grid(&boxed, center),
            grid(&torus, center + Vec3::new(0.0, 0.3, 0.1)),
        ],
    ]
    .into_iter()
    .map(World::new)
    .collect();
    let kinds = [
        "cuboid",
        "sphere",
        "cylinder",
        "capsule",
        "grid",
        "two grids",
    ];
    let mut rng = Rng::new(19);
    let items = 12_000;
    let q: Vec<f32> = (0..items * n)
        .map(|i| rng.range(robot.lower()[i % n], robot.upper()[i % n]))
        .collect();
    let item_world: Vec<WorldId> = (0..items).map(|i| WorldId(i % 6)).collect();
    let w = CollisionWeights {
        world: 1000.0,
        self_collision: 0.0,
        margin: 0.02,
        self_margin: 0.0,
    };
    let a = cpu
        .evaluate(&cpu.upload(&worlds).unwrap(), &item_world, &q, &w)
        .unwrap();
    let b = gpu
        .evaluate(&gpu.upload(&worlds).unwrap(), &item_world, &q, &w)
        .unwrap();
    for (kind, name) in kinds.iter().enumerate() {
        let (mut colliding, mut worst_clearance, mut worst_grad) = (0, 0.0f32, 0.0f32);
        for i in (kind..items).step_by(6) {
            colliding += usize::from(a.cost[i] > 0.0);
            worst_clearance =
                worst_clearance.max((a.world_clearance[i] - b.world_clearance[i]).abs());
            let (ga, gb) = (
                &a.gradient[i * n..(i + 1) * n],
                &b.gradient[i * n..(i + 1) * n],
            );
            let norm = ga.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.0);
            let diff = ga
                .iter()
                .zip(gb)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f32>()
                .sqrt();
            worst_grad = worst_grad.max(diff / norm);
        }
        eprintln!(
            "{name}: {colliding} colliding, clearance {worst_clearance:.2e}, grad {worst_grad:.2e}"
        );
        assert!(
            colliding > items / 6 / 20,
            "only {colliding} configurations touch the {name}"
        );
        assert!(
            worst_clearance < 1e-4 && worst_grad < 1e-3,
            "the {name} differs between devices"
        );
    }
}

#[test]
fn touches_past_the_first_word_match_cpu() {
    let Some((robot, gpu, cpu)) = setup() else {
        return;
    };
    // A ring of small balls held around the hand: the Panda's 12 links and 60 balls, so the touch
    // sets span two 64-bit words on the CPU (ball 52 on) and three 32-bit words on the GPU.
    let mut held = robot;
    for k in 0..60 {
        let angle = k as f32 * std::f32::consts::TAU / 60.0;
        let at = Vec3::new(0.12 * angle.cos(), 0.12 * angle.sin(), 0.05);
        held = held
            .attach(&AttachedObject {
                name: format!("ball {k}"),
                link: "panda_hand".into(),
                shapes: vec![Obstacle::sphere(at, 0.01)],
                touch_links: vec![],
                spheres: SphereOptions::default(),
                inertial: None,
            })
            .unwrap();
    }
    let (bare_gpu, bare_cpu) = (gpu, cpu);
    let (gpu, cpu) = (
        bare_gpu.with_robot(&held).unwrap(),
        bare_cpu.with_robot(&held).unwrap(),
    );
    let block = Obstacle::cuboid(Vec3::new(0.4, 0.0, 0.4), Vec3::new(0.25, 0.3, 0.2));
    // A ball as a distance grid beside it, sharing the world data with the touch sets.
    let (dims, origin) = ([21u32, 21, 21], Vec3::new(0.25, 0.25, 0.45));
    let mut values = vec![];
    for k in 0..dims[2] {
        for j in 0..dims[1] {
            for i in 0..dims[0] {
                let p = origin + Vec3::new(i as f32, j as f32, k as f32) * 0.01;
                values.push(p.distance(Vec3::new(0.35, 0.35, 0.55)) - 0.08);
            }
        }
    }
    let grid = Obstacle::from_grid(SdfGrid::try_new(dims, 0.01, origin, &values).unwrap());
    let mut links: Vec<String> = (40..60).map(|k| format!("ball {k}")).collect();
    links.push("panda_leftfinger".into());
    let with_touch = |obstacle: &Obstacle, touch: Touch| Obstacle {
        touch: vec![touch],
        ..obstacle.clone()
    };
    let worlds = [
        World::new(vec![block.clone(), grid.clone()]),
        World::new(vec![
            with_touch(&block, Touch::new(links)),
            with_touch(&grid, Touch::new(["ball 3", "ball 58", "panda_link7"])),
        ]),
    ];
    let n = held.dof();
    let mut rng = Rng::new(23);
    let items = 2000;
    let q: Vec<f32> = (0..items * n)
        .map(|i| rng.range(held.lower()[i % n], held.upper()[i % n]))
        .collect();
    let item_world: Vec<WorldId> = (0..items).map(|i| WorldId(i % 2)).collect();
    let w = CollisionWeights {
        world: 1000.0,
        self_collision: 0.0,
        margin: 0.02,
        self_margin: 0.0,
    };
    let a = cpu
        .evaluate(&cpu.upload(&worlds).unwrap(), &item_world, &q, &w)
        .unwrap();
    let b = gpu
        .evaluate(&gpu.upload(&worlds).unwrap(), &item_world, &q, &w)
        .unwrap();
    for i in 0..items {
        let (ga, gb) = (
            &a.gradient[i * n..(i + 1) * n],
            &b.gradient[i * n..(i + 1) * n],
        );
        let norm = ga.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.0);
        let diff = ga
            .iter()
            .zip(gb)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt();
        assert!(
            (a.world_clearance[i] - b.world_clearance[i]).abs() < 1e-4 && diff / norm < 1e-3,
            "item {i}: clearance {} vs {}",
            a.world_clearance[i],
            b.world_clearance[i]
        );
    }
    // The touches matter: the same configurations clear by more in the second world.
    let same_q = vec![WorldId(1); items];
    let touching = cpu
        .evaluate(&cpu.upload(&worlds).unwrap(), &same_q, &q, &w)
        .unwrap();
    let plain = cpu
        .evaluate(
            &cpu.upload(&worlds).unwrap(),
            &vec![WorldId(0); items],
            &q,
            &w,
        )
        .unwrap();
    let freed = (0..items)
        .filter(|&i| touching.world_clearance[i] > plain.world_clearance[i])
        .count();
    assert!(freed > 20, "the touches change only {freed} clearances");
    // So do the grid's alone, on links in either word of the second obstacle's set, with the
    // block out of reach.
    let far = Obstacle::cuboid(Vec3::new(-3.0, 0.0, 0.0), Vec3::splat(0.1));
    let clearances = |touch: Vec<Touch>| {
        let grid = Obstacle {
            touch,
            ..grid.clone()
        };
        let world = World::new(vec![far.clone(), grid]);
        let uploaded = cpu.upload(std::slice::from_ref(&world)).unwrap();
        cpu.evaluate(&uploaded, &vec![WorldId(0); items], &q, &w)
            .unwrap()
            .world_clearance
    };
    let (alone, touched) = (
        clearances(vec![]),
        clearances(vec![Touch::new(["ball 3", "ball 58", "panda_link7"])]),
    );
    let freed = (0..items).filter(|&i| touched[i] > alone[i]).count();
    assert!(
        freed > 5,
        "the grid's touches change only {freed} clearances"
    );
    // Worlds uploaded for the robot without the balls stay valid holding them, and the balls,
    // past the links their sets were built for, touch nothing.
    let hand = World::new(vec![
        with_touch(&block, Touch::new(["panda_leftfinger", "panda_hand"])),
        grid,
    ]);
    let world = std::slice::from_ref(&hand);
    let each = vec![WorldId(0); items];
    let for_held = cpu
        .evaluate(&cpu.upload(world).unwrap(), &each, &q, &w)
        .unwrap();
    for (device, bare) in [(&cpu, &bare_cpu), (&gpu, &bare_gpu)] {
        let from_bare = bare.upload(world).unwrap();
        let e = device.evaluate(&from_bare, &each, &q, &w).unwrap();
        for i in 0..items {
            assert!(
                (e.world_clearance[i] - for_held.world_clearance[i]).abs() < 1e-4,
                "{}: item {i}: {} vs {}",
                device.name(),
                e.world_clearance[i],
                for_held.world_clearance[i]
            );
        }
    }
    // A robot holding another object where the balls were cannot use the bare robot's held
    // worlds.
    let other = bare_cpu
        .robot()
        .attach(&AttachedObject {
            name: "cup".into(),
            link: "panda_hand".into(),
            shapes: vec![Obstacle::sphere(Vec3::Z * 0.1, 0.03)],
            touch_links: vec![],
            spheres: SphereOptions::default(),
            inertial: None,
        })
        .unwrap();
    let cup = bare_cpu.with_robot(&other).unwrap();
    let held_worlds = cpu.upload(&worlds).unwrap();
    assert!(matches!(
        cup.evaluate(&held_worlds, &[WorldId(1)], &q[..n], &w),
        Err(Error::Input(_))
    ));
}

/// A device derived for another robot checks worlds with grids in kernels built for that robot,
/// not in its parent's, which know nothing of what it holds: a rod held out into a solid grid
/// collides on the derived GPU device as on the CPU's, where the bare robot is clear.
#[test]
fn a_derived_device_checks_grids_with_its_own_robots_kernels() {
    let Some((robot, gpu, cpu)) = setup() else {
        return;
    };
    let q = robot.default_q();
    let hand = robot.ee_pose(q, Hand(0));
    // A solid box 20 cm wide as a grid, 30 cm out along the hand's z axis.
    let (voxel, points) = (0.02, 11usize);
    let distances: Vec<f32> = (0..points.pow(3))
        .map(|i| {
            let at = [i % points, i / points % points, i / (points * points)];
            let deep = at
                .map(|c| (c as f32 - 5.0).abs())
                .into_iter()
                .fold(0.0, f32::max);
            (deep - 5.0) * voxel
        })
        .collect();
    let grid = SdfGrid::try_new(
        [points as u32; 3],
        voxel,
        Vec3::splat(-5.0 * voxel),
        &distances,
    )
    .unwrap();
    let world = World::new(vec![Obstacle::new(
        Shape::Sdf {
            grid: Arc::new(grid),
        },
        Pose::new(
            hand.position + hand.rotation * Vec3::Z * 0.3,
            Quat::IDENTITY,
        ),
    )]);
    let (on_gpu, on_cpu) = (
        gpu.upload(std::slice::from_ref(&world)).unwrap(),
        cpu.upload(std::slice::from_ref(&world)).unwrap(),
    );
    let holding = robot
        .attach(&AttachedObject {
            name: "rod".into(),
            link: "ee_link".into(),
            shapes: vec![Obstacle::cuboid(
                Vec3::Z * 0.13,
                Vec3::new(0.01, 0.01, 0.12),
            )],
            touch_links: robot
                .hand_links(Hand(0))
                .iter()
                .map(|l| l.to_string())
                .collect(),
            spheres: SphereOptions::default(),
            inertial: None,
        })
        .unwrap();
    let weights = CollisionWeights {
        world: 1.0,
        margin: 0.02,
        ..CollisionWeights::NONE
    };
    // The device's own call among grids first: its kernels for grids are in use before another
    // device derives from it.
    let bare = cpu.evaluate(&on_cpu, &[WorldId(0)], q, &weights).unwrap();
    let bare_gpu = gpu.evaluate(&on_gpu, &[WorldId(0)], q, &weights).unwrap();
    assert!((bare_gpu.world_clearance[0] - bare.world_clearance[0]).abs() < 1e-4);
    let (held_gpu, held_cpu) = (
        gpu.with_robot(&holding).unwrap(),
        cpu.with_robot(&holding).unwrap(),
    );
    let expected = held_cpu
        .evaluate(&on_cpu, &[WorldId(0)], q, &weights)
        .unwrap();
    assert!(
        bare.world_clearance[0] > 0.02 && expected.world_clearance[0] < -0.02,
        "the bare robot clears the grid by {} m and the rod by {} m",
        bare.world_clearance[0],
        expected.world_clearance[0]
    );
    let found = held_gpu
        .evaluate(&on_gpu, &[WorldId(0)], q, &weights)
        .unwrap();
    assert!(
        (found.world_clearance[0] - expected.world_clearance[0]).abs() < 1e-4
            && (found.cost[0] - expected.cost[0]).abs() < 1e-3 * expected.cost[0],
        "the GPU finds the rod {} m from the grid at cost {}, the CPU {} m at cost {}",
        found.world_clearance[0],
        found.cost[0],
        expected.world_clearance[0],
        expected.cost[0]
    );
}

/// A small batch gives each configuration several lanes, which split its collision gradient and
/// step as one: its seeds end where they do in a batch large enough for one lane each, up to the
/// lanes' rounding.
#[test]
fn ik_lanes_step_as_one_configuration() {
    let Some((robot, gpu, _)) = setup() else {
        return;
    };
    let n = robot.dof();
    let scene = worlds(8, 4);
    let few = ik_problems(&scene, 5);
    // The same problems again and again, and half of each one's seeds kept after a short
    // screening: neither the screening (65,536 seeds) nor the seeds that go on (32,768) are few
    // enough for lanes, which up to 4,096 configurations get, and the seeds that go on have most
    // of their way to go, in lanes where there are few. An odd count of steps after the
    // screening: configurations taken from the neighbouring seed's lanes and back would cancel
    // over an even one.
    let many: Vec<IkProblem> = few.iter().cycle().take(1024).cloned().collect();
    let o = IkOptions {
        iterations: 31,
        screening: 2,
        kept: 32,
        ..IkOptions::default()
    };
    let on_gpu = gpu.upload(&scene).unwrap();
    let laned = batchplan::solve_ik(&gpu, &on_gpu, &few, &o).unwrap();
    let single = batchplan::solve_ik(&gpu, &on_gpu, &many, &o).unwrap();
    let (laned, single) = (every_seed(&laned), every_seed(&single));
    let seeds = laned.len();
    let apart = |i: usize| {
        let (a, b) = (laned[i].q, single[i].q);
        (0..n).map(|j| (a[j] - b[j]).abs()).fold(0.0, f32::max)
    };
    // The push away from obstacles moved some of them: without it the lanes would have nothing to
    // split.
    let unpushed = IkOptions {
        collision_step: 0.0,
        ..o
    };
    let plain = batchplan::solve_ik(&gpu, &on_gpu, &few, &unpushed).unwrap();
    let plain = every_seed(&plain);
    let pushed = (0..seeds).filter(|&i| laned[i].q != plain[i].q).count();
    let together = (0..seeds).filter(|&i| apart(i) < 1e-2).count();
    eprintln!("{pushed} of {seeds} seeds pushed, {together} end within 0.01 rad");
    assert!(
        pushed > seeds / 4,
        "only {pushed} of {seeds} seeds are pushed"
    );
    assert!(
        together * 100 >= seeds * 95,
        "only {together} of {seeds} seeds end where one lane each puts them"
    );
}

/// A problem's seeds share its targets, and a batch goes to the GPU in chunks of 65,536 items that
/// begin partway through a problem: every seed that succeeds reaches its own problem's target.
#[test]
fn ik_seeds_past_a_chunk_reach_their_own_targets() {
    let Some((robot, gpu, _)) = setup() else {
        return;
    };
    // 34 problems with targets of their own: the second chunk begins 1,536 seeds into the 17th
    // and runs on through the 33rd.
    let scene = worlds(34, 4);
    let problems = ik_problems(&scene, 5);
    // Every seed takes every step: chunks of seeds being screened hold whole problems.
    let o = IkOptions {
        seeds: 4000,
        iterations: 10,
        screening: 0,
        ..Default::default()
    };
    assert!(
        problems.len() * o.seeds > 2 * 65_536 && 65_536 % o.seeds != 0,
        "no chunk begins partway through a problem and goes on into the next"
    );
    let on_gpu = gpu.upload(&scene).unwrap();
    let result = batchplan::solve_ik(&gpu, &on_gpu, &problems, &o).unwrap();
    let mut past = 0;
    // Every seed, problem by problem, as the batch holds them.
    let seeds = (problems.iter().enumerate())
        .flat_map(|(p, problem)| result.seeds(p).map(move |seed| (p, problem, seed)));
    let succeeded = seeds.enumerate().filter(|(_, (_, _, seed))| seed.success);
    for (i, (p, problem, seed)) in succeeded {
        let target = problem.targets[0].expect("one hand");
        let reached = robot.ee_pose(seed.q, Hand(0)).position;
        assert!(
            (reached - target.position).length() < o.position_tolerance * 1.01,
            "seed {i} of problem {p} ends {reached} from its target {}",
            target.position
        );
        past += usize::from(i >= 65_536);
    }
    assert!(past > 100, "only {past} seeds past the first chunk succeed");
}

/// Seeds are chosen among a problem's, so a batch being screened goes to the GPU in chunks of
/// whole problems: past the first chunk too, no problem sends on more seeds than are kept.
#[test]
fn ik_screens_whole_problems_past_a_chunk() {
    let Some((_, gpu, _)) = setup() else {
        return;
    };
    let scene = worlds(34, 4);
    let problems = ik_problems(&scene, 5);
    let o = IkOptions {
        seeds: 4000,
        iterations: 10,
        ..Default::default()
    };
    assert!(
        o.screening > 0 && o.screening < o.iterations && o.kept < o.seeds,
        "nothing is screened"
    );
    assert!(
        problems.len() * o.seeds > 2 * 65_536 && 65_536 % o.seeds != 0,
        "chunks of 65,536 seeds would not split a problem"
    );
    let on_gpu = gpu.upload(&scene).unwrap();
    let solve = |o: &IkOptions| batchplan::solve_ik(&gpu, &on_gpu, &problems, o).unwrap();
    let screened = solve(&IkOptions {
        iterations: o.screening,
        screening: 0,
        ..o
    });
    let staged = solve(&o);
    let mut went_on = 0;
    for p in 0..problems.len() {
        let moved = (staged.seeds(p).zip(screened.seeds(p)))
            .filter(|(a, b)| a.q != b.q)
            .count();
        assert!(moved <= o.kept, "problem {p} sent {moved} seeds on");
        went_on += moved;
    }
    assert!(went_on > problems.len(), "only {went_on} seeds went on");
}

/// IK on the GPU solves what the CPU's does: for a Panda, and for two Pandas, more link pairs than
/// the kernels write out one by one, whose links' frames they keep in memory.
#[test]
fn ik_matches_cpu() {
    let Some((robot, gpu, cpu)) = setup() else {
        return;
    };
    let scene = worlds(64, 4);
    ik_matches_cpu_on(&robot, &gpu, &cpu, &scene, &ik_problems(&scene, 5), 0.2);
    let two = common::two_pandas().unwrap();
    let (gpu, cpu) = (common::gpu(&two).unwrap(), Device::cpu(&two).unwrap());
    let problems: Vec<IkProblem> = free_near_default(&two, &cpu, &scene, 1.0, 5)
        .iter()
        .enumerate()
        .map(|(world, q)| IkProblem {
            world: WorldId(world),
            targets: vec![Some(two.ee_pose(q, Hand(0))), Some(two.ee_pose(q, Hand(1)))],
            seed: None,
            hold: vec![],
            holding: vec![],
            tool_offsets: vec![],
        })
        .collect();
    // Both hands' targets at once: fewer seeds reach them.
    ik_matches_cpu_on(&two, &gpu, &cpu, &scene, &problems, 0.08);
}

fn ik_matches_cpu_on(
    robot: &Robot,
    gpu: &Device,
    cpu: &Device,
    scene: &[World],
    problems: &[IkProblem],
    least: f32,
) {
    let o = IkOptions::default();
    let (on_cpu, on_gpu) = (cpu.upload(scene).unwrap(), gpu.upload(scene).unwrap());
    let a = batchplan::solve_ik(cpu, &on_cpu, problems, &o).unwrap();
    let b = batchplan::solve_ik(gpu, &on_gpu, problems, &o).unwrap();
    let (a, b) = (every_seed(&a), every_seed(&b));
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
        "{}: seed successes cpu {sa} gpu {sb}, agreement {agree}/{}",
        robot.name(),
        a.len()
    );
    assert!(
        sa as f32 > least * a.len() as f32,
        "too few IK successes ({sa}) to compare"
    );
    assert!(agree as f32 >= 0.97 * a.len() as f32);
    // Every GPU success must be a real solution according to the CPU model.
    let item_problem: Vec<&IkProblem> = (problems.iter())
        .flat_map(|p| std::iter::repeat_n(p, o.seeds))
        .collect();
    let eval = cpu
        .evaluate(
            &on_cpu,
            &item_problem.iter().map(|p| p.world).collect::<Vec<_>>(),
            &configurations(&b),
            &CollisionWeights::NONE,
        )
        .unwrap();
    let succeeded = (b.iter().zip(&item_problem).enumerate()).filter(|(_, (s, _))| s.success);
    for (i, (seed, problem)) in succeeded {
        for (hand, target) in problem.targets.iter().enumerate() {
            let target = target.expect("every hand has a target");
            assert!(
                (robot.ee_pose(seed.q, Hand(hand)).position - target.position).length()
                    < o.position_tolerance * 1.01
            );
        }
        assert!(eval.collision_free(i));
    }
}

/// Every seed of `result`, problem by problem.
fn every_seed(result: &IkResult) -> Vec<IkSeed<'_>> {
    (0..result.iter().len())
        .flat_map(|p| result.seeds(p))
        .collect()
}

/// The final configurations of `seeds`, back to back.
fn configurations(seeds: &[IkSeed]) -> Vec<f32> {
    seeds.iter().flat_map(|seed| seed.q).copied().collect()
}

/// A configuration of `robot` within `spread` of its default and 0.05 of its limits in each world
/// of `scene`, free of collision there.
fn free_near_default(
    robot: &Robot,
    cpu: &Device,
    scene: &[World],
    spread: f32,
    seed: u64,
) -> Vec<Vec<f32>> {
    let worlds = cpu.upload(scene).unwrap();
    let mut rng = Rng::new(seed);
    let n = robot.dof();
    (0..scene.len())
        .map(WorldId)
        .map(|world| {
            loop {
                // Short of the limits, where optimized paths would be clamped.
                let q: Vec<f32> = (0..n)
                    .map(|j| {
                        let (lower, upper) = (robot.lower()[j] + 0.05, robot.upper()[j] - 0.05);
                        let near = robot.default_q()[j];
                        rng.range(lower.max(near - spread), upper.min(near + spread))
                    })
                    .collect();
                let e = cpu
                    .evaluate(&worlds, &[world], &q, &CollisionWeights::NONE)
                    .unwrap();
                if e.collision_free(0) {
                    break q;
                }
            }
        })
        .collect()
}

/// One IK step of hands that share joints, which IK solves as one stacked system, matches the
/// CPU's element-wise: the Panda's hand and a second hand at its fourth link, on tabletops whose
/// collision push moves the arm too.
#[test]
fn ik_steps_of_hands_sharing_joints_match_cpu() {
    if setup().is_none() {
        return;
    }
    let options = RobotOptions {
        ee_links: vec!["panda_hand".into(), "panda_link4".into()],
        ..common::panda_options()
    };
    let robot = Robot::load(common::asset("franka/franka_panda.urdf"), &options).unwrap();
    let (gpu, cpu) = (common::gpu(&robot).unwrap(), Device::cpu(&robot).unwrap());
    let scene = worlds(32, 6);
    let mut rng = Rng::new(7);
    let random = |rng: &mut Rng| -> Vec<f32> {
        (0..robot.dof())
            .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
            .collect()
    };
    let problems: Vec<IkProblem> = (0..scene.len())
        .map(WorldId)
        .map(|world| {
            let aim = random(&mut rng);
            IkProblem {
                world,
                targets: vec![
                    Some(robot.ee_pose(&aim, Hand(0))),
                    Some(robot.ee_pose(&aim, Hand(1))),
                ],
                seed: Some(random(&mut rng)),
                hold: vec![],
                holding: vec![],
                tool_offsets: vec![],
            }
        })
        .collect();
    // The GPU's rounding grows with the step (about 1.7e-4 of it): a 0.3 rad step keeps the bound.
    let o = IkOptions {
        seeds: 1,
        iterations: 1,
        max_step: 0.3,
        ..IkOptions::default()
    };
    let (on_cpu, on_gpu) = (cpu.upload(&scene).unwrap(), gpu.upload(&scene).unwrap());
    let a = batchplan::solve_ik(&cpu, &on_cpu, &problems, &o).unwrap();
    let b = batchplan::solve_ik(&gpu, &on_gpu, &problems, &o).unwrap();
    let (a, b) = (
        configurations(&every_seed(&a)),
        configurations(&every_seed(&b)),
    );
    let seeds = problems.iter().flat_map(|p| p.seed.clone().expect("given"));
    let moved = a
        .iter()
        .zip(seeds)
        .fold(0.0f32, |m, (x, s)| m.max((x - s).abs()));
    let apart = a
        .iter()
        .zip(&b)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
    eprintln!("one step moves joints up to {moved:.3} rad; |cpu-gpu| at most {apart:.2e}");
    assert!(moved > 0.05, "the step moves the arm ({moved})");
    assert!(apart < 1e-4, "one IK step differs by {apart} rad");
}

/// With tool offsets, IK on the GPU reads each seed's position error at the tools, as the CPU does,
/// and succeeds by it: two Pandas, whose hands it solves apart, a Panda with a second hand at its
/// fourth link, whose hands it stacks, and two dense UR5e arms, whose larger links it clusters
/// (`dense_two_ur5es`), each hand with a tool off it and turned, aimed where a random configuration
/// puts the tools, and again with tools that only turn the hands, which the GPU reads without a
/// tool's arm. Without steps both devices read the same seeds; with the default steps each reads
/// its own solutions.
#[test]
fn ik_errors_at_tools_match_cpu() {
    if setup().is_none() {
        return;
    }
    let stacked = RobotOptions {
        ee_links: vec!["panda_hand".into(), "panda_link4".into()],
        ..common::panda_options()
    };
    let robots = [
        common::two_pandas().unwrap(),
        Robot::load(common::asset("franka/franka_panda.urdf"), &stacked).unwrap(),
        dense_two_ur5es(),
    ];
    let moved = [
        Pose::new(Vec3::new(0.1, -0.2, 0.4), Quat::from_rotation_y(0.7)),
        Pose::new(Vec3::new(0.0, 0.0, 0.3), Quat::from_rotation_z(0.5)),
    ];
    let turned = moved.map(|tool| Pose::new(Vec3::ZERO, tool.rotation));
    let scene = worlds(16, 8);
    let still = IkOptions {
        iterations: 0,
        screening: 0,
        ..IkOptions::default()
    };
    let cases = robots.iter().flat_map(|r| [(r, moved), (r, turned)]);
    for (robot, tools) in cases {
        let (gpu, cpu) = (common::gpu(robot).unwrap(), Device::cpu(robot).unwrap());
        let (on_cpu, on_gpu) = (cpu.upload(&scene).unwrap(), gpu.upload(&scene).unwrap());
        let mut rng = Rng::new(9);
        let problems: Vec<IkProblem> = (0..scene.len())
            .map(WorldId)
            .map(|world| {
                let aim: Vec<f32> = (0..robot.dof())
                    .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
                    .collect();
                let tool_at = |h: usize| robot.ee_pose(&aim, Hand(h)).mul_pose(tools[h]);
                IkProblem {
                    world,
                    targets: vec![Some(tool_at(0)), Some(tool_at(1))],
                    seed: None,
                    hold: vec![],
                    holding: vec![],
                    tool_offsets: tools.iter().copied().map(Some).collect(),
                }
            })
            .collect();
        // The largest distance of a tool from its target at configuration `q` of problem `p`.
        let off = |q: &[f32], p: &IkProblem| {
            let targets = (p.targets.iter().enumerate()).filter_map(|(h, t)| Some((h, (*t)?)));
            let tool_at = |h: usize| robot.ee_pose(q, Hand(h)).mul_pose(tools[h]).position;
            targets.fold(0.0f32, |m, (h, t)| m.max(tool_at(h).distance(t.position)))
        };
        for o in [still, IkOptions::default()] {
            let a = batchplan::solve_ik(&cpu, &on_cpu, &problems, &o).unwrap();
            let b = batchplan::solve_ik(&gpu, &on_gpu, &problems, &o).unwrap();
            let (a, b) = (every_seed(&a), every_seed(&b));
            let count = |seeds: &[IkSeed]| seeds.iter().filter(|s| s.success).count();
            eprintln!(
                "{}, tools at {}, {} steps: seed successes cpu {} gpu {} of {}",
                robot.name(),
                tools[0].position,
                o.iterations,
                count(&a),
                count(&b),
                a.len()
            );
            if o.iterations == 0 {
                assert_eq!(
                    configurations(&a),
                    configurations(&b),
                    "both devices draw the same seeds"
                );
                let apart = (a.iter().zip(&b)).fold(0.0f32, |m, (x, y)| {
                    m.max((x.rotation_error - y.rotation_error).abs())
                });
                // Drivers' `atan2` is good to about 1e-4 rad.
                assert!(apart < 2e-4, "rotation errors differ by {apart} rad");
            } else {
                assert!(count(&a) > 0 && count(&b) > 0, "no seed reaches its tools");
            }
            let item_problem: Vec<&IkProblem> = (problems.iter())
                .flat_map(|p| std::iter::repeat_n(p, o.seeds))
                .collect();
            for (name, r) in [("cpu", &a), ("gpu", &b)] {
                let seeds = r.iter().zip(&item_problem).enumerate();
                for (k, (seed, &problem)) in seeds {
                    let read = seed.position_error;
                    let tool = off(seed.q, problem);
                    assert!(
                        (read - tool).abs() < 1e-5,
                        "{name}, {} steps: seed {k} reads {read} m, its tools are {tool} m off",
                        o.iterations
                    );
                    assert!(
                        !seed.success || tool < o.position_tolerance * 1.01,
                        "{name}: seed {k} succeeds with its tools {tool} m off"
                    );
                }
            }
        }
    }
}

#[test]
fn gpu_plans_are_collision_free_under_cpu_check() {
    let Some((robot, gpu, cpu)) = setup() else {
        return;
    };
    let n = robot.dof();
    let scene = worlds(128, 6);
    let problems = ik_problems(&scene, 7);
    let (on_cpu, on_gpu) = (cpu.upload(&scene).unwrap(), gpu.upload(&scene).unwrap());
    let ik = batchplan::solve_ik(&gpu, &on_gpu, &problems, &IkOptions::default()).unwrap();
    let plan_problems: Vec<PlanProblem> = (problems.iter().zip(ik.iter()))
        .filter_map(|(problem, solutions)| {
            Some(PlanProblem {
                world: problem.world,
                ..PlanProblem::new(robot.default_q(), solutions?.best())
            })
        })
        .collect();
    let o = PlanOptions::default();
    let result = batchplan::plan(&gpu, &on_gpu, &plan_problems, &o).unwrap();
    let solved = result.iter().filter(Result::is_ok).count();
    eprintln!(
        "ik solved {}/{}; planned {solved}/{}",
        plan_problems.len(),
        problems.len(),
        plan_problems.len()
    );
    assert!(
        plan_problems.len() >= problems.len() * 3 / 4,
        "IK solved only {} of {}",
        plan_problems.len(),
        problems.len()
    );
    assert!(solved as f32 >= 0.8 * plan_problems.len() as f32);

    // Independent check: the CPU model on the timed trajectory, sampled 4x denser per span than
    // the planner's validation.
    let per_span = (o.validate_substeps * 4) as f32;
    let (mut dense, mut dense_world) = (vec![], vec![]);
    let planned = (plan_problems.iter().zip(result.iter()))
        .filter_map(|(prob, answer)| Some((prob, answer.ok()?.path)));
    for (prob, cp) in planned {
        let trajectory = Trajectory::try_new(&robot, cp, 1.0).unwrap();
        trajectory.check(&robot).unwrap();
        let samples = trajectory
            .sample(per_span / trajectory.knot_interval)
            .unwrap();
        let (first, last) = (
            &samples.positions[..n],
            &samples.positions[samples.positions.len() - n..],
        );
        assert!(
            first == &prob.start[..] && last == prob.goal.joints().unwrap(),
            "the trajectory does not run start to goal"
        );
        dense.extend(&samples.positions);
        dense_world.extend(std::iter::repeat_n(prob.world, samples.len()));
    }
    let eval = cpu
        .evaluate(&on_cpu, &dense_world, &dense, &CollisionWeights::NONE)
        .unwrap();
    let worst = eval
        .world_clearance
        .iter()
        .chain(&eval.self_clearance)
        .fold(f32::INFINITY, |m, &v| m.min(v));
    eprintln!(
        "worst clearance along {} dense samples: {worst:.4} m",
        dense_world.len()
    );
    assert!(worst > -2e-3, "trajectory penetrates by {worst}");
}

/// The direction of each path's `step`-th L-BFGS step, scaled to its largest entry (the line
/// search only scales it). The first step has no history, so it is the negative gradient; later
/// ones come from the two-loop recursion. Also returns a mask of values a joint limit clamped
/// (those carry no direction information).
/// A ball where each of each problem's hands passes halfway along its straight line, so every
/// search detours and the problem is optimized; problems whose ends a ball touches are dropped.
/// Each problem has a world of its own.
fn block_straight_lines(
    robot: &Robot,
    scene: &mut [World],
    problems: Vec<PlanProblem>,
) -> Vec<PlanProblem> {
    for p in &problems {
        let middle: Vec<f32> = p
            .start
            .iter()
            .zip(p.goal.joints().unwrap())
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        for hand in 0..robot.hands() {
            let center = robot.ee_pose(&middle, Hand(hand)).position;
            scene[p.world.0].add(Obstacle::sphere(center, 0.1));
        }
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

/// Every seed's control points back to back, problem by problem, `per_path` values each, a seed
/// without a path as zeros: the layout the step and cost comparisons index. No searched path here
/// needs more control points than the options give.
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

/// Each path's step `step` of the optimizer, scaled to its largest entry. The line search scales
/// each L-BFGS step, so steps compare by direction, not position: step 1 is the negative gradient,
/// later steps the two-loop recursion. Outcomes compare through the full trajectory cost
/// (`trajopt_lowers_the_cost_as_far_as_the_cpu`).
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

#[test]
fn trajopt_directions_match_cpu_element_wise() {
    let Some((robot, gpu, cpu)) = setup() else {
        return;
    };
    let mut worlds = worlds(64, 8);
    let goals = ik_problems(&worlds, 9);
    let ik = batchplan::solve_ik(
        &cpu,
        &cpu.upload(&worlds).unwrap(),
        &goals,
        &common::fixture_ik(),
    )
    .unwrap();
    let reaches: Vec<PlanProblem> = (goals.iter().zip(ik.iter()))
        .filter_map(|(goal, solutions)| {
            Some(PlanProblem {
                world: goal.world,
                ..PlanProblem::new(robot.default_q(), solutions?.best())
            })
        })
        .collect();
    let problems = block_straight_lines(&robot, &mut worlds, reaches);
    // Two Pandas, whose kernels keep their links' frames in memory: all their paths a lane a
    // sample, and the first seven problems' eight lanes a sample (`lanes_for`).
    let (two, mut two_worlds) = (common::two_pandas().unwrap(), self::worlds(64, 8));
    let (two_gpu, two_cpu) = (common::gpu(&two).unwrap(), Device::cpu(&two).unwrap());
    let two_problems = two_hand_reaches(&two, &two_cpu, &mut two_worlds, 9);
    let o = PlanOptions {
        seeds: 8,
        ..Default::default()
    };
    let cases = [
        (&cpu, &gpu, &worlds, &problems[..], 48),
        (&two_cpu, &two_gpu, &two_worlds, &two_problems[..], 48),
        (&two_cpu, &two_gpu, &two_worlds, &two_problems[..7], 24),
    ];
    // Step 1 follows the gradient; step 4 the two-loop recursion over three remembered steps.
    for (cpu, gpu, worlds, problems, least) in cases {
        for step in [1, 4] {
            let (worst, compared, optimized) =
                directions_apart(cpu, gpu, worlds, problems, &o, step);
            assert!(
                optimized >= least,
                "step {step}: only {optimized} paths optimized"
            );
            assert!(
                compared > optimized / 2,
                "step {step}: only {compared} of {optimized} paths moved without clamping"
            );
            assert!(
                worst < 1e-2,
                "step {step}: directions differ by {worst} of their largest entry"
            );
        }
    }
}

/// Plans from `robot`'s default to a configuration anywhere in each of `scene`'s worlds, the
/// straight line of each hand blocked by a ball (`block_straight_lines`).
fn two_hand_reaches(
    robot: &Robot,
    cpu: &Device,
    scene: &mut [World],
    seed: u64,
) -> Vec<PlanProblem> {
    let goals = free_near_default(robot, cpu, scene, std::f32::consts::TAU, seed);
    let reaches = goals
        .into_iter()
        .enumerate()
        .map(|(world, goal)| PlanProblem {
            world: WorldId(world),
            ..PlanProblem::new(robot.default_q(), goal)
        })
        .collect();
    block_straight_lines(robot, scene, reaches)
}

/// How far apart the CPU's and the GPU's `step`-th directions are (`step_directions`): the largest
/// difference of their entries over the paths no joint limit clamped, how many paths those are,
/// and the paths optimized.
fn directions_apart(
    cpu: &Device,
    gpu: &Device,
    worlds: &[World],
    problems: &[PlanProblem],
    o: &PlanOptions,
    step: u32,
) -> (f32, usize, usize) {
    let per_path = o.control_points * cpu.robot().dof();
    let (a, clamped_a) = step_directions(cpu, worlds, problems, o, step);
    let (b, clamped_b) = step_directions(gpu, worlds, problems, o, step);
    let (mut worst, mut compared) = (0.0f32, 0);
    let moved = |g: &[f32]| g.iter().any(|&v| v != 0.0);
    for (p, (ga, gb)) in a.chunks(per_path).zip(b.chunks(per_path)).enumerate() {
        if (0..per_path).any(|i| clamped_a[p * per_path + i] || clamped_b[p * per_path + i])
            || !moved(ga)
        {
            continue;
        }
        worst = ga
            .iter()
            .zip(gb)
            .fold(worst, |m, (x, y)| m.max((x - y).abs()));
        compared += 1;
    }
    // Problems searched to within a few percent of the straight line are not optimized.
    let optimized = a.chunks(per_path).filter(|g| moved(g)).count();
    eprintln!(
        "step {step}: worst |cpu-gpu| of directions scaled to their largest entry, {compared} of {optimized} \
         optimized paths: {worst:.2e}"
    );
    (worst, compared, optimized)
}

/// Constrained problems' directions match the CPU's too, their constraints' cost and gradient
/// twins of each other: the gripper within 5° of straight down on reaches past a pillar, and two
/// arms carrying a tray level, the right hand pinned in the left's frame, whose gradient runs
/// through both hands' Jacobians.
#[test]
fn constrained_trajopt_directions_match_cpu_element_wise() {
    let Some((_, gpu, cpu)) = setup() else {
        return;
    };
    let o = PlanOptions {
        seeds: 4,
        ..Default::default()
    };
    let scene = vec![common::pillar_scene()];
    let reaching = cpu.upload(&scene).unwrap();
    let (start, goals) = common::upright_reaches(&cpu, &reaching, 48, &mut Rng::new(6)).unwrap();
    let upright = HandConstraint {
        tilt: 5f32.to_radians(),
        ..HandConstraint::new(
            Hand(0),
            batchplan::Pose::new(Vec3::ZERO, common::upright(0.0)),
        )
    };
    let uprights: Vec<PlanProblem> = goals
        .into_iter()
        .map(|g| PlanProblem {
            constraints: vec![upright],
            ..PlanProblem::new(start.clone(), g)
        })
        .collect();
    let two = common::two_pandas().unwrap();
    let (two_cpu, two_gpu) = (Device::cpu(&two).unwrap(), common::gpu(&two).unwrap());
    let tray = vec![common::tray_scene()];
    let carrying = two_cpu.upload(&tray).unwrap();
    let common::TrayCarries {
        start,
        place,
        goals,
    } = common::tray_carries(&two_cpu, &carrying).unwrap();
    let carried = common::carried_level(place, 5f32.to_radians()).to_vec();
    let carries: Vec<PlanProblem> = goals
        .into_iter()
        .map(|g| PlanProblem {
            constraints: carried.clone(),
            ..PlanProblem::new(start.clone(), g)
        })
        .collect();
    // Step 1 checks the constraints' gradient. A step's direction doesn't show how far its line
    // search went, so their cost there shows from the next step on: the first search's at step 2,
    // the third's at step 4. Each step also turns on where the last landed, and an upright reach's
    // first step can cancel a constraint gradient of thousands down to a few: the constraint's
    // stiffness then turns f32 differences in where steps land into thousandths of the next
    // gradient, compounding. By step 4 the CPU against itself, its gradients perturbed by 1e-5, is
    // 1.1e-2 apart on the M4 Pro and 8.6e-3 on the Ryzen, and RADV (Mesa 26.0.8) against the CPU
    // 1.9e-2, so the reaches stop at step 2. The carries, 2.5e-4 apart by that measure at step 5,
    // go on to step 4.
    let cases = [
        (&cpu, &gpu, &scene, &uprights, 48, 2),
        (&two_cpu, &two_gpu, &tray, &carries, 12, 4),
    ];
    for (cpu, gpu, worlds, problems, least, last) in cases {
        let steps = [(1, 1e-3), (2, 1e-2), (4, 1e-2)];
        for (step, bound) in steps.into_iter().filter(|&(step, _)| step <= last) {
            let (worst, compared, optimized) =
                directions_apart(cpu, gpu, worlds, problems, &o, step);
            assert!(
                optimized >= least && compared > optimized / 2,
                "step {step}: {compared} of {optimized} paths compared"
            );
            assert!(
                worst < bound,
                "step {step}: directions differ by {worst} of their largest entry"
            );
        }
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

#[test]
fn trajopt_lowers_the_cost_as_far_as_the_cpu() {
    // The optimizers' line searches and directions, checked through what they achieve: the full
    // trajectory cost after optimization, computed independently on the CPU.
    let Some((robot, gpu, cpu)) = setup() else {
        return;
    };
    // Two sets of scenes, pooled: one alone leaves the bound below little room.
    let sets = [(12, 13), (22, 23)].map(|(obstacles, targets)| {
        let mut scene = worlds(32, obstacles);
        let goals = ik_problems(&scene, targets);
        let ik = batchplan::solve_ik(
            &cpu,
            &cpu.upload(&scene).unwrap(),
            &goals,
            &IkOptions::default(),
        )
        .unwrap();
        let reaches: Vec<PlanProblem> = (goals.iter().zip(ik.iter()))
            .filter_map(|(goal, solutions)| {
                Some(PlanProblem {
                    world: goal.world,
                    ..PlanProblem::new(robot.default_q(), solutions?.best())
                })
            })
            .collect();
        let problems = block_straight_lines(&robot, &mut scene, reaches);
        (scene, problems)
    });
    let (start, a, b) = costs_after_optimizing(&cpu, &gpu, &sets);
    assert!(
        a < 0.2 * start && b < 0.2 * start,
        "optimization barely lowered the cost: {start} -> {a}, {b}"
    );
    // The devices round differently, and a rounding's worth of change moves a set's total by up
    // to 1.7% either way; over both sets the GPU ended at most 0.3% above the CPU through such
    // changes. A GPU that ended a path's optimization at any search that found nothing better,
    // where only a steepest-descent one ends it, ended 13% above.
    assert!(
        b - a < 0.02 * a,
        "the GPU ends at a higher cost than the CPU: {b} against {a}"
    );
    // Two Pandas, whose kernels keep their links' frames in memory.
    let two = common::two_pandas().unwrap();
    let (two_gpu, two_cpu) = (common::gpu(&two).unwrap(), Device::cpu(&two).unwrap());
    let mut scene = worlds(32, 12);
    let problems = two_hand_reaches(&two, &two_cpu, &mut scene, 13);
    let (start, a, b) = costs_after_optimizing(&two_cpu, &two_gpu, &[(scene, problems)]);
    assert!(
        a < 0.2 * start && b < 0.2 * start,
        "two Pandas: optimization barely lowered the cost: {start} -> {a}, {b}"
    );
    assert!(
        b - a < 0.02 * a,
        "two Pandas: the GPU ends at a higher cost than the CPU: {b} against {a}"
    );
}

/// The full trajectory cost, summed over `sets` of worlds and problems, of the paths seeded,
/// optimized on `cpu` and optimized on `gpu`.
fn costs_after_optimizing(
    cpu: &Device,
    gpu: &Device,
    sets: &[(Vec<World>, Vec<PlanProblem>)],
) -> (f64, f64, f64) {
    let robot = cpu.robot();
    let n = robot.dof();
    let (mut start, mut a, mut b, mut paths) = (0.0, 0.0, 0.0, 0);
    for (scene, problems) in sets {
        let on_cpu = cpu.upload(scene).unwrap();
        let o = PlanOptions {
            seeds: 8,
            ..Default::default()
        };
        let (points, k) = (o.control_points, o.samples_per_span);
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
                            .map(|t| f64::from(o.velocity_weight) * (p(t + 1, j) - p(t, j)).powi(2))
                            .sum::<f64>();
                        smooth += (1..points - 1)
                            .map(|t| {
                                f64::from(o.acceleration_weight)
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
        let seeds =
            batchplan::plan(cpu, &on_cpu, problems, &PlanOptions { iterations: 0, ..o }).unwrap();
        let seeds = back_to_back(&seeds, per_path);
        let on_cpu_paths = batchplan::plan(cpu, &on_cpu, problems, &o).unwrap();
        let on_cpu_paths = back_to_back(&on_cpu_paths, per_path);
        let on_gpu_paths = batchplan::plan(gpu, &gpu.upload(scene).unwrap(), problems, &o).unwrap();
        let on_gpu_paths = back_to_back(&on_gpu_paths, per_path);
        start += cost(&seeds);
        a += cost(&on_cpu_paths);
        b += cost(&on_gpu_paths);
        paths += seeds.len() / (points * n);
    }
    eprintln!(
        "{}: trajectory cost of {paths} paths: seeds {start:.0}, CPU {a:.0}, GPU {b:.0}",
        robot.name()
    );
    (start, a, b)
}

struct PublicSelfRef {
    cost: f32,
    smin: f32,
    closest: Option<[String; 2]>,
    contacts: Vec<([String; 2], f32)>,
}

/// Independent public-API all-pairs self-collision reference built from `robot.link_pose` and
/// `robot.collision_model()` without touching any spatial cluster bounds.
fn public_all_pairs_self(
    robot: &Robot,
    q: &[f32],
    w: &CollisionWeights,
    within: f32,
) -> PublicSelfRef {
    let model = robot.collision_model();
    let links: Vec<&str> = robot.link_names();
    let placed: Vec<Vec<(Vec3, f32)>> = links
        .iter()
        .map(|&name| {
            let Some(spheres) = model.spheres.get(name) else {
                return vec![];
            };
            let buf = model
                .self_collision_buffer
                .get(name)
                .copied()
                .unwrap_or(0.0);
            let pose = robot.link_pose(q, name).expect("link exists");
            spheres
                .iter()
                .map(|s| {
                    (
                        pose.position + pose.rotation * Vec3::new(s[0], s[1], s[2]),
                        s[3] + buf,
                    )
                })
                .collect()
        })
        .collect();
    let mut cost = 0.0f32;
    let mut smin = 1e30f32;
    let mut closest = None;
    let mut contacts = Vec::new();
    for a in 0..links.len() {
        if placed[a].is_empty() {
            continue;
        }
        for b in a + 1..links.len() {
            if placed[b].is_empty() || model.ignores(links[a], links[b]) {
                continue;
            }
            let mut pair_min = 1e30f32;
            for &(ca, ra) in &placed[a] {
                for &(cb, rb) in &placed[b] {
                    let d = (ca - cb).length() - ra - rb;
                    if d < smin {
                        smin = d;
                        closest = Some([links[a].to_string(), links[b].to_string()]);
                    }
                    pair_min = pair_min.min(d);
                    let pen = w.self_margin - d;
                    if pen > 0.0 {
                        cost += w.self_collision * pen * pen;
                    }
                }
            }
            if pair_min < within {
                contacts.push(([links[a].to_string(), links[b].to_string()], pair_min));
            }
        }
    }
    contacts.sort_by(|a, b| a.1.total_cmp(&b.1));
    PublicSelfRef {
        cost,
        smin,
        closest,
        contacts,
    }
}

/// Two UR5e arms of 512 spheres each, whose larger links hold more than 64 and so are clustered,
/// and whose link pairs are more than 64, so that the GPU stores their frames.
fn dense_two_ur5es() -> Robot {
    let ur5e_path = common::asset("ur5e/ur_description/urdf/ur5e.urdf");
    let one = Robot::load(
        &ur5e_path,
        &RobotOptions {
            spheres: SphereOptions {
                budget: Some(512),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .expect("dense UR5e loads");
    let two_model = CollisionModel::assemble(&[
        ("left_", one.collision_model()),
        ("right_", one.collision_model()),
    ]);
    let arm = |prefix: &str, y: f32| Part {
        path: ur5e_path.clone().into(),
        prefix: prefix.into(),
        base: Pose::new(Vec3::new(0.0, y, 0.0), Quat::IDENTITY),
    };
    Robot::assemble(
        &[arm("left_", 0.35), arm("right_", -0.35)],
        &RobotOptions {
            ee_links: vec!["left_tool0".into(), "right_tool0".into()],
            collision_model: Some(two_model),
            ..Default::default()
        },
    )
    .expect("dense two-UR5e assembles")
}

/// Multi-cluster links (> 64 spheres/link, > 64 checked link pairs so the GPU enters
/// `self_pair_collision`) match an independent all-pairs reference and CPU across cost, gradient,
/// exact clearance (same winning link pair), named contacts, and IK, at both multi-lane and
/// single-lane GPU batch sizes — covering overlapping cluster bounds, links in contact, a quartic
/// mimic joint, and a dense held object attached to a clustered link.
#[test]
fn clustered_links_match_all_pairs_and_cpu() {
    let Some(_) = setup() else {
        return;
    };
    let two_ur5e = dense_two_ur5es();

    // Pick a moving link with > 64 spheres to attach a dense (> 64 spheres) held object to.
    let clustered_link = two_ur5e
        .collision_model()
        .spheres
        .iter()
        .find(|(name, s)| !name.contains("base") && s.len() > 64)
        .expect("two_ur5e has moving links with > 64 spheres")
        .0
        .clone();
    let with_held = two_ur5e
        .attach(&AttachedObject {
            name: "dense_bar".into(),
            link: clustered_link,
            shapes: vec![Obstacle::cuboid(
                Vec3::new(0.0, 0.06, 0.18),
                Vec3::new(0.025, 0.025, 0.08),
            )],
            touch_links: vec![],
            spheres: SphereOptions {
                tolerance: 0.0045,
                ..Default::default()
            },
            inertial: None,
        })
        .expect("dense bar attaches");
    assert!(
        with_held
            .collision_model()
            .spheres
            .get("dense_bar")
            .expect("attached spheres")
            .len()
            > 64,
        "attached object must exceed 64 spheres to span multiple clusters"
    );

    // Quartic mimic-joint gripper: 80 spheres (> 64 -> 3 clusters) on four moving mimic links and
    // two spheres on the remaining links so every link pair stays checked (> 64 pairs -> GPU
    // `frames_in_aux` + `self_pair_collision` + `HAS_NONLINEAR_MIMICS`).
    let mimic_path = common::asset("menagerie/robotiq_2f85/2f85.xml");
    let bare = Robot::load(
        &mimic_path,
        &RobotOptions {
            collision_model: Some(CollisionModel::default()),
            ..Default::default()
        },
    )
    .expect("2f85 loads");
    let mimic_spheres = bare
        .link_names()
        .into_iter()
        .enumerate()
        .map(|(li, name)| {
            let count = if li % 3 == 1 { 80 } else { 2 };
            let list: Vec<[f32; 4]> = (0..count)
                .map(|k| {
                    let t = k as f32 / (count - 1).max(1) as f32;
                    [
                        0.008 * (t - 0.5),
                        0.014 * (t - 0.5),
                        0.05 * (t - 0.5),
                        0.002 + 0.002 * t,
                    ]
                })
                .collect();
            (name.to_string(), list)
        })
        .collect();
    let mimic = Robot::load(
        &mimic_path,
        &RobotOptions {
            collision_model: Some(CollisionModel {
                spheres: mimic_spheres,
                ..Default::default()
            }),
            ..Default::default()
        },
    )
    .expect("clustered 2f85 loads");

    let base_gpu = common::gpu(&two_ur5e).expect("GPU device");
    let base_cpu = Device::cpu(&two_ur5e).expect("CPU device");
    let held_gpu = base_gpu.with_robot(&with_held).expect("GPU with held");
    let held_cpu = base_cpu.with_robot(&with_held).expect("CPU with held");
    let mimic_gpu = common::gpu(&mimic).expect("GPU mimic");
    let mimic_cpu = Device::cpu(&mimic).expect("CPU mimic");

    let w = CollisionWeights {
        world: 0.0,
        self_collision: 100.0,
        margin: 0.0,
        self_margin: 0.02,
    };
    let within = 0.05;
    let empty = [World::default()];

    let cases: [(&str, &Robot, &Device, &Device, usize); 3] = [
        ("two_ur5e", &two_ur5e, &base_cpu, &base_gpu, 4160),
        ("two_ur5e_held", &with_held, &held_cpu, &held_gpu, 256),
        ("2f85_mimic", &mimic, &mimic_cpu, &mimic_gpu, 256),
    ];
    for (label, robot, cpu, gpu, large_n) in cases {
        let dense_links = robot
            .collision_model()
            .spheres
            .values()
            .filter(|s| s.len() > 64)
            .count();
        assert!(
            dense_links >= 2,
            "{label}: expected >= 2 links with > 64 spheres, got {dense_links}"
        );
        let n = robot.dof();
        let mut rng = Rng::new(53);
        let q: Vec<f32> = (0..large_n)
            .flat_map(|_| {
                (0..n)
                    .map(|j| {
                        rng.range(
                            robot.lower()[j].max(-std::f32::consts::PI),
                            robot.upper()[j].min(std::f32::consts::PI),
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let iw = vec![WorldId(0); large_n];
        let on_cpu = cpu.upload(&empty).unwrap();
        let on_gpu = gpu.upload(&empty).unwrap();

        // Check both multi-lane (256 items <= 4096) and single-lane (`large_n` > 4096 for two_ur5e).
        let batch_sizes: Vec<usize> = if large_n > 256 {
            vec![256, large_n]
        } else {
            vec![large_n]
        };
        for count in batch_sizes {
            let ec = cpu
                .evaluate(&on_cpu, &iw[..count], &q[..count * n], &w)
                .unwrap();
            let eg = gpu
                .evaluate(&on_gpu, &iw[..count], &q[..count * n], &w)
                .unwrap();
            let (mut worst_s, mut worst_c, mut worst_g) = (0.0f32, 0.0f32, 0.0f32);
            let mut colliding = 0usize;
            for i in 0..count {
                worst_s = worst_s.max((ec.self_clearance[i] - eg.self_clearance[i]).abs());
                worst_c = worst_c.max((ec.cost[i] - eg.cost[i]).abs() / ec.cost[i].abs().max(1.0));
                let (ga, gb) = (
                    &ec.gradient[i * n..(i + 1) * n],
                    &eg.gradient[i * n..(i + 1) * n],
                );
                let norm = ga.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.0);
                let diff = ga
                    .iter()
                    .zip(gb)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f32>()
                    .sqrt();
                worst_g = worst_g.max(diff / norm);
                colliding += usize::from(ec.self_clearance[i] < 0.0);
            }
            assert!(
                colliding >= count / 10,
                "{label} ({count}): only {colliding} colliding configs"
            );
            assert!(
                worst_s < 1e-4 && worst_c < 1e-3 && worst_g < 1e-3,
                "{label} ({count}): CPU vs GPU diff: self {worst_s:.2e}, cost {worst_c:.2e}, grad {worst_g:.2e}"
            );

            // Independent all-pairs reference + named contacts on the first 64 configurations.
            if count == 256 {
                let check_n = 64;
                // Wide self_margin keeps link bounding spheres from standing in for positive
                // clearances, so every configuration reports its exact closest sphere-pair gap.
                let exact_w = CollisionWeights {
                    self_margin: 10.0,
                    ..CollisionWeights::NONE
                };
                let exc = cpu
                    .evaluate(&on_cpu, &iw[..check_n], &q[..check_n * n], &exact_w)
                    .unwrap();
                let exg = gpu
                    .evaluate(&on_gpu, &iw[..check_n], &q[..check_n * n], &exact_w)
                    .unwrap();
                let cpu_contacts = cpu
                    .contacts(&on_cpu, &iw[..check_n], &q[..check_n * n], within, &[])
                    .unwrap();
                let gpu_contacts = gpu
                    .contacts(&on_gpu, &iw[..check_n], &q[..check_n * n], within, &[])
                    .unwrap();
                let mut ref_hits = 0usize;
                for i in 0..check_n {
                    let PublicSelfRef {
                        cost: ref_cost,
                        smin: ref_smin,
                        closest: ref_closest,
                        contacts: ref_contacts,
                    } = public_all_pairs_self(robot, &q[i * n..(i + 1) * n], &w, within);
                    ref_hits += usize::from(ref_smin < 0.0);
                    assert!(
                        (exc.self_clearance[i] - ref_smin).abs() < 1e-4
                            && (exg.self_clearance[i] - ref_smin).abs() < 1e-4,
                        "{label}[{i}]: exact self_clearance cpu={} gpu={} ref={ref_smin}",
                        exc.self_clearance[i],
                        exg.self_clearance[i]
                    );
                    if ref_smin <= w.self_margin {
                        assert!(
                            (ec.self_clearance[i] - ref_smin).abs() < 1e-4
                                && (eg.self_clearance[i] - ref_smin).abs() < 1e-4,
                            "{label}[{i}]: self_clearance cpu={} gpu={} ref={ref_smin}",
                            ec.self_clearance[i],
                            eg.self_clearance[i]
                        );
                    }
                    let tol = 1e-3 * ref_cost.abs().max(1.0);
                    assert!(
                        (ec.cost[i] - ref_cost).abs() <= tol
                            && (eg.cost[i] - ref_cost).abs() <= tol,
                        "{label}[{i}]: cost cpu={} gpu={} ref={ref_cost}",
                        ec.cost[i],
                        eg.cost[i]
                    );
                    let ref_map: std::collections::BTreeMap<[RobotPart; 2], f32> = (ref_contacts
                        .iter())
                    .map(|(l, d)| (l.clone().map(RobotPart::from), *d))
                    .collect();
                    for (dev_name, list) in [("cpu", &cpu_contacts[i]), ("gpu", &gpu_contacts[i])] {
                        assert_eq!(
                            list.len(),
                            ref_contacts.len(),
                            "{label}[{i}] ({dev_name}): contact count mismatch"
                        );
                        let mut prev = f32::NEG_INFINITY;
                        let mut seen = std::collections::BTreeSet::new();
                        for got in list {
                            match got {
                                Contact::SelfCollision {
                                    parts: links,
                                    distance,
                                } => {
                                    assert!(
                                        *distance >= prev - 1e-6,
                                        "{label}[{i}] ({dev_name}): contacts out of order ({distance} < {prev})"
                                    );
                                    prev = *distance;
                                    assert!(
                                        seen.insert(links),
                                        "{label}[{i}] ({dev_name}): duplicate contact {links:?}"
                                    );
                                    let exp_dist = ref_map.get(links).unwrap_or_else(|| {
                                        panic!("{label}[{i}] ({dev_name}): unexpected contact {links:?}")
                                    });
                                    assert!(
                                        (*distance - *exp_dist).abs() < 1e-4,
                                        "{label}[{i}] ({dev_name}): {links:?} {distance} vs {exp_dist}"
                                    );
                                }
                                Contact::World { .. } => panic!("empty world has world contact"),
                            }
                        }
                        if ref_smin < within {
                            let exp_pair = (ref_closest.clone())
                                .expect("closest pair exists")
                                .map(RobotPart::from);
                            let has_min = list.iter().any(|c| match c {
                                Contact::SelfCollision { parts, distance } => {
                                    *parts == exp_pair && (*distance - ref_smin).abs() < 1e-4
                                }
                                Contact::World { .. } => false,
                            });
                            assert!(
                                has_min,
                                "{label}[{i}] ({dev_name}): nearest pair {exp_pair:?} missing at {ref_smin}"
                            );
                        }
                    }
                }
                assert!(
                    ref_hits >= 5,
                    "{label}: only {ref_hits} of {check_n} checked configs in contact"
                );
            }
        }
    }

    // Exercise `ik_main` (`clearance=false`, `ik_only=true`) on the clustered two-arm robot.
    let on_cpu = base_cpu.upload(&empty).unwrap();
    let on_gpu = base_gpu.upload(&empty).unwrap();
    let mut rng = Rng::new(71);
    let n = two_ur5e.dof();
    let pool_n = 512usize;
    let pool_q: Vec<f32> = (0..pool_n)
        .flat_map(|_| {
            (0..n)
                .map(|j| rng.range(two_ur5e.lower()[j].max(-3.0), two_ur5e.upper()[j].min(3.0)))
                .collect::<Vec<_>>()
        })
        .collect();
    let pool_iw = vec![WorldId(0); pool_n];
    let pool_eval = base_cpu
        .evaluate(&on_cpu, &pool_iw, &pool_q, &CollisionWeights::NONE)
        .unwrap();
    let problems: Vec<IkProblem> = pool_eval
        .self_clearance
        .iter()
        .enumerate()
        .filter(|&(_, c)| *c > 0.005)
        .take(16)
        .map(|(i, _)| {
            let q = &pool_q[i * n..(i + 1) * n];
            IkProblem {
                targets: vec![Some(two_ur5e.ee_pose(q, Hand(0))), None],
                ..IkProblem::new(Pose::IDENTITY)
            }
        })
        .collect();
    assert_eq!(
        problems.len(),
        16,
        "expected at least 16 self-collision-free configs among {pool_n} samples"
    );
    let ik_o = IkOptions::default();
    let ik_c = batchplan::solve_ik(&base_cpu, &on_cpu, &problems, &ik_o).unwrap();
    let ik_g = batchplan::solve_ik(&base_gpu, &on_gpu, &problems, &ik_o).unwrap();
    let solved_c = ik_c.iter().flatten().count();
    let solved_g = ik_g.iter().flatten().count();
    assert!(
        solved_c >= 12 && solved_g >= 12,
        "clustered two_ur5e IK solved {solved_c} on CPU and {solved_g} on GPU of 16"
    );
    for solutions in ik_g.iter().flatten() {
        let ref_smin =
            public_all_pairs_self(&two_ur5e, solutions.best(), &CollisionWeights::NONE, 0.0).smin;
        assert!(
            ref_smin >= -1e-4,
            "GPU IK solution collides on all-pairs reference: self_clearance = {ref_smin}"
        );
    }

    // One step of the push from configurations in collision, the right hand aimed at its own pose
    // and the left one free: the GPU leaves out the link pairs no joint of the right arm moves,
    // and must keep those where only the second link of the pair moves, a left link against a
    // right one, which the CPU counts.
    let colliding: Vec<usize> = (0..pool_n)
        .filter(|&i| pool_eval.self_clearance[i] < 0.0)
        .take(64)
        .collect();
    let steps: Vec<IkProblem> = colliding
        .iter()
        .map(|&i| {
            let q = &pool_q[i * n..(i + 1) * n];
            IkProblem {
                targets: vec![None, Some(two_ur5e.ee_pose(q, Hand(1)))],
                seed: Some(q.to_vec()),
                ..IkProblem::new(Pose::IDENTITY)
            }
        })
        .collect();
    let one = IkOptions {
        seeds: 1,
        kept: 1,
        iterations: 1,
        screening: 0,
        ..IkOptions::default()
    };
    let step_c = batchplan::solve_ik(&base_cpu, &on_cpu, &steps, &one).unwrap();
    let step_g = batchplan::solve_ik(&base_gpu, &on_gpu, &steps, &one).unwrap();
    let mut moved = 0;
    for (k, &i) in colliding.iter().enumerate() {
        let from = &pool_q[i * n..(i + 1) * n];
        // Problem `k`'s one seed.
        let by = |r: &IkResult| -> Vec<f32> {
            (r.seeds(k).flat_map(|seed| seed.q))
                .zip(from)
                .map(|(a, b)| a - b)
                .collect()
        };
        let (dc, dg) = (by(&step_c), by(&step_g));
        let size = dc.iter().map(|v| v * v).sum::<f32>().sqrt();
        if size < 1e-3 {
            continue;
        }
        moved += 1;
        let off = dc
            .iter()
            .zip(&dg)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt()
            / size;
        assert!(
            off < 0.05,
            "configuration {i}: the GPU's step is {off} of the CPU's off ({dg:?} against {dc:?})"
        );
    }
    assert!(
        moved >= 16,
        "the push moved only {moved} of {} colliding configurations",
        colliding.len()
    );
}
