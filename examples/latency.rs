//! How long one call takes on a device, by kind of call, on the Panda: IK of 1 to 1,000 targets
//! without collision spheres, with them and the push away from obstacles, and with a second hand
//! on its fourth link, so that the hands share joints; `evaluate` of 512 and 16,384
//! configurations; plans of 16 and 256 problems with 4 optimized seeds. Then the two kinds that
//! spend longest in the collision code: IK with the push for a Panda fitted with several hundred
//! spheres, among tabletops' clutter, and plans to goals past a ball in the way; and a UR5e's IK
//! among the same clutter, a robot of other links and spheres; and the Panda's IK among that
//! clutter without a distance grid, with one that no link comes near and with one where the arm
//! reaches. Each kind is called many times and its median and best kept: a GPU's pace over calls
//! this short varies, so compare builds by running them in turn. Each row draws its problems from
//! its own seed, so that it times the same problems whichever rows run.
//!
//!   cargo run --release --example latency [-- --cpu]
//!   cargo run --release --example latency -- --search [--cpu]
//!
//! The search rows time one joint-goal plan for one or two Pandas, then a wall across the full
//! travel of one to eight XY carriages. With four and eight, a second layout lets one carriage
//! move away from the wall. Each layout also runs with a 2 ms cooperative deadline.

#[path = "common/mod.rs"]
mod common;

use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use batchplan::glam::{Quat, Vec3};
use batchplan::rng::Rng;
use batchplan::{
    CollisionModel, CollisionWeights, Device, Hand, IkOptions, IkProblem, Obstacle, PlanOptions,
    PlanProblem, Pose, Robot, RobotOptions, SdfGrid, Shape, SphereOptions, World, WorldId,
};

/// The median and the best of `calls` runs of `call`, in milliseconds.
fn timed(calls: usize, mut call: impl FnMut() -> Result<()>) -> Result<(f64, f64)> {
    let mut times = Vec::with_capacity(calls);
    for _ in 0..calls {
        let started = Instant::now();
        call()?;
        times.push(started.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    Ok((times[calls / 2], times[0]))
}

/// The random draws of the row `label` names, seeded by it.
fn draws(label: &str) -> Rng {
    let seed = (label.bytes()).fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    Rng::new(seed)
}

fn main() -> Result<()> {
    let cpu = std::env::args().any(|a| a == "--cpu");
    let device = |robot: &Robot| {
        if cpu {
            Device::cpu(robot)
        } else {
            Device::gpu(robot)
        }
    };
    if std::env::args().any(|a| a == "--search") {
        return search_latency(device);
    }
    let bare = Robot::load(
        common::asset("franka/franka_panda.urdf"),
        &RobotOptions {
            collision_model: Some(CollisionModel::default()),
            ..common::panda_options()
        },
    )?;
    let panda = common::panda()?;
    let two_hands = Robot::load(
        common::asset("franka/franka_panda.urdf"),
        &RobotOptions {
            ee_links: vec!["panda_hand".into(), "panda_link4".into()],
            ..common::panda_options()
        },
    )?;
    let n = panda.dof();
    for (kind, robot) in [
        ("no spheres", &bare),
        ("spheres and the push", &panda),
        ("two hands, the push", &two_hands),
    ] {
        let device = device(robot)?;
        let worlds = device.upload(&[World::default()])?;
        let options = IkOptions::default();
        for count in [1, 10, 100, 1000] {
            let mut rng = draws(&format!("IK, {kind}, {count}"));
            let problems: Vec<IkProblem> = (0..count)
                .map(|_| {
                    let q = common::random_q(robot, &mut rng);
                    let hands = 0..robot.hands();
                    IkProblem {
                        targets: hands
                            .map(|hand| Some(robot.ee_pose(&q, Hand(hand))))
                            .collect(),
                        ..IkProblem::new(robot.ee_pose(&q, Hand(0)))
                    }
                })
                .collect();
            let mut solved = 0;
            let (median, best) = timed(60, || {
                solved = batchplan::solve_ik(&device, &worlds, &problems, &options)?
                    .iter()
                    .flatten()
                    .count();
                Ok(())
            })?;
            println!(
                "IK, {kind:<21} {count:>5} targets: median {median:8.3} ms, best {best:8.3}, {solved} solved"
            );
        }
    }
    let device = device(&panda)?;
    let mut scenes = Rng::new(7);
    let tabletops: Vec<World> = (0..64).map(|_| common::tabletop(&mut scenes)).collect();
    let worlds = device.upload(&tabletops)?;
    for count in [512, 16_384] {
        let mut rng = draws(&format!("evaluate, {count}"));
        let q: Vec<f32> = (0..count)
            .flat_map(|_| common::random_q(&panda, &mut rng))
            .collect();
        let item_world: Vec<WorldId> = (0..count).map(|i| WorldId(i % 64)).collect();
        let weights = CollisionWeights::default();
        let (median, best) = timed(30, || {
            device.evaluate(&worlds, &item_world, &q, &weights)?;
            Ok(())
        })?;
        println!("evaluate {count:>6} configurations: median {median:8.3} ms, best {best:8.3}");
    }
    let options = PlanOptions {
        seeds: 4,
        ..PlanOptions::default()
    };
    for count in [16, 256] {
        let mut rng = draws(&format!("plans, {count}"));
        let problems: Vec<PlanProblem> = (0..count)
            .map(|i| PlanProblem {
                world: WorldId(i % 64),
                ..PlanProblem::new(panda.default_q(), common::random_q(&panda, &mut rng))
            })
            .collect();
        let mut solved = 0;
        let (median, best) = timed(8, || {
            solved = batchplan::plan(&device, &worlds, &problems, &options)?
                .iter()
                .flatten()
                .count();
            Ok(())
        })?;
        println!(
            "plans, {count:>3} problems of 4 optimized seeds: median {median:8.2} ms, best {best:8.2}, {solved} solved ({n} joints)"
        );
    }
    let many = Robot::load(
        common::asset("franka/franka_panda.urdf"),
        &RobotOptions {
            collision_model: None,
            spheres: SphereOptions {
                budget: Some(400),
                ..SphereOptions::default()
            },
            ..common::panda_options()
        },
    )?;
    let spheres = many.spheres(many.default_q()).len();
    let cluttered = device.with_robot(&many)?;
    for count in [300, 1000] {
        let mut rng = draws(&format!("IK, many spheres, {count}"));
        let problems: Vec<IkProblem> = (0..count)
            .map(|i| IkProblem {
                world: WorldId(i % 64),
                ..IkProblem::new(many.ee_pose(&common::random_q(&many, &mut rng), Hand(0)))
            })
            .collect();
        let mut solved = 0;
        let (median, best) = timed(8, || {
            solved = batchplan::solve_ik(&cluttered, &worlds, &problems, &IkOptions::default())?
                .iter()
                .flatten()
                .count();
            Ok(())
        })?;
        println!(
            "IK, {spheres} spheres, the push, clutter {count:>5} targets: median {median:8.2} ms, best {best:8.2}, {solved} solved"
        );
    }
    // A ball where the hand is halfway along the straight line to each goal, kept where it leaves
    // both ends free. The CPU chooses, so that every build and device times the same problems.
    let chooser = Device::cpu(&panda)?;
    let mut rng = draws("plans past a ball");
    let (mut balls, mut problems) = (Vec::new(), Vec::new());
    while problems.len() < 256 {
        let (start, goal) = (panda.default_q(), common::random_q(&panda, &mut rng));
        let halfway: Vec<f32> = start
            .iter()
            .zip(&goal)
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let ball = World::new(vec![Obstacle::sphere(
            panda.ee_pose(&halfway, Hand(0)).position,
            0.08,
        )]);
        let alone = chooser.upload(std::slice::from_ref(&ball))?;
        let ends = [start, &goal[..]].concat();
        let at_ends = chooser.evaluate(
            &alone,
            &[WorldId(0), WorldId(0)],
            &ends,
            &CollisionWeights::NONE,
        )?;
        if at_ends.collision_free(0) && at_ends.collision_free(1) {
            problems.push(PlanProblem {
                world: WorldId(balls.len()),
                ..PlanProblem::new(start, goal)
            });
            balls.push(ball);
        }
    }
    let past_balls = device.upload(&balls)?;
    let mut solved = 0;
    let (median, best) = timed(8, || {
        solved = batchplan::plan(&device, &past_balls, &problems, &options)?
            .iter()
            .flatten()
            .count();
        Ok(())
    })?;
    println!(
        "plans past a ball, 256 problems of 4 optimized seeds: median {median:8.2} ms, best {best:8.2}, {solved} solved"
    );
    let ur5e = Robot::load(
        common::asset("ur5e/ur_description/urdf/ur5e.urdf"),
        &RobotOptions::default(),
    )?;
    let cluttered = device.with_robot(&ur5e)?;
    let mut rng = draws("IK, a UR5e");
    let problems: Vec<IkProblem> = (0..1000)
        .map(|i| IkProblem {
            world: WorldId(i % 64),
            ..IkProblem::new(ur5e.ee_pose(&common::random_q(&ur5e, &mut rng), Hand(0)))
        })
        .collect();
    let mut solved = 0;
    let (median, best) = timed(30, || {
        solved = batchplan::solve_ik(&cluttered, &worlds, &problems, &IkOptions::default())?
            .iter()
            .flatten()
            .count();
        Ok(())
    })?;
    println!(
        "IK, a UR5e, the push, clutter       1000 targets: median {median:8.2} ms, best {best:8.2}, {solved} solved"
    );
    // The Panda among the same clutter, and again with a distance grid in every world: a ball
    // that no link comes near, two metres behind the arm, and the same ball beside the table,
    // where the arm reaches.
    let side = 20;
    let distances: Vec<f32> = (0..side * side * side)
        .map(|i| {
            let at = Vec3::new(
                (i % side) as f32,
                (i / side % side) as f32,
                (i / (side * side)) as f32,
            );
            ((at - 9.5) * 0.02).length() - 0.1
        })
        .collect();
    let grid = Arc::new(SdfGrid::try_new(
        [side as u32; 3],
        0.02,
        Vec3::ZERO,
        &distances,
    )?);
    let with_the_ball_at = |center: Vec3| -> Vec<World> {
        let worlds = tabletops.iter().map(|tabletop| {
            let mut world = tabletop.clone();
            world.add(Obstacle::new(
                Shape::Sdf { grid: grid.clone() },
                Pose::new(center, Quat::IDENTITY),
            ));
            world
        });
        worlds.collect()
    };
    let apart = device.upload(&with_the_ball_at(Vec3::new(-2.0, 0.0, 0.3)))?;
    let among = device.upload(&with_the_ball_at(Vec3::new(0.3, -0.5, 0.1)))?;
    // The three kinds time the same problems.
    let mut rng = draws("IK, the push, clutter");
    let problems: Vec<IkProblem> = (0..1000)
        .map(|i| IkProblem {
            world: WorldId(i % 64),
            ..IkProblem::new(panda.ee_pose(&common::random_q(&panda, &mut rng), Hand(0)))
        })
        .collect();
    let kinds = [
        ("clutter", &worlds),
        ("clutter, a grid apart", &apart),
        ("clutter, a grid among", &among),
    ];
    for (kind, worlds) in kinds {
        let mut solved = 0;
        let (median, best) = timed(30, || {
            solved = batchplan::solve_ik(&device, worlds, &problems, &IkOptions::default())?
                .iter()
                .flatten()
                .count();
            Ok(())
        })?;
        println!(
            "IK, the push, {kind:<22} 1000 targets: median {median:8.2} ms, best {best:8.2}, {solved} solved"
        );
    }
    Ok(())
}

fn search_latency(device: impl Fn(&Robot) -> Result<Device, batchplan::Error>) -> Result<()> {
    for robot in [common::panda()?, common::two_pandas()?] {
        let device = device(&robot)?;
        let worlds = device.upload(&[World::default()])?;
        let mut goal = robot.default_q().to_vec();
        for h in 0..robot.hands() {
            goal[robot.hand_joints(Hand(h))[0]] += 0.2;
        }
        let problem = [PlanProblem::new(robot.default_q(), goal)];
        let (median, best) = timed(24, || {
            let result = batchplan::plan(&device, &worlds, &problem, &PlanOptions::default())?;
            anyhow::ensure!(
                result.at(0).is_ok(),
                "the short joint move must reach its goal"
            );
            Ok(())
        })?;
        println!(
            "plan, {} Panda arms, batch 1: median {median:.5} ms, best {best:.5}",
            robot.hands()
        );
    }
    for arms in [1, 2, 4, 8] {
        let bases: Vec<_> = (0..arms).map(|i| (0.0, 4.0 * i as f32)).collect();
        let names = (0..arms).map(|i| format!("cart{i}")).collect();
        let robot = common::planar_carts(&bases, names)?;
        let device = device(&robot)?;
        let wall = Obstacle::cuboid(Vec3::ZERO, Vec3::new(0.1, 4.0 * arms as f32, 0.2));
        let worlds = device.upload(&[World::new(vec![wall])])?;
        let mut start = robot.default_q().to_vec();
        let mut goal = start.clone();
        for h in 0..arms {
            let x = robot.hand_joints(Hand(h))[0];
            start[x] = -0.5;
            goal[x] = 0.5;
        }
        let layouts = [(0.5, "blocked plan"), (-0.9, "blocked after a free move")];
        let count = if arms < 4 { 1 } else { layouts.len() };
        for &(first_goal, layout) in &layouts[..count] {
            goal[robot.hand_joints(Hand(0))[0]] = first_goal;
            let problem = [PlanProblem::new(start.as_slice(), &goal)];
            for time_budget in [None, Some(std::time::Duration::from_millis(2))] {
                let options = PlanOptions {
                    time_budget,
                    ..Default::default()
                };
                let (median, best) = timed(5, || {
                    let result = batchplan::plan(&device, &worlds, &problem, &options)?;
                    match result.at(0) {
                        Err(batchplan::PlanFailure::NoPath) => {}
                        Err(batchplan::PlanFailure::OutOfTime) if time_budget.is_some() => {}
                        other => {
                            anyhow::bail!(
                                "a wall across every rail must block the path, got {other:?}"
                            )
                        }
                    }
                    Ok(())
                })?;
                let budget = if time_budget.is_some() {
                    "2 ms"
                } else {
                    "10000 samples"
                };
                println!("{layout}, {arms} arms, {budget}: median {median:.5} ms, best {best:.5}");
            }
        }
    }
    Ok(())
}
