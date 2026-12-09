//! The planner's search, shortcuts and smoothing, through `plan`. GPU parts are skipped when no
//! adapter is available unless `BATCHPLAN_REQUIRE_GPU=1`.

#[path = "../examples/common/mod.rs"]
mod common;

use batchplan::rng::Rng;
use batchplan::{
    CollisionWeights, Contact, Device, Hand, Obstacle, PlanOptions, PlanProblem, Pose, Robot,
    RobotOptions, RobotPart, Shape, Timing, Trajectory, World, WorldId,
};
use glam::{Quat, Vec3};

const UR5E: &str = "ur5e/ur_description/urdf/ur5e.urdf";

fn length(path: &[f32], n: usize) -> f32 {
    path.chunks(n)
        .zip(path.chunks(n).skip(1))
        .map(|(a, b)| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f32>()
                .sqrt()
        })
        .sum()
}

/// Far reaches of the UR5e plan, their timed plans clear a check four times denser than
/// validation, and every device plans them the same.
#[test]
fn far_reaches_plan_clear_and_alike_on_every_device() {
    let robot = Robot::load(common::asset(UR5E), &RobotOptions::default()).unwrap();
    let cpu = Device::cpu(&robot).unwrap();
    let n = robot.dof();
    let (scene, problems) = common::far_reaches(&robot, &cpu, 24, false);
    let on_cpu = cpu.upload(&scene).unwrap();
    let mut solved = vec![];
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let result = batchplan::plan(&d, &worlds, &problems, &PlanOptions::default()).unwrap();
        let planned = result.iter().filter(Result::is_ok).count();
        eprintln!("{}: planned {planned}/24", d.name());
        // Many goals lie a turn away past the table, where only their equivalents can be reached.
        assert!(planned >= 20, "{}: planned only {planned} of 24", d.name());
        // Every plan, timed and sampled 4x denser than validation, under the CPU model.
        let (mut q, mut item_world) = (vec![], vec![]);
        let plans = (problems.iter().zip(result.iter()))
            .filter_map(|(problem, answer)| Some((problem, answer.ok()?.path)));
        for (problem, path) in plans {
            let trajectory = Trajectory::time(&robot, path, &Timing::default()).unwrap();
            trajectory.check(&robot, None).unwrap();
            let samples = trajectory
                .sample(32.0 / trajectory.knot_interval)
                .unwrap()
                .positions;
            item_world.extend(std::iter::repeat_n(problem.world, samples.len() / n));
            q.extend(samples);
        }
        let e = cpu
            .evaluate(&on_cpu, &item_world, &q, &CollisionWeights::NONE)
            .unwrap();
        let worst = e
            .world_clearance
            .iter()
            .chain(&e.self_clearance)
            .fold(f32::INFINITY, |m, &v| m.min(v));
        assert!(worst > -2e-3, "{}: a plan penetrates by {worst}", d.name());
        let paths: Vec<Vec<f32>> = (0..problems.len())
            .flat_map(|p| result.seeds(p))
            .map(|seed| seed.path.to_vec())
            .collect();
        solved.push(paths);
    }
    // Searches run on the CPU's checks on either device, so the plans are the same.
    if let [cpu, gpu] = &solved[..] {
        assert_eq!(cpu, gpu, "the devices plan differently");
    }
}

/// How far each joint moves along `path` (`[k, dof]` waypoints or control points).
fn travel(path: &[f32], n: usize) -> Vec<f32> {
    (0..n)
        .map(|j| {
            path.chunks(n)
                .zip(path.chunks(n).skip(1))
                .map(|(a, b)| (b[j] - a[j]).abs())
                .sum()
        })
        .collect()
}

/// A joint that slides has no whole turns: a rail longer than 2π m ends at its goal, not 2π m
/// short of it where that is nearer the start, as a joint that turns may.
#[test]
fn a_long_slide_ends_at_its_goal() {
    const RAIL: &str = r#"<robot name="rail">
  <link name="base"/>
  <link name="cart"><collision><geometry><box size="0.2 0.2 0.2"/></geometry></collision></link>
  <joint name="slide" type="prismatic"><parent link="base"/><child link="cart"/><axis xyz="1 0 0"/>
    <limit lower="-4" upper="4" velocity="2" effort="1"/></joint>
</robot>"#;
    let dir = std::env::temp_dir().join(format!("batchplan-rail-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("rail.urdf"), RAIL).unwrap();
    let robot = Robot::load(dir.join("rail.urdf"), &RobotOptions::default()).unwrap();
    let problem = PlanProblem::new(vec![-3.5], vec![3.5]);
    for d in common::devices(&robot) {
        let worlds = d.upload(&[World::default()]).unwrap();
        let plans = batchplan::plan(
            &d,
            &worlds,
            std::slice::from_ref(&problem),
            &PlanOptions::default(),
        );
        let plans = plans.unwrap();
        let path = plans
            .at(0)
            .unwrap_or_else(|why| panic!("{}: no plan: {why}", d.name()))
            .path;
        let end = path[path.len() - 1];
        assert!(
            (end - 3.5).abs() < 1e-4,
            "{}: the cart ends at {end} m",
            d.name()
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A plan's search with no limit on its samples searches again without its clearance, as one with a
/// limit does, once the clearance proves too much. The Panda reaches around a wall keeping a metre
/// and a half from it, which no path can: the first search fails, and the second goes on from the
/// samples the first drew. Counted from them without care, a limit of `usize::MAX` wrapped to fewer
/// than were drawn, and the second search found nothing.
#[test]
fn a_search_without_a_limit_relaxes_its_clearance_as_one_with() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let wall = Obstacle::cuboid(Vec3::new(0.45, 0.0, 0.45), Vec3::new(0.05, 0.3, 0.3));
    let worlds = device.upload(&[World::new(vec![wall])]).unwrap();
    let start = vec![-1.2, 0.3, 0.0, -1.8, 0.0, 2.0, 0.8];
    let mut goal = start.clone();
    goal[0] = 1.2;
    // No path keeps a metre from the wall: the first link, which only the first joint moves, turns
    // in place beside it, within a metre of it at every angle.
    let angles = 32;
    let (lower, upper) = (robot.lower()[0], robot.upper()[0]);
    let turned: Vec<f32> = (0..=angles)
        .flat_map(|k| {
            let mut q = start.clone();
            q[0] = lower + (upper - lower) * k as f32 / angles as f32;
            q
        })
        .collect();
    let near = device
        .contacts(&worlds, &vec![WorldId(0); angles + 1], &turned, 1.0, &[])
        .unwrap();
    let first_link = |c: &Contact| matches!(c, Contact::World { part: RobotPart::Link(link), .. } if link == "panda_link1");
    assert!(
        near.iter().all(|at| at.iter().any(first_link)),
        "the first link keeps a metre from the wall at some angle"
    );
    let problem = PlanProblem::new(start, goal);
    for max_samples in [10_000, usize::MAX] {
        // The search keeps a metre and a half.
        let o = PlanOptions {
            clearance: 1.0,
            max_samples,
            ..PlanOptions::default()
        };
        let result = batchplan::plan(&device, &worlds, std::slice::from_ref(&problem), &o).unwrap();
        assert!(
            result.at(0).is_ok(),
            "{max_samples} samples at most: {:?}",
            result.at(0).err()
        );
    }
    let options = PlanOptions {
        rng_seed: u64::MAX,
        ..PlanOptions::default()
    };
    let run =
        || batchplan::plan(&device, &worlds, std::slice::from_ref(&problem), &options).unwrap();
    let (first, again) = (run(), run());
    assert_eq!(
        first.at(0).expect("the search crosses the wall").path,
        again
            .at(0)
            .expect("the repeated search crosses the wall")
            .path,
        "a search starting at the last Halton index is reproducible"
    );
}

#[test]
fn a_plan_keeps_a_held_continuous_joint_exactly() {
    let robot = Robot::from_urdf(common::TURNTABLE, &RobotOptions::default()).unwrap();
    let turn = 0.1_f32;
    let problem = PlanProblem {
        hold: vec![0],
        ..PlanProblem::new(vec![turn, 0.0], vec![turn, 0.5])
    };
    let options = PlanOptions {
        seeds: 4,
        ..PlanOptions::default()
    };
    for device in common::devices(&robot) {
        let worlds = device.upload(&[World::default()]).unwrap();
        let result =
            batchplan::plan(&device, &worlds, std::slice::from_ref(&problem), &options).unwrap();
        let answer = result.at(0).expect("the free shoulder can reach its goal");
        assert!(
            result.seeds(0).next().expect("the search has a slot").valid,
            "turn normalization must retain the held value in the searched goal"
        );
        assert!(
            answer
                .path
                .chunks_exact(robot.dof())
                .all(|q| q[0].to_bits() == turn.to_bits()),
            "the held turntable must keep its exact angle"
        );
        assert_eq!(
            answer.path.last(),
            Some(&0.5),
            "the free shoulder reaches the goal"
        );
    }
}

#[test]
fn continuous_joints_turn_the_short_way_unless_it_is_blocked() {
    let dir = std::env::temp_dir().join(format!("batchplan-turntable-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("turntable.urdf"), common::TURNTABLE).unwrap();
    let robot = Robot::load(dir.join("turntable.urdf"), &RobotOptions::default()).unwrap();
    assert_eq!(robot.continuous(), [true, false]);
    // From 2.6 rad to -2.6 rad is 1.08 rad through pi, or 5.2 rad the long way.
    let problem = PlanProblem::new(vec![2.6, 0.0], vec![-2.6, 0.0]);
    let short = std::f32::consts::TAU - 5.2;
    // A fin along -x, beyond the turntable but within the arm's reach: across the short way only
    // (the arm points along -x at pi).
    let wall = World::new(vec![Obstacle::cuboid(
        Vec3::new(-0.55, 0.0, 0.15),
        Vec3::new(0.1, 0.01, 0.25),
    )]);
    for d in common::devices(&robot) {
        let worlds = d.upload(&[World::default(), wall.clone()]).unwrap();
        let open = batchplan::plan(
            &d,
            &worlds,
            std::slice::from_ref(&problem),
            &PlanOptions::default(),
        )
        .unwrap();
        let path = open
            .at(0)
            .unwrap_or_else(|why| panic!("{}: no plan: {why}", d.name()))
            .path;
        let turned = travel(path, 2)[0];
        assert!(
            (turned - short).abs() < 0.05,
            "{}: turned {turned} rad, not the short way {short}",
            d.name()
        );
        // A stop gives the turn to rest at, including where a supplied next leg starts.
        let stop = batchplan::Stop {
            joints: vec![-2.6, 0.0],
            dwell: 0.1,
            path: None,
        };
        let next = batchplan::Stop {
            path: Some(stop.joints.repeat(7)),
            ..stop.clone()
        };
        let stops = PlanProblem::new(
            &problem.start[..],
            batchplan::Goal::Stops(vec![vec![stop, next]]),
        );
        let result = batchplan::plan(&d, &worlds, &[stops], &PlanOptions::default()).unwrap();
        assert_eq!(
            result.at(0).unwrap().trajectory.unwrap().end(),
            [-2.6, 0.0],
            "the supplied leg starts at the requested winding"
        );
        // The trajectory runs past pi, as a continuous joint may.
        Trajectory::time(&robot, path, &Timing::default())
            .unwrap()
            .check(&robot, None)
            .unwrap();
        // The final pose is the goal's.
        let (end, goal) = (
            robot.ee_pose(&path[path.len() - 2..], Hand(0)),
            robot.ee_pose(problem.goal.joints().unwrap(), Hand(0)),
        );
        assert!(
            (end.position - goal.position).length() < 1e-4,
            "{}: ends at {end:?}",
            d.name()
        );

        // The long way round ends a whole turn from the goal the short way names, and the search
        // finds it only where its distances and steps wrap.
        let blocked = PlanProblem {
            world: WorldId(1),
            ..problem.clone()
        };
        let around = batchplan::plan(&d, &worlds, &[blocked], &PlanOptions::default()).unwrap();
        let path = around
            .at(0)
            .unwrap_or_else(|why| panic!("{}: no plan around the wall: {why}", d.name()))
            .path;
        let turned = travel(path, 2)[0];
        assert!(
            turned > 4.0,
            "{}: turned {turned} rad; the short way is blocked",
            d.name()
        );
    }
}

#[test]
fn ur5e_reaches_a_goal_a_turn_away_the_other_way_round() {
    // The goal's shoulder pan is 4 rad, past a wall at +90 degrees; the same pose at 4 - 2 pi lies
    // the other way round. Within the joint's interval the goal cannot be reached.
    let robot = Robot::load(common::asset(UR5E), &RobotOptions::default()).unwrap();
    let mut start = robot.default_q().to_vec();
    start[0] = 0.0;
    let mut goal = start.clone();
    goal[0] = 4.0;
    let wall = World::new(vec![Obstacle::cuboid(
        Vec3::new(0.0, 0.6, 0.3),
        Vec3::new(0.05, 0.3, 0.6),
    )]);
    for d in common::devices(&robot) {
        let worlds = d.upload(std::slice::from_ref(&wall)).unwrap();
        let problem = PlanProblem::new(start.clone(), goal.clone());
        let result = batchplan::plan(&d, &worlds, &[problem], &PlanOptions::default()).unwrap();
        let path = result
            .at(0)
            .unwrap_or_else(|why| panic!("{}: no plan: {why}", d.name()))
            .path;
        let n = robot.dof();
        let end = &path[path.len() - n..];
        assert!(
            (end[0] - (4.0 - std::f32::consts::TAU)).abs() < 1e-5,
            "{}: ends with pan {}",
            d.name(),
            end[0]
        );
        let (reached, wanted) = (robot.ee_pose(end, Hand(0)), robot.ee_pose(&goal, Hand(0)));
        assert!(
            (reached.position - wanted.position).length() < 1e-4,
            "{}: ends at {reached:?}",
            d.name()
        );
        assert!(
            path.chunks(n).all(|q| q[0] <= 0.0),
            "{}: the pan turns toward the wall",
            d.name()
        );
    }
}

/// Random Panda reaches with a ball where the hand passes halfway along the straight line: samples
/// drawn near the line first keep the planned paths near it (3.8% longer on average, two more than
/// 10% longer, against 7.3% and nine when samples come from the joint ranges at once).
#[test]
fn plans_around_a_ball_on_the_straight_line_stay_near_it() {
    let robot = common::panda().unwrap();
    let cpu = Device::cpu(&robot).unwrap();
    let n = robot.dof();
    let mut rng = Rng::new(3);
    let (mut scene, mut problems) = (vec![], vec![]);
    while problems.len() < 48 {
        let start = common::random_q(&robot, &mut rng);
        let goal = common::random_q(&robot, &mut rng);
        let middle: Vec<f32> = start
            .iter()
            .zip(&goal)
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let ball = Obstacle::sphere(robot.ee_pose(&middle, Hand(0)).position, 0.2);
        let world = World::new(vec![ball]);
        let one = cpu.upload(std::slice::from_ref(&world)).unwrap();
        let ends = cpu
            .evaluate(
                &one,
                &[WorldId(0), WorldId(0)],
                &[&start[..], &goal[..]].concat(),
                &CollisionWeights::NONE,
            )
            .unwrap();
        if ends.collision_free(0) && ends.collision_free(1) {
            problems.push(PlanProblem {
                world: WorldId(scene.len()),
                ..PlanProblem::new(start, goal)
            });
            scene.push(world);
        }
    }
    let result = batchplan::plan(
        &cpu,
        &cpu.upload(&scene).unwrap(),
        &problems,
        &PlanOptions::default(),
    )
    .unwrap();
    let excess: Vec<f32> = (problems.iter().zip(result.iter()))
        .filter_map(|(problem, answer)| Some((problem, answer.ok()?)))
        .map(|(problem, planned)| {
            let straight = length(
                &[&problem.start[..], problem.goal.joints().unwrap()].concat(),
                n,
            );
            let dense = Trajectory::time(&robot, planned.path, &Timing::default())
                .unwrap()
                .sample(100.0)
                .unwrap()
                .positions;
            length(&dense, n) / straight - 1.0
        })
        .collect();
    assert_eq!(excess.len(), problems.len(), "every reach has a path");
    let mean = excess.iter().sum::<f32>() / excess.len() as f32;
    let far = excess.iter().filter(|&&e| e > 0.1).count();
    assert!(
        mean < 0.055,
        "paths are {:.1}% longer than straight on average",
        100.0 * mean
    );
    assert!(
        far <= 5,
        "{far} paths are more than 10% longer than straight"
    );
}

/// MotionBenchMaker's `bookshelf_tall_panda` problem 1, as robometrics packages it: the search near
/// the straight line finds a path that no spline follows, and the problem is searched again over
/// the joint ranges, which finds one that does.
#[test]
fn a_path_no_spline_follows_is_searched_again() {
    let robot = common::panda().unwrap();
    let cpu = Device::cpu(&robot).unwrap();
    let pose = |p: [f32; 7]| {
        (
            Vec3::new(p[0], p[1], p[2]),
            Quat::from_xyzw(p[4], p[5], p[6], p[3]).normalize(),
        )
    };
    let shelf = [0.4287125, 1.1404362, 0.0, 0.83603096, 0.0, 0.0, 0.5486823];
    let mut obstacles = vec![];
    for (dims, at) in [
        ([1.2, 1.0, 0.04], [0.0, 0.0, 0.0]),
        ([1.2, 1.0, 0.04], [0.0, 0.0, 0.3]),
        ([1.2, 1.0, 0.04], [0.0, 0.0, 0.6]),
        ([1.2, 1.0, 0.04], [0.0, 0.0, 0.9]),
        ([1.3, 0.04, 1.64], [0.4587154, -0.1989478, 0.12]),
        ([1.3, 0.04, 1.64], [-0.4587153, 0.1989478, 0.12]),
    ] {
        let (center, rotation) = pose([
            shelf[0] + at[0],
            shelf[1] + at[1],
            at[2],
            shelf[3],
            0.0,
            0.0,
            shelf[6],
        ]);
        obstacles.push(Obstacle::new(
            Shape::Cuboid {
                half_extents: Vec3::from(dims) * 0.5,
            },
            Pose::new(center, rotation),
        ));
    }
    let (center, rotation) = pose([-0.05, 0.0, -0.4, 1.0, 0.0, 0.0, 0.0]);
    obstacles.push(Obstacle::new(
        Shape::Cuboid {
            half_extents: Vec3::new(0.15, 0.125, 0.4),
        },
        Pose::new(center, rotation),
    ));
    for at in [
        [0.71416974, 0.9076316, 0.68],
        [0.4019689, 0.8250349, 0.68],
        [0.63633084, 0.5053906, 0.68],
        [0.5747014, 0.96811984, 0.08],
        [0.61309785, 0.733467, 0.08],
        [0.0788708, 0.7471645, 0.08],
        [0.12357195, 1.1637776, 0.38],
        [0.31628948, 0.86219464, 0.38],
        [0.08531671, 0.7443689, 0.38],
    ] {
        let (center, rotation) = pose([at[0], at[1], at[2], shelf[3], 0.0, 0.0, shelf[6]]);
        obstacles.push(Obstacle::new(
            Shape::Cylinder {
                radius: 0.01,
                half_height: 0.07,
            },
            Pose::new(center, rotation),
        ));
    }
    let problem = PlanProblem::new(
        vec![0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
        vec![
            -1.9269282,
            -1.358336,
            1.0875098,
            -0.10738423,
            -0.6509739,
            3.3858628,
            0.35020632,
        ],
    );
    let worlds = cpu.upload(&[World::new(obstacles)]).unwrap();
    let result = batchplan::plan(&cpu, &worlds, &[problem], &PlanOptions::default()).unwrap();
    assert!(result.at(0).is_ok(), "no path");
}

/// A spline's samples as the planner checks them (`spline::checked`): each span of the uniform
/// cubic B-spline `cp` (`[points, n]`) at `per_span` evenly spaced points, or at more where its
/// Bezier polygon says it moves farther, so neighbours lie at most `spacing` apart, then its end.
fn checked_samples(cp: &[f32], n: usize, per_span: usize, spacing: f32) -> Vec<f32> {
    let points = cp.len() / n;
    let gap = |a: usize, b: usize| {
        (0..n)
            .map(|j| (cp[b * n + j] - cp[a * n + j]).powi(2))
            .sum::<f32>()
            .sqrt()
    };
    let mut out = vec![];
    for span in 0..points - 3 {
        let speed = (0.5 * gap(span, span + 2))
            .max(gap(span + 1, span + 2))
            .max(0.5 * gap(span + 1, span + 3));
        let count = per_span.max((speed / spacing).ceil() as usize);
        for s in 0..count {
            let u = s as f32 / count as f32;
            let (u2, u3, v) = (u * u, u * u * u, 1.0 - u);
            let w = [
                v * v * v / 6.0,
                (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0,
                (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0,
                u3 / 6.0,
            ];
            for j in 0..n {
                out.push((0..4).map(|i| w[i] * cp[(span + i) * n + j]).sum::<f32>());
            }
        }
    }
    out.extend_from_slice(&cp[cp.len() - n..]);
    out
}

/// Optimized seeds that pass validation keep 2 mm between the robot's links at every sample they
/// are checked at, ramped to nothing over 0.5 (joint-space distance) toward their ends, as searched
/// splines keep it: the UR5e's far reaches, 48 of them with eight seeds each, on every device. Some
/// come within a centimetre, so the margin is what decides them.
#[test]
fn optimized_seeds_keep_their_links_apart() {
    let robot = Robot::load(common::asset(UR5E), &RobotOptions::default()).unwrap();
    let cpu = Device::cpu(&robot).unwrap();
    let n = robot.dof();
    let (scene, problems) = common::far_reaches(&robot, &cpu, 48, false);
    let o = PlanOptions {
        seeds: 8,
        ..PlanOptions::default()
    };
    let (margin, ramp) = (0.002, 0.5);
    let exact = CollisionWeights {
        self_margin: 1.0,
        ..CollisionWeights::NONE
    };
    let distance = |a: &[f32], b: &[f32]| length(&[a, b].concat(), n);
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let result = batchplan::plan(&d, &worlds, &problems, &o).unwrap();
        let (mut seeds, mut nearest) = (0, f32::INFINITY);
        // Seed 0 is the searched path; the optimized seeds follow it.
        let optimized = problems.iter().enumerate().flat_map(|(p, problem)| {
            (result.seeds(p).enumerate().skip(1))
                .filter(|(_, seed)| seed.valid)
                .map(move |(s, seed)| (p, s, problem.world, seed.path))
        });
        for (p, s, world, path) in optimized {
            let samples = checked_samples(path, n, 8, 1.0 / 32.0);
            let m = samples.len() / n;
            let e = d
                .evaluate(&worlds, &vec![world; m], &samples, &exact)
                .unwrap();
            let ends = [&samples[..n], &samples[(m - 1) * n..]];
            for (i, q) in samples.chunks(n).enumerate() {
                let from_ends = distance(q, ends[0]).min(distance(q, ends[1]));
                let past = e.self_clearance[i] - margin * (from_ends / ramp).min(1.0);
                assert!(
                    past > -1e-6,
                    "{}: problem {p} seed {s} sample {i}: links {} m apart",
                    d.name(),
                    e.self_clearance[i]
                );
                nearest = nearest.min(e.self_clearance[i]);
            }
            seeds += 1;
        }
        eprintln!(
            "{}: {seeds} valid optimized seeds, links {nearest} m apart at least",
            d.name()
        );
        assert!(
            seeds > 20 && nearest < 0.01,
            "{}: {seeds} seeds, {nearest} m",
            d.name()
        );
    }
}

/// Three carriages exchange corners of a triangle. Every individual destination is occupied
/// until its neighbour leaves, and a post across each side blocks their straight-line motion.
/// A fourth carriage has a clear first move which leaves the exchange blocked.
#[test]
fn occupied_goals_require_arms_to_move_together() {
    let corners = [(-0.5, -0.3), (0.5, -0.3), (0.0, 0.55)];
    let bases = [corners[0], corners[1], corners[2], (4.0, 0.0)];
    let hands = (0..bases.len()).map(|i| format!("cart{i}")).collect();
    let robot = common::planar_carts(&bases, hands).unwrap();
    let mut posts = vec![];
    for (i, &(x, y)) in corners.iter().enumerate() {
        let (nx, ny) = corners[(i + 1) % corners.len()];
        posts.push(Obstacle::sphere(
            Vec3::new((x + nx) / 2.0, (y + ny) / 2.0, 0.0),
            0.13,
        ));
    }
    let device = Device::cpu_threads(&robot, 1).unwrap();
    let worlds = device.upload(&[World::new(posts)]).unwrap();
    let start = robot.default_q();
    let mut goal = start.to_vec();
    for (i, &(x, y)) in corners.iter().enumerate() {
        let (nx, ny) = corners[(i + 1) % corners.len()];
        let mut alone = start.to_vec();
        for (j, v) in robot.hand_joints(Hand(i)).into_iter().zip([nx - x, ny - y]) {
            alone[j] = v;
            goal[j] = v;
        }
        assert!(
            !device
                .contacts(&worlds, &[WorldId(0)], &alone, 0.0, &[])
                .unwrap()[0]
                .is_empty(),
            "the waiting neighbour must occupy carriage {i}'s goal"
        );
    }
    let fourth = robot.hand_joints(Hand(3));
    let mut opening = start.to_vec();
    opening[fourth[0]] += 0.15;
    goal[fourth[0]] = opening[fourth[0]];
    assert!(
        device
            .contacts(&worlds, &[WorldId(0)], &opening, 0.0, &[])
            .unwrap()[0]
            .is_empty(),
        "the fourth carriage has room on its own rail"
    );
    let problem = PlanProblem {
        hold: vec![fourth[1]],
        ..PlanProblem::new(start, &goal)
    };
    let bends = PlanOptions {
        max_samples: 0,
        ..Default::default()
    };
    let direct = batchplan::plan(&device, &worlds, std::slice::from_ref(&problem), &bends).unwrap();
    assert!(
        matches!(direct.at(0), Err(batchplan::PlanFailure::NoPath)),
        "straight lines and bends must leave the coupled exchange blocked"
    );
    let result = batchplan::plan(&device, &worlds, &[problem], &PlanOptions::default()).unwrap();
    let path = result
        .at(0)
        .expect("a coupled motion can exchange the corners")
        .path;
    let trajectory = Trajectory::time(&robot, path, &Timing::default()).unwrap();
    assert_eq!(trajectory.end(), goal, "every cart must reach its corner");
    let states = trajectory
        .sample(64.0 / trajectory.knot_interval)
        .unwrap()
        .positions;
    let ids = vec![WorldId(0); states.len() / robot.dof()];
    let contacts = device.contacts(&worlds, &ids, &states, 0.0, &[]).unwrap();
    assert!(
        contacts.iter().all(Vec::is_empty),
        "the carts must pass each other and the posts"
    );
}
