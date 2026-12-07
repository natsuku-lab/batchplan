//! Hand constraints through `plan`: a gripper carried upright past a pillar, kept inside a box,
//! turned within a twist, beside an arm that waits; constrained plans the same alone and in a
//! batch, on every device. GPU parts are skipped when no adapter is available unless
//! `BATCHPLAN_REQUIRE_GPU=1`.

#[path = "../examples/common/mod.rs"]
mod common;

use batchplan::rng::Rng;
use batchplan::{
    CollisionWeights, Device, Error, Hand, HandConstraint, IkProblem, PlanOptions, PlanProblem,
    Pose, Robot, RrtOptions, Trajectory, WorldId, Worlds,
};
use glam::{Quat, Vec3};

/// A path's configurations at 1 kHz once timed, far denser than the planner checks it; the
/// trajectory must pass `Trajectory::check`, within every joint range and limit.
fn samples(robot: &Robot, path: &[f32]) -> Vec<Vec<f32>> {
    let trajectory = Trajectory::try_new(robot, path, 1.0).unwrap();
    trajectory.check(robot).unwrap();
    let timed = trajectory.sample(1000.0).unwrap();
    timed
        .positions
        .chunks(timed.dof)
        .map(<[f32]>::to_vec)
        .collect()
}

/// How far hand `hand`'s z axis is from `rotation`'s, and how far it turns about it (radians).
fn tilt_and_twist(robot: &Robot, q: &[f32], hand: Hand, rotation: Quat) -> (f32, f32) {
    let relative = rotation.inverse() * robot.ee_pose(q, hand).rotation;
    let tilt = (relative * Vec3::Z).angle_between(Vec3::Z);
    let m = glam::Mat3::from_quat(relative);
    let twist = (m.x_axis.y - m.y_axis.x).atan2(m.x_axis.x + m.y_axis.y);
    (tilt, twist.abs())
}

/// Whether every configuration is collision-free in world 0.
fn free(device: &Device, worlds: &Worlds, q: &[Vec<f32>]) -> bool {
    let flat: Vec<f32> = q.concat();
    let e = device
        .evaluate(
            worlds,
            &vec![WorldId(0); q.len()],
            &flat,
            &CollisionWeights::NONE,
        )
        .unwrap();
    (0..q.len()).all(|i| e.collision_free(i))
}

/// The gripper carried upright, within 5°, past a pillar to every goal: each valid path, searched
/// or optimized, sampled densely once timed, keeps the bound and the scene, where most of the same
/// problems planned without the constraint tilt past it. Optimization keeps some seeds valid and
/// shortens some paths.
#[test]
fn a_gripper_carried_past_a_pillar_stays_upright() {
    let robot = common::panda().unwrap();
    let bound = 5f32.to_radians();
    let down = common::upright(0.0);
    for device in common::devices(&robot) {
        let worlds = device.upload(&[common::pillar_scene()]).unwrap();
        let (start, goals) =
            common::upright_reaches(&device, &worlds, 16, &mut Rng::new(5)).unwrap();
        assert!(goals.len() >= 12, "only {} goals in reach", goals.len());
        let upright = HandConstraint {
            tilt: bound,
            ..HandConstraint::new(Hand(0), Pose::new(Vec3::ZERO, down))
        };
        let problems: Vec<PlanProblem> = goals
            .iter()
            .map(|g| PlanProblem {
                constraints: vec![upright],
                ..PlanProblem::new(start.clone(), g.clone())
            })
            .collect();
        let o = PlanOptions {
            seeds: 2,
            ..PlanOptions::default()
        };
        let result = batchplan::plan(&device, &worlds, &problems, &o).unwrap();
        assert_eq!(
            result.iter().filter(Result::is_ok).count(),
            problems.len(),
            "{}: every upright reach should be planned",
            device.name()
        );
        let (mut optimized, mut shorter) = (0, 0);
        for p in 0..problems.len() {
            let seeds: Vec<_> = result.seeds(p).collect();
            let valid = seeds
                .iter()
                .enumerate()
                .filter(|(_, planned)| planned.valid);
            for (seed, planned) in valid {
                let q = samples(&robot, planned.path);
                let most = q
                    .iter()
                    .map(|q| tilt_and_twist(&robot, q, Hand(0), down).0)
                    .fold(0.0, f32::max);
                assert!(
                    most <= bound + 1e-4,
                    "{}: problem {p}, seed {seed} tilts {:.3}° along its path",
                    device.name(),
                    most.to_degrees()
                );
                assert!(
                    free(&device, &worlds, &q),
                    "{}: problem {p}, seed {seed} collides",
                    device.name()
                );
                if seed > 0 {
                    optimized += 1;
                    shorter += usize::from(planned.length < seeds[0].length);
                }
            }
        }
        assert!(
            optimized >= problems.len() / 2 && shorter > 0,
            "{}: {optimized} optimized seeds valid, {shorter} shorter than their search",
            device.name()
        );
        let unconstrained: Vec<PlanProblem> = problems
            .iter()
            .map(|p| PlanProblem {
                constraints: vec![],
                ..p.clone()
            })
            .collect();
        let free_result = batchplan::plan(&device, &worlds, &unconstrained, &o).unwrap();
        let tilts: Vec<f32> = (free_result.iter().filter_map(Result::ok))
            .map(|planned| {
                samples(&robot, planned.path)
                    .iter()
                    .map(|q| tilt_and_twist(&robot, q, Hand(0), down).0.to_degrees())
                    .fold(0.0, f32::max)
            })
            .collect();
        let past = tilts.iter().filter(|&&t| t > bound.to_degrees()).count();
        assert!(
            2 * past > tilts.len(),
            "{}: most unconstrained paths should tilt past the bound, not {past} of {}: {tilts:?}",
            device.name(),
            tilts.len()
        );
    }
}

/// Optimized seeds that break their constraints are not valid: stopped after one step, the
/// straight lines optimization starts from still tilt the gripper past its bound, and every seed
/// still valid keeps it at 1 kHz.
#[test]
fn optimized_seeds_that_break_their_constraints_are_invalid() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[common::pillar_scene()]).unwrap();
    let (start, goals) = common::upright_reaches(&device, &worlds, 16, &mut Rng::new(5)).unwrap();
    let down = common::upright(0.0);
    let bound = 5f32.to_radians();
    let upright = HandConstraint {
        tilt: bound,
        ..HandConstraint::new(Hand(0), Pose::new(Vec3::ZERO, down))
    };
    let problems: Vec<PlanProblem> = goals
        .iter()
        .map(|g| PlanProblem {
            constraints: vec![upright],
            ..PlanProblem::new(start.clone(), g.clone())
        })
        .collect();
    let o = PlanOptions {
        seeds: 4,
        iterations: 1,
        ..PlanOptions::default()
    };
    let result = batchplan::plan(&device, &worlds, &problems, &o).unwrap();
    let (mut kept, mut refused) = (0, 0);
    for p in 0..problems.len() {
        // Seed 0 is the searched path; the optimized seeds follow it.
        let optimized = result.seeds(p).enumerate().skip(1);
        for (seed, planned) in optimized {
            if !planned.valid {
                refused += 1;
                continue;
            }
            let most = samples(&robot, planned.path)
                .iter()
                .map(|q| tilt_and_twist(&robot, q, Hand(0), down).0)
                .fold(0.0, f32::max);
            assert!(
                most <= bound + 1e-4,
                "problem {p}, seed {seed} is valid and tilts {:.2}°",
                most.to_degrees()
            );
            kept += 1;
        }
    }
    assert!(kept > 0 && refused > 0, "{kept} kept, {refused} refused");
}

/// A spline too short to follow its path within 1° is repaired keeping the bound: with 10 control
/// points, every upright reach plans with 10, and keeps the bound at 1 kHz. Reaches whose searched
/// path is over 4 rad are left out: the one such reach, twice the others' 2.2 rad on average, winds
/// as each machine rounds (5.4 rad on the M4 Pro, 4.9 on the Ryzen).
#[test]
fn short_splines_are_repaired_within_their_constraints() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[common::pillar_scene()]).unwrap();
    let (start, goals) =
        common::upright_reaches(&device, &worlds, 64, &mut Rng::new(1234)).unwrap();
    let down = common::upright(0.0);
    let bound = 1f32.to_radians();
    let upright = HandConstraint {
        tilt: bound,
        ..HandConstraint::new(Hand(0), Pose::new(Vec3::ZERO, down))
    };
    let problems: Vec<PlanProblem> = goals
        .iter()
        .map(|g| PlanProblem {
            constraints: vec![upright],
            ..PlanProblem::new(start.clone(), g.clone())
        })
        .collect();
    let searched = batchplan::plan(&device, &worlds, &problems, &PlanOptions::default()).unwrap();
    let problems: Vec<PlanProblem> = problems
        .into_iter()
        .enumerate()
        // A problem's one seed is its searched path.
        .filter(|&(i, _)| searched.seeds(i).all(|seed| seed.length < 4.0))
        .map(|(_, p)| p)
        .collect();
    assert!(
        problems.len() >= 50,
        "{} reaches under 4 rad",
        problems.len()
    );
    let o = PlanOptions {
        control_points: 10,
        ..PlanOptions::default()
    };
    let result = batchplan::plan(&device, &worlds, &problems, &o).unwrap();
    assert_eq!(
        result.iter().filter(Result::is_ok).count(),
        problems.len(),
        "every reach plans"
    );
    let solved = (result.iter().enumerate()).filter_map(|(i, answer)| Some((i, answer.ok()?)));
    for (i, planned) in solved {
        assert_eq!(
            planned.path.len(),
            o.control_points * robot.dof(),
            "problem {i}'s spline grew"
        );
        let most = samples(&robot, planned.path)
            .iter()
            .map(|q| tilt_and_twist(&robot, q, Hand(0), down).0)
            .fold(0.0, f32::max);
        assert!(
            most <= bound + 1e-4,
            "problem {i} tilts {:.3}°",
            most.to_degrees()
        );
    }
}

/// A spline fitted through a constrained path stays within the joints' ranges, where a start at a
/// joint's limit drew the fit's control points past it: here the start's third joint sits at its
/// limit, within 1° of upright.
#[test]
fn constrained_splines_stay_within_the_joint_ranges() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[common::pillar_scene()]).unwrap();
    // The IK solution with the most clearance in the zone's corner, not the one nearest the ready
    // pose: its third joint at its limit.
    let corner = IkProblem::new(Pose::new(common::zone_corner(), common::upright(0.0)));
    let start = batchplan::solve_ik(&device, &worlds, &[corner], &common::fixture_ik())
        .unwrap()
        .get(0)
        .expect("the corner is in reach")
        .best()
        .to_vec();
    let goals = common::upright_goals(&device, &worlds, &start, 32, &mut Rng::new(109)).unwrap();
    assert_eq!(
        start[2],
        robot.upper()[2],
        "the start should sit at joint 2's limit"
    );
    let upright = HandConstraint {
        tilt: 1f32.to_radians(),
        ..HandConstraint::new(Hand(0), Pose::new(Vec3::ZERO, common::upright(0.0)))
    };
    let problem = PlanProblem {
        constraints: vec![upright],
        ..PlanProblem::new(start, goals[6].clone())
    };
    let result = batchplan::plan(&device, &worlds, &[problem], &PlanOptions::default()).unwrap();
    let path = result.get(0).expect("a path").path;
    for point in path.chunks(robot.dof()) {
        for (j, v) in point.iter().enumerate() {
            assert!(
                (robot.lower()[j]..=robot.upper()[j]).contains(v),
                "a control point leaves joint {j}'s range: {v}"
            );
        }
    }
    samples(&robot, path);
}

/// A hand kept in a box 10 cm around the line between its ends, tilted within 0.5 rad and turned
/// within a little more than the goal's twist, keeps all three at every sample, where
/// unconstrained paths leave them.
#[test]
fn hands_stay_in_their_box_and_twist() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[common::pillar_scene()]).unwrap();
    let (start, goals) = common::upright_reaches(&device, &worlds, 24, &mut Rng::new(8)).unwrap();
    let from = robot.ee_pose(&start, Hand(0));
    let mut checked = [0; 2];
    for goal in &goals {
        let to = robot.ee_pose(goal, Hand(0));
        let middle = 0.5 * (from.position + to.position);
        let half = 0.5 * (to.position - from.position).abs() + Vec3::splat(0.1);
        let twist = tilt_and_twist(&robot, goal, Hand(0), from.rotation).1 + 0.15;
        let constraint = HandConstraint {
            position: half,
            tilt: 0.5,
            twist,
            ..HandConstraint::new(Hand(0), Pose::new(middle, from.rotation))
        };
        let problem = PlanProblem {
            constraints: vec![constraint],
            ..PlanProblem::new(start.clone(), goal.clone())
        };
        let plain = PlanProblem::new(start.clone(), goal.clone());
        // Problems the box leaves no way through give up sooner.
        let o = PlanOptions {
            rrt: RrtOptions {
                max_iterations: 2000,
                ..PlanOptions::default().rrt
            },
            ..PlanOptions::default()
        };
        let result = batchplan::plan(&device, &worlds, &[problem, plain], &o).unwrap();
        let outside = |q: &[f32]| {
            ((robot.ee_pose(q, Hand(0)).position - middle).abs() - half).max_element() > 1e-4
        };
        let twisted = |q: &[f32]| {
            let (tilt, turn) = tilt_and_twist(&robot, q, Hand(0), from.rotation);
            tilt > 0.5 + 1e-4 || turn > twist + 1e-4
        };
        if let Ok(planned) = result.get(0) {
            let q = samples(&robot, planned.path);
            assert!(
                !q.iter().any(|q| outside(q)),
                "a constrained path leaves its box"
            );
            assert!(
                !q.iter().any(|q| twisted(q)),
                "a constrained path tilts or turns past its bound"
            );
            checked[0] += 1;
        }
        let q = samples(&robot, result.get(1).expect("an unconstrained path").path);
        checked[1] += usize::from(q.iter().any(|q| outside(q) || twisted(q)));
    }
    assert!(
        checked[0] >= 3 && checked[1] >= 3,
        "{} constrained paths checked, {} unconstrained ones leave the bounds",
        checked[0],
        checked[1]
    );
}

/// On two arms, the left one carries its gripper upright while the right one waits: the held
/// joints keep the start's values bit for bit at every control point, and the left hand keeps
/// its bound.
#[test]
fn an_arm_carries_upright_while_the_other_waits() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[batchplan::World::default()]).unwrap();
    let start = robot.default_q().to_vec();
    let (left, right) = (robot.hand_joints(Hand(0)), robot.hand_joints(Hand(1)));
    let rotation = robot.ee_pose(&start, Hand(0)).rotation;
    let bound = 0.1;
    let mut rng = Rng::new(3);
    let mut planned = 0;
    for _ in 0..8 {
        // A goal for the left arm by IK at an upright pose nearby.
        let target = robot.ee_pose(&start, Hand(0)).position
            + Vec3::new(
                rng.range(-0.15, 0.15),
                rng.range(-0.2, 0.2),
                rng.range(-0.15, 0.1),
            );
        let ik = batchplan::IkProblem {
            targets: vec![Some(Pose::new(target, rotation)), None],
            seed: Some(start.clone()),
            ..batchplan::IkProblem::new(Pose::new(target, rotation))
        };
        let solved = batchplan::solve_ik(&device, &worlds, &[ik], &Default::default()).unwrap();
        let Some(goal) = solved.get(0).map(|solutions| solutions.nearest(&start)) else {
            continue;
        };
        let problem = PlanProblem {
            hold: right.clone(),
            constraints: vec![HandConstraint {
                tilt: bound,
                ..HandConstraint::new(Hand(0), Pose::new(Vec3::ZERO, rotation))
            }],
            ..PlanProblem::new(start.clone(), goal.to_vec())
        };
        let result =
            batchplan::plan(&device, &worlds, &[problem], &PlanOptions::default()).unwrap();
        let Ok(path) = result.get(0).map(|planned| planned.path) else {
            continue;
        };
        for point in path.chunks(robot.dof()) {
            assert!(
                right.iter().all(|&j| point[j] == start[j]),
                "a held joint moved"
            );
        }
        let moved = path
            .chunks(robot.dof())
            .any(|p| left.iter().any(|&j| p[j] != start[j]));
        assert!(moved, "the left arm should move");
        for q in samples(&robot, path) {
            assert!(tilt_and_twist(&robot, &q, Hand(0), rotation).0 <= bound + 1e-4);
        }
        planned += 1;
    }
    assert!(planned >= 5, "{planned} of 8 planned");
}

/// How far hand 1 is from its place `relative` in hand 0's frame: along each of that frame's axes
/// at most (meters), and its tilt and twist (radians).
fn off_its_place(robot: &Robot, q: &[f32], relative: Pose) -> (f32, f32, f32) {
    let (a, b) = (robot.ee_pose(q, Hand(0)), robot.ee_pose(q, Hand(1)));
    let now = a.inverse().mul_pose(b);
    let away = (now.position - relative.position).abs().max_element();
    let (tilt, twist) = {
        let m = relative.rotation.inverse() * now.rotation;
        let r = glam::Mat3::from_quat(m);
        let tilt = (m * Vec3::Z).angle_between(Vec3::Z);
        let twist = (r.x_axis.y - r.y_axis.x).atan2(r.x_axis.x + r.y_axis.y);
        (tilt, twist.abs())
    };
    (away, tilt, twist)
}

/// Two arms carry a tray between them over a block, the tray kept level: the right hand pinned to
/// its place in the left hand's frame, the left within 5° of straight down. Every path, sampled
/// densely once timed, keeps the right hand within 2 mm and 0.02 rad of its place, the floors of
/// a constraint relative to another hand, and the left hand level, and is collision-free; the same
/// problems planned without the constraints pull the hands centimeters apart, and are hardly
/// shorter: shortcuts that leave the constraints walk projected instead. Over sampling seeds 0-23
/// the carries average 0.982 to 1.129 times the unconstrained paths' length, and 1.171 to 1.663
/// with straight shortcuts alone (M4 Pro, CPU). A goal 1.5 mm off its place plans, within the
/// floor; one 4 mm off is an input error.
#[test]
fn two_hands_carry_a_tray_level_between_them() {
    let robot = common::two_pandas().unwrap();
    let bound = 5f32.to_radians();
    for device in common::devices(&robot) {
        let worlds = device.upload(&[common::tray_scene()]).unwrap();
        let common::TrayCarries {
            start,
            place,
            goals,
        } = common::tray_carries(&device, &worlds).unwrap();
        assert!(goals.len() >= 4, "only {} goals in reach", goals.len());
        let carried = common::carried_level(place, bound).to_vec();
        let problems: Vec<PlanProblem> = goals
            .iter()
            .map(|g| PlanProblem {
                constraints: carried.clone(),
                ..PlanProblem::new(start.clone(), g.clone())
            })
            .collect();
        let o = PlanOptions::default();
        let result = batchplan::plan(&device, &worlds, &problems, &o).unwrap();
        assert_eq!(
            result.iter().filter(Result::is_ok).count(),
            problems.len(),
            "{}: every carry should be planned",
            device.name()
        );
        let solved = (result.iter().enumerate()).filter_map(|(i, answer)| Some((i, answer.ok()?)));
        for (i, planned) in solved {
            let q = samples(&robot, planned.path);
            let (mut away, mut turned, mut tilted) = (0.0f32, 0.0f32, 0.0f32);
            for q in &q {
                let (a, tilt, twist) = off_its_place(&robot, q, place);
                away = away.max(a);
                turned = turned.max(tilt.max(twist));
                tilted = tilted.max(tilt_and_twist(&robot, q, Hand(0), common::upright(0.0)).0);
            }
            assert!(
                away <= 2e-3 + 1e-5 && turned <= 0.02 + 1e-4 && tilted <= bound + 1e-4,
                "{}: carry {} moves the right hand {:.2} mm and {:.4} rad off its place, and \
                 tilts the left {:.2}°",
                device.name(),
                i,
                away * 1e3,
                turned,
                tilted.to_degrees()
            );
            assert!(
                free(&device, &worlds, &q),
                "{}: carry {i} collides",
                device.name()
            );
        }
        let unconstrained: Vec<PlanProblem> = problems
            .iter()
            .map(|p| PlanProblem {
                constraints: vec![],
                ..p.clone()
            })
            .collect();
        let loose = batchplan::plan(&device, &worlds, &unconstrained, &o).unwrap();
        let mean = |r: &batchplan::PlanResult| {
            let lengths: Vec<f32> = (r.iter().filter_map(Result::ok))
                .map(|planned| planned.length)
                .collect();
            lengths.iter().sum::<f32>() / lengths.len() as f32
        };
        let (kept, free) = (mean(&result), mean(&loose));
        eprintln!(
            "{}: carries {kept:.3} rad long on average, {free:.3} unconstrained",
            device.name()
        );
        assert!(
            kept <= 1.14 * free,
            "{}: carries average {kept:.3} rad, against {free:.3} unconstrained",
            device.name()
        );
        let apart = (loose.iter().filter_map(Result::ok))
            .filter(|planned| {
                let q = samples(&robot, planned.path);
                q.iter().any(|q| off_its_place(&robot, q, place).0 > 0.01)
            })
            .count();
        assert!(
            2 * apart > problems.len(),
            "{}: most unconstrained carries should pull the hands apart, not {apart} of {}",
            device.name(),
            problems.len()
        );
        // The goal IK solves with the right hand off its place: within the floor, and past it.
        let carry = |off: f32| {
            let shifted = Pose::new(place.position + Vec3::X * off, place.rotation);
            let at = common::tray(Vec3::new(0.62, 0.0, 0.32), 0.0);
            let goal = common::tray_grip(&device, &worlds, at, Some(shifted), &start)
                .unwrap()
                .expect("the shifted goal is in reach");
            let problem = PlanProblem {
                constraints: carried.clone(),
                ..PlanProblem::new(start.clone(), goal)
            };
            batchplan::plan(&device, &worlds, &[problem], &o).map(|r| r.get(0).is_ok())
        };
        assert!(
            carry(1.5e-3).unwrap(),
            "{}: 1.5 mm off its place plans",
            device.name()
        );
        let off = carry(4e-3);
        assert!(
            matches!(off, Err(Error::Input(_))),
            "4 mm off its place should be an input error, got {off:?}"
        );
    }
}

/// A spline with too few control points to follow its path gets more: with 7 control points, one
/// of them free, the fits and repairs of two arms carrying a tray level all fail, and every carry
/// plans with more, keeping the right hand within the floors of its place and the left level at
/// 1 kHz, collision-free. The optimized seeds keep 7.
#[test]
fn splines_too_short_for_their_paths_grow() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[common::tray_scene()]).unwrap();
    let common::TrayCarries {
        start,
        place,
        goals,
    } = common::tray_carries(&device, &worlds).unwrap();
    let bound = 5f32.to_radians();
    let carried = common::carried_level(place, bound).to_vec();
    let problems: Vec<PlanProblem> = goals
        .iter()
        .map(|g| PlanProblem {
            constraints: carried.clone(),
            ..PlanProblem::new(start.clone(), g.clone())
        })
        .collect();
    let o = PlanOptions {
        control_points: 7,
        seeds: 2,
        ..PlanOptions::default()
    };
    let result = batchplan::plan(&device, &worlds, &problems, &o).unwrap();
    assert_eq!(
        result.iter().filter(Result::is_ok).count(),
        problems.len(),
        "every carry plans"
    );
    let n = robot.dof();
    let solved = (result.iter().enumerate()).filter_map(|(i, answer)| Some((i, answer.ok()?)));
    for (i, planned) in solved {
        // Seed 0 is the searched path; the optimized seeds follow it.
        let mut optimized = result.seeds(i).skip(1);
        assert!(
            optimized.all(|seed| seed.path.len() == o.control_points * n),
            "carry {i}: an optimized seed has other than {} control points",
            o.control_points
        );
        assert!(
            planned.path.len() > o.control_points * n,
            "carry {i} plans with {} control points",
            o.control_points
        );
        let q = samples(&robot, planned.path);
        for q in &q {
            let (away, tilt, twist) = off_its_place(&robot, q, place);
            let level = tilt_and_twist(&robot, q, Hand(0), common::upright(0.0)).0;
            assert!(
                away <= 2e-3 + 1e-5 && tilt.max(twist) <= 0.02 + 1e-4 && level <= bound + 1e-4,
                "carry {} moves the right hand {:.2} mm and {:.4} rad off its place, and tilts \
                 the left {:.2}°",
                i,
                away * 1e3,
                tilt.max(twist),
                level.to_degrees()
            );
        }
        assert!(free(&device, &worlds, &q), "carry {i} collides");
    }
}

/// A constrained problem plans the same alone, in a batch with others, and on every device. The
/// gripper stays upright inside the zone grown by 5 cm, which leaves the arm little room past the
/// pillar, so the plans come from sampling.
#[test]
fn constrained_plans_do_not_depend_on_the_batch_or_device() {
    let robot = common::panda().unwrap();
    let cpu = Device::cpu(&robot).unwrap();
    let worlds = cpu.upload(&[common::pillar_scene()]).unwrap();
    let (start, goals) = common::upright_reaches(&cpu, &worlds, 12, &mut Rng::new(21)).unwrap();
    let middle = 0.5 * (common::ZONE_MIN + common::ZONE_MAX);
    let upright = HandConstraint {
        position: 0.5 * (common::ZONE_MAX - common::ZONE_MIN) + Vec3::splat(0.05),
        tilt: 0.1,
        ..HandConstraint::new(Hand(0), Pose::new(middle, common::upright(0.0)))
    };
    let problems: Vec<PlanProblem> = goals
        .iter()
        .enumerate()
        .map(|(i, g)| PlanProblem {
            // Every other problem unconstrained, so constrained ones share batches with others.
            constraints: if i % 2 == 0 { vec![upright] } else { vec![] },
            ..PlanProblem::new(start.clone(), g.clone())
        })
        .collect();
    let o = PlanOptions {
        rrt: RrtOptions {
            max_iterations: 1000,
            ..PlanOptions::default().rrt
        },
        ..PlanOptions::default()
    };
    let mut runs = vec![];
    for device in common::devices(&robot) {
        let worlds = device.upload(&[common::pillar_scene()]).unwrap();
        let batch = batchplan::plan(&device, &worlds, &problems, &o).unwrap();
        let alone: Vec<Option<Vec<f32>>> = problems
            .iter()
            .map(|p| {
                let r = batchplan::plan(&device, &worlds, std::slice::from_ref(p), &o).unwrap();
                r.get(0).ok().map(|planned| planned.path.to_vec())
            })
            .collect();
        let batched: Vec<Option<Vec<f32>>> = batch
            .iter()
            .map(|answer| answer.ok().map(|planned| planned.path.to_vec()))
            .collect();
        assert_eq!(
            batched,
            alone,
            "{}: a batch plans differently",
            device.name()
        );
        assert!(
            batched.iter().step_by(2).filter(|p| p.is_some()).count() >= 2,
            "too few constrained plans"
        );
        runs.push(batched);
    }
    if let [cpu, gpu] = &runs[..] {
        assert_eq!(cpu, gpu, "the devices plan differently");
    }
    // The constrained plans come from sampling, which the batch could disturb: another seed plans
    // some of them differently.
    let reseeded = PlanOptions {
        rrt: RrtOptions {
            rng_seed: 99,
            ..o.rrt
        },
        ..o
    };
    let other = batchplan::plan(&cpu, &worlds, &problems, &reseeded).unwrap();
    let changed = (0..problems.len())
        .step_by(2)
        .filter(|&i| other.get(i).ok().map(|planned| planned.path.to_vec()) != runs[0][i])
        .count();
    assert!(changed > 0, "no constrained plan depends on its samples");
}
