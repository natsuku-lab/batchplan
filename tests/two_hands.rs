//! One object held by two hands (`Held::also`): every call that holds it keeps both at their
//! grasps, the object rigid between them, where each hand's fingers may touch it. GPU parts are
//! skipped when no adapter is available unless `BATCHPLAN_REQUIRE_GPU=1`.

#[path = "../examples/common/mod.rs"]
mod common;

use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;

use batchplan::live::{Follower, FollowerOptions, Keeps};
use batchplan::{
    CandidateStop, Contact, Device, Error, Goal, Grip, GripperCalibration, Hand, HandGrasps,
    Handover, Held, Hold, IkFailure, IkProblem, Obstacle, ObstacleId, Pick, Place, PlanFailure,
    PlanOptions, PlanProblem, Pose, Release, Robot, RobotPart, Sequence, Shape, ShapeGraspOptions,
    TaskFailure, TaskOptions, TaskPlan, TaskStep, Timing, ToolPath, ToolPathOptions, ToolPathStop,
    Trajectory, World, WorldId, WorldPart, Worlds,
};
use glam::{Quat, Vec3};

/// A bar 32 cm long, 3 cm thick, held from above by the left hand 12 cm to one side of its
/// middle and by the right hand 12 cm to the other, each closing across it, turned half a turn
/// from the other.
fn bar() -> Held {
    let grasp = |side: f32| {
        Pose::new(
            Vec3::new(0.0, 0.12 * side, 0.0),
            common::upright(FRAC_PI_2 * side),
        )
    };
    Held {
        parts: vec![],
        carries: vec![],
        touch_links: vec![],
        hand: Hand(0),
        object: Obstacle::cuboid(Vec3::ZERO, Vec3::new(0.015, 0.16, 0.015)),
        grasp: grasp(1.0),
        also: vec![Grip {
            hand: Hand(1),
            grasp: grasp(-1.0),
        }],
        locked: Default::default(),
        spheres: Default::default(),
        payload: None,
    }
}

/// The left hand's pose where the bar lies level with its middle at `at`, turned `yaw` about the
/// vertical.
fn left_at(at: Vec3, yaw: f32) -> Pose {
    common::tray(at, yaw).mul_pose(bar().grasp)
}

/// How far the right hand is from its grasp of the bar the left hand holds: meters, radians.
fn off_its_grasp(robot: &Robot, q: &[f32]) -> (f32, f32) {
    off_grasp(robot, &bar(), q)
}

/// How far `held`'s other hand is from its grasp of what its hand holds: along each of the grasp's
/// axes at most, which is what a hold bounds, in meters, and in radians.
fn off_grasp(robot: &Robot, held: &Held, q: &[f32]) -> (f32, f32) {
    let there = robot
        .ee_pose(q, held.hand)
        .mul_pose(held.grasp.inverse())
        .mul_pose(held.also[0].grasp);
    let other = robot.ee_pose(q, held.also[0].hand);
    (
        (there.rotation.inverse() * (other.position - there.position))
            .abs()
            .max_element(),
        other.rotation.angle_between(there.rotation),
    )
}

/// The farthest the right hand strays from its grasp over a path, sampled at 1 kHz once timed.
fn strays(robot: &Robot, path: &[f32]) -> (f32, f32) {
    strays_from(robot, &bar(), path)
}

/// The farthest `held`'s other hand strays from its grasp over a path, sampled at 1 kHz once
/// timed.
fn strays_from(robot: &Robot, held: &Held, path: &[f32]) -> (f32, f32) {
    let trajectory = Trajectory::time(robot, path, &Timing::default()).unwrap();
    trajectory.check(robot, None).unwrap();
    let timed = trajectory.sample(1000.0).unwrap();
    let off = timed.positions.chunks(timed.dof);
    off.map(|q| off_grasp(robot, held, q))
        .fold((0.0, 0.0), |(a, b), (c, d)| {
            (f32::max(a, c), f32::max(b, d))
        })
}

/// Both hands on the bar where it lies at `at`, by IK for the left hand's pose alone: the
/// collision-free solution nearest `seed`.
fn holding_at(device: &Device, worlds: &Worlds, at: Vec3, seed: &[f32]) -> Vec<f32> {
    let problem = IkProblem {
        seed: Some(seed.to_vec()),
        holding: vec![bar()],
        ..IkProblem {
            targets: vec![Some(left_at(at, 0.0)), None],
            ..IkProblem::new(Pose::IDENTITY)
        }
    };
    let solved = batchplan::solve_ik(device, worlds, &[problem], &common::fixture_ik()).unwrap();
    solved
        .at(0)
        .expect("the bar is in reach")
        .nearest(seed)
        .to_vec()
}

fn input<T: std::fmt::Debug>(result: Result<T, Error>, names: &str) {
    match result {
        Err(Error::Input(message)) => assert!(message.contains(names), "{message}"),
        other => panic!("an input error naming {names:?}, got {other:?}"),
    }
}

const LOW: Vec3 = Vec3::new(0.3, 0.0, 0.2);

/// IK given the left hand's pose puts the right hand at its grasp; a pose of its own that keeps
/// its pin is taken as its grasp, and one that breaks it is refused. The bar may touch both hands:
/// held by the left alone it collides with the right there. With a tool on each hand, the right,
/// given no pose, is placed and measured at its IK frame, and a failure out of its reach names it.
#[test]
fn ik_places_the_other_hand_at_its_grasp() {
    let robot = common::two_pandas().unwrap();
    let ready = robot.default_q().to_vec();
    assert!(
        off_its_grasp(&robot, &ready).0 > 0.05,
        "the hands start off the bar, so IK has to place the right one"
    );
    for device in common::devices(&robot) {
        let worlds = device.upload(&[common::tray_scene()]).unwrap();
        let held = bar();
        let left = left_at(LOW, 0.0);
        let right = left
            .mul_pose(held.grasp.inverse())
            .mul_pose(held.also[0].grasp);
        let problem = |second: Option<Pose>| IkProblem {
            seed: Some(ready.clone()),
            holding: vec![bar()],
            ..IkProblem {
                targets: vec![Some(left), second],
                ..IkProblem::new(Pose::IDENTITY)
            }
        };
        let o = common::fixture_ik();
        let solved = batchplan::solve_ik(&device, &worlds, &[problem(None)], &o).unwrap();
        let q = solved.at(0).expect("the bar is in reach").nearest(&ready);
        let (away, turned) = off_its_grasp(&robot, q);
        assert!(
            away <= 2e-3 && turned <= 0.02,
            "{}: the right hand is {:.2} mm and {turned:.4} rad off its grasp",
            device.name(),
            away * 1e3
        );
        // Both hands' links may touch it; with the left alone holding it, the right is in it.
        let alone = Held {
            also: vec![],
            ..bar()
        };
        let touches = |held: &Held| {
            let contacts = device.contacts(
                &worlds,
                &[WorldId(0)],
                q,
                0.0,
                &[std::slice::from_ref(held)],
            );
            contacts.unwrap().remove(0)
        };
        assert!(touches(&held).is_empty(), "{:?}", touches(&held));
        assert!(
            !touches(&alone).is_empty(),
            "held by the left hand alone, the bar collides with the right"
        );
        // A pose of its own is measured as its pin measures a configuration: 1.6 mm along each
        // axis, 2.8 mm away in all, keeps it; 2.5 mm along one axis does not.
        let off = |by: Vec3| Pose::new(right.position + by, right.rotation);
        let near = problem(Some(off(Vec3::splat(1.6e-3))));
        let near = batchplan::solve_ik(&device, &worlds, &[near], &o).unwrap();
        // Taken as its grasp, it solves as the hand given no pose does.
        assert!(near.seeds(0).eq(solved.seeds(0)), "{}", device.name());
        let far = problem(Some(off(Vec3::X * 2.5e-3)));
        let far = batchplan::solve_ik(&device, &worlds, &[far], &o);
        input(
            far,
            "IK problem 0: the pose given hand 1 is off its grasp of the object hand 0 holds",
        );
        // A tool on each hand: the left's pose is its tool's; at every seed the errors are the
        // left's tool's and the right's IK frame's.
        let tip = Pose::new(Vec3::new(0.0, 0.0, 0.1), Quat::IDENTITY);
        let tooled = IkProblem {
            targets: vec![Some(left.mul_pose(tip)), None],
            tool_offsets: vec![Some(tip), Some(tip)],
            ..problem(None)
        };
        let solved = batchplan::solve_ik(&device, &worlds, std::slice::from_ref(&tooled), &o);
        let solved = solved.unwrap();
        for (k, seed) in solved.seeds(0).enumerate() {
            let q = seed.q;
            let tool = robot.ee_pose(q, Hand(0)).mul_pose(tip).position;
            let tool = tool.distance(left.mul_pose(tip).position);
            let hand = robot.ee_pose(q, Hand(1)).position.distance(right.position);
            let read = seed.position_error;
            assert!(
                (read - tool.max(hand)).abs() < 1e-5,
                "{}: seed {k} reads {read} m, the left's tool is {tool} m off, the right {hand} m",
                device.name()
            );
        }
        // The right's grasp 3 m off the bar, out of its reach.
        let beyond = Grip {
            grasp: Pose::new(Vec3::new(0.0, -3.0, 0.0), held.also[0].grasp.rotation),
            ..held.also[0]
        };
        let beyond = [IkProblem {
            holding: vec![Held {
                also: vec![beyond],
                ..bar()
            }],
            ..tooled
        }];
        let result = batchplan::solve_ik(&device, &worlds, &beyond, &o).unwrap();
        let failure = &batchplan::ik::failures(&device, &worlds, &beyond, &result, &o).unwrap()[0];
        assert!(
            matches!(failure, Some(IkFailure::Unreachable { hands })
                if hands.iter().any(|h| h.hand == Hand(1) && !h.converged)),
            "{}: the right hand short of its grasp: {failure:?}",
            device.name()
        );
    }
}

/// Plans holding the bar with both hands, given the left hand's goal pose alone, carry it over a
/// block: every path, sampled at 1 kHz once timed, keeps the right hand within 2 mm and 0.02 rad
/// of its grasp, the floors of a pin, and is collision-free with the bar in both hands. The same
/// ends planned holding nothing pull the hands centimeters apart. A start with the right hand off
/// the bar is refused.
#[test]
fn plans_carry_what_two_hands_hold_rigid_between_them() {
    let robot = common::two_pandas().unwrap();
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[common::tray_scene()]).unwrap();
        let start = holding_at(&device, &worlds, LOW, robot.default_q());
        let beyond = [
            (Vec3::new(0.62, 0.0, 0.32), 0.0),
            (Vec3::new(0.62, 0.05, 0.36), 0.3),
            (Vec3::new(0.6, -0.05, 0.34), -0.3),
            (Vec3::new(0.65, 0.0, 0.4), 0.15),
        ];
        let problems: Vec<PlanProblem> = beyond
            .iter()
            .map(|&(at, yaw)| PlanProblem {
                holding: vec![bar()],
                ..PlanProblem::new(
                    start.clone(),
                    Goal::Poses(vec![Some(left_at(at, yaw)), None]),
                )
            })
            .collect();
        let o = PlanOptions::default();
        let result = batchplan::plan(&device, &worlds, &problems, &o).unwrap();
        let solved: Vec<_> = (result.iter().enumerate())
            .filter_map(|(i, planned)| Some((i, planned.ok()?)))
            .collect();
        assert!(
            solved.len() >= 3,
            "{name}: {} of {} carries planned: {:?}",
            solved.len(),
            problems.len(),
            result.iter().map(Result::err).collect::<Vec<_>>()
        );
        let held = bar();
        let (mut apart, mut placed) = (0, 0);
        // Timed by the planner too, whose control points lie elsewhere along the path.
        let o_timed = PlanOptions {
            timed: true,
            ..PlanOptions::default()
        };
        let timed = batchplan::plan(&device, &worlds, &problems, &o_timed).unwrap();
        for &(i, planned) in &solved {
            let quicker = timed.at(i).expect("timing refuses no path").path;
            placed += usize::from(quicker != planned.path);
            for path in [planned.path, quicker] {
                let (away, turned) = strays(&robot, path);
                assert!(
                    away <= 2e-3 + 1e-5 && turned <= 0.02 + 1e-4,
                    "{name}: carry {i} moves the right hand {:.2} mm and {turned:.4} rad off its \
                     grasp",
                    away * 1e3
                );
            }
            let timed = Trajectory::time(&robot, planned.path, &Timing::default()).unwrap();
            let timed = timed.sample(1000.0).unwrap();
            let samples = timed.positions.len() / timed.dof;
            let contacts = device.contacts(
                &worlds,
                &vec![WorldId(0); samples],
                &timed.positions,
                0.0,
                &vec![std::slice::from_ref(&held); samples],
            );
            let colliding = contacts.unwrap().iter().filter(|c| !c.is_empty()).count();
            assert_eq!(colliding, 0, "{name}: carry {i} collides");
            // The same ends, holding nothing.
            let n = robot.dof();
            let goal = planned.path[planned.path.len() - n..].to_vec();
            let loose = [PlanProblem::new(start.clone(), goal)];
            let loose = batchplan::plan(&device, &worlds, &loose, &o).unwrap();
            if let Ok(free) = loose.at(0)
                && strays(&robot, free.path).0 > 0.01
            {
                apart += 1;
            }
        }
        assert!(
            2 * placed > solved.len(),
            "{name}: {placed} carries placed anew"
        );
        assert!(
            2 * apart > solved.len(),
            "{name}: most carries planned holding nothing should pull the hands apart, not {apart}"
        );
        let off = PlanProblem {
            start: robot.default_q().to_vec(),
            ..problems[0].clone()
        };
        input(
            batchplan::plan(&device, &worlds, &[off], &o),
            "at the start, hand 1 is not at its grasp of the object hand 0 holds",
        );
        // A goal pose of the right hand's own, 4 mm from its grasp, is the problem's to answer for.
        let left = left_at(beyond[0].0, beyond[0].1);
        let right = left
            .mul_pose(held.grasp.inverse())
            .mul_pose(held.also[0].grasp);
        let shifted = Pose::new(right.position + Vec3::X * 4e-3, right.rotation);
        let apart = PlanProblem {
            goal: Goal::Poses(vec![Some(left), Some(shifted)]),
            ..problems[0].clone()
        };
        input(
            batchplan::plan(&device, &worlds, &[problems[0].clone(), apart], &o),
            "problem 1: the pose given hand 1 is off its grasp of the object hand 0 holds",
        );
    }
}

/// A hold names each other hand once, a hand of the robot's other than its own, at a finite
/// grasp with a unit rotation: anything else is an input error of the problem that holds so,
/// from IK and from a plan.
#[test]
fn a_hold_another_hand_cannot_share_is_an_input_error() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[common::tray_scene()]).unwrap();
    let start = holding_at(&device, &worlds, LOW, robot.default_q());
    let second = bar().also[0];
    let with = |also: Vec<Grip>| Held { also, ..bar() };
    let scaled = Pose::new(second.grasp.position, second.grasp.rotation * 2.0);
    let not_finite = Pose::new(Vec3::new(f32::NAN, 0.0, 0.0), second.grasp.rotation);
    let cases = [
        (
            vec![Grip {
                hand: Hand(2),
                ..second
            }],
            "also[0].hand names hand 2 of 2",
        ),
        (
            vec![Grip {
                hand: Hand(0),
                ..second
            }],
            "hand 0 holds the object too",
        ),
        (vec![second, second], "hand 1 holds the object too"),
        (
            vec![Grip {
                grasp: scaled,
                ..second
            }],
            "hand 1's grasp of the held object must be finite with a unit rotation",
        ),
        (
            vec![Grip {
                grasp: not_finite,
                ..second
            }],
            "hand 1's grasp of the held object must be finite with a unit rotation",
        ),
    ];
    // A device that holds something in a hand already cannot take a hold that hand shares.
    let cube = Held {
        parts: vec![],
        carries: vec![],
        touch_links: vec![],
        hand: Hand(1),
        also: vec![],
        object: Obstacle::cuboid(Vec3::ZERO, Vec3::splat(0.02)),
        grasp: Pose::IDENTITY,
        locked: Default::default(),
        spheres: Default::default(),
        payload: None,
    };
    let busy = robot.attach(&cube.attachment(&robot).unwrap()).unwrap();
    let busy = device.with_robot(&busy).unwrap();
    let ik = IkProblem {
        seed: Some(start.clone()),
        holding: vec![bar()],
        ..IkProblem {
            targets: vec![Some(left_at(LOW, 0.0)), None],
            ..IkProblem::new(Pose::IDENTITY)
        }
    };
    input(
        batchplan::solve_ik(&busy, &worlds, &[ik], &common::fixture_ik()),
        "hand 1 holds the object too, and the robot already holds one there",
    );
    for (also, names) in cases {
        let held = with(also);
        let ik = IkProblem {
            seed: Some(start.clone()),
            holding: vec![held.clone()],
            ..IkProblem {
                targets: vec![Some(left_at(LOW, 0.0)), None],
                ..IkProblem::new(Pose::IDENTITY)
            }
        };
        let solved = batchplan::solve_ik(&device, &worlds, &[ik], &common::fixture_ik());
        input(solved, names);
        let carry = PlanProblem {
            holding: vec![held],
            ..PlanProblem::new(start.clone(), start.clone())
        };
        let planned = batchplan::plan(&device, &worlds, &[carry], &PlanOptions::default());
        input(planned, names);
    }
}

/// A join's blends keep both hands on what they hold: eight carries that zigzag across the
/// block's near side, turning the bar each way, joined 30 cm wide, planned at four seeds. Holding
/// nothing, the blends pull the right hand off the bar, how far turning on which of IK's equally
/// clear solutions each carry ends at: 2.1 to 13 mm over 32 seeds, 6 mm or more at three quarters
/// of them, on the M4 Pro and the Ryzen (2026-12-22). Holding it, the joins still blend, and the
/// right hand keeps its grasp at every seed. A blend is checked at the join's resolution,
/// as a plan's spline is, and between checks it strays past a pin's floors (2 mm, 0.02 rad) by a
/// hair: at 1 kHz to 2.44 mm and 0.0144 rad on the Ryzen and 1.93 mm on the M4 Pro (2026-11-27),
/// so the bound here is one and a half floors.
#[test]
fn joins_keep_both_hands_on_what_they_hold() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[common::tray_scene()]).unwrap();
    let n = robot.dof();
    let stops = [
        (Vec3::new(0.0, 0.15, 0.25), 0.5),
        (Vec3::new(0.02, -0.15, 0.05), -0.5),
        (Vec3::new(-0.05, 0.12, 0.3), 0.6),
        (Vec3::new(0.0, -0.12, 0.1), -0.6),
        (Vec3::new(0.02, 0.1, 0.2), 0.3),
        (Vec3::new(-0.04, -0.1, 0.3), -0.4),
        (Vec3::new(0.0, 0.15, 0.1), 0.5),
        (Vec3::ZERO, 0.0),
    ];
    // The farthest the right hand strays from its grasp over the joined motion, in meters and
    // radians, and how many joins blend.
    let joined = |paths: &[Vec<f32>], holding: Vec<Held>| {
        let sequence = Sequence {
            world: WorldId(0),
            blends: vec![0.3; paths.len() - 1],
            paths: paths.to_vec(),
            constraints: vec![],
            holding,
        };
        let joined = batchplan::join(&device, &worlds, &[sequence]);
        let joined = joined.unwrap().swap_remove(0);
        let off = joined.paths.iter().map(|path| strays(&robot, path));
        let (away, turned) = off.fold((0.0, 0.0), |(a, b), (c, d)| {
            (f32::max(a, c), f32::max(b, d))
        });
        (away, turned, joined.blends.iter().flatten().count())
    };
    let mut farthest = 0.0f32;
    for rng_seed in 0..4 {
        let o = PlanOptions {
            rng_seed,
            ..PlanOptions::default()
        };
        let mut from = holding_at(&device, &worlds, LOW, robot.default_q());
        let mut paths = vec![];
        for (at, yaw) in stops {
            let carry = PlanProblem {
                holding: vec![bar()],
                ..PlanProblem::new(
                    from.clone(),
                    Goal::Poses(vec![Some(left_at(LOW + at, yaw)), None]),
                )
            };
            let planned = batchplan::plan(&device, &worlds, &[carry], &o).unwrap();
            let path = planned.at(0).expect("the carry plans").path.to_vec();
            from = path[path.len() - n..].to_vec();
            paths.push(path);
        }
        let (free, _, _) = joined(&paths, vec![]);
        farthest = farthest.max(free);
        let (away, turned, blended) = joined(&paths, vec![bar()]);
        assert!(
            away <= 3e-3 && turned <= 0.03,
            "seed {rng_seed}: holding the bar, the right hand strays {:.2} mm and {turned:.4} rad \
             from its grasp",
            away * 1e3
        );
        assert!(
            blended > 0,
            "seed {rng_seed}: holding the bar, no join blends"
        );
    }
    assert!(
        farthest > 4e-3,
        "holding nothing, the blends pull the right hand {:.2} mm off the bar: not past its pin",
        farthest * 1e3
    );
}

/// A follower holding the bar with both hands keeps them on it as a constraint of its replans: a
/// trajectory that ends with the right hand off the bar is refused where it would replan.
#[test]
fn a_follower_keeps_both_hands_on_what_it_holds() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[common::tray_scene()]).unwrap();
    let start = holding_at(&device, &worlds, LOW, robot.default_q());
    let away = [PlanProblem::new(start, robot.default_q())];
    let away = batchplan::plan(&device, &worlds, &away, &PlanOptions::default()).unwrap();
    let path = away.at(0).expect("the hands leave the bar").path;
    let trajectory = Trajectory::time(&robot, path, &Timing::default()).unwrap();
    let options = |holding: Vec<Held>| FollowerOptions {
        holding,
        keeps: Keeps::Goal,
        ..FollowerOptions::default()
    };
    assert!(
        Follower::try_new(&robot, WorldId(0), trajectory.clone(), 0.0, options(vec![])).is_ok()
    );
    let one_hand = Held {
        also: vec![],
        ..bar()
    };
    let alone = Follower::try_new(
        &robot,
        WorldId(0),
        trajectory.clone(),
        0.0,
        options(vec![one_hand]),
    );
    assert!(alone.is_ok());
    let refused = Follower::try_new(&robot, WorldId(0), trajectory, 0.0, options(vec![bar()]));
    input(
        refused.map(|_| ()),
        "the trajectory's goal breaks the follower's constraints",
    );
}

/// Hand `hand`'s straight move from `start` through `waypoints`, holding `holding`.
fn straight(start: &[f32], hand: Hand, waypoints: Vec<Pose>, holding: Vec<Held>) -> ToolPath {
    ToolPath {
        holding,
        ..ToolPath::new(start, hand, waypoints)
    }
}

/// A straight move of one hand takes the other along on what both hold: lifting the bar 15 cm
/// while turning it 0.3 rad, the right hand stays within the path's precisions of its grasp at
/// every step and within a pin's floors at 1 kHz, whichever hand the path names, where the same
/// path holding nothing leaves the right hand behind. A plan holding the bar starts where the
/// move ends. A start with the right hand off the bar is refused.
#[test]
fn a_straight_move_takes_the_other_hand_along() {
    let robot = common::two_pandas().unwrap();
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[common::tray_scene()]).unwrap();
        let start = holding_at(&device, &worlds, LOW, robot.default_q());
        let held = bar();
        let lifted = left_at(LOW + Vec3::Z * 0.15, 0.3);
        let right = |left: Pose| {
            left.mul_pose(held.grasp.inverse())
                .mul_pose(held.also[0].grasp)
        };
        let paths = [
            straight(&start, Hand(0), vec![lifted], vec![bar()]),
            straight(&start, Hand(1), vec![right(lifted)], vec![bar()]),
            straight(&start, Hand(0), vec![lifted], vec![]),
        ];
        let o = Default::default();
        let followed = batchplan::follow(&device, &worlds, &paths, &o).unwrap();
        let fractions: Vec<f32> = followed.iter().map(|f| f.fraction).collect();
        let stops: Vec<_> = followed.iter().map(|f| &f.stopped).collect();
        assert_eq!(fractions, [1.0; 3], "{name}: {stops:?}");
        let n = robot.dof();
        let holding = followed.iter().take(2).map(|f| f.path.as_slice());
        for (k, path) in holding.enumerate() {
            let (away, turned) = strays(&robot, path);
            assert!(
                away <= 2e-3 && turned <= 0.02,
                "{name}: path {k} moves the right hand {:.2} mm and {turned:.4} rad off its grasp",
                away * 1e3
            );
            let end = &path[path.len() - n..];
            let up =
                robot.ee_pose(end, Hand(1)).position.z - robot.ee_pose(&start, Hand(1)).position.z;
            assert!(
                (up - 0.15).abs() < 2e-3,
                "{name}: the right hand rose {up} m"
            );
            let on = PlanProblem {
                holding: vec![bar()],
                ..PlanProblem::new(
                    end.to_vec(),
                    Goal::Poses(vec![Some(left_at(LOW, 0.0)), None]),
                )
            };
            let planned = batchplan::plan(&device, &worlds, &[on], &PlanOptions::default());
            assert!(planned.unwrap().at(0).is_ok(), "{name}: a carry follows");
        }
        let (left_behind, _) = strays(&robot, &followed[2].path);
        assert!(
            left_behind > 0.1,
            "holding nothing, the right hand stays where it was: {left_behind} m"
        );
        let off = straight(robot.default_q(), Hand(0), vec![lifted], vec![bar()]);
        input(
            batchplan::follow(&device, &worlds, &[off], &o),
            "path 0: at the start, hand 1 is not at its grasp of the object hand 0 holds",
        );
    }
}

/// The other hand's place in the path's hand's frame, and the farthest it moves from `place`
/// there over a path sampled at 1 kHz once timed: meters, radians.
fn place_of_the_right(robot: &Robot, q: &[f32]) -> Pose {
    robot
        .ee_pose(q, Hand(0))
        .inverse()
        .mul_pose(robot.ee_pose(q, Hand(1)))
}

fn moves_from(robot: &Robot, place: Pose, path: &[f32]) -> (f32, f32) {
    let trajectory = Trajectory::time(robot, path, &Timing::default()).unwrap();
    let timed = trajectory.sample(1000.0).unwrap();
    let off = timed.positions.chunks(timed.dof).map(|q| {
        let now = place_of_the_right(robot, q);
        (
            now.position.distance(place.position),
            now.rotation.angle_between(place.rotation),
        )
    });
    off.fold((0.0, 0.0), |(a, b), (c, d)| {
        (f32::max(a, c), f32::max(b, d))
    })
}

/// A straight move keeps the hands as the start has them. A start that holds the bar to what a
/// pin allows, the right hand 1.5 mm along two axes from the grasp the hold names, as two IK
/// solutions leave it, is followed whole at the default precision and at half of it, the right
/// hand keeping its place in the left's frame to the path's precisions: held to the grasp as
/// named, 2.1 mm away, it would be off the path before its first step.
#[test]
fn a_straight_move_keeps_the_hands_as_the_start_has_them() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[common::tray_scene()]).unwrap();
    let start = holding_at(&device, &worlds, LOW, robot.default_q());
    let named = bar().also[0];
    let shifted = Pose::new(
        named.grasp.position + Vec3::new(1.5e-3, 1.5e-3, 0.0),
        named.grasp.rotation,
    );
    let held = Held {
        also: vec![Grip {
            grasp: shifted,
            ..named
        }],
        ..bar()
    };
    let place = place_of_the_right(&robot, &start);
    let lifted = left_at(LOW + Vec3::Z * 0.15, 0.3);
    for precision in [1e-3, 5e-4] {
        let o = ToolPathOptions {
            precision,
            ..Default::default()
        };
        let path = straight(&start, Hand(0), vec![lifted], vec![held.clone()]);
        let followed = batchplan::follow(&device, &worlds, &[path], &o);
        let followed = followed.unwrap().swap_remove(0);
        assert_eq!(followed.fraction, 1.0, "{:?}", followed.stopped);
        let (away, turned) = moves_from(&robot, place, &followed.path);
        assert!(
            away <= 1.5 * precision && turned <= 1.5 * o.rotation_precision,
            "held to {precision} m, the right hand moves {:.3} mm and {turned:.4} rad from its \
             place at the start",
            away * 1e3
        );
    }
}

/// A hand that does not hold the object follows no path on joints that move a hand that does: on
/// two Pandas with a third hand on the left arm's fourth link, a path of the third while the
/// first two hold the bar is an input error, as it would turn the left arm under the bar; with
/// the joints it shares held, it is taken, and in one call with a path of a hand that holds the
/// bar each comes to what it does alone. A place sets down what two hands hold, not three.
#[test]
fn a_hand_that_does_not_hold_leaves_those_that_do_alone() {
    let two = common::two_pandas().unwrap();
    let on_two = Device::cpu(&two).unwrap();
    let worlds = on_two.upload(&[common::tray_scene()]).unwrap();
    let start = holding_at(&on_two, &worlds, LOW, two.default_q());
    let links = ["left_ee_link", "right_ee_link", "left_panda_link4"];
    let robot = common::two_pandas_with(&links).unwrap();
    assert_eq!((robot.hands(), robot.dof()), (3, two.dof()));
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[common::tray_scene()]).unwrap();
    let elbow = robot.ee_pose(&start, Hand(2));
    let raised = Pose::new(elbow.position + Vec3::Z * 0.02, elbow.rotation);
    let path = straight(&start, Hand(2), vec![raised], vec![bar()]);
    input(
        batchplan::follow(
            &device,
            &worlds,
            std::slice::from_ref(&path),
            &Default::default(),
        ),
        "path 0: hand 2 follows a path on joints that move hand 0",
    );
    let still = ToolPath {
        hold: robot.hand_joints(Hand(2)),
        ..path
    };
    // It has no joints left to move on. In one call with a path of a hand that holds, each comes
    // to what it does alone.
    let lifted = straight(
        &start,
        Hand(0),
        vec![left_at(LOW + Vec3::Z * 0.1, 0.0)],
        vec![bar()],
    );
    let o = ToolPathOptions::default();
    let both = [still.clone(), lifted.clone(), still];
    let followed = batchplan::follow(&device, &worlds, &both, &o).unwrap();
    let fractions: Vec<f32> = followed.iter().map(|f| f.fraction).collect();
    let stops: Vec<_> = followed.iter().map(|f| &f.stopped).collect();
    assert_eq!(fractions, [0.0, 1.0, 0.0], "{stops:?}");
    let alone = batchplan::follow(&device, &worlds, &[lifted], &o).unwrap();
    assert_eq!(followed[1].path, alone[0].path);
    assert!(followed[0].path.is_empty() && followed[2].path.is_empty());
    let three = Held {
        also: vec![
            bar().also[0],
            Grip {
                hand: Hand(2),
                grasp: Pose::IDENTITY,
            },
        ],
        ..bar()
    };
    let place = Place::new(start, three, [common::tray(LOW, 0.0)]);
    input(
        batchplan::place(&device, &worlds, &[place], &Default::default()),
        "2 other hands hold the object with hand 0",
    );
}

/// A hand that has let go of what the other still holds backs off it: with both hands at the
/// bar, the left holding it alone, the right hand's straight move back stops where it starts and
/// its plan away is `StartCollides`, against the held bar; with the right hand's links among
/// those the bar may touch (`Held::touch_links`), both go through, and the links are let touch
/// it, not kept at it. A link the robot lacks is an input error that names it and its problem.
#[test]
fn a_hand_that_let_go_backs_off_what_the_other_holds() {
    let robot = common::two_pandas().unwrap();
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[common::tray_scene()]).unwrap();
        let start = holding_at(&device, &worlds, LOW, robot.default_q());
        let alone = Held {
            also: vec![],
            ..bar()
        };
        let touching = Held {
            touch_links: robot
                .hand_links(Hand(1))
                .into_iter()
                .map(RobotPart::from)
                .collect(),
            ..alone.clone()
        };
        let at = robot.ee_pose(&start, Hand(1));
        let back = Pose::new(at.position - at.rotation * Vec3::Z * 0.1, at.rotation);
        let off = |held: &Held| straight(&start, Hand(1), vec![back], vec![held.clone()]);
        let o = ToolPathOptions::default();
        let followed = batchplan::follow(&device, &worlds, &[off(&alone), off(&touching)], &o);
        let followed = followed.unwrap();
        assert!(
            matches!(followed[0].stopped, Some(ToolPathStop::Collision { .. })),
            "{name}: the hand that let go is against the held bar: {:?}",
            followed[0].stopped
        );
        let fractions: Vec<f32> = followed.iter().map(|f| f.fraction).collect();
        let stops: Vec<_> = followed.iter().map(|f| &f.stopped).collect();
        assert_eq!(fractions, [0.0, 1.0], "{name}: {stops:?}");
        // The left hand, which holds the bar, has not moved, and the right ends 10 cm back.
        let n = robot.dof();
        let backed = &followed[1].path;
        let end = &backed[backed.len() - n..];
        assert!(
            robot
                .ee_pose(end, Hand(0))
                .position
                .distance(robot.ee_pose(&start, Hand(0)).position)
                < 1e-6
        );
        assert!((robot.ee_pose(end, Hand(1)).position.distance(at.position) - 0.1).abs() < 2e-3);
        // A plan from there, the right arm going home while the left holds still.
        let home: Vec<f32> = (0..n)
            .map(|j| match robot.hand_joints(Hand(1)).contains(&j) {
                true => robot.default_q()[j],
                false => start[j],
            })
            .collect();
        let away = |held: &Held| PlanProblem {
            holding: vec![held.clone()],
            ..PlanProblem::new(start.clone(), home.clone())
        };
        let plans = [away(&alone), away(&touching)];
        let planned = batchplan::plan(&device, &worlds, &plans, &PlanOptions::default()).unwrap();
        let against_the_bar = |c: &Contact| match c {
            Contact::SelfCollision { parts, .. } => parts.contains(&RobotPart::Held(Hand(0))),
            Contact::World { .. } => false,
        };
        assert!(
            matches!(
                planned.at(0),
                Err(PlanFailure::StartCollides { contacts }) if contacts.iter().any(against_the_bar)
            ) && planned.at(1).is_ok(),
            "{name}: {:?}",
            planned.iter().map(Result::err).collect::<Vec<_>>()
        );
        let unknown = Held {
            touch_links: vec!["right_panda_elbow".into()],
            ..alone.clone()
        };
        input(
            batchplan::follow(&device, &worlds, &[off(&alone), off(&unknown)], &o),
            "path 1: the held object may touch 'right_panda_elbow', which is no link of the robot",
        );
    }
}

/// The other hand is held to the path's precisions between steps too. Turning the left hand half a
/// radian about its own axis, in steps of under 0.05 rad, is one joint's motion, which keeps the
/// left hand on its path, and moves the right hand along an arc 12 cm long, which the joints'
/// straight move across a step leaves by more than 50 µm (and less than 0.2 mm): held to 50 µm,
/// steps are halved until the right hand keeps its grasp, where the same turn holding nothing
/// takes the steps alone.
/// With the right arm's joints held it cannot keep up, and the motion stops at the start.
#[test]
fn the_other_hand_keeps_its_grasp_between_steps() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[common::tray_scene()]).unwrap();
    let start = holding_at(&device, &worlds, LOW + Vec3::Z * 0.1, robot.default_q());
    let left = robot.ee_pose(&start, Hand(0));
    let turned = Pose::new(
        left.position,
        left.rotation * glam::Quat::from_rotation_z(0.5),
    );
    let coarse = ToolPathOptions {
        step: 1.0,
        precision: 5e-5,
        ..Default::default()
    };
    let turns = [
        straight(&start, Hand(0), vec![turned], vec![bar()]),
        straight(&start, Hand(0), vec![turned], vec![]),
    ];
    let followed = batchplan::follow(&device, &worlds, &turns, &coarse).unwrap();
    let fractions: Vec<f32> = followed.iter().map(|f| f.fraction).collect();
    let stops: Vec<_> = followed.iter().map(|f| &f.stopped).collect();
    assert_eq!(fractions, [1.0; 2], "{stops:?}");
    let n = robot.dof();
    let [together, alone] = [0, 1].map(|k| followed[k].path.len() / n);
    assert!(
        together > alone,
        "holding the bar the turn takes more steps than the {alone} control points of one, not \
         {together}"
    );
    let (away, turned_off) = strays(&robot, &followed[0].path);
    assert!(
        away <= 2e-4 && turned_off <= 0.01,
        "the right hand is {:.3} mm and {turned_off:.4} rad off its grasp",
        away * 1e3
    );
    let [turn, _] = turns;
    let held_still = ToolPath {
        hold: robot.hand_joints(Hand(1)),
        ..turn
    };
    let stopped = batchplan::follow(&device, &worlds, &[held_still], &coarse);
    let stopped = stopped.unwrap().swap_remove(0);
    assert_eq!(stopped.fraction, 0.0);
    let Some(ToolPathStop::Unreachable {
        at,
        waypoint,
        hands,
    }) = &stopped.stopped
    else {
        panic!("expected failed partner IK: {:?}", stopped.stopped);
    };
    assert_eq!(*waypoint, Some(0));
    assert_eq!(hands.len(), 2);
    assert!(hands[0].converged && !hands[1].converged, "{hands:?}");
    assert_eq!((hands[1].hand, hands[1].target), (Hand(1), *at));
    // A first step's turn (0.045 rad) away, on the arc's 24 cm radius.
    assert!(
        hands[1].position_error > 0.005 && hands[1].rotation_error > 0.02,
        "{hands:?}"
    );
}

/// A handover moves what one hand holds, and refuses what two hold together.
#[test]
fn a_handover_refuses_what_two_hands_hold() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[common::tray_scene()]).unwrap();
    let start = holding_at(&device, &worlds, LOW, robot.default_q());
    let handover = Handover::new(&robot, start, bar(), Hand(1));
    input(
        batchplan::handover(&device, &worlds, &[handover], &Default::default()),
        "hands 0 and 1 hold the object together",
    );
}

/// Where the bar lies across the top of the tray scene's block, along y.
const ON_BLOCK: Vec3 = Vec3::new(0.5, 0.0, 0.265);

/// The tray scene's block, obstacle 0, with the bar lying on it at `ON_BLOCK`, obstacle 1.
fn bar_on_the_block() -> World {
    let mut world = common::tray_scene();
    let lying = bar().object.placed(common::tray(ON_BLOCK, 0.0));
    world.add(lying);
    world
}

/// Grasps of the bar on the block from above toward hand `hand`'s end of it (the left's, +y, for
/// hand 0), as `grasps` holds it toward its ends: the two that close across it, each way round.
fn from_above(hand: usize) -> Vec<Hold> {
    let calibration = GripperCalibration::new(0.08, 0.0, HashMap::new());
    let gripper = common::panda()
        .unwrap()
        .gripper(Hand(0), &calibration)
        .unwrap();
    let options = ShapeGraspOptions {
        along: 0.75,
        floor: Some(0.255),
        ..ShapeGraspOptions::default()
    };
    let all = batchplan::grasps(&bar_on_the_block()[ObstacleId(1)], &gripper, &options).unwrap();
    let side = if hand == 0 { 1.0 } else { -1.0 };
    let mine = all
        .into_iter()
        .filter(|g| (g.rotation * Vec3::Z).z < -0.9 && g.position.y * side > 0.0);
    let mine: Vec<Hold> = mine.map(Hold::from).collect();
    assert_eq!(mine.len(), 2, "hand {hand}'s end has two grasps from above");
    mine
}

/// The left hand picking the bar up off the block with the right, by pairs of their grasps from
/// above at their ends: each of the left's with each of the right's, the left's second costing 1,
/// and the right's second costing a half and closing the right fingers on the bar, 3 cm apart, so
/// that its pairs are a group of their own and touch the bar.
fn pick_by_two(robot: &Robot) -> Pick {
    let mut firsts = from_above(0);
    firsts[1].cost = 1.0;
    let mut seconds = from_above(1);
    seconds[1].cost = 0.5;
    let narrower = ["right_panda_finger_joint1", "right_panda_finger_joint2"];
    seconds[1].locked = HashMap::from(narrower.map(|j| (j.to_string(), 0.015)));
    let pairs = firsts
        .iter()
        .flat_map(|first| seconds.iter().map(move |second| (first, second)));
    let (firsts, seconds): (Vec<Hold>, Vec<Hold>) =
        pairs.map(|(a, b)| (a.clone(), b.clone())).unzip();
    Pick {
        also: Some(HandGrasps {
            hand: Hand(1),
            grasps: seconds,
        }),
        support: vec![ObstacleId(0)],
        ..Pick::new(robot.default_q(), ObstacleId(1), firsts)
    }
}

/// Where the first plan of the pick by two hands leaves the robot, and what it holds.
fn picked_by_two(device: &Device) -> (Vec<f32>, Held) {
    let worlds = device.upload(&[bar_on_the_block()]).unwrap();
    let task = pick_by_two(device.robot());
    let mut picked = batchplan::pick(device, &worlds, &[task], &TaskOptions::default()).unwrap();
    let mut plans = picked.swap_remove(0).expect("the hands pick the bar up");
    let plan = plans.swap_remove(0);
    (plan.end().to_vec(), plan.effect)
}

/// That along `t`, sampled at 1 kHz, hand `second` stays where `t` starts it until hand `first`
/// is where `t` ends it, and `first` stays there after: each moves on a leg of its own, `first`'s
/// first. Each moves 5 cm or more.
fn in_turn(robot: &Robot, t: &Trajectory, [first, second]: [usize; 2], what: &str) {
    let n = robot.dof();
    let points = &t.control_points;
    let (begin, end) = (&points[..n], &points[points.len() - n..]);
    let waiting = robot.ee_pose(begin, Hand(second)).position;
    let done = robot.ee_pose(end, Hand(first)).position;
    let timed = t.sample(1000.0).unwrap();
    for (k, q) in timed.positions.chunks(n).enumerate() {
        let waits = robot.ee_pose(q, Hand(second)).position.distance(waiting) < 1e-4;
        let there = robot.ee_pose(q, Hand(first)).position.distance(done) < 1e-4;
        assert!(
            waits || there,
            "{what}: at {k} ms hand {first} moves while hand {second} does"
        );
    }
    for hand in [first, second] {
        let moved = robot.ee_pose(begin, Hand(hand)).position;
        let moved = moved.distance(robot.ee_pose(end, Hand(hand)).position);
        assert!(moved > 0.05, "{what}: hand {hand} moves {moved} m");
    }
}

/// The fastest hand `hand` moves along `t`, sampled at 1 kHz: from the joint velocities, the
/// hand's positions 5 ms of that motion either side.
fn fastest(robot: &Robot, t: &Trajectory, hand: Hand) -> f32 {
    let n = robot.dof();
    let timed = t.sample(1000.0).unwrap();
    let states = timed.positions.chunks(n).zip(timed.velocities.chunks(n));
    let h = 0.005;
    let speeds = states.map(|(q, dq)| {
        let moved = |by: f32| {
            let q: Vec<f32> = q.iter().zip(dq).map(|(q, dq)| q + by * dq).collect();
            robot.ee_pose(&q, hand).position
        };
        moved(h).distance(moved(-h)) / (2.0 * h)
    });
    speeds.fold(0.0, f32::max)
}

/// How many of `t`'s states, at 1 kHz, collide holding `held` in world 0 of `worlds`.
fn colliding(device: &Device, worlds: &Worlds, held: &Held, t: &Trajectory) -> usize {
    let timed = t.sample(1000.0).unwrap();
    let samples = timed.positions.len() / timed.dof;
    let contacts = device.contacts(
        worlds,
        &vec![WorldId(0); samples],
        &timed.positions,
        0.0,
        &vec![std::slice::from_ref(held); samples],
    );
    contacts.unwrap().iter().filter(|c| !c.is_empty()).count()
}

/// Two hands pick the bar up off the block, each by grasps of its own at its end, every pair
/// getting through, those whose right fingers close on the bar too: candidates are the pairs as
/// given, each costing its two holds' sum and keeping both holds' fingers, and the plans hold the
/// bar with the right hand at the pair's grasp. Sampled at 1 kHz, the left hand moves in while
/// the right waits, then the right while the left waits at
/// its grasp, each under the tool speed, and both end at their grasps; the lift raises the right
/// hand with the left, within 2 mm and 0.02 rad of its grasp, clear of everything holding the bar.
/// With a count of plans that will do, the first that many pairs in the given order come back, as
/// trying every pair gives them.
#[test]
fn two_hands_pick_up_the_bar_by_its_ends() {
    let robot = common::two_pandas().unwrap();
    let n = robot.dof();
    let task = pick_by_two(&robot);
    let (firsts, seconds) = (&task.grasps, &task.also.as_ref().unwrap().grasps);
    let lying = common::tray(ON_BLOCK, 0.0);
    let o = TaskOptions::default();
    let cap = o.tool_speed.expect("the default caps the hand");
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[bar_on_the_block()]).unwrap();
        let lifting = task.lift_world(&bar_on_the_block()).unwrap();
        let lifting = device.upload(&[lifting]).unwrap();
        let plans_of = |task: &Pick| {
            let result = batchplan::pick(&device, &worlds, std::slice::from_ref(task), &o);
            result.unwrap().swap_remove(0)
        };
        let all = plans_of(&task).unwrap_or_else(|failure| panic!("{name}: {failure}"));
        assert_eq!(all.len(), 4, "{name}: every pair gets through");
        for plan in &all {
            let what = format!("{name}: pair {}", plan.candidate);
            let k = plan.candidate;
            assert!(k < firsts.len(), "{what}");
            let held = plan.effect.clone();
            let mut locked = firsts[k].locked.clone();
            locked.extend(seconds[k].locked.clone());
            assert_eq!(
                (held.hand, held.grasp, &held.locked),
                (Hand(0), firsts[k].pose, &locked),
                "{what}"
            );
            let second = Grip {
                hand: Hand(1),
                grasp: seconds[k].pose,
            };
            assert_eq!(held.also, [second], "{what}");
            assert_eq!(plan.cost, firsts[k].cost + seconds[k].cost, "{what}");
            in_turn(
                &robot,
                &plan.approach,
                [0, 1],
                &format!("{what}, moving in"),
            );
            let points = &plan.approach.control_points;
            let grasped = &points[points.len() - n..];
            for (hand, grasp) in [(0, firsts[k].pose), (1, seconds[k].pose)] {
                let (at, wanted) = (robot.ee_pose(grasped, Hand(hand)), lying.mul_pose(grasp));
                assert!(
                    at.position.distance(wanted.position) < 2e-3
                        && at.rotation.angle_between(wanted.rotation) < 0.02,
                    "{what}: hand {hand} at {at:?}, not its grasp {wanted:?}"
                );
            }
            for (kind, t) in [("in", &plan.approach), ("away", &plan.depart)] {
                for hand in [0, 1] {
                    let fastest = fastest(&robot, t, Hand(hand));
                    assert!(
                        fastest <= cap * (1.0 + 1e-3),
                        "{what}: hand {hand} moves {kind} at {fastest} m/s"
                    );
                }
            }
            let (away, turned) = strays_from(&robot, &held, &plan.depart.control_points);
            assert!(
                away <= 2e-3 && turned <= 0.02,
                "{what}: the lift moves the right hand {:.2} mm and {turned:.4} rad off its grasp",
                away * 1e3
            );
            let height = |q: &[f32]| robot.ee_pose(q, Hand(1)).position.z;
            let rose = height(plan.end()) - height(grasped);
            assert!(
                (rose - task.lift.z).abs() < 2e-3,
                "{what}: the right hand rises {rose} m with the left"
            );
            let collides = colliding(&device, &lifting, &held, &plan.depart);
            assert_eq!(collides, 0, "{what}: the lift collides");
        }
        let mut through: Vec<usize> = all.iter().map(|plan| plan.candidate).collect();
        through.sort_unstable();
        for enough in [1, 2] {
            let some = Pick {
                enough: Some(enough),
                ..task.clone()
            };
            let found = plans_of(&some).unwrap();
            let first = &through[..enough.min(through.len())];
            let wanted = all.iter().filter(|plan| first.contains(&plan.candidate));
            let wanted: Vec<usize> = wanted.map(|plan| plan.candidate).collect();
            let found: Vec<usize> = found.iter().map(|plan| plan.candidate).collect();
            assert_eq!(found, wanted, "{name}: {enough} will do");
        }
    }
}

/// A pick by two hands needs another hand of the robot's than its own, with a grasp for each of
/// the pick's, checked as a pick's own are, and pairs whose holds keep each locked joint at one
/// value and whose costs add up to a finite one; a place of what two hands hold needs both at
/// their grasps at its start. Anything else is an input error that names it.
#[test]
fn two_hands_refuse_what_they_cannot_share() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[bar_on_the_block()]).unwrap();
    let o = TaskOptions::default();
    let task = pick_by_two(&robot);
    let second = |change: &dyn Fn(&mut HandGrasps)| {
        let mut changed = task.clone();
        change(changed.also.as_mut().unwrap());
        changed
    };
    let finger = |value: f32| HashMap::from([("right_panda_finger_joint1".to_string(), value)]);
    let mut disagree = task.clone();
    disagree.grasps[1].locked = finger(0.03);
    let costly = |hold: &Hold| Hold {
        cost: f32::MAX,
        ..hold.clone()
    };
    let past_any_cost = Pick {
        grasps: task.grasps.iter().map(costly).collect(),
        ..second(&|also| also.grasps = also.grasps.iter().map(costly).collect())
    };
    let cases = [
        (
            second(&|also| also.hand = Hand(2)),
            "task 0: also.hand names hand 2 of 2",
        ),
        (
            second(&|also| also.hand = Hand(0)),
            "task 0: hand 0 takes hold with hand 0",
        ),
        (
            second(&|also| also.grasps.truncate(3)),
            "task 0 has 4 grasps and 3 of the second hand's",
        ),
        (
            second(&|also| also.grasps.clear()),
            "task 0 has 4 grasps and 0 of the second hand's",
        ),
        (
            second(&|also| also.grasps[1].pose.rotation *= 2.0),
            "task 0: second hand's grasp 1 must be finite with a unit rotation",
        ),
        (
            second(&|also| also.grasps[0].cost = f32::NAN),
            "task 0: second hand's grasp 0 must cost a finite amount",
        ),
        (
            second(&|also| also.grasps[0].locked = HashMap::from([("no_joint".into(), 0.0)])),
            "task 0, second hand's grasp 0",
        ),
        (
            disagree,
            "task 0: pair 1 locks joint 'right_panda_finger_joint1' at 0.03 by the first hand's \
             grasp and at 0.015 by the second's",
        ),
        (past_any_cost, "task 0: pair 0's grasps cost"),
    ];
    for (pick, names) in cases {
        input(batchplan::pick(&device, &worlds, &[pick], &o), names);
    }
    let bare = device.upload(&[common::tray_scene()]).unwrap();
    let off = Place::new(robot.default_q(), bar(), [common::tray(ON_BLOCK, 0.0)]);
    input(
        batchplan::place(&device, &bare, &[off], &o),
        "task 0: at the start, hand 1 is not at its grasp of the object hand 0 holds",
    );
}

/// Two hands set down the bar they picked up, 4 cm along the block: the transit and the lower keep
/// the right hand within 2 mm and 0.02 rad of its grasp at 1 kHz; the left hand backs off 10 cm
/// along its z axis while the right waits, then the right, its fingers opened only to the bar's
/// width, touching it; the bar is placed where it was let go
/// of; and a plan holding nothing starts where the place ends.
#[test]
fn two_hands_set_the_bar_down_and_back_off_in_turn() {
    let robot = common::two_pandas().unwrap();
    let n = robot.dof();
    let o = TaskOptions::default();
    let release = common::tray(ON_BLOCK + Vec3::Y * 0.04, 0.0);
    for device in common::devices(&robot) {
        let name = device.name();
        let (start, held) = picked_by_two(&device);
        let worlds = device.upload(&[common::tray_scene()]).unwrap();
        let on_the_bar = ["right_panda_finger_joint1", "right_panda_finger_joint2"];
        let place = Place {
            support: vec![ObstacleId(0)],
            open: vec![HashMap::from(on_the_bar.map(|j| (j.to_string(), 0.015)))],
            ..Place::new(start.clone(), held.clone(), [release])
        };
        let result = batchplan::place(&device, &worlds, std::slice::from_ref(&place), &o).unwrap();
        let plans = result[0].as_ref();
        let plans = plans.unwrap_or_else(|failure| panic!("{name}: {failure}"));
        for plan in plans {
            let transit = plan.transit.as_ref().expect("the place plans its transit");
            assert_eq!(&transit.control_points[..n], &start[..], "{name}");
            for (kind, t) in [("transit", transit), ("lower", &plan.approach)] {
                let (away, turned) = strays_from(&robot, &held, &t.control_points);
                assert!(
                    away <= 2e-3 + 1e-5 && turned <= 0.02 + 1e-4,
                    "{name}: the {kind} moves the right hand {:.2} mm and {turned:.4} rad off its \
                     grasp",
                    away * 1e3
                );
            }
            let points = &plan.approach.control_points;
            let let_go = &points[points.len() - n..];
            let height = |q: &[f32]| robot.ee_pose(q, Hand(1)).position.z;
            let lowered = height(&points[..n]) - height(let_go);
            assert!(
                (lowered - 0.1).abs() < 2e-3,
                "{name}: the right hand lowers {lowered} m"
            );
            assert_eq!(plan.effect.opening, Some(0), "{name}");
            in_turn(
                &robot,
                &plan.depart,
                [0, 1],
                &format!("{name}, backing off"),
            );
            let grasps = [(0, held.grasp), (1, held.also[0].grasp)];
            for (hand, grasp) in grasps {
                let wanted = release.mul_pose(grasp);
                let back = wanted.position - wanted.rotation * Vec3::Z * place.retreat;
                let at = robot.ee_pose(plan.end(), Hand(hand)).position;
                assert!(
                    at.distance(back) < 2e-3,
                    "{name}: hand {hand} backs off to {at}, not {back}"
                );
            }
            let set_down = held.object.placed(release);
            assert_eq!(plan.effect.object, set_down, "{name}");
            let mut there = common::tray_scene();
            there.add(set_down);
            let there = device.upload(&[there]).unwrap();
            let away = [PlanProblem::new(plan.end().to_vec(), robot.default_q())];
            let away = batchplan::plan(&device, &there, &away, &PlanOptions::default()).unwrap();
            assert!(away.at(0).is_ok(), "{name}: {:?}", away.at(0).err());
        }
    }
}

/// Pick, carry and place on one device, each starting where the one before ends: the hands pick
/// the bar up off the block, a plan holding it carries it up in front of the block, and they set
/// it down on the block again, the place's transit keeping the right hand at its grasp.
#[test]
fn two_hands_pick_carry_and_place_the_bar() {
    let robot = common::two_pandas().unwrap();
    let n = robot.dof();
    let device = Device::cpu(&robot).unwrap();
    let o = TaskOptions::default();
    let worlds = device
        .upload(&[bar_on_the_block(), common::tray_scene()])
        .unwrap();
    let picked = batchplan::pick(&device, &worlds, &[pick_by_two(&robot)], &o).unwrap();
    let picked = &picked[0].as_ref().expect("the hands pick the bar up")[0];
    let pick_transit = picked.transit.as_ref().expect("the pick plans its transit");
    assert_eq!(&pick_transit.control_points[..n], robot.default_q());
    let held = picked.effect.clone();
    let up = common::tray(Vec3::new(0.3, 0.0, 0.45), 0.3).mul_pose(held.grasp);
    let carry = PlanProblem {
        holding: vec![held.clone()],
        world: WorldId(1),
        ..PlanProblem::new(picked.end().to_vec(), Goal::Poses(vec![Some(up), None]))
    };
    let carried = batchplan::plan(&device, &worlds, &[carry], &PlanOptions::default()).unwrap();
    let carried = carried
        .at(0)
        .expect("the hands carry the bar")
        .path
        .to_vec();
    assert_eq!(&carried[..n], picked.end());
    let (away, turned) = strays_from(&robot, &held, &carried);
    assert!(away <= 2e-3 + 1e-5 && turned <= 0.02 + 1e-4);
    let end = &carried[carried.len() - n..];
    let releases =
        [-0.04, 0.0, 0.04].map(|y| Release::from(common::tray(ON_BLOCK + Vec3::Y * y, 0.0)));
    let place = Place {
        support: vec![ObstacleId(0)],
        world: WorldId(1),
        ..Place::new(end.to_vec(), held.clone(), releases)
    };
    let placed = batchplan::place(&device, &worlds, &[place], &o).unwrap();
    let placed = &placed[0].as_ref().expect("the hands set the bar down")[0];
    let transit = placed
        .transit
        .as_ref()
        .expect("the place plans its transit");
    assert_eq!(&transit.control_points[..n], end);
    let (away, turned) = strays_from(&robot, &held, &transit.control_points);
    assert!(
        away <= 2e-3 + 1e-5 && turned <= 0.02 + 1e-4,
        "the place's transit moves the right hand {:.2} mm and {turned:.4} rad off its grasp",
        away * 1e3
    );
    let release = releases[placed.candidate].pose;
    assert_eq!(placed.effect.object, held.object.placed(release));
}

/// Where the pot of `pot_on_the_table` stands at the pick, its body's center; where it is carried
/// to, turned `TURNED` about the vertical; and where it is set down, 10 cm under that.
const POT_AT: Vec3 = Vec3::new(0.38, 0.0, 0.25);
const CARRIED_TO: Vec3 = Vec3::new(0.64, 0.0, 0.35);
const TURNED: f32 = -0.15;

/// A table whose top is at 0.2 m (obstacle 0); a post standing on it (1); and a pot on it at
/// `POT_AT`: its body (2) 16 cm square and 10 cm tall, wider than either hand opens, and a handle
/// sticking out of it at its rim 7 cm along +y (3) and along -y (4), 2.4 cm wide and 2 cm thick.
/// The post stands where the straight way between the ends of the pot's carry takes the +y
/// handle, and the body passes it.
fn pot_on_the_table() -> World {
    let table = Obstacle::cuboid(Vec3::new(0.5, 0.0, 0.1), Vec3::new(0.3, 0.5, 0.1));
    let post = Obstacle::cuboid(
        Vec3::new(0.51, 0.155, 0.3025),
        Vec3::new(0.01, 0.035, 0.1025),
    );
    let body = Obstacle::cuboid(POT_AT, Vec3::new(0.08, 0.08, 0.05));
    let handle = |side: f32| {
        let at = POT_AT + Vec3::new(0.0, 0.115 * side, 0.04);
        Obstacle::cuboid(at, Vec3::new(0.012, 0.035, 0.01))
    };
    World::new(vec![table, post, body, handle(1.0), handle(-1.0)])
}

/// Hand `hand`'s grasp of its handle of the pot, in the body's frame: the left's (hand 0) at +y,
/// the right's at -y, from above, 2 cm out from the body, its fingers closed across the handle.
fn on_its_handle(hand: usize) -> Hold {
    let (side, arm) = if hand == 0 {
        (1.0, "left_")
    } else {
        (-1.0, "right_")
    };
    let closed =
        ["panda_finger_joint1", "panda_finger_joint2"].map(|j| (format!("{arm}{j}"), 0.012));
    Hold {
        pose: Pose::new(
            Vec3::new(0.0, 0.1 * side, 0.04),
            common::upright(FRAC_PI_2 * side),
        ),
        locked: HashMap::from(closed),
        cost: 0.0,
    }
}

/// Whether `obstacle` reaches into the box `shape`, at points 5 mm apart through it.
fn reaches_into(obstacle: &Obstacle, shape: &Obstacle) -> bool {
    let Shape::Cuboid { half_extents } = shape.shape else {
        panic!("a box, not {shape:?}");
    };
    let at = shape.pose;
    let cells = (2.0 * half_extents / 0.005).ceil();
    let grid = (0..=cells.x as u32).flat_map(|i| {
        (0..=cells.y as u32).flat_map(move |j| {
            (0..=cells.z as u32).map(move |k| Vec3::new(i as f32, j as f32, k as f32))
        })
    });
    let mut points =
        grid.map(|c| at.position + at.rotation * (half_extents * (2.0 * c / cells - 1.0)));
    points.any(|p| obstacle.distance(p).value < 0.0)
}

/// A pot measured as a body and two handles, picked up by two hands, each closing on a handle of
/// its own (`Pick::object` the body, `Pick::parts` the handles, `Pick::also` the right hand's
/// grasp), carried past a post and set down further along the table. The pick's hold has both
/// handles where they stand on the body, and the right hand's grip; along the lift, sampled at
/// 1 kHz, no link of the robot meets the table, the post or the pot, but the fingers the pot, both
/// hands' closed on their handles. A plan holding that hold to the left hand's pose keeps the right
/// hand within a pin's floors of its grasp and both handles out of the table and the post, where
/// the straight path between the carry's ends takes the +y handle through the post. The place
/// sets the body and both handles down where it lets go, and both hands back off clear of them.
#[test]
fn two_hands_pick_carry_and_place_a_pot_by_its_handles() {
    let robot = common::two_pandas().unwrap();
    let n = robot.dof();
    let o = TaskOptions::default();
    let scene = pot_on_the_table();
    let (body, handles) = (
        &scene[ObstacleId(2)],
        [&scene[ObstacleId(3)], &scene[ObstacleId(4)]],
    );
    // The table and the post.
    let fixed = vec![scene[ObstacleId(0)].clone(), scene[ObstacleId(1)].clone()];
    let around = World::new(fixed.clone());
    let on_the_body: Vec<Pose> = (handles.iter())
        .map(|handle| body.pose.inverse().mul_pose(handle.pose))
        .collect();
    let pick = Pick {
        parts: vec![ObstacleId(3), ObstacleId(4)],
        also: Some(HandGrasps {
            hand: Hand(1),
            grasps: vec![on_its_handle(1)],
        }),
        support: vec![ObstacleId(0)],
        ..Pick::new(robot.default_q(), ObstacleId(2), [on_its_handle(0)])
    };
    let fingers: Vec<&str> = [0, 1]
        .into_iter()
        .flat_map(|hand| robot.finger_links(Hand(hand)))
        .collect();
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[scene.clone(), around.clone()]).unwrap();
        let picked = batchplan::pick(&device, &worlds, std::slice::from_ref(&pick), &o).unwrap();
        let picked = picked[0].as_ref();
        let picked = &picked.unwrap_or_else(|failure| panic!("{name}: {failure}"))[0];
        let held = picked.effect.clone();
        assert_eq!(
            held.object,
            body.placed(Pose::IDENTITY),
            "{name}: the hold is of the body"
        );
        assert_eq!(held.parts.len(), 2, "{name}: the hold has both handles");
        let parts = held.parts.iter().zip(handles.iter().zip(&on_the_body));
        for (part, (handle, at)) in parts {
            assert_eq!(
                part.placed(Pose::IDENTITY),
                handle.placed(Pose::IDENTITY),
                "{name}: a handle's shape"
            );
            let got = part.pose.position;
            assert!(
                got.distance(at.position) < 1e-6,
                "{name}: a handle at {got} on the body, not {}",
                at.position
            );
        }
        let second = Grip {
            hand: Hand(1),
            grasp: on_its_handle(1).pose,
        };
        assert_eq!(held.also, [second], "{name}: the right hand's grip");
        // The body and its handles where the hands holding them have them at `q`.
        let pot_at = |q: &[f32]| {
            let moved = held.object_pose(&robot, q).mul_pose(body.pose.inverse());
            (scene.iter().skip(2)).map(move |(_, shape)| shape.transformed(moved))
        };

        // Along the lift the fingers alone touch the pot, on the robot with them closed on it.
        let gripping = device
            .with_robot(&robot.relock(&held.locked).unwrap())
            .unwrap();
        let lift = picked.depart.sample(1000.0).unwrap();
        let lifting: Vec<World> = (lift.positions.chunks(n))
            .map(|q| {
                let mut world = around.clone();
                for shape in pot_at(q) {
                    world.add(Obstacle {
                        touch: vec![batchplan::Touch::new(fingers.iter().copied())],
                        ..shape
                    });
                }
                world
            })
            .collect();
        let mut grasped = lifting[0].clone();
        for k in 2..5 {
            grasped[ObstacleId(k)].touch.clear();
        }
        let grasped = gripping.upload(&[grasped]).unwrap();
        let met = gripping.contacts(&grasped, &[WorldId(0)], &lift.positions[..n], 0.0, &[]);
        let met = met.unwrap().remove(0);
        for hand in [0, 1] {
            let closes = |contact: &Contact| {
                matches!(contact, Contact::World { part: RobotPart::Link(link), against, .. }
                    if *against == WorldPart::Obstacle(ObstacleId(3 + hand)) && robot.finger_links(Hand(hand)).contains(&link.as_str()))
            };
            assert!(
                met.iter().any(closes),
                "{name}: hand {hand}'s fingers close on its handle: {met:?}"
            );
        }
        let items: Vec<WorldId> = (0..lifting.len()).map(WorldId).collect();
        let lifting = gripping.upload(&lifting).unwrap();
        let met = gripping.contacts(&lifting, &items, &lift.positions, 0.0, &[]);
        let met = met.unwrap();
        let first = met.iter().position(|contacts| !contacts.is_empty());
        assert!(
            first.is_none(),
            "{name}: at {first:?} ms the lift meets {:?}",
            first.map(|k| &met[k])
        );

        // The carry, and the straight path between its ends.
        let start = picked.end().to_vec();
        let goal = Pose::new(CARRIED_TO, Quat::from_rotation_z(TURNED)).mul_pose(held.grasp);
        let problem = PlanProblem {
            holding: vec![held.clone()],
            world: WorldId(1),
            ..PlanProblem::new(start.clone(), Goal::Poses(vec![Some(goal), None]))
        };
        let planned = batchplan::plan(&device, &worlds, &[problem], &PlanOptions::default());
        let planned = planned.unwrap();
        let carried = planned.at(0);
        let carried = carried.unwrap_or_else(|why| panic!("{name}: {why}"));
        let carried = carried.path.to_vec();
        // Whether a handle reaches into one of `obstacles` along `path`'s control points.
        let handles_meet = |path: &[f32], obstacles: &[Obstacle]| {
            let timed = Trajectory::time(&robot, path, &Timing::default()).unwrap();
            let timed = timed.sample(1000.0).unwrap();
            let mut states = timed.positions.chunks(n);
            states.any(|q| {
                pot_at(q).skip(1).any(|handle| {
                    (obstacles.iter()).any(|obstacle| reaches_into(obstacle, &handle))
                })
            })
        };
        let (away, turned) = strays_from(&robot, &held, &carried);
        assert!(
            away <= 2e-3 + 1e-5 && turned <= 0.02 + 1e-4,
            "{name}: the carry moves the right hand {:.2} mm and {turned:.4} rad off its grasp",
            away * 1e3
        );
        assert!(
            !handles_meet(&carried, &fixed),
            "{name}: a handle meets the table or the post"
        );
        // A spline whose control points repeat each end three times, with the point midway
        // between, runs straight between them.
        let (first, last) = (&carried[..n], &carried[carried.len() - n..]);
        let midway: Vec<f32> = first.iter().zip(last).map(|(a, b)| 0.5 * (a + b)).collect();
        let straight = [first, first, first, &midway, last, last, last].concat();
        assert!(
            handles_meet(&straight, &fixed[1..2]),
            "{name}: the straight path between the carry's ends keeps the handles clear of the post"
        );

        let end = &carried[carried.len() - n..];
        let release = Pose::new(CARRIED_TO - Vec3::Z * 0.1, Quat::from_rotation_z(TURNED));
        let place = Place {
            support: vec![ObstacleId(0)],
            world: WorldId(1),
            ..Place::new(end.to_vec(), held.clone(), [release])
        };
        let placed = batchplan::place(&device, &worlds, &[place], &o).unwrap();
        let plans = placed[0].as_ref();
        let plans = plans.unwrap_or_else(|failure| panic!("{name}: {failure}"));
        for plan in plans {
            assert_eq!(
                plan.effect.object,
                body.placed(release),
                "{name}: the body set down where the hands let go"
            );
            let [left, right] = &plan.effect.carried[..] else {
                panic!("{name}: carried {:?}", plan.effect.carried);
            };
            let set_down = [left, right]
                .into_iter()
                .zip(handles.iter().zip(&on_the_body));
            for (set, (handle, at)) in set_down {
                assert_eq!(
                    set.placed(Pose::IDENTITY),
                    handle.placed(Pose::IDENTITY),
                    "{name}: a handle's shape"
                );
                let (got, wanted) = (set.pose, release.mul_pose(*at));
                assert!(
                    got.position.distance(wanted.position) < 1e-5
                        && got.rotation.dot(wanted.rotation).abs() > 1.0 - 1e-6,
                    "{name}: a handle set down at {got:?}, not {wanted:?}"
                );
            }
            // Both hands back off, the fingers open, clear of the pot where it stands.
            let mut there = around.clone();
            for set in std::iter::once(&plan.effect.object).chain(&plan.effect.carried) {
                there.add(set.clone());
            }
            let there = device.upload(&[there]).unwrap();
            let away = plan.depart.sample(1000.0).unwrap();
            let samples = away.positions.len() / n;
            let met = device.contacts(
                &there,
                &vec![WorldId(0); samples],
                &away.positions,
                0.0,
                &[],
            );
            let met = met.unwrap();
            let first = met.iter().position(|contacts| !contacts.is_empty());
            assert!(
                first.is_none(),
                "{name}: at {first:?} ms backing off meets {:?}",
                first.map(|k| &met[k])
            );
        }
    }
}

/// What a task's plans come to, to tell two calls' apart: each plan's candidate, cost and
/// motions' control points.
fn plans_of<E>(
    outcome: &Result<Vec<TaskPlan<E>>, TaskFailure>,
) -> Vec<(usize, f32, Vec<Vec<f32>>)> {
    let plans = outcome
        .as_ref()
        .unwrap_or_else(|failure| panic!("{failure}"));
    let motions = |plan: &TaskPlan<E>| plan.motions().map(|t| t.control_points.clone()).collect();
    plans
        .iter()
        .map(|plan| (plan.candidate, plan.cost, motions(plan)))
        .collect()
}

/// One call takes tasks by one hand and by two: a pick of the bar by the left hand alone and one
/// by both, and places of what each then holds, come to what each comes to in a call of its own.
/// A place by two hands takes an idle configuration for the joints neither hand moves alone: on
/// two arms that is none, so one that puts the right arm's joints past their limits changes
/// nothing.
#[test]
fn one_call_takes_tasks_by_one_hand_and_by_two() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let o = TaskOptions::default();
    let worlds = device.upload(&[bar_on_the_block()]).unwrap();
    let picks = [
        pick_by_two(&robot),
        Pick {
            support: vec![ObstacleId(0)],
            ..Pick::new(robot.default_q(), ObstacleId(1), from_above(0))
        },
    ];
    let together = batchplan::pick(&device, &worlds, &picks, &o).unwrap();
    let mut places = vec![];
    for (task, outcome) in picks.iter().zip(together.iter()) {
        let alone = batchplan::pick(&device, &worlds, std::slice::from_ref(task), &o).unwrap();
        assert_eq!(plans_of(outcome), plans_of(&alone[0]));
        let first = &outcome.as_ref().unwrap()[0];
        let held = first.effect.clone();
        assert_eq!(held.also.len(), usize::from(task.also.is_some()));
        places.push(Place {
            support: vec![ObstacleId(0)],
            ..Place::new(
                first.end().to_vec(),
                held,
                [common::tray(ON_BLOCK + Vec3::Y * 0.04, 0.0)],
            )
        });
    }
    let worlds = device.upload(&[common::tray_scene()]).unwrap();
    let together = batchplan::place(&device, &worlds, &places, &o).unwrap();
    for (task, outcome) in places.iter().zip(together.iter()) {
        let alone = batchplan::place(&device, &worlds, std::slice::from_ref(task), &o).unwrap();
        assert_eq!(plans_of(outcome), plans_of(&alone[0]));
    }
    let mut idle = places[0].start.clone();
    for j in robot.hand_joints(Hand(1)) {
        idle[j] = 100.0;
    }
    let idling = Place {
        idle: Some(idle),
        ..places[0].clone()
    };
    let idled = batchplan::place(&device, &worlds, &[idling], &o).unwrap();
    assert_eq!(plans_of(&idled[0]), plans_of(&together[0]));
}

/// A bar the left hand holds alone, by one end.
fn bar_in_the_left() -> Held {
    Held {
        also: vec![],
        ..bar()
    }
}

/// A 4 cm cube the right hand holds from above, its fingers closing across the bar's length.
fn cube_in_the_right() -> Held {
    Held {
        parts: vec![],
        carries: vec![],
        touch_links: vec![],
        hand: Hand(1),
        object: Obstacle::cuboid(Vec3::ZERO, Vec3::splat(0.02)),
        grasp: Pose::new(Vec3::ZERO, common::upright(-FRAC_PI_2)),
        also: vec![],
        locked: Default::default(),
        spheres: Default::default(),
        payload: None,
    }
}

/// Where the left hand holds the bar level in the air, and the cube where it lies on the bar's
/// far end.
const BAR_AT: Vec3 = Vec3::new(0.35, 0.0, 0.45);

fn cube_on_the_bar() -> Pose {
    common::tray(BAR_AT + Vec3::new(0.0, -0.10, 0.035), 0.0)
}

/// The robot with the left hand at its grasp of the bar where it is held, and the right at its
/// grasp of the cube at `cube`: the solution nearest the ready pose, holding neither.
fn each_holding(device: &Device, worlds: &Worlds, cube: Pose) -> Vec<f32> {
    let robot = device.robot();
    let problem = IkProblem {
        seed: Some(robot.default_q().to_vec()),
        ..IkProblem {
            targets: (0..robot.hands())
                .map(|hand| match hand {
                    0 => Some(common::tray(BAR_AT, 0.0).mul_pose(bar_in_the_left().grasp)),
                    1 => Some(cube.mul_pose(cube_in_the_right().grasp)),
                    _ => None,
                })
                .collect(),
            ..IkProblem::new(Pose::IDENTITY)
        }
    };
    let solved = batchplan::solve_ik(device, worlds, &[problem], &common::fixture_ik()).unwrap();
    let solutions = solved.at(0).expect("both hands reach");
    solutions.nearest(robot.default_q()).to_vec()
}

/// Whether the joints `joints` stay where `start` has them at every control point of `plan`'s
/// motions.
fn stay<E>(plan: &TaskPlan<E>, start: &[f32], joints: &[usize]) -> bool {
    let n = start.len();
    plan.motions().into_iter().all(|t| {
        let mut points = t.control_points.chunks(n);
        points.all(|q| joints.iter().all(|&j| q[j] == start[j]))
    })
}

/// The right hand sets a cube on the far end of a bar the left hand holds in the air
/// (`Place::onto`), on a device that holds neither. On a device that holds the bar, the same
/// place without it stops where the hand lets go, the cube against the bar, so the release does
/// touch it. With it, the plan lowers the cube onto the bar and backs off, the left arm where the
/// start has it throughout, whatever `idle` says of its joints. The cube may touch the bar only
/// where it arrives: from below and beyond the bar's end, the transit, sampled at 1 kHz, goes
/// around the bar holding the cube, and a start with the cube against the bar is refused. From
/// the plan's end, with the cube in the world where it lies, the right arm goes home past the bar
/// the left still holds.
#[test]
fn a_hand_sets_its_object_on_what_the_other_holds() {
    let robot = common::two_pandas().unwrap();
    let o = TaskOptions::default();
    let (bar, cube) = (bar_in_the_left(), cube_in_the_right());
    let release = cube_on_the_bar();
    let left = robot.hand_joints(Hand(0));
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[common::tray_scene()]).unwrap();
        let above = common::tray(Vec3::new(0.35, -0.3, 0.6), 0.0);
        let start = each_holding(&device, &worlds, above);
        let holding_the_bar = robot.attach(&bar.attachment(&robot).unwrap()).unwrap();
        let holder = device.with_robot(&holding_the_bar).unwrap();

        let unsupported = Place::new(start.clone(), cube.clone(), [release]);
        let stopped = batchplan::place(&holder, &worlds, &[unsupported], &o).unwrap();
        let failure = stopped[0].as_ref().expect_err("the cube meets the bar");
        assert_eq!(failure.at(TaskStep::Reach), 1, "{name}: {failure}");
        assert!(
            matches!(
                failure.candidates[0],
                CandidateStop::Reach(ToolPathStop::Collision { .. })
            ),
            "{name}: {failure}"
        );

        // An idle configuration counts for no joint that moves the support: not a number there.
        let idle: Vec<f32> = (0..robot.dof())
            .map(|j| match left.contains(&j) {
                true => f32::NAN,
                false => robot.default_q()[j],
            })
            .collect();
        let place = Place {
            onto: Some(bar.clone()),
            idle: Some(idle),
            ..Place::new(start.clone(), cube.clone(), [release])
        };
        let result = batchplan::place(&device, &worlds, std::slice::from_ref(&place), &o).unwrap();
        let plans = result[0].as_ref();
        let plans = plans.unwrap_or_else(|failure| panic!("{name}: {failure}"));
        for plan in plans {
            assert!(stay(plan, &start, &left), "{name}: the left arm moves");
            let transit = plan.transit.as_ref().expect("the place plans its transit");
            assert_eq!(colliding(&holder, &worlds, &cube, transit), 0, "{name}");
            let n = robot.dof();
            let points = &plan.approach.control_points;
            let let_go = robot.ee_pose(&points[points.len() - n..], Hand(1));
            let wanted = release.mul_pose(cube.grasp);
            assert!(
                let_go.position.distance(wanted.position) < 2e-3,
                "{name}: the hand lets go at {}, not {}",
                let_go.position,
                wanted.position
            );
            let set_down = cube.object.placed(release);
            assert_eq!(plan.effect.object, set_down, "{name}");
            // The cube lies in the world against the bar the left hand still holds.
            let mut there = common::tray_scene();
            let cube = there.add(set_down);
            there[cube].touch.push(batchplan::Touch::held(Hand(0)));
            let there = holder.upload(&[there]).unwrap();
            let home: Vec<f32> = (0..n)
                .map(|j| match left.contains(&j) {
                    true => start[j],
                    false => robot.default_q()[j],
                })
                .collect();
            let away = [PlanProblem::new(plan.end().to_vec(), home)];
            let away = batchplan::plan(&holder, &there, &away, &PlanOptions::default()).unwrap();
            assert!(away.at(0).is_ok(), "{name}: {:?}", away.at(0).err());
        }

        // From below and beyond the bar's end, the joints' straight way to where the move in
        // begins takes the cube through the bar.
        let beyond = common::tray(BAR_AT + Vec3::new(0.0, -0.24, -0.09), 0.0);
        let beyond = each_holding(&device, &worlds, beyond);
        let around = Place {
            onto: Some(bar.clone()),
            ..Place::new(beyond.clone(), cube.clone(), [release])
        };
        let result = batchplan::place(&device, &worlds, &[around], &o).unwrap();
        let plans = result[0].as_ref();
        let plans =
            plans.unwrap_or_else(|failure| panic!("{name}, from beyond the bar: {failure}"));
        for plan in plans {
            let transit = plan.transit.as_ref().expect("the place plans its transit");
            let n = robot.dof();
            let begins = &transit.control_points[transit.control_points.len() - n..];
            let direct: Vec<f32> = (0..=50)
                .flat_map(|k| {
                    let ends = beyond.iter().zip(begins);
                    ends.map(move |(a, b)| a + (b - a) * k as f32 / 50.0)
                })
                .collect();
            let holding = vec![std::slice::from_ref(&cube); 51];
            let met = holder.contacts(&worlds, &[WorldId(0); 51], &direct, 0.0, &holding);
            assert!(
                met.unwrap().iter().any(|contacts| !contacts.is_empty()),
                "{name}: the straight way is through the bar"
            );
            assert_eq!(colliding(&holder, &worlds, &cube, transit), 0, "{name}");
        }

        let against = each_holding(&device, &worlds, release);
        let touching = Place {
            onto: Some(bar.clone()),
            ..Place::new(against, cube.clone(), [release])
        };
        let refused = batchplan::place(&device, &worlds, &[touching], &o).unwrap();
        let failure = refused[0].as_ref().expect_err("the start collides");
        assert_eq!(failure.at(TaskStep::Start), 1, "{name}: {failure}");
    }
}

/// A problem holds an object in each hand: the bar in the left and the cube in the right, the left
/// lowering the bar past a post that only the bar's far end meets on the joints' straight way, the
/// plan keeps both clear of it, sampled at 1 kHz, on the robot with both attached. Held objects are
/// checked against each other: the cube against the bar is a start in collision until either
/// names the other's link in its `touch_links`, whichever the problem lists first. A hand in two
/// holds is an input error naming it, as are a handover to the hand the task's `holding` holds
/// with and a pick that takes hold with it too. The device kept for the holds changes nothing: the
/// same contacts cold, and the same path kept, among other sets and once pushed out of what the
/// device keeps.
#[test]
fn a_problem_holds_an_object_in_each_hand() {
    let robot = common::two_pandas().unwrap();
    let (bar, cube) = (bar_in_the_left(), cube_in_the_right());
    let holding_the_bar = robot.attach(&bar.attachment(&robot).unwrap()).unwrap();
    let holding_both =
        (holding_the_bar.attach(&cube.attachment(&holding_the_bar).unwrap())).unwrap();
    let mut posted = common::tray_scene();
    let post = Obstacle::cuboid(BAR_AT + Vec3::new(0.0, -0.13, -0.075), Vec3::splat(0.02));
    posted.add(post);
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[posted.clone()]).unwrap();
        // What checks the paths: the robot holding the bar as attached by hand, and the cube on
        // top.
        let checker = device.with_robot(&holding_the_bar).unwrap();
        let both_checker = device.with_robot(&holding_both).unwrap();
        let above = common::tray(Vec3::new(0.35, -0.3, 0.6), 0.0);
        let start = each_holding(&device, &worlds, above);
        let lowered = IkProblem {
            seed: Some(start.clone()),
            holding: vec![bar.clone(), cube.clone()],
            ..IkProblem {
                targets: vec![
                    Some(common::tray(BAR_AT - 0.15 * Vec3::Z, 0.0).mul_pose(bar.grasp)),
                    Some(above.mul_pose(cube.grasp)),
                ],
                ..IkProblem::new(Pose::IDENTITY)
            }
        };
        let goal = batchplan::solve_ik(&device, &worlds, &[lowered], &common::fixture_ik());
        let goal = goal
            .unwrap()
            .at(0)
            .expect("the bar lowers")
            .nearest(&start)
            .to_vec();
        let straight: Vec<f32> = (0..=50)
            .flat_map(|k| {
                let ends = start.iter().zip(&goal);
                ends.map(move |(a, b)| a + (b - a) * k as f32 / 50.0)
            })
            .collect();
        let met = checker.contacts(
            &worlds,
            &[WorldId(0); 51],
            &straight,
            0.0,
            &[std::slice::from_ref(&cube); 51],
        );
        let met: Vec<Contact> = met.unwrap().into_iter().flatten().collect();
        assert!(
            !met.is_empty()
                && met.iter().all(|c| matches!(c,
                    Contact::World { part, against: WorldPart::Obstacle(ObstacleId(1)), .. } if *part == RobotPart::Held(bar.hand))),
            "{name}: the straight way takes the bar alone through the post: {met:?}"
        );
        let lower = PlanProblem {
            holding: vec![bar.clone(), cube.clone()],
            ..PlanProblem::new(start.clone(), goal.clone())
        };
        let po = PlanOptions::default();
        let planned = batchplan::plan(&device, &worlds, std::slice::from_ref(&lower), &po);
        let planned = planned.unwrap();
        let path = planned.at(0);
        let path = path.unwrap_or_else(|why| panic!("{name}: {why}")).path;
        let t = Trajectory::time(&robot, path, &Timing::default()).unwrap();
        assert_eq!(colliding(&checker, &worlds, &cube, &t), 0, "{name}");

        // The device a call holds its objects on is kept for the next to hold them, and changes no
        // result: what is within half a metre of the start, holding them, to the bit, on a device
        // that has kept another grasp of the cube and none for this one (made for the same robot),
        // and the same path once kept, behind more sets of holds in its call than a device keeps
        // (the cube by other grasps), and once those sets have pushed it out.
        let bits = |path: &[f32]| path.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let near = |on: &Device| {
            let holding = [&lower.holding[..]];
            let found = on.contacts(&worlds, &[WorldId(0)], &start, 0.5, &holding);
            format!("{:?}", found.unwrap())
        };
        let fresh = device.with_robot(device.robot()).unwrap();
        let others: Vec<PlanProblem> = (1..=20)
            .map(|k| PlanProblem {
                holding: vec![
                    bar.clone(),
                    Held {
                        grasp: Pose::new(Vec3::Z * 0.001 * k as f32, cube.grasp.rotation),
                        ..cube.clone()
                    },
                ],
                ..lower.clone()
            })
            .collect();
        let alone = |problems: &[PlanProblem]| batchplan::plan(&fresh, &worlds, problems, &po);
        alone(&others[..1]).unwrap();
        assert_eq!(near(&fresh), near(&device), "{name}: cold");
        let kept = alone(std::slice::from_ref(&lower)).unwrap();
        let among: Vec<PlanProblem> = others.iter().chain([&lower]).cloned().collect();
        let behind = alone(&among).unwrap();
        alone(&others).unwrap();
        let again = alone(std::slice::from_ref(&lower)).unwrap();
        for (when, plans, k) in [
            ("kept", &kept, 0),
            ("behind other sets", &behind, others.len()),
            ("pushed out", &again, 0),
        ] {
            let found = plans.at(k).ok().map(|planned| bits(planned.path));
            assert_eq!(found, Some(bits(path)), "{name}: {when}");
        }

        // The cube against the bar: held as given, the two collide; either naming the other lets
        // them touch, in either order of the problem's holds.
        let against = each_holding(&device, &worlds, cube_on_the_bar());
        let cube_touching = Held {
            touch_links: vec![RobotPart::Held(bar.hand)],
            ..cube.clone()
        };
        let bar_touching = Held {
            touch_links: vec![RobotPart::Held(cube.hand)],
            ..bar.clone()
        };
        let away = |holding: [&Held; 2]| PlanProblem {
            holding: holding.map(Held::clone).to_vec(),
            ..PlanProblem::new(against.clone(), start.clone())
        };
        let plans = [
            away([&bar, &cube]),
            away([&cube, &bar]),
            away([&bar, &cube_touching]),
            away([&cube_touching, &bar]),
            away([&bar_touching, &cube]),
            away([&cube, &bar_touching]),
        ];
        let planned = batchplan::plan(&device, &worlds, &plans, &PlanOptions::default()).unwrap();
        let held_together = |c: &Contact| match c {
            Contact::SelfCollision { parts, .. } => {
                parts.contains(&RobotPart::Held(bar.hand))
                    && parts.contains(&RobotPart::Held(cube.hand))
            }
            Contact::World { .. } => false,
        };
        for k in [0, 1] {
            assert!(
                matches!(
                    planned.at(k),
                    Err(PlanFailure::StartCollides { contacts }) if contacts.iter().any(held_together)
                ),
                "{name}: problem {k}, neither naming the other: {:?}",
                planned.at(k).err()
            );
        }
        for k in 2..plans.len() {
            assert!(
                planned.at(k).is_ok(),
                "{name}: problem {k}, one naming the other: {:?}",
                planned.at(k).err()
            );
        }
        // The robot both are attached to collides at the start as the problem holding both does.
        let attached = batchplan::plan(
            &both_checker,
            &worlds,
            &[PlanProblem::new(against.clone(), start.clone())],
            &PlanOptions::default(),
        );
        assert!(
            matches!(
                attached.unwrap().at(0),
                Err(PlanFailure::StartCollides { contacts }) if contacts.iter().any(held_together)
            ),
            "{name}: the robot holding both attached"
        );

        let to_the_bar = Handover {
            holding: vec![bar.clone()],
            ..Handover::new(&robot, start.clone(), cube.clone(), Hand(0))
        };
        let o = TaskOptions::default();
        input(
            batchplan::handover(&device, &worlds, &[to_the_bar], &o),
            "task 0: hand 0 holds an object already, one of the task's `holding`",
        );
        let with_the_left_too = Pick {
            hand: Hand(1),
            also: Some(HandGrasps {
                hand: Hand(0),
                grasps: vec![Hold::from(bar.grasp)],
            }),
            holding: vec![bar.clone()],
            ..Pick::new(start.clone(), ObstacleId(0), [cube.grasp])
        };
        input(
            batchplan::pick(&device, &worlds, &[with_the_left_too], &o),
            "task 0: hand 0 takes hold too",
        );
    }
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let at = robot.default_q().to_vec();
    let twice = PlanProblem {
        holding: vec![bar.clone(), bar],
        ..PlanProblem::new(at.clone(), at)
    };
    input(
        batchplan::plan(&device, &worlds, &[twice], &PlanOptions::default()),
        "hand 0 holds held object 0 too",
    );
}

/// The left hand picks the bar up off the block while the right hand holds another bar by its end
/// (the pick's `holding`), reaching across the way the left takes with nothing held, 2 cm or more
/// from where it moves in: the pick plans past it, every motion clear of it, sampled at 1 kHz: the
/// way there and the lift where the pick plans them, the move in beside the block alone, where the
/// fingers close on the bar. One call of that pick and one holding nothing gives each what it
/// gives alone. A place holding the other bar too sets it back, the way clear.
#[test]
fn a_hand_picks_up_past_what_the_other_holds() {
    let robot = common::two_pandas().unwrap();
    let n = robot.dof();
    let o = TaskOptions::default();
    let pick = Pick {
        support: vec![ObstacleId(0)],
        ..Pick::new(robot.default_q(), ObstacleId(1), from_above(0))
    };
    let other = Held {
        hand: Hand(1),
        grasp: Pose::new(Vec3::new(0.0, -0.12, 0.0), common::upright(-FRAC_PI_2)),
        also: vec![],
        ..bar()
    };
    let holding_it = robot.attach(&other.attachment(&robot).unwrap()).unwrap();
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[bar_on_the_block()]).unwrap();
        let checker = device.with_robot(&holding_it).unwrap();
        // The lift's world lets what the left hand holds touch the block: a link the checker
        // names after the other bar's.
        let lifting = checker
            .upload(&[pick.lift_world(&bar_on_the_block()).unwrap()])
            .unwrap();
        let block = device.upload(&[common::tray_scene()]).unwrap();
        let free = batchplan::pick(&device, &worlds, std::slice::from_ref(&pick), &o).unwrap();
        let free = free[0].as_ref().unwrap();
        let transit = &free[0]
            .transit
            .as_ref()
            .expect("the pick plans its transit")
            .control_points;
        let points = transit.len() / n;
        let over = robot
            .ee_pose(&transit[points * 2 / 5 * n..][..n], Hand(0))
            .position;
        // The other bar 5 cm under where the left hand passes two fifths along that way, its free
        // end there.
        let crossing = common::tray(over - Vec3::new(0.0, 0.16, 0.05), 0.0);
        let problem = IkProblem {
            seed: Some(robot.default_q().to_vec()),
            ..IkProblem {
                targets: vec![
                    Some(robot.ee_pose(robot.default_q(), Hand(0))),
                    Some(crossing.mul_pose(other.grasp)),
                ],
                ..IkProblem::new(Pose::IDENTITY)
            }
        };
        let solved = batchplan::solve_ik(&device, &worlds, &[problem], &common::fixture_ik());
        let start = solved
            .unwrap()
            .at(0)
            .expect("in reach")
            .nearest(robot.default_q())
            .to_vec();
        let right = robot.hand_joints(Hand(1));
        let right_holding = |q: &[f32]| -> Vec<f32> {
            q.chunks(n)
                .flat_map(|q| (0..n).map(|j| if right.contains(&j) { start[j] } else { q[j] }))
                .collect()
        };
        let way = right_holding(transit);
        let met = checker
            .contacts(&worlds, &vec![WorldId(0); points], &way, 0.0, &[])
            .unwrap();
        assert!(
            met.iter().flatten().any(|c| matches!(c,
                Contact::SelfCollision { parts, .. } if parts.contains(&RobotPart::Held(other.hand)))),
            "{name}: the way the left takes with nothing held meets the other bar"
        );
        // A move in that passed the right arm or the other bar by a hair would get through or not
        // by how the platform rounds.
        for plan in free {
            let moving_in = right_holding(&plan.approach.sample(1000.0).unwrap().positions);
            let near = checker.contacts(
                &block,
                &vec![WorldId(0); moving_in.len() / n],
                &moving_in,
                0.02,
                &[],
            );
            let left =
                |part: &RobotPart| matches!(part, RobotPart::Link(l) if l.starts_with("left_"));
            let across = |parts: &[RobotPart; 2]| parts.iter().filter(|p| left(p)).count() == 1;
            assert!(
                near.unwrap().iter().flatten().all(|c| !matches!(c,
                    Contact::SelfCollision { parts, .. } if across(parts))),
                "{name}: candidate {}: the move in with nothing held comes within 2 cm of the \
                 right arm or the other bar",
                plan.candidate
            );
        }
        let past = Pick {
            start: start.clone(),
            holding: vec![other.clone()],
            ..pick.clone()
        };
        let picked = batchplan::pick(&device, &worlds, std::slice::from_ref(&past), &o).unwrap();
        // In one call, each comes to what it comes to alone, to the bit, and is named by its
        // place in the call.
        let together = [past.clone(), pick.clone()];
        let together = batchplan::pick(&device, &worlds, &together, &o).unwrap();
        let free_alone = batchplan::pick(&device, &worlds, std::slice::from_ref(&pick), &o);
        assert_eq!(
            format!("{together:?}"),
            format!("{:?}", [&picked[0], &free_alone.unwrap()[0]]),
            "{name}: picks that hold apart in one call"
        );
        let unsupported = Pick {
            support: vec![ObstacleId(9)],
            ..past.clone()
        };
        input(
            batchplan::pick(&device, &worlds, &[pick.clone(), unsupported], &o),
            "task 1: support 9",
        );
        let plans = picked[0].as_ref();
        let plans = plans.unwrap_or_else(|failure| panic!("{name}: {failure}"));
        for plan in plans {
            let what = format!("{name}: candidate {}", plan.candidate);
            let held = &plan.effect;
            let transit = plan.transit.as_ref().expect("the pick plans its transit");
            for (kind, t, worlds) in [
                ("transit", transit, &worlds),
                ("in", &plan.approach, &block),
            ] {
                let timed = t.sample(1000.0).unwrap();
                let samples = timed.positions.len() / n;
                let met = checker.contacts(
                    worlds,
                    &vec![WorldId(0); samples],
                    &timed.positions,
                    0.0,
                    &[],
                );
                let met = met.unwrap().into_iter().filter(|c| !c.is_empty()).count();
                assert_eq!(met, 0, "{what}: the {kind} collides");
            }
            assert_eq!(
                colliding(&checker, &lifting, held, &plan.depart),
                0,
                "{what}: the lift"
            );
        }
        // Set down again where it lay, still past the other bar: the place holds it too.
        let carried = plans[0].effect.clone();
        let back = Place {
            support: vec![ObstacleId(0)],
            holding: vec![other.clone()],
            ..Place::new(
                plans[0].end(),
                carried.clone(),
                vec![common::tray(ON_BLOCK, 0.0)],
            )
        };
        let placed = batchplan::place(&device, &block, &[back], &o).unwrap();
        let placed = placed[0].as_ref();
        let placed = placed.unwrap_or_else(|failure| panic!("{name}: the place back: {failure}"));
        for plan in placed {
            let transit = plan.transit.as_ref().expect("the place plans its transit");
            assert_eq!(
                colliding(&checker, &block, &carried, transit),
                0,
                "{name}: candidate {}: the way back",
                plan.candidate
            );
        }
    }
}

/// What an object is set on is what other hands hold, by a hold as good as any: the placing
/// hand's own, a hand the robot lacks, an object two hands hold, and worlds that let the placing
/// hand's object touch obstacles by its link are each an input error naming it.
#[test]
fn what_an_object_is_set_on_is_another_hands() {
    let robot = common::two_pandas().unwrap();
    let device = &common::devices(&robot)[0];
    let worlds = device.upload(&[common::tray_scene()]).unwrap();
    let o = TaskOptions::default();
    let start = each_holding(
        device,
        &worlds,
        common::tray(Vec3::new(0.35, -0.3, 0.6), 0.0),
    );
    let onto = |onto: Held, held: Held, start: Vec<f32>| Place {
        onto: Some(onto),
        ..Place::new(start, held, [cube_on_the_bar()])
    };
    let own = onto(cube_in_the_right(), cube_in_the_right(), start.clone());
    input(
        batchplan::place(device, &worlds, &[own], &o),
        "task 0: hand 1 holds the object and what it is set on (`onto`)",
    );
    let lacking = Held {
        hand: Hand(2),
        ..bar_in_the_left()
    };
    let lacking = onto(lacking, cube_in_the_right(), start.clone());
    input(
        batchplan::place(device, &worlds, &[lacking], &o),
        "task 0: what the object is set on (`onto`): the held object's hand names hand 2 of 2",
    );
    let both = holding_at(device, &worlds, LOW, robot.default_q());
    let by_two = onto(cube_in_the_right(), bar(), both);
    input(
        batchplan::place(device, &worlds, &[by_two], &o),
        "task 0: an object 2 hands hold cannot be set on what another holds (`onto`)",
    );
    let mut touched = common::tray_scene();
    touched[ObstacleId(0)]
        .touch
        .push(batchplan::Touch::held(Hand(1)));
    let touched = device.upload(&[touched]).unwrap();
    let named = onto(bar_in_the_left(), cube_in_the_right(), start);
    input(
        batchplan::place(device, &touched, &[named], &o),
        "task 0: these worlds let what hand 1 holds touch obstacles (`Touch::held`)",
    );
}

/// A support two hands hold must have both at their grasps at the start: with a third hand on the
/// left arm named as holding the bar 5 cm from where it is, the place is refused.
#[test]
fn a_support_two_hands_hold_starts_with_both_on_it() {
    let links = ["left_ee_link", "right_ee_link", "left_panda_link7"];
    let robot = common::two_pandas_with(&links).unwrap();
    let device = &common::devices(&robot)[0];
    let worlds = device.upload(&[common::tray_scene()]).unwrap();
    let start = each_holding(
        device,
        &worlds,
        common::tray(Vec3::new(0.35, -0.3, 0.6), 0.0),
    );
    let bar_at = robot
        .ee_pose(&start, Hand(0))
        .mul_pose(bar_in_the_left().grasp.inverse());
    let third = bar_at.inverse().mul_pose(robot.ee_pose(&start, Hand(2)));
    let by = |grasp: Pose| Held {
        also: vec![Grip {
            hand: Hand(2),
            grasp,
        }],
        ..bar_in_the_left()
    };
    let onto = |onto: Held| Place {
        onto: Some(onto),
        ..Place::new(start.clone(), cube_in_the_right(), [cube_on_the_bar()])
    };
    let o = TaskOptions::default();
    let held = batchplan::place(device, &worlds, &[onto(by(third))], &o).unwrap();
    assert!(held[0].is_ok(), "{:?}", held[0]);
    let off = Pose::new(third.position + Vec3::X * 0.05, third.rotation);
    input(
        batchplan::place(device, &worlds, &[onto(by(off))], &o),
        "task 0: at the start, what the object is set on (`onto`): hand 2 is not at its grasp",
    );
}

/// One call takes places onto a held thing beside places onto none, each coming to what it comes
/// to in a call of its own, in the tasks' order; and a place onto a held thing that says one plan
/// will do gives the first of its releases to get through.
#[test]
fn one_call_sets_objects_on_a_held_thing_and_on_none() {
    let robot = common::two_pandas().unwrap();
    let device = &common::devices(&robot)[0];
    let worlds = device.upload(&[common::tray_scene()]).unwrap();
    let o = TaskOptions::default();
    let start = each_holding(
        device,
        &worlds,
        common::tray(Vec3::new(0.35, -0.3, 0.6), 0.0),
    );
    let cube = cube_in_the_right();
    let aside = common::tray(Vec3::new(0.35, -0.35, 0.45), 0.0);
    let plain = Place::new(start.clone(), cube.clone(), [aside]);
    let further = common::tray(BAR_AT + Vec3::new(0.0, -0.13, 0.035), 0.0);
    let onto = Place {
        onto: Some(bar_in_the_left()),
        ..Place::new(start.clone(), cube, [cube_on_the_bar(), further])
    };
    let alone = |task: &Place| {
        let result = batchplan::place(device, &worlds, std::slice::from_ref(task), &o).unwrap();
        plans_of(&result[0])
    };
    let nearer = common::tray(Vec3::new(0.3, -0.35, 0.45), 0.0);
    let other = Place::new(start, cube_in_the_right(), [nearer]);
    assert_ne!(alone(&plain), alone(&other), "the two onto none differ");
    let tasks = [plain.clone(), onto.clone(), other];
    let together = batchplan::place(device, &worlds, &tasks, &o).unwrap();
    for (task, outcome) in tasks.iter().zip(together.iter()) {
        assert_eq!(plans_of(outcome), alone(task));
    }
    let every = alone(&onto);
    assert_eq!(every.len(), 2, "both releases on the bar get through");
    assert_ne!(alone(&plain), every, "the two tasks differ");
    let one = Place {
        enough: Some(1),
        ..onto
    };
    let first = alone(&one);
    let in_order = every.iter().find(|(candidate, ..)| *candidate == 0);
    assert_eq!(first.len(), 1);
    assert_eq!(
        Some(&first[0]),
        in_order,
        "the first release in the task's order"
    );
}

/// On a robot whose arms hang from one torso, the place's hand moves on a joint that moves what
/// its object is set on, and that joint stays where the start has it with the supporting arm's:
/// the bar the left hand holds does not move while the right sets the cube on it, on a transit
/// searched around a post that stands between the cube and the bar.
#[test]
fn what_an_object_is_set_on_stays_where_it_is() {
    let robot = common::pandas_on_a_torso();
    let torso = robot.joint_names().iter().position(|j| j == "torso_joint");
    let torso = torso.expect("the torso's joint");
    let (left, right) = (robot.hand_joints(Hand(0)), robot.hand_joints(Hand(1)));
    assert!(
        left.contains(&torso) && right.contains(&torso),
        "both hands move on the torso"
    );
    // The devices agree on the collision gradient of a robot whose joint carries two branches
    // with joints of their own: each arm's forces reach the torso's joint apart from the other's.
    let mut rng = batchplan::rng::Rng::new(23);
    let q: Vec<f32> = (0..200)
        .flat_map(|_| common::random_q(&robot, &mut rng))
        .collect();
    let weights = batchplan::CollisionWeights {
        world: 1.0,
        self_collision: 1.0,
        margin: 0.05,
        self_margin: 0.02,
    };
    let gradients: Vec<(String, Vec<f32>)> = common::devices(&robot)
        .iter()
        .map(|device| {
            let worlds = device.upload(&[common::tray_scene()]).unwrap();
            let evaluated = device.evaluate(&worlds, &[WorldId(0); 200], &q, &weights);
            (device.name(), evaluated.unwrap().gradient)
        })
        .collect();
    let reference = &gradients[0].1;
    let on_the_torso = reference.chunks(robot.dof()).filter(|g| g[torso] != 0.0);
    assert!(
        on_the_torso.count() > 20,
        "too few configurations push on the torso's joint"
    );
    let scale = reference.iter().fold(1.0f32, |m, g| m.max(g.abs()));
    for (name, gradient) in &gradients[1..] {
        let apart = gradient.iter().zip(reference);
        let worst = apart.fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst / scale < 1e-3, "{name}: gradient off by {worst}");
    }
    let o = TaskOptions::default();
    let cube = cube_in_the_right();
    for device in common::devices(&robot) {
        let name = device.name();
        let mut scene = common::tray_scene();
        let post = Obstacle::cuboid(Vec3::new(0.35, -0.22, 0.46), Vec3::new(0.05, 0.01, 0.16));
        scene.add(post);
        let worlds = device.upload(&[scene]).unwrap();
        let beyond = common::tray(Vec3::new(0.35, -0.36, 0.5), 0.0);
        let start = each_holding(&device, &worlds, beyond);
        let place = Place {
            onto: Some(bar_in_the_left()),
            ..Place::new(start.clone(), cube.clone(), [cube_on_the_bar()])
        };
        let result = batchplan::place(&device, &worlds, &[place], &o).unwrap();
        let plans = result[0].as_ref();
        let plans = plans.unwrap_or_else(|failure| panic!("{name}: {failure}"));
        for plan in plans {
            assert!(
                stay(plan, &start, &left),
                "{name}: a joint that moves the left hand moves"
            );
            let transit = plan.transit.as_ref().expect("the place plans its transit");
            let n = robot.dof();
            // The joints' straight way to where the move in begins is through the post, so the
            // transit is a searched one.
            let begins = &transit.control_points[transit.control_points.len() - n..];
            let direct: Vec<f32> = (0..=50)
                .flat_map(|k| {
                    let ends = start.iter().zip(begins);
                    ends.map(move |(a, b)| a + (b - a) * k as f32 / 50.0)
                })
                .collect();
            let holding = vec![std::slice::from_ref(&cube); 51];
            let met = device.contacts(&worlds, &[WorldId(0); 51], &direct, 0.0, &holding);
            assert!(
                met.unwrap().iter().any(|contacts| !contacts.is_empty()),
                "{name}: the straight way is through the post"
            );
        }
    }
}

/// The left hand at `pose` holding `held`, the right arm at the ready pose: the collision-free
/// solution nearest the ready pose.
fn left_holding(device: &Device, worlds: &Worlds, held: &Held, pose: Pose) -> Vec<f32> {
    let robot = device.robot();
    let problem = IkProblem {
        seed: Some(robot.default_q().to_vec()),
        hold: robot.hand_joints(Hand(1)),
        holding: vec![held.clone()],
        targets: vec![Some(pose), None],
        ..IkProblem::new(Pose::IDENTITY)
    };
    let solved = batchplan::solve_ik(device, worlds, &[problem], &common::fixture_ik()).unwrap();
    let solutions = solved.at(0).expect("the left hand reaches");
    solutions.nearest(robot.default_q()).to_vec()
}

/// Whether the box that rides first on what `held` holds meets `post` anywhere along `t`, sampled
/// at 1 kHz: on the shapes, at points 1 cm apart through the box, not on any spheres.
fn rider_meets(robot: &Robot, held: &Held, post: &Obstacle, t: &Trajectory) -> bool {
    let rider = &held.carries[0];
    let Shape::Cuboid { half_extents } = rider.shape else {
        panic!("a box rides, not {rider:?}");
    };
    let steps = (2.0 * half_extents.max_element() / 0.01).ceil() as usize;
    let along = |k: usize| k as f32 / steps as f32 * 2.0 - 1.0;
    let grid = (0..=steps)
        .flat_map(|i| (0..=steps).flat_map(move |j| (0..=steps).map(move |k| (i, j, k))));
    let points: Vec<Vec3> = grid
        .map(|(i, j, k)| half_extents * Vec3::new(along(i), along(j), along(k)))
        .collect();
    let timed = t.sample(1000.0).unwrap();
    let mut states = timed.positions.chunks(timed.dof);
    states.any(|q| {
        let object = robot.ee_pose(q, held.hand).mul_pose(held.grasp.inverse());
        let at = object.mul_pose(rider.pose);
        let inside = |p: &Vec3| post.distance(at.position + at.rotation * *p).value < 0.0;
        points.iter().any(inside)
    })
}

/// The cube the right hand sets on the bar the left holds rides on it: the place's plan gives the
/// bar's hold carrying the cube where the plan sets it down, in the bar's frame. From the plan's
/// end, the left hand carries the bar 10 cm forward past a plate hung 15 mm over it, across the
/// cube's way: planned holding that hold, the path, sampled at 1 kHz, is clear holding it, and the
/// cube's own box keeps clear of the plate, where the same ends planned holding the bar alone take
/// the cube's box through it.
#[test]
fn what_is_set_on_a_held_thing_rides_on_it() {
    let robot = common::two_pandas().unwrap();
    let o = TaskOptions::default();
    let (bar, cube) = (bar_in_the_left(), cube_in_the_right());
    let release = cube_on_the_bar();
    let right = robot.hand_joints(Hand(1));
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[common::tray_scene()]).unwrap();
        let above = common::tray(Vec3::new(0.35, -0.3, 0.6), 0.0);
        let start = each_holding(&device, &worlds, above);
        let place = Place {
            onto: Some(bar.clone()),
            ..Place::new(start.clone(), cube.clone(), [release])
        };
        let result = batchplan::place(&device, &worlds, &[place], &o).unwrap();
        let plans = result[0].as_ref();
        let plans = plans.unwrap_or_else(|failure| panic!("{name}: {failure}"));
        let plan = &plans[0];
        assert!(
            plan.effect.carried.is_empty(),
            "{name}: nothing rode on the cube"
        );

        // The cube in the bar's frame, where the plan sets it down.
        let bar_at = robot.ee_pose(&start, Hand(0)).mul_pose(bar.grasp.inverse());
        let placed = &plan.effect.object;
        let wanted = bar_at.inverse().mul_pose(placed.pose);
        let on_its_end = Vec3::new(0.0, -0.10, 0.035);
        assert!(
            wanted.position.distance(on_its_end) < 2e-3,
            "{name}: the cube lies on the bar's far end, at {}",
            wanted.position
        );
        let carrying = plan
            .effect
            .onto
            .as_ref()
            .expect("the place gives the bar's hold");
        let bare = Held {
            carries: vec![],
            ..carrying.clone()
        };
        assert_eq!(bare, bar, "{name}: the bar's hold, but for what it carries");
        let [rider] = &carrying.carries[..] else {
            panic!("{name}: the bar carries {:?}", carrying.carries);
        };
        assert_eq!(rider.placed(Pose::IDENTITY), cube.object, "{name}");
        let got = rider.pose;
        assert!(
            got.position.distance(wanted.position) < 1e-5
                && got.rotation.dot(wanted.rotation).abs() > 1.0 - 1e-6,
            "{name}: the cube rides at {got:?}, not {wanted:?}"
        );

        // A plate 15 mm over the bar, across the cube's way as the bar goes 10 cm forward.
        let mut scene = common::tray_scene();
        let plate = Obstacle::cuboid(Vec3::new(0.40, -0.10, 0.49), Vec3::new(0.005, 0.03, 0.01));
        scene.add(plate.clone());
        let worlds = device.upload(&[scene]).unwrap();
        let from = plan.end().to_vec();
        let forward = common::tray(BAR_AT + Vec3::X * 0.1, 0.0).mul_pose(bar.grasp);
        let goal = IkProblem {
            seed: Some(from.clone()),
            hold: right.clone(),
            holding: vec![carrying.clone()],
            targets: vec![Some(forward), None],
            ..IkProblem::new(Pose::IDENTITY)
        };
        let solved = batchplan::solve_ik(&device, &worlds, &[goal], &common::fixture_ik()).unwrap();
        let goal = solved
            .at(0)
            .expect("the bar goes forward")
            .nearest(&from)
            .to_vec();
        let planned = |holding: &Held| {
            let problem = PlanProblem {
                hold: right.clone(),
                holding: vec![holding.clone()],
                ..PlanProblem::new(from.clone(), goal.clone())
            };
            let result = batchplan::plan(&device, &worlds, &[problem], &PlanOptions::default());
            let result = result.unwrap();
            let path = result.at(0);
            let path = path.unwrap_or_else(|why| panic!("{name}: {why}")).path;
            Trajectory::time(&robot, path, &Timing::default()).unwrap()
        };
        let riding = planned(carrying);
        assert_eq!(
            colliding(&device, &worlds, carrying, &riding),
            0,
            "{name}: holding the bar and the cube, the path meets something"
        );
        assert!(
            !rider_meets(&robot, carrying, &plate, &riding),
            "{name}: the cube on the bar meets the plate"
        );
        let alone = planned(&bar);
        assert!(
            rider_meets(&robot, carrying, &plate, &alone),
            "{name}: holding the bar alone, the path keeps the cube clear of the plate too"
        );
    }
}

/// The bar the left hand holds, the cube riding on its far end, set down on the block: the plan's
/// `placed` is the bar where it lies, its `carried` the cube where it then stands on it, and the
/// left hand backs off with its fingers clear of the cube, sampled at 1 kHz. A second rider where
/// the left hand's palm stands as it lets go, which the hand may touch while it holds the bar,
/// stops the move away: it stands in that world, what rides on the bar after the cube.
#[test]
fn what_rides_on_a_thing_set_down_is_set_down_with_it() {
    let robot = common::two_pandas().unwrap();
    let o = TaskOptions::default();
    let cube = cube_in_the_right().object;
    let on_its_end = cube.placed(common::tray(Vec3::new(0.0, -0.10, 0.035), 0.0));
    let carrying = Held {
        carries: vec![on_its_end.clone()],
        ..bar_in_the_left()
    };
    let at_the_palm = Obstacle::cuboid(Vec3::new(0.0, 0.12, 0.07), Vec3::new(0.06, 0.015, 0.005));
    let crowded = Held {
        carries: vec![on_its_end, at_the_palm],
        ..carrying.clone()
    };
    let lying = common::tray(ON_BLOCK, 0.0);
    let above = common::tray(ON_BLOCK + Vec3::Z * 0.15, 0.0).mul_pose(carrying.grasp);
    let fingers = robot.finger_links(Hand(0));
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[common::tray_scene()]).unwrap();
        let start = left_holding(&device, &worlds, &crowded, above);
        let set_down = |held: &Held| Place {
            support: vec![ObstacleId(0)],
            ..Place::new(start.clone(), held.clone(), [lying])
        };
        let tasks = [set_down(&carrying), set_down(&crowded)];
        let result = batchplan::place(&device, &worlds, &tasks, &o).unwrap();
        let plans = result[0].as_ref();
        let plans = plans.unwrap_or_else(|failure| panic!("{name}: {failure}"));
        for plan in plans {
            let bar = carrying.object.placed(lying);
            assert_eq!(plan.effect.object, bar, "{name}: the bar alone");
            let [stands] = &plan.effect.carried[..] else {
                panic!("{name}: carried {:?}", plan.effect.carried);
            };
            let wanted = ON_BLOCK + Vec3::new(0.0, -0.10, 0.035);
            assert!(
                stands.pose.position.distance(wanted) < 1e-5,
                "{name}: the cube stands at {}, not {wanted}",
                stands.pose.position
            );
            assert_eq!(stands.placed(Pose::IDENTITY), cube, "{name}");
            // The move away, the fingers touching the bar and nothing touching the cube.
            let mut there = common::tray_scene();
            there.add(Obstacle {
                touch: vec![batchplan::Touch::new(fingers.iter().copied())],
                ..bar
            });
            there.add(stands.clone());
            let there = device.upload(&[there]).unwrap();
            let timed = plan.depart.sample(1000.0).unwrap();
            let samples = timed.positions.len() / timed.dof;
            let met = device.contacts(
                &there,
                &vec![WorldId(0); samples],
                &timed.positions,
                0.0,
                &[],
            );
            assert!(
                met.unwrap().iter().all(Vec::is_empty),
                "{name}: the hand backs off into the cube"
            );
        }
        let failure = result[1].as_ref();
        let failure = failure.expect_err("the palm meets what rides where it stands");
        assert_eq!(failure.at(TaskStep::Depart), 1, "{name}: {failure}");
        let against = (failure.candidates[0].contacts().iter()).any(|contact| {
            matches!(
                contact,
                Contact::World {
                    against: WorldPart::Rider(1),
                    ..
                }
            )
        });
        assert!(against, "{name}: {failure}");
    }
}

/// An object that carries others is not set on what another hand holds: an input error naming
/// how many it carries.
#[test]
fn what_carries_others_is_not_set_on_a_held_thing() {
    let robot = common::two_pandas().unwrap();
    let device = &common::devices(&robot)[0];
    let worlds = device.upload(&[common::tray_scene()]).unwrap();
    let start = each_holding(
        device,
        &worlds,
        common::tray(Vec3::new(0.35, -0.3, 0.6), 0.0),
    );
    let pebble = Obstacle::sphere(Vec3::new(0.0, 0.0, 0.03), 0.01);
    let carrying = Held {
        carries: vec![pebble],
        ..cube_in_the_right()
    };
    let place = Place {
        onto: Some(bar_in_the_left()),
        ..Place::new(start, carrying, [cube_on_the_bar()])
    };
    input(
        batchplan::place(device, &worlds, &[place], &TaskOptions::default()),
        "task 0: an object that carries 1 others (`carries`) cannot be set on what another hand \
         holds (`onto`)",
    );
}

/// The bar's pose where `q` has the left hand at its grasp of it.
fn bar_where(robot: &Robot, q: &[f32]) -> Pose {
    robot
        .ee_pose(q, Hand(0))
        .mul_pose(bar_in_the_left().grasp.inverse())
}

/// A rod the right hand sets on the bar the left holds, a block riding on the bar already, may
/// touch the bar but not the block: where the rod's end would cover the block, the place stops
/// where the hand lets go, against the block, what rides on the bar. Set beside the
/// block, a shorter rod turned 0.6 rad about the vertical is taken, and the plan's hold of the bar
/// carries both, the rod turned so in the bar's frame.
#[test]
fn what_rides_on_a_support_is_not_passed_through() {
    let robot = common::two_pandas().unwrap();
    let o = TaskOptions::default();
    let block = Obstacle::cuboid(Vec3::new(0.0, -0.03, 0.032), Vec3::splat(0.01));
    let bar = Held {
        carries: vec![block.clone()],
        ..bar_in_the_left()
    };
    let rod = |half_length: f32| Held {
        object: Obstacle::cuboid(Vec3::ZERO, Vec3::new(0.01, half_length, 0.01)),
        ..cube_in_the_right()
    };
    let end = BAR_AT + Vec3::new(0.0, -0.10, 0.025);
    let (through, beside) = (common::tray(end, 0.0), common::tray(end, 0.6));
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[common::tray_scene()]).unwrap();
        let above = common::tray(Vec3::new(0.35, -0.3, 0.6), 0.0);
        let start = each_holding(&device, &worlds, above);
        let bar_at = bar_where(&robot, &start);
        let block_at = bar_at.mul_pose(block.pose).position;
        let covering = rod(0.08).object.placed(through).distance(block_at).value;
        assert!(
            covering < 0.0,
            "{name}: the rod's end covers the block: {covering}"
        );
        let onto = |rod: Held, at: Pose| Place {
            onto: Some(bar.clone()),
            ..Place::new(start.clone(), rod, [at])
        };
        let tasks = [onto(rod(0.08), through), onto(rod(0.04), beside)];
        let result = batchplan::place(&device, &worlds, &tasks, &o).unwrap();
        let failure = result[0].as_ref();
        let failure = failure.expect_err("the rod passes through the block");
        assert_eq!(failure.at(TaskStep::Reach), 1, "{name}: {failure}");
        let against = (failure.candidates[0].contacts().iter()).any(|contact| {
            matches!(
                contact,
                Contact::World {
                    against: WorldPart::OntoRider(0),
                    ..
                }
            )
        });
        assert!(against, "{name}: {failure}");

        let plans = result[1].as_ref();
        let plans = plans.unwrap_or_else(|failure| panic!("{name}: beside the block, {failure}"));
        for plan in plans {
            let carrying = plan.effect.onto.as_ref().expect("the bar's hold");
            let [first, second] = &carrying.carries[..] else {
                panic!("{name}: the bar carries {:?}", carrying.carries);
            };
            assert_eq!(first, &block, "{name}: the block first, as it was");
            let wanted = bar_at.inverse().mul_pose(beside);
            let turn = second.pose.rotation;
            assert!(
                turn.dot(wanted.rotation).abs() > 1.0 - 1e-6
                    && turn.angle_between(Quat::IDENTITY) > 0.5,
                "{name}: the rod rides turned {turn}, not {}",
                wanted.rotation
            );
        }
    }
}

/// A capsule riding on the bar lies along the bar's x axis, turned so in the bar's frame. Held,
/// its spheres lie along that axis: a ball at its end meets what the left hand holds, and one
/// where the capsule would stand unturned does not. Set down on the block with the bar, it stands
/// turned so (`Placed::carried`).
#[test]
fn a_rider_turned_in_its_carriers_frame_rides_turned() {
    let robot = common::two_pandas().unwrap();
    let o = TaskOptions::default();
    let lying = Pose::new(
        Vec3::new(0.0, -0.10, 0.03),
        Quat::from_rotation_y(FRAC_PI_2),
    );
    let capsule = Obstacle::capsule(Vec3::ZERO, 0.01, 0.05).placed(lying);
    let carrying = Held {
        carries: vec![capsule],
        ..bar_in_the_left()
    };
    let on_block = common::tray(ON_BLOCK, 0.0);
    let above = common::tray(ON_BLOCK + Vec3::Z * 0.15, 0.0).mul_pose(carrying.grasp);
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[common::tray_scene()]).unwrap();
        let start = each_holding(
            &device,
            &worlds,
            common::tray(Vec3::new(0.35, -0.3, 0.6), 0.0),
        );
        let bar_at = bar_where(&robot, &start);
        // A ball by the capsule's end as it lies, and one where it would stand unturned.
        let balls = [Vec3::new(0.055, -0.10, 0.03), Vec3::new(0.0, -0.10, 0.085)];
        let probes: Vec<World> = (balls.iter())
            .map(|&at| {
                let mut world = common::tray_scene();
                world.add(Obstacle::sphere(
                    bar_at.mul_pose(Pose::new(at, Quat::IDENTITY)).position,
                    0.008,
                ));
                world
            })
            .collect();
        let probes = device.upload(&probes).unwrap();
        let q: Vec<f32> = [start.clone(), start.clone()].concat();
        let holding = [std::slice::from_ref(&carrying); 2];
        let met = device
            .contacts(&probes, &[WorldId(0), WorldId(1)], &q, 0.0, &holding)
            .unwrap();
        let meets = |contacts: &[Contact]| {
            (contacts.iter()).any(|contact| {
                matches!(
                    contact,
                    Contact::World {
                        against: WorldPart::Obstacle(ObstacleId(1)),
                        ..
                    }
                )
            })
        };
        assert!(
            meets(&met[0]),
            "{name}: the capsule's end is clear of the ball: {:?}",
            met[0]
        );
        assert!(
            !meets(&met[1]),
            "{name}: the capsule stands unturned: {:?}",
            met[1]
        );

        let start = left_holding(&device, &worlds, &carrying, above);
        let set_down = Place {
            support: vec![ObstacleId(0)],
            ..Place::new(start, carrying.clone(), [on_block])
        };
        let result = batchplan::place(&device, &worlds, &[set_down], &o).unwrap();
        let plans = result[0].as_ref();
        let plans = plans.unwrap_or_else(|failure| panic!("{name}: {failure}"));
        let wanted = on_block.mul_pose(lying);
        for plan in plans {
            let [stands] = &plan.effect.carried[..] else {
                panic!("{name}: carried {:?}", plan.effect.carried);
            };
            let at = stands.pose;
            assert!(
                at.position.distance(wanted.position) < 1e-5
                    && at.rotation.dot(wanted.rotation).abs() > 1.0 - 1e-6,
                "{name}: the capsule stands at {at:?}, not {wanted:?}"
            );
        }
    }
}
