//! Behaviour every `Device` must share, checked on each available device (the GPU is skipped when
//! absent unless `BATCHPLAN_REQUIRE_GPU=1`).

#[path = "../examples/common/mod.rs"]
mod common;

use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI};

use batchplan::rng::Rng;
use batchplan::{
    AttachedObject, CollisionWeights, Device, Error, Goal, GripperCalibration, Hand,
    HandConstraint, Held, IkOptions, IkProblem, IkResult, IkSeed, JoinOptions, JointState,
    Obstacle, ObstacleId, Place, PlanOptions, PlanProblem, Pose, Pull, RestOptions, RestProblem,
    Robot, RobotOptions, RrtOptions, Screw, SdfGrid, Sequence, ServoOptions, Shape,
    ShortcutOptions, SphereOptions, StartMotion, Surface, SurfaceGraspOptions, TaskOptions,
    ToolPathOptions, Touch, Trajectory, Turn, World, WorldId, WorldPart,
};
use glam::{Quat, Vec3};

/// A rotation a thousandth off a unit quaternion is accepted, and turns its obstacle as the unit
/// one does: nothing is stretched. Each kind of obstacle that turns, long enough for a stretch of
/// 0.4% to move its end by millimetres, measures the same from the same points and gives every
/// configuration the same clearance and cost, on every device.
#[test]
fn an_obstacle_turned_by_a_rotation_not_quite_unit_is_not_stretched() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let turn = Quat::from_rotation_z(3.0) * Quat::from_rotation_x(0.4);
    let grid = {
        let dims = [41u32, 3, 3];
        let distances: Vec<f32> = (0..41 * 9).map(|k| 0.01 * ((k % 7) as f32 - 3.0)).collect();
        let origin = Vec3::new(-0.6, -0.03, -0.03);
        SdfGrid::try_new(dims, 0.03, origin, &distances).unwrap()
    };
    let at = Vec3::new(0.5, 0.1, 0.4);
    let turned = |rotation: Quat| {
        let long = Vec3::new(0.6, 0.02, 0.02);
        World::new(vec![
            Obstacle::cuboid(at, long).placed(Pose::new(at, rotation)),
            Obstacle::cylinder(Vec3::ZERO, 0.02, 0.6)
                .placed(Pose::new(at + Vec3::Y * 0.3, rotation)),
            Obstacle::capsule(Vec3::ZERO, 0.02, 0.6)
                .placed(Pose::new(at - Vec3::Y * 0.3, rotation)),
            Obstacle::from_grid(grid.clone()).placed(Pose::new(at + Vec3::Z * 0.3, rotation)),
        ])
    };
    for norm in [0.9991f32, 1.0009] {
        let off = Quat::from_xyzw(turn.x * norm, turn.y * norm, turn.z * norm, turn.w * norm);
        let (unit, scaled) = (turned(turn), turned(off));
        let mut rng = Rng::new(9);
        for ((_, a), (_, b)) in unit.iter().zip(scaled.iter()) {
            for _ in 0..200 {
                let p = at
                    + Vec3::new(
                        rng.range(-1.0, 1.0),
                        rng.range(-1.0, 1.0),
                        rng.range(-0.5, 0.8),
                    );
                let (da, db) = (a.distance(p).value, b.distance(p).value);
                assert!((da - db).abs() < 2e-5, "{da} and {db} from {p}");
            }
        }
        let q: Vec<f32> = (0..300 * n)
            .map(|k| rng.range(robot.lower()[k % n], robot.upper()[k % n]))
            .collect();
        let weights = CollisionWeights {
            margin: 0.05,
            ..CollisionWeights::default()
        };
        for device in common::devices(&robot) {
            let name = device.name();
            let worlds = device.upload(&[unit.clone(), scaled.clone()]).unwrap();
            let of = |world: usize| {
                device
                    .evaluate(&worlds, &vec![WorldId(world); 300], &q, &weights)
                    .unwrap()
            };
            let (as_unit, as_scaled) = (of(0), of(1));
            let mut near = 0;
            for i in 0..300 {
                let (a, b) = (as_unit.world_clearance[i], as_scaled.world_clearance[i]);
                assert!((a - b).abs() < 2e-5, "{name}: clearances {a} and {b}");
                let (a, b) = (as_unit.cost[i], as_scaled.cost[i]);
                assert!(
                    (a - b).abs() <= 1e-4 * a.abs().max(1.0),
                    "{name}: costs {a} and {b}"
                );
                near += usize::from(as_unit.world_clearance[i] < 0.05);
            }
            assert!(
                near > 30,
                "{name}: {near} of 300 within the margin of an obstacle"
            );
        }
    }
}

/// A device made for a relocked robot with `with_robot` checks collisions as one made for a robot
/// loaded with those values, against worlds uploaded before.
#[test]
fn a_relocked_robot_collides_where_one_loaded_there_does() {
    let panda = |joint1: f32| {
        let mut o = common::panda_options();
        o.lock_joints.insert("panda_joint1".into(), joint1);
        o.default_q.clear();
        Robot::load(common::asset("franka/franka_panda.urdf"), &o).unwrap()
    };
    let robot = panda(0.0);
    let relocked = robot
        .relock(&HashMap::from([("panda_joint1".into(), 0.9)]))
        .unwrap();
    let loaded = panda(0.9);
    // A box beside the arm turned 0.9 rad, clear of it unturned.
    let q = [0.3, 0.0, -2.0, 0.0, 1.8, 0.8];
    let hand = loaded.ee_pose(&q, Hand(0)).position;
    let world = World::new(vec![Obstacle::cuboid(hand, Vec3::splat(0.05))]);
    let w = CollisionWeights {
        world: 10.0,
        self_collision: 10.0,
        margin: 0.02,
        self_margin: 0.01,
    };
    for device in common::devices(&robot) {
        let worlds = device.upload(std::slice::from_ref(&world)).unwrap();
        let unturned = device.evaluate(&worlds, &[WorldId(0)], &q, &w).unwrap();
        assert!(unturned.collision_free(0), "{device:?}: clear before");
        let turned = device.with_robot(&relocked).unwrap();
        let fresh = Device::cpu(&loaded).unwrap();
        let fresh_worlds = fresh.upload(std::slice::from_ref(&world)).unwrap();
        let (a, b) = (
            turned.evaluate(&worlds, &[WorldId(0)], &q, &w).unwrap(),
            fresh
                .evaluate(&fresh_worlds, &[WorldId(0)], &q, &w)
                .unwrap(),
        );
        assert!(!a.collision_free(0), "{device:?}: the box is in the way");
        let close = |x: f32, y: f32| (x - y).abs() <= 1e-4 * (1.0 + y.abs());
        assert!(
            close(a.world_clearance[0], b.world_clearance[0])
                && close(a.self_clearance[0], b.self_clearance[0])
                && close(a.cost[0], b.cost[0]),
            "{device:?}: {a:?} against {b:?}"
        );
        for (ga, gb) in a.gradient.iter().zip(&b.gradient) {
            assert!(
                close(*ga, *gb),
                "{device:?}: {:?} against {:?}",
                a.gradient,
                b.gradient
            );
        }
    }
}

#[test]
fn malformed_batches_are_errors_on_every_device() {
    let robot = common::panda().unwrap();
    let q = robot.default_q().to_vec();
    let scene = vec![World::new(vec![Obstacle::sphere(
        Vec3::new(2.0, 0.0, 0.0),
        0.1,
    )])];
    let none = CollisionWeights::NONE;
    // Held objects whose acceptance would leave collisions unchecked: a size that is no number, a
    // rotation off unit, and shapes no sphere fits inside under a limit of zero.
    let held = |shape: Obstacle, max_overhang| AttachedObject {
        name: "box".into(),
        link: "panda_hand".into(),
        shapes: vec![shape],
        touch_links: vec![],
        spheres: SphereOptions {
            max_overhang,
            ..SphereOptions::default()
        },
        inertial: None,
    };
    let at = Vec3::new(0.0, 0.0, 0.1);
    let off_unit = Obstacle::new(
        Shape::Cylinder {
            radius: 0.03,
            half_height: 0.05,
        },
        Pose::new(at, Quat::from_xyzw(0.0, 0.0, 0.0, 0.95)),
    );
    for (what, object) in [
        (
            "a size that is no number",
            held(Obstacle::cuboid(at, Vec3::new(f32::NAN, 0.02, 0.02)), None),
        ),
        ("a rotation off unit", held(off_unit, None)),
        (
            "a sheet too thin to hold a sphere",
            held(Obstacle::cuboid(at, Vec3::new(0.03, 0.03, 2e-5)), Some(0.0)),
        ),
        (
            "a sheet of no thickness",
            held(Obstacle::cuboid(at, Vec3::new(0.03, 0.03, 0.0)), Some(0.0)),
        ),
        // Accepted, the object's spheres would stand in for that link's, and what the link
        // collides with would go unchecked.
        (
            "a name a link already has",
            AttachedObject {
                name: "panda_link3".into(),
                ..held(Obstacle::cuboid(at, Vec3::splat(0.02)), None)
            },
        ),
    ] {
        let attached = robot.attach(&object).map(|_| ());
        assert!(
            matches!(attached, Err(Error::Input(_))),
            "{what}: {attached:?}"
        );
    }
    for d in common::devices(&robot) {
        let name = d.name();
        let worlds = d.upload(&scene).unwrap();
        let elsewhere = Device::cpu(&robot).unwrap().upload(&scene).unwrap();
        let err = d
            .evaluate(&elsewhere, &[WorldId(0)], &q, &none)
            .unwrap_err();
        assert!(
            matches!(err, Error::Input(_)),
            "{name}: worlds uploaded to another device give {err:?}"
        );
        assert!(
            d.evaluate(&worlds, &[WorldId(0), WorldId(0)], &q, &none)
                .is_err(),
            "{name}: two items, one configuration"
        );
        assert!(
            d.evaluate(&worlds, &[WorldId(0)], &q[..6], &none).is_err(),
            "{name}: configuration missing a joint"
        );
        // A world past the end is refused naming it, one past what 32 bits count too: evaluated,
        // servoed to and as a problem's.
        let state = JointState {
            position: q.clone(),
            ..JointState::new(robot.dof())
        };
        let pose = robot.ee_pose(&q, Hand(0));
        for past in [WorldId(1), WorldId(1 << 32)] {
            let named = |r: Result<(), Error>| {
                let words = format!("references world {}", past.0);
                matches!(r, Err(Error::Input(said)) if said.contains(&words))
            };
            let evaluated = d.evaluate(&worlds, &[WorldId(0), past], &[&q[..], &q].concat(), &none);
            let servoed =
                batchplan::servo(&d, &worlds, past, &state, pose, &ServoOptions::default());
            let solved = batchplan::solve_ik(
                &d,
                &worlds,
                &[IkProblem {
                    world: past,
                    ..IkProblem::new(pose)
                }],
                &IkOptions::default(),
            );
            assert!(named(evaluated.map(|_| ())), "{name}: evaluate in {past}");
            assert!(named(servoed.map(|_| ())), "{name}: servo in {past}");
            assert!(named(solved.map(|_| ())), "{name}: IK in {past}");
        }
        let none_kept = IkOptions {
            kept: 0,
            ..IkOptions::default()
        };
        let reachable = [IkProblem::new(robot.ee_pose(&q, Hand(0)))];
        assert!(
            matches!(
                batchplan::solve_ik(&d, &worlds, &reachable, &none_kept),
                Err(Error::Input(_))
            ),
            "{name}: IK that keeps no seed past its screening"
        );
        let mut unknown = q.clone();
        unknown[0] = f32::NAN;
        assert!(
            matches!(
                d.contacts(&worlds, &[WorldId(0)], &unknown, 0.0, &[]),
                Err(Error::Input(_))
            ),
            "{name}: contacts of a configuration that is not finite"
        );
        assert!(
            matches!(
                d.evaluate(&worlds, &[WorldId(0)], &unknown, &none),
                Err(Error::Input(_))
            ),
            "{name}: a configuration that is not finite"
        );
        // Accepted, a margin that is no number gives a penetrating configuration no cost and no
        // gradient.
        let no_margin = CollisionWeights {
            margin: f32::NAN,
            ..none
        };
        assert!(
            matches!(
                d.evaluate(&worlds, &[WorldId(0)], &q, &no_margin),
                Err(Error::Input(_))
            ),
            "{name}: a margin that is not a number"
        );
        let target = robot.ee_pose(&q, Hand(0));
        assert!(
            batchplan::solve_ik(
                &d,
                &worlds,
                &[IkProblem {
                    world: WorldId(1),
                    ..IkProblem::new(target)
                }],
                &IkOptions::default()
            )
            .is_err(),
            "{name}: IK"
        );
        let problem = PlanProblem {
            world: WorldId(1),
            ..PlanProblem::new(q.clone(), q.clone())
        };
        assert!(
            batchplan::plan(&d, &worlds, &[problem], &PlanOptions::default()).is_err(),
            "{name}: plan"
        );
        // Inputs no device could check consistently are refused before any work.
        let input = |r: Result<_, Error>| matches!(r, Err(Error::Input(_)));
        let mut beyond = q.clone();
        beyond[3] = robot.upper()[3] + 0.5;
        let past_limits = PlanProblem::new(q.clone(), beyond);
        assert!(
            input(
                batchplan::plan(&d, &worlds, &[past_limits], &PlanOptions::default()).map(|_| ())
            ),
            "{name}: goal past limits"
        );
        let skewed = Pose {
            rotation: Quat::from_xyzw(0.0, 0.0, 0.0, 2.0),
            ..target
        };
        let ik = batchplan::solve_ik(
            &d,
            &worlds,
            &[IkProblem::new(skewed)],
            &IkOptions::default(),
        );
        assert!(input(ik.map(|_| ())), "{name}: a non-unit target rotation");
        let rotated = |rotation| {
            Obstacle::new(
                Shape::Cuboid {
                    half_extents: Vec3::ONE,
                },
                Pose::new(Vec3::ZERO, rotation),
            )
        };
        for bad in [
            Obstacle::sphere(Vec3::new(f32::NAN, 0.0, 0.0), 0.1),
            Obstacle::sphere(Vec3::ZERO, -0.1),
            rotated(Quat::from_xyzw(0.0, 0.0, 0.0, 0.5)),
        ] {
            let err = d.upload(&[World::new(vec![bad.clone()])]).map(|_| ());
            assert!(input(err), "{name}: {bad:?} uploaded");
        }
        // Each options struct's `check()` refuses what its call refuses, as the call does.
        let same = |what: &str, checked: Result<(), Error>, called: Result<(), Error>| {
            let (Err(Error::Input(checked)), Err(Error::Input(called))) = (checked, called) else {
                panic!("{name}: {what} were not an input error twice");
            };
            assert_eq!(
                checked, called,
                "{name}: {what}: the check and the call disagree"
            );
        };
        let ik = IkOptions {
            position_tolerance: f32::NAN,
            ..IkOptions::default()
        };
        let called = batchplan::solve_ik(&d, &worlds, &[], &ik).map(|_| ());
        same("IK options", ik.check(), called);
        let plans = PlanOptions {
            control_points: 6,
            ..PlanOptions::default()
        };
        let called = batchplan::plan(&d, &worlds, &[], &plans).map(|_| ());
        same("plan options", plans.check(), called);
        let paths = ToolPathOptions {
            step: 0.0,
            ..ToolPathOptions::default()
        };
        let called = batchplan::follow(&d, &worlds, &[], &paths).map(|_| ());
        same("tool path options", paths.check(), called);
        let joins = JoinOptions {
            resolution: f32::NAN,
        };
        let called = batchplan::join(&d, &worlds, &[], &joins).map(|_| ());
        same("join options", joins.check(), called);
        // Spacings at which an edge, a blend or a turn would be checked without end, or not at
        // all, are refused before any search; the finest spacing taken still plans.
        let mut aside = q.clone();
        aside[0] += 0.5;
        let reach = PlanProblem::new(q.clone(), aside);
        for resolution in [0.0, 1e-30, f32::INFINITY] {
            let mut searched = PlanOptions::default();
            searched.rrt.resolution = resolution;
            let mut shortened = PlanOptions::default();
            shortened.shortcut.resolution = resolution;
            for o in [searched, shortened] {
                let reaching = std::slice::from_ref(&reach);
                let planned = batchplan::plan(&d, &worlds, reaching, &o).map(|_| ());
                assert!(input(planned), "{name}: plan at a spacing of {resolution}");
            }
            let joined = batchplan::join(&d, &worlds, &[], &JoinOptions { resolution });
            assert!(
                input(joined.map(|_| ())),
                "{name}: join at a spacing of {resolution}"
            );
        }
        // A path with more optimizer state than a `u32` indexes is refused before any of it is
        // allocated: a GPU's loop over its samples would never end.
        let dense = PlanOptions {
            seeds: 1,
            samples_per_span: (u32::MAX / 4) as usize,
            ..PlanOptions::default()
        };
        let planned = batchplan::plan(&d, &worlds, std::slice::from_ref(&reach), &dense);
        assert!(
            input(planned.map(|_| ())),
            "{name}: a path of 2^30 samples a span"
        );
        let mut finest = PlanOptions::default();
        (finest.rrt.resolution, finest.shortcut.resolution) = (1e-4, 1e-4);
        let planned = batchplan::plan(&d, &worlds, &[reach], &finest).unwrap();
        assert!(
            planned.at(0).is_ok(),
            "{name}: no path at the finest spacing"
        );
        // Motions that do not meet are not joined into one that jumps.
        let mut other = q.clone();
        other[0] += 0.1;
        // From `a` at rest to `b` at rest, through the configuration between them.
        let motion = |a: &[f32], b: &[f32]| {
            let between: Vec<f32> = a.iter().zip(b).map(|(a, b)| 0.5 * (a + b)).collect();
            [a.repeat(3), between, b.repeat(3)].concat()
        };
        let sequence = |paths: Vec<Vec<f32>>| Sequence {
            world: WorldId(0),
            blends: vec![0.05],
            paths,
            constraints: vec![],
            holding: vec![],
        };
        let o = JoinOptions::default();
        let meeting = sequence(vec![motion(&q, &other), motion(&other, &q)]);
        batchplan::join(&d, &worlds, &[meeting], &o).expect("motions that meet");
        let apart = sequence(vec![motion(&q, &other), motion(&q, &other)]);
        let joined = batchplan::join(&d, &worlds, &[apart], &o);
        assert!(
            input(joined.map(|_| ())),
            "{name}: motions that do not meet"
        );
        // A joint held that the robot lacks.
        let holding = IkProblem {
            hold: vec![robot.dof()],
            ..IkProblem::new(target)
        };
        let ik = batchplan::solve_ik(&d, &worlds, &[holding], &IkOptions::default());
        assert!(
            input(ik.map(|_| ())),
            "{name}: a joint held past the robot's"
        );
        // A start or a goal past what its constraints keep, and a bound below nothing.
        let mut turned = q.clone();
        turned[6] -= 0.5;
        let level = robot.ee_pose(&q, Hand(0));
        let tipped = Pose::new(level.position, level.rotation * Quat::from_rotation_x(0.3));
        let kept = |constraint: HandConstraint| {
            let problem = PlanProblem {
                constraints: vec![constraint],
                ..PlanProblem::new(q.clone(), turned.clone())
            };
            batchplan::plan(&d, &worlds, &[problem], &PlanOptions::default()).map(|_| ())
        };
        let tilt = |pose, tilt| HandConstraint {
            tilt,
            ..HandConstraint::new(Hand(0), pose)
        };
        kept(tilt(level, 0.1)).expect("both ends keep a level hand");
        assert!(
            input(kept(tilt(tipped, 0.1))),
            "{name}: a start that breaks its constraints"
        );
        assert!(input(kept(tilt(level, -0.1))), "{name}: a negative bound");
        // Turns and pulls whose waypoints could not be held.
        let knob = Obstacle::cuboid(Vec3::new(0.5, 0.0, 0.015), Vec3::new(0.045, 0.0125, 0.015));
        let knobs = d.upload(&[World::new(vec![knob])]).unwrap();
        let above = Pose::new(Vec3::new(0.0, 0.0, 0.005), Quat::from_rotation_x(PI));
        let tasks = TaskOptions::default();
        let turn = |angle| Turn::new(q.as_slice(), ObstacleId(0), vec![above], angle);
        batchplan::turn(&d, &knobs, &[turn(FRAC_PI_2)], &tasks).expect("a quarter turn");
        let turned = batchplan::turn(&d, &knobs, &[turn(1e13)], &tasks);
        assert!(input(turned.map(|_| ())), "{name}: a turn of 1e13 rad");
        let mut fine = TaskOptions::default();
        fine.tool_path.precision = 1e-30;
        let aside = Turn {
            screw: Some(Screw::about(Vec3::new(0.54, 0.0, 0.0), Vec3::Z)),
            ..turn(FRAC_PI_2)
        };
        let turned = batchplan::turn(&d, &knobs, &[aside], &fine);
        assert!(
            input(turned.map(|_| ())),
            "{name}: a turn at a precision of 1e-30 m"
        );
        let pull =
            |distance| Pull::new(q.as_slice(), ObstacleId(0), vec![above], Vec3::Z, distance);
        batchplan::pull(&d, &knobs, &[pull(0.05)], &tasks).expect("a pull of 5 cm");
        let far = pull(f32::MAX);
        let pulled = batchplan::pull(&d, &knobs, &[far], &tasks);
        assert!(input(pulled.map(|_| ())), "{name}: a pull of f32::MAX m");
    }
    // A breach of a hand's constraint is read within IK's precision: a hand pinned level turned
    // 5 mrad keeps it, 50 mrad does not.
    let pinned = HandConstraint {
        tilt: 0.0,
        twist: 0.0,
        ..HandConstraint::new(Hand(0), robot.ee_pose(&q, Hand(0)))
    };
    let turned = |by: f32| {
        let mut at = q.clone();
        at[6] -= by;
        at
    };
    assert_eq!(robot.breach(&[pinned], &turned(0.005)).unwrap(), None);
    assert!(robot.breach(&[pinned], &turned(0.05)).unwrap().is_some());
    // Held objects: a problem a regrouped batch names as the caller numbered it; a hold in a hand
    // other than the one the worlds' touches were resolved for; and one that moves a joint carrying
    // the hand, which the calls that hold it solve some steps without.
    let ball = |hand: usize| Held {
        parts: vec![],
        carries: vec![],
        touch_links: vec![],
        also: vec![],
        locked: HashMap::new(),
        spheres: SphereOptions::default(),
        hand: Hand(hand),
        object: Obstacle::sphere(Vec3::ZERO, 0.02),
        grasp: Pose::new(Vec3::new(0.0, 0.0, -0.05), Quat::IDENTITY),
        payload: None,
    };
    let cpu = Device::cpu(&robot).unwrap();
    let worlds = cpu.upload(&scene).unwrap();
    let target = robot.ee_pose(&q, Hand(0));
    let ik = [
        IkProblem {
            holding: vec![ball(0)],
            ..IkProblem::new(target)
        },
        IkProblem::new(target),
        IkProblem {
            world: WorldId(7),
            ..IkProblem::new(target)
        },
    ];
    let err = batchplan::solve_ik(&cpu, &worlds, &ik, &IkOptions::default()).unwrap_err();
    assert!(err.to_string().contains("IK problem 2"), "{err}");
    let two_hands = RobotOptions {
        ee_links: vec!["panda_hand".into(), "panda_link4".into()],
        ..common::panda_options()
    };
    let two = Robot::load(common::asset("franka/franka_panda.urdf"), &two_hands).unwrap();
    let both = Device::cpu(&two).unwrap();
    let mut resting = scene[0].clone();
    resting[ObstacleId(0)].touch.push(Touch::held(Hand(0)));
    let touching = both.upload(&[resting]).unwrap();
    let at = two.default_q().to_vec();
    let other_hand = PlanProblem {
        holding: vec![ball(1)],
        ..PlanProblem::new(at.clone(), at)
    };
    let planned = batchplan::plan(&both, &touching, &[other_hand], &PlanOptions::default());
    assert!(
        matches!(planned, Err(Error::Input(_))),
        "a hold in the other hand"
    );
    let mut options = common::panda_options();
    options.lock_joints.insert("panda_joint1".into(), 0.0);
    options.default_q.remove("panda_joint1");
    let torso = Robot::load(common::asset("franka/franka_panda.urdf"), &options).unwrap();
    let carried = Device::cpu(&torso).unwrap();
    let at = torso.default_q().to_vec();
    let turning = PlanProblem {
        holding: vec![Held {
            locked: [("panda_joint1".to_string(), 0.8)].into(),
            ..ball(0)
        }],
        ..PlanProblem::new(at.clone(), at)
    };
    let worlds = carried.upload(&[World::default()]).unwrap();
    let planned = batchplan::plan(&carried, &worlds, &[turning], &PlanOptions::default());
    assert!(
        matches!(planned, Err(Error::Input(_))),
        "a hold that turns the hand's joint"
    );
    // A continuous joint at infinity: its range has no limits, so only finiteness rules it out.
    let turntable = Robot::from_urdf(common::TURNTABLE, &RobotOptions::default()).unwrap();
    let spinning = Device::cpu(&turntable).unwrap();
    let worlds = spinning.upload(&[World::default()]).unwrap();
    let infinite = PlanProblem::new(vec![f32::INFINITY, 0.0], vec![0.0, 0.0]);
    let planned = batchplan::plan(&spinning, &worlds, &[infinite], &PlanOptions::default());
    assert!(
        matches!(planned, Err(Error::Input(_))),
        "a continuous joint at infinity"
    );
    // A place on a device that already holds its object, and places of an object whose size is
    // no number, which no two copies of compare equal to group by.
    let worlds = cpu.upload(&scene).unwrap();
    let holder = cpu
        .with_robot(&robot.attach(&ball(0).attachment(&robot).unwrap()).unwrap())
        .unwrap();
    let place = |held: Held| Place::new(q.as_slice(), held, vec![Pose::IDENTITY]);
    let tasks = TaskOptions::default();
    let placed = batchplan::place(&holder, &worlds, &[place(ball(0))], &tasks);
    assert!(
        matches!(placed, Err(Error::Input(_))),
        "a place of what the device holds"
    );
    let sizeless = Held {
        object: Obstacle::sphere(Vec3::ZERO, f32::NAN),
        ..ball(0)
    };
    let twice = [place(sizeless.clone()), place(sizeless)];
    let placed = batchplan::place(&cpu, &worlds, &twice, &tasks);
    assert!(
        matches!(placed, Err(Error::Input(_))),
        "places of an object of no size"
    );
    // Normals off unit, which `rests_on` and `grasps_on` refuse alike: at 0.4 of unit a table
    // would hold nothing up and say nothing; and rests on spots so close there are too many.
    let mut flat = Surface::default();
    for k in 0..400 {
        flat.points
            .push(Vec3::new((k % 20) as f32, (k / 20) as f32, 0.0) * 0.005);
        flat.normals.push(Vec3::Z * 0.4);
    }
    let boxed = [RestProblem::new(
        Obstacle::cuboid(Vec3::ZERO, Vec3::splat(0.02)),
        0,
    )];
    let rests = |s: &Surface, o: &RestOptions| {
        batchplan::rests_on(&cpu, &boxed, std::slice::from_ref(s), o).map(|_| ())
    };
    assert!(matches!(
        rests(&flat, &RestOptions::default()),
        Err(Error::Input(_))
    ));
    let gripper = robot
        .gripper(Hand(0), &GripperCalibration::new(0.08, 0.0, HashMap::new()))
        .unwrap();
    let grasped = batchplan::grasps_on(
        &cpu,
        &gripper,
        std::slice::from_ref(&flat),
        &SurfaceGraspOptions::default(),
    );
    assert!(
        matches!(grasped, Err(Error::Input(_))),
        "grasps on normals off unit"
    );
    flat.normals.fill(Vec3::Z);
    rests(&flat, &RestOptions::default()).expect("rests on unit normals");
    let crowded = RestOptions {
        spacing: 1e-6,
        ..RestOptions::default()
    };
    assert!(
        matches!(rests(&flat, &crowded), Err(Error::Input(_))),
        "spots a micrometer apart"
    );
}

/// A batch of more items than the kernels' 32-bit indices count is refused before anything is
/// allocated for it: IK's problems times their seeds, a plan's problems times their optimization
/// seeds, and its pose goals times the seeds their IK may come to try, sixteen times
/// `goal_ik`'s. Each is a batch with one problem and not with two.
#[test]
fn a_batch_past_what_32_bits_count_is_refused_before_it_is_allocated() {
    let robot = common::panda().unwrap();
    let q = robot.default_q().to_vec();
    let refused = |name: &str, err: Error| {
        assert!(matches!(&err, Error::Input(_)), "{name}: {err}");
    };
    for d in common::devices(&robot) {
        let name = d.name();
        let worlds = d.upload(&[World::default()]).unwrap();
        let half = IkOptions {
            seeds: 1 << 31,
            ..IkOptions::default()
        };
        half.check().expect("2^31 seeds of one problem are a batch");
        let problem = IkProblem::new(robot.ee_pose(&q, Hand(0)));
        let two = [problem.clone(), problem];
        let err = batchplan::solve_ik(&d, &worlds, &two, &half).unwrap_err();
        refused(&name, err);

        let half = PlanOptions {
            seeds: 1 << 31,
            ..PlanOptions::default()
        };
        half.check()
            .expect("2^31 optimization seeds of one problem are a batch");
        let problem = PlanProblem::new(q.clone(), q.clone());
        let two = [problem.clone(), problem];
        let err = batchplan::plan(&d, &worlds, &two, &half).unwrap_err();
        refused(&name, err);

        let base = PlanOptions::default();
        let posed = PlanOptions {
            goal_ik: IkOptions {
                seeds: (1 << 28) - 1,
                ..base.goal_ik
            },
            ..base
        };
        posed
            .check()
            .expect("sixteen times 2^28 - 1 seeds of one pose goal are a batch");
        let reach = PlanProblem::new(
            q.clone(),
            Goal::Poses(vec![Some(robot.ee_pose(&q, Hand(0)))]),
        );
        let err = batchplan::plan(&d, &worlds, &[reach.clone(), reach], &posed).unwrap_err();
        refused(&name, err);
    }
}

#[test]
fn clearances_are_exact_up_to_the_margins() {
    exact_up_to_the_margins(&common::panda().unwrap(), /* self_counted */ true);
}

/// A self-collision buffer may narrow a link's spheres for the robot's own checks. The world's
/// checks still measure each sphere whole, and rule a link out by a bounding sphere that holds
/// them whole: with every link's buffer as narrow as a model may make it, no close obstacle is
/// skipped, on any device.
#[test]
fn links_with_narrowed_self_buffers_keep_their_world_clearances() {
    let mut model = common::panda_options().collision_model.unwrap();
    let mut narrowed = 0;
    for (link, spheres) in &model.spheres {
        let smallest = spheres.iter().map(|s| s[3]).fold(f32::INFINITY, f32::min);
        if smallest.is_finite() {
            let buffer = -0.9 * smallest;
            model.self_collision_buffer.insert(link.clone(), buffer);
            narrowed += 1;
        }
    }
    assert!(narrowed > 5, "only {narrowed} links have spheres to narrow");
    let options = RobotOptions {
        collision_model: Some(model),
        ..common::panda_options()
    };
    let robot = Robot::load(common::asset("franka/franka_panda.urdf"), &options).unwrap();
    // Narrowed so, few of the robot's own links come close: only the world's are counted.
    exact_up_to_the_margins(&robot, /* self_counted */ false);
}

fn exact_up_to_the_margins(robot: &Robot, self_counted: bool) {
    let (n, items) = (robot.dof(), 4000);
    let mut rng = Rng::new(5);
    let q: Vec<f32> = (0..items * n)
        .map(|i| rng.range(robot.lower()[i % n], robot.upper()[i % n]))
        .collect();
    let item_world = vec![WorldId(0); items];
    let scene = [common::tabletop(&mut Rng::new(4))];
    let margin = 0.05;
    let near = CollisionWeights {
        world: 1.0,
        self_collision: 1.0,
        margin,
        self_margin: margin,
    };
    // Margins wider than the robot leave nothing far enough apart to skip.
    let everything = CollisionWeights {
        margin: 10.0,
        self_margin: 10.0,
        ..CollisionWeights::NONE
    };
    for d in common::devices(robot) {
        let worlds = d.upload(&scene).unwrap();
        let exact = d.evaluate(&worlds, &item_world, &q, &everything).unwrap();
        let gated = d.evaluate(&worlds, &item_world, &q, &near).unwrap();
        let kinds = [
            ("world", exact.world_clearance, gated.world_clearance),
            ("self", exact.self_clearance, gated.self_clearance),
        ];
        for (kind, exact, gated) in kinds {
            let (mut close, mut bounded) = (0, 0);
            for (&e, &g) in exact.iter().zip(&gated) {
                if e <= margin {
                    assert_eq!(g, e, "{}: a close {kind} pair was skipped", d.name());
                    close += 1;
                } else {
                    assert!(
                        g > margin && g <= e + 1e-5,
                        "{}: {kind} {g} does not bound {e}",
                        d.name()
                    );
                    bounded += usize::from(g < e);
                }
            }
            assert!(
                (kind == "self" && !self_counted) || (close > 100 && bounded > 20),
                "{}: {kind}: {close} close, {bounded} bounded",
                d.name()
            );
        }
    }
}

/// Obstacles of no size, which a world accepts: a panel of no thickness, a rod and a point (a box
/// with one, two and three half extents of nothing), a ball of no radius, a cylinder of no radius
/// (a line) and of no height (a disc), and capsules of no radius (a line) and of no length (a
/// ball), all turned. Each is measured as its closed form says, from the moving links' spheres
/// placed by their links' poses, by the CPU's scalar check, by its lanes (the clearances IK
/// reports, which come from the eight-at-a-time check) and by every device's; and a search does
/// not pass through a panel of no thickness standing across the hand's way.
#[test]
fn obstacles_of_no_size_are_measured_and_kept_out_of_on_every_device() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let turn = Quat::from_rotation_z(0.5) * Quat::from_rotation_x(0.3);
    let at = Vec3::new(0.45, 0.1, 0.45);
    let boxed =
        |half: Vec3| Obstacle::new(Shape::Cuboid { half_extents: half }, Pose::new(at, turn));
    let cylinder = |radius, half_height| {
        Obstacle::new(
            Shape::Cylinder {
                radius,
                half_height,
            },
            Pose::new(at, turn),
        )
    };
    let capsule = |radius, half_length| {
        Obstacle::new(
            Shape::Capsule {
                radius,
                half_length,
            },
            Pose::new(at, turn),
        )
    };
    // Each shape, and the distance from a point in its own frame to it.
    type Measure = fn(Vec3) -> f32;
    let (panel, rod) = (Vec3::new(0.15, 0.12, 0.0), Vec3::new(0.15, 0.0, 0.0));
    let shapes: [(&str, Obstacle, Measure); 8] = [
        ("a panel", boxed(panel), |l| {
            l.distance(l.clamp(-Vec3::new(0.15, 0.12, 0.0), Vec3::new(0.15, 0.12, 0.0)))
        }),
        ("a rod", boxed(rod), |l| {
            l.distance(l.clamp(-Vec3::new(0.15, 0.0, 0.0), Vec3::new(0.15, 0.0, 0.0)))
        }),
        ("a point", boxed(Vec3::ZERO), |l| l.length()),
        ("a ball of no radius", Obstacle::sphere(at, 0.0), |l| {
            l.length()
        }),
        ("a line", cylinder(0.0, 0.15), |l| {
            l.distance(Vec3::Z * l.z.clamp(-0.15, 0.15))
        }),
        ("a disc", cylinder(0.12, 0.0), |l| {
            let across = l.truncate().length();
            (across - across.min(0.12)).hypot(l.z)
        }),
        ("a capsule of no radius", capsule(0.0, 0.15), |l| {
            l.distance(Vec3::Z * l.z.clamp(-0.15, 0.15))
        }),
        ("a capsule of no length", capsule(0.08, 0.0), |l| {
            l.length() - 0.08
        }),
    ];
    // The moving links' spheres, placed: links no joint moves are not checked against the world.
    let model = robot.collision_model().clone();
    let (rest, bent) = (robot.default_q().to_vec(), vec![0.3; n]);
    let moving: Vec<(&String, &Vec<[f32; 4]>)> = (model.spheres.iter())
        .filter(|(link, spheres)| {
            let pose = |q: &[f32]| robot.link_pose(q, link).expect("a link of the robot");
            !spheres.is_empty() && pose(&rest) != pose(&bent)
        })
        .collect();
    assert!(moving.len() > 5, "{} moving links", moving.len());
    let clearance = |q: &[f32], measure: Measure| {
        let mut least = f32::INFINITY;
        for (link, spheres) in &moving {
            let pose = robot.link_pose(q, link).expect("a link of the robot");
            for s in spheres.iter() {
                let center = pose.position + pose.rotation * Vec3::new(s[0], s[1], s[2]);
                least = least.min(measure(turn.inverse() * (center - at)) - s[3]);
            }
        }
        least
    };
    // Configurations near each shape, some of them through it: 160 within 10 cm, 40 colliding.
    let mut rng = Rng::new(17);
    let (mut item_world, mut q, mut expected) = (vec![], vec![], vec![]);
    for (w, (name, _, measure)) in shapes.iter().enumerate() {
        let (mut near, mut through) = (0, 0);
        let mut tried = 0;
        while near < 160 || through < 40 {
            tried += 1;
            assert!(tried < 200_000, "{name}: {near} near and {through} through");
            let at: Vec<f32> = (0..n)
                .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
                .collect();
            let c = clearance(&at, *measure);
            if c >= 0.1 || (c >= 0.0 && near >= 160) || (c < 0.0 && through >= 40) {
                continue;
            }
            near += usize::from(c >= 0.0);
            through += usize::from(c < 0.0);
            item_world.push(WorldId(w));
            q.extend(at);
            expected.push(c);
        }
    }
    let scene: Vec<World> = shapes
        .iter()
        .map(|(_, o, _)| World::new(vec![o.clone()]))
        .collect();
    let everything = CollisionWeights {
        margin: 10.0,
        self_margin: 10.0,
        ..CollisionWeights::NONE
    };
    let unmoved = IkOptions {
        seeds: 1,
        kept: 1,
        iterations: 0,
        screening: 0,
        ..IkOptions::default()
    };
    let seeded: Vec<IkProblem> = (q.chunks(n).zip(&item_world))
        .map(|(at, &w)| IkProblem {
            seed: Some(at.to_vec()),
            world: w,
            ..IkProblem::new(robot.ee_pose(at, Hand(0)))
        })
        .collect();
    for d in common::devices(&robot) {
        let name = d.name();
        let worlds = d.upload(&scene).unwrap();
        let exact = d.evaluate(&worlds, &item_world, &q, &everything).unwrap();
        let checked = d
            .evaluate(&worlds, &item_world, &q, &CollisionWeights::NONE)
            .unwrap();
        let ik = batchplan::solve_ik(&d, &worlds, &seeded, &unmoved).unwrap();
        assert_eq!(
            configurations(&ik),
            q,
            "{name}: IK left its seeds where they start"
        );
        for (i, &c) in expected.iter().enumerate() {
            let shape = shapes[item_world[i].0].0;
            let measured = exact.world_clearance[i];
            assert!(
                (measured - c).abs() < 2e-5,
                "{name}: {shape}: item {i} measured {measured} m from it, {c} m by its closed form"
            );
            // One seed each: problem `i`'s is item `i`.
            let lanes = ik.seeds(i).next().unwrap().world_clearance;
            let scalar = checked.world_clearance[i];
            assert!(
                (scalar - lanes).abs() < 2e-5 && (scalar < 0.0) == (c < 0.0),
                "{name}: {shape}: item {i} {scalar} m checked, {lanes} m by IK, {c} m by its \
                 closed form"
            );
        }
    }

    // A panel of no thickness standing across the hand's way as the first joint turns.
    let start = robot.default_q().to_vec();
    let mut goal = start.clone();
    goal[0] += 1.2;
    let across = Quat::from_rotation_z(0.6);
    let wall = Obstacle::new(
        Shape::Cuboid {
            half_extents: Vec3::new(0.14, 0.0, 0.12),
        },
        Pose::new(across * Vec3::new(0.32, 0.0, 0.45), across),
    );
    let walled = [World::new(vec![wall])];
    let cpu = Device::cpu(&robot).unwrap();
    let on_cpu = cpu.upload(&walled).unwrap();
    let (from, to) = (&start, &goal);
    let line: Vec<f32> = (0..=100)
        .flat_map(|k| {
            let t = k as f32 / 100.0;
            (0..n).map(move |j| from[j] + t * (to[j] - from[j]))
        })
        .collect();
    let met = cpu
        .evaluate(&on_cpu, &[WorldId(0); 101], &line, &CollisionWeights::NONE)
        .unwrap();
    assert!(
        (0..101).any(|i| !met.collision_free(i)),
        "the straight line goes through the panel"
    );
    for d in common::devices(&robot) {
        let name = d.name();
        let worlds = d.upload(&walled).unwrap();
        let problem = PlanProblem::new(start.clone(), goal.clone());
        let result = batchplan::plan(&d, &worlds, &[problem], &PlanOptions::default()).unwrap();
        let path = result
            .at(0)
            .unwrap_or_else(|why| panic!("{name}: {why}"))
            .path;
        let samples = Trajectory::try_new(&robot, path, 1.0)
            .unwrap()
            .sample(1000.0)
            .unwrap()
            .positions;
        let items = vec![WorldId(0); samples.len() / n];
        let e = cpu
            .evaluate(&on_cpu, &items, &samples, &CollisionWeights::NONE)
            .unwrap();
        let deepest = e
            .world_clearance
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        assert!(
            deepest > -1e-3,
            "{name}: the path goes {deepest} m into the panel"
        );
    }
}

#[test]
fn contacts_measure_a_rotated_grid_as_clearance_does() {
    let robot = common::panda().unwrap();
    let mut rng = Rng::new(17);
    let q: Vec<f32> = (0..128 * robot.dof())
        .map(|i| {
            rng.range(
                robot.lower()[i % robot.dof()],
                robot.upper()[i % robot.dof()],
            )
        })
        .collect();
    let distances: Vec<f32> = (0..11 * 9 * 7)
        .map(|i| {
            let p = Vec3::new((i % 11) as f32, (i / 11 % 9) as f32, (i / 99) as f32);
            (p * 0.05 - Vec3::new(0.25, 0.2, 0.15)).dot(Vec3::new(0.2, 0.3, -0.1)) - 0.05
        })
        .collect();
    let grid =
        SdfGrid::try_new([11, 9, 7], 0.05, Vec3::new(-0.25, -0.2, -0.15), &distances).unwrap();
    let scenes = [
        Quat::IDENTITY,
        Quat::from_rotation_y(0.37) * Quat::from_rotation_z(-0.51),
    ]
    .map(|rotation| {
        World::new(vec![
            Obstacle::from_grid(grid.clone())
                .placed(Pose::new(Vec3::new(0.35, 0.0, 0.35), rotation)),
        ])
    });
    let everything = CollisionWeights {
        margin: 10.0,
        ..CollisionWeights::NONE
    };
    let cpu = Device::cpu(&robot).unwrap();
    let worlds = cpu.upload(&scenes).unwrap();
    let expected: Vec<Vec<f32>> = (0..2)
        .map(|world| {
            cpu.evaluate(&worlds, &vec![WorldId(world); 128], &q, &everything)
                .unwrap()
                .world_clearance
        })
        .collect();
    assert!(
        expected[0]
            .iter()
            .zip(&expected[1])
            .filter(|(a, b)| a != b)
            .count()
            > 100,
        "the grid's rotation must change the distances being checked"
    );
    for device in common::devices(&robot) {
        let worlds = device.upload(&scenes).unwrap();
        for (world, expected) in expected.iter().enumerate() {
            let found = device
                .contacts(&worlds, &vec![WorldId(world); 128], &q, 2.0, &[])
                .unwrap();
            for (contacts, &distance) in found.iter().zip(expected) {
                let nearest = contacts.iter().find_map(|contact| match contact {
                    batchplan::Contact::World {
                        against: WorldPart::Obstacle(ObstacleId(0)),
                        distance,
                        ..
                    } => Some(*distance),
                    batchplan::Contact::World { .. } | batchplan::Contact::SelfCollision { .. } => {
                        None
                    }
                });
                assert!(
                    distance < 2.0,
                    "every configuration must exercise the grid contact"
                );
                assert_eq!(nearest, Some(distance), "{}: world {world}", device.name());
            }
        }
    }
}

#[test]
fn contacts_name_what_each_clearance_measures() {
    let robot = common::panda().unwrap();
    let (n, items) = (robot.dof(), 2000);
    let mut rng = Rng::new(6);
    let q: Vec<f32> = (0..items * n)
        .map(|i| rng.range(robot.lower()[i % n], robot.upper()[i % n]))
        .collect();
    let item_world = vec![WorldId(0); items];
    let scene = common::tabletop(&mut Rng::new(4));
    // The table may touch every link: it names no contact.
    let mut touching = scene.clone();
    let links: Vec<String> = robot.collision_model().spheres.keys().cloned().collect();
    touching[ObstacleId(0)]
        .touch
        .push(batchplan::Touch::new(links));
    // A table the base stands in, which no joint moves it out of: not a contact either.
    let mounted = World::new(vec![Obstacle::cuboid(
        Vec3::new(0.0, 0.0, -0.47),
        Vec3::new(0.3, 0.3, 0.5),
    )]);
    let scenes = [scene, touching, mounted];
    let everything = CollisionWeights {
        margin: 10.0,
        self_margin: 10.0,
        ..CollisionWeights::NONE
    };
    let within = 0.05;
    let cpu = Device::cpu(&robot).unwrap();
    let cpu_worlds = cpu.upload(&scenes).unwrap();
    let mut listed = None;
    for d in common::devices(&robot) {
        let worlds = d.upload(&scenes).unwrap();
        let contacts = d.contacts(&worlds, &item_world, &q, within, &[]).unwrap();
        let on_mount = vec![WorldId(2); items];
        let mounted = d.contacts(&worlds, &on_mount, &q, within, &[]).unwrap();
        let exact = cpu
            .evaluate(&cpu_worlds, &item_world, &q, &everything)
            .unwrap();
        let exact_mounted = cpu
            .evaluate(&cpu_worlds, &on_mount, &q, &everything)
            .unwrap();
        for (found, exact) in mounted.iter().zip(&exact_mounted.world_clearance) {
            let nearest = found
                .iter()
                .find(|c| matches!(c, batchplan::Contact::World { .. }))
                .map(batchplan::Contact::distance);
            assert_eq!(nearest, (*exact < within).then_some(*exact), "{}", d.name());
        }
        let (mut world, mut own) = (0, 0);
        for (item, found) in contacts.iter().enumerate() {
            assert!(
                found.windows(2).all(|w| w[0].distance() <= w[1].distance()),
                "{}: nearest first",
                d.name()
            );
            let nearest = |self_collision: bool| {
                found
                    .iter()
                    .filter(|c| {
                        matches!(c, batchplan::Contact::SelfCollision { .. }) == self_collision
                    })
                    .map(batchplan::Contact::distance)
                    .next()
            };
            let expected = |clearance: f32| (clearance < within).then_some(clearance);
            assert_eq!(
                nearest(false),
                expected(exact.world_clearance[item]),
                "{}: item {item}",
                d.name()
            );
            assert_eq!(
                nearest(true),
                expected(exact.self_clearance[item]),
                "{}: item {item}",
                d.name()
            );
            world += usize::from(exact.world_clearance[item] < 0.0);
            own += usize::from(exact.self_clearance[item] < 0.0);
        }
        assert!(
            world > 50 && own > 50,
            "{world} in the world, {own} in themselves"
        );
        // Allowed to touch the table, the links name only the boxes.
        let touching = d
            .contacts(&worlds, &vec![WorldId(1); items], &q, within, &[])
            .unwrap();
        let on_table = touching.iter().flatten().any(|c| {
            matches!(
                c,
                batchplan::Contact::World {
                    against: WorldPart::Obstacle(ObstacleId(0)),
                    ..
                }
            )
        });
        assert!(!on_table, "{}: a touch is a contact", d.name());
        let named_table = contacts.iter().flatten().any(|c| {
            matches!(
                c,
                batchplan::Contact::World {
                    against: WorldPart::Obstacle(ObstacleId(0)),
                    ..
                }
            )
        });
        assert!(named_table, "the table is near");
        match &listed {
            None => listed = Some(contacts),
            Some(first) => assert_eq!(*first, contacts, "{} lists other contacts", d.name()),
        }
    }
}

#[test]
fn warming_up_builds_what_first_calls_would_and_changes_no_result() {
    let robot = common::panda().unwrap();
    let (scene, problems) = common::blocked_reaches(&robot);
    let problems = &problems[..4];
    let o = PlanOptions {
        seeds: 2,
        ..PlanOptions::default()
    };
    let goals: Vec<IkProblem> = problems
        .iter()
        .map(|p| IkProblem {
            world: p.world,
            ..IkProblem::new(robot.ee_pose(p.goal.joints().unwrap(), Hand(0)))
        })
        .collect();
    let run = |d: &Device| {
        let worlds = d.upload(&scene).unwrap();
        let plans = batchplan::plan(d, &worlds, problems, &o).unwrap();
        let ik = batchplan::solve_ik(d, &worlds, &goals, &IkOptions::default()).unwrap();
        let seeds = (0..problems.len()).flat_map(|p| plans.seeds(p));
        let paths: Vec<_> = seeds.map(|seed| (seed.path.to_vec(), seed.valid)).collect();
        (paths, configurations(&ik))
    };
    let mut fresh = common::devices(&robot);
    for (cold, warm) in fresh.drain(..).zip(common::devices(&robot)) {
        warm.warmup().unwrap();
        warm.with_robot(&robot).unwrap().warmup().unwrap();
        assert_eq!(run(&cold), run(&warm), "{}", warm.name());
    }
}

#[test]
fn ik_reports_the_clearances_evaluate_finds() {
    let robot = common::panda().unwrap();
    let scene = [common::tabletop(&mut Rng::new(4))];
    let mut rng = Rng::new(9);
    let problems: Vec<IkProblem> = (0..48)
        .map(|_| IkProblem::new(common::grasp_target(&scene[0], &mut rng)))
        .collect();
    let unpushed = IkOptions {
        collision_step: 0.0,
        ..IkOptions::default()
    };
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        // With the push and without it, which finds the clearances once at the end; a few
        // problems after a call that pushed, whose buffers a GPU uses again, and many.
        for (o, count) in [
            (IkOptions::default(), 16),
            (unpushed, 16),
            (unpushed, 48),
            (IkOptions::default(), 48),
        ] {
            let ik = batchplan::solve_ik(&d, &worlds, &problems[..count], &o).unwrap();
            let q = configurations(&ik);
            let items = q.len() / robot.dof();
            let e = d
                .evaluate(
                    &worlds,
                    &vec![WorldId(0); items],
                    &q,
                    &CollisionWeights::NONE,
                )
                .unwrap();
            let (world, own): (Vec<f32>, Vec<f32>) = every_seed(&ik)
                .map(|seed| (seed.world_clearance, seed.self_clearance))
                .unzip();
            let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-6);
            let call = format!("{}, {count} problems, step {}", d.name(), o.collision_step);
            assert!(close(&world, &e.world_clearance), "{call}: world clearance");
            assert!(close(&own, &e.self_clearance), "{call}: self clearance");
            assert!(
                !close(&world, &own),
                "world and self clearance should differ"
            );
        }
    }
}

#[test]
fn evaluation_does_not_depend_on_the_batch() {
    // Small batches split each configuration's collision work across several GPU invocations
    // (up to 4,096 configurations), large ones give it one; the results must agree: the
    // clearances to the bit, each the least of the same distances, and the cost and gradient,
    // whose parts the invocations add in another order, within 1e-4. On the Panda and on two
    // Pandas, past 64 link pairs, whose frames a GPU stores; weighted and with no weights.
    let scene = [common::tabletop(&mut Rng::new(4))];
    let weighted = CollisionWeights {
        world: 1.0,
        self_collision: 1.0,
        margin: 0.05,
        self_margin: 0.02,
    };
    let few = 4096;
    for robot in [common::panda().unwrap(), common::two_pandas().unwrap()] {
        let n = robot.dof();
        let mut rng = Rng::new(13);
        let q: Vec<f32> = (0..40_000 * n)
            .map(|i| rng.range(robot.lower()[i % n], robot.upper()[i % n]))
            .collect();
        for d in common::devices(&robot) {
            let worlds = d.upload(&scene).unwrap();
            for w in [weighted, CollisionWeights::NONE] {
                let call = format!("{}, {}, {w:?}", robot.name(), d.name());
                let alone = d
                    .evaluate(&worlds, &vec![WorldId(0); few], &q[..few * n], &w)
                    .unwrap();
                let batched = d
                    .evaluate(&worlds, &vec![WorldId(0); q.len() / n], &q, &w)
                    .unwrap();
                // A pair of links whose bounds are farther apart than the gate reports that gap:
                // a self-clearance below it is a pair of spheres'.
                let gate = w.self_margin;
                let spheres = alone.self_clearance.iter().filter(|&&s| s < gate).count();
                assert!(spheres > 200, "{call}: only {spheres} pairs of spheres");
                assert!(
                    w.world == 0.0 || alone.cost.iter().filter(|&&c| c > 0.0).count() > 10,
                    "{call}: too few configurations carry cost"
                );
                let clearances = [
                    (&alone.world_clearance, &batched.world_clearance, "world"),
                    (&alone.self_clearance, &batched.self_clearance, "self"),
                ];
                for (a, b, kind) in clearances {
                    let pairs = a.iter().zip(&b[..few]);
                    let differ = pairs.filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    assert_eq!(differ, 0, "{call}: {kind} clearances of {few} differ");
                }
                let close = |a: &[f32], b: &[f32]| {
                    a.iter()
                        .zip(b)
                        .all(|(x, y)| (x - y).abs() <= 1e-4 * x.abs().max(1.0))
                };
                assert!(close(&alone.cost, &batched.cost[..few]), "{call}: cost");
                assert!(
                    close(&alone.gradient, &batched.gradient[..few * n]),
                    "{call}: gradient"
                );
                // The CPU checks a batch this small on the calling thread, a larger one on its
                // pool: the same code, so the same bits.
                if d.name().starts_with("cpu") {
                    for k in 1..=130 {
                        let small = d
                            .evaluate(&worlds, &vec![WorldId(0); k], &q[..k * n], &w)
                            .unwrap();
                        assert!(
                            small.world_clearance == batched.world_clearance[..k]
                                && small.self_clearance == batched.self_clearance[..k]
                                && small.cost == batched.cost[..k]
                                && small.gradient == batched.gradient[..k * n],
                            "{call}: {k} configurations differ from the same in a large batch"
                        );
                    }
                }
            }
        }
    }
}

/// An IK step moves a seed by more than a few of an `f32`'s steps or not at all, on either device:
/// one that would move no joint by more than 1e-6 rad is not taken, so a seed that comes to rest
/// stays exactly there (and the CPU skips its remaining steps).
#[test]
fn ik_steps_move_a_seed_or_leave_it_at_rest() {
    let robot = common::panda().unwrap();
    let scene = [common::tabletop(&mut Rng::new(4))];
    let mut rng = Rng::new(9);
    let problems: Vec<IkProblem> = (0..8)
        .map(|_| IkProblem::new(common::grasp_target(&scene[0], &mut rng)))
        .collect();
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        // Every seed takes every step: none is left behind after a screening.
        let after = |iterations: u32| {
            let o = IkOptions {
                iterations,
                screening: 0,
                ..IkOptions::default()
            };
            batchplan::solve_ik(&d, &worlds, &problems, &o).unwrap()
        };
        let (mut rested, mut moved) = (0, 0);
        for steps in [10, 30, 60] {
            let (before, one_more) = (after(steps), after(steps + 1));
            let seeds = every_seed(&before).zip(every_seed(&one_more));
            for (seed, (a, b)) in seeds.enumerate() {
                let step =
                    a.q.iter()
                        .zip(b.q)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                assert!(
                    step == 0.0 || step > 1e-6,
                    "{}: step {} moves seed {seed} by {step} rad",
                    d.name(),
                    steps + 1
                );
                rested += usize::from(step == 0.0);
                moved += usize::from(step > 0.0);
            }
        }
        // A seed the CPU stopped stepping is one a further step leaves exactly where it is: solved
        // again from there, it comes back bit for bit. (On the CPU alone: a GPU batch of another
        // size can take another lane variant, which rounds differently.)
        if d.name().starts_with("cpu") {
            let (ended, one_more) = (after(60), after(61));
            let mut again = 0;
            for (p, problem) in problems.iter().enumerate() {
                let seeds = ended.seeds(p).zip(one_more.seeds(p));
                for (seed, (a, b)) in seeds.enumerate() {
                    if a.q != b.q {
                        continue;
                    }
                    let from = IkProblem {
                        seed: Some(a.q.to_vec()),
                        ..problem.clone()
                    };
                    let one = IkOptions {
                        seeds: 1,
                        iterations: 1,
                        ..IkOptions::default()
                    };
                    let stepped = batchplan::solve_ik(&d, &worlds, &[from], &one).unwrap();
                    assert_eq!(
                        stepped.seeds(0).next().unwrap().q,
                        a.q,
                        "a step moves seed {seed} of problem {p}, which the CPU stopped"
                    );
                    again += 1;
                }
            }
            assert!(again > 100, "only {again} seeds at rest after 60 steps");
        }
        assert!(
            rested > 100 && moved > 100,
            "{}: {rested} steps left a seed at rest, {moved} moved one",
            d.name()
        );
    }
}

/// Past the screening only each problem's nearest seeds go on: the others stay as the screening
/// left them, those that go on were the nearest then, and what every seed taking every step
/// solves is still solved. Without the push away from collisions the seeds that go on are the
/// nearest by their errors alone, in collision or not.
#[test]
fn ik_refines_the_seeds_nearest_after_the_screening() {
    refines_the_nearest(IkOptions::default());
    refines_the_nearest(IkOptions {
        collision_step: 0.0,
        ..IkOptions::default()
    });
}

/// A small call's buffers are the last call's on a GPU: IK without the push solves alike after a
/// call that pushed, whose clearances are still in them, and on a device that has solved nothing.
#[test]
fn ik_without_the_push_reads_nothing_of_the_call_before() {
    let robot = common::panda().unwrap();
    let scene = [common::tabletop(&mut Rng::new(4))];
    let mut rng = Rng::new(9);
    let problems: Vec<IkProblem> = (0..16)
        .map(|_| IkProblem::new(common::grasp_target(&scene[0], &mut rng)))
        .collect();
    let unpushed = IkOptions {
        collision_step: 0.0,
        ..IkOptions::default()
    };
    for (used, fresh) in common::devices(&robot)
        .into_iter()
        .zip(common::devices(&robot))
    {
        let solve = |d: &Device, o: &IkOptions| {
            let worlds = d.upload(&scene).unwrap();
            batchplan::solve_ik(d, &worlds, &problems, o).unwrap()
        };
        let pushed = solve(&used, &IkOptions::default());
        // Collisions the choice would count, were it to read them.
        let colliding = every_seed(&pushed)
            .filter(|seed| seed.world_clearance < 0.0 || seed.self_clearance < 0.0);
        assert!(colliding.count() > problems.len(), "{}", used.name());
        let (after, alone) = (solve(&used, &unpushed), solve(&fresh, &unpushed));
        assert_eq!(
            configurations(&after),
            configurations(&alone),
            "{}",
            used.name()
        );
    }
}

/// Solves grasps on cluttered tabletops with `o` on every device and checks which seeds went on
/// past the screening.
fn refines_the_nearest(o: IkOptions) {
    let robot = common::panda().unwrap();
    let mut rng = Rng::new(4);
    let scene: Vec<World> = (0..48).map(|_| common::tabletop(&mut rng)).collect();
    let problems: Vec<IkProblem> = scene
        .iter()
        .enumerate()
        .map(|(i, world)| IkProblem {
            world: WorldId(i),
            ..IkProblem::new(common::grasp_target(world, &mut rng))
        })
        .collect();
    assert!(o.screening > 0 && o.screening < o.iterations && o.kept < o.seeds);
    let pushes = o.collision_step > 0.0;
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let solve = |o: &IkOptions| batchplan::solve_ik(&d, &worlds, &problems, o).unwrap();
        let every = |iterations: u32| IkOptions {
            iterations,
            screening: 0,
            ..o
        };
        let (screened, staged, full) = (
            solve(&every(o.screening)),
            solve(&o),
            solve(&every(o.iterations)),
        );
        let clear = |s: IkSeed<'_>| s.world_clearance >= 0.0 && s.self_clearance >= 0.0;
        let error = |s: IkSeed<'_>| s.position_error + o.rotation_weight * s.rotation_error;
        // How near a seed that had not arrived was after the screening, as the choice ranks them:
        // where IK pushes, any collision-free seed before any that is not.
        let cost = |s: IkSeed<'_>| {
            if pushes && !clear(s) {
                1e6 + error(s)
            } else {
                error(s)
            }
        };
        // Arrived, as the choice sees it: collisions count where IK pushes away from them.
        let arrived = |s: IkSeed<'_>| {
            s.position_error < o.position_tolerance
                && s.rotation_error < o.rotation_tolerance
                && (clear(s) || !pushes)
        };
        let (mut went_on, mut colliding) = (0, 0);
        for p in 0..problems.len() {
            // Each seed as the screening left it; those that went on moved since.
            let seeds: Vec<_> = screened.seeds(p).collect();
            let moved = staged
                .seeds(p)
                .zip(&seeds)
                .map(|(after, at)| after.q != at.q);
            let refined: Vec<usize> = moved
                .enumerate()
                .filter_map(|(s, moved)| moved.then_some(s))
                .collect();
            assert!(
                refined.len() <= o.kept,
                "{}: problem {p} refined {refined:?}",
                d.name()
            );
            assert!(
                refined.iter().all(|&s| !seeds[s].success),
                "{}: problem {p} sends on a seed that had arrived",
                d.name()
            );
            let farthest = refined.iter().map(|&s| cost(seeds[s])).fold(0.0, f32::max);
            let left = (0..seeds.len()).filter(|s| !refined.contains(s) && !arrived(seeds[*s]));
            // A seed stuck short of its target does not move when sent on either: only seeds left
            // behind while nearer than one that went on would be a wrong choice.
            let nearer = left.filter(|&s| cost(seeds[s]) < farthest).count();
            assert!(
                nearer + refined.len() <= o.kept,
                "{}: problem {p} left {nearer} seeds nearer than one it refined",
                d.name()
            );
            went_on += refined.len();
            colliding += refined.iter().filter(|&&s| !clear(seeds[s])).count();
        }
        assert!(
            went_on > problems.len(),
            "{}: only {went_on} seeds went on",
            d.name()
        );
        // Without the push, seeds in collision go on too: counting collisions would send others.
        assert!(
            pushes || colliding > 4,
            "{}: only {colliding} of the seeds that went on were in collision",
            d.name()
        );
        // The seeds left behind rarely cost a problem its solution.
        let solved = |ik: &IkResult| ik.iter().filter(Option::is_some).count();
        let (staged, full) = (solved(&staged), solved(&full));
        assert!(
            staged + 1 >= full && staged > problems.len() / 2,
            "{}: {staged} problems solved, {full} when every seed takes every step",
            d.name()
        );
    }
}

/// A problem's IK solves alike alone and in a batch, its joints, errors and success to the bit:
/// each problem draws its random seeds alike, and a problem without a tool reads its errors alike
/// beside problems with tools. On a Panda, and on a Panda with a second hand at its fourth link,
/// whose hands IK stacks. Beside each of the Panda's, a target past the hand's reach bound
/// (`Robot::hand_reach`) takes no steps and changes nothing of it: its seeds come back where they
/// start, measured there as with no iterations, and to the bit as among problems of its own kind,
/// whichever way a GPU takes the batch, and its reasons solve it, without the push as well, so it
/// is out of reach nearer than any seed starts. The bound is of the hand's own frame, which a tool
/// offset moves: a tool's pose past it, where the hand's is in reach, solves, and one in reach,
/// where the hand's is past it, is solved by its reasons. Problems with tools in reach come back
/// alike beside problems past reach, whose tools read their errors where they start.
#[test]
fn ik_does_not_depend_on_the_batch() {
    let stacked = RobotOptions {
        ee_links: vec!["panda_hand".into(), "panda_link4".into()],
        ..common::panda_options()
    };
    let path = common::asset("franka/franka_panda.urdf");
    let robots = [
        common::panda().unwrap(),
        Robot::load(&path, &stacked).unwrap(),
    ];
    let scene = [common::tabletop(&mut Rng::new(4))];
    let tool = Pose::new(Vec3::new(0.0, 0.1, 0.3), Quat::from_rotation_x(0.4));
    let o = IkOptions::default();
    for robot in &robots {
        let (n, hands) = (robot.dof(), robot.hands());
        let mut rng = Rng::new(9);
        // Each problem aims the hands where a random configuration puts them, every other one a
        // tool on each hand.
        let problems: Vec<IkProblem> = (0..16)
            .map(|i| {
                let q: Vec<f32> = (0..n)
                    .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
                    .collect();
                let tool = (i % 2 == 1).then_some(tool);
                let at = |h| {
                    robot
                        .ee_pose(&q, h)
                        .mul_pose(tool.unwrap_or(Pose::IDENTITY))
                };
                IkProblem {
                    targets: (0..hands).map(|h| Some(at(Hand(h)))).collect(),
                    tool_offsets: tool.map_or(vec![], |tool| vec![Some(tool); hands]),
                    ..IkProblem::new(Pose::IDENTITY)
                }
            })
            .collect();
        for d in common::devices(robot) {
            let worlds = d.upload(&scene).unwrap();
            let batch = batchplan::solve_ik(&d, &worlds, &problems, &o).unwrap();
            for (i, p) in problems.iter().enumerate() {
                let alone = batchplan::solve_ik(&d, &worlds, std::slice::from_ref(p), &o).unwrap();
                let name = format!("{}, {}: problem {i}", robot.name(), d.name());
                assert_eq!(
                    each_seed(&alone, 0, |s| s.q),
                    each_seed(&batch, i, |s| s.q),
                    "{name}'s joints"
                );
                assert_eq!(
                    each_seed(&alone, 0, |s| s.position_error),
                    each_seed(&batch, i, |s| s.position_error),
                    "{name}'s position errors"
                );
                assert_eq!(
                    each_seed(&alone, 0, |s| s.rotation_error),
                    each_seed(&batch, i, |s| s.rotation_error),
                    "{name}'s rotation errors"
                );
                assert_eq!(
                    each_seed(&alone, 0, |s| s.success),
                    each_seed(&batch, i, |s| s.success),
                    "{name}'s successes"
                );
            }
            // Unmoved, each seed is where it starts: problems that differ start from random seeds
            // of their own, and a problem given twice from the same ones.
            let unmoved = IkOptions { iterations: 0, ..o };
            let twice = [
                problems[0].clone(),
                problems[1].clone(),
                problems[0].clone(),
            ];
            let starts = batchplan::solve_ik(&d, &worlds, &twice, &unmoved).unwrap();
            let random = |problem: usize| starts.seeds(problem).nth(1).unwrap().q.to_vec();
            assert_ne!(random(0), random(1), "{}", d.name());
            assert_eq!(random(0), random(2), "{}", d.name());
        }
    }
    let robot = common::panda().unwrap();
    let mut rng = Rng::new(9);
    // Forty problems of 64 seeds share a GPU's lanes as eighty do not: beside thirty-two past
    // reach (64 problems = 4,096 seeds) those in reach keep the shared lanes and match `alone` to
    // the bit; beside forty past reach (80 problems = 5,120 seeds) a GPU takes the single-lane
    // pipeline of an 80-problem call, matching it to the bit, while the CPU matches `alone`.
    let problems: Vec<IkProblem> = (0..40)
        .map(|_| IkProblem::new(common::grasp_target(&scene[0], &mut rng)))
        .collect();
    let bound = robot
        .hand_reach(Hand(0))
        .expect("the Panda's arm is a revolute chain");
    let beyond = problems.iter().map(|p| {
        let near = p.targets[0].expect("a target");
        let far = Pose::new(near.position + Vec3::X * 2.0, near.rotation);
        assert!(bound.excludes(far, &o), "2 m past where the hand reaches");
        IkProblem::new(far)
    });
    let beside: Vec<IkProblem> = (problems.iter().cloned())
        .zip(beyond)
        .flat_map(|(near, far)| [near, far])
        .collect();
    // A tool 1 m out along x from the hand at the first target, and one 1 m back.
    let near = problems[0].targets[0].expect("a target");
    let tool = |along: f32| Pose::new(near.rotation.inverse() * Vec3::X * along, Quat::IDENTITY);
    let out = near.mul_pose(tool(1.0));
    assert!(bound.excludes(out, &o) && !bound.excludes(near, &o));
    let tools = [
        IkProblem {
            tool_offsets: vec![Some(tool(1.0))],
            ..IkProblem::new(out)
        },
        IkProblem {
            tool_offsets: vec![Some(tool(-1.0))],
            ..IkProblem::new(near)
        },
    ];
    let unmoved = IkOptions { iterations: 0, ..o };
    let far: Vec<IkProblem> = beside.iter().skip(1).step_by(2).cloned().collect();
    let full: Vec<IkProblem> = problems.iter().chain(&problems).cloned().collect();
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let batch = batchplan::solve_ik(&d, &worlds, &problems, &o).unwrap();
        let same_side = batchplan::solve_ik(&d, &worlds, &beside[..64], &o).unwrap();
        let mixed = batchplan::solve_ik(&d, &worlds, &beside, &o).unwrap();
        let full_batch = batchplan::solve_ik(&d, &worlds, &full, &o).unwrap();
        // Problem `at` of `a` against problem `bt` of `b`: the same seeds, measured alike, on the
        // CPU to the bit and on a GPU within 1e-4.
        let cpu = d.name().starts_with("cpu");
        let alike = |a: &IkResult, at: usize, b: &IkResult, bt: usize| {
            assert_eq!(
                each_seed(a, at, |s| s.q),
                each_seed(b, bt, |s| s.q),
                "{}: problem {at} against {bt}",
                d.name()
            );
            let fields: [fn(IkSeed<'_>) -> f32; 4] = [
                |s| s.position_error,
                |s| s.rotation_error,
                |s| s.world_clearance,
                |s| s.self_clearance,
            ];
            let close = |x: f32, y: f32| {
                if cpu {
                    x.to_bits() == y.to_bits()
                } else {
                    (x - y).abs() <= 1e-4 * x.abs().max(1.0)
                }
            };
            for field in fields {
                let pairs: Vec<_> = a.seeds(at).map(field).zip(b.seeds(bt).map(field)).collect();
                assert!(
                    pairs.iter().all(|&(x, y)| close(x, y)),
                    "{}: problem {at} against {bt}: {pairs:?}",
                    d.name()
                );
            }
            assert_eq!(
                each_seed(a, at, |s| s.success),
                each_seed(b, bt, |s| s.success),
                "{}",
                d.name()
            );
        };
        for (i, p) in problems.iter().enumerate() {
            let alone = batchplan::solve_ik(&d, &worlds, std::slice::from_ref(p), &o).unwrap();
            alike(&alone, 0, &batch, i);
            if i < 32 {
                alike(&alone, 0, &same_side, 2 * i);
            }
            if cpu {
                alike(&alone, 0, &mixed, 2 * i);
            }
            alike(&full_batch, i, &mixed, 2 * i);
        }
        // A problem past the bound comes back as it does solved with no iterations, beside
        // problems in reach (both shared-lane and single-lane) as among its own kind; so too in a
        // call small enough that its zero-step pass shares the lanes of the steps beside it.
        let past = batchplan::solve_ik(&d, &worlds, &far, &unmoved).unwrap();
        let only_past = batchplan::solve_ik(&d, &worlds, &far, &o).unwrap();
        let few = batchplan::solve_ik(&d, &worlds, &beside[..4], &o).unwrap();
        for j in 0..far.len() {
            if j < 2 {
                assert!(same_bits(&only_past, j, &few, 2 * j + 1), "{}", d.name());
            }
            if j < 32 {
                alike(&past, j, &same_side, 2 * j + 1);
                assert!(
                    same_bits(&only_past, j, &same_side, 2 * j + 1),
                    "{}",
                    d.name()
                );
            }
            alike(&past, j, &mixed, 2 * j + 1);
            alike(&past, j, &only_past, j);
            assert!(same_bits(&only_past, j, &mixed, 2 * j + 1), "{}", d.name());
        }
        // So too where a GPU's chunks of 65,536 configurations split the batch, 3,500 seeds to a
        // problem splitting one in reach (18) and one past (37). Unscreened, the chunks split
        // problems; without the push, a GPU steps each configuration in one lane, whatever steps
        // beside it, so that the batches compare to the bit.
        let wide = IkOptions {
            seeds: 3500,
            iterations: 10,
            screening: 0,
            collision_step: 0.0,
            ..o
        };
        let wide_mixed = batchplan::solve_ik(&d, &worlds, &beside[..40], &wide).unwrap();
        let wide_near = batchplan::solve_ik(&d, &worlds, &problems[..20], &wide).unwrap();
        let unmoved_wide = IkOptions {
            iterations: 0,
            ..wide
        };
        let wide_past = batchplan::solve_ik(&d, &worlds, &far[..20], &unmoved_wide).unwrap();
        for i in 0..20 {
            alike(&wide_near, i, &wide_mixed, 2 * i);
            alike(&wide_past, i, &wide_mixed, 2 * i + 1);
        }
        // Without the push, which `failures` solves again without, a target out of reach is
        // solved there all the same; both large and small unpushed mixed batches match solving
        // their reachable and frozen problems apart.
        let unpushed = IkOptions {
            collision_step: 0.0,
            ..o
        };
        let solved = batchplan::solve_ik(&d, &worlds, &beside, &unpushed).unwrap();
        let unpushed_near = batchplan::solve_ik(&d, &worlds, &problems, &unpushed).unwrap();
        let unpushed_small = batchplan::solve_ik(&d, &worlds, &beside[..4], &unpushed).unwrap();
        for i in 0..problems.len() {
            alike(&unpushed_near, i, &solved, 2 * i);
            if i < 2 {
                alike(&unpushed_near, i, &unpushed_small, 2 * i);
                alike(&past, i, &unpushed_small, 2 * i + 1);
            }
        }
        // A small unscreened mixed batch (no `ik_select` pass, small shared-lane companion pass)
        // also matches both its stepping and frozen problems.
        let odd = IkOptions {
            seeds: 7,
            screening: 0,
            ..o
        };
        let odd_mixed = batchplan::solve_ik(&d, &worlds, &beside[..4], &odd).unwrap();
        let odd_near = batchplan::solve_ik(&d, &worlds, &problems[..2], &odd).unwrap();
        let unmoved_odd = IkOptions {
            iterations: 0,
            ..odd
        };
        let odd_past = batchplan::solve_ik(&d, &worlds, &far[..2], &unmoved_odd).unwrap();
        for i in 0..2 {
            alike(&odd_near, i, &odd_mixed, 2 * i);
            alike(&odd_past, i, &odd_mixed, 2 * i + 1);
        }
        let why = batchplan::ik::failures(&d, &worlds, &beside, &solved, &unpushed).unwrap();
        for k in (1..beside.len()).step_by(2) {
            let target = beside[k].targets[0].expect("a target");
            assert_eq!(
                mixed.seeds(k).next().unwrap().q,
                robot.default_q(),
                "seed 0 unmoved"
            );
            for (s, seed) in mixed.seeds(k).enumerate() {
                let off = robot
                    .ee_pose(seed.q, Hand(0))
                    .position
                    .distance(target.position);
                let measured = (off - seed.position_error).abs() < 1e-5;
                assert!(
                    measured && !seed.success,
                    "{}: problem {k}, seed {s}",
                    d.name()
                );
            }
            // The reasons solve it without the bound: the hand comes nearer than any seed starts.
            assert_eq!(
                each_seed(&solved, k, |s| s.q),
                each_seed(&mixed, k, |s| s.q),
                "{}: seeds that take no steps feel no push",
                d.name()
            );
            let Some(batchplan::IkFailure::Unreachable { hands }) = &why[k] else {
                panic!("{}: problem {k}: {:?}", d.name(), why[k]);
            };
            // Nearest as `failures` ranks them: position error plus weighted rotation error.
            let error = |p: f32, r: f32| p + o.rotation_weight * r;
            let starts = mixed
                .seeds(k)
                .map(|seed| error(seed.position_error, seed.rotation_error));
            let nearest = starts.fold(f32::INFINITY, f32::min);
            let residual = error(hands[0].position_error, hands[0].rotation_error);
            assert!(
                !hands[0].converged && residual < nearest - 1e-4,
                "{}: {hands:?}, the nearest seed {nearest} off",
                d.name()
            );
        }
        let ik = batchplan::solve_ik(&d, &worlds, &tools, &unpushed).unwrap();
        assert!(
            ik.at(0).is_some(),
            "{}: the hand reaches its pose",
            d.name()
        );
        let why = batchplan::ik::failures(&d, &worlds, &tools, &ik, &unpushed).unwrap();
        let Some(batchplan::IkFailure::Unreachable { hands }) = &why[1] else {
            panic!(
                "{}: the hand's pose is out of reach: {:?}",
                d.name(),
                why[1]
            );
        };
        // The tool frame where each seed starts, as the reasons measure it: none is where they
        // leave the tool.
        let tool_at = |q: &[f32]| robot.ee_pose(q, Hand(0)).mul_pose(tool(-1.0));
        let mut starts = ik
            .seeds(1)
            .map(|seed| tool_at(seed.q).position.distance(near.position));
        assert!(
            !starts.any(|off| (off - hands[0].position_error).abs() < 1e-5),
            "{}: {hands:?}",
            d.name()
        );
    }
    // With tools: problems in reach, each with a tool on the hand, beside problems past reach,
    // every other one a tool's pose past it, come back to the bit as beside problems in reach in
    // their place, at a GPU's shared lanes (eight problems) and at its single lane (eighty); those
    // past reach as with no iterations, a tool's position error read at the tool. A tool's pose
    // past the hand's bound, where the hand's own pose is in reach, is not past reach.
    let grip = Pose::new(Vec3::new(0.0, 0.1, 0.3), Quat::from_rotation_x(0.4));
    let gripping = |hand: Pose| IkProblem {
        tool_offsets: vec![Some(grip)],
        ..IkProblem::new(hand.mul_pose(grip))
    };
    let hand_at = |p: &IkProblem| p.targets[0].expect("a target");
    let past_with_tools: Vec<IkProblem> = (far.iter().enumerate())
        .map(|(i, p)| {
            if i == 0 {
                tools[0].clone()
            } else if i % 2 == 1 {
                let hand = hand_at(p);
                assert!(
                    bound.excludes_at(hand, grip.position, &o),
                    "the tool's pose is past reach"
                );
                gripping(hand)
            } else {
                p.clone()
            }
        })
        .collect();
    let gripped: Vec<IkProblem> = problems.iter().map(|p| gripping(hand_at(p))).collect();
    let with_tools: Vec<IkProblem> = (gripped.iter().zip(&past_with_tools))
        .flat_map(|(near, far)| [near.clone(), far.clone()])
        .collect();
    let none_frozen: Vec<IkProblem> = (gripped.iter().enumerate())
        .flat_map(|(i, near)| {
            let beside = if i == 0 { &tools[0] } else { near };
            [near.clone(), beside.clone()]
        })
        .collect();
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        for count in [8, with_tools.len()] {
            let mixed = batchplan::solve_ik(&d, &worlds, &with_tools[..count], &o).unwrap();
            let reference = batchplan::solve_ik(&d, &worlds, &none_frozen[..count], &o).unwrap();
            let past = &past_with_tools[1..count / 2];
            let only_past = batchplan::solve_ik(&d, &worlds, past, &o).unwrap();
            let drawn = batchplan::solve_ik(&d, &worlds, &with_tools[..count], &unmoved).unwrap();
            let name = format!("{}, {count} problems", d.name());
            for p in (0..count).step_by(2).chain([1]) {
                assert!(same_bits(&reference, p, &mixed, p), "{name}: problem {p}");
            }
            let moved = |p: usize| each_seed(&mixed, p, |s| s.q) != each_seed(&drawn, p, |s| s.q);
            assert!(moved(1), "{name}: the hand's pose is in reach");
            for (j, problem) in past.iter().enumerate() {
                let p = 2 * j + 3;
                assert!(same_bits(&only_past, j, &mixed, p), "{name}: problem {p}");
                assert!(!moved(p), "{name}: problem {p} takes no steps");
                let target = problem.targets[0].expect("a target");
                let tool = problem.tool_offsets.first().copied().flatten();
                for (s, seed) in mixed.seeds(p).enumerate() {
                    let at = robot.ee_pose(seed.q, Hand(0));
                    let at = at.mul_pose(tool.unwrap_or(Pose::IDENTITY));
                    let off = at.position.distance(target.position);
                    assert!(
                        (off - seed.position_error).abs() < 1e-5,
                        "{name}: problem {p}, seed {s} measured {}, {off} off",
                        seed.position_error
                    );
                }
            }
        }
    }
    // So too for a robot whose frames are stored (two Pandas, past 64 link pairs), whichever lanes
    // a GPU measures the clearances at: a problem past reach beside 65 in reach (8,320 seeds, one
    // lane) and beside 2 (256 seeds, shared lanes) comes back as among 65 of its own kind (4,160,
    // one lane), and as with no iterations among 64 (4,096 seeds, shared lanes).
    let two = common::two_pandas().unwrap();
    let bound = two
        .hand_reach(Hand(0))
        .expect("the left Panda's arm is a revolute chain");
    let mut rng = Rng::new(11);
    let pairs = (0..65).flat_map(|_| {
        let joints = two.lower().iter().zip(two.upper());
        let q: Vec<f32> = joints.map(|(&lo, &hi)| rng.range(lo, hi)).collect();
        let near = two.ee_pose(&q, Hand(0));
        let far = Pose::new(near.position + Vec3::X * 2.0, near.rotation);
        assert!(bound.excludes(far, &o), "2 m past where the hand reaches");
        [near, far].map(|t| IkProblem {
            targets: vec![Some(t), None],
            ..IkProblem::new(t)
        })
    });
    let beside: Vec<IkProblem> = pairs.collect();
    let far: Vec<IkProblem> = beside.iter().skip(1).step_by(2).cloned().collect();
    for d in common::devices(&two) {
        let worlds = d.upload(&scene).unwrap();
        let only_past = batchplan::solve_ik(&d, &worlds, &far, &o).unwrap();
        let unmoved_past = batchplan::solve_ik(&d, &worlds, &far[..64], &unmoved).unwrap();
        let few = batchplan::solve_ik(&d, &worlds, &beside[..4], &o).unwrap();
        let many = batchplan::solve_ik(&d, &worlds, &beside, &o).unwrap();
        // With no weights, a self-clearance below zero is a pair of spheres'.
        let spheres = every_seed(&unmoved_past).filter(|seed| seed.self_clearance < 0.0);
        assert!(spheres.count() > 100, "{}", d.name());
        let differ = (0..64).filter(|&j| !same_bits(&only_past, j, &unmoved_past, j));
        assert_eq!(differ.count(), 0, "{}: problems of 64 differ", d.name());
        for j in 0..far.len() {
            if j < 2 {
                assert!(same_bits(&only_past, j, &few, 2 * j + 1), "{}", d.name());
            }
            assert!(same_bits(&only_past, j, &many, 2 * j + 1), "{}", d.name());
        }
    }
    // Problems in reach measure the seeds chosen to go on at the lanes the call's every problem
    // gives, as with none past reach: at 16 seeds a problem, of which 4 go on, 1,024 problems in
    // reach choose 4,096 seeds, few enough to share lanes, and with one more problem 4,100, which
    // take one lane each.
    let sixteen = IkOptions { seeds: 16, ..o };
    let near: Vec<IkProblem> = (0..1024)
        .map(|_| {
            let joints = two.lower().iter().zip(two.upper());
            let q: Vec<f32> = joints.map(|(&lo, &hi)| rng.range(lo, hi)).collect();
            let target = two.ee_pose(&q, Hand(0));
            IkProblem {
                targets: vec![Some(target), None],
                ..IkProblem::new(target)
            }
        })
        .collect();
    let one_past: Vec<IkProblem> = near.iter().chain(&far[..1]).cloned().collect();
    let none_past: Vec<IkProblem> = near.iter().chain(&near[..1]).cloned().collect();
    for d in common::devices(&two) {
        let worlds = d.upload(&scene).unwrap();
        let mixed = batchplan::solve_ik(&d, &worlds, &one_past, &sixteen).unwrap();
        let in_reach = batchplan::solve_ik(&d, &worlds, &none_past, &sixteen).unwrap();
        for p in 0..near.len() {
            assert!(
                same_bits(&in_reach, p, &mixed, p),
                "{}: problem {p}",
                d.name()
            );
        }
    }
}

/// Whether problem `at` of `a` and problem `bt` of `b` come back alike to the bit: joints, both
/// errors, both clearances and success.
fn same_bits(a: &IkResult, at: usize, b: &IkResult, bt: usize) -> bool {
    let bits = |seed: IkSeed<'_>| {
        let measured = [
            seed.position_error,
            seed.rotation_error,
            seed.world_clearance,
            seed.self_clearance,
        ];
        let values = seed.q.iter().chain(&measured).map(|v| v.to_bits());
        (values.collect::<Vec<_>>(), seed.success)
    };
    a.seeds(at).map(bits).eq(b.seeds(bt).map(bits))
}

/// Every seed of every problem of `ik`, problem by problem.
fn every_seed(ik: &IkResult) -> impl Iterator<Item = IkSeed<'_>> {
    (0..ik.iter().len()).flat_map(move |p| ik.seeds(p))
}

/// Every seed's configuration, problem by problem (`[problems, seeds, dof]`).
fn configurations(ik: &IkResult) -> Vec<f32> {
    every_seed(ik).flat_map(|seed| seed.q).copied().collect()
}

/// What `read` takes of each seed of problem `p` of `ik`, in order.
fn each_seed<'a, T>(ik: &'a IkResult, p: usize, read: impl Fn(IkSeed<'a>) -> T) -> Vec<T> {
    ik.seeds(p).map(read).collect()
}

/// A problem's plan is the same wherever it is in its batch, optimization seeds included: each
/// problem bends its seeds through random via points alike. Without a time budget a plan is the
/// same every run.
#[test]
fn plans_do_not_depend_on_the_batch() {
    let robot = common::panda().unwrap();
    let (scene, problems) = common::blocked_reaches(&robot);
    let o = PlanOptions {
        seeds: 6,
        ..Default::default()
    };
    let reversed: Vec<PlanProblem> = problems.iter().rev().cloned().collect();
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let a = batchplan::plan(&d, &worlds, &problems, &o).unwrap();
        let b = batchplan::plan(&d, &worlds, &reversed, &o).unwrap();
        // Without a budget, the same every run.
        let again = batchplan::plan(&d, &worlds, &problems, &o).unwrap();
        for i in 0..problems.len() {
            assert_eq!(
                a.seeds(i).collect::<Vec<_>>(),
                again.seeds(i).collect::<Vec<_>>(),
                "{}: problem {i}'s paths differ between runs",
                d.name()
            );
        }
        // The last seed bends through a random via point; problems searched straight have none.
        let bent = (0..problems.len())
            .filter(|&i| !a.seeds(i).last().unwrap().path.is_empty())
            .count();
        assert!(bent > 2, "{}: {bent} problems optimized", d.name());
        for i in 0..problems.len() {
            let j = problems.len() - 1 - i;
            let seeds = a.seeds(i).zip(b.seeds(j));
            for (s, (x, y)) in seeds.enumerate() {
                assert_eq!(x.path, y.path, "{}: problem {i}, seed {s}", d.name());
                assert_eq!((x.valid, x.length), (y.valid, y.length));
            }
        }
    }
}

#[test]
fn obstacle_free_worlds_work_on_every_device() {
    let robot = common::panda().unwrap();
    let start = robot.default_q().to_vec();
    let mut elsewhere = start.clone();
    elsewhere[0] += 0.8;
    elsewhere[3] += 0.4;
    let target = robot.ee_pose(&elsewhere, Hand(0));
    for d in common::devices(&robot) {
        let name = d.name();
        let worlds = d.upload(&[World::default()]).unwrap();
        let e = d
            .evaluate(&worlds, &[WorldId(0)], &start, &CollisionWeights::NONE)
            .unwrap();
        assert!(
            e.world_clearance[0] > 1e29,
            "{name}: an empty world has nothing to hit"
        );
        let ik = batchplan::solve_ik(
            &d,
            &worlds,
            &[IkProblem::new(target)],
            &IkOptions::default(),
        )
        .unwrap();
        let goal = ik
            .at(0)
            .unwrap_or_else(|| panic!("{name}: reachable target unsolved"))
            .best()
            .to_vec();
        let result = batchplan::plan(
            &d,
            &worlds,
            &[PlanProblem::new(start.clone(), goal)],
            &PlanOptions::default(),
        )
        .unwrap();
        assert!(
            result.at(0).is_ok(),
            "{name}: no valid plan in an empty world"
        );
    }
}

#[test]
fn each_answer_is_planned_in_its_problems_world() {
    // Two targets in world 1 and one in world 0: problem index != world index.
    let robot = common::panda().unwrap();
    let mut rng = Rng::new(21);
    let scene: Vec<World> = (0..2).map(|_| common::tabletop(&mut rng)).collect();
    let goals: Vec<IkProblem> = [1, 1, 0]
        .iter()
        .map(|&w| IkProblem {
            world: WorldId(w),
            ..IkProblem::new(common::grasp_target(&scene[w], &mut rng))
        })
        .collect();
    let cpu = Device::cpu(&robot).unwrap();
    let on_cpu = cpu.upload(&scene).unwrap();
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let ik = batchplan::solve_ik(&d, &worlds, &goals, &IkOptions::default()).unwrap();
        assert_eq!(ik.iter().len(), goals.len());
        let solved = goals.iter().zip(ik.iter());
        let problems: Vec<PlanProblem> = solved
            .filter_map(|(goal, solutions)| Some((goal, solutions?)))
            .map(|(goal, solutions)| PlanProblem {
                world: goal.world,
                ..PlanProblem::new(robot.default_q(), solutions.best())
            })
            .collect();
        assert!(
            problems.len() >= 2,
            "{}: too few IK solutions to test",
            d.name()
        );
        let result = batchplan::plan(&d, &worlds, &problems, &PlanOptions::default()).unwrap();
        let solved: Vec<_> = (result.iter().enumerate())
            .filter_map(|(i, planned)| Some((i, planned.ok()?)))
            .collect();
        assert!(
            solved.iter().any(|&(i, _)| WorldId(i) != problems[i].world),
            "{}: no solved problem whose index differs from its world",
            d.name()
        );
        for (i, planned) in solved {
            let world = problems[i].world;
            // Every reported path is collision-free in its own world along its whole length.
            let n = robot.dof();
            let trajectory = Trajectory::try_new(&robot, planned.path, 1.0).unwrap();
            let q = trajectory
                .sample(32.0 / trajectory.knot_interval)
                .unwrap()
                .positions;
            let item_world = vec![world; q.len() / n];
            let e = cpu
                .evaluate(&on_cpu, &item_world, &q, &CollisionWeights::NONE)
                .unwrap();
            assert!(
                (0..item_world.len()).all(|i| e.collision_free(i)),
                "{}: path collides in world {}",
                d.name(),
                world.0
            );
        }
    }
}

#[test]
fn trajopt_smoothness_gradient_matches_its_cost() {
    // Collision off: the trajectory cost is pure smoothness,
    //   J = acceleration_weight * sum |q[t+1] - 2 q[t] + q[t-1]|^2 + velocity_weight * sum |q[t+1] - q[t]|^2,
    // whose gradient sets the direction of the first L-BFGS step (see tests/gpu.rs).
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let mut goal = robot.default_q().to_vec();
    goal[0] += 1.0;
    goal[2] -= 0.7;
    // A ball on the straight line, so the searched path detours and the problem is optimized.
    let middle: Vec<f32> = robot
        .default_q()
        .iter()
        .zip(&goal)
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    let ball = Obstacle::sphere(robot.ee_pose(&middle, Hand(0)).position, 0.05);
    let problems = vec![PlanProblem::new(robot.default_q(), goal)];
    let scene = vec![World::new(vec![ball])];
    let o = PlanOptions {
        collision: CollisionWeights::NONE,
        seeds: 8,
        ..Default::default()
    };
    let cost = |path: &[f64]| {
        let t_count = path.len() / n;
        let q = |t: usize, j: usize| path[t * n + j];
        let mut c = 0.0;
        for j in 0..n {
            for t in 0..t_count - 1 {
                c += f64::from(o.velocity_weight) * (q(t + 1, j) - q(t, j)).powi(2);
            }
            for t in 1..t_count - 1 {
                c += f64::from(o.acceleration_weight)
                    * (q(t + 1, j) - 2.0 * q(t, j) + q(t - 1, j)).powi(2);
            }
        }
        c
    };
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let seed =
            batchplan::plan(&d, &worlds, &problems, &PlanOptions { iterations: 0, ..o }).unwrap();
        let stepped =
            batchplan::plan(&d, &worlds, &problems, &PlanOptions { iterations: 1, ..o }).unwrap();
        // Optimized seed 2's path, bent through a via point (seed 0 is the searched path, seed 1
        // the straight line), after the searched path. Only control points 3..points - 3 move.
        let points = o.control_points;
        let (seed, stepped) = (
            seed.seeds(0).nth(3).unwrap().path,
            stepped.seeds(0).nth(3).unwrap().path,
        );
        let path: Vec<f64> = seed.iter().map(|&v| f64::from(v)).collect();
        let free = 3 * n..(points - 3) * n;
        let fd: Vec<f64> = free
            .clone()
            .map(|i| {
                let h = 1e-5;
                let (mut up, mut down) = (path.clone(), path.clone());
                up[i] += h;
                down[i] -= h;
                (cost(&up) - cost(&down)) / (2.0 * h)
            })
            .collect();
        // Without history the step is steepest descent: -gradient times a positive scale.
        let step: Vec<f64> = free.map(|i| f64::from(seed[i] - stepped[i])).collect();
        let largest = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let (fd_max, step_max) = (largest(&fd), largest(&step));
        assert!(
            fd_max > 0.1,
            "{}: test path is too straight to exercise the gradient ({fd_max})",
            d.name()
        );
        assert!(
            step_max > 0.0,
            "{}: the step did not move the path",
            d.name()
        );
        let worst = fd
            .iter()
            .zip(&step)
            .map(|(f, s)| (f / fd_max - s / step_max).abs())
            .fold(0.0, f64::max);
        assert!(
            worst < 1e-2,
            "{}: the step's direction is off the smoothness gradient by {worst:.2e}",
            d.name()
        );
    }
}

/// Weights of a uniform cubic B-spline span's control points at `u` (same as the planner's).
fn basis(u: f64) -> [f64; 4] {
    let v = 1.0 - u;
    [
        v * v * v / 6.0,
        (3.0 * u * u * u - 6.0 * u * u + 4.0) / 6.0,
        (-3.0 * u * u * u + 3.0 * u * u + 3.0 * u + 1.0) / 6.0,
        u * u * u / 6.0,
    ]
}

#[test]
fn trajopt_collision_gradient_matches_its_cost() {
    // The full trajectory cost: smoothness on the control points plus the collision cost at
    // `samples_per_span` points of every span, at u = (s + 0.5) / samples_per_span.
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let mut goal = robot.default_q().to_vec();
    goal[0] += 1.2;
    let start = robot.default_q().to_vec();
    // A post between start and goal that the straight seed sweeps through.
    let middle: Vec<f32> = start
        .iter()
        .zip(&goal)
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    let center = robot.ee_pose(&middle, Hand(0)).position;
    let post = Obstacle::cylinder(center, 0.05, 0.3);
    let scene = vec![World::new(vec![post])];
    let problems = vec![PlanProblem::new(start, goal)];
    // No search beyond the straight line, which the post blocks, so optimized seed 0 is that line.
    let o = PlanOptions {
        seeds: 8,
        rrt: RrtOptions {
            max_iterations: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    let (points, k) = (o.control_points, o.samples_per_span);
    let samples_of = |cp: &[f64]| -> Vec<f32> {
        let mut out = vec![];
        for span in 0..points - 3 {
            for s in 0..k {
                let w = basis((s as f64 + 0.5) / k as f64);
                out.extend(
                    (0..n)
                        .map(|j| (0..4).map(|i| w[i] * cp[(span + i) * n + j]).sum::<f64>() as f32),
                );
            }
        }
        out
    };
    let smoothness = |cp: &[f64]| {
        let q = |t: usize, j: usize| cp[t * n + j];
        let mut c = 0.0;
        for j in 0..n {
            for t in 0..points - 1 {
                c += f64::from(o.velocity_weight) * (q(t + 1, j) - q(t, j)).powi(2);
            }
            for t in 1..points - 1 {
                c += f64::from(o.acceleration_weight)
                    * (q(t + 1, j) - 2.0 * q(t, j) + q(t - 1, j)).powi(2);
            }
        }
        c
    };
    let cpu = Device::cpu(&robot).unwrap();
    let on_cpu = cpu.upload(&scene).unwrap();
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let seed =
            batchplan::plan(&d, &worlds, &problems, &PlanOptions { iterations: 0, ..o }).unwrap();
        let stepped =
            batchplan::plan(&d, &worlds, &problems, &PlanOptions { iterations: 1, ..o }).unwrap();
        // Optimized seed 0, the straight line through the post, after the (unsolved) searched path.
        let (seed, stepped) = (
            seed.seeds(0).nth(1).unwrap().path,
            stepped.seeds(0).nth(1).unwrap().path,
        );
        let path: Vec<f64> = seed.iter().map(|&v| f64::from(v)).collect();
        let free: Vec<usize> = (3 * n..(points - 3) * n).collect();
        // Central differences at two step sizes: the cost is only piecewise smooth (obstacle
        // edges, hinge activation) and evaluated in f32, so take the closer of the two.
        let fd_at = |h: f64| -> Vec<f64> {
            let mut perturbed = vec![];
            for &i in &free {
                for sign in [1.0, -1.0] {
                    let mut p = path.clone();
                    p[i] += sign * h;
                    perturbed.extend(samples_of(&p));
                }
            }
            let per_path = (points - 3) * k;
            let items = perturbed.len() / n;
            let costs = cpu
                .evaluate(&on_cpu, &vec![WorldId(0); items], &perturbed, &o.collision)
                .unwrap()
                .cost;
            let collision = |p: usize| {
                costs[p * per_path..(p + 1) * per_path]
                    .iter()
                    .map(|&c| f64::from(c))
                    .sum::<f64>()
            };
            free.iter()
                .enumerate()
                .map(|(f, &i)| {
                    let (mut up, mut down) = (path.clone(), path.clone());
                    up[i] += h;
                    down[i] -= h;
                    (collision(2 * f) - collision(2 * f + 1) + smoothness(&up) - smoothness(&down))
                        / (2.0 * h)
                })
                .collect()
        };
        let (fine, coarse) = (fd_at(2e-4), fd_at(1e-3));
        // Without history the step is steepest descent: -gradient times a positive scale, so
        // gradients are compared scaled to their largest entries.
        let step: Vec<f64> = free
            .iter()
            .map(|&i| f64::from(seed[i] - stepped[i]))
            .collect();
        let largest = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let (fine_max, coarse_max, step_max) = (largest(&fine), largest(&coarse), largest(&step));
        assert!(
            step_max > 0.0,
            "{}: the step did not move the path",
            d.name()
        );
        let mut worst = 0.0f64;
        for f in 0..free.len() {
            let s = step[f] / step_max;
            let err = (fine[f] / fine_max - s)
                .abs()
                .min((coarse[f] / coarse_max - s).abs());
            worst = worst.max(err / (fine[f].abs() / fine_max).max(0.05));
        }
        eprintln!(
            "{}: largest gradient {fine_max:.1}, worst relative error {worst:.2e}",
            d.name()
        );
        let seed_samples = samples_of(&path);
        let items = seed_samples.len() / n;
        let touching = cpu
            .evaluate(
                &on_cpu,
                &vec![WorldId(0); items],
                &seed_samples,
                &o.collision,
            )
            .unwrap()
            .cost;
        assert!(
            touching.iter().filter(|&&c| c > 1.0).count() > 3,
            "{}: the straight seed misses the post",
            d.name()
        );
        assert!(
            worst < 2e-2,
            "{}: trajectory gradient off by {worst:.2e} relative",
            d.name()
        );
    }
}

#[test]
fn reaches_replan_mid_motion_at_full_speed() {
    // Partway through full-speed reaches, replanned to the same goals: the old motions' remainders
    // show that paths exist.
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let (scene, problems) = common::reaches(&robot);
    let cpu = Device::cpu(&robot).unwrap();
    let rest = batchplan::plan(
        &cpu,
        &cpu.upload(&scene).unwrap(),
        &problems[..24],
        &PlanOptions::default(),
    )
    .unwrap();
    let mut state = JointState::new(n);
    let (mut moving, mut states) = (vec![], vec![]);
    let solved = (rest.iter().zip(&problems))
        .filter_map(|(planned, problem)| Some((planned.ok()?, problem)));
    for (planned, problem) in solved {
        let trajectory = Trajectory::try_new(&robot, planned.path, 1.0).unwrap();
        trajectory.at(0.4 * trajectory.duration(), &mut state);
        if state.velocity.iter().fold(0.0f32, |m, v| m.max(v.abs())) < 1.5 {
            continue;
        }
        let motion = StartMotion {
            velocity: state.velocity.clone(),
            acceleration: state.acceleration.clone(),
        };
        moving.push(PlanProblem {
            start: state.position.clone(),
            start_motion: Some(motion),
            ..problem.clone()
        });
        states.push(state.clone());
    }
    assert!(moving.len() >= 8, "only {} reaches move fast", moving.len());
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let result = batchplan::plan(&d, &worlds, &moving, &PlanOptions::default()).unwrap();
        let solved: Vec<_> = (result.iter().enumerate())
            .filter_map(|(i, planned)| Some((i, planned.ok()?)))
            .collect();
        eprintln!(
            "{}: {} of {} replanned at full speed",
            d.name(),
            solved.len(),
            moving.len()
        );
        // 24 of 24 on an M4 Pro and on the Ryzen; 18 when timing gave up on a moving start whose
        // smoothed map overshot, and 0 with the start knot interval sized for rest.
        assert!(
            10 * solved.len() >= 9 * moving.len(),
            "{}: {} of {} replanned",
            d.name(),
            solved.len(),
            moving.len()
        );
        for (i, planned) in solved {
            let problem = &moving[i];
            let motion = problem.start_motion.as_ref().unwrap();
            let trajectory = Trajectory::moving(&robot, planned.path, motion).unwrap();
            trajectory.check_from(&robot, &states[i]).unwrap();
            assert!(
                matches!(trajectory.check(&robot), Err(Error::Unsafe(_))),
                "{}: a moving start passes as rest",
                d.name()
            );
            trajectory.at(trajectory.duration(), &mut state);
            assert_eq!(
                state.position,
                problem.goal.joints().unwrap(),
                "{}",
                d.name()
            );
        }
    }
}

#[test]
fn a_robot_mounted_on_a_table_is_not_in_collision_with_it() {
    // Spheres fitted to the Panda's meshes reach below its base, into the table it stands on.
    let robot = Robot::load(
        common::asset("franka/franka_panda.urdf"),
        &RobotOptions {
            collision_model: None,
            ..common::panda_options()
        },
    )
    .unwrap();
    let base = robot.link_pose(robot.default_q(), "panda_link0").unwrap();
    let lowest = robot.collision_model().spheres["panda_link0"]
        .iter()
        .map(|s| (base.position + base.rotation * Vec3::new(s[0], s[1], s[2])).z - s[3])
        .fold(f32::INFINITY, f32::min);
    assert!(
        lowest < 0.0,
        "the base's spheres should reach below the table: {lowest}"
    );
    let table = Obstacle::cuboid(Vec3::new(0.4, 0.0, -0.02), Vec3::new(0.7, 0.8, 0.02));
    let mounted = World::new(vec![table.clone()]);
    // A pin through the elbow still collides.
    let elbow = robot
        .link_pose(robot.default_q(), "panda_link4")
        .unwrap()
        .position;
    let pin = Obstacle::cuboid(elbow, Vec3::new(0.3, 0.005, 0.005));
    let pinned = World::new(vec![table, pin]);
    let goal = vec![0.5, -0.8, 0.0, -2.2, 0.0, 1.6, 0.8];
    for d in common::devices(&robot) {
        let worlds = d.upload(&[mounted.clone(), pinned.clone()]).unwrap();
        let q: Vec<f32> = robot
            .default_q()
            .iter()
            .chain(robot.default_q())
            .copied()
            .collect();
        let e = d
            .evaluate(
                &worlds,
                &[WorldId(0), WorldId(1)],
                &q,
                &CollisionWeights::NONE,
            )
            .unwrap();
        assert!(
            e.collision_free(0),
            "{}: on its table, world clearance {}",
            d.name(),
            e.world_clearance[0]
        );
        assert!(!e.collision_free(1), "{}: the pin should collide", d.name());
        let problem = PlanProblem::new(robot.default_q(), goal.clone());
        let result = batchplan::plan(&d, &worlds, &[problem], &PlanOptions::default()).unwrap();
        assert!(result.at(0).is_ok(), "{}: no plan on the table", d.name());
    }
}

/// A continuous joint has no limits on any device, nor in a default given past a turn: IK seeded
/// past a turn steps on from there, to a target farther round still, where a joint held within a
/// turn stops at pi. The one test of a
/// continuous joint in the kernels: a GPU that clamped it to a turn would fail nothing else.
#[test]
fn ik_takes_a_continuous_joint_past_a_turn_on_every_device() {
    let options = RobotOptions {
        ee_links: vec!["arm".into()],
        ..RobotOptions::default()
    };
    let robot = Robot::from_urdf(common::TURNTABLE, &options).unwrap();
    assert_eq!(robot.continuous(), [true, false]);
    // What configurations are checked and clamped against: the turn's limits are none, the
    // shoulder's its own.
    let (shoulder, unbounded) = ([-1.0, 1.0], [f32::NEG_INFINITY, f32::INFINITY]);
    assert_eq!([robot.bounds(0), robot.bounds(1)], [unbounded, shoulder]);
    assert!(robot.within(&[40.0, 1.0]) && !robot.within(&[0.0, 1.1]));
    // Nor at rest: a default past a turn is the robot's as given.
    let past_a_turn = RobotOptions {
        default_q: [("turn".to_string(), 5.0)].into(),
        ..options
    };
    let turned = Robot::from_urdf(common::TURNTABLE, &past_a_turn).unwrap();
    assert_eq!(turned.default_q()[0], 5.0);
    let (seed, there) = (vec![5.0, 0.2], [5.2, 0.35]);
    assert!(seed[0] > std::f32::consts::PI && there[0] > seed[0]);
    let problem = IkProblem {
        world: WorldId(0),
        targets: vec![Some(robot.ee_pose(&there, Hand(0)))],
        seed: Some(seed),
        hold: vec![],
        holding: vec![],
        tool_offsets: vec![],
    };
    let one_seed = IkOptions {
        seeds: 1,
        ..IkOptions::default()
    };
    for d in common::devices(&robot) {
        let worlds = d.upload(&[World::default()]).unwrap();
        let ik = batchplan::solve_ik(&d, &worlds, std::slice::from_ref(&problem), &one_seed);
        let ik = ik.unwrap();
        let only = ik.seeds(0).next().unwrap();
        let q = only.q;
        assert!(
            only.success && (q[0] - there[0]).abs() < 0.02 && (q[1] - there[1]).abs() < 0.02,
            "{}: solved {q:?}, success {}",
            d.name(),
            only.success
        );
    }
}

#[test]
fn seeded_ik_stays_on_the_branch_it_starts_from() {
    let robot = common::panda().unwrap();
    // A configuration far from the default one, and a target 2 cm above its IK frame.
    let here = vec![1.2, 0.3, -0.8, -1.6, 0.9, 2.0, -0.4];
    let far: f32 = here
        .iter()
        .zip(robot.default_q())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>()
        .sqrt();
    assert!(
        far > 1.5,
        "the start should be far from the default configuration: {far}"
    );
    let mut target = robot.ee_pose(&here, Hand(0));
    target.position.z += 0.02;
    let one_seed = IkOptions {
        seeds: 1,
        ..IkOptions::default()
    };
    for d in common::devices(&robot) {
        let worlds = d.upload(&[World::default()]).unwrap();
        let seeded = IkProblem {
            world: WorldId(0),
            targets: vec![Some(target)],
            seed: Some(here.clone()),
            hold: vec![],
            holding: vec![],
            tool_offsets: vec![],
        };
        let ik = batchplan::solve_ik(&d, &worlds, &[seeded], &one_seed).unwrap();
        let q = ik
            .at(0)
            .unwrap_or_else(|| panic!("{}: no solution from the seed", d.name()))
            .nearest(&here);
        let moved: f32 = q
            .iter()
            .zip(&here)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            .sqrt();
        assert!(moved < 0.2, "{}: moved {moved} rad from the seed", d.name());
        // Unseeded, the one seed starts from the default configuration and ends elsewhere.
        let ik = batchplan::solve_ik(&d, &worlds, &[IkProblem::new(target)], &one_seed).unwrap();
        let elsewhere = ik
            .seeds(0)
            .next()
            .unwrap()
            .q
            .iter()
            .zip(&here)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            .sqrt();
        assert!(
            elsewhere > 0.5,
            "{}: from the default it lands {elsewhere} rad away",
            d.name()
        );
    }
}

/// Reaches under a slab from the Panda's default configuration, as MotionBenchMaker's picks under a
/// table: the slab's world and the problems.
fn reaches_under_a_slab(robot: &Robot) -> (World, Vec<PlanProblem>) {
    let slab = Obstacle::cuboid(Vec3::new(0.6, 0.0, 0.35), Vec3::new(0.25, 0.5, 0.02));
    let floor = Obstacle::cuboid(Vec3::new(0.5, 0.0, -0.02), Vec3::new(0.7, 0.8, 0.02));
    let start = robot.default_q().to_vec();
    let mut rng = Rng::new(3);
    let side = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    let under = (0..64)
        .map(|_| {
            let at = Vec3::new(
                rng.range(0.45, 0.75),
                rng.range(-0.35, 0.35),
                rng.range(0.12, 0.23),
            );
            PlanProblem::new(start.clone(), Pose::new(at, side))
        })
        .collect();
    (World::new(vec![slab, floor]), under)
}

/// An optimized seed no step moves is valid where the searched spline it copies is, and as long:
/// optimized seeds are validated at the samples searched splines are checked at, keeping the margin
/// they keep (2 mm, or none with `shortcut.clearance` 0), ramped from the curve's ends (where a
/// moving start is, not its first control point).
#[test]
fn unmoved_optimized_seeds_are_valid_where_their_searched_splines_are() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let (slab, under) = reaches_under_a_slab(&robot);
    let start = robot.default_q().to_vec();
    let mut velocity = vec![0.0; n];
    velocity[0] = 2.0;
    // A sphere 0.3 mm behind the hand as it starts moving away.
    let hand = robot.ee_pose(&start, Hand(0)).position;
    let ahead: Vec<f32> = start
        .iter()
        .zip(&velocity)
        .map(|(q, v)| q + 1e-3 * v)
        .collect();
    let away = (robot.ee_pose(&ahead, Hand(0)).position - hand).normalize();
    let behind = |gap: f32| World::new(vec![Obstacle::sphere(hand - away * (0.03 + gap), 0.03)]);
    let cpu = Device::cpu(&robot).unwrap();
    let near = CollisionWeights {
        margin: 0.01,
        ..CollisionWeights::NONE
    };
    let clearance = |gap: f32| {
        let worlds = cpu.upload(&[behind(gap)]).unwrap();
        cpu.evaluate(&worlds, &[WorldId(0)], &start, &near)
            .unwrap()
            .world_clearance[0]
    };
    let (mut lo, mut hi) = (-0.1, 0.2);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if clearance(mid) < 3e-4 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    assert!(
        clearance(hi) < 1e-3,
        "the start is {} m from the sphere",
        clearance(hi)
    );
    let sphere = behind(hi);
    let mut goal = start.clone();
    goal[0] += 1.5;
    goal[3] += 0.3;
    let moving = PlanProblem {
        start_motion: Some(StartMotion {
            velocity,
            acceleration: vec![0.0; n],
        }),
        ..PlanProblem::new(start, goal)
    };
    let unmoved = PlanOptions {
        seeds: 1,
        iterations: 0,
        ..Default::default()
    };
    let loose = PlanOptions {
        shortcut: ShortcutOptions {
            clearance: 0.0,
            ..Default::default()
        },
        ..unmoved
    };
    let cases = [
        ("under a slab", &slab, &under[..], &unmoved),
        ("under a slab, no clearance", &slab, &under[..], &loose),
        (
            "moving away from a sphere",
            &sphere,
            std::slice::from_ref(&moving),
            &unmoved,
        ),
    ];
    for d in common::devices(&robot) {
        for (case, world, problems, o) in cases {
            let worlds = d.upload(std::slice::from_ref(world)).unwrap();
            let result = batchplan::plan(&d, &worlds, problems, o).unwrap();
            let mut compared = 0;
            for p in 0..problems.len() {
                let (spline, seed) = (
                    result.seeds(p).next().unwrap(),
                    result.seeds(p).nth(1).unwrap(),
                );
                // Problems searched straight are not optimized.
                if !spline.valid || seed.path.is_empty() {
                    continue;
                }
                compared += 1;
                assert!(
                    seed.path == spline.path && seed.valid && seed.length == spline.length,
                    "{}, {case}: problem {p}'s searched spline is valid at {} rad; its unmoved copy \
                     valid {} at {} rad",
                    d.name(),
                    spline.length,
                    seed.valid,
                    seed.length
                );
            }
            assert!(compared > 0, "{}, {case}: nothing optimized", d.name());
        }
    }
}

/// Joint-space distance.
fn apart(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f32>()
        .sqrt()
}

/// The spline through control points `cp` (`[points, n]`) sampled as searched splines are checked:
/// every span at `per_span` evenly spaced points, or at more where it moves farther, so that
/// neighbouring samples lie at most `spacing` apart; then its end.
fn checked_samples(cp: &[f32], n: usize, per_span: usize, spacing: f32) -> Vec<f32> {
    let point = |i: usize| &cp[i * n..(i + 1) * n];
    let mut out = vec![];
    for span in 0..cp.len() / n - 3 {
        // At most three times the span's Bezier control polygon's longest edge per unit of u.
        let speed = (0.5 * apart(point(span), point(span + 2)))
            .max(apart(point(span + 1), point(span + 2)))
            .max(0.5 * apart(point(span + 1), point(span + 3)));
        let count = per_span.max((speed / spacing).ceil() as usize);
        for s in 0..count {
            let w = basis(s as f64 / count as f64);
            let q = (0..n).map(|j| {
                (0..4)
                    .map(|i| w[i] as f32 * cp[(span + i) * n + j])
                    .sum::<f32>()
            });
            out.extend(q);
        }
    }
    out.extend_from_slice(point(cp.len() / n - 1));
    out
}

/// Optimized seeds are valid exactly where they keep the spline margin from the world (2 mm, ramped
/// from the curve's ends) and are clear of themselves, at the samples searched splines are checked
/// at. Optimization pulls seeds to reaches under a slab taut along its edge, and the margin alone
/// rejects some.
#[test]
fn optimized_seeds_are_valid_where_they_keep_the_spline_margin() {
    const MARGIN: f32 = 0.002;
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let (slab, under) = reaches_under_a_slab(&robot);
    let o = PlanOptions {
        seeds: 8,
        // Part way, more of them sit within the margin.
        iterations: 30,
        ..Default::default()
    };
    let (k, spacing) = (o.validate_substeps, o.shortcut.resolution);
    let near = CollisionWeights {
        margin: 0.01,
        ..CollisionWeights::NONE
    };
    for d in common::devices(&robot) {
        let worlds = d.upload(std::slice::from_ref(&slab)).unwrap();
        let result = batchplan::plan(&d, &worlds, &under, &o).unwrap();
        let (mut kept, mut short) = (0, 0);
        for p in 0..under.len() {
            // Seed 0 is the searched path.
            let optimized =
                (result.seeds(p).enumerate().skip(1)).filter(|(_, seed)| !seed.path.is_empty());
            for (index, seed) in optimized {
                let q = checked_samples(seed.path, n, k, spacing);
                let items = q.len() / n;
                let e = d
                    .evaluate(&worlds, &vec![WorldId(0); items], &q, &near)
                    .unwrap();
                let ends = [&q[..n], &q[q.len() - n..]];
                let (mut excess, mut clear) = (f32::INFINITY, true);
                for (i, s) in q.chunks(n).enumerate() {
                    let from_end = apart(s, ends[0]).min(apart(s, ends[1]));
                    let margin = MARGIN * (from_end / o.shortcut.clearance_ramp).min(1.0);
                    let (world, own) = (e.world_clearance[i], e.self_clearance[i]);
                    excess = excess.min((world - margin).min(own));
                    clear &= world >= 0.0 && own >= 0.0;
                }
                // Rounding decides within a hundredth of a millimeter.
                if excess.abs() < 1e-5 {
                    continue;
                }
                assert_eq!(
                    seed.valid,
                    excess > 0.0,
                    "{}: problem {p}'s seed {index} keeps {excess} m past the margin",
                    d.name()
                );
                kept += usize::from(excess > 0.0);
                short += usize::from(excess < 0.0 && clear);
            }
        }
        assert!(
            kept > 0 && short > 0,
            "{}: {kept} seeds keep the margin, {short} clear of the world do not",
            d.name()
        );
    }
}

/// Repairs keep their own weights: without optimization seeds, plans do not depend on the
/// optimization's.
#[test]
fn plans_without_seeds_ignore_the_optimization_weights() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let (scene, problems) = common::reaches(&robot);
    let cpu = Device::cpu(&robot).unwrap();
    let worlds = cpu.upload(&scene).unwrap();
    let rest = batchplan::plan(&cpu, &worlds, &problems, &PlanOptions::default()).unwrap();
    let mut state = JointState::new(n);
    let moving: Vec<PlanProblem> = (rest.iter().zip(&problems))
        .filter_map(|(planned, problem)| Some((planned.ok()?, problem)))
        .map(|(planned, problem)| {
            let trajectory = Trajectory::try_new(&robot, planned.path, 1.0).unwrap();
            trajectory.at(0.4 * trajectory.duration(), &mut state);
            let motion = StartMotion {
                velocity: state.velocity.clone(),
                acceleration: state.acceleration.clone(),
            };
            PlanProblem {
                start: state.position.clone(),
                start_motion: Some(motion),
                ..problem.clone()
            }
        })
        .collect();
    let weighed = PlanOptions {
        acceleration_weight: 0.5,
        velocity_weight: 40.0,
        collision: CollisionWeights {
            margin: 0.003,
            ..PlanOptions::default().collision
        },
        ..Default::default()
    };
    let a = batchplan::plan(&cpu, &worlds, &moving, &PlanOptions::default()).unwrap();
    let b = batchplan::plan(&cpu, &worlds, &moving, &weighed).unwrap();
    for p in 0..moving.len() {
        assert_eq!(
            a.seeds(p).map(|seed| seed.path).collect::<Vec<_>>(),
            b.seeds(p).map(|seed| seed.path).collect::<Vec<_>>(),
            "the optimization's weights changed plans without seeds"
        );
    }
}
