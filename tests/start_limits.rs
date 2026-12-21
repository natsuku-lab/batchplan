//! Correction of measured starts a hair past their joint limits (`RobotOptions::limit_tolerance`),
//! before the usual planning checks.

#[path = "../examples/common/mod.rs"]
mod common;

use std::collections::HashMap;

use batchplan::{
    Device, Error, Follower, Hand, HandConstraint, Handover, Held, IkOptions, IkProblem,
    JointState, Obstacle, ObstacleId, Pick, Place, PlanFailure, PlanOptions, PlanProblem, Pose,
    Robot, RobotOptions, StartMotion, TaskOptions, TaskStep, ToolPath, ToolPathOptions,
    ToolPathStop, Trajectory, World, WorldId,
};
use glam::{Quat, Vec3};

/// The robot with the default `limit_tolerance`, 1 mrad.
fn robot() -> Robot {
    within(RobotOptions::default().limit_tolerance)
}

/// The robot that forgives a start `tolerance` past a limit.
fn within(tolerance: f32) -> Robot {
    Robot::from_urdf(
        r#"<robot name="limits">
          <link name="base"/><link name="arm"/><link name="carriage"/>
          <link name="tip"><collision><geometry><sphere radius="0.02"/></geometry></collision></link>
          <link name="other_tip"/>
          <joint name="hinge" type="revolute">
            <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
            <limit lower="-1" upper="1" effort="10" velocity="1"/>
          </joint>
          <joint name="slide" type="prismatic">
            <parent link="arm"/><child link="carriage"/><origin xyz="1 0 0"/><axis xyz="1 0 0"/>
            <limit lower="-1" upper="1" effort="10" velocity="1"/>
          </joint>
          <joint name="spin" type="continuous">
            <parent link="carriage"/><child link="tip"/><axis xyz="0 0 1"/>
            <limit effort="10" velocity="1"/>
          </joint>
          <joint name="other" type="prismatic">
            <parent link="base"/><child link="other_tip"/><origin xyz="0 0 2"/><axis xyz="0 1 0"/>
            <limit lower="-1" upper="1" effort="10" velocity="1"/>
          </joint>
        </robot>"#,
        &RobotOptions {
            ee_links: vec!["tip".into(), "other_tip".into()],
            limit_tolerance: tolerance,
            ..RobotOptions::default()
        },
    )
    .unwrap()
}

#[test]
fn invalid_limit_tolerances_are_input_errors_before_loading() {
    let part = batchplan::Part {
        path: "missing.urdf".into(),
        prefix: String::new(),
        base: Pose::IDENTITY,
    };
    for value in [-0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let options = RobotOptions {
            limit_tolerance: value,
            ..RobotOptions::default()
        };
        for result in [
            Robot::load(&part.path, &options),
            Robot::assemble(std::slice::from_ref(&part), &options),
            Robot::from_urdf("", &options),
        ] {
            assert!(
                matches!(result, Err(Error::Input(ref message)) if message.contains("limit_tolerance") && message.contains(&value.to_string())),
                "every loader must identify the invalid tolerance {value} before reading the robot"
            );
        }
    }
}

fn joint(robot: &Robot, name: &str) -> usize {
    robot.joint_names().iter().position(|n| n == name).unwrap()
}

fn start(robot: &Robot) -> Vec<f32> {
    let mut q = robot.default_q().to_vec();
    q[joint(robot, "hinge")] = 1.0;
    q[joint(robot, "slide")] = 0.2;
    q[joint(robot, "spin")] = 7.0;
    q
}

/// Asserts that `result` is an input error.
fn input<T>(result: Result<T, Error>) {
    match result {
        Err(Error::Input(_)) => {}
        Err(error) => panic!("expected an input error, got {error}"),
        Ok(_) => panic!("invalid input was accepted"),
    }
}

fn path(robot: &Robot, q: Vec<f32>) -> ToolPath {
    let mut goal = start(robot);
    goal[joint(robot, "slide")] = 0.3;
    ToolPath {
        hold: vec![
            joint(robot, "hinge"),
            joint(robot, "spin"),
            joint(robot, "other"),
        ],
        ..ToolPath::new(q, Hand(0), vec![robot.ee_pose(&goal, Hand(0))])
    }
}

#[test]
fn corrected_batches_match_explicit_starts_and_keep_continuous_and_held_joints() {
    let robot = robot();
    let (hinge, slide, spin) = (
        joint(&robot, "hinge"),
        joint(&robot, "slide"),
        joint(&robot, "spin"),
    );
    let corrected = start(&robot);
    assert!(
        corrected[spin] > robot.upper()[spin],
        "the continuous joint must exercise its unbounded range"
    );
    let mut measured = corrected.clone();
    measured[hinge] = 1.0f32.next_up();
    let mut goal = corrected.clone();
    goal[slide] = 0.4;
    let first = PlanProblem {
        hold: vec![hinge, spin],
        ..PlanProblem::new(measured.clone(), goal.clone())
    };
    let mut second = PlanProblem::new(corrected.clone(), goal.clone());
    second.start[slide] = (-1.0f32).next_down();
    // Moving inward from past its limit: its velocity and acceleration are kept.
    let mut motion = StartMotion {
        velocity: vec![0.0; robot.dof()],
        acceleration: vec![0.0; robot.dof()],
    };
    motion.velocity[hinge] = -0.2;
    motion.acceleration[hinge] = 0.05;
    let mut inward = corrected.clone();
    inward[hinge] = 0.5;
    let moving = PlanProblem {
        start_motion: Some(motion.clone()),
        ..PlanProblem::new(measured.clone(), inward)
    };
    let problems = [
        first,
        second,
        PlanProblem::new(corrected.clone(), goal),
        moving,
    ];
    let mut explicit = problems.clone();
    explicit[0].start[hinge] = 1.0;
    explicit[1].start[slide] = -1.0;
    explicit[3].start[hinge] = 1.0;
    let strict = within(0.0);
    let o = PlanOptions::default();
    for (device, strict) in common::devices(&robot)
        .into_iter()
        .zip(common::devices(&strict))
    {
        let worlds = device.upload(&[World::default()]).unwrap();
        for (velocity, acceleration) in [(0.1, 0.0), (0.0, -0.1)] {
            let mut moving = motion.clone();
            moving.velocity[hinge] = velocity;
            moving.acceleration[hinge] = acceleration;
            let still = PlanProblem {
                hold: vec![hinge],
                start_motion: Some(moving),
                ..PlanProblem::new(corrected.as_slice(), corrected.as_slice())
            };
            let result = batchplan::plan(&device, &worlds, &[still], &o);
            assert!(
                matches!(result, Err(Error::Input(ref message)) if message.contains("hinge")),
                "holding a moving hinge must identify it as invalid input"
            );
        }
        let strict_worlds = strict.upload(&[World::default()]).unwrap();
        let strict_result = batchplan::plan(&strict, &strict_worlds, &problems, &o);
        let detail = format!(
            "start joint {hinge} (hinge) at {} leaves the joint limits [-1, 1]",
            measured[hinge]
        );
        assert!(
            matches!(strict_result, Err(Error::Input(ref message)) if message.contains(&detail)),
            "strict starts must identify the joint, value and bounds: {strict_result:?}"
        );
        let result = batchplan::plan(&device, &worlds, &problems, &o).unwrap();
        let expected =
            batchplan::plan(&device, &worlds, &explicit, &PlanOptions::default()).unwrap();
        assert_eq!(
            result.iter().filter(Result::is_ok).count(),
            problems.len(),
            "all corrected free-space paths must solve"
        );
        for p in 0..problems.len() {
            assert_eq!(
                result.seeds(p).collect::<Vec<_>>(),
                expected.seeds(p).collect::<Vec<_>>(),
                "correction must precede seeding and planning"
            );
        }
        // A path from rest starts at its first control point; one from a moving start before it.
        let from_rest = result
            .iter()
            .zip(&explicit)
            .filter(|(_, expected)| expected.start_motion.is_none());
        for (actual, expected) in from_rest {
            let start = &actual.unwrap().path[..robot.dof()];
            assert_eq!(
                start,
                &expected.start[..],
                "paths start at the configuration actually planned"
            );
            assert_eq!(
                start[spin], 7.0,
                "continuous joints must not be wrapped or clamped"
            );
        }
        // Within the tolerance and no farther, of a start alone: past it, a start that is no
        // number, a held joint's start, and a goal are refused, not moved.
        let wide = within(0.125);
        let wide = common::devices(&wide).into_iter().next().unwrap();
        let wide_worlds = wide.upload(&[World::default()]).unwrap();
        for at in [1.125f32, -1.125] {
            let mut problem = PlanProblem::new(corrected.clone(), corrected.clone());
            problem.start[hinge] = at;
            let result = batchplan::plan(&wide, &wide_worlds, &[problem.clone()], &o).unwrap();
            assert_eq!(result.at(0).unwrap().path[hinge], at.signum());
            problem.start[hinge] = at + at.signum() * f32::EPSILON;
            input(batchplan::plan(&wide, &wide_worlds, &[problem], &o));
        }
        let mut lost = PlanProblem::new(corrected.clone(), corrected.clone());
        lost.start[spin] = f32::NAN;
        input(batchplan::plan(&device, &worlds, &[lost], &o));
        let mut short = corrected.clone();
        short[hinge] = 1.0f32.next_down();
        let mut held = PlanProblem::new(measured.clone(), short);
        held.hold.push(hinge);
        input(batchplan::plan(&device, &worlds, &[held], &o));
        // A joint goal copied from a raw measured start past its limit (within tolerance) on a
        // held joint clamps both start and held goal together, avoiding the hold+limit catch-22.
        let mut raw_past = corrected.clone();
        raw_past[hinge] = 1.005;
        let mut goal_copy = raw_past.clone();
        goal_copy[slide] = 0.4;
        let held_copy = PlanProblem {
            hold: vec![hinge, spin],
            ..PlanProblem::new(raw_past, goal_copy)
        };
        let loose = within(0.02);
        let loose = common::devices(&loose).into_iter().next().unwrap();
        let loose_worlds = loose.upload(&[World::default()]).unwrap();
        let res_copy = batchplan::plan(&loose, &loose_worlds, &[held_copy], &o).unwrap();
        assert!(
            res_copy.at(0).is_ok(),
            "held joint copied from raw start must plan"
        );
        let planned = res_copy.at(0).unwrap().path;
        assert_eq!(planned[hinge], 1.0);
        assert_eq!(planned[planned.len() - robot.dof() + hinge], 1.0);
        let mut past = corrected.clone();
        past[hinge] = 1.0f32.next_up();
        let beyond = PlanProblem::new(corrected.clone(), past);
        input(batchplan::plan(&device, &worlds, &[beyond], &o));
        let paths = [path(&robot, measured.clone())];
        let along = ToolPathOptions::default();
        input(batchplan::follow(&strict, &strict_worlds, &paths, &along));
        let followed = batchplan::follow(&device, &worlds, &paths, &along).unwrap();
        let manual = batchplan::follow(
            &device,
            &worlds,
            &[path(&robot, corrected.clone())],
            &ToolPathOptions::default(),
        )
        .unwrap();
        let (followed, manual) = (&followed[0], &manual[0]);
        assert_eq!(
            followed.fraction, 1.0,
            "the fixture must follow a real path"
        );
        assert_eq!(followed.path, manual.path);
        assert_eq!(followed.path[..robot.dof()], corrected[..]);
    }
    assert_eq!(
        problems[0].start[hinge],
        1.0f32.next_up(),
        "caller-owned inputs stay intact"
    );
}

/// A corrected start is checked as any other: for collisions and constraints, by plans and tool
/// paths, and by every task.
#[test]
fn corrected_starts_still_undergo_collision_and_constraint_checks() {
    let robot = robot();
    let corrected = start(&robot);
    let mut measured = corrected.clone();
    measured[joint(&robot, "hinge")] = 1.0f32.next_up();
    let pose = robot.ee_pose(&corrected, Hand(0));
    let obstacle = Obstacle::sphere(pose.position, 0.1);
    for device in common::devices(&robot) {
        let worlds = device
            .upload(&[World::new(vec![obstacle.clone()]), World::default()])
            .unwrap();
        let mut problem = PlanProblem::new(measured.clone(), corrected.clone());
        let o = PlanOptions::default();
        let result = batchplan::plan(&device, &worlds, &[problem.clone()], &o).unwrap();
        assert!(
            matches!(result.at(0), Err(PlanFailure::StartCollides { contacts }) if !contacts.is_empty()),
            "a corrected colliding start must still fail"
        );
        let followed = batchplan::follow(
            &device,
            &worlds,
            &[path(&robot, measured.clone())],
            &ToolPathOptions::default(),
        )
        .unwrap();
        assert!(
            matches!(followed[0].stopped, Some(ToolPathStop::Collision { .. })),
            "follow must still check collision"
        );
        problem.world = WorldId(1);
        let mut away = pose;
        away.position += Vec3::Z;
        problem.constraints.push(HandConstraint {
            position: Vec3::splat(0.01),
            ..HandConstraint::new(Hand(0), away)
        });
        input(batchplan::plan(&device, &worlds, &[problem], &o));
    }
    // So does every task.
    let object = Obstacle::sphere(Vec3::ZERO, 0.01);
    let held = Held {
        parts: vec![],
        carries: vec![],
        touch_links: vec![],
        also: vec![],
        hand: Hand(0),
        object: object.clone(),
        grasp: Pose::IDENTITY,
        locked: HashMap::new(),
        spheres: Default::default(),
        payload: None,
    };
    let pick = Pick::new(measured.clone(), ObstacleId(1), vec![Pose::IDENTITY]);
    let place = Place {
        world: WorldId(1),
        ..Place::new(measured.clone(), held.clone(), vec![pose])
    };
    let handover = Handover {
        world: WorldId(1),
        start: measured,
        held,
        to: Hand(1),
        meetings: vec![pose],
        grasps: vec![Pose::IDENTITY],
        approach: 0.1,
        retreat: 0.1,
        constraints: vec![],
        enough: None,
        holding: vec![],
    };
    let o = TaskOptions::default();
    let strict = within(0.0);
    for (device, strict) in common::devices(&robot)
        .into_iter()
        .zip(common::devices(&strict))
    {
        let barrier = Obstacle::sphere(pose.position, 0.1);
        let scene = [
            World::new(vec![
                barrier.clone(),
                object.placed(Pose::new(Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY)),
            ]),
            World::new(vec![barrier]),
        ];
        let worlds = device.upload(&scene).unwrap();
        let strict_worlds = strict.upload(&scene).unwrap();
        input(batchplan::pick(
            &strict,
            &strict_worlds,
            std::slice::from_ref(&pick),
            &o,
        ));
        input(batchplan::place(
            &strict,
            &strict_worlds,
            std::slice::from_ref(&place),
            &o,
        ));
        input(batchplan::handover(
            &strict,
            &strict_worlds,
            std::slice::from_ref(&handover),
            &o,
        ));
        let picked = batchplan::pick(&device, &worlds, std::slice::from_ref(&pick), &o).unwrap();
        let placed = batchplan::place(&device, &worlds, std::slice::from_ref(&place), &o).unwrap();
        let passed =
            batchplan::handover(&device, &worlds, std::slice::from_ref(&handover), &o).unwrap();
        let failures = [
            picked[0].as_ref().unwrap_err(),
            placed[0].as_ref().unwrap_err(),
            passed[0].as_ref().unwrap_err(),
        ];
        for failure in failures {
            assert_eq!(
                failure.at(TaskStep::Start),
                failure.candidates.len(),
                "all candidates must still fail at their colliding start"
            );
            assert!(
                !failure.candidates.is_empty(),
                "the fixture must attempt a candidate"
            );
        }
        let alone_pick = Pick {
            transit: false,
            ..pick.clone()
        };
        let mut alone_place = Place {
            transit: false,
            ..place.clone()
        };
        alone_place.releases[0].pose.position += Vec3::Z;
        let picked = batchplan::pick(&device, &worlds, &[alone_pick], &o).unwrap();
        let placed = batchplan::place(&device, &worlds, &[alone_place], &o).unwrap();
        for failure in [
            picked[0].as_ref().unwrap_err(),
            placed[0].as_ref().unwrap_err(),
        ] {
            assert_eq!(
                failure.at(TaskStep::Start),
                0,
                "a task without transit skips the start collision check"
            );
        }
    }
}

#[test]
fn supplied_ik_seeds_obey_the_start_tolerance() {
    let robot = robot();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let q = start(&robot);
    let hinge = joint(&robot, "hinge");
    let options = IkOptions {
        seeds: 1,
        iterations: 0,
        ..Default::default()
    };
    let solve = |value| {
        let mut seed = q.clone();
        seed[hinge] = value;
        let problem = IkProblem {
            targets: vec![Some(robot.ee_pose(&q, Hand(0))), None],
            seed: Some(seed),
            hold: vec![hinge],
            ..IkProblem::new(Pose::IDENTITY)
        };
        batchplan::solve_ik(&device, &worlds, &[problem], &options)
    };
    let error = solve(1.5).expect_err("a seed far outside the limits must be refused");
    assert!(
        matches!(error, Error::Input(ref s) if s.contains("(hinge) at 1.5") && s.contains("[-1, 1]")),
        "{error}"
    );
    assert_eq!(solve(1.0005).unwrap().seeds(0).next().unwrap().q, &q);
}

#[test]
fn live_measurements_obey_the_start_tolerance() {
    let robot = robot();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let hinge = joint(&robot, "hinge");
    let state = |value| {
        let mut position = start(&robot);
        position[hinge] = value;
        JointState {
            position,
            ..JointState::new(robot.dof())
        }
    };
    let hand = Hand(0);
    let pose = robot.ee_pose(&state(1.0).position, hand);
    let servo = |value| {
        batchplan::servo(
            &device,
            &worlds,
            WorldId(0),
            &state(value),
            hand,
            pose,
            0.01,
        )
    };
    let points = robot.default_q().repeat(7);
    let trajectory = Trajectory::time(&robot, &points, &Default::default()).unwrap();
    let tick = |value| {
        let mut follower = Follower::try_new(
            &robot,
            WorldId(0),
            trajectory.clone(),
            0.0,
            Default::default(),
        )
        .unwrap();
        follower.tick(&device, &worlds, 0.0, Some(&state(value)))
    };
    for (call, error) in [("servo", servo(1.5).err()), ("tick", tick(1.5).err())] {
        assert!(
            matches!(&error, Some(Error::Input(s)) if s.contains("(hinge) at 1.5") && s.contains("[-1, 1]")),
            "{call}: {error:?}"
        );
    }
    let (near, at) = (servo(1.0005).unwrap(), servo(1.0).unwrap());
    assert_eq!(
        near.error, at.error,
        "servo measures the error from the corrected pose"
    );
    assert_eq!(near.state, at.state);
    assert_eq!(tick(1.0005).unwrap().state.position, state(1.0).position);
}

#[test]
fn constraints_require_a_unit_rotation() {
    let robot = robot();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let mut p = PlanProblem::new(start(&robot), start(&robot));
    let pose = Pose::new(Vec3::ZERO, Quat::IDENTITY * 0.75);
    p.constraints.push(HandConstraint::new(Hand(0), pose));
    let result = batchplan::plan(&device, &worlds, &[p], &Default::default());
    assert!(
        matches!(result, Err(Error::Input(ref s)) if s.contains("unit rotation")),
        "{result:?}"
    );
}
