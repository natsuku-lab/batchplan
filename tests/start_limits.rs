//! Opt-in correction of measured starts at joint limits, before the usual planning checks.

#[path = "../examples/common/mod.rs"]
mod common;

use std::collections::HashMap;

use batchplan::{
    Error, Hand, HandConstraint, Handover, Held, Obstacle, ObstacleId, Pick, Place, PlanFailure,
    PlanOptions, PlanProblem, Pose, Robot, RobotOptions, StartMotion, TaskOptions, TaskStep,
    ToolPath, ToolPathOptions, ToolPathStop, World, WorldId,
};
use glam::{Quat, Vec3};

const TOLERANCE: f32 = 0.001;

fn robot() -> Robot {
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
            ..RobotOptions::default()
        },
    )
    .unwrap()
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

fn options() -> PlanOptions {
    PlanOptions {
        start_limit_tolerance: TOLERANCE,
        ..PlanOptions::default()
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
    for device in common::devices(&robot) {
        let worlds = device.upload(&[World::default()]).unwrap();
        input(batchplan::plan(
            &device,
            &worlds,
            &problems,
            &PlanOptions::default(),
        ));
        let result = batchplan::plan(&device, &worlds, &problems, &options()).unwrap();
        let expected =
            batchplan::plan(&device, &worlds, &explicit, &PlanOptions::default()).unwrap();
        assert_eq!(
            result.solved().count(),
            problems.len(),
            "all corrected free-space paths must solve"
        );
        assert_eq!(
            result.paths, expected.paths,
            "correction must precede seeding and planning"
        );
        for (actual, expected) in result.problems.iter().zip(&explicit) {
            assert_eq!(
                actual.start, expected.start,
                "results retain the configuration actually planned"
            );
            assert_eq!(
                actual.start[spin], 7.0,
                "continuous joints must not be wrapped or clamped"
            );
            assert_eq!(actual.start_motion, expected.start_motion);
        }
        // Within the tolerance and no farther, of a start alone: past it, a start that is no
        // number, a held joint's start, and a goal are refused, not moved.
        let o = PlanOptions {
            start_limit_tolerance: 0.125,
            ..options()
        };
        for at in [1.125f32, -1.125] {
            let mut problem = PlanProblem::new(corrected.clone(), corrected.clone());
            problem.start[hinge] = at;
            let result = batchplan::plan(&device, &worlds, &[problem.clone()], &o).unwrap();
            assert_eq!(result.problems[0].start[hinge], at.signum());
            problem.start[hinge] = at + at.signum() * f32::EPSILON;
            input(batchplan::plan(&device, &worlds, &[problem], &o));
        }
        let mut lost = PlanProblem::new(corrected.clone(), corrected.clone());
        lost.start[spin] = f32::NAN;
        input(batchplan::plan(&device, &worlds, &[lost], &options()));
        let mut short = corrected.clone();
        short[hinge] = 1.0f32.next_down();
        let mut held = PlanProblem::new(measured.clone(), short);
        held.hold.push(hinge);
        input(batchplan::plan(&device, &worlds, &[held], &options()));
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
        let o_tol = PlanOptions {
            start_limit_tolerance: 0.02,
            ..PlanOptions::default()
        };
        let res_copy = batchplan::plan(&device, &worlds, &[held_copy], &o_tol).unwrap();
        assert!(
            res_copy.best(0).is_some(),
            "held joint copied from raw start must plan"
        );
        assert_eq!(res_copy.problems[0].start[hinge], 1.0);
        assert_eq!(res_copy.problems[0].goal.joints().unwrap()[hinge], 1.0);
        let mut past = corrected.clone();
        past[hinge] = 1.0f32.next_up();
        let beyond = PlanProblem::new(corrected.clone(), past);
        input(batchplan::plan(&device, &worlds, &[beyond], &options()));
        let paths = [path(&robot, measured.clone())];
        input(batchplan::follow(
            &device,
            &worlds,
            &paths,
            &ToolPathOptions::default(),
        ));
        let followed = batchplan::follow(
            &device,
            &worlds,
            &paths,
            &ToolPathOptions {
                start_limit_tolerance: TOLERANCE,
                ..ToolPathOptions::default()
            },
        )
        .unwrap();
        let manual = batchplan::follow(
            &device,
            &worlds,
            &[path(&robot, corrected.clone())],
            &ToolPathOptions::default(),
        )
        .unwrap();
        assert_eq!(
            followed.fraction,
            vec![1.0],
            "the fixture must follow a real path"
        );
        assert_eq!(followed.paths, manual.paths);
        assert_eq!(followed.problems[0].start, corrected);
    }
    assert_eq!(
        problems[0].start[hinge],
        1.0f32.next_up(),
        "caller-owned inputs stay intact"
    );
}

/// A corrected start is checked as any other: for collisions and constraints, by plans and tool
/// paths, and by every task, whose result keeps the start corrected.
#[test]
fn corrected_starts_still_undergo_collision_and_constraint_checks() {
    let robot = robot();
    let corrected = start(&robot);
    let mut measured = corrected.clone();
    measured[joint(&robot, "hinge")] = 1.0f32.next_up();
    let pose = robot.ee_pose(&corrected, Hand(0));
    let obstacle = Obstacle::Sphere {
        center: pose.position,
        radius: 0.1,
    };
    for device in common::devices(&robot) {
        let worlds = device
            .upload(&[World::new(vec![obstacle.clone()]), World::default()])
            .unwrap();
        let mut problem = PlanProblem::new(measured.clone(), corrected.clone());
        let result = batchplan::plan(&device, &worlds, &[problem.clone()], &options()).unwrap();
        assert!(
            matches!(&result.failures[0], Some(PlanFailure::StartCollides { contacts }) if !contacts.is_empty()),
            "a corrected colliding start must still fail"
        );
        let followed = batchplan::follow(
            &device,
            &worlds,
            &[path(&robot, measured.clone())],
            &ToolPathOptions {
                start_limit_tolerance: TOLERANCE,
                ..ToolPathOptions::default()
            },
        )
        .unwrap();
        assert!(
            matches!(followed.stopped[0], Some(ToolPathStop::Collision { .. })),
            "follow must still check collision"
        );
        problem.world = WorldId(1);
        let mut away = pose;
        away.position += Vec3::Z;
        problem.constraints.push(HandConstraint {
            position: Vec3::splat(0.01),
            ..HandConstraint::new(Hand(0), away)
        });
        input(batchplan::plan(&device, &worlds, &[problem], &options()));
    }
    // So does every task.
    let object = Obstacle::Sphere {
        center: Vec3::ZERO,
        radius: 0.01,
    };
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
    };
    let o = TaskOptions {
        plan: options(),
        ..TaskOptions::default()
    };
    for device in common::devices(&robot) {
        let barrier = Obstacle::Sphere {
            center: pose.position,
            radius: 0.1,
        };
        let worlds = device
            .upload(&[
                World::new(vec![
                    barrier.clone(),
                    object.placed(Pose::new(Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY)),
                ]),
                World::new(vec![barrier]),
            ])
            .unwrap();
        input(batchplan::pick(
            &device,
            &worlds,
            std::slice::from_ref(&pick),
            &TaskOptions::default(),
        ));
        input(batchplan::place(
            &device,
            &worlds,
            std::slice::from_ref(&place),
            &TaskOptions::default(),
        ));
        input(batchplan::handover(
            &device,
            &worlds,
            std::slice::from_ref(&handover),
            &TaskOptions::default(),
        ));
        let picked = batchplan::pick(&device, &worlds, std::slice::from_ref(&pick), &o).unwrap();
        let placed = batchplan::place(&device, &worlds, std::slice::from_ref(&place), &o).unwrap();
        let passed =
            batchplan::handover(&device, &worlds, std::slice::from_ref(&handover), &o).unwrap();
        for actual in [
            &picked.problems[0].start,
            &placed.problems[0].start,
            &passed.problems[0].start,
        ] {
            assert_eq!(
                actual, &corrected,
                "task results retain their corrected starts"
            );
        }
        for outcome in [
            &picked.outcomes[0],
            &placed.outcomes[0],
            &passed.outcomes[0],
        ] {
            let failure = outcome.as_ref().unwrap_err();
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
        assert_eq!(picked.problems[0].start, corrected);
        assert_eq!(placed.problems[0].start, corrected);
        for outcome in [&picked.outcomes[0], &placed.outcomes[0]] {
            let failure = outcome.as_ref().unwrap_err();
            assert_eq!(
                failure.at(TaskStep::Start),
                0,
                "a task without transit skips the start collision check"
            );
        }
    }
}
