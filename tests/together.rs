//! An in-flight arm retains its clock when a separate arm starts a new move.
#[path = "../examples/common/mod.rs"]
mod common;

use batchplan::{
    Device, Hand, JointState, PlanFailure, PlanOptions, PlanProblem, Timing, Trajectory, World,
    WorldId,
};

#[test]
fn ongoing_joints_keep_their_clock_in_a_mixed_batch() {
    let robot =
        common::planar_carts(&[(0., 0.), (0., 2.)], vec!["cart0".into(), "cart1".into()]).unwrap();
    let start = robot.default_q();
    let n = robot.dof();
    let busy = robot.hand_joints(Hand(0));
    let free = robot.hand_joints(Hand(1));
    let mut cp = start.repeat(8);
    for (q, x) in cp.chunks_mut(n).zip([0., 0., 0., 0.1, 0.8, 1., 1., 1.]) {
        q[busy[0]] = x;
    }
    let old = Trajectory::time(&robot, &cp, &Timing::default()).unwrap();
    let elapsed = old.duration() * 0.213;
    let mut q = JointState::new(n);
    old.at(elapsed, &mut q);
    assert!(
        q.velocity[busy[0]] > 0.,
        "the retained arm is already moving"
    );
    let mut goal = q.position.clone();
    goal[free[0]] += 0.3;
    let p = PlanProblem {
        hold: busy.clone(),
        ongoing: Some((old.clone(), elapsed)),
        ..PlanProblem::new(&q.position[..], goal.clone())
    };
    let measured = PlanProblem {
        start_motion: Some(batchplan::StartMotion {
            velocity: q.velocity.clone(),
            acceleration: q.acceleration.clone(),
        }),
        ..p.clone()
    };
    let bad = PlanProblem {
        world: WorldId(1),
        ..p.clone()
    };
    let obstacle = batchplan::Obstacle::sphere(glam::Vec3::X * 0.65, 0.15);
    for d in common::devices(&robot) {
        let w = d
            .upload(&[World::default(), World::new(vec![obstacle.clone()])])
            .unwrap();
        let plans = batchplan::plan(
            &d,
            &w,
            &[bad.clone(), measured.clone(), p.clone()],
            &PlanOptions::default(),
        )
        .unwrap();
        assert!(
            matches!(plans.at(0),Err(PlanFailure::MotionConflict{contacts,..}) if !contacts.is_empty()),
            "the busy cart crosses the obstacle: {:?}",
            plans.at(0)
        );
        let t = plans.at(1).unwrap().trajectory.unwrap();
        assert_eq!(
            t,
            plans.at(2).unwrap().trajectory.unwrap(),
            "supplying the measured busy joints preserves the same command"
        );
        let mut before = JointState::new(n);
        let mut after = JointState::new(n);
        for k in 0..=139 {
            let time = t.duration() * k as f32 / 139.;
            old.at(elapsed + time, &mut before);
            t.at(time, &mut after);
            for &j in &busy {
                assert_eq!(
                    [
                        before.position[j],
                        before.velocity[j],
                        before.acceleration[j]
                    ],
                    [after.position[j], after.velocity[j], after.acceleration[j]],
                    "the original motion at {time}"
                );
            }
        }
        old.at(elapsed, &mut before);
        before.position.clone_from(&p.start);
        t.check(&robot, Some(&before)).unwrap();
        assert_eq!(
            t.end()[free[0]],
            goal[free[0]],
            "the new arm reaches its goal"
        );
        let replay: Trajectory = serde_json::from_str(&serde_json::to_string(t).unwrap()).unwrap();
        assert_eq!(
            &replay, t,
            "the published trajectory keeps both clocks across serialization"
        );
    }
}

#[test]
fn an_independent_goal_arrives_early_and_one_active_arm_keeps_its_path() {
    let robot = common::two_pandas().unwrap();
    let d = Device::cpu(&robot).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let start = robot.default_q();
    let a = robot.hand_joints(Hand(0))[0];
    let b = robot.hand_joints(Hand(1))[0];
    let mut goal = start.to_vec();
    goal[a] += 0.32;
    let one = PlanProblem::new(start, goal.clone());
    goal[b] += 0.03;
    let poses = batchplan::Goal::Poses(
        (0..robot.hands())
            .map(|h| Some(robot.ee_pose(&goal, Hand(h))))
            .collect(),
    );
    let single_pose = batchplan::Goal::Poses(vec![Some(robot.ee_pose(&goal, Hand(0))), None]);
    let plans = batchplan::plan(
        &d,
        &w,
        &[
            one,
            PlanProblem::new(start, goal.clone()),
            PlanProblem::new(start, poses),
            PlanProblem::new(start, single_pose),
        ],
        &PlanOptions::default(),
    )
    .unwrap();
    assert!(
        plans.at(0).unwrap().trajectory.is_none(),
        "one moving arm keeps its original spline"
    );
    let t = plans.at(1).unwrap().trajectory.unwrap();
    let mut q = JointState::new(robot.dof());
    t.at(0.75 * t.duration(), &mut q);
    assert_eq!(q.position[b], goal[b], "shorter move has arrived");
    assert!(q.position[a] < goal[a], "the other arm is still travelling");
    let posed = plans
        .at(2)
        .unwrap()
        .trajectory
        .expect("both hand goals receive executable timing");
    let end = posed.end();
    posed.at(posed.duration() * 0.85, &mut q);
    assert!(
        robot
            .hand_joints(Hand(1))
            .iter()
            .all(|&j| q.position[j] == end[j]),
        "the shorter Cartesian goal has arrived"
    );
    assert!(
        q.position[a] != end[a],
        "the longer Cartesian move is still travelling"
    );
    assert!(
        plans.at(3).unwrap().trajectory.is_none(),
        "one pose target keeps its original path"
    );
}

#[test]
fn independent_arms_keep_a_moving_start_and_finish_on_their_own_clocks() {
    let robot =
        common::planar_carts(&[(0., 0.), (0., 2.)], vec!["cart0".into(), "cart1".into()]).unwrap();
    let d = Device::cpu(&robot).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let start = robot.default_q();
    let (a, b) = (robot.hand_joints(Hand(0))[0], robot.hand_joints(Hand(1))[0]);
    let mut goal = start.to_vec();
    goal[a] += 0.65;
    goal[b] += 0.035;
    let mut state = JointState::new(robot.dof());
    state.position.clone_from_slice(start);
    state.velocity[a] = 0.08;
    let motion = batchplan::StartMotion {
        velocity: state.velocity.clone(),
        acceleration: state.acceleration.clone(),
    };
    let p = PlanProblem {
        start_motion: Some(motion),
        ..PlanProblem::new(start, goal.clone())
    };
    let plans = batchplan::plan(&d, &w, &[p], &PlanOptions::default()).unwrap();
    let answer = plans.at(0).unwrap();
    let t = answer
        .trajectory
        .expect("independent timing from measured velocity");
    t.check(&robot, Some(&state)).unwrap();
    t.at(t.duration() * 0.85, &mut state);
    assert_eq!(state.position[b], goal[b], "the shorter move has arrived");
    assert!(
        state.position[a] < goal[a],
        "the longer move is still in flight"
    );
}

#[test]
fn a_goal_occupied_at_release_clears_on_the_running_arms_clock() {
    let robot =
        common::planar_carts(&[(0., 0.), (-1., 0.)], vec!["cart0".into(), "cart1".into()]).unwrap();
    let d = Device::cpu(&robot).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let start = robot.default_q();
    let busy = robot.hand_joints(Hand(0));
    let free = robot.hand_joints(Hand(1));
    let mut end = start.to_vec();
    end[busy[0]] = 1.;
    let old = batchplan::plan(
        &d,
        &w,
        &[PlanProblem::new(start, end)],
        &PlanOptions::default(),
    )
    .unwrap();
    let t = Trajectory::time(&robot, old.at(0).unwrap().path, &Timing::default()).unwrap();
    let mut goal = start.to_vec();
    goal[free[0]] = 1.;
    let parked = PlanProblem {
        hold: busy,
        ..PlanProblem::new(start, goal)
    };
    let running = PlanProblem {
        ongoing: Some((t, 0.)),
        ..parked.clone()
    };
    let plans = batchplan::plan(&d, &w, &[parked, running], &PlanOptions::default()).unwrap();
    assert!(
        plans.at(0).is_err(),
        "the parked cart occupies the new goal"
    );
    let arrived = plans
        .at(1)
        .expect("the running cart vacates the goal")
        .trajectory
        .unwrap()
        .end();
    assert_eq!(
        (arrived[free[0]], arrived[robot.hand_joints(Hand(0))[0]]),
        (1., 1.),
        "both commands finish"
    );
}
