//! An in-flight arm retains its clock when a separate arm starts a new move.
#[path = "../examples/common/mod.rs"]
mod common;

use batchplan::rng::Rng;
use batchplan::{
    Device, Error, FollowStatus, Follower, FollowerOptions, Goal, Hand, JointState, Keeps,
    Obstacle, PlanFailure, PlanOptions, PlanProblem, Robot, Stop, Timing, Trajectory, World,
    WorldId, Worlds,
};

/// Joint-space arc length measured independently from positions along the trajectory.
fn sampled_length(t: &Trajectory) -> f64 {
    let q = t.sample(256.).unwrap();
    let points = q.positions.chunks_exact(q.dof);
    points
        .clone()
        .zip(points.skip(1))
        .map(|(a, b)| {
            a.iter()
                .zip(b)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .sum()
}

#[test]
fn separate_clocks_preserve_the_length_of_the_returned_path() {
    let robot = common::planar_carts(
        &[(0., 0.), (0., 2.)],
        vec!["rail0".into(), "cart0".into(), "cart1".into()],
    )
    .unwrap();
    let start = robot.default_q();
    let cart = robot.hand_joints(Hand(1));
    let mut a = start.to_vec();
    a[cart[0]] = 0.6;
    a[cart[1]] = 0.14;
    a[robot.hand_joints(Hand(2))[0]] = 0.025;
    let mut b = start.to_vec();
    b[cart[0]] = 0.6183;
    let goals = [PlanProblem::new(start, a), PlanProblem::new(start, b)];
    for d in common::devices(&robot) {
        let w = d.upload(&[World::default()]).unwrap();
        let plans = batchplan::plan(&d, &w, &goals, &PlanOptions::default()).unwrap();
        let (a, b) = (plans.at(0).unwrap(), plans.at(1).unwrap());
        let path = Trajectory::time(&robot, a.path, &Timing::default()).unwrap();
        let geometry = sampled_length(&path);
        let executed = sampled_length(a.trajectory.expect("the second cart has its own clock"));
        assert!(
            geometry < f64::from(b.length) && f64::from(b.length) < executed,
            "the alternative lies between the searched and executed lengths"
        );
        assert!(
            (f64::from(a.length) - geometry).abs() < 1e-5 && a.length < b.length,
            "{}: reported {}, returned path {geometry}, executed {executed}",
            d.name(),
            a.length
        );
    }
}

fn cart_in_flight() -> (Robot, PlanProblem) {
    let robot =
        common::planar_carts(&[(0., 0.), (0., 2.)], vec!["cart0".into(), "cart1".into()]).unwrap();
    let busy = robot.hand_joints(Hand(0));
    let mut cp = robot.default_q().repeat(8);
    for (q, x) in cp
        .chunks_mut(robot.dof())
        .zip([0., 0., 0., 0.1, 0.8, 1., 1., 1.])
    {
        q[busy[0]] = x;
    }
    let old = Trajectory::time(&robot, &cp, &Timing::default()).unwrap();
    let elapsed = old.duration() * 0.213;
    let mut q = JointState::new(robot.dof());
    old.at(elapsed, &mut q);
    assert!(
        q.velocity[busy[0]] > 0.,
        "the retained arm is already moving"
    );
    let mut goal = q.position.clone();
    goal[robot.hand_joints(Hand(1))[0]] += 0.3;
    let problem = PlanProblem {
        start_motion: Some(batchplan::StartMotion {
            velocity: q.velocity,
            acceleration: q.acceleration,
        }),
        hold: busy,
        ongoing: Some((old, elapsed)),
        ..PlanProblem::new(q.position, goal)
    };
    (robot, problem)
}

#[test]
fn ongoing_joints_keep_their_clock_in_a_mixed_batch() {
    let (robot, measured) = cart_in_flight();
    let (old, elapsed) = measured.ongoing.as_ref().unwrap();
    let p = PlanProblem {
        start_motion: None,
        ..measured.clone()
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
        let answer = plans.at(1).unwrap();
        assert!(
            answer.path.is_empty() && answer.length == f32::INFINITY,
            "an ongoing motion has no retimable path"
        );
        let t = answer.trajectory.unwrap();
        assert_eq!(
            t,
            plans.at(2).unwrap().trajectory.unwrap(),
            "supplying the measured busy joints preserves the same command"
        );
        let mut before = JointState::new(robot.dof());
        let mut after = JointState::new(robot.dof());
        for k in 0..=139 {
            let time = t.duration() * k as f32 / 139.;
            old.at(elapsed + time, &mut before);
            t.at(time, &mut after);
            for &j in &p.hold {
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
        old.at(*elapsed, &mut before);
        before.position.clone_from(&p.start);
        t.check(&robot, Some(&before)).unwrap();
        let free = robot.hand_joints(Hand(1))[0];
        assert_eq!(
            t.end()[free],
            p.goal.joints().unwrap()[free],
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
fn ongoing_motion_rejects_foreign_worlds_and_invalid_hands() {
    use batchplan::{Error, Grip, HandConstraint, Held, Pose};

    let (robot, measured) = cart_in_flight();
    let cpu = Device::cpu(&robot).unwrap();
    let w = cpu.upload(&[World::default()]).unwrap();
    for other in common::devices(&robot) {
        let result = batchplan::plan(
            &other,
            &w,
            std::slice::from_ref(&measured),
            &Default::default(),
        );
        assert!(
            matches!(result, Err(Error::Input(_))),
            "{} accepted worlds uploaded to another device: {result:?}",
            other.name()
        );
    }

    let outside = Hand(robot.hands());
    let partner = Held {
        hand: Hand(0),
        object: Obstacle::sphere(glam::Vec3::ZERO, 0.02),
        grasp: Pose::IDENTITY,
        also: vec![Grip {
            hand: outside,
            grasp: Pose::IDENTITY,
        }],
        parts: vec![],
        touch_links: vec![],
        locked: Default::default(),
        spheres: Default::default(),
        carries: vec![],
        payload: None,
    };
    let invalid = [
        PlanProblem {
            constraints: vec![HandConstraint::new(outside, Pose::IDENTITY)],
            ..measured.clone()
        },
        PlanProblem {
            constraints: vec![HandConstraint {
                relative_to: Some(outside),
                ..HandConstraint::new(Hand(0), Pose::IDENTITY)
            }],
            ..measured.clone()
        },
        PlanProblem {
            holding: vec![partner],
            ..measured
        },
    ];
    for problem in invalid {
        let result = batchplan::plan(&cpu, &w, &[problem], &Default::default());
        assert!(
            matches!(result, Err(Error::Input(_))),
            "every hand named with the measured start must exist: {result:?}"
        );
    }
}

#[test]
fn blocked_endpoints_preserve_their_failures_and_seed_slots() {
    let robot = common::two_pandas().unwrap();
    let d = Device::cpu(&robot).unwrap();
    let ready = robot.default_q();
    let a = robot.hand_joints(Hand(0))[0];
    let b = robot.hand_joints(Hand(1));
    let mut moved = ready.to_vec();
    moved[a] += 1.2;
    moved[b[0]] += 0.3;
    let ball = Obstacle::sphere(robot.ee_pose(&moved, Hand(0)).position, 0.08);
    let w = d.upload(&[World::new(vec![ball])]).unwrap();

    // Arm 1's recording keeps arm 0 at the obstacle throughout.
    let mut end = moved.clone();
    end[b[0]] -= 0.2;
    let mut cp = moved.repeat(3);
    cp.extend(moved.iter().zip(&end).map(|(x, y)| x.midpoint(*y)));
    cp.extend(end.repeat(3));
    let source = Trajectory::time(&robot, &cp, &Timing::default()).unwrap();
    let mut goal = moved.clone();
    goal[a] -= 0.4;
    let mut clear = end.clone();
    clear[a] = ready[a];
    let starts = [ready, clear.as_slice()].concat();
    let contacts = d.contacts(&w, &[WorldId(0); 2], &starts, 0., &[]).unwrap();
    assert!(
        contacts.iter().all(Vec::is_empty),
        "each blocked-goal problem starts clear of the obstacle"
    );
    let duration = source.duration();
    let problems = [
        PlanProblem::new(ready, &moved[..]),
        PlanProblem::new(&moved[..], ready),
        PlanProblem {
            hold: b.clone(),
            ongoing: Some((source.clone(), 0.)),
            ..PlanProblem::new(moved, goal)
        },
        PlanProblem {
            hold: b,
            ongoing: Some((source, duration)),
            ..PlanProblem::new(clear, end)
        },
    ];
    let options = PlanOptions {
        seeds: 4,
        ..Default::default()
    };
    let plans = batchplan::plan(&d, &w, &problems, &options).unwrap();
    for i in 0..problems.len() {
        let answer = plans.at(i);
        let blocked = match i {
            0 | 3 => {
                matches!(answer, Err(PlanFailure::GoalCollides { contacts }) if !contacts.is_empty())
            }
            _ => {
                matches!(answer, Err(PlanFailure::StartCollides { contacts }) if !contacts.is_empty())
            }
        };
        assert!(
            blocked,
            "problem {i} must name its colliding endpoint and contact: {answer:?}"
        );
        assert!(
            plans.seeds(i).len() == 1 + options.seeds
                && plans.seeds(i).all(|s| {
                    !s.valid
                        && s.path.is_empty()
                        && s.trajectory.is_none()
                        && s.length == f32::INFINITY
                }),
            "a blocked endpoint leaves every requested seed empty"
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

/// The schedule every 2 ms: positions and velocities, checked free of contact on the way.
fn replay(d: &Device, w: &Worlds, world: WorldId, t: &Trajectory) -> Vec<JointState> {
    let n = d.robot().dof();
    let count = (t.duration() / 0.002).ceil() as usize + 1;
    let mut states = vec![JointState::new(n); count];
    let mut q = Vec::with_capacity(count * n);
    for (k, state) in states.iter_mut().enumerate() {
        t.at(k as f32 * 0.002, state);
        q.extend_from_slice(&state.position);
    }
    let contacts = d.contacts(w, &vec![world; count], &q, 0., &[]).unwrap();
    let hit = contacts.iter().position(|c| !c.is_empty());
    assert_eq!(hit, None, "the schedule stays free of contact");
    states
}

/// The samples at which `hand` rests at `stop`: the first and how many, in order of the stops.
fn rests(robot: &Robot, states: &[JointState], hand: Hand, stops: &[Stop]) -> Vec<(usize, usize)> {
    let joints = robot.hand_joints(hand);
    let at = |state: &JointState, stop: &Stop| {
        let near = |(&j, &v): (&usize, &f32)| {
            (state.position[j] - v).abs() < 1e-5 && state.velocity[j].abs() < 1e-4
        };
        joints.iter().zip(&stop.joints).all(near)
    };
    let mut from = 0;
    let mut found = Vec::new();
    for stop in stops {
        let first = (from..states.len())
            .find(|&k| at(&states[k], stop))
            .expect("the hand reaches each stop after the one before it");
        let count = states[first..].iter().take_while(|s| at(s, stop)).count();
        found.push((first, count));
        from = first + count;
    }
    found
}

fn stop(joints: [f32; 2], dwell: f32) -> Stop {
    Stop {
        joints: joints.to_vec(),
        dwell,
        path: None,
    }
}

#[test]
fn a_round_trips_length_is_independent_of_its_final_dwell() {
    let robot =
        common::planar_carts(&[(0., 0.), (0., 2.)], vec!["cart0".into(), "cart1".into()]).unwrap();
    let mut start = robot.default_q().to_vec();
    start[robot.hand_joints(Hand(0))[0]] = 0.25;
    let trips = [0., 300.].map(|dwell| {
        let route = vec![stop([0.35, 0.], 0.), stop([0.25, 0.], dwell)];
        PlanProblem::new(&start[..], Goal::Stops(vec![route, vec![]]))
    });
    for d in common::devices(&robot) {
        let w = d.upload(&[World::default()]).unwrap();
        let plans = batchplan::plan(&d, &w, &trips, &PlanOptions::default()).unwrap();
        for answer in plans.iter() {
            let length = answer.unwrap().length;
            assert!(
                (length - 0.2).abs() < 1e-5,
                "0.1 m out and 0.1 m back, got {length} m"
            );
        }
    }
}

#[test]
fn hands_cross_through_their_stops_one_waiting_for_the_other() {
    // Cart 0 crosses the origin upwards and comes back; cart 1 crosses it sideways, once.
    let robot = common::planar_carts(
        &[(0., -0.5), (-0.5, 0.)],
        vec!["cart0".into(), "cart1".into()],
    )
    .unwrap();
    let start = robot.default_q();
    let routes = vec![
        vec![stop([0., 1.], 0.3), stop([0., 0.], 0.)],
        vec![stop([1., 0.], 0.2)],
    ];
    let both = PlanProblem::new(start, Goal::Stops(routes.clone()));
    let mut apart = start.to_vec();
    apart[robot.hand_joints(Hand(1))[1]] = 0.4;
    let plain = PlanProblem::new(start, apart.clone());
    let alone = PlanProblem::new(start, Goal::Stops(vec![routes[0].clone(), vec![]]));
    let mut answers = Vec::new();
    for d in common::devices(&robot) {
        let w = d.upload(&[World::default()]).unwrap();
        let options = PlanOptions::default();
        let batch = [alone.clone(), plain.clone(), both.clone()];
        let plans = batchplan::plan(&d, &w, &batch, &options).unwrap();
        let single = batchplan::plan(&d, &w, std::slice::from_ref(&both), &options).unwrap();
        let answer = plans.at(2).unwrap();
        let t = answer.trajectory.unwrap();
        assert_eq!(
            answer.path, t.control_points,
            "the schedule supplies the fitted path"
        );
        assert!(
            (f64::from(answer.length) - sampled_length(t)).abs() < 1e-3,
            "the path length includes the outward and return legs"
        );
        assert_eq!(
            Some(t),
            single.at(0).unwrap().trajectory,
            "a schedule does not depend on the batch around it"
        );
        assert!(
            plans.at(1).unwrap().path.ends_with(&apart),
            "an ordinary problem in the same batch keeps its answer"
        );
        let states = replay(&d, &w, WorldId(0), t);
        let first = rests(&robot, &states, Hand(0), &routes[0]);
        let second = rests(&robot, &states, Hand(1), &routes[1]);
        assert!(
            first[0].1 >= 150 && second[0].1 >= 100,
            "each hand rests for its stop's dwell: {first:?} {second:?}"
        );
        // Both leaving at once meet at the origin. Cart 0 has two legs left, so cart 1 waits.
        let unhindered = plans.at(0).unwrap().trajectory.unwrap();
        let lone = rests(
            &robot,
            &replay(&d, &w, WorldId(0), unhindered),
            Hand(0),
            &routes[0],
        );
        assert_eq!(
            first[0].0, lone[0].0,
            "the hand with more left to do leaves at once"
        );
        assert!(
            second[0].0 > first[0].0 + 50,
            "the other waits for it to pass: {} then {}",
            first[0].0,
            second[0].0
        );
        answers.push(t.clone());
    }
    if let [cpu, gpu] = &answers[..] {
        assert_eq!(cpu, gpu, "both devices time one schedule");
    }
}

#[test]
fn a_curved_leg_keeps_its_own_fastest_timing() {
    let robot = common::planar_carts(&[(0., 0.)], vec!["cart0".into()]).unwrap();
    let d = Device::cpu(&robot).unwrap();
    let wall = Obstacle::sphere(glam::Vec3::X * 0.5, 0.2);
    let w = d.upload(&[World::new(vec![wall])]).unwrap();
    let start = robot.default_q();
    let options = PlanOptions::default();
    let leg = batchplan::plan(&d, &w, &[PlanProblem::new(start, vec![1., 0.])], &options).unwrap();
    let path = leg.at(0).unwrap().path;
    assert!(
        path.chunks(2).any(|q| q[1].abs() > 0.05),
        "the leg bends around the obstacle"
    );
    let alone = Trajectory::time(&robot, path, &Timing::default()).unwrap();
    let stops = Goal::Stops(vec![vec![stop([1., 0.], 0.25)]]);
    let plans = batchplan::plan(&d, &w, &[PlanProblem::new(start, stops)], &options).unwrap();
    let t = plans.at(0).unwrap().trajectory.unwrap();
    let states = replay(&d, &w, WorldId(0), t);
    for state in &states {
        for j in 0..2 {
            assert!(
                state.velocity[j].abs() <= robot.max_velocity()[j] * 1.001
                    && state.acceleration[j].abs() <= robot.max_acceleration()[j] * 1.001,
                "the schedule keeps the joints' limits"
            );
        }
    }
    assert!(
        t.duration() < alone.duration() * 1.05 + 0.25 + 0.02,
        "the leg takes {} s in the schedule and {} s alone, before a 0.25 s dwell",
        t.duration() - 0.25,
        alone.duration()
    );
}

#[test]
fn stops_whose_legs_cannot_pass_fail_as_a_conflict() {
    // On one line, each cart's stop lies beyond the other's.
    let robot =
        common::planar_carts(&[(0., 0.), (1., 0.)], vec!["cart0".into(), "cart1".into()]).unwrap();
    let d = Device::cpu(&robot).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let swap = Goal::Stops(vec![vec![stop([0.7, 0.], 0.)], vec![stop([-0.7, 0.], 0.)]]);
    let p = PlanProblem::new(robot.default_q(), swap);
    let plans = batchplan::plan(&d, &w, &[p], &PlanOptions::default()).unwrap();
    assert!(
        matches!(plans.at(0), Err(PlanFailure::MotionConflict { contacts, .. }) if !contacts.is_empty()),
        "no delay lets either cart through the other: {:?}",
        plans.at(0)
    );
}

#[test]
fn a_stop_reports_the_arm_that_moves_a_colliding_side_link() {
    let urdf = r#"<robot name="slide">
        <link name="base"/><link name="idle"/><link name="elbow"/>
        <link name="wrist"/><link name="bracket"/>
        <joint name="mount" type="fixed"><parent link="base"/><child link="idle"/></joint>
        <joint name="slide" type="prismatic"><parent link="base"/><child link="elbow"/>
          <axis xyz="1 0 0"/><limit lower="0" upper="1" velocity="2" effort="1"/></joint>
        <joint name="tool" type="fixed"><parent link="elbow"/><child link="wrist"/></joint>
        <joint name="side" type="fixed"><parent link="elbow"/><child link="bracket"/>
          <origin xyz="0 1 0"/></joint></robot>"#;
    let mut model = batchplan::CollisionModel::default();
    for link in ["wrist", "bracket"] {
        model.spheres.insert(link.into(), vec![[0., 0., 0., 0.1]]);
    }
    let robot = Robot::from_urdf(
        urdf,
        &batchplan::RobotOptions {
            ee_links: vec!["idle".into(), "wrist".into()],
            collision_model: Some(model),
            ..Default::default()
        },
    )
    .unwrap();
    let device = Device::cpu(&robot).unwrap();
    let barrier = Obstacle::sphere(glam::Vec3::new(0.5, 1., 0.), 0.15);
    let worlds = device.upload(&[World::new(vec![barrier])]).unwrap();
    let stop = Stop {
        joints: vec![1.],
        dwell: 0.,
        path: Some(vec![0., 0., 0., 0.5, 1., 1., 1.]),
    };
    let p = PlanProblem::new(robot.default_q(), Goal::Stops(vec![vec![], vec![stop]]));
    let result = batchplan::plan(&device, &worlds, &[p], &PlanOptions::default()).unwrap();
    assert!(
        matches!(result.at(0), Err(PlanFailure::MotionConflict { hand: Hand(1), contacts, .. })
            if contacts.iter().any(|c| matches!(c, batchplan::Contact::World {
                part: batchplan::RobotPart::Link(name), .. } if name == "bracket"))),
        "the moving hand's bracket crosses the barrier: {:?}",
        result.at(0)
    );
}

#[test]
fn a_stop_where_another_hand_starts_is_reached_once_that_hand_has_left() {
    // Cart 0's stop is where cart 1 starts, and cart 1 moves on.
    let robot =
        common::planar_carts(&[(0., 0.), (1., 0.)], vec!["cart0".into(), "cart1".into()]).unwrap();
    let d = Device::cpu(&robot).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let start = robot.default_q();
    let options = PlanOptions::default();
    let routes = vec![vec![stop([1., 0.], 0.)], vec![stop([0.8, 0.], 0.)]];
    let follow = PlanProblem::new(start, Goal::Stops(routes.clone()));
    // The same leg bent away from the line, as the caller had it planned.
    let mut bent = vec![[0., 0.]; 3];
    bent.extend([[0.2, 0.1], [0.5, 0.2], [0.8, 0.1]]);
    bent.extend([[1., 0.]; 3]);
    let given = Stop {
        path: Some(bent.concat()),
        ..routes[0][0].clone()
    };
    let kept = PlanProblem::new(start, Goal::Stops(vec![vec![given], routes[1].clone()]));
    let plans = batchplan::plan(&d, &w, &[follow, kept], &options).unwrap();
    for (problem, off_line) in [(0, false), (1, true)] {
        let t = plans.at(problem).unwrap().trajectory.unwrap();
        let states = replay(&d, &w, WorldId(0), t);
        let (first, second) = (robot.hand_joints(Hand(0)), robot.hand_joints(Hand(1)));
        let end = t.end();
        assert_eq!(
            [end[first[0]], end[first[1]], end[second[0]], end[second[1]]],
            [1., 0., 0.8, 0.],
            "both carts arrive"
        );
        assert_eq!(
            states.iter().any(|s| s.position[first[1]] > 0.05),
            off_line,
            "a leg the caller gives is the one the cart takes"
        );
    }
}

/// Two arms stop before they brake for their goals, on one clock or each on its own, along the
/// motion they were checked on: every joint is where the plan had it at one and the same time, so
/// the arms meet in no configuration the plan does not go through.
#[test]
fn two_arms_stop_together_along_their_checked_motion() {
    let robot = common::two_pandas().unwrap();
    let n = robot.dof();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let mut rng = Rng::new(5);
    let mut free = vec![];
    while free.len() < 160 {
        let (low, high) = (robot.lower(), robot.upper());
        let q: Vec<f32> = robot
            .default_q()
            .iter()
            .zip(low.iter().zip(high))
            .map(|(q, (lo, hi))| (q + 0.3 * rng.range(-1.0, 1.0) * (hi - lo)).clamp(*lo, *hi))
            .collect();
        let contacts = device.contacts(&worlds, &[WorldId(0)], &q, 0.01, &[]);
        if contacts.unwrap()[0].is_empty() {
            free.push(q);
        }
    }
    let pairs = free.as_chunks::<2>().0.iter();
    let problems: Vec<_> = pairs
        .map(|pair| PlanProblem::new(&pair[0][..], pair[1].clone()))
        .collect();
    let plans = batchplan::plan(&device, &worlds, &problems, &PlanOptions::default()).unwrap();
    // On one clock, and on a clock each.
    let (mut motions, mut asked, mut refused) = ([0; 2], [0; 2], [0; 2]);
    let (mut hasty, mut reanchored) = (0, 0);
    let (mut state, mut at) = (JointState::new(n), JointState::new(n));
    for plan in (0..problems.len()).filter_map(|i| plans.at(i).ok()) {
        let timed = || Trajectory::time(&robot, plan.path, &Timing::default()).unwrap();
        let motion = plan.trajectory.cloned().unwrap_or_else(timed);
        let mut json = serde_json::to_value(&motion).unwrap();
        let clocks = usize::from(json.get("remaining").is_some());
        motions[clocks] += 1;
        if clocks == 1 {
            // Brought from rest to rest 0.4 s on within nanoseconds, before a sample can see it.
            let brake =
                serde_json::json!({"after": 0, "knot": 1e-9, "points": [0, 0, 0, 0.4, 0.4, 0.4]});
            for track in json["remaining"]["tracks"].as_array_mut().unwrap() {
                let steps = track["steps"].as_array_mut().unwrap();
                steps.insert(0, serde_json::json!({ "Brake": brake }));
            }
            let leap: Trajectory = serde_json::from_value(json).unwrap();
            assert!(leap.check(&robot, None).is_err());
            // A follower whose robot was held back replans to where such a motion ends, which its
            // control points do not say.
            let options = FollowerOptions {
                keeps: Keeps::Goal,
                ..FollowerOptions::default()
            };
            let mut follower =
                Follower::try_new(&robot, WorldId(0), motion.clone(), 0.0, options).unwrap();
            motion.at(0.0, &mut state);
            let late = 0.5 * motion.duration();
            let tick = follower.tick(&device, &worlds, late, Some(&state)).unwrap();
            if matches!(tick.status, FollowStatus::Reanchored { .. }) {
                reanchored += 1;
                let ends = follower.trajectory().end();
                let off = ends.iter().zip(motion.end()).map(|(a, b)| (a - b).abs());
                assert!(off.fold(0.0, f32::max) < 1e-4, "replanned to {ends:?}");
            }
        }
        for k in 1..=12 {
            let t = 0.05 * k as f32 * motion.duration();
            motion.at(t, &mut state);
            asked[clocks] += 1;
            let Ok(stop) = motion.stop(&robot, t) else {
                refused[clocks] += 1;
                continue;
            };
            stop.check(&robot, Some(&state)).unwrap();
            // An even brake, which only one clock has, may rest later, having travelled less.
            assert!(clocks == 0 || stop.duration() < motion.duration() - t);
            let mut apart = |stop: &Trajectory, time: f32, on: f32| {
                stop.at(time, &mut state);
                motion.at(on, &mut at);
                let pairs = state.position.iter().zip(&at.position);
                pairs.map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
            };
            let mut along = |stop: &Trajectory, mut on: f32| {
                for sample in 1..=16 {
                    let time = stop.duration() * sample as f32 / 16.0;
                    // The motion's time where the stop is by now, no sooner than the last one: a
                    // stop may run a little ahead of the motion before it brakes.
                    let (mut before, mut after) = (on, on + 1.2 * stop.duration() / 16.0);
                    for _ in 0..40 {
                        let third = (after - before) / 3.0;
                        if apart(stop, time, before + third) < apart(stop, time, after - third) {
                            after -= third;
                        } else {
                            before += third;
                        }
                    }
                    on = before;
                    let off = apart(stop, time, on);
                    assert!(
                        off < 1e-4,
                        "{off} rad off the motion {time} s into a stop at {t} s"
                    );
                }
            };
            along(&stop, t);
            // The velocity and acceleration it gives a controller are its motion's.
            for sample in 1..16 {
                let (time, step) = (stop.duration() * sample as f32 / 16.0, 2e-3);
                stop.at(time - step, &mut state);
                stop.at(time + step, &mut at);
                let (before, after) = (state.clone(), at.clone());
                stop.at(time, &mut state);
                for j in 0..n {
                    let rate = |a: &[f32], b: &[f32]| (b[j] - a[j]) / (2.0 * step);
                    let velocity = rate(&before.position, &after.position);
                    let acceleration = rate(&before.velocity, &after.velocity);
                    assert!((state.velocity[j] - velocity).abs() < 1e-3);
                    // The jerk may jump within the step.
                    let most = 1.1 * robot.max_jerk()[j] * step;
                    assert!((state.acceleration[j] - acceleration).abs() < most);
                }
            }
            if k % 4 != 0 {
                continue;
            }
            // One that brakes at once from the same state is refused: its sources keep their
            // limits, but not on such a clock.
            motion.at(t, &mut state);
            let mut json = serde_json::to_value(&stop).unwrap();
            for track in json
                .pointer_mut("/remaining/tracks")
                .map_or(&mut vec![], |t| t.as_array_mut().expect("a list of clocks"))
            {
                let points = track.pointer_mut("/steps/0/Brake/points").unwrap();
                let points = points.as_array_mut().unwrap();
                let rests = points[3].clone();
                points[3..].fill(rests);
                hasty += 1;
            }
            let sudden: Trajectory = serde_json::from_value(json).unwrap();
            if sudden != stop {
                let refused = sudden.check(&robot, Some(&state));
                assert!(matches!(refused, Err(Error::Unsafe(_))), "{refused:?}");
            }
            // A stop is stopped as any motion is.
            let early = 0.1 * stop.duration();
            stop.at(early, &mut state);
            if let Ok(sooner) = stop.stop(&robot, early) {
                sooner.check(&robot, Some(&state)).unwrap();
            }
        }
    }
    assert!(motions.iter().all(|&m| m >= 5), "motions {motions:?}");
    assert!(hasty >= 10, "only {hasty} clocks braked at once");
    assert!(reanchored >= 5, "only {reanchored} motions replanned");
    assert!(
        (0..2).all(|clocks| 25 * refused[clocks] <= asked[clocks]),
        "{refused:?} of {asked:?} stops refused"
    );
}
