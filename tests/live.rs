//! Live motion through its interface: a follower replans around a box moved into its path and
//! takes over from the state the robot is in then, stops on its path when there is no time, plans
//! again when its replan collides before taking over (or keeps a trajectory clear again), and says
//! so when no stop is short enough; one that keeps its path, as along a
//! tool path, stops on it and holds a robot held back where it is; replans keep the trajectory's
//! constraints, and stop where they cannot start inside them; one that holds an object checks,
//! stops and replans with it in the hand; servo steps slow and halt before a wall without entering
//! it, naming it, reach a free target and brake joints before their ends, within the limits; they
//! are stalled short of a target out of reach and where only a joint at its range end could turn
//! the hand, and not on the first steps from rest, on a slow approach, near full stretch or while
//! joints reverse.

#[path = "../examples/common/mod.rs"]
mod common;

use batchplan::glam::{Quat, Vec3};
use batchplan::rng::Rng;
use batchplan::{
    AttachedObject, CollisionModel, CollisionWeights, Contact, Detour, Device, Error, FollowStatus,
    Follower, FollowerOptions, HandConstraint, HandSpeed, Held, JoinOptions, JointState, Obstacle,
    PlanOptions, PlanProblem, Pose, Robot, RobotOptions, RrtOptions, SdfGrid, Sequence,
    ServoOptions, ServoStatus, SphereOptions, ToolPath, ToolPathOptions, Trajectory, World, Worlds,
};

const DT: f32 = 0.02;

/// A sweep across the front of the Panda.
const FROM: [f32; 7] = [-1.2, -0.6, 0.0, -2.2, 0.0, 1.6, 0.8];
const TO: [f32; 7] = [1.2, -0.4, 0.3, -2.0, 0.3, 1.9, 0.5];

/// The sweep at half speed: fast enough that a box ahead needs a replan, slow enough that a way
/// around exists (at full speed the first joint turns at 2 rad/s, and stopping is all it can do).
fn sweep(robot: &Robot, device: &Device) -> Trajectory {
    sweep_at(robot, device, 0.5)
}

fn sweep_at(robot: &Robot, device: &Device, speed: f32) -> Trajectory {
    let worlds = device.upload(&[World::default()]).unwrap();
    let problem = PlanProblem::new(0, FROM.to_vec(), TO.to_vec());
    let plans = batchplan::plan(device, &worlds, &[problem], &PlanOptions::default()).unwrap();
    Trajectory::try_new(robot, plans.best(0).expect("a free sweep plans"), speed).unwrap()
}

fn state_at(trajectory: &Trajectory, t: f32) -> JointState {
    let mut state = JointState::new(trajectory.dof);
    trajectory.at(t, &mut state);
    state
}

/// A box over where the hand is at time `t` of `trajectory`.
fn box_at(robot: &Robot, trajectory: &Trajectory, t: f32) -> Obstacle {
    let mut state = JointState::new(robot.dof());
    trajectory.at(t, &mut state);
    Obstacle::cuboid(
        robot.ee_pose(&state.position, 0).position,
        Vec3::splat(0.05),
    )
}

/// Whether `contacts` name a link against obstacle `obstacle`, and nothing else.
fn names(contacts: &[Contact], obstacle: usize) -> bool {
    let named = |c: &Contact| match c {
        Contact::World {
            obstacle: o,
            distance,
            ..
        } => *o == obstacle && *distance <= 0.0,
        _ => false,
    };
    !contacts.is_empty() && contacts.iter().all(named)
}

fn clear(device: &Device, worlds: &Worlds, q: &[f32]) -> bool {
    let e = device
        .evaluate(worlds, &[0], q, &CollisionWeights::NONE)
        .unwrap();
    e.collision_free(0)
}

#[test]
fn a_box_in_the_path_is_replanned_around_from_the_predicted_state() {
    replans_around_a_box(0.0);
}

/// A lead moves the takeover later by itself, and the plan from where the robot is then.
#[test]
fn a_lead_gives_a_replan_time_to_travel_before_it_takes_over() {
    replans_around_a_box(0.1);
}

/// The sweep with a box dropped ahead of the hand: the follower replans `budget + lead` ahead of
/// the tick that sees it, hands the replan over in its status, and arrives on it.
fn replans_around_a_box(lead: f32) {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let first = sweep(&robot, &device);
    let duration = first.duration();
    let o = FollowerOptions {
        lead,
        ..Default::default()
    };
    let budget = o.budget;
    let mut follower = Follower::try_new(&robot, 0, first.clone(), 0.0, o).unwrap();
    let mut worlds = device.upload(&[World::default()]).unwrap();
    let inserted = 0.3 * duration;
    let (mut replanned, mut statuses) = (None, vec![]);
    let mut t = 0.0;
    while t < 4.0 * duration {
        if (t - inserted).abs() < DT / 2.0 {
            worlds = device
                .upload(&[World::new(vec![box_at(&robot, &first, 0.6 * duration)])])
                .unwrap();
            assert!(
                !clear(&device, &worlds, &{
                    let mut s = JointState::new(robot.dof());
                    first.at(0.6 * duration, &mut s);
                    s.position
                }),
                "the box blocks the old path"
            );
        }
        let (before, began) = (follower.trajectory().clone(), follower.began());
        let tick = follower.tick(&device, &worlds, t, None).unwrap();
        assert!(
            clear(&device, &worlds, &tick.state.position),
            "at {t:.2} s the robot collides ({:?})",
            tick.status
        );
        if let FollowStatus::Replanned { at, trajectory } = &tick.status {
            assert!(
                (at - (t + budget + lead)).abs() < 1e-5,
                "a replan seen at {t} takes over at {at}, not {}",
                t + budget + lead
            );
            assert_eq!(
                *follower.trajectory(),
                before,
                "the old trajectory runs until {at}"
            );
            replanned = Some((before, began, *at, trajectory.clone()));
        }
        statuses.push(tick.status.clone());
        if matches!(tick.status, FollowStatus::Arrived | FollowStatus::Blocked) {
            break;
        }
        t += DT;
    }
    assert_eq!(
        statuses.last(),
        Some(&FollowStatus::Arrived),
        "{statuses:?}"
    );
    let (old, began, at, handed) = replanned.expect("the box made it replan");
    // The replan its status handed over takes over, from the state the old trajectory reaches
    // when it does.
    let (new, new_began) = (follower.trajectory(), follower.began());
    assert_eq!(
        *new, handed,
        "the replan that took over is the one handed over"
    );
    assert!((new_began - at).abs() < 1e-6, "{new_began} against {at}");
    let n = robot.dof();
    let (mut was, mut is) = (JointState::new(n), JointState::new(n));
    old.at(at - began, &mut was);
    new.at(0.0, &mut is);
    for j in 0..n {
        assert!((was.position[j] - is.position[j]).abs() < 1e-4, "joint {j}");
        assert!((was.velocity[j] - is.velocity[j]).abs() < 1e-2, "joint {j}");
    }
}

#[test]
fn with_no_time_to_replan_the_robot_stops_before_the_box() {
    let robot = common::panda().unwrap();
    // The checks run on the device, and what they found is named on its CPU threads.
    for device in common::devices(&robot) {
        let first = sweep(&robot, &device);
        let duration = first.duration();
        // A replan would take longer than the motion has left.
        let o = FollowerOptions {
            budget: duration,
            ..Default::default()
        };
        let mut follower = Follower::try_new(&robot, 0, first.clone(), 0.0, o).unwrap();
        let mut worlds = device.upload(&[World::default()]).unwrap();
        let inserted = 0.2 * duration;
        let (mut t, mut statuses, mut stop) = (0.0, vec![], None);
        while t < 4.0 * duration {
            if (t - inserted).abs() < DT / 2.0 {
                worlds = device
                    .upload(&[World::new(vec![box_at(&robot, &first, 0.8 * duration)])])
                    .unwrap();
            }
            let tick = follower.tick(&device, &worlds, t, None).unwrap();
            assert!(
                clear(&device, &worlds, &tick.state.position),
                "at {t:.2} s the robot collides ({:?})",
                tick.status
            );
            // Every tick of the stop names the box it is for.
            if let FollowStatus::Stopping { contacts } = &tick.status {
                assert!(names(contacts, 0), "{contacts:?}");
                stop.get_or_insert_with(|| (follower.trajectory().clone(), tick.state.clone()));
            }
            statuses.push(tick.status.clone());
            if matches!(tick.status, FollowStatus::Arrived | FollowStatus::Blocked) {
                break;
            }
            t += DT;
        }
        assert_eq!(
            statuses.last(),
            Some(&FollowStatus::Blocked),
            "{statuses:?}"
        );
        let (stop, from) = stop.expect("it stopped");
        stop.check_from(&robot, &from).unwrap();
    }
}

/// Servo steps from `start` toward `target` until it arrives or rests, at most `steps` of them:
/// the states commanded, and each step's status and contacts.
fn servo_until(
    device: &Device,
    worlds: &Worlds,
    start: &[f32],
    target: Pose,
    steps: usize,
) -> (Vec<JointState>, Vec<ServoStatus>, Vec<Vec<Contact>>) {
    let o = ServoOptions::default();
    let mut state = JointState {
        position: start.to_vec(),
        ..JointState::new(start.len())
    };
    let (mut states, mut statuses, mut contacts) = (vec![state.clone()], vec![], vec![]);
    let mut still = 0;
    for _ in 0..steps {
        let step = batchplan::servo(device, worlds, 0, &state, target, &o).unwrap();
        state = step.state;
        states.push(state.clone());
        statuses.push(step.status.clone());
        contacts.push(step.contacts);
        let moving = state.velocity.iter().any(|v| v.abs() > 1e-4);
        still = if moving { 0 } else { still + 1 };
        if step.status == ServoStatus::Arrived || still > 50 {
            break;
        }
    }
    (states, statuses, contacts)
}

/// Whether every step keeps the joints' ranges and their velocity, acceleration and jerk limits,
/// its acceleration the one its change of velocity takes.
fn within_limits(robot: &Robot, states: &[JointState], dt: f32) {
    for (k, w) in states.windows(2).enumerate() {
        for j in 0..robot.dof() {
            let range = robot.lower()[j]..=robot.upper()[j];
            assert!(range.contains(&w[1].position[j]), "step {k}: joint {j}");
            assert!(
                w[1].velocity[j].abs() <= robot.max_velocity()[j] * 1.0001,
                "step {k}"
            );
            let change = (w[1].velocity[j] - w[0].velocity[j]) / dt;
            assert!(
                (change - w[1].acceleration[j]).abs() <= 1e-3 * robot.max_acceleration()[j],
                "step {k}: joint {j}'s velocity changes at {change}, its acceleration {}",
                w[1].acceleration[j]
            );
            assert!(
                w[1].acceleration[j].abs() <= robot.max_acceleration()[j] * 1.0001,
                "step {k}"
            );
            let jerk = (w[1].acceleration[j] - w[0].acceleration[j]) / dt;
            assert!(
                jerk.abs() <= robot.max_jerk()[j] * 1.0001,
                "step {k}: jerk {jerk}"
            );
        }
    }
}

/// Servoing the hand 40 cm along x toward a wall 25 cm ahead of it, clear of the rest of the arm
/// (the wrist reaches about 12 cm ahead of the grasp point here).
fn servo_toward_a_wall(robot: &Robot) {
    let device = Device::cpu(robot).unwrap();
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, 0);
    let target = Pose::new(hand.position + Vec3::new(0.4, 0.0, 0.0), hand.rotation);
    let wall = Obstacle::cuboid(
        hand.position + Vec3::new(0.25, 0.0, 0.0),
        Vec3::new(0.01, 0.12, 0.12),
    );
    let worlds = device.upload(&[World::new(vec![wall])]).unwrap();
    let e = device
        .evaluate(&worlds, &[0], &start, &CollisionWeights::NONE)
        .unwrap();
    assert!(
        e.world_clearance[0] > 0.05,
        "the arm starts {} m from the wall",
        e.world_clearance[0]
    );
    let (states, statuses, contacts) = servo_until(&device, &worlds, &start, target, 3000);
    let status = statuses.last().unwrap();
    assert!(
        matches!(status, ServoStatus::Halted { .. }),
        "it ends {status:?}"
    );
    // A wall that stays put keeps it from speeding up again once it has halted.
    let halted = statuses
        .iter()
        .position(|s| matches!(s, ServoStatus::Halted { .. }))
        .unwrap();
    assert!(
        !statuses[halted..].contains(&ServoStatus::Normal),
        "{:?}",
        &statuses[halted..]
    );
    for (k, s) in states.iter().enumerate() {
        assert!(clear(&device, &worlds, &s.position), "step {k} collides");
    }
    let reached = robot.ee_pose(&states.last().unwrap().position, 0).position;
    assert!(
        reached.x > hand.position.x + 0.03,
        "it moved toward the wall: {reached}"
    );
    within_limits(robot, &states, ServoOptions::default().dt);
    // Each step that slows or halts names the wall, and a link of the arm, nearest first.
    let o = ServoOptions::default();
    let slowed =
        |s: &ServoStatus| matches!(s, ServoStatus::Slowing { .. } | ServoStatus::Halted { .. });
    assert!(statuses.iter().any(slowed), "{statuses:?}");
    for (k, (status, contacts)) in statuses.iter().zip(&contacts).enumerate() {
        if slowed(status) {
            let named = matches!(
                contacts.first(),
                Some(Contact::World { link, obstacle: 0, distance })
                    if link.starts_with("panda_") && *distance < o.slow_within
            );
            assert!(named, "step {k}, {status:?}: {contacts:?}");
        } else {
            assert!(contacts.is_empty(), "step {k}, {status:?}: {contacts:?}");
        }
    }
    // Backing off the wall from where it halted is a normal step, near the wall as it is.
    let mut state = states.last().unwrap().clone();
    let mut near = 0;
    for _ in 0..20 {
        let e = device
            .evaluate(&worlds, &[0], &state.position, &CollisionWeights::NONE)
            .unwrap();
        let step = batchplan::servo(&device, &worlds, 0, &state, hand, &o).unwrap();
        if e.world_clearance[0] < o.slow_within {
            near += 1;
            assert_eq!(step.status, ServoStatus::Normal);
            assert!(step.contacts.is_empty(), "{:?}", step.contacts);
        }
        state = step.state;
    }
    assert!(near > 0, "it backs off from within slow_within of the wall");
}

#[test]
fn servo_slows_and_halts_before_a_wall_without_entering_it() {
    servo_toward_a_wall(&common::panda().unwrap());
}

#[test]
fn servo_brakes_in_time_on_a_robot_that_brakes_slowly() {
    // A tenth of the acceleration: braking from full speed takes centimeters, not millimeters.
    let options = RobotOptions {
        acceleration_scale: 0.1,
        ..common::panda_options()
    };
    let robot = Robot::load(common::asset("franka/franka_panda.urdf"), &options).unwrap();
    servo_toward_a_wall(&robot);
}

#[test]
fn servo_reaches_a_free_target_within_the_limits() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, 0);
    let target = Pose::new(
        hand.position + Vec3::new(0.06, -0.05, -0.04),
        Quat::from_rotation_z(0.2) * hand.rotation,
    );
    let (states, statuses, _) = servo_until(&device, &worlds, &start, target, 4000);
    assert_eq!(statuses.last(), Some(&ServoStatus::Arrived));
    assert!(!statuses.contains(&ServoStatus::Stalled), "{statuses:?}");
    let reached = robot.ee_pose(&states.last().unwrap().position, 0);
    assert!(reached.position.distance(target.position) < 1e-3);
    within_limits(&robot, &states, ServoOptions::default().dt);
}

#[test]
fn servo_turns_the_shorter_way_whichever_sign_the_target_quaternion_has() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, 0);
    let turn = Quat::from_rotation_z(0.2) * hand.rotation;
    // The same rotation as `turn`, written as the quaternion of the other sign.
    let target = Pose::new(hand.position, -turn);
    assert!(
        (target.rotation * hand.rotation.inverse()).w < 0.0,
        "the target's quaternion is on the far side of the hand's"
    );
    let (states, statuses, _) = servo_until(&device, &worlds, &start, target, 4000);
    assert_eq!(statuses.last(), Some(&ServoStatus::Arrived));
    for (k, s) in states.iter().enumerate() {
        let angle = robot
            .ee_pose(&s.position, 0)
            .rotation
            .angle_between(hand.rotation);
        assert!(
            angle < 0.25,
            "step {k}: the hand turned {angle} rad for 0.2"
        );
    }
}

#[test]
fn servo_brakes_a_joint_before_the_end_of_its_range() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, 0);
    // Three radians about the hand's own axis: past the end of the last joint's range.
    let target = Pose::new(hand.position, hand.rotation * Quat::from_rotation_z(3.0));
    let (states, _, _) = servo_until(&device, &worlds, &start, target, 1500);
    let last = states.last().unwrap();
    let ends = (0..robot.dof()).filter(|&j| {
        robot.upper()[j] - last.position[j] < 0.05 || last.position[j] - robot.lower()[j] < 0.05
    });
    assert!(
        ends.count() > 0,
        "a joint reaches the end of its range: {last:?}"
    );
    within_limits(&robot, &states, ServoOptions::default().dt);
}

/// The speed under which `servo` takes a joint to be nearly at rest (rad/s).
const AT_REST: f32 = 1e-3;

#[test]
fn servo_stalls_short_of_a_target_out_of_reach_and_stays_stalled() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, 0);
    let target = Pose::new(hand.position + Vec3::new(1.5, 0.0, 0.0), hand.rotation);
    let o = ServoOptions::default();
    let mut state = JointState {
        position: start,
        ..JointState::new(robot.dof())
    };
    let (mut states, mut steps) = (vec![state.clone()], vec![]);
    // Stretched out after about 7 s, its joints give the hand a falling share of the motion asked,
    // under a hundredth after about 13 s, while it still creeps on.
    for _ in 0..2000 {
        let step = batchplan::servo(&device, &worlds, 0, &state, target, &o).unwrap();
        state = step.state.clone();
        states.push(state.clone());
        steps.push(step);
    }
    let stalled = steps
        .iter()
        .position(|s| s.status == ServoStatus::Stalled)
        .expect("it stalls");
    assert!(
        steps[..stalled]
            .iter()
            .all(|s| s.status == ServoStatus::Normal),
        "normal while it moves"
    );
    assert!(
        steps[stalled..]
            .iter()
            .all(|s| s.status == ServoStatus::Stalled),
        "and stalled from then on"
    );
    // As near as it got: none of its steps had the hand nearer than where it stalled.
    let least = steps.iter().map(|s| s.error).fold(f32::INFINITY, f32::min);
    let last = steps.last().unwrap().error;
    assert!(
        last - least < 1e-4,
        "it ends {last} m away, came {least} m near"
    );
    assert!(last > 0.5, "the target is out of reach: {last} m");
    within_limits(&robot, &states, o.dt);
}

/// Normal while the joint still turns toward the target, decelerating into the end of its range,
/// and stalled once it can turn no further, with one change-over: never stalled on a step that
/// turns it the way asked.
#[test]
fn servo_stalls_where_only_a_joint_at_its_range_end_could_turn_the_hand() {
    let (robot, start) = panda_moving_only(&["panda_joint7"]);
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let hand = robot.ee_pose(&start, 0);
    // Three radians about the hand's own axis: past the end of the joint's range.
    let target = Pose::new(hand.position, hand.rotation * Quat::from_rotation_z(3.0));
    assert!(
        start[0] + 3.0 > robot.upper()[0],
        "the turn ends past the range"
    );
    let (states, statuses, _) = servo_until(&device, &worlds, &start, target, 1500);
    assert_eq!(statuses.last(), Some(&ServoStatus::Stalled), "{statuses:?}");
    // The turn asked is positive all along: a step that commands the joint on that way is normal.
    for (k, (state, status)) in states[1..].iter().zip(&statuses).enumerate() {
        if state.velocity[0] > 0.0 {
            assert_eq!(*status, ServoStatus::Normal, "step {k}: {state:?}");
        }
    }
    let braking = states
        .windows(2)
        .filter(|w| w[1].velocity[0] < w[0].velocity[0]);
    assert!(
        braking.count() > 10,
        "it decelerates into the end of its range"
    );
    // One change-over: brought to rest a hair short of the end, it creeps that hair on, normal.
    let changes = statuses.windows(2).filter(|w| w[0] != w[1]).count();
    assert_eq!(changes, 1, "{statuses:?}");
    let last = states.last().unwrap();
    assert!(
        robot.upper()[0] - last.position[0] < 0.01,
        "it turned to the end of its range: {last:?}"
    );
    within_limits(&robot, &states, ServoOptions::default().dt);
}

#[test]
fn servo_from_rest_toward_a_reachable_target_is_not_stalled() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, 0);
    let target = Pose::new(
        hand.position + Vec3::new(0.06, -0.05, -0.04),
        Quat::from_rotation_z(0.2) * hand.rotation,
    );
    for dt in [0.01, 0.001] {
        let o = ServoOptions {
            dt,
            ..Default::default()
        };
        let mut state = JointState {
            position: start.clone(),
            ..JointState::new(robot.dof())
        };
        for k in 0..10 {
            let step = batchplan::servo(&device, &worlds, 0, &state, target, &o).unwrap();
            assert_eq!(step.status, ServoStatus::Normal, "dt {dt}, step {k}");
            let speed = step
                .state
                .velocity
                .iter()
                .map(|v| v.abs())
                .fold(0.0, f32::max);
            if dt == 0.001 && k == 0 {
                // What the rule guards: a first step this short commands less than rest's speed.
                assert!(speed < AT_REST, "the first step commands {speed} rad/s");
            }
            state = step.state;
        }
    }
}

/// The Panda with every joint locked where its default configuration has it, the fingers open,
/// but `free`, and where those start.
fn panda_moving_only(free: &[&str]) -> (Robot, Vec<f32>) {
    let mut options = common::panda_options();
    let ready = std::mem::take(&mut options.default_q);
    options.lock_joints.extend(ready);
    let mut start = vec![];
    for name in free {
        let q = options
            .lock_joints
            .remove(*name)
            .expect("a joint of the Panda");
        start.push(q);
    }
    let robot = Robot::load(common::asset("franka/franka_panda.urdf"), &options).unwrap();
    assert_eq!(robot.dof(), free.len());
    (robot, start)
}

/// Turned back while it decelerates into the end of its range, at every step of that: a joint
/// braked for the end it moves toward, and asked away from it, is free, so never stalled.
#[test]
fn servo_turned_back_while_braking_into_a_range_end_is_not_stalled() {
    let (robot, start) = panda_moving_only(&["panda_joint7"]);
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let hand = robot.ee_pose(&start, 0);
    let ahead = Pose::new(hand.position, hand.rotation * Quat::from_rotation_z(3.0));
    let back = Pose::new(hand.position, hand.rotation * Quat::from_rotation_z(-0.5));
    let o = ServoOptions::default();
    let mut states = vec![JointState {
        position: start,
        ..JointState::new(1)
    }];
    for _ in 0..470 {
        let last = states.last().unwrap();
        states.push(
            batchplan::servo(&device, &worlds, 0, last, ahead, &o)
                .unwrap()
                .state,
        );
    }
    // Asked on at its speed cap, it slows only where it brakes for the end of its range.
    let upper = robot.upper()[0];
    let switches: Vec<usize> = (1..states.len())
        .filter(|&k| {
            let (was, is) = (&states[k - 1], &states[k]);
            is.velocity[0] > 0.0
                && is.velocity[0] < was.velocity[0]
                && upper - is.position[0] < 0.05
        })
        .collect();
    assert!(switches.len() >= 8, "it brakes into its end: {switches:?}");
    for k in switches {
        let mut state = states[k].clone();
        let mut statuses = vec![];
        for _ in 0..3000 {
            let step = batchplan::servo(&device, &worlds, 0, &state, back, &o).unwrap();
            state = step.state;
            statuses.push(step.status);
            if statuses.last() == Some(&ServoStatus::Arrived) {
                break;
            }
        }
        assert_eq!(
            statuses.last(),
            Some(&ServoStatus::Arrived),
            "turned back at {k}"
        );
        assert!(
            !statuses.contains(&ServoStatus::Stalled),
            "turned back at {k}: {statuses:?}"
        );
    }
}

/// Without damping, the solve's task-space identity does not hold where the hand's Jacobian is
/// singular: what the joints give the hand is measured from the Jacobian instead. A finger alone
/// cannot move the hand toward a target ahead of it, nor the wrist's roll alone one above it.
#[test]
fn servo_without_damping_stalls_where_the_joints_cannot_move_the_hand() {
    let undamped = ServoOptions {
        damping: 0.0,
        ..Default::default()
    };
    for (joint, toward) in [
        ("panda_finger_joint1", Vec3::new(0.05, 0.0, 0.0)),
        ("panda_joint7", Vec3::new(0.0, 0.0, 0.1)),
    ] {
        let (robot, start) = panda_moving_only(&[joint]);
        let device = Device::cpu(&robot).unwrap();
        let worlds = device.upload(&[World::default()]).unwrap();
        let hand = robot.ee_pose(&start, 0);
        let target = Pose::new(hand.position + toward, hand.rotation);
        let mut state = JointState {
            position: start,
            ..JointState::new(1)
        };
        for k in 0..200 {
            let step = batchplan::servo(&device, &worlds, 0, &state, target, &undamped).unwrap();
            assert_eq!(step.status, ServoStatus::Stalled, "{joint}, step {k}");
            state = step.state;
        }
    }
}

/// From random configurations of the Panda with two of its links a little apart, the first that
/// slows for a ball ahead of the hand while those links are within `slow_within` of each other:
/// its steps that slow list the ball, not the robot's own links, which only halt a step.
#[test]
fn a_step_slowed_for_an_obstacle_lists_it_and_not_the_robots_own_links() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let free = device.upload(&[World::default()]).unwrap();
    let o = ServoOptions::default();
    let mut rng = Rng::new(11);
    let own = |c: &Contact| matches!(c, Contact::SelfCollision { .. });
    for _ in 0..4000 {
        let q: Vec<f32> = (0..robot.dof())
            .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
            .collect();
        let near = device
            .contacts(&free, &[0], &q, o.slow_within)
            .unwrap()
            .remove(0);
        let apart = |c: &Contact| own(c) && c.distance() > 0.004;
        if near.is_empty() || !near.iter().all(apart) {
            continue;
        }
        let hand = robot.ee_pose(&q, 0);
        let ahead = hand.rotation * Vec3::Z;
        let ball = Obstacle::sphere(hand.position + ahead * 0.12, 0.02);
        let target = Pose::new(hand.position + ahead * 0.42, hand.rotation);
        let worlds = device.upload(&[World::new(vec![ball])]).unwrap();
        if !clear(&device, &worlds, &q) {
            continue;
        }
        let mut state = JointState {
            position: q,
            ..JointState::new(robot.dof())
        };
        let mut exercised = false;
        let mut slowing = vec![];
        for _ in 0..300 {
            let step = batchplan::servo(&device, &worlds, 0, &state, target, &o).unwrap();
            if matches!(step.status, ServoStatus::Slowing { .. }) {
                let at = device
                    .contacts(&worlds, &[0], &state.position, o.slow_within)
                    .unwrap();
                exercised |= at[0].iter().any(own);
                slowing.push(step.contacts.clone());
            }
            state = step.state;
        }
        if !exercised {
            continue;
        }
        for contacts in &slowing {
            let ball_first = matches!(contacts.first(), Some(Contact::World { obstacle: 0, .. }));
            assert!(ball_first && !contacts.iter().any(own), "{contacts:?}");
        }
        return;
    }
    panic!("no configuration slows for the ball with its own links near");
}

/// A hand sent to where it touches its own shoulder halts at contact with it, and lists what it
/// touches, its own links first. The target is the hand's pose at the first configuration, as the
/// elbow and wrist fold in, whose links touch: one the arm can take, where a pose it cannot
/// (the shoulder's position with the hand's rotation) stalls it short.
#[test]
fn a_step_halted_by_the_robots_own_links_lists_them() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let start = robot.default_q().to_vec();
    let folded = [0.0, -1.3, 0.0, -3.0, 0.0, 0.2, 0.8];
    let touching = (1..=20)
        .map(|k| {
            let t = k as f32 / 20.0;
            let q = start.iter().zip(&folded).map(|(a, b)| a + t * (b - a));
            q.collect::<Vec<f32>>()
        })
        .find(|q| {
            let e = device.evaluate(&worlds, &[0], q, &CollisionWeights::NONE);
            e.unwrap().self_clearance[0] <= 0.0
        })
        .expect("folded in, the hand touches the shoulder");
    let target = robot.ee_pose(&touching, 0);
    let o = ServoOptions::default();
    let mut state = JointState {
        position: start,
        ..JointState::new(robot.dof())
    };
    for _ in 0..3000 {
        let step = batchplan::servo(&device, &worlds, 0, &state, target, &o).unwrap();
        if matches!(step.status, ServoStatus::Halted { .. }) {
            let own = matches!(step.contacts.first(), Some(Contact::SelfCollision { distance, .. }) if *distance <= 0.0);
            assert!(own, "{:?}", step.contacts);
            return;
        }
        state = step.state;
    }
    panic!("the hand never reaches its own shoulder");
}

/// Servo steps with `o` from `start` toward `target` until it arrives, at most `steps`: their
/// statuses.
fn servo_statuses(
    device: &Device,
    worlds: &Worlds,
    start: &[f32],
    target: Pose,
    steps: usize,
    o: &ServoOptions,
) -> Vec<ServoStatus> {
    let mut state = JointState {
        position: start.to_vec(),
        ..JointState::new(start.len())
    };
    let mut statuses = vec![];
    for _ in 0..steps {
        let step = batchplan::servo(device, worlds, 0, &state, target, o).unwrap();
        state = step.state;
        statuses.push(step.status);
        if statuses.last() == Some(&ServoStatus::Arrived) {
            break;
        }
    }
    statuses
}

#[test]
fn a_slow_approach_is_normal_until_it_arrives() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, 0);
    // A fortieth of the default gain: its last millimeters ask joint speeds under rest's.
    let o = ServoOptions {
        gain: 0.1,
        ..Default::default()
    };
    let target = Pose::new(hand.position + Vec3::new(0.03, 0.02, -0.02), hand.rotation);
    let statuses = servo_statuses(&device, &worlds, &start, target, 6000, &o);
    let (last, before) = statuses.split_last().unwrap();
    assert_eq!(*last, ServoStatus::Arrived);
    assert!(
        before.iter().all(|s| *s == ServoStatus::Normal),
        "{before:?}"
    );
}

#[test]
fn a_reach_to_near_full_stretch_is_not_stalled() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, 0);
    // Half a centimeter short of where the arm, stretched out along x, stalls (0.845 m out): its
    // joints give the hand no less than about a quarter of the motion asked on the way.
    let target = Pose::new(Vec3::new(0.84, 0.0, 0.335), hand.rotation);
    let o = ServoOptions::default();
    let statuses = servo_statuses(&device, &worlds, &start, target, 1500, &o);
    assert_eq!(statuses.last(), Some(&ServoStatus::Arrived));
    assert!(!statuses.contains(&ServoStatus::Stalled), "{statuses:?}");
}

/// The hand keeps within its speed cap on two reaches that pass it otherwise. Across a singular
/// configuration the solve, which weighs the twist's linear and angular parts as one, gives more
/// of one for less of the other: without the joints slowed as one for it, the hand goes at 1.19
/// times its cap. And toward a point in reach with a rotation the hand cannot take there, the
/// solve keeps changing what it asks while the joints catch up: paced each on its own they take
/// the hand at 1.52 times its cap, moved toward what is asked as one they keep it. What is
/// allowed over the cap is what a period's turn of the joints changes of the hand's speed for
/// the same joint velocities: the fastest joint's limit times the period.
#[test]
fn servo_keeps_the_hand_within_its_speed_cap() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    // From one side of a singular configuration of the Panda to the hand's pose on the other.
    let beside = vec![
        -2.6383536,
        1.4741462,
        0.51978594,
        -0.39016455,
        -0.28500944,
        0.9116355,
        0.81535345,
    ];
    let across = Pose::new(
        Vec3::new(-0.43152663, -0.49706757, 0.22205469),
        Quat::from_xyzw(-0.4135636, 0.83885545, -0.03062412, 0.35263148),
    );
    // And from the ready pose to a point ahead with a rotation the hand cannot take there.
    let ready = robot.default_q().to_vec();
    let turned = Pose::new(
        Vec3::new(0.5, 0.0, 0.5413129),
        Quat::from_xyzw(0.70708793, -0.0051624333, -0.70708793, 0.0051624337),
    );
    let o = ServoOptions::default();
    let fastest = robot.max_velocity().iter().copied().fold(0.0, f32::max);
    for (start, target, arrives) in [(beside, across, true), (ready, turned, false)] {
        let (states, statuses, _) = servo_until(&device, &worlds, &start, target, 2500);
        assert_eq!(
            statuses.last() == Some(&ServoStatus::Arrived),
            arrives,
            "{:?}",
            statuses.last()
        );
        let mut most = 0.0f32;
        for w in states.windows(2) {
            let moved = robot.ee_pose(&w[1].position, 0).position
                - robot.ee_pose(&w[0].position, 0).position;
            most = most.max(moved.length() / o.dt);
        }
        assert!(
            most <= o.linear * (1.0 + fastest * o.dt),
            "the hand reaches {most} m/s"
        );
    }
}

/// With a joint at the end of its range the others bring the hand the rest of the way: the joint
/// is held there in the solve, and the others solved for all of what is left. A chain on a slide
/// reaches for a pose its slide runs out of travel toward; solved as if the slide went on and
/// braked for its end afterwards, the turning joints move only their part and the hand never
/// arrives.
#[test]
fn servo_reaches_on_with_a_joint_at_the_end_of_its_range() {
    let limit = r#"<limit lower="-2.8" upper="2.8" velocity="2" effort="1"/>"#;
    let urdf = format!(
        r#"<robot name="slide"><link name="base"/><link name="carriage"/><link name="shoulder"/>
        <link name="upper"/><link name="fore"/><link name="w1"/><link name="w2"/><link name="ee"/>
        <joint name="slide" type="prismatic"><parent link="base"/><child link="carriage"/>
          <axis xyz="1 0 0"/><limit lower="-0.5" upper="0.5" velocity="0.5" effort="1"/></joint>
        <joint name="pan" type="revolute"><parent link="carriage"/><child link="shoulder"/>
          <origin xyz="0 0 0.3"/><axis xyz="0 0 1"/>{limit}</joint>
        <joint name="lift" type="revolute"><parent link="shoulder"/><child link="upper"/>
          <axis xyz="0 1 0"/>{limit}</joint>
        <joint name="elbow" type="revolute"><parent link="upper"/><child link="fore"/>
          <origin xyz="0 0 0.4"/><axis xyz="0 1 0"/>{limit}</joint>
        <joint name="wrist1" type="revolute"><parent link="fore"/><child link="w1"/>
          <origin xyz="0 0 0.4"/><axis xyz="0 1 0"/>{limit}</joint>
        <joint name="wrist2" type="revolute"><parent link="w1"/><child link="w2"/>
          <origin xyz="0 0 0.08"/><axis xyz="0 0 1"/>{limit}</joint>
        <joint name="wrist3" type="revolute"><parent link="w2"/><child link="ee"/>
          <origin xyz="0 0 0.08"/><axis xyz="1 0 0"/>{limit}</joint></robot>"#
    );
    let options = RobotOptions {
        ee_links: vec!["ee".into()],
        collision_model: Some(CollisionModel::default()),
        ..Default::default()
    };
    let robot = Robot::from_urdf(&urdf, &options).unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let start = [0.1, 0.3, 0.6, 1.0, 0.5, 0.3, 0.2];
    // A millimeter short of where the hand ends reaching 1.5 m outward from there.
    let target = Pose::new(
        Vec3::new(1.132478, 0.6048513, 0.5363044),
        Quat::from_xyzw(0.04745891, 0.8777669, 0.059711717, 0.47297713),
    );
    let (states, statuses, _) = servo_until(&device, &worlds, &start, target, 2500);
    let at_end = states
        .iter()
        .filter(|s| robot.upper()[0] - s.position[0] < 1e-3)
        .count();
    assert!(
        at_end > 50,
        "the slide is at the end of its travel on {at_end} steps"
    );
    assert_eq!(statuses.last(), Some(&ServoStatus::Arrived));
    within_limits(&robot, &states, ServoOptions::default().dt);
}

/// With a fifth of the default damping, a servo toward a target out of reach stretches out and
/// stalls there once, the hand never backing away: near the singular pose the solve's weakest
/// direction is damped by what the joints can follow. Without that they arrive at full stretch
/// too fast to stop, the solve turns over and the hand swings back 0.29 m.
#[test]
fn servo_with_little_damping_stalls_once_short_of_a_target_out_of_reach() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, 0);
    let target = Pose::new(hand.position + Vec3::new(1.5, 0.0, 0.0), hand.rotation);
    let o = ServoOptions {
        damping: 0.01,
        ..Default::default()
    };
    let statuses = servo_statuses(&device, &worlds, &start, target, 2500, &o);
    let stalled = statuses
        .iter()
        .position(|s| *s == ServoStatus::Stalled)
        .expect("it stalls");
    assert!(
        statuses[..stalled]
            .iter()
            .all(|s| *s == ServoStatus::Normal)
            && statuses[stalled..]
                .iter()
                .all(|s| *s == ServoStatus::Stalled),
        "normal, then stalled from step {stalled} on"
    );
    // The hand never backs away from the target: by no more than the default damping's run is
    // held to at its end.
    let mut state = JointState {
        position: start,
        ..JointState::new(robot.dof())
    };
    let mut least = f32::INFINITY;
    for k in 0..2500 {
        let step = batchplan::servo(&device, &worlds, 0, &state, target, &o).unwrap();
        least = least.min(step.error);
        assert!(
            step.error - least < 1e-4,
            "step {k}: {} m away, having come {least} m near",
            step.error
        );
        state = step.state;
    }
    assert!(least > 0.5, "the target is out of reach: {least} m");
}

/// Moving well one way, then sent to a target the other way: its joints turn back, each commanded
/// against the way it is asked for a few steps, and every step until it arrives is normal.
#[test]
fn servo_turning_back_is_not_stalled() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, 0);
    let ahead = Pose::new(hand.position + Vec3::new(0.15, 0.0, 0.0), hand.rotation);
    let back = Pose::new(hand.position - Vec3::new(0.05, 0.0, 0.0), hand.rotation);
    let o = ServoOptions::default();
    let mut state = JointState {
        position: start,
        ..JointState::new(robot.dof())
    };
    for _ in 0..40 {
        state = batchplan::servo(&device, &worlds, 0, &state, ahead, &o)
            .unwrap()
            .state;
    }
    let speed = state.velocity.iter().map(|v| v.abs()).fold(0.0, f32::max);
    assert!(speed > 0.1, "moving well: {speed} rad/s");
    let (mut states, mut statuses) = (vec![], vec![]);
    for _ in 0..3000 {
        let step = batchplan::servo(&device, &worlds, 0, &state, back, &o).unwrap();
        state = step.state;
        states.push(state.clone());
        statuses.push(step.status);
        if statuses.last() == Some(&ServoStatus::Arrived) {
            break;
        }
    }
    let (last, before) = statuses.split_last().unwrap();
    assert_eq!(*last, ServoStatus::Arrived);
    assert!(
        before.iter().all(|s| *s == ServoStatus::Normal),
        "{before:?}"
    );
    // On the first step back some joint still moves the way it went, against how it moves later.
    let (first, later) = (&states[0].velocity, &states[30].velocity);
    let against = (0..robot.dof()).any(|j| first[j] * later[j] < 0.0 && later[j].abs() > 1e-3);
    assert!(against, "a joint turns back: {first:?} then {later:?}");
}

#[test]
fn a_wall_too_close_to_stop_for_is_reported_as_a_halt_into_it() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let free = device.upload(&[World::default()]).unwrap();
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, 0);
    let target = Pose::new(hand.position + Vec3::new(0.4, 0.0, 0.0), hand.rotation);
    let o = ServoOptions::default();
    let mut state = JointState {
        position: start,
        ..JointState::new(robot.dof())
    };
    for _ in 0..100 {
        state = batchplan::servo(&device, &free, 0, &state, target, &o)
            .unwrap()
            .state;
    }
    // A thin wall just ahead of the arm, moving at full speed: 3 mm away, closer than it can stop.
    let wall_at = |gap: f32| {
        let at = robot.ee_pose(&state.position, 0).position + Vec3::new(gap, 0.0, 0.0);
        World::new(vec![Obstacle::cuboid(at, Vec3::new(0.005, 0.15, 0.15))])
    };
    // Exact clearances, as far out as the wall goes.
    let exact = CollisionWeights {
        margin: 0.5,
        ..CollisionWeights::NONE
    };
    let clearance = |world: World| {
        let worlds = device.upload(&[world]).unwrap();
        let e = device
            .evaluate(&worlds, &[0], &state.position, &exact)
            .unwrap();
        e.world_clearance[0]
    };
    let gap = 0.15 - (clearance(wall_at(0.15)) - 0.003);
    let worlds = device.upload(&[wall_at(gap)]).unwrap();
    let speed = state.velocity.iter().map(|v| v.abs()).fold(0.0, f32::max);
    assert!(speed > 0.05, "the arm moves at {speed} rad/s");
    let mut collided = false;
    for k in 0..200 {
        let step = batchplan::servo(&device, &worlds, 0, &state, target, &o).unwrap();
        if !clear(&device, &worlds, &step.state.position) {
            collided = true;
            assert!(
                matches!(step.status, ServoStatus::Halted { clearance } if clearance <= 0.0),
                "step {k} collides as {:?}",
                step.status
            );
        }
        state = step.state;
    }
    assert!(collided, "the wall is closer than the arm can stop");
    assert!(state.velocity.iter().all(|v| v.abs() < 1e-3), "it rests");
}

#[test]
fn a_box_ahead_of_the_takeover_stops_the_robot_before_it() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let first = sweep(&robot, &device);
    let duration = first.duration();
    // A long budget leaves 0.6 s between the replan and its takeover.
    let o = FollowerOptions {
        budget: 0.6,
        ..Default::default()
    };
    let mut follower = Follower::try_new(&robot, 0, first.clone(), 0.0, o).unwrap();
    let big = box_at(&robot, &first, 0.6 * duration);
    let mut worlds = device.upload(&[World::default()]).unwrap();
    let (mut t, mut takeover, mut statuses) = (0.0, None, vec![]);
    let mut replan: Option<Trajectory> = None;
    while t < 4.0 * duration {
        if (t - 0.1 * duration).abs() < DT / 2.0 {
            worlds = device.upload(&[World::new(vec![big.clone()])]).unwrap();
        }
        if takeover.is_some_and(|at: f32| (t - (at - 0.6 + 2.0 * DT)).abs() < DT / 2.0) {
            // A small box where the hand is 0.4 s before the takeover: clear of the robot now, of
            // where the replan takes over and of the replan, but not of the old trajectory between.
            let at = takeover.unwrap();
            let hand = robot
                .ee_pose(&state_at(&first, at - 0.4).position, 0)
                .position;
            let small = Obstacle::cuboid(hand, Vec3::splat(0.005));
            worlds = device
                .upload(&[World::new(vec![big.clone(), small])])
                .unwrap();
            assert!(clear(&device, &worlds, &state_at(&first, t).position));
            assert!(clear(&device, &worlds, &state_at(&first, at).position));
            let between = (1..10).map(|k| t + (at - t) * k as f32 / 10.0);
            let blocked = between
                .filter(|&s| !clear(&device, &worlds, &state_at(&first, s).position))
                .count();
            assert!(
                blocked > 0,
                "the box blocks the old trajectory before the takeover"
            );
            let replan = replan.as_ref().expect("the replan was handed over");
            let along = (0..=100).map(|k| replan.duration() * k as f32 / 100.0);
            for s in along {
                assert!(clear(&device, &worlds, &state_at(replan, s).position));
            }
        }
        let tick = follower.tick(&device, &worlds, t, None).unwrap();
        assert!(
            clear(&device, &worlds, &tick.state.position),
            "at {t:.2} s the robot collides ({:?})",
            tick.status
        );
        if let FollowStatus::Replanned { at, trajectory } = &tick.status
            && takeover.is_none()
        {
            takeover = Some(*at);
            replan = Some(trajectory.clone());
        }
        statuses.push(tick.status.clone());
        if matches!(tick.status, FollowStatus::Arrived | FollowStatus::Blocked) {
            break;
        }
        t += DT;
    }
    assert!(
        takeover.is_some(),
        "the big box made it replan: {statuses:?}"
    );
    assert_eq!(
        statuses.last(),
        Some(&FollowStatus::Blocked),
        "{statuses:?}"
    );
}

/// From `after` to `before` (seconds) along `replan`, the center of the robot's sphere that is
/// farthest outside every sphere of the robot along `first`, and its distance outside them.
fn astray(
    robot: &Robot,
    replan: &Trajectory,
    first: &Trajectory,
    after: f32,
    before: f32,
) -> (Vec3, f32) {
    let samples =
        |from: f32, to: f32| (0..=100).map(move |k| from + (to - from) * k as f32 / 100.0);
    let along: Vec<[f32; 4]> = samples(0.0, first.duration())
        .flat_map(|u| robot.spheres(&state_at(first, u).position))
        .collect();
    let outside = |p: Vec3| {
        let each = along.iter();
        each.map(|&[x, y, z, r]| p.distance(Vec3::new(x, y, z)) - r)
            .fold(f32::INFINITY, f32::min)
    };
    samples(after.max(0.0), before.min(replan.duration()))
        .flat_map(|s| robot.spheres(&state_at(replan, s).position))
        .map(|[x, y, z, _]| Vec3::new(x, y, z))
        .map(|p| (p, outside(p)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("samples")
}

/// A follower on the sweep with `budget`, a box `half` wide each way where the hand is at `when`
/// of the sweep that appears at `appears` (seconds), ticked from then until it replans: the follower, the sweep, the
/// box, the time of the tick that replanned, and the replan with its takeover.
fn replanning(
    robot: &Robot,
    device: &Device,
    budget: f32,
    (when, half): (f32, f32),
    appears: f32,
) -> (Follower, Trajectory, Obstacle, f32, f32, Trajectory) {
    let first = sweep(robot, device);
    let o = FollowerOptions {
        budget,
        ..Default::default()
    };
    let mut follower = Follower::try_new(robot, 0, first.clone(), 0.0, o).unwrap();
    let hand = state_at(&first, when * first.duration()).position;
    let big = Obstacle::cuboid(robot.ee_pose(&hand, 0).position, Vec3::splat(half));
    let worlds = device.upload(&[World::new(vec![big.clone()])]).unwrap();
    let mut t = appears;
    loop {
        let tick = follower.tick(device, &worlds, t, None).unwrap();
        if let FollowStatus::Replanned { at, trajectory } = tick.status {
            return (follower, first, big, t, at, trajectory);
        }
        assert_eq!(tick.status, FollowStatus::Following);
        t += DT;
    }
}

/// A replan that something put in its way before it takes over is dropped. Where the old
/// trajectory still collides, it is planned again around both, from before that collision: a stop
/// there left the robot blocked short of its goal, and a replan from past it would take over onto
/// a collision. Where the old trajectory is clear again, as when the box it went around is taken
/// away, the follower keeps to it and arrives.
#[test]
fn a_pending_replan_that_collides_is_planned_again() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let duration = sweep(&robot, &device).duration();

    // A box on the replan a second after it takes over, clear of the old trajectory before.
    let (mut follower, first, big, t, at, replan) =
        replanning(&robot, &device, 0.3, (0.6, 0.05), 0.1 * duration);
    let hand = robot.ee_pose(&state_at(&replan, 1.0).position, 0).position;
    let small = Obstacle::cuboid(hand, Vec3::splat(0.04));
    let worlds = device.upload(&[World::new(vec![big, small])]).unwrap();
    assert!(!clear(&device, &worlds, &state_at(&replan, 1.0).position));
    let mut s = t;
    while s <= at {
        assert!(clear(&device, &worlds, &state_at(&first, s).position));
        s += 0.01;
    }
    let tick = follower.tick(&device, &worlds, t + DT, None).unwrap();
    let FollowStatus::Replanned {
        at: again,
        trajectory,
    } = &tick.status
    else {
        panic!("planned again: {:?}", tick.status);
    };
    assert!(*again > at, "it takes over later, {again} s against {at} s");
    let along = (0..=100).map(|k| trajectory.duration() * k as f32 / 100.0);
    for s in along {
        assert!(
            clear(&device, &worlds, &state_at(trajectory, s).position),
            "the new replan at {s:.2} s of it"
        );
    }

    // Just before the replan takes over, the box is taken away and a 4 mm cube put on the replan
    // where its hand is farthest from the old trajectory's, clear of the old trajectory all
    // along: the follower keeps to that and arrives.
    let (mut follower, first, big, mut t, at, replan) =
        replanning(&robot, &device, 1.2, (0.6, 0.05), 0.1 * duration);
    let boxed = device.upload(&[World::new(vec![big])]).unwrap();
    while t + 2.0 * DT < at {
        t += DT;
        let tick = follower.tick(&device, &boxed, t, None).unwrap();
        assert_eq!(tick.status, FollowStatus::Following);
    }
    // Within the budget of the tick, so that no replan could start before the replan meets it.
    let (on, outside) = astray(&robot, &replan, &first, 0.0, at - t + 1.1);
    assert!(
        outside > 0.01,
        "the replan strays {outside} m from the old trajectory"
    );
    let cube = Obstacle::cuboid(on, Vec3::splat(0.002));
    let worlds = device.upload(&[World::new(vec![cube])]).unwrap();
    assert!(
        !clear_along(&device, &worlds, &replan),
        "the cube is on the replan"
    );
    let mut s = t;
    while s <= first.duration() {
        assert!(clear(&device, &worlds, &state_at(&first, s).position));
        s += 0.01;
    }
    let mut statuses = vec![];
    while t < 2.0 * first.duration() {
        t += DT;
        let tick = follower.tick(&device, &worlds, t, None).unwrap();
        statuses.push(tick.status.clone());
        if matches!(tick.status, FollowStatus::Arrived | FollowStatus::Blocked) {
            break;
        }
    }
    let followed = statuses[..statuses.len() - 1]
        .iter()
        .all(|s| *s == FollowStatus::Following);
    assert!(followed, "{statuses:?}");
    assert_eq!(
        statuses.last(),
        Some(&FollowStatus::Arrived),
        "{statuses:?}"
    );

    // A 2 cm box the old trajectory passes through from `enters` to `leaves`, appearing a second
    // before it enters, so the replan takes over about 0.2 s before. A tenth of a second before
    // that, a cube on the replan past the budget: the old trajectory enters the box within the
    // budget, so no replan can start before it does, and the robot stops rather than take over a
    // replan from past the box, where the old trajectory is clear again.
    let first = sweep(&robot, &device);
    let thin = box_at(&robot, &first, 0.6 * duration);
    let thin = Obstacle::cuboid(thin.pose().position, Vec3::splat(0.01));
    let boxed = device.upload(&[World::new(vec![thin])]).unwrap();
    let meeting: Vec<f32> = (0..=400)
        .map(|k| duration * k as f32 / 400.0)
        .filter(|&s| !clear(&device, &boxed, &state_at(&first, s).position))
        .collect();
    let (enters, leaves) = (meeting[0], meeting[meeting.len() - 1]);
    let (mut follower, first, big, _, at, replan) =
        replanning(&robot, &device, 0.8, (0.6, 0.01), enters - 1.0);
    let now = at - 0.1;
    assert!(
        now + 0.8 > leaves,
        "the budget reaches past the box, at {leaves} s"
    );
    let after = now + 0.9 - at;
    let (on, outside) = astray(&robot, &replan, &first, after, f32::INFINITY);
    assert!(
        outside > 0.01,
        "the replan strays {outside} m from the old trajectory"
    );
    let cube = Obstacle::cuboid(on, Vec3::splat(0.002));
    let worlds = device.upload(&[World::new(vec![big, cube])]).unwrap();
    assert!(
        !clear_along(&device, &worlds, &replan),
        "the cube is on the replan"
    );
    let collides = (0..100)
        .map(|k| now + 0.8 * k as f32 / 100.0)
        .find(|&s| !clear(&device, &worlds, &state_at(&first, s).position));
    assert!(
        collides.is_some(),
        "the old trajectory meets the box within the budget"
    );
    let tick = follower.tick(&device, &worlds, now, None).unwrap();
    assert!(
        matches!(tick.status, FollowStatus::Stopping { .. }),
        "the old trajectory meets the box at {collides:?} s: {:?}",
        tick.status
    );
}

#[test]
fn a_stop_that_runs_into_another_box_names_it() {
    let robot = common::panda().unwrap();
    for device in common::devices(&robot) {
        let first = sweep(&robot, &device);
        let duration = first.duration();
        let o = FollowerOptions {
            budget: duration,
            ..Default::default()
        };
        let mut follower = Follower::try_new(&robot, 0, first.clone(), 0.0, o).unwrap();
        let ahead = box_at(&robot, &first, 0.8 * duration);
        let worlds = device.upload(&[World::new(vec![ahead.clone()])]).unwrap();
        let t = 0.2 * duration;
        let tick = follower.tick(&device, &worlds, t, None).unwrap();
        assert!(
            matches!(&tick.status, FollowStatus::Stopping { contacts } if names(contacts, 0)),
            "{:?}",
            tick.status
        );
        // A second box where the stop comes to rest: the stop runs into it, not the first.
        let stop = follower.trajectory().clone();
        let rest = box_at(&robot, &stop, stop.duration());
        let worlds = device.upload(&[World::new(vec![ahead, rest])]).unwrap();
        let tick = follower.tick(&device, &worlds, t + DT, None).unwrap();
        assert!(
            matches!(&tick.status, FollowStatus::Collides { contacts, .. } if names(contacts, 1)),
            "{}: {:?}",
            device.name(),
            tick.status
        );
    }
}

#[test]
fn a_motion_too_near_its_end_to_stop_names_what_it_collides_with() {
    let robot = common::panda().unwrap();
    for device in common::devices(&robot) {
        // At full speed, 0.2 s from the end of the path, with a box over the hand at the goal:
        // the path ends sooner than any stop would, so it runs to its end, into the box.
        let first = sweep_at(&robot, &device, 1.0);
        let duration = first.duration();
        let mut follower =
            Follower::try_new(&robot, 0, first.clone(), 0.0, FollowerOptions::default()).unwrap();
        let worlds = device
            .upload(&[World::new(vec![box_at(&robot, &first, duration)])])
            .unwrap();
        let tick = follower
            .tick(&device, &worlds, duration - 0.2, None)
            .unwrap();
        assert!(
            matches!(&tick.status, FollowStatus::Collides { contacts, .. } if names(contacts, 0)),
            "{}: {:?}",
            device.name(),
            tick.status
        );
    }
}

/// On every device, a ball stepped 10 nm at a time through the radius at which it first touches
/// the rest of the motion: each stop names the ball, though a GPU device's check may find a graze
/// its CPU threads' contacts put a hair outside.
#[test]
fn a_graze_is_named_on_every_device() {
    let robot = common::panda().unwrap();
    let cpu = Device::cpu(&robot).unwrap();
    let first = sweep(&robot, &cpu);
    let duration = first.duration();
    let o = FollowerOptions {
        budget: duration,
        ..Default::default()
    };
    let t = 0.2 * duration;
    let ahead = robot
        .ee_pose(&state_at(&first, 0.6 * duration).position, 0)
        .position;
    let center = ahead - Vec3::new(0.0, 0.0, 0.12);
    // The radius at which a ball there first touches the samples the follower checks.
    let point = cpu
        .upload(&[World::new(vec![Obstacle::sphere(center, 0.0)])])
        .unwrap();
    let mut touch = f32::INFINITY;
    for k in 0.. {
        let at = (t + k as f32 * o.check_every).min(duration);
        let near = cpu
            .contacts(&point, &[0], &state_at(&first, at).position, 1.0)
            .unwrap();
        let ball = near[0]
            .iter()
            .filter(|c| matches!(c, Contact::World { .. }))
            .map(Contact::distance);
        touch = ball.fold(touch, f32::min);
        if at >= duration {
            break;
        }
    }
    assert!(touch.is_finite() && touch > 0.01, "{touch}");
    for device in common::devices(&robot) {
        let mut stopped = 0;
        for step in -50..50 {
            let radius = touch + step as f32 * 1e-8;
            let ball = World::new(vec![Obstacle::sphere(center, radius)]);
            let worlds = device.upload(&[ball]).unwrap();
            let mut follower = Follower::try_new(&robot, 0, first.clone(), 0.0, o.clone()).unwrap();
            match follower.tick(&device, &worlds, t, None).unwrap().status {
                FollowStatus::Stopping { contacts } | FollowStatus::Collides { contacts, .. } => {
                    assert!(!contacts.is_empty(), "{}: radius {radius}", device.name());
                    stopped += 1;
                }
                FollowStatus::Following => {}
                status => panic!("{status:?}"),
            }
        }
        assert!(
            stopped > 10 && stopped < 90,
            "{}: {stopped} of 100",
            device.name()
        );
    }
}

#[test]
fn a_stop_that_cannot_end_short_of_a_box_reports_the_collision() {
    let robot = common::panda().unwrap();
    for device in common::devices(&robot) {
        let name = device.name();
        // At full speed, with a box 0.2 s ahead: too close to stop for.
        let first = sweep_at(&robot, &device, 1.0);
        let duration = first.duration();
        let mut follower =
            Follower::try_new(&robot, 0, first.clone(), 0.0, FollowerOptions::default()).unwrap();
        let mut worlds = device.upload(&[World::default()]).unwrap();
        let (mut t, mut reported, mut collided) = (0.0, None, None);
        while t < 4.0 * duration {
            if (t - 0.4 * duration).abs() < 0.005 {
                let hand = robot
                    .ee_pose(&state_at(&first, t + 0.2).position, 0)
                    .position;
                worlds = device
                    .upload(&[World::new(vec![Obstacle::cuboid(hand, Vec3::splat(0.01))])])
                    .unwrap();
                assert!(clear(&device, &worlds, &state_at(&first, t).position));
            }
            let tick = follower.tick(&device, &worlds, t, None).unwrap();
            if let FollowStatus::Collides { at, contacts } = &tick.status {
                // What the motion it is on meets at `at`, where its stop samples on its own clock.
                let q = state_at(follower.trajectory(), at - follower.began()).position;
                let there = device.contacts(&worlds, &[0], &q, 0.0).unwrap().remove(0);
                let same = there.len() == contacts.len()
                    && there
                        .iter()
                        .zip(contacts)
                        .all(|(a, b)| (a.distance() - b.distance()).abs() < 1e-5);
                assert!(
                    names(contacts, 0) && same,
                    "{name}: {contacts:?} against {there:?}"
                );
                reported.get_or_insert(*at);
            }
            if !clear(&device, &worlds, &tick.state.position) {
                collided.get_or_insert(t);
            }
            if matches!(tick.status, FollowStatus::Arrived | FollowStatus::Blocked) {
                break;
            }
            t += 0.01;
        }
        let collided = collided.expect("no stop ends short of the box");
        let at = reported.expect("the follower reports the collision");
        assert!(
            (at - collided).abs() <= FollowerOptions::default().check_every + 0.01,
            "{name}: it reports a collision at {at} s; the robot collides at {collided} s"
        );
    }
}

#[test]
fn a_robot_held_far_back_is_followed_from_where_it_is() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let first = sweep(&robot, &device);
    let duration = first.duration();
    let mut follower =
        Follower::try_new(&robot, 0, first.clone(), 0.0, FollowerOptions::default()).unwrap();
    // A servo a little short of its command: the trajectory goes on as it was.
    let t = 0.4 * duration;
    let mut short = state_at(&first, t);
    short.position[0] -= 0.1;
    let tick = follower.tick(&device, &worlds, t, Some(&short)).unwrap();
    assert_eq!(tick.status, FollowStatus::Following);
    assert_eq!(tick.state, state_at(&first, t));
    // Held back where it was a third of the way earlier: a new trajectory from there.
    let held = state_at(&first, 0.1 * duration);
    let tick = follower.tick(&device, &worlds, t, Some(&held)).unwrap();
    let FollowStatus::Reanchored { off } = tick.status else {
        panic!("{:?}", tick.status);
    };
    let farthest = (0..robot.dof())
        .map(|j| (held.position[j] - state_at(&first, t).position[j]).abs())
        .fold(0.0, f32::max);
    assert!((off - farthest).abs() < 1e-5 && off > 0.2, "{off}");
    let from = (0..robot.dof()).map(|j| (tick.state.position[j] - held.position[j]).abs());
    assert!(from.fold(0.0, f32::max) < 1e-5, "{:?}", tick.state);
    let speed = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let gap = (0..robot.dof()).map(|j| (tick.state.velocity[j] - held.velocity[j]).abs());
    assert!(gap.fold(0.0, f32::max) < 1e-3 && speed(&held.velocity) > 0.1);
    assert_eq!(follower.began(), t);
    // Then followed to the goal.
    let mut now = t;
    let status = loop {
        now += DT;
        let tick = follower.tick(&device, &worlds, now, None).unwrap();
        if !matches!(tick.status, FollowStatus::Following) || now > t + 4.0 * duration {
            break tick;
        }
    };
    assert_eq!(status.status, FollowStatus::Arrived);
    assert_eq!(status.state.position, TO);
    // Held inside a box, it cannot plan from there: held at rest there, blocked.
    let mut follower =
        Follower::try_new(&robot, 0, first.clone(), 0.0, FollowerOptions::default()).unwrap();
    let boxed = device
        .upload(&[World::new(vec![box_at(&robot, &first, 0.1 * duration)])])
        .unwrap();
    let tick = follower.tick(&device, &boxed, t, Some(&held)).unwrap();
    assert_eq!(tick.status, FollowStatus::Blocked);
    assert_eq!(tick.state.position, held.position);
    assert!(speed(&tick.state.velocity) == 0.0);
    let tick = follower.tick(&device, &boxed, t + DT, None).unwrap();
    assert_eq!(tick.status, FollowStatus::Blocked);
    assert_eq!(tick.state.position, held.position);
    // A measured state of the wrong size is refused.
    let wrong = JointState::new(robot.dof() - 1);
    assert!(matches!(
        follower.tick(&device, &worlds, t, Some(&wrong)),
        Err(Error::Input(_))
    ));
}

/// A rod 24 cm long held by one end, pointing out of the hand.
fn rod() -> Held {
    Held {
        parts: vec![],
        carries: vec![],
        touch_links: vec![],
        also: vec![],
        hand: 0,
        object: Obstacle::cuboid(Vec3::ZERO, Vec3::new(0.02, 0.02, 0.12)),
        grasp: Pose::new(Vec3::new(0.0, 0.0, -0.12), Quat::IDENTITY),
        locked: Default::default(),
        spheres: Default::default(),
        payload: None,
    }
}

/// The sweep carrying the rod, at `speed`.
fn carry_at(robot: &Robot, device: &Device, speed: f32) -> Trajectory {
    let worlds = device.upload(&[World::default()]).unwrap();
    let problem = PlanProblem {
        holding: Some(rod()),
        ..PlanProblem::new(0, FROM.to_vec(), TO.to_vec())
    };
    let plans = batchplan::plan(device, &worlds, &[problem], &PlanOptions::default()).unwrap();
    let path = plans.best(0).expect("a free sweep plans holding the rod");
    Trajectory::try_new(robot, path, speed).unwrap()
}

/// A box of half size `half` at the rod's far end as `trajectory` has it at time `t`: 21 cm out
/// of the hand, clear of the arm.
fn box_at_the_rod(robot: &Robot, trajectory: &Trajectory, t: f32, half: f32) -> Obstacle {
    let hand = robot.ee_pose(&state_at(trajectory, t).position, 0);
    let tip = hand.position + hand.rotation * Vec3::Z * 0.21;
    Obstacle::cuboid(tip, Vec3::splat(half))
}

/// The sweep carrying the rod, at half speed, and a world with a box at the rod's far end as the
/// sweep has it at time `at` of its duration: in the rod's way, and clear of the arm all along.
fn carry(robot: &Robot, device: &Device, at: f32) -> (Trajectory, World) {
    let carry = carry_at(robot, device, 0.5);
    let boxed = box_at_the_rod(robot, &carry, at * carry.duration(), 0.03);
    (carry, World::new(vec![boxed]))
}

/// A device of `device`'s for the robot holding the rod, as attaching it gives one.
fn holding_the_rod(robot: &Robot, device: &Device) -> Device {
    let held = robot.attach(&rod().attachment(robot).unwrap()).unwrap();
    device.with_robot(&held).unwrap()
}

/// Whether `contacts` name the rod against obstacle 0, and nothing else.
fn name_the_rod(contacts: &[Contact]) -> bool {
    let named = |c: &Contact| matches!(c, Contact::World { link, obstacle: 0, .. } if link == "held by hand 0");
    !contacts.is_empty() && contacts.iter().all(named)
}

/// Whether every state of `trajectory`, a hundredth of a second apart, is clear on `device`.
fn clear_along(device: &Device, worlds: &Worlds, trajectory: &Trajectory) -> bool {
    let samples = (trajectory.duration() / 0.01).ceil() as usize;
    (0..=samples).all(|k| {
        let t = trajectory.duration() * k as f32 / samples as f32;
        clear(device, worlds, &state_at(trajectory, t).position)
    })
}

/// A follower that keeps its path, carrying a rod toward a box only the rod would hit: holding it,
/// it stops short and names the rod; told of no rod, it carries on through.
#[test]
fn a_follower_stops_for_what_the_object_it_holds_would_hit() {
    let robot = common::panda().unwrap();
    for device in common::devices(&robot) {
        let name = device.name();
        let (carry, boxed) = carry(&robot, &device, 0.6);
        let duration = carry.duration();
        let free = device.upload(&[World::default()]).unwrap();
        let blocked = device.upload(&[boxed]).unwrap();
        let holder = holding_the_rod(&robot, &device);
        assert!(
            clear_along(&device, &blocked, &carry) && !clear_along(&holder, &blocked, &carry),
            "{name}: the box is in the rod's way and not the arm's"
        );
        let run = |holding: Option<Held>| {
            let o = FollowerOptions {
                replan: false,
                holding,
                ..Default::default()
            };
            let mut follower = Follower::try_new(&robot, 0, carry.clone(), 0.0, o).unwrap();
            let (mut t, mut statuses) = (0.0, vec![]);
            while t < 4.0 * duration {
                let worlds = if t < 0.1 * duration { &free } else { &blocked };
                let tick = follower.tick(&device, worlds, t, None).unwrap();
                let rod_clear = clear(&holder, worlds, &tick.state.position);
                statuses.push((tick.status.clone(), rod_clear));
                if matches!(tick.status, FollowStatus::Arrived | FollowStatus::Blocked) {
                    break;
                }
                t += DT;
            }
            statuses
        };
        let statuses = run(Some(rod()));
        let stopping = |s: &FollowStatus| matches!(s, FollowStatus::Stopping { contacts } if name_the_rod(contacts));
        assert!(
            statuses.iter().any(|(s, _)| stopping(s))
                && statuses.iter().all(|(s, clear)| {
                    let kept = matches!(s, FollowStatus::Following | FollowStatus::Blocked);
                    *clear && (kept || stopping(s))
                }),
            "{name}: {statuses:?}"
        );
        assert_eq!(
            statuses.last().map(|(s, _)| s),
            Some(&FollowStatus::Blocked),
            "{name}"
        );
        // Told of no rod, the follower sees a clear path and carries the rod through the box.
        let statuses = run(None);
        assert!(
            statuses.iter().any(|(_, clear)| !clear)
                && statuses.last().map(|(s, _)| s) == Some(&FollowStatus::Arrived),
            "{name}: {statuses:?}"
        );
    }
}

/// A follower carrying the rod replans around a box only the rod would hit, and arrives with the
/// rod clear all the way.
#[test]
fn replans_carry_what_the_follower_holds() {
    let robot = common::panda().unwrap();
    for device in common::devices(&robot) {
        let name = device.name();
        let (carry, boxed) = carry(&robot, &device, 0.6);
        let duration = carry.duration();
        let free = device.upload(&[World::default()]).unwrap();
        let blocked = device.upload(&[boxed]).unwrap();
        let holder = holding_the_rod(&robot, &device);
        assert!(
            clear_along(&device, &blocked, &carry) && !clear_along(&holder, &blocked, &carry),
            "{name}: the box is in the rod's way and not the arm's"
        );
        let o = FollowerOptions {
            holding: Some(rod()),
            ..Default::default()
        };
        let mut follower = Follower::try_new(&robot, 0, carry.clone(), 0.0, o).unwrap();
        let (mut t, mut statuses) = (0.0, vec![]);
        while t < 4.0 * duration {
            let worlds = if t < 0.3 * duration { &free } else { &blocked };
            let tick = follower.tick(&device, worlds, t, None).unwrap();
            assert!(
                clear(&holder, worlds, &tick.state.position),
                "{name}: at {t:.2} s the rod collides ({:?})",
                tick.status
            );
            if let FollowStatus::Replanned { trajectory, .. } = &tick.status {
                assert!(
                    clear_along(&holder, &blocked, trajectory),
                    "{name}: the replan takes the rod through the box"
                );
            }
            statuses.push(tick.status.clone());
            if matches!(tick.status, FollowStatus::Arrived | FollowStatus::Blocked) {
                break;
            }
            t += DT;
        }
        let replanned = |s: &FollowStatus| matches!(s, FollowStatus::Replanned { .. });
        assert!(
            statuses.iter().any(replanned) && statuses.last() == Some(&FollowStatus::Arrived),
            "{name}: {statuses:?}"
        );
    }
}

/// Held back where the straight way to the goal takes the rod through a box, a follower holding
/// the rod plans from there around it.
#[test]
fn a_robot_held_far_back_is_followed_from_where_it_is_with_what_it_holds() {
    let robot = common::panda().unwrap();
    for device in common::devices(&robot) {
        let name = device.name();
        let (carry, boxed) = carry(&robot, &device, 0.6);
        let duration = carry.duration();
        let blocked = device.upload(&[boxed]).unwrap();
        let holder = holding_the_rod(&robot, &device);
        assert!(
            clear_along(&device, &blocked, &carry) && !clear_along(&holder, &blocked, &carry),
            "{name}: the box is in the rod's way and not the arm's"
        );
        let o = FollowerOptions {
            holding: Some(rod()),
            // Room to find the way around from rest.
            budget: 0.5,
            ..Default::default()
        };
        let free = device.upload(&[World::default()]).unwrap();
        let mut follower = Follower::try_new(&robot, 0, carry.clone(), 0.0, o).unwrap();
        follower.tick(&device, &free, 0.0, None).unwrap();
        // At rest where it started, a third of the way into the motion: the box is ahead.
        let t = 0.3 * duration;
        let back = JointState {
            position: FROM.to_vec(),
            ..JointState::new(robot.dof())
        };
        let tick = follower.tick(&device, &blocked, t, Some(&back)).unwrap();
        assert!(
            matches!(tick.status, FollowStatus::Reanchored { .. }),
            "{name}: {:?}",
            tick.status
        );
        assert!(
            clear_along(&holder, &blocked, follower.trajectory()),
            "{name}: the way from where it was held takes the rod through the box"
        );
        assert_eq!(follower.trajectory().end(), TO, "{name}");
    }
}

/// At full speed with a box 0.2 s ahead of the rod alone, no stop ends short of it: the tick that
/// begins the stop checks the stop with the rod too, and reports the collision.
#[test]
fn a_stop_that_takes_the_held_object_into_a_box_reports_the_collision() {
    let robot = common::panda().unwrap();
    for device in common::devices(&robot) {
        let name = device.name();
        let carry = carry_at(&robot, &device, 1.0);
        let duration = carry.duration();
        let holder = holding_the_rod(&robot, &device);
        let o = FollowerOptions {
            holding: Some(rod()),
            ..Default::default()
        };
        let mut follower = Follower::try_new(&robot, 0, carry.clone(), 0.0, o).unwrap();
        let free = device.upload(&[World::default()]).unwrap();
        let t = 0.4 * duration;
        assert_eq!(
            follower.tick(&device, &free, t, None).unwrap().status,
            FollowStatus::Following
        );
        let ahead = box_at_the_rod(&robot, &carry, t + 0.2, 0.01);
        let blocked = device.upload(&[World::new(vec![ahead])]).unwrap();
        assert!(
            clear_along(&device, &blocked, &carry)
                && clear(&holder, &blocked, &state_at(&carry, t).position)
                && !clear(&holder, &blocked, &state_at(&carry, t + 0.2).position),
            "{name}: the box is 0.2 s ahead of the rod, and clear of the arm"
        );
        let tick = follower.tick(&device, &blocked, t + 0.01, None).unwrap();
        let FollowStatus::Collides { contacts, .. } = &tick.status else {
            panic!("{name}: {:?}", tick.status);
        };
        assert!(name_the_rod(contacts), "{name}: {contacts:?}");
    }
}

/// A follower holding the rod checks the robot of the device each tick is given: ticked on the
/// device, then on one made from it for the robot with a camera on its hand, it stops for a box
/// only the camera would hit.
#[test]
fn a_follower_holding_an_object_checks_the_robot_of_each_ticks_device() {
    let robot = common::panda().unwrap();
    for device in common::devices(&robot) {
        let name = device.name();
        let carry = carry_at(&robot, &device, 0.5);
        let duration = carry.duration();
        // A camera 20 cm to the side of the hand, and a box where it passes.
        let beside = Vec3::new(0.0, 0.2, 0.0);
        let camera = AttachedObject {
            name: "camera".into(),
            link: "ee_link".into(),
            shapes: vec![Obstacle::cuboid(beside, Vec3::splat(0.015))],
            touch_links: vec![],
            spheres: SphereOptions::default(),
            inertial: None,
        };
        let with_camera = robot.attach(&camera).unwrap();
        let filming = device.with_robot(&with_camera).unwrap();
        let hand = robot.ee_pose(&state_at(&carry, 0.6 * duration).position, 0);
        let boxed = Obstacle::cuboid(hand.position + hand.rotation * beside, Vec3::splat(0.03));
        let blocked = device.upload(&[World::new(vec![boxed])]).unwrap();
        let rod_and_camera = filming
            .with_robot(
                &with_camera
                    .attach(&rod().attachment(&with_camera).unwrap())
                    .unwrap(),
            )
            .unwrap();
        assert!(
            clear_along(&holding_the_rod(&robot, &device), &blocked, &carry)
                && !clear_along(&rod_and_camera, &blocked, &carry),
            "{name}: the box is in the camera's way, and not the arm's or the rod's"
        );
        let o = FollowerOptions {
            replan: false,
            holding: Some(rod()),
            ..Default::default()
        };
        let mut follower = Follower::try_new(&robot, 0, carry, 0.0, o).unwrap();
        let tick = follower.tick(&device, &blocked, 0.0, None).unwrap();
        assert_eq!(tick.status, FollowStatus::Following, "{name}");
        let tick = follower.tick(&filming, &blocked, DT, None).unwrap();
        let named = |c: &Contact| matches!(c, Contact::World { link, .. } if link == "camera");
        assert!(
            matches!(&tick.status, FollowStatus::Stopping { contacts } if contacts.iter().all(named)),
            "{name}: {:?}",
            tick.status
        );
    }
}

#[test]
fn a_hold_the_robot_cannot_take_is_an_input_error() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let (carry, _) = carry(&robot, &device, 0.6);
    let refused = |robot: &Robot, holding: Held| {
        let o = FollowerOptions {
            holding: Some(holding),
            ..Default::default()
        };
        matches!(
            Follower::try_new(robot, 0, carry.clone(), 0.0, o),
            Err(Error::Input(_))
        )
    };
    assert!(
        refused(&robot, Held { hand: 1, ..rod() }),
        "a hand it lacks"
    );
    let grid = SdfGrid::try_new([2, 2, 2], 0.1, Vec3::ZERO, &[1.0; 8]).unwrap();
    let grid = Obstacle::Sdf {
        grid: grid.into(),
        center: Vec3::ZERO,
        rotation: Quat::IDENTITY,
    };
    assert!(
        refused(
            &robot,
            Held {
                object: grid,
                ..rod()
            }
        ),
        "a distance grid"
    );
    let mut turned = rod();
    turned.grasp.rotation = Quat::from_xyzw(0.0, 0.0, 0.0, 2.0);
    assert!(
        refused(&robot, turned),
        "a grasp whose rotation is not unit"
    );
    let holding = robot.attach(&rod().attachment(&robot).unwrap()).unwrap();
    assert!(refused(&holding, rod()), "a robot that holds one already");
    assert!(!refused(&robot, rod()));
}

/// The hand moved 30 cm forward from the Panda's default configuration at 10 cm/s, as `follow`
/// moves it: the trajectory and the line's ends.
fn line(robot: &Robot, device: &Device) -> (Trajectory, Vec3, Vec3) {
    let worlds = device.upload(&[World::default()]).unwrap();
    let from = robot.ee_pose(robot.default_q(), 0);
    let to = Pose::new(from.position + Vec3::new(0.3, 0.0, 0.0), from.rotation);
    let path = ToolPath {
        world: 0,
        start: robot.default_q().to_vec(),
        hand: 0,
        waypoints: vec![to],
        hold: vec![],
        holding: None,
        also: vec![],
        tool_offset: None,
        tolerance: None,
    };
    let result = batchplan::follow(device, &worlds, &[path], &ToolPathOptions::default()).unwrap();
    assert_eq!(result.fraction[0], 1.0, "{:?}", result.stopped[0]);
    let speed = HandSpeed {
        hand: 0,
        linear: 0.1,
        angular: f32::INFINITY,
        near: None,
        tool_offset: None,
    };
    let trajectory = Trajectory::with_hand_speed(robot, &result.paths[0], &[speed]).unwrap();
    (trajectory, from.position, to.position)
}

/// The distance from `p` to the segment from `a` to `b`.
fn off_segment(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
    p.distance(a + (b - a) * t)
}

#[test]
fn a_follower_that_keeps_its_path_stops_on_it_where_the_rest_collides() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let (line, from, to) = line(&robot, &device);
    let duration = line.duration();
    let free = device.upload(&[World::default()]).unwrap();
    let middle = (from + to) / 2.0;
    let blocked = device
        .upload(&[World::new(vec![Obstacle::cuboid(
            middle,
            Vec3::splat(0.04),
        )])])
        .unwrap();
    assert!(
        !clear(&device, &blocked, &state_at(&line, duration / 2.0).position)
            && clear(&device, &blocked, &line.start())
            && clear(&device, &blocked, &line.end()),
        "the box blocks the line, and not its ends"
    );
    // The line with the box dropped onto its middle a tenth of the way along: the statuses, and
    // the hand's positions.
    let run = |replan: bool| {
        let o = FollowerOptions {
            replan,
            ..Default::default()
        };
        let mut follower = Follower::try_new(&robot, 0, line.clone(), 0.0, o).unwrap();
        let (mut t, mut statuses, mut hand) = (0.0, vec![], vec![]);
        while t < 4.0 * duration {
            let worlds = if t < duration / 10.0 { &free } else { &blocked };
            let tick = follower.tick(&device, worlds, t, None).unwrap();
            assert!(
                clear(&device, worlds, &tick.state.position),
                "at {t:.2} s the robot collides ({:?})",
                tick.status
            );
            hand.push(robot.ee_pose(&tick.state.position, 0).position);
            statuses.push(tick.status.clone());
            if matches!(tick.status, FollowStatus::Arrived | FollowStatus::Blocked) {
                break;
            }
            t += DT;
        }
        (statuses, hand)
    };
    // Replanning, it would leave the line for a way around the box.
    let (statuses, _) = run(true);
    assert!(
        statuses
            .iter()
            .any(|s| matches!(s, FollowStatus::Replanned { .. })),
        "{statuses:?}"
    );
    // Keeping its path, it stops on the line short of the box, at rest.
    let (statuses, hand) = run(false);
    let stopping =
        |s: &FollowStatus| matches!(s, FollowStatus::Stopping { contacts } if names(contacts, 0));
    assert!(
        statuses.iter().any(stopping)
            && statuses.iter().all(|s| {
                matches!(s, FollowStatus::Following | FollowStatus::Blocked) || stopping(s)
            }),
        "{statuses:?}"
    );
    assert_eq!(statuses.last(), Some(&FollowStatus::Blocked));
    let off = hand
        .iter()
        .map(|&p| off_segment(p, from, to))
        .fold(0.0, f32::max);
    assert!(off < 2e-3, "the hand strays {off} m from the line");
}

#[test]
fn a_follower_that_keeps_its_path_holds_a_robot_held_far_back_where_it_is() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let (line, ..) = line(&robot, &device);
    let t = line.duration() / 2.0;
    let mut held = state_at(&line, t);
    held.position[0] -= 0.3;
    assert!(held.velocity.iter().any(|&v| v.abs() > 0.01), "it moves");
    // Replanning, it would follow from there on a new motion.
    let mut follower =
        Follower::try_new(&robot, 0, line.clone(), 0.0, FollowerOptions::default()).unwrap();
    let tick = follower.tick(&device, &worlds, t, Some(&held)).unwrap();
    assert!(
        matches!(tick.status, FollowStatus::Reanchored { .. }),
        "{:?}",
        tick.status
    );
    // Keeping its path, it holds the robot there at rest.
    let o = FollowerOptions {
        replan: false,
        ..Default::default()
    };
    let mut follower = Follower::try_new(&robot, 0, line, 0.0, o).unwrap();
    for (now, measured) in [(t, Some(&held)), (t + DT, None)] {
        let tick = follower.tick(&device, &worlds, now, measured).unwrap();
        assert_eq!(tick.status, FollowStatus::Blocked);
        assert_eq!(tick.state.position, held.position);
        assert!(tick.state.velocity.iter().all(|&v| v == 0.0));
    }
}

#[test]
fn non_finite_and_degenerate_inputs_are_errors() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let first = sweep(&robot, &device);
    let mut follower =
        Follower::try_new(&robot, 0, first, 0.0, FollowerOptions::default()).unwrap();
    fn input<T>(r: Result<T, Error>) -> bool {
        matches!(r, Err(Error::Input(_)))
    }
    assert!(input(follower.tick(&device, &worlds, f32::NAN, None)));
    // Checks closer than f32 can step through a motion's times would never end.
    let fine = FollowerOptions {
        check_every: 1e-8,
        ..Default::default()
    };
    let trajectory = follower.trajectory().clone();
    assert!(input(Follower::try_new(
        &robot,
        0,
        trajectory.clone(),
        0.0,
        fine
    )));
    // A lead that is negative or not a number would take a replan over before it was planned.
    for lead in [-0.01, f32::NAN] {
        let early = FollowerOptions {
            lead,
            ..Default::default()
        };
        assert!(input(Follower::try_new(
            &robot,
            0,
            trajectory.clone(),
            0.0,
            early
        )));
    }
    // Options `plan` refuses would fail the first replan, with the robot moving.
    let defaults = PlanOptions::default();
    let unplannable = FollowerOptions {
        plan: PlanOptions {
            rrt: RrtOptions {
                resolution: 0.0,
                ..defaults.rrt
            },
            ..defaults
        },
        ..Default::default()
    };
    assert!(input(Follower::try_new(
        &robot,
        0,
        trajectory.clone(),
        0.0,
        unplannable
    )));
    // Infinitely far apart, the first check would come at no time at all.
    let sparse = FollowerOptions {
        check_every: f32::INFINITY,
        ..Default::default()
    };
    assert!(input(Follower::try_new(
        &robot,
        0,
        trajectory.clone(),
        0.0,
        sparse
    )));
    // A replan's goal is the trajectory's: constraints it breaks would refuse every replan, and a
    // hand the robot lacks every plan.
    let far = HandConstraint {
        position: Vec3::splat(0.01),
        ..HandConstraint::new(0, Pose::new(Vec3::new(0.0, 0.0, 2.0), Quat::IDENTITY))
    };
    for constraint in [far, HandConstraint::new(1, Pose::IDENTITY)] {
        let kept = FollowerOptions {
            constraints: vec![constraint],
            ..Default::default()
        };
        assert!(input(Follower::try_new(
            &robot,
            0,
            trajectory.clone(),
            0.0,
            kept
        )));
    }
    // Without replans, the goal may lie outside them.
    let unplanned = FollowerOptions {
        constraints: vec![far],
        replan: false,
        ..Default::default()
    };
    Follower::try_new(&robot, 0, trajectory, 0.0, unplanned).unwrap();
    let state = JointState {
        position: robot.default_q().to_vec(),
        ..JointState::new(robot.dof())
    };
    let hand = robot.ee_pose(&state.position, 0);
    let o = ServoOptions::default();
    let servo = |state: &JointState, target: Pose, o: &ServoOptions| {
        batchplan::servo(&device, &worlds, 0, state, target, o)
    };
    let nan_target = Pose::new(Vec3::NAN, hand.rotation);
    assert!(input(servo(&state, nan_target, &o)));
    let mut moving = state.clone();
    moving.velocity[0] = f32::NAN;
    assert!(input(servo(&moving, hand, &o)));
    let forever = ServoOptions {
        dt: f32::INFINITY,
        ..o
    };
    assert!(input(servo(&state, hand, &forever)));
    let backward = ServoOptions { linear: -0.1, ..o };
    assert!(input(servo(&state, hand, &backward)));
    // A distance to slow within that is not a number never slows; any distance, always.
    let unsure = ServoOptions {
        slow_within: f32::NAN,
        ..o
    };
    let err = servo(&state, hand, &unsure).unwrap_err().to_string();
    assert!(err.contains("servo needs slow_within"), "{err}");
    let wary = ServoOptions {
        slow_within: f32::INFINITY,
        ..o
    };
    servo(&state, hand, &wary).expect("slowing for obstacles at any distance");
}

/// The gripper's tilt from straight down at `q`.
fn tilt(robot: &Robot, q: &[f32]) -> f32 {
    (robot.ee_pose(q, 0).rotation * Vec3::Z).angle_between(Vec3::NEG_Z)
}

/// A follower carrying the gripper upright replans around a box put in its way within the same
/// bound: every state it commands, and its trajectory sampled at 1 kHz once it arrives, keep the
/// gripper within 5° of straight down, where a replan without the constraint tilts it past. Kept
/// near its goal, where it is not yet, it stops instead of replanning.
#[test]
fn replans_keep_the_constraints_the_trajectory_was_planned_with() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let bound = 5f32.to_radians();
    let upright = HandConstraint {
        tilt: bound,
        ..HandConstraint::new(0, Pose::new(Vec3::ZERO, common::upright(0.0)))
    };
    let scene = common::pillar_scene();
    let empty = device.upload(std::slice::from_ref(&scene)).unwrap();
    let (start, goals) = common::upright_reaches(&device, &empty, 16, &mut Rng::new(2)).unwrap();
    let far = |g: &&Vec<f32>| {
        let d: f32 = g.iter().zip(&start).map(|(a, b)| (a - b) * (a - b)).sum();
        d
    };
    // A follower of `first` under `constraints`, shown `blocked` from 30% of the way: its statuses,
    // its largest tilt at a tick and along the trajectory it ends on, and whether a tick collided.
    let follow = |first: &Trajectory, blocked: &Worlds, constraints: &[HandConstraint]| {
        let duration = first.duration();
        let o = FollowerOptions {
            constraints: constraints.to_vec(),
            ..FollowerOptions::default()
        };
        let mut follower = Follower::try_new(&robot, 0, first.clone(), 0.0, o).unwrap();
        let (mut t, mut statuses, mut most, mut collided) = (0.0, vec![], 0.0f32, None);
        while t < 4.0 * duration {
            let worlds = if t < 0.3 * duration { &empty } else { blocked };
            let tick = follower.tick(&device, worlds, t, None).unwrap();
            if collided.is_none() && !clear(&device, worlds, &tick.state.position) {
                collided = Some(format!("at {t:.2} s of {duration:.2}: {:?}", tick.status));
            }
            most = most.max(tilt(&robot, &tick.state.position));
            statuses.push(tick.status.clone());
            if matches!(tick.status, FollowStatus::Arrived | FollowStatus::Blocked) {
                break;
            }
            t += DT;
        }
        let timed = follower.trajectory().sample(1000.0).unwrap();
        let replan = timed
            .positions
            .chunks(robot.dof())
            .map(|q| tilt(&robot, q))
            .fold(0.0, f32::max);
        (statuses, most, replan, collided)
    };
    let replanned = |statuses: &[FollowStatus]| {
        statuses
            .iter()
            .any(|s| matches!(s, FollowStatus::Replanned { .. }))
            && statuses.last() == Some(&FollowStatus::Arrived)
    };
    // The scene: the farthest upright reach that a box, dropped where the hand will be at 60% and
    // shown at 30%, turns a follower free to tilt around, tilting well past the bound. Which goals
    // IK finds differs by platform; a reach that turns back on itself has the hand in the box as
    // it appears, and others leave no way round in time.
    let mut by_distance: Vec<&Vec<f32>> = goals.iter().collect();
    by_distance.sort_by(|a, b| far(b).total_cmp(&far(a)));
    let mut found = None;
    for goal in by_distance {
        let problem = PlanProblem {
            constraints: vec![upright],
            ..PlanProblem::new(0, start.clone(), goal.clone())
        };
        let plans = batchplan::plan(&device, &empty, &[problem], &PlanOptions::default()).unwrap();
        let Some(path) = plans.best(0) else { continue };
        let first = Trajectory::try_new(&robot, path, 0.5).unwrap();
        let mut blocked = scene.clone();
        blocked
            .obstacles
            .push(box_at(&robot, &first, 0.6 * first.duration()));
        let blocked = device.upload(&[blocked]).unwrap();
        let (statuses, _, replan, collided) = follow(&first, &blocked, &[]);
        if collided.is_none() && replanned(&statuses) && replan > 2.0 * bound {
            found = Some((first, blocked));
            break;
        }
    }
    let (first, blocked) = found.expect("an upright reach a free follower replans around a box on");

    // Keeping the trajectory's constraint, the replan stays upright, at its ticks and along it.
    let (statuses, most, replan, collided) = follow(&first, &blocked, &[upright]);
    assert_eq!(collided, None, "upright, it collides");
    assert!(replanned(&statuses), "{statuses:?}");
    assert!(
        most <= bound + 1e-4 && replan <= bound + 1e-4,
        "the follower tilts {:.2}° at its ticks, {:.2}° along its replan",
        most.to_degrees(),
        replan.to_degrees()
    );
    // Within a centimeter of where the goal has the hand: the goal keeps it, a replan's start not,
    // so the follower stops.
    let points = &first.control_points;
    let end = robot.ee_pose(&points[points.len() - robot.dof()..], 0);
    let elsewhere = HandConstraint {
        position: Vec3::splat(0.01),
        ..HandConstraint::new(0, end)
    };
    let (statuses, _, _, collided) = follow(&first, &blocked, &[elsewhere]);
    assert_eq!(collided, None, "held near the goal, it collides");
    assert!(
        statuses
            .iter()
            .any(|s| matches!(s, FollowStatus::Stopping { .. }))
            && statuses.last() == Some(&FollowStatus::Blocked),
        "{statuses:?}"
    );
}

/// A way joined into a move in, as a harness joins a transit into a pick's straight move: the
/// sweep's start to the ready pose, joined within 3 cm into a straight move 10 cm down from
/// there. Returns the joined trajectory, the move in timed alone (the detour's `then`), when the
/// joined trajectory has the hand 4 cm into the move (past the blend), and the move's ends.
fn joined_into_a_move_in(
    robot: &Robot,
    device: &Device,
) -> (Trajectory, Trajectory, f32, Vec3, Vec3) {
    let worlds = device.upload(&[World::default()]).unwrap();
    let ready = robot.ee_pose(robot.default_q(), 0);
    let (top, bottom) = (ready.position, ready.position - Vec3::Z * 0.1);
    let path = ToolPath {
        world: 0,
        start: robot.default_q().to_vec(),
        hand: 0,
        waypoints: vec![Pose::new(bottom, ready.rotation)],
        hold: vec![],
        holding: None,
        also: vec![],
        tool_offset: None,
        tolerance: None,
    };
    let moved = batchplan::follow(device, &worlds, &[path], &ToolPathOptions::default()).unwrap();
    assert_eq!(moved.fraction[0], 1.0, "{:?}", moved.stopped[0]);
    let move_in = moved.paths[0].clone();
    let problem = PlanProblem::new(0, FROM.to_vec(), robot.default_q().to_vec());
    let way = batchplan::plan(device, &worlds, &[problem], &PlanOptions::default()).unwrap();
    let way = way.best(0).expect("the way plans").to_vec();
    let sequence = Sequence {
        world: 0,
        paths: vec![way, move_in.clone()],
        blends: vec![0.03],
        constraints: vec![],
        holding: None,
    };
    let joined = batchplan::join(device, &worlds, &[sequence], &JoinOptions::default()).unwrap();
    assert_eq!(joined.paths[0].len(), 1, "the way and the move in join");
    let joined = Trajectory::try_new(robot, &joined.paths[0][0], 0.5).unwrap();
    let then = Trajectory::try_new(robot, &move_in, 0.5).unwrap();
    let mut state = JointState::new(robot.dof());
    let until = (0..)
        .map(|k| k as f32 * 1e-3)
        .find(|&t| {
            joined.at(t, &mut state);
            robot.ee_pose(&state.position, 0).position.distance(bottom) < 0.06
        })
        .expect("the joined motion reaches the move in");
    (joined, then, until, top, bottom)
}

/// Follows `trajectory` with `o` from time 0, in `free` until `dropped` and then with `boxed`:
/// each tick's status and the hand's position, until it arrives or is blocked.
fn follow_through(
    robot: &Robot,
    device: &Device,
    trajectory: &Trajectory,
    o: FollowerOptions,
    (free, boxed, dropped): (&Worlds, &Worlds, f32),
) -> (Vec<FollowStatus>, Vec<Vec3>, Follower) {
    let mut follower = Follower::try_new(robot, 0, trajectory.clone(), 0.0, o).unwrap();
    let (mut t, mut statuses, mut hand) = (0.0, vec![], vec![]);
    while t < 6.0 * trajectory.duration() {
        let worlds = if t < dropped { free } else { boxed };
        let tick = follower.tick(device, worlds, t, None).unwrap();
        assert!(
            clear(device, worlds, &tick.state.position),
            "at {t:.2} s the robot collides ({:?})",
            tick.status
        );
        hand.push(robot.ee_pose(&tick.state.position, 0).position);
        statuses.push(tick.status.clone());
        if matches!(tick.status, FollowStatus::Arrived | FollowStatus::Blocked) {
            break;
        }
        t += DT;
    }
    (statuses, hand, follower)
}

/// A detour around a box on the way: the follower plans to where the move in starts, not to the
/// grasp, takes up the move in there from rest, and keeps its path to the end.
#[test]
fn a_detour_goes_around_the_way_and_takes_up_the_move_in_from_rest() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let (joined, then, until, top, bottom) = joined_into_a_move_in(&robot, &device);
    let free = device.upload(&[World::default()]).unwrap();
    // Over the hand 40% of the way along the window: the way's first 30% barely moves the hand,
    // and its second half is near where the move in starts, where no detour could end.
    let boxed = World::new(vec![box_at(&robot, &joined, 0.4 * until)]);
    let boxed = device.upload(&[boxed]).unwrap();
    let o = FollowerOptions {
        detour: Some(Detour {
            from: 0.0,
            until,
            then: then.clone(),
        }),
        ..Default::default()
    };
    let worlds = (&free, &boxed, 0.05 * until);
    let (statuses, hand, follower) = follow_through(&robot, &device, &joined, o, worlds);
    assert_eq!(
        statuses.last(),
        Some(&FollowStatus::Arrived),
        "{statuses:?}"
    );
    let detour = statuses.iter().find_map(|s| match s {
        FollowStatus::Replanned { trajectory, .. } => Some(trajectory.clone()),
        _ => None,
    });
    let detour = detour.expect("the box made it detour");
    let n = robot.dof();
    let end = &detour.control_points[detour.control_points.len() - n..];
    assert_eq!(
        end,
        &then.control_points[..n],
        "the detour ends where the move in starts"
    );
    let resumed = statuses
        .iter()
        .position(|s| matches!(s, FollowStatus::Resumed { trajectory, .. } if *trajectory == then));
    let resumed = resumed.expect("the move in is taken up after the detour");
    assert_eq!(*follower.trajectory(), then, "it arrives along the move in");
    let off = hand[resumed..]
        .iter()
        .map(|&p| off_segment(p, top, bottom))
        .fold(0.0, f32::max);
    assert!(off < 2e-3, "the hand strays {off} m from the move in");
    assert!(
        hand.last().unwrap().distance(bottom) < 2e-3,
        "it ends at the grasp"
    );
    // Halfway down the move in after the detour, a box dropped where the hand is 9 cm in stops it
    // on its path: no second detour.
    let mut state = JointState::new(n);
    then.at(0.9 * then.duration(), &mut state);
    let late = robot.ee_pose(&state.position, 0).position;
    let o = FollowerOptions {
        detour: Some(Detour {
            from: 0.0,
            until,
            then: then.clone(),
        }),
        ..Default::default()
    };
    let both = World::new(vec![
        box_at(&robot, &joined, 0.4 * until),
        Obstacle::cuboid(late, Vec3::splat(0.03)),
    ]);
    let both = device.upload(&[both]).unwrap();
    let mut follower = Follower::try_new(&robot, 0, joined.clone(), 0.0, o).unwrap();
    let (mut t, mut kept, mut statuses) = (0.0, None, vec![]);
    while t < 6.0 * joined.duration() {
        let halfway = kept.is_some_and(|at: f32| t > at + 0.5 * then.duration());
        let worlds = match (t < 0.05 * until, halfway) {
            (true, _) => &free,
            (false, false) => &boxed,
            (false, true) => &both,
        };
        let tick = follower.tick(&device, worlds, t, None).unwrap();
        assert!(
            clear(&device, worlds, &tick.state.position),
            "at {t:.2} s ({:?})",
            tick.status
        );
        if let FollowStatus::Resumed { at, .. } = tick.status {
            kept = Some(at);
        }
        statuses.push(tick.status.clone());
        if matches!(tick.status, FollowStatus::Arrived | FollowStatus::Blocked) {
            break;
        }
        t += DT;
    }
    let after = statuses
        .iter()
        .position(|s| matches!(s, FollowStatus::Resumed { .. }));
    let after = &statuses[after.expect("the move in is taken up")..];
    assert!(
        after
            .iter()
            .any(|s| matches!(s, FollowStatus::Stopping { .. }))
            && !after
                .iter()
                .any(|s| matches!(s, FollowStatus::Replanned { .. }))
            && after.last() == Some(&FollowStatus::Blocked),
        "{after:?}"
    );
}

/// The path is kept outside the detour's window: a box on the move in, past where the window
/// closes, stops the robot on its path though it may replan; so does a box on the way the robot
/// reaches before the window opens. A detour for a box within the window takes over no sooner
/// than the window opens.
#[test]
fn outside_its_window_a_detour_keeps_the_path() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let (joined, then, until, _, _) = joined_into_a_move_in(&robot, &device);
    let free = device.upload(&[World::default()]).unwrap();
    let duration = joined.duration();
    let seen = 0.05 * duration;
    let o = |from: f32| FollowerOptions {
        detour: Some(Detour {
            from,
            until,
            then: then.clone(),
        }),
        ..Default::default()
    };
    // A box where the hand is at `at`, seen at `seen`, and when the joined motion first reaches
    // it; on the move in a smaller one, which only the hand reaches.
    let boxed_at = |at: f32, from: f32| {
        let mut state = JointState::new(robot.dof());
        joined.at(at, &mut state);
        let hand = robot.ee_pose(&state.position, 0).position;
        let half = if at > until { 0.03 } else { 0.05 };
        let boxed = World::new(vec![Obstacle::cuboid(hand, Vec3::splat(half))]);
        let boxed = device.upload(&[boxed]).unwrap();
        let reached = (0..)
            .map(|k| k as f32 * 1e-2)
            .find(|&t| !clear(&device, &boxed, &state_at(&joined, t).position))
            .expect("the joined motion reaches the box");
        let statuses = follow_through(&robot, &device, &joined, o(from), (&free, &boxed, seen)).0;
        (statuses, reached)
    };
    let stops = |statuses: &[FollowStatus]| {
        statuses
            .iter()
            .any(|s| matches!(s, FollowStatus::Stopping { .. }))
            && !statuses
                .iter()
                .any(|s| matches!(s, FollowStatus::Replanned { .. }))
            && statuses.last() == Some(&FollowStatus::Blocked)
    };
    // The box where the hand is 9 cm into the move in.
    let (statuses, reached) = boxed_at(until + 0.8 * (duration - until), 0.0);
    assert!(reached > until, "the robot reaches the box at {reached} s");
    assert!(stops(&statuses), "a box on the move in: {statuses:?}");
    // The box over the hand 40% of the way along the window, which the robot first reaches at
    // 25%, the window opening at 60%.
    let (statuses, reached) = boxed_at(0.4 * until, 0.6 * until);
    assert!(
        reached < 0.6 * until,
        "the robot reaches the box at {reached} s"
    );
    assert!(stops(&statuses), "a box before the window: {statuses:?}");
    // The window opening at 20%: the box is detoured from when it opens, later than the budget
    // alone would have it.
    let from = 0.2 * until;
    let (statuses, reached) = boxed_at(0.4 * until, from);
    assert!(reached > from, "the robot reaches the box at {reached} s");
    let at = statuses.iter().find_map(|s| match s {
        FollowStatus::Replanned { at, .. } => Some(*at),
        _ => None,
    });
    let at = at.expect("a box within the window is detoured");
    assert!(
        (at - from).abs() < 1e-4 && at > seen + FollowerOptions::default().budget + DT,
        "the detour takes over at {at} s, the window opening at {from} s"
    );
}

/// Held back within the window, the robot is followed from where it is to where the move in
/// starts; held back on the move in, it is held where it is.
#[test]
fn a_detour_reanchors_within_its_window_and_holds_on_the_move_in() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let (joined, then, until, _, _) = joined_into_a_move_in(&robot, &device);
    let worlds = device.upload(&[World::default()]).unwrap();
    let o = FollowerOptions {
        detour: Some(Detour {
            from: 0.0,
            until,
            then: then.clone(),
        }),
        ..Default::default()
    };
    let n = robot.dof();
    let mut follower = Follower::try_new(&robot, 0, joined.clone(), 0.0, o).unwrap();
    // Halfway along the way, measured where it started.
    let held = JointState {
        position: joined.start(),
        ..JointState::new(n)
    };
    let tick = follower
        .tick(&device, &worlds, 0.5 * until, Some(&held))
        .unwrap();
    assert!(
        matches!(tick.status, FollowStatus::Reanchored { .. }),
        "{:?}",
        tick.status
    );
    let to = &follower.trajectory().control_points;
    assert_eq!(
        &to[to.len() - n..],
        &then.control_points[..n],
        "to where the move in starts"
    );
    // Through the move in, then measured where the detour started.
    let mut t = 0.5 * until;
    let mut on_then = false;
    while t < 0.5 * until + 6.0 * joined.duration() {
        let tick = follower.tick(&device, &worlds, t, None).unwrap();
        if matches!(tick.status, FollowStatus::Resumed { .. }) {
            on_then = true;
            t += 0.5 * then.duration();
            let tick = follower.tick(&device, &worlds, t, Some(&held)).unwrap();
            assert_eq!(tick.status, FollowStatus::Blocked, "held on the move in");
            break;
        }
        t += DT;
    }
    assert!(on_then, "the move in is taken up");
    // The window opening at 60%: held back at 50%, the robot is held where it is.
    let o = FollowerOptions {
        detour: Some(Detour {
            from: 0.6 * until,
            until,
            then,
        }),
        ..Default::default()
    };
    let mut follower = Follower::try_new(&robot, 0, joined, 0.0, o).unwrap();
    let tick = follower
        .tick(&device, &worlds, 0.5 * until, Some(&held))
        .unwrap();
    assert_eq!(
        tick.status,
        FollowStatus::Blocked,
        "held before the window opens"
    );
}

/// A detour that cannot be followed is refused: without replanning, with a window that does not
/// run forward from 0 within the trajectory, a `then` that `Trajectory::check` refuses (of other
/// joints, starting in motion, too short to evaluate, or with no finite timing), or one whose
/// first state, the replans' goal, breaks the follower's constraints.
#[test]
fn malformed_detours_are_input_errors() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let (joined, then, until, _, bottom) = joined_into_a_move_in(&robot, &device);
    let detour = Detour {
        from: 0.0,
        until,
        then: then.clone(),
    };
    let refused = |o: FollowerOptions| {
        let made = Follower::try_new(&robot, 0, joined.clone(), 0.0, o);
        matches!(made, Err(Error::Input(_)))
    };
    let with = |detour: Detour| FollowerOptions {
        detour: Some(detour),
        ..Default::default()
    };
    assert!(
        !refused(with(detour.clone())),
        "a detour that can be followed"
    );
    assert!(refused(FollowerOptions {
        replan: false,
        ..with(detour.clone())
    }));
    // The hand kept within 5 cm of the move in's bottom: the trajectory's end keeps it, and the
    // move in's first state, 10 cm up, breaks it.
    let low = HandConstraint {
        position: Vec3::new(f32::INFINITY, f32::INFINITY, 0.05),
        ..HandConstraint::new(0, Pose::new(bottom, Quat::IDENTITY))
    };
    let kept_low = |detour: Option<Detour>| FollowerOptions {
        constraints: vec![low],
        detour,
        ..Default::default()
    };
    assert!(!refused(kept_low(None)), "the trajectory's end keeps it");
    assert!(
        refused(kept_low(Some(detour.clone()))),
        "then's start breaks it"
    );
    for (from, until) in [
        (-0.1, until),
        (until, 0.5 * until),
        (0.0, f32::NAN),
        (f32::NAN, until),
        (0.0, f32::INFINITY),
        (0.0, joined.duration() + 0.1),
    ] {
        assert!(
            refused(with(Detour {
                from,
                until,
                ..detour.clone()
            })),
            "{from} s to {until} s"
        );
    }
    let mut other = then.clone();
    other.dof = 6;
    let mut moving = then.clone();
    moving.control_points[0] += 0.01;
    let mut short = then.clone();
    short.control_points.truncate(3 * robot.dof());
    let mut untimed = then;
    untimed.knot_interval = f32::NAN;
    let thens = [
        (other, "six joints"),
        (moving, "a then that starts moving"),
        (short, "three control points"),
        (untimed, "no knot interval"),
    ];
    for (then, what) in thens {
        let detour = Detour {
            then,
            ..detour.clone()
        };
        assert!(refused(with(detour)), "{what}");
    }
}

/// Along a detour the follower replans and re-anchors toward where `then` starts, as on any
/// motion, and stops where it can find no way: a box moved onto the detour is gone around, a push
/// re-anchors to `then`'s start, and a box over `then`'s start stops it short, blocked and never
/// resumed. With a lead, `then` waits for it.
#[test]
fn along_a_detour_the_follower_replans_reanchors_and_stops() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let n = robot.dof();
    let (joined, then, until, top, _) = joined_into_a_move_in(&robot, &device);
    let first = World::new(vec![box_at(&robot, &joined, 0.4 * until)]);
    let lead = 0.1;
    let o = FollowerOptions {
        lead,
        detour: Some(Detour {
            from: 0.0,
            until,
            then: then.clone(),
        }),
        ..Default::default()
    };
    // Through the first detour's takeover, then the obstacles of `after(detour, where the robot
    // is)` with the first box from the next tick, and, if `pushed`, measured once 0.3 rad off on
    // the first or fourth joint, whichever way is clear: the statuses from then on.
    let run = |after: &dyn Fn(&Trajectory, &[f32]) -> World, pushed: bool| {
        let boxed = device.upload(std::slice::from_ref(&first)).unwrap();
        let mut follower = Follower::try_new(&robot, 0, joined.clone(), 0.0, o.clone()).unwrap();
        let (mut t, mut detour, mut statuses) = (0.0, None::<(Trajectory, f32)>, vec![]);
        let mut second: Option<Worlds> = None;
        let mut push = pushed;
        let mut state = JointState::new(n);
        while t < 8.0 * joined.duration() {
            let worlds = second.as_ref().unwrap_or(&boxed);
            let measured = match &detour {
                Some((d, at)) if t > at + DT && push => {
                    push = false;
                    d.at(t - at, &mut state);
                    let pushes = [(0, 0.3), (0, -0.3), (3, 0.3), (3, -0.3)].map(|(j, by)| {
                        let mut off = JointState::new(n);
                        off.position = state.position.clone();
                        off.position[j] += by;
                        off
                    });
                    let clear = |p: &&JointState| clear(&device, worlds, &p.position);
                    Some(pushes.iter().find(clear).expect("a clear push").clone())
                }
                _ => None,
            };
            let tick = follower
                .tick(&device, worlds, t, measured.as_ref())
                .unwrap();
            assert!(
                clear(&device, worlds, &tick.state.position),
                "at {t:.2} s ({:?})",
                tick.status
            );
            if detour.is_some() {
                statuses.push((t, tick.status.clone()));
            }
            if let (None, FollowStatus::Replanned { at, trajectory }) = (&detour, &tick.status) {
                detour = Some((trajectory.clone(), *at));
            }
            if second.is_none() && detour.as_ref().is_some_and(|(_, at)| t > at + DT) {
                let (d, _) = detour.as_ref().unwrap();
                let mut both = first.clone();
                both.obstacles
                    .extend(after(d, &tick.state.position).obstacles);
                second = Some(device.upload(&[both]).unwrap());
            }
            if matches!(tick.status, FollowStatus::Arrived | FollowStatus::Blocked) {
                break;
            }
            t += DT;
        }
        statuses
    };
    let ends_at_then = |s: &FollowStatus| match s {
        FollowStatus::Replanned { trajectory, .. } => {
            let p = &trajectory.control_points;
            p[p.len() - n..] == then.control_points[..n]
        }
        _ => false,
    };
    // A box over the detour, 5 or 3 cm, as far along it as is clear of the robot and of where
    // `then` starts, moved there once the detour has taken over.
    let middle = |d: &Trajectory, at: &[f32]| {
        let over = |k: usize, half: f32| {
            let mut state = JointState::new(n);
            d.at(0.1 * k as f32 * d.duration(), &mut state);
            let hand = robot.ee_pose(&state.position, 0).position;
            World::new(vec![Obstacle::cuboid(hand, Vec3::splat(half))])
        };
        let candidates = (3..9).rev().flat_map(|k| [over(k, 0.05), over(k, 0.03)]);
        let mut fits = candidates.filter(|w| {
            let w = device.upload(std::slice::from_ref(w)).unwrap();
            clear(&device, &w, at) && clear(&device, &w, &then.control_points[..n])
        });
        fits.next()
            .expect("a box over the detour clear of the robot")
    };
    let statuses = run(&middle, false);
    assert!(
        statuses.iter().any(|(_, s)| ends_at_then(s)),
        "replanned along the detour: {statuses:?}"
    );
    assert_eq!(
        statuses.last().map(|(_, s)| s),
        Some(&FollowStatus::Arrived),
        "{statuses:?}"
    );
    let (t, at) = statuses
        .iter()
        .find_map(|(t, s)| match s {
            FollowStatus::Resumed { at, .. } => Some((*t, *at)),
            _ => None,
        })
        .expect("the move in taken up");
    assert!(
        (at - (t + lead)).abs() < 1e-5,
        "resumed at {at} s from a tick at {t} s, lead {lead}"
    );
    // Pushed along the detour.
    let nothing = |_: &Trajectory, _: &[f32]| World::default();
    let statuses = run(&nothing, true);
    let reanchored = statuses
        .iter()
        .position(|(_, s)| matches!(s, FollowStatus::Reanchored { .. }))
        .expect("re-anchored along the detour");
    assert!(
        statuses[reanchored..]
            .iter()
            .any(|(_, s)| matches!(s, FollowStatus::Resumed { .. })),
        "and resumed after: {statuses:?}"
    );
    // A box over where `then` starts: no way there, so the detour stops short of it.
    let over_then =
        |_: &Trajectory, _: &[f32]| World::new(vec![Obstacle::cuboid(top, Vec3::splat(0.05))]);
    let blocked = device.upload(&[over_then(&then, &[])]).unwrap();
    assert!(
        !clear(&device, &blocked, &then.control_points[..n]),
        "the box blocks then's start"
    );
    let statuses = run(&over_then, false);
    assert!(
        statuses
            .iter()
            .any(|(_, s)| matches!(s, FollowStatus::Stopping { .. }))
            && !statuses
                .iter()
                .any(|(_, s)| matches!(s, FollowStatus::Resumed { .. }))
            && statuses.last().map(|(_, s)| s) == Some(&FollowStatus::Blocked),
        "{statuses:?}"
    );
}

/// On the move in of the trajectory it was given, past the window, a push holds the robot where
/// it is, and so does a second push after it: the window is read where the robot left the
/// trajectory, not from the hold. So it is after a stop that begins within the window and comes to
/// rest past it: read where the stop rests, not where it began or from the stop.
#[test]
fn past_its_window_a_detour_holds_a_pushed_robot_however_often() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let (joined, then, until, _, bottom) = joined_into_a_move_in(&robot, &device);
    let worlds = device.upload(&[World::default()]).unwrap();
    let o = FollowerOptions {
        detour: Some(Detour {
            from: 0.0,
            until,
            then,
        }),
        ..Default::default()
    };
    let mut follower = Follower::try_new(&robot, 0, joined.clone(), 0.0, o.clone()).unwrap();
    let mut t = 0.0;
    while t < until + DT {
        follower.tick(&device, &worlds, t, None).unwrap();
        t += DT;
    }
    // Each push lands past the tolerance from the last hold, so each is a push of its own, and
    // the second comes a tick after the first hold began.
    let mut midway = JointState::new(robot.dof());
    joined.at(0.5 * until, &mut midway);
    let pushes = [joined.start(), midway.position];
    let apart = (0..robot.dof()).map(|j| (pushes[0][j] - pushes[1][j]).abs());
    assert!(apart.fold(0.0, f32::max) > 0.5, "the pushes are apart");
    for (push, position) in pushes.into_iter().enumerate() {
        let pushed = JointState {
            position,
            ..JointState::new(robot.dof())
        };
        let tick = follower.tick(&device, &worlds, t, Some(&pushed)).unwrap();
        assert_eq!(tick.status, FollowStatus::Blocked, "push {push} at {t} s");
        assert_eq!(
            tick.state.position, pushed.position,
            "held where pushed {push}"
        );
        t += DT;
    }
    // A box on the move in, seen just before the window closes.
    let ahead = state_at(&joined, until + 0.8 * (joined.duration() - until)).position;
    let ahead = Obstacle::cuboid(robot.ee_pose(&ahead, 0).position, Vec3::splat(0.03));
    let boxed = device.upload(&[World::new(vec![ahead])]).unwrap();
    let mut follower = Follower::try_new(&robot, 0, joined.clone(), 0.0, o).unwrap();
    let (mut t, mut stopped) = (0.0, None);
    let rest = loop {
        let seen = if t < until - 0.03 { &worlds } else { &boxed };
        let tick = follower.tick(&device, seen, t, None).unwrap();
        match tick.status {
            FollowStatus::Following => {}
            FollowStatus::Stopping { .. } => {
                stopped.get_or_insert(t);
            }
            FollowStatus::Blocked => break tick.state.position,
            status => panic!("at {t} s: {status:?}"),
        }
        t += DT;
    };
    assert!(
        stopped.is_some_and(|at| at < until),
        "the stop begins within the window, at {stopped:?} s"
    );
    let from_bottom = |q: &[f32]| robot.ee_pose(q, 0).position.distance(bottom);
    assert!(
        from_bottom(&rest) < from_bottom(&state_at(&joined, until).position),
        "the stop comes to rest past the window"
    );
    let pushed = JointState {
        position: joined.start(),
        ..JointState::new(robot.dof())
    };
    let tick = follower
        .tick(&device, &boxed, t + DT, Some(&pushed))
        .unwrap();
    assert_eq!(tick.status, FollowStatus::Blocked, "pushed once stopped");
    assert_eq!(tick.state.position, pushed.position, "held where pushed");
}
