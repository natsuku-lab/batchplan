//! One hand passing what it holds to another (`handover`), as a pick toward one end of a bar
//! leaves it: every candidate that gets through comes back, quickest first, each hand's straight
//! move holding the other arm still; hands that cannot meet say where and why; `grasps` holds an
//! object toward its ends, and `handover_grasps` and `handover_poses` propose the exchange.

#[path = "../examples/common/mod.rs"]
mod common;

use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};
use std::sync::LazyLock;

use batchplan::{
    CandidateStop, CollisionModel, CollisionWeights, Contact, Device, Frame, Gripper,
    GripperCalibration, Hand, Handed, Handover, Held, MeetingOptions, Obstacle, ObstacleId, Pick,
    Pose, Robot, RobotOptions, RobotPart, Shape, ShapeGraspOptions, SphereOptions, TaskOptions,
    TaskPlan, TaskStep, ToolPathStop, Trajectory, World, WorldId, WorldPart, Worlds,
};
use glam::{Quat, Vec2, Vec3};

/// A Panda's hand, its pads 8 cm apart, for grasps of a shape, which need no fingers that slide.
fn hand() -> &'static Gripper {
    static HAND: LazyLock<Gripper> = LazyLock::new(|| {
        let calibration = GripperCalibration::new(0.08, 0.0, HashMap::new());
        common::panda()
            .unwrap()
            .gripper(Hand(0), &calibration)
            .unwrap()
    });
    &HAND
}

/// A table with its top at z = 0, and a bar of half sizes `half` lying on it along y, 20 cm in
/// front of the left Panda's hand at its ready pose.
fn table_and_bar(robot: &Robot, half: Vec3) -> (Obstacle, Obstacle) {
    let hand = robot.ee_pose(robot.default_q(), Hand(0)).position;
    let table = Obstacle::cuboid(Vec3::new(0.3, 0.0, -0.02), Vec3::new(0.6, 0.9, 0.02));
    let bar = Obstacle::new(
        Shape::Cuboid { half_extents: half },
        Pose::new(
            Vec3::new(hand.x + 0.2, hand.y, half.z),
            Quat::from_rotation_z(FRAC_PI_2),
        ),
    );
    (table, bar)
}

/// The left Panda picks the bar up toward one end; then where it holds it, and how. Worlds: the
/// table and the bar, then the table alone.
fn picked(device: &Device, half: Vec3) -> (Worlds, Vec<f32>, Held) {
    let robot = device.robot();
    let (table, bar) = table_and_bar(robot, half);
    let worlds = device
        .upload(&[
            World::new(vec![table.clone(), bar.clone()]),
            World::new(vec![table]),
        ])
        .unwrap();
    let toward_ends = ShapeGraspOptions {
        along: 0.75,
        ..ShapeGraspOptions::default()
    };
    let grasps = batchplan::grasps(&bar, hand(), &toward_ends).unwrap();
    let pick = Pick {
        support: vec![ObstacleId(0)],
        ..Pick::new(robot.default_q(), ObstacleId(1), grasps)
    };
    let mut picked = batchplan::pick(device, &worlds, &[pick], &TaskOptions::default()).unwrap();
    let plan = picked
        .swap_remove(0)
        .expect("the bar is picked up")
        .swap_remove(0);
    (worlds, plan.end().to_vec(), plan.effect)
}

fn configurations(t: &Trajectory) -> impl Iterator<Item = &[f32]> {
    t.control_points.chunks(t.dof)
}

/// Whether the robot holding `held` collides nowhere along `t`, sampled at `rate` (Hz), and how
/// near its links come to each other there at least (exact to a centimetre).
fn clear_holding(
    robot: &Robot,
    worlds: &Worlds,
    world: WorldId,
    held: &Held,
    t: &Trajectory,
    rate: f32,
) -> (bool, f32) {
    let holding = robot.attach(&held.attachment(robot).unwrap()).unwrap();
    let device = Device::cpu(&holding).unwrap();
    let uploaded = device.upload(&[worlds[world.0].clone()]).unwrap();
    let q = t.sample(rate).unwrap().positions;
    let items = vec![WorldId(0); q.len() / robot.dof()];
    let exact = CollisionWeights {
        self_margin: 0.01,
        ..CollisionWeights::NONE
    };
    let e = device.evaluate(&uploaded, &items, &q, &exact).unwrap();
    let apart = e
        .self_clearance
        .iter()
        .fold(f32::INFINITY, |m, &c| m.min(c));
    ((0..items.len()).all(|i| e.collision_free(i)), apart)
}

#[test]
fn a_held_bar_is_passed_to_the_other_arm_each_hand_holding_the_other_still() {
    let robot = common::two_pandas().unwrap();
    let half = Vec3::new(0.12, 0.02, 0.02);
    let (giving, taking) = (robot.hand_joints(Hand(0)), robot.hand_joints(Hand(1)));
    for device in common::devices(&robot) {
        let name = device.name();
        let (worlds, start, held) = picked(&device, half);
        // Held with spheres of the caller's choosing, which the taker's hold keeps.
        let spheres = SphereOptions {
            budget: Some(48),
            ..Default::default()
        };
        let held = Held { spheres, ..held };
        let task = Handover {
            world: WorldId(1),
            ..Handover::new(&robot, start.clone(), held.clone(), Hand(1))
        };
        assert!(task.meetings.len() > 10 && task.grasps.len() == 2, "{name}");
        // The meetings put the bar's held end toward the giver, at +y, and a start that is no
        // configuration has none.
        for m in &task.meetings {
            let held_end = m.rotation * held.grasp.position;
            assert!(
                held_end.y > 0.0,
                "{name}: the held end faces the giver: {m:?}"
            );
        }
        let lost = vec![f32::NAN; start.len()];
        let as_held = MeetingOptions::default();
        assert!(batchplan::handover_poses(&robot, &lost, &held, Hand(1), &as_held).is_empty());
        let result = batchplan::handover(
            &device,
            &worlds,
            std::slice::from_ref(&task),
            &TaskOptions::default(),
        );
        let result = result.unwrap();
        let plans = result[0].as_ref().unwrap_or_else(|f| panic!("{name}: {f}"));
        assert!(plans.len() > 1, "{name}: {} plans", plans.len());
        let durations: Vec<f32> = plans.iter().map(TaskPlan::<Handed>::duration).collect();
        assert!(
            durations.is_sorted(),
            "{name}: quickest first, {durations:?}"
        );
        // On paths the planner placed for time the transits are as quick, within half a percent, or
        // quicker, and still end where the move in begins.
        let mut o = TaskOptions::default();
        o.plan.timed = true;
        let quicker = batchplan::handover(&device, &worlds, std::slice::from_ref(&task), &o);
        let quicker = quicker.unwrap();
        let quicker = quicker[0]
            .as_ref()
            .unwrap_or_else(|f| panic!("{name}: {f}"));
        let mut both = 0;
        for plan in plans {
            let same = |other: &&TaskPlan<Handed>| other.candidate == plan.candidate;
            let Some(timed) = quicker.iter().find(same) else {
                continue;
            };
            both += 1;
            let (was, now) = (plan.transit.as_ref(), timed.transit.as_ref());
            let (was, now) = (was.unwrap().duration(), now.unwrap().duration());
            assert!(now <= 1.005 * was, "{name}: {now} s where {was} s");
        }
        assert!(both > 1, "{name}: {both} meetings planned both ways");
        for plan in plans.iter().chain(quicker) {
            let (meeting, grasp) = (
                task.meetings[plan.candidate / task.grasps.len()],
                task.grasps[plan.candidate % task.grasps.len()],
            );
            assert_eq!(plan.effect.meeting, meeting, "{name}");
            let taken = &plan.effect.held;
            assert_eq!((taken.hand, taken.grasp), (Hand(1), grasp), "{name}");
            assert_eq!(taken.object, held.object, "{name}");
            assert_eq!(taken.spheres, spheres, "{name}");
            // The way there from the start, holding the bar, clear of everything.
            let meet = plan.transit.as_ref().unwrap();
            assert_eq!(configurations(meet).next().unwrap(), &start[..], "{name}");
            assert_eq!(configurations(meet).last().unwrap(), plan.begin(), "{name}");
            assert!(
                clear_holding(&robot, &worlds, WorldId(1), &held, meet, 100.0).0,
                "{name}"
            );
            // Moving in, the giver holds the bar at the meeting and keeps still to the bit.
            let take_start = configurations(&plan.approach).next().unwrap();
            for q in configurations(&plan.approach) {
                assert!(giving.iter().all(|&j| q[j] == take_start[j]), "{name}");
            }
            let gives = meeting.mul_pose(held.grasp);
            let at = robot.ee_pose(take_start, Hand(0));
            assert!(at.position.distance(gives.position) < 2e-3, "{name}");
            let took = configurations(&plan.approach).last().unwrap();
            let takes = robot.ee_pose(took, Hand(1));
            assert!(
                takes.position.distance(meeting.mul_pose(grasp).position) < 2e-3,
                "{name}"
            );
            // Moving away, the taker keeps still, and the giver backs off along its z axis.
            for q in configurations(&plan.depart) {
                assert!(taking.iter().all(|&j| q[j] == took[j]), "{name}");
            }
            let left = robot.ee_pose(plan.end(), Hand(0)).position;
            let back = gives.position - gives.rotation * Vec3::Z * task.retreat;
            assert!(left.distance(back) < 2e-3, "{name}: {left} for {back}");
        }
    }
}

/// A bar too short for two hands: every meeting puts them in each other's way, and the failure says
/// so, naming links of both arms. A meeting past the giver's reach names the giver as the hand
/// that misses, and by how far, and the taker as one that reaches, on every device.
#[test]
fn hands_that_cannot_meet_say_where_and_why() {
    let robot = common::two_pandas().unwrap();
    for device in common::devices(&robot) {
        let name = device.name();
        let (worlds, start, held) = picked(&device, Vec3::new(0.03, 0.02, 0.02));
        let mut task = Handover {
            world: WorldId(1),
            ..Handover::new(&robot, start, held, Hand(1))
        };
        // A meeting moved 80 cm toward the taker: in front of it, and more than 20 cm past where
        // the giver's hand reaches (0.94 m from its shoulder).
        let mut beyond = task.meetings[0];
        beyond.position.y -= 0.8;
        task.meetings.push(beyond);
        let o = TaskOptions::default();
        let tasks = std::slice::from_ref(&task);
        let result = batchplan::handover(&device, &worlds, tasks, &o).unwrap();
        let failure = match &result[0] {
            Ok(plans) => panic!("{name}: {} plans share a 6 cm bar", plans.len()),
            Err(failure) => failure,
        };
        assert_eq!(failure.step(), TaskStep::Reach, "{name}: {failure}");
        let left = |part: &RobotPart| matches!(part, RobotPart::Link(l) if l.starts_with("left_"));
        let both = |c: &Contact| match c {
            Contact::SelfCollision { parts: [a, b], .. } => left(a) != left(b),
            Contact::World { .. } => false,
        };
        let between = (failure.candidates.iter()).flat_map(CandidateStop::contacts);
        assert!(between.filter(|c| both(c)).count() > 0, "{name}: {failure}");
        let past = &failure.candidates[(task.meetings.len() - 1) * task.grasps.len()..];
        for stop in past {
            let CandidateStop::Reach(ToolPathStop::Unreachable { hands, .. }) = stop else {
                panic!("{name}: the meeting is out of the giver's reach: {stop:?}");
            };
            let [giver, taker] = &hands[..] else {
                panic!("{name}: the giver and the taker: {hands:?}");
            };
            assert!(
                (giver.hand, taker.hand) == (Hand(0), Hand(1))
                    && !giver.converged
                    && taker.converged,
                "{name}: the giver misses, the taker reaches: {hands:?}"
            );
            assert!(
                giver.position_error > 0.2,
                "{name}: the giver 20 cm short: {giver:?}"
            );
        }
    }
}

/// Two tasks in one call, the second at some of the first's meetings in the other order, each
/// planned as it is alone, its own meetings reported; and the giver backs off under `tool_speed`,
/// the cap on the hand that moves away.
#[test]
fn tasks_together_plan_as_each_alone_and_the_giver_leaves_under_the_cap() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let (worlds, start, held) = picked(&device, Vec3::new(0.12, 0.02, 0.02));
    let first = Handover {
        world: WorldId(1),
        ..Handover::new(&robot, start, held, Hand(1))
    };
    let second = Handover {
        meetings: first.meetings.iter().rev().take(20).copied().collect(),
        ..first.clone()
    };
    let o = TaskOptions::default();
    let cap = o.tool_speed.expect("the default caps the hand");
    let alone = |task: &Handover| {
        batchplan::handover(&device, &worlds, std::slice::from_ref(task), &o).unwrap()
    };
    let both = batchplan::handover(&device, &worlds, &[first.clone(), second.clone()], &o).unwrap();
    for (k, task) in [first, second].iter().enumerate() {
        let one = alone(task);
        let (together, alone) = (both[k].as_ref(), one[0].as_ref());
        let (together, alone) = (together.unwrap(), alone.unwrap());
        assert_eq!(together.len(), alone.len(), "task {k}");
        for (a, b) in together.iter().zip(alone) {
            assert_eq!(
                (a.candidate, a.effect.meeting),
                (b.candidate, b.effect.meeting),
                "task {k}"
            );
            assert_eq!(
                a.approach.control_points, b.approach.control_points,
                "task {k}"
            );
            assert_eq!(a.depart.control_points, b.depart.control_points, "task {k}");
            let meeting = task.meetings[a.candidate / task.grasps.len()];
            assert_eq!(a.effect.meeting, meeting, "task {k}");
        }
    }
    let plan = &both[0].as_ref().unwrap()[0];
    let samples = plan.depart.sample(500.0).unwrap();
    let positions: Vec<Vec3> = samples
        .positions
        .chunks(robot.dof())
        .map(|q| robot.ee_pose(q, Hand(0)).position)
        .collect();
    let fastest = positions
        .windows(2)
        .map(|w| w[0].distance(w[1]) * 500.0)
        .fold(0.0, f32::max);
    assert!(fastest > 0.5 * cap, "the giver moves away: {fastest} m/s");
    assert!(fastest <= 1.02 * cap, "the giver leaves at {fastest} m/s");
}

/// Grasps toward the ends hold a bar at three quarters of its half length either side, along the
/// side the fingers close on and not across it, and the same grasps as the middle's otherwise.
/// Toward the ends, a cylinder's grasps around its side slide along its axis and stay on its
/// surface, and over a floor no grasp's frame goes below it.
#[test]
fn round_objects_are_grasped_toward_their_ends_above_the_floor() {
    let half = Vec3::new(0.12, 0.02, 0.03);
    let bar = Obstacle::cuboid(Vec3::ZERO, half);
    let middle = batchplan::grasps(&bar, hand(), &ShapeGraspOptions::default()).unwrap();
    let ends = ShapeGraspOptions {
        along: 0.75,
        ..ShapeGraspOptions::default()
    };
    let ends = batchplan::grasps(&bar, hand(), &ends).unwrap();
    assert_eq!(ends.len(), 2 * middle.len());
    for (k, centered) in middle.iter().enumerate() {
        let pair = &ends[2 * k..2 * k + 2];
        let shift = pair[0].position - centered.position;
        assert_eq!(pair[1].position - centered.position, -shift, "grasp {k}");
        assert!(
            pair.iter().all(|g| g.rotation == centered.rotation),
            "grasp {k}"
        );
        // Along the one axis neither the approach nor the closing runs on, 3/4 of the way out.
        let free = centered.rotation * Vec3::X;
        let axis = (0..3)
            .find(|&a| free[a].abs() > 0.5)
            .expect("an axis of the box");
        assert!(
            (shift.length() - 0.75 * half[axis]).abs() < 1e-6,
            "grasp {k}: {shift}"
        );
        assert!(
            shift.normalize().dot(free).abs() > 1.0 - 1e-6,
            "grasp {k}: {shift}"
        );
    }
    let can = Obstacle::cylinder(Vec3::new(0.4, 0.0, 0.1), 0.02, 0.1);
    let middle = batchplan::grasps(&can, hand(), &ShapeGraspOptions::default()).unwrap();
    let ends = ShapeGraspOptions {
        along: 0.75,
        ..ShapeGraspOptions::default()
    };
    let ends = batchplan::grasps(&can, hand(), &ends).unwrap();
    assert!(ends.len() > middle.len());
    // From the side (the hand's approach level) and slid along the axis.
    let level = |g: &&Pose| (g.rotation * Vec3::Z).z.abs() < 1e-3;
    let around = ends
        .iter()
        .filter(level)
        .filter(|g| g.position.z.abs() > 1e-3);
    assert!(around.clone().count() > 0, "side grasps slide");
    for g in around {
        let off_axis = Vec2::new(g.position.x, g.position.y).length();
        assert!(off_axis <= 0.02 + 1e-6, "on the can: {g:?}");
        assert!(
            (g.position.z.abs() - 0.075).abs() < 1e-6,
            "3/4 along: {g:?}"
        );
    }
    let floor = ShapeGraspOptions {
        along: 0.97,
        floor: Some(0.005),
        ..ShapeGraspOptions::default()
    };
    for g in batchplan::grasps(&can, hand(), &floor).unwrap() {
        let frame = can.pose.mul_pose(g).position;
        assert!(frame.z >= 0.005 - 1e-5, "above the floor: {frame}");
    }
}

/// The giver's fingers where the hold says they closed (`Held::locked`): a handover plans as it does
/// on a device for the robot relocked so, the meeting's steps included.
#[test]
fn a_giver_holding_closed_plans_as_the_robot_relocked_so() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let (worlds, start, held) = picked(&device, Vec3::new(0.12, 0.02, 0.02));
    let closed: std::collections::HashMap<String, f32> = [
        ("left_panda_finger_joint1".to_string(), 0.02),
        ("left_panda_finger_joint2".to_string(), 0.02),
    ]
    .into();
    let task = Handover {
        world: WorldId(1),
        ..Handover::new(&robot, start, held, Hand(1))
    };
    let closing = Handover {
        held: Held {
            locked: closed.clone(),
            ..task.held.clone()
        },
        ..task.clone()
    };
    let o = TaskOptions::default();
    let mine = batchplan::handover(&device, &worlds, &[closing], &o).unwrap();
    let relocked = device.with_robot(&robot.relock(&closed).unwrap()).unwrap();
    let alone = batchplan::handover(&relocked, &worlds, &[task], &o).unwrap();
    assert_eq!(format!("{:?}", mine[0]), format!("{:?}", alone[0]));
    assert!(mine[0].is_ok(), "{:?}", mine[0].as_ref().err());
}

/// A handover that wants only some plans (`Handover::enough`) gives the first that many of its
/// meetings and grasps, in their order, to get through, numbered and planned as trying every one
/// does, though they lie past the first 32 it tries: twenty meetings no arm reaches come first,
/// forty candidates by the two grasps. One that is done early changes nothing of one beside it
/// that goes on, and one none gets through has tried them all: grasps so deep that the palm is in
/// the bar stop where and on what they stop when all are tried at once, the bar at each one's own
/// meeting.
#[test]
fn a_handover_stops_at_as_many_plans_as_will_do_in_its_meetings_order() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let (worlds, start, held) = picked(&device, Vec3::new(0.12, 0.02, 0.02));
    let o = TaskOptions::default();
    let near = Handover {
        world: WorldId(1),
        ..Handover::new(&robot, start, held, Hand(1))
    };
    let far = vec![Pose::new(Vec3::new(5.0, 0.0, 0.5), Quat::IDENTITY); 20];
    let every = Handover {
        meetings: far.iter().chain(&near.meetings).copied().collect(),
        ..near.clone()
    };
    let some = |task: &Handover, enough: usize| Handover {
        enough: Some(enough),
        ..task.clone()
    };
    let all = batchplan::handover(&device, &worlds, std::slice::from_ref(&every), &o).unwrap();
    let all = all[0].as_ref().expect("the bar is passed");
    let mut through: Vec<usize> = all.iter().map(|plan| plan.candidate).collect();
    through.sort_unstable();
    assert!(through.len() > 3 && through[0] >= 40, "{through:?}");
    let deep = |g: &Pose| Pose::new(g.position + g.rotation * Vec3::Z * 0.05, g.rotation);
    let blocked = Handover {
        grasps: near.grasps.iter().map(deep).collect(),
        ..near.clone()
    };
    let tasks = [
        some(&every, 1),
        some(&near, 1),
        some(&every, 3),
        some(&blocked, 1),
    ];
    let found = batchplan::handover(&device, &worlds, &tasks, &o).unwrap();
    let candidates = |k: usize| -> Vec<usize> {
        let mut by: Vec<usize> = found[k]
            .as_ref()
            .unwrap()
            .iter()
            .map(|p| p.candidate)
            .collect();
        by.sort_unstable();
        by
    };
    assert_eq!(candidates(0), through[..1]);
    assert_eq!(
        candidates(1),
        [through[0] - 40],
        "the same one, first in its task"
    );
    assert_eq!(candidates(2), through[..3]);
    for plan in found[2].as_ref().unwrap() {
        let same = all.iter().find(|p| p.candidate == plan.candidate).unwrap();
        assert_eq!(format!("{plan:?}"), format!("{same:?}"));
    }
    let stopped = batchplan::handover(&device, &worlds, &[blocked], &o).unwrap();
    let stopped = stopped[0].as_ref().unwrap_err();
    let object = WorldPart::Object { part: None };
    let on_the_bar = stopped.candidates.iter().filter(|stop| {
        let mut contacts = stop.contacts().iter();
        contacts.any(|c| matches!(c, Contact::World { against, .. } if *against == object))
    });
    assert!(on_the_bar.count() > 32, "the bar stops them: {stopped}");
    assert_eq!(found[3].as_ref().unwrap_err(), stopped);
}

/// Bars held in many ways are passed on a device for each, and what runs on one waits for work
/// it hands the device's threads, where a thread that waits takes up another's on top of its
/// own: two thousand ways to hold a bar, taken by either of two grasps at one meeting, are
/// passed in one call, each as it is alone.
#[test]
fn as_many_holds_as_fill_a_stack_at_once_are_passed_in_one_call() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let (worlds, start, held) = picked(&device, Vec3::new(0.12, 0.02, 0.02));
    let o = TaskOptions::default();
    // A meeting the bar can be passed at, by whichever grasp.
    let whole = Handover {
        world: WorldId(1),
        ..Handover::new(&robot, start, held.clone(), Hand(1))
    };
    let passed = batchplan::handover(&device, &worlds, std::slice::from_ref(&whole), &o).unwrap();
    let plans = passed[0].as_ref().expect("the bar is passed");
    let by: Vec<usize> = plans.iter().map(|plan| plan.candidate).collect();
    let both =
        (0..whole.meetings.len()).find(|m| by.contains(&(2 * m)) && by.contains(&(2 * m + 1)));
    let meeting = whole.meetings[both.expect("a meeting either grasp takes the bar at")];
    const WAYS: usize = 2000;
    let way = |k: usize| Handover {
        meetings: vec![meeting],
        held: Held {
            grasp: Pose::new(
                held.grasp.position + held.grasp.rotation * Vec3::Z * k as f32 * 2e-7,
                held.grasp.rotation,
            ),
            ..held.clone()
        },
        ..whole.clone()
    };
    let tasks: Vec<Handover> = (0..WAYS).map(way).collect();
    assert_eq!(tasks[0].grasps.len(), 2);
    let passed = batchplan::handover(&device, &worlds, &tasks, &o).unwrap();
    // Nearly every way passes (a few graze the giver's hand), and each does as it does alone.
    let through = passed.iter().filter(|p| p.is_ok()).count();
    assert!(through > WAYS * 9 / 10, "{through} of {WAYS}");
    let stopped = passed.iter().position(|p| p.is_err());
    for k in [0, WAYS / 2, WAYS - 1].into_iter().chain(stopped) {
        let alone = batchplan::handover(&device, &worlds, &tasks[k..k + 1], &o).unwrap();
        match (&passed[k], &alone[0]) {
            (Ok(among), Ok(alone)) => {
                assert_eq!(among.len(), alone.len(), "way {k}");
                for (a, b) in among.iter().zip(alone) {
                    assert_eq!(a.candidate, b.candidate, "way {k}");
                    assert_eq!(a.approach.control_points, b.approach.control_points);
                }
            }
            (Err(among), Err(alone)) => assert_eq!(among, alone, "way {k}"),
            (among, alone) => panic!("way {k}: {among:?} among the rest, {alone:?} alone"),
        }
    }
}

/// A transit that cuts a corner past the bar the giving hand holds clears it between the states
/// the planner checks it at, not only at them: checked at 1 kHz, where those states lie up to a
/// thirty-second of a radian apart. With a bar 20 cm long whose spheres reach 8 mm past it, a
/// CPU's transit passed 77 µm into it where splines kept nothing between the robot's links. The
/// transits come within 3 mm of the bar, so their margin between links is what keeps them clear.
#[test]
fn transits_clear_the_held_bar_between_the_states_checked() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let (worlds, start, held) = picked(&device, Vec3::new(0.1, 0.02, 0.02));
    let spheres = SphereOptions {
        budget: Some(48),
        tolerance: 0.008,
        ..Default::default()
    };
    let held = Held { spheres, ..held };
    let task = Handover {
        world: WorldId(1),
        ..Handover::new(&robot, start, held.clone(), Hand(1))
    };
    let tasks = std::slice::from_ref(&task);
    let result = batchplan::handover(&device, &worlds, tasks, &TaskOptions::default());
    let result = result.unwrap();
    let plans = result[0].as_ref().expect("the bar changes hands");
    assert!(plans.len() > 10, "{} plans", plans.len());
    let mut nearest = f32::INFINITY;
    for plan in plans {
        let meet = plan.transit.as_ref().unwrap();
        let (clear, apart) = clear_holding(&robot, &worlds, WorldId(1), &held, meet, 1000.0);
        assert!(clear, "candidate {}", plan.candidate);
        nearest = nearest.min(apart);
    }
    assert!(
        nearest < 0.003,
        "the transits keep their links {nearest} m apart"
    );
}

/// What rides on the bar stands on it at the meeting, where no hand may touch it: with a ball
/// riding where one of the taker's grasps puts a finger, every meeting by that grasp stops, some
/// against the ball, what rides on the bar; by the other grasp the bar is passed, and the ball with
/// it.
#[test]
fn what_rides_on_a_held_thing_stands_on_it_at_the_meeting() {
    let robot = common::two_pandas().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let (worlds, start, held) = picked(&device, Vec3::new(0.12, 0.02, 0.02));
    let task = Handover {
        world: WorldId(1),
        ..Handover::new(&robot, start, held.clone(), Hand(1))
    };
    let [one, other] = task.grasps[..] else {
        panic!("two grasps: {:?}", task.grasps);
    };
    // Beside the pad of one of that grasp's fingers, toward its palm from the bar's middle, in
    // the bar's frame: where the other grasp, from the bar's other side, puts no finger.
    let finger = |grasp: Pose, side: f32| {
        grasp
            .mul_pose(Pose::new(
                Vec3::new(0.0, 0.045 * side, -0.035),
                Quat::IDENTITY,
            ))
            .position
    };
    // Of that grasp's two fingers, the one farther from the other grasp's.
    let apart = |ball: Vec3| [1.0, -1.0].map(|side| finger(other, side).distance(ball));
    let nearest = |ball: Vec3| apart(ball).into_iter().fold(f32::INFINITY, f32::min);
    let ball = [finger(one, 1.0), finger(one, -1.0)]
        .into_iter()
        .max_by(|a, b| nearest(*a).total_cmp(&nearest(*b)))
        .expect("two fingers");
    assert!(
        nearest(ball) > 0.05,
        "the other grasp's fingers are {:?} away",
        apart(ball)
    );
    let carrying = Held {
        carries: vec![Obstacle::sphere(ball, 0.008)],
        ..held
    };
    let by = |grasp: Pose| Handover {
        grasps: vec![grasp],
        held: carrying.clone(),
        ..task.clone()
    };
    let result = batchplan::handover(
        &device,
        &worlds,
        &[by(one), by(other)],
        &TaskOptions::default(),
    );
    let result = result.unwrap();
    let failure = result[0].as_ref();
    let failure = failure.expect_err("a finger closes where the ball rides");
    let against = (failure.candidates.iter()).any(|c| {
        c.step() == TaskStep::Reach
            && (c.contacts().iter()).any(|contact| {
                matches!(
                    contact,
                    Contact::World {
                        against: WorldPart::Rider(0),
                        ..
                    }
                )
            })
    });
    assert!(against, "{failure}");
    let plans = result[1].as_deref();
    let count = plans.map(<[TaskPlan<Handed>]>::len);
    assert!(
        count.is_ok_and(|count| count > 0),
        "by the other grasp: {:?}",
        plans.err()
    );
    // And it passes to the taker with the bar: every plan's hold of the bar carries it, in the
    // bar's frame as the giver's did.
    for plan in plans.unwrap() {
        let taken = &plan.effect.held;
        assert_eq!(taken.carries, carrying.carries);
    }
}

/// The oracle's two-armed robot as `python/oracle/duo.py` loads it: each hand's frame its site
/// turned so that z runs along the fingers, the fingers locked open 8 cm, each arm bent at the
/// elbow with its hand pointing down, and the committed spheres.
fn duo() -> Robot {
    let assets = concat!(env!("CARGO_MANIFEST_DIR"), "/python/oracle/assets");
    let quarter = Pose::new(Vec3::ZERO, Quat::from_rotation_y(FRAC_PI_2));
    let ready = [0.0f32, 30.0, 0.0, 90.0, 0.0, 60.0, 0.0];
    let mut options = RobotOptions {
        collision_model: Some(
            CollisionModel::load(format!("{assets}/duo_collision.json")).unwrap(),
        ),
        ..Default::default()
    };
    for side in ["left", "right"] {
        options.ee_links.push(format!("{side}_grasp"));
        let frame = Frame::new(format!("{side}_grasp"), format!("{side}_tcp"), quarter);
        options.frames.push(frame);
        for finger in ["finger", "finger_mimic"] {
            options.lock_joints.insert(format!("{side}_{finger}"), 0.04);
        }
        for (k, degrees) in ready.iter().enumerate() {
            let joint = format!("{side}_j{}", k + 1);
            options.default_q.insert(joint, degrees.to_radians());
        }
    }
    Robot::load(format!("{assets}/duo.xml"), &options).unwrap()
}

/// A box picked from above, over a table as high as the arms' shoulders: at the meetings that
/// keep it as the giver holds it, the giver's hand points straight down and the taker's straight
/// up under it, which neither arm of the oracle's robot reaches clear of the table, so none
/// passes it. Tilted a quarter turn, the hands meet side on, each reaching in level from its own
/// side, and the box is passed at many of those. The meetings that keep its tilt still come
/// first, as without the option. Tilted an eighth of a turn, the giver's hand leans that far from
/// straight down toward the taker.
#[test]
fn a_box_picked_from_above_is_passed_side_on_where_no_hand_reaches_under_it() {
    let robot = duo();
    let device = Device::cpu(&robot).unwrap();
    let table = Obstacle::cuboid(Vec3::new(0.55, 0.0, 0.35), Vec3::new(0.42, 0.62, 0.35));
    let half = Vec3::new(0.03, 0.03, 0.045);
    let block = Obstacle::cuboid(Vec3::new(0.45, 0.15, 0.7 + half.z), half);
    let worlds = device
        .upload(&[
            World::new(vec![table.clone(), block.clone()]),
            World::new(vec![table]),
        ])
        .unwrap();
    let hand = robot
        .gripper(Hand(0), &GripperCalibration::new(0.08, 0.0, HashMap::new()))
        .unwrap();
    let over_the_table = ShapeGraspOptions {
        floor: Some(0.705),
        ..ShapeGraspOptions::default()
    };
    let grasps = batchplan::grasps(&block, &hand, &over_the_table).unwrap();
    let from_above = grasps
        .into_iter()
        .filter(|g| (g.rotation * Vec3::Z).z < -0.9);
    let pick = Pick {
        support: vec![ObstacleId(0)],
        ..Pick::new(robot.default_q(), ObstacleId(1), from_above)
    };
    let o = TaskOptions::default();
    let mut picked = batchplan::pick(&device, &worlds, &[pick], &o).unwrap();
    let plan = picked
        .swap_remove(0)
        .expect("the box is picked up")
        .swap_remove(0);
    let (start, held) = (plan.end().to_vec(), plan.effect);
    let points = |pose: Pose| pose.rotation * Vec3::Z;
    assert!(
        points(robot.ee_pose(&start, Hand(0))).z < -0.99,
        "held from above"
    );

    let as_held = Handover {
        world: WorldId(1),
        ..Handover::new(&robot, start.clone(), held.clone(), Hand(1))
    };
    let kept = as_held.meetings.len();
    let side_on = MeetingOptions {
        tilts: vec![FRAC_PI_2],
    };
    let tilted = Handover {
        meetings: batchplan::handover_poses(&robot, &start, &held, Hand(1), &side_on),
        ..as_held.clone()
    };
    assert_eq!(
        tilted.meetings[..kept],
        as_held.meetings[..],
        "the meetings that keep the tilt come first"
    );
    let more = tilted.meetings.len() - kept;
    assert!(more > kept, "{more} tilted meetings after them");
    let part_way = MeetingOptions {
        tilts: vec![FRAC_PI_4],
    };
    let leaning = batchplan::handover_poses(&robot, &start, &held, Hand(1), &part_way);
    assert!(
        leaning.len() > kept,
        "no meetings tilted an eighth of a turn after them"
    );
    for meeting in &leaning[kept..] {
        let gives = points(meeting.mul_pose(held.grasp));
        assert!(
            (gives.z + FRAC_PI_4.cos()).abs() < 1e-4 && gives.y < 0.0,
            "tilted an eighth of a turn, the giver points {gives}"
        );
    }
    let result = batchplan::handover(&device, &worlds, &[as_held, tilted.clone()], &o).unwrap();
    let plans = result[1].as_ref().unwrap_or_else(|f| panic!("{f}"));
    let failure = result[0].as_ref();
    let failure = failure.expect_err("no hand reaches under a box held over the table");
    assert_eq!(failure.step(), TaskStep::Reach, "{failure}");
    assert!(plans.len() > 10, "{} plans to choose among", plans.len());
    for plan in plans {
        let (m, g) = (
            plan.candidate / tilted.grasps.len(),
            plan.candidate % tilted.grasps.len(),
        );
        assert!(m >= kept, "candidate {} keeps the tilt", plan.candidate);
        // The left hand gives from +y, reaching in level toward the right arm, which reaches back.
        let gives = points(tilted.meetings[m].mul_pose(held.grasp));
        let takes = points(tilted.meetings[m].mul_pose(tilted.grasps[g]));
        assert!(gives.y < -0.999, "the giver points {gives}");
        assert!(takes.y > 0.999, "the taker points {takes}");
    }
}
