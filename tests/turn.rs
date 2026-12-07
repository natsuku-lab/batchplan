//! Moving a thing on a joint in one call (`articulate`): a knob turned in place, a lever about its
//! hinge, a cap along its thread, a drawer drawn; a turn the configuration nearest the start
//! cannot make is made by another; one that meets an obstacle says how far it got; a batch gives
//! each task what it gives alone, turns and pulls together.

#[path = "../examples/common/mod.rs"]
mod common;

use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_3, FRAC_PI_6, PI, TAU};

use batchplan::rng::Rng;
use batchplan::{
    Articulate, CandidateStop, Contact, Device, Hand, Held, IkProblem, Obstacle, ObstacleId, Pose,
    Robot, RobotPart, Screw, SdfGrid, Stroke, TaskFailure, TaskOptions, TaskPlan, TaskStep,
    ToolPath, ToolPathOptions, ToolPathStop, Touch, Trajectory, World, WorldId, WorldPart,
};
use glam::{Mat3, Quat, Vec2, Vec3};

const TABLE: ObstacleId = ObstacleId(0);
const KNOB: ObstacleId = ObstacleId(1);
/// A knob's bar: 9 cm long, 2.5 cm wide, 3 cm tall.
const BAR: Vec3 = Vec3::new(0.045, 0.0125, 0.015);

fn table() -> Obstacle {
    Obstacle::cuboid(Vec3::new(0.4, 0.0, -0.02), Vec3::new(0.7, 0.8, 0.02))
}

/// A knob standing on the table at `at`, turned `yaw` about the vertical.
fn knob(at: Vec2, yaw: f32) -> Obstacle {
    Obstacle::cuboid(Vec3::ZERO, BAR)
        .placed(Pose::new(at.extend(BAR.z), Quat::from_rotation_z(yaw)))
}

/// A grasp facing `toward` and closing along `closing`, in the object's frame, `depth` in from
/// the face it comes to, `shift` from the middle.
fn grasp(toward: Vec3, closing: Vec3, half: Vec3, depth: f32, shift: Vec3) -> Pose {
    let rotation = Quat::from_mat3(&Mat3::from_cols(closing.cross(toward), closing, toward));
    Pose::new(shift - toward * (half.dot(toward.abs()) - depth), rotation)
}

/// From above at the knob's middle, closing across it either way round, 1 cm under its top.
fn from_above(closing: f32) -> Pose {
    grasp(-Vec3::Z, Vec3::Y * closing, BAR, 0.01, Vec3::ZERO)
}

/// A turn by `angle` about `screw`, the object touching `support` as it turns, or staying where it
/// is.
fn turning(screw: Option<Screw>, angle: f32, support: Vec<ObstacleId>, stays: bool) -> Stroke {
    Stroke::Turn {
        screw,
        angle,
        support,
        stays,
    }
}

/// Hand 0 turns the knob, which stands on the table, by any of `grasps`, `angle` in place.
fn on_table(robot: &Robot, grasps: Vec<Pose>, angle: f32) -> Articulate {
    let turn = turning(None, angle, vec![TABLE], /* stays */ false);
    Articulate::new(robot.default_q(), KNOB, grasps, turn)
}

fn turn_in(
    device: &Device,
    world: World,
    task: Articulate,
    o: &TaskOptions,
) -> Result<Vec<TaskPlan<Option<Obstacle>>>, TaskFailure> {
    let worlds = device.upload(&[world]).unwrap();
    batchplan::articulate(device, &worlds, &[task], o)
        .unwrap()
        .remove(0)
}

fn first(t: &Trajectory) -> Vec<f32> {
    t.control_points[..t.dof].to_vec()
}

fn last(t: &Trajectory) -> Vec<f32> {
    t.control_points[t.control_points.len() - t.dof..].to_vec()
}

/// The hand's poses along `t`, 64 times per knot interval.
fn hand_poses(robot: &Robot, t: &Trajectory) -> Vec<Pose> {
    let samples = t.sample(64.0 / t.knot_interval).unwrap();
    let poses = samples.positions.chunks(robot.dof());
    poses.map(|q| robot.ee_pose(q, Hand(0))).collect()
}

/// The plan's motions keep the limits and join, from the transit to the move away, and its turn
/// starts at the grasp `at`.
fn check_joined(
    robot: &Robot,
    plan: &TaskPlan<Option<Obstacle>>,
    at: Pose,
    name: &str,
) -> Trajectory {
    for t in plan.motions() {
        t.check(robot, None).unwrap();
    }
    let turn = plan.stroke.clone().expect("a turn's plan turns");
    let transit = plan.transit.as_ref().expect("the task plans its transit");
    assert_eq!(last(transit), first(&plan.approach), "{name}");
    assert_eq!(last(&plan.approach), first(&turn), "{name}");
    assert_eq!(last(&turn), first(&plan.depart), "{name}");
    let grasped = robot.ee_pose(&first(&turn), Hand(0));
    assert!(grasped.position.distance(at.position) < 1e-3, "{name}");
    assert!(grasped.rotation.angle_between(at.rotation) < 1e-2, "{name}");
    turn
}

#[test]
fn a_knob_turned_in_place_ends_with_the_hand_and_the_knob_turned_about_the_hands_axis() {
    let robot = common::panda().unwrap();
    let o = TaskOptions::default();
    let precision = ToolPathOptions::default().precision;
    let bar = knob(Vec2::new(0.5, 0.05), 0.3);
    let world = World::new(vec![table(), bar.clone()]);
    for device in common::devices(&robot) {
        let name = device.name();
        // From above at its middle either way round, and 2 cm off its middle along it.
        let off_middle = grasp(-Vec3::Z, Vec3::Y, BAR, 0.01, Vec3::X * 0.02);
        let grasps = vec![from_above(1.0), from_above(-1.0), off_middle];
        let task = on_table(&robot, grasps.clone(), FRAC_PI_2);
        let plans = turn_in(&device, world.clone(), task, &o).unwrap();
        assert_eq!(
            plans.len(),
            3,
            "{name}: either way round, and off its middle"
        );
        for plan in &plans {
            let at = bar.pose.mul_pose(grasps[plan.candidate]);
            let turn = check_joined(&robot, plan, at, &name);
            // In place: the hand stays where it grips, turning about its own z axis as far as
            // the turn has gone; it ends turned by the angle.
            let poses = hand_poses(&robot, &turn);
            for pose in &poses {
                assert!(
                    pose.position.distance(at.position) <= precision,
                    "{name}: {} m off",
                    pose.position.distance(at.position)
                );
                let about = (at.rotation.inverse() * pose.rotation).to_axis_angle();
                let off_axis = about.0.cross(Vec3::Z).length() * about.1.abs();
                assert!(off_axis < 2e-2, "{name}: turns about {about:?}");
            }
            let end = poses[poses.len() - 1];
            let turned = at.rotation * Quat::from_rotation_z(FRAC_PI_2);
            assert!(end.rotation.angle_between(turned) < 1e-2, "{name}");
            // The knob turns with it, about the hand's axis, which points down through the grasp:
            // a quarter turn back about up, through its middle or 2 cm off it.
            let placed = plan.effect.as_ref().expect("a turn places its object");
            let back = Quat::from_rotation_z(-FRAC_PI_2);
            let expected = back * bar.pose.rotation;
            assert!(
                placed.pose.rotation.angle_between(expected) < 1e-5,
                "{name}"
            );
            let middle = at.position + back * (bar.pose.position - at.position);
            assert!(placed.pose.position.distance(middle) < 1e-5, "{name}");
            let moved = placed.pose.position.distance(bar.pose.position);
            assert_eq!(moved > 0.02, plan.candidate == 2, "{name}: {moved} m");
            // The move away goes back up along the hand's z axis from where the turn ends.
            let away = robot.ee_pose(&last(&plan.depart), Hand(0));
            let up = end.position - end.rotation * Vec3::Z * 0.1;
            assert!(away.position.distance(up) < 2e-3, "{name}");
        }
        // Quickest first, and each grasp alone moves alike.
        for pair in plans.windows(2) {
            assert!(pair[0].duration() <= pair[1].duration(), "{name}");
        }
        for plan in &plans {
            let alone = on_table(&robot, vec![grasps[plan.candidate]], FRAC_PI_2);
            let alone = turn_in(&device, world.clone(), alone, &o)
                .unwrap()
                .remove(0);
            let motions = |p: &TaskPlan<Option<Obstacle>>| p.motions().cloned().collect::<Vec<_>>();
            assert_eq!(motions(&alone), motions(plan), "{name}");
        }
    }
}

/// A lever on a post, its hinge upright through the post: the post, an arm 15 cm long, 2 cm wide
/// and 1.5 cm thick resting on it, and the line it swings about.
fn lever() -> (Obstacle, Obstacle, Screw) {
    let hinge = Vec3::new(0.45, -0.2, 0.15);
    let post = Obstacle::cylinder(Vec3::new(hinge.x, hinge.y, 0.07), 0.015, 0.07);
    let half = Vec3::new(0.075, 0.01, 0.0075);
    let arm = Obstacle::cuboid(hinge + Vec3::new(0.06, 0.0, half.z), half);
    (post, arm, Screw::about(hinge, Vec3::Z))
}

/// The lever's arm gripped from above 10 cm from its hinge, closing across it.
fn lever_grasp() -> Pose {
    let half = Vec3::new(0.075, 0.01, 0.0075);
    grasp(-Vec3::Z, Vec3::Y, half, 0.01, Vec3::X * 0.04)
}

#[test]
fn a_lever_turned_about_its_hinge_follows_the_arc() {
    // A lever on a post, its hinge upright through the post: an arm 15 cm long and 2 cm wide,
    // gripped from above 10 cm from the hinge and swung 60 degrees.
    let robot = common::panda().unwrap();
    let o = TaskOptions {
        tool_speed: Some(0.03),
        ..TaskOptions::default()
    };
    let precision = ToolPathOptions::default().precision;
    let (post, arm, screw) = lever();
    let hinge = screw.point;
    let world = World::new(vec![table(), post, arm.clone()]);
    for device in common::devices(&robot) {
        let name = device.name();
        let grasps = vec![lever_grasp()];
        let at = arm.pose.mul_pose(grasps[0]);
        let radius = (at.position - hinge).truncate().length();
        assert!((radius - 0.1).abs() < 1e-6, "{radius}");
        let lever = turning(Some(screw), FRAC_PI_3, vec![ObstacleId(1)], false);
        let task = Articulate::new(robot.default_q(), ObstacleId(2), grasps, lever);
        let plans = turn_in(&device, world.clone(), task, &o).unwrap();
        let turn = check_joined(&robot, &plans[0], at, &name);
        let poses = hand_poses(&robot, &turn);
        let mut farthest = 0.0f32;
        for pose in &poses {
            let from = pose.position - hinge;
            let off = (from.truncate().length() - radius).hypot(pose.position.z - at.position.z);
            // Half the precision for the waypoints' sag, and the follower holds each
            // configuration it steps to within a tenth of its own half: 0.5 + 0.05.
            assert!(off <= 0.55 * precision, "{name}: {off} m off the arc");
            let swung = (at.position - hinge).truncate().angle_to(from.truncate());
            farthest = farthest.max(swung);
        }
        assert!((farthest - FRAC_PI_3).abs() < 1e-2, "{name}: {farthest}");
        // Under the tool speed all along: 10.5 cm at 3 cm/s takes three and a half seconds, where
        // the joints alone take a second and a half.
        let gaps = poses
            .windows(2)
            .map(|w| w[0].position.distance(w[1].position));
        let fastest = gaps.fold(0.0f32, f32::max) / (turn.knot_interval / 64.0);
        assert!(fastest <= 0.03 * 1.02, "{name}: {fastest} m/s");
        assert!(turn.duration() >= 0.1 * FRAC_PI_3 / 0.03, "{name}");
        let end = screw.carry(at, FRAC_PI_3);
        let ended = poses[poses.len() - 1];
        assert!(ended.position.distance(end.position) < 1e-3, "{name}");
        assert!(ended.rotation.angle_between(end.rotation) < 1e-2, "{name}");
        let placed = plans[0].effect.as_ref().expect("a turn places its object");
        assert!(
            placed
                .pose
                .position
                .distance(screw.carry(arm.pose, FRAC_PI_3).position)
                < 1e-5
        );
    }
}

#[test]
fn a_cap_with_a_pitch_rises_as_it_turns() {
    // A cap 4 cm across on a bottle, its thread 5 mm a turn: unscrewed half a turn, anticlockwise
    // from above, it rises 2.5 mm.
    let robot = common::panda().unwrap();
    let o = TaskOptions::default();
    let bottle = Obstacle::cylinder(Vec3::new(0.45, 0.2, 0.075), 0.035, 0.075);
    let cap = Obstacle::cylinder(Vec3::new(0.45, 0.2, 0.1625), 0.02, 0.0125);
    let world = World::new(vec![table(), bottle, cap.clone()]);
    let screw = Screw {
        point: Vec3::new(0.45, 0.2, 0.15),
        direction: Vec3::Z,
        pitch: 0.005 / TAU,
    };
    // From above across it, at eight turns about its axis: half a turn about the hand's axis is
    // more than the last joint has room for from some.
    let across = grasp(-Vec3::Z, Vec3::Y, Vec3::splat(0.0125), 0.008, Vec3::ZERO);
    let turns = (0..8).map(|k| {
        Pose::new(
            across.position,
            Quat::from_rotation_z(k as f32 * TAU / 8.0) * across.rotation,
        )
    });
    let grasps: Vec<Pose> = turns.collect();
    for device in common::devices(&robot) {
        let name = device.name();
        let unscrew = turning(Some(screw), PI, vec![ObstacleId(1)], false);
        let task = Articulate::new(robot.default_q(), ObstacleId(2), grasps.clone(), unscrew);
        let plans = turn_in(&device, world.clone(), task, &o).unwrap();
        let at = cap.pose.mul_pose(grasps[plans[0].candidate]);
        let turn = check_joined(&robot, &plans[0], at, &name);
        // As far up as it has turned: the hand on the helix, the turn's share of 2.5 mm up. How
        // far it has turned is how far its level x axis has, between just under 0 and just over a
        // half turn.
        let heading = |r: Quat| {
            let x = r * Vec3::X;
            x.y.atan2(x.x)
        };
        for pose in hand_poses(&robot, &turn) {
            let angle = (heading(pose.rotation) - heading(at.rotation) + PI).rem_euclid(TAU) - PI;
            let angle = if angle < -FRAC_PI_2 {
                angle + TAU
            } else {
                angle
            };
            let risen = pose.position.z - at.position.z;
            let expected = screw.pitch * angle;
            assert!(
                (risen - expected).abs() <= ToolPathOptions::default().precision,
                "{name}: {risen} m up at {angle} rad"
            );
        }
        let ended = robot.ee_pose(&last(&turn), Hand(0));
        let end = screw.carry(at, PI);
        assert!((end.position.z - at.position.z - 0.0025).abs() < 1e-6);
        assert!(ended.position.distance(end.position) < 2e-4, "{name}");
        let placed = plans[0].effect.as_ref().expect("a turn places its object");
        let risen = placed.pose.position.z - cap.pose.position.z;
        assert!((risen - 0.0025).abs() < 1e-6, "{name}: {risen}");
    }
}

/// Every collision-free configuration IK finds at `at` in `worlds`' first world, nearest `start`
/// first, as `turn` takes them.
fn solutions(
    device: &Device,
    worlds: &batchplan::Worlds,
    start: &[f32],
    at: Pose,
) -> Vec<Vec<f32>> {
    let problem = IkProblem {
        world: WorldId(0),
        targets: vec![Some(at)],
        seed: Some(start.to_vec()),
        hold: vec![],
        holding: vec![],
        tool_offsets: vec![],
    };
    let o = TaskOptions::default();
    let solved = batchplan::solve_ik(device, worlds, &[problem], &o.ik).unwrap();
    let distance = |q: &[f32]| -> f32 { q.iter().zip(start).map(|(a, b)| (a - b).powi(2)).sum() };
    let mut found: Vec<Vec<f32>> = solved
        .seeds(0)
        .filter(|seed| seed.success)
        .map(|seed| seed.q.to_vec())
        .collect();
    found.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
    found
}

#[test]
fn a_long_turn_the_nearest_configuration_cannot_make_is_made_by_another() {
    // 170 degrees about the hand's axis: from the configuration nearest the start, the last joint
    // runs into its limit a quarter of the way round; another configuration at the same grasp,
    // its wrist the other way over, has the room.
    let robot = common::panda().unwrap();
    let o = TaskOptions::default();
    let angle = 170f32.to_radians();
    let bar = knob(Vec2::new(0.5, 0.05), 1.3);
    let mut world = World::new(vec![table(), bar.clone()]);
    let task = on_table(&robot, vec![from_above(1.0)], angle);
    let at = bar.pose.mul_pose(from_above(1.0));
    let start = robot.default_q().to_vec();
    let fingers: Vec<String> = robot
        .finger_links(Hand(0))
        .iter()
        .map(|l| l.to_string())
        .collect();
    // The knob held as the grasp holds it, in the world without it, touching the table.
    let held = Held {
        parts: vec![],
        carries: vec![],
        touch_links: vec![],
        also: vec![],
        hand: Hand(0),
        object: bar.placed(Pose::IDENTITY),
        grasp: from_above(1.0),
        locked: Default::default(),
        spheres: Default::default(),
        payload: None,
    };
    let mut without = World::new(vec![table()]);
    without[TABLE].touch.push(Touch::held(Hand(0)));
    for device in common::devices(&robot) {
        let name = device.name();
        let mut touching = world.clone();
        touching[KNOB]
            .touch
            .push(Touch::new(fingers.iter().map(String::as_str)));
        let worlds = device.upload(&[touching]).unwrap();
        let found = solutions(&device, &worlds, &start, at);
        assert!(found.len() > 1, "{name}: {} solutions", found.len());
        // Each configuration's turn, as `turn` follows it: holding the knob.
        let worlds = device.upload(std::slice::from_ref(&without)).unwrap();
        let along = ToolPathOptions {
            precision: ToolPathOptions::default().precision / 2.0,
            ..ToolPathOptions::default()
        };
        let waypoints = Screw::about(at.position, at.rotation * Vec3::Z)
            .path(at, angle, along.precision)
            .unwrap();
        let paths: Vec<ToolPath> = found
            .iter()
            .map(|q| ToolPath {
                world: WorldId(0),
                start: q.clone(),
                hand: Hand(0),
                waypoints: waypoints.clone(),
                hold: vec![],
                holding: vec![held.clone()],
                also: vec![],
                tool_offset: None,
                tolerance: None,
            })
            .collect();
        let followed = batchplan::follow(&device, &worlds, &paths, &along).unwrap();
        // The nearest stops short, at a joint at its limit.
        let nearest = &followed[0];
        assert!(
            matches!(nearest.stopped, Some(ToolPathStop::Unreachable { .. })),
            "{name}: {:?}",
            nearest.stopped
        );
        assert!(nearest.fraction > 0.1, "{name}: {}", nearest.fraction);
        let n = robot.dof();
        let reached = &nearest.path[nearest.path.len() - n..];
        let at_limit = (0..n).any(|j| {
            let (lo, hi) = (robot.lower()[j], robot.upper()[j]);
            reached[j] - lo < 0.05 || hi - reached[j] < 0.05
        });
        assert!(at_limit, "{name}: stops at {reached:?}");
        // The turn is made from the first configuration, nearest first, that makes it whole.
        let whole = followed.iter().position(|f| f.fraction == 1.0);
        let whole = whole.unwrap_or_else(|| panic!("{name}: no configuration turns it"));
        let plans = turn_in(&device, world.clone(), task.clone(), &o).unwrap();
        let turn = plans[0].stroke.as_ref().unwrap();
        assert_eq!(first(turn), found[whole], "{name}");
        let ended = robot.ee_pose(&last(turn), Hand(0));
        let end = at.rotation * Quat::from_rotation_z(angle);
        assert!(ended.rotation.angle_between(end) < 1e-2, "{name}");
    }
    // A post beside the knob, where the fingers come to two thirds of the way round: no
    // configuration gets past it.
    world.add(post_at(&bar, 2.0 / 3.0 * angle));
    for device in common::devices(&robot) {
        let failure = turn_in(&device, world.clone(), task.clone(), &o).unwrap_err();
        assert_eq!(failure.step(), TaskStep::Turn, "{}", device.name());
    }
}

/// A post as tall as the knob `bar` standing beside it, where a finger of a grasp from above
/// across its middle comes to as the hand turns it by `angle` about the vertical (either way: the
/// fingers lie across the middle from each other).
fn post_at(bar: &Obstacle, angle: f32) -> Obstacle {
    let middle = bar.pose.position;
    let across = bar.pose.rotation * Vec3::Y;
    let at = Quat::from_rotation_z(-angle) * across * 0.06;
    Obstacle::cuboid(
        Vec3::new(middle.x + at.x, middle.y + at.y, BAR.z),
        Vec3::new(0.008, 0.008, BAR.z),
    )
}

#[test]
fn a_turn_into_an_obstacle_stops_at_the_turn_and_says_how_far_it_got() {
    // A post where the fingers come to halfway round a quarter turn.
    let robot = common::panda().unwrap();
    let o = TaskOptions::default();
    let bar = knob(Vec2::new(0.5, 0.05), 0.3);
    let post = post_at(&bar, FRAC_PI_2 / 2.0);
    let world = World::new(vec![table(), bar, post]);
    let grasps = vec![from_above(1.0), from_above(-1.0)];
    for device in common::devices(&robot) {
        let name = device.name();
        let task = on_table(&robot, grasps.clone(), FRAC_PI_2);
        let failure = turn_in(&device, world.clone(), task, &o).unwrap_err();
        assert_eq!(failure.step(), TaskStep::Turn, "{name}: {failure}");
        assert_eq!(failure.at(TaskStep::Turn), 2, "{name}: {failure}");
        for stop in &failure.candidates {
            let CandidateStop::Turn {
                turned,
                why: why @ ToolPathStop::Collision { .. },
            } = stop
            else {
                panic!("{name}: {stop:?}");
            };
            // It got some of the way, short of the post's side, which is a little under halfway.
            let turned = *turned;
            assert!(
                turned > 0.1 && turned < FRAC_PI_2 / 2.0,
                "{name}: {turned} rad"
            );
            let mut fingers: Vec<RobotPart> =
                (robot.finger_links(Hand(0)).into_iter().map(RobotPart::from)).collect();
            fingers.push(RobotPart::Held(Hand(0)));
            let post_hit = stop.contacts().iter().any(|c| {
                matches!(c, Contact::World { against: WorldPart::Obstacle(ObstacleId(2)), part, .. } if fingers.contains(part))
            });
            assert!(post_hit, "{name}: {why:?}");
        }
    }
}

#[test]
fn a_batch_of_worlds_gives_each_the_result_it_gives_alone() {
    // 64 knobs at random places and turns, a quarter turn each, by either grasp from above, and
    // beside each a post where a finger comes to some way round, which stops the turns one way.
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let o = TaskOptions::default();
    let mut rng = Rng::new(3);
    let mut worlds = vec![];
    let mut tasks = vec![];
    for w in 0..64 {
        let at = Vec2::new(rng.range(0.35, 0.65), rng.range(-0.35, 0.35));
        let bar = knob(at, rng.range(-PI, PI));
        let post = post_at(&bar, rng.range(0.3, 1.2));
        worlds.push(World::new(vec![table(), bar, post]));
        let grasps = vec![from_above(1.0), from_above(-1.0)];
        let angle = if rng.uniform() < 0.5 {
            FRAC_PI_2
        } else {
            -FRAC_PI_2
        };
        tasks.push(Articulate {
            world: WorldId(w),
            ..on_table(&robot, grasps, angle)
        });
    }
    let uploaded = device.upload(&worlds).unwrap();
    let all = batchplan::articulate(&device, &uploaded, &tasks, &o).unwrap();
    let through = all.iter().filter(|o| o.is_ok()).count();
    let turning = |f: &TaskFailure| f.at(TaskStep::Turn) > 0;
    let stopped = all.iter().filter(|o| o.as_ref().is_err_and(turning));
    let stopped = stopped.count();
    // 15 through and 49 stopped since a held bar takes its medial cover, which reaches the
    // tolerance past it nearly everywhere (17 and 47 with the cells it took before).
    assert!(
        through > 8 && stopped > 8,
        "{through} through, {stopped} stopped turning"
    );
    for (w, outcome) in all.iter().enumerate() {
        let task = Articulate {
            world: WorldId(0),
            ..tasks[w].clone()
        };
        let alone = turn_in(&device, worlds[w].clone(), task, &o);
        match (outcome, &alone) {
            (Ok(plans), Ok(lone)) => {
                let motions = |p: &[TaskPlan<Option<Obstacle>>]| {
                    let each = p
                        .iter()
                        .map(|p| (p.candidate, p.motions().cloned().collect()));
                    each.collect::<Vec<(usize, Vec<Trajectory>)>>()
                };
                assert_eq!(motions(plans), motions(lone), "world {w}");
            }
            (Err(f), Err(lone)) => assert_eq!(f, lone, "world {w}"),
            _ => panic!("world {w}: {outcome:?} in the batch, {alone:?} alone"),
        }
    }
}

#[test]
fn what_a_turned_lever_sweeps_is_checked_against_all_but_its_support() {
    // The lever swung 60 degrees past a post 8 mm square reaching 1 cm over the arm's underside,
    // 12.8 cm out from the hinge at 30 degrees: halfway round, the arm is in the post, where the
    // hand and the arm of the robot are not.
    let robot = common::panda().unwrap();
    let o = TaskOptions::default();
    let (mount, arm, screw) = lever();
    let hinge = screw.point;
    let out = Vec2::from_angle(30f32.to_radians()) * 0.128;
    let at = Vec3::new(hinge.x + out.x, hinge.y + out.y, 0.08);
    let post = Obstacle::cuboid(at, Vec3::new(0.004, 0.004, 0.08));
    let world = World::new(vec![table(), mount, arm, post]);
    let swung = |support| turning(Some(screw), FRAC_PI_3, support, false);
    let lever = |support| {
        let grasps = vec![lever_grasp()];
        Articulate::new(robot.default_q(), ObstacleId(2), grasps, swung(support))
    };
    let task = lever(vec![ObstacleId(1)]);
    for device in common::devices(&robot) {
        let name = device.name();
        let failure = turn_in(&device, world.clone(), task.clone(), &o).unwrap_err();
        assert_eq!(failure.step(), TaskStep::Turn, "{name}: {failure}");
        let stop = &failure.candidates[0];
        let CandidateStop::Turn { turned, .. } = *stop else {
            panic!("{name}: {stop:?}");
        };
        assert!(
            turned > 0.1 && turned < FRAC_PI_3 / 2.0,
            "{name}: {turned} rad"
        );
        let met = stop.contacts().iter().any(|c| {
            matches!(
                c,
                Contact::World {
                    part: RobotPart::Held(Hand(0)),
                    against: WorldPart::Obstacle(ObstacleId(3)),
                    ..
                }
            )
        });
        assert!(met, "{name}: {stop:?}");
        // Named as what the lever may touch, the post lets it by.
        let past = lever(vec![ObstacleId(1), ObstacleId(3)]);
        assert!(turn_in(&device, world.clone(), past, &o).is_ok(), "{name}");
    }
    // The cap sits on the bottle all the way round as it turns: what it turns on must be named.
    let bottle = Obstacle::cylinder(Vec3::new(0.45, 0.2, 0.075), 0.035, 0.075);
    let cap = Obstacle::cylinder(Vec3::new(0.45, 0.2, 0.1625), 0.02, 0.0125);
    let world = World::new(vec![table(), bottle, cap]);
    let across = grasp(-Vec3::Z, Vec3::Y, Vec3::splat(0.0125), 0.008, Vec3::ZERO);
    let turns = (0..8).map(|k| {
        let turn = Quat::from_rotation_z(k as f32 * TAU / 8.0);
        Pose::new(across.position, turn * across.rotation)
    });
    let screw = Screw::about(Vec3::new(0.45, 0.2, 0.15), Vec3::Z);
    let turns: Vec<Pose> = turns.collect();
    let cap = |support| {
        let unscrew = turning(Some(screw), FRAC_PI_2, support, false);
        Articulate::new(robot.default_q(), ObstacleId(2), turns.clone(), unscrew)
    };
    let task = cap(vec![]);
    for device in common::devices(&robot) {
        let name = device.name();
        let failure = turn_in(&device, world.clone(), task.clone(), &o).unwrap_err();
        assert_eq!(failure.step(), TaskStep::Turn, "{name}: {failure}");
        for stop in failure
            .candidates
            .iter()
            .filter(|c| c.step() == TaskStep::Turn)
        {
            let on_bottle = stop.contacts().iter().any(|c| {
                matches!(
                    c,
                    Contact::World {
                        part: RobotPart::Held(Hand(0)),
                        against: WorldPart::Obstacle(ObstacleId(1)),
                        ..
                    }
                )
            });
            assert!(on_bottle, "{name}: {stop:?}");
        }
        let on = cap(vec![ObstacleId(1)]);
        assert!(turn_in(&device, world.clone(), on, &o).is_ok(), "{name}");
    }
}

#[test]
fn an_obstacle_that_stays_is_turned_in_by_the_fingers_and_its_sweep_is_not_checked() {
    // A bar 30 cm tall standing on the table, gripped from above at its top and turned a quarter
    // turn in place, and a post beside its foot where its end comes halfway round. Turned whole,
    // the bar meets the post; staying, as a knob a camera could not tell from its panel, the
    // fingers turn at its top and nothing checks the bar's sweep.
    let robot = common::panda().unwrap();
    let o = TaskOptions::default();
    let half = Vec3::new(0.045, 0.0125, 0.15);
    let yaw = 0.3;
    let middle = Vec3::new(0.5, 0.05, half.z);
    let tall =
        Obstacle::cuboid(Vec3::ZERO, half).placed(Pose::new(middle, Quat::from_rotation_z(yaw)));
    // The hand's z axis points down: a quarter turn about it is a quarter turn back about up.
    let halfway = Vec2::from_angle(yaw - FRAC_PI_2 / 2.0) * half.x;
    let post = Obstacle::cuboid(
        Vec3::new(middle.x + halfway.x, middle.y + halfway.y, 0.025),
        Vec3::new(0.005, 0.005, 0.025),
    );
    let world = World::new(vec![table(), tall.clone(), post]);
    let top = vec![grasp(-Vec3::Z, Vec3::Y, half, 0.01, Vec3::ZERO)];
    let bar = |stays| {
        let turn = turning(None, FRAC_PI_2, vec![TABLE], stays);
        Articulate::new(robot.default_q(), ObstacleId(1), top.clone(), turn)
    };
    let task = bar(false);
    for device in common::devices(&robot) {
        let name = device.name();
        let failure = turn_in(&device, world.clone(), task.clone(), &o).unwrap_err();
        assert_eq!(failure.step(), TaskStep::Turn, "{name}: {failure}");
        let met = failure.candidates[0].contacts().iter().any(|c| {
            matches!(
                c,
                Contact::World {
                    part: RobotPart::Held(Hand(0)),
                    against: WorldPart::Obstacle(ObstacleId(2)),
                    ..
                }
            )
        });
        assert!(met, "{name}: {:?}", failure.candidates[0]);
        let staying = bar(true);
        let plans = turn_in(&device, world.clone(), staying, &o).unwrap();
        assert_eq!(
            plans[0].effect,
            Some(tall.clone()),
            "{name}: it stands where it stood"
        );
    }
}

#[test]
fn the_move_away_leaves_the_object_where_the_turn_left_it() {
    // A door 25 cm wide, 40 cm tall and 1 cm thick standing on the table, hinged upright at
    // (0.45, 0.25) and reaching along -x, gripped at its free edge and swung 60 degrees. The hand
    // retraces its move in, in the door's frame; the arm comes back where the door stood before
    // the turn, so a move away checked against the door unturned would meet it.
    let robot = common::panda().unwrap();
    let o = TaskOptions::default();
    let hinge = Vec3::new(0.45, 0.25, 0.0);
    let door = Obstacle::cuboid(
        Vec3::new(hinge.x - 0.125, hinge.y, 0.2),
        Vec3::new(0.125, 0.005, 0.2),
    );
    let world = World::new(vec![table(), door]);
    let edge = Pose::new(
        Vec3::new(-0.105, 0.0, 0.0),
        Quat::from_xyzw(0.0, FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2),
    );
    let swing = turning(
        Some(Screw::about(hinge, Vec3::Z)),
        -FRAC_PI_3,
        vec![TABLE],
        false,
    );
    let task = Articulate::new(robot.default_q(), ObstacleId(1), vec![edge], swing);
    let mut stood = world.clone();
    stood[ObstacleId(1)]
        .touch
        .push(Touch::new(robot.finger_links(Hand(0))));
    for device in common::devices(&robot) {
        let name = device.name();
        let plans = turn_in(&device, world.clone(), task.clone(), &o).unwrap();
        let samples = plans[0].depart.sample(250.0).unwrap();
        let worlds = device.upload(std::slice::from_ref(&stood)).unwrap();
        let items = vec![WorldId(0); samples.len()];
        let contacts = device
            .contacts(&worlds, &items, &samples.positions, 0.0, &[])
            .unwrap();
        let met = contacts.iter().flatten().any(
            |c| matches!(c, Contact::World { part: RobotPart::Link(link), against: WorldPart::Obstacle(ObstacleId(1)), .. } if link == "panda_link4"),
        );
        assert!(
            met,
            "{name}: the move away meets the door where it stood only at the arm"
        );
    }
}

/// A horizontal rail and a handle whose frame is turned relative to it. Each task pulls from
/// above with open fingers, through a different world in the same batch.
#[test]
fn drawer_draws_are_signed_world_translations_and_stops_report_meters() {
    let robot = common::panda().unwrap();
    let handle = knob(Vec2::new(0.50, 0.05), 0.42);
    let clear = World::new(vec![table(), handle.clone()]);
    let direction = Vec3::NEG_X;
    let grasp = from_above(1.0);
    let at = handle.pose.mul_pose(grasp);
    // The stop meets the hand on its way in the positive x direction. A negative distance
    // along the world's -x axis goes that way even though the handle's frame is turned.
    let mut blocked = clear.clone();
    let wall = Obstacle::cuboid(Vec3::new(0.62, 0.05, 0.08), Vec3::new(0.008, 0.10, 0.08));
    blocked.add(wall);
    let distances = [0.08, -0.08, -0.18];
    let tasks = distances.map(|distance| {
        let draw = Stroke::Pull {
            direction,
            distance,
        };
        Articulate {
            world: WorldId(usize::from(distance < -0.1)),
            ..Articulate::new(robot.default_q(), KNOB, vec![grasp], draw)
        }
    });
    let o = TaskOptions::default();
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[clear.clone(), blocked.clone()]).unwrap();
        let result = batchplan::articulate(&device, &worlds, &tasks, &o).unwrap();
        let unblocked = (tasks.iter().zip(distances)).zip(result.iter()).take(2);
        for ((t, distance), outcome) in unblocked {
            let plans = outcome
                .as_ref()
                .unwrap_or_else(|why| panic!("{name}: {why}"));
            let plan = &plans[0];
            let draw = plan.stroke.as_ref().expect("a pull plan has a draw");
            assert_eq!(plan.motions().count(), 4, "{name}: includes draw");
            assert!(
                plan.effect.is_none(),
                "{name}: a pull needs a measured pose"
            );
            assert_eq!(last(&plan.approach), first(draw), "{name}");
            assert_eq!(last(draw), first(&plan.depart), "{name}");
            for motion in plan.motions() {
                motion.check(&robot, None).unwrap();
            }
            let poses = hand_poses(&robot, draw);
            let end = at.position + direction * distance;
            assert!(
                poses.last().unwrap().position.distance(end) < ToolPathOptions::default().precision,
                "{name}"
            );
            for pose in poses {
                let off = (pose.position - at.position).reject_from_normalized(direction);
                assert!(
                    off.length() <= ToolPathOptions::default().precision,
                    "{name}: {off}"
                );
                assert!(
                    pose.rotation.angle_between(at.rotation)
                        < ToolPathOptions::default().rotation_precision,
                    "{name}"
                );
            }
            let away = robot.ee_pose(&last(&plan.depart), Hand(0));
            assert!(
                away.position
                    .distance(end - at.rotation * Vec3::Z * t.approach)
                    < 2e-3,
                "{name}"
            );
        }
        let failure = result[2].as_ref().expect_err("the wall stops the hand");
        assert_eq!(failure.step(), TaskStep::Pull, "{name}: {failure}");
        let stop = &failure.candidates[0];
        let CandidateStop::Pull { pulled: drawn, .. } = *stop else {
            panic!("{name}: a stopped draw reports a distance, {stop:?}");
        };
        assert!((-0.18..-0.01).contains(&drawn), "{name}: {drawn}");
        assert!(
            stop.contacts().iter().any(|c| matches!(
                c,
                Contact::World {
                    against: WorldPart::Obstacle(ObstacleId(2)),
                    ..
                }
            )),
            "{name}: {stop:?}"
        );
        let alone = batchplan::articulate(&device, &worlds, &tasks[2..], &o).unwrap();
        assert_eq!(alone[0].as_ref().unwrap_err(), failure, "{name}");
    }
}

/// GPU IK rounds by batch size (the joint tolerance used by the pose-goal tests).
fn assert_same_motion(a: &Trajectory, b: &Trajectory, name: &str) {
    assert_eq!(a.dof, b.dof, "{name}: joints per control");
    let same = |xs: &[f32], ys: &[f32]| {
        assert_eq!(xs.len(), ys.len(), "{name}: motion shape");
        for (&x, &y) in xs.iter().zip(ys) {
            if name.starts_with("cpu") {
                assert_eq!(x.to_bits(), y.to_bits(), "{name}: {x} and {y}");
            } else {
                assert!((x - y).abs() < 1e-4, "{name}: {x} and {y}");
            }
        }
    };
    same(&a.control_points, &b.control_points);
    same(&a.time_points, &b.time_points);
    same(&[a.knot_interval], &[b.knot_interval]);
}

/// Turns and pulls share a call, each followed at its own precision (a turn at half the tool
/// path's) and each planned as it is alone, whichever comes first: a bar on the table swung 30
/// degrees about a hinge 10 cm off, where it stays, as a door's handle, and drawn 5 cm.
#[test]
fn turns_and_pulls_in_one_call_plan_as_each_does_alone() {
    let robot = common::panda().unwrap();
    let o = TaskOptions::default();
    let bar = knob(Vec2::new(0.5, 0.05), 0.0);
    let hinge = bar.pose.position + Vec3::new(0.0, -0.1, 0.0);
    let world = World::new(vec![table(), bar]);
    let swing = turning(Some(Screw::about(hinge, Vec3::Z)), FRAC_PI_6, vec![], true);
    let draw = Stroke::Pull {
        direction: Vec3::X,
        distance: 0.05,
    };
    let tasks = [(swing, 1.25), (draw, 2.5)].map(|(stroke, cost)| {
        let hold = batchplan::Hold {
            cost,
            ..from_above(1.0).into()
        };
        Articulate::new(robot.default_q(), KNOB, [hold], stroke)
    });
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(std::slice::from_ref(&world)).unwrap();
        let call =
            |tasks: &[Articulate]| batchplan::articulate(&device, &worlds, tasks, &o).unwrap();
        let alone = tasks.each_ref().map(|task| {
            let mut answers = call(std::slice::from_ref(task));
            assert_eq!(answers.len(), 1, "{name}: one task, one answer");
            let plans = answers.remove(0).expect("the bar turns and draws");
            assert_eq!(plans.len(), 1, "{name}: the one grasp succeeds");
            plans
        });
        for order in [[0, 1], [1, 0]] {
            let together = call(&order.map(|k| tasks[k].clone()));
            assert_eq!(together.len(), order.len(), "{name}: one answer per task");
            for (k, outcome) in order.into_iter().zip(together) {
                let plans = outcome.expect("both strokes succeed in a mixed batch");
                assert_eq!(plans.len(), alone[k].len(), "{name}: task {k}'s candidates");
                for (a, b) in plans.iter().zip(&alone[k]) {
                    assert_eq!(a.candidate, b.candidate, "{name}: task {k}'s grasp");
                    assert_eq!(
                        a.cost.to_bits(),
                        b.cost.to_bits(),
                        "{name}: task {k}'s cost"
                    );
                    assert_eq!(a.effect, b.effect, "{name}: task {k}'s effect");
                    if let (Some(a), Some(b)) = (&a.effect, &b.effect) {
                        let bits = |o: &Obstacle| {
                            (
                                o.pose.position.to_array().map(f32::to_bits),
                                o.pose.rotation.to_array().map(f32::to_bits),
                            )
                        };
                        assert_eq!(bits(a), bits(b), "{name}: the fixed bar's pose");
                    }
                    assert_eq!(a.transit.is_some(), b.transit.is_some(), "{name}: transit");
                    assert_eq!(a.stroke.is_some(), b.stroke.is_some(), "{name}: stroke");
                    for (a, b) in a.motions().zip(b.motions()) {
                        assert_same_motion(a, b, &name);
                    }
                }
            }
        }
    }
}

#[test]
fn a_placed_grid_is_a_contact_target_for_a_fixed_fixture() {
    let robot = common::panda().unwrap();
    // One occupied grid cell at the center of a handle with a rotated local frame.
    let pose = Pose::new(Vec3::new(0.51, 0.07, 0.14), Quat::from_rotation_z(0.55));
    let cell = SdfGrid::try_new([3; 3], 0.01, -Vec3::splat(0.01), &[0.0; 27]).unwrap();
    let supplied = Pose::new(pose.position, pose.rotation * 1.0008);
    let grid = Obstacle::from_grid(cell).placed(supplied);
    let grasp = from_above(1.0);
    let supplied_grasp = Pose::new(grasp.position, grasp.rotation * 1.0008);
    assert!(supplied.is_unit() && supplied_grasp.is_unit());
    assert!(!supplied.mul_pose(supplied_grasp).is_unit());
    let world = World::new(vec![table(), grid]);
    let axis = Vec3::NEG_Y;
    let o = TaskOptions::default();
    let draw = Stroke::Pull {
        direction: axis,
        distance: 0.05,
    };
    let pull = Articulate::new(robot.default_q(), ObstacleId(1), vec![supplied_grasp], draw);
    let turn = turning(None, 0.3, vec![], /* stays */ true);
    let turn = Articulate::new(robot.default_q(), ObstacleId(1), vec![supplied_grasp], turn);
    let at = pose.mul_pose(grasp);
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[world]).unwrap();
    let alone = |task: &Articulate| {
        let plans = batchplan::articulate(&device, &worlds, std::slice::from_ref(task), &o);
        plans.unwrap().remove(0).unwrap()
    };
    let pulled = alone(&pull);
    let end = robot.ee_pose(&last(pulled[0].stroke.as_ref().unwrap()), Hand(0));
    assert!(
        end.position.distance(at.position + axis * 0.05) < ToolPathOptions::default().precision
    );
    let turned = alone(&turn);
    let plan = &turned[0];
    assert_eq!(
        plan.effect.as_ref().expect("a turn places its object").pose,
        supplied
    );
    let end = robot.ee_pose(&last(plan.stroke.as_ref().unwrap()), Hand(0));
    assert!(end.position.distance(at.position) < ToolPathOptions::default().precision);
    assert!(
        end.rotation
            .angle_between(at.rotation * Quat::from_rotation_z(0.3))
            < ToolPathOptions::default().rotation_precision
    );
}

#[test]
fn a_hand_without_finger_links_cannot_touch_the_contact_grid() {
    let reference = common::panda().unwrap();
    let robot = Robot::load(
        common::asset("franka/franka_panda.urdf"),
        &batchplan::RobotOptions {
            finger_links: [("ee_link".into(), vec![])].into(),
            ..common::panda_options()
        },
    )
    .unwrap();
    assert!(robot.finger_links(Hand(0)).is_empty() && !robot.hand_links(Hand(0)).is_empty());
    let at = reference.ee_pose(reference.default_q(), Hand(0));
    let finger = reference
        .hand_spheres(Hand(0))
        .into_iter()
        .find(|s| s.finger)
        .unwrap();
    let center = at.position + at.rotation * finger.center;
    let grid = SdfGrid::try_new([3; 3], 0.01, -Vec3::splat(0.01), &[0.0; 27]).unwrap();
    let target = Obstacle::from_grid(grid).placed(Pose::new(center, Quat::IDENTITY));
    let grasp = target.pose.inverse().mul_pose(at);
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::new(vec![target])]).unwrap();
    let o = TaskOptions::default();
    let draw = Stroke::Pull {
        direction: Vec3::X,
        distance: 0.03,
    };
    let tasks = [draw, turning(None, 0.2, vec![], /* stays */ true)].map(|stroke| Articulate {
        transit: false,
        ..Articulate::new(robot.default_q(), ObstacleId(0), vec![grasp], stroke)
    });
    let outcomes = batchplan::articulate(&device, &worlds, &tasks, &o).unwrap();
    assert_eq!(outcomes.len(), tasks.len(), "one contact check per task");
    for outcome in &outcomes {
        let failure = outcome
            .as_ref()
            .expect_err("no finger has permission to touch the target");
        assert_eq!(failure.step(), TaskStep::Reach);
        assert!(failure.candidates[0].contacts().iter().any(|c| matches!(
            c,
            Contact::World {
                against: WorldPart::Obstacle(ObstacleId(0)),
                ..
            }
        )));
    }
}

#[test]
fn a_pull_below_one_ulp_of_the_grasp_is_refused() {
    let robot = Robot::from_urdf(
        r#"<robot name="slide"><link name="base"/><link name="hand"/>
        <joint name="slide" type="prismatic"><parent link="base"/><child link="hand"/>
        <origin xyz="1 0 0"/><axis xyz="1 0 0"/>
        <limit lower="-0.5" upper="0.5" velocity="1" effort="1"/></joint></robot>"#,
        &batchplan::RobotOptions::default(),
    )
    .unwrap();
    let device = Device::cpu(&robot).unwrap();
    let at = robot.ee_pose(&[0.0], Hand(0));
    let distance = f32::EPSILON / 4.0;
    assert_eq!(
        at.position.x + distance,
        at.position.x,
        "the endpoint rounds to the grasp"
    );
    let worlds = device
        .upload(&[World::new(vec![Obstacle::sphere(Vec3::ZERO, 0.01)])])
        .unwrap();
    let draw = Stroke::Pull {
        direction: Vec3::X,
        distance,
    };
    let task = Articulate {
        transit: false,
        ..Articulate::new(vec![0.0], ObstacleId(0), [at], draw)
    };
    let mut options = TaskOptions::default();
    options.ik.seeds = 1;
    let call = |task: &Articulate| {
        batchplan::articulate(&device, &worlds, std::slice::from_ref(task), &options)
    };
    let Err(batchplan::Error::Input(message)) = call(&task) else {
        panic!("the requested endpoint rounds to the grasp");
    };
    let least = (f32::EPSILON / 2.0).next_up();
    assert!(
        message.contains("task 0") && message.contains(&format!("{least} m")),
        "{message}"
    );

    // The pull can move, but the move in rounds to the solved grasp when followed.
    let approach = Articulate {
        approach: f32::MIN_POSITIVE,
        stroke: Stroke::Pull {
            direction: Vec3::X,
            distance: 0.05,
        },
        ..task
    };
    let failure = call(&approach).unwrap().remove(0).unwrap_err();
    assert_eq!(
        failure.candidates,
        [CandidateStop::Approach(ToolPathStop::Stationary)],
        "a clear stationary leg has no controls to execute"
    );
}
