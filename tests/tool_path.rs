//! Moving the hand along a set path (`follow`), on every device: the motion stays within the
//! path's precision, stops where the path collides, leaves reach or makes the joints jump, and
//! says how far it got.

#[path = "../examples/common/mod.rs"]
mod common;

use std::f32::consts::{FRAC_PI_2, PI};

use batchplan::rng::Rng;
use batchplan::{
    CollisionModel, CollisionWeights, Contact, Device, Error, Hand, HandPath, HandSpeed, Held,
    IkOptions, IkProblem, Obstacle, ObstacleId, PlanOptions, PlanProblem, Pose, PoseTolerance,
    Robot, RobotOptions, Screw, ToolPath, ToolPathOptions, ToolPathResult, ToolPathStop, Touch,
    Trajectory, World, WorldId, WorldPart,
};
use glam::{Quat, Vec3};

fn follow(device: &Device, world: World, paths: &[ToolPath]) -> ToolPathResult {
    let worlds = device.upload(&[world]).unwrap();
    batchplan::follow(device, &worlds, paths, &ToolPathOptions::default()).unwrap()
}

fn path(robot: &Robot, waypoints: Vec<Pose>) -> ToolPath {
    ToolPath::new(robot.default_q(), Hand(0), waypoints)
}

/// The hand's poses along a followed path, timed and sampled at 250 Hz.
fn hand_poses(robot: &Robot, control_points: &[f32]) -> Vec<Pose> {
    let trajectory = Trajectory::try_new(robot, control_points, 1.0).unwrap();
    let samples = trajectory.sample(250.0).unwrap();
    samples
        .positions
        .chunks(robot.dof())
        .map(|q| robot.ee_pose(q, Hand(0)))
        .collect()
}

/// The distance from `p` to the segment from `a` to `b`.
fn off_segment(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
    p.distance(a + (b - a) * t)
}

/// The angle from `r` to the turn from `a` to `b`: to the nearest of a thousand and one rotations
/// spread evenly along it, so at most a two-thousandth of the turn more than the angle to the turn.
fn off_turn(r: Quat, a: Quat, b: Quat) -> f32 {
    let along = (0..=1000).map(|k| r.angle_between(a.slerp(b, k as f32 / 1000.0)));
    along.fold(f32::INFINITY, f32::min)
}

/// What a contact is between, without how far.
fn named(c: &Contact) -> String {
    let mut c = c.clone();
    let (Contact::World { distance, .. } | Contact::SelfCollision { distance, .. }) = &mut c;
    *distance = 0.0;
    format!("{c:?}")
}

#[test]
fn a_straight_line_is_followed_within_its_precision() {
    let robot = common::panda().unwrap();
    let start = robot.ee_pose(robot.default_q(), Hand(0));
    let end = Pose::new(start.position - Vec3::new(0.0, 0.0, 0.1), start.rotation);
    let o = ToolPathOptions::default();
    for device in common::devices(&robot) {
        let name = device.name();
        let result = follow(&device, World::default(), &[path(&robot, vec![end])]);
        assert_eq!(
            result.get(0).fraction,
            1.0,
            "{name}: {:?}",
            result.get(0).stopped
        );
        assert_eq!(result.get(0).stopped, None, "{name}");
        let poses = hand_poses(&robot, &result.get(0).path);
        assert!(poses.len() > 50, "{name}: {} samples", poses.len());
        for pose in &poses {
            let off = off_segment(pose.position, start.position, end.position);
            assert!(off <= o.precision + 1e-4, "{name}: {off} m off the line");
            let turned = pose.rotation.angle_between(start.rotation);
            assert!(
                turned <= o.rotation_precision + 1e-3,
                "{name}: turned {turned} rad"
            );
        }
        let last = poses.last().unwrap();
        assert!(last.position.distance(end.position) < 1e-3, "{name}");
    }
}

#[test]
fn following_within_joint_limits_and_pose_bands_avoids_unnecessary_rests() {
    let stage = r#"<robot name="stage"><link name="base"/><link name="carriage"/><link name="tool"/>
      <joint name="x" type="prismatic"><parent link="base"/><child link="carriage"/>
        <axis xyz="1 0 0"/><limit lower="-0.5" upper="0.05" velocity="0.4" effort="10"/></joint>
      <joint name="y" type="prismatic"><parent link="carriage"/><child link="tool"/>
        <axis xyz="0 1 0"/><limit lower="-0.5" upper="0.5" velocity="0.4" effort="10"/></joint>
    </robot>"#;
    let robot = Robot::from_urdf(
        stage,
        &RobotOptions {
            ee_links: vec!["tool".into()],
            ..Default::default()
        },
    )
    .unwrap();
    let corner = Vec3::new(0.05, 0.05, 0.0);
    let end = Vec3::new(0.05, 0.15, 0.0);
    let turn = path(
        &robot,
        vec![
            Pose::new(corner, Quat::IDENTITY),
            Pose::new(end, Quat::IDENTITY),
        ],
    );
    // Hold X. The Y rail passes within the rotated tool's 10 mm box around the goal.
    let yaw = Quat::from_rotation_z(PI / 3.0);
    let local_goal = Vec3::new(0.093, 0.040, 0.0);
    let rail = ToolPath {
        hold: vec![0],
        tool_offset: Some(Pose::new(Vec3::ZERO, yaw)),
        tolerance: Some(PoseTolerance::position_only(0.010)),
        ..path(&robot, vec![Pose::new(yaw * local_goal, yaw)])
    };
    let paths = [
        turn.clone(),
        ToolPath {
            tolerance: Some(PoseTolerance::position_only(0.001)),
            ..turn
        },
        rail.clone(),
        ToolPath {
            tolerance: Some(PoseTolerance::position_only(0.001)),
            ..rail
        },
    ];
    let device = Device::cpu(&robot).unwrap();
    let result = follow(&device, World::default(), &paths);
    assert!(
        result.get(3).fraction < 1.0,
        "the locked rail cannot reach the 1 mm box"
    );
    let cases = result.iter().take(3).enumerate();
    for (i, followed) in cases {
        assert_eq!(followed.fraction, 1.0, "{:?}", followed.stopped);
        let control = &followed.path;
        let knots: Vec<_> = control.chunks_exact(robot.dof()).collect();
        let rests = knots
            .windows(3)
            .filter(|w| w[0] == w[1] && w[1] == w[2])
            .count();
        assert_eq!(rests, 2, "case {i} should rest only at its ends");
        let trajectory = Trajectory::try_new(&robot, control, 1.0).unwrap();
        trajectory.check(&robot).unwrap();
        let poses = hand_poses(&robot, control);
        let last = poses.last().unwrap().position;
        if i < 2 {
            assert!(last.distance(end) <= 0.001);
            assert!(poses.iter().any(|p| p.position.distance(corner) <= 0.001));
            for p in poses {
                assert!(
                    off_segment(p.position, Vec3::ZERO, corner)
                        .min(off_segment(p.position, corner, end))
                        <= 0.0011
                );
            }
        } else {
            assert!((yaw.conjugate() * last - local_goal).abs().max_element() <= 0.010);
            for p in poses {
                let at = yaw.conjugate() * p.position;
                // Intersect each axis's allowed progress interval with the requested segment.
                let lo = 0.0_f32
                    .max((at.x - 0.010) / local_goal.x)
                    .max((at.y - 0.010) / local_goal.y);
                let hi = 1.0_f32
                    .min((at.x + 0.010) / local_goal.x)
                    .min((at.y + 0.010) / local_goal.y);
                assert!(
                    lo <= hi && at.z.abs() <= 0.010,
                    "pose outside the rotated tolerance"
                );
            }
        }
    }
}

#[test]
fn poses_inside_an_endpoint_tolerance_do_not_reverse_the_motion() {
    let rail = r#"<robot name="rail"><link name="base"/>
      <link name="tool"><collision><geometry><sphere radius="0.002"/></geometry></collision></link>
      <joint name="slide" type="prismatic"><parent link="base"/><child link="tool"/>
        <axis xyz="1 0 0"/><limit lower="-0.5" upper="0.5" velocity="0.4" effort="10"/></joint>
    </robot>"#;
    let robot = Robot::from_urdf(rail, &RobotOptions::default()).unwrap();
    let cpu = Device::cpu(&robot).unwrap();
    let start = 0.125;
    let target = |x| Pose::new(Vec3::X * x, Quat::IDENTITY);
    let travel = |direction: f32, tolerance| ToolPath {
        tolerance: Some(PoseTolerance::position_only(tolerance)),
        ..ToolPath::new(
            vec![start],
            Hand(0),
            // The small reversal of the nominal target fits inside the final tolerance.
            [0.105, 0.103, 0.104, 0.102]
                .map(|distance| target(start + direction * distance))
                .to_vec(),
        )
    };
    let empty = cpu.upload(&[World::default()]).unwrap();
    for direction in [-1.0, 1.0] {
        for (step, tolerance) in [(0.005, 0.006), (0.005, 0.015), (0.010, 0.010)] {
            let options = ToolPathOptions {
                step,
                ..Default::default()
            };
            let result =
                batchplan::follow(&cpu, &empty, &[travel(direction, tolerance)], &options).unwrap();
            assert_eq!(result.get(0).fraction, 1.0);
            assert!(result.get(0).stopped.is_none());
            let control = &result.get(0).path;
            let trajectory = Trajectory::try_new(&robot, control, 1.0).unwrap();
            trajectory.check(&robot).unwrap();
            let samples = trajectory.sample(500.0).unwrap().positions;
            assert_eq!(samples[0], start);
            let mut furthest = 0.0_f32;
            for x in samples {
                let distance = direction * (x - start);
                assert!(
                    distance >= furthest - 1e-6,
                    "reversed by {} m",
                    furthest - distance
                );
                furthest = furthest.max(distance);
            }
            assert!((furthest - 0.102).abs() <= tolerance);
        }
    }
    // Just one moving edge remains after the first target step inside the tolerance.
    let short = ToolPath {
        tolerance: Some(PoseTolerance::position_only(0.006)),
        ..ToolPath::new(vec![start], Hand(0), vec![target(start + 0.008)])
    };
    let short = follow(&cpu, World::default(), &[short]);
    assert_eq!(short.get(0).fraction, 1.0);
    let points = &short.get(0).path;
    Trajectory::try_new(&robot, points, 1.0).unwrap();
    assert!(points[3] > points[0] && points[points.len() - 4] < points[points.len() - 1]);
    let stationary = ToolPath {
        tolerance: Some(PoseTolerance::position_only(0.015)),
        ..ToolPath::new(vec![start], Hand(0), vec![target(start + 0.012)])
    };
    let clear = follow(&cpu, World::default(), std::slice::from_ref(&stationary));
    assert_eq!(clear.get(0).fraction, 1.0);
    assert_eq!(clear.get(0).path.len(), 7);
    assert!(clear.get(0).path.iter().all(|&x| x == start));
    Trajectory::try_new(&robot, &clear.get(0).path, 1.0).unwrap();
    let obstacle = |x| World::new(vec![Obstacle::sphere(Vec3::X * x, 0.003)]);
    let forward = travel(1.0, 0.015);
    let hit = follow(&cpu, obstacle(start), &[stationary, forward.clone()]);
    for i in 0..2 {
        assert!(matches!(
            hit.get(i).stopped,
            Some(ToolPathStop::Collision { .. })
        ));
        assert_eq!(hit.get(i).fraction, 0.0);
        assert!(
            hit.get(i).path.is_empty() && !common::collided(hit.get(i).stopped.as_ref()).is_empty()
        );
    }
    let hit = follow(&cpu, obstacle(start + 0.045), &[forward]);
    assert!(matches!(
        hit.get(0).stopped,
        Some(ToolPathStop::Collision { .. })
    ));
    assert!((0.0..1.0).contains(&hit.get(0).fraction) && hit.get(0).fraction > 0.0);
    assert!(!common::collided(hit.get(0).stopped.as_ref()).is_empty());
    Trajectory::try_new(&robot, &hit.get(0).path, 1.0).unwrap();
}

#[test]
fn a_hand_speed_cap_moves_the_hand_at_that_speed() {
    let robot = common::panda().unwrap();
    let start = robot.ee_pose(robot.default_q(), Hand(0));
    let end = Pose::new(start.position - Vec3::new(0.0, 0.0, 0.1), start.rotation);
    let cpu = Device::cpu(&robot).unwrap();
    let result = follow(&cpu, World::default(), &[path(&robot, vec![end])]);
    let speed = HandSpeed {
        hand: Hand(0),
        linear: 0.05,
        angular: f32::INFINITY,
        near: None,
        tool_offset: None,
    };
    let trajectory = Trajectory::with_hand_speed(&robot, &result.get(0).path, &[speed]).unwrap();
    // 2 s at the cap, and a little more to start and stop.
    let at_cap = 0.1 / speed.linear;
    assert!(
        trajectory.duration() >= at_cap && trajectory.duration() < 1.15 * at_cap,
        "{} s for {at_cap} s at the cap",
        trajectory.duration()
    );
}

#[test]
fn an_obstacle_stops_the_motion_where_it_collides() {
    let robot = common::panda().unwrap();
    let q = robot.default_q();
    let start = robot.ee_pose(q, Hand(0));
    let end = Pose::new(start.position - Vec3::new(0.0, 0.0, 0.2), start.rotation);
    // A slab across the hand's way down, 10 cm below the tool frame.
    let slab = Obstacle::cuboid(
        start.position - Vec3::new(0.0, 0.0, 0.12),
        Vec3::new(0.15, 0.15, 0.01),
    );
    let world = World::new(vec![slab]);
    for device in common::devices(&robot) {
        let name = device.name();
        let result = follow(&device, world.clone(), &[path(&robot, vec![end])]);
        let fraction = result.get(0).fraction;
        assert!(
            (0.1..0.6).contains(&fraction),
            "{name}: covers {fraction} of the way down"
        );
        assert!(
            matches!(result.get(0).stopped, Some(ToolPathStop::Collision { .. })),
            "{name}: {:?}",
            result.get(0).stopped
        );
        // What the next step collides with: the slab, and nothing else.
        let hits_slab = |c: &Contact| {
            matches!(
                c,
                Contact::World {
                    against: WorldPart::Obstacle(ObstacleId(0)),
                    ..
                }
            )
        };
        assert!(
            !common::collided(result.get(0).stopped.as_ref()).is_empty()
                && common::collided(result.get(0).stopped.as_ref())
                    .iter()
                    .all(|c| hits_slab(c) && c.distance() < 0.0),
            "{name}: {:?}",
            result.get(0).stopped
        );
        // The motion it returns keeps clear of the slab.
        let worlds = device.upload(std::slice::from_ref(&world)).unwrap();
        let samples = Trajectory::try_new(&robot, &result.get(0).path, 1.0)
            .unwrap()
            .sample(250.0)
            .unwrap();
        let items = vec![WorldId(0); samples.positions.len() / robot.dof()];
        let clearance = device
            .evaluate(&worlds, &items, &samples.positions, &CollisionWeights::NONE)
            .unwrap()
            .world_clearance;
        assert!(
            clearance.iter().all(|&c| c >= 0.0),
            "{name}: the motion collides"
        );
    }
}

#[test]
fn poses_out_of_reach_stop_the_motion_before_them() {
    let robot = common::panda().unwrap();
    let start = robot.ee_pose(robot.default_q(), Hand(0));
    let far = Pose::new(start.position + Vec3::new(1.5, 0.0, 0.0), start.rotation);
    for device in common::devices(&robot) {
        let name = device.name();
        let result = follow(&device, World::default(), &[path(&robot, vec![far])]);
        let fraction = result.get(0).fraction;
        assert!(
            fraction > 0.0 && fraction < 1.0,
            "{name}: covers {fraction} of the way"
        );
        assert!(
            matches!(
                result.get(0).stopped,
                Some(ToolPathStop::Unreachable { .. })
            ),
            "{name}: {:?}",
            result.get(0).stopped
        );
        // As far as it went, it went straight.
        let poses = hand_poses(&robot, &result.get(0).path);
        let reached = poses.last().unwrap().position;
        assert!(
            reached.x > start.position.x + 0.1,
            "{name}: reached {reached}"
        );
        for pose in &poses {
            assert!(off_segment(pose.position, start.position, far.position) < 1.1e-3);
        }
    }
}

#[test]
fn a_turn_in_place_keeps_the_hand_where_it_is() {
    let robot = common::panda().unwrap();
    let start = robot.ee_pose(robot.default_q(), Hand(0));
    let turned = Pose::new(start.position, start.rotation * Quat::from_rotation_z(1.2));
    for device in common::devices(&robot) {
        let name = device.name();
        let result = follow(&device, World::default(), &[path(&robot, vec![turned])]);
        assert_eq!(
            result.get(0).fraction,
            1.0,
            "{name}: {:?}",
            result.get(0).stopped
        );
        let poses = hand_poses(&robot, &result.get(0).path);
        for pose in &poses {
            assert!(pose.position.distance(start.position) <= 1.1e-3, "{name}");
        }
        let last = poses.last().unwrap();
        assert!(
            last.rotation.angle_between(turned.rotation) < 2e-3,
            "{name}"
        );
    }
}

#[test]
fn sharp_turns_keep_the_precision_at_any_step() {
    let robot = common::panda().unwrap();
    let start = robot.ee_pose(robot.default_q(), Hand(0));
    let corner = Pose::new(start.position - Vec3::new(0.0, 0.0, 0.06), start.rotation);
    let end = Pose::new(corner.position + Vec3::new(0.0, 0.08, 0.0), start.rotation);
    // At the default 5 mm steps and at 5 cm ones, which leave the spline far between its
    // configurations around the corner.
    let coarse = ToolPathOptions {
        step: 0.05,
        rotation_step: 0.5,
        ..ToolPathOptions::default()
    };
    for o in [ToolPathOptions::default(), coarse] {
        for device in common::devices(&robot) {
            let name = format!("{}, {} m steps", device.name(), o.step);
            let worlds = device.upload(&[World::default()]).unwrap();
            let tool_path = path(&robot, vec![corner, end]);
            let result = batchplan::follow(&device, &worlds, &[tool_path], &o).unwrap();
            assert_eq!(
                result.get(0).fraction,
                1.0,
                "{name}: {:?}",
                result.get(0).stopped
            );
            let poses = hand_poses(&robot, &result.get(0).path);
            let nearest = poses
                .iter()
                .map(|p| p.position.distance(corner.position))
                .fold(f32::INFINITY, f32::min);
            assert!(
                nearest <= o.precision,
                "{name}: passes {nearest} m from the corner"
            );
            for pose in &poses {
                let off = off_segment(pose.position, start.position, corner.position)
                    .min(off_segment(pose.position, corner.position, end.position));
                assert!(off <= o.precision + 1e-4, "{name}: {off} m off the path");
            }
        }
    }
}

#[test]
fn the_motion_through_a_singularity_stays_on_the_line() {
    // The UR5e's wrist lines up where its fifth joint passes zero, and a straight move whose ends
    // lie on either side of it needs the wrist to swing about half a turn. IK held to the
    // precision gives up short of it; given more iterations, it swings the wrist on the way
    // through. Either way the hand keeps to the line.
    let options = RobotOptions {
        collision_model: Some(CollisionModel::default()),
        ..Default::default()
    };
    let robot = Robot::load(
        common::asset("ur5e/ur_description/urdf/ur5e.urdf"),
        &options,
    )
    .unwrap();
    let start = vec![0.0, -1.2, 1.4, -1.8, 0.3, 0.4];
    let mut mirrored = start.clone();
    mirrored[4] = -0.3;
    let (from, to) = (
        robot.ee_pose(&start, Hand(0)),
        robot.ee_pose(&mirrored, Hand(0)),
    );
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[World::default()]).unwrap();
        let tool_path = ToolPath {
            world: WorldId(0),
            start: start.clone(),
            hand: Hand(0),
            waypoints: vec![to],
            hold: vec![],
            holding: None,
            also: vec![],
            tool_offset: None,
            tolerance: None,
        };
        for (iterations, through) in [(300, false), (1000, true)] {
            let o = ToolPathOptions {
                iterations,
                ..ToolPathOptions::default()
            };
            let result =
                batchplan::follow(&device, &worlds, std::slice::from_ref(&tool_path), &o).unwrap();
            assert_eq!(
                result.get(0).fraction == 1.0,
                through,
                "{name}, {iterations} iterations: {:?}",
                result.get(0).stopped
            );
            let samples = Trajectory::try_new(&robot, &result.get(0).path, 1.0)
                .unwrap()
                .sample(250.0)
                .unwrap();
            let wrist: Vec<f32> = samples
                .positions
                .chunks(robot.dof())
                .map(|q| q[5])
                .collect();
            let swing = wrist
                .iter()
                .fold(0.0f32, |m, &w| m.max((w - wrist[0]).abs()));
            assert!(
                !through || swing > 2.5,
                "{name}: the wrist swings only {swing} rad"
            );
            for q in samples.positions.chunks(robot.dof()) {
                let off = off_segment(
                    robot.ee_pose(q, Hand(0)).position,
                    from.position,
                    to.position,
                );
                assert!(off <= o.precision + 1e-4, "{name}: {off} m off the line");
            }
        }
    }
}

#[test]
fn the_hand_moves_into_a_grasp_only_where_it_may_touch() {
    let robot = common::panda().unwrap();
    let q = robot.default_q();
    let start = robot.ee_pose(q, Hand(0));
    // The approach: 8 cm along the tool's own z, ending around a bar through the open fingers.
    let grasp = start.mul_pose(Pose::new(Vec3::new(0.0, 0.0, 0.08), Quat::IDENTITY));
    let bar = Obstacle::cuboid(Vec3::ZERO, Vec3::new(0.01, 0.06, 0.01)).placed(grasp);
    let touching = World {
        touch: vec![Touch::new(ObstacleId(0), robot.hand_links(Hand(0)))],
        ..World::new(vec![bar.clone()])
    };
    for device in common::devices(&robot) {
        let name = device.name();
        let blocked = follow(
            &device,
            World::new(vec![bar.clone()]),
            &[path(&robot, vec![grasp])],
        );
        assert!(
            blocked.get(0).fraction < 1.0
                && matches!(blocked.get(0).stopped, Some(ToolPathStop::Collision { .. })),
            "{name}: the fingers may not enter the bar"
        );
        let allowed = follow(&device, touching.clone(), &[path(&robot, vec![grasp])]);
        assert_eq!(
            allowed.get(0).fraction,
            1.0,
            "{name}: {:?}",
            allowed.get(0).stopped
        );
    }
}

#[test]
fn every_device_follows_paths_alike() {
    let robot = common::panda().unwrap();
    let start = robot.ee_pose(robot.default_q(), Hand(0));
    let paths: Vec<ToolPath> = (0..6)
        .map(|k| {
            let offset = Vec3::new(0.02 * k as f32, -0.03, -0.05 - 0.01 * k as f32);
            let turn = Quat::from_rotation_z(0.2 * k as f32);
            path(
                &robot,
                vec![Pose::new(start.position + offset, start.rotation * turn)],
            )
        })
        .collect();
    let results: Vec<ToolPathResult> = common::devices(&robot)
        .iter()
        .map(|d| follow(d, World::default(), &paths))
        .collect();
    for other in &results[1..] {
        for i in 0..paths.len() {
            assert_eq!(other.get(i), results[0].get(i));
        }
    }
    assert!(results[0].iter().all(|followed| followed.fraction == 1.0));
}

/// A plain path, of one hand with no tool offset or tolerance, is followed by a search of its own;
/// the search for the rest (`ToolPath::also`, `tool_offset`, `tolerance`), which a tool offset of
/// identity sends a plain path to, holds each pose by bands per axis where the plain one holds it
/// by a distance and an angle. The two follow a plain path alike: moves and pours covered whole,
/// the hand within the path's precision of its line and of its turn, a covered path ending turned
/// as far as it asks (each with a milliradian more, as the other tests allow the sampled spline
/// between the points a follower checks), and a path stopped where the other stops it, meeting
/// what the other meets.
#[test]
fn the_general_follower_follows_a_plain_path_as_the_plain_one_does() {
    let robot = common::panda().unwrap();
    let q = robot.default_q();
    let start = robot.ee_pose(q, Hand(0));
    let mut rng = Rng::new(5);
    let mut direction = || Vec3::new(rng.normal(), rng.normal(), rng.normal()).normalize();
    let mut ends: Vec<Pose> = (0..16)
        .map(|_| Pose::new(start.position + direction() * 0.1, start.rotation))
        .collect();
    let pours = (0..16).map(|_| {
        let turn = Quat::from_axis_angle(direction(), 0.5);
        Pose::new(start.position + direction() * 0.003, turn * start.rotation)
    });
    ends.extend(pours);
    ends.push(Pose::new(start.position - 0.2 * Vec3::Z, start.rotation));
    let mut plain: Vec<ToolPath> = ends.iter().map(|&end| path(&robot, vec![end])).collect();
    // The last runs into a slab across the hand's way down, in a world of its own.
    plain.last_mut().unwrap().world = WorldId(1);
    let general: Vec<ToolPath> = plain
        .iter()
        .map(|p| ToolPath {
            tool_offset: Some(Pose::IDENTITY),
            ..p.clone()
        })
        .collect();
    let slab = Obstacle::cuboid(start.position - 0.12 * Vec3::Z, Vec3::new(0.15, 0.15, 0.01));
    let scenes = [World::default(), World::new(vec![slab])];
    let o = ToolPathOptions::default();
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&scenes).unwrap();
        let by_plain = batchplan::follow(&device, &worlds, &plain, &o).unwrap();
        let by_general = batchplan::follow(&device, &worlds, &general, &o).unwrap();
        for result in [&by_plain, &by_general] {
            let slabbed = ends.len() - 1;
            assert!(
                result.iter().take(slabbed).all(|f| f.fraction == 1.0),
                "{name}: {:?}",
                result.iter().map(|f| &f.stopped).collect::<Vec<_>>()
            );
            assert!(
                matches!(
                    result.get(slabbed).stopped,
                    Some(ToolPathStop::Collision { .. })
                ),
                "{name}: the slab stops the way down: {:?}",
                result.get(slabbed).stopped
            );
            for (end, followed) in ends.iter().zip(result.iter()) {
                let fraction = followed.fraction;
                let poses = hand_poses(&robot, &followed.path);
                for pose in &poses {
                    let off = off_segment(pose.position, start.position, end.position);
                    assert!(off <= o.precision + 1e-4, "{name}: {off} m off the line");
                    let off = off_turn(pose.rotation, start.rotation, end.rotation);
                    assert!(
                        off <= o.rotation_precision + 1e-3,
                        "{name}: {off} rad off the turn"
                    );
                }
                let short = poses.last().unwrap().rotation.angle_between(end.rotation);
                assert!(
                    fraction < 1.0 || short <= o.rotation_precision + 1e-3,
                    "{name}: a covered path ends {short} rad short of its turn"
                );
            }
        }
        // Both cover the path's poses a step at a time, so each stops at the same one, exactly.
        // Each reaches it by its own IK, whose configurations differ in their last bits (their
        // control points do), so what the slab's stop meets is compared by name, sorted so that a
        // near tie cannot swap two, and its distance to a tenth of a millimeter.
        let fractions =
            |result: &ToolPathResult| result.iter().map(|f| f.fraction).collect::<Vec<_>>();
        assert_eq!(fractions(&by_plain), fractions(&by_general), "{name}");
        let met = |result: &ToolPathResult| {
            let stopped = result.get(ends.len() - 1).stopped.as_ref();
            let mut met: Vec<(String, f32)> = common::collided(stopped)
                .iter()
                .map(|c| (named(c), c.distance()))
                .collect();
            met.sort_by(|a, b| a.0.cmp(&b.0));
            met
        };
        let (by_plain, by_general) = (met(&by_plain), met(&by_general));
        assert!(
            !by_plain.is_empty(),
            "{name}: the slab's stop meets nothing"
        );
        assert_eq!(by_plain.len(), by_general.len(), "{name}");
        let pairs = by_plain.iter().zip(&by_general);
        for ((plain, at), (general, by)) in pairs {
            assert_eq!(plain, general, "{name}");
            assert!(
                (at - by).abs() <= 1e-4,
                "{name}: {plain} at {at} m and {by} m"
            );
        }
    }
}

#[test]
fn paths_that_do_not_move_the_hand_are_covered() {
    let robot = common::panda().unwrap();
    let start = robot.ee_pose(robot.default_q(), Hand(0));
    let device = Device::cpu(&robot).unwrap();
    let result = follow(&device, World::default(), &[path(&robot, vec![start])]);
    assert_eq!(result.get(0).fraction, 1.0);
    assert_eq!(result.get(0).stopped, None);
    assert!(result.get(0).path.is_empty());
}

#[test]
fn a_start_that_collides_stops_a_path_that_does_not_move_the_hand() {
    // The hand in an obstacle, or a ball it holds 20 cm past it in one the bare hand clears; a
    // path that does not move the hand, which has no step whose check would see the start.
    let robot = common::panda().unwrap();
    let hand = robot.ee_pose(robot.default_q(), Hand(0));
    let out = Pose::new(Vec3::new(0.0, 0.0, 0.2), Quat::IDENTITY);
    let ball = Held {
        hand: Hand(0),
        object: Obstacle::sphere(Vec3::ZERO, 0.03),
        grasp: out.inverse(),
        also: vec![],
        touch_links: vec![],
        locked: Default::default(),
        spheres: Default::default(),
        parts: vec![],
        carries: vec![],
        payload: None,
    };
    let scenes = [
        (None, Obstacle::sphere(hand.position, 0.05)),
        (
            Some(ball),
            Obstacle::sphere(hand.mul_pose(out).position, 0.02),
        ),
    ];
    for device in common::devices(&robot) {
        let name = device.name();
        for (holding, obstacle) in &scenes {
            let path = ToolPath {
                holding: holding.clone(),
                ..path(&robot, vec![hand])
            };
            let world = World::new(vec![obstacle.clone()]);
            let result = follow(&device, world.clone(), std::slice::from_ref(&path));
            let what = format!("{name}, holding {}", holding.is_some());
            assert_eq!(result.get(0).fraction, 0.0, "{what}");
            assert!(
                matches!(result.get(0).stopped, Some(ToolPathStop::Collision { .. })),
                "{what}: {:?}",
                result.get(0).stopped
            );
            assert!(
                !common::collided(result.get(0).stopped.as_ref()).is_empty(),
                "{what}: names what it touches"
            );
            assert!(result.get(0).path.is_empty(), "{what}: no motion");
            // Only the ball collides where it is held.
            let bare = ToolPath {
                holding: None,
                ..path
            };
            let clear = if holding.is_some() {
                world
            } else {
                World::default()
            };
            let free = follow(&device, clear, &[bare]);
            assert_eq!(
                (free.get(0).fraction, free.get(0).stopped.as_ref()),
                (1.0, None),
                "{what}"
            );
        }
    }
}

#[test]
fn motions_keep_the_joint_limits() {
    // Starts near the joints' limits and moves in every direction: joints run into their limits
    // and stay there while the others carry on.
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let device = Device::cpu(&robot).unwrap();
    let mut rng = Rng::new(9);
    let paths: Vec<ToolPath> = (0..400)
        .map(|_| {
            let start: Vec<f32> = (0..n)
                .map(|j| {
                    let (lo, hi) = (robot.lower()[j], robot.upper()[j]);
                    let near = (hi - lo) * rng.range(0.0, 0.08);
                    if rng.uniform() < 0.5 {
                        lo + near
                    } else {
                        hi - near
                    }
                })
                .collect();
            let hand = robot.ee_pose(&start, Hand(0));
            let direction = Vec3::new(rng.normal(), rng.normal(), rng.normal()).normalize();
            ToolPath {
                start,
                ..path(
                    &robot,
                    vec![Pose::new(hand.position + direction * 0.15, hand.rotation)],
                )
            }
        })
        .collect();
    let result = follow(&device, World::default(), &paths);
    let moved: Vec<&Vec<f32>> = result
        .iter()
        .map(|followed| &followed.path)
        .filter(|p| !p.is_empty())
        .collect();
    assert!(moved.len() > 100, "only {} motions", moved.len());
    for control_points in moved {
        Trajectory::try_new(&robot, control_points, 1.0)
            .unwrap()
            .check(&robot)
            .unwrap();
    }
}

/// A Panda's start leaning back on the shoulder (joint 1), and the way back and down from it that
/// takes the shoulder to its lower limit.
const LEANING_BACK: [f32; 7] = [
    -0.042_613_793,
    -1.487_046_8,
    0.234_709_05,
    -2.547_146,
    -0.911_143_36,
    1.906_407_4,
    0.970_041_8,
];
const BACK_AND_DOWN: Vec3 = Vec3::new(-0.9306, -0.2827, -0.2324);

#[test]
fn a_joint_at_its_limit_holds_there_while_the_others_carry_the_hand_on() {
    // 20 cm back and down from a start leaning back on the shoulder (joint 1): the line takes it
    // to its lower limit, past which the other joints keep the hand on the line.
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let start = LEANING_BACK.to_vec();
    let hand = robot.ee_pose(&start, Hand(0));
    let end = Pose::new(
        hand.position + 0.2 * BACK_AND_DOWN.normalize(),
        hand.rotation,
    );
    let o = ToolPathOptions::default();
    for device in common::devices(&robot) {
        let name = device.name();
        let line = ToolPath {
            start: start.clone(),
            ..path(&robot, vec![end])
        };
        let result = follow(&device, World::default(), &[line]);
        assert_eq!(
            result.get(0).fraction,
            1.0,
            "{name}: {:?}",
            result.get(0).stopped
        );
        let control = &result.get(0).path;
        let shoulder = control.chunks(n).map(|q| q[1]);
        let lowest = shoulder.fold(f32::INFINITY, f32::min);
        assert!(
            lowest - robot.lower()[1] < 1e-4,
            "{name}: the shoulder gets to {lowest}, not to its limit"
        );
        Trajectory::try_new(&robot, control, 1.0)
            .unwrap()
            .check(&robot)
            .unwrap();
        for pose in hand_poses(&robot, control) {
            let off = off_segment(pose.position, hand.position, end.position);
            assert!(off <= o.precision + 1e-4, "{name}: {off} m off the line");
        }
    }
}

#[test]
fn turning_while_moving_a_little_keeps_the_precision_without_stopping() {
    // Pours: up to a radian of turn about any axis while the hand moves half a millimetre to six,
    // from configurations around the default.
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let o = ToolPathOptions::default();
    let device = Device::cpu(&robot).unwrap();
    let mut rng = Rng::new(4);
    let paths: Vec<ToolPath> = (0..200)
        .map(|_| {
            let start: Vec<f32> = robot
                .default_q()
                .iter()
                .enumerate()
                .map(|(j, &v)| (v + 0.4 * rng.normal()).clamp(robot.lower()[j], robot.upper()[j]))
                .collect();
            let hand = robot.ee_pose(&start, Hand(0));
            let random = |rng: &mut Rng| Vec3::new(rng.normal(), rng.normal(), rng.normal());
            let axis = random(&mut rng).normalize();
            let shift = random(&mut rng).normalize() * rng.range(0.0005, 0.006);
            let turn = Quat::from_axis_angle(axis, rng.range(0.2, 1.0));
            ToolPath {
                start,
                ..path(
                    &robot,
                    vec![Pose::new(hand.position + shift, turn * hand.rotation)],
                )
            }
        })
        .collect();
    let result = follow(&device, World::default(), &paths);
    let covered: Vec<usize> = (0..paths.len())
        .filter(|&i| result.get(i).fraction == 1.0)
        .collect();
    assert!(covered.len() > 100, "only {} pours covered", covered.len());
    // Each motion rests at its two ends; a stop on the way rests a third time. A joint that
    // arrives at its limit and stays makes the spline rest there by design, whatever the steps
    // that took it there, so every pour that touches a limit is left out.
    let at_limit = |q: &[f32]| {
        (0..n).any(|j| q[j] - robot.lower()[j] < 1e-4 || robot.upper()[j] - q[j] < 1e-4)
    };
    let (mut stops, mut free) = (0, 0);
    for &i in &covered {
        let control: Vec<&[f32]> = result.get(i).path.chunks(n).collect();
        if control.iter().any(|q| at_limit(q)) {
            continue;
        }
        free += 1;
        let rests = control
            .windows(3)
            .filter(|w| w[0] == w[1] && w[1] == w[2])
            .count();
        stops += rests - 2;
    }
    assert!(free > 100, "only {free} pours keep off the limits");
    assert!(
        stops <= free / 50,
        "{stops} stops on the way in {free} pours"
    );
    for &i in covered.iter().take(20) {
        let (from, to) = (
            robot.ee_pose(&paths[i].start, Hand(0)),
            paths[i].waypoints[0],
        );
        for pose in hand_poses(&robot, &result.get(i).path) {
            let off = off_segment(pose.position, from.position, to.position);
            assert!(off <= o.precision + 1e-4, "pour {i}: {off} m off the line");
        }
    }
}

/// Joints held stay where the start has them, to the bit, along the whole motion, and the hand
/// follows its path with the joints left; where those cannot keep it on the path, the motion
/// stops there.
#[test]
fn held_joints_stay_where_they_start() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    // The base turned to a value a solve would round, unlike `default_q`'s 0.
    let mut at = robot.default_q().to_vec();
    at[0] = 0.4;
    let start = robot.ee_pose(&at, Hand(0));
    let across = Pose::new(start.position + Vec3::new(0.0, 0.1, 0.0), start.rotation);
    let along = |hold: Vec<usize>| ToolPath {
        start: at.clone(),
        hold,
        ..path(&robot, vec![across])
    };
    let o = ToolPathOptions::default();
    let largest_turn = |control_points: &[f32], joints: &[usize]| {
        let turns = control_points.chunks(n).flat_map(|q| {
            joints
                .iter()
                .map(|&j| (q[j] - at[j]).abs())
                .collect::<Vec<_>>()
        });
        turns.fold(0.0, f32::max)
    };
    for device in common::devices(&robot) {
        let name = device.name();
        // Free, the base turns for a move across.
        let free = follow(&device, World::default(), &[along(vec![])]);
        assert_eq!(
            free.get(0).fraction,
            1.0,
            "{name}: {:?}",
            free.get(0).stopped
        );
        let turn = largest_turn(&free.get(0).path, &[0]);
        assert!(turn > 0.01, "{name}: free, the base turns {turn} rad");
        let result = follow(&device, World::default(), &[along(vec![0])]);
        assert_eq!(
            result.get(0).fraction,
            1.0,
            "{name}: {:?}",
            result.get(0).stopped
        );
        assert_eq!(
            largest_turn(&result.get(0).path, &[0]),
            0.0,
            "{name}: the base turns"
        );
        for pose in hand_poses(&robot, &result.get(0).path) {
            let off = off_segment(pose.position, start.position, across.position);
            assert!(off <= o.precision + 1e-4, "{name}: {off} m off the line");
        }
        // The wrist alone cannot keep the hand's pose along the line.
        let result = follow(&device, World::default(), &[along(vec![0, 1, 2, 3])]);
        assert!(
            result.get(0).fraction < 0.1
                && matches!(
                    result.get(0).stopped,
                    Some(ToolPathStop::Unreachable { .. })
                ),
            "{name}: {} of the way, {:?}",
            result.get(0).fraction,
            result.get(0).stopped
        );
        let turn = largest_turn(&result.get(0).path, &[0, 1, 2, 3]);
        assert_eq!(turn, 0.0, "{name}: a held joint turns");
    }
}

#[test]
fn malformed_paths_are_input_errors() {
    let robot = common::panda().unwrap();
    let start = robot.ee_pose(robot.default_q(), Hand(0));
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let good = path(&robot, vec![start]);
    let o = ToolPathOptions::default();
    let cases = [
        (
            ToolPath {
                hand: Hand(3),
                ..good.clone()
            },
            o.clone(),
            "hand 3",
        ),
        (
            ToolPath {
                start: vec![0.0; 3],
                ..good.clone()
            },
            o.clone(),
            "a start of 3",
        ),
        (
            ToolPath {
                world: WorldId(2),
                ..good.clone()
            },
            o.clone(),
            "world 2",
        ),
        (
            ToolPath {
                waypoints: vec![],
                ..good.clone()
            },
            o.clone(),
            "no waypoints",
        ),
        (
            ToolPath {
                hold: vec![2, 7],
                ..good.clone()
            },
            o.clone(),
            "holds joint 7 of a robot with 7",
        ),
        (
            ToolPath {
                start: robot.upper().iter().map(|v| v + 0.1).collect(),
                ..good.clone()
            },
            o.clone(),
            "leaves the joint limits",
        ),
        (
            good.clone(),
            ToolPathOptions {
                resolution: f32::INFINITY,
                ..o.clone()
            },
            "resolution",
        ),
        (
            good.clone(),
            ToolPathOptions {
                resolution: 1e-30,
                ..o.clone()
            },
            "resolution",
        ),
        (
            good.clone(),
            ToolPathOptions {
                step: f32::INFINITY,
                ..o.clone()
            },
            "steps",
        ),
        (
            good.clone(),
            ToolPathOptions {
                step: 1e-30,
                ..o.clone()
            },
            "steps",
        ),
        (
            good.clone(),
            ToolPathOptions {
                rotation_step: 1e-9,
                ..o.clone()
            },
            "steps",
        ),
        (
            good,
            ToolPathOptions {
                precision: 0.0,
                ..o
            },
            "positive",
        ),
    ];
    for (bad, options, says) in cases {
        let err = batchplan::follow(&device, &worlds, &[bad], &options).unwrap_err();
        assert!(
            matches!(&err, Error::Input(m) if m.contains(says)),
            "{err:?}"
        );
    }
}

#[test]
fn simultaneous_multi_hand_follow_tracks_both_arms_and_checks_self_collision() {
    let robot = common::two_pandas().unwrap();
    let start = robot.default_q().to_vec();
    let left0 = robot.ee_pose(&start, Hand(0));
    let right0 = robot.ee_pose(&start, Hand(1));
    // Synchronized independent cloth-pull / box-flap strokes: left moves (+x, +y, -z) while right
    // moves (+x, -y, +z) in lockstep over two waypoints.
    let left_w1 = Pose::new(
        left0.position + Vec3::new(0.05, 0.04, -0.04),
        left0.rotation,
    );
    let left_w2 = Pose::new(
        left0.position + Vec3::new(0.08, 0.06, -0.06),
        left0.rotation,
    );
    let right_w1 = Pose::new(
        right0.position + Vec3::new(0.05, -0.04, 0.04),
        right0.rotation,
    );
    let right_w2 = Pose::new(
        right0.position + Vec3::new(0.08, -0.06, 0.06),
        right0.rotation,
    );
    let dual = ToolPath {
        also: vec![HandPath::new(Hand(1), vec![right_w1, right_w2])],
        ..ToolPath::new(start.clone(), Hand(0), vec![left_w1, left_w2])
    };
    let o = ToolPathOptions::default();
    for d in common::devices(&robot) {
        let worlds = d.upload(&[World::default()]).unwrap();
        let res = batchplan::follow(&d, &worlds, std::slice::from_ref(&dual), &o).unwrap();
        assert_eq!(
            res.get(0).fraction,
            1.0,
            "{}: {:?}",
            d.name(),
            res.get(0).stopped
        );
        assert!(res.get(0).stopped.is_none());
        let cp = &res.get(0).path;
        let traj = Trajectory::try_new(&robot, cp, 1.0).unwrap();
        let samples = traj.sample(250.0).unwrap();
        let n = robot.dof();
        let qs: Vec<&[f32]> = samples.positions.chunks(n).collect();
        // End configuration reaches BOTH hands' final waypoints simultaneously.
        let end = qs.last().unwrap();
        let end_l = robot.ee_pose(end, Hand(0));
        let end_r = robot.ee_pose(end, Hand(1));
        assert!(
            end_l.position.distance(left_w2.position) < o.precision,
            "{}: left end off by {}",
            d.name(),
            end_l.position.distance(left_w2.position)
        );
        assert!(
            end_r.position.distance(right_w2.position) < o.precision,
            "{}: right end off by {}",
            d.name(),
            end_r.position.distance(right_w2.position)
        );
        // Every sample along the synchronized trajectory is self-collision-free.
        let world_ids = vec![WorldId(0); qs.len()];
        let eval = d
            .evaluate(
                &worlds,
                &world_ids,
                &samples.positions,
                &CollisionWeights::NONE,
            )
            .unwrap();
        assert!(
            eval.self_clearance.iter().all(|&c| c >= -1e-6),
            "{}: dual follow self-collided",
            d.name()
        );

        // Now drive BOTH hands toward the exact same point in the middle: must stop on self-collision!
        let mid = left0.position.lerp(right0.position, 0.5);
        let collide_path = ToolPath {
            also: vec![HandPath::new(
                Hand(1),
                vec![Pose::new(mid, right0.rotation)],
            )],
            ..ToolPath::new(start.clone(), Hand(0), vec![Pose::new(mid, left0.rotation)])
        };
        let hit = batchplan::follow(&d, &worlds, &[collide_path], &o).unwrap();
        assert!(
            hit.get(0).fraction < 1.0
                && matches!(hit.get(0).stopped, Some(ToolPathStop::Collision { .. })),
            "{}: crossing hands should collide: {:?} ({})",
            d.name(),
            hit.get(0).stopped,
            hit.get(0).fraction
        );
        assert!(
            common::collided(hit.get(0).stopped.as_ref())
                .iter()
                .any(|c| matches!(c, Contact::SelfCollision { .. })),
            "{}: expected SelfCollision contact, got {:?}",
            d.name(),
            hit.get(0).stopped
        );
    }
}

#[test]
fn tool_offset_and_for_held_targets_in_follow_plan_and_ik() {
    let robot = common::panda().unwrap();
    let start = robot.default_q().to_vec();
    let mug = Obstacle::cylinder(Vec3::ZERO, 0.035, 0.05);
    // Hand grasps mug at +3.5 cm in X (side handle), mug spout is at -4 cm in X, +4 cm in Z.
    let grasp = Pose::new(Vec3::new(0.035, 0.0, 0.0), Quat::from_rotation_x(0.2));
    let held = Held {
        hand: Hand(0),
        object: mug,
        parts: vec![],
        grasp,
        also: vec![],
        touch_links: vec![],
        locked: Default::default(),
        spheres: Default::default(),
        carries: vec![],
        payload: None,
    };
    let spout_in_mug = Pose::new(Vec3::new(-0.04, 0.0, 0.04), Quat::IDENTITY);
    let spout_offset = held.offset_in_hand(spout_in_mug);
    let spout_start = robot.ee_pose(&start, Hand(0)).mul_pose(spout_offset);
    // Pivot 40 degrees about the spout while keeping the spout's position fixed!
    let pour_end = Pose::new(
        spout_start.position,
        Quat::from_rotation_x(40f32.to_radians()) * spout_start.rotation,
    );
    let follow_path =
        ToolPath::for_held_offset(start.clone(), held.clone(), spout_in_mug, vec![pour_end]);
    let o = ToolPathOptions::default();
    for d in common::devices(&robot) {
        let worlds = d.upload(&[World::default()]).unwrap();
        let res = batchplan::follow(&d, &worlds, std::slice::from_ref(&follow_path), &o).unwrap();
        assert_eq!(
            res.get(0).fraction,
            1.0,
            "{}: {:?}",
            d.name(),
            res.get(0).stopped
        );
        let traj = Trajectory::try_new(&robot, &res.get(0).path, 1.0).unwrap();
        let samples = traj.sample(200.0).unwrap();
        let mut max_spout_drift = 0.0f32;
        let mut max_hand_arc = 0.0f32;
        let hand_start = robot.ee_pose(&start, Hand(0)).position;
        for q in samples.positions.chunks(robot.dof()) {
            let hand_pose = robot.ee_pose(q, Hand(0));
            let spout_pose = hand_pose.mul_pose(spout_offset);
            max_spout_drift =
                max_spout_drift.max(spout_pose.position.distance(spout_start.position));
            max_hand_arc = max_hand_arc.max(hand_pose.position.distance(hand_start));
        }
        // Spout stayed fixed within precision while the hand swung in an arc of several cm!
        assert!(
            max_spout_drift <= o.precision + 1e-4,
            "{}: spout drifted {max_spout_drift} m",
            d.name()
        );
        assert!(
            max_hand_arc > 0.03,
            "{}: hand should arc around the spout, moved only {max_hand_arc} m",
            d.name()
        );

        // `IkProblem::for_held_offset` and `PlanProblem::for_held_offset` target the spout directly.
        let target_spout = Pose::new(
            spout_start.position + Vec3::new(0.05, 0.08, -0.05),
            spout_start.rotation,
        );
        let ik_prob = IkProblem::for_held_offset(&robot, held.clone(), spout_in_mug, target_spout);
        let ik = batchplan::solve_ik(&d, &worlds, &[ik_prob], &IkOptions::default()).unwrap();
        let q_ik = ik.get(0).expect("for_held_offset IK solves").best();
        let reached_spout = held.object_pose(&robot, q_ik).mul_pose(spout_in_mug);
        assert!(
            reached_spout.position.distance(target_spout.position)
                < IkOptions::default().position_tolerance,
            "{}: IK spout error {}",
            d.name(),
            reached_spout.position.distance(target_spout.position)
        );
        assert!(
            reached_spout.rotation.angle_between(target_spout.rotation) < 0.02,
            "{}: IK spout rot error {}",
            d.name(),
            reached_spout.rotation.angle_between(target_spout.rotation)
        );

        let plan_prob = PlanProblem::for_held_offset(
            &robot,
            start.clone(),
            held.clone(),
            spout_in_mug,
            target_spout,
        );
        let planned = batchplan::plan(&d, &worlds, &[plan_prob], &PlanOptions::default()).unwrap();
        let path_cp = planned.get(0).expect("for_held_offset plan solves").path;
        let end_q = &path_cp[path_cp.len() - robot.dof()..];
        let plan_spout = held.object_pose(&robot, end_q).mul_pose(spout_in_mug);
        assert!(
            plan_spout.position.distance(target_spout.position) < 2e-3,
            "{}: plan spout error {}",
            d.name(),
            plan_spout.position.distance(target_spout.position)
        );
    }
}

#[test]
fn partial_dof_pose_tolerance_completes_descent_at_wrist_limit() {
    let robot = common::panda().unwrap();
    // Place the Panda with its wrist joint (joint 6) pinned right at its upper limit, and demand
    // a downward descent while spinning 60 deg about tool Z: full 6-DoF follow must fail as
    // Unreachable (joint 6 cannot spin further), while `PoseTolerance::axis_aligned` succeeds 100%,
    // keeping position within 1 mm and tool Z axis aligned within 0.01 rad!
    let mut start = robot.default_q().to_vec();
    start[6] = robot.upper()[6] - 0.01;
    let hand0 = robot.ee_pose(&start, Hand(0));
    // Spin about tool Z in the direction that drives joint 6 past its limit (try both signs to
    // guarantee we hit the limit cleanly, holding joints 0..4? No, spin by 120 deg about tool Z
    // while holding joint 4 so wrist spin must come from joint 6!).
    let spin_dir = Quat::from_rotation_z(1.8);
    let target = Pose::new(
        hand0.position - Vec3::new(0.0, 0.0, 0.12),
        hand0.rotation * spin_dir,
    );
    let hold = vec![4];
    let strict = ToolPath {
        hold: hold.clone(),
        ..ToolPath::new(start.clone(), Hand(0), vec![target])
    };
    let axis_only = ToolPath {
        hold: hold.clone(),
        tolerance: Some(PoseTolerance::axis_aligned(0.001, 0.01)),
        ..ToolPath::new(start.clone(), Hand(0), vec![target])
    };
    let pos_only = ToolPath {
        hold,
        tolerance: Some(PoseTolerance::position_only(0.001)),
        ..ToolPath::new(start.clone(), Hand(0), vec![target])
    };
    let o = ToolPathOptions::default();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let res = batchplan::follow(&device, &worlds, &[strict, axis_only, pos_only], &o).unwrap();
    // Strict 6-DoF fails short of the goal due to the wrist limit.
    assert!(
        res.get(0).fraction < 1.0 && res.get(0).stopped.is_some(),
        "strict 6-DoF should stop at wrist limit, got fraction {}",
        res.get(0).fraction
    );
    // Axis-aligned (position + Z axis, free spin about Z) completes 100%!
    assert_eq!(
        res.get(1).fraction,
        1.0,
        "axis_aligned stopped: {:?}",
        res.get(1).stopped
    );
    let traj = Trajectory::try_new(&robot, &res.get(1).path, 1.0).unwrap();
    let samples = traj.sample(200.0).unwrap();
    let target_z = target.rotation * Vec3::Z;
    for q in samples.positions.chunks(robot.dof()) {
        let p = robot.ee_pose(q, Hand(0));
        // Position stays on the vertical line within 1 mm.
        let xy_err = (p.position.x - hand0.position.x).hypot(p.position.y - hand0.position.y);
        assert!(xy_err <= 0.0015, "xy stray {xy_err} m");
        // Tool Z axis stays aligned within 0.01 rad throughout.
        let tilt = (p.rotation * Vec3::Z).angle_between(target_z);
        assert!(tilt <= 0.012, "Z axis tilt {tilt} rad");
    }
    let end_q = &samples.positions[samples.positions.len() - robot.dof()..];
    assert!(
        robot
            .ee_pose(end_q, Hand(0))
            .position
            .distance(target.position)
            <= 0.001,
        "end position error"
    );
    // Position-only also completes 100% and lands within 1 mm.
    assert_eq!(
        res.get(2).fraction,
        1.0,
        "position_only stopped: {:?}",
        res.get(2).stopped
    );
    let end2 = &res.get(2).path[res.get(2).path.len() - robot.dof()..];
    assert!(
        robot
            .ee_pose(end2, Hand(0))
            .position
            .distance(target.position)
            <= 0.001
    );

    // Finite slack on twist (0.4 rad): allows a 0.25 rad twist without moving wrist joint 6.
    let small_twist = Pose::new(
        hand0.position - Vec3::new(0.0, 0.0, 0.08),
        hand0.rotation * Quat::from_rotation_z(0.25),
    );
    let slack = ToolPath {
        hold: vec![4, 6],
        tolerance: Some(PoseTolerance::new(
            Vec3::splat(0.002),
            Vec3::new(0.015, 0.015, 0.4),
        )),
        ..ToolPath::new(start.clone(), Hand(0), vec![small_twist])
    };
    let res_slack = batchplan::follow(&device, &worlds, &[slack], &o).unwrap();
    assert_eq!(
        res_slack.get(0).fraction,
        1.0,
        "finite twist slack should complete: {:?}",
        res_slack.get(0).stopped
    );

    // SingleAxis rotation tolerance (only Z twist constrained; X/Y tilt free) must not miscompute
    // segment projection when waypoint X rotates by 0.8 rad while arm keeps X = 0.
    let single_target = Pose::new(
        hand0.position + Vec3::new(0.05, 0.0, 0.0),
        hand0.rotation * Quat::from_rotation_x(0.8),
    );
    let single_axis = ToolPath {
        tolerance: Some(PoseTolerance::new(
            Vec3::splat(0.002),
            Vec3::new(f32::INFINITY, f32::INFINITY, 0.02),
        )),
        ..ToolPath::new(start.clone(), Hand(0), vec![single_target])
    };
    // World-frame position tolerance with an unconstrained X axis and free rotation.
    let world_pos = ToolPath {
        tolerance: Some(PoseTolerance {
            world_position: true,
            ..PoseTolerance::new(
                Vec3::new(f32::INFINITY, 0.002, 0.002),
                Vec3::splat(f32::INFINITY),
            )
        }),
        ..ToolPath::new(
            start.clone(),
            Hand(0),
            vec![Pose::new(
                hand0.position + Vec3::new(0.0, 0.04, -0.04),
                hand0.rotation,
            )],
        )
    };
    let res_extra = batchplan::follow(&device, &worlds, &[single_axis, world_pos], &o).unwrap();
    assert_eq!(
        res_extra.get(0).fraction,
        1.0,
        "SingleAxis should complete despite 0.8 rad X rotation: {:?}",
        res_extra.get(0).stopped
    );
    assert_eq!(
        res_extra.get(1).fraction,
        1.0,
        "world_position + infinite X axis should complete: {:?}",
        res_extra.get(1).stopped
    );
    let end_wp = &res_extra.get(1).path[res_extra.get(1).path.len() - robot.dof()..];
    let p_wp = robot.ee_pose(end_wp, Hand(0)).position;
    assert!((p_wp.y - (hand0.position.y + 0.04)).abs() <= 0.0025);
    assert!((p_wp.z - (hand0.position.z - 0.04)).abs() <= 0.0025);

    // Non-unit / zero quaternions in waypoints and `for_held_offset` return Error::Input, never panic.
    let bad_zero = Pose::new(hand0.position, Quat::from_xyzw(0.0, 0.0, 0.0, 0.0));
    let bad_len = Pose::new(hand0.position, Quat::from_xyzw(0.0, 0.0, 0.0, 2.0));
    assert!(matches!(
        batchplan::follow(
            &device,
            &worlds,
            &[ToolPath::new(start.clone(), Hand(0), vec![bad_zero])],
            &o
        ),
        Err(Error::Input(_))
    ));
    let held = Held {
        hand: Hand(0),
        object: Obstacle::cuboid(Vec3::ZERO, Vec3::splat(0.02)),
        parts: vec![],
        grasp: Pose::IDENTITY,
        also: vec![],
        touch_links: vec![],
        locked: Default::default(),
        spheres: Default::default(),
        carries: vec![],
        payload: None,
    };
    let bad_off_tp = ToolPath::for_held_offset(start.clone(), held.clone(), bad_zero, vec![hand0]);
    assert!(matches!(
        batchplan::follow(&device, &worlds, &[bad_off_tp], &o),
        Err(Error::Input(_))
    ));
    let bad_off_ik = IkProblem::for_held_offset(&robot, held.clone(), bad_len, hand0);
    assert!(matches!(
        batchplan::solve_ik(&device, &worlds, &[bad_off_ik], &IkOptions::default()),
        Err(Error::Input(_))
    ));
    let bad_off_plan = PlanProblem::for_held_offset(&robot, start, held, bad_zero, hand0);
    assert!(matches!(
        batchplan::plan(&device, &worlds, &[bad_off_plan], &PlanOptions::default()),
        Err(Error::Input(_))
    ));
}

/// A step's solve holds each axis inside its band that the step would push out, at the band's
/// edge: one it leaves out moves freely under the step for the others, and taken by turns the
/// axes zigzag until the iterations run out, stopping the path short where it can go on. Bands
/// that differ by axis, along the world's axes and along the target's, on moves along a world
/// axis that lie off each of the target's axes, a descent and a sweep, mix the axes so. A swing
/// inside its cone is held within the cone, not within the square about it that a diagonal step
/// leaves: the five-joint SO-101 stops so. Rows are held only while the step has a joint for
/// each, and a held row that would stay inside without holding is let go: a Panda holding two
/// joints under six rows stops in a corner of its bands otherwise. The rows held after one let go
/// are factored again for the step's next solve: left on the factor built with the released row
/// among them, a Panda's path stops little over half way.
#[test]
fn axes_inside_their_bands_are_held_so_banded_paths_go_through() {
    let panda = common::panda().unwrap();
    let so101 = Robot::load(
        common::asset("so101/so101_new_calib.urdf"),
        &RobotOptions::default(),
    )
    .unwrap();
    let o = ToolPathOptions::default();
    let bands = PoseTolerance::new(Vec3::new(0.002, 0.002, 0.001), Vec3::new(0.04, 0.04, 0.03));
    let moves = [
        (
            [-0.245, -0.257, -0.202, -2.827, -0.799, 3.248, -1.745],
            Vec3::new(0.0, 0.0, -0.12),
        ),
        (
            [-1.936, -0.541, 1.799, -2.509, 1.005, 3.105, -2.484],
            Vec3::new(0.0, 0.12, 0.0),
        ),
    ];
    let mut banded = vec![];
    for (from, by) in moves {
        let hand = panda.ee_pose(&from, Hand(0));
        let along = hand.rotation.inverse() * by.normalize();
        assert!(
            along.abs().max_element() < 0.9,
            "the move lies over 25 degrees off each of the target's axes: {along}"
        );
        let to = Pose::new(hand.position + by, hand.rotation);
        for world_position in [true, false] {
            let tolerance = Some(PoseTolerance {
                world_position,
                ..bands
            });
            let path = ToolPath {
                tolerance,
                ..ToolPath::new(from.to_vec(), Hand(0), vec![to])
            };
            banded.push((&panda, path));
        }
    }
    let cone = PoseTolerance::new(Vec3::new(0.003, 0.003, 0.002), Vec3::new(0.05, 0.05, 0.4));
    let swing = [
        Pose::new(
            Vec3::new(0.27649722, -0.015223898, 0.36383066),
            Quat::from_xyzw(0.053208522, -0.64260316, 0.6857054, 0.33769545),
        ),
        Pose::new(
            Vec3::new(0.27699515, -0.0018150527, 0.38436186),
            Quat::from_xyzw(0.05644867, -0.61940736, 0.6952923, 0.36016208),
        ),
    ];
    let z = swing[1].rotation.inverse() * (swing[0].rotation * Vec3::Z);
    let along = Vec3::new(-z.y, z.x, 0.0).normalize();
    assert!(
        along.abs().max_element() < 0.9,
        "the turn between the waypoints swings the hand over 25 degrees off each of the target's \
         swing axes: {along}"
    );
    for world_position in [true, false] {
        let tolerance = Some(PoseTolerance {
            world_position,
            ..cone
        });
        let start = [
            0.23033822,
            -0.089003384,
            -0.24334085,
            -0.3843159,
            0.31023955,
            0.284401,
        ];
        let path = ToolPath {
            tolerance,
            ..ToolPath::new(start.to_vec(), Hand(0), swing.to_vec())
        };
        banded.push((&so101, path));
    }
    let start = [
        -0.46605116,
        -0.7980763,
        0.10039818,
        -1.9484148,
        0.23914212,
        1.514233,
        0.7335121,
    ];
    let waypoints = vec![
        Pose::new(
            Vec3::new(0.3226402, -0.051988307, 0.66151),
            Quat::from_xyzw(0.97592723, -0.12663192, 0.16998217, -0.0513466),
        ),
        Pose::new(
            Vec3::new(0.30585033, -0.0371929, 0.675101),
            Quat::from_xyzw(0.96907884, -0.1250788, 0.20333824, -0.06241112),
        ),
    ];
    let tolerance = PoseTolerance::new(Vec3::new(0.005, 0.005, 0.002), Vec3::new(0.06, 0.06, 0.05));
    let held = ToolPath {
        tolerance: Some(PoseTolerance {
            world_position: true,
            ..tolerance
        }),
        hold: vec![0, 3],
        ..ToolPath::new(start.to_vec(), Hand(0), waypoints)
    };
    banded.push((&panda, held));
    let start = [
        -0.39998668,
        -1.7128,
        -0.22971076,
        -2.5569847,
        -0.52440745,
        1.2096099,
        1.0694864,
    ];
    let to = Pose::new(
        Vec3::new(-0.00089274533, -0.15616228, 0.53091025),
        Quat::from_xyzw(0.8786876, -0.43613163, 0.16123535, 0.10816884),
    );
    let tolerance = PoseTolerance::new(Vec3::new(0.004, 0.004, 0.003), Vec3::new(0.08, 0.08, 0.04));
    let held = ToolPath {
        tolerance: Some(tolerance),
        hold: vec![2, 4],
        ..ToolPath::new(start.to_vec(), Hand(0), vec![to])
    };
    banded.push((&panda, held));
    let start = [
        -1.621299,
        -0.60614914,
        2.0236855,
        -2.3549554,
        -0.12139634,
        3.218826,
        -1.4054655,
    ];
    let to = Pose::new(
        Vec3::new(0.5033548, 0.18752229, 0.21612167),
        Quat::from_xyzw(0.08462396, 0.9257511, -0.03354895, 0.36701244),
    );
    let let_go = ToolPath {
        tolerance: Some(PoseTolerance {
            world_position: true,
            ..tolerance
        }),
        ..ToolPath::new(start.to_vec(), Hand(0), vec![to])
    };
    banded.push((&panda, let_go));
    for (i, (robot, path)) in banded.iter().enumerate() {
        let device = Device::cpu(robot).unwrap();
        let worlds = device.upload(&[World::default()]).unwrap();
        let res = batchplan::follow(&device, &worlds, std::slice::from_ref(path), &o).unwrap();
        assert!(
            res.get(0).stopped.is_none(),
            "banded path {i} stopped: {:?}",
            res.get(0).stopped
        );
        assert_eq!(res.get(0).fraction, 1.0, "banded path {i} went all the way");
        let end = robot.ee_pose(
            &res.get(0).path[res.get(0).path.len() - robot.dof()..],
            Hand(0),
        );
        let to = *path.waypoints.last().unwrap();
        let tol = path.tolerance.unwrap();
        let off = to.position - end.position;
        let off = if tol.world_position {
            off
        } else {
            to.rotation.inverse() * off
        };
        let turn = end.rotation.inverse() * to.rotation;
        let turn = if turn.w < 0.0 { -turn } else { turn }.to_scaled_axis();
        for a in 0..3 {
            assert!(
                off[a].abs() <= tol.position[a] && turn[a].abs() <= tol.rotation[a],
                "banded path {i} ends within its bands along axis {a}: {off} m, {turn} rad"
            );
        }
    }
}

#[test]
fn coupled_shared_torso_multi_hand_follow_tracks_both_hands() {
    // Two 3-DoF planar-ish arms mounted on a shared revolute torso joint (`coupled == true`).
    let urdf = r#"<robot name="torso_dual">
      <link name="base"/>
      <link name="torso"><collision><origin xyz="0 0 0.25"/><geometry><box size="0.1 0.2 0.5"/></geometry></collision></link>
      <joint name="torso_yaw" type="revolute">
        <parent link="base"/><child link="torso"/><origin xyz="0 0 0"/>
        <axis xyz="0 0 1"/><limit lower="-1.5" upper="1.5" velocity="2" effort="10"/>
      </joint>
      <link name="l1"><collision><origin xyz="0.15 0 0"/><geometry><box size="0.3 0.04 0.04"/></geometry></collision></link>
      <link name="l2"><collision><origin xyz="0.15 0 0"/><geometry><box size="0.3 0.04 0.04"/></geometry></collision></link>
      <link name="l3"><collision><origin xyz="0.1 0 0"/><geometry><box size="0.2 0.04 0.04"/></geometry></collision></link>
      <link name="l_ee"/>
      <joint name="lj1" type="revolute"><parent link="torso"/><child link="l1"/><origin xyz="0 0.15 0.45"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5" velocity="2" effort="10"/></joint>
      <joint name="lj2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="0.3 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="2" effort="10"/></joint>
      <joint name="lj3" type="revolute"><parent link="l2"/><child link="l3"/><origin xyz="0.3 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="2" effort="10"/></joint>
      <joint name="l_tip" type="fixed"><parent link="l3"/><child link="l_ee"/><origin xyz="0.2 0 0"/></joint>
      <link name="r1"><collision><origin xyz="0.15 0 0"/><geometry><box size="0.3 0.04 0.04"/></geometry></collision></link>
      <link name="r2"><collision><origin xyz="0.15 0 0"/><geometry><box size="0.3 0.04 0.04"/></geometry></collision></link>
      <link name="r3"><collision><origin xyz="0.1 0 0"/><geometry><box size="0.2 0.04 0.04"/></geometry></collision></link>
      <link name="r_ee"/>
      <joint name="rj1" type="revolute"><parent link="torso"/><child link="r1"/><origin xyz="0 -0.15 0.45"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5" velocity="2" effort="10"/></joint>
      <joint name="rj2" type="revolute"><parent link="r1"/><child link="r2"/><origin xyz="0.3 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="2" effort="10"/></joint>
      <joint name="rj3" type="revolute"><parent link="r2"/><child link="r3"/><origin xyz="0.3 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="2" effort="10"/></joint>
      <joint name="r_tip" type="fixed"><parent link="r3"/><child link="r_ee"/><origin xyz="0.2 0 0"/></joint>
    </robot>"#;
    let robot = Robot::from_urdf(
        urdf,
        &RobotOptions {
            ee_links: vec!["l_ee".into(), "r_ee".into()],
            ..Default::default()
        },
    )
    .unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::new(vec![])]).unwrap();
    let mut start = vec![0.0; robot.dof()];
    // Non-singular bent elbows.
    for (j, name) in robot.joint_names().iter().enumerate() {
        if *name == "lj1" {
            start[j] = 0.4;
        } else if *name == "lj2" {
            start[j] = 0.5;
        } else if *name == "lj3" {
            start[j] = -0.9;
        } else if *name == "rj1" {
            start[j] = -0.4;
        } else if *name == "rj2" {
            start[j] = 0.5;
        } else if *name == "rj3" {
            start[j] = -0.9;
        }
    }
    let l0 = robot.ee_pose(&start, Hand(0));
    let r0 = robot.ee_pose(&start, Hand(1));
    let l1 = Pose::new(l0.position + Vec3::new(-0.04, 0.03, 0.03), l0.rotation);
    let r1 = Pose::new(r0.position + Vec3::new(-0.04, -0.03, -0.03), r0.rotation);
    let tp = ToolPath {
        tolerance: Some(PoseTolerance::position_only(0.002)),
        also: vec![HandPath {
            tolerance: Some(PoseTolerance::position_only(0.002)),
            ..HandPath::new(Hand(1), vec![r1])
        }],
        ..ToolPath::new(start, Hand(0), vec![l1])
    };
    let res = batchplan::follow(&device, &worlds, &[tp], &ToolPathOptions::default()).unwrap();
    assert_eq!(
        res.get(0).fraction,
        1.0,
        "coupled follow stopped: {:?}",
        res.get(0).stopped
    );
    let end = &res.get(0).path[res.get(0).path.len() - robot.dof()..];
    assert!(robot.ee_pose(end, Hand(0)).position.distance(l1.position) <= 0.0025);
    assert!(robot.ee_pose(end, Hand(1)).position.distance(r1.position) <= 0.0025);
    // A shared joint cannot turn the two aligned tool frames in opposite directions
    // while all joints except that shared one are held.
    let yaw = Quat::from_rotation_z(0.08);
    let mut conflict = ToolPath::new(
        end,
        Hand(0),
        vec![Pose::new(
            l1.position,
            yaw * robot.ee_pose(end, Hand(0)).rotation,
        )],
    );
    conflict.tolerance = Some(PoseTolerance::new(Vec3::INFINITY, Vec3::splat(0.001)));
    conflict.also.push(HandPath {
        tolerance: conflict.tolerance,
        ..HandPath::new(
            Hand(1),
            vec![Pose::new(
                r1.position,
                yaw.inverse() * robot.ee_pose(end, Hand(1)).rotation,
            )],
        )
    });
    conflict.hold = (0..robot.dof())
        .filter(|&j| robot.joint_names()[j] != "torso_yaw")
        .collect();
    let res =
        batchplan::follow(&device, &worlds, &[conflict], &ToolPathOptions::default()).unwrap();
    let Some(ToolPathStop::Unreachable {
        waypoint, hands, ..
    }) = &res.get(0).stopped
    else {
        panic!(
            "expected contradictory rotations to stop the two tracks: {:?}",
            res.get(0).stopped
        );
    };
    assert_eq!(*waypoint, Some(0));
    assert_eq!(hands.len(), 2);
    assert!(
        hands
            .iter()
            .all(|h| !h.converged && h.rotation_error > 0.001),
        "{hands:?}"
    );
}

/// Two arms that share no joint. The left hand 30 cm straight down, past where its joints let it
/// go, and the right 12 cm down, which it goes alone; and the left held still a step down, which
/// it misses with no joint at a limit, and the right 20 cm back and down from a start whose
/// shoulder is at its lower limit, which it goes alone only by the step solved again within the
/// joints' ranges. Each pair stops where the left alone does, and the stop lists the left short
/// and the right converged: the right is solved for the step the left misses, as a step is
/// solved, not measured where it stood when the step began, more than the precision short.
#[test]
fn a_stop_lists_each_hand_that_shares_no_joint_by_its_own_solve() {
    let robot = common::two_pandas().unwrap();
    let joint = |name: String| robot.joint_names().iter().position(|n| *n == name).unwrap();
    let arm = |side: &str| -> Vec<usize> {
        (1..=7)
            .map(|k| joint(format!("{side}_panda_joint{k}")))
            .collect()
    };
    let start = robot.default_q().to_vec();
    let mut leaning = start.clone();
    let right_arm = arm("right");
    for (&j, value) in right_arm.iter().zip(LEANING_BACK) {
        leaning[j] = value;
    }
    leaning[right_arm[1]] = robot.lower()[right_arm[1]];
    let moved = |q: &[f32], hand: usize, by: Vec3| {
        let at = robot.ee_pose(q, Hand(hand));
        Pose::new(at.position + by, at.rotation)
    };
    let pairs = [
        (
            start.clone(),
            vec![],
            moved(&start, 0, -0.3 * Vec3::Z),
            moved(&start, 1, -0.12 * Vec3::Z),
        ),
        (
            leaning.clone(),
            arm("left"),
            moved(&leaning, 0, -0.05 * Vec3::Z),
            moved(&leaning, 1, 0.2 * BACK_AND_DOWN.normalize()),
        ),
    ];
    let o = ToolPathOptions::default();
    let n = robot.dof();
    // From the leaning start, the right's first step is past a solve clamped to the joints'
    // ranges, as IK steps with the path's iterations and tolerances, nothing pushed or screened:
    // it takes the step solved again within them.
    let first_step = IkProblem {
        targets: vec![
            None,
            Some(moved(&leaning, 1, o.step * BACK_AND_DOWN.normalize())),
        ],
        seed: Some(leaning.clone()),
        ..IkProblem::new(Pose::IDENTITY)
    };
    let clamped = IkOptions {
        iterations: o.iterations,
        screening: 0,
        collision_step: 0.0,
        position_tolerance: o.precision / 10.0,
        rotation_tolerance: o.rotation_precision / 10.0,
        ..IkOptions::default()
    };
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[World::default()]).unwrap();
        let first = std::slice::from_ref(&first_step);
        let solved = batchplan::solve_ik(&device, &worlds, first, &clamped).unwrap();
        let seed = solved.seeds(0).next().unwrap();
        let (position, rotation) = (seed.position_error, seed.rotation_error);
        assert!(
            position >= clamped.position_tolerance || rotation >= clamped.rotation_tolerance,
            "{name}: the right's first step is {position} m and {rotation} rad off without the retry"
        );
        for (start, hold, left_to, right_to) in &pairs {
            let both = ToolPath {
                hold: hold.clone(),
                also: vec![HandPath::new(Hand(1), vec![*right_to])],
                ..ToolPath::new(start.clone(), Hand(0), vec![*left_to])
            };
            // Each hand alone, by the search the two take (a tool offset takes it there).
            let alone = |hand: usize, to: Pose| ToolPath {
                hold: hold.clone(),
                tool_offset: Some(Pose::IDENTITY),
                ..ToolPath::new(start.clone(), Hand(hand), vec![to])
            };
            let paths = [both, alone(0, *left_to), alone(1, *right_to)];
            let followed = batchplan::follow(&device, &worlds, &paths, &o).unwrap();
            let fraction: Vec<f32> = followed.iter().map(|path| path.fraction).collect();
            assert!(
                fraction[1] < 1.0 && fraction[2] == 1.0,
                "{name}: the left alone stops and the right alone goes all the way: {fraction:?}"
            );
            assert_eq!(
                fraction[0], fraction[1],
                "{name}: the two stop where the left alone does"
            );
            let Some(ToolPathStop::Unreachable { hands, .. }) = &followed.get(0).stopped else {
                panic!(
                    "{name}: the left runs out of reach: {:?}",
                    followed.get(0).stopped
                );
            };
            let [left, right] = &hands[..] else {
                panic!("{name}: the two hands: {hands:?}");
            };
            let last = followed.get(0).path.chunks(n).last().unwrap_or(start);
            let stood = robot
                .ee_pose(last, Hand(1))
                .position
                .distance(right.target.position);
            assert!(
                stood > o.precision,
                "{name}: where the step began the right is {stood} m from its next pose"
            );
            assert!(
                (left.hand, right.hand) == (Hand(0), Hand(1)) && !left.converged,
                "{name}: the left stops the two: {hands:?}"
            );
            assert!(
                right.converged
                    && right.position_error <= o.precision
                    && right.rotation_error <= o.rotation_precision,
                "{name}: the right could have gone on: {hands:?}"
            );
        }
    }
}

/// How far `p` lies from the line through `point` along the unit `direction`, and how far along it.
fn about_line(p: Vec3, point: Vec3, direction: Vec3) -> (f32, f32) {
    let along = (p - point).dot(direction);
    ((p - point - direction * along).length(), along)
}

#[test]
fn a_frame_carried_about_a_screw_ends_where_trigonometry_says() {
    // A frame 10 cm from an upright line and 5 cm above its point, turned a quarter turn.
    let point = Vec3::new(0.5, -0.1, 0.2);
    let screw = Screw::about(point, Vec3::Z);
    let rotation = Quat::from_rotation_x(0.7) * Quat::from_rotation_y(-0.3);
    let frame = Pose::new(point + Vec3::new(0.1, 0.0, 0.05), rotation);
    let precision = 0.001;
    let path = screw.path(frame, FRAC_PI_2, precision).unwrap();
    let count = path.len();
    // A quarter turn right-handed about +z takes +x to +y, and the frame's axes with it, as the
    // last waypoint and `carry` have them; every waypoint before it is a turn of its own share.
    let end = point + Vec3::new(0.0, 0.1, 0.05);
    for (k, pose) in path.iter().enumerate() {
        let angle = FRAC_PI_2 * (k + 1) as f32 / count as f32;
        let at = point + Vec3::new(0.1 * angle.cos(), 0.1 * angle.sin(), 0.05);
        assert!(pose.position.distance(at) < 1e-6, "{k}: {pose:?}");
        let turned = Quat::from_rotation_z(angle) * rotation;
        assert!(pose.rotation.angle_between(turned) < 1e-5, "{k}: {pose:?}");
        let (off, along) = about_line(pose.position, point, Vec3::Z);
        assert!((off - 0.1).abs() < 1e-6 && (along - 0.05).abs() < 1e-6);
    }
    assert!(path[count - 1].position.distance(end) < 1e-6);
    assert_eq!(path[count - 1], screw.carry(frame, FRAC_PI_2));
    // The straight moves between them sag from the circle by at most the precision, at their
    // middles; one fewer would sag more: the count follows from the sag, not from a step.
    let sag = |pieces: usize| 0.1 * (1.0 - (FRAC_PI_2 / pieces as f32 / 2.0).cos());
    let ends = std::iter::once(frame).chain(path.iter().copied());
    let ends: Vec<Pose> = ends.collect();
    for pair in ends.windows(2) {
        let middle = (pair[0].position + pair[1].position) / 2.0;
        let (off, _) = about_line(middle, point, Vec3::Z);
        assert!(0.1 - off <= precision, "sags {} m", 0.1 - off);
    }
    assert!(
        sag(count) <= precision && sag(count - 1) > precision,
        "{count}"
    );
    // The other way round, it ends as far the other way.
    let back = screw.path(frame, -FRAC_PI_2, precision).unwrap();
    assert_eq!(back.len(), count);
    let other = point + Vec3::new(0.0, -0.1, 0.05);
    assert!(back[count - 1].position.distance(other) < 1e-6);
    // A frame on the line needs only what its rotation does: a quarter turn at most between
    // waypoints, so that the shortest rotation between them is the screw's.
    let on = Pose::new(point + Vec3::Z * 0.3, rotation);
    assert_eq!(screw.path(on, PI, precision).unwrap().len(), 2);
    assert_eq!(screw.path(on, -1.0, precision).unwrap().len(), 1);
    assert_eq!(screw.path(frame, 0.0, precision).unwrap(), vec![frame]);
}

#[test]
fn a_screw_with_a_pitch_advances_along_its_line_as_it_turns() {
    // A tilted line, 3 mm along it a radian, and a frame 4 cm from it turned back 3/4 of a turn.
    let direction = Vec3::new(0.2, -0.3, 1.0).normalize();
    let screw = Screw {
        point: Vec3::new(0.4, 0.1, 0.3),
        direction,
        pitch: 0.003,
    };
    let frame = Pose::new(
        screw.point + direction.any_orthonormal_vector() * 0.04,
        Quat::from_rotation_z(0.4),
    );
    let (angle, precision) = (-1.5 * PI, 2e-4);
    let path = screw.path(frame, angle, precision).unwrap();
    let count = path.len();
    let helix = |share: f32| screw.carry(frame, angle * share);
    for (k, pose) in path.iter().enumerate() {
        let share = (k + 1) as f32 / count as f32;
        let (off, along) = about_line(pose.position, screw.point, direction);
        assert!((off - 0.04).abs() < 1e-6, "{k}: {off} m from the line");
        assert!(
            (along - screw.pitch * angle * share).abs() < 1e-6,
            "{k}: {along} m along it"
        );
        assert!(pose.position.distance(helix(share).position) < 1e-6);
    }
    let (_, advanced) = about_line(path[count - 1].position, screw.point, direction);
    assert!((advanced + 0.003 * 1.5 * PI).abs() < 1e-6, "{advanced}");
    // A straight move between two waypoints strays from the helix by at most the precision, a
    // point along it measured from the helix's at the same share of the turn.
    let ends = std::iter::once(frame).chain(path.iter().copied());
    let ends: Vec<Pose> = ends.collect();
    for (k, pair) in ends.windows(2).enumerate() {
        for s in 0..=16 {
            let t = s as f32 / 16.0;
            let on_chord = pair[0].position.lerp(pair[1].position, t);
            let share = (k as f32 + t) / count as f32;
            let off = on_chord.distance(helix(share).position);
            assert!(off <= precision * 1.001, "{k} at {t}: {off} m");
        }
    }
}

#[test]
fn a_hand_follows_a_screws_waypoints_within_the_precision_of_its_arc() {
    // An upright hinge 10 cm beside the hand: the hand swings a quarter turn about it, as round a
    // lever's. Half the precision is the waypoints' sag, half how far `follow` strays from them.
    let robot = common::panda().unwrap();
    let start = robot.ee_pose(robot.default_q(), Hand(0));
    let hinge = start.position + Vec3::new(0.1, 0.0, 0.0);
    let screw = Screw::about(hinge, Vec3::Z);
    let precision = 0.001;
    let o = ToolPathOptions {
        precision: precision / 2.0,
        ..ToolPathOptions::default()
    };
    let waypoints = screw.path(start, FRAC_PI_2, precision / 2.0).unwrap();
    let end = screw.carry(start, FRAC_PI_2);
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[World::default()]).unwrap();
        let swing = path(&robot, waypoints.clone());
        let result = batchplan::follow(&device, &worlds, &[swing], &o).unwrap();
        assert_eq!(
            result.get(0).fraction,
            1.0,
            "{name}: {:?}",
            result.get(0).stopped
        );
        let poses = hand_poses(&robot, &result.get(0).path);
        assert!(poses.len() > 50, "{name}: {} samples", poses.len());
        let mut farthest = 0.0f32;
        for pose in &poses {
            // Off the arc: its distance from the circle, and the rotation the arc has where the
            // hand is about the hinge.
            let (off, along) = about_line(pose.position, hinge, Vec3::Z);
            let along = along - (start.position - hinge).dot(Vec3::Z);
            let strays = ((off - 0.1).powi(2) + along.powi(2)).sqrt();
            assert!(strays <= precision, "{name}: {strays} m off the arc");
            let from = pose.position - hinge;
            let angle = from.y.atan2(from.x) - PI;
            let angle = (angle + PI).rem_euclid(2.0 * PI) - PI;
            let turned = Quat::from_rotation_z(angle) * start.rotation;
            let twisted = pose.rotation.angle_between(turned);
            assert!(
                twisted <= o.rotation_precision + 1e-3,
                "{name}: {twisted} rad"
            );
            farthest = farthest.max(angle);
        }
        // It swings all the way, and ends where the screw carries the hand.
        assert!(
            (farthest - FRAC_PI_2).abs() < 1e-2,
            "{name}: {farthest} rad"
        );
        let last = poses[poses.len() - 1];
        assert!(last.position.distance(end.position) <= precision, "{name}");
    }
}

#[test]
fn malformed_screws_are_input_errors() {
    let frame = Pose::new(Vec3::new(0.1, 0.0, 0.0), Quat::IDENTITY);
    let good = Screw::about(Vec3::ZERO, Vec3::Z);
    let cases = [
        (
            Screw {
                direction: Vec3::new(0.0, 0.0, 2.0),
                ..good
            },
            frame,
            1.0,
            1e-3,
            "[0, 0, 2]",
        ),
        (
            Screw {
                point: Vec3::new(f32::NAN, 0.0, 0.0),
                ..good
            },
            frame,
            1.0,
            1e-3,
            "NaN",
        ),
        (
            Screw {
                pitch: f32::INFINITY,
                ..good
            },
            frame,
            1.0,
            1e-3,
            "inf",
        ),
        (good, frame, f32::NAN, 1e-3, "angle, got NaN"),
        (
            Screw::about(Vec3::ZERO, Vec3::ZERO),
            frame,
            1.0,
            1e-3,
            "unit, got [0, 0, 0] of length 0",
        ),
        // More waypoints than can be held: a turn of an angle too large, or a precision too fine.
        (
            good,
            frame,
            1e13,
            1e-3,
            "a turn of 10000000000000 rad at a precision of 0.001 m takes",
        ),
        (good, frame, 1.0, 1e-30, "waypoints, more than can be held"),
        (good, frame, 1.0, 0.0, "got 0 m"),
        (good, frame, 1.0, -1e-3, "got -0.001 m"),
        (
            good,
            Pose::new(Vec3::ZERO, Quat::from_xyzw(0.0, 0.0, 0.0, 2.0)),
            1.0,
            1e-3,
            "unit rotation",
        ),
    ];
    for (screw, pose, angle, precision, says) in cases {
        let err = screw.path(pose, angle, precision).unwrap_err();
        assert!(
            matches!(&err, Error::Input(m) if m.contains(says)),
            "{err:?}"
        );
    }
}
