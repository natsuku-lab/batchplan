//! MJCF loading: MuJoCo Menagerie models against our URDFs, MuJoCo's conventions on a handwritten
//! model, and scenes as worlds.

#[path = "../examples/common/mod.rs"]
mod common;

use std::collections::HashMap;
use std::f64::consts::FRAC_PI_2;
use std::path::PathBuf;

use batchplan::rng::Rng;
use batchplan::{
    CollisionModel, CollisionWeights, Device, Distance, Frame, Hand, JointLimits, Obstacle,
    ObstacleId, Pose, Robot, RobotOptions, RobotPart, SdfOptions, World, WorldId,
};
use glam::{DAffine3, DMat3, DQuat, DVec3, Quat, Vec3};

/// Kinematics only: these Menagerie models reference meshes that are not bundled.
fn no_spheres() -> RobotOptions {
    RobotOptions {
        collision_model: Some(CollisionModel::default()),
        ..Default::default()
    }
}

fn affine(p: Pose) -> DAffine3 {
    DAffine3::from_rotation_translation(p.rotation.as_dquat(), p.position.as_dvec3())
}

/// Largest difference between two transforms (rotation entries and translation in meters).
fn difference(a: DAffine3, b: DAffine3) -> f64 {
    let rot = (a.matrix3 - b.matrix3)
        .to_cols_array()
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()));
    rot.max((a.translation - b.translation).length())
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("batchplan-mjcf-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn menagerie_panda_matches_the_urdf_panda() {
    // Menagerie couples the fingers with a joint equality; locking one locks both.
    let options = RobotOptions {
        lock_joints: HashMap::from([("finger_joint2".into(), 0.04)]),
        ..no_spheres()
    };
    let mjcf = Robot::load(
        common::asset("menagerie/franka_emika_panda/panda.xml"),
        &options,
    )
    .unwrap();
    let urdf = common::panda().unwrap();
    assert_eq!(
        mjcf.joint_names(),
        [
            "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"
        ]
    );
    assert_eq!(mjcf.lower(), urdf.lower());
    assert_eq!(mjcf.upper(), urdf.upper());
    let mut rng = Rng::new(5);
    let mut worst = 0.0f64;
    for _ in 0..100 {
        let q: Vec<f32> = (0..7)
            .map(|j| rng.range(urdf.lower()[j], urdf.upper()[j]))
            .collect();
        let pairs = (0..8)
            .map(|k| (format!("link{k}"), format!("panda_link{k}")))
            .chain([("hand".into(), "panda_hand".into())]);
        for (m, u) in pairs {
            worst = worst.max(difference(
                affine(mjcf.link_pose(&q, &m).unwrap()),
                affine(urdf.link_pose(&q, &u).unwrap()),
            ));
        }
        let (left, right) = (
            mjcf.link_pose(&q, "left_finger").unwrap(),
            mjcf.link_pose(&q, "right_finger").unwrap(),
        );
        assert!(
            ((left.position - right.position).length() - 0.08).abs() < 1e-5,
            "fingers are not 4 cm open each"
        );
    }
    assert!(worst < 1e-5, "link poses differ by {worst}");
}

#[test]
fn menagerie_ur5e_matches_the_urdf_ur5e_up_to_frame_offsets() {
    // Menagerie's world frame is the UR controller's base frame, which the ROS description keeps
    // as its `base` link (rotated half a turn about z). Body frames sit at different points of
    // each link than the URDF's, a constant offset per link, and Menagerie rounds a few
    // dimensions to the millimeter (0.163 m shoulder height against 0.1625 m).
    let mjcf = Robot::load(
        common::asset("menagerie/universal_robots_ur5e/ur5e.xml"),
        &RobotOptions::default(),
    )
    .unwrap();
    let urdf = Robot::load(
        common::asset("ur5e/ur_description/urdf/ur5e.urdf"),
        &RobotOptions::default(),
    )
    .unwrap();
    assert_eq!(mjcf.joint_names(), urdf.joint_names());
    let zero = vec![0.0; 6];
    let world = affine(urdf.link_pose(&zero, "base").unwrap()).inverse();
    let mut rng = Rng::new(6);
    let mut worst = 0.0f64;
    for link in [
        "shoulder_link",
        "upper_arm_link",
        "forearm_link",
        "wrist_1_link",
        "wrist_2_link",
        "wrist_3_link",
    ] {
        let offset = (world * affine(urdf.link_pose(&zero, link).unwrap())).inverse()
            * affine(mjcf.link_pose(&zero, link).unwrap());
        for _ in 0..50 {
            let q: Vec<f32> = (0..6).map(|_| rng.range(-3.0, 3.0)).collect();
            let expected = world * affine(urdf.link_pose(&q, link).unwrap()) * offset;
            worst = worst.max(difference(
                expected,
                affine(mjcf.link_pose(&q, link).unwrap()),
            ));
        }
    }
    assert!(
        worst < 3e-3,
        "links differ by {worst} beyond constant offsets"
    );
    // Its collision geometry is primitives, so spheres fit without any mesh files.
    assert!(!mjcf.collision_model().spheres.is_empty());
}

#[test]
fn menagerie_2f85_closes_its_four_bars_as_mujoco_settles_them() {
    let robot = Robot::load(
        common::asset("menagerie/robotiq_2f85/2f85.xml"),
        &no_spheres(),
    )
    .unwrap();
    // right_driver_joint follows left_driver_joint through a joint equality, and each finger's
    // coupler, spring link and follower follow it around the four-bar `connect` closes.
    assert_eq!(robot.joint_names(), ["left_driver_joint"]);
    assert_eq!((robot.lower()[0], robot.upper()[0]), (0.0, 0.8));
    // MuJoCo 3.15 with gravity and contact off, settled at actuator targets 0, 31.875, ..., 255:
    // (left_driver_joint, left_pad x, left_pad z).
    let mujoco = [
        (0.00260, -0.04918, 0.12282),
        (0.10251, -0.04459, 0.12626),
        (0.20241, -0.03967, 0.12924),
        (0.30232, -0.03447, 0.13171),
        (0.40222, -0.02905, 0.13367),
        (0.50212, -0.02345, 0.13507),
        (0.60202, -0.01773, 0.13591),
        (0.70193, -0.01195, 0.13618),
        (0.80002, -0.00626, 0.13588),
    ];
    for (driver, x, z) in mujoco {
        let left = robot.link_pose(&[driver], "left_pad").unwrap().position;
        let off = (left - Vec3::new(x, 0.0, z)).length();
        assert!(
            off < 2e-4,
            "left pad {left} at {driver}, MuJoCo ({x}, 0, {z}): {off} m off"
        );
        // The right finger mirrors the left.
        let right = robot.link_pose(&[driver], "right_pad").unwrap().position;
        assert!(
            (right - Vec3::new(-left.x, left.y, left.z)).length() < 1e-4,
            "right pad {right}, left {left}"
        );
    }
}

const CONVENTIONS: &str = r#"<mujoco model="conventions">
  <include file="defaults.xml"/>
  <worldbody>
    <body name="base" pos="0 0 0.1" euler="10 20 30" childclass="arm">
      <joint name="j1" axis="0 0 1"/>
      <body name="upper" pos="0.2 0 0" axisangle="0 0 1 30">
        <joint name="j2"/>
        <joint name="j3" type="slide" axis="1 0 0" range="0 0.1" pos="0.05 0 0"/>
        <geom fromto="0 0 0 0.3 0 0"/>
        <body name="tip" pos="0.3 0 0" xyaxes="0 1 0 -1 0 0">
          <joint name="j4" pos="0 0 0.05" range="-45 45"/>
          <body name="tool" pos="0 0 0.1" zaxis="1 0 0"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>"#;

const DEFAULTS: &str = r#"<mujoco>
  <default>
    <default class="arm">
      <joint axis="0 1 0" range="-90 90"/>
      <geom type="capsule" size="0.02"/>
    </default>
  </default>
</mujoco>"#;

#[test]
fn mjcf_follows_mujoco_conventions() {
    let dir = scratch("conventions");
    std::fs::write(dir.join("model.xml"), CONVENTIONS).unwrap();
    std::fs::write(dir.join("defaults.xml"), DEFAULTS).unwrap();
    let robot = Robot::load(dir.join("model.xml"), &RobotOptions::default()).unwrap();
    assert_eq!(robot.joint_names(), ["j1", "j2", "j3", "j4"]);
    // Angles are degrees unless the compiler says otherwise; slide ranges are meters.
    let (q, h) = (FRAC_PI_2 as f32, std::f32::consts::FRAC_PI_4);
    assert_eq!(robot.lower(), [-q, -q, 0.0, -h]);
    assert_eq!(robot.upper(), [q, q, 0.1, h]);
    let deg = |d: f64| d.to_radians();
    let t = |x: f64, y: f64, z: f64| DAffine3::from_translation(DVec3::new(x, y, z));
    let r = |m: DMat3| DAffine3::from_mat3(m);
    let mut rng = Rng::new(2);
    for _ in 0..50 {
        let q: Vec<f32> = (0..4)
            .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
            .collect();
        let [q1, q2, q3, q4] = [
            f64::from(q[0]),
            f64::from(q[1]),
            f64::from(q[2]),
            f64::from(q[3]),
        ];
        // Euler angles default to the intrinsic x-y-z sequence.
        let base_rot = DMat3::from_rotation_x(deg(10.0))
            * DMat3::from_rotation_y(deg(20.0))
            * DMat3::from_rotation_z(deg(30.0));
        let expected = t(0.0, 0.0, 0.1)
            * r(base_rot)
            * r(DMat3::from_rotation_z(q1))
            * t(0.2, 0.0, 0.0)
            * r(DMat3::from_rotation_z(deg(30.0)))
            * r(DMat3::from_rotation_y(q2))
            * t(q3, 0.0, 0.0)
            * t(0.3, 0.0, 0.0)
            * r(DMat3::from_rotation_z(FRAC_PI_2)) // xyaxes "0 1 0 -1 0 0"
            * t(0.0, 0.0, 0.05)
            * r(DMat3::from_rotation_y(q4))
            * t(0.0, 0.0, -0.05)
            * t(0.0, 0.0, 0.1)
            * r(DMat3::from_quat(DQuat::from_rotation_arc(DVec3::Z, DVec3::X))); // zaxis "1 0 0"
        let got = affine(robot.link_pose(&q, "tool").unwrap());
        assert!(
            difference(got, expected) < 1e-5,
            "tool pose off by {} at {q:?}",
            difference(got, expected)
        );
    }
    // The fromto capsule spans the upper body: spheres were fitted along it.
    let spheres = &robot.collision_model().spheres["upper"];
    let reach = spheres.iter().map(|s| s[0] + s[3]).fold(f32::MIN, f32::max);
    assert!(
        (reach - 0.32).abs() < 0.01,
        "capsule should reach x = 0.32, spheres reach {reach}"
    );
}

#[test]
fn scenes_load_as_worlds_without_their_robots() {
    let floor = World::load(
        common::asset("menagerie/franka_emika_panda/scene.xml"),
        &SdfOptions::default(),
    )
    .unwrap();
    assert_eq!(
        floor.obstacles.len(),
        1,
        "the floor only; the Panda is a robot, not scene"
    );
    let Distance { value: top, .. } = floor.obstacles[0].distance(Vec3::new(0.3, 0.2, 0.0));
    assert!(top.abs() < 1e-6, "the floor's surface is z = 0");

    let dir = scratch("scene");
    let scene = r#"<mujoco>
      <compiler angle="radian"/>
      <worldbody>
        <geom name="post" type="cylinder" pos="0.5 0 0.3" size="0.05 0.3"/>
        <body name="table" pos="0.6 0 0">
          <geom type="box" size="0.3 0.4 0.02" pos="0 0 -0.02"/>
          <geom type="sphere" size="0.1" contype="0" conaffinity="0"/>
        </body>
        <body name="arm" pos="0 0 0">
          <joint name="j" axis="0 0 1"/>
          <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/>
        </body>
      </worldbody>
    </mujoco>"#;
    std::fs::write(dir.join("scene.xml"), scene).unwrap();
    let world = World::load(dir.join("scene.xml"), &SdfOptions::default()).unwrap();
    assert_eq!(
        world.obstacles.len(),
        2,
        "the post and the table top; not the visual sphere or the arm"
    );
    let robot = Robot::load(dir.join("scene.xml"), &RobotOptions::default()).unwrap();
    assert_eq!(robot.joint_names(), ["j"]);
    assert_eq!(
        robot.collision_model().spheres.len(),
        1,
        "only the arm's geometry belongs to the robot"
    );
}

#[test]
fn free_and_ball_joints_become_one_axis_joints() {
    let dir = scratch("mjcf-compound");
    let path = dir.join("free.xml");
    std::fs::write(
        &path,
        r#"<mujoco model="free">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <freejoint name="free"/>
      <geom type="box" size="0.1 0.1 0.05"/>
      <body name="arm" pos="0 0 0.05">
        <joint name="shoulder" type="ball" range="0 60"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.4" size="0.03"/>
      </body>
    </body>
  </worldbody>
</mujoco>"#,
    )
    .unwrap();
    let limits = ["free_x", "free_y", "free_z"].map(|n| {
        (
            n.to_string(),
            JointLimits {
                position: Some([-1.0, 1.0]),
                ..Default::default()
            },
        )
    });
    let options = RobotOptions {
        joint_limits: limits.into_iter().collect(),
        ee_links: vec!["arm".into()],
        ..no_spheres()
    };
    let robot = Robot::load(&path, &options).unwrap();
    let names = [
        "free_x",
        "free_y",
        "free_z",
        "free_rx",
        "free_ry",
        "free_rz",
        "shoulder_rx",
        "shoulder_ry",
        "shoulder_rz",
    ];
    assert_eq!(robot.joint_names(), names);
    // A ball joint's range bounds each of its angles (60 degrees, under the 90 the middle one
    // allows).
    let sixty = 60f32.to_radians();
    assert!(
        robot.upper()[6..].iter().all(|&u| (u - sixty).abs() < 1e-6),
        "{:?}",
        robot.upper()
    );
    // The free joint starts at the body's authored pose and moves it in the world frame.
    let mut q = vec![0.0; 9];
    assert!(
        (robot.link_pose(&q, "base").unwrap().position - Vec3::new(0.0, 0.0, 0.5)).length() < 1e-6
    );
    q[2] = 0.2;
    q[5] = 0.4;
    let base = robot.link_pose(&q, "base").unwrap();
    let expected =
        DAffine3::from_translation(DVec3::new(0.0, 0.0, 0.7)) * DAffine3::from_rotation_z(0.4);
    assert!(difference(affine(base), expected) < 1e-6, "{base:?}");
}

#[test]
fn nonlinear_joint_equalities_follow_their_polynomial_on_every_device() {
    let dir = scratch("mjcf-polycoef");
    let path = dir.join("rocker.xml");
    std::fs::write(
        &path,
        r#"<mujoco model="rocker">
  <compiler angle="radian"/>
  <worldbody>
    <body name="crank" pos="0 0 0.3">
      <joint name="crank" axis="0 1 0" range="-1 1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/>
      <body name="rocker" pos="0.3 0 0">
        <joint name="rocker" axis="0 1 0" range="-3 3"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/>
      </body>
    </body>
  </worldbody>
  <equality>
    <joint joint1="rocker" joint2="crank" polycoef="0.1 0.5 0.3 -0.2 0.1"/>
  </equality>
</mujoco>"#,
    )
    .unwrap();
    let robot = Robot::load(
        &path,
        &RobotOptions {
            ee_links: vec!["rocker".into()],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(robot.joint_names(), ["crank"]);
    let curve = |x: f64| 0.1 + x * (0.5 + x * (0.3 + x * (-0.2 + x * 0.1)));
    for k in 0..=20 {
        let x = -1.0 + f64::from(k) / 10.0;
        let rocker = affine(robot.link_pose(&[x as f32], "rocker").unwrap());
        // Both hinges turn about y, so the rocker's angle is the crank's plus its curve.
        let expected = DMat3::from_rotation_y(x + curve(x));
        let off = (rocker.matrix3 - expected)
            .to_cols_array()
            .iter()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(off < 1e-5, "rocker off by {off} at {x}");
    }
    // The collision gradient carries the curve's slope: it matches finite differences on the CPU,
    // and the GPU matches the CPU.
    let scene = [World::new(vec![Obstacle::Cuboid {
        center: Vec3::new(0.55, 0.0, 0.1),
        half_extents: Vec3::new(0.2, 0.2, 0.05),
        rotation: Quat::IDENTITY,
    }])];
    let w = CollisionWeights {
        world: 1000.0,
        self_collision: 0.0,
        margin: 0.05,
        self_margin: 0.0,
    };
    let q: Vec<f32> = (0..400).map(|k| -1.0 + 2.0 * k as f32 / 399.0).collect();
    let cpu = Device::cpu(&robot).unwrap();
    let reference = cpu
        .evaluate(&cpu.upload(&scene).unwrap(), &vec![WorldId(0); 400], &q, &w)
        .unwrap();
    let cost = |x: f32| {
        cpu.evaluate(&cpu.upload(&scene).unwrap(), &[WorldId(0)], &[x], &w)
            .unwrap()
            .cost[0]
    };
    let mut checked = 0;
    let costly = q
        .iter()
        .enumerate()
        .filter(|&(i, _)| reference.cost[i] > 1e-3);
    for (i, &x) in costly {
        let fd = |h: f32| (cost(x + h) - cost(x - h)) / (2.0 * h);
        let g = reference.gradient[i];
        let err = (fd(2e-4) - g).abs().min((fd(5e-5) - g).abs()) / g.abs().max(1.0);
        assert!(err < 2e-2, "gradient {g} against finite differences at {x}");
        checked += 1;
    }
    assert!(checked > 20, "only {checked} configurations touch the box");
    match common::gpu(&robot) {
        Ok(gpu) => {
            let e = gpu
                .evaluate(&gpu.upload(&scene).unwrap(), &vec![WorldId(0); 400], &q, &w)
                .unwrap();
            for (i, x) in q.iter().enumerate() {
                let scale = reference.gradient[i].abs().max(1.0);
                assert!(
                    (e.gradient[i] - reference.gradient[i]).abs() / scale < 1e-3,
                    "gradient at {x}"
                );
                assert!(
                    (e.cost[i] - reference.cost[i]).abs() / reference.cost[i].max(1.0) < 1e-3,
                    "cost at {x}"
                );
            }
        }
        Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => eprintln!("skipping GPU: {e}"),
        Err(e) => panic!("no GPU: {e}"),
    }
}

/// A two-joint arm with two fingers, the right following the left: sites on its forearm (one
/// placed and turned, one by its default class, one unnamed, one named as its body), a pair of
/// bodies excluded from contact, and an elbow that folds the fingers back onto the upper arm.
const EDGES: &str = r#"<mujoco model="edges">
  <compiler angle="radian"/>
  <default>
    <default class="tip"><site pos="0 0 0.1"/></default>
  </default>
  <worldbody>
    <body name="base">
      <geom type="box" size="0.05 0.05 0.05"/>
      <body name="upper" pos="0 0 0.1">
        <joint name="shoulder" type="hinge" axis="0 1 0" range="-2 2"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.3" size="0.03"/>
        <body name="fore" pos="0 0 0.3">
          <joint name="elbow" type="hinge" axis="0 1 0" range="-3.1 3.1"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.3" size="0.03"/>
          <site name="tcp" pos="0.02 0 0.35" quat="0.7071068 0 0.7071068 0"/>
          <site name="tip" class="tip"/>
          <site pos="1 1 1"/>
          <site name="fore" pos="0 0 0.5"/>
          <body name="left" pos="0 0.02 0.3">
            <joint name="left_slide" type="slide" axis="0 1 0" range="0 0.04"/>
            <geom type="box" size="0.01 0.005 0.03"/>
          </body>
          <body name="right" pos="0 -0.02 0.3">
            <joint name="right_slide" type="slide" axis="0 -1 0" range="0 0.04"/>
            <geom type="box" size="0.01 0.005 0.03"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="upper" body2="left"/>
  </contact>
  <equality>
    <joint joint1="right_slide" joint2="left_slide" polycoef="0 1 0 0 0"/>
  </equality>
</mujoco>"#;

fn edges(name: &str, text: &str) -> PathBuf {
    let path = scratch(name).join("edges.xml");
    std::fs::write(&path, text).unwrap();
    path
}

fn load_error(path: &PathBuf, o: &RobotOptions) -> String {
    match Robot::load(path, o) {
        Err(batchplan::Error::Load { message, .. }) => message,
        other => panic!("a load error, got {other:?}"),
    }
}

/// A hand's frame may be an MJCF site, by its name: the frame is the site's in its body, placed
/// and turned as the site is, by its default class where that places it. A site named as a body
/// leaves the name the body's, a robot that names no site has no link for one, and a name that is
/// neither is an unknown link.
#[test]
fn a_site_names_a_hands_frame() {
    let path = edges("sites", EDGES);
    let at = |frame: &str| RobotOptions {
        ee_links: vec![frame.into()],
        ..Default::default()
    };
    let q = [0.4, -0.7, 0.01];
    let tcp = Robot::load(&path, &at("tcp")).unwrap();
    let fore = tcp.link_pose(&q, "fore").expect("the forearm");
    let site = Pose::new(
        Vec3::new(0.02, 0.0, 0.35),
        Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
    );
    let (hand, wanted) = (tcp.ee_pose(&q, Hand(0)), fore.mul_pose(site));
    assert!(hand.position.distance(wanted.position) < 1e-6, "{hand:?}");
    assert!(
        hand.rotation.dot(wanted.rotation).abs() > 1.0 - 1e-6,
        "{hand:?}"
    );
    assert!(
        fore.rotation.angle_between(hand.rotation) > 1.0,
        "the site is turned from its body"
    );

    let tip = Robot::load(&path, &at("tip")).unwrap();
    let wanted = fore.mul_pose(Pose::new(Vec3::new(0.0, 0.0, 0.1), Quat::IDENTITY));
    assert!(tip.ee_pose(&q, Hand(0)).position.distance(wanted.position) < 1e-6);

    let body = Robot::load(&path, &at("fore")).unwrap();
    assert!(body.ee_pose(&q, Hand(0)).position.distance(fore.position) < 1e-6);
    assert!(
        body.link_pose(&q, "tcp").is_none(),
        "no link for a site not named"
    );
    assert_eq!(tcp.joint_names(), body.joint_names());

    let unknown = load_error(&path, &at("wrist"));
    assert!(unknown.contains("unknown ee_link 'wrist'"), "{unknown}");
}

/// A frame the options add may stand on a site, its pose composed with the site's.
#[test]
fn a_frame_the_options_add_stands_on_a_site() {
    let path = edges("frames", EDGES);
    let at = |frames: Vec<Frame>| RobotOptions {
        ee_links: vec![frames[0].name.clone()],
        frames,
        ..Default::default()
    };
    let q = [0.4, -0.7, 0.01];
    let turn = Pose::new(Vec3::new(0.0, 0.0, 0.02), Quat::from_rotation_x(0.3));
    let tcp = Robot::load(
        &path,
        &RobotOptions {
            ee_links: vec!["tcp".into()],
            ..Default::default()
        },
    )
    .unwrap();
    let on_site = Robot::load(&path, &at(vec![Frame::new("grasp", "tcp", turn)])).unwrap();
    let (got, wanted) = (
        on_site.ee_pose(&q, Hand(0)),
        tcp.ee_pose(&q, Hand(0)).mul_pose(turn),
    );
    assert!(got.position.distance(wanted.position) < 1e-6, "{got:?}");
    assert!(
        got.rotation.dot(wanted.rotation).abs() > 1.0 - 1e-6,
        "{got:?}"
    );
}

/// Bodies an MJCF excludes from contact are links that never collide: folded back, the fingers
/// are in the upper arm, and the left one, excluded with it, is not reported where the right one
/// is; without the exclusion both are.
#[test]
fn bodies_excluded_from_contact_do_not_collide() {
    let excluded = Robot::load(edges("excluded", EDGES), &RobotOptions::default()).unwrap();
    let start = EDGES.find("<contact>").unwrap();
    let end = EDGES.find("</contact>").unwrap() + "</contact>".len();
    let all = format!("{}{}", &EDGES[..start], &EDGES[end..]);
    let checked = Robot::load(edges("checked", &all), &RobotOptions::default()).unwrap();
    let model = excluded.collision_model();
    let pair = |a: &str, b: &str| [a.to_string(), b.to_string()];
    // Stored under one of its links, asked either way round, listed once.
    assert!(
        model.ignores("upper", "left") && model.ignores("left", "upper"),
        "{:?}",
        model.self_collision_ignore
    );
    let pairs = model.ignored_pairs();
    let once = pairs
        .iter()
        .filter(|p| **p == pair("left", "upper"))
        .count();
    assert_eq!(once, 1, "{pairs:?}");
    let folded = [0.0, 3.1, 0.0];
    let meeting = |robot: &Robot| -> Vec<[String; 2]> {
        let device = Device::cpu(robot).unwrap();
        let worlds = device.upload(&[World::default()]).unwrap();
        let contacts = device
            .contacts(&worlds, &[WorldId(0)], &folded, 0.0)
            .unwrap();
        let pairs = contacts[0].iter().filter_map(|c| match c {
            batchplan::Contact::SelfCollision {
                parts: [RobotPart::Link(a), RobotPart::Link(b)],
                ..
            } => {
                let mut pair = [a.clone(), b.clone()];
                pair.sort();
                Some(pair)
            }
            batchplan::Contact::SelfCollision { .. } | batchplan::Contact::World { .. } => None,
        });
        pairs.collect()
    };
    let (without, with) = (meeting(&checked), meeting(&excluded));
    assert!(without.contains(&pair("left", "upper")), "{without:?}");
    assert!(without.contains(&pair("right", "upper")), "{without:?}");
    assert!(!with.contains(&pair("left", "upper")), "{with:?}");
    assert!(with.contains(&pair("right", "upper")), "{with:?}");
}

/// A joint that follows another is locked through the one that leads it, and may be named with
/// it where that one has it, when the robot is loaded and when it is relocked: the robot is the
/// one the leader alone gives, and a model fitted so records the leader alone. Named alone, or at
/// a value the leader does not give it, it is
/// refused, each naming the leader.
#[test]
fn a_joint_that_follows_is_locked_with_the_one_that_leads_it() {
    let path = edges("locks", EDGES);
    // Fitted with the fingers free, so that they may be relocked.
    let free = Robot::load(&path, &RobotOptions::default()).unwrap();
    let locked = |joints: &[(&str, f32)]| RobotOptions {
        lock_joints: joints.iter().map(|&(j, v)| (j.to_string(), v)).collect(),
        collision_model: Some(free.collision_model().clone()),
        ..Default::default()
    };
    let both = Robot::load(
        &path,
        &locked(&[("left_slide", 0.03), ("right_slide", 0.03)]),
    )
    .unwrap();
    let leader = Robot::load(&path, &locked(&[("left_slide", 0.03)])).unwrap();
    assert_eq!(both.dof(), 2);
    let q = [0.3, -0.5];
    let right = |robot: &Robot| {
        robot
            .link_pose(&q, "right")
            .expect("the right finger")
            .position
    };
    assert_eq!(right(&both), right(&leader));

    let joints = |joints: &[(&str, f32)]| -> HashMap<String, f32> {
        joints.iter().map(|&(j, v)| (j.to_string(), v)).collect()
    };
    let closed = both
        .relock(&joints(&[("left_slide", 0.01), ("right_slide", 0.01)]))
        .unwrap();
    let by_leader = both.relock(&joints(&[("left_slide", 0.01)])).unwrap();
    assert_eq!(right(&closed), right(&by_leader));
    assert!(
        right(&closed).distance(right(&both)) > 0.015,
        "the finger moved"
    );
    // Named alone at where the leader, as locked, has it.
    both.relock(&joints(&[("right_slide", 0.03)])).unwrap();
    for off in [
        joints(&[("right_slide", 0.02)]),
        joints(&[("left_slide", 0.01), ("right_slide", 0.02)]),
    ] {
        match both.relock(&off) {
            Err(batchplan::Error::Input(why)) => assert!(
                why.contains("joint 'right_slide' follows 'left_slide'"),
                "{why}"
            ),
            other => panic!("an input error, got {other:?}"),
        }
    }

    // A model fitted with both named records the leader alone, so a robot that names the leader
    // alone loads with it.
    let named_both = RobotOptions {
        lock_joints: joints(&[("left_slide", 0.03), ("right_slide", 0.03)]),
        ..Default::default()
    };
    let fitted = Robot::load(&path, &named_both).unwrap();
    let recorded: Vec<&String> = fitted.collision_model().locked_joints.keys().collect();
    assert_eq!(recorded, ["left_slide"]);
    let with_it = RobotOptions {
        lock_joints: joints(&[("left_slide", 0.03)]),
        collision_model: Some(fitted.collision_model().clone()),
        ..Default::default()
    };
    Robot::load(&path, &with_it).unwrap();

    let alone = load_error(&path, &locked(&[("right_slide", 0.03)]));
    assert!(
        alone.contains("cannot lock joint 'right_slide' alone, which follows 'left_slide'"),
        "{alone}"
    );
    let apart = load_error(
        &path,
        &locked(&[("left_slide", 0.03), ("right_slide", 0.02)]),
    );
    assert!(
        apart.contains("cannot lock joint 'right_slide' at 0.02: it follows 'left_slide'"),
        "{apart}"
    );
}

/// A scene of props among things that are not: a free box, a free cylinder turned and offset in
/// its body, a free body whose shape is two bodies down under turned frames, props shaped by their
/// default classes, one freed by its joint's class and one by its body's `childclass`, a mocap
/// tray, one with nothing that collides; and a jointless table, a shelf with a turned bracket, a
/// door on a hinge, a box with a hinged lid, a free ball riding a cart, an arm, and a floor placed
/// in the world itself.
const PROPS: &str = r#"<mujoco model="props">
  <compiler angle="radian"/>
  <default>
    <default class="prop">
      <geom type="box" size="0.02 0.03 0.04"/>
      <default class="ghost"><geom contype="0" conaffinity="0"/></default>
    </default>
    <default class="loose"><joint type="free"/></default>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="table" pos="0.6 0 0.4" euler="0 0 0.3">
      <geom type="box" size="0.3 0.4 0.02" pos="0 0 -0.02"/>
      <geom type="sphere" size="0.1" contype="0" conaffinity="0"/>
    </body>
    <body name="box" pos="0.5 0.1 0.45" quat="0.9238795 0 0 0.3826834">
      <freejoint/>
      <geom type="box" size="0.02 0.03 0.04"/>
    </body>
    <body name="can" pos="0.4 -0.2 0.43" axisangle="0 0 1 0.7">
      <joint type="free"/>
      <geom type="cylinder" size="0.03 0.05" pos="0.01 0.02 0.03" axisangle="1 0 0 1.5707963"/>
    </body>
    <body name="stack" pos="0.3 0.3 0.5" axisangle="0 0 1 0.5">
      <freejoint/>
      <body name="inner" pos="0.1 0 0" axisangle="0 1 0 0.4">
        <body name="tip" pos="0 0.05 0" axisangle="1 0 0 0.3">
          <geom type="capsule" size="0.01 0.05" pos="0 0 0.02"/>
        </body>
      </body>
    </body>
    <body name="crate" pos="0.2 -0.4 0.45" childclass="prop">
      <freejoint/>
      <geom/>
      <geom class="ghost" type="sphere" size="0.2"/>
    </body>
    <body name="shelf" pos="0.9 0.5 0.3" euler="0.2 0 0" childclass="prop">
      <geom pos="0 0 0.1"/>
      <body name="bracket" pos="0 0.1 0" euler="0 0 0.5">
        <geom type="sphere" size="0.02" pos="0.03 0 0"/>
      </body>
    </body>
    <body name="puck" pos="0.7 -0.3 0.42">
      <joint class="loose"/>
      <geom type="cylinder" size="0.04 0.01"/>
    </body>
    <body name="ball" pos="0.6 0.3 0.43" childclass="loose">
      <joint/>
      <geom type="sphere" size="0.03"/>
    </body>
    <body name="tray" pos="0.2 0.3 0.42" euler="0 0 0.2" mocap="true">
      <geom type="box" size="0.1 0.05 0.01" pos="0 0 0.01"/>
    </body>
    <body name="marker" pos="0.1 0.1 0.1">
      <freejoint/>
      <geom type="sphere" size="0.01" contype="0" conaffinity="0"/>
    </body>
    <body name="door" pos="1 0 0.5">
      <joint name="hinge" axis="0 0 1"/>
      <geom type="box" size="0.01 0.3 0.4" pos="0 0.3 0"/>
    </body>
    <body name="lidded" pos="0.8 0.2 0.45">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05"/>
      <body name="lid" pos="0 0 0.05">
        <joint name="lid_hinge" axis="1 0 0"/>
        <geom type="box" size="0.05 0.05 0.005"/>
      </body>
    </body>
    <body name="cart" pos="-0.5 0 0">
      <geom type="box" size="0.1 0.1 0.1"/>
      <body name="rider" pos="0 0 0.2">
        <freejoint/>
        <geom type="sphere" size="0.05"/>
      </body>
    </body>
    <body name="arm">
      <joint name="shoulder" axis="0 0 1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/>
    </body>
  </worldbody>
</mujoco>"#;

fn props(name: &str) -> PathBuf {
    let path = scratch(name).join("props.xml");
    std::fs::write(&path, PROPS).unwrap();
    path
}

fn body<'a>(bodies: &'a [batchplan::Body], name: &str) -> &'a batchplan::Body {
    bodies
        .iter()
        .find(|b| b.name == name)
        .unwrap_or_else(|| panic!("no body '{name}'"))
}

fn names(bodies: &[batchplan::Body]) -> Vec<&str> {
    bodies.iter().map(|b| b.name.as_str()).collect()
}

/// The one shape of a body that has one.
fn only(body: &batchplan::Body) -> &Obstacle {
    assert_eq!(body.shapes.len(), 1, "{}: {:?}", body.name, body.shapes);
    &body.shapes[0]
}

fn same_turn(a: Quat, b: Quat) -> bool {
    a.dot(b).abs() > 1.0 - 1e-6
}

/// The message of the load error `result` is, after checking it says `why` and names `path`.
fn refused<T: std::fmt::Debug>(
    result: batchplan::error::Result<T>,
    path: &std::path::Path,
    why: &str,
) -> String {
    match result {
        Err(batchplan::Error::Load {
            path: named,
            message,
        }) => {
            assert_eq!(named, path);
            assert!(message.contains(why), "{message}");
            message
        }
        other => panic!("a load error, got {other:?}"),
    }
}

/// The props are the bodies, by name and in file order, each with its frame as the file places it
/// and its shapes exact in that frame and, placed there, in the world: a cylinder turned and offset
/// in its body, a capsule two bodies down. The table, the shelf, the door, the lidded box, the
/// rider on the cart, the arm and the floor are not bodies.
#[test]
fn a_scenes_rigid_bodies_load_by_name_with_their_shapes_in_their_frames() {
    let bodies = World::bodies(props("bodies"), &SdfOptions::default()).unwrap();
    assert_eq!(
        names(&bodies),
        [
            "box", "can", "stack", "crate", "puck", "ball", "tray", "marker"
        ]
    );

    let boxed = body(&bodies, "box");
    assert!(boxed.pose.position.distance(Vec3::new(0.5, 0.1, 0.45)) < 1e-6);
    assert!(same_turn(
        boxed.pose.rotation,
        Quat::from_rotation_z(std::f32::consts::FRAC_PI_4)
    ));
    let stack = body(&bodies, "stack");
    assert!(same_turn(stack.pose.rotation, Quat::from_rotation_z(0.5)));
    let tray = body(&bodies, "tray");
    assert!(tray.pose.position.distance(Vec3::new(0.2, 0.3, 0.42)) < 1e-6);
    assert!(same_turn(tray.pose.rotation, Quat::from_rotation_z(0.2)));

    // Signed distances by hand, at points in each body's frame: (body, point, distance).
    let (inner, tip) = (Quat::from_rotation_y(0.4), Quat::from_rotation_x(0.3));
    let capsule = Vec3::new(0.1, 0.0, 0.0)
        + inner * (Vec3::new(0.0, 0.05, 0.0) + tip * Vec3::new(0.0, 0.0, 0.02));
    let turned = inner * tip;
    let can = Vec3::new(0.01, 0.02, 0.03);
    let cases = [
        ("box", Vec3::new(0.05, 0.0, 0.0), 0.03),
        ("box", Vec3::new(0.0, 0.0, 0.1), 0.06),
        ("box", Vec3::new(0.01, 0.0, 0.0), -0.01),
        // The cylinder's axis is the body's y, a quarter turn about x from its own z.
        ("can", can + Vec3::new(0.0, 0.08, 0.0), 0.03),
        ("can", can + Vec3::new(0.05, 0.0, 0.0), 0.02),
        ("can", can + Vec3::new(0.0, 0.0, 0.04), 0.01),
        ("can", can, -0.03),
        ("stack", capsule + turned * Vec3::new(0.0, 0.0, 0.08), 0.02),
        ("stack", capsule + turned * Vec3::new(0.03, 0.0, 0.0), 0.02),
        ("stack", capsule, -0.01),
        ("ball", Vec3::new(0.05, 0.0, 0.0), 0.02),
        ("tray", Vec3::new(0.0, 0.0, 0.05), 0.03),
        ("tray", Vec3::new(0.15, 0.0, 0.01), 0.05),
    ];
    for (name, local, wanted) in cases {
        let b = body(&bodies, name);
        let read = only(b).distance(local).value;
        assert!(
            (read - wanted).abs() < 1e-5,
            "{name} at {local}: {read}, not {wanted}"
        );
        let placed = b.at(b.pose);
        let world = b.pose.position + b.pose.rotation * local;
        let read = placed[0].distance(world).value;
        assert!(
            (read - wanted).abs() < 1e-5,
            "{name} placed, at {world}: {read}, not {wanted}"
        );
    }
}

/// Placed anywhere, a body's shapes keep their distances at points carried with it.
#[test]
fn a_body_placed_carries_every_shape_with_it() {
    let bodies = World::bodies(props("placed"), &SdfOptions::default()).unwrap();
    let can = body(&bodies, "can");
    assert!(
        only(can).pose().position.length() > 0.01,
        "the cylinder sits off its body's origin"
    );
    let moved = Pose::new(
        Vec3::new(-0.2, 0.7, 1.1),
        Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 1.3),
    );
    let mut checked = 0;
    for b in &bodies {
        let placed = b.at(moved);
        assert_eq!(placed.len(), b.shapes.len());
        for (shape, there) in b.shapes.iter().zip(&placed) {
            for k in 0..27 {
                let step = |i: i32| (i - 1) as f32 * 0.04;
                let local =
                    shape.pose().position + Vec3::new(step(k % 3), step(k / 3 % 3), step(k / 9));
                let (here, carried) = (
                    shape.distance(local).value,
                    there
                        .distance(moved.position + moved.rotation * local)
                        .value,
                );
                assert!(
                    (here - carried).abs() < 1e-5,
                    "{}: {here} at {local}, {carried} carried",
                    b.name
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= 27 * 7, "{checked} points");
}

/// What a file fixes in place is `World::load`'s, what moves is `World::bodies`', and together
/// they hold each thing once, by its name: a floor, a jointless table, a free mug and a mocap
/// hand.
#[test]
fn a_scene_is_its_fixed_world_and_its_bodies_each_thing_once() {
    let path = scratch("split").join("scene.xml");
    std::fs::write(
        &path,
        r#"<mujoco><worldbody>
      <geom name="floor" type="plane" size="1 1 0.1"/>
      <body name="table" pos="0.5 0 0.2"><geom type="box" size="0.3 0.3 0.2"/></body>
      <body name="mug" pos="0.5 0 0.45"><freejoint/><geom type="cylinder" size="0.04 0.05"/></body>
      <body name="hand" pos="0 0.5 0.5" mocap="true"><geom type="sphere" size="0.05"/></body>
    </worldbody></mujoco>"#,
    )
    .unwrap();
    let fixed = World::load(&path, &SdfOptions::default()).unwrap();
    let bodies = World::bodies(&path, &SdfOptions::default()).unwrap();
    assert_eq!(names(&bodies), ["mug", "hand"]);
    let mut world = fixed;
    for b in &bodies {
        world.add_body(b, b.pose);
    }
    assert_eq!(world.obstacles.len(), 4, "{:?}", world.obstacles);
    // A point inside each thing and nothing else: exactly one obstacle holds it, the one named
    // for it.
    let inside = [
        ("floor", Vec3::new(2.0, 2.0, -0.02)),
        ("table", Vec3::new(0.5, 0.0, 0.1)),
        ("mug", Vec3::new(0.5, 0.0, 0.45)),
        ("hand", Vec3::new(0.0, 0.5, 0.5)),
    ];
    for (thing, p) in inside {
        let holding: Vec<ObstacleId> = (0..world.obstacles.len())
            .filter(|&k| world.obstacles[k].distance(p).value < 0.0)
            .map(ObstacleId)
            .collect();
        assert_eq!(holding, world.named(thing), "{thing}: {:?}", world.names);
    }
}

/// A free body whose frame MuJoCo moves to its inertial frame is refused, by either spelling and
/// either joint, naming the body; a `<freejoint align="false"/>` keeps its frame, and so does a
/// free body with children, which MuJoCo does not align. Fixed things are not aligned: the world
/// and the robot load.
#[test]
fn bodies_whose_frames_move_to_their_inertia_are_refused() {
    let dir = scratch("align");
    let scene = |name: &str, compiler: &str, joint: &str, child: &str| {
        let path = dir.join(format!("{name}.xml"));
        let text = format!(
            r#"<mujoco>{compiler}<worldbody>
              <body name="can" pos="0.4 0 0.4">{joint}
                <geom type="cylinder" size="0.03 0.05" pos="0.02 0 0"/>{child}
              </body>
            </worldbody></mujoco>"#
        );
        std::fs::write(&path, text).unwrap();
        path
    };
    let global = r#"<compiler alignfree="true"/>"#;
    let refusals = [
        (scene("global", global, "<freejoint/>", ""), "alignfree"),
        (
            scene("joint", global, r#"<joint type="free"/>"#, ""),
            "alignfree",
        ),
        (
            scene("own", "", r#"<freejoint align="true"/>"#, ""),
            "align=\"true\"",
        ),
    ];
    let limits = ["x", "y", "z"].map(|axis| {
        let limit = JointLimits {
            position: Some([-1.0, 1.0]),
            ..Default::default()
        };
        (format!("can_joint0_{axis}"), limit)
    });
    let free_robot = RobotOptions {
        joint_limits: limits.into_iter().collect(),
        ..no_spheres()
    };
    for (path, by) in &refusals {
        let message = refused(World::bodies(path, &SdfOptions::default()), path, by);
        assert!(message.contains("'can'"), "{message}");
        assert_eq!(
            World::load(path, &SdfOptions::default())
                .unwrap()
                .obstacles
                .len(),
            0
        );
        Robot::load(path, &free_robot).unwrap();
    }
    let child = r#"<body name="cap" pos="0 0 0.06"><geom type="sphere" size="0.01"/></body>"#;
    let kept = [
        scene("off", global, r#"<freejoint align="false"/>"#, ""),
        scene("parent", global, "<freejoint/>", child),
        scene("unset", "", "<freejoint/>", ""),
    ];
    for path in &kept {
        let bodies = World::bodies(path, &SdfOptions::default()).unwrap();
        assert!(
            body(&bodies, "can")
                .pose
                .position
                .distance(Vec3::new(0.4, 0.0, 0.4))
                < 1e-6
        );
    }
}

/// Two unit cubes 2 units apart along x, in one mesh.
fn two_cubes() -> String {
    use std::fmt::Write;

    let mut obj = String::new();
    for x in [-1.5f32, 1.5] {
        for i in 0..8 {
            let corner = |bit: u32, at: f32| if i & bit != 0 { at + 0.5 } else { at - 0.5 };
            let (cx, cy, cz) = (corner(4, x), corner(2, 0.0), corner(1, 0.0));
            writeln!(obj, "v {cx} {cy} {cz}").expect("a String takes every write");
        }
    }
    let faces = [
        [1, 3, 4],
        [1, 4, 2],
        [5, 6, 8],
        [5, 8, 7],
        [1, 2, 6],
        [1, 6, 5],
        [3, 7, 8],
        [3, 8, 4],
        [1, 5, 7],
        [1, 7, 3],
        [2, 4, 8],
        [2, 8, 6],
    ];
    for base in [0, 8] {
        for [a, b, c] in faces {
            let (a, b, c) = (a + base, b + base, c + base);
            writeln!(obj, "f {a} {b} {c}").expect("a String takes every write");
        }
    }
    obj
}

/// A mesh prop is a distance grid of the mesh's convex hull, laid out as the options ask: the gap
/// between its two cubes reads solid.
#[test]
fn a_mesh_body_is_a_grid_of_its_hull() {
    let dir = scratch("mesh-body");
    std::fs::write(dir.join("cubes.obj"), two_cubes()).unwrap();
    let path = dir.join("scene.xml");
    std::fs::write(
        &path,
        r#"<mujoco>
      <asset><mesh name="cubes" file="cubes.obj" scale="0.02 0.02 0.02"/></asset>
      <worldbody>
        <body name="part" pos="0.5 0 0.3">
          <freejoint/>
          <geom type="mesh" mesh="cubes" pos="0 0.1 0"/>
        </body>
      </worldbody>
    </mujoco>"#,
    )
    .unwrap();
    let grids = SdfOptions {
        voxel: 0.004,
        padding: 0.06,
    };
    let bodies = World::bodies(&path, &grids).unwrap();
    let part = only(body(&bodies, "part"));
    let Obstacle::Sdf { grid, center, .. } = part else {
        panic!("a grid, got {part:?}");
    };
    assert_eq!(grid.voxel(), grids.voxel);
    assert!(center.distance(Vec3::new(0.0, 0.1, 0.0)) < 1e-6, "{center}");
    // The cubes span x in [-0.04, -0.02] and [0.02, 0.04]: the hull fills the gap between them.
    let middle = part.distance(Vec3::new(0.0, 0.1, 0.0)).value;
    assert!(middle < -0.005, "the gap reads {middle}");
    let above = part.distance(Vec3::new(0.03, 0.1, 0.06)).value;
    assert!(
        (0.044..=0.05 + 1e-4).contains(&above),
        "5 cm above reads {above}"
    );
}

/// A body's geoms take their default classes as `World::load`'s do, from the body's `childclass`
/// and their own `class`, and geoms that collide with nothing are left out; a joint's class, or
/// its body's `childclass`, may make it free.
#[test]
fn bodies_take_their_classes_and_leave_out_what_never_collides() {
    let path = props("classes");
    let bodies = World::bodies(&path, &SdfOptions::default()).unwrap();
    let crate_box = only(body(&bodies, "crate"));
    let world = World::load(&path, &SdfOptions::default()).unwrap();
    for shape in [crate_box, &world.obstacles[2]] {
        let Obstacle::Cuboid { half_extents, .. } = shape else {
            panic!("the class's box, got {shape:?}");
        };
        assert!(half_extents.distance(Vec3::new(0.02, 0.03, 0.04)) < 1e-7);
    }
    let puck = only(body(&bodies, "puck"));
    assert!(matches!(puck, Obstacle::Cylinder { radius, .. } if *radius == 0.04));
    let ball = only(body(&bodies, "ball"));
    assert!(matches!(ball, Obstacle::Sphere { radius, .. } if *radius == 0.03));
    let marker = body(&bodies, "marker");
    assert!(marker.shapes.is_empty(), "{:?}", marker.shapes);
    assert!(marker.at(Pose::IDENTITY).is_empty());
}

/// `World::load` reads what the file fixes in place: the floor and the colliding geoms of the
/// bodies without joints but the mocap tray, the table's and the shelf's with its turned bracket,
/// in the world. The cart is no such body: what rides it is free.
#[test]
fn a_scene_with_bodies_loads_its_fixed_world() {
    let world = World::load(props("fixed"), &SdfOptions::default()).unwrap();
    assert_eq!(world.obstacles.len(), 4, "{:?}", world.obstacles);
    let reads = |k: usize, p: Vec3| world.obstacles[k].distance(p).value;
    assert!(reads(0, Vec3::new(0.3, 0.2, 0.0)).abs() < 1e-6, "the floor");
    assert!(
        (reads(1, Vec3::new(0.6, 0.0, 0.45)) - 0.05).abs() < 1e-6,
        "the table"
    );
    // The shelf's box is 0.1 up its body's z, which is turned 0.2 about x.
    let shelf = Quat::from_rotation_x(0.2);
    let (origin, up) = (Vec3::new(0.9, 0.5, 0.3), shelf * Vec3::Z);
    assert!(
        (reads(2, origin + up * 0.2) - 0.06).abs() < 1e-6,
        "the shelf"
    );
    // The bracket's ball, 3 cm along its body's x, turned 0.5 about z in the shelf's frame.
    let bracket = origin
        + shelf
            * (Vec3::new(0.0, 0.1, 0.0) + Quat::from_rotation_z(0.5) * Vec3::new(0.03, 0.0, 0.0));
    assert!(
        (reads(3, bracket + up * 0.05) - 0.03).abs() < 1e-6,
        "the bracket"
    );
}

/// A mocap body without a name stays in the fixed world, which has its geometry, since nothing
/// could place it; a free one fails the load, as it fails `World::load`. A scene in OpenUSD that
/// cannot be read fails as `World::load` fails it, with or without the `usd` feature.
#[test]
fn unnamed_bodies_and_usd_scenes_are_not_bodies() {
    let dir = scratch("unnamed");
    let path = dir.join("scene.xml");
    std::fs::write(
        &path,
        r#"<mujoco>
      <worldbody>
        <body pos="0.5 0 0.1" mocap="true"><geom type="sphere" size="0.05"/></body>
        <body name="ball" pos="0.3 0 0.1"><freejoint/><geom type="sphere" size="0.05"/></body>
      </worldbody>
    </mujoco>"#,
    )
    .unwrap();
    let bodies = World::bodies(&path, &SdfOptions::default()).unwrap();
    assert_eq!(names(&bodies), ["ball"]);
    let world = World::load(&path, &SdfOptions::default()).unwrap();
    assert_eq!(world.obstacles.len(), 1, "the unnamed mocap ball");

    let free = dir.join("free.xml");
    std::fs::write(
        &free,
        r#"<mujoco><worldbody>
      <body pos="0.3 0 0.1"><freejoint/><geom type="sphere" size="0.05"/></body>
    </worldbody></mujoco>"#,
    )
    .unwrap();
    refused(
        World::bodies(&free, &SdfOptions::default()),
        &free,
        "need names",
    );
    refused(
        World::load(&free, &SdfOptions::default()),
        &free,
        "need names",
    );
    let usd = dir.join("scene.usda");
    let why = refused(World::load(&usd, &SdfOptions::default()), &usd, "");
    refused(World::bodies(&usd, &SdfOptions::default()), &usd, &why);
}
