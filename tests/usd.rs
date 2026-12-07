//! OpenUSD loading (feature `usd`): UsdPhysics conventions on handwritten fixtures, newton-assets
//! robots against the MJCF they were converted from, and scenes as worlds.
#![cfg(feature = "usd")]

#[path = "../examples/common/mod.rs"]
mod common;

use std::f32::consts::{FRAC_PI_2, PI};

use batchplan::rng::Rng;
use batchplan::{
    CollisionWeights, Device, JointState, Pose, Robot, RobotOptions, SdfOptions, TorqueOptions,
    World, WorldId,
};
use glam::{DAffine3, DMat3, DVec3, Quat, Vec3};

fn affine(p: Pose) -> DAffine3 {
    DAffine3::from_rotation_translation(p.rotation.as_dquat(), p.position.as_dvec3())
}

fn difference(a: DAffine3, b: DAffine3) -> f64 {
    let rot = (a.matrix3 - b.matrix3)
        .to_cols_array()
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()));
    rot.max((a.translation - b.translation).length())
}

/// A pose authored in a Y-up, centimeter stage, as a Z-up pose in meters.
fn from_stage(stage: DAffine3) -> DAffine3 {
    let up = DMat3::from_rotation_x(std::f64::consts::FRAC_PI_2);
    DAffine3 {
        matrix3: up * stage.matrix3,
        translation: up * stage.translation * 0.01,
    }
}

#[test]
fn usd_follows_physics_conventions() {
    let t = |x: f64, y: f64, z: f64| DAffine3::from_translation(DVec3::new(x, y, z));
    let ry = |a: f64| DAffine3::from_rotation_y(a);
    let rz = |a: f64| DAffine3::from_rotation_z(a);
    for (variants, reach) in [
        (vec![], 25.0),
        (vec![("reach".to_string(), "short".to_string())], 20.0),
    ] {
        let options = RobotOptions {
            variants,
            ..Default::default()
        };
        let robot = Robot::load(common::asset("usd/arm.usda"), &options).unwrap();
        // Finger and thumb mimic the shoulder, so they are not planning joints.
        assert_eq!(robot.joint_names(), ["shoulder", "elbow"]);
        let right = std::f32::consts::FRAC_PI_2;
        assert_eq!(robot.lower(), [-right, 0.0]);
        assert!((robot.upper()[0] - right).abs() < 1e-6 && (robot.upper()[1] - 0.05).abs() < 1e-7);
        let mut rng = Rng::new(9);
        for _ in 0..50 {
            let q: Vec<f32> = (0..2)
                .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
                .collect();
            let (s, e) = (f64::from(q[0]), f64::from(q[1]) * 100.0);
            let base = t(0.0, 10.0, 0.0);
            // localPos1 = (-10, 0, 0): the body sits 10 cm from the joint along its x axis.
            let upper = base * t(0.0, 5.0, 0.0) * ry(s) * t(10.0, 0.0, 0.0);
            // Authored from forearm (body0) to upper (body1): the forearm slides back as it opens.
            let forearm = upper * t(reach - e, 0.0, 0.0);
            // NewtonMimicAPI: finger = 10 deg + 2 shoulder. PhysxMimicJointAPI with gearing -1:
            // thumb = shoulder.
            let finger = forearm * t(5.0, 0.0, 0.0) * rz(10f64.to_radians() + 2.0 * s);
            let thumb = forearm * t(5.0, 0.0, 2.0) * rz(s);
            for (link, expected) in [
                ("base", base),
                ("upper", upper),
                ("forearm", forearm),
                ("finger", finger),
                ("thumb", thumb),
            ] {
                let got = affine(robot.link_pose(&q, link).unwrap());
                let err = difference(got, from_stage(expected));
                assert!(
                    err < 1e-5,
                    "{link} off by {err} at q = {q:?} (reach {reach})"
                );
            }
        }
        // The instanced collider under the forearm counts as its geometry.
        let spheres = &robot.collision_model().spheres;
        for link in ["base", "upper", "forearm"] {
            assert!(spheres.contains_key(link), "no spheres on {link}");
        }
    }
}

#[test]
fn newton_ur5e_matches_the_mjcf_it_was_converted_from() {
    let options = RobotOptions {
        torque: Some(TorqueOptions::default()),
        ..Default::default()
    };
    let usd = Robot::load(
        common::asset("newton/universal_robots_ur5e/usd_structured/ur5e.usda"),
        &options,
    )
    .unwrap();
    let mjcf = Robot::load(
        common::asset("menagerie/universal_robots_ur5e/ur5e.xml"),
        &options,
    )
    .unwrap();
    assert_eq!(usd.joint_names(), mjcf.joint_names());
    // USD authors these limits as +-360.00027 degrees; MJCF as +-6.28319 rad.
    for j in 0..6 {
        assert!(
            (usd.lower()[j] - mjcf.lower()[j]).abs() < 1e-4
                && (usd.upper()[j] - mjcf.upper()[j]).abs() < 1e-4
        );
    }
    let mut rng = Rng::new(4);
    let mut worst = 0.0f64;
    for _ in 0..100 {
        let q: Vec<f32> = (0..6).map(|_| rng.range(-3.0, 3.0)).collect();
        for link in [
            "shoulder_link",
            "upper_arm_link",
            "forearm_link",
            "wrist_1_link",
            "wrist_2_link",
            "wrist_3_link",
        ] {
            worst = worst.max(difference(
                affine(usd.link_pose(&q, link).unwrap()),
                affine(mjcf.link_pose(&q, link).unwrap()),
            ));
        }
    }
    assert!(worst < 1e-5, "USD and MJCF UR5e differ by {worst}");
    assert!(
        !usd.collision_model().spheres.is_empty(),
        "capsule colliders give spheres"
    );
    // Their masses, armature and torque limits: the torques that move them alike.
    assert_eq!(usd.torque_limits(), mjcf.torque_limits());
    let mut worst = 0.0f32;
    for _ in 0..100 {
        let mut draw =
            |lo: f32, hi: f32| -> Vec<f32> { (0..6).map(|_| rng.range(lo, hi)).collect() };
        let state = JointState {
            position: draw(-3.0, 3.0),
            velocity: draw(-2.0, 2.0),
            acceleration: draw(-10.0, 10.0),
        };
        let (a, b) = (usd.torque(&state).unwrap(), mjcf.torque(&state).unwrap());
        let largest = b.iter().fold(0.0f32, |m, t| m.max(t.abs()));
        assert!(largest > 1.0, "the state needs torque");
        let gap = a
            .iter()
            .zip(&b)
            .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        worst = worst.max(gap / largest);
    }
    assert!(
        worst < 1e-4,
        "USD and MJCF UR5e torques differ by {worst} of the largest"
    );
}

#[test]
fn newton_2f85_closes_its_four_bars() {
    let robot = Robot::load(
        common::asset("newton/robotiq_2f85_v4/usd_structured/Dual_wrist_camera.usda"),
        &RobotOptions::default(),
    )
    .unwrap();
    // right_driver_joint follows left_driver_joint through NewtonMimicAPI; each finger's spring
    // link and follower follow it around the four-bar its spherical joint closes, so the gripper
    // has one planned joint.
    assert_eq!(robot.joint_names(), ["left_driver_joint"]);
    let mut q = robot.default_q().to_vec();
    let before = robot.link_pose(&q, "right_driver").unwrap();
    q[0] = 0.5;
    let after = robot.link_pose(&q, "right_driver").unwrap();
    assert!(
        (before.rotation.angle_between(after.rotation) - 0.5).abs() < 1e-3,
        "the right driver does not follow"
    );
    // Closing over the 0.8 rad Menagerie gives its fingers brings the pads together by the
    // gripper's 85 mm stroke.
    let gap = |x: f32| {
        let pad = |side: &str| {
            robot
                .link_pose(&[x], &format!("{side}_pad"))
                .unwrap()
                .position
        };
        (pad("left") - pad("right")).length()
    };
    let stroke = gap(0.0) - gap(0.8);
    assert!(
        (0.08..0.09).contains(&stroke),
        "the pads close by {stroke} m"
    );
    assert!(
        (0..8).all(|k| gap(0.1 * k as f32) > gap(0.1 * (k + 1) as f32)),
        "the pads do not close steadily"
    );
    // Mesh colliders from the binary geometry layer give spheres.
    assert!(robot.collision_model().spheres.contains_key("base"));
}

#[test]
fn usd_scenes_load_with_schema_defaults() {
    let world = World::load(common::asset("usd/scene.usda"), &SdfOptions::default()).unwrap();
    assert_eq!(
        world.obstacles.len(),
        4,
        "the visual-only sphere has no CollisionAPI"
    );
    let probe = |p: Vec3| {
        world
            .obstacles
            .iter()
            .map(|o| o.distance(p).value)
            .fold(f32::INFINITY, f32::min)
    };
    // Floor: a default cube (size 2) scaled to 2 m x 2 cm x 2 m, its top at z = 0.
    assert!(probe(Vec3::new(0.2, 0.3, 0.0)).abs() < 1e-6);
    // Unauthored sizes in centimeters: sphere radius 1, cylinder radius 1 and height 2 (along
    // the stage's up axis), capsule radius 0.5 and height 1.
    let sphere = Vec3::new(0.5, 0.0, 0.01);
    assert!(
        (probe(sphere) + 0.01).abs() < 1e-6,
        "sphere center is 1 cm inside"
    );
    let post = Vec3::new(0.0, -0.5, 0.01);
    assert!(
        (probe(post + Vec3::new(0.0, 0.0, 0.015)) - 0.005).abs() < 1e-6,
        "cylinder top is 1 cm above its center"
    );
    let pill = Vec3::new(-0.5, 0.0, 0.01);
    assert!(
        (probe(pill) + 0.005).abs() < 1e-6,
        "capsule radius is 0.5 cm"
    );
    // The capsule's axis is the stage's z, which turns into the world's -y.
    assert!((probe(pill + Vec3::new(0.0, 0.0105, 0.0)) - 0.0005).abs() < 1e-6);
}

#[test]
fn franka_usd_converted_from_our_urdf_matches_it() {
    // assets/franka/usd was converted from assets/franka/franka_panda.urdf with NVIDIA's
    // urdf-usd-converter 0.3.3. Link names survive, so the URDF's collision model applies too.
    let urdf = common::panda().unwrap();
    let usd = Robot::load(
        common::asset("franka/usd/panda.usda"),
        &common::panda_options(),
    )
    .unwrap();
    assert_eq!(usd.joint_names(), urdf.joint_names());
    for (a, b) in [
        (usd.lower(), urdf.lower()),
        (usd.upper(), urdf.upper()),
        (usd.max_velocity(), urdf.max_velocity()),
    ] {
        assert!(
            a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5),
            "{a:?} vs {b:?}"
        );
    }
    let links = [
        "panda_link0",
        "panda_link3",
        "panda_link7",
        "panda_link8",
        "panda_hand",
        "panda_leftfinger",
        "ee_link",
    ];
    let mut rng = Rng::new(10);
    let mut worst = 0.0f64;
    let mut q_all = vec![];
    for _ in 0..100 {
        let q: Vec<f32> = (0..7)
            .map(|j| rng.range(urdf.lower()[j], urdf.upper()[j]))
            .collect();
        for link in links {
            worst = worst.max(difference(
                affine(usd.link_pose(&q, link).unwrap()),
                affine(urdf.link_pose(&q, link).unwrap()),
            ));
        }
        q_all.extend(q);
    }
    assert!(worst < 1e-5, "USD and URDF Franka differ by {worst}");
    let (a, b) = (Device::cpu(&usd).unwrap(), Device::cpu(&urdf).unwrap());
    let item_world = vec![WorldId(0); 100];
    let (ea, eb) = (
        a.evaluate(
            &a.upload(&[World::default()]).unwrap(),
            &item_world,
            &q_all,
            &CollisionWeights::NONE,
        )
        .unwrap(),
        b.evaluate(
            &b.upload(&[World::default()]).unwrap(),
            &item_world,
            &q_all,
            &CollisionWeights::NONE,
        )
        .unwrap(),
    );
    assert!(
        ea.self_clearance
            .iter()
            .zip(&eb.self_clearance)
            .all(|(x, y)| (x - y).abs() < 1e-5)
    );
}

#[test]
fn spherical_joints_become_three_revolute_joints() {
    let dir = std::env::temp_dir().join(format!("batchplan-usd-ball-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (cones, upper) in [
        ((45.0, 30.0), [45f32.to_radians(); 3]),
        ((-1.0, 30.0), [PI, FRAC_PI_2, PI]),
    ] {
        let path = dir.join("neck.usda");
        std::fs::write(
            &path,
            format!(
                r#"#usda 1.0
(
    defaultPrim = "robot"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "robot" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{{
    def Xform "base" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {{
        def Cube "box" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {{
            double size = 0.2
        }}
    }}

    def PhysicsFixedJoint "anchor"
    {{
        rel physics:body1 = </robot/base>
    }}

    def Xform "head" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {{
        double3 xformOp:translate = (0, 0, 0.3)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "ball" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {{
            double radius = 0.1
        }}
    }}

    def PhysicsSphericalJoint "neck"
    {{
        rel physics:body0 = </robot/base>
        rel physics:body1 = </robot/head>
        point3f physics:localPos0 = (0, 0, 0.3)
        float physics:coneAngle0Limit = {}
        float physics:coneAngle1Limit = {}
    }}
}}
"#,
                cones.0, cones.1
            ),
        )
        .unwrap();
        let robot = Robot::load(&path, &RobotOptions::default()).unwrap();
        assert_eq!(robot.joint_names(), ["neck_rx", "neck_ry", "neck_rz"]);
        let close = robot
            .upper()
            .iter()
            .zip(upper)
            .all(|(a, b)| (a - b).abs() < 1e-6);
        assert!(
            close,
            "cones {cones:?}: upper {:?}, expected {upper:?}",
            robot.upper()
        );
        // The head turns about the joint, which sits at its centre.
        let q = [0.0, 0.0, 0.5];
        let head = robot.link_pose(&q, "head").unwrap();
        assert!(
            (head.position - Vec3::new(0.0, 0.0, 0.3)).length() < 1e-6,
            "{head:?}"
        );
        assert!(
            head.rotation.dot(Quat::from_rotation_z(0.5)).abs() > 1.0 - 1e-6,
            "{head:?}"
        );
    }
}

/// A rigid body that no joint names moves freely, as a caller places it: it is the stage's one
/// body, its colliders in its own frame wherever the stage has them, in a Y-up centimeter stage
/// under a turned, offset parent. The arm's bodies, which joints name, are links, and a collider
/// outside every body is `World::load`'s.
#[test]
fn a_rigid_body_no_joint_names_is_a_body() {
    let dir = std::env::temp_dir().join(format!("batchplan-usd-bodies-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("props.usda");
    std::fs::write(
        &path,
        r#"#usda 1.0
(
    metersPerUnit = 0.01
    upAxis = "Y"
)

def Xform "scene"
{
    def Xform "arm" (
        prepend apiSchemas = ["PhysicsArticulationRootAPI"]
    )
    {
        def Xform "base" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI"]
        )
        {
            def Cube "box" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            )
            {
                double size = 10
            }
        }

        def PhysicsFixedJoint "anchor"
        {
            rel physics:body1 = </scene/arm/base>
        }

        def Xform "link" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI"]
        )
        {
            double3 xformOp:translate = (0, 20, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]

            def Sphere "ball" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            )
            {
                double radius = 5
            }
        }

        def PhysicsRevoluteJoint "shoulder"
        {
            rel physics:body0 = </scene/arm/base>
            rel physics:body1 = </scene/arm/link>
            point3f physics:localPos0 = (0, 20, 0)
        }
    }

    def Xform "props"
    {
        double3 xformOp:translate = (10, 20, 30)
        float xformOp:rotateY = 30
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateY"]

        def Xform "crate" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI"]
        )
        {
            double3 xformOp:translate = (40, 5, 0)
            float xformOp:rotateZ = 20
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]

            def Cube "a" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            )
            {
                double size = 10
                double3 xformOp:translate = (0, 5, 0)
                uniform token[] xformOpOrder = ["xformOp:translate"]
            }

            def Cube "b" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            )
            {
                double size = 4
                double3 xformOp:translate = (8, 0, 0)
                float xformOp:rotateX = 45
                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
            }
        }
    }

    def Sphere "post" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 3
        double3 xformOp:translate = (-50, 3, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
"#,
    )
    .unwrap();
    let bodies = World::bodies(&path, &SdfOptions::default()).unwrap();
    let names: Vec<&str> = bodies.iter().map(|b| b.name.as_str()).collect();
    assert_eq!(names, ["crate"], "the arm's bodies are links");
    let crate_body = &bodies[0];

    let t = |x: f64, y: f64, z: f64| DAffine3::from_translation(DVec3::new(x, y, z));
    let frame = t(10.0, 20.0, 30.0)
        * DAffine3::from_rotation_y(30f64.to_radians())
        * t(40.0, 5.0, 0.0)
        * DAffine3::from_rotation_z(20f64.to_radians());
    let err = difference(affine(crate_body.pose), from_stage(frame));
    assert!(err < 1e-5, "the crate's frame is off by {err}");

    // Its colliders in its frame, in meters: a 10 cm cube 5 cm up the body's y, a 4 cm cube 8 cm
    // along its x turned 45 degrees about x.
    assert_eq!(crate_body.shapes.len(), 2);
    let turned = Quat::from_rotation_x(45f32.to_radians());
    let local = [
        (0, Vec3::new(0.0, 0.11, 0.0), 0.01),
        (0, Vec3::new(0.0, 0.05, 0.0), -0.05),
        (
            1,
            Vec3::new(0.08, 0.0, 0.0) + turned * Vec3::new(0.0, 0.0, 0.03),
            0.01,
        ),
        (
            1,
            Vec3::new(0.08, 0.0, 0.0) + turned * Vec3::new(0.0, 0.025, 0.0),
            0.005,
        ),
    ];
    for (k, p, wanted) in local {
        let read = crate_body.shapes[k].distance(p).value;
        assert!(
            (read - wanted).abs() < 1e-5,
            "shape {k} at {p}: {read}, not {wanted}"
        );
    }
    // Placed at its pose, each is where the stage has it.
    let placed = crate_body.at(crate_body.pose);
    let stage = [
        frame * t(0.0, 5.0, 0.0),
        frame * t(8.0, 0.0, 0.0) * DAffine3::from_rotation_x(45f64.to_radians()),
    ];
    for (obstacle, expected) in placed.iter().zip(stage) {
        let err = difference(affine(obstacle.pose()), from_stage(expected));
        assert!(err < 1e-5, "{obstacle:?} is off by {err}");
    }

    let world = World::load(&path, &SdfOptions::default()).unwrap();
    assert_eq!(
        world.obstacles.len(),
        1,
        "the post alone: {:?}",
        world.obstacles
    );
    let post = world.obstacles[0].pose().position;
    assert!(post.distance(Vec3::new(-0.5, 0.0, 0.03)) < 1e-6, "{post}");
}
