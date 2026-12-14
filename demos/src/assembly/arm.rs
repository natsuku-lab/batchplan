//! The workcell's two-link SCARA. The same stock sizes drive the collision fit and the drawing.

use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI};

use anyhow::{Result, bail, ensure};
use batchplan::glam::{Quat, Vec3};
use batchplan::{
    Device, Frame, JointLimits, Obstacle, Pose, Robot, RobotOptions, Shape, SphereOptions,
};
use urdf_rs::{Axis, Collision, Geometry, Joint, JointLimit, JointType, Link, LinkName};

use crate::Args;

pub(super) const OPEN: f32 = 0.011;
pub(super) const CLOSED: f32 = 0.008;
pub(super) const PARKED: f32 = 0.052;
pub(super) const DOWN: Quat = Quat::from_xyzw(1.0, 0.0, 0.0, 0.0);

pub(super) struct Arm {
    pub device: Device,
    pub full: Device,
    pub links: Vec<Stock>,
}

/// Stock and mounting points on the drawing are in millimeters. Planning uses meters.
pub(super) fn mm(xyz: [f32; 3]) -> Vec3 {
    Vec3::from_array(xyz) / 1000.0
}

pub(super) fn block(center: [f32; 3], size: [f32; 3]) -> Obstacle {
    Obstacle::cuboid(mm(center), mm(size) * 0.5)
}

fn cylinder(x: f32, z: f32, diameter: f32, height: f32) -> Obstacle {
    Obstacle::cylinder(mm([x, 0.0, z]), diameter / 2000.0, height / 2000.0)
}

pub(super) struct Stock {
    pub name: String,
    pub shapes: Vec<Obstacle>,
}

fn body(name: &str, shapes: Vec<Obstacle>) -> Stock {
    Stock {
        name: name.into(),
        shapes,
    }
}

fn joint(
    name: &str,
    links: [&str; 2],
    kind: JointType,
    xyz: [f64; 3],
    yaw: f64,
    limits: [f64; 2],
) -> Joint {
    let axis = match name {
        "front" => [0.0, -1.0, 0.0],
        "back" => [0.0, 1.0, 0.0],
        _ => [0.0, 0.0, 1.0],
    };
    Joint {
        name: name.into(),
        parent: LinkName {
            link: links[0].into(),
        },
        child: LinkName {
            link: links[1].into(),
        },
        axis: Axis {
            xyz: urdf_rs::Vec3(axis),
        },
        joint_type: kind,
        origin: urdf_rs::Pose {
            xyz: urdf_rs::Vec3(xyz),
            rpy: urdf_rs::Vec3([0.0, 0.0, yaw]),
        },
        limit: JointLimit {
            lower: limits[0],
            upper: limits[1],
            velocity: 4.8,
            ..Default::default()
        },
        mimic: None,
        calibration: None,
        dynamics: None,
        safety_controller: None,
    }
}

fn link(part: &Stock) -> Result<Link> {
    let mut collision = vec![];
    for shape in &part.shapes {
        #[expect(
            clippy::wildcard_enum_match_arm,
            reason = "`Shape` is non-exhaustive. The arm uses only boxes and cylinders."
        )]
        let geometry = match shape.shape {
            Shape::Cuboid { half_extents } => Geometry::Box {
                size: urdf_rs::Vec3((half_extents * 2.0).as_dvec3().to_array()),
            },
            Shape::Cylinder {
                radius,
                half_height,
            } => Geometry::Cylinder {
                radius: radius.into(),
                length: f64::from(half_height) * 2.0,
            },
            _ => bail!("unsupported stock on {}", part.name),
        };
        collision.push(Collision {
            geometry,
            origin: urdf_rs::Pose {
                xyz: urdf_rs::Vec3(shape.pose.position.as_dvec3().to_array()),
                ..Default::default()
            },
            name: None,
        });
    }
    Ok(Link {
        name: part.name.clone(),
        inertial: Default::default(),
        visual: vec![],
        collision,
    })
}

fn limits(velocity: f32, acceleration: f32, jerk: f32) -> JointLimits {
    JointLimits {
        velocity: Some(velocity),
        acceleration: Some(acceleration),
        jerk: Some(jerk),
        ..Default::default()
    }
}

pub(super) fn fingers(half_gap: f32) -> HashMap<String, f32> {
    HashMap::from([("front".into(), half_gap), ("back".into(), half_gap)])
}

impl Arm {
    pub fn try_new(args: &Args, finger_mm: u8) -> Result<Self> {
        let mut links = vec![
            body(
                "base",
                vec![
                    block([0.0, 0.0, 16.0], [146.0, 126.0, 32.0]),
                    cylinder(0.0, 110.0, 108.0, 156.0),
                ],
            ),
            body(
                "upper",
                vec![block([110.0, 0.0, 218.0], [310.0, 90.0, 58.0])],
            ),
            body(
                "forearm",
                vec![
                    block([95.0, 0.0, 296.0], [274.0, 84.0, 68.0]),
                    cylinder(190.0, 261.0, 58.0, 10.0),
                    cylinder(190.0, 332.0, 58.0, 10.0),
                ],
            ),
            body("quill", vec![cylinder(0.0, 238.0, 27.0, 340.0)]),
        ];
        let mut joints = vec![
            joint(
                "shoulder",
                ["base", "upper"],
                JointType::Revolute,
                [0.0; 3],
                -FRAC_PI_2,
                [-2.75, 2.75],
            ),
            joint(
                "elbow",
                ["upper", "forearm"],
                JointType::Revolute,
                [0.22, 0.0, 0.0],
                0.0,
                [0.12, 2.72],
            ),
            joint(
                "z",
                ["forearm", "quill"],
                JointType::Prismatic,
                [0.19, 0.0, 0.0],
                0.0,
                [0.008, 0.171],
            ),
            joint(
                "roll",
                ["quill", "wrist"],
                JointType::Revolute,
                [0.0; 3],
                FRAC_PI_2,
                [-PI, PI],
            ),
        ];
        let mut options = RobotOptions {
            ee_links: vec!["tcp".into()],
            frames: vec![Frame::new("tcp", "wrist", Pose::new(Vec3::ZERO, DOWN))],
            default_q: HashMap::from([
                ("shoulder".into(), -0.81),
                ("elbow".into(), 1.96),
                ("z".into(), 0.114),
                ("roll".into(), -1.15),
            ]),
            max_acceleration: 30.0,
            max_jerk: 360.0,
            joint_limits: HashMap::from([("z".into(), limits(0.62, 7.0, 100.0))]),
            spheres: SphereOptions {
                budget: Some(2304),
                voxel_size: 0.003,
                ..Default::default()
            },
            sphere_tolerances: HashMap::from([("wrist".into(), 0.0016)]),
            ..Default::default()
        };
        let adapter = cylinder(0.0, 58.0, 40.0, 20.0);
        if finger_mm == 0 {
            links.push(body(
                "wrist",
                vec![
                    adapter,
                    block([0.0, 0.0, 37.0], [43.0, 22.0, 24.0]),
                    cylinder(-10.0, 12.5, 8.0, 25.0),
                    cylinder(10.0, 12.5, 8.0, 25.0),
                ],
            ));
        } else {
            links.push(body(
                "wrist",
                vec![
                    adapter,
                    block([0.0, 0.0, 37.0], [33.0, 42.0, 24.0]),
                    block([20.0, 0.0, 43.0], [7.0, 16.0, 70.0]),
                ],
            ));
            let width = f32::from(finger_mm);
            for (name, sign) in [("front", -1.0), ("back", 1.0)] {
                let tip = format!("{name}_jaw");
                let y = sign * width / 2.0;
                links.push(body(
                    &tip,
                    vec![
                        block([0.0, y, -1.5], [10.0, width, 5.0]),
                        block([0.0, y + sign * 0.7, 13.0], [10.0, width - 1.4, 24.0]),
                    ],
                ));
                joints.push(joint(
                    name,
                    ["wrist", &tip],
                    JointType::Prismatic,
                    [0.0; 3],
                    0.0,
                    [0.004, 0.013],
                ));
                options
                    .joint_limits
                    .insert(name.into(), limits(0.045, 1.1, 28.0));
                options.sphere_tolerances.insert(tip, 0.0007);
            }
            links.push(body(
                "dispenser",
                vec![
                    block([-6.0, 0.0, 40.0], [5.0, 15.0, 8.0]),
                    cylinder(0.0, 8.0, 1.1, 16.0),
                    cylinder(0.0, 22.0, 7.0, 12.0),
                    cylinder(0.0, 68.25, 16.0, 80.5),
                ],
            ));
            joints.push(joint(
                "extend",
                ["wrist", "dispenser"],
                JointType::Prismatic,
                [0.032, 0.0, -0.027],
                0.0,
                [0.0, f64::from(PARKED)],
            ));
            options
                .joint_limits
                .insert("extend".into(), limits(0.22, 3.0, 45.0));
            options.sphere_tolerances.insert("dispenser".into(), 0.0007);
            options
                .finger_links
                .insert("tcp".into(), vec!["front_jaw".into(), "back_jaw".into()]);
        }
        let description = urdf_rs::Robot {
            name: "SCARA".into(),
            version: None,
            links: links.iter().map(link).collect::<Result<_>>()?,
            joints,
            materials: vec![],
        };
        let urdf = urdf_rs::write_to_string(&description)?;
        let free = Robot::from_urdf(&urdf, &options)?;
        let full = args.device(&free, /* default_gpu */ false)?;
        let robot = if finger_mm == 0 {
            free
        } else {
            // Fit while the fingers and dispenser can move. Lock them only for arm motions.
            options.collision_model = Some(free.collision_model().clone());
            options.lock_joints = fingers(OPEN);
            options.lock_joints.insert("extend".into(), PARKED);
            Robot::from_urdf(&urdf, &options)?
        };
        ensure!(
            robot.joint_names() == ["shoulder", "elbow", "z", "roll"],
            "unexpected arm axes"
        );
        ensure!(
            full.robot().joint_names()[..4] == robot.joint_names()[..],
            "arm order changed"
        );
        ensure!(
            finger_mm == 0 || full.robot().joint_names()[4..] == ["front", "back", "extend"],
            "unexpected tool axes"
        );
        Ok(Self {
            device: full.with_robot(&robot)?,
            full,
            links,
        })
    }
}
