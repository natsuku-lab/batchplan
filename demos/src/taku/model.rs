//! A planar drive, four waist joints and two seven-axis arms. The pinch points sit 15 mm
//! behind the nails, with local z along the fingers.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use batchplan::glam::{Quat, Vec3};
use batchplan::{Frame, JointLimits, Pose, Robot, RobotOptions, SphereOptions, TorqueOptions};
use mesh_loader::Loader;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/dyna_taku");
const SIDES: [&str; 2] = ["left", "right"];
const BASE: [&str; 3] = ["floating_base_x", "floating_base_y", "floating_base_rz"];
const WAIST: [&str; 4] = [
    "folding_low_joint",
    "folding_high_joint",
    "waist_pitch_joint",
    "waist_yaw_joint",
];

pub(super) fn load(opening: f32) -> Result<Robot> {
    let pinch = Pose::new(
        Vec3::new(-0.02852, 0., -0.2325),
        Quat::from_xyzw(1., 0., 0., 0.),
    );
    let frames = SIDES.map(|side| {
        Frame::new(
            format!("{side}_pinch"),
            format!("{side}_wrist_roll_link"),
            pinch,
        )
    });
    let mut o = RobotOptions {
        ee_links: frames.iter().map(|f| f.name.clone()).collect(),
        frames: frames.into(),
        torque: Some(TorqueOptions::default()),
        max_velocity: 1.6,
        max_acceleration: 3.,
        max_jerk: 20.,
        spheres: SphereOptions {
            budget: Some(800),
            ..Default::default()
        },
        ..Default::default()
    };
    for joint in [
        "floating_base_z",
        "floating_base_rx",
        "floating_base_ry",
        "head_pitch_joint",
        "head_roll_joint",
        "head_yaw_joint",
    ] {
        o.lock_joints.insert(joint.into(), 0.);
    }
    for side in SIDES {
        for end in ["back", "front"] {
            for axis in ["steering", "rotate"] {
                o.lock_joints
                    .insert(format!("agv_{side}_{end}_{axis}_joint"), 0.);
            }
        }
        for finger in ["front", "rear"] {
            o.sphere_tolerances
                .insert(format!("{side}_gripper_{finger}_link"), 0.005);
        }
        o.lock_joints
            .insert(format!("{side}_gripper_rear_joint"), opening);
    }
    let limits = |v, a, j| JointLimits {
        velocity: Some(v),
        acceleration: Some(a),
        jerk: Some(j),
        ..Default::default()
    };
    for joint in &BASE[..2] {
        o.joint_limits.insert(
            (*joint).into(),
            JointLimits {
                position: Some([-3., 3.]),
                ..limits(0.6, 0.65, 3.)
            },
        );
    }
    o.joint_limits.insert(BASE[2].into(), limits(0.85, 1.2, 6.));
    for joint in WAIST {
        o.joint_limits.insert(joint.into(), limits(0.8, 1.35, 8.));
    }
    let robot = Robot::load(Path::new(DIR).join("taku.xml"), &o)
        .context("load Taku (run scripts/fetch_taku.py from the repository root)")?;
    ensure!(
        robot.dof() == 21 && robot.joint_names()[..3] == BASE && robot.joint_names()[3..7] == WAIST,
        "expected Taku's planar drive, waist and two arms"
    );
    Ok(robot)
}

// The two visual classes share a link frame. Only claw meshes have local offsets.
// Combine the surfaces so that each link needs just one transform in each scene.
pub(super) fn meshes(rec: &rerun::RecordingStream, roots: &[String]) -> Result<Vec<String>> {
    let root = Path::new(DIR);
    let xml = std::fs::read_to_string(root.join("taku.xml"))?;
    let doc = roxmltree::Document::parse(&xml)?;
    let asset = |kind: &str, name: &str| {
        doc.descendants()
            .find(|n| n.has_tag_name(kind) && n.attribute("name") == Some(name))
            .context("Taku asset")
    };
    let mut links = vec![];
    let bodies = doc.descendants().filter(|n| n.has_tag_name("body"));
    for body in bodies {
        let mut points = vec![];
        let mut normals = vec![];
        let mut faces = vec![];
        let mut colors = vec![];
        let visuals = body.children().filter(|n| {
            n.has_tag_name("geom")
                && matches!(n.attribute("class"), Some("visual" | "dynaclaw_visual"))
        });
        for geom in visuals {
            let mesh = asset("mesh", geom.attribute("mesh").context("visual mesh")?)?;
            let material = asset(
                "material",
                geom.attribute("material").context("visual material")?,
            )?;
            let mut color = [0; 4];
            let rgba = material
                .attribute("rgba")
                .context("material color")?
                .split_whitespace();
            for (channel, value) in color.iter_mut().zip(rgba) {
                *channel = (255. * value.parse::<f32>()?).round() as u8;
            }
            let mut offset = Vec3::ZERO;
            for (i, x) in geom
                .attribute("pos")
                .unwrap_or_default()
                .split_whitespace()
                .enumerate()
            {
                offset[i] = x.parse()?;
            }
            let file = root
                .join("assets")
                .join(mesh.attribute("file").context("mesh file")?);
            for part in Loader::default().load(file)?.meshes {
                let base = u32::try_from(points.len())?;
                normals.resize(points.len() + part.vertices.len(), Vec3::ZERO);
                for &[a, b, c] in &part.faces {
                    let [v0, v1, v2] = [a, b, c].map(|i| Vec3::from(part.vertices[i as usize]));
                    let n = (v1 - v0).cross(v2 - v0);
                    for i in [a, b, c] {
                        normals[(base + i) as usize] += n;
                    }
                }
                faces.extend(part.faces.iter().map(|f| f.map(|i| base + i)));
                points.extend(
                    part.vertices
                        .iter()
                        .map(|&v| (Vec3::from(v) + offset).to_array()),
                );
                colors.resize(points.len(), u32::from_be_bytes(color));
            }
        }
        if !points.is_empty() {
            let name = body.attribute("name").context("Taku link")?;
            let mesh = rerun::Mesh3D::new(points)
                .with_triangle_indices(faces)
                .with_vertex_normals(normals.iter().map(|n| n.normalize_or_zero().to_array()))
                .with_vertex_colors(colors);
            for root in roots {
                rec.log_static(format!("{root}/taku/{name}/mesh"), &mesh)?;
            }
            links.push(name.to_owned());
        }
    }
    Ok(links)
}
