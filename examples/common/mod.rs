//! Random tabletop worlds shared by the examples and tests.
#![expect(dead_code, reason = "each example and test uses part of it")]

use std::collections::HashMap;
#[cfg(feature = "plan")]
use std::f32::consts::FRAC_PI_2;
use std::f32::consts::PI;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use batchplan::rng::Rng;
use batchplan::{CollisionModel, Device, Obstacle, Part, Pose, Robot, RobotOptions, Shape, World};
#[cfg(feature = "plan")]
use batchplan::{
    CollisionWeights, Contact, Hand, HandConstraint, IkOptions, IkProblem, PlanProblem,
    ToolPathStop, WorldId,
};
use glam::{Mat3, Quat, Vec3};

// The fixtures that plan, which need batchplan's feature `plan`.
#[cfg(feature = "plan")]
include!("plan.rs");

/// A file under the repository's `assets/`, for the library's examples and tests and for those of
/// a crate of the repository's workspace, a directory below, which includes this file.
pub fn asset(path: &str) -> String {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = match manifest.join("assets").is_dir() {
        true => manifest,
        false => manifest
            .parent()
            .expect("a crate of the workspace is a directory of it"),
    };
    format!("{}/assets/{path}", root.display())
}

/// The Franka Panda with its fingers held open, a 10 cm tool frame below the hand as the IK
/// frame, and hand-tuned collision spheres converted from cuRobo.
pub fn panda_options() -> RobotOptions {
    let fingers = [
        ("panda_finger_joint1".to_string(), 0.04),
        ("panda_finger_joint2".to_string(), 0.04),
    ];
    RobotOptions {
        ee_links: vec!["ee_link".into()],
        lock_joints: HashMap::from(fingers),
        default_q: panda_ready(),
        collision_model: Some(
            CollisionModel::load(asset("franka/panda_collision.json")).expect("Panda spheres"),
        ),
        ..Default::default()
    }
}

/// The Panda's ready pose by joint name: what `panda_options` gives as its `default_q`.
pub fn panda_ready() -> HashMap<String, f32> {
    let ready = [0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8].iter().enumerate();
    ready
        .map(|(k, &q)| (format!("panda_joint{}", k + 1), q))
        .collect()
}

pub fn panda() -> Result<Robot, batchplan::Error> {
    Robot::load(asset("franka/franka_panda.urdf"), &panda_options())
}

/// The Panda's finger joints closed, the pads touching: with the fingers held open 8 cm apart
/// (`panda_options`), what `GripperCalibration::closed` takes for its hand.
pub fn panda_closed() -> HashMap<String, f32> {
    let closed = ["panda_finger_joint1", "panda_finger_joint2"].map(|j| (j.to_string(), 0.0));
    HashMap::from(closed)
}

/// The GPU device `Device::gpu` makes, or one on Mesa's llvmpipe by name where `Device::gpu`
/// left it out as a software renderer, as on CI. Any other error stays.
pub fn gpu(robot: &Robot) -> Result<Device, batchplan::Error> {
    Device::gpu(robot).or_else(|e| match e.to_string().contains("software renderer") {
        true => Device::gpu_named(robot, "llvmpipe"),
        false => Err(e),
    })
}

/// A CPU device for `robot`, and a GPU device when there is an adapter ([`gpu`]). Without one,
/// tests skip the GPU unless `BATCHPLAN_REQUIRE_GPU` is set.
pub fn devices(robot: &Robot) -> Vec<Device> {
    let mut devices = vec![Device::cpu(robot).unwrap()];
    match gpu(robot) {
        Ok(gpu) => devices.push(gpu),
        Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => eprintln!("skipping GPU: {e}"),
        Err(e) => panic!("no GPU: {e}"),
    }
    devices
}

/// A configuration of `robot` within its joints' limits, drawn from `rng` joint by joint.
pub fn random_q(robot: &Robot, rng: &mut Rng) -> Vec<f32> {
    (0..robot.dof())
        .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
        .collect()
}

/// A camera at `eye` looking at `target`, in OpenCV axes (x right, y down, z forward), its image's
/// x axis level; looking straight down, along the world's x.
pub fn look_at(eye: Vec3, target: Vec3) -> Pose {
    let forward = (target - eye).normalize();
    let right = forward.cross(Vec3::Z).try_normalize().unwrap_or(Vec3::X);
    let down = forward.cross(right);
    Pose::new(eye, Quat::from_mat3(&Mat3::from_cols(right, down, forward)))
}

/// Summed absolute joint travel over successive configurations in a row-major replay.
pub fn joint_travel(positions: &[f32], dof: usize) -> f64 {
    positions
        .iter()
        .zip(positions.iter().skip(dof))
        .map(|(&a, &b)| (f64::from(b) - f64::from(a)).abs())
        .sum()
}

/// The distance from `p` to the segment from `a` to `b`.
pub fn off_segment(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
    p.distance(a + (b - a) * t)
}

/// The quickest of `rounds` runs of `run`, in milliseconds, and its last result.
pub fn quickest<T>(rounds: usize, mut run: impl FnMut() -> T) -> (f64, T) {
    let mut best = f64::INFINITY;
    let mut last = None;
    for _ in 0..rounds {
        let start = Instant::now();
        last = Some(run());
        best = best.min(start.elapsed().as_secs_f64() * 1e3);
    }
    (best, last.expect("at least one round"))
}

/// An empty directory named for `name` in the temporary directory, a new one at each call, so
/// tests running at once never share one.
pub fn scratch(name: &str) -> PathBuf {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let dir = format!("batchplan-{name}-{}-{call}", std::process::id());
    let dir = std::env::temp_dir().join(dir);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the temporary directory takes a directory");
    dir
}

/// Independent XY carriages, each with an 11 cm collision sphere at its tool centre.
pub fn planar_carts(bases: &[(f32, f32)], hands: Vec<String>) -> Result<Robot, batchplan::Error> {
    use std::fmt::Write;

    let mut urdf = String::from(r#"<robot name="exchange"><link name="base"/>"#);
    let mut model = CollisionModel::default();
    for (i, &(x, y)) in bases.iter().enumerate() {
        write!(
            urdf,
            r#"<link name="rail{i}"/><link name="cart{i}"/>
            <joint name="x{i}" type="prismatic"><parent link="base"/><child link="rail{i}"/>
            <origin xyz="{x} {y} 0"/><axis xyz="1 0 0"/>
            <limit lower="-1.4" upper="1.4" effort="1" velocity="2"/></joint>
            <joint name="y{i}" type="prismatic"><parent link="rail{i}"/><child link="cart{i}"/>
            <axis xyz="0 1 0"/>
            <limit lower="-1.4" upper="1.4" effort="1" velocity="2"/></joint>"#
        )
        .expect("writing XML to a string cannot fail");
        model
            .spheres
            .insert(format!("cart{i}"), vec![[0.0, 0.0, 0.0, 0.11]]);
    }
    urdf.push_str("</robot>");
    Robot::from_urdf(
        &urdf,
        &RobotOptions {
            ee_links: hands,
            collision_model: Some(model),
            ..Default::default()
        },
    )
}

/// Two Pandas 70 cm apart along y, facing +x, as `left_` and `right_` parts: hands 0 and 1, each
/// at its ready pose with its fingers held open.
pub fn two_pandas() -> Result<Robot, batchplan::Error> {
    two_pandas_with(&["left_ee_link", "right_ee_link"])
}

/// [`two_pandas`] with a hand at each of `ee_links`, as a third on a link of one of the arms.
pub fn two_pandas_with(ee_links: &[&str]) -> Result<Robot, batchplan::Error> {
    let bases = [0.35, -0.35].map(|y| Pose::new(Vec3::new(0.0, y, 0.0), Quat::IDENTITY));
    two_pandas_at(bases, ee_links)
}

/// Two Pandas with the same grippers and collision spheres, mounted at the given poses.
pub fn two_pandas_at(bases: [Pose; 2], ee_links: &[&str]) -> Result<Robot, batchplan::Error> {
    let one = panda_options();
    let arm = |prefix: &str, base| Part {
        path: asset("franka/franka_panda.urdf").into(),
        prefix: prefix.into(),
        base,
    };
    let parts = [arm("left_", bases[0]), arm("right_", bases[1])];
    let spheres = one.collision_model.as_ref().expect("Panda spheres");
    let prefixed = |map: &HashMap<String, f32>| -> HashMap<String, f32> {
        let each = ["left_", "right_"].iter();
        each.flat_map(|p| map.iter().map(move |(j, v)| (format!("{p}{j}"), *v)))
            .collect()
    };
    let options = RobotOptions {
        ee_links: ee_links.iter().map(|&link| link.into()).collect(),
        lock_joints: prefixed(&one.lock_joints),
        default_q: prefixed(&one.default_q),
        collision_model: Some(CollisionModel::assemble(&[
            ("left_", spheres),
            ("right_", spheres),
        ])),
        ..Default::default()
    };
    Robot::assemble(&parts, &options)
}

/// Two Pandas 70 cm apart on a torso that turns about the vertical, loaded from a description
/// written here: both hands move on the torso's joint.
pub fn pandas_on_a_torso() -> Robot {
    let panda = std::fs::read_to_string(asset("franka/franka_panda.urdf")).expect("an asset");
    let first = panda.find("<link").expect("the Panda's URDF has links");
    let links = &panda[first..panda.rfind("</robot>").expect("and ends")];
    let meshes = asset("franka/meshes");
    let arm = |prefix: &str, y: f32| {
        let arm = links
            .replace("name=\"", &format!("name=\"{prefix}"))
            .replace("link=\"", &format!("link=\"{prefix}"))
            .replace("filename=\"meshes", &format!("filename=\"{meshes}"));
        format!(
            "{arm}<joint name=\"{prefix}mount\" type=\"fixed\"><parent link=\"torso\"/>\
             <child link=\"{prefix}base_link\"/><origin xyz=\"0 {y} 0\"/></joint>"
        )
    };
    let description = format!(
        "<robot name=\"pandas_on_a_torso\"><link name=\"world\"/><link name=\"torso\"/>\
         <joint name=\"torso_joint\" type=\"revolute\"><parent link=\"world\"/>\
         <child link=\"torso\"/><axis xyz=\"0 0 1\"/>\
         <limit effort=\"87\" lower=\"-1\" upper=\"1\" velocity=\"1\"/></joint>{}{}</robot>",
        arm("left_", 0.35),
        arm("right_", -0.35)
    );
    let file = format!("batchplan-pandas-on-a-torso-{}.urdf", std::process::id());
    let path = std::env::temp_dir().join(file);
    std::fs::write(&path, description).expect("the temporary directory takes a file");
    let one = panda_options();
    let spheres = one.collision_model.as_ref().expect("Panda spheres");
    let locked = ["left_", "right_"].into_iter().flat_map(|prefix| {
        let fingers = one.lock_joints.iter();
        fingers.map(move |(joint, value)| (format!("{prefix}{joint}"), *value))
    });
    let ready = ["left_", "right_"].into_iter().flat_map(|prefix| {
        let joints = one.default_q.iter();
        joints.map(move |(joint, value)| (format!("{prefix}{joint}"), *value))
    });
    let options = RobotOptions {
        ee_links: vec!["left_ee_link".into(), "right_ee_link".into()],
        lock_joints: locked.collect(),
        default_q: ready.collect(),
        collision_model: Some(CollisionModel::assemble(&[
            ("left_", spheres),
            ("right_", spheres),
        ])),
        ..Default::default()
    };
    let robot = Robot::load(&path, &options).expect("two Pandas on a torso load");
    std::fs::remove_file(&path).expect("the file written above");
    robot
}

/// A table at z = 0 (the robot base height) with 2-6 random boxes in front of the robot.
pub fn tabletop(rng: &mut Rng) -> World {
    let mut obstacles = vec![Obstacle::cuboid(
        Vec3::new(0.4, 0.0, -0.02),
        Vec3::new(0.7, 0.8, 0.02),
    )];
    let boxes = 2 + (rng.uniform() * 5.0) as usize;
    for _ in 0..boxes {
        let half = Vec3::new(
            rng.range(0.02, 0.08),
            rng.range(0.02, 0.08),
            rng.range(0.03, 0.2),
        );
        let center = Vec3::new(rng.range(0.3, 0.75), rng.range(-0.5, 0.5), half.z);
        obstacles.push(Obstacle::new(
            Shape::Cuboid { half_extents: half },
            Pose::new(center, Quat::from_rotation_z(rng.range(0.0, PI))),
        ));
    }
    World::new(obstacles)
}

/// The zone the upright reaches start and end in (meters).
pub const ZONE_MIN: Vec3 = Vec3::new(0.30, -0.45, 0.25);
pub const ZONE_MAX: Vec3 = Vec3::new(0.75, 0.45, 0.70);

/// A turntable arm: a continuous joint about z carrying a 40 cm arm along x, and a shoulder.
pub const TURNTABLE: &str = r#"<robot name="turntable">
  <link name="base"/>
  <link name="table"><collision><origin xyz="0.2 0 0.05"/><geometry><box size="0.4 0.06 0.06"/></geometry></collision></link>
  <link name="arm"><collision><origin xyz="0.1 0 0"/><geometry><box size="0.2 0.05 0.05"/></geometry></collision></link>
  <joint name="turn" type="continuous"><parent link="base"/><child link="table"/><origin xyz="0 0 0.1"/><axis xyz="0 0 1"/></joint>
  <joint name="shoulder" type="revolute"><parent link="table"/><child link="arm"/><origin xyz="0.4 0 0.05"/>
    <axis xyz="0 1 0"/><limit lower="-1" upper="1" velocity="2" effort="1"/></joint>
</robot>"#;
