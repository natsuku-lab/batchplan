//! A probe of `servo` through the public interface alone, so the same file builds against two
//! versions of the library and their tables compare run by run. Each robot is in an empty world,
//! without collision spheres but for the two Pandas. The arms (`panda`, `panda-real` at the real
//! Panda's acceleration and jerk limits, `ur5e`, `slide` with a prismatic first joint, `follower`
//! with an elbow that follows another by `<mimic>`, `two-pandas0` and `two-pandas1` for each hand of
//! two Pandas) servo toward: a target out of reach (`far`); a millimeter short of where a plain
//! damped least-squares servo of the example's own ends on that reach (`near`; for the Panda also
//! `near844`, 0.844 m out); across a singular configuration found by search (`through0` to
//! `through3`); 0.3 along the twist weakest there, each way (`along+`, `along-`); back, while
//! moving well outward (`reversal`); and for the Panda, a point it reaches with a rotation it
//! cannot take there (`position-only`). The Panda with only its last joint free (`panda-j7`)
//! turns to a target past the end of that joint's range (`range-end`), back from braking into it
//! (`range-end-back`) and lifts its hand, which that joint cannot (`wrist-up`). The Panda with
//! only a finger free (`panda-finger`) moves the hand, which the finger cannot (`finger-hand`),
//! and the finger toward a target within its travel and one past it (`finger-in`,
//! `finger-past`). The Robotiq 2F-85's right fingertip, a chain through two mimic followers of its
//! one actuated joint, closes a little (`tip-in`) and past its travel (`tip-past`).
//!
//! Each run is at most `--steps` steps (2500) and stops at `Arrived`, once for each damping, and
//! prints one tab-separated line (the header names the columns); lines starting with `#` give
//! each scene's start and target. The last column hashes every commanded state and status, so two
//! builds' runs compare to the bit.
//!
//!   cargo run --release --example servo_probe -- [--robots a,b] [--scenes x,y]
//!       [--dampings 0.05,0.01,0] [--linear 0.1] [--steps 2500]

#[path = "common/mod.rs"]
mod common;

use batchplan::glam::{Quat, Vec3};
use batchplan::rng::Rng;
use batchplan::{
    CollisionModel, Device, Hand, JointState, Pose, Robot, RobotOptions, ServoOptions, ServoStatus,
    World, WorldId,
};

type Result<T> = std::result::Result<T, batchplan::Error>;
type M6 = [[f64; 6]; 6];

/// Within this of the target's position and rotation, a step is at the target, as `servo` reads
/// it (meters and radians).
const AT_TARGET: f32 = 1e-3;
const AT_TARGET_ANGLE: f32 = 1e-2;

#[derive(Clone, Copy)]
enum Kind {
    /// An arm, and whether it is a Panda at its base (which gets `near844` and `position-only`).
    Arm {
        panda: bool,
    },
    Wrist,
    Finger,
    Gripper,
}

struct Subject {
    name: &'static str,
    robot: Robot,
    hand: Hand,
    start: Vec<f32>,
    kind: Kind,
}

struct Scene {
    name: String,
    hand: Hand,
    start: JointState,
    target: Pose,
}

fn bare(mut options: RobotOptions) -> RobotOptions {
    options.collision_model = Some(CollisionModel::default());
    options
}

/// A chain of six turning joints, 0.4 m upper and fore arms, with `first` between its base and
/// its pan joint and `elbow` after its elbow.
fn chain(name: &str, first: &str, elbow: &str) -> Result<Robot> {
    let limit = r#"<limit lower="-2.8" upper="2.8" velocity="2" effort="1"/>"#;
    let urdf = format!(
        r#"<robot name="{name}"><link name="base"/><link name="carriage"/><link name="shoulder"/>
        <link name="upper"/><link name="fore"/><link name="fore2"/><link name="w1"/>
        <link name="w2"/><link name="ee"/>
        {first}
        <joint name="pan" type="revolute"><parent link="carriage"/><child link="shoulder"/>
          <origin xyz="0 0 0.3"/><axis xyz="0 0 1"/>{limit}</joint>
        <joint name="lift" type="revolute"><parent link="shoulder"/><child link="upper"/>
          <axis xyz="0 1 0"/>{limit}</joint>
        <joint name="elbow" type="revolute"><parent link="upper"/><child link="fore"/>
          <origin xyz="0 0 0.4"/><axis xyz="0 1 0"/>{limit}</joint>
        {elbow}
        <joint name="wrist1" type="revolute"><parent link="fore2"/><child link="w1"/>
          <origin xyz="0 0 0.2"/><axis xyz="0 1 0"/>{limit}</joint>
        <joint name="wrist2" type="revolute"><parent link="w1"/><child link="w2"/>
          <origin xyz="0 0 0.08"/><axis xyz="0 0 1"/>{limit}</joint>
        <joint name="wrist3" type="revolute"><parent link="w2"/><child link="ee"/>
          <origin xyz="0 0 0.08"/><axis xyz="1 0 0"/>{limit}</joint></robot>"#
    );
    let options = RobotOptions {
        ee_links: vec!["ee".into()],
        ..bare(RobotOptions::default())
    };
    Robot::from_urdf(&urdf, &options)
}

/// The Panda without spheres, every arm joint locked at its ready pose but `free`, with hands at
/// `ee_links`, and where `free` starts.
fn panda_moving_only(free: &str, ee_links: &[&str]) -> Result<(Robot, Vec<f32>)> {
    let mut options = bare(common::panda_options());
    let ready = std::mem::take(&mut options.default_q);
    options.lock_joints.extend(ready);
    let start = options
        .lock_joints
        .remove(free)
        .expect("a joint of the Panda");
    options.ee_links = ee_links.iter().map(|&l| l.into()).collect();
    let robot = Robot::load(common::asset("franka/franka_panda.urdf"), &options)?;
    Ok((robot, vec![start]))
}

fn subjects() -> Result<Vec<Subject>> {
    let panda = |acceleration: f32, jerk: f32| {
        let options = RobotOptions {
            max_acceleration: acceleration,
            max_jerk: jerk,
            ..bare(common::panda_options())
        };
        Robot::load(common::asset("franka/franka_panda.urdf"), &options)
    };
    let ur5e = Robot::load(
        common::asset("ur5e/ur_description/urdf/ur5e.urdf"),
        &bare(RobotOptions::default()),
    )?;
    let fixed = r#"<joint name="slide" type="fixed"><parent link="base"/><child link="carriage"/>
        </joint>"#;
    let slide = r#"<joint name="slide" type="prismatic"><parent link="base"/>
        <child link="carriage"/><axis xyz="1 0 0"/>
        <limit lower="-0.5" upper="0.5" velocity="0.5" effort="1"/></joint>"#;
    let fixed_at_end = r#"<joint name="slide" type="fixed"><parent link="base"/>
        <child link="carriage"/><origin xyz="0.5 0 0"/></joint>"#;
    let pinned = r#"<joint name="slide" type="prismatic"><parent link="base"/>
        <child link="carriage"/><axis xyz="1 0 0"/>
        <limit lower="0.5" upper="0.5" velocity="0.5" effort="1"/></joint>"#;
    let rigid = r#"<joint name="elbow2" type="fixed"><parent link="fore"/><child link="fore2"/>
        <origin xyz="0 0 0.2"/></joint>"#;
    let follower = r#"<joint name="elbow2" type="revolute"><parent link="fore"/>
        <child link="fore2"/><origin xyz="0 0 0.2"/><axis xyz="0 1 0"/>
        <limit lower="-2.8" upper="2.8" velocity="2" effort="1"/>
        <mimic joint="elbow" multiplier="0.5"/></joint>"#;
    let bent = vec![0.3, 0.6, 1.0, 0.5, 0.3, 0.2];
    let two = common::two_pandas()?;
    let (wrist, wrist_start) = panda_moving_only("panda_joint7", &["ee_link"])?;
    let (finger, finger_start) =
        panda_moving_only("panda_finger_joint1", &["ee_link", "panda_leftfinger"])?;
    let gripper = Robot::load(
        common::asset("robotiq_2f85/robotiq_description/urdf/robotiq_2f_85.urdf"),
        &RobotOptions {
            ee_links: vec!["robotiq_85_right_finger_tip_link".into()],
            ..bare(RobotOptions::default())
        },
    )?;
    let arm = |name, robot: Robot, hand, start: Vec<f32>, panda| Subject {
        name,
        robot,
        hand,
        start,
        kind: Kind::Arm { panda },
    };
    let panda_start = Robot::load(
        common::asset("franka/franka_panda.urdf"),
        &common::panda_options(),
    )?
    .default_q()
    .to_vec();
    let two_start = two.default_q().to_vec();
    Ok(vec![
        arm(
            "panda",
            panda(5.0, 50.0)?,
            Hand(0),
            panda_start.clone(),
            /* panda */ true,
        ),
        arm(
            "panda-real",
            panda(15.0, 7500.0)?,
            Hand(0),
            panda_start,
            /* panda */ true,
        ),
        arm(
            "ur5e",
            ur5e,
            Hand(0),
            vec![0.2, -1.2, 1.6, -1.9, -1.3, 0.4],
            /* panda */ false,
        ),
        arm(
            "slide",
            chain("slide", slide, rigid)?,
            Hand(0),
            [vec![0.1], bent.clone()].concat(),
            /* panda */ false,
        ),
        arm(
            "follower",
            chain("follower", fixed, follower)?,
            Hand(0),
            bent.clone(),
            /* panda */ false,
        ),
        arm(
            "two-pandas0",
            two.clone(),
            Hand(0),
            two_start.clone(),
            /* panda */ false,
        ),
        arm(
            "two-pandas1",
            two,
            Hand(1),
            two_start,
            /* panda */ false,
        ),
        // The slide chain with its slide at the end of its travel, the same arm with the slide
        // fixed there, and with the slide's travel shut to that one place: a joint held at rest
        // in the solve is to move the hand as one that is not there.
        arm(
            "slide-end",
            chain("slide-end", slide, rigid)?,
            Hand(0),
            [vec![0.5], bent.clone()].concat(),
            /* panda */ false,
        ),
        arm(
            "slide-fixed",
            chain("slide-fixed", fixed_at_end, rigid)?,
            Hand(0),
            bent.clone(),
            /* panda */ false,
        ),
        arm(
            "slide-pinned",
            chain("slide-pinned", pinned, rigid)?,
            Hand(0),
            [vec![0.5], bent].concat(),
            /* panda */ false,
        ),
        Subject {
            name: "panda-j7",
            robot: wrist,
            hand: Hand(0),
            start: wrist_start,
            kind: Kind::Wrist,
        },
        Subject {
            name: "panda-finger",
            robot: finger,
            hand: Hand(0),
            start: finger_start,
            kind: Kind::Finger,
        },
        Subject {
            name: "robotiq",
            robot: gripper,
            hand: Hand(0),
            start: vec![0.1],
            kind: Kind::Gripper,
        },
    ])
}

/// Joint `j`'s range, `None` for a continuous joint.
fn range(robot: &Robot, j: usize) -> Option<(f32, f32)> {
    (!robot.continuous()[j]).then(|| (robot.lower()[j], robot.upper()[j]))
}

fn clamp(robot: &Robot, j: usize, q: f32) -> f32 {
    range(robot, j).map_or(q, |(lo, hi)| q.clamp(lo, hi))
}

/// The rotation from `from` to `to`, the shorter way round, as a scaled axis in the world frame.
fn turn(from: Quat, to: Quat) -> Vec3 {
    let turn = to * from.inverse();
    if turn.w < 0.0 { -turn } else { turn }.to_scaled_axis()
}

/// The hand twist `servo` asks at `pose` for `target` (linear, then angular), and whether the hand
/// is at the target.
fn asked(pose: Pose, target: Pose, o: &ServoOptions) -> ([f64; 6], bool) {
    let dp = target.position - pose.position;
    let dr = turn(pose.rotation, target.rotation);
    let cap = |v: Vec3, most: f32| {
        if v.length() > most {
            v * (most / v.length())
        } else {
            v
        }
    };
    let (l, a) = (cap(dp * o.gain, o.linear), cap(dr * o.gain, o.angular));
    let at = dp.length() < AT_TARGET && dr.length() < AT_TARGET_ANGLE;
    ([l.x, l.y, l.z, a.x, a.y, a.z].map(f64::from), at)
}

/// The hand's twist moving from `from` to `to` over `dt`.
fn moved(from: Pose, to: Pose, dt: f32) -> [f64; 6] {
    let (l, a) = (
        (to.position - from.position) / dt,
        turn(from.rotation, to.rotation) / dt,
    );
    [l.x, l.y, l.z, a.x, a.y, a.z].map(f64::from)
}

/// The hand's Jacobian at `q` by central differences of `ee_pose`: 6 rows of one column a joint.
fn jacobian(robot: &Robot, hand: Hand, q: &[f32]) -> Vec<f64> {
    const H: f32 = 1e-3;
    let n = q.len();
    let mut jac = vec![0.0; 6 * n];
    let mut x = q.to_vec();
    for k in 0..n {
        x[k] = q[k] + H;
        let up = robot.ee_pose(&x, hand);
        x[k] = q[k] - H;
        let down = robot.ee_pose(&x, hand);
        x[k] = q[k];
        let column = moved(down, up, 2.0 * H);
        for r in 0..6 {
            jac[r * n + k] = column[r];
        }
    }
    jac
}

/// `J J^T`.
fn gram(jac: &[f64]) -> M6 {
    let n = jac.len() / 6;
    let mut a = [[0.0; 6]; 6];
    for r in 0..6 {
        for c in 0..6 {
            a[r][c] = (0..n).map(|k| jac[r * n + k] * jac[c * n + k]).sum();
        }
    }
    a
}

/// Eigenvalues, ascending, and eigenvectors (columns) of a symmetric 6x6 matrix, by cyclic Jacobi
/// rotations.
fn eig6(mut a: M6) -> ([f64; 6], M6) {
    let mut v = [[0.0; 6]; 6];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..60 {
        let mut off = 0.0;
        for (p, row) in a.iter().enumerate() {
            for (q, x) in row.iter().enumerate() {
                if p != q {
                    off += x * x;
                }
            }
        }
        if off < 1e-40 {
            break;
        }
        for p in 0..5 {
            for q in p + 1..6 {
                if a[p][q] == 0.0 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in &mut a {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
                let (row_p, row_q) = (a[p], a[q]);
                for (k, (x, y)) in row_p.iter().zip(&row_q).enumerate() {
                    a[p][k] = c * x - s * y;
                    a[q][k] = s * x + c * y;
                }
                for row in &mut v {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
            }
        }
    }
    let mut order = [0, 1, 2, 3, 4, 5];
    order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    let values = order.map(|i| a[i][i]);
    let mut vectors = [[0.0; 6]; 6];
    for (k, &i) in order.iter().enumerate() {
        for r in 0..6 {
            vectors[r][k] = v[r][i];
        }
    }
    (values, vectors)
}

/// The damped least-squares joint velocities for `twist`: `J^T (J J^T + damping^2)^-1 twist`.
fn damped(jac: &[f64], twist: &[f64; 6], damping: f64) -> Vec<f64> {
    let n = jac.len() / 6;
    let (s, u) = eig6(gram(jac));
    let mut y = [0.0; 6];
    for k in 0..6 {
        let along: f64 = (0..6).map(|r| u[r][k] * twist[r]).sum();
        for r in 0..6 {
            y[r] += u[r][k] * along / (s[k] + damping * damping);
        }
    }
    (0..n)
        .map(|c| (0..6).map(|r| jac[r * n + c] * y[r]).sum())
        .collect()
}

/// Where a plain damped least-squares servo of the example's own, at `servo`'s default options,
/// its joints within their velocity limits and ranges and nothing else, leaves the hand after
/// `steps` steps toward `target`: a stand-in for where `servo` ends, the same in every build.
fn kinematic_end(robot: &Robot, hand: Hand, start: &[f32], target: Pose, steps: usize) -> Pose {
    let o = ServoOptions::default();
    let mut q = start.to_vec();
    for _ in 0..steps {
        let (twist, at) = asked(robot.ee_pose(&q, hand), target, &o);
        if at {
            break;
        }
        let qdot = damped(&jacobian(robot, hand, &q), &twist, f64::from(o.damping));
        for (j, v) in qdot.iter().enumerate() {
            let most = robot.max_velocity()[j];
            q[j] = clamp(robot, j, q[j] + (*v as f32).clamp(-most, most) * o.dt);
        }
    }
    robot.ee_pose(&q, hand)
}

fn at_rest(position: Vec<f32>) -> JointState {
    JointState {
        velocity: vec![0.0; position.len()],
        acceleration: vec![0.0; position.len()],
        position,
    }
}

fn arm_scenes(s: &Subject, panda: bool) -> Vec<Scene> {
    let (robot, hand, n) = (&s.robot, s.hand, s.robot.dof());
    let scene = |name: &str, start: JointState, target| Scene {
        name: name.into(),
        hand,
        start,
        target,
    };
    let at = robot.ee_pose(&s.start, Hand(hand.0));
    let flat = Vec3::new(at.position.x, at.position.y, 0.0);
    let out = flat.try_normalize().unwrap_or(Vec3::X);
    let far = Pose::new(at.position + 1.5 * out, at.rotation);
    let stretched = kinematic_end(robot, Hand(hand.0), &s.start, far, 4000);
    let reach_out = stretched.position.length();
    let mut scenes = vec![
        scene("far", at_rest(s.start.clone()), far),
        scene(
            "near",
            at_rest(s.start.clone()),
            Pose::new(stretched.position - 1e-3 * out, stretched.rotation),
        ),
    ];
    if panda {
        let target = Pose::new(Vec3::new(0.844, 0.0, 0.335), at.rotation);
        scenes.push(scene("near844", at_rest(s.start.clone()), target));
    }
    // A singular configuration away from full stretch and from the ends of the ranges, found by
    // search: the least smallest singular value of the hand's Jacobian.
    let mut rng = Rng::new(11);
    let sample = |j: usize| match range(robot, j) {
        Some((lo, hi)) => {
            let margin = (0.15 * (hi - lo)).min(0.3);
            (lo + margin, hi - margin)
        }
        None => (-std::f32::consts::PI, std::f32::consts::PI),
    };
    let inside = |q: &[f32]| {
        (0..n).all(|j| {
            let (lo, hi) = sample(j);
            range(robot, j).is_none() || (q[j] > lo && q[j] < hi)
        }) && robot.ee_pose(q, Hand(hand.0)).position.length() < 0.8 * reach_out
    };
    let weakest = |q: &[f32]| {
        eig6(gram(&jacobian(robot, Hand(hand.0), q))).0[0]
            .max(0.0)
            .sqrt()
    };
    let mut best = (f64::INFINITY, s.start.clone());
    for _ in 0..20_000 {
        let q: Vec<f32> = (0..n)
            .map(|j| {
                let (lo, hi) = sample(j);
                rng.range(lo, hi)
            })
            .collect();
        if inside(&q) {
            let sigma = weakest(&q);
            if sigma < best.0 {
                best = (sigma, q);
            }
        }
    }
    let mut scale = 0.2;
    for _ in 0..4000 {
        let q: Vec<f32> = best
            .1
            .iter()
            .map(|v| v + rng.range(-scale, scale))
            .collect();
        let sigma = if inside(&q) {
            weakest(&q)
        } else {
            f64::INFINITY
        };
        if sigma < best.0 {
            best = (sigma, q);
        } else {
            scale = (scale * 0.998f32).max(1e-4);
        }
    }
    let (values, vectors) = eig6(gram(&jacobian(robot, Hand(hand.0), &best.1)));
    let u: [f32; 6] = std::array::from_fn(|r| vectors[r][0] as f32);
    println!(
        "# {} singular: singular values {:?} at {:?}, weakest twist {u:?}; stretched {reach_out} \
         m out",
        s.name,
        values.map(|v| v.max(0.0).sqrt() as f32),
        best.1,
    );
    for k in 0..4 {
        let w: Vec<f32> = (0..n).map(|_| rng.range(-1.0, 1.0)).collect();
        let norm = w.iter().map(|x| x * x).sum::<f32>().sqrt();
        let side = |by: f32| -> Vec<f32> {
            (0..n)
                .map(|j| clamp(robot, j, best.1[j] + by * w[j] / norm))
                .collect()
        };
        let target = robot.ee_pose(&side(0.3), Hand(hand.0));
        scenes.push(scene(&format!("through{k}"), at_rest(side(-0.3)), target));
    }
    // From beside it, 0.3 along the twist its Jacobian gives least, each way.
    let beside: Vec<f32> = best.1.iter().map(|v| v + rng.range(-0.03, 0.03)).collect();
    let from = robot.ee_pose(&beside, Hand(hand.0));
    for (name, by) in [("along+", 0.3f32), ("along-", -0.3)] {
        let target = Pose::new(
            from.position + by * Vec3::new(u[0], u[1], u[2]),
            Quat::from_scaled_axis(by * Vec3::new(u[3], u[4], u[5])) * from.rotation,
        );
        scenes.push(scene(name, at_rest(beside.clone()), target));
    }
    // Moving outward at 0.1 m/s, then sent 5 cm back the other way.
    let jac = jacobian(robot, Hand(hand.0), &s.start);
    let outward = [out.x, out.y, out.z, 0.0, 0.0, 0.0].map(|v| f64::from(v) * 0.1);
    let qdot = damped(&jac, &outward, 1e-3);
    let moving = JointState {
        velocity: (0..n)
            .map(|j| {
                let most = robot.max_velocity()[j];
                (qdot[j] as f32).clamp(-most, most)
            })
            .collect(),
        ..at_rest(s.start.clone())
    };
    let back = Pose::new(at.position - 0.05 * out, at.rotation);
    scenes.push(scene("reversal", moving, back));
    if panda {
        // Half a meter out with the hand pointing back at the base, level: the point is within
        // reach, the rotation not there.
        let point = Vec3::new(0.5, 0.0, at.position.z);
        let back = Quat::from_rotation_arc(at.rotation * Vec3::Z, -Vec3::X) * at.rotation;
        scenes.push(scene(
            "position-only",
            at_rest(s.start.clone()),
            Pose::new(point, back),
        ));
    }
    scenes
}

fn scenes(s: &Subject) -> Vec<Scene> {
    let robot = &s.robot;
    let one = |name: &str, hand, start: JointState, target| Scene {
        name: name.into(),
        hand,
        start,
        target,
    };
    let pose = |q: f32, hand| robot.ee_pose(&[q], hand);
    match s.kind {
        Kind::Arm { panda } => arm_scenes(s, panda),
        Kind::Wrist => {
            let (q, upper) = (s.start[0], robot.upper()[0]);
            let at = pose(q, Hand(0));
            // Three radians about the hand's own axis: past the end of the joint's range.
            let past = Pose::new(at.position, at.rotation * Quat::from_rotation_z(3.0));
            // A tenth short of the end, turning toward it at the angular cap.
            let braking = JointState {
                position: vec![upper - 0.1],
                velocity: vec![0.5],
                acceleration: vec![0.0],
            };
            let up = Pose::new(at.position + Vec3::new(0.0, 0.0, 0.1), at.rotation);
            vec![
                one("range-end", Hand(0), at_rest(s.start.clone()), past),
                one(
                    "range-end-back",
                    Hand(0),
                    braking,
                    pose(upper - 0.6, Hand(0)),
                ),
                one("wrist-up", Hand(0), at_rest(s.start.clone()), up),
            ]
        }
        Kind::Finger => {
            let at = pose(s.start[0], Hand(0));
            let ahead = Pose::new(at.position + Vec3::new(0.05, 0.0, 0.0), at.rotation);
            // Two centimeters past closed.
            let closed = pose(0.0, Hand(1));
            let past = Pose::new(
                closed.position + (closed.position - pose(0.02, Hand(1)).position),
                closed.rotation,
            );
            vec![
                one("finger-hand", Hand(0), at_rest(s.start.clone()), ahead),
                one(
                    "finger-in",
                    Hand(1),
                    at_rest(s.start.clone()),
                    pose(0.02, Hand(1)),
                ),
                one("finger-past", Hand(1), at_rest(s.start.clone()), past),
            ]
        }
        Kind::Gripper => {
            let upper = robot.upper()[0];
            let end = pose(upper, Hand(0));
            let past = Pose::new(
                end.position + 2.0 * (end.position - pose(upper - 0.05, Hand(0)).position),
                end.rotation,
            );
            vec![
                one(
                    "tip-in",
                    Hand(0),
                    at_rest(s.start.clone()),
                    pose(0.2, Hand(0)),
                ),
                one("tip-past", Hand(0), at_rest(s.start.clone()), past),
            ]
        }
    }
}

fn letter(status: &ServoStatus) -> char {
    match status {
        ServoStatus::Normal => 'N',
        ServoStatus::Slowing { .. } => 's',
        ServoStatus::Halted { .. } => 'H',
        ServoStatus::Arrived => 'A',
        ServoStatus::Stalled => 'S',
        _ => '?',
    }
}

/// FNV-1a, 64 bits.
struct Fnv(u64);

impl Fnv {
    fn add(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 ^= u64::from(*b);
            self.0 = self.0.wrapping_mul(0x100_0000_01b3);
        }
    }
}

fn dot6(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// One run's columns after the robot, scene and damping.
fn run(
    device: &Device,
    worlds: &batchplan::Worlds,
    scene: &Scene,
    o: &ServoOptions,
    steps: usize,
) -> Result<String> {
    let robot = device.robot();
    let n = robot.dof();
    let (amax, jmax) = (robot.max_acceleration(), robot.max_jerk());
    let mut state = scene.start.clone();
    let mut hash = Fnv(0xcbf2_9ce4_8422_2325);
    let mut statuses = String::new();
    let (mut least, mut low, mut growth) = (f32::INFINITY, f32::INFINITY, 0.0f32);
    let (mut speed, mut worst, mut over30) = (0.0f64, 0.0f64, 0);
    let mut binds = [0; 3];
    for _ in 0..steps {
        let from = robot.ee_pose(&state.position, scene.hand);
        let (twist, _) = asked(from, scene.target, o);
        let error = scene.target.position.distance(from.position);
        least = least.min(error);
        low = low.min(error);
        growth = growth.max(error - low);
        let step = batchplan::servo(device, worlds, WorldId(0), &state, scene.target, o)?;
        let out = step.state;
        let given = moved(from, robot.ee_pose(&out.position, scene.hand), o.dt);
        speed = speed.max(given[..3].iter().map(|v| v * v).sum::<f64>().sqrt());
        let (a, g) = (dot6(&twist, &twist).sqrt(), dot6(&given, &given).sqrt());
        if a > 0.0 && g >= 0.1 * a {
            let angle = (dot6(&twist, &given) / (a * g))
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees();
            worst = worst.max(angle);
            over30 += usize::from(angle > 30.0);
        }
        let mut bound = [false; 3];
        for j in 0..n {
            bound[0] |= out.acceleration[j].abs() >= 0.999 * amax[j];
            let jerk = (out.acceleration[j] - state.acceleration[j]).abs();
            bound[1] |= jerk >= 0.999 * jmax[j] * o.dt;
            bound[2] |= range(robot, j)
                .is_some_and(|(lo, hi)| out.position[j] - lo < 1e-3 || hi - out.position[j] < 1e-3);
        }
        for (count, bound) in binds.iter_mut().zip(bound) {
            *count += usize::from(bound);
        }
        let values = [&out.position, &out.velocity, &out.acceleration];
        for v in values.iter().flat_map(|v| v.iter()) {
            hash.add(&v.to_bits().to_le_bytes());
        }
        let letter = letter(&step.status);
        hash.add(&[letter as u8]);
        statuses.push(letter);
        state = out;
        if step.status == ServoStatus::Arrived {
            break;
        }
    }
    let end = robot.ee_pose(&state.position, scene.hand);
    let changes = statuses
        .as_bytes()
        .windows(2)
        .filter(|w| w[0] != w[1])
        .count();
    let first_stall = statuses.find('S').map_or(-1, |k| k as i64);
    Ok(format!(
        "{}\t{}\t{:.6}\t{:.5}\t{changes}\t{first_stall}\t{}\t{least:.6}\t{growth:.6}\t{speed:.5}\t\
         {:.4}\t{worst:.2}\t{over30}\t{}\t{}\t{}\t{:016x}",
        statuses.len(),
        statuses.chars().last().unwrap_or('-'),
        scene.target.position.distance(end.position),
        turn(end.rotation, scene.target.rotation).length(),
        statuses.matches('S').count(),
        speed / f64::from(o.linear),
        binds[0],
        binds[1],
        binds[2],
        hash.0,
    ))
}

fn main() -> Result<()> {
    let mut robots: Option<Vec<String>> = None;
    let mut wanted: Option<Vec<String>> = None;
    let mut dampings = vec!["0.05".to_string(), "0.01".into(), "0".into()];
    let (mut linear, mut steps) = (ServoOptions::default().linear, 2500);
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args.next().expect("a value after each flag");
        let list = || value.split(',').map(str::to_owned).collect::<Vec<_>>();
        match flag.as_str() {
            "--robots" => robots = Some(list()),
            "--scenes" => wanted = Some(list()),
            "--dampings" => dampings = list(),
            "--linear" => linear = value.parse().expect("a speed cap (m/s)"),
            "--steps" => steps = value.parse().expect("a number of steps"),
            _ => panic!("unknown flag {flag}"),
        }
    }
    println!(
        "#robot\tscene\tdamping\tsteps\tend\tfinal_error_m\tfinal_turn_rad\tchanges\tfirst_stall\t\
         stalled\terror_least\terror_growth\tpeak_speed\tpeak_over_cap\tworst_angle_deg\tover_30deg\t\
         at_accel\tat_jerk\tat_range_end\thash"
    );
    let chosen = subjects()?.into_iter().filter(|s| {
        robots
            .as_ref()
            .is_none_or(|r| r.iter().any(|r| r == s.name))
    });
    for subject in chosen {
        let device = Device::cpu(&subject.robot)?;
        let worlds = device.upload(&[World::default()])?;
        let all = scenes(&subject);
        let picked = all
            .iter()
            .filter(|s| wanted.as_ref().is_none_or(|w| w.contains(&s.name)));
        for scene in picked {
            println!(
                "# {} {} hand {}: from {:?} at {:?}, to {:?} {:?}",
                subject.name,
                scene.name,
                scene.hand.0,
                scene.start.position,
                scene.start.velocity,
                scene.target.position,
                scene.target.rotation,
            );
            for damping in &dampings {
                let o = ServoOptions {
                    hand: scene.hand,
                    damping: damping.parse().expect("a damping"),
                    linear,
                    ..Default::default()
                };
                let columns = run(&device, &worlds, scene, &o, steps)?;
                println!("{}\t{}\t{damping}\t{columns}", subject.name, scene.name);
            }
        }
    }
    Ok(())
}
