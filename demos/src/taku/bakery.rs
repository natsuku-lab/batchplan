//! Test the final straight push before spending a whole-body search on a shelf.

use std::f32::consts::FRAC_1_SQRT_2;

use anyhow::{Context, Result, ensure};
use batchplan::glam::{Quat, Vec3};
use batchplan::{
    Device, HandConstraint, Held, ObstacleId, PlanOptions, PlanProblem, Pose, ToolPath,
    ToolPathOptions, World,
};

use super::carry::{self, block};
use super::model;
use super::record::{self, Cargo, Delivery};
use crate::Args;

pub(super) const ROLL_RADIUS: f32 = 0.020;
const GRIP: f32 = 0.078;
const PICK: Vec3 = Vec3::new(0.635, 0., 1. + GRIP);
const PUSH: f32 = 0.48;
const SHELVES: [f32; 5] = [0.232, 0.490, 0.841, 1.146, 1.408];
const MIDDLE: usize = 2;
const LOW: usize = 1;

fn tray() -> Held {
    let forward = Quat::from_xyzw(FRAC_1_SQRT_2, 0., FRAC_1_SQRT_2, 0.);
    let mut pan = carry::load(
        block([0., 0., -0.060], [0.18, 0.135, 0.018]),
        Pose::new(Vec3::new(-0.014, 0.272, 0.), forward),
        block([0., 0., -0.042 + ROLL_RADIUS], [0.163, 0.122, ROLL_RADIUS]),
    );
    for s in [-1., 1.] {
        pan.parts.extend([
            block([0., s * 0.21, -0.05], [0.022, 0.086, 0.009]),
            block([0., s * 0.272, -0.015], [0.014, 0.020, 0.027]),
            block([0., s * 0.272, 0.016], [0.017, 0.029, 0.004]),
        ]);
    }
    pan
}

fn goal(slot: usize) -> Vec3 {
    Vec3::new(2.36, 1.75, SHELVES[slot] + GRIP)
}

fn kitchen(cart_y: f32, pan_x: f32, support: Option<usize>) -> World {
    let mut w = World::new(vec![
        block([0.765, -0.25, 0.97], [0.35, 0.765, 0.03]),
        block([0.745, -0.25, 0.47], [0.35, 0.73, 0.47]),
        block([1.43, cart_y, 0.58], [0.251, 0.333, 0.58]),
        block([2.958, 1.75, 0.4205], [0.37, 0.35, 0.4205]),
        block([pan_x, 1.75, 0.889], [0.18, 0.301, 0.048]),
    ]);
    for (i, z) in SHELVES.into_iter().enumerate() {
        let deck = w.add(block([2.36, 1.75, z - 0.011], [0.222, 0.389, 0.011]));
        if support == Some(i) {
            carry::support(&mut w[deck]);
        }
    }
    for y in [1.347, 2.153] {
        for x in [2.164, 2.556] {
            w.add(block([x, y, 0.825], [0.017, 0.017, 0.825]));
        }
    }
    w.add(block([2.36, 1.75, 1.637], [0.219, 0.42, 0.013]));
    w
}

struct Dock {
    slot: usize,
    push: ToolPath,
}

// Solve the arm and waist posture at the lift point. Translate it to the rack entrance,
// where the second follow call checks the full insertion against that kitchen.
fn docks(device: &Device, pan: &Held, start: &[f32]) -> Result<Vec<Dock>> {
    let mut poses = vec![];
    let mut reaches = vec![];
    for slot in [MIDDLE, LOW] {
        for reach in [0.702, 0.68, 0.72] {
            let target = Vec3::new(start[0] + reach, start[1], goal(slot).z + 0.038);
            let mut stroke = carry::stroke(pan, start, target);
            stroke.hold.push(6);
            poses.push(stroke);
            reaches.push((slot, reach));
        }
    }
    let empty = device.upload(&[World::new(vec![])])?;
    let answers = batchplan::follow(
        device,
        &empty,
        &poses,
        &ToolPathOptions {
            step: 0.008,
            precision: 0.0004,
            rotation_precision: 0.002,
        },
    )?;
    let robot = device.robot();
    let mut candidates = vec![];
    for ((slot, reach), pose) in reaches.into_iter().zip(answers) {
        if pose.stopped.is_some() {
            continue;
        }
        let mut q = pose.path[pose.path.len() - robot.dof()..].to_vec();
        q[0] = goal(slot).x - reach - PUSH;
        q[1] = goal(slot).y;
        let mut left = robot.ee_pose(&q, pan.hand);
        left.position.x += PUSH;
        let push = ToolPath {
            hold: (1..robot.dof()).collect(),
            holding: vec![pan.clone()],
            ..ToolPath::new(q, pan.hand, vec![left])
        };
        candidates.push(Dock { slot, push });
    }
    Ok(candidates)
}

/// Compare the original kitchen with a trolley in the aisle and a second tray in the rack.
pub fn last_tray(args: Args) -> Result<()> {
    let count = args.count.unwrap_or(1);
    ensure!((1..=3).contains(&count), "last_tray takes 1 to 3 scenes");
    let robot = model::load(0.019)?;
    let device = args.device(&robot, /* default_gpu */ false)?;
    println!("Planning on {}", device.name());
    let pan = tray();
    let mut start = kitchen(0.03, 2.97, None);
    carry::support(&mut start[ObstacleId(0)]);
    let pickup = device.upload(&[start])?;
    let seed = vec![
        0., 0., 0., -0.002, 0.71, -0.54, 0., -0.28, -1.294, -0.37, 0.981, 0.064, -1.864, -1.526,
        -1.526, -0.374, 1.299, 0.048, -0.661, -0.044, 0.677,
    ];
    let q = carry::pickup(&device, &pickup, carry::ik(&pan, PICK, seed))?;
    let lift = carry::follow(
        &device,
        &pickup,
        carry::stroke(&pan, &q, PICK + Vec3::Z * 0.13),
    )?;
    let raised = lift.end();
    let candidates = docks(&device, &pan, &raised)?;
    let pushes: Vec<_> = candidates.iter().map(|dock| dock.push.clone()).collect();
    let mut runs = vec![];
    let layouts = [
        ("Occupied", 0.85, 2.36),
        ("Cart", 0.85, 2.97),
        ("Clear", 0.03, 2.97),
    ];
    for (name, y, x) in layouts.into_iter().take(count) {
        let worlds = device.upload(&[kitchen(y, x, None)])?;
        let checks = batchplan::follow(&device, &worlds, &pushes, &ToolPathOptions::default())?;
        let mut usable = candidates
            .iter()
            .zip(checks)
            .filter(|(_, check)| check.stopped.is_none())
            .peekable();
        let slot = usable
            .peek()
            .context("neither shelf can take the tray")?
            .0
            .slot;
        println!("{name}: {:.0} mm shelf", 1000. * SHELVES[slot]);
        let (goals, insertions): (Vec<_>, Vec<_>) = usable
            .filter(|(d, _)| d.slot == slot)
            .map(|(d, stroke)| {
                (
                    PlanProblem {
                        hold: vec![2, 6],
                        constraints: vec![HandConstraint {
                            tilt: 0.008,
                            twist: 0.008,
                            ..HandConstraint::new(pan.hand, pan.grasp)
                        }],
                        holding: vec![pan.clone()],
                        ..PlanProblem::new(&raised[..], &d.push.start[..])
                    },
                    stroke,
                )
            })
            .unzip();
        let options = PlanOptions {
            control_points: 32,
            max_samples: 1400,
            rng_seed: 1,
            clearance: 0.020,
            ..Default::default()
        };
        let route = carry::fastest(&device, &worlds, &goals, &options, 0.)?;
        let insertion = carry::timed_stroke(&device, &insertions[route.index])?;
        let world = kitchen(y, x, Some(slot));
        let lower = carry::follow(
            &device,
            &device.upload(&[world])?,
            carry::stroke(&pan, &insertion.end(), goal(slot)),
        )?;
        let begin = lift.duration();
        let mut run = Delivery::new(name, goal(slot), move |t| {
            let u = (t / begin).min(1.);
            kitchen(0.03 + u * (y - 0.03), 2.97 + u * (x - 2.97), None)
        });
        run.add(0., lift.clone());
        run.add(begin, route.trajectory);
        run.add(run.duration(), insertion);
        run.add(run.duration(), lower);
        runs.push(run);
    }
    record::show(&args, "last_tray", &device, &pan, Cargo::Rolls, &runs)
}
