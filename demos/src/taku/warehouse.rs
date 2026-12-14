//! Plan for a parked cart, let the follower brake as it crosses, then solve again from rest.

use anyhow::{Context, Result, bail, ensure};
use batchplan::glam::{Quat, Vec3};
use batchplan::{
    Device, FollowStatus, Follower, FollowerOptions, HandConstraint, Held, PlanOptions,
    PlanProblem, Pose, Trajectory, World, WorldId,
};

use super::carry::{self, block};
use super::model;
use super::record::{self, Cargo, Delivery};
use crate::Args;

const PICK: Vec3 = Vec3::new(0.52, -1.05, 0.227);
const DROP: Vec3 = Vec3::new(0.55, 1.05, 0.590);
const LIFT: Vec3 = Vec3::new(0., 0., 0.08);
const PARKED: f32 = 0.94;
const CROSSING: f32 = -0.45;

fn tote() -> Held {
    let mut tote = carry::load(
        block([0., 0., 0.006], [0.125, 0.22, 0.006]),
        Pose::new(Vec3::new(0., 0.224, 0.125), Quat::from_xyzw(1., 0., 0., 0.)),
        block([0., 0., 0.048], [0.114, 0.203, 0.036]),
    );
    for s in [-1., 1.] {
        tote.parts.extend([
            block([0., s * 0.215, 0.047], [0.126, 0.007, 0.035]),
            block([s * 0.122, 0., 0.047], [0.006, 0.21, 0.035]),
            block([0., s * 0.224, 0.112], [0.053, 0.021, 0.035]),
        ]);
    }
    tote
}

fn aisle(x: f32) -> World {
    World::new(vec![
        block([PICK.x, PICK.y, PICK.z / 2.], [0.117, 0.285, PICK.z / 2.]),
        block([DROP.x, DROP.y, DROP.z / 2.], [0.117, 0.285, DROP.z / 2.]),
        block([0.70, 0., 0.775], [0.64, 0.155, 0.775]),
        block([x, 0.45, 0.37], [0.267, 0.182, 0.37]),
    ])
}

fn cart(t: f32) -> f32 {
    (PARKED - 0.72 * (t - 0.7).max(0.)).max(CROSSING)
}

fn level(tote: &Held) -> HandConstraint {
    HandConstraint {
        tilt: 2_f32.to_radians(),
        ..HandConstraint::new(tote.hand, tote.grasp)
    }
}

fn carry_to_stand(device: &Device, tote: &Held, q: &[f32], cart_x: f32) -> Result<Trajectory> {
    let worlds = device.upload(&[aisle(cart_x)])?;
    let mut stances = vec![];
    for x in [0., -0.044, 0.025, -0.022, 0.012] {
        for (dy, turn) in [
            (0., 0.),
            (-0.085, 0.15),
            (0.085, -0.15),
            (-0.06, 0.),
            (0.06, 0.),
        ] {
            let mut seed = q.to_vec();
            seed[..7].copy_from_slice(&[x, DROP.y + dy, turn, -0.15, 1.2, -0.58, 0.]);
            stances.push(carry::ik(tote, DROP + LIFT, seed));
        }
    }
    let ik = batchplan::solve_ik(device, &worlds, &stances, &carry::precision())?;
    let mut goals = vec![];
    for (problem, answer) in stances.iter().zip(ik.iter()) {
        if let Some(poses) = answer {
            // The IK base is fixed. The path search is free to steer all three base coordinates.
            let goal = poses.nearest(problem.seed.as_deref().context("base stance")?);
            goals.push(PlanProblem {
                holding: vec![tote.clone()],
                constraints: vec![level(tote)],
                ..PlanProblem::new(q, goal.to_vec())
            });
        }
    }
    Ok(carry::fastest(
        device,
        &worlds,
        &goals,
        &PlanOptions {
            clearance: 0.04,
            ..Default::default()
        },
        0.20,
    )?
    .trajectory)
}

fn cross(
    device: &Device,
    tote: &Held,
    run: &mut Delivery,
    first: &Trajectory,
) -> Result<(f32, Vec<f32>)> {
    let options = FollowerOptions {
        holding: vec![tote.clone()],
        constraints: vec![level(tote)],
        ..Default::default()
    };
    let mut follower = Follower::try_new(device.robot(), WorldId(0), first.clone(), 0., options)?;
    let began = run.duration();
    let mut braking = false;
    for tick in 0..=(first.duration() * 20.).ceil() as usize {
        let t = tick as f32 / 20.;
        let worlds = device.upload(&[aisle(cart(t))])?;
        let answer = follower.tick(device, &worlds, t, None)?;
        match answer.status {
            FollowStatus::Following => {}
            FollowStatus::Stopping { .. } => {
                if !braking {
                    println!("Crossing cart, braking at {t:.2} s");
                    run.add(began, first.clone());
                    run.add(began + follower.began(), follower.trajectory().clone());
                    braking = true;
                }
            }
            FollowStatus::Blocked if braking => {
                if cart(t) <= CROSSING {
                    return Ok((began + t, answer.state.position));
                }
            }
            FollowStatus::Blocked
            | FollowStatus::Replanned { .. }
            | FollowStatus::ReplanDiscarded
            | FollowStatus::Collides { .. }
            | FollowStatus::Arrived
            | FollowStatus::Reanchored { .. } => {
                bail!("unexpected follower state: {}", answer.status)
            }
        }
    }
    bail!("the crossing cart did not bring the tote to a stop")
}

/// Compare braking and replanning against the same pickup and original carry without traffic.
pub fn warehouse(args: Args) -> Result<()> {
    let count = args.count.unwrap_or(1);
    ensure!((1..=2).contains(&count), "warehouse takes 1 or 2 scenes");
    let robot = model::load(0.020)?;
    let device = args.device(&robot, /* default_gpu */ false)?;
    println!("Planning on {}", device.name());
    let tote = tote();
    let mut start = aisle(PARKED);
    carry::support(&mut start[batchplan::ObstacleId(0)]);
    let pickup = device.upload(&[start])?;
    // Start 2 cm behind the stand centerline so the tote clears the front of the base.
    let seed = vec![
        -0.02, PICK.y, 0., 0.25, 0.115, 0.465, 0., -1.08, -1.08, -0.086, 0.086, 0.049, -0.049,
        -0.55, -0.55, -0.038, 0.038, 0.80, 0.80, 0.07, -0.07,
    ];
    let q = carry::pickup(&device, &pickup, carry::ik(&tote, PICK, seed))?;
    let lift = carry::follow(&device, &pickup, carry::stroke(&tote, &q, PICK + LIFT))?;
    let first = carry_to_stand(&device, &tote, &lift.end(), PARKED)?;
    let mut runs = vec![];
    for name in ["Crossing", "Parked"].into_iter().take(count) {
        let crossing = name == "Crossing";
        let begin = lift.duration();
        let mut run = Delivery::new(name, DROP, move |t| {
            aisle(if crossing { cart(t - begin) } else { PARKED })
        });
        run.add(0., lift.clone());
        let (go, x, tr) = if crossing {
            let (go, stop) = cross(&device, &tote, &mut run, &first)?;
            (
                go,
                CROSSING,
                carry_to_stand(&device, &tote, &stop, CROSSING)?,
            )
        } else {
            (begin, PARKED, first.clone())
        };
        let mut end = aisle(x);
        carry::support(&mut end[batchplan::ObstacleId(1)]);
        let lower = carry::follow(
            &device,
            &device.upload(&[end])?,
            carry::stroke(&tote, &tr.end(), DROP),
        )?;
        run.add(go, tr);
        run.add(run.duration(), lower);
        runs.push(run);
    }
    record::show(&args, "warehouse", &device, &tote, Cargo::Cartons, &runs)
}
