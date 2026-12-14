//! Reuse the same two-hand hold for pickup IK, straight strokes and whole-body searches.

use anyhow::{Context, Result, ensure};
use batchplan::glam::{Quat, Vec3};
use batchplan::{
    Device, Grip, Hand, Held, IkOptions, IkProblem, Obstacle, PlanOptions, PlanProblem, Pose,
    SphereOptions, Timing, ToolPath, ToolPathOptions, Touch, Trajectory, Worlds,
};

pub(super) fn block(center: [f32; 3], half: [f32; 3]) -> Obstacle {
    Obstacle::cuboid(center.into(), half.into())
}

pub(super) fn load(object: Obstacle, left: Pose, cargo: Obstacle) -> Held {
    let mut right = left;
    right.position.y *= -1.;
    Held {
        hand: Hand(0),
        object,
        grasp: left,
        also: vec![Grip {
            hand: Hand(1),
            grasp: right,
        }],
        parts: vec![],
        carries: vec![cargo],
        touch_links: vec![],
        locked: Default::default(),
        spheres: SphereOptions {
            tolerance: 0.009,
            ..Default::default()
        },
        payload: None,
    }
}

pub(super) fn support(deck: &mut Obstacle) {
    // Sphere tiles can overhang the flat pan by up to 9 mm. Only the load may touch this deck.
    deck.touch.push(Touch {
        clearance: Some(-0.010),
        ..Touch::held(Hand(0))
    });
}

pub(super) fn target(held: &Held, xyz: Vec3) -> Pose {
    held.hand_pose(Pose::new(xyz, Quat::IDENTITY))
}

pub(super) fn ik(held: &Held, xyz: Vec3, seed: Vec<f32>) -> IkProblem {
    IkProblem {
        targets: vec![Some(target(held, xyz)), None],
        seed: Some(seed),
        hold: vec![0, 1, 2],
        holding: vec![held.clone()],
        ..IkProblem::new(Pose::IDENTITY)
    }
}

pub(super) fn precision() -> IkOptions {
    IkOptions {
        seeds: 64,
        kept: 64,
        iterations: 120,
        position_tolerance: 0.00012,
        rotation_tolerance: 0.001,
        ..Default::default()
    }
}

pub(super) fn pickup(device: &Device, worlds: &Worlds, problem: IkProblem) -> Result<Vec<f32>> {
    let solutions =
        batchplan::solve_ik(device, worlds, std::slice::from_ref(&problem), &precision())?;
    let Some(grip) = solutions.at(0) else {
        anyhow::bail!(
            "no collision-free pickup: {:?}",
            batchplan::ik::failures(device, worlds, &[problem], &solutions, &precision())?
        )
    };
    Ok(grip
        .nearest(problem.seed.as_deref().context("pickup seed")?)
        .to_vec())
}

pub(super) fn stroke(held: &Held, q: &[f32], xyz: Vec3) -> ToolPath {
    ToolPath {
        hold: vec![0, 1, 2],
        holding: vec![held.clone()],
        ..ToolPath::new(q, held.hand, vec![target(held, xyz)])
    }
}

pub(super) fn follow(device: &Device, worlds: &Worlds, stroke: ToolPath) -> Result<Trajectory> {
    let result = batchplan::follow(device, worlds, &[stroke], &ToolPathOptions::default())?;
    timed_stroke(device, &result[0])
}

pub(super) fn timed_stroke(device: &Device, path: &batchplan::Followed) -> Result<Trajectory> {
    ensure!(
        path.stopped.is_none(),
        "stroke stopped at {:.1}%: {:?}",
        100. * path.fraction,
        path.stopped
    );
    let tr = Trajectory::time(
        device.robot(),
        &path.path,
        &Timing {
            speed_scale: 0.65,
            ..Default::default()
        },
    )?;
    tr.check(device.robot(), None)?;
    Ok(tr)
}

pub(super) struct Choice {
    pub(super) index: usize,
    pub(super) trajectory: Trajectory,
}

/// Search every stance together. A geometric solution can still fail torque or timing.
pub(super) fn fastest(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    options: &PlanOptions,
    reserve: f32,
) -> Result<Choice> {
    ensure!(!problems.is_empty(), "no reachable carry goals");
    let plans = batchplan::plan(device, worlds, problems, options)?;
    let (indices, paths): (Vec<_>, Vec<_>) = plans
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.ok().map(|p| (i, p.path)))
        .unzip();
    ensure!(
        !paths.is_empty(),
        "none of the carry goals have a valid path"
    );
    let timed = batchplan::time(
        device,
        &paths,
        &vec![
            Timing {
                speed_scale: 0.75,
                ..Default::default()
            };
            paths.len()
        ],
    )?;
    let mut feasible = vec![];
    for (index, result) in indices.into_iter().zip(timed) {
        let tr = match result {
            Err(batchplan::Error::Unsafe(_)) => continue,
            other => other?,
        };
        if tr.torque_load(device.robot())?[3] < 1. - reserve {
            feasible.push(Choice {
                index,
                trajectory: tr,
            });
        }
    }
    println!(
        "{} goals, {} paths, {} within the waist torque budget",
        problems.len(),
        paths.len(),
        feasible.len()
    );
    let best = feasible
        .into_iter()
        .min_by(|a, b| a.trajectory.duration().total_cmp(&b.trajectory.duration()))
        .context("no timed carry within the torque budget")?;
    best.trajectory.check(device.robot(), None)?;
    Ok(best)
}
