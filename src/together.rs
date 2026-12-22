//! Coordination of independent arm motions inside the planner.

mod fit;
mod ongoing;
mod plans;
mod stops;
mod sweep;
#[cfg(test)]
mod tests;

use std::time::Instant;

pub(crate) use ongoing::check_ongoing;
pub(crate) use sweep::SweepModel;

use crate::constraint::Region;
use crate::error::Result;
use crate::{Device, PlanOptions, PlanProblem, PlanResult, Trajectory, WorldId, Worlds, trajopt};

/// Whether `curve` is clear all along, between any samples too, and stays in `region`: what a motion
/// on the arms' own clocks is held to.
pub(crate) fn certified(
    device: &Device,
    worlds: &Worlds,
    world: WorldId,
    curve: &Trajectory,
    region: Option<&Region>,
) -> bool {
    sweep::certify_region(device, worlds, world, curve, region).is_ok()
}

/// Plans multi-arm or ongoing-motion problems, timing independent arms separately and retaining
/// ongoing trajectories on held joints.
pub(crate) fn plan_coordinated(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    o: &PlanOptions,
    settings: &trajopt::PlanSettings,
    deadline: Option<Instant>,
) -> Result<PlanResult> {
    let robot = device.robot();
    let mut problems = trajopt::corrected_starts(robot, problems)?;
    ongoing::free_starts(robot, &mut problems)?;
    let mut result = if problems
        .iter()
        .any(|p| matches!(p.goal, crate::Goal::Stops(_)))
    {
        stops::plan_batch(device, worlds, &problems, o, settings, deadline)?
    } else {
        let checked = trajopt::check_problems(robot, worlds, &problems, settings)?;
        plan_ordinary(device, worlds, &checked, o, settings, deadline)?
    };
    result.measure_fitted_paths(robot.dof(), settings);
    Ok(result)
}

fn plan_ordinary(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    o: &PlanOptions,
    settings: &trajopt::PlanSettings,
    deadline: Option<Instant>,
) -> Result<PlanResult> {
    if !problems.iter().any(|p| p.ongoing.is_some()) {
        let mut result = trajopt::plan_checked(device, worlds, problems, settings, deadline)?;
        plans::time_plans(device, worlds, problems, &mut result, deadline)?;
        return Ok(result);
    }
    let preflight = ongoing::preflight_conflicts(device, worlds, problems)?;
    let active: Vec<usize> = preflight
        .iter()
        .enumerate()
        .filter_map(|(i, f)| f.is_none().then_some(i))
        .collect();
    if active.len() == problems.len() {
        let mut result = trajopt::plan_checked(device, worlds, problems, settings, deadline)?;
        plans::time_plans(device, worlds, problems, &mut result, deadline)?;
        ongoing::continue_plans(device, worlds, problems, o, &mut result, deadline)?;
        return Ok(result);
    }
    let mut parts = vec![];
    if !active.is_empty() {
        let subset: Vec<PlanProblem> = active.iter().map(|&i| problems[i].clone()).collect();
        let mut sub = trajopt::plan_checked(device, worlds, &subset, settings, deadline)?;
        plans::time_plans(device, worlds, &subset, &mut sub, deadline)?;
        ongoing::continue_plans(device, worlds, &subset, o, &mut sub, deadline)?;
        parts.push((active, sub));
    }
    Ok(PlanResult::gather(1 + settings.seeds, preflight, parts))
}
