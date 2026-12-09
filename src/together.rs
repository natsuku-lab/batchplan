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

use crate::error::Result;
use crate::{Device, PlanOptions, PlanProblem, PlanResult, Worlds, trajopt};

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
    let seeds = 1 + settings.seeds;
    let mut result = PlanResult {
        timed: Vec::new(),
        seeds,
        paths: vec![Vec::new(); problems.len() * seeds],
        valid: vec![false; problems.len() * seeds],
        length: vec![f32::INFINITY; problems.len() * seeds],
        failures: preflight,
    };
    if active.is_empty() {
        return Ok(result);
    }
    let subset: Vec<PlanProblem> = active.iter().map(|&i| problems[i].clone()).collect();
    let mut sub = trajopt::plan_checked(device, worlds, &subset, settings, deadline)?;
    plans::time_plans(device, worlds, &subset, &mut sub, deadline)?;
    ongoing::continue_plans(device, worlds, &subset, o, &mut sub, deadline)?;
    if !sub.timed.is_empty() {
        result.timed.resize_with(problems.len() * seeds, || None);
    }
    for (k, &i) in active.iter().enumerate() {
        for s in 0..seeds {
            let dst = i * seeds + s;
            let src = k * seeds + s;
            result.paths[dst] = std::mem::take(&mut sub.paths[src]);
            result.valid[dst] = sub.valid[src];
            result.length[dst] = sub.length[src];
            if !sub.timed.is_empty() {
                result.timed[dst] = sub.timed[src].take();
            }
        }
        result.failures[i] = sub.failures[k].take();
    }
    Ok(result)
}
