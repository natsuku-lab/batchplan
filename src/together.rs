//! Coordination of independent arm motions inside the planner.

mod fit;
mod ongoing;
mod plans;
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
) -> Result<PlanResult> {
    let robot = device.robot();
    let deadline = o.time_budget.and_then(|b| Instant::now().checked_add(b));
    let mut problems = trajopt::corrected_starts(robot, problems)?;
    ongoing::free_starts(robot, &mut problems)?;
    let mut result = trajopt::plan_from_starts(device, worlds, &problems, settings, deadline)?;
    plans::time_plans(device, worlds, &problems, &mut result, deadline)?;
    ongoing::continue_plans(device, worlds, &problems, o, &mut result, deadline)?;
    Ok(result)
}
