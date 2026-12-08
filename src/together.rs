//! Coordination of independent arm motions inside the planner.

mod fit;
mod ongoing;
mod plans;
mod sweep;
#[cfg(test)]
mod tests;

pub(crate) use ongoing::{check_ongoing, continue_plans, free_starts};
pub(crate) use plans::time_plans;
