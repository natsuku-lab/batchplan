//! Exact self-collision reachability and qualification over joint limits: proving link pairs apart
//! by multi-prefix swept-ball bounds, certified convex-hull projection gaps and triangle-mesh BVH
//! branch and bound, and finding contacts (interior or at joint limits) by chain-local search.

mod bvh;
mod depth;
mod prove;

pub(crate) use depth::measure;
pub(crate) use prove::proven_apart;

#[cfg(feature = "plan")]
#[cfg(feature = "plan")]
pub(crate) use prove::{joint_values, revolute_displacement};
