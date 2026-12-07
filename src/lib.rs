//! Batched, collision-aware motion generation on any GPU wgpu supports (Vulkan on AMD, NVIDIA and
//! Intel; Metal; DX12), with a CPU implementation that produces the same results.
//!
//! - **Batch-first.** Every query covers many seeds, problems and worlds at once; a [`Device`]
//!   checks each batch and runs it in parallel on a GPU or on all CPU cores.
//! - **Separate algorithms over shared types.** `ik`, `trajopt`, `tool_path`, `task` and
//!   [`timing`] are independent modules (the planning and grasping modules behind the default
//!   `plan` feature) that take a `Device` and exchange the [`types`]; there are no planner
//!   plugins or runtime configuration. Results keep the problems they answer (`solved()`).
//! - **Standalone.** No middleware. Robots load from URDF, MJCF or OpenUSD; collision spheres are
//!   fitted to their geometry or loaded from a committed collision-model file. Onboard controllers
//!   can disable default features (`default-features = false`) for kinematics, inverse dynamics
//!   ([`Robot::torque`]), trajectory evaluation/braking, and CPU collision checking without
//!   compiling the planners.
//!
//! ```no_run
//! # #[cfg(feature = "plan")]
//! # fn main() -> anyhow::Result<()> {
//! use batchplan::{Device, PlanOptions, PlanProblem, Robot, RobotOptions, World};
//! let robot = Robot::load("assets/ur5e/ur_description/urdf/ur5e.urdf", &RobotOptions::default())?;
//! let device = Device::gpu(&robot)?;
//! let worlds = device.upload(&[World::default()])?;
//! let goal = vec![0.5, -1.2, 1.0, -1.4, -1.5, 0.3];
//! let problems = vec![PlanProblem::new(robot.default_q(), goal)];
//! let result = batchplan::plan(&device, &worlds, &problems, &PlanOptions::default())?;
//! println!("solved: {}", result.best(0).is_some());
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "plan"))]
//! # fn main() {}
//! ```

// The library's own rules: from Google's Rust style guide, documented public items, `#[must_use]`
// pure functions, and `expect` with its reason rather than `unwrap` outside tests; and internals
// `pub(crate)`, no `unsafe` but the one block that builds the kernels without naga's loop
// counters (`gpu::build_kernels`), and no environment variables read (clippy.toml).
#![warn(missing_docs, missing_debug_implementations, unreachable_pub)]
#![cfg_attr(
    not(feature = "plan"),
    expect(
        rustdoc::broken_intra_doc_links,
        reason = "core docs cross-reference optional `plan` items"
    )
)]
#![deny(unsafe_code)]
#![warn(clippy::must_use_candidate, clippy::return_self_not_must_use)]
#![cfg_attr(
    not(test),
    warn(
        clippy::unwrap_used,
        clippy::disallowed_methods,
        clippy::missing_assert_message
    )
)]

mod constraint;
mod cpu;
mod description;
pub mod device;
mod dynamics;
#[cfg(feature = "plan")]
mod edges;
pub mod error;
#[cfg(feature = "gpu")]
mod gpu;
mod gripper;
#[cfg(feature = "plan")]
mod handover;
mod held;
#[cfg(feature = "plan")]
pub mod ik;
#[cfg(feature = "plan")]
pub mod join;
#[cfg(feature = "plan")]
mod lanes;
#[cfg(feature = "plan")]
pub mod live;
mod loops;
mod meshes;
mod mjcf;
mod pairs;
#[cfg(feature = "plan")]
mod reach;
#[cfg(feature = "plan")]
mod rest;
pub mod rng;
pub mod robot;
#[cfg(feature = "plan")]
mod rrt;
pub mod sdf;
#[cfg(feature = "plan")]
mod shortcut;
pub mod spheres;
mod spline;
#[cfg(feature = "plan")]
mod surface;
#[cfg(feature = "plan")]
pub mod task;
pub mod timing;
#[cfg(feature = "plan")]
pub mod tool_path;
mod topp;
#[cfg(feature = "plan")]
pub mod trajopt;
pub mod types;
mod urdf;
#[cfg(feature = "usd")]
mod usd;
mod winding;
pub mod world;

pub use constraint::HandConstraint;
pub use device::{CollisionWeights, Contact, Device, Evaluation, Worlds};
pub use dynamics::{Inertial, TorqueOptions};
pub use error::Error;
/// The math types in batchplan's interface (`Vec3`, `Quat`), so callers use the same version.
pub use glam;
pub use gripper::{Gripper, GripperCalibration};
#[cfg(feature = "plan")]
pub use handover::{Handover, MeetingOptions, handover, handover_grasps, handover_poses};
pub use held::{Grip, Held};
#[cfg(feature = "plan")]
pub use ik::{HandResidual, IkFailure, IkOptions, IkProblem, IkResult, solve_ik};
#[cfg(feature = "plan")]
pub use join::{JoinOptions, JoinResult, Sequence, join};
#[cfg(feature = "plan")]
pub use live::{
    FollowStatus, Follower, FollowerOptions, Keeps, ServoOptions, ServoStatus, ServoStep, Tick,
    servo,
};
pub use meshes::{Clearance, MeshModel};
#[cfg(feature = "plan")]
pub use reach::HandReach;
#[cfg(feature = "plan")]
pub use rest::{
    Blocking, Fall, Rest, RestFailure, RestOptions, RestProblem, falls_into, rest_failures,
    rests_on,
};
pub use robot::{
    AttachedObject, CollisionModel, Frame, HandSphere, JointLimits, Part, Robot, RobotOptions,
};
#[cfg(feature = "plan")]
pub use rrt::RrtOptions;
pub use sdf::{
    DepthFilter, DepthImage, Intrinsics, MapCounts, Occlusion, OccupancyMap, OnShape, RobotMask,
    SdfGrid, SdfOptions, Weighing,
};
#[cfg(feature = "plan")]
pub use shortcut::ShortcutOptions;
pub use spheres::{
    IgnoreReason, IgnoredPair, LinkQualification, PairMeshes, Qualification, QualifyOptions,
    SphereBudget, SphereOptions,
};
#[cfg(feature = "plan")]
pub use surface::{Grasp, Surface, SurfaceGraspOptions, grasps_on};
#[cfg(feature = "plan")]
pub use task::{
    CandidateStop, HandGrasps, Hold, Pick, PickBody, Place, Pull, Release, ShapeGraspOptions,
    TaskFailure, TaskOptions, TaskPlan, TaskResult, TaskStep, Turn, grasps, pick, place,
    place_poses, pull, turn,
};
pub use timing::{HandSpeed, JointState, Near, PathTiming, Trajectory, time};
#[cfg(feature = "plan")]
pub use tool_path::{
    HandPath, PoseTolerance, ToolPath, ToolPathOptions, ToolPathResult, ToolPathStop, follow,
};
#[cfg(feature = "plan")]
pub use trajopt::{Goal, PlanFailure, PlanOptions, PlanProblem, PlanResult, plan};
pub use types::{Hand, JointTrajectory, ObstacleId, Pose, Screw, Solved, StartMotion, WorldId};
pub use world::{Body, Bounds, Distance, Obstacle, Touch, World};

/// Compiles the code in the README and the guides under `docs/`.
#[cfg(all(doctest, feature = "plan"))]
mod guides {
    #[doc = include_str!("../AGENTS.md")]
    pub struct Agents;
    #[doc = include_str!("../docs/devices.md")]
    pub struct Devices;
    #[doc = include_str!("../docs/perception.md")]
    pub struct Perception;
    #[doc = include_str!("../docs/placing.md")]
    pub struct Placing;
    #[doc = include_str!("../docs/planning.md")]
    pub struct Planning;
    #[doc = include_str!("../docs/robots.md")]
    pub struct Robots;
    #[doc = include_str!("../docs/turning.md")]
    pub struct Turning;
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    /// A page with Rust in it is one `mod guides` compiles, or that of a crate beside the library
    /// whose code the page uses, and each block is `rust,no_run`: it compiles on every test run
    /// and runs only by hand.
    #[test]
    fn every_guide_with_rust_compiles_as_doctests() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        // Each crate's `lib.rs`, with the way up from its `src/` to the repository's root.
        let mut guides = vec![(include_str!("lib.rs").to_string(), "../")];
        for entry in fs::read_dir(root).expect("the repository is readable") {
            let lib = entry
                .expect("the repository is readable")
                .path()
                .join("src/lib.rs");
            if let Ok(text) = fs::read_to_string(lib) {
                guides.push((text, "../../"));
            }
        }
        let mut pages = vec!["README.md".to_string(), "AGENTS.md".to_string()];
        for entry in fs::read_dir(root.join("docs")).expect("docs/ is in the repository") {
            let name = entry.expect("docs/ is readable").file_name();
            pages.push(format!("docs/{}", name.to_string_lossy()));
        }
        for page in pages.iter().filter(|page| page.ends_with(".md")) {
            let text = fs::read_to_string(root.join(page)).expect("a listed page is readable");
            let fences: Vec<&str> = text
                .lines()
                .map(str::trim)
                .filter(|line| line.starts_with("```rust"))
                .collect();
            if fences.is_empty() {
                continue;
            }
            let included = |up: &str| format!("include_str!(\"{up}{page}\")");
            assert!(
                guides.iter().any(|(lib, up)| lib.contains(&included(up))),
                "{page} has Rust that no crate's `mod guides` compiles"
            );
            for fence in fences {
                assert_eq!(
                    fence, "```rust,no_run",
                    "{page}: a Rust block is marked otherwise"
                );
            }
        }
    }
}
