//! Batched, collision-aware motion generation on any GPU wgpu supports (Vulkan on AMD, NVIDIA and
//! Intel; Metal; DX12), with a CPU implementation that produces the same results.
//!
//! - **Batch-first.** Every query covers many seeds, problems and worlds at once; a [`Device`]
//!   checks each batch and runs it in parallel on a GPU or on all CPU cores.
//! - **Separate algorithms over shared types.** [`ik`], [`trajopt`], [`tool_path`], [`task`],
//!   [`timing`], [`datagen`] and the exporters ([`npy`], `lerobot`) are independent modules that
//!   take a `Device` and exchange the [`types`]; there are no planner plugins or runtime
//!   configuration. Results keep the problems they answer (`solved()`).
//! - **Standalone.** No middleware. Robots load from URDF, MJCF or OpenUSD; collision spheres are
//!   fitted to their geometry or loaded from a committed collision-model file. Datasets export to
//!   LeRobot v3.0 with the optional `lerobot` feature.
//!
//! ```no_run
//! use batchplan::{Device, PlanOptions, PlanProblem, Robot, RobotOptions, World};
//! let robot = Robot::load("assets/ur5e/ur_description/urdf/ur5e.urdf", &RobotOptions::default())?;
//! let device = Device::gpu(&robot)?;
//! let worlds = device.upload(&[World::default()])?;
//! let goal = vec![0.5, -1.2, 1.0, -1.4, -1.5, 0.3];
//! let problems = vec![PlanProblem::new(0, robot.default_q(), goal)];
//! let result = batchplan::plan(&device, &worlds, &problems, &PlanOptions::default())?;
//! println!("solved: {}", result.best(0).is_some());
//! # anyhow::Ok(())
//! ```

// The library's own rules: from Google's Rust style guide, documented public items, `#[must_use]`
// pure functions, and `expect` with its reason rather than `unwrap` outside tests; and internals
// `pub(crate)`, no `unsafe` but the one block that builds the kernels without naga's loop
// counters (`gpu::build_kernels`), and no environment variables read (clippy.toml).
#![warn(missing_docs, missing_debug_implementations, unreachable_pub)]
#![deny(unsafe_code)]
#![warn(clippy::must_use_candidate, clippy::return_self_not_must_use)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::disallowed_methods))]

mod constraint;
mod cpu;
pub mod datagen;
mod description;
pub mod device;
mod dynamics;
mod edges;
pub mod error;
#[cfg(feature = "gpu")]
mod gpu;
mod gripper;
mod handover;
mod held;
pub mod ik;
pub mod join;
mod lanes;
#[cfg(feature = "lerobot")]
pub mod lerobot;
pub mod live;
mod loops;
pub mod meshes;
mod mjcf;
pub mod npy;
mod pairs;
mod reach;
mod rest;
pub mod rng;
pub mod robot;
pub mod rrt;
pub mod sdf;
pub mod shortcut;
pub mod spheres;
mod spline;
mod surface;
pub mod task;
pub mod timing;
pub mod tool_path;
mod topp;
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
pub use gripper::{Gripper, GripperCalibration};
pub use handover::{Handover, handover, handover_grasps, handover_poses};
pub use held::{Grip, Held};
pub use ik::{IkFailure, IkOptions, IkProblem, IkResult, solve_ik};
pub use join::{JoinOptions, JoinResult, Sequence, join};
pub use live::{
    Detour, FollowStatus, Follower, FollowerOptions, ServoOptions, ServoStatus, ServoStep, Tick,
    servo,
};
pub use meshes::{Clearance, MeshModel};
pub use reach::HandReach;
pub use rest::{
    Blocking, Fall, Rest, RestFailure, RestOptions, RestProblem, falls_into, rest_failures,
    rests_on,
};
pub use robot::{
    AttachedObject, CollisionModel, Frame, HandSphere, JointLimits, Part, Robot, RobotOptions,
};
pub use rrt::{RrtOptions, RrtProblem, RrtResult};
pub use sdf::{
    DepthFilter, DepthImage, Intrinsics, MapCounts, Occlusion, OccupancyMap, OnShape, RobotMask,
    SdfGrid, SdfOptions, Weighing,
};
pub use shortcut::ShortcutOptions;
pub use spheres::{
    IgnoreReason, IgnoredPair, LinkQualification, PairMeshes, Qualification, QualifyOptions,
    SphereBudget, SphereOptions,
};
pub use surface::{Grasp, Surface, SurfaceGraspOptions, grasps_on};
pub use task::{
    CandidateStop, HandGrasps, Hold, Pick, PickBody, Place, Pull, Release, ShapeGraspOptions,
    TaskFailure, TaskOptions, TaskPlan, TaskResult, TaskStep, Turn, grasps, pick, place,
    place_poses, pull, turn,
};
pub use timing::{HandSpeed, JointState, Near, PathTiming, Trajectory, time};
pub use tool_path::{
    HandPath, PoseTolerance, ToolPath, ToolPathOptions, ToolPathResult, ToolPathStop, follow,
};
pub use trajopt::{Goal, PlanFailure, PlanOptions, PlanProblem, PlanResult, plan};
pub use types::{JointTrajectory, Pose, Screw, Solved, StartMotion};
pub use world::{Body, Bounds, Distance, Obstacle, Touch, World};

/// The math types in batchplan's interface (`Vec3`, `Quat`), so callers use the same version.
pub use glam;

/// Compiles the code in the README and the guides under `docs/`.
#[cfg(doctest)]
mod guides {
    #[cfg(feature = "lerobot")]
    #[doc = include_str!("../README.md")]
    pub struct Readme;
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
    #[cfg(feature = "lerobot")]
    #[doc = include_str!("../docs/training-data.md")]
    pub struct TrainingData;
    #[doc = include_str!("../docs/turning.md")]
    pub struct Turning;
}
