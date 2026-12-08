//! Batched, collision-aware motion generation on any GPU wgpu supports (Vulkan on AMD, NVIDIA and
//! Intel; Metal; DX12), with a CPU implementation that produces the same results.
//!
//! - **Batch-first.** Every query covers many seeds, problems and worlds at once; a [`Device`]
//!   checks each batch and runs it in parallel on a GPU or on all CPU cores.
//! - **Separate algorithms over shared types.** `ik`, `trajopt`, `tool_path`, `task` and
//!   [`timing`] are independent modules (the planning and grasping modules behind the default
//!   `plan` feature) that take a `Device` and exchange the [`types`]; there are no planner
//!   plugins or runtime configuration. A call answers each problem at its place in the batch: a
//!   `Vec` of answers, or for IK and plans, whose seeds are kept, `at(problem)`.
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
//! println!("solved: {}", result.at(0).is_ok());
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

// The crate's tests of settings no caller gives (`ik::IkSettings`, `trajopt::PlanSettings`) build
// on the fixtures the examples and the tests in `tests/` share, which name the library.
#[cfg(all(test, feature = "plan"))]
extern crate self as batchplan;
#[cfg(all(test, feature = "plan"))]
#[expect(
    unreachable_pub,
    reason = "the fixtures are written for the crates that include them"
)]
#[path = "../examples/common/mod.rs"]
mod common;
mod constraint;
mod cpu;
mod description;
pub mod device;
mod dynamics;
#[cfg(feature = "plan")]
mod edges;
pub mod error;
mod fixtures;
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
pub mod together;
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
pub use device::{CollisionWeights, Contact, Device, Evaluation, RobotPart, WorldPart, Worlds};
pub use dynamics::{Inertial, TorqueOptions};
pub use error::Error;
/// The math types in batchplan's interface (`Vec3`, `Quat`), so callers use the same version.
pub use glam;
pub use gripper::{Gripper, GripperCalibration};
#[cfg(feature = "plan")]
pub use handover::{Handed, Handover, MeetingOptions, handover, handover_grasps, handover_poses};
pub use held::{Grip, Held};
#[cfg(feature = "plan")]
pub use ik::{
    HandResidual, IkFailure, IkOptions, IkProblem, IkResult, IkSeed, IkSolutions, solve_ik,
};
#[cfg(feature = "plan")]
pub use join::{Joined, Sequence, join};
#[cfg(feature = "plan")]
pub use live::{
    FollowStatus, Follower, FollowerOptions, Keeps, ServoStatus, ServoStep, Tick, servo,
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
pub use sdf::{
    DepthFilter, DepthImage, Intrinsics, MapCounts, Occlusion, OccupancyMap, OnShape, RobotMask,
    SdfGrid, SdfOptions, Weighing,
};
pub use spheres::{
    IgnoreReason, IgnoredPair, LinkQualification, PairMeshes, Qualification, SphereBudget,
    SphereOptions,
};
#[cfg(feature = "plan")]
pub use surface::{Grasp, Surface, SurfaceGraspOptions, grasps_on};
#[cfg(feature = "plan")]
pub use task::{
    Articulate, CandidateStop, HandGrasps, Hold, Pick, PickBody, Place, Placed, Release,
    ShapeGraspOptions, Stroke, TaskFailure, TaskOptions, TaskPlan, TaskStep, articulate, grasps,
    pick, place, place_poses,
};
pub use timing::{HandSpeed, JointState, Near, Timing, Trajectory, time};
#[cfg(feature = "plan")]
pub use together::{Conflict, Coordinated, PathStep, Together, together};
#[cfg(feature = "plan")]
pub use tool_path::{
    Followed, HandPath, PoseTolerance, ToolPath, ToolPathOptions, ToolPathStop, follow,
};
#[cfg(feature = "plan")]
pub use trajopt::{Goal, PlanFailure, PlanOptions, PlanProblem, PlanResult, Planned, plan};
pub use types::{Hand, JointTrajectory, ObstacleId, Pose, Screw, StartMotion, WorldId};
pub use world::{Body, Bounds, Distance, Obstacle, Shape, Touch, World};

/// Compiles the code in the README and the guides under `docs/`.
#[cfg(all(doctest, feature = "plan"))]
mod guides {
    #[doc = include_str!("../README.md")]
    pub struct Readme;
    #[doc = include_str!("../docs/grasps.md")]
    pub struct Grasps;
    #[doc = include_str!("../docs/perception.md")]
    pub struct Perception;
    #[doc = include_str!("../docs/placing.md")]
    pub struct Placing;
    #[doc = include_str!("../docs/robots.md")]
    pub struct Robots;
    #[doc = include_str!("../docs/tasks.md")]
    pub struct Tasks;
    #[doc = include_str!("../docs/tool-paths.md")]
    pub struct ToolPaths;
    #[doc = include_str!("../docs/turning.md")]
    pub struct Turning;
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    /// Every failure, status and contact prints as words a caller can show, one sentence per
    /// variant: none empty, no two alike.
    #[cfg(feature = "plan")]
    #[test]
    fn every_failure_status_and_contact_prints_as_words() {
        use glam::Vec3;

        use crate::{
            Blocking, CandidateStop, Contact, FollowStatus, Hand, HandResidual, IkFailure,
            ObstacleId, PlanFailure, Pose, Rest, RestFailure, RobotPart, ServoStatus, TaskFailure,
            TaskStep, ToolPathStop, Trajectory, WorldPart,
        };

        let at = Pose::IDENTITY;
        let missed = HandResidual {
            hand: Hand(1),
            target: at,
            position_error: 0.0123,
            rotation_error: 0.05,
            converged: false,
        };
        let hands = vec![missed.clone()];
        let held = RobotPart::Held(Hand(0));
        let contacts = vec![
            Contact::World {
                part: held.clone(),
                against: WorldPart::Obstacle(ObstacleId(3)),
                distance: -0.004,
            },
            Contact::World {
                part: RobotPart::from("panda_hand"),
                against: WorldPart::Object { part: None },
                distance: 0.002,
            },
            Contact::World {
                part: held.clone(),
                against: WorldPart::Object { part: Some(1) },
                distance: -0.001,
            },
            Contact::World {
                part: held.clone(),
                against: WorldPart::Rider(0),
                distance: -0.001,
            },
            Contact::World {
                part: held.clone(),
                against: WorldPart::OntoRider(2),
                distance: -0.001,
            },
            Contact::SelfCollision {
                parts: [RobotPart::from("panda_link2"), held],
                distance: -0.003,
            },
            Contact::SelfCollision {
                parts: [
                    RobotPart::from("panda_link2"),
                    RobotPart::from("panda_link6"),
                ],
                distance: 0.01,
            },
        ];
        let rest = Rest {
            pose: at,
            support: vec![],
            tipping: 0.3,
            cost: 0.0,
        };
        let blocking = Blocking {
            point: Vec3::X,
            support: false,
        };
        let trajectory = Trajectory {
            dof: 1,
            control_points: vec![0.0; 7],
            knot_interval: 1.0,
            time_points: vec![0.0; 7],
        };
        let stops = [
            ToolPathStop::Unreachable {
                at,
                waypoint: Some(2),
                hands: hands.clone(),
            },
            ToolPathStop::Collision {
                at,
                contacts: contacts.clone(),
            },
            ToolPathStop::Collision {
                at,
                contacts: vec![],
            },
            ToolPathStop::Jump { at },
            ToolPathStop::Stationary,
        ];
        let mut words: Vec<String> = contacts.iter().map(Contact::to_string).collect();
        words.extend(stops.iter().map(ToolPathStop::to_string));
        words.extend(
            [
                IkFailure::Unreachable {
                    hands: hands.clone(),
                },
                IkFailure::Collides {
                    contacts: contacts.clone(),
                },
                IkFailure::ReachedWithoutPush {
                    hands: hands.clone(),
                    configuration: vec![],
                },
            ]
            .iter()
            .map(IkFailure::to_string),
        );
        let converged = HandResidual {
            converged: true,
            ..missed
        };
        words.extend(
            [
                PlanFailure::StartCollides {
                    contacts: contacts.clone(),
                },
                PlanFailure::GoalCollides {
                    contacts: contacts.clone(),
                },
                PlanFailure::GoalUnreachable { hands },
                PlanFailure::GoalUnreachable {
                    hands: vec![converged],
                },
                PlanFailure::NoPath,
                PlanFailure::NoSpline,
                PlanFailure::OutOfTime,
            ]
            .iter()
            .map(PlanFailure::to_string),
        );
        words.extend(
            [
                RestFailure::Unsupported,
                RestFailure::Unheld {
                    pose: at,
                    support: vec![],
                    push: Vec3::Z,
                    blocked: None,
                },
                RestFailure::Tips {
                    pose: at,
                    support: vec![],
                    tipping: 0.05,
                    blocked: Some(blocking),
                },
                RestFailure::Blocked { rest, by: blocking },
            ]
            .iter()
            .map(RestFailure::to_string),
        );
        words.extend(
            [
                FollowStatus::Following,
                FollowStatus::Replanned {
                    at: 1.5,
                    trajectory,
                },
                FollowStatus::ReplanDiscarded,
                FollowStatus::Stopping {
                    contacts: contacts.clone(),
                },
                FollowStatus::Collides {
                    at: 2.0,
                    contacts: contacts.clone(),
                },
                FollowStatus::Arrived,
                FollowStatus::Blocked,
                FollowStatus::Reanchored { off: 0.2 },
            ]
            .iter()
            .map(FollowStatus::to_string),
        );
        words.extend(
            [
                ServoStatus::Normal,
                ServoStatus::Slowing { clearance: 0.02 },
                ServoStatus::Halted { clearance: 0.001 },
                ServoStatus::Arrived,
                ServoStatus::Stalled,
            ]
            .iter()
            .map(ServoStatus::to_string),
        );
        let steps = [
            TaskStep::Start,
            TaskStep::Reach,
            TaskStep::Turn,
            TaskStep::Pull,
            TaskStep::Approach,
            TaskStep::Depart,
            TaskStep::Transit,
            TaskStep::Timing,
        ];
        words.extend(steps.iter().map(TaskStep::to_string));
        let [unreachable, collision, _, jump, _] = stops.clone();
        let mut candidates: Vec<CandidateStop> =
            (stops.into_iter()).map(CandidateStop::Approach).collect();
        candidates.extend([
            CandidateStop::Start {
                contacts: contacts.clone(),
            },
            CandidateStop::Reach(unreachable),
            CandidateStop::Turn {
                turned: 0.4,
                why: collision,
            },
            CandidateStop::Pull {
                pulled: -0.02,
                why: jump.clone(),
            },
            CandidateStop::Depart(jump),
            CandidateStop::Constrained,
            CandidateStop::Transit(PlanFailure::NoSpline),
            CandidateStop::Timing,
        ]);
        words.extend(candidates.iter().map(CandidateStop::to_string));
        words.push(TaskFailure { candidates }.to_string());
        for (k, word) in words.iter().enumerate() {
            assert!(
                !word.is_empty() && words[..k].iter().all(|other| other != word),
                "{k}: {word:?}"
            );
        }
        assert_eq!(
            contacts[0].to_string(),
            "what hand 0 holds is 4.0 mm into obstacle 3"
        );
        assert_eq!(
            PlanFailure::StartCollides { contacts }.to_string(),
            "the start collides: what hand 0 holds is 4.0 mm into obstacle 3, and 6 more"
        );
    }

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
                assert!(
                    matches!(fence, "```rust" | "```rust,no_run"),
                    "{page}: Rust blocks must run or compile as doctests"
                );
            }
        }
    }
}
