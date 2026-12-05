//! What depth cameras show, as objects: which pixels are one thing, what shape it has and what
//! it rests on, and which object is which from one look to the next.
//!
//! miru is the perception [batchplan](https://github.com/natsuku-lab/batchplan) leaves out.
//! batchplan turns depth images into a collision world and plans on what the cameras saw; miru
//! says what the depth shows. It is built on batchplan, which does not depend on it: a view is
//! batchplan's [`DepthImage`](batchplan::DepthImage) with what a look needs besides, the shapes
//! the world is known to hold are its [`Obstacle`](batchplan::Obstacle)s, an object's solids
//! come back as obstacles, and a look runs on a [`Device`](batchplan::Device)'s threads.
//!
//! - **One call.** [`look`] takes every camera's posed depth and colour, where the robot is in
//!   each image and the shapes the world already knows, and returns a [`Scene`]: the objects,
//!   and for each pixel of each view what it shows ([`Label`]).
//! - **State in the result.** A scene is passed to the next look, which keeps each object's id
//!   while it stays where it was, and keeps what it cannot see as the scene had it. There is no
//!   handle of miru's to keep and nothing to configure at run time.
//! - **Masks in, where a caller has them.** A mask model's instance masks come in as a number per
//!   pixel ([`View::masks`]) and join or divide what the depth alone cannot. Without them, objects
//!   are told apart by where the depth jumps and where surfaces meet in a concave crease, at the
//!   scale the cameras' noise allows. miru runs no model and never asks one for coordinates.
//! - **The same on any machine's threads.** A scene does not depend on how many threads the
//!   device has: each piece of a look's work is one thread's alone, and the results are taken in
//!   the pieces' order.
//!
//! | Call | What it gives |
//! |---|---|
//! | [`look`] | The objects of views and known shapes, and what each pixel shows. |
//! | [`observe`] | A look through batchplan: depth filtered, robot masked, the rest fused. |
//! | [`Memory::after`] | The memory after acts: a pick, a let-go, a push, a loss ([`Act`]). |
//! | [`Memory::world`] | The world to plan a [`Step`] against, each obstacle named ([`Of`]). |
//! | [`Kept::surface`] | An object's readings, for `grasps_on`, `rests_on` and `falls_into`. |
//! | [`Kept::surface_of`] | The readings of several objects picked as one thing, for `grasps_on`. |
//! | [`Kept::surface_about`] | Every reading about a point, for a place into what stands there. |
//! | [`Kept::surface_held`] | What a hand holds as a surface where a hold has it, to place onto. |
//! | [`Kept::riding`] | Whether what rides on what a hand holds was seen there, unseen or gone. |
//! | [`Kept::labels_at`] | Which object a measured point lies on, by camera. |
//! | [`Observed::grip_worlds`] | Worlds where the fingers may touch a measured part. |
//! | [`GripWorlds::plan`] | Plans ordered grasps on those worlds, least cost first. |
//! | [`Observed::picked`] | The memory after a pick planned on such a world. |
//! | [`Kept::turn_grips`] | Grips to turn a control, in groups to plan in order. |
//! | [`Kept::extractions`] | Straight lifts out of an opening the look measured. |
//! | [`Kept::enclosing`] | What holds an object in where the look measured no opening. |
//!
//! ```
//! use batchplan::glam::{Quat, Vec3};
//! use batchplan::{DepthImage, Device, Intrinsics, Obstacle, Pose};
//! use miru::{Label, Look, LookOptions, Noise, Scene, View};
//!
//! # let urdf = r#"<robot name="none"><link name="base"/><link name="tip"/>
//! #     <joint name="joint" type="revolute"><parent link="base"/><child link="tip"/>
//! #     <axis xyz="0 0 1"/><limit lower="-1" upper="1" velocity="1" effort="1"/>
//! #     </joint></robot>"#;
//! # let robot = batchplan::Robot::from_urdf(urdf, &batchplan::RobotOptions::default())?;
//! // The device the robot's motions are planned on: a look runs on its threads.
//! let device = Device::cpu(&robot)?;
//! // A camera 1 m over a table, looking straight down at it: from your driver.
//! let depth = vec![1.0; 64 * 48];
//! let view = View {
//!     image: DepthImage {
//!         depth: &depth,
//!         width: 64,
//!         intrinsics: Intrinsics { fx: 60.0, fy: 60.0, cx: 31.5, cy: 23.5 },
//!         camera: Pose::new(
//!             Vec3::new(0.5, 0.0, 1.0),
//!             Quat::from_rotation_x(std::f32::consts::PI),
//!         ),
//!     },
//!     color: &[],
//!     // A stereo camera's, from its datasheet: 640 pixels' focal length, 5 cm between its
//!     // imagers, matching to 0.08 of a pixel; 2.5 mm at 1 m, growing with the depth squared.
//!     noise: Noise::stereo(640.0, 0.05, 0.08),
//!     robot: &[],
//!     // No mask model's numbers: geometry alone.
//!     masks: &[],
//! };
//! // The table is known, as the world the robot plans in has it: its top is the plane z = 0.
//! let table = Obstacle::cuboid(Vec3::new(0.5, 0.0, -0.02), Vec3::new(0.6, 0.6, 0.02));
//! let look = Look { views: &[view], known: &[table] };
//! let scene = miru::look(&device, &look, &Scene::default(), &LookOptions::default())?;
//! assert!(scene.objects.is_empty());
//! assert!(scene.labels[0].iter().all(|label| *label == Label::Known(0)));
//! # Ok::<(), batchplan::Error>(())
//! ```

// batchplan's rules: from Google's Rust style guide, documented public items, `#[must_use]` pure
// functions, and `expect` with its reason rather than `unwrap` outside tests; and internals
// `pub(crate)`, no `unsafe`, and no environment variables read (clippy.toml).
#![warn(missing_docs, missing_debug_implementations, unreachable_pub)]
#![deny(unsafe_code)]
#![warn(clippy::must_use_candidate, clippy::return_self_not_must_use)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::disallowed_methods))]

/// Compiles the code in the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

/// Compiles the code in `docs/grips.md`.
#[cfg(doctest)]
#[doc = include_str!("../docs/grips.md")]
struct Grips;

// Which of these last, which are frozen and which are leaving: AGENTS.md, Tiers.
mod bar;
mod closure;
mod error;
mod extraction;
mod fit;
mod grip;
mod grip_plan;
mod look;
mod masks;
mod memory;
mod scene;
mod segment;
mod threads;
mod turn;
mod view;

#[doc(hidden)]
pub use bar::BarOnDisk;
pub use closure::ClosureEvidence;
pub use extraction::Extraction;
pub use grip::{GripWorlds, Gripped};
pub use grip_plan::{
    GripCandidate, GripFailure, GripOutcome, GripPlan, GripPlans, GripSearch, GripStop, GripTarget,
    GripTask, SupportedObjects,
};
pub use look::{Look, LookOptions, Noise, View, look};
pub use memory::{
    Act, Camera, Kept, Memory, MemoryOptions, Observed, Of, Planned, Riding, Stance, Step, Under,
    observe,
};
pub use scene::{Label, Object, Scene, Shape, Support};
pub use turn::{GripSource, TurnGrip, TurnGrips, TurnGroup};
