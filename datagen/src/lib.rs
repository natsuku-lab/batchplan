//! Training data from [batchplan](https://github.com/natsuku-lab/batchplan)'s plans: reaches with
//! recoveries from perturbed states, pick-and-place episodes, two-arm handovers and reset states,
//! timed within the robot's limits, and their export as NumPy arrays or LeRobot v3.0 datasets.
//!
//! It is built on batchplan, which does not depend on it: generators take a batchplan
//! [`Device`](batchplan::Device), its worlds and problems, and plan through the library's public
//! calls (`solve_ik`, `plan`, `pick`, `place`, `follow`), batched over every task. Errors are
//! batchplan's [`Error`](batchplan::Error).
//!
//! | Call | What it gives |
//! |---|---|
//! | [`datagen::demonstrations`] | Reaches to goal poses, then recoveries from perturbed states. |
//! | [`datagen::recovery_problems`] | Plan problems from perturbed states of solved paths. |
//! | [`datagen::pick_and_place`] | Boxes picked up and set down, one episode per task. |
//! | [`datagen::handover`] | Boxes passed from one hand to the other and set down. |
//! | [`datagen::reset_states`] | Collision-free states perturbed from demonstrations. |
//! | [`npy::export`] | Demonstrations as one `.npy` file per field. |
//! | `lerobot::export` | Demonstrations as a LeRobot v3.0 dataset (feature `lerobot`). |
//!
//! The guide is batchplan's
//! [training data](https://github.com/natsuku-lab/batchplan/blob/main/docs/training-data.md).

// batchplan's rules: from Google's Rust style guide, documented public items, `#[must_use]` pure
// functions, and `expect` with its reason rather than `unwrap` outside tests; and internals
// `pub(crate)`, no `unsafe`, and no environment variables read (clippy.toml).
#![warn(missing_docs, missing_debug_implementations, unreachable_pub)]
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

pub mod datagen;
mod error;
#[cfg(feature = "lerobot")]
pub mod lerobot;
pub mod npy;

/// Compiles the code in batchplan's README, whose third quick start makes a dataset, and in the
/// training-data guide.
#[cfg(all(doctest, feature = "lerobot"))]
mod guides {
    #[doc = include_str!("../../README.md")]
    pub struct Readme;
    #[doc = include_str!("../../docs/training-data.md")]
    pub struct TrainingData;
}
