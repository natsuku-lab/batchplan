//! What can go wrong, in kinds a host can act on. Messages say what was wrong and where.

use std::path::{Path, PathBuf};

/// Every error batchplan returns, by what a host can do about it.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
#[must_use]
pub enum Error {
    /// The call cannot work with what it was given: array shapes, world indices, worlds uploaded
    /// to another device, options out of range, degenerate geometry.
    #[error("{0}")]
    Input(String),
    /// A robot, scene or collision-model file could not be read or understood.
    #[error("{path}: {message}")]
    Load {
        /// The file.
        path: PathBuf,
        /// What was wrong with it.
        message: String,
    },
    /// No GPU can run the kernels, or the GPU failed while working.
    #[error("{0}")]
    Gpu(String),
    /// The CPU device could not start its threads.
    #[error("{0}")]
    Threads(String),
    /// A trajectory breaks a joint range or a motion limit ([`crate::Trajectory::check`]).
    #[error("{0}")]
    Unsafe(String),
    /// Writing a file (a dataset or a collision model) failed.
    #[error("{0}")]
    Write(String),
}

/// What batchplan's functions return.
pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    /// `Error::Load` of the file at `path`, saying what was wrong with it through each cause.
    pub(crate) fn load(path: &Path, e: impl Into<anyhow::Error>) -> Self {
        Error::Load {
            path: path.to_path_buf(),
            message: format!("{:#}", e.into()),
        }
    }
}

/// Typed code reads no files; its I/O is writing exports.
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Write(e.to_string())
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Write(e.to_string())
    }
}

/// Returns `Error::Input` with a formatted message unless the condition holds.
macro_rules! ensure_input {
    ($cond:expr, $($message:tt)+) => {
        let holds: bool = $cond;
        if !holds {
            return Err($crate::error::Error::Input(format!($($message)+)));
        }
    };
}

/// `Error::Input` with a formatted message.
macro_rules! input {
    ($($message:tt)+) => {
        $crate::error::Error::Input(format!($($message)+))
    };
}

pub(crate) use ensure_input;
pub(crate) use input;
