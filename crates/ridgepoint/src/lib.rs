//! Analytical performance model for transformer training and inference.
//!
//! A step is lowered into a list of [`ops::Op`]s with FLOP and HBM-byte counts,
//! each op is timed against a [`hardware::Hardware`] roofline, and the results are
//! aggregated into a [`predict::Prediction`].

mod config;
pub mod dtype;
pub mod error;
pub mod hardware;
pub mod model;
pub mod ops;
pub mod predict;
pub mod roofline;

pub use dtype::Dtype;
pub use error::{Error, Result};
pub use hardware::Hardware;
pub use model::ModelConfig;
pub use ops::Workload;
pub use predict::{Prediction, predict};
