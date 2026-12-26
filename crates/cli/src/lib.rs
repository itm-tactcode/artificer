//! Library side of the `artificer` command line: the local model store, and model
//! downloads when the `pull` feature is enabled.

pub mod model_store;

#[cfg(feature = "pull")]
pub mod pull;
