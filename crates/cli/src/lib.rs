//! Library side of the `artificer` command line: the local model store, and model
//! downloads when the `pull` feature is enabled. Both live in the shared
//! `artificer-models` crate and are re-exported here.

pub use artificer_models::model_store;

#[cfg(feature = "pull")]
pub use artificer_models::pull;
