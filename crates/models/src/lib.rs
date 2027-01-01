//! Local model store, and model downloads from Hugging Face when the `pull` feature is
//! enabled. Shared by the `artificer` command line and the desktop app.

pub mod model_store;

#[cfg(feature = "pull")]
pub mod pull;
