//! Vision input (0.2.0 vision work): the vision projector (`mmproj`) GGUF loader and its
//! validation (stage V1), and the native CPU vision encoder with Idefics3 / SmolVLM
//! preprocessing (stage V3). No image decoding lives here yet.

mod encoder;
#[cfg(test)]
mod encoder_tests;
mod mmproj;
#[cfg(test)]
mod mmproj_tests;
mod preprocess;

pub use encoder::{
    plan_tiles, EncodedImage, VisionCancel, VisionEncodeOptions, VisionEncoder, VisionError,
    VisionResult, DEFAULT_ACTIVATION_BUDGET_BYTES, DEFAULT_MAX_INPUT_PIXELS,
    DEFAULT_MAX_INPUT_SIDE, DEFAULT_MAX_TILES,
};
pub use mmproj::{
    FfnLayout, Mmproj, MmprojError, MmprojHparams, MmprojLimits, ProjectorType, VisionGeometry,
    DEFAULT_MMPROJ_LIMITS, MMPROJ_ARCHITECTURE,
};
pub use preprocess::{RgbImage, TileMethod, TilePlan};
