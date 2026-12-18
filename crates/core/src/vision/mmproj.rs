//! Vision projector (`mmproj`) GGUF: hyperparameters, tensor inventory and text-model match.
//!
//! An mmproj is a separate GGUF (`general.architecture = "clip"`) holding a vision encoder and
//! the projector that maps its output into the text model's embedding space. Key and tensor
//! names follow llama.cpp `tools/mtmd/clip-impl.h` / `clip.cpp` (pinned at `8642541b`) and were
//! checked against the published `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`.
//!
//! The file is untrusted. Parsing goes through the hardened `gguf` loader; every hyperparameter
//! is range-checked before anything is sized from it, and every tensor's name, shape and type is
//! checked against the hyperparameters, so later stages can trust the geometry.
//!
//! Errors never contain a file path: I/O failures keep only the `std::io::ErrorKind`, and
//! strings that come from the file are shown only when they look like plain identifiers.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;

use gguf::{GgufModel, LoadMode, LoadOptions, Metadata, TensorInfo, TensorType};
use thiserror::Error;

use crate::config::ModelConfig;

/// `general.architecture` of a vision projector file.
pub const MMPROJ_ARCHITECTURE: &str = "clip";

mod key {
    pub const ARCH: &str = "general.architecture";
    pub const HAS_VISION: &str = "clip.has_vision_encoder";
    pub const HAS_AUDIO: &str = "clip.has_audio_encoder";
    pub const PROJ_TYPE: &str = "clip.projector_type";
    pub const VISION_PROJ_TYPE: &str = "clip.vision.projector_type";
    pub const USE_SILU: &str = "clip.use_silu";
    pub const USE_GELU: &str = "clip.use_gelu";
    pub const N_EMBD: &str = "clip.vision.embedding_length";
    pub const N_FF: &str = "clip.vision.feed_forward_length";
    pub const N_BLOCK: &str = "clip.vision.block_count";
    pub const N_HEAD: &str = "clip.vision.attention.head_count";
    pub const N_HEAD_KV: &str = "clip.vision.attention.head_count_kv";
    pub const HEAD_DIM: &str = "clip.vision.attention.head_dim";
    pub const LN_EPS: &str = "clip.vision.attention.layer_norm_epsilon";
    pub const PROJ_DIM: &str = "clip.vision.projection_dim";
    pub const IMAGE_SIZE: &str = "clip.vision.image_size";
    pub const PATCH_SIZE: &str = "clip.vision.patch_size";
    pub const IMAGE_MEAN: &str = "clip.vision.image_mean";
    pub const IMAGE_STD: &str = "clip.vision.image_std";
    pub const SCALE_FACTOR: &str = "clip.vision.projector.scale_factor";
    pub const PREPROC_IMAGE_SIZE: &str = "clip.vision.preproc_image_size";
}

/// Errors from loading or validating an mmproj. None of them carries a file path.
#[derive(Debug, Error)]
pub enum MmprojError {
    #[error("cannot read the vision projector file: {kind}")]
    Io { kind: std::io::ErrorKind },

    #[error("the vision projector file is not a valid GGUF: {0}")]
    Format(String),

    #[error("not a vision projector file: general.architecture is {found}, expected clip")]
    NotClip { found: String },

    #[error(
        "the vision projector file has no vision encoder (clip.has_vision_encoder is not true)"
    )]
    NoVisionEncoder,

    #[error("vision projector files with an audio encoder are not supported")]
    AudioEncoderUnsupported,

    #[error("unsupported vision projector type {0} (supported: idefics3, gemma3)")]
    UnknownProjector(String),

    #[error("vision projector metadata key {0} is missing")]
    MissingKey(&'static str),

    #[error("vision projector metadata key {key}: {msg}")]
    BadKey { key: &'static str, msg: String },

    #[error("vision projector metadata key {key} is {value}, outside {min}..={max}")]
    OutOfRange {
        key: &'static str,
        value: u64,
        min: u64,
        max: u64,
    },

    #[error("vision projector tensor {0} is missing")]
    MissingTensor(String),

    #[error("vision projector tensor {0} is not expected for this projector")]
    UnexpectedTensor(String),

    #[error("vision projector tensor {0} appears more than once")]
    DuplicateTensor(String),

    #[error("vision projector tensor {name} has shape {found:?}, expected {expected:?}")]
    TensorShape {
        name: String,
        expected: Vec<u64>,
        found: Vec<u64>,
    },

    #[error("vision projector tensor {name} has unsupported type {ty}")]
    TensorType { name: String, ty: &'static str },

    #[error(
        "vision projector output width {mmproj} does not match the text model's embedding \
         width {text}"
    )]
    EmbeddingWidthMismatch { mmproj: u64, text: u64 },

    #[error(
        "vision projector type {projector} does not fit a {text_arch} text model (expected {expected})"
    )]
    ArchMismatch {
        projector: &'static str,
        text_arch: String,
        expected: &'static str,
    },
}

type Result<T> = std::result::Result<T, MmprojError>;

/// A string from the file or the caller, shown only when it is a plain identifier (so a
/// path-like or control-character string can never reach an error message).
fn printable(s: &str) -> String {
    let ok = !s.is_empty()
        && s.len() <= 64
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    if ok {
        s.to_owned()
    } else {
        "(unprintable)".to_owned()
    }
}

/// `gguf::Error` without the path: I/O keeps only its kind; the rest are format errors.
fn from_gguf(e: gguf::Error) -> MmprojError {
    match e {
        gguf::Error::Io { source, .. } | gguf::Error::IoSimple(source) => MmprojError::Io {
            kind: source.kind(),
        },
        // Format errors are re-described without the strings the file itself stores (tensor
        // names, metadata keys): those are untrusted and may look like paths.
        other => MmprojError::Format(format_error_without_file_strings(&other)),
    }
}

/// A gguf parse error as text, leaving out every string read from the file. Numbers (offsets,
/// lengths, type ids, limits) are kept so the error stays diagnostic.
fn format_error_without_file_strings(e: &gguf::Error) -> String {
    use gguf::Error as G;
    match e {
        G::Io { source, .. } | G::IoSimple(source) => format!("I/O error: {}", source.kind()),
        G::InvalidMetadataKey { .. } => "a metadata key is not valid UTF-8 ASCII".into(),
        G::EmptyTensorShape { .. } => "a tensor has zero dimensions".into(),
        G::TooManyDimensions { n_dims, max, .. } => {
            format!("a tensor has too many dimensions: {n_dims} (max {max})")
        }
        G::TensorDataOutOfBounds {
            offset,
            size,
            region_size,
            ..
        } => format!(
            "a tensor's data is out of bounds: offset {offset} + size {size} exceeds the tensor \
             data region of {region_size} bytes"
        ),
        G::MisalignedTensor {
            offset, alignment, ..
        } => format!("a tensor offset {offset} is not aligned to {alignment}"),
        G::MetadataKeyNotFound(_) => "a required metadata key is missing".into(),
        G::MetadataTypeMismatch { expected, .. } => {
            format!("a metadata key has an unexpected type (wanted {expected})")
        }
        G::TensorNotFound(_) => "a required tensor is missing".into(),
        // These carry only numbers, type ids and offsets. Still drop any backtick-quoted part
        // in case a future message adds a file string.
        G::InvalidMagic { .. }
        | G::UnsupportedVersion { .. }
        | G::UnexpectedEof { .. }
        | G::InvalidMetadataType(_)
        | G::InvalidBool(_)
        | G::InvalidUtf8 { .. }
        | G::UnknownTensorType(_)
        | G::StringTooLong { .. }
        | G::ArrayTooLarge { .. }
        | G::ArrayNestingTooDeep { .. }
        | G::ArrayExceedsFile { .. }
        | G::MetadataTooLarge { .. }
        | G::UncomputableTensorSize { .. } => strip_quoted(&e.to_string()),
        // Free-form text: could hold anything from the file.
        G::Other(_) => "invalid GGUF structure".into(),
    }
}

/// `text` with every backtick-quoted span replaced by a placeholder.
fn strip_quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut quoted = false;
    for c in text.chars() {
        if c == '\x60' {
            if !quoted {
                out.push_str("(omitted)");
            }
            quoted = !quoted;
        } else if !quoted {
            out.push(c);
        }
    }
    out
}

/// Projector families this engine knows (llama.cpp `clip.projector_type` strings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectorType {
    /// SmolVLM / Idefics3: SigLIP, pixel shuffle by `scale_factor`, one linear (`mm.model.fc`).
    Idefics3,
    /// Gemma 3: SigLIP, average pool by `scale_factor` (default 4), RMS norm, linear.
    Gemma3,
}

impl ProjectorType {
    pub fn from_clip_str(s: &str) -> Option<Self> {
        match s {
            "idefics3" => Some(Self::Idefics3),
            "gemma3" => Some(Self::Gemma3),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idefics3 => "idefics3",
            Self::Gemma3 => "gemma3",
        }
    }

    /// `general.architecture` values of the text models this projector feeds (SmolVLM's text
    /// side is a llama-architecture SmolLM2).
    pub fn text_architectures(self) -> &'static [&'static str] {
        match self {
            Self::Idefics3 => &["llama"],
            Self::Gemma3 => &["gemma3"],
        }
    }
}

/// Upper bounds on mmproj hyperparameters. Real files sit far below them (SmolVLM-256M: width
/// 768, 12 blocks, 512 px; Gemma 3: width 1152, 27 blocks, 896 px); a value above them is
/// treated as a hostile or broken file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmprojLimits {
    pub max_image_size: u64,
    pub max_patch_size: u64,
    /// Patches per tile (positions in `v.position_embd.weight`).
    pub max_patches: u64,
    pub max_block_count: u64,
    pub max_head_count: u64,
    pub max_embedding_length: u64,
    pub max_feed_forward_length: u64,
    pub max_projection_dim: u64,
    pub max_scale_factor: u64,
    pub max_preproc_image_size: u64,
}

/// The limits [`Mmproj::load`] applies.
pub const DEFAULT_MMPROJ_LIMITS: MmprojLimits = MmprojLimits {
    max_image_size: 2048,
    max_patch_size: 64,
    max_patches: 16_384,
    max_block_count: 64,
    max_head_count: 128,
    max_embedding_length: 8192,
    max_feed_forward_length: 65_536,
    max_projection_dim: 32_768,
    max_scale_factor: 8,
    max_preproc_image_size: 8192,
};

impl Default for MmprojLimits {
    fn default() -> Self {
        DEFAULT_MMPROJ_LIMITS
    }
}

/// Validated vision hyperparameters.
#[derive(Debug, Clone, PartialEq)]
pub struct MmprojHparams {
    pub projector: ProjectorType,
    pub n_embd: u64,
    pub n_ff: u64,
    pub n_layer: u64,
    pub n_head: u64,
    pub head_dim: u64,
    /// Projector output width; equals the text model's embedding width.
    pub projection_dim: u64,
    pub layer_norm_eps: f32,
    /// Side of the square tile the encoder sees, in pixels.
    pub image_size: u64,
    pub patch_size: u64,
    /// Pixel-shuffle (Idefics3) or pooling (Gemma 3) factor per side.
    pub scale_factor: u64,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub use_gelu: bool,
    /// Idefics3: longest image edge before tiling (`clip.vision.preproc_image_size`), if set.
    pub preproc_image_size: Option<u64>,
}

/// Token geometry, computable before any pixel is decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionGeometry {
    pub image_size: u64,
    pub patch_size: u64,
    pub patches_per_side: u64,
    pub patches_per_tile: u64,
    pub scale_factor: u64,
    pub tokens_per_side: u64,
    /// Embeddings one tile contributes to the text model.
    pub tokens_per_tile: u64,
    pub projected_width: u64,
}

impl VisionGeometry {
    /// Geometry from its parts; `None` when a size is zero or does not divide evenly.
    pub fn from_parts(
        image_size: u64,
        patch_size: u64,
        scale_factor: u64,
        projected_width: u64,
    ) -> Option<Self> {
        if image_size == 0 || patch_size == 0 || scale_factor == 0 || projected_width == 0 {
            return None;
        }
        if !image_size.is_multiple_of(patch_size) {
            return None;
        }
        let patches_per_side = image_size / patch_size;
        if !patches_per_side.is_multiple_of(scale_factor) {
            return None;
        }
        let tokens_per_side = patches_per_side / scale_factor;
        Some(Self {
            image_size,
            patch_size,
            patches_per_side,
            patches_per_tile: patches_per_side.checked_mul(patches_per_side)?,
            scale_factor,
            tokens_per_side,
            tokens_per_tile: tokens_per_side.checked_mul(tokens_per_side)?,
            projected_width,
        })
    }

    /// Embeddings for `tiles` tiles (`None` on overflow).
    pub fn tokens_for_tiles(&self, tiles: u64) -> Option<u64> {
        self.tokens_per_tile.checked_mul(tiles)
    }
}

/// Which names hold the encoder MLP weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnLayout {
    /// `ffn_up` is n_embd -> n_ff and `ffn_down` is n_ff -> n_embd.
    Standard,
    /// Older conversions (including the published SmolVLM mmproj) store them under swapped
    /// names; llama.cpp detects this from `ffn_down.weight`'s input width and swaps them back.
    LegacySwapped,
}

impl FfnLayout {
    /// Tensor-name stem (`ffn_up` / `ffn_down`) holding the n_embd -> n_ff matrix.
    pub fn up_stem(self) -> &'static str {
        match self {
            Self::Standard => "ffn_up",
            Self::LegacySwapped => "ffn_down",
        }
    }

    /// Tensor-name stem holding the n_ff -> n_embd matrix.
    pub fn down_stem(self) -> &'static str {
        match self {
            Self::Standard => "ffn_down",
            Self::LegacySwapped => "ffn_up",
        }
    }
}

/// A loaded, validated vision projector.
pub struct Mmproj {
    hparams: MmprojHparams,
    geometry: VisionGeometry,
    ffn_layout: FfnLayout,
    gguf: GgufModel,
}

impl fmt::Debug for Mmproj {
    // No path: `GgufModel`'s own Debug prints it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mmproj")
            .field("hparams", &self.hparams)
            .field("geometry", &self.geometry)
            .field("ffn_layout", &self.ffn_layout)
            .field("tensor_count", &self.gguf.tensor_count())
            .finish_non_exhaustive()
    }
}

impl Mmproj {
    /// Memory-map and validate an mmproj with [`DEFAULT_MMPROJ_LIMITS`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_limits(path, &DEFAULT_MMPROJ_LIMITS)
    }

    pub fn load_with_limits(path: impl AsRef<Path>, limits: &MmprojLimits) -> Result<Self> {
        let opts = LoadOptions {
            mode: LoadMode::Mmap,
            validate_tensor_bounds: true,
        };
        let g = GgufModel::load_with(path.as_ref(), opts).map_err(from_gguf)?;
        Self::from_gguf_with_limits(g, limits)
    }

    /// Validate an in-memory mmproj (tests, synthetic files).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let g = GgufModel::from_bytes(bytes).map_err(from_gguf)?;
        Self::from_gguf(g)
    }

    pub fn from_gguf(g: GgufModel) -> Result<Self> {
        Self::from_gguf_with_limits(g, &DEFAULT_MMPROJ_LIMITS)
    }

    pub fn from_gguf_with_limits(g: GgufModel, limits: &MmprojLimits) -> Result<Self> {
        let hparams = parse_hparams(g.metadata(), limits)?;
        let geometry = VisionGeometry::from_parts(
            hparams.image_size,
            hparams.patch_size,
            hparams.scale_factor,
            hparams.projection_dim,
        )
        .ok_or(MmprojError::BadKey {
            key: key::IMAGE_SIZE,
            msg: "image geometry does not divide evenly".into(),
        })?;
        let ffn_layout = validate_tensors(g.tensors(), &hparams, &geometry)?;
        Ok(Self {
            hparams,
            geometry,
            ffn_layout,
            gguf: g,
        })
    }

    pub fn hparams(&self) -> &MmprojHparams {
        &self.hparams
    }

    pub fn geometry(&self) -> &VisionGeometry {
        &self.geometry
    }

    pub fn projector(&self) -> ProjectorType {
        self.hparams.projector
    }

    pub fn ffn_layout(&self) -> FfnLayout {
        self.ffn_layout
    }

    /// The underlying GGUF (tensor data for the encoder).
    pub fn gguf(&self) -> &GgufModel {
        &self.gguf
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.gguf.find_tensor(name)
    }

    /// Check that this projector feeds `text`: same embedding width, compatible architecture.
    pub fn validate_against_text_model(&self, text: &ModelConfig) -> Result<()> {
        self.validate_against_text(u64::from(text.n_embd), &text.arch_str)
    }

    /// [`Self::validate_against_text_model`] from the text model's `n_embd` and
    /// `general.architecture`.
    pub fn validate_against_text(&self, text_n_embd: u64, text_arch: &str) -> Result<()> {
        let p = self.hparams.projector;
        if !p.text_architectures().contains(&text_arch) {
            return Err(MmprojError::ArchMismatch {
                projector: p.as_str(),
                text_arch: printable(text_arch),
                expected: p.text_architectures()[0],
            });
        }
        if self.hparams.projection_dim != text_n_embd {
            return Err(MmprojError::EmbeddingWidthMismatch {
                mmproj: self.hparams.projection_dim,
                text: text_n_embd,
            });
        }
        Ok(())
    }
}

fn bad(key: &'static str, msg: impl Into<String>) -> MmprojError {
    MmprojError::BadKey {
        key,
        msg: msg.into(),
    }
}

fn opt_u64(md: &Metadata, k: &'static str) -> Result<Option<u64>> {
    md.get_u64(k)
        .map_err(|_| bad(k, "expected a non-negative integer"))
}

fn opt_bool(md: &Metadata, k: &'static str) -> Result<Option<bool>> {
    md.get_bool(k).map_err(|_| bad(k, "expected a bool"))
}

fn opt_str<'a>(md: &'a Metadata, k: &'static str) -> Result<Option<&'a str>> {
    md.get_str(k).map_err(|_| bad(k, "expected a string"))
}

fn in_range(k: &'static str, v: u64, min: u64, max: u64) -> Result<u64> {
    if (min..=max).contains(&v) {
        Ok(v)
    } else {
        Err(MmprojError::OutOfRange {
            key: k,
            value: v,
            min,
            max,
        })
    }
}

fn req_u64(md: &Metadata, k: &'static str, min: u64, max: u64) -> Result<u64> {
    let v = opt_u64(md, k)?.ok_or(MmprojError::MissingKey(k))?;
    in_range(k, v, min, max)
}

fn f32x3(md: &Metadata, k: &'static str) -> Result<[f32; 3]> {
    let v = md.get(k).ok_or(MmprojError::MissingKey(k))?;
    let arr = v
        .as_array()
        .ok_or_else(|| bad(k, "expected an array of 3 floats"))?;
    if arr.len() != 3 {
        return Err(bad(k, format!("expected 3 values, found {}", arr.len())));
    }
    let mut out = [0f32; 3];
    for (o, x) in out.iter_mut().zip(&arr.values) {
        let f = x
            .as_f64()
            .ok_or_else(|| bad(k, "expected an array of 3 floats"))? as f32;
        if !f.is_finite() {
            return Err(bad(k, "values must be finite"));
        }
        *o = f;
    }
    Ok(out)
}

fn parse_hparams(md: &Metadata, lim: &MmprojLimits) -> Result<MmprojHparams> {
    let arch = opt_str(md, key::ARCH)?.ok_or(MmprojError::MissingKey(key::ARCH))?;
    if arch != MMPROJ_ARCHITECTURE {
        return Err(MmprojError::NotClip {
            found: printable(arch),
        });
    }
    if opt_bool(md, key::HAS_VISION)? != Some(true) {
        return Err(MmprojError::NoVisionEncoder);
    }
    if opt_bool(md, key::HAS_AUDIO)? == Some(true) {
        return Err(MmprojError::AudioEncoderUnsupported);
    }
    let proj = match opt_str(md, key::PROJ_TYPE)? {
        Some(s) => s,
        None => {
            opt_str(md, key::VISION_PROJ_TYPE)?.ok_or(MmprojError::MissingKey(key::PROJ_TYPE))?
        }
    };
    let projector = ProjectorType::from_clip_str(proj)
        .ok_or_else(|| MmprojError::UnknownProjector(printable(proj)))?;

    let n_embd = req_u64(md, key::N_EMBD, 1, lim.max_embedding_length)?;
    let n_head = req_u64(md, key::N_HEAD, 1, lim.max_head_count)?;
    if !n_embd.is_multiple_of(n_head) {
        return Err(bad(key::N_HEAD, "does not divide the embedding length"));
    }
    let head_dim = n_embd / n_head;
    if let Some(h) = opt_u64(md, key::HEAD_DIM)? {
        if h != head_dim {
            return Err(bad(
                key::HEAD_DIM,
                "must equal embedding_length / head_count",
            ));
        }
    }
    if let Some(kv) = opt_u64(md, key::N_HEAD_KV)? {
        if kv != n_head {
            return Err(bad(
                key::N_HEAD_KV,
                "grouped KV heads are not supported in the vision encoder",
            ));
        }
    }
    let n_ff = req_u64(md, key::N_FF, 1, lim.max_feed_forward_length)?;
    let n_layer = req_u64(md, key::N_BLOCK, 1, lim.max_block_count)?;
    let projection_dim = req_u64(md, key::PROJ_DIM, 1, lim.max_projection_dim)?;

    let eps = md
        .get_f64(key::LN_EPS)
        .map_err(|_| bad(key::LN_EPS, "expected a float"))?
        .ok_or(MmprojError::MissingKey(key::LN_EPS))? as f32;
    if !(eps.is_finite() && eps > 0.0 && eps < 1.0) {
        return Err(bad(key::LN_EPS, "must be finite and in (0, 1)"));
    }

    let image_size = req_u64(md, key::IMAGE_SIZE, 1, lim.max_image_size)?;
    let patch_size = req_u64(md, key::PATCH_SIZE, 1, lim.max_patch_size)?;
    if !image_size.is_multiple_of(patch_size) {
        return Err(bad(key::IMAGE_SIZE, "is not a multiple of the patch size"));
    }
    let per_side = image_size / patch_size;
    let patches = per_side.checked_mul(per_side).ok_or_else(|| {
        bad(
            key::IMAGE_SIZE,
            format!(
                "gives more than {} patches per side, which overflows",
                u32::MAX
            ),
        )
    })?;
    if patches > lim.max_patches {
        return Err(bad(
            key::IMAGE_SIZE,
            format!(
                "gives {patches} patches per tile, above the limit of {}",
                lim.max_patches
            ),
        ));
    }
    let scale_factor = match (projector, opt_u64(md, key::SCALE_FACTOR)?) {
        (_, Some(f)) => in_range(key::SCALE_FACTOR, f, 1, lim.max_scale_factor)?,
        // llama.cpp's Gemma 3 default (every released size uses it).
        (ProjectorType::Gemma3, None) => 4,
        (ProjectorType::Idefics3, None) => return Err(MmprojError::MissingKey(key::SCALE_FACTOR)),
    };
    if !per_side.is_multiple_of(scale_factor) {
        return Err(bad(
            key::SCALE_FACTOR,
            "does not divide the patches per side",
        ));
    }

    let image_mean = f32x3(md, key::IMAGE_MEAN)?;
    let image_std = f32x3(md, key::IMAGE_STD)?;
    if image_std.iter().any(|&s| s <= 0.0) {
        return Err(bad(key::IMAGE_STD, "values must be positive"));
    }

    if opt_bool(md, key::USE_SILU)? == Some(true) {
        return Err(bad(
            key::USE_SILU,
            "a SiLU vision MLP is not supported for this projector",
        ));
    }
    let use_gelu = opt_bool(md, key::USE_GELU)?.unwrap_or(false);

    let preproc_image_size = match opt_u64(md, key::PREPROC_IMAGE_SIZE)? {
        Some(v) => Some(in_range(
            key::PREPROC_IMAGE_SIZE,
            v,
            image_size,
            lim.max_preproc_image_size.max(image_size),
        )?),
        None => None,
    };

    Ok(MmprojHparams {
        projector,
        n_embd,
        n_ff,
        n_layer,
        n_head,
        head_dim,
        projection_dim,
        layer_norm_eps: eps,
        image_size,
        patch_size,
        scale_factor,
        image_mean,
        image_std,
        use_gelu,
        preproc_image_size,
    })
}

/// Allowed types per tensor role.
#[derive(Clone, Copy)]
enum Role {
    /// Attention, MLP and projector matrices (dequantized or dotted by existing kernels).
    Matrix,
    /// Patch and position embeddings.
    Embedding,
    /// Norm weights and biases.
    Vector,
}

impl Role {
    fn allows(self, t: TensorType) -> bool {
        use TensorType as T;
        match self {
            Role::Matrix => matches!(
                t,
                T::F32 | T::F16 | T::BF16 | T::Q8_0 | T::Q4_0 | T::Q4_1 | T::Q5_0 | T::Q5_1
            ),
            Role::Embedding => matches!(t, T::F32 | T::F16 | T::BF16),
            Role::Vector => matches!(t, T::F32 | T::F16),
        }
    }
}

struct Want {
    name: String,
    shape: Vec<u64>,
    role: Role,
    required: bool,
}

fn want(name: impl Into<String>, shape: Vec<u64>, role: Role) -> Want {
    Want {
        name: name.into(),
        shape,
        role,
        required: true,
    }
}

fn check_one(t: &TensorInfo, w: &Want) -> Result<()> {
    if t.shape != w.shape {
        return Err(MmprojError::TensorShape {
            name: w.name.clone(),
            expected: w.shape.clone(),
            found: t.shape.clone(),
        });
    }
    let ty = t.tensor_type;
    let bs = ty.block_size();
    if !w.role.allows(ty) || bs == 0 || !w.shape[0].is_multiple_of(bs) {
        return Err(MmprojError::TensorType {
            name: w.name.clone(),
            ty: ty.name(),
        });
    }
    Ok(())
}

/// Check the tensor inventory against the hyperparameters. Every expected tensor must be
/// present with the exact shape and an allowed type; nothing else may be in the file.
fn validate_tensors(
    tensors: &[TensorInfo],
    h: &MmprojHparams,
    geo: &VisionGeometry,
) -> Result<FfnLayout> {
    let mut by_name: HashMap<&str, &TensorInfo> = HashMap::with_capacity(tensors.len());
    for t in tensors {
        if by_name.insert(t.name.as_str(), t).is_some() {
            return Err(MmprojError::DuplicateTensor(printable(&t.name)));
        }
    }
    let find = |n: &str| by_name.get(n).copied();
    let (d, ff, p) = (h.n_embd, h.n_ff, h.patch_size);

    // Same rule as llama.cpp: names are swapped when ffn_down takes n_embd inputs.
    let ffn_layout = match find("v.blk.0.ffn_down.weight") {
        Some(t) if ff != d && t.shape.first() == Some(&d) => FfnLayout::LegacySwapped,
        _ => FfnLayout::Standard,
    };
    let (up, down) = (ffn_layout.up_stem(), ffn_layout.down_stem());

    let mut wants = vec![
        want("v.patch_embd.weight", vec![p, p, 3, d], Role::Embedding),
        Want {
            required: false,
            ..want("v.patch_embd.bias", vec![d], Role::Vector)
        },
        want(
            "v.position_embd.weight",
            vec![d, geo.patches_per_tile],
            Role::Embedding,
        ),
    ];
    for i in 0..h.n_layer {
        let b = |s: &str| format!("v.blk.{i}.{s}");
        for m in ["attn_q", "attn_k", "attn_v", "attn_out"] {
            wants.push(want(b(&format!("{m}.weight")), vec![d, d], Role::Matrix));
            wants.push(want(b(&format!("{m}.bias")), vec![d], Role::Vector));
        }
        for n in ["ln1", "ln2"] {
            wants.push(want(b(&format!("{n}.weight")), vec![d], Role::Vector));
            wants.push(want(b(&format!("{n}.bias")), vec![d], Role::Vector));
        }
        wants.push(want(b(&format!("{up}.weight")), vec![d, ff], Role::Matrix));
        wants.push(want(b(&format!("{up}.bias")), vec![ff], Role::Vector));
        wants.push(want(
            b(&format!("{down}.weight")),
            vec![ff, d],
            Role::Matrix,
        ));
        wants.push(want(b(&format!("{down}.bias")), vec![d], Role::Vector));
    }
    // Post-LN is optional, but weight and bias come together.
    let post_ln = find("v.post_ln.weight").is_some() || find("v.post_ln.bias").is_some();
    if post_ln {
        wants.push(want("v.post_ln.weight", vec![d], Role::Vector));
        wants.push(want("v.post_ln.bias", vec![d], Role::Vector));
    }
    match h.projector {
        ProjectorType::Idefics3 => {
            let s = h.scale_factor;
            wants.push(want(
                "mm.model.fc.weight",
                vec![
                    d.checked_mul(s)
                        .and_then(|v| v.checked_mul(s))
                        .ok_or_else(|| bad(key::SCALE_FACTOR, "projector input width overflows"))?,
                    h.projection_dim,
                ],
                Role::Matrix,
            ));
        }
        ProjectorType::Gemma3 => {
            wants.push(want(
                "mm.input_projection.weight",
                vec![h.projection_dim, d],
                Role::Matrix,
            ));
            wants.push(want("mm.soft_emb_norm.weight", vec![d], Role::Vector));
        }
    }

    let mut expected: HashSet<&str> = HashSet::with_capacity(wants.len());
    for w in &wants {
        expected.insert(w.name.as_str());
        match find(&w.name) {
            Some(t) => check_one(t, w)?,
            None if w.required => return Err(MmprojError::MissingTensor(w.name.clone())),
            None => {}
        }
    }
    if let Some(t) = tensors.iter().find(|t| !expected.contains(t.name.as_str())) {
        return Err(MmprojError::UnexpectedTensor(printable(&t.name)));
    }
    Ok(ffn_layout)
}
