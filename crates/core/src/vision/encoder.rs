//! Native CPU vision encoder: SigLIP ViT plus the Idefics3 / SmolVLM projector.
//!
//! The math follows llama.cpp `tools/mtmd` (pinned at `8642541b`): `clip_graph::build_inp`
//! (patch conv as a matmul over patchified pixels, plus bias), the learned position embedding
//! (`resize_position_embeddings`: antialiased bilinear when the patch grid differs from the
//! trained one), `build_vit` (pre-LN blocks: LayerNorm, bidirectional multi-head attention
//! with Q/K/V/O biases and scale `1/sqrt(head_dim)`, residual, LayerNorm, MLP with GELU (tanh)
//! or quick-GELU, residual), the optional post-LN, then `build_patch_merge_permute` (pixel
//! shuffle) and `mm.model.fc` for Idefics3 (`models/siglip.cpp`).
//!
//! Matrices stay in their file type and go through [`matmul_rows`] (F32 / F16 / BF16 / Q8_0 /
//! Q4_x / Q5_x). Activations are f32. Encode is deterministic: every output row depends only on
//! the input and the weights, never on the thread split.
//!
//! Safety rails (scope §10.8): the activation bytes of a whole encode are estimated before any
//! buffer is allocated and refused above [`VisionEncodeOptions::activation_budget_bytes`];
//! the Stop check runs before every tile, every transformer block and the projector; tiles per
//! image are capped. Errors and `Debug` output carry numbers and fixed text only.

use std::fmt;

use gguf::TensorType;
use thiserror::Error;

use super::mmproj::{Mmproj, MmprojHparams, ProjectorType, VisionGeometry};
use super::preprocess::{
    crop, normalize_into, plan_idefics3, preprocess_bytes, resize, Pad, ResizeAlgo, Rgb, RgbImage,
    TileMethod, TilePlan,
};
use crate::error::CoreError;
use crate::quant::{dequantize, f16_to_f32, f32_to_f16, matmul_rows};

/// Default cap on slices per image (the overview tile is extra). Sixteen is the most the
/// longest-edge rule gives for a 2048 px edge on 512 px tiles, so typical images are never
/// capped; SmolVLM-256M then tops out at 17 x 64 = 1,088 image tokens.
pub const DEFAULT_MAX_TILES: u32 = 16;

/// Default activation budget for one encode (one tile at a time plus preprocessing and the
/// output). SmolVLM-256M needs about 60 MiB per tile.
pub const DEFAULT_ACTIVATION_BUDGET_BYTES: u64 = 512 << 20;

/// Default largest accepted input side, in pixels (scope Q4 decode limit).
pub const DEFAULT_MAX_INPUT_SIDE: u32 = 8192;

/// Default largest accepted input, in pixels (32 MP, scope Q4 decode limit).
pub const DEFAULT_MAX_INPUT_PIXELS: u64 = 32 << 20;

/// Stop check, polled before each tile, each transformer block and the projector; return
/// `true` to stop (same shape as the prefill cancel hook).
pub type VisionCancel<'c> = Option<&'c mut dyn FnMut() -> bool>;

/// Per-call limits for [`VisionEncoder::encode_image`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionEncodeOptions {
    /// Most slices per image (at least 1); the overview tile is extra.
    pub max_tiles: u32,
    /// Most bytes of activations, preprocessing images and output one encode may allocate.
    pub activation_budget_bytes: u64,
    pub max_input_side: u32,
    pub max_input_pixels: u64,
}

impl Default for VisionEncodeOptions {
    fn default() -> Self {
        Self {
            max_tiles: DEFAULT_MAX_TILES,
            activation_budget_bytes: DEFAULT_ACTIVATION_BUDGET_BYTES,
            max_input_side: DEFAULT_MAX_INPUT_SIDE,
            max_input_pixels: DEFAULT_MAX_INPUT_PIXELS,
        }
    }
}

/// Errors from planning or running an encode. None of them carries a path or a string read
/// from a file.
#[derive(Debug, Error)]
pub enum VisionError {
    #[error("vision projector type {0} has no encoder yet (supported: idefics3)")]
    UnsupportedProjector(&'static str),

    #[error("invalid image: {0}")]
    BadImage(String),

    #[error("invalid vision encode options: {0}")]
    BadOptions(&'static str),

    #[error("image is {width} x {height} pixels, above the limit of {max_side} per side and {max_pixels} in total")]
    ImageTooLarge {
        width: u32,
        height: u32,
        max_side: u32,
        max_pixels: u64,
    },

    #[error(
        "vision encode needs about {needed} bytes of activations, above the budget of {budget}"
    )]
    ActivationBudget { needed: u64, budget: u64 },

    #[error("vision encode size overflows: {0}")]
    Overflow(&'static str),

    #[error("vision encode cancelled")]
    Cancelled,

    #[error("vision projector tensor {0} could not be read")]
    TensorData(String),

    #[error("vision encoder kernel error: {0}")]
    Kernel(String),
}

pub type VisionResult<T> = std::result::Result<T, VisionError>;

/// A kernel error without anything but shape numbers (`CoreError::Shape` is numbers only).
fn kernel(e: CoreError) -> VisionError {
    match e {
        CoreError::Shape(s) => VisionError::Kernel(s),
        _ => VisionError::Kernel("matrix kernel failed".into()),
    }
}

fn check_cancel(cancel: &mut VisionCancel<'_>) -> VisionResult<()> {
    if let Some(f) = cancel.as_mut() {
        if f() {
            return Err(VisionError::Cancelled);
        }
    }
    Ok(())
}

/// One image's embeddings, in the plan's layout. Each tile is `tokens_per_tile` rows of
/// `projected_width` floats (row-major, tokens in raster order).
#[derive(Clone, PartialEq)]
pub struct EncodedImage {
    pub plan: TilePlan,
    pub tokens_per_tile: usize,
    pub projected_width: usize,
    /// The whole image squeezed into one tile.
    pub overview: Vec<f32>,
    /// `grid_y` rows of `grid_x` slices, row-major.
    pub slices: Vec<Vec<f32>>,
}

impl fmt::Debug for EncodedImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncodedImage")
            .field("plan", &self.plan)
            .field("tokens_per_tile", &self.tokens_per_tile)
            .field("projected_width", &self.projected_width)
            .field("slices", &self.slices.len())
            .finish_non_exhaustive()
    }
}

impl EncodedImage {
    /// Embeddings in total (overview plus slices).
    pub fn n_tokens(&self) -> usize {
        self.tokens_per_tile * (1 + self.slices.len())
    }
}

/// A matrix in its file type, GGML layout (`k` inputs per output row, `n` rows).
struct Mat<'a> {
    data: &'a [u8],
    ty: TensorType,
    k: usize,
    n: usize,
}

impl Mat<'_> {
    /// `out[r] = x[r] @ W` for `rows` rows (`x` is `rows * k`, `out` is `rows * n`).
    fn apply(&self, x: &[f32], rows: usize, out: &mut [f32]) -> VisionResult<()> {
        matmul_rows(
            self.data, self.ty, self.k, self.n, rows, x, self.k, out, self.n,
        )
        .map_err(kernel)
    }
}

struct Block<'a> {
    ln1: (Vec<f32>, Vec<f32>),
    q: (Mat<'a>, Vec<f32>),
    k: (Mat<'a>, Vec<f32>),
    v: (Mat<'a>, Vec<f32>),
    o: (Mat<'a>, Vec<f32>),
    ln2: (Vec<f32>, Vec<f32>),
    up: (Mat<'a>, Vec<f32>),
    down: (Mat<'a>, Vec<f32>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Act {
    /// `clip.use_gelu`: ggml_gelu (tanh form).
    Gelu,
    /// Neither flag: ggml_gelu_quick, `x * sigmoid(1.702 x)`.
    GeluQuick,
}

/// The vision encoder over a loaded [`Mmproj`]. Matrices are borrowed from the mmproj;
/// norms, biases and the position table are dequantized once.
pub struct VisionEncoder<'a> {
    hparams: MmprojHparams,
    geometry: VisionGeometry,
    patch: Mat<'a>,
    patch_bias: Option<Vec<f32>>,
    /// Round patch inputs to f16 before the conv (ggml's im2col does for an F16 kernel).
    patch_f16_input: bool,
    pos: Vec<f32>,
    blocks: Vec<Block<'a>>,
    post_ln: Option<(Vec<f32>, Vec<f32>)>,
    proj: Mat<'a>,
    act: Act,
    n_threads: usize,
}

impl fmt::Debug for VisionEncoder<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisionEncoder")
            .field("hparams", &self.hparams)
            .field("geometry", &self.geometry)
            .field("blocks", &self.blocks.len())
            .field("act", &self.act)
            .finish_non_exhaustive()
    }
}

/// Tile plan for a `width` x `height` image under `opts` (no pixels needed), so image token
/// counts are known before decode or encode.
pub fn plan_tiles(
    mmproj: &Mmproj,
    width: u32,
    height: u32,
    opts: &VisionEncodeOptions,
) -> VisionResult<TilePlan> {
    match mmproj.projector() {
        ProjectorType::Idefics3 => {}
        p => return Err(VisionError::UnsupportedProjector(p.as_str())),
    }
    check_input_size(width, height, opts)?;
    plan_idefics3(
        mmproj.hparams(),
        mmproj.geometry().tokens_per_tile,
        width,
        height,
        opts.max_tiles,
    )
}

fn check_input_size(width: u32, height: u32, opts: &VisionEncodeOptions) -> VisionResult<()> {
    if width == 0 || height == 0 {
        return Err(VisionError::BadImage(
            "width and height must be at least 1".into(),
        ));
    }
    if width > opts.max_input_side
        || height > opts.max_input_side
        || u64::from(width) * u64::from(height) > opts.max_input_pixels
    {
        return Err(VisionError::ImageTooLarge {
            width,
            height,
            max_side: opts.max_input_side,
            max_pixels: opts.max_input_pixels,
        });
    }
    Ok(())
}

fn tensor_bytes<'a>(mm: &'a Mmproj, name: &str) -> VisionResult<(&'a [u8], TensorType)> {
    let ty = mm
        .tensor(name)
        .ok_or_else(|| VisionError::TensorData(name.to_owned()))?
        .tensor_type;
    let data = mm
        .gguf()
        .tensor_data(name)
        .map_err(|_| VisionError::TensorData(name.to_owned()))?;
    Ok((data, ty))
}

fn vector(mm: &Mmproj, name: &str, n: usize) -> VisionResult<Vec<f32>> {
    let (data, ty) = tensor_bytes(mm, name)?;
    let mut out = vec![0f32; n];
    dequantize(data, ty, 0, n, &mut out).map_err(kernel)?;
    Ok(out)
}

fn mat<'a>(mm: &'a Mmproj, name: &str, k: usize, n: usize) -> VisionResult<Mat<'a>> {
    let (data, ty) = tensor_bytes(mm, name)?;
    Ok(Mat { data, ty, k, n })
}

fn to_usize(v: u64, what: &'static str) -> VisionResult<usize> {
    usize::try_from(v).map_err(|_| VisionError::Overflow(what))
}

impl<'a> VisionEncoder<'a> {
    /// Prepare the encoder. The mmproj was validated on load, so every tensor exists with the
    /// shape used here.
    pub fn new(mmproj: &'a Mmproj) -> VisionResult<Self> {
        let h = mmproj.hparams().clone();
        if h.projector != ProjectorType::Idefics3 {
            return Err(VisionError::UnsupportedProjector(h.projector.as_str()));
        }
        let geo = *mmproj.geometry();
        let d = to_usize(h.n_embd, "embedding width")?;
        let ff = to_usize(h.n_ff, "feed-forward width")?;
        let p = to_usize(h.patch_size, "patch size")?;
        let n_pos = to_usize(geo.patches_per_tile, "patches per tile")?;
        let s = to_usize(h.scale_factor, "scale factor")?;
        let pw = to_usize(h.projection_dim, "projection width")?;
        let k_patch = 3usize
            .checked_mul(p)
            .and_then(|v| v.checked_mul(p))
            .ok_or(VisionError::Overflow("patch vector width"))?;

        let patch = mat(mmproj, "v.patch_embd.weight", k_patch, d)?;
        let patch_f16_input = patch.ty == TensorType::F16;
        let patch_bias = match mmproj.tensor("v.patch_embd.bias") {
            Some(_) => Some(vector(mmproj, "v.patch_embd.bias", d)?),
            None => None,
        };
        let pos_len = n_pos
            .checked_mul(d)
            .ok_or(VisionError::Overflow("position table size"))?;
        let pos = vector(mmproj, "v.position_embd.weight", pos_len)?;
        let layout = mmproj.ffn_layout();
        let mut blocks = Vec::with_capacity(to_usize(h.n_layer, "block count")?);
        for i in 0..h.n_layer {
            let nm = |s: &str| format!("v.blk.{i}.{s}");
            let lin = |stem: &str, k: usize, n: usize| -> VisionResult<(Mat<'a>, Vec<f32>)> {
                Ok((
                    mat(mmproj, &nm(&format!("{stem}.weight")), k, n)?,
                    vector(mmproj, &nm(&format!("{stem}.bias")), n)?,
                ))
            };
            let norm = |stem: &str| -> VisionResult<(Vec<f32>, Vec<f32>)> {
                Ok((
                    vector(mmproj, &nm(&format!("{stem}.weight")), d)?,
                    vector(mmproj, &nm(&format!("{stem}.bias")), d)?,
                ))
            };
            blocks.push(Block {
                ln1: norm("ln1")?,
                q: lin("attn_q", d, d)?,
                k: lin("attn_k", d, d)?,
                v: lin("attn_v", d, d)?,
                o: lin("attn_out", d, d)?,
                ln2: norm("ln2")?,
                up: lin(layout.up_stem(), d, ff)?,
                down: lin(layout.down_stem(), ff, d)?,
            });
        }
        let post_ln = match mmproj.tensor("v.post_ln.weight") {
            Some(_) => Some((
                vector(mmproj, "v.post_ln.weight", d)?,
                vector(mmproj, "v.post_ln.bias", d)?,
            )),
            None => None,
        };
        let k_proj = d
            .checked_mul(s)
            .and_then(|v| v.checked_mul(s))
            .ok_or(VisionError::Overflow("projector input width"))?;
        let proj = mat(mmproj, "mm.model.fc.weight", k_proj, pw)?;
        let act = if h.use_gelu {
            Act::Gelu
        } else {
            Act::GeluQuick
        };
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16);
        Ok(Self {
            hparams: h,
            geometry: geo,
            patch,
            patch_bias,
            patch_f16_input,
            pos,
            blocks,
            post_ln,
            proj,
            act,
            n_threads,
        })
    }

    pub fn hparams(&self) -> &MmprojHparams {
        &self.hparams
    }

    pub fn geometry(&self) -> &VisionGeometry {
        &self.geometry
    }

    /// See [`plan_tiles`].
    pub fn plan(
        &self,
        width: u32,
        height: u32,
        opts: &VisionEncodeOptions,
    ) -> VisionResult<TilePlan> {
        check_input_size(width, height, opts)?;
        plan_idefics3(
            &self.hparams,
            self.geometry.tokens_per_tile,
            width,
            height,
            opts.max_tiles,
        )
    }

    /// Bytes one tile of `width` x `height` pixels allocates at its peak (activations, the
    /// attention scratch, the quantized activation copy and the projector output).
    pub fn tile_activation_bytes(&self, width: u32, height: u32) -> Option<u64> {
        let p = self.hparams.patch_size;
        let s = self.hparams.scale_factor;
        let (w, h) = (u64::from(width), u64::from(height));
        let n = (w / p).checked_mul(h / p)?;
        let d = self.hparams.n_embd;
        let ff = self.hparams.n_ff;
        let k_patch = 3u64.checked_mul(p)?.checked_mul(p)?;
        let s2 = s.checked_mul(s)?;
        let tokens = n / s2;
        let pw = self.hparams.projection_dim;
        let threads = self.n_threads as u64;
        let floats = w
            .checked_mul(h)?
            .checked_mul(3)?
            .checked_add(n.checked_mul(k_patch)?)?
            // x, xn, q, k, v, head-major k and v, attention output, position table copy
            .checked_add(n.checked_mul(d)?.checked_mul(9)?)?
            .checked_add(n.checked_mul(ff)?)?
            .checked_add(threads.checked_mul(n)?)?
            // pixel-shuffled rows and the projector output
            .checked_add(n.checked_mul(d)?)?
            .checked_add(tokens.checked_mul(pw)?)?;
        let k_proj = d.checked_mul(s2)?;
        let k_max = ff.max(k_proj).max(k_patch);
        let q8 = n.checked_mul(k_max.div_ceil(32).checked_mul(36)?)?;
        floats.checked_mul(4)?.checked_add(q8)
    }

    /// Bytes [`Self::encode_image`] allocates at its peak for `plan` on a `width` x `height`
    /// input: preprocessing images, the output and one tile's activations.
    pub fn image_activation_bytes(&self, plan: &TilePlan, width: u32, height: u32) -> Option<u64> {
        let s = self.hparams.image_size;
        let side = u32::try_from(s).ok()?;
        let out = u64::from(plan.tiles)
            .checked_mul(self.geometry.tokens_per_tile)?
            .checked_mul(self.hparams.projection_dim)?
            .checked_mul(4)?;
        preprocess_bytes(plan, width, height, s)?
            .checked_add(out)?
            .checked_add(self.tile_activation_bytes(side, side)?)
    }

    fn check_budget(&self, needed: Option<u64>, opts: &VisionEncodeOptions) -> VisionResult<()> {
        let needed = needed.ok_or(VisionError::Overflow("activation size"))?;
        if needed > opts.activation_budget_bytes {
            return Err(VisionError::ActivationBudget {
                needed,
                budget: opts.activation_budget_bytes,
            });
        }
        Ok(())
    }

    /// Encode an RGB8 image: plan the tiles, check the activation budget, resize and cut the
    /// tiles, and run the encoder on the overview and every slice.
    pub fn encode_image(
        &self,
        image: &RgbImage,
        opts: &VisionEncodeOptions,
        mut cancel: VisionCancel<'_>,
    ) -> VisionResult<EncodedImage> {
        let (w, h) = (image.width(), image.height());
        let plan = self.plan(w, h, opts)?;
        self.check_budget(self.image_activation_bytes(&plan, w, h), opts)?;
        check_cancel(&mut cancel)?;

        let s = self.hparams.image_size as usize;
        let src = Rgb {
            w: w as usize,
            h: h as usize,
            px: image.data(),
        };
        let (rw, rh) = (plan.refined_width as usize, plan.refined_height as usize);
        let (overview_px, refined) = match plan.method {
            TileMethod::LongestEdge {
                resized_width,
                resized_height,
            } => {
                let (zw, zh) = (resized_width as usize, resized_height as usize);
                let resized = resize(src, zw, zh, ResizeAlgo::Lanczos, Pad::None);
                let resized = Rgb {
                    w: zw,
                    h: zh,
                    px: &resized,
                };
                let refined = resize(resized, rw, rh, ResizeAlgo::Lanczos, Pad::None);
                let r = Rgb {
                    w: rw,
                    h: rh,
                    px: &refined,
                };
                let ov = resize(r, s, s, ResizeAlgo::Lanczos, Pad::None);
                (ov, refined)
            }
            TileMethod::Aligned => {
                let ov = resize(src, s, s, ResizeAlgo::Bicubic, Pad::None);
                let refined = resize(src, rw, rh, ResizeAlgo::Bicubic, Pad::Ceil);
                (ov, refined)
            }
        };
        let refined = Rgb {
            w: rw,
            h: rh,
            px: &refined,
        };

        let side = s as u32;
        let (mean, std) = (self.hparams.image_mean, self.hparams.image_std);
        let mut norm =
            Vec::with_capacity(s.checked_mul(s).and_then(|v| v.checked_mul(3)).unwrap_or(0));
        normalize_into(&overview_px, &mean, &std, &mut norm);
        let overview = self.encode_tile_inner(&norm, side, side, &mut cancel)?;
        let mut slices = Vec::with_capacity(plan.slices() as usize);
        for gy in 0..plan.grid_y as usize {
            for gx in 0..plan.grid_x as usize {
                let px = crop(refined, gx * s, gy * s, s);
                normalize_into(&px, &mean, &std, &mut norm);
                slices.push(self.encode_tile_inner(&norm, side, side, &mut cancel)?);
            }
        }
        Ok(EncodedImage {
            plan,
            tokens_per_tile: self.geometry.tokens_per_tile as usize,
            projected_width: self.hparams.projection_dim as usize,
            overview,
            slices,
        })
    }

    /// Encode one already normalized tile (`width * height * 3` floats, HWC). Both sides must
    /// be multiples of `patch_size * scale_factor`; a patch grid other than the trained one
    /// interpolates the position table. Returns `tokens * projected_width` floats.
    pub fn encode_tile(
        &self,
        pixels: &[f32],
        width: u32,
        height: u32,
        opts: &VisionEncodeOptions,
        mut cancel: VisionCancel<'_>,
    ) -> VisionResult<Vec<f32>> {
        let unit = self
            .hparams
            .patch_size
            .checked_mul(self.hparams.scale_factor)
            .ok_or(VisionError::Overflow("tile side unit"))?;
        if width == 0
            || height == 0
            || !u64::from(width).is_multiple_of(unit)
            || !u64::from(height).is_multiple_of(unit)
        {
            return Err(VisionError::BadImage(format!(
                "tile sides must be positive multiples of {unit}"
            )));
        }
        check_input_size(width, height, opts)?;
        let want = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|v| v.checked_mul(3));
        if want != Some(pixels.len() as u64) {
            return Err(VisionError::BadImage(format!(
                "tile buffer holds {} floats, expected {width} x {height} x 3",
                pixels.len()
            )));
        }
        self.check_budget(self.tile_activation_bytes(width, height), opts)?;
        self.encode_tile_inner(pixels, width, height, &mut cancel)
    }

    fn encode_tile_inner(
        &self,
        pixels: &[f32],
        width: u32,
        height: u32,
        cancel: &mut VisionCancel<'_>,
    ) -> VisionResult<Vec<f32>> {
        check_cancel(cancel)?;
        let h = &self.hparams;
        let (d, p, s) = (
            h.n_embd as usize,
            h.patch_size as usize,
            h.scale_factor as usize,
        );
        let (w, ht) = (width as usize, height as usize);
        let (wp, hp) = (w / p, ht / p);
        let n = wp
            .checked_mul(hp)
            .ok_or(VisionError::Overflow("patches per tile"))?;

        // Patch embedding: conv(stride = kernel = p) as a matmul. Patch vector layout is the
        // kernel's [c][ky][kx] order (ggml conv_2d / im2col).
        let k_patch = 3usize
            .checked_mul(p)
            .and_then(|v| v.checked_mul(p))
            .ok_or(VisionError::Overflow("patch vector width"))?;
        let mut x = vec![0f32; n * d];
        {
            let mut patches = vec![0f32; n * k_patch];
            for py in 0..hp {
                for px in 0..wp {
                    let row = &mut patches[(py * wp + px) * k_patch..(py * wp + px + 1) * k_patch];
                    for c in 0..3 {
                        for ky in 0..p {
                            for kx in 0..p {
                                let v = pixels[((py * p + ky) * w + px * p + kx) * 3 + c];
                                row[(c * p + ky) * p + kx] = if self.patch_f16_input {
                                    f16_to_f32(f32_to_f16(v))
                                } else {
                                    v
                                };
                            }
                        }
                    }
                }
            }
            self.patch.apply(&patches, n, &mut x)?;
        }
        if let Some(b) = &self.patch_bias {
            add_rows(&mut x, b);
        }
        let side = self.geometry.patches_per_side as usize;
        if wp == side && hp == side {
            add_inplace(&mut x, &self.pos);
        } else {
            let pos = interpolate_pos_embd(&self.pos, d, side, wp, hp);
            add_inplace(&mut x, &pos);
        }

        let eps = h.layer_norm_eps;
        let ff = h.n_ff as usize;
        let mut xn = vec![0f32; n * d];
        let mut q = vec![0f32; n * d];
        let mut k = vec![0f32; n * d];
        let mut v = vec![0f32; n * d];
        let mut attn = vec![0f32; n * d];
        let mut hidden = vec![0f32; n * ff];
        for blk in &self.blocks {
            check_cancel(cancel)?;
            layer_norm_rows(&x, &blk.ln1.0, &blk.ln1.1, eps, d, &mut xn);
            blk.q.0.apply(&xn, n, &mut q)?;
            add_rows(&mut q, &blk.q.1);
            blk.k.0.apply(&xn, n, &mut k)?;
            add_rows(&mut k, &blk.k.1);
            blk.v.0.apply(&xn, n, &mut v)?;
            add_rows(&mut v, &blk.v.1);
            self.attention(&q, &k, &v, n, &mut attn);
            blk.o.0.apply(&attn, n, &mut xn)?;
            add_rows(&mut xn, &blk.o.1);
            add_inplace(&mut x, &xn);

            layer_norm_rows(&x, &blk.ln2.0, &blk.ln2.1, eps, d, &mut xn);
            blk.up.0.apply(&xn, n, &mut hidden)?;
            add_rows(&mut hidden, &blk.up.1);
            match self.act {
                Act::Gelu => hidden.iter_mut().for_each(|t| *t = crate::ops::gelu(*t)),
                Act::GeluQuick => hidden.iter_mut().for_each(|t| *t = gelu_quick(*t)),
            }
            blk.down.0.apply(&hidden, n, &mut xn)?;
            add_rows(&mut xn, &blk.down.1);
            add_inplace(&mut x, &xn);
        }
        drop((q, k, v, attn, hidden));
        if let Some((w_ln, b_ln)) = &self.post_ln {
            layer_norm_rows(&x, w_ln, b_ln, eps, d, &mut xn);
            std::mem::swap(&mut x, &mut xn);
        }
        check_cancel(cancel)?;

        // Idefics3 projector: pixel shuffle, then one linear (no bias).
        let shuffled = pixel_shuffle(&x, d, wp, hp, s);
        let tokens = n / (s * s);
        let mut out = vec![0f32; tokens * self.proj.n];
        self.proj.apply(&shuffled, tokens, &mut out)?;
        Ok(out)
    }

    /// Bidirectional multi-head attention over all `n` positions of one tile:
    /// `softmax(q k^T / sqrt(head_dim)) v` per head, no mask. Rows are split over scoped
    /// threads; each row is computed the same way whatever the split.
    fn attention(&self, q: &[f32], k: &[f32], v: &[f32], n: usize, out: &mut [f32]) {
        let d = self.hparams.n_embd as usize;
        let nh = self.hparams.n_head as usize;
        let hd = d / nh;
        // Head-major copies so each head's keys and values are contiguous.
        let mut kh = vec![0f32; n * d];
        let mut vh = vec![0f32; n * d];
        for j in 0..n {
            for hh in 0..nh {
                let src = j * d + hh * hd;
                let dst = (hh * n + j) * hd;
                kh[dst..dst + hd].copy_from_slice(&k[src..src + hd]);
                vh[dst..dst + hd].copy_from_slice(&v[src..src + hd]);
            }
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let threads = self.n_threads.min(n).max(1);
        let rows_per = n.div_ceil(threads);
        let (kh, vh) = (&kh, &vh);
        std::thread::scope(|sc| {
            for (ci, chunk) in out.chunks_mut(rows_per * d).enumerate() {
                sc.spawn(move || {
                    let mut scores = vec![0f32; n];
                    for (r, o) in chunk.chunks_mut(d).enumerate() {
                        let i = ci * rows_per + r;
                        for hh in 0..nh {
                            let qh = &q[i * d + hh * hd..i * d + (hh + 1) * hd];
                            let kb = &kh[hh * n * hd..(hh + 1) * n * hd];
                            for (j, sc) in scores.iter_mut().enumerate() {
                                *sc =
                                    crate::quant::simd::dot_f32_fast(qh, &kb[j * hd..(j + 1) * hd])
                                        * scale;
                            }
                            crate::ops::softmax_inplace(&mut scores);
                            let oh = &mut o[hh * hd..(hh + 1) * hd];
                            oh.fill(0.0);
                            let vb = &vh[hh * n * hd..(hh + 1) * n * hd];
                            for (j, &pj) in scores.iter().enumerate() {
                                for (ot, &vt) in oh.iter_mut().zip(&vb[j * hd..(j + 1) * hd]) {
                                    *ot += pj * vt;
                                }
                            }
                        }
                    }
                });
            }
        });
    }
}

/// ggml_gelu_quick.
#[inline]
fn gelu_quick(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

fn add_rows(x: &mut [f32], b: &[f32]) {
    for row in x.chunks_mut(b.len()) {
        for (a, &bb) in row.iter_mut().zip(b) {
            *a += bb;
        }
    }
}

fn add_inplace(x: &mut [f32], y: &[f32]) {
    for (a, &b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

fn layer_norm_rows(x: &[f32], w: &[f32], b: &[f32], eps: f32, d: usize, out: &mut [f32]) {
    for (xr, or) in x.chunks(d).zip(out.chunks_mut(d)) {
        crate::ops::layernorm(xr, w, Some(b), eps, or);
    }
}

/// Idefics3 pixel shuffle (llama.cpp `build_patch_merge_permute`, HF `pixel_shuffle`): the
/// `s` x `s` block of patches at block (`by`, `bx`) becomes token `by * (wp / s) + bx`,
/// whose features are the block's patches in raster order (`dy`, then `dx`), each `d` wide:
/// `out[t][(dy * s + dx) * d + e] = x[(by * s + dy) * wp + bx * s + dx][e]`.
pub(crate) fn pixel_shuffle(x: &[f32], d: usize, wp: usize, hp: usize, s: usize) -> Vec<f32> {
    let (tw, th) = (wp / s, hp / s);
    let fw = d * s * s;
    let mut out = vec![0f32; tw * th * fw];
    for by in 0..th {
        for bx in 0..tw {
            let t = by * tw + bx;
            for dy in 0..s {
                for dx in 0..s {
                    let src = ((by * s + dy) * wp + bx * s + dx) * d;
                    let dst = t * fw + (dy * s + dx) * d;
                    out[dst..dst + d].copy_from_slice(&x[src..src + d]);
                }
            }
        }
    }
    out
}

/// The `side` x `side` position table resized to `w` x `h` patches: ggml_interpolate with
/// `GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS` (llama.cpp's default for
/// `resize_position_embeddings`; PyTorch bilinear, align_corners = False, antialias = True).
pub(crate) fn interpolate_pos_embd(
    pos: &[f32],
    d: usize,
    side: usize,
    w: usize,
    h: usize,
) -> Vec<f32> {
    if w == side && h == side {
        return pos.to_vec();
    }
    let sf0 = w as f32 / side as f32;
    let sf1 = h as f32 / side as f32;
    let tri = |x: f32| (1.0 - x.abs()).max(0.0);
    let support0 = (1.0 / sf0).max(1.0);
    let support1 = (1.0 / sf1).max(1.0);
    let (inv0, inv1) = (1.0 / support0, 1.0 / support1);
    let po = 0.5f32;
    let mut out = vec![0f32; w * h * d];
    let mut taps: Vec<(usize, f32)> = Vec::new();
    for i1 in 0..h {
        let y = (i1 as f32 + po) / sf1;
        let y_min = ((y - support1 + po) as i64).max(0) as usize;
        let y_max = ((y + support1 + po) as i64).min(side as i64).max(0) as usize;
        for i0 in 0..w {
            let x = (i0 as f32 + po) / sf0;
            let x_min = ((x - support0 + po) as i64).max(0) as usize;
            let x_max = ((x + support0 + po) as i64).min(side as i64).max(0) as usize;
            taps.clear();
            let mut total = 0.0f32;
            for sy in y_min..y_max {
                let wy = tri((sy as f32 - y + po) * inv1);
                for sx in x_min..x_max {
                    let wx = tri((sx as f32 - x + po) * inv0);
                    let wgt = wx * wy;
                    if wgt <= 0.0 {
                        continue;
                    }
                    taps.push((sy * side + sx, wgt));
                    total += wgt;
                }
            }
            let o = &mut out[(i1 * w + i0) * d..(i1 * w + i0 + 1) * d];
            for (e, oe) in o.iter_mut().enumerate() {
                let mut val = 0.0f32;
                for &(src, wgt) in &taps {
                    val += pos[src * d + e] * wgt;
                }
                *oe = if total > 0.0 { val / total } else { val };
            }
        }
    }
    out
}
