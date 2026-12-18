//! Image preprocessing for the vision encoder: Pillow-compatible resampling, the Idefics3 /
//! SmolVLM tile plan (one overview tile plus a grid of slices) and pixel normalization.
//!
//! Everything here follows llama.cpp `tools/mtmd/mtmd-image.cpp` (pinned at `8642541b`):
//! `img_tool::resize_pillow` (separable fixed-point resampling, 22 fractional bits),
//! `calc_size_preserved_ratio`, `mtmd_image_preprocessor_idefics3::preprocess` and
//! `clip_image_f32::{from_u8, normalize}`. Only the tile cap is ours: when a plan would use more
//! slices than [`VisionEncodeOptions::max_tiles`](super::VisionEncodeOptions) allows, the image
//! is re-planned with llama.cpp's own `max_pixels` rule (what `--image-max-tokens` does), and a
//! final clamp keeps even extreme aspect ratios within the cap.

use super::encoder::{VisionError, VisionResult};
use super::mmproj::MmprojHparams;

/// An RGB8 image: row-major, three bytes per pixel, no padding.
#[derive(Clone, PartialEq, Eq)]
pub struct RgbImage {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

impl std::fmt::Debug for RgbImage {
    // Sizes only: pixel bytes are never printed.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RgbImage")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

impl RgbImage {
    /// Wrap `data` (`width * height * 3` bytes). Both sides must be at least 1.
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> VisionResult<Self> {
        if width == 0 || height == 0 {
            return Err(VisionError::BadImage(
                "width and height must be at least 1".into(),
            ));
        }
        let want = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|v| v.checked_mul(3));
        if want != Some(data.len() as u64) {
            return Err(VisionError::BadImage(format!(
                "pixel buffer holds {} bytes, expected {width} x {height} x 3",
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// The pixels, `RGBRGB...` row by row.
    pub fn data(&self) -> &[u8] {
        &self.data
    }
}

/// A borrowed RGB8 buffer (internal: resize and crop intermediates).
#[derive(Clone, Copy)]
pub(crate) struct Rgb<'a> {
    pub w: usize,
    pub h: usize,
    pub px: &'a [u8],
}

/// Resampling filter (llama.cpp `resize_algo`; bicubic uses Pillow's a = -0.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResizeAlgo {
    // llama.cpp also has bilinear; no Idefics3 path uses it (kept for parity and tests).
    #[allow(dead_code)]
    Bilinear,
    Bicubic,
    Lanczos,
}

/// Padding style (llama.cpp `pad_style`): stretch, or fit inside and pad (size rounded up).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pad {
    None,
    Ceil,
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn resample_filter(algo: ResizeAlgo, x: f64) -> f64 {
    match algo {
        ResizeAlgo::Lanczos => {
            if (-3.0..3.0).contains(&x) {
                let sinc = |v: f64| {
                    if v == 0.0 {
                        1.0
                    } else {
                        let pv = v * std::f64::consts::PI;
                        pv.sin() / pv
                    }
                };
                sinc(x) * sinc(x / 3.0)
            } else {
                0.0
            }
        }
        ResizeAlgo::Bilinear => {
            let x = x.abs();
            if x < 1.0 {
                1.0 - x
            } else {
                0.0
            }
        }
        ResizeAlgo::Bicubic => {
            let x = x.abs();
            const A: f64 = -0.5;
            if x < 1.0 {
                ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
            } else if x < 2.0 {
                (((x - 5.0) * x + 8.0) * x - 4.0) * A
            } else {
                0.0
            }
        }
    }
}

/// Fixed-point filter taps for one axis: `bounds[o] = (first input index, count)`.
struct Taps {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
}

fn precompute_taps(in_size: usize, out_size: usize, algo: ResizeAlgo) -> Taps {
    let filter_support = match algo {
        ResizeAlgo::Bilinear => 1.0,
        ResizeAlgo::Bicubic => 2.0,
        ResizeAlgo::Lanczos => 3.0,
    };
    let scale = in_size as f64 / out_size as f64;
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    let support = filter_support * filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let mut pre = vec![0f64; out_size * ksize];
    let mut bounds = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // C truncation toward zero, then clamp (as Pillow / llama.cpp).
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64);
        let cnt = ((xmax - xmin).max(0) as usize).min(ksize);
        let row = &mut pre[xx * ksize..(xx + 1) * ksize];
        let mut ww = 0.0;
        for (x, slot) in row.iter_mut().enumerate().take(cnt) {
            let w = resample_filter(algo, ((x as i64 + xmin) as f64 - center + 0.5) * ss);
            *slot = w;
            ww += w;
        }
        if ww != 0.0 {
            for slot in row.iter_mut().take(cnt) {
                *slot /= ww;
            }
        }
        bounds.push((xmin as usize, cnt));
    }
    let fxp = f64::from(1u32 << PRECISION_BITS);
    let weights = pre
        .iter()
        .map(|&w| (w * fxp + if w < 0.0 { -0.5 } else { 0.5 }) as i32)
        .collect();
    Taps {
        ksize,
        bounds,
        weights,
    }
}

#[inline]
fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

fn resample_horizontal(src: Rgb<'_>, out_w: usize, t: &Taps) -> Vec<u8> {
    let mut out = vec![0u8; out_w * src.h * 3];
    let half = 1i32 << (PRECISION_BITS - 1);
    for y in 0..src.h {
        let row = &src.px[y * src.w * 3..(y + 1) * src.w * 3];
        let dst = &mut out[y * out_w * 3..(y + 1) * out_w * 3];
        for xx in 0..out_w {
            let (xmin, cnt) = t.bounds[xx];
            let k = &t.weights[xx * t.ksize..xx * t.ksize + cnt];
            let (mut s0, mut s1, mut s2) = (half, half, half);
            for (x, &w) in k.iter().enumerate() {
                let p = &row[(xmin + x) * 3..(xmin + x) * 3 + 3];
                s0 = s0.wrapping_add(i32::from(p[0]).wrapping_mul(w));
                s1 = s1.wrapping_add(i32::from(p[1]).wrapping_mul(w));
                s2 = s2.wrapping_add(i32::from(p[2]).wrapping_mul(w));
            }
            dst[xx * 3] = clip8(s0 >> PRECISION_BITS);
            dst[xx * 3 + 1] = clip8(s1 >> PRECISION_BITS);
            dst[xx * 3 + 2] = clip8(s2 >> PRECISION_BITS);
        }
    }
    out
}

fn resample_vertical(src: Rgb<'_>, out_h: usize, t: &Taps) -> Vec<u8> {
    let row_elems = src.w * 3;
    let mut out = vec![0u8; row_elems * out_h];
    let mut acc = vec![0i32; row_elems];
    for yy in 0..out_h {
        let (ymin, cnt) = t.bounds[yy];
        let k = &t.weights[yy * t.ksize..yy * t.ksize + cnt];
        acc.fill(1i32 << (PRECISION_BITS - 1));
        for (y, &w) in k.iter().enumerate() {
            let row = &src.px[(ymin + y) * row_elems..(ymin + y + 1) * row_elems];
            for (a, &p) in acc.iter_mut().zip(row) {
                *a = a.wrapping_add(i32::from(p).wrapping_mul(w));
            }
        }
        for (d, &a) in out[yy * row_elems..(yy + 1) * row_elems]
            .iter_mut()
            .zip(&acc)
        {
            *d = clip8(a >> PRECISION_BITS);
        }
    }
    out
}

/// llama.cpp `resize_pillow`: horizontal pass, then vertical, each only when that side changes.
fn resize_pillow(src: Rgb<'_>, tw: usize, th: usize, algo: ResizeAlgo) -> Vec<u8> {
    let need_h = tw != src.w;
    let need_v = th != src.h;
    match (need_h, need_v) {
        (true, true) => {
            let th_taps = precompute_taps(src.w, tw, algo);
            let tv_taps = precompute_taps(src.h, th, algo);
            let tmp = resample_horizontal(src, tw, &th_taps);
            let mid = Rgb {
                w: tw,
                h: src.h,
                px: &tmp,
            };
            resample_vertical(mid, th, &tv_taps)
        }
        (true, false) => resample_horizontal(src, tw, &precompute_taps(src.w, tw, algo)),
        (false, true) => resample_vertical(src, th, &precompute_taps(src.h, th, algo)),
        (false, false) => src.px.to_vec(),
    }
}

/// llama.cpp `img_tool::resize` (pad colour black).
pub(crate) fn resize(src: Rgb<'_>, tw: usize, th: usize, algo: ResizeAlgo, pad: Pad) -> Vec<u8> {
    if tw == src.w && th == src.h {
        return src.px.to_vec();
    }
    match pad {
        Pad::None => resize_pillow(src, tw, th, algo),
        Pad::Ceil => {
            let scale_w = tw as f32 / src.w as f32;
            let scale_h = th as f32 / src.h as f32;
            let scale = scale_w.min(scale_h);
            let nw = ((src.w as f32 * scale).ceil() as usize).clamp(1, tw);
            let nh = ((src.h as f32 * scale).ceil() as usize).clamp(1, th);
            let resized = resize_pillow(src, nw, nh, algo);
            let mut out = vec![0u8; tw * th * 3];
            let (ox, oy) = ((tw - nw) / 2, (th - nh) / 2);
            for y in 0..nh {
                let s = &resized[y * nw * 3..(y + 1) * nw * 3];
                let d0 = ((y + oy) * tw + ox) * 3;
                out[d0..d0 + nw * 3].copy_from_slice(s);
            }
            out
        }
    }
}

/// The `size` x `size` square at (`x`, `y`) of `src` (in bounds by construction).
pub(crate) fn crop(src: Rgb<'_>, x: usize, y: usize, size: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(size * size * 3);
    for r in y..y + size {
        let s0 = (r * src.w + x) * 3;
        out.extend_from_slice(&src.px[s0..s0 + size * 3]);
    }
    out
}

/// `clip_image_f32::from_u8` then `normalize`: `(v / 255 - mean[c]) / std[c]`, HWC order.
pub(crate) fn normalize_into(px: &[u8], mean: &[f32; 3], std: &[f32; 3], out: &mut Vec<f32>) {
    out.clear();
    out.extend(
        px.iter()
            .enumerate()
            .map(|(i, &b)| (f32::from(b) / 255.0 - mean[i % 3]) / std[i % 3]),
    );
}

/// How the slices of a [`TilePlan`] are produced (llama.cpp's two Idefics3 paths).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileMethod {
    /// `clip.vision.preproc_image_size` is set: Lanczos-resize so the longest edge equals it
    /// (the other side keeps the aspect ratio, rounded up to even), stretch up to whole tiles,
    /// and take the overview from that grid image.
    LongestEdge {
        resized_width: u32,
        resized_height: u32,
    },
    /// No longest edge (the published SmolVLM-256M file), or any plan over the tile cap:
    /// llama.cpp's `calc_size_preserved_ratio` grid (each side rounds to the nearest whole
    /// tile, at least one; under the cap, scaled by its `max_pixels` rule). The slices come
    /// from a bicubic fit-and-pad of the image into that grid and the overview from a bicubic
    /// stretch of the original.
    Aligned,
}

/// Tile layout of one image, known from its size alone (so token counts are known before any
/// pixel is decoded or encoded).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TilePlan {
    pub method: TileMethod,
    /// Slices per row and per column.
    pub grid_x: u32,
    pub grid_y: u32,
    /// Size of the image the slices are cut from (`grid * image_size`).
    pub refined_width: u32,
    pub refined_height: u32,
    /// Tiles the encoder runs: one overview plus `grid_x * grid_y` slices.
    pub tiles: u32,
    /// Embeddings the image contributes: `tiles * tokens_per_tile`.
    pub image_tokens: u64,
    /// True when the tile cap changed the layout.
    pub capped: bool,
}

impl TilePlan {
    pub fn slices(&self) -> u32 {
        self.grid_x.saturating_mul(self.grid_y)
    }
}

/// llama.cpp `calc_size_preserved_ratio` with `align_size = image_size` and no minimum,
/// returning the grid (refined size / image_size).
fn aligned_grid(
    w: u32,
    h: u32,
    s: u32,
    longest_edge: Option<u64>,
    max_pixels: Option<u64>,
) -> (u64, u64) {
    let f = s as f32;
    let round_by = |x: f32| ((x / f).round() as i64) * i64::from(s);
    let ceil_by = |x: f32| ((x / f).ceil() as i64) * i64::from(s);
    let floor_by = |x: f32| ((x / f).floor() as i64) * i64::from(s);
    let a = i64::from(s);
    let (mut wb, mut hb) = match longest_edge {
        Some(l) => {
            let scale = (l as f32 / w as f32).min(l as f32 / h as f32);
            (ceil_by(w as f32 * scale), ceil_by(h as f32 * scale))
        }
        None => (a.max(round_by(w as f32)), a.max(round_by(h as f32))),
    };
    if let Some(mp) = max_pixels {
        if i128::from(hb) * i128::from(wb) > i128::from(mp) {
            let beta = (h as f32 * w as f32 / mp as f32).sqrt();
            hb = a.max(floor_by(h as f32 / beta));
            wb = a.max(floor_by(w as f32 / beta));
        }
    }
    ((wb.max(a) / a) as u64, (hb.max(a) / a) as u64)
}

/// The Idefics3 tile plan for a `width` x `height` image with at most `max_tiles` slices.
pub(crate) fn plan_idefics3(
    h: &MmprojHparams,
    tokens_per_tile: u64,
    width: u32,
    height: u32,
    max_tiles: u32,
) -> VisionResult<TilePlan> {
    if width == 0 || height == 0 {
        return Err(VisionError::BadImage(
            "width and height must be at least 1".into(),
        ));
    }
    if max_tiles == 0 {
        return Err(VisionError::BadOptions("max_tiles must be at least 1"));
    }
    let s =
        u32::try_from(h.image_size).map_err(|_| VisionError::BadOptions("tile size too large"))?;
    let cap = u64::from(max_tiles);
    let finish = |method: TileMethod, gx: u64, gy: u64, capped: bool| -> VisionResult<TilePlan> {
        let tiles = gx
            .checked_mul(gy)
            .and_then(|v| v.checked_add(1))
            .ok_or(VisionError::Overflow("tile count"))?;
        let image_tokens = tokens_per_tile
            .checked_mul(tiles)
            .ok_or(VisionError::Overflow("image token count"))?;
        let side = |g: u64| {
            g.checked_mul(u64::from(s))
                .and_then(|v| u32::try_from(v).ok())
                .ok_or(VisionError::Overflow("refined image size"))
        };
        Ok(TilePlan {
            method,
            grid_x: u32::try_from(gx).map_err(|_| VisionError::Overflow("grid"))?,
            grid_y: u32::try_from(gy).map_err(|_| VisionError::Overflow("grid"))?,
            refined_width: side(gx)?,
            refined_height: side(gy)?,
            tiles: u32::try_from(tiles).map_err(|_| VisionError::Overflow("tile count"))?,
            image_tokens,
            capped,
        })
    };

    if let Some(longest) = h.preproc_image_size {
        // mtmd_image_preprocessor_idefics3, longest-edge path.
        let l = longest as f64;
        let ar = f64::from(width) / f64::from(height);
        let (rw, rh) = if width >= height {
            let mut rh = (l / ar) as i64;
            rh += rh % 2;
            (longest as i64, rh)
        } else {
            let mut rw = (l * ar) as i64;
            rw += rw % 2;
            (rw, longest as i64)
        };
        if rw < 1 || rh < 1 {
            return Err(VisionError::BadImage(
                "aspect ratio too extreme for the longest-edge resize".into(),
            ));
        }
        let gx = (rw as u64).div_ceil(u64::from(s));
        let gy = (rh as u64).div_ceil(u64::from(s));
        if gx.saturating_mul(gy) <= cap {
            let method = TileMethod::LongestEdge {
                resized_width: u32::try_from(rw).map_err(|_| VisionError::Overflow("resize"))?,
                resized_height: u32::try_from(rh).map_err(|_| VisionError::Overflow("resize"))?,
            };
            return finish(method, gx, gy, false);
        }
    }

    // Over the cap (or a longest-edge file over it): llama.cpp's `--image-max-tokens` path,
    // calc_size_preserved_ratio with the longest edge and max_pixels = cap tiles.
    let (mut gx, mut gy) = aligned_grid(width, height, s, None, None);
    let mut capped = false;
    if h.preproc_image_size.is_some() || gx.saturating_mul(gy) > cap {
        capped = true;
        let max_pixels = cap
            .checked_mul(u64::from(s))
            .and_then(|v| v.checked_mul(u64::from(s)))
            .ok_or(VisionError::Overflow("tile cap"))?;
        (gx, gy) = aligned_grid(width, height, s, h.preproc_image_size, Some(max_pixels));
        // That rule keeps at least one tile per side, so a very long, thin image can still
        // exceed the cap. Trim the longer grid side until it fits.
        while gx.saturating_mul(gy) > cap {
            if gx >= gy {
                gx = (cap / gy).max(1);
            } else {
                gy = (cap / gx).max(1);
            }
        }
    }
    finish(TileMethod::Aligned, gx, gy, capped)
}

/// Upper bound on the bytes preprocessing allocates for `plan` on a `w` x `h` input.
pub(crate) fn preprocess_bytes(plan: &TilePlan, w: u32, h: u32, s: u64) -> Option<u64> {
    let (w, h) = (u64::from(w), u64::from(h));
    let (rw, rh) = (
        u64::from(plan.refined_width),
        u64::from(plan.refined_height),
    );
    let (mw, mh) = match plan.method {
        TileMethod::LongestEdge {
            resized_width,
            resized_height,
        } => (
            rw.max(u64::from(resized_width)),
            rh.max(u64::from(resized_height)),
        ),
        TileMethod::Aligned => (rw, rh),
    };
    let tall = h.max(mh);
    let wide = w.max(mw);
    // Horizontal-pass temporaries, resized and refined images, overview, and the cut slices.
    let px = wide
        .checked_mul(tall)?
        .checked_mul(2)?
        .checked_add(mw.checked_mul(mh)?.checked_mul(2)?)?
        .checked_add(s.checked_mul(tall)?)?
        .checked_add(s.checked_mul(s)?)?
        .checked_add(rw.checked_mul(rh)?)?;
    px.checked_mul(3)
}
