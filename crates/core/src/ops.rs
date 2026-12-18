//! Elementwise and attention helpers (f32, CPU).

use crate::config::NormKind;

/// RMSNorm: `out[..x.len()] = x / sqrt(mean(x^2) + eps) * weight`. `out` may be a longer
/// scratch buffer (the forward passes its `xb` scratch, sized max(n_embd, n_head * head_dim));
/// only the first `x.len()` elements are written.
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert!(
        out.len() >= x.len(),
        "rmsnorm out {} < x {}",
        out.len(),
        x.len()
    );
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    ss = (ss / x.len() as f32 + eps).sqrt().recip();
    for i in 0..x.len() {
        out[i] = x[i] * ss * weight[i];
    }
}

/// Gemma RMSNorm: scale by `(1 + weight)`.
pub fn rmsnorm_gemma(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    ss = (ss / x.len() as f32 + eps).sqrt().recip();
    for i in 0..x.len() {
        out[i] = x[i] * ss * (1.0 + weight[i]);
    }
}

/// LayerNorm with optional bias.
pub fn layernorm(x: &[f32], weight: &[f32], bias: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mut mean = 0.0f32;
    for &v in x {
        mean += v;
    }
    mean /= n;
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    var = (var / n + eps).sqrt().recip();
    for i in 0..x.len() {
        let mut y = (x[i] - mean) * var * weight[i];
        if let Some(b) = bias {
            y += b[i];
        }
        out[i] = y;
    }
}

pub fn normalize(
    kind: NormKind,
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) {
    match kind {
        NormKind::Rms => rmsnorm(x, weight, eps, out),
        NormKind::RmsGemma => rmsnorm_gemma(x, weight, eps, out),
        NormKind::Layer => layernorm(x, weight, bias, eps, out),
    }
}

/// SiLU / Swish: `x * sigmoid(x)`
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn silu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = silu(*v);
    }
}

/// Approximate GELU (tanh form).
#[inline]
pub fn gelu(x: f32) -> f32 {
    // 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 x^3)))
    const C: f32 = 0.797_884_6; // sqrt(2/π)
    let x3 = x * x * x;
    0.5 * x * (1.0 + (C * (x + 0.044_715 * x3)).tanh())
}

pub fn gelu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = gelu(*v);
    }
}

/// ReLU then square (Nemotron FFN).
pub fn relu_sqr_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let r = v.max(0.0);
        *v = r * r;
    }
}

/// Softmax in-place over `x`.
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Classic RoPE on interleaved pairs within each head.
///
/// Same as [`apply_rope_ff`] with no frequency factors (the exact same code path). The
/// forward passes call [`apply_rope_ff`] directly; this factor-free entry point is kept for
/// the existing reference / CUDA parity tests.
#[cfg_attr(not(test), allow(dead_code))]
pub fn apply_rope(
    q_or_k: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    freq_base: f32,
    n_rot: usize,
) {
    apply_rope_ff(q_or_k, n_heads, head_dim, pos, freq_base, n_rot, None);
}

/// Per-token RoPE cos/sin table (0.2 decode cleanup).
///
/// The angle of rotary pair j depends only on the position, freq_base, n_rot and the optional
/// frequency factors, not on the head or the layer. The table holds (cos, sin) for every pair of
/// one (kind, pos, freq_base, n_rot, factors) key and is rebuilt only when the key changes, so
/// within one token every head of Q and K in every layer reuses it. Each entry is computed with
/// exactly the expressions and order of the former per-head loop, so the rotations are
/// bit-identical to it. One table per thread (thread_local), so concurrent forwards on different
/// threads never share state.
#[derive(Clone, Copy, PartialEq)]
enum RopeKind {
    Norm,
    Neox,
}

struct RopeTable {
    key: Option<(RopeKind, usize, u32, usize)>,
    /// Frequency factors the table was built with (empty = none), compared by value.
    ff: Vec<f32>,
    cs: Vec<(f32, f32)>,
}

impl RopeTable {
    fn ensure(
        &mut self,
        kind: RopeKind,
        pos: usize,
        freq_base: f32,
        n_rot: usize,
        freq_factors: Option<&[f32]>,
    ) {
        let key = (kind, pos, freq_base.to_bits(), n_rot);
        let ff_same = match freq_factors {
            Some(ff) => {
                ff.len() == self.ff.len()
                    && ff.iter().zip(&self.ff).all(|(a, b)| a.to_bits() == b.to_bits())
            }
            None => self.ff.is_empty(),
        };
        if self.key == Some(key) && ff_same {
            return;
        }
        self.ff.clear();
        if let Some(ff) = freq_factors {
            self.ff.extend_from_slice(ff);
        }
        self.cs.clear();
        match kind {
            RopeKind::Norm => {
                for i in (0..n_rot).step_by(2) {
                    let freq = 1.0 / freq_base.powf((i as f32) / (n_rot as f32));
                    let mut val = pos as f32 * freq;
                    if let Some(ff) = freq_factors {
                        val /= ff[i / 2];
                    }
                    self.cs.push((val.cos(), val.sin()));
                }
            }
            RopeKind::Neox => {
                for i in 0..n_rot / 2 {
                    let freq = 1.0 / freq_base.powf(((2 * i) as f32) / (n_rot as f32));
                    let val = pos as f32 * freq;
                    self.cs.push((val.cos(), val.sin()));
                }
            }
        }
        self.key = Some(key);
    }
}

thread_local! {
    static ROPE_TABLE: std::cell::RefCell<RopeTable> = const {
        std::cell::RefCell::new(RopeTable {
            key: None,
            ff: Vec::new(),
            cs: Vec::new(),
        })
    };
}

/// Classic (NORM) RoPE on interleaved pairs within each head, with optional per-pair
/// frequency factors (llama.cpp `rope_freqs.weight`, Llama 3.x "llama3" scaling).
///
/// For pair `j = i / 2` (`i` even, `i < n_rot`):
/// `theta = pos * freq_base^(-i / n_rot)`, divided by `freq_factors[j]` when given —
/// ggml `rope_cache_init` + `rope_yarn` with `freq_scale = 1`, `ext_factor = 0`,
/// `attn_factor = 1`. With `None` the arithmetic is exactly the factor-free RoPE
/// (bit-identical to [`apply_rope`]). `freq_factors` must hold at least `n_rot / 2`
/// values (the loader checks the tensor length).
pub fn apply_rope_ff(
    q_or_k: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    freq_base: f32,
    n_rot: usize,
    freq_factors: Option<&[f32]>,
) {
    debug_assert_eq!(q_or_k.len(), n_heads * head_dim);
    let n_rot = n_rot.min(head_dim);
    if let Some(ff) = freq_factors {
        debug_assert!(ff.len() >= n_rot / 2, "freq_factors {} < n_rot/2", ff.len());
    }
    ROPE_TABLE.with(|t| {
        let mut t = t.borrow_mut();
        t.ensure(RopeKind::Norm, pos, freq_base, n_rot, freq_factors);
        for h in 0..n_heads {
            let base = h * head_dim;
            let head = &mut q_or_k[base..base + head_dim];
            for (j, i) in (0..n_rot).step_by(2).enumerate() {
                let (c, s) = t.cs[j];
                let x0 = head[i];
                let x1 = head[i + 1];
                head[i] = x0 * c - x1 * s;
                head[i + 1] = x0 * s + x1 * c;
            }
        }
    });
}

/// NEOX RoPE (GPT-NeoX / llama.cpp `LLAMA_ROPE_TYPE_NEOX`): within each head, rotates the
/// half-split pairs `(i, i + n_rot/2)` for `i < n_rot/2` with
/// `theta = pos * freq_base^(-2i / n_rot)`. Dims `n_rot..head_dim` are left untouched
/// (partial rotary, e.g. phi3 / stablelm). Same frequency formula as [`apply_rope`]; only the
/// pairing differs.
pub fn apply_rope_neox(
    q_or_k: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    freq_base: f32,
    n_rot: usize,
) {
    debug_assert_eq!(q_or_k.len(), n_heads * head_dim);
    let n_rot = n_rot.min(head_dim);
    let half = n_rot / 2;
    ROPE_TABLE.with(|t| {
        let mut t = t.borrow_mut();
        t.ensure(RopeKind::Neox, pos, freq_base, n_rot, None);
        for h in 0..n_heads {
            let base = h * head_dim;
            let head = &mut q_or_k[base..base + head_dim];
            for i in 0..half {
                let (c, s) = t.cs[i];
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * c - x1 * s;
                head[i + half] = x0 * s + x1 * c;
            }
        }
    });
}

/// In-place RMSNorm of `x` with `weight` (same math as [`rmsnorm`]).
pub fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), weight.len());
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    ss = (ss / x.len() as f32 + eps).sqrt().recip();
    for i in 0..x.len() {
        x[i] = x[i] * ss * weight[i];
    }
}

/// q/k RMSNorm before RoPE (llama.cpp `attn_q_norm` / `attn_k_norm`, `LLM_NORM_RMS`).
/// The weight shape picks the flavour:
/// - `{head_dim}`: per-head norm (Qwen3, Gemma3), each head normalized on its own;
/// - `{n_heads * head_dim}`: full-width norm over the whole projection (OLMoE, OLMo2).
///
/// `x` is the first `n_heads * head_dim` values of the projection.
pub fn qk_rmsnorm_inplace(
    x: &mut [f32],
    weight: &[f32],
    n_heads: usize,
    head_dim: usize,
    eps: f32,
) -> std::result::Result<(), String> {
    let width = n_heads * head_dim;
    if x.len() < width {
        return Err(format!("q/k norm: projection len {} < {width}", x.len()));
    }
    let x = &mut x[..width];
    if weight.len() == head_dim {
        for h in 0..n_heads {
            rmsnorm_inplace(&mut x[h * head_dim..(h + 1) * head_dim], weight, eps);
        }
        Ok(())
    } else if weight.len() == width {
        rmsnorm_inplace(x, weight, eps);
        Ok(())
    } else {
        Err(format!(
            "q/k norm weight has {} elements; expected head_dim {head_dim} (per-head) or {width} (full-width)",
            weight.len()
        ))
    }
}

/// Soft-cap: `softcap * tanh(x / softcap)`.
pub fn softcap_inplace(x: &mut [f32], softcap: f32) {
    if softcap <= 0.0 {
        return;
    }
    for v in x.iter_mut() {
        *v = softcap * (*v / softcap).tanh();
    }
}

/// `a += b[..a.len()]`. `b` may be a longer scratch buffer (the forward adds its `xb` scratch,
/// sized max(n_embd, n_head * head_dim), into the n_embd residual).
pub fn add_inplace(a: &mut [f32], b: &[f32]) {
    debug_assert!(
        b.len() >= a.len(),
        "add_inplace b {} < a {}",
        b.len(),
        a.len()
    );
    for i in 0..a.len() {
        a[i] += b[i];
    }
}

pub fn mul_inplace(a: &mut [f32], b: &[f32]) {
    debug_assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        a[i] *= b[i];
    }
}

pub fn scale_inplace(a: &mut [f32], s: f32) {
    for v in a.iter_mut() {
        *v *= s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one() {
        let mut x = [1.0, 2.0, 3.0];
        softmax_inplace(&mut x);
        let s: f32 = x.iter().sum();
        assert!((s - 1.0).abs() < 1e-5);
    }

    #[test]
    fn rmsnorm_unit() {
        let x = [3.0f32, 4.0];
        let w = [1.0f32, 1.0];
        let mut out = [0.0; 2];
        rmsnorm(&x, &w, 1e-5, &mut out);
        let rms = (12.5f32 + 1e-5).sqrt();
        assert!((out[0] - 3.0 / rms).abs() < 1e-4);
    }

    #[test]
    fn gemma_norm_adds_one() {
        let x = [1.0f32, 0.0];
        let w = [0.0f32, 0.0];
        let mut out = [0.0; 2];
        rmsnorm_gemma(&x, &w, 1e-6, &mut out);
        // weight 0 → scale 1, same as unit rms roughly
        assert!(out[0] > 0.0);
    }

    // Inputs / references from an offline numpy (f64) reference script:
    // x[i] = 0.1 * (i + 1) * (-1)^i, 2 heads x head_dim 8, pos 3, base 10000.
    fn ref_x() -> Vec<f32> {
        (0..16)
            .map(|i| 0.1 * (i + 1) as f32 * if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect()
    }

    fn assert_close(got: &[f32], want: &[f64], tol: f64, what: &str) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((*g as f64 - w).abs() < tol, "{what}[{i}]: got {g} want {w}");
        }
    }

    #[test]
    fn rope_neox_full_rotary_matches_reference() {
        // n_rot == head_dim: pairs (0,4) (1,5) (2,6) (3,7) in each head.
        let mut x = ref_x();
        apply_rope_neox(&mut x, 2, 8, 3, 10000.0, 8);
        let want = [
            -0.169559255,
            -0.013755170,
            0.278868172,
            -0.397598210,
            -0.480884247,
            -0.632305958,
            0.708683662,
            -0.801196410,
            -1.074449227,
            -0.541608207,
            1.054511811,
            -1.195194655,
            -1.159982194,
            -1.632991269,
            1.532320102,
            -1.603592819,
        ];
        assert_close(&x, &want, 1e-5, "neox full");
    }

    #[test]
    fn rope_neox_partial_rotary_matches_reference() {
        // n_rot (4) < head_dim (8): pairs (0,2) (1,3); dims 4..8 untouched.
        let x0 = ref_x();
        let mut x = x0.clone();
        apply_rope_neox(&mut x, 2, 8, 3, 10000.0, 4);
        let want = [
            -0.141335255,
            -0.187911809,
            -0.282885760,
            -0.405819120,
            0.500000000,
            -0.600000024,
            0.699999988,
            -0.800000012,
            -1.046225236,
            -0.963555432,
            -0.961983766,
            -1.229455588,
            1.299999952,
            -1.399999976,
            1.500000000,
            -1.600000024,
        ];
        assert_close(&x, &want, 1e-5, "neox partial");
        for h in 0..2 {
            for d in 4..8 {
                assert_eq!(
                    x[h * 8 + d].to_bits(),
                    x0[h * 8 + d].to_bits(),
                    "dim {d} must not rotate"
                );
            }
        }
    }

    #[test]
    fn rope_norm_unchanged_matches_reference() {
        // Guard for the default path: interleaved pairs (2i, 2i+1).
        let mut x = ref_x();
        apply_rope(&mut x, 2, 8, 3, 10000.0, 8);
        let want = [
            -0.070775249,
            0.212110503,
            0.404809043,
            -0.293478536,
            0.517772318,
            -0.584732294,
            0.702396835,
            -0.797896415,
            -0.749873215,
            1.117000500,
            1.405494423,
            -0.821331598,
            1.341408696,
            -1.360375875,
            1.504793243,
            -1.595492831,
        ];
        assert_close(&x, &want, 1e-5, "norm");
    }

    #[test]
    fn rope_neox_pos0_is_identity() {
        let x0 = ref_x();
        let mut x = x0.clone();
        apply_rope_neox(&mut x, 2, 8, 0, 10000.0, 8);
        assert_eq!(x, x0);
    }

    #[test]
    fn qk_norm_per_head_matches_reference() {
        let mut x = ref_x();
        let w: Vec<f32> = (0..8).map(|i| 0.5 + 0.125 * i as f32).collect();
        qk_rmsnorm_inplace(&mut x, &w, 2, 8, 1e-6).unwrap();
        let want = [
            0.099014561,
            -0.247536401,
            0.445565534,
            -0.693101924,
            0.990145591,
            -1.336696601,
            1.732754754,
            -2.178320332,
            0.354100145,
            -0.491805770,
            0.649183630,
            -0.826233726,
            1.022955963,
            -1.239350518,
            1.475417309,
            -1.731156335,
        ];
        assert_close(&x, &want, 1e-5, "qk per-head");
    }

    #[test]
    fn qk_norm_full_width_matches_reference() {
        // OLMoE-style {n_embd} weight: one RMS over all heads.
        let mut x = ref_x();
        let w: Vec<f32> = (0..16).map(|i| 1.0 - 0.05 * i as f32).collect();
        qk_rmsnorm_inplace(&mut x, &w, 2, 8, 1e-6).unwrap();
        let want = [
            0.103417484,
            -0.196493220,
            0.279227214,
            -0.351619446,
            0.413669930,
            -0.465378690,
            0.506745656,
            -0.537770917,
            0.558454391,
            -0.568796154,
            0.568796166,
            -0.558454428,
            0.537770889,
            -0.506745656,
            0.465378671,
            -0.413669936,
        ];
        assert_close(&x, &want, 1e-5, "qk full-width");
    }

    #[test]
    fn qk_norm_rejects_bad_weight_shape() {
        let mut x = ref_x();
        let w = vec![1.0f32; 5];
        assert!(qk_rmsnorm_inplace(&mut x, &w, 2, 8, 1e-6).is_err());
    }
}

/// RoPE frequency factors (`rope_freqs.weight`, Llama 3.x). New tests only; the factor-free
/// tests above are untouched.
#[cfg(test)]
mod rope_ff_tests {
    use super::{apply_rope, apply_rope_ff};

    /// Verbatim copy of the pre-factor `apply_rope` body (a8b4892c), frozen here so the
    /// `None` path is checked against the old arithmetic, not just against itself.
    fn legacy_apply_rope(
        q_or_k: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        pos: usize,
        freq_base: f32,
        n_rot: usize,
    ) {
        let n_rot = n_rot.min(head_dim);
        for h in 0..n_heads {
            let base = h * head_dim;
            let head = &mut q_or_k[base..base + head_dim];
            for i in (0..n_rot).step_by(2) {
                let freq = 1.0 / freq_base.powf((i as f32) / (n_rot as f32));
                let val = pos as f32 * freq;
                let c = val.cos();
                let s = val.sin();
                let x0 = head[i];
                let x1 = head[i + 1];
                head[i] = x0 * c - x1 * s;
                head[i + 1] = x0 * s + x1 * c;
            }
        }
    }

    /// Deterministic pseudo-random inputs in [-2, 2).
    fn lcg_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
            })
            .collect()
    }

    fn assert_bits(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{what}[{i}]: {x} vs {y}");
        }
    }

    const SHAPES: &[(usize, usize, usize, usize)] = &[
        // (n_heads, head_dim, n_rot, pos)
        (2, 8, 8, 0),
        (2, 8, 8, 3),
        (4, 64, 32, 7),
        (24, 128, 128, 1),
        (8, 128, 128, 4095),
        (24, 128, 128, 131_071),
        (32, 64, 64, 1_000_000),
        (3, 16, 16, 16_777_217),
    ];

    #[test]
    fn rope_ff_all_ones_bit_identical_to_none() {
        for (k, &(n_heads, head_dim, n_rot, pos)) in SHAPES.iter().enumerate() {
            for &base in &[10_000.0f32, 500_000.0] {
                let x = lcg_vec(n_heads * head_dim, k as u64 + 1);
                let ones = vec![1.0f32; n_rot / 2];
                let mut a = x.clone();
                apply_rope_ff(&mut a, n_heads, head_dim, pos, base, n_rot, Some(&ones));
                let mut b = x.clone();
                apply_rope_ff(&mut b, n_heads, head_dim, pos, base, n_rot, None);
                let what = format!("h{n_heads} d{head_dim} rot{n_rot} pos{pos} base{base}");
                assert_bits(&a, &b, &format!("ones vs None {what}"));
            }
        }
    }

    #[test]
    fn rope_ff_none_bit_identical_to_legacy_and_wrapper() {
        for (k, &(n_heads, head_dim, n_rot, pos)) in SHAPES.iter().enumerate() {
            for &base in &[10_000.0f32, 500_000.0] {
                let x = lcg_vec(n_heads * head_dim, 100 + k as u64);
                let mut want = x.clone();
                legacy_apply_rope(&mut want, n_heads, head_dim, pos, base, n_rot);
                let mut a = x.clone();
                apply_rope_ff(&mut a, n_heads, head_dim, pos, base, n_rot, None);
                let mut b = x.clone();
                apply_rope(&mut b, n_heads, head_dim, pos, base, n_rot);
                let what = format!("h{n_heads} d{head_dim} rot{n_rot} pos{pos} base{base}");
                assert_bits(&a, &want, &format!("None vs legacy {what}"));
                assert_bits(&b, &want, &format!("apply_rope vs legacy {what}"));
            }
        }
    }

    // x[k] = (k + 1) / 8 * (-1)^k, exact in f32 (same as tools/rope_ff_reference.py).
    fn ref_x(n: usize) -> Vec<f32> {
        (0..n)
            .map(|k| (k + 1) as f32 / 8.0 * if k % 2 == 0 { 1.0 } else { -1.0 })
            .collect()
    }

    fn assert_close(got: &[f32], want: &[f64], tol: f64, what: &str) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((*g as f64 - w).abs() < tol, "{what}[{i}]: got {g} want {w}");
        }
    }

    /// Expected values from `python3 tools/rope_ff_reference.py` (float64).
    #[test]
    fn rope_ff_matches_f64_reference() {
        let ff4 = [1.0f32, 1.5, 4.0, 8.0];
        #[allow(clippy::type_complexity)]
        let cases: [(&str, usize, usize, usize, f32, &[f32], f64, [f64; 16]); 3] = [
            (
                "full_pos3",
                8,
                8,
                3,
                500_000.0,
                &ff4,
                1e-6,
                [
                    -0.088469060060,
                    0.265138125158,
                    0.411510425386,
                    -0.470408513740,
                    0.625795143417,
                    -0.749336665642,
                    0.875019943436,
                    -0.999982549143,
                    -0.937341548601,
                    1.396250629818,
                    1.483824502647,
                    -1.392440248393,
                    1.626855240890,
                    -1.748275443169,
                    1.875039886846,
                    -1.999962605334,
                ],
            ),
            (
                "full_pos1000",
                8,
                8,
                1000,
                500_000.0,
                &ff4,
                // f32 angle at pos 1000: |err| ~ pos * 2^-24 ≈ 6e-5 rad.
                2e-4,
                [
                    0.277017269669,
                    -0.037234826506,
                    0.343271164948,
                    -0.522292932477,
                    0.846017904735,
                    -0.487215255167,
                    0.881628486025,
                    -0.994161059703,
                    1.666275886492,
                    0.227265637735,
                    1.279332312825,
                    -1.582382328441,
                    2.130399833555,
                    -1.079129996426,
                    1.888254209925,
                    -1.987491141792,
                ],
            ),
            (
                "partial_pos7",
                8,
                4,
                7,
                10_000.0,
                &[2.0, 8.0],
                1e-6,
                [
                    -0.204752892834,
                    0.190266268361,
                    0.379360588796,
                    -0.496699651367,
                    0.625000000000,
                    -0.750000000000,
                    0.875000000000,
                    -1.000000000000,
                    -1.491992807814,
                    0.775939727963,
                    1.388072196137,
                    -1.487911482015,
                    1.625000000000,
                    -1.750000000000,
                    1.875000000000,
                    -2.000000000000,
                ],
            ),
        ];
        for (name, head_dim, n_rot, pos, base, ff, tol, want) in cases {
            let mut x = ref_x(2 * head_dim);
            apply_rope_ff(&mut x, 2, head_dim, pos, base, n_rot, Some(ff));
            assert_close(&x, &want, tol, name);
        }
    }

    /// Non-unit factors change the rotated pairs (only those with ff != 1) and never touch
    /// dims past `n_rot`.
    #[test]
    fn rope_ff_only_scaled_pairs_change() {
        let (n_heads, head_dim, n_rot, pos) = (2usize, 16usize, 8usize, 37usize);
        let ff = [1.0f32, 3.0, 1.0, 32.0];
        let x = lcg_vec(n_heads * head_dim, 7);
        let mut a = x.clone();
        apply_rope_ff(&mut a, n_heads, head_dim, pos, 500_000.0, n_rot, Some(&ff));
        let mut b = x.clone();
        apply_rope_ff(&mut b, n_heads, head_dim, pos, 500_000.0, n_rot, None);
        for h in 0..n_heads {
            for d in 0..head_dim {
                let k = h * head_dim + d;
                let scaled = d < n_rot && ff[d / 2] != 1.0;
                if scaled {
                    assert_ne!(a[k].to_bits(), b[k].to_bits(), "h{h} d{d} should change");
                } else {
                    assert_eq!(a[k].to_bits(), b[k].to_bits(), "h{h} d{d} should match");
                }
                if d >= n_rot {
                    assert_eq!(a[k].to_bits(), x[k].to_bits(), "h{h} d{d} must not rotate");
                }
            }
        }
    }
}


/// Per-token RoPE cos/sin table vs the former per-head computation: bit-identical outputs.
#[cfg(test)]
mod rope_table_tests {
    use super::{apply_rope_ff, apply_rope_neox};

    /// The pre-table apply_rope_ff body, kept verbatim as the reference.
    fn ref_rope_ff(
        q_or_k: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        pos: usize,
        freq_base: f32,
        n_rot: usize,
        freq_factors: Option<&[f32]>,
    ) {
        let n_rot = n_rot.min(head_dim);
        for h in 0..n_heads {
            let base = h * head_dim;
            let head = &mut q_or_k[base..base + head_dim];
            for i in (0..n_rot).step_by(2) {
                let freq = 1.0 / freq_base.powf((i as f32) / (n_rot as f32));
                let mut val = pos as f32 * freq;
                if let Some(ff) = freq_factors {
                    val /= ff[i / 2];
                }
                let c = val.cos();
                let s = val.sin();
                let x0 = head[i];
                let x1 = head[i + 1];
                head[i] = x0 * c - x1 * s;
                head[i + 1] = x0 * s + x1 * c;
            }
        }
    }

    /// The pre-table apply_rope_neox body, kept verbatim as the reference.
    fn ref_rope_neox(
        q_or_k: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        pos: usize,
        freq_base: f32,
        n_rot: usize,
    ) {
        let n_rot = n_rot.min(head_dim);
        let half = n_rot / 2;
        for h in 0..n_heads {
            let base = h * head_dim;
            let head = &mut q_or_k[base..base + head_dim];
            for i in 0..half {
                let freq = 1.0 / freq_base.powf(((2 * i) as f32) / (n_rot as f32));
                let val = pos as f32 * freq;
                let c = val.cos();
                let s = val.sin();
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * c - x1 * s;
                head[i + half] = x0 * s + x1 * c;
            }
        }
    }

    fn lcg_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
            })
            .collect()
    }

    fn assert_bits(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{what}: index {i}: got {g:?} ({:#010x}) want {w:?} ({:#010x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }

    const POSITIONS: [usize; 12] = [0, 1, 2, 3, 17, 64, 193, 512, 4095, 8191, 131071, 1 << 24];
    const BASES: [f32; 4] = [10000.0, 500000.0, 1000000.0, 150000.0];
    /// (n_heads, head_dim, n_rot)
    const SHAPES: [(usize, usize, usize); 6] = [
        (1, 8, 8),
        (4, 64, 64),
        (24, 128, 128),
        (8, 128, 64),
        (32, 128, 128),
        (2, 256, 256),
    ];

    #[test]
    fn rope_table_norm_bit_identical_to_per_head() {
        let mut seed = 1u64;
        for &(n_heads, head_dim, n_rot) in &SHAPES {
            for &base in &BASES {
                // Llama 3.x-style factors, and none.
                let ff: Vec<f32> = (0..n_rot / 2).map(|j| 1.0 + 0.37 * j as f32).collect();
                for factors in [None, Some(ff.as_slice())] {
                    for &pos in &POSITIONS {
                        seed += 1;
                        let x = lcg_vec(n_heads * head_dim, seed);
                        let mut got = x.clone();
                        let mut want = x.clone();
                        apply_rope_ff(&mut got, n_heads, head_dim, pos, base, n_rot, factors);
                        ref_rope_ff(&mut want, n_heads, head_dim, pos, base, n_rot, factors);
                        assert_bits(
                            &got,
                            &want,
                            &format!(
                                "norm heads={n_heads} hd={head_dim} rot={n_rot} base={base} pos={pos} ff={}",
                                factors.is_some()
                            ),
                        );
                        // Second call with the same key (cache hit) must give the same bits.
                        let mut again = x.clone();
                        apply_rope_ff(&mut again, n_heads, head_dim, pos, base, n_rot, factors);
                        assert_bits(&again, &want, "norm cache hit");
                    }
                }
            }
        }
    }

    #[test]
    fn rope_table_neox_bit_identical_to_per_head() {
        let mut seed = 1000u64;
        for &(n_heads, head_dim, n_rot) in &SHAPES {
            for &base in &BASES {
                for &pos in &POSITIONS {
                    seed += 1;
                    let x = lcg_vec(n_heads * head_dim, seed);
                    let mut got = x.clone();
                    let mut want = x.clone();
                    apply_rope_neox(&mut got, n_heads, head_dim, pos, base, n_rot);
                    ref_rope_neox(&mut want, n_heads, head_dim, pos, base, n_rot);
                    assert_bits(
                        &got,
                        &want,
                        &format!("neox heads={n_heads} hd={head_dim} rot={n_rot} base={base} pos={pos}"),
                    );
                }
            }
        }
    }

    /// Decode-like sequence on one thread: Q then K per layer, 28 layers, consecutive
    /// positions, with key changes (position, base, kind, factors, partial rotary) between
    /// calls. Every call, cache hit or rebuild, must match the per-head reference bit for bit.
    #[test]
    fn rope_table_decode_sequence_bit_identical() {
        let ff_a: Vec<f32> = (0..64).map(|j| 1.0 + 0.11 * j as f32).collect();
        let ff_b: Vec<f32> = (0..64).map(|j| 1.0 + 0.29 * j as f32).collect();
        let mut seed = 5000u64;
        for pos in 0..40usize {
            for layer in 0..28 {
                for n_heads in [24usize, 8] {
                    seed += 1;
                    let x = lcg_vec(n_heads * 128, seed);
                    let mut got = x.clone();
                    let mut want = x.clone();
                    match (pos / 10) % 4 {
                        0 => {
                            apply_rope_ff(&mut got, n_heads, 128, pos, 500000.0, 128, Some(&ff_a));
                            ref_rope_ff(&mut want, n_heads, 128, pos, 500000.0, 128, Some(&ff_a));
                        }
                        1 => {
                            apply_rope_ff(&mut got, n_heads, 128, pos, 500000.0, 128, Some(&ff_b));
                            ref_rope_ff(&mut want, n_heads, 128, pos, 500000.0, 128, Some(&ff_b));
                        }
                        2 => {
                            apply_rope_neox(&mut got, n_heads, 128, pos, 10000.0, 128);
                            ref_rope_neox(&mut want, n_heads, 128, pos, 10000.0, 128);
                        }
                        _ => {
                            apply_rope_ff(&mut got, n_heads, 128, pos, 10000.0, 64, None);
                            ref_rope_ff(&mut want, n_heads, 128, pos, 10000.0, 64, None);
                        }
                    }
                    assert_bits(
                        &got,
                        &want,
                        &format!("seq pos={pos} layer={layer} heads={n_heads}"),
                    );
                }
            }
        }
    }
}
