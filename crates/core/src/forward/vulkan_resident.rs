//! Device-resident decode layers and batched prefill on the experimental Vulkan backend.
//!
//! Supported dense layers run attention and the feed-forward block as one device submission,
//! with the KV cache kept in device buffers across steps. Layers the resident path does not
//! support (MoE, q/k norms, norm biases, unsupported weight types, Gemma feed-forward
//! activations, ...) use the existing per-operation path.

use std::cell::RefCell;

use super::weights::load_f32_vec;
use crate::backend::vulkan::{KvMirror, ResidentLayer, ResidentRope};
use crate::backend::{Backend, BackendKind};
use crate::config::{FfnActivation, NormKind, RopeType};
use crate::error::{CoreError, Result};
use crate::kv::KvCache;
use crate::model::{LayerWeights, LlamaModel, WeightTensor};

use super::scratch::ForwardScratch;

/// Environment knob: `ARTIFICER_VULKAN_RESIDENT` set to 0, false, off or no
/// (case-insensitive) keeps the per-operation Vulkan path. Unset or empty keeps resident
/// layers enabled.
fn resident_enabled() -> bool {
    crate::backend::vulkan::env_switch_enabled(
        std::env::var("ARTIFICER_VULKAN_RESIDENT").ok().as_deref(),
    )
}

fn f32_weight(model: &LlamaModel, w: &WeightTensor) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; w.n_elements()];
    load_f32_vec(model, w, &mut out)?;
    Ok(out)
}

fn opt_f32(model: &LlamaModel, w: Option<&WeightTensor>) -> Result<Option<Vec<f32>>> {
    w.map(|w| f32_weight(model, w)).transpose()
}

/// Whether every layer can run on the resident path, checked before any state changes.
fn all_layers_supported(model: &LlamaModel) -> Result<bool> {
    if model.config.architecture.is_hybrid() {
        return Ok(false);
    }
    for (i, layer) in model.layers.iter().enumerate() {
        if !layer_supported(model, layer) {
            return Ok(false);
        }
        let cfg = &model.config;
        let d = cfg.n_embd as usize;
        let n_head = cfg.n_head as usize;
        let n_head_kv = cfg
            .layer_n_head_kv
            .get(i)
            .copied()
            .filter(|&x| x > 0)
            .unwrap_or(cfg.n_head_kv) as usize;
        let head_dim = cfg.head_dim() as usize;
        let (Some(q), Some(k), Some(v), Some(o), Some(ffn_norm), Some(gate), Some(up), Some(down)) = (
            layer.attn_q.as_ref(),
            layer.attn_k.as_ref(),
            layer.attn_v.as_ref(),
            layer.attn_output.as_ref(),
            layer.ffn_norm.as_ref(),
            layer.ffn_gate.as_ref(),
            layer.ffn_up.as_ref(),
            layer.ffn_down.as_ref(),
        ) else {
            return Ok(false);
        };
        let n_ff = if up.k() == d { up.n() } else { up.k() };
        if up.k() != d
            || gate.k() != d
            || gate.n() != n_ff
            || down.k() != n_ff
            || down.n() != d
            || q.k() != d
            || k.k() != d
            || v.k() != d
            || o.n() != d
            || o.k() != q.n()
            || k.n() != n_head_kv * head_dim
            || v.n() != n_head_kv * head_dim
            || q.n() != n_head * head_dim
        {
            return Ok(false);
        }
        let types = [
            (q, d, q.n()),
            (k, d, k.n()),
            (v, d, v.n()),
            (o, o.k(), d),
            (gate, d, n_ff),
            (up, d, n_ff),
            (down, n_ff, d),
        ];
        for (w, kk, nn) in types {
            if !crate::backend::vulkan::weight_type_supported(
                w.ty,
                kk,
                nn,
                model.tensor_bytes(w)?.len(),
            ) {
                return Ok(false);
            }
        }
        let _ = ffn_norm;
    }
    Ok(true)
}

/// Owned weights for one resident layer.
struct OwnedLayer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_b: Option<Vec<f32>>,
    k_b: Option<Vec<f32>>,
    v_b: Option<Vec<f32>>,
    o_b: Option<Vec<f32>>,
    up_b: Option<Vec<f32>>,
    down_b: Option<Vec<f32>>,
}

/// Whether the resident path can run this layer, and the window it uses.
fn layer_supported(model: &LlamaModel, layer: &LayerWeights) -> bool {
    let cfg = &model.config;
    if cfg.architecture.is_hybrid() || layer.moe.is_some() {
        return false;
    }
    if !matches!(cfg.norm_kind, NormKind::Rms | NormKind::RmsGemma) {
        return false;
    }
    if cfg.ffn_activation != FfnActivation::SiluGated {
        return false;
    }
    if layer.attn_norm_b.is_some()
        || layer.ffn_norm_b.is_some()
        || layer.attn_q_norm.is_some()
        || layer.attn_k_norm.is_some()
    {
        return false;
    }
    layer.attn_q.is_some()
        && layer.attn_k.is_some()
        && layer.attn_v.is_some()
        && layer.attn_output.is_some()
        && layer.ffn_norm.is_some()
        && layer.ffn_gate.is_some()
        && layer.ffn_up.is_some()
        && layer.ffn_down.is_some()
}

fn window_for(model: &LlamaModel, layer_idx: usize) -> usize {
    let cfg = &model.config;
    if cfg.sliding_window > 0 {
        let use_window = if cfg.sliding_window_pattern {
            layer_idx.is_multiple_of(2)
        } else {
            true
        };
        if use_window {
            return cfg.sliding_window as usize;
        }
    }
    0
}

/// Whether the head counts, cache width, layer index and norm, bias and RoPE tensor
/// lengths of this layer are consistent. Otherwise the resident path declines and the
/// per-operation path handles the layer.
fn layer_shapes_ok(
    model: &LlamaModel,
    layer: &LayerWeights,
    layer_idx: usize,
    cache: &KvCache,
) -> bool {
    let cfg = &model.config;
    let n_head = cfg.n_head as usize;
    let n_head_kv = cfg
        .layer_n_head_kv
        .get(layer_idx)
        .copied()
        .filter(|&x| x > 0)
        .unwrap_or(cfg.n_head_kv) as usize;
    let head_dim = cfg.head_dim() as usize;
    let d = cfg.n_embd as usize;
    if n_head == 0
        || n_head_kv == 0
        || head_dim == 0
        || d == 0
        || n_head < n_head_kv
        || !n_head.is_multiple_of(n_head_kv)
        || layer_idx >= cache.n_layer
        || layer_idx >= model.layers.len()
    {
        return false;
    }
    let Some(kvd) = n_head_kv.checked_mul(head_dim) else {
        return false;
    };
    let Some(qd) = n_head.checked_mul(head_dim) else {
        return false;
    };
    if cache.n_embd_kv != kvd {
        return false;
    }
    let len_ok = |w: Option<&WeightTensor>, n: usize| match w {
        Some(t) => t.n_elements() >= n,
        None => true,
    };
    if layer.attn_norm.n_elements() < d || !len_ok(layer.ffn_norm.as_ref(), d) {
        return false;
    }
    let Some(up) = layer.ffn_up.as_ref() else {
        return false;
    };
    let n_ff = if up.k() == d { up.n() } else { up.k() };
    if !len_ok(layer.attn_q_b.as_ref(), qd)
        || !len_ok(layer.attn_k_b.as_ref(), kvd)
        || !len_ok(layer.attn_v_b.as_ref(), kvd)
        || !len_ok(layer.attn_output_b.as_ref(), d)
        || !len_ok(layer.ffn_up_b.as_ref(), n_ff)
        || !len_ok(layer.ffn_down_b.as_ref(), d)
    {
        return false;
    }
    let n_rot = (cfg.n_rot as usize).min(head_dim);
    if n_rot >= 2 && cfg.rope_type != RopeType::Neox {
        if let Some(f) = model.rope_freq_factors() {
            if f.len() < n_rot / 2 {
                return false;
            }
        }
    }
    true
}

/// Run one layer for `rows` rows starting at `pos0` on the resident path.
/// Returns `Ok(false)` when the layer is not supported (nothing changed).
#[allow(clippy::too_many_arguments)]
fn run_layer(
    model: &LlamaModel,
    layer: &LayerWeights,
    layer_idx: usize,
    pos0: usize,
    rows: usize,
    cache: &mut KvCache,
    x: &mut [f32],
    backend: &dyn Backend,
) -> Result<bool> {
    let Some(vk) = backend.as_vulkan() else {
        return Ok(false);
    };
    if !resident_enabled() || !layer_supported(model, layer) {
        return Ok(false);
    }
    if !layer_shapes_ok(model, layer, layer_idx, cache) {
        return Ok(false);
    }
    let cfg = &model.config;
    let window = window_for(model, layer_idx);
    if rows > 1 && window > 0 {
        // Sliding-window batches attend from different starts per row only when the window
        // is smaller than the batch span; keep batches simple and use token by token.
        return Ok(false);
    }
    let n_head = cfg.n_head as usize;
    let n_head_kv = cfg
        .layer_n_head_kv
        .get(layer_idx)
        .copied()
        .filter(|&x| x > 0)
        .unwrap_or(cfg.n_head_kv) as usize;
    let head_dim = cfg.head_dim() as usize;
    let d = cfg.n_embd as usize;
    let q = layer.attn_q.as_ref().expect("checked");
    let k = layer.attn_k.as_ref().expect("checked");
    let v = layer.attn_v.as_ref().expect("checked");
    let o = layer.attn_output.as_ref().expect("checked");
    let ffn_norm = layer.ffn_norm.as_ref().expect("checked");
    let gate = layer.ffn_gate.as_ref().expect("checked");
    let up = layer.ffn_up.as_ref().expect("checked");
    let down = layer.ffn_down.as_ref().expect("checked");
    let n_ff = if up.k() == d { up.n() } else { up.k() };
    if up.k() != d || gate.k() != d || gate.n() != n_ff || down.k() != n_ff || down.n() != d {
        return Ok(false);
    }
    if q.k() != d || k.k() != d || v.k() != d || o.n() != d || o.k() != q.n() {
        return Ok(false);
    }
    if k.n() != n_head_kv * head_dim || v.n() != n_head_kv * head_dim || q.n() != n_head * head_dim
    {
        return Ok(false);
    }
    let owned = OwnedLayer {
        attn_norm: f32_weight(model, &layer.attn_norm)?,
        ffn_norm: f32_weight(model, ffn_norm)?,
        q_b: opt_f32(model, layer.attn_q_b.as_ref())?,
        k_b: opt_f32(model, layer.attn_k_b.as_ref())?,
        v_b: opt_f32(model, layer.attn_v_b.as_ref())?,
        o_b: opt_f32(model, layer.attn_output_b.as_ref())?,
        up_b: opt_f32(model, layer.ffn_up_b.as_ref())?,
        down_b: opt_f32(model, layer.ffn_down_b.as_ref())?,
    };
    let n_rot = cfg.n_rot as usize;
    let rope = if n_rot > 0 && cfg.rope_freq_base > 0.0 {
        let neox = cfg.rope_type == RopeType::Neox;
        Some(ResidentRope {
            n_rot,
            freq_base: cfg.rope_freq_base,
            neox,
            factors: if neox {
                None
            } else {
                model.rope_freq_factors()
            },
        })
    } else {
        None
    };
    let (q_scale, att_scale) = if cfg.scale_embeddings {
        (1.0 / (head_dim as f32).sqrt(), 1.0)
    } else {
        (1.0, 1.0 / (head_dim as f32).sqrt())
    };
    let rl = ResidentLayer {
        layer_idx,
        attn_norm: &owned.attn_norm,
        gemma_norm: cfg.norm_kind == NormKind::RmsGemma,
        q: (model.tensor_bytes(q)?, q.ty),
        k: (model.tensor_bytes(k)?, k.ty),
        v: (model.tensor_bytes(v)?, v.ty),
        o: (model.tensor_bytes(o)?, o.ty),
        q_b: owned.q_b.as_deref(),
        k_b: owned.k_b.as_deref(),
        v_b: owned.v_b.as_deref(),
        o_b: owned.o_b.as_deref(),
        rope,
        q_scale,
        att_scale,
        softcap: cfg.attn_logit_softcap,
        window,
        ffn_norm: &owned.ffn_norm,
        gate: (model.tensor_bytes(gate)?, gate.ty),
        up: (model.tensor_bytes(up)?, up.ty),
        down: (model.tensor_bytes(down)?, down.ty),
        up_b: owned.up_b.as_deref(),
        down_b: owned.down_b.as_deref(),
        n_embd: d,
        n_ff,
        n_head,
        n_head_kv,
        head_dim,
        eps: cfg.rms_eps,
    };
    if !crate::backend::vulkan::VulkanBackend::resident_layer_supported(&rl) {
        return Ok(false);
    }
    let cell = RefCell::new(cache);
    let read_k = |l: usize, p: usize, out: &mut [f32]| cell.borrow().copy_k_into(l, p, out);
    let read_v = |l: usize, p: usize, out: &mut [f32]| cell.borrow().copy_v_into(l, p, out);
    let mut write_k = |l: usize, p: usize, row: &[f32]| {
        let mut c = cell.borrow_mut();
        let kv_dim = c.n_embd_kv;
        let mut vrow = vec![0.0f32; kv_dim];
        c.copy_v_into(l, p, &mut vrow);
        c.write(l, p, row, &vrow);
    };
    let mut write_v = |l: usize, p: usize, row: &[f32]| {
        let mut c = cell.borrow_mut();
        let kv_dim = c.n_embd_kv;
        let mut krow = vec![0.0f32; kv_dim];
        c.copy_k_into(l, p, &mut krow);
        c.write(l, p, &krow, row);
    };
    let (n_layer, n_ctx, kv_dim, host_len, id) = {
        let c = cell.borrow();
        (
            c.n_layer,
            c.n_ctx,
            c.n_embd_kv,
            c.len,
            std::ptr::from_ref::<KvCache>(&c) as usize,
        )
    };
    let mut mirror = KvMirror {
        id,
        n_layer,
        n_ctx,
        kv_dim,
        host_len,
        read_k: &read_k,
        write_k: &mut write_k,
        read_v: &read_v,
        write_v: &mut write_v,
    };
    vk.resident_layer(&rl, pos0, rows, x, &mut mirror)
}

/// Device-resident decode of one token through all layers. Returns `Ok(false)` when any
/// layer is unsupported, in which case nothing was changed and the caller runs the
/// per-operation path.
pub(super) fn decode_layers(
    model: &LlamaModel,
    pos: usize,
    cache: &mut KvCache,
    scratch: &mut ForwardScratch,
    backend: &dyn Backend,
) -> Result<bool> {
    if backend.kind() != BackendKind::Vulkan || !resident_enabled() {
        return Ok(false);
    }
    if model.config.architecture.is_hybrid() {
        return Ok(false);
    }
    if !all_layers_supported(model)? {
        return Ok(false);
    }
    let d = model.config.n_embd as usize;
    for (i, layer) in model.layers.iter().enumerate() {
        let mut x = scratch.x[..d].to_vec();
        if !run_layer(model, layer, i, pos, 1, cache, &mut x, backend)? {
            if i == 0 {
                return Ok(false);
            }
            return Err(CoreError::Backend(
                "Vulkan resident layer became unavailable mid-model".into(),
            ));
        }
        scratch.x[..d].copy_from_slice(&x);
    }
    Ok(true)
}

/// Batched prefill on the Vulkan backend: every supported layer runs all prompt rows in one
/// submission. Returns `Ok(false)` when the model is not supported.
#[allow(clippy::too_many_arguments)]
pub(super) fn prefill_batched(
    model: &LlamaModel,
    tokens: &[u32],
    pos0: usize,
    cache: &mut KvCache,
    scratch: &mut ForwardScratch,
    backend: &dyn Backend,
    cancel: &mut crate::forward::PrefillCancel<'_>,
) -> Result<Option<bool>> {
    if backend.kind() != BackendKind::Vulkan || !resident_enabled() {
        return Ok(Some(false));
    }
    if model.config.architecture.is_hybrid() || tokens.len() < 2 {
        return Ok(Some(false));
    }
    if !all_layers_supported(model)? {
        return Ok(Some(false));
    }
    for i in 0..model.layers.len() {
        if window_for(model, i) > 0 {
            // Sliding-window batches attend from different starts per row; token by token.
            return Ok(Some(false));
        }
    }
    let d = model.config.n_embd as usize;
    let rows = tokens.len();
    if pos0 + rows > model.config.n_ctx as usize {
        return Ok(Some(false));
    }
    let mut xs = vec![0.0f32; rows * d];
    for (r, &t) in tokens.iter().enumerate() {
        if t as usize >= model.config.n_vocab as usize {
            return Err(CoreError::Other(format!(
                "token id {t} out of vocab {}",
                model.config.n_vocab
            )));
        }
        crate::quant::dequantize(
            model.tensor_bytes(&model.token_embd)?,
            model.token_embd.ty,
            t as usize * d,
            d,
            &mut xs[r * d..(r + 1) * d],
        )?;
        if model.config.scale_embeddings {
            crate::ops::scale_inplace(&mut xs[r * d..(r + 1) * d], (d as f32).sqrt());
        }
    }
    for (i, layer) in model.layers.iter().enumerate() {
        if let Some(c) = cancel.as_mut() {
            if c() {
                return Ok(None);
            }
        }
        if !run_layer(model, layer, i, pos0, rows, cache, &mut xs, backend)? {
            if i == 0 {
                return Ok(Some(false));
            }
            return Err(CoreError::Backend(
                "Vulkan resident layer became unavailable mid-model".into(),
            ));
        }
    }
    scratch.x[..d].copy_from_slice(&xs[(rows - 1) * d..rows * d]);
    Ok(Some(true))
}
