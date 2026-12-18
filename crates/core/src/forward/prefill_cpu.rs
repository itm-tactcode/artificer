//! Batched CPU prefill: a prompt runs in chunks of [`CPU_PREFILL_CHUNK`] rows, layer by layer,
//! instead of one [`LlamaModel::forward`] per token.
//!
//! - **Projections** (`attn_q/k/v/output`, FFN, `ssm_in` / `ssm_out`) are multi-row matmuls
//!   ([`crate::quant::matmul_rows`]): every weight tile is read once per chunk and dotted against
//!   all of the chunk's rows, instead of the whole model being streamed from RAM once per token.
//! - **Attention:** RoPE / q/k-norm / biases per row at its own position, K/V for every row of the
//!   chunk written to the cache, then causal attention per row (row `i` reads positions
//!   `start..=pos0 + i`, Gemma2 sliding window and softcap included), rows spread over the
//!   matmul pool with a score buffer per worker (scores are never materialised for the chunk).
//! - **nemotron_h (Mamba-2):** `in_proj` / `out_proj` batch, the causal conv runs over the block
//!   ([`crate::ssm::mamba2_mix_host_rows`]), the selective scan stays sequential over the rows.
//! - **LM head** on the last prompt row only, through the backend as in `forward`.
//!
//! Every per-row operation is the one `forward` runs (same functions, same buffer widths, same
//! order), so the KV cache, the SSM state and the last row's logits are **bit-identical** to the
//! token-by-token path (tested on the scalar, AVX2 and AVX-512 VNNI kernels).
//!
//! Not batched (token by token, unchanged): MoE models, layers whose K/V width differs from the
//! cache row width, prompts shorter than [`CPU_PREFILL_MIN_BATCH`], and any process started with
//! `ARTIFICER_CPU_BATCHED_PREFILL=0` ([`CPU_BATCHED_PREFILL_ENV`]).
//!
//! **Stop:** the cancel check is polled before every chunk and between layers inside a chunk
//! (`n_layer` polls per chunk). On a Stop, `processed` counts whole chunks only and `cache.len`
//! is reset to `pos0 + processed`; K/V rows past it and the SSM state of a hybrid model may hold
//! part of the interrupted chunk, so the caller must clear both before reusing them (the runtime
//! clears every generation).

use std::sync::{Mutex, OnceLock};

use crate::config::{LayerType, ModelConfig, RopeType};
use crate::error::{CoreError, Result};
use crate::kv::{KvCache, KvElem};
use crate::model::{LayerWeights, LlamaModel, WeightTensor};
use crate::ops::{
    add_inplace, apply_rope_ff, apply_rope_neox, gelu_inplace, mul_inplace, normalize,
    qk_rmsnorm_inplace, relu_sqr_inplace, rmsnorm, scale_inplace, silu_inplace, softcap_inplace,
    softmax_inplace,
};
use crate::profile;
use crate::quant::simd::{axpy_f32_fast, dot_f32_fast};
use crate::quant::{dequantize, matmul_rows, parallel_items};
use crate::ssm::{add_inplace_fast, mamba2_mix_host_rows, SsmCache};

use super::prefill::{PrefillCancel, PrefillStatus};
use super::splice::{SpanLayout, SpliceRow};
use super::weights::{load_f32_vec, matmul_wt};
use super::ForwardScratch;

/// Prompt rows per batched CPU prefill chunk (cancel granularity: whole chunks).
pub const CPU_PREFILL_CHUNK: usize = 64;

/// Prompts shorter than this run token by token on the CPU.
pub const CPU_PREFILL_MIN_BATCH: usize = 4;

/// Kill switch: `ARTIFICER_CPU_BATCHED_PREFILL=0` (or `false` / `off` / `no`) forces the
/// token-by-token CPU prefill. Read once per process, when the first model loads.
pub const CPU_BATCHED_PREFILL_ENV: &str = "ARTIFICER_CPU_BATCHED_PREFILL";

/// Parse a [`CPU_BATCHED_PREFILL_ENV`] value: only `0` / `false` / `off` / `no` (trimmed,
/// case-insensitive) turn batching off; unset or anything else leaves it on.
pub fn cpu_batched_prefill_from(v: Option<&str>) -> bool {
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0") | Some("false") | Some("off") | Some("no")
    )
}

/// [`CPU_BATCHED_PREFILL_ENV`] as read once per process (at the first model load).
pub(crate) fn cpu_batched_prefill_env() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = cpu_batched_prefill_from(std::env::var(CPU_BATCHED_PREFILL_ENV).ok().as_deref());
        if !on {
            eprintln!("[artificer] {CPU_BATCHED_PREFILL_ENV}=0: CPU prefill runs token by token");
        }
        on
    })
}

/// K/V width of a layer's attention projections (`None` for SSM / FFN-only layers).
fn layer_kv_widths(layer: &LayerWeights) -> Option<(usize, usize)> {
    Some((layer.attn_k.as_ref()?.n(), layer.attn_v.as_ref()?.n()))
}

/// Whether the batched CPU path can run this model: no MoE layer, and every attention layer's
/// K/V projection exactly as wide as the cache row (the per-token path would otherwise write a
/// stale scratch tail into the cache, which the batched buffers can't reproduce).
pub(crate) fn cpu_batched_prefill_supported(model: &LlamaModel) -> bool {
    let cfg = &model.config;
    if cfg.moe.is_some() || model.layers.iter().any(|l| l.moe.is_some()) {
        return false;
    }
    if cfg.architecture.is_hybrid() && cfg.ssm.is_none() {
        return false;
    }
    let n_kv = cfg.n_embd_kv() as usize;
    model.layers.iter().all(|l| match l.layer_type {
        LayerType::Ssm | LayerType::Ffn => true,
        LayerType::Dense | LayerType::Attention => {
            layer_kv_widths(l).is_some_and(|(k, v)| k == n_kv && v == n_kv)
        }
    })
}

impl LlamaModel {
    /// Whether this model's CPU prefill batches (load-time [`CPU_BATCHED_PREFILL_ENV`] value,
    /// or [`set_cpu_batched_prefill`](Self::set_cpu_batched_prefill)) and the model supports it.
    pub fn cpu_batched_prefill(&self) -> bool {
        self.cpu_batched_prefill && cpu_batched_prefill_supported(self)
    }

    /// Turn the batched CPU prefill on or off for this model (tests, A/B benches). The default
    /// comes from [`CPU_BATCHED_PREFILL_ENV`] at load.
    pub fn set_cpu_batched_prefill(&mut self, on: bool) {
        self.cpu_batched_prefill = on;
    }

    /// Cancel granularity of a CPU prefill of at least [`CPU_PREFILL_MIN_BATCH`] tokens:
    /// `(tokens per chunk, cancel polls per chunk)`. Batched: `(CPU_PREFILL_CHUNK, n_layer)`
    /// (one poll before each chunk, one between consecutive layers); token by token: `(1, 1)`.
    /// A Stop on poll `p` (1-based) reports `processed = ((p - 1) / polls) * tokens`.
    pub fn cpu_prefill_cancel_granularity(&self) -> (usize, usize) {
        if self.cpu_batched_prefill() {
            (CPU_PREFILL_CHUNK, self.layers.len().max(1))
        } else {
            (1, 1)
        }
    }

    /// Batched CPU prefill (see the module docs). Same contract as
    /// [`LlamaModel::prefill_cancellable`]; the caller has checked the context bound, the
    /// backend (CPU) and [`cpu_batched_prefill_supported`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_batched_cpu(
        &self,
        tokens: &[u32],
        pos0: usize,
        cache: &mut KvCache,
        ssm: Option<&mut SsmCache>,
        scratch: &mut ForwardScratch,
        backend: &dyn crate::backend::Backend,
        cancel: PrefillCancel<'_>,
    ) -> Result<PrefillStatus> {
        let cfg = &self.config;
        if tokens.is_empty() {
            return Err(CoreError::Other("prefill: empty token list".into()));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= cfg.n_vocab as usize) {
            return Err(CoreError::Other(format!(
                "token id {t} out of vocab {}",
                cfg.n_vocab
            )));
        }
        self.prefill_batched_rows(
            ChunkRows::Tokens(tokens),
            pos0,
            cache,
            ssm,
            scratch,
            backend,
            cancel,
        )
    }

    /// Batched CPU prefill of a spliced prompt (token rows and embedding rows; see
    /// `splice.rs`). The caller has validated the prompt (`check_spliced_prompt`), the backend
    /// and the cache width. Chunk edges never split a bidirectional span.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_batched_cpu_spliced(
        &self,
        rows: &[SpliceRow],
        embeddings: &[f32],
        layout: &SpanLayout,
        pos0: usize,
        cache: &mut KvCache,
        ssm: Option<&mut SsmCache>,
        scratch: &mut ForwardScratch,
        backend: &dyn crate::backend::Backend,
        cancel: PrefillCancel<'_>,
    ) -> Result<PrefillStatus> {
        if rows.is_empty() {
            return Err(CoreError::Other("prefill: empty token list".into()));
        }
        self.prefill_batched_rows(
            ChunkRows::Spliced {
                rows,
                embeddings,
                layout,
            },
            pos0,
            cache,
            ssm,
            scratch,
            backend,
            cancel,
        )
    }

    /// The chunk loop shared by token prompts and spliced prompts.
    #[allow(clippy::too_many_arguments)]
    fn prefill_batched_rows(
        &self,
        src: ChunkRows<'_>,
        pos0: usize,
        cache: &mut KvCache,
        mut ssm: Option<&mut SsmCache>,
        scratch: &mut ForwardScratch,
        backend: &dyn crate::backend::Backend,
        mut cancel: PrefillCancel<'_>,
    ) -> Result<PrefillStatus> {
        let cfg = &self.config;
        if cfg.architecture.is_hybrid() && ssm.is_none() {
            return Err(CoreError::Other(
                "hybrid model requires SsmCache in forward".into(),
            ));
        }
        let n = src.len();
        let dims = ChunkDims::from_config(cfg);
        let rows_cap = src.max_chunk_rows();
        let mut bs = BatchScratch::new(&dims, rows_cap);
        let n_threads = matmul_threads();
        let poll = |cancel: &mut PrefillCancel<'_>| cancel.as_mut().is_some_and(|c| c());

        let mut c0 = 0usize;
        while c0 < n {
            if poll(&mut cancel) {
                // Chunk boundary: `pos0 + c0` positions are complete. `KvCache::write` only
                // raises `len`, so set it here too, in case the cache came in longer than
                // `pos0` (an earlier, longer prompt). Before the first chunk nothing was
                // written and `cache.len` is left as it came in, like the token path and CUDA.
                if c0 > 0 {
                    cache.len = pos0 + c0;
                }
                return Ok(PrefillStatus::Cancelled { processed: c0 });
            }
            let c1 = src.chunk_end(c0);
            let rows = c1 - c0;
            let p0 = pos0 + c0;
            match src {
                ChunkRows::Tokens(tokens) => self.embed_rows(&tokens[c0..c1], &mut bs, &dims)?,
                ChunkRows::Spliced {
                    rows: srows,
                    embeddings,
                    ..
                } => self.embed_spliced_rows(&srows[c0..c1], embeddings, &mut bs, &dims)?,
            }
            // Last key per row: `None` = causal (the token path); `Some` only for a chunk
            // that holds a bidirectional span.
            let key_end = src.key_ends(pos0, c0, c1);
            let key_end = key_end.as_deref();
            for (li, layer) in self.layers.iter().enumerate() {
                if li > 0 && poll(&mut cancel) {
                    // K/V of this chunk may be partly written: count whole chunks only.
                    cache.len = pos0 + c0;
                    return Ok(PrefillStatus::Cancelled { processed: c0 });
                }
                let lt = if cfg.architecture.is_hybrid() {
                    layer.layer_type
                } else {
                    LayerType::Dense
                };
                match lt {
                    LayerType::Ssm => {
                        let ssm = ssm.as_deref_mut().ok_or_else(|| {
                            CoreError::Other("hybrid model requires SsmCache in forward".into())
                        })?;
                        self.ssm_rows(layer, li, ssm, rows, &mut bs, &dims, n_threads)?;
                    }
                    LayerType::Attention => {
                        self.attention_rows(
                            layer, li, p0, rows, cache, &mut bs, &dims, n_threads, key_end,
                        )?;
                    }
                    LayerType::Ffn => self.ffn_rows(layer, rows, &mut bs, &dims)?,
                    LayerType::Dense => {
                        if cfg.architecture.is_hybrid() {
                            return Err(CoreError::Other(
                                "internal: Dense layer type inside hybrid graph".into(),
                            ));
                        }
                        self.attention_rows(
                            layer, li, p0, rows, cache, &mut bs, &dims, n_threads, key_end,
                        )?;
                        self.ffn_rows(layer, rows, &mut bs, &dims)?;
                    }
                }
            }
            if c1 == n {
                // Last prompt row: final norm + LM head exactly as `forward` does.
                let d = dims.d;
                let r = rows - 1;
                scratch.x[..d].copy_from_slice(&bs.x[r * d..(r + 1) * d]);
                super::weights::apply_norm(
                    self,
                    cfg,
                    &self.output_norm,
                    self.output_norm_b.as_ref(),
                    &scratch.x,
                    &mut scratch.xb,
                    &mut scratch.norm_w,
                    &mut scratch.norm_b,
                )?;
                matmul_wt(
                    self,
                    &self.output,
                    &scratch.xb,
                    &mut scratch.logits,
                    backend,
                )?;
                if cfg.logit_scale > 0.0 {
                    softcap_inplace(&mut scratch.logits, cfg.logit_scale);
                }
            }
            c0 = c1;
        }
        #[cfg(test)]
        HELD_BYTES.with(|h| h.set(bs.held_bytes()));
        Ok(PrefillStatus::Complete)
    }

    /// Token embeddings (+ Gemma √d scale) for the chunk's rows.
    fn embed_rows(&self, toks: &[u32], bs: &mut BatchScratch, dims: &ChunkDims) -> Result<()> {
        let _t = profile::time_embd();
        let d = dims.d;
        let data = self.tensor_bytes(&self.token_embd)?;
        for (r, &t) in toks.iter().enumerate() {
            let xr = &mut bs.x[r * d..(r + 1) * d];
            dequantize(data, self.token_embd.ty, t as usize * d, d, xr)?;
            if self.config.scale_embeddings {
                scale_inplace(xr, (d as f32).sqrt());
            }
        }
        Ok(())
    }

    /// Input rows of a spliced chunk: token embeddings exactly as [`Self::embed_rows`], embedding
    /// rows copied from the buffer as they are (no √d scale).
    fn embed_spliced_rows(
        &self,
        rows: &[SpliceRow],
        embeddings: &[f32],
        bs: &mut BatchScratch,
        dims: &ChunkDims,
    ) -> Result<()> {
        let _t = profile::time_embd();
        let d = dims.d;
        let data = self.tensor_bytes(&self.token_embd)?;
        for (r, row) in rows.iter().enumerate() {
            let xr = &mut bs.x[r * d..(r + 1) * d];
            match *row {
                SpliceRow::Token(t) => {
                    dequantize(data, self.token_embd.ty, t as usize * d, d, xr)?;
                    if self.config.scale_embeddings {
                        scale_inplace(xr, (d as f32).sqrt());
                    }
                }
                SpliceRow::Embedding(i) => {
                    let src = embeddings.get(i * d..(i + 1) * d).ok_or_else(|| {
                        CoreError::Other("embedding input: row out of range".into())
                    })?;
                    xr.copy_from_slice(src);
                }
            }
        }
        Ok(())
    }

    /// `apply_norm` of every row of `bs.x` into `bs.xb` (weights loaded once).
    fn norm_rows(
        &self,
        w: &WeightTensor,
        b: Option<&WeightTensor>,
        rows: usize,
        bs: &mut BatchScratch,
        dims: &ChunkDims,
    ) -> Result<()> {
        let cfg = &self.config;
        load_f32_vec(self, w, &mut bs.norm_w)?;
        let nb = if let Some(bt) = b {
            load_f32_vec(self, bt, &mut bs.norm_b)?;
            Some(bt.n_elements())
        } else {
            None
        };
        let _t = profile::time_norm();
        let (d, xbw) = (dims.d, dims.xbw);
        for r in 0..rows {
            normalize(
                cfg.norm_kind,
                &bs.x[r * d..(r + 1) * d],
                &bs.norm_w[..w.n_elements()],
                nb.map(|n| &bs.norm_b[..n]),
                cfg.rms_eps,
                &mut bs.xb[r * xbw..(r + 1) * xbw],
            );
        }
        Ok(())
    }

    /// Dense / hybrid attention block over the chunk's rows (mirrors `layer::attention_block`).
    #[allow(clippy::too_many_arguments)]
    fn attention_rows(
        &self,
        layer: &LayerWeights,
        layer_idx: usize,
        p0: usize,
        rows: usize,
        cache: &mut KvCache,
        bs: &mut BatchScratch,
        dims: &ChunkDims,
        n_threads: usize,
        key_end: Option<&[usize]>,
    ) -> Result<()> {
        let cfg = &self.config;
        let n_head = cfg.n_head as usize;
        let n_head_kv = cfg
            .layer_n_head_kv
            .get(layer_idx)
            .copied()
            .filter(|&x| x > 0)
            .unwrap_or(cfg.n_head_kv) as usize;
        let head_dim = cfg.head_dim() as usize;
        let n_rot = cfg.n_rot as usize;
        let (xbw, qd, kvd) = (dims.xbw, dims.q_dim, dims.n_kv);

        fn need<'w>(w: &'w Option<WeightTensor>, name: &str) -> Result<&'w WeightTensor> {
            w.as_ref()
                .ok_or_else(|| CoreError::MissingTensor(name.into()))
        }
        let attn_q = need(&layer.attn_q, "attn_q")?;
        let attn_k = need(&layer.attn_k, "attn_k")?;
        let attn_v = need(&layer.attn_v, "attn_v")?;
        let attn_output = need(&layer.attn_output, "attn_output")?;

        self.norm_rows(&layer.attn_norm, layer.attn_norm_b.as_ref(), rows, bs, dims)?;
        self.mm_rows(attn_q, rows, &bs.xb, xbw, &mut bs.q, qd)?;
        self.mm_rows(attn_k, rows, &bs.xb, xbw, &mut bs.k, kvd)?;
        self.mm_rows(attn_v, rows, &bs.xb, xbw, &mut bs.v, kvd)?;
        if let Some(ref b) = layer.attn_q_b {
            self.bias_rows(b, rows, &mut bs.q, qd)?;
        }
        if let Some(ref b) = layer.attn_k_b {
            self.bias_rows(b, rows, &mut bs.k, kvd)?;
        }
        if let Some(ref b) = layer.attn_v_b {
            self.bias_rows(b, rows, &mut bs.v, kvd)?;
        }
        if let Some(ref w) = layer.attn_q_norm {
            self.qk_norm_rows(w, rows, &mut bs.q, qd, n_head, head_dim)?;
        }
        if let Some(ref w) = layer.attn_k_norm {
            self.qk_norm_rows(w, rows, &mut bs.k, kvd, n_head_kv, head_dim)?;
        }
        // Same RoPE as the token path (`layer.rs` `attention_block`), row by row at `p0 + r`.
        if !cfg.architecture.is_hybrid() && n_rot > 0 && cfg.rope_freq_base > 0.0 {
            let fb = cfg.rope_freq_base;
            match cfg.rope_type {
                RopeType::Norm => {
                    // Llama 3.x `rope_freqs.weight` (None for every other model: plain RoPE).
                    let ff = self.rope_freq_factors();
                    for r in 0..rows {
                        let pos = p0 + r;
                        let q = &mut bs.q[r * qd..(r + 1) * qd];
                        apply_rope_ff(q, n_head, head_dim, pos, fb, n_rot, ff);
                        let k = &mut bs.k[r * kvd..(r + 1) * kvd];
                        apply_rope_ff(k, n_head_kv, head_dim, pos, fb, n_rot, ff);
                    }
                }
                RopeType::Neox => {
                    // The loader refuses freq factors with NEOX RoPE.
                    debug_assert!(self.rope_freqs.is_none());
                    for r in 0..rows {
                        let pos = p0 + r;
                        let q = &mut bs.q[r * qd..(r + 1) * qd];
                        apply_rope_neox(q, n_head, head_dim, pos, fb, n_rot);
                        let k = &mut bs.k[r * kvd..(r + 1) * kvd];
                        apply_rope_neox(k, n_head_kv, head_dim, pos, fb, n_rot);
                    }
                }
            }
        }
        let att_scale = if cfg.scale_embeddings {
            for r in 0..rows {
                scale_inplace(
                    &mut bs.q[r * qd..(r + 1) * qd],
                    1.0 / (head_dim as f32).sqrt(),
                );
            }
            1.0
        } else {
            1.0 / (head_dim as f32).sqrt()
        };

        // K/V for every row of the chunk first, then causal attention per row (a row inside a
        // bidirectional span also reads the span rows after it, all in this chunk).
        for r in 0..rows {
            cache.write(
                layer_idx,
                p0 + r,
                &bs.k[r * kvd..(r + 1) * kvd],
                &bs.v[r * kvd..(r + 1) * kvd],
            );
        }
        let window = if cfg.sliding_window > 0 {
            let use_window = if cfg.sliding_window_pattern {
                layer_idx.is_multiple_of(2)
            } else {
                true
            };
            use_window.then_some(cfg.sliding_window as usize)
        } else {
            None
        };
        {
            let _t = profile::time_attn_non_mm();
            let geo = AttnGeo {
                layer_idx,
                p0,
                window,
                n_head,
                n_head_kv,
                head_dim,
                n_kv: kvd,
                att_scale,
                softcap: cfg.attn_logit_softcap,
                att_stride: p0 + rows,
            };
            let cache_ref: &KvCache = cache;
            let q: &[f32] = &bs.q;
            let out = SyncF32(bs.xb2.as_mut_ptr());
            let work = &bs.attn_work;
            let job = |start: usize, len: usize| -> Result<()> {
                let mut slot = lock_free_slot(work);
                for r in start..start + len {
                    // SAFETY: row `r` of `xb2` (q_dim wide, in bounds) is written by this job only.
                    let o = unsafe { out.row(r, qd, qd) };
                    let qr = &q[r * qd..(r + 1) * qd];
                    match key_end {
                        Some(ends) => attn_row_keys(&geo, cache_ref, r, ends[r], qr, o, &mut slot)?,
                        None => attn_row(&geo, cache_ref, r, qr, o, &mut slot),
                    }
                }
                Ok(())
            };
            parallel_items(rows, n_threads, &job)?;
        }

        self.mm_rows(attn_output, rows, &bs.xb2, qd, &mut bs.xb, xbw)?;
        if let Some(ref b) = layer.attn_output_b {
            self.bias_rows(b, rows, &mut bs.xb, xbw)?;
        }
        let d = dims.d;
        for r in 0..rows {
            add_inplace(
                &mut bs.x[r * d..(r + 1) * d],
                &bs.xb[r * xbw..(r + 1) * xbw],
            );
        }
        Ok(())
    }

    /// Dense FFN block over the chunk's rows (mirrors the non-MoE part of `layer::ffn_block`).
    fn ffn_rows(
        &self,
        layer: &LayerWeights,
        rows: usize,
        bs: &mut BatchScratch,
        dims: &ChunkDims,
    ) -> Result<()> {
        use crate::config::FfnActivation;
        let cfg = &self.config;
        if layer.moe.is_some() {
            return Err(CoreError::Other(
                "internal: MoE layer on the batched CPU prefill path".into(),
            ));
        }
        let ffn_up = layer
            .ffn_up
            .as_ref()
            .ok_or_else(|| CoreError::MissingTensor("ffn_up".into()))?;
        let ffn_down = layer
            .ffn_down
            .as_ref()
            .ok_or_else(|| CoreError::MissingTensor("ffn_down".into()))?;
        if let Some(ref ffn_norm) = layer.ffn_norm {
            self.norm_rows(ffn_norm, layer.ffn_norm_b.as_ref(), rows, bs, dims)?;
        } else {
            self.norm_rows(&layer.attn_norm, layer.attn_norm_b.as_ref(), rows, bs, dims)?;
        }
        let (xbw, ff) = (dims.xbw, dims.n_ff);
        match cfg.ffn_activation {
            FfnActivation::SiluGated | FfnActivation::GeluGated => {
                let gate = layer
                    .ffn_gate
                    .as_ref()
                    .ok_or_else(|| CoreError::MissingTensor("ffn_gate.weight".into()))?;
                self.mm_rows(gate, rows, &bs.xb, xbw, &mut bs.hb, ff)?;
                self.mm_rows(ffn_up, rows, &bs.xb, xbw, &mut bs.hb2, ff)?;
                if let Some(ref b) = layer.ffn_up_b {
                    self.bias_rows(b, rows, &mut bs.hb2, ff)?;
                }
                for r in 0..rows {
                    let h = &mut bs.hb[r * ff..(r + 1) * ff];
                    match cfg.ffn_activation {
                        FfnActivation::SiluGated => silu_inplace(h),
                        FfnActivation::GeluGated => gelu_inplace(h),
                        _ => {}
                    }
                    mul_inplace(h, &bs.hb2[r * ff..(r + 1) * ff]);
                }
                self.mm_rows(ffn_down, rows, &bs.hb, ff, &mut bs.xb, xbw)?;
            }
            FfnActivation::ReluSqrSequential => {
                self.mm_rows(ffn_up, rows, &bs.xb, xbw, &mut bs.hb, ff)?;
                if let Some(ref b) = layer.ffn_up_b {
                    self.bias_rows(b, rows, &mut bs.hb, ff)?;
                }
                for r in 0..rows {
                    relu_sqr_inplace(&mut bs.hb[r * ff..(r + 1) * ff]);
                }
                self.mm_rows(ffn_down, rows, &bs.hb, ff, &mut bs.xb, xbw)?;
            }
        }
        if let Some(ref b) = layer.ffn_down_b {
            self.bias_rows(b, rows, &mut bs.xb, xbw)?;
        }
        let d = dims.d;
        for r in 0..rows {
            add_inplace(
                &mut bs.x[r * d..(r + 1) * d],
                &bs.xb[r * xbw..(r + 1) * xbw],
            );
        }
        Ok(())
    }

    /// Mamba-2 layer over the chunk's rows (mirrors `ssm::mamba2_step`).
    #[allow(clippy::too_many_arguments)]
    fn ssm_rows(
        &self,
        layer: &LayerWeights,
        layer_idx: usize,
        cache: &mut SsmCache,
        rows: usize,
        bs: &mut BatchScratch,
        dims: &ChunkDims,
        n_threads: usize,
    ) -> Result<()> {
        let cfg = &self.config;
        let slot = cache
            .slot(layer_idx)
            .ok_or_else(|| CoreError::Other(format!("layer {layer_idx} is not SSM")))?;
        let (d, xbw) = (dims.d, dims.xbw);
        {
            let _t = profile::time_ssm_non_mm();
            let w = &cache.statics(slot).attn_norm[..d];
            for r in 0..rows {
                rmsnorm(
                    &bs.x[r * d..(r + 1) * d],
                    w,
                    cfg.rms_eps,
                    &mut bs.xb[r * xbw..r * xbw + d],
                );
            }
        }
        let ssm_in = layer
            .ssm_in
            .as_ref()
            .ok_or_else(|| CoreError::MissingTensor("ssm_in".into()))?;
        self.mm_rows(ssm_in, rows, &bs.xb, xbw, &mut bs.zx, dims.d_in)?;
        if ssm_in.n() < dims.d_in {
            return Err(CoreError::Shape(format!(
                "ssm_in out {} < d_in {}",
                ssm_in.n(),
                dims.d_in
            )));
        }
        {
            let _t = profile::time_ssm_non_mm();
            mamba2_mix_host_rows(
                cache,
                layer_idx,
                cfg,
                rows,
                &bs.zx,
                dims.d_in,
                &mut bs.xbc,
                dims.conv_dim,
                &mut bs.y,
                dims.d_inner,
                &mut bs.ssm_tmp,
                &mut bs.conv_window,
                n_threads,
            )?;
        }
        let ssm_out = layer
            .ssm_out
            .as_ref()
            .ok_or_else(|| CoreError::MissingTensor("ssm_out".into()))?;
        self.mm_rows(ssm_out, rows, &bs.y, dims.d_inner, &mut bs.xb, xbw)?;
        {
            let _t = profile::time_ssm_non_mm();
            for r in 0..rows {
                add_inplace_fast(&mut bs.x[r * d..(r + 1) * d], &bs.xb[r * xbw..r * xbw + d]);
            }
        }
        Ok(())
    }

    /// `matmul_wt` over `rows` rows (same shape checks), through [`matmul_rows`].
    fn mm_rows(
        &self,
        w: &WeightTensor,
        rows: usize,
        x: &[f32],
        x_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) -> Result<()> {
        let data = self.tensor_bytes(w)?;
        let (k, n) = (w.k(), w.n());
        if out_stride < n || x_stride < k {
            return Err(CoreError::Shape(format!(
                "matmul {}: k={k} n={n} vs row widths x={x_stride} out={out_stride}",
                w.name
            )));
        }
        let _role = profile::time_role(&w.name);
        matmul_rows(data, w.ty, k, n, rows, x, x_stride, out, out_stride)
    }

    /// `add_bias` on every row (bias dequantized once).
    fn bias_rows(
        &self,
        b: &WeightTensor,
        rows: usize,
        out: &mut [f32],
        stride: usize,
    ) -> Result<()> {
        let data = self.tensor_bytes(b)?;
        let n = b.n_elements().min(stride);
        let mut tmp = vec![0.0f32; n];
        dequantize(data, b.ty, 0, n, &mut tmp)?;
        for r in 0..rows {
            let o = &mut out[r * stride..r * stride + n];
            for i in 0..n {
                o[i] += tmp[i];
            }
        }
        Ok(())
    }

    /// q/k RMSNorm on every row (weight loaded once).
    fn qk_norm_rows(
        &self,
        w: &WeightTensor,
        rows: usize,
        x: &mut [f32],
        stride: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let mut wf = vec![0.0f32; w.n_elements()];
        load_f32_vec(self, w, &mut wf)?;
        for r in 0..rows {
            qk_rmsnorm_inplace(
                &mut x[r * stride..(r + 1) * stride],
                &wf,
                n_heads,
                head_dim,
                self.config.rms_eps,
            )
            .map_err(|msg| CoreError::BadTensor {
                name: w.name.clone(),
                msg,
            })?;
        }
        Ok(())
    }
}

/// Rows of one batched prefill: plain token ids (fixed `CPU_PREFILL_CHUNK` chunks, causal) or a
/// spliced prompt (span-aware chunk edges and last-key positions).
#[derive(Clone, Copy)]
enum ChunkRows<'a> {
    Tokens(&'a [u32]),
    Spliced {
        rows: &'a [SpliceRow],
        embeddings: &'a [f32],
        layout: &'a SpanLayout,
    },
}

impl ChunkRows<'_> {
    fn len(&self) -> usize {
        match self {
            ChunkRows::Tokens(t) => t.len(),
            ChunkRows::Spliced { rows, .. } => rows.len(),
        }
    }

    fn chunk_end(&self, c0: usize) -> usize {
        match self {
            ChunkRows::Tokens(t) => (c0 + CPU_PREFILL_CHUNK).min(t.len()),
            ChunkRows::Spliced { rows, layout, .. } => {
                layout.chunk_end(c0, rows.len(), CPU_PREFILL_CHUNK)
            }
        }
    }

    /// Rows of the largest chunk (the batch scratch height).
    fn max_chunk_rows(&self) -> usize {
        match self {
            ChunkRows::Tokens(t) => CPU_PREFILL_CHUNK.min(t.len()),
            ChunkRows::Spliced { .. } => {
                let (mut c0, mut most) = (0usize, 0usize);
                while c0 < self.len() {
                    let c1 = self.chunk_end(c0);
                    most = most.max(c1 - c0);
                    c0 = c1;
                }
                most
            }
        }
    }

    /// Absolute last key position per row of chunk `c0..c1`, when a bidirectional span is in it.
    fn key_ends(&self, pos0: usize, c0: usize, c1: usize) -> Option<Vec<usize>> {
        match self {
            ChunkRows::Tokens(_) => None,
            ChunkRows::Spliced { layout, .. } => layout
                .touches(c0, c1)
                .then(|| (c0..c1).map(|i| pos0 + layout.last_key(i)).collect()),
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Bytes the last completed batched prefill on this thread held in its `BatchScratch`.
    static HELD_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Same thread count as the matmul paths: `min(available_parallelism, 16)`.
fn matmul_threads() -> usize {
    std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .clamp(1, 16)
}

/// Per-row buffer widths of one chunk: identical to [`ForwardScratch`]'s, so every per-row op
/// sees the same slice lengths as in `forward`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkDims {
    pub d: usize,
    /// `xb` width: `max(n_embd, q_dim)`.
    pub xbw: usize,
    pub q_dim: usize,
    pub n_kv: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub d_in: usize,
    pub conv_dim: usize,
    pub d_inner: usize,
    pub d_conv: usize,
    pub ssm_heads: usize,
}

impl ChunkDims {
    pub fn from_config(cfg: &ModelConfig) -> Self {
        let d = cfg.n_embd as usize;
        let q_dim = (cfg.n_head as usize)
            .saturating_mul(cfg.head_dim as usize)
            .max(d);
        let (d_in, conv_dim, d_inner, d_conv, ssm_heads) = match cfg.ssm {
            Some(s) => (
                s.d_in_proj() as usize,
                s.conv_dim() as usize,
                s.d_inner as usize,
                s.d_conv as usize,
                s.n_head.max(1) as usize,
            ),
            None => (0, 0, 0, 0, 0),
        };
        Self {
            d,
            xbw: d.max(q_dim),
            q_dim,
            n_kv: cfg.n_embd_kv().max(1) as usize,
            n_ff: (cfg.n_ff as usize).max(1),
            n_head: cfg.n_head.max(1) as usize,
            d_in,
            conv_dim,
            d_inner,
            d_conv,
            ssm_heads,
        }
    }

    /// Activation floats per prompt row (x, xb, xb2, q, k, v, hb, hb2, ssm zx / xbc / y).
    pub fn floats_per_row(&self) -> usize {
        self.d
            + self.xbw
            + 2 * self.q_dim
            + 2 * self.n_kv
            + 2 * self.n_ff
            + self.d_in
            + self.conv_dim
            + self.d_inner
    }

    /// Widest matmul input (`k`) a chunk quantizes.
    fn max_k(&self) -> usize {
        self.d.max(self.q_dim).max(self.n_ff).max(self.d_inner)
    }
}

/// Upper bound, in bytes, of the scratch one batched CPU prefill chunk of `rows` rows allocates
/// at context `n_ctx` with `n_threads` matmul threads: the per-row activations, the Q8
/// activation copies a `matmul_rows` call makes (one matmul at a time), the conv window, the
/// per-thread attention score rows (`n_head × n_ctx` f32 for one row per thread — scores are
/// never materialised for the whole chunk), and the per-job dequant tiles of the f32 matmul path.
/// Weights and the KV cache are not included (they exist with or without batching).
pub fn cpu_prefill_chunk_scratch_bytes(
    dims: &ChunkDims,
    rows: usize,
    n_ctx: usize,
    n_threads: usize,
) -> usize {
    let f = std::mem::size_of::<f32>();
    let acts = rows * dims.floats_per_row() * f;
    let norms = 2 * dims.max_k().max(dims.d_inner) * f + dims.ssm_heads * f;
    let window = (dims.d_conv.saturating_sub(1) + rows) * dims.conv_dim * f;
    // Exact size of the Q8_K or Q8_0 activation copy (the larger of the two) for the widest k.
    let q8 = crate::quant::matmul_rows_act_bytes(rows, dims.max_k());
    let slots = n_threads + 1;
    let attn = slots * (dims.n_head * n_ctx + dims.n_kv) * f;
    let tiles = n_threads * 16 * dims.max_k() * f;
    acts + norms + window + q8 + attn + tiles
}

/// Activation buffers for one chunk, `rows` rows each at the [`ChunkDims`] widths.
struct BatchScratch {
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    zx: Vec<f32>,
    xbc: Vec<f32>,
    y: Vec<f32>,
    ssm_tmp: Vec<f32>,
    conv_window: Vec<f32>,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    /// One attention workspace per pool thread (taken with `try_lock`).
    attn_work: Vec<Mutex<AttnWork>>,
}

impl BatchScratch {
    fn new(dims: &ChunkDims, rows: usize) -> Self {
        let z = |w: usize| vec![0.0f32; rows * w];
        let norm_cap = dims.d.max(dims.d_inner);
        Self {
            x: z(dims.d),
            xb: z(dims.xbw),
            xb2: z(dims.q_dim),
            q: z(dims.q_dim),
            k: z(dims.n_kv),
            v: z(dims.n_kv),
            hb: z(dims.n_ff),
            hb2: z(dims.n_ff),
            zx: z(dims.d_in),
            xbc: z(dims.conv_dim),
            y: z(dims.d_inner),
            ssm_tmp: vec![0.0; dims.ssm_heads],
            conv_window: Vec::new(),
            norm_w: vec![0.0; norm_cap],
            norm_b: vec![0.0; dims.d],
            attn_work: (0..matmul_threads() + 1)
                .map(|_| Mutex::new(AttnWork::default()))
                .collect(),
        }
    }

    /// Bytes currently held (tests compare against [`cpu_prefill_chunk_scratch_bytes`]).
    #[cfg(test)]
    fn held_bytes(&self) -> usize {
        let v = |b: &Vec<f32>| b.capacity() * 4;
        let attn: usize = self
            .attn_work
            .iter()
            .map(|m| {
                let w = m.lock().unwrap();
                (w.att.capacity() + w.kv_row.capacity()) * 4
            })
            .sum();
        v(&self.x)
            + v(&self.xb)
            + v(&self.xb2)
            + v(&self.q)
            + v(&self.k)
            + v(&self.v)
            + v(&self.hb)
            + v(&self.hb2)
            + v(&self.zx)
            + v(&self.xbc)
            + v(&self.y)
            + v(&self.ssm_tmp)
            + v(&self.conv_window)
            + v(&self.norm_w)
            + v(&self.norm_b)
            + attn
    }
}

/// Score row + f16 KV row for one attention worker.
#[derive(Default)]
struct AttnWork {
    att: Vec<f32>,
    kv_row: Vec<f32>,
}

/// First free per-thread workspace (there is one more than the pool can run at once).
fn lock_free_slot(work: &[Mutex<AttnWork>]) -> std::sync::MutexGuard<'_, AttnWork> {
    loop {
        for m in work {
            if let Ok(g) = m.try_lock() {
                return g;
            }
        }
        std::thread::yield_now();
    }
}

/// Output rows of the parallel attention.
#[derive(Clone, Copy)]
struct SyncF32(*mut f32);
// SAFETY: each job writes only its own rows; `parallel_items` joins before the borrow ends.
unsafe impl Send for SyncF32 {}
// SAFETY: as above.
unsafe impl Sync for SyncF32 {}

impl SyncF32 {
    /// # Safety
    /// Row `r` must be in bounds and written by this caller only.
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, r: usize, stride: usize, len: usize) -> &mut [f32] {
        std::slice::from_raw_parts_mut(self.0.add(r * stride), len)
    }
}

/// Attention geometry of one layer for a chunk.
struct AttnGeo {
    layer_idx: usize,
    p0: usize,
    /// Sliding window length when this layer is windowed.
    window: Option<usize>,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_kv: usize,
    att_scale: f32,
    softcap: f32,
    /// Score row stride (≥ the longest `att_len` in the chunk).
    att_stride: usize,
}

/// Causal attention for chunk row `r` (position `p0 + r`): exactly `layer::multi_head_attn`
/// (same score, softcap, softmax and value order), with the scores in a per-thread buffer.
/// Keep the two in sync; `attn_row_matches_multi_head_attn` checks them bit for bit.
fn attn_row(
    geo: &AttnGeo,
    cache: &KvCache,
    r: usize,
    q: &[f32],
    xb2: &mut [f32],
    w: &mut AttnWork,
) {
    // last == p0 + r < att_stride == p0 + rows, so the range check cannot fail here.
    let _ = attn_row_keys(geo, cache, r, geo.p0 + r, q, xb2, w);
}

/// [`attn_row`] reading keys up to position `last` (inclusive) instead of the row's own
/// position: `last > p0 + r` for a row inside a bidirectional span, whose later rows are in
/// the same chunk (so already in the cache and within `att_stride`). The window start still
/// comes from the row's own position. `last == p0 + r` is exactly [`attn_row`].
///
/// `pos <= last < att_stride` holds by construction: chunk edges never split a bidirectional
/// span, so the span's last row is in this chunk and `last <= p0 + rows - 1 < att_stride`. It is
/// checked in release builds too, and a violation returns an error instead of reading past
/// the written cache rows.
fn attn_row_keys(
    geo: &AttnGeo,
    cache: &KvCache,
    r: usize,
    last: usize,
    q: &[f32],
    xb2: &mut [f32],
    w: &mut AttnWork,
) -> Result<()> {
    let pos = geo.p0 + r;
    if last < pos || last >= geo.att_stride {
        return Err(CoreError::Other(format!(
            "embedding input: attention key range {pos}..={last} outside the chunk (stride {})",
            geo.att_stride
        )));
    }
    let (n_head, head_dim, stride) = (geo.n_head, geo.head_dim, geo.att_stride);
    let attn_start = match geo.window {
        Some(win) => pos.saturating_sub(win - 1),
        None => 0,
    };
    let q_dim = n_head * head_dim;
    xb2[..q_dim].fill(0.0);
    let kv_mul = n_head / geo.n_head_kv;
    let use_direct = cache.elem == KvElem::F32;
    let start = attn_start.min(pos);
    let att_len = last + 1 - start;
    if w.att.len() < n_head * stride {
        w.att.resize(n_head * stride, 0.0);
    }
    if !use_direct && w.kv_row.len() < geo.n_kv {
        w.kv_row.resize(geo.n_kv, 0.0);
    }
    let li = geo.layer_idx;

    for t in start..=last {
        let k: &[f32] = if use_direct {
            cache.k_at(li, t)
        } else {
            cache.copy_k_into(li, t, &mut w.kv_row);
            &w.kv_row
        };
        let ti = t - start;
        for h in 0..n_head {
            let h_kv = h / kv_mul;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let k_h = &k[h_kv * head_dim..(h_kv + 1) * head_dim];
            w.att[h * stride + ti] = dot_f32_fast(qh, k_h) * geo.att_scale;
        }
    }
    for h in 0..n_head {
        let att = &mut w.att[h * stride..h * stride + att_len];
        if geo.softcap > 0.0 {
            softcap_inplace(att, geo.softcap);
        }
        softmax_inplace(att);
    }
    for t in start..=last {
        let v: &[f32] = if use_direct {
            cache.v_at(li, t)
        } else {
            cache.copy_v_into(li, t, &mut w.kv_row);
            &w.kv_row
        };
        let ti = t - start;
        for h in 0..n_head {
            let h_kv = h / kv_mul;
            let a = w.att[h * stride + ti];
            let v_h = &v[h_kv * head_dim..(h_kv + 1) * head_dim];
            axpy_f32_fast(&mut xb2[h * head_dim..(h + 1) * head_dim], a, v_h);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "prefill_cpu_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "prefill_cpu_span_tests.rs"]
mod span_tests;
