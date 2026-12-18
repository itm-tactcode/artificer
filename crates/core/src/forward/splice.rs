//! Spliced prompts: token ids and precomputed embedding rows (an image encoder's output) in
//! one prefill.
//!
//! A [`SplicedPrompt`] is a list of [`PromptItem`]s plus a row-major `[rows × n_embd]` f32
//! buffer.
//! - `Token(id)` takes one position and is embedded from `token_embd` exactly as in
//!   [`LlamaModel::forward`] (Gemma √d scale included).
//! - `Embedding(span)` takes one position per row of `span.rows` and feeds those rows to the first
//!   layer as they are. They are already in the text model's embedding space (projector
//!   output), so no √d scale is applied; llama.cpp scales token embeddings only.
//!
//! **Positions.** One per token and one per embedding row, in item order (1-D RoPE positions;
//! M-RoPE models are out of scope). [`prompt_positions`] gives the count from the geometry
//! alone, so a caller can refuse an over-long prompt before running any encoder. The KV cache
//! holds one row per position; after a complete prefill `cache.len == pos0 + positions`.
//!
//! **Attention mask** ([`attention_allowed`]). Query `q` may read key `k` when `k <= q`
//! (causal), or when both lie in the same [`SpanAttention::Bidirectional`] span: every row of
//! one image sees every other row of that image. Text stays causal, a
//! [`SpanAttention::Causal`] span is causal inside, and spans are causal to each other. A
//! sliding window still bounds how far back a query reads (`q - k < window`); a key ahead of
//! the query inside its own span is never cut by the window.
//!
//! **Paths.** A prompt with no embedding item is a plain token prompt and runs through
//! [`LlamaModel::prefill_cancellable`] unchanged (bit-identical to today). Otherwise:
//! - The CPU batched prefill runs it, with chunk edges moved so a bidirectional span is never
//!   split; a span longer than a chunk gets a chunk of its own, up to
//!   [`MAX_BIDIRECTIONAL_SPAN`] rows. K/V of the whole chunk is written before attention, so
//!   a span row can read the span rows after it.
//! - A prompt with a bidirectional span always takes the batched path when the model supports
//!   it (even below [`super::CPU_PREFILL_MIN_BATCH`] or with the batched path switched off),
//!   because the row-by-row path cannot see ahead. Models that cannot batch (MoE, odd K/V
//!   widths) and hybrid (Mamba) models, whose scan is causal, refuse bidirectional spans.
//! - Causal-only prompts follow the usual dispatch: batched, or row by row through
//!   `forward` with embedding rows going through [`LlamaModel::forward_embedding`].
//! - Embedding input needs the CPU backend.
//!
//! **Stop.** Polled before every chunk and between layers (batched) or before every row (row by
//! row), as for token prompts. `Cancelled { processed }` counts whole chunks, in positions.

use std::ops::Range;

use crate::backend::{Backend, BackendKind};
use crate::error::{CoreError, Result};
use crate::kv::KvCache;
use crate::model::LlamaModel;
use crate::ops::scale_inplace;
use crate::quant::dequantize;
use crate::ssm::SsmCache;

use super::prefill::{PrefillCancel, PrefillStatus};
use super::prefill_cpu::{cpu_batched_prefill_supported, CPU_PREFILL_CHUNK, CPU_PREFILL_MIN_BATCH};
use super::ForwardScratch;

/// Id reported for every embedding position in a token list such as
/// `GenerateOutput.prompt_tokens` (so `usage` counts image positions). No vocabulary has
/// `u32::MAX` ids, so the forward pass refuses it as a token and it can never be confused
/// with a real id.
pub const IMAGE_PLACEHOLDER_ID: u32 = u32::MAX;

/// Longest bidirectional span (rows). Such a span runs as one chunk, so this bounds the chunk
/// scratch; one image is 64 (SmolVLM tile) to 256 (Gemma 3) rows.
pub const MAX_BIDIRECTIONAL_SPAN: usize = 1024;

/// Attention inside one embedding span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanAttention {
    /// Row `i` of the span reads rows `..=i` (like text).
    Causal,
    /// Every row of the span reads every row of the span (Gemma 3 images).
    Bidirectional,
}

/// Consecutive positions filled from rows `rows` of the prompt's embedding buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingSpan {
    pub rows: Range<usize>,
    pub attention: SpanAttention,
}

/// One prompt element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptItem {
    Token(u32),
    Embedding(EmbeddingSpan),
}

impl PromptItem {
    /// Positions this item takes: 1 for a token, one per row for a span.
    pub fn positions(&self) -> usize {
        match self {
            PromptItem::Token(_) => 1,
            PromptItem::Embedding(s) => s.rows.len(),
        }
    }
}

/// Items plus the row-major embedding buffer their spans index (`n_embd` floats per row).
#[derive(Debug, Clone, Copy)]
pub struct SplicedPrompt<'a> {
    pub items: &'a [PromptItem],
    pub embeddings: &'a [f32],
}

/// Positions the prompt takes, from the geometry alone (no embedding values needed).
pub fn prompt_positions(items: &[PromptItem]) -> usize {
    items
        .iter()
        .fold(0usize, |a, it| a.saturating_add(it.positions()))
}

/// The ids when every item is a token (`None` if there is an embedding span).
pub fn tokens_only(items: &[PromptItem]) -> Option<Vec<u32>> {
    items
        .iter()
        .map(|it| match it {
            PromptItem::Token(t) => Some(*t),
            PromptItem::Embedding(_) => None,
        })
        .collect()
}

/// One id per position: the token, or [`IMAGE_PLACEHOLDER_ID`] for every embedding row.
/// Allocates [`prompt_positions`] ids, so check the context bound first.
pub fn placeholder_tokens(items: &[PromptItem]) -> Vec<u32> {
    let mut out = Vec::with_capacity(prompt_positions(items));
    for it in items {
        match it {
            PromptItem::Token(t) => out.push(*t),
            PromptItem::Embedding(s) => {
                out.extend(std::iter::repeat_n(IMAGE_PLACEHOLDER_ID, s.rows.len()))
            }
        }
    }
    out
}

/// The mask rule (see the module docs): may the query at prompt position `query` read the key
/// at `key`? Positions are relative to the prompt start; `window` is a sliding-window length.
pub fn attention_allowed(
    items: &[PromptItem],
    query: usize,
    key: usize,
    window: Option<usize>,
) -> bool {
    SpanLayout::new(items).allowed(query, key, window)
}

/// Bidirectional spans of a prompt as relative position ranges (spans of one row are causal
/// anyway and are left out), sorted and disjoint.
#[derive(Debug, Clone, Default)]
pub(crate) struct SpanLayout {
    spans: Vec<Range<usize>>,
}

impl SpanLayout {
    pub(crate) fn new(items: &[PromptItem]) -> Self {
        let mut spans = Vec::new();
        let mut p = 0usize;
        for it in items {
            let n = it.positions();
            if let PromptItem::Embedding(s) = it {
                if s.attention == SpanAttention::Bidirectional && n > 1 {
                    spans.push(p..p.saturating_add(n));
                }
            }
            p = p.saturating_add(n);
        }
        Self { spans }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// The bidirectional span holding relative position `i`.
    fn span_of(&self, i: usize) -> Option<&Range<usize>> {
        let k = self.spans.partition_point(|s| s.end <= i);
        self.spans.get(k).filter(|s| s.start <= i)
    }

    /// Last key position (relative, inclusive) the query at `i` reads: `i`, or the end of its
    /// bidirectional span.
    pub(crate) fn last_key(&self, i: usize) -> usize {
        self.span_of(i).map_or(i, |s| s.end - 1)
    }

    pub(crate) fn allowed(&self, query: usize, key: usize, window: Option<usize>) -> bool {
        if let Some(w) = window {
            if key < query && query - key >= w {
                return false;
            }
        }
        key <= self.last_key(query)
    }

    /// End of the chunk starting at `c0` (never inside a span): `chunk` rows, cut short before
    /// a bidirectional span that would cross the edge, or stretched to the end of a span that
    /// starts at `c0` and is longer than `chunk`.
    pub(crate) fn chunk_end(&self, c0: usize, n: usize, chunk: usize) -> usize {
        let c1 = c0.saturating_add(chunk).min(n);
        match self.span_of(c1.saturating_sub(1)) {
            Some(s) if s.end > c1 => {
                if s.start > c0 {
                    s.start
                } else {
                    s.end.min(n)
                }
            }
            _ => c1,
        }
    }

    /// Whether any bidirectional span overlaps relative rows `c0..c1`.
    pub(crate) fn touches(&self, c0: usize, c1: usize) -> bool {
        self.spans.iter().any(|s| s.start < c1 && c0 < s.end)
    }
}

/// Where one prompt row comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpliceRow {
    Token(u32),
    /// Row index into the embedding buffer.
    Embedding(usize),
}

/// One entry per position, in order.
pub(crate) fn splice_rows(items: &[PromptItem]) -> Vec<SpliceRow> {
    let mut out = Vec::with_capacity(prompt_positions(items));
    for it in items {
        match it {
            PromptItem::Token(t) => out.push(SpliceRow::Token(*t)),
            PromptItem::Embedding(s) => out.extend(s.rows.clone().map(SpliceRow::Embedding)),
        }
    }
    out
}

impl LlamaModel {
    /// Checks a spliced prompt needs no embedding values for: not empty, fits the context at
    /// `pos0` ([`CoreError::ContextExceeded`]), token ids in the vocabulary, spans non-empty
    /// and inside `embedding_rows`, the CPU backend when there are spans, and bidirectional spans
    /// no longer than [`MAX_BIDIRECTIONAL_SPAN`] on a model that can run them. A caller runs this
    /// before encoding any image, so an over-long or unsupported prompt costs no encode.
    pub fn check_spliced_prompt(
        &self,
        items: &[PromptItem],
        embedding_rows: usize,
        pos0: usize,
        backend: &dyn Backend,
    ) -> Result<()> {
        let cfg = &self.config;
        let n = prompt_positions(items);
        if n == 0 {
            return Err(CoreError::Other("prefill: empty prompt".into()));
        }
        let n_ctx = cfg.n_ctx as usize;
        let need = pos0.saturating_add(n);
        if need > n_ctx {
            return Err(CoreError::ContextExceeded { need, max: n_ctx });
        }
        let mut has_span = false;
        let mut has_bidir = false;
        for it in items {
            match it {
                PromptItem::Token(t) => {
                    if *t as usize >= cfg.n_vocab as usize {
                        return Err(CoreError::Other(format!(
                            "token id {t} out of vocab {}",
                            cfg.n_vocab
                        )));
                    }
                }
                PromptItem::Embedding(s) => {
                    if s.rows.is_empty() {
                        return Err(CoreError::Other("embedding input: empty span".into()));
                    }
                    if s.rows.end > embedding_rows {
                        return Err(CoreError::Other(format!(
                            "embedding input: span rows end at {} but the buffer has {embedding_rows}",
                            s.rows.end
                        )));
                    }
                    has_span = true;
                    if s.attention == SpanAttention::Bidirectional && s.rows.len() > 1 {
                        if s.rows.len() > MAX_BIDIRECTIONAL_SPAN {
                            return Err(CoreError::Other(format!(
                                "embedding input: bidirectional span of {} rows exceeds {MAX_BIDIRECTIONAL_SPAN}",
                                s.rows.len()
                            )));
                        }
                        has_bidir = true;
                    }
                }
            }
        }
        if has_span && backend.kind() != BackendKind::Cpu {
            return Err(CoreError::Backend(
                "embedding input needs the CPU backend".into(),
            ));
        }
        if has_bidir {
            if cfg.architecture.is_hybrid() {
                return Err(CoreError::Other(
                    "embedding input: bidirectional spans are not supported on hybrid models"
                        .into(),
                ));
            }
            if !cpu_batched_prefill_supported(self) {
                return Err(CoreError::Other(
                    "embedding input: bidirectional spans need the batched CPU prefill, which this model cannot use".into(),
                ));
            }
        }
        Ok(())
    }

    /// The input embedding of token `token` into `out` (`n_embd` floats), exactly as
    /// [`LlamaModel::forward`] computes it (Gemma √d scale included).
    pub fn embed_token(&self, token: u32, out: &mut [f32]) -> Result<()> {
        let cfg = &self.config;
        let d = cfg.n_embd as usize;
        if token as usize >= cfg.n_vocab as usize {
            return Err(CoreError::Other(format!(
                "token id {token} out of vocab {}",
                cfg.n_vocab
            )));
        }
        if out.len() != d {
            return Err(CoreError::Shape(format!(
                "embed_token: output has {} floats, n_embd is {d}",
                out.len()
            )));
        }
        let data = self.tensor_bytes(&self.token_embd)?;
        dequantize(data, self.token_embd.ty, token as usize * d, d, out)?;
        if cfg.scale_embeddings {
            scale_inplace(out, (d as f32).sqrt());
        }
        Ok(())
    }

    /// Prefill a spliced prompt at positions `pos0 ..` (see the module docs), leaving the last
    /// position's logits in `scratch.logits` on [`PrefillStatus::Complete`]. A prompt with no
    /// embedding span is exactly [`LlamaModel::prefill_cancellable`].
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_spliced_cancellable(
        &self,
        prompt: SplicedPrompt<'_>,
        pos0: usize,
        cache: &mut KvCache,
        mut ssm: Option<&mut SsmCache>,
        scratch: &mut ForwardScratch,
        backend: &dyn Backend,
        mut cancel: PrefillCancel<'_>,
    ) -> Result<PrefillStatus> {
        if let Some(tokens) = tokens_only(prompt.items) {
            return self.prefill_cancellable(&tokens, pos0, cache, ssm, scratch, backend, cancel);
        }
        let d = self.config.n_embd as usize;
        if d == 0 || !prompt.embeddings.len().is_multiple_of(d) {
            return Err(CoreError::Shape(format!(
                "embedding input: buffer of {} floats is not a whole number of {d}-wide rows",
                prompt.embeddings.len()
            )));
        }
        self.check_spliced_prompt(prompt.items, prompt.embeddings.len() / d, pos0, backend)?;
        for it in prompt.items {
            if let PromptItem::Embedding(s) = it {
                let rows = &prompt.embeddings[s.rows.start * d..s.rows.end * d];
                if !rows.iter().all(|x| x.is_finite()) {
                    return Err(CoreError::Other("embedding input: non-finite value".into()));
                }
            }
        }
        if self.config.architecture.is_hybrid() && ssm.is_none() {
            return Err(CoreError::Other(
                "hybrid model requires SsmCache in forward".into(),
            ));
        }
        let rows = splice_rows(prompt.items);
        let layout = SpanLayout::new(prompt.items);
        let width_ok = cache.n_embd_kv == self.config.n_embd_kv() as usize;
        if !layout.is_empty() {
            if !width_ok {
                return Err(CoreError::Other(
                    "embedding input: bidirectional spans need the batched CPU prefill, which this cache cannot use".into(),
                ));
            }
            return self.prefill_batched_cpu_spliced(
                &rows,
                prompt.embeddings,
                &layout,
                pos0,
                cache,
                ssm,
                scratch,
                backend,
                cancel,
            );
        }
        if rows.len() >= CPU_PREFILL_MIN_BATCH && self.cpu_batched_prefill() && width_ok {
            return self.prefill_batched_cpu_spliced(
                &rows,
                prompt.embeddings,
                &layout,
                pos0,
                cache,
                ssm,
                scratch,
                backend,
                cancel,
            );
        }
        // Row by row (causal only), polled before every row like the token path.
        let last = rows.len() - 1;
        for (i, row) in rows.iter().enumerate() {
            if let Some(c) = cancel.as_mut() {
                if c() {
                    return Ok(PrefillStatus::Cancelled { processed: i });
                }
            }
            match *row {
                SpliceRow::Token(t) => {
                    self.forward(
                        t,
                        pos0 + i,
                        cache,
                        ssm.as_deref_mut(),
                        scratch,
                        i == last,
                        backend,
                    )?;
                }
                SpliceRow::Embedding(r) => {
                    self.forward_embedding(
                        &prompt.embeddings[r * d..(r + 1) * d],
                        pos0 + i,
                        cache,
                        ssm.as_deref_mut(),
                        scratch,
                        i == last,
                        backend,
                    )?;
                }
            }
        }
        Ok(PrefillStatus::Complete)
    }

    /// Cancel granularity of a spliced prefill: the chunk edges (relative positions, the last
    /// one equal to the prompt length) the batched path would use. Tests and callers that
    /// report progress use it; the row-by-row path has one edge per row.
    pub fn spliced_chunk_edges(&self, items: &[PromptItem]) -> Vec<usize> {
        let layout = SpanLayout::new(items);
        let n = prompt_positions(items);
        let mut edges = Vec::new();
        let mut c0 = 0usize;
        while c0 < n {
            c0 = layout.chunk_end(c0, n, CPU_PREFILL_CHUNK);
            edges.push(c0);
        }
        edges
    }
}

#[cfg(test)]
#[path = "splice_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "splice_notes_tests.rs"]
mod notes_tests;
