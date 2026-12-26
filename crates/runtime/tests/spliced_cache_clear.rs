//! Vision prompt splice: after an image prompt, a later text prompt must not reuse stale KV positions.
//!
//! The cache clear before a spliced prefill is the only guard here. The sequence is: a text
//! prompt (which leaves a token log and KV rows), then a shorter image prompt, then the same
//! text prompt again. Without the clear, the third call would reuse the first call's positions
//! under the image prompt's rows. With prefix reuse on, it must reuse nothing and match a cold
//! run.

use artificer_core::ModelHandle;
use artificer_runtime::{
    BackendKind, EmbedStatus, EmbeddingSpan, Engine, EngineLoadOptions, GenerateConfig, PromptItem,
    SpanAttention, SpanEmbedder,
};
use gguf::synth::SynthModel;
use gguf::GgufModel;

fn engine(max_context: u32) -> Engine {
    let spec = SynthModel {
        seed: 77,
        context_length: 512,
        ..SynthModel::tiny()
    };
    let handle =
        ModelHandle::from_gguf(GgufModel::from_bytes(spec.build().unwrap()).unwrap()).unwrap();
    let opts = EngineLoadOptions {
        auto_context: false,
        max_context,
        backend: BackendKind::Cpu,
        ..EngineLoadOptions::default()
    };
    Engine::from_handle_with(handle, opts).unwrap()
}

fn greedy(max_tokens: usize) -> GenerateConfig {
    GenerateConfig {
        max_tokens,
        temperature: 0.0,
        seed: Some(1),
        stop_on_eos: false,
        ..GenerateConfig::default()
    }
}

fn toks(n: usize, seed: u32) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            3 + (s >> 8) % 150
        })
        .collect()
}

/// Hands out precomputed rows per span.
struct Rows(Vec<Vec<f32>>);

impl SpanEmbedder for Rows {
    fn embed(
        &mut self,
        span: usize,
        out: &mut [f32],
        _is_cancelled: &mut dyn FnMut() -> bool,
    ) -> artificer_runtime::Result<EmbedStatus> {
        out.copy_from_slice(&self.0[span]);
        Ok(EmbedStatus::Complete)
    }
}

/// `toks` with the run (start, len) turned into one span of the tokens' own embeddings.
fn spliced(
    e: &Engine,
    toks: &[u32],
    run: (usize, usize),
    attention: SpanAttention,
) -> (Vec<PromptItem>, Rows) {
    let d = e.model().config.n_embd as usize;
    let (s, n) = run;
    let mut rows = vec![0.0f32; n * d];
    for (k, &t) in toks[s..s + n].iter().enumerate() {
        e.model()
            .embed_token(t, &mut rows[k * d..(k + 1) * d])
            .unwrap();
    }
    let mut items: Vec<PromptItem> = toks[..s].iter().map(|&t| PromptItem::Token(t)).collect();
    items.push(PromptItem::Embedding(EmbeddingSpan {
        rows: 0..n,
        attention,
    }));
    items.extend(toks[s + n..].iter().map(|&t| PromptItem::Token(t)));
    (items, Rows(vec![rows]))
}

#[test]
fn text_then_shorter_image_then_text_does_not_reuse_stale_kv() {
    let mut e = engine(256);
    e.set_prefix_reuse(true);
    let t = toks(80, 7);
    let cold = engine(256).generate_tokens(&t, &greedy(6)).unwrap();

    // 1. Text prompt: leaves the token log and its KV rows.
    let a = e.generate_tokens(&t, &greedy(6)).unwrap();
    assert_eq!(a.completion_tokens, cold.completion_tokens);
    assert!(!e.cached_tokens().is_empty());

    // 2. A shorter prompt with a bidirectional image span.
    let t2 = toks(40, 99);
    let (items, mut rows) = spliced(&e, &t2, (5, 20), SpanAttention::Bidirectional);
    let img = e.generate_spliced(&items, &mut rows, &greedy(4)).unwrap();
    assert_eq!(img.reused_prompt_tokens, 0);

    // 3. The same text prompt again: cold, and equal to the cold output.
    let b = e.generate_tokens(&t, &greedy(6)).unwrap();
    assert_eq!(
        b.reused_prompt_tokens, 0,
        "stale positions reused after an image prompt"
    );
    assert_eq!(
        b.completion_tokens, cold.completion_tokens,
        "output differs from the cold run"
    );
}
