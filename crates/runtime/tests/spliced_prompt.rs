//! Vision V4 prefill splice through the engine, on tiny synthetic models (`gguf::synth`, no model
//! files): geometry-only context check before any encode, placeholder ids in `prompt_tokens`,
//! token-embedding spans reproducing the token run, Stop during encode and during prefill, and
//! no prefix reuse of image positions.

use artificer_core::{CoreError, ModelHandle};
use artificer_runtime::{
    placeholder_tokens, prompt_positions, BackendKind, EmbedStatus, EmbeddingSpan, Engine,
    EngineLoadOptions, FinishReason, GenerateConfig, PromptItem, RuntimeError, SpanAttention,
    SpanEmbedder, IMAGE_PLACEHOLDER_ID,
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

/// Hands out precomputed rows per span and counts calls; optionally reports a Stop on span
/// `stop_on` or polls the engine's check once per row.
struct Rows {
    spans: Vec<Vec<f32>>,
    calls: usize,
    stop_on: Option<usize>,
    poll_rows: bool,
}

impl Rows {
    fn new(spans: Vec<Vec<f32>>) -> Self {
        Self {
            spans,
            calls: 0,
            stop_on: None,
            poll_rows: false,
        }
    }
}

impl SpanEmbedder for Rows {
    fn embed(
        &mut self,
        span: usize,
        out: &mut [f32],
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> artificer_runtime::Result<EmbedStatus> {
        self.calls += 1;
        if self.stop_on == Some(span) {
            return Ok(EmbedStatus::Cancelled);
        }
        let src = &self.spans[span];
        assert_eq!(out.len(), src.len(), "span {span} size");
        if self.poll_rows {
            for (o, s) in out.chunks_mut(64).zip(src.chunks(64)) {
                if is_cancelled() {
                    return Ok(EmbedStatus::Cancelled);
                }
                o.copy_from_slice(s);
            }
        } else {
            out.copy_from_slice(src);
        }
        Ok(EmbedStatus::Complete)
    }
}

/// `toks` with runs (start, len) turned into spans of the tokens' own embeddings.
fn spliced(
    e: &Engine,
    toks: &[u32],
    runs: &[(usize, usize)],
    attention: SpanAttention,
) -> (Vec<PromptItem>, Rows) {
    let d = e.model().config.n_embd as usize;
    let mut items = Vec::new();
    let mut spans = Vec::new();
    let mut row = 0usize;
    let mut i = 0usize;
    while i < toks.len() {
        if let Some(&(s, n)) = runs.iter().find(|r| r.0 == i) {
            let mut rows = vec![0.0f32; n * d];
            for (k, &t) in toks[s..s + n].iter().enumerate() {
                e.model()
                    .embed_token(t, &mut rows[k * d..(k + 1) * d])
                    .unwrap();
            }
            spans.push(rows);
            items.push(PromptItem::Embedding(EmbeddingSpan {
                rows: row..row + n,
                attention,
            }));
            row += n;
            i += n;
        } else {
            items.push(PromptItem::Token(toks[i]));
            i += 1;
        }
    }
    (items, Rows::new(spans))
}

#[test]
fn context_length_exceeded_is_returned_before_any_encode() {
    let mut e = engine(256);
    let n_ctx = e.model().config.n_ctx as usize;
    assert_eq!(n_ctx, 256);
    for image in [n_ctx - 10, n_ctx, 100_000] {
        let mut items: Vec<_> = toks(10, 1).into_iter().map(PromptItem::Token).collect();
        items.push(PromptItem::Embedding(EmbeddingSpan {
            rows: 0..image,
            attention: SpanAttention::Bidirectional,
        }));
        let mut rows = Rows::new(Vec::new());
        let err = e
            .generate_spliced(&items, &mut rows, &greedy(4))
            .unwrap_err();
        match err {
            RuntimeError::Core(CoreError::ContextExceeded { need, max }) => {
                assert_eq!((need, max), (10 + image, n_ctx));
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(rows.calls, 0, "no encode for an over-long prompt");
    }
    // Other geometry errors are also caught before any encode.
    let items = vec![
        PromptItem::Token(5),
        PromptItem::Embedding(EmbeddingSpan {
            rows: 1..4,
            attention: SpanAttention::Causal,
        }),
    ];
    let mut rows = Rows::new(vec![vec![0.0; 3 * 64]]);
    assert!(e.generate_spliced(&items, &mut rows, &greedy(4)).is_err());
    let items = vec![
        PromptItem::Token(500),
        PromptItem::Embedding(EmbeddingSpan {
            rows: 0..3,
            attention: SpanAttention::Causal,
        }),
    ];
    assert!(e.generate_spliced(&items, &mut rows, &greedy(4)).is_err());
    assert_eq!(rows.calls, 0);
}

#[test]
fn token_only_items_are_generate_tokens() {
    let mut e = engine(256);
    let t = toks(30, 2);
    let want = e.generate_tokens(&t, &greedy(8)).unwrap();
    let items: Vec<_> = t.iter().map(|&x| PromptItem::Token(x)).collect();
    let mut rows = Rows::new(Vec::new());
    let got = e.generate_spliced(&items, &mut rows, &greedy(8)).unwrap();
    assert_eq!(got.completion_tokens, want.completion_tokens);
    assert_eq!(got.prompt_tokens, t);
    assert_eq!(rows.calls, 0);
}

#[test]
fn image_positions_are_placeholders_and_token_embedding_spans_match_the_token_run() {
    for (n, runs) in [
        (40usize, vec![(5usize, 9usize)]),
        (150, vec![(0, 20), (60, 10), (100, 49)]),
        (90, vec![(10, 70), (85, 5)]),
    ] {
        let mut e = engine(256);
        let t = toks(n, 3 + n as u32);
        let want = e.generate_tokens(&t, &greedy(10)).unwrap();
        let (items, mut rows) = spliced(&e, &t, &runs, SpanAttention::Causal);
        let got = e.generate_spliced(&items, &mut rows, &greedy(10)).unwrap();
        assert_eq!(rows.calls, runs.len());
        assert_eq!(got.completion_tokens, want.completion_tokens, "{runs:?}");
        assert_eq!(got.finish_reason, want.finish_reason);
        // One id per position; images as placeholders, so usage counts them.
        assert_eq!(got.prompt_tokens.len(), n);
        assert_eq!(got.prompt_tokens, placeholder_tokens(&items));
        assert_eq!(prompt_positions(&items), n);
        for (i, &id) in got.prompt_tokens.iter().enumerate() {
            let in_img = runs.iter().any(|&(s, l)| (s..s + l).contains(&i));
            assert_eq!(id == IMAGE_PLACEHOLDER_ID, in_img, "pos {i}");
            if !in_img {
                assert_eq!(id, t[i]);
            }
        }
        assert_eq!(got.timings.prefill_tokens, n);
        assert_eq!(got.reused_prompt_tokens, 0);
    }
}

#[test]
fn bidirectional_images_generate_deterministically() {
    let mut e = engine(256);
    let t = toks(120, 4);
    let (items, mut rows) = spliced(&e, &t, &[(10, 64), (90, 20)], SpanAttention::Bidirectional);
    let a = e.generate_spliced(&items, &mut rows, &greedy(6)).unwrap();
    let b = e.generate_spliced(&items, &mut rows, &greedy(6)).unwrap();
    assert_eq!(a.completion_tokens.len(), 6);
    assert_eq!(a.completion_tokens, b.completion_tokens);
    assert_eq!(a.prompt_tokens.len(), 120);
}

#[test]
fn stop_during_encode() {
    let mut e = engine(256);
    let t = toks(100, 5);
    let reference = e.generate_tokens(&t, &greedy(6)).unwrap();
    let (items, mut rows) = spliced(&e, &t, &[(10, 30), (60, 20)], SpanAttention::Causal);
    // The embedder reports a Stop on the second image.
    rows.stop_on = Some(1);
    let out = e.generate_spliced(&items, &mut rows, &greedy(6)).unwrap();
    assert_eq!(out.finish_reason, FinishReason::Cancelled);
    assert!(out.completion_tokens.is_empty());
    assert_eq!(out.timings.prefill_tokens, 0);
    assert_eq!(rows.calls, 2);
    // The engine's check fires inside the first image's encode (the embedder polls per row).
    rows.stop_on = None;
    rows.poll_rows = true;
    rows.calls = 0;
    let mut polls = 0usize;
    let out = e
        .generate_spliced_cancellable(
            &items,
            &mut rows,
            &greedy(6),
            |_| {},
            || {
                polls += 1;
                polls >= 5
            },
        )
        .unwrap();
    assert_eq!(out.finish_reason, FinishReason::Cancelled);
    assert_eq!(rows.calls, 1);
    assert_eq!(polls, 5);
    // The engine is reusable afterwards.
    let again = e.generate_tokens(&t, &greedy(6)).unwrap();
    assert_eq!(again.completion_tokens, reference.completion_tokens);
}

#[test]
fn stop_during_spliced_prefill() {
    let mut e = engine(256);
    let t = toks(170, 6);
    let reference = e.generate_tokens(&t, &greedy(6)).unwrap();
    let (items, mut rows) = spliced(&e, &t, &[(50, 100)], SpanAttention::Bidirectional);
    let edges = e.model().spliced_chunk_edges(&items);
    assert_eq!(edges, vec![50, 150, 170]);
    let l = e.model().layers.len();
    // One poll before the image encode, then prefill polls (n_layer per chunk).
    for (stop_at, processed) in [(2usize, 0usize), (2 + l, 50), (2 + 2 * l, 150)] {
        let mut polls = 0usize;
        let out = e
            .generate_spliced_cancellable(
                &items,
                &mut rows,
                &greedy(6),
                |_| {},
                || {
                    polls += 1;
                    polls >= stop_at
                },
            )
            .unwrap();
        assert_eq!(
            out.finish_reason,
            FinishReason::Cancelled,
            "stop at {stop_at}"
        );
        assert!(out.completion_tokens.is_empty());
        assert_eq!(out.timings.prefill_tokens, processed, "stop at {stop_at}");
        assert_eq!(polls, stop_at);
    }
    let again = e.generate_tokens(&t, &greedy(6)).unwrap();
    assert_eq!(again.completion_tokens, reference.completion_tokens);
}

#[test]
fn image_positions_are_never_reused() {
    let mut e = engine(256);
    e.set_prefix_reuse(true);
    let t = toks(80, 7);
    let (items, mut rows) = spliced(&e, &t, &[(10, 20)], SpanAttention::Causal);
    let first = e.generate_spliced(&items, &mut rows, &greedy(4)).unwrap();
    assert_eq!(first.reused_prompt_tokens, 0);
    assert!(
        e.cached_tokens().is_empty(),
        "no token log after an image prompt"
    );
    // The same prompt again re-encodes and prefills cold.
    let second = e.generate_spliced(&items, &mut rows, &greedy(4)).unwrap();
    assert_eq!(second.reused_prompt_tokens, 0);
    assert_eq!(second.completion_tokens, first.completion_tokens);
    assert_eq!(rows.calls, 2);
    // A text prompt after it starts cold too, then reuse works as before.
    let a = e.generate_tokens(&t, &greedy(4)).unwrap();
    assert_eq!(a.reused_prompt_tokens, 0);
    let b = e.generate_tokens(&t, &greedy(4)).unwrap();
    assert!(b.reused_prompt_tokens > 0);
}
