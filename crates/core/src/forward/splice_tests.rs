//! Spliced prompts (token ids plus embedding rows) on tiny synthetic llamas (`gguf::synth`, no
//! model files, so these run in every CI job).
//!
//! - The mask rule: causal text, bidirectional inside one span, causal across spans, windows.
//! - Chunk edges never split a bidirectional span.
//! - Token-only items are the token prefill, bit for bit.
//! - Embedding rows equal to the tokens' own embeddings (causal spans) reproduce the token
//!   prefill bit for bit (logits, every K/V row, `cache.len`) for 0..N spans, batched and row by
//!   row, f32 and f16 caches, with and without a prefix: the splice and the position accounting
//!   add nothing.
//! - Bidirectional spans: rows before a span are untouched, a span row sees the rows after it,
//!   spans do not see later spans, and the result does not depend on where chunks fall.
//! - Context is refused from geometry alone; Stop lands on chunk edges.

use super::*;
use crate::backend::CpuBackend;
use crate::kv::KvElem;
use gguf::synth::SynthModel;
use gguf::{GgufModel, TensorType};

fn synth(spec: SynthModel) -> LlamaModel {
    LlamaModel::from_gguf(GgufModel::from_bytes(spec.build().unwrap()).unwrap()).unwrap()
}

/// Tiny llama (n_embd 64, 4 heads, 2 KV heads, 2 layers, 160 tokens, n_ctx 256).
fn tiny() -> LlamaModel {
    synth(SynthModel {
        seed: 41,
        ..SynthModel::tiny()
    })
}

/// A second shape: head_dim 64, 3 layers, tied embeddings, mixed quants.
fn wider() -> LlamaModel {
    synth(SynthModel {
        n_layer: 3,
        tied_embeddings: true,
        matrix_type: TensorType::Q4_0,
        embd_type: TensorType::F16,
        seed: 43,
        ..SynthModel::with_shape(128, 2, 1)
    })
}

fn models() -> Vec<(&'static str, LlamaModel)> {
    vec![("tiny", tiny()), ("wider", wider())]
}

struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 >> 8
    }
    fn f(&mut self) -> f32 {
        (self.next() & 0xFFFF) as f32 / 65536.0 - 0.5
    }
}

fn toks(n: usize, seed: u32) -> Vec<u32> {
    let mut r = Lcg(seed);
    (0..n).map(|_| 3 + r.next() % 150).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn kv_row(c: &KvCache, layer: usize, t: usize, v: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; c.n_embd_kv];
    match (c.elem, v) {
        (KvElem::F32, false) => out.copy_from_slice(c.k_at(layer, t)),
        (KvElem::F32, true) => out.copy_from_slice(c.v_at(layer, t)),
        (KvElem::F16, false) => c.copy_k_into(layer, t, &mut out),
        (KvElem::F16, true) => c.copy_v_into(layer, t, &mut out),
    }
    out
}

struct Out {
    logits: Vec<f32>,
    cache: KvCache,
    polls: usize,
}

fn same(label: &str, a: &Out, b: &Out, positions: std::ops::Range<usize>) {
    assert_eq!(bits(&a.logits), bits(&b.logits), "{label}: logits");
    assert!(a.logits.iter().all(|x| x.is_finite()), "{label}: finite");
    assert_eq!(a.cache.len, b.cache.len, "{label}: cache.len");
    for l in 0..a.cache.n_layer {
        for t in positions.clone() {
            for v in [false, true] {
                assert_eq!(
                    bits(&kv_row(&a.cache, l, t, v)),
                    bits(&kv_row(&b.cache, l, t, v)),
                    "{label}: layer {l} pos {t} {}",
                    ["K", "V"][v as usize]
                );
            }
        }
    }
}

/// Token prefill of `prefix` then `toks` (counting check that never fires).
fn run_tokens(m: &LlamaModel, elem: KvElem, prefix: &[u32], toks: &[u32]) -> Out {
    let mut cache = KvCache::with_elem(&m.config, elem);
    let mut scratch = ForwardScratch::new(m);
    if !prefix.is_empty() {
        m.prefill(prefix, 0, &mut cache, None, &mut scratch, &CpuBackend)
            .unwrap();
    }
    let mut polls = 0usize;
    let mut check = || {
        polls += 1;
        false
    };
    let st = m
        .prefill_cancellable(
            toks,
            prefix.len(),
            &mut cache,
            None,
            &mut scratch,
            &CpuBackend,
            Some(&mut check),
        )
        .unwrap();
    assert_eq!(st, PrefillStatus::Complete);
    Out {
        logits: scratch.logits.clone(),
        cache,
        polls,
    }
}

/// Token prefill of `prefix` then the spliced prompt.
fn run_spliced(
    m: &LlamaModel,
    elem: KvElem,
    prefix: &[u32],
    items: &[PromptItem],
    emb: &[f32],
) -> Out {
    let mut cache = KvCache::with_elem(&m.config, elem);
    let mut scratch = ForwardScratch::new(m);
    if !prefix.is_empty() {
        m.prefill(prefix, 0, &mut cache, None, &mut scratch, &CpuBackend)
            .unwrap();
    }
    let mut polls = 0usize;
    let mut check = || {
        polls += 1;
        false
    };
    let st = m
        .prefill_spliced_cancellable(
            SplicedPrompt {
                items,
                embeddings: emb,
            },
            prefix.len(),
            &mut cache,
            None,
            &mut scratch,
            &CpuBackend,
            Some(&mut check),
        )
        .unwrap();
    assert_eq!(st, PrefillStatus::Complete);
    Out {
        logits: scratch.logits.clone(),
        cache,
        polls,
    }
}

/// Turn the token runs `runs` (start, len) of `toks` into embedding spans whose rows are
/// those tokens' own input embeddings.
fn as_spans(
    m: &LlamaModel,
    toks: &[u32],
    runs: &[(usize, usize)],
    attention: SpanAttention,
) -> (Vec<PromptItem>, Vec<f32>) {
    let d = m.config.n_embd as usize;
    let mut items = Vec::new();
    let mut emb = Vec::new();
    let mut i = 0usize;
    let mut runs = runs.iter().peekable();
    while i < toks.len() {
        if let Some(&&(s, n)) = runs.peek() {
            if s == i {
                let r0 = emb.len() / d;
                for &t in &toks[s..s + n] {
                    let mut row = vec![0.0f32; d];
                    m.embed_token(t, &mut row).unwrap();
                    emb.extend_from_slice(&row);
                }
                items.push(PromptItem::Embedding(EmbeddingSpan {
                    rows: r0..r0 + n,
                    attention,
                }));
                i += n;
                runs.next();
                continue;
            }
        }
        items.push(PromptItem::Token(toks[i]));
        i += 1;
    }
    (items, emb)
}

fn random_rows(m: &LlamaModel, n: usize, seed: u32) -> Vec<f32> {
    let mut r = Lcg(seed);
    (0..n * m.config.n_embd as usize).map(|_| r.f()).collect()
}

fn span(rows: std::ops::Range<usize>, attention: SpanAttention) -> PromptItem {
    PromptItem::Embedding(EmbeddingSpan { rows, attention })
}

use SpanAttention::{Bidirectional as Bi, Causal};

// ---------------------------------------------------------------------------
// Mask rule and chunk edges
// ---------------------------------------------------------------------------

#[test]
fn mask_rule_cases() {
    // text 0,1 | span A 2..6 (bi) | text 6 | span B 7..10 (bi) | span C 10..12 (causal) | text 12
    let items = vec![
        PromptItem::Token(5),
        PromptItem::Token(6),
        span(0..4, Bi),
        PromptItem::Token(7),
        span(4..7, Bi),
        span(7..9, Causal),
        PromptItem::Token(8),
    ];
    assert_eq!(prompt_positions(&items), 13);
    let span_of = |p: usize| match p {
        2..=5 => Some(0),
        7..=9 => Some(1),
        _ => None,
    };
    for q in 0..13 {
        for k in 0..13 {
            let want = k <= q || (span_of(q).is_some() && span_of(q) == span_of(k));
            assert_eq!(attention_allowed(&items, q, k, None), want, "q {q} k {k}");
        }
    }
    // Inside one image: all to all.
    assert!(attention_allowed(&items, 2, 5, None));
    assert!(attention_allowed(&items, 5, 2, None));
    // Text before an image does not see it; text after sees all of it.
    assert!(!attention_allowed(&items, 1, 2, None));
    assert!(attention_allowed(&items, 6, 5, None) && attention_allowed(&items, 6, 2, None));
    // The image does not see the text after it, nor a later image.
    assert!(!attention_allowed(&items, 5, 6, None));
    assert!(!attention_allowed(&items, 2, 7, None));
    assert!(attention_allowed(&items, 7, 5, None));
    // A causal span is causal inside.
    assert!(!attention_allowed(&items, 10, 11, None));
    assert!(attention_allowed(&items, 11, 10, None));
    // Window: cuts keys behind, never keys ahead inside the query's own span.
    assert!(!attention_allowed(&items, 5, 2, Some(2)));
    assert!(attention_allowed(&items, 5, 4, Some(2)));
    assert!(attention_allowed(&items, 2, 5, Some(2)));
    assert!(!attention_allowed(&items, 12, 9, Some(3)));
    assert!(attention_allowed(&items, 12, 10, Some(3)));

    // Text only, and a one-row bidirectional span: plain causal.
    let text: Vec<_> = (0..6).map(PromptItem::Token).collect();
    let one = [PromptItem::Token(3), span(0..1, Bi), PromptItem::Token(4)];
    for items in [&text[..], &one[..]] {
        let n = prompt_positions(items);
        for q in 0..n {
            for k in 0..n {
                assert_eq!(attention_allowed(items, q, k, None), k <= q);
            }
        }
    }
    // Two adjacent images stay separate.
    let adj = vec![span(0..3, Bi), span(3..6, Bi)];
    assert!(attention_allowed(&adj, 0, 2, None));
    assert!(!attention_allowed(&adj, 2, 3, None));
    assert!(attention_allowed(&adj, 3, 5, None) && attention_allowed(&adj, 5, 0, None));
}

#[test]
fn chunk_edges_never_split_a_bidirectional_span() {
    let m = tiny();
    let t = |n: usize| (0..n).map(|_| PromptItem::Token(9)).collect::<Vec<_>>();
    // 30 text, a 100-row image, 40 text.
    let mut items = t(30);
    items.push(span(0..100, Bi));
    items.extend(t(40));
    assert_eq!(m.spliced_chunk_edges(&items), vec![30, 130, 170]);
    // The same geometry with a causal span chunks like text.
    items[30] = span(0..100, Causal);
    assert_eq!(m.spliced_chunk_edges(&items), vec![64, 128, 170]);
    // A span ending exactly on a chunk edge is not moved.
    let mut items = t(60);
    items.push(span(0..4, Bi));
    items.extend(t(10));
    assert_eq!(m.spliced_chunk_edges(&items), vec![64, 74]);
    // Pseudo-random layouts: no edge falls strictly inside a bidirectional span.
    let mut r = Lcg(3);
    for _ in 0..200 {
        let mut items = Vec::new();
        let mut row = 0usize;
        let mut spans = Vec::new();
        let mut p = 0usize;
        while p < 240 {
            if r.next().is_multiple_of(3) {
                let n = 1 + (r.next() % 90) as usize;
                spans.push(p..p + n);
                items.push(span(row..row + n, Bi));
                row += n;
                p += n;
            } else {
                items.push(PromptItem::Token(4));
                p += 1;
            }
        }
        let edges = m.spliced_chunk_edges(&items);
        assert_eq!(*edges.last().unwrap(), p);
        for e in &edges {
            assert!(
                !spans.iter().any(|s| s.start < *e && *e < s.end),
                "{edges:?}"
            );
        }
        let mut prev = 0;
        for &e in &edges {
            assert!(e > prev && (e - prev <= CPU_PREFILL_CHUNK || spans.contains(&(prev..e))));
            prev = e;
        }
    }
}

#[test]
fn placeholder_ids_and_geometry() {
    let items = vec![
        PromptItem::Token(1),
        span(0..3, Bi),
        PromptItem::Token(7),
        span(3..5, Causal),
    ];
    assert_eq!(prompt_positions(&items), 7);
    assert_eq!(
        placeholder_tokens(&items),
        vec![
            1,
            IMAGE_PLACEHOLDER_ID,
            IMAGE_PLACEHOLDER_ID,
            IMAGE_PLACEHOLDER_ID,
            7,
            IMAGE_PLACEHOLDER_ID,
            IMAGE_PLACEHOLDER_ID
        ]
    );
    assert_eq!(tokens_only(&items), None);
    assert_eq!(
        tokens_only(&[PromptItem::Token(4), PromptItem::Token(5)]),
        Some(vec![4, 5])
    );
    // Geometry alone, however large: no buffer needed to count.
    let huge = vec![span(0..usize::MAX, Bi), PromptItem::Token(1)];
    assert_eq!(prompt_positions(&huge), usize::MAX);
}

// ---------------------------------------------------------------------------
// Bit identity with the token path
// ---------------------------------------------------------------------------

#[test]
fn token_only_items_are_the_token_prefill() {
    for (name, mut m) in models() {
        for batched in [true, false] {
            m.set_cpu_batched_prefill(batched);
            for (pre, n) in [(0usize, 3usize), (0, 64), (0, 150), (20, 90)] {
                let prefix = toks(pre, 7);
                let t = toks(n, 8 + n as u32);
                let items: Vec<_> = t.iter().map(|&x| PromptItem::Token(x)).collect();
                let want = run_tokens(&m, KvElem::F32, &prefix, &t);
                let got = run_spliced(&m, KvElem::F32, &prefix, &items, &[]);
                assert_eq!(got.polls, want.polls, "{name}");
                same(
                    &format!("{name} batched={batched} {pre}+{n}"),
                    &got,
                    &want,
                    0..pre + n,
                );
            }
        }
    }
}

#[test]
fn embedding_rows_equal_to_token_embeddings_reproduce_the_token_prefill() {
    // (prefix, prompt length, token runs turned into spans): 0..4 spans, spans across chunk
    // edges, a span first, a span last (logits from an embedding row), one-row spans.
    type Case = (usize, usize, &'static [(usize, usize)]);
    let cases: &[Case] = &[
        (0, 40, &[]),
        (0, 40, &[(5, 9)]),
        (0, 150, &[(0, 20), (60, 10), (100, 49)]),
        (0, 150, &[(3, 1), (50, 30), (90, 9), (120, 30)]),
        (17, 100, &[(10, 64)]),
        (0, 3, &[(1, 1)]),
        (5, 2, &[(0, 2)]),
    ];
    for (name, mut m) in models() {
        for elem in [KvElem::F32, KvElem::F16] {
            for batched in [true, false] {
                m.set_cpu_batched_prefill(batched);
                for (ci, &(pre, n, runs)) in cases.iter().enumerate() {
                    let prefix = toks(pre, 100 + ci as u32);
                    let t = toks(n, 200 + ci as u32);
                    let (items, emb) = as_spans(&m, &t, runs, Causal);
                    assert_eq!(prompt_positions(&items), n);
                    let want = run_tokens(&m, elem, &prefix, &t);
                    let got = run_spliced(&m, elem, &prefix, &items, &emb);
                    let label = format!("{name} {elem:?} batched={batched} case {ci}");
                    same(&label, &got, &want, 0..pre + n);
                    let polls = if batched && n >= CPU_PREFILL_MIN_BATCH {
                        m.spliced_chunk_edges(&items).len() * m.layers.len()
                    } else {
                        n
                    };
                    assert_eq!(got.polls, polls, "{label}: polls");
                }
            }
        }
    }
}

#[test]
fn kv_position_accounting_zero_to_n_images() {
    let mut m = tiny();
    m.set_cpu_batched_prefill(true);
    for n_img in 0..=4usize {
        // text(7) [image(9) text(5)] × n_img, then text(3)
        let mut t = toks(7, 300);
        let mut runs = Vec::new();
        for i in 0..n_img {
            runs.push((t.len(), 9));
            t.extend(toks(9, 310 + i as u32));
            t.extend(toks(5, 320 + i as u32));
        }
        t.extend(toks(3, 330));
        let (items, emb) = as_spans(&m, &t, &runs, Causal);
        let n = prompt_positions(&items);
        assert_eq!(n, 10 + n_img * 14);
        assert_eq!(placeholder_tokens(&items).len(), n);
        let mut want = run_tokens(&m, KvElem::F32, &[], &t);
        let mut got = run_spliced(&m, KvElem::F32, &[], &items, &emb);
        assert_eq!(got.cache.len, n, "{n_img} images: cache.len");
        same(&format!("{n_img} images"), &got, &want, 0..n);
        // The next decode step lands at position n on both.
        let mut s1 = ForwardScratch::new(&m);
        let mut s2 = ForwardScratch::new(&m);
        let a = m
            .forward(11, n, &mut want.cache, None, &mut s1, true, &CpuBackend)
            .unwrap()
            .unwrap()
            .to_vec();
        let b = m
            .forward(11, n, &mut got.cache, None, &mut s2, true, &CpuBackend)
            .unwrap()
            .unwrap()
            .to_vec();
        assert_eq!(bits(&a), bits(&b), "{n_img} images: decode after splice");
        assert_eq!(got.cache.len, n + 1);
    }
}

// ---------------------------------------------------------------------------
// Bidirectional spans
// ---------------------------------------------------------------------------

/// text(pre) image(len, random rows) text(post)
fn image_prompt(
    m: &LlamaModel,
    pre: usize,
    len: usize,
    post: usize,
    attention: SpanAttention,
    seed: u32,
) -> (Vec<PromptItem>, Vec<f32>) {
    let mut items: Vec<_> = toks(pre, seed).into_iter().map(PromptItem::Token).collect();
    items.push(span(0..len, attention));
    items.extend(toks(post, seed + 1).into_iter().map(PromptItem::Token));
    (items, random_rows(m, len, seed + 2))
}

#[test]
fn bidirectional_span_reads_ahead_inside_the_image_only() {
    let d = 64usize;
    for (pre, len, post) in [(5usize, 9usize, 4usize), (50, 100, 20), (0, 3, 0)] {
        let m = tiny();
        let label = format!("{pre}+{len}+{post}");
        let (items, emb) = image_prompt(&m, pre, len, post, Bi, 11);
        let mut emb2 = emb.clone();
        // Change the image's last row.
        for x in &mut emb2[(len - 1) * d..len * d] {
            *x = -*x + 0.25;
        }
        let a = run_spliced(&m, KvElem::F32, &[], &items, &emb);
        let b = run_spliced(&m, KvElem::F32, &[], &items, &emb2);
        // Text before the image is untouched.
        for l in 0..2 {
            for t in 0..pre {
                assert_eq!(
                    bits(&kv_row(&a.cache, l, t, false)),
                    bits(&kv_row(&b.cache, l, t, false))
                );
            }
        }
        // Layer 1 K of the image's first row sees the changed last row (layer 0 K/V come from
        // the row's own input only).
        assert_ne!(
            bits(&kv_row(&a.cache, 1, pre, false)),
            bits(&kv_row(&b.cache, 1, pre, false)),
            "{label}: bidirectional first row must read the last row"
        );
        assert_eq!(
            bits(&kv_row(&a.cache, 0, pre, false)),
            bits(&kv_row(&b.cache, 0, pre, false)),
            "{label}: layer 0"
        );
        // The same edit under causal attention does not reach the first row.
        let (citems, _) = image_prompt(&m, pre, len, post, Causal, 11);
        let ca = run_spliced(&m, KvElem::F32, &[], &citems, &emb);
        let cb = run_spliced(&m, KvElem::F32, &[], &citems, &emb2);
        assert_eq!(
            bits(&kv_row(&ca.cache, 1, pre, false)),
            bits(&kv_row(&cb.cache, 1, pre, false)),
            "{label}: causal"
        );
        // Bidirectional and causal differ inside the image (layer 1), agree before it.
        assert_ne!(
            bits(&kv_row(&a.cache, 1, pre, false)),
            bits(&kv_row(&ca.cache, 1, pre, false))
        );
        for t in 0..pre {
            assert_eq!(
                bits(&kv_row(&a.cache, 1, t, true)),
                bits(&kv_row(&ca.cache, 1, t, true))
            );
        }
        // The last image row reads the same keys either way (everything up to itself), so its
        // layer 1 K agrees.
        assert_eq!(
            bits(&kv_row(&a.cache, 1, pre + len - 1, false)),
            bits(&kv_row(&ca.cache, 1, pre + len - 1, false)),
            "{label}: last row"
        );
    }
}

#[test]
fn images_are_causal_to_each_other() {
    let m = tiny();
    let d = 64usize;
    // text(6) A(12, bi) text(3) B(10, bi) text(2)
    let mut items: Vec<_> = toks(6, 50).into_iter().map(PromptItem::Token).collect();
    items.push(span(0..12, Bi));
    items.extend(toks(3, 51).into_iter().map(PromptItem::Token));
    items.push(span(12..22, Bi));
    items.extend(toks(2, 52).into_iter().map(PromptItem::Token));
    let emb = random_rows(&m, 22, 53);
    let mut emb2 = emb.clone();
    for x in &mut emb2[12 * d..22 * d] {
        *x *= -1.5;
    }
    let a = run_spliced(&m, KvElem::F32, &[], &items, &emb);
    let b = run_spliced(&m, KvElem::F32, &[], &items, &emb2);
    // Image A and the text between: unchanged by image B.
    for l in 0..2 {
        for t in 0..21 {
            for v in [false, true] {
                assert_eq!(
                    bits(&kv_row(&a.cache, l, t, v)),
                    bits(&kv_row(&b.cache, l, t, v)),
                    "pos {t}"
                );
            }
        }
    }
    assert_ne!(bits(&a.logits), bits(&b.logits));
}

#[test]
fn bidirectional_result_does_not_depend_on_chunk_edges() {
    let mut m = tiny();
    m.set_cpu_batched_prefill(true);
    for (pre, len, post) in [(50usize, 100usize, 20usize), (10, 64, 70), (63, 2, 5)] {
        let (items, emb) = image_prompt(&m, pre, len, post, Bi, 70);
        let whole = run_spliced(&m, KvElem::F32, &[], &items, &emb);
        assert_eq!(whole.cache.len, pre + len + post);
        // Text prefix in one call, image + text in a second (other chunk alignment).
        let prefix: Vec<u32> = items[..pre]
            .iter()
            .map(|it| match it {
                PromptItem::Token(t) => *t,
                _ => unreachable!(),
            })
            .collect();
        let split = run_spliced(&m, KvElem::F32, &prefix, &items[pre..], &emb);
        same(
            &format!("{pre}+{len}+{post}"),
            &split,
            &whole,
            0..pre + len + post,
        );
        // Batched path switched off: a bidirectional span still runs batched, same bits.
        m.set_cpu_batched_prefill(false);
        let off = run_spliced(&m, KvElem::F32, &[], &items, &emb);
        same(
            &format!("{pre}+{len}+{post} off"),
            &off,
            &whole,
            0..pre + len + post,
        );
        m.set_cpu_batched_prefill(true);
    }
    // A prompt below the batching minimum that is only a 2-row image.
    let items = vec![span(0..2, Bi)];
    let emb = random_rows(&m, 2, 9);
    let out = run_spliced(&m, KvElem::F32, &[], &items, &emb);
    assert_eq!(out.cache.len, 2);
    assert_eq!(out.polls, m.layers.len());
}

// ---------------------------------------------------------------------------
// Context, refusals, Stop
// ---------------------------------------------------------------------------

#[test]
fn context_exceeded_from_geometry_before_any_embedding() {
    let m = tiny();
    let n_ctx = m.config.n_ctx as usize;
    // No embedding buffer at all: the context check comes first.
    let items = vec![PromptItem::Token(5), span(0..n_ctx, Bi)];
    match m.check_spliced_prompt(&items, 0, 0, &CpuBackend) {
        Err(CoreError::ContextExceeded { need, max }) => {
            assert_eq!((need, max), (n_ctx + 1, n_ctx));
        }
        other => panic!("{other:?}"),
    }
    let huge = vec![span(0..usize::MAX, Bi)];
    assert!(matches!(
        m.check_spliced_prompt(&huge, 0, 0, &CpuBackend),
        Err(CoreError::ContextExceeded { .. })
    ));
    // At pos0 > 0.
    let items = vec![span(0..10, Causal)];
    assert!(matches!(
        m.check_spliced_prompt(&items, 10, n_ctx - 9, &CpuBackend),
        Err(CoreError::ContextExceeded { need, .. }) if need == n_ctx + 1
    ));
    assert!(m
        .check_spliced_prompt(&items, 10, n_ctx - 10, &CpuBackend)
        .is_ok());
    // Through the prefill entry point, the cache is untouched.
    let mut cache = KvCache::new(&m.config);
    let mut scratch = ForwardScratch::new(&m);
    let emb = random_rows(&m, 10, 1);
    let err = m
        .prefill_spliced_cancellable(
            SplicedPrompt {
                items: &items,
                embeddings: &emb,
            },
            n_ctx - 5,
            &mut cache,
            None,
            &mut scratch,
            &CpuBackend,
            None,
        )
        .unwrap_err();
    assert!(matches!(err, CoreError::ContextExceeded { .. }));
    assert_eq!(cache.len, 0);
}

#[test]
fn bad_spliced_prompts_are_refused() {
    let m = tiny();
    let emb = random_rows(&m, 4, 2);
    let refuse = |items: &[PromptItem], emb: &[f32]| {
        let mut cache = KvCache::new(&m.config);
        let mut scratch = ForwardScratch::new(&m);
        m.prefill_spliced_cancellable(
            SplicedPrompt {
                items,
                embeddings: emb,
            },
            0,
            &mut cache,
            None,
            &mut scratch,
            &CpuBackend,
            None,
        )
        .unwrap_err()
        .to_string()
    };
    assert!(refuse(&[], &emb).contains("empty"));
    assert!(refuse(&[span(0..5, Causal)], &emb).contains("buffer has 4"));
    assert!(refuse(&[PromptItem::Token(1), span(2..2, Causal)], &emb).contains("empty span"));
    assert!(refuse(&[span(0..4, Causal)], &emb[..255]).contains("whole number"));
    assert!(refuse(&[PromptItem::Token(160), span(0..1, Causal)], &emb).contains("out of vocab"));
    assert!(refuse(&[PromptItem::Token(IMAGE_PLACEHOLDER_ID)], &emb).contains("out of vocab"));
    let mut nan = emb.clone();
    nan[70] = f32::NAN;
    assert!(refuse(&[span(0..4, Bi)], &nan).contains("non-finite"));
    let mut inf = emb.clone();
    inf[3] = f32::INFINITY;
    assert!(refuse(&[PromptItem::Token(3), span(0..1, Causal)], &inf).contains("non-finite"));
    // Rows outside the used spans may hold anything.
    assert!(m
        .check_spliced_prompt(&[span(1..4, Bi)], 4, 0, &CpuBackend)
        .is_ok());
    let long = synth(SynthModel {
        context_length: 4096,
        ..SynthModel::tiny()
    });
    let big = MAX_BIDIRECTIONAL_SPAN + 1;
    assert!(long
        .check_spliced_prompt(&[span(0..big, Causal)], big, 0, &CpuBackend)
        .is_ok());
    assert!(long
        .check_spliced_prompt(&[span(0..big, Bi)], big, 0, &CpuBackend)
        .unwrap_err()
        .to_string()
        .contains("exceeds"));
}

#[test]
fn stop_during_spliced_prefill_lands_on_chunk_edges() {
    let mut m = tiny();
    m.set_cpu_batched_prefill(true);
    let l = m.layers.len();
    // text(50) image(100, bi) text(20): chunks end at 50, 150, 170.
    let (items, emb) = image_prompt(&m, 50, 100, 20, Bi, 90);
    let edges = m.spliced_chunk_edges(&items);
    assert_eq!(edges, vec![50, 150, 170]);
    let want = run_spliced(&m, KvElem::F32, &[], &items, &emb);
    assert_eq!(want.polls, 3 * l);
    for stop_at in 1..=3 * l {
        let mut cache = KvCache::new(&m.config);
        let mut scratch = ForwardScratch::new(&m);
        let mut polls = 0usize;
        let mut check = || {
            polls += 1;
            polls >= stop_at
        };
        let st = m
            .prefill_spliced_cancellable(
                SplicedPrompt {
                    items: &items,
                    embeddings: &emb,
                },
                0,
                &mut cache,
                None,
                &mut scratch,
                &CpuBackend,
                Some(&mut check),
            )
            .unwrap();
        let done = (stop_at - 1) / l;
        let processed = if done == 0 { 0 } else { edges[done - 1] };
        assert_eq!(
            st,
            PrefillStatus::Cancelled { processed },
            "stop at {stop_at}"
        );
        assert_eq!(polls, stop_at);
        assert_eq!(cache.len, processed);
        // Reuse after clearing, as the runtime does.
        cache.clear();
        m.prefill_spliced_cancellable(
            SplicedPrompt {
                items: &items,
                embeddings: &emb,
            },
            0,
            &mut cache,
            None,
            &mut scratch,
            &CpuBackend,
            None,
        )
        .unwrap();
        assert_eq!(
            bits(&scratch.logits),
            bits(&want.logits),
            "reuse after stop {stop_at}"
        );
    }
    // Row by row (batched off, causal spans): one poll per row.
    m.set_cpu_batched_prefill(false);
    let (items, emb) = image_prompt(&m, 4, 6, 3, Causal, 91);
    for stop_at in [1usize, 5, 13] {
        let mut cache = KvCache::new(&m.config);
        let mut scratch = ForwardScratch::new(&m);
        let mut polls = 0usize;
        let mut check = || {
            polls += 1;
            polls >= stop_at
        };
        let st = m
            .prefill_spliced_cancellable(
                SplicedPrompt {
                    items: &items,
                    embeddings: &emb,
                },
                0,
                &mut cache,
                None,
                &mut scratch,
                &CpuBackend,
                Some(&mut check),
            )
            .unwrap();
        assert_eq!(
            st,
            PrefillStatus::Cancelled {
                processed: stop_at - 1
            }
        );
    }
}
