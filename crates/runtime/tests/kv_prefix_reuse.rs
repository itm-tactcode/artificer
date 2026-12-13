//! KV-prefix reuse across generations, on small synthetic in-memory models (no model files,
//! so these run in every CI job).
//!
//! An engine with reuse on is compared against an engine with reuse off (the cold path,
//! today's behavior) loaded from the same bytes: greedy completion tokens, text and finish
//! reason must match for full hits (the next turn extends the token log), partial hits
//! (an edited earlier turn), misses, identical re-sends, thinking on/off suffixes, history
//! resent with thinking stripped, a summarizer-style prompt between turns, cancels, and
//! prompts at the context edge. Also checked: the reuse counters, the off switch, and the
//! hybrid (Mamba-2) strict-extension rule.

use std::cell::Cell;

use artificer_core::ModelHandle;
use artificer_runtime::{
    plan_prefix_reuse, prefix_reuse_allowed, BackendKind, Engine, EngineLoadOptions, FinishReason,
    GenerateConfig, GenerateOutput, PrefixReuseStats,
};
use gguf::{
    align_offset, GgufModel, MetadataArray, MetadataValue, TensorType, ValueType,
    DEFAULT_ALIGNMENT, GGUF_MAGIC,
};

// ---------------------------------------------------------------------------
// Synthetic GGUF (Q8_0 matrices, F32 vectors)
// ---------------------------------------------------------------------------

const N_VOCAB: usize = 320;
const N_CTX: u32 = 200;
const D: u64 = 256;

struct Tensor {
    name: String,
    shape: Vec<u64>,
    ty: TensorType,
    data: Vec<u8>,
}

fn w_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn w_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn w_str(b: &mut Vec<u8>, s: &str) {
    w_u64(b, s.len() as u64);
    b.extend_from_slice(s.as_bytes());
}
fn w_val(b: &mut Vec<u8>, v: &MetadataValue) {
    match v {
        MetadataValue::String(s) => w_str(b, s),
        MetadataValue::U32(x) => w_u32(b, *x),
        MetadataValue::F32(f) => w_u32(b, f.to_bits()),
        MetadataValue::Array(a) => {
            w_u32(b, a.element_type as u32);
            w_u64(b, a.values.len() as u64);
            for el in &a.values {
                w_val(b, el);
            }
        }
        _ => panic!("test writer: unsupported value"),
    }
}

fn gguf_bytes(kvs: &[(String, MetadataValue)], tensors: &[Tensor]) -> Vec<u8> {
    let al = DEFAULT_ALIGNMENT;
    let mut b = Vec::new();
    w_u32(&mut b, GGUF_MAGIC);
    w_u32(&mut b, 3);
    w_u64(&mut b, tensors.len() as u64);
    w_u64(&mut b, kvs.len() as u64);
    for (k, v) in kvs {
        w_str(&mut b, k);
        w_u32(&mut b, v.value_type() as u32);
        w_val(&mut b, v);
    }
    let mut off = 0u64;
    let mut offs = Vec::new();
    for t in tensors {
        off = align_offset(off, al);
        offs.push(off);
        w_str(&mut b, &t.name);
        w_u32(&mut b, t.shape.len() as u32);
        for &d in &t.shape {
            w_u64(&mut b, d);
        }
        w_u32(&mut b, t.ty as u32);
        w_u64(&mut b, off);
        let n: u64 = t.shape.iter().product();
        assert_eq!(
            t.ty.nbytes_for_elements(n).unwrap() as usize,
            t.data.len(),
            "{}",
            t.name
        );
        off += t.data.len() as u64;
    }
    while !(b.len() as u64).is_multiple_of(al) {
        b.push(0);
    }
    let base = b.len();
    for (t, &o) in tensors.iter().zip(&offs) {
        while (b.len() - base) < o as usize {
            b.push(0);
        }
        b.extend_from_slice(&t.data);
    }
    b
}

/// Deterministic LCG in [-0.5, 0.5).
struct Lcg(u32);
impl Lcg {
    fn next_u8(&mut self) -> u8 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 24) as u8
    }
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        ((self.0 >> 8) & 0xFFFF) as f32 / 65536.0 - 0.5
    }
}

/// f16 bits of 0.004 (the Q8_0 block scale), little endian.
const Q8_0_SCALE: [u8; 2] = [0x19, 0x1C];

fn data(ty: TensorType, n: usize, seed: u32, scale: f32, offset: f32) -> Vec<u8> {
    let mut r = Lcg(seed.wrapping_mul(2654435761).wrapping_add(7));
    match ty {
        TensorType::F32 => (0..n)
            .flat_map(|_| (r.f() * scale + offset).to_le_bytes())
            .collect(),
        TensorType::Q8_0 => {
            let bs = ty.block_size() as usize;
            let ts = ty.type_size() as usize;
            assert_eq!(n % bs, 0, "Q8_0 n={n}");
            let nb = n / bs;
            let mut v: Vec<u8> = (0..nb * ts).map(|_| r.next_u8()).collect();
            for blk in v.chunks_mut(ts) {
                blk[..2].copy_from_slice(&Q8_0_SCALE);
            }
            v
        }
        _ => panic!("data: {ty:?}"),
    }
}

struct Spec {
    arch: &'static str,
    kvs: Vec<(String, MetadataValue)>,
    tensors: Vec<Tensor>,
    seed: u32,
}

impl Spec {
    fn new(arch: &'static str, seed: u32) -> Self {
        let mut s = Self {
            arch,
            kvs: Vec::new(),
            tensors: Vec::new(),
            seed,
        };
        s.kv("general.architecture", MetadataValue::String(arch.into()));
        s.kv(
            "tokenizer.ggml.model",
            MetadataValue::String("llama".into()),
        );
        let toks = (0..N_VOCAB)
            .map(|i| {
                MetadataValue::String(match i {
                    0 => "<unk>".into(),
                    1 => "<s>".into(),
                    2 => "</s>".into(),
                    _ => format!("t{i}"),
                })
            })
            .collect();
        s.kv(
            "tokenizer.ggml.tokens",
            MetadataValue::Array(MetadataArray {
                element_type: ValueType::String,
                values: toks,
            }),
        );
        s.akv("context_length", MetadataValue::U32(N_CTX));
        s.akv("embedding_length", MetadataValue::U32(D as u32));
        s.akv("attention.layer_norm_rms_epsilon", MetadataValue::F32(1e-5));
        s
    }
    fn kv(&mut self, k: &str, v: MetadataValue) {
        self.kvs.push((k.to_owned(), v));
    }
    fn akv(&mut self, k: &str, v: MetadataValue) {
        let key = format!("{}.{k}", self.arch);
        self.kvs.push((key, v));
    }
    fn t(&mut self, name: &str, shape: &[u64]) {
        self.ts(name, TensorType::Q8_0, shape, 1.0, 0.0);
    }
    fn ts(&mut self, name: &str, ty: TensorType, shape: &[u64], scale: f32, offset: f32) {
        self.seed = self.seed.wrapping_add(1);
        let n: u64 = shape.iter().product();
        self.tensors.push(Tensor {
            name: name.to_owned(),
            shape: shape.to_vec(),
            ty,
            data: data(ty, n as usize, self.seed, scale, offset),
        });
    }
    fn f32(&mut self, name: &str, shape: &[u64], scale: f32, offset: f32) {
        self.ts(name, TensorType::F32, shape, scale, offset);
    }
    /// Norm weight about 1.
    fn norm(&mut self, name: &str, n: u64) {
        self.f32(name, &[n], 0.2, 1.0);
    }
    fn bytes(&self) -> Vec<u8> {
        gguf_bytes(&self.kvs, &self.tensors)
    }
}

fn u32_arr(v: &[u32]) -> MetadataValue {
    MetadataValue::Array(MetadataArray {
        element_type: ValueType::U32,
        values: v.iter().map(|&x| MetadataValue::U32(x)).collect(),
    })
}

/// Pure attention: llama, 2 layers, GQA (4 query heads, 2 KV heads), SwiGLU.
fn llama_bytes() -> Vec<u8> {
    let mut s = Spec::new("llama", 11);
    s.akv("block_count", MetadataValue::U32(2));
    s.akv("feed_forward_length", MetadataValue::U32(512));
    s.akv("attention.head_count", MetadataValue::U32(4));
    s.akv("attention.head_count_kv", MetadataValue::U32(2));
    s.akv("rope.freq_base", MetadataValue::F32(10000.0));
    s.t("token_embd.weight", &[D, N_VOCAB as u64]);
    s.norm("output_norm.weight", D);
    s.t("output.weight", &[D, N_VOCAB as u64]);
    for i in 0..2 {
        s.norm(&format!("blk.{i}.attn_norm.weight"), D);
        s.t(&format!("blk.{i}.attn_q.weight"), &[D, 256]);
        s.t(&format!("blk.{i}.attn_k.weight"), &[D, 128]);
        s.t(&format!("blk.{i}.attn_v.weight"), &[D, 128]);
        s.t(&format!("blk.{i}.attn_output.weight"), &[256, D]);
        s.norm(&format!("blk.{i}.ffn_norm.weight"), D);
        s.t(&format!("blk.{i}.ffn_gate.weight"), &[D, 512]);
        s.t(&format!("blk.{i}.ffn_up.weight"), &[D, 512]);
        s.t(&format!("blk.{i}.ffn_down.weight"), &[512, D]);
    }
    s.bytes()
}

/// Hybrid: nemotron_h, [SSM, attention, FFN, SSM]; Mamba-2 with d_inner 320, 10 heads,
/// 2 groups, d_state 16, d_conv 4.
fn nemotron_h_bytes() -> Vec<u8> {
    let mut s = Spec::new("nemotron_h", 53);
    s.akv("block_count", MetadataValue::U32(4));
    s.akv("feed_forward_length", u32_arr(&[0, 0, 512, 0]));
    s.akv("attention.head_count", MetadataValue::U32(4));
    s.akv("attention.head_count_kv", u32_arr(&[0, 2, 0, 0]));
    s.akv("ssm.conv_kernel", MetadataValue::U32(4));
    s.akv("ssm.inner_size", MetadataValue::U32(320));
    s.akv("ssm.state_size", MetadataValue::U32(16));
    s.akv("ssm.time_step_rank", MetadataValue::U32(10));
    s.akv("ssm.group_count", MetadataValue::U32(2));
    s.t("token_embd.weight", &[D, N_VOCAB as u64]);
    s.norm("output_norm.weight", D);
    s.t("output.weight", &[D, N_VOCAB as u64]);
    for i in [0usize, 3] {
        s.norm(&format!("blk.{i}.attn_norm.weight"), D);
        s.t(&format!("blk.{i}.ssm_in.weight"), &[D, 714]);
        s.f32(&format!("blk.{i}.ssm_conv1d.weight"), &[4, 384], 1.0, 0.0);
        s.f32(&format!("blk.{i}.ssm_conv1d.bias"), &[384], 0.2, 0.0);
        s.f32(&format!("blk.{i}.ssm_dt.bias"), &[10], 2.0, -1.0);
        s.f32(&format!("blk.{i}.ssm_a"), &[1, 10], 4.0, -2.5);
        s.f32(&format!("blk.{i}.ssm_d"), &[1, 10], 1.0, 1.0);
        s.norm(&format!("blk.{i}.ssm_norm.weight"), 320);
        s.t(&format!("blk.{i}.ssm_out.weight"), &[320, D]);
    }
    s.norm("blk.1.attn_norm.weight", D);
    s.t("blk.1.attn_q.weight", &[D, 256]);
    s.t("blk.1.attn_k.weight", &[D, 128]);
    s.t("blk.1.attn_v.weight", &[D, 128]);
    s.t("blk.1.attn_output.weight", &[256, D]);
    s.norm("blk.2.attn_norm.weight", D);
    s.t("blk.2.ffn_up.weight", &[D, 512]);
    s.t("blk.2.ffn_down.weight", &[512, D]);
    s.bytes()
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn engine(bytes: &[u8], reuse: bool) -> Engine {
    let handle = ModelHandle::from_gguf(GgufModel::from_bytes(bytes.to_vec()).unwrap()).unwrap();
    let opts = EngineLoadOptions {
        auto_context: false,
        max_context: N_CTX,
        backend: BackendKind::Cpu,
        ..EngineLoadOptions::default()
    };
    let mut e = Engine::from_handle_with(handle, opts).unwrap();
    e.set_prefix_reuse(reuse);
    e
}

/// (name, hybrid, reuse-on engine, reuse-off engine) for both architectures.
fn pairs() -> Vec<(&'static str, bool, Engine, Engine)> {
    let l = llama_bytes();
    let h = nemotron_h_bytes();
    vec![
        ("llama", false, engine(&l, true), engine(&l, false)),
        ("nemotron_h", true, engine(&h, true), engine(&h, false)),
    ]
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

fn greedy_run(e: &mut Engine, prompt: &[u32], max_tokens: usize) -> GenerateOutput {
    e.generate_tokens(prompt, &greedy(max_tokens)).unwrap()
}

/// Ordinary (non-special) token ids.
fn prompt(n: usize, seed: u32) -> Vec<u32> {
    let mut r = Lcg(seed);
    (0..n)
        .map(|_| 3 + (r.next_u8() as u32 * 7 + r.next_u8() as u32) % (N_VOCAB as u32 - 3))
        .collect()
}

fn cat(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut v = a.to_vec();
    v.extend_from_slice(b);
    v
}

fn assert_parity(label: &str, got: &GenerateOutput, want: &GenerateOutput) {
    assert_eq!(got.prompt_tokens, want.prompt_tokens, "{label}: prompt");
    assert_eq!(
        got.completion_tokens, want.completion_tokens,
        "{label}: greedy tokens"
    );
    assert_eq!(got.text, want.text, "{label}: text");
    assert_eq!(got.finish_reason, want.finish_reason, "{label}: finish");
    assert_eq!(want.reused_prompt_tokens, 0, "{label}: cold side reused");
}

/// Reuse-on turn vs the same prompt on the cold engine; returns the reuse-on output.
fn turn(label: &str, on: &mut Engine, off: &mut Engine, p: &[u32], max: usize) -> GenerateOutput {
    let got = greedy_run(on, p, max);
    let want = greedy_run(off, p, max);
    assert_parity(label, &got, &want);
    assert_eq!(
        got.timings.prefill_tokens,
        p.len() - got.reused_prompt_tokens,
        "{label}: prefill_tokens counts only the non-reused rest"
    );
    got
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Full hit: turn N+1 extends turn N's log (prompt + forwarded reply tokens).
#[test]
fn extension_reuses_the_whole_log_and_matches_cold() {
    for (name, _hybrid, mut on, mut off) in pairs() {
        let t1 = prompt(40, 1);
        let o1 = turn(name, &mut on, &mut off, &t1, 6);
        assert_eq!(o1.reused_prompt_tokens, 0, "{name}: first turn is cold");
        let log = on.cached_tokens().to_vec();
        assert!(log.starts_with(&t1), "{name}: log starts with the prompt");
        assert!(log.len() >= t1.len(), "{name}");
        assert!(
            log.len() <= t1.len() + o1.completion_tokens.len(),
            "{name}: log holds only forwarded reply tokens"
        );
        let t2 = cat(&log, &prompt(20, 2));
        let o2 = turn(name, &mut on, &mut off, &t2, 6);
        assert_eq!(o2.reused_prompt_tokens, log.len(), "{name}: full hit");
        let st = on.prefix_reuse_stats();
        assert_eq!(st.hits, 1, "{name}");
        assert_eq!(st.reused_tokens_total, log.len() as u64, "{name}");
        assert_eq!(st.last_reused, log.len(), "{name}");
        // Third turn on top of the second.
        let log2 = on.cached_tokens().to_vec();
        assert!(log2.starts_with(&t2), "{name}");
        let t3 = cat(&log2, &prompt(7, 3));
        let o3 = turn(name, &mut on, &mut off, &t3, 6);
        assert_eq!(o3.reused_prompt_tokens, log2.len(), "{name}");
        assert_eq!(on.prefix_reuse_stats().hits, 2, "{name}");
    }
}

/// Partial hit (an earlier turn edited, then regenerate): attention models keep the common
/// prefix; the hybrid model starts cold (no partial SSM rollback).
#[test]
fn partial_hit_after_an_edit_matches_cold_and_hybrid_starts_cold() {
    for (name, hybrid, mut on, mut off) in pairs() {
        let t1 = prompt(60, 4);
        turn(name, &mut on, &mut off, &t1, 6);
        let before = on.prefix_reuse_stats();
        let mut t2 = t1.clone();
        t2[10] = if t2[10] == 5 { 6 } else { 5 };
        t2.extend_from_slice(&prompt(9, 5));
        let o2 = turn(name, &mut on, &mut off, &t2, 6);
        let after = on.prefix_reuse_stats();
        if hybrid {
            assert_eq!(o2.reused_prompt_tokens, 0, "{name}: divergence is cold");
            assert_eq!(after.hits, before.hits, "{name}");
            assert_eq!(after.misses, before.misses + 1, "{name}");
            assert_eq!(after.reused_tokens_total, before.reused_tokens_total);
        } else {
            assert_eq!(o2.reused_prompt_tokens, 10, "{name}: common prefix");
            assert_eq!(after.hits, before.hits + 1, "{name}");
        }
    }
}

/// Miss (a new chat): nothing in common, cold, counters except misses unchanged.
#[test]
fn miss_on_a_new_chat_is_cold() {
    for (name, _hybrid, mut on, mut off) in pairs() {
        let t1 = prompt(30, 6);
        turn(name, &mut on, &mut off, &t1, 4);
        let mut t2 = prompt(30, 7);
        t2[0] = if t1[0] == 5 { 6 } else { 5 };
        let before = on.prefix_reuse_stats();
        let o2 = turn(name, &mut on, &mut off, &t2, 4);
        assert_eq!(o2.reused_prompt_tokens, 0, "{name}");
        let after = on.prefix_reuse_stats();
        assert_eq!(after.hits, before.hits, "{name}");
        assert_eq!(after.reused_tokens_total, before.reused_tokens_total);
        assert_eq!(after.misses, before.misses + 1, "{name}");
        assert_eq!(after.last_reused, 0, "{name}");
    }
}

/// Identical re-send: the last prompt token is always re-evaluated (reuse capped at
/// len - 1) on attention models; the hybrid model starts cold.
#[test]
fn identical_resend_reevaluates_the_last_token() {
    for (name, hybrid, mut on, mut off) in pairs() {
        let t1 = prompt(33, 8);
        // Log longer than the prompt (prompt + reply).
        let o1 = turn(name, &mut on, &mut off, &t1, 5);
        let again = turn(name, &mut on, &mut off, &t1, 5);
        assert_eq!(again.completion_tokens, o1.completion_tokens, "{name}");
        let want = if hybrid { 0 } else { t1.len() - 1 };
        assert_eq!(
            again.reused_prompt_tokens, want,
            "{name}: log longer than prompt"
        );
        // Log exactly equal to the prompt (no reply tokens forwarded).
        let o0 = turn(name, &mut on, &mut off, &t1, 0);
        assert!(o0.completion_tokens.is_empty(), "{name}");
        assert_eq!(on.cached_tokens(), &t1[..], "{name}: log is the prompt");
        let again = turn(name, &mut on, &mut off, &t1, 5);
        assert_eq!(again.completion_tokens, o1.completion_tokens, "{name}");
        assert_eq!(
            again.reused_prompt_tokens, want,
            "{name}: log equals prompt"
        );
    }
}

/// Per-request thinking toggle: thinking off appends extra tokens after the rendered prompt
/// (the server's think-off suffix). Switching it between requests on the same history must
/// never reuse the stale suffix.
#[test]
fn thinking_toggle_between_requests_matches_cold() {
    for (name, hybrid, mut on, mut off) in pairs() {
        let base = prompt(30, 9);
        let think_off_suffix = [7u32, 8, 9];
        // Thinking off.
        turn(name, &mut on, &mut off, &cat(&base, &think_off_suffix), 5);
        // Same history, thinking on: the prompt is the base alone.
        let o = turn(name, &mut on, &mut off, &base, 5);
        let want = if hybrid { 0 } else { base.len() - 1 };
        assert_eq!(o.reused_prompt_tokens, want, "{name}: off -> on");
        // Back to thinking off.
        let log = on.cached_tokens().to_vec();
        let p = cat(&base, &think_off_suffix);
        let o = turn(name, &mut on, &mut off, &p, 5);
        assert_eq!(
            o.reused_prompt_tokens,
            plan_prefix_reuse(&log, &p, hybrid),
            "{name}: on -> off"
        );
        assert!(o.reused_prompt_tokens < p.len(), "{name}");
    }
}

/// The desktop resends the assistant answer with its thinking removed, so the history no
/// longer extends the log after the prompt; reuse stops at the divergence (attention) or is
/// cold (hybrid), and output still matches cold.
#[test]
fn history_resent_with_thinking_stripped_matches_cold() {
    for (name, hybrid, mut on, mut off) in pairs() {
        let t1 = prompt(40, 10);
        let o1 = turn(name, &mut on, &mut off, &t1, 8);
        let log = on.cached_tokens().to_vec();
        let reply = &o1.completion_tokens;
        let cut = reply.len().min(3);
        // "Thinking" = the first reply tokens; the resent answer drops them.
        let history = cat(&cat(&t1, &reply[cut..]), &prompt(12, 11));
        let o2 = turn(name, &mut on, &mut off, &history, 6);
        assert_eq!(
            o2.reused_prompt_tokens,
            plan_prefix_reuse(&log, &history, hybrid),
            "{name}"
        );
        if !hybrid {
            assert!(
                o2.reused_prompt_tokens >= t1.len(),
                "{name}: the prompt itself is kept"
            );
        }
    }
}

/// A summarizer-style call on the same engine between two chat turns: the log follows the
/// summarizer prompt, so the next chat turn cannot reuse the chat's old rows; an explicit
/// invalidation (what the server does after a summarizer pass) forces a cold start.
#[test]
fn summarizer_between_turns_never_reuses_stale_rows() {
    for (name, hybrid, mut on, mut off) in pairs() {
        let t1 = prompt(50, 12);
        turn(name, &mut on, &mut off, &t1, 6);
        let chat_log = on.cached_tokens().to_vec();
        // Summarizer pass: a different prompt on the same engine.
        let summary_prompt = prompt(45, 13);
        turn(name, &mut on, &mut off, &summary_prompt, 6);
        let log = on.cached_tokens().to_vec();
        assert!(
            log.starts_with(&summary_prompt),
            "{name}: log follows the cache"
        );
        let t2 = cat(&chat_log, &prompt(10, 14));
        let o2 = turn(name, &mut on, &mut off, &t2, 6);
        assert_eq!(
            o2.reused_prompt_tokens,
            plan_prefix_reuse(&log, &t2, hybrid),
            "{name}"
        );
        // Explicit invalidation.
        let before = on.prefix_reuse_stats();
        on.invalidate_prefix_cache();
        assert!(on.cached_tokens().is_empty(), "{name}");
        let t3 = cat(&t2, &prompt(5, 15));
        let o3 = turn(name, &mut on, &mut off, &t3, 6);
        assert_eq!(
            o3.reused_prompt_tokens, 0,
            "{name}: cold after invalidation"
        );
        assert_eq!(on.prefix_reuse_stats().hits, before.hits, "{name}");
    }
}

/// Prompts at and over the context edge.
#[test]
fn near_and_over_n_ctx() {
    let n_ctx = N_CTX as usize;
    for (name, _hybrid, mut on, mut off) in pairs() {
        let t1 = prompt(150, 16);
        turn(name, &mut on, &mut off, &t1, 6);
        let log = on.cached_tokens().to_vec();
        // Exactly n_ctx - 1 prompt tokens: the largest prompt allowed.
        let fill = n_ctx - 1 - log.len();
        let t2 = cat(&log, &prompt(fill, 17));
        assert_eq!(t2.len(), n_ctx - 1);
        let o2 = turn(name, &mut on, &mut off, &t2, 6);
        assert_eq!(o2.reused_prompt_tokens, log.len(), "{name}");
        let full = on.cached_tokens().to_vec();
        assert!(full.len() <= n_ctx, "{name}: log never passes n_ctx");
        // Over the edge: refused before the caches are touched, log kept as it was.
        let over = cat(&full, &prompt(5, 18));
        assert!(over.len() >= n_ctx);
        assert!(on.generate_tokens(&over, &greedy(4)).is_err(), "{name}");
        assert!(off.generate_tokens(&over, &greedy(4)).is_err(), "{name}");
        assert_eq!(on.cached_tokens(), &full[..], "{name}");
        // Back under the edge (a regenerate of turn 1) still matches cold.
        let o = turn(name, &mut on, &mut off, &t1, 6);
        assert!(o.reused_prompt_tokens < t1.len(), "{name}");
    }
}

/// Reuse is CPU only: the gate refuses CUDA, and a CPU engine with reuse on is active.
#[test]
fn cuda_backend_never_reuses() {
    assert!(!prefix_reuse_allowed(BackendKind::Cuda));
    let (_, _, on, off) = pairs().remove(0);
    assert_eq!(on.backend_kind(), BackendKind::Cpu);
    assert!(on.prefix_reuse_enabled() && on.prefix_reuse_active());
    assert!(!off.prefix_reuse_enabled() && !off.prefix_reuse_active());
}

/// Counters: a hit adds one hit and its kept positions; misses, cancels and invalidation
/// leave hits and reused positions alone.
#[test]
fn counter_moves_on_hits_only() {
    let (name, _, mut on, mut off) = pairs().remove(0);
    assert_eq!(on.prefix_reuse_stats(), PrefixReuseStats::default());
    let t1 = prompt(20, 19);
    turn(name, &mut on, &mut off, &t1, 4);
    let s0 = on.prefix_reuse_stats();
    assert_eq!((s0.hits, s0.misses, s0.reused_tokens_total), (0, 1, 0));
    let log = on.cached_tokens().to_vec();
    turn(name, &mut on, &mut off, &cat(&log, &[5, 6, 7, 8]), 4);
    let s1 = on.prefix_reuse_stats();
    assert_eq!(s1.hits, 1);
    assert_eq!(s1.reused_tokens_total, log.len() as u64);
    on.invalidate_prefix_cache();
    let log = on.cached_tokens().to_vec();
    assert!(log.is_empty());
    turn(name, &mut on, &mut off, &t1, 4);
    let s2 = on.prefix_reuse_stats();
    assert_eq!(s2.hits, s1.hits);
    assert_eq!(s2.reused_tokens_total, s1.reused_tokens_total);
    assert_eq!(s2.last_reused, 0);
}

/// Off switch: reuse off is the cold path (no reuse, no counters, empty log), and turning it
/// off mid-chat drops the log.
#[test]
fn off_switch_disables_reuse() {
    for (name, _hybrid, mut on, mut off) in pairs() {
        let t1 = prompt(30, 20);
        turn(name, &mut on, &mut off, &t1, 5);
        assert!(
            off.cached_tokens().is_empty(),
            "{name}: reuse off keeps no log"
        );
        let log = on.cached_tokens().to_vec();
        assert!(!log.is_empty(), "{name}");
        on.set_prefix_reuse(false);
        assert!(on.cached_tokens().is_empty(), "{name}");
        let before = on.prefix_reuse_stats();
        let t2 = cat(&log, &prompt(8, 21));
        let o2 = turn(name, &mut on, &mut off, &t2, 5);
        assert_eq!(o2.reused_prompt_tokens, 0, "{name}");
        assert_eq!(o2.timings.prefill_tokens, t2.len(), "{name}");
        assert_eq!(
            on.prefix_reuse_stats(),
            PrefixReuseStats {
                last_reused: 0,
                ..before
            }
        );
        assert_eq!(
            off.prefix_reuse_stats(),
            PrefixReuseStats::default(),
            "{name}"
        );
        // Back on: starts from an empty log, so cold once, then hits again.
        on.set_prefix_reuse(true);
        let o3 = turn(name, &mut on, &mut off, &t2, 5);
        assert_eq!(o3.reused_prompt_tokens, 0, "{name}");
    }
}

/// Hybrid strict-extension rule: an extension reuses; a prefix of the log (truncation),
/// an identical re-send or any divergence resets both caches.
#[test]
fn hybrid_reuses_only_strict_extensions() {
    let (name, hybrid, mut on, mut off) = pairs().remove(1);
    assert!(hybrid);
    let t1 = prompt(70, 22);
    turn(name, &mut on, &mut off, &t1, 6);
    let log = on.cached_tokens().to_vec();
    let ext = cat(&log, &prompt(6, 23));
    assert_eq!(
        turn(name, &mut on, &mut off, &ext, 6).reused_prompt_tokens,
        log.len()
    );
    // Truncation: a strict prefix of the log.
    let o = turn(name, &mut on, &mut off, &ext[..ext.len() - 3], 6);
    assert_eq!(o.reused_prompt_tokens, 0, "truncation");
    // Divergence one token before the end of the log.
    let log = on.cached_tokens().to_vec();
    let mut div = log.clone();
    let last = div.len() - 1;
    div[last] = if div[last] == 5 { 6 } else { 5 };
    div.extend_from_slice(&prompt(4, 24));
    assert_eq!(
        turn(name, &mut on, &mut off, &div, 6).reused_prompt_tokens,
        0
    );
    // After all the resets an extension reuses again and still matches cold.
    let log = on.cached_tokens().to_vec();
    let ext = cat(&log, &prompt(3, 25));
    assert_eq!(
        turn(name, &mut on, &mut off, &ext, 6).reused_prompt_tokens,
        log.len()
    );
}

/// A Stop during prefill or decode leaves nothing to reuse: the next turn is cold and
/// matches the baseline.
#[test]
fn cancel_then_next_turn_is_cold() {
    for (name, _hybrid, mut on, mut off) in pairs() {
        let t1 = prompt(40, 26);
        turn(name, &mut on, &mut off, &t1, 5);
        let log = on.cached_tokens().to_vec();
        let t2 = cat(&log, &prompt(80, 27));
        // Stop before / during prefill.
        let out = on
            .generate_tokens_cancellable(&t2, &greedy(5), |_| {}, || true)
            .unwrap();
        assert_eq!(out.finish_reason, FinishReason::Cancelled, "{name}");
        assert!(
            on.cached_tokens().is_empty(),
            "{name}: cancel drops the log"
        );
        let o = turn(name, &mut on, &mut off, &t2, 5);
        assert_eq!(
            o.reused_prompt_tokens, 0,
            "{name}: cold after a prefill Stop"
        );
        // Stop during decode, after the first streamed piece.
        let log = on.cached_tokens().to_vec();
        let t3 = cat(&log, &prompt(6, 28));
        let fired = Cell::new(false);
        let out = on
            .generate_tokens_cancellable(&t3, &greedy(8), |_| fired.set(true), || fired.get())
            .unwrap();
        if out.finish_reason == FinishReason::Cancelled {
            assert!(
                on.cached_tokens().is_empty(),
                "{name}: decode Stop drops the log"
            );
            let o = turn(name, &mut on, &mut off, &t3, 8);
            assert_eq!(
                o.reused_prompt_tokens, 0,
                "{name}: cold after a decode Stop"
            );
        }
    }
}
