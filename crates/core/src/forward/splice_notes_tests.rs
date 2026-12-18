//! Vision V4 review notes: embedding rows enter the model unscaled on Gemma-style models (N2),
//! and the spliced-prompt refusal branches (N3). Synthetic in-memory models only, so these run
//! in every CI job.

use gguf::synth::SynthModel;

use super::*;
use crate::backend::CpuBackend;
use crate::kv::KvElem;
use crate::quant::f32_to_f16;
use gguf::{
    align_offset, GgufModel, MetadataArray, MetadataValue, TensorType, ValueType,
    DEFAULT_ALIGNMENT, GGUF_MAGIC,
};
use TensorType as T;

// ---------------------------------------------------------------------------
// Synthetic GGUF
// ---------------------------------------------------------------------------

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
        MetadataValue::Bool(x) => b.push(u8::from(*x)),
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

/// Tensor data of `n` elements: random small floats, or random quant blocks with finite,
/// small f16 scales.
fn data(ty: TensorType, n: usize, seed: u32, scale: f32, offset: f32) -> Vec<u8> {
    let mut r = Lcg(seed.wrapping_mul(2654435761).wrapping_add(7));
    match ty {
        TensorType::F32 => (0..n)
            .flat_map(|_| (r.f() * scale + offset).to_le_bytes())
            .collect(),
        TensorType::F16 => (0..n)
            .flat_map(|_| f32_to_f16(r.f() * scale + offset).to_le_bytes())
            .collect(),
        TensorType::BF16 => (0..n)
            .flat_map(|_| (((r.f() * scale + offset).to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        _ => {
            let bs = ty.block_size() as usize;
            let ts = ty.type_size() as usize;
            assert_eq!(n % bs, 0, "{ty:?} n={n}");
            let nb = n / bs;
            let mut v: Vec<u8> = (0..nb * ts).map(|_| r.next_u8()).collect();
            let h = |x: f32| f32_to_f16(x).to_le_bytes();
            for b in 0..nb {
                let blk = &mut v[b * ts..(b + 1) * ts];
                match ty {
                    TensorType::Q8_0 => blk[..2].copy_from_slice(&h(0.004)),
                    TensorType::Q5_0 | TensorType::Q4_0 => blk[..2].copy_from_slice(&h(0.02)),
                    TensorType::Q4_K | TensorType::Q5_K => {
                        blk[..2].copy_from_slice(&h(0.002));
                        blk[2..4].copy_from_slice(&h(0.001));
                    }
                    TensorType::Q6_K => blk[ts - 2..].copy_from_slice(&h(0.0003)),
                    _ => panic!("data: {ty:?}"),
                }
            }
            v
        }
    }
}

struct Spec {
    arch: &'static str,
    kvs: Vec<(String, MetadataValue)>,
    tensors: Vec<Tensor>,
    seed: u32,
}

const N_VOCAB: usize = 320;
const N_CTX: u32 = 200;
const D: u64 = 256;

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
    /// Architecture-prefixed key.
    fn akv(&mut self, k: &str, v: MetadataValue) {
        let key = format!("{}.{k}", self.arch);
        self.kvs.push((key, v));
    }
    fn t(&mut self, name: &str, ty: TensorType, shape: &[u64]) {
        self.ts(name, ty, shape, 1.0, 0.0);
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
    /// Norm weight ≈ 1.
    fn norm(&mut self, name: &str, n: u64) {
        self.ts(name, TensorType::F32, &[n], 0.2, 1.0);
    }
    fn bytes(&self) -> Vec<u8> {
        gguf_bytes(&self.kvs, &self.tensors)
    }
    fn model(self) -> LlamaModel {
        LlamaModel::from_gguf(GgufModel::from_bytes(self.bytes()).unwrap()).unwrap()
    }
}

fn u32_arr(v: &[u32]) -> MetadataValue {
    MetadataValue::Array(MetadataArray {
        element_type: ValueType::U32,
        values: v.iter().map(|&x| MetadataValue::U32(x)).collect(),
    })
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

fn span(rows: std::ops::Range<usize>, attention: SpanAttention) -> PromptItem {
    PromptItem::Embedding(EmbeddingSpan { rows, attention })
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

struct Out {
    logits: Vec<f32>,
    cache: KvCache,
}

fn run_tokens(m: &LlamaModel, toks: &[u32]) -> Out {
    let mut cache = KvCache::new(&m.config);
    let mut scratch = ForwardScratch::new(m);
    m.prefill(toks, 0, &mut cache, None, &mut scratch, &CpuBackend)
        .unwrap();
    Out {
        logits: scratch.logits.clone(),
        cache,
    }
}

// ---------------------------------------------------------------------------
// N2: Gemma-style embedding scale
// ---------------------------------------------------------------------------

/// Tiny gemma2 from the synthetic model builder (llama tensor layout); gemma* scales token embeddings.
fn gemma() -> LlamaModel {
    let spec = SynthModel {
        arch: "gemma2".into(),
        seed: 61,
        ..SynthModel::tiny()
    };
    LlamaModel::from_gguf(GgufModel::from_bytes(spec.build().unwrap()).unwrap()).unwrap()
}

fn llama_tiny() -> LlamaModel {
    let spec = SynthModel {
        seed: 41,
        ..SynthModel::tiny()
    };
    LlamaModel::from_gguf(GgufModel::from_bytes(spec.build().unwrap()).unwrap()).unwrap()
}

fn run_spliced(m: &LlamaModel, items: &[PromptItem], emb: &[f32]) -> Out {
    let mut cache = KvCache::new(&m.config);
    let mut scratch = ForwardScratch::new(m);
    let st = m
        .prefill_spliced_cancellable(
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
        .unwrap();
    assert_eq!(st, PrefillStatus::Complete);
    Out {
        logits: scratch.logits.clone(),
        cache,
    }
}

fn same_out(label: &str, a: &Out, b: &Out, n: usize) {
    assert_eq!(bits(&a.logits), bits(&b.logits), "{label}: logits");
    assert_eq!(a.cache.len, b.cache.len, "{label}: cache.len");
    for l in 0..a.cache.n_layer {
        for t in 0..n {
            for v in [false, true] {
                assert_eq!(
                    bits(&kv_row(&a.cache, l, t, v)),
                    bits(&kv_row(&b.cache, l, t, v)),
                    "{label}: layer {l} pos {t}"
                );
            }
        }
    }
}

/// Raw (unscaled) token embedding: `embed_token` divided by the Gemma scale it applied.
fn raw_embedding(m: &LlamaModel, t: u32) -> Vec<f32> {
    let d = m.config.n_embd as usize;
    let mut row = vec![0.0f32; d];
    m.embed_token(t, &mut row).unwrap();
    if m.config.scale_embeddings {
        let s = (d as f32).sqrt();
        for x in &mut row {
            *x /= s;
        }
    }
    row
}

fn scaled(row: &[f32], d: usize) -> Vec<f32> {
    let s = (d as f32).sqrt();
    row.iter().map(|x| x * s).collect()
}

/// Items: tokens of `t[..]` with runs `runs` replaced by spans whose rows come from `rows_of`.
fn build(
    m: &LlamaModel,
    t: &[u32],
    runs: &[(usize, usize)],
    attention: SpanAttention,
    rows_of: &dyn Fn(&LlamaModel, u32) -> Vec<f32>,
) -> (Vec<PromptItem>, Vec<f32>) {
    let d = m.config.n_embd as usize;
    let mut items = Vec::new();
    let mut emb = Vec::new();
    let mut i = 0;
    while i < t.len() {
        if let Some(&(s, n)) = runs.iter().find(|r| r.0 == i) {
            let r0 = emb.len() / d;
            for &tok in &t[s..s + n] {
                emb.extend(rows_of(m, tok));
            }
            items.push(span(r0..r0 + n, attention));
            i += n;
        } else {
            items.push(PromptItem::Token(t[i]));
            i += 1;
        }
    }
    (items, emb)
}

fn unscaled_embed_token(m: &LlamaModel, t: u32) -> Vec<f32> {
    let mut row = vec![0.0f32; m.config.n_embd as usize];
    m.embed_token(t, &mut row).unwrap();
    row
}

/// N2: on a Gemma-style model (`scale_embeddings`), embedding rows enter layer 0 as they are,
/// while token rows keep the sqrt(d) scale.
///
/// - Spans holding the tokens' SCALED embeddings (raw x sqrt(d), what `embed_token` returns)
///   reproduce the token prefill bit for bit: batched, and for causal spans row by row. If the
///   code scaled embedding rows, these rows would be scaled twice and differ.
/// - Spans holding the tokens' UNSCALED (raw) embeddings differ from the token prefill at the
///   span's first row (layer 0 K/V depend on that row's input only).
#[test]
fn gemma_embedding_rows_enter_unscaled_and_token_rows_keep_the_scale() {
    let g = gemma();
    assert!(g.config.scale_embeddings, "gemma2 scales token embeddings");
    let d = g.config.n_embd as usize;
    let scaled_embedding = |m: &LlamaModel, t: u32| scaled(&raw_embedding(m, t), d);
    let t = toks(40, 5);
    let want = run_tokens(&g, &t);
    for attention in [SpanAttention::Causal, SpanAttention::Bidirectional] {
        for runs in [&[(6usize, 10usize)][..], &[(0, 5), (20, 20)][..]] {
            let label = format!("{attention:?} {runs:?}");
            let first = runs[0].0;
            let (items, scaled_rows) = build(&g, &t, runs, attention, &scaled_embedding);
            let (items_r, raw) = build(&g, &t, runs, attention, &raw_embedding);
            assert_eq!(items, items_r);
            let got = run_spliced(&g, &items, &scaled_rows);
            let got_r = run_spliced(&g, &items_r, &raw);
            if attention == SpanAttention::Causal {
                same_out(&format!("scaled rows {label}"), &got, &want, t.len());
                // Row by row (batched off): same.
                let mut g2 = gemma();
                g2.set_cpu_batched_prefill(false);
                let rb = run_spliced(&g2, &items, &scaled_rows);
                same_out(&format!("row by row {label}"), &rb, &want, t.len());
            }
            // Layer 0 K/V of the first span row: scaled rows match the token path, raw differ.
            for v in [false, true] {
                assert_eq!(
                    bits(&kv_row(&got.cache, 0, first, v)),
                    bits(&kv_row(&want.cache, 0, first, v)),
                    "scaled rows match the token path at layer 0, {label}"
                );
                assert_ne!(
                    bits(&kv_row(&got_r.cache, 0, first, v)),
                    bits(&kv_row(&want.cache, 0, first, v)),
                    "raw rows are not scaled up to the token path, {label}"
                );
            }
            // Token rows keep the scale: positions outside the spans agree at layer 0.
            for p in 0..t.len() {
                if runs.iter().any(|&(s0, n)| (s0..s0 + n).contains(&p)) {
                    continue;
                }
                assert_eq!(
                    bits(&kv_row(&got.cache, 0, p, false)),
                    bits(&kv_row(&want.cache, 0, p, false)),
                    "token row {p} keeps the scale, {label}"
                );
            }
        }
    }
    // A llama (no scale): `embed_token` returns the raw embedding, and raw rows in causal
    // spans reproduce the token prefill.
    let l = llama_tiny();
    assert!(!l.config.scale_embeddings);
    assert_eq!(
        bits(&unscaled_embed_token(&l, 9)),
        bits(&raw_embedding(&l, 9))
    );
    assert_ne!(
        bits(&unscaled_embed_token(&g, 9)),
        bits(&raw_embedding(&g, 9))
    );
    let want_l = run_tokens(&l, &t);
    let (items_l, raw_l) = build(&l, &t, &[(6, 10)], SpanAttention::Causal, &raw_embedding);
    same_out(
        "llama raw rows",
        &run_spliced(&l, &items_l, &raw_l),
        &want_l,
        t.len(),
    );
}

// ---------------------------------------------------------------------------
// N3: refusal branches
// ---------------------------------------------------------------------------

/// A backend that reports itself as CUDA. Only `kind` is consulted by the refusal.
#[derive(Debug)]
struct CudaKindStub;

impl crate::backend::Backend for CudaKindStub {
    fn kind(&self) -> crate::backend::BackendKind {
        crate::backend::BackendKind::Cuda
    }
    fn name(&self) -> &'static str {
        "cuda-kind-stub"
    }
    fn matmul_vec(
        &self,
        _weight: &[u8],
        _ty: TensorType,
        _k: usize,
        _n: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> Result<()> {
        Err(CoreError::Backend("stub".into()))
    }
}

fn err_of<T: std::fmt::Debug>(r: Result<T>) -> String {
    r.unwrap_err().to_string()
}

fn spliced_err(
    m: &LlamaModel,
    items: &[PromptItem],
    emb: &[f32],
    cache: &mut KvCache,
    ssm: Option<&mut crate::ssm::SsmCache>,
) -> String {
    let mut scratch = ForwardScratch::new(m);
    err_of(m.prefill_spliced_cancellable(
        SplicedPrompt {
            items,
            embeddings: emb,
        },
        0,
        cache,
        ssm,
        &mut scratch,
        &CpuBackend,
        None,
    ))
}

fn rows(m: &LlamaModel, n: usize) -> Vec<f32> {
    let mut s = 3u32;
    (0..n * m.config.n_embd as usize)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) & 0xFFFF) as f32 / 65536.0 - 0.5
        })
        .collect()
}

/// N3: embedding input on a backend that is not the CPU is refused with the backend error,
/// by the geometry check and by the prefill, before anything runs.
#[test]
fn non_cpu_backend_refuses_embedding_input() {
    let m = llama_tiny();
    let items = vec![PromptItem::Token(5), span(0..3, SpanAttention::Causal)];
    let e = err_of(m.check_spliced_prompt(&items, 3, 0, &CudaKindStub));
    assert!(e.contains("embedding input needs the CPU backend"), "{e}");
    assert!(m.check_spliced_prompt(&items, 3, 0, &CpuBackend).is_ok());
    // Bidirectional too.
    let bi = vec![
        PromptItem::Token(5),
        span(0..3, SpanAttention::Bidirectional),
    ];
    let e = err_of(m.check_spliced_prompt(&bi, 3, 0, &CudaKindStub));
    assert!(e.contains("embedding input needs the CPU backend"), "{e}");
    // Token-only items do not use embeddings, so the backend kind does not matter here.
    let only = vec![PromptItem::Token(5), PromptItem::Token(6)];
    assert!(m.check_spliced_prompt(&only, 0, 0, &CudaKindStub).is_ok());
    // The row-by-row embedding step refuses as well.
    let mut cache = KvCache::new(&m.config);
    let mut scratch = ForwardScratch::new(&m);
    let row = rows(&m, 1);
    let e =
        err_of(m.forward_embedding(&row, 0, &mut cache, None, &mut scratch, true, &CudaKindStub));
    assert!(e.contains("embedding input needs the CPU backend"), "{e}");
    assert_eq!(cache.len, 0);
}

fn with_moe(mut m: LlamaModel) -> LlamaModel {
    m.config.moe = Some(crate::config::MoeConfig {
        n_expert: 4,
        n_expert_used: 2,
        norm_topk_prob: false,
        n_ff_exp: None,
        n_ff_shexp: None,
    });
    m
}

/// N3: a model that cannot use the batched CPU prefill (MoE) refuses bidirectional spans with
/// the specific message; causal spans still run, row by row.
#[test]
fn non_batchable_model_refuses_bidirectional_spans() {
    let m = with_moe(llama_tiny());
    assert!(!cpu_batched_prefill_supported(&m));
    let bi = vec![
        PromptItem::Token(5),
        span(0..3, SpanAttention::Bidirectional),
    ];
    let want = "embedding input: bidirectional spans need the batched CPU prefill, which this model cannot use";
    assert_eq!(err_of(m.check_spliced_prompt(&bi, 3, 0, &CpuBackend)), want);
    let emb = rows(&m, 3);
    let mut cache = KvCache::new(&m.config);
    assert_eq!(spliced_err(&m, &bi, &emb, &mut cache, None), want);
    assert_eq!(cache.len, 0);
    // Causal span on the same model: accepted and runs.
    let causal = vec![PromptItem::Token(5), span(0..3, SpanAttention::Causal)];
    assert!(m.check_spliced_prompt(&causal, 3, 0, &CpuBackend).is_ok());
    let out = run_spliced(&m, &causal, &emb);
    assert_eq!(out.cache.len, 4);
}

/// N3: a bidirectional span with a cache whose row width differs from the model's K/V width is
/// refused with the cache message.
#[test]
fn cache_width_mismatch_refuses_bidirectional_spans() {
    let m = llama_tiny();
    let bi = vec![
        PromptItem::Token(5),
        span(0..3, SpanAttention::Bidirectional),
    ];
    let emb = rows(&m, 3);
    let mut cache = KvCache::new(&m.config);
    cache.n_embd_kv += 1;
    let e = spliced_err(&m, &bi, &emb, &mut cache, None);
    assert_eq!(
        e,
        "embedding input: bidirectional spans need the batched CPU prefill, which this cache cannot use"
    );
    assert_eq!(cache.len, 0);
}

/// nemotron_h hybrid: [SSM, attention, FFN, SSM], as in the batched-prefill tests.
fn nemotron_h() -> LlamaModel {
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
    s.t("token_embd.weight", T::Q8_0, &[D, N_VOCAB as u64]);
    s.norm("output_norm.weight", D);
    s.t("output.weight", T::Q8_0, &[D, N_VOCAB as u64]);
    for i in [0usize, 3] {
        s.norm(&format!("blk.{i}.attn_norm.weight"), D);
        s.t(&format!("blk.{i}.ssm_in.weight"), T::Q5_0, &[D, 714]);
        s.ts(
            &format!("blk.{i}.ssm_conv1d.weight"),
            T::F32,
            &[4, 384],
            1.0,
            0.0,
        );
        s.ts(
            &format!("blk.{i}.ssm_conv1d.bias"),
            T::F32,
            &[384],
            0.2,
            0.0,
        );
        s.ts(&format!("blk.{i}.ssm_dt.bias"), T::F32, &[10], 2.0, -1.0);
        s.ts(&format!("blk.{i}.ssm_a"), T::F32, &[1, 10], 4.0, -2.5);
        s.ts(&format!("blk.{i}.ssm_d"), T::F32, &[1, 10], 1.0, 1.0);
        s.norm(&format!("blk.{i}.ssm_norm.weight"), 320);
        s.t(&format!("blk.{i}.ssm_out.weight"), T::Q8_0, &[320, D]);
    }
    s.norm("blk.1.attn_norm.weight", D);
    s.t("blk.1.attn_q.weight", T::Q4_K, &[D, 256]);
    s.t("blk.1.attn_k.weight", T::Q5_0, &[D, 128]);
    s.t("blk.1.attn_v.weight", T::Q8_0, &[D, 128]);
    s.t("blk.1.attn_output.weight", T::Q6_K, &[256, D]);
    s.norm("blk.2.attn_norm.weight", D);
    s.t("blk.2.ffn_up.weight", T::Q5_0, &[D, 512]);
    s.t("blk.2.ffn_down.weight", T::Q6_K, &[512, D]);
    s.model()
}

/// N3: bidirectional spans on a hybrid (Mamba) model are refused with the specific message;
/// causal spans are accepted.
#[test]
fn hybrid_model_refuses_bidirectional_spans() {
    let m = nemotron_h();
    assert!(m.config.architecture.is_hybrid());
    let bi = vec![
        PromptItem::Token(5),
        span(0..3, SpanAttention::Bidirectional),
    ];
    let want = "embedding input: bidirectional spans are not supported on hybrid models";
    assert_eq!(err_of(m.check_spliced_prompt(&bi, 3, 0, &CpuBackend)), want);
    let emb = rows(&m, 3);
    let mut cache = KvCache::new(&m.config);
    let mut ssm = crate::ssm::SsmCache::from_model(&m).unwrap();
    assert_eq!(spliced_err(&m, &bi, &emb, &mut cache, Some(&mut ssm)), want);
    assert_eq!(cache.len, 0);
    let causal = vec![PromptItem::Token(5), span(0..3, SpanAttention::Causal)];
    assert!(m.check_spliced_prompt(&causal, 3, 0, &CpuBackend).is_ok());
    let mut scratch = ForwardScratch::new(&m);
    let mut cache = KvCache::new(&m.config);
    let st = m
        .prefill_spliced_cancellable(
            SplicedPrompt {
                items: &causal,
                embeddings: &emb,
            },
            0,
            &mut cache,
            Some(&mut ssm),
            &mut scratch,
            &CpuBackend,
            None,
        )
        .unwrap();
    assert_eq!(st, PrefillStatus::Complete);
    assert_eq!(cache.len, 4);
}
