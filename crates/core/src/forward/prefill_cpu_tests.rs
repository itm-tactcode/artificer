//! Batched CPU prefill vs token by token, on small synthetic in-memory models (no model files,
//! so these run in every CI job, Windows included).
//!
//! Each architecture the batched path covers gets a tiny model whose tensors use a spread of
//! quant types (Q4_0, Q4_K, Q5_0 with and without the ×4 interleave, Q5_K, Q6_K, Q8_0, F32, F16,
//! BF16). For prompt lengths around the chunk edges, with and without a prefix already in the
//! cache, the batched prefill must leave **bit-identical** last-token logits, KV cache rows
//! (f32 and f16 caches) and, for `nemotron_h`, Mamba conv / SSM state.
//!
//! Tests whose name contains `simd_parity_` run once per kernel path:
//! `all_simd_levels_run_the_parity_tests` re-runs them in child processes with
//! `ARTIFICER_SIMD=scalar`, `avx2` and `native` (AVX-512 VNNI when the CPU has it).

use super::*;
use crate::backend::CpuBackend;
use crate::forward::layer::multi_head_attn;
use crate::quant::f32_to_f16;
use gguf::{
    align_offset, GgufModel, MetadataArray, MetadataValue, TensorType, ValueType,
    DEFAULT_ALIGNMENT, GGUF_MAGIC,
};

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

use TensorType as T;

/// llama: NORM RoPE, GQA, SwiGLU. Q4_K / Q5_0 / Q8_0 / Q6_K / F16 / Q5_0×4 / F32.
fn llama() -> LlamaModel {
    llama_with(11, false)
}

/// llama with Llama 3.x RoPE freq factors: a global F32 `rope_freqs.weight` of n_rot/2 = 32
/// values in [0.5, 8.5) (head_dim 64), applied on both paths through `apply_rope_ff`.
fn llama3_rope_freqs() -> LlamaModel {
    llama_with(17, true)
}

fn llama_with(seed: u32, rope_freqs: bool) -> LlamaModel {
    llama_spec(seed, rope_freqs).model()
}

fn llama_spec(seed: u32, rope_freqs: bool) -> Spec {
    let mut s = Spec::new("llama", seed);
    if rope_freqs {
        s.ts(crate::config::ROPE_FREQS_TENSOR, T::F32, &[32], 8.0, 4.5);
    }
    s.akv("block_count", MetadataValue::U32(2));
    s.akv("feed_forward_length", MetadataValue::U32(512));
    s.akv("attention.head_count", MetadataValue::U32(4));
    s.akv("attention.head_count_kv", MetadataValue::U32(2));
    s.akv("rope.freq_base", MetadataValue::F32(10000.0));
    s.t("token_embd.weight", T::Q8_0, &[D, N_VOCAB as u64]);
    s.norm("output_norm.weight", D);
    s.t("output.weight", T::Q6_K, &[D, N_VOCAB as u64]);
    for i in 0..2 {
        s.norm(&format!("blk.{i}.attn_norm.weight"), D);
        s.t(&format!("blk.{i}.attn_q.weight"), T::Q4_K, &[D, 256]);
        s.t(&format!("blk.{i}.attn_k.weight"), T::Q5_0, &[D, 128]);
        s.t(&format!("blk.{i}.attn_v.weight"), T::Q8_0, &[D, 128]);
        s.t(&format!("blk.{i}.attn_output.weight"), T::Q6_K, &[256, D]);
        s.norm(&format!("blk.{i}.ffn_norm.weight"), D);
        s.ts(
            &format!("blk.{i}.ffn_gate.weight"),
            T::F16,
            &[D, 512],
            0.2,
            0.0,
        );
        s.t(&format!("blk.{i}.ffn_up.weight"), T::Q5_0, &[D, 512]);
        s.ts(
            &format!("blk.{i}.ffn_down.weight"),
            T::F32,
            &[512, D],
            0.1,
            0.0,
        );
    }
    s
}

/// qwen3: NEOX RoPE, per-head q/k RMSNorm, q/k/v biases, tied LM head. Q8_0 / Q4_0 / Q5_0 /
/// Q4_K / Q6_K / Q5_K.
fn qwen3() -> LlamaModel {
    let mut s = Spec::new("qwen3", 23);
    s.akv("block_count", MetadataValue::U32(2));
    s.akv("feed_forward_length", MetadataValue::U32(256));
    s.akv("attention.head_count", MetadataValue::U32(8));
    s.akv("attention.head_count_kv", MetadataValue::U32(2));
    s.akv("attention.key_length", MetadataValue::U32(32));
    s.akv("rope.freq_base", MetadataValue::F32(1_000_000.0));
    s.t("token_embd.weight", T::Q8_0, &[D, N_VOCAB as u64]);
    s.norm("output_norm.weight", D);
    for i in 0..2 {
        s.norm(&format!("blk.{i}.attn_norm.weight"), D);
        s.t(&format!("blk.{i}.attn_q.weight"), T::Q8_0, &[D, 256]);
        s.t(&format!("blk.{i}.attn_k.weight"), T::Q4_0, &[D, 64]);
        s.t(&format!("blk.{i}.attn_v.weight"), T::Q5_0, &[D, 64]);
        s.ts(&format!("blk.{i}.attn_q.bias"), T::F32, &[256], 0.2, 0.0);
        s.ts(&format!("blk.{i}.attn_k.bias"), T::F32, &[64], 0.2, 0.0);
        s.ts(&format!("blk.{i}.attn_v.bias"), T::F32, &[64], 0.2, 0.0);
        s.norm(&format!("blk.{i}.attn_q_norm.weight"), 32);
        s.norm(&format!("blk.{i}.attn_k_norm.weight"), 32);
        s.t(&format!("blk.{i}.attn_output.weight"), T::Q4_K, &[256, D]);
        s.norm(&format!("blk.{i}.ffn_norm.weight"), D);
        s.t(&format!("blk.{i}.ffn_gate.weight"), T::Q6_K, &[D, 256]);
        s.t(&format!("blk.{i}.ffn_up.weight"), T::Q4_K, &[D, 256]);
        s.t(&format!("blk.{i}.ffn_down.weight"), T::Q5_K, &[256, D]);
    }
    s.model()
}

/// gemma2: √d embedding scale, Gemma RMSNorm, GeGLU, attention + final logit softcap, sliding
/// window (8) on even layers. F16 / BF16 / Q5_K / Q4_0 / Q8_0 / Q4_K.
fn gemma2() -> LlamaModel {
    let mut s = Spec::new("gemma2", 37);
    s.akv("block_count", MetadataValue::U32(3));
    s.akv("feed_forward_length", MetadataValue::U32(512));
    s.akv("attention.head_count", MetadataValue::U32(4));
    s.akv("attention.head_count_kv", MetadataValue::U32(4));
    s.akv("attention.sliding_window", MetadataValue::U32(8));
    s.akv("attn_logit_softcapping", MetadataValue::F32(50.0));
    s.akv("final_logit_softcapping", MetadataValue::F32(30.0));
    s.ts("token_embd.weight", T::F16, &[D, N_VOCAB as u64], 0.1, 0.0);
    s.ts("output_norm.weight", T::F32, &[D], 0.2, 0.0);
    for i in 0..3 {
        s.ts(&format!("blk.{i}.attn_norm.weight"), T::F32, &[D], 0.2, 0.0);
        s.ts(
            &format!("blk.{i}.attn_q.weight"),
            T::F16,
            &[D, 256],
            0.2,
            0.0,
        );
        s.ts(
            &format!("blk.{i}.attn_k.weight"),
            T::BF16,
            &[D, 256],
            0.2,
            0.0,
        );
        s.t(&format!("blk.{i}.attn_v.weight"), T::Q5_K, &[D, 256]);
        s.t(&format!("blk.{i}.attn_output.weight"), T::Q4_0, &[256, D]);
        s.ts(&format!("blk.{i}.ffn_norm.weight"), T::F32, &[D], 0.2, 0.0);
        s.t(&format!("blk.{i}.ffn_gate.weight"), T::Q8_0, &[D, 512]);
        s.ts(
            &format!("blk.{i}.ffn_up.weight"),
            T::F16,
            &[D, 512],
            0.2,
            0.0,
        );
        s.t(&format!("blk.{i}.ffn_down.weight"), T::Q4_K, &[512, D]);
    }
    s.model()
}

/// nemotron (dense): LayerNorm with biases, ReLU² FFN, NEOX RoPE. Q5_0×4 / Q8_0 / Q4_K.
fn nemotron() -> LlamaModel {
    let mut s = Spec::new("nemotron", 41);
    s.akv("block_count", MetadataValue::U32(2));
    s.akv("feed_forward_length", MetadataValue::U32(512));
    s.akv("attention.head_count", MetadataValue::U32(4));
    s.akv("attention.head_count_kv", MetadataValue::U32(2));
    s.akv("attention.layer_norm_epsilon", MetadataValue::F32(1e-5));
    s.t("token_embd.weight", T::Q8_0, &[D, N_VOCAB as u64]);
    s.norm("output_norm.weight", D);
    s.ts("output_norm.bias", T::F32, &[D], 0.2, 0.0);
    s.t("output.weight", T::Q8_0, &[D, N_VOCAB as u64]);
    for i in 0..2 {
        s.norm(&format!("blk.{i}.attn_norm.weight"), D);
        s.ts(&format!("blk.{i}.attn_norm.bias"), T::F32, &[D], 0.2, 0.0);
        s.t(&format!("blk.{i}.attn_q.weight"), T::Q5_0, &[D, 256]);
        s.t(&format!("blk.{i}.attn_k.weight"), T::Q8_0, &[D, 128]);
        s.t(&format!("blk.{i}.attn_v.weight"), T::Q4_K, &[D, 128]);
        s.t(&format!("blk.{i}.attn_output.weight"), T::Q5_0, &[256, D]);
        s.norm(&format!("blk.{i}.ffn_norm.weight"), D);
        s.ts(&format!("blk.{i}.ffn_norm.bias"), T::F32, &[D], 0.2, 0.0);
        s.t(&format!("blk.{i}.ffn_up.weight"), T::Q4_K, &[D, 512]);
        s.t(&format!("blk.{i}.ffn_down.weight"), T::Q8_0, &[512, D]);
    }
    s.model()
}

/// nemotron_h (hybrid): [SSM, attention, FFN, SSM]. Mamba-2 with d_inner 320, 10 heads (the
/// pooled scan), 2 groups, d_state 16, d_conv 4; `ssm_in` Q5_0×4 with a 2-row tail (n = 714).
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

fn all_models() -> Vec<(&'static str, LlamaModel)> {
    vec![
        ("llama", llama()),
        ("llama3_rope_freqs", llama3_rope_freqs()),
        ("qwen3", qwen3()),
        ("gemma2", gemma2()),
        ("nemotron", nemotron()),
        ("nemotron_h", nemotron_h()),
    ]
}

// ---------------------------------------------------------------------------
// Runs and comparisons
// ---------------------------------------------------------------------------

fn prompt(n: usize, seed: u32) -> Vec<u32> {
    let mut r = Lcg(seed);
    (0..n)
        .map(|_| 3 + (r.next_u8() as u32 * 7 + r.next_u8() as u32) % (N_VOCAB as u32 - 3))
        .collect()
}

struct RunOut {
    logits: Vec<f32>,
    cache: KvCache,
    ssm: Option<SsmCache>,
    polls: usize,
}

/// Prefill `prefix` (no cancel check), then `toks` at `pos0 = prefix.len()` with a counting
/// check that never fires.
fn run(model: &LlamaModel, elem: KvElem, prefix: &[u32], toks: &[u32]) -> RunOut {
    let mut cache = KvCache::with_elem(&model.config, elem);
    let mut ssm = model
        .config
        .ssm
        .is_some()
        .then(|| SsmCache::from_model(model).unwrap());
    let mut scratch = ForwardScratch::new(model);
    if !prefix.is_empty() {
        model
            .prefill(
                prefix,
                0,
                &mut cache,
                ssm.as_mut(),
                &mut scratch,
                &CpuBackend,
            )
            .unwrap();
    }
    let mut polls = 0usize;
    let mut check = || {
        polls += 1;
        false
    };
    let st = model
        .prefill_cancellable(
            toks,
            prefix.len(),
            &mut cache,
            ssm.as_mut(),
            &mut scratch,
            &CpuBackend,
            Some(&mut check),
        )
        .unwrap();
    assert_eq!(st, PrefillStatus::Complete);
    RunOut {
        logits: scratch.logits.clone(),
        cache,
        ssm,
        polls,
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `Err` with the first differing index and the largest |Δ| when `a` and `b` differ in any bit.
fn same_bits(a: &[f32], b: &[f32]) -> std::result::Result<(), String> {
    if bits(a) == bits(b) {
        return Ok(());
    }
    let first = a
        .iter()
        .zip(b)
        .position(|(x, y)| x.to_bits() != y.to_bits())
        .unwrap_or(a.len().min(b.len()));
    let max = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    Err(format!(
        "len {} vs {}, first diff at {first}, max |Δ| {max:e}",
        a.len(),
        b.len()
    ))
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

fn assert_same(label: &str, a: &RunOut, b: &RunOut, upto: usize) {
    same_bits(&a.logits, &b.logits).unwrap_or_else(|e| panic!("{label}: logits differ: {e}"));
    assert!(
        a.logits.iter().all(|x| x.is_finite()),
        "{label}: non-finite logits"
    );
    assert_eq!(a.cache.len, b.cache.len, "{label}: cache.len");
    for l in 0..a.cache.n_layer {
        for t in 0..upto {
            for v in [false, true] {
                same_bits(&kv_row(&a.cache, l, t, v), &kv_row(&b.cache, l, t, v)).unwrap_or_else(
                    |e| {
                        panic!(
                            "{label}: {} layer {l} pos {t} differ: {e}",
                            ["K", "V"][v as usize]
                        )
                    },
                );
            }
        }
    }
    if let (Some(sa), Some(sb)) = (&a.ssm, &b.ssm) {
        for slot in 0..sa.n_ssm_layers {
            let (ca, ha) = sa.host_state(slot);
            let (cb, hb) = sb.host_state(slot);
            same_bits(ca, cb).unwrap_or_else(|e| panic!("{label}: conv state {slot}: {e}"));
            same_bits(ha, hb).unwrap_or_else(|e| panic!("{label}: SSM state {slot}: {e}"));
            assert!(ha.iter().all(|x| x.is_finite()), "{label}: SSM state");
        }
    }
}

/// `(prefix, prompt)` lengths: 1, below the minimum, the chunk edges, `n_ctx - 1`, and
/// continuations at `pos0 > 0` (also across a chunk boundary of the prefix).
const CASES: &[(usize, usize)] = &[
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (0, 17),
    (0, 63),
    (0, 64),
    (0, 65),
    (0, 128),
    (0, 129),
    (0, N_CTX as usize - 1),
    (37, 100),
    (64, 64),
    (3, N_CTX as usize - 4),
];

fn expected_polls(model: &LlamaModel, len: usize) -> usize {
    if len >= CPU_PREFILL_MIN_BATCH {
        len.div_ceil(CPU_PREFILL_CHUNK) * model.layers.len()
    } else {
        len
    }
}

fn check_model(name: &str, model: &mut LlamaModel) {
    assert!(model.cpu_batched_prefill || !cpu_batched_prefill_env());
    assert!(cpu_batched_prefill_supported(model), "{name}: supported");
    for elem in [KvElem::F32, KvElem::F16] {
        for (ci, &(pre, len)) in CASES.iter().enumerate() {
            if elem == KvElem::F16 && ![(0, 65), (0, 129), (37, 100)].contains(&(pre, len)) {
                continue;
            }
            let prefix = prompt(pre, 1000 + ci as u32);
            let toks = prompt(len, 2000 + ci as u32);
            model.set_cpu_batched_prefill(false);
            let want = run(model, elem, &prefix, &toks);
            assert_eq!(want.polls, len, "{name}: token-by-token polls");
            model.set_cpu_batched_prefill(true);
            let got = run(model, elem, &prefix, &toks);
            assert_eq!(
                got.polls,
                expected_polls(model, len),
                "{name} {pre}+{len}: batched polls"
            );
            assert_same(
                &format!("{name} {elem:?} prefix {pre} + {len}"),
                &got,
                &want,
                pre + len,
            );
        }
    }
}

/// The synthetic Llama 3.x model really has freq factors, and they change the token path's
/// output (so the parity case would catch a batched path that ignores them).
#[test]
fn llama3_rope_freqs_are_loaded_and_matter() {
    let mut m = llama3_rope_freqs();
    let ff = m.rope_freq_factors().expect("rope_freqs loaded").to_vec();
    assert_eq!(ff.len(), 32);
    assert!(ff.iter().any(|&f| (f - 1.0).abs() > 0.5), "{ff:?}");
    let toks = prompt(70, 4242);
    m.set_cpu_batched_prefill(false);
    let with = run(&m, KvElem::F32, &[], &toks);
    let saved = m.rope_freqs.take();
    let without = run(&m, KvElem::F32, &[], &toks);
    m.rope_freqs = saved;
    assert_ne!(
        bits(&with.logits),
        bits(&without.logits),
        "factors must change logits"
    );
}

#[test]
fn simd_parity_batched_prefill_bit_identical_all_archs() {
    println!(
        "simd-kernel-path: {}",
        crate::quant::simd::simd_kernel_path()
    );
    for (name, mut m) in all_models() {
        check_model(name, &mut m);
    }
}

/// The `simd_parity_` tests again in child processes, one per kernel path the CPU can run:
/// `ARTIFICER_SIMD=scalar`, `avx2`, and `native` (AVX-512 VNNI when present). Each child must
/// pass and report the path it was asked for.
#[test]
fn all_simd_levels_run_the_parity_tests() {
    let exe = std::env::current_exe().unwrap();
    let detected = crate::quant::simd::simd_kernel_path_detected();
    let mut ran = Vec::new();
    for (cap, want) in [("scalar", "scalar"), ("avx2", "avx2"), ("native", "vnni")] {
        let available = match want {
            "scalar" => true,
            "avx2" => detected == "avx2" || detected == "vnni",
            _ => detected == "vnni",
        };
        if !available {
            println!("{want}: not available on this CPU (detected {detected}); skipped");
            continue;
        }
        let out = std::process::Command::new(&exe)
            .args(["simd_parity_", "--test-threads=1", "--nocapture"])
            .env(crate::quant::simd::SIMD_CAP_ENV, cap)
            .env_remove("ARTIFICER_DISABLE_FMA")
            .env_remove(CPU_BATCHED_PREFILL_ENV)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "ARTIFICER_SIMD={cap} child failed\n{stdout}\n{stderr}"
        );
        let paths: Vec<&str> = stdout
            .lines()
            .filter_map(|l| {
                // libtest prints `test name ... ` before the captured line on the same line.
                let at = l.find("simd-kernel-path: ")?;
                l[at + "simd-kernel-path: ".len()..]
                    .split_whitespace()
                    .next()
            })
            .collect();
        assert!(paths.len() >= 2, "ARTIFICER_SIMD={cap}: {stdout}");
        assert!(
            paths.iter().all(|p| *p == want),
            "ARTIFICER_SIMD={cap} ran {paths:?}, want {want}"
        );
        assert!(
            !stdout.contains(" 0 passed"),
            "ARTIFICER_SIMD={cap}: no tests ran\n{stdout}"
        );
        ran.push(want);
    }
    println!("parity children ran on: {ran:?} (detected {detected})");
    assert!(ran.contains(&"scalar"));
}

#[test]
fn kill_switch_parsing() {
    assert!(cpu_batched_prefill_from(None));
    for on in ["", "1", "true", "on", "yes", "batched"] {
        assert!(cpu_batched_prefill_from(Some(on)), "{on:?}");
    }
    for off in ["0", " 0 ", "false", "FALSE", "off", "No"] {
        assert!(!cpu_batched_prefill_from(Some(off)), "{off:?}");
    }
    assert_eq!(CPU_BATCHED_PREFILL_ENV, "ARTIFICER_CPU_BATCHED_PREFILL");
    // The read-once value follows the process environment.
    let expect = cpu_batched_prefill_from(std::env::var(CPU_BATCHED_PREFILL_ENV).ok().as_deref());
    assert_eq!(cpu_batched_prefill_env(), expect);
    // A model loads with that value; the setter overrides it and the granularity follows.
    let mut m = llama();
    assert_eq!(m.cpu_batched_prefill(), expect);
    m.set_cpu_batched_prefill(false);
    assert_eq!(m.cpu_prefill_cancel_granularity(), (1, 1));
    m.set_cpu_batched_prefill(true);
    assert_eq!(
        m.cpu_prefill_cancel_granularity(),
        (CPU_PREFILL_CHUNK, m.layers.len())
    );
}

/// Stop on every interesting poll of a 3-chunk prompt (64 + 64 + 22 rows): `processed` is
/// whole chunks, `cache.len` follows it, no poll after the Stop, and a fresh prefill on the
/// same buffers afterwards matches the reference exactly.
#[test]
fn cancel_between_chunks_and_layers() {
    for (name, mut model) in [("llama", llama()), ("nemotron_h", nemotron_h())] {
        model.set_cpu_batched_prefill(true);
        let l = model.layers.len();
        let toks = prompt(150, 77);
        let want = run(&model, KvElem::F32, &[], &toks);
        assert_eq!(want.polls, 3 * l);
        for stop_at in [1, 2, l, l + 1, l + 2, 2 * l, 2 * l + 1, 3 * l] {
            let mut cache = KvCache::new(&model.config);
            let mut ssm = model
                .config
                .ssm
                .is_some()
                .then(|| SsmCache::from_model(&model).unwrap());
            let mut scratch = ForwardScratch::new(&model);
            let mut polls = 0usize;
            let mut check = || {
                polls += 1;
                polls >= stop_at
            };
            let st = model
                .prefill_cancellable(
                    &toks,
                    0,
                    &mut cache,
                    ssm.as_mut(),
                    &mut scratch,
                    &CpuBackend,
                    Some(&mut check),
                )
                .unwrap();
            let processed = ((stop_at - 1) / l) * CPU_PREFILL_CHUNK;
            assert_eq!(
                st,
                PrefillStatus::Cancelled { processed },
                "{name} stop at {stop_at}"
            );
            assert_eq!(polls, stop_at, "{name}: no polls after the Stop");
            assert_eq!(cache.len, processed, "{name} stop at {stop_at}: cache.len");
            // Reuse after clearing, as the runtime does.
            cache.clear();
            if let Some(s) = ssm.as_mut() {
                s.clear();
            }
            model
                .prefill(
                    &toks,
                    0,
                    &mut cache,
                    ssm.as_mut(),
                    &mut scratch,
                    &CpuBackend,
                )
                .unwrap();
            same_bits(&scratch.logits, &want.logits)
                .unwrap_or_else(|e| panic!("{name} reuse after stop {stop_at}: {e}"));
        }
    }
}

/// `attn_row` (per-thread score buffer, any stride) is bit-identical to
/// `layer::multi_head_attn`, for f32 and f16 caches, GQA, a sliding window and a softcap.
#[test]
fn attn_row_matches_multi_head_attn() {
    let model = llama();
    let cfg = &model.config;
    let (n_head, n_head_kv, hd) = (4usize, 2usize, 64usize);
    let n_ctx = cfg.n_ctx as usize;
    for elem in [KvElem::F32, KvElem::F16] {
        let mut cache = KvCache::with_elem(cfg, elem);
        let mut r = Lcg(5);
        for t in 0..90 {
            let k: Vec<f32> = (0..cache.n_embd_kv).map(|_| r.f()).collect();
            let v: Vec<f32> = (0..cache.n_embd_kv).map(|_| r.f()).collect();
            cache.write(0, t, &k, &v);
        }
        let mut scratch = ForwardScratch::new(&model);
        for (window, softcap) in [(None, 0.0f32), (Some(8usize), 0.0), (Some(30), 20.0)] {
            for pos in [0usize, 1, 7, 8, 9, 63, 64, 89] {
                let q: Vec<f32> = (0..scratch.q.len()).map(|_| r.f() * 3.0).collect();
                scratch.q.copy_from_slice(&q);
                let start = window.map_or(0, |w| pos.saturating_sub(w - 1));
                multi_head_attn(
                    &mut scratch,
                    &cache,
                    0,
                    pos,
                    start,
                    n_head,
                    n_head_kv,
                    hd,
                    n_ctx,
                    0.125,
                    softcap,
                );
                let geo = AttnGeo {
                    layer_idx: 0,
                    p0: pos - pos.min(3),
                    window,
                    n_head,
                    n_head_kv,
                    head_dim: hd,
                    n_kv: cache.n_embd_kv,
                    att_scale: 0.125,
                    softcap,
                    att_stride: pos + 1,
                };
                let mut out = vec![7.0f32; scratch.xb2.len()];
                let mut w = AttnWork::default();
                attn_row(&geo, &cache, pos.min(3), &q, &mut out, &mut w);
                let qd = n_head * hd;
                same_bits(&out[..qd], &scratch.xb2[..qd])
                    .unwrap_or_else(|e| panic!("{elem:?} {window:?} pos {pos}: {e}"));
            }
        }
    }
}

/// The 64-row chunk scratch at the desktop's longest context. The desktop runs the server with
/// `EngineLoadOptions::default()` (`max_context: 8192`, `crates/runtime/src/lib.rs`), so
/// `n_ctx <= 8192` there; Nemotron-H 4B-like widths (the widest model the desktop targets:
/// n_embd 3136, q 40×128, n_ff 12544, ssm_in 17504, d_inner 7680) and the 16-thread cap.
/// The bound must stay a small share of an 8 GB machine; the synthetic models' measured
/// `BatchScratch` must stay under the same formula.
#[test]
fn chunk_scratch_fits_8gb() {
    let nemotron_4b = ChunkDims {
        d: 3136,
        xbw: 5120,
        q_dim: 5120,
        n_kv: 8 * 128,
        n_ff: 12544,
        n_head: 40,
        d_in: 17504,
        conv_dim: 7680 + 2 * 8 * 128,
        d_inner: 7680,
        d_conv: 4,
        ssm_heads: 96,
    };
    for (n_ctx, threads) in [(8192usize, 16usize), (8192, 24), (32768, 16)] {
        let b = cpu_prefill_chunk_scratch_bytes(&nemotron_4b, CPU_PREFILL_CHUNK, n_ctx, threads);
        println!(
            "chunk scratch, Nemotron-H 4B-like, {CPU_PREFILL_CHUNK} rows, n_ctx {n_ctx}, \
             {threads} threads: {:.1} MiB ({:.2}% of 8 GiB)",
            b as f64 / (1 << 20) as f64,
            100.0 * b as f64 / (8u64 << 30) as f64
        );
        if n_ctx == 8192 {
            // Desktop bound: under 128 MiB, i.e. under 1.6% of 8 GiB.
            assert!(b < 128 << 20, "{b} bytes");
        }
    }
    // Measured against the formula on the synthetic models at their n_ctx.
    for (name, mut m) in all_models() {
        m.set_cpu_batched_prefill(true);
        let toks = prompt(N_CTX as usize - 1, 9);
        let _ = run(&m, KvElem::F32, &[], &toks);
        let held = HELD_BYTES.with(|h| h.get());
        let bound = cpu_prefill_chunk_scratch_bytes(
            &ChunkDims::from_config(&m.config),
            CPU_PREFILL_CHUNK,
            N_CTX as usize,
            matmul_threads(),
        );
        assert!(
            held > 0 && held <= bound,
            "{name}: held {held} > bound {bound}"
        );
    }
}

/// Dispatch: prompts under [`CPU_PREFILL_MIN_BATCH`] tokens and MoE models take the token path
/// (one poll per token, `(1, 1)` granularity, same bits as with batching off) even with the
/// batched path switched on; a 4-token prompt on the same dense model batches.
#[test]
fn dispatch_takes_token_path_for_moe_and_short_prompts() {
    let mut model = llama();
    model.set_cpu_batched_prefill(true);
    let l = model.layers.len();
    for len in 1..CPU_PREFILL_MIN_BATCH {
        let toks = prompt(len, 300 + len as u32);
        assert_eq!(run(&model, KvElem::F32, &[], &toks).polls, len, "len {len}");
    }
    let four = prompt(CPU_PREFILL_MIN_BATCH, 304);
    assert_eq!(
        run(&model, KvElem::F32, &[], &four).polls,
        l,
        "4 tokens batch"
    );

    // A MoE config is enough for the support check (the dense layers still run as dense in
    // `forward`, so the token path can execute).
    model.config.moe = Some(crate::config::MoeConfig {
        n_expert: 4,
        n_expert_used: 2,
        norm_topk_prob: false,
        n_ff_exp: None,
        n_ff_shexp: None,
    });
    assert!(!cpu_batched_prefill_supported(&model));
    assert!(!model.cpu_batched_prefill());
    assert_eq!(model.cpu_prefill_cancel_granularity(), (1, 1));
    let toks = prompt(100, 305);
    let got = run(&model, KvElem::F32, &[], &toks);
    assert_eq!(got.polls, toks.len(), "MoE: one poll per token");
    model.set_cpu_batched_prefill(false);
    let want = run(&model, KvElem::F32, &[], &toks);
    same_bits(&got.logits, &want.logits).unwrap();
}

/// A Stop at a chunk boundary leaves `cache.len == pos0 + processed` even when the cache
/// came in longer than `pos0` (`KvCache::write` only raises `len`); a Stop before the first
/// chunk leaves `cache.len` as it came in, like the token path.
#[test]
fn stop_at_chunk_start_sets_cache_len() {
    let mut model = llama();
    model.set_cpu_batched_prefill(true);
    let l = model.layers.len();
    let long = prompt(180, 400);
    let (pos0, toks) = (37usize, prompt(150, 401));
    for (stop_at, processed) in [(1usize, 0usize), (l + 1, 64), (2 * l + 1, 128), (l + 2, 64)] {
        let mut cache = KvCache::new(&model.config);
        let mut scratch = ForwardScratch::new(&model);
        model
            .prefill(&long, 0, &mut cache, None, &mut scratch, &CpuBackend)
            .unwrap();
        assert_eq!(cache.len, long.len());
        let mut polls = 0usize;
        let mut check = || {
            polls += 1;
            polls >= stop_at
        };
        let st = model
            .prefill_cancellable(
                &toks,
                pos0,
                &mut cache,
                None,
                &mut scratch,
                &CpuBackend,
                Some(&mut check),
            )
            .unwrap();
        assert_eq!(
            st,
            PrefillStatus::Cancelled { processed },
            "stop at {stop_at}"
        );
        let want_len = if processed == 0 {
            long.len()
        } else {
            pos0 + processed
        };
        assert_eq!(cache.len, want_len, "stop at {stop_at}: cache.len");
    }
}

// ---------------------------------------------------------------------------
// Repack cache and model unload
// ---------------------------------------------------------------------------

/// Every tensor's data span `(ptr, len)` in `m`, taken while it is alive.
fn tensor_spans(m: &LlamaModel) -> Vec<(usize, usize)> {
    m.gguf
        .tensors()
        .iter()
        .map(|t| {
            let d = m.gguf.tensor_data(&t.name).unwrap();
            (d.as_ptr() as usize, d.len())
        })
        .collect()
}

/// Cache entries keyed on exactly one of `spans` (pointer and length): `(q5_0, q4_k)`.
/// Exact keys, not an address range, so a parallel test's allocation landing in a freed
/// range can't be counted.
fn repacks_of(spans: &[(usize, usize)]) -> (usize, usize) {
    spans.iter().fold((0, 0), |(a, b), &(p, l)| {
        (
            a + crate::quant::q50_repack::cache_entries_for(p, l),
            b + crate::quant::q4k_repack::cache_entries_for(p, l),
        )
    })
}

/// The llama spec with an extra, unused leading F32 tensor of `pad` values, so its GGUF
/// byte length and tensor offsets are unique to the test using it: no parallel test can
/// load a model whose weight spans coincide exactly (same pointer and length) with it at a
/// reused address. Pads must differ by at least the 32-byte alignment between tests.
fn llama_padded(seed: u32, pad: u64) -> Spec {
    let mut s = llama_spec(seed, false);
    s.tensors.insert(
        0,
        Tensor {
            name: "artificer.test_pad".to_owned(),
            shape: vec![pad],
            ty: TensorType::F32,
            data: vec![0; pad as usize * 4],
        },
    );
    s
}

/// Prefill `toks` (batched), then `steps` greedy decode steps: (tokens, every step's logits).
fn greedy(model: &LlamaModel, toks: &[u32], steps: usize) -> (Vec<u32>, Vec<Vec<u32>>) {
    let r = run(model, KvElem::F32, &[], toks);
    let (mut cache, mut scratch) = (r.cache, ForwardScratch::new(model));
    let mut logits = vec![bits(&r.logits)];
    let mut out = Vec::new();
    let mut last = r.logits;
    for i in 0..steps {
        let t = (0..last.len())
            .max_by(|&a, &b| last[a].total_cmp(&last[b]).then(b.cmp(&a)))
            .unwrap() as u32;
        out.push(t);
        let l = model
            .forward(
                t,
                toks.len() + i,
                &mut cache,
                None,
                &mut scratch,
                true,
                &CpuBackend,
            )
            .unwrap()
            .unwrap();
        last = l.to_vec();
        logits.push(bits(&last));
    }
    (out, logits)
}

/// Fill both repack caches from `m`'s weights: Q5_0×4 through a batched prefill (ffn_up
/// n=512), Q4_K×8 directly (it is env-gated in matmul) on blk.0.attn_q.
fn fill_repacks(m: &LlamaModel) {
    run(m, KvElem::F32, &[], &prompt(70, 77));
    assert_eq!(
        m.layers[0].attn_q.as_ref().expect("attn_q").ty,
        TensorType::Q4_K
    );
    let w = m.gguf.tensor_data("blk.0.attn_q.weight").unwrap();
    crate::quant::q4k_repack::q4_k_x8_cached(w, 256, 256).expect("q4k repack");
}

/// Dropping a model through its normal drop path (no manual evict) leaves no Q5_0×4 or Q4_K×8
/// repack-cache entries for its weights, for an owned buffer (`from_bytes`) and an mmap'd
/// file (`LlamaModel::load`). Unique-size models (`llama_padded`) and exact-key checks.
#[test]
fn dropping_a_model_evicts_its_repack_cache_entries() {
    let path = std::env::temp_dir().join(format!("artificer-evict-{}.gguf", std::process::id()));
    std::fs::write(&path, llama_padded(13, 1100).bytes()).unwrap();
    for (what, m) in [
        ("buffer", llama_padded(12, 1000).model()),
        ("mmap", LlamaModel::load(&path).unwrap()),
    ] {
        let range = m.weight_range().expect("tensors");
        let storage = m.gguf.storage_range();
        assert!(storage.0 <= range.0 && range.1 <= storage.1, "{what}");
        let spans = tensor_spans(&m);
        assert_eq!(repacks_of(&spans), (0, 0), "{what}: entries before use");
        fill_repacks(&m);
        let (q5, q4) = repacks_of(&spans);
        assert!(
            q5 > 0 && q4 > 0,
            "{what}: before the drop: q5_0 {q5}, q4_k {q4}"
        );
        drop(m);
        assert_eq!(
            repacks_of(&spans),
            (0, 0),
            "{what}: entries left after the drop"
        );
    }
    std::fs::remove_file(&path).unwrap();
}

/// The storage owner evicts on its own: dropping the `GgufModel` alone (taken out of the
/// `LlamaModel`, whose other fields are dropped first) still evicts its entries.
#[test]
fn dropping_the_gguf_storage_owner_evicts_its_repack_cache_entries() {
    let m = llama_padded(14, 1200).model();
    let spans = tensor_spans(&m);
    fill_repacks(&m);
    assert_ne!(repacks_of(&spans), (0, 0));
    let LlamaModel { gguf, .. } = m;
    assert_ne!(
        repacks_of(&spans),
        (0, 0),
        "only the storage owner's drop evicts"
    );
    drop(gguf);
    assert_eq!(
        repacks_of(&spans),
        (0, 0),
        "entries left after the GgufModel drop"
    );
}

/// A model dropped and another with the same shapes but different weights loaded (likely at
/// the same address; a size unique to this test, see `llama_padded`): no stale repack is served, and its output equals a cold copy's (loaded
/// while it is alive, so at another address with fresh repacks) token for token.
#[test]
fn a_swapped_model_gets_no_stale_repacks() {
    let toks = prompt(70, 91);
    let mut same_addr = 0;
    for round in 0..8u32 {
        let old = llama_padded(11 + round, 1300).model();
        let old_range = old.weight_range().unwrap();
        greedy(&old, &toks, 8);
        drop(old);
        let new = llama_padded(40 + round, 1300).model();
        let range = new.weight_range().unwrap();
        same_addr += usize::from(range.0 == old_range.0);
        assert_eq!(
            repacks_of(&tensor_spans(&new)),
            (0, 0),
            "round {round}: stale entries at load"
        );
        let (tokens, logits) = greedy(&new, &toks, 8);
        let cold = llama_padded(40 + round, 1300).model();
        assert_ne!(cold.weight_range().unwrap().0, range.0);
        let (want_tokens, want_logits) = greedy(&cold, &toks, 8);
        assert_eq!(tokens, want_tokens, "round {round}: greedy tokens");
        assert_eq!(logits, want_logits, "round {round}: logits");
    }
    eprintln!("a_swapped_model: {same_addr}/8 swaps loaded at the old model's address");
}
