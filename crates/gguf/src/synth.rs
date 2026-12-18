//! Deterministic synthetic GGUF models for tests (cargo feature `synth`).
//!
//! [`SynthModel`] writes a complete GGUF v3 file in memory: header, metadata (architecture
//! hyperparameters, an SPM tokenizer vocabulary, optional chat template and stop-token ids) and
//! tensor payloads with tiny random weights. The weights come from a seeded PRNG, so two builds
//! of the same spec are byte-identical. Quantized payloads are random blocks whose f16 scale
//! fields are overwritten with a fixed small value, which keeps every dequantized weight in a
//! well-behaved range; tests use the engine's own dequantizer as the f32 reference.
//!
//! Matrices whose input width is not a multiple of the chosen quant's block size (K-quants use
//! 256-wide blocks; tiny models have widths such as 576 or 960) fall back to another type, as
//! llama.cpp's quantizer does, so the mixed-quant layout of real small GGUFs is reproduced.
//!
//! [`SynthMmproj`] writes a tiny vision projector (mmproj) in llama.cpp's `clip` layout for the
//! vision loader tests.
//!
//! Nothing here reads or writes files unless the caller asks ([`SynthModel::write_to`],
//! [`SynthMmproj::write_to`]).

use crate::{
    align_offset, MetadataArray, MetadataValue, TensorType, ValueType, DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
};

/// SplitMix64: small, fast, deterministic across platforms.
#[derive(Debug, Clone)]
pub struct Prng(u64);

impl Prng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    /// Uniform in [-0.5, 0.5).
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
}

/// IEEE half bits for a normal-range f32 (round half up; tiny values flush to zero). Enough for
/// the scales and weights written here.
pub fn f16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let mut h = u32::from(sign) | ((exp as u32) << 10) | (man >> 13);
    if man & 0x1000 != 0 {
        h += 1;
    }
    h as u16
}

/// The f16 fields of one block of `ty`: (byte offset, value as a share of the tensor's
/// `scale`). Everything else in the block is random bytes.
fn scale_fields(ty: TensorType) -> Option<&'static [(usize, f32)]> {
    Some(match ty {
        // value = (q - 8) * d, q in 0..16
        TensorType::Q4_0 => &[(0, 1.0 / 16.0)],
        // value = q * d + m
        TensorType::Q4_1 => &[(0, 1.0 / 16.0), (2, -0.5)],
        // value = (q - 16) * d, q in 0..32
        TensorType::Q5_0 => &[(0, 1.0 / 32.0)],
        TensorType::Q5_1 => &[(0, 1.0 / 32.0), (2, -0.5)],
        // value = q * d, q in -128..128
        TensorType::Q8_0 => &[(0, 1.0 / 256.0)],
        // value = d * sc * q - dmin * m, sc and m in 0..64, q in 0..16
        TensorType::Q4_K => &[(0, 1.0 / (63.0 * 15.0)), (2, 1.0 / (2.0 * 63.0))],
        TensorType::Q5_K => &[(0, 1.0 / (63.0 * 31.0)), (2, 1.0 / (2.0 * 63.0))],
        // value = d * sc * (q - 32), sc an i8; d is the last field of the 210-byte block
        TensorType::Q6_K => &[(208, 1.0 / (128.0 * 64.0))],
        _ => return None,
    })
}

/// Types [`random_tensor_bytes`] can write.
pub const SYNTH_TYPES: [TensorType; 10] = [
    TensorType::F32,
    TensorType::F16,
    TensorType::Q4_0,
    TensorType::Q4_1,
    TensorType::Q5_0,
    TensorType::Q5_1,
    TensorType::Q8_0,
    TensorType::Q4_K,
    TensorType::Q5_K,
    TensorType::Q6_K,
];

/// `n` random elements of `ty` whose values lie roughly in `offset ± scale / 2`
/// (`offset` applies to F32 / F16 only). `n` must be a whole number of blocks.
pub fn random_tensor_bytes(
    ty: TensorType,
    n: usize,
    rng: &mut Prng,
    scale: f32,
    offset: f32,
) -> Result<Vec<u8>, String> {
    match ty {
        TensorType::F32 => Ok((0..n)
            .flat_map(|_| (rng.unit() * scale + offset).to_le_bytes())
            .collect()),
        TensorType::F16 => Ok((0..n)
            .flat_map(|_| f16_bits(rng.unit() * scale + offset).to_le_bytes())
            .collect()),
        _ => {
            let fields = scale_fields(ty).ok_or_else(|| format!("synth: no writer for {ty:?}"))?;
            let bs = ty.block_size() as usize;
            let ts = ty.type_size() as usize;
            if bs == 0 || !n.is_multiple_of(bs) {
                return Err(format!(
                    "synth: {n} elements is not a whole number of {ty:?} blocks ({bs})"
                ));
            }
            let mut v: Vec<u8> = (0..n / bs * ts).map(|_| rng.next_u8()).collect();
            for blk in v.chunks_mut(ts) {
                for &(off, share) in fields {
                    blk[off..off + 2].copy_from_slice(&f16_bits(share * scale).to_le_bytes());
                }
            }
            Ok(v)
        }
    }
}

/// One tensor of a synthetic file.
#[derive(Debug, Clone)]
pub struct SynthTensor {
    pub name: String,
    /// GGUF order: `shape[0]` is the innermost (input) width.
    pub shape: Vec<u64>,
    pub ty: TensorType,
    pub data: Vec<u8>,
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
        MetadataValue::U8(x) => b.push(*x),
        MetadataValue::I8(x) => b.push(*x as u8),
        MetadataValue::U16(x) => b.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::I16(x) => b.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::U32(x) => w_u32(b, *x),
        MetadataValue::I32(x) => b.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::F32(x) => w_u32(b, x.to_bits()),
        MetadataValue::Bool(x) => b.push(u8::from(*x)),
        MetadataValue::String(s) => w_str(b, s),
        MetadataValue::U64(x) => w_u64(b, *x),
        MetadataValue::I64(x) => b.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::F64(x) => w_u64(b, x.to_bits()),
        MetadataValue::Array(a) => {
            w_u32(b, a.element_type as u32);
            w_u64(b, a.values.len() as u64);
            for el in &a.values {
                w_val(b, el);
            }
        }
    }
}

/// A GGUF v3 file with these metadata pairs and tensors (default alignment).
pub fn gguf_bytes(
    kvs: &[(String, MetadataValue)],
    tensors: &[SynthTensor],
) -> Result<Vec<u8>, String> {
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
    let mut offs = Vec::with_capacity(tensors.len());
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
        let want =
            t.ty.nbytes_for_elements(n)
                .ok_or_else(|| format!("synth: {} has no byte size", t.name))?;
        if want as usize != t.data.len() {
            return Err(format!(
                "synth: {} payload is {} bytes, shape needs {want}",
                t.name,
                t.data.len()
            ));
        }
        off += t.data.len() as u64;
    }
    while !(b.len() as u64).is_multiple_of(al) {
        b.push(0);
    }
    let base = b.len();
    for (t, &o) in tensors.iter().zip(&offs) {
        b.resize(base + o as usize, 0);
        b.extend_from_slice(&t.data);
    }
    Ok(b)
}

fn str_arr(v: Vec<String>) -> MetadataValue {
    MetadataValue::Array(MetadataArray {
        element_type: ValueType::String,
        values: v.into_iter().map(MetadataValue::String).collect(),
    })
}

fn i32_arr(v: Vec<i32>) -> MetadataValue {
    MetadataValue::Array(MetadataArray {
        element_type: ValueType::I32,
        values: v.into_iter().map(MetadataValue::I32).collect(),
    })
}

/// A synthetic dense decoder (llama-style: RMSNorm, GQA attention, SwiGLU FFN).
///
/// Token ids 0, 1 and 2 are `<unk>`, `<s>` and `</s>`; [`Self::special_tokens`]
/// follow from id 3 (control tokens), then plain tokens `t<id>` up to `vocab_size`.
#[derive(Debug, Clone)]
pub struct SynthModel {
    /// `general.architecture` (the tensor layout is llama's).
    pub arch: String,
    pub n_embd: u64,
    pub n_head: u64,
    pub n_kv: u64,
    pub n_ff: u64,
    pub n_layer: u64,
    pub vocab_size: u64,
    pub context_length: u64,
    /// Type of the attention and FFN matrices.
    pub matrix_type: TensorType,
    /// Type used for a matrix whose input width is not a multiple of `matrix_type`'s block
    /// (F32 if this one does not divide it either).
    pub fallback_type: TensorType,
    pub embd_type: TensorType,
    pub output_type: TensorType,
    /// No `output.weight`: the engine reuses `token_embd`.
    pub tied_embeddings: bool,
    pub seed: u64,
    pub chat_template: Option<String>,
    pub special_tokens: Vec<String>,
    /// Control tokens at fixed ids: (id, text) replaces whatever the layout put there. Only the
    /// tokenizer metadata changes, so the weights stay identical to the same spec without them.
    pub control_tokens: Vec<(u32, String)>,
    /// Add the 256 SPM byte tokens (`<0x00>` .. `<0xFF>`) after the special tokens, so any text
    /// encodes (needs `vocab_size` above 259 plus the special tokens).
    pub byte_fallback: bool,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub eot_id: Option<u32>,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
}

impl Default for SynthModel {
    fn default() -> Self {
        Self::tiny()
    }
}

impl SynthModel {
    /// A very small llama (n_embd 64, 4 heads, 2 KV heads, 2 layers, 160 tokens), Q8_0.
    pub fn tiny() -> Self {
        Self {
            arch: "llama".into(),
            n_embd: 64,
            n_head: 4,
            n_kv: 2,
            n_ff: 128,
            n_layer: 2,
            vocab_size: 160,
            context_length: 256,
            matrix_type: TensorType::Q8_0,
            fallback_type: TensorType::Q8_0,
            embd_type: TensorType::Q8_0,
            output_type: TensorType::Q8_0,
            tied_embeddings: false,
            seed: 1,
            chat_template: None,
            special_tokens: Vec::new(),
            control_tokens: Vec::new(),
            byte_fallback: false,
            bos_id: Some(1),
            eos_id: Some(2),
            eot_id: None,
            rope_freq_base: 10_000.0,
            rms_eps: 1e-5,
        }
    }

    /// A tiny-model shape (head_dim 64) with `n_embd` / `n_head` / `n_kv` as given, for
    /// shape sweeps (SmolLM2-135M is 576 / 9 / 3; Qwen2.5-0.5B is 896 / 14 / 2).
    pub fn with_shape(n_embd: u64, n_head: u64, n_kv: u64) -> Self {
        Self {
            n_embd,
            n_head,
            n_kv,
            n_ff: n_embd * 2,
            ..Self::tiny()
        }
    }

    pub fn head_dim(&self) -> u64 {
        self.n_embd / self.n_head.max(1)
    }

    /// The type a matrix with input width `k` gets (see [`Self::fallback_type`]).
    pub fn type_for(&self, want: TensorType, k: u64) -> TensorType {
        let fits = |t: TensorType| {
            let bs = u64::from(t.block_size());
            bs > 0
                && k.is_multiple_of(bs)
                && (t == TensorType::F32 || t == TensorType::F16 || scale_fields(t).is_some())
        };
        if fits(want) {
            want
        } else if fits(self.fallback_type) {
            self.fallback_type
        } else {
            TensorType::F32
        }
    }

    /// (name, shape, type) of every tensor, in file order.
    pub fn tensor_specs(&self) -> Vec<(String, Vec<u64>, TensorType)> {
        let (d, v, hd) = (self.n_embd, self.vocab_size, self.head_dim());
        let (q, kv, ff) = (self.n_head * hd, self.n_kv * hd, self.n_ff);
        let m = |k: u64| self.type_for(self.matrix_type, k);
        let mut out = vec![
            (
                "token_embd.weight".to_owned(),
                vec![d, v],
                self.type_for(self.embd_type, d),
            ),
            ("output_norm.weight".to_owned(), vec![d], TensorType::F32),
        ];
        if !self.tied_embeddings {
            out.push((
                "output.weight".to_owned(),
                vec![d, v],
                self.type_for(self.output_type, d),
            ));
        }
        for i in 0..self.n_layer {
            let b = |s: &str| format!("blk.{i}.{s}");
            out.push((b("attn_norm.weight"), vec![d], TensorType::F32));
            out.push((b("attn_q.weight"), vec![d, q], m(d)));
            out.push((b("attn_k.weight"), vec![d, kv], m(d)));
            out.push((b("attn_v.weight"), vec![d, kv], m(d)));
            out.push((b("attn_output.weight"), vec![q, d], m(q)));
            out.push((b("ffn_norm.weight"), vec![d], TensorType::F32));
            out.push((b("ffn_gate.weight"), vec![d, ff], m(d)));
            out.push((b("ffn_up.weight"), vec![d, ff], m(d)));
            out.push((b("ffn_down.weight"), vec![ff, d], m(ff)));
        }
        out
    }

    /// Exact parameter count: the sum of every tensor's element count.
    pub fn param_count(&self) -> u64 {
        self.tensor_specs()
            .iter()
            .map(|(_, s, _)| s.iter().product::<u64>())
            .sum()
    }

    /// The vocabulary ([`SynthModel` documents the id layout).
    pub fn tokens(&self) -> Vec<String> {
        let mut t = vec!["<unk>".to_owned(), "<s>".to_owned(), "</s>".to_owned()];
        t.extend(self.special_tokens.iter().cloned());
        if self.byte_fallback {
            t.extend((0..=255u8).map(|b| format!("<0x{b:02X}>")));
        }
        let start = t.len() as u64;
        t.extend((start..self.vocab_size).map(|i| format!("t{i}")));
        t.truncate(self.vocab_size as usize);
        for (id, text) in &self.control_tokens {
            if let Some(slot) = t.get_mut(*id as usize) {
                slot.clone_from(text);
            }
        }
        t
    }

    /// Id of a token by its text.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.tokens()
            .iter()
            .position(|t| t == text)
            .map(|i| i as u32)
    }

    pub fn metadata(&self) -> Vec<(String, MetadataValue)> {
        let a = |k: &str| format!("{}.{k}", self.arch);
        let tokens = self.tokens();
        let n_special = 3 + self.special_tokens.len();
        let n_bytes = if self.byte_fallback { 256 } else { 0 };
        let types: Vec<i32> = (0..tokens.len())
            .map(|i| match i {
                0 => 2,
                i if i < n_special => 3,
                i if i < n_special + n_bytes => 6,
                i if self.control_tokens.iter().any(|(id, _)| *id as usize == i) => 3,
                _ => 1,
            })
            .collect();
        let mut kv = vec![
            (
                "general.architecture".to_owned(),
                MetadataValue::String(self.arch.clone()),
            ),
            (
                "general.name".to_owned(),
                MetadataValue::String("synthetic".into()),
            ),
            (
                a("context_length"),
                MetadataValue::U32(self.context_length as u32),
            ),
            (
                a("embedding_length"),
                MetadataValue::U32(self.n_embd as u32),
            ),
            (a("block_count"), MetadataValue::U32(self.n_layer as u32)),
            (
                a("feed_forward_length"),
                MetadataValue::U32(self.n_ff as u32),
            ),
            (
                a("attention.head_count"),
                MetadataValue::U32(self.n_head as u32),
            ),
            (
                a("attention.head_count_kv"),
                MetadataValue::U32(self.n_kv as u32),
            ),
            (
                a("attention.layer_norm_rms_epsilon"),
                MetadataValue::F32(self.rms_eps),
            ),
            (a("rope.freq_base"), MetadataValue::F32(self.rope_freq_base)),
            (
                "tokenizer.ggml.model".to_owned(),
                MetadataValue::String("llama".into()),
            ),
            ("tokenizer.ggml.tokens".to_owned(), str_arr(tokens)),
            ("tokenizer.ggml.token_type".to_owned(), i32_arr(types)),
        ];
        for (key, id) in [
            ("tokenizer.ggml.bos_token_id", self.bos_id),
            ("tokenizer.ggml.eos_token_id", self.eos_id),
            ("tokenizer.ggml.eot_token_id", self.eot_id),
        ] {
            if let Some(id) = id {
                kv.push((key.to_owned(), MetadataValue::U32(id)));
            }
        }
        if let Some(t) = &self.chat_template {
            kv.push((
                "tokenizer.chat_template".to_owned(),
                MetadataValue::String(t.clone()),
            ));
        }
        kv
    }

    /// The tensors with their random payloads (norm weights near 1, matrices near 0).
    pub fn tensors(&self) -> Result<Vec<SynthTensor>, String> {
        let mut rng = Prng::new(self.seed);
        self.tensor_specs()
            .into_iter()
            .map(|(name, shape, ty)| {
                let n = shape.iter().product::<u64>() as usize;
                let norm = shape.len() == 1;
                let (scale, offset) = if norm { (0.2, 1.0) } else { (0.5, 0.0) };
                let data = random_tensor_bytes(ty, n, &mut rng, scale, offset)
                    .map_err(|e| format!("{name}: {e}"))?;
                Ok(SynthTensor {
                    name,
                    shape,
                    ty,
                    data,
                })
            })
            .collect()
    }

    /// The whole file.
    pub fn build(&self) -> Result<Vec<u8>, String> {
        gguf_bytes(&self.metadata(), &self.tensors()?)
    }

    /// [`Self::build`] written to `path`.
    pub fn write_to(&self, path: impl AsRef<std::path::Path>) -> Result<(), String> {
        let bytes = self.build()?;
        std::fs::write(path, bytes).map_err(|e| format!("synth: write failed: {e}"))
    }
}

/// llama.cpp `clip.projector_type` for SmolVLM / Idefics3 (SigLIP + pixel shuffle + linear).
pub const MMPROJ_IDEFICS3: &str = "idefics3";
/// llama.cpp `clip.projector_type` for Gemma 3 (SigLIP + average pool + RMS norm + linear).
pub const MMPROJ_GEMMA3: &str = "gemma3";

fn f32_arr(v: &[f32]) -> MetadataValue {
    MetadataValue::Array(MetadataArray {
        element_type: ValueType::F32,
        values: v.iter().copied().map(MetadataValue::F32).collect(),
    })
}

/// Replace the value of `key` in a metadata list, or append it.
pub fn set_kv(kvs: &mut Vec<(String, MetadataValue)>, key: &str, value: MetadataValue) {
    if let Some(slot) = kvs.iter_mut().find(|(k, _)| k == key) {
        slot.1 = value;
    } else {
        kvs.push((key.to_owned(), value));
    }
}

/// Drop `key` from a metadata list (no-op when absent).
pub fn remove_kv(kvs: &mut Vec<(String, MetadataValue)>, key: &str) {
    kvs.retain(|(k, _)| k != key);
}

/// One tensor of `shape` / `ty` with random payload (for negative tests that swap a tensor).
pub fn synth_tensor(
    name: &str,
    shape: Vec<u64>,
    ty: TensorType,
    rng: &mut Prng,
) -> Result<SynthTensor, String> {
    let n = shape.iter().product::<u64>() as usize;
    let data = random_tensor_bytes(ty, n, rng, 0.5, 0.0).map_err(|e| format!("{name}: {e}"))?;
    Ok(SynthTensor {
        name: name.to_owned(),
        shape,
        ty,
        data,
    })
}

/// A synthetic vision projector (`mmproj`) GGUF in llama.cpp's `clip` layout: a SigLIP-style
/// ViT (patch embedding, learned positions, pre-LN blocks with biased Q/K/V/out, GELU MLP,
/// optional post-LN) followed by an Idefics3 (SmolVLM) or Gemma-3 projector.
///
/// Key and tensor names follow llama.cpp `tools/mtmd/clip-impl.h` (pinned at `8642541b`) and
/// the published `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`. Shapes are GGUF order (`shape[0]` is
/// the input width). With `legacy_ffn_names` the MLP weights are written under swapped
/// `ffn_up` / `ffn_down` names, as that published file does.
#[derive(Debug, Clone)]
pub struct SynthMmproj {
    /// `clip.projector_type` (`MMPROJ_IDEFICS3` or `MMPROJ_GEMMA3` for a valid file).
    pub projector: String,
    pub n_embd: u64,
    pub n_ff: u64,
    pub n_layer: u64,
    pub n_head: u64,
    /// Projector output width (must equal the text model's `n_embd`).
    pub projection_dim: u64,
    pub image_size: u64,
    pub patch_size: u64,
    /// `clip.vision.projector.scale_factor`; `None` leaves the key out.
    pub scale_factor: Option<u64>,
    pub image_mean: Vec<f32>,
    pub image_std: Vec<f32>,
    pub layer_norm_eps: f32,
    /// Type of the attention, MLP and projector matrices (F32 when a width does not fit it).
    pub matrix_type: TensorType,
    /// Type of the patch and position embeddings.
    pub embd_type: TensorType,
    pub legacy_ffn_names: bool,
    pub post_ln: bool,
    /// `clip.vision.preproc_image_size`; `None` leaves the key out.
    pub preproc_image_size: Option<u64>,
    pub seed: u64,
}

impl SynthMmproj {
    /// A tiny SmolVLM-style mmproj: width 64, 4 heads, 2 blocks, 64 px images in 8 px patches,
    /// pixel-shuffle factor 2 (16 tokens per tile), projected to 64 (`SynthModel::tiny`), Q8_0.
    pub fn smolvlm_tiny() -> Self {
        Self {
            projector: MMPROJ_IDEFICS3.into(),
            n_embd: 64,
            n_ff: 128,
            n_layer: 2,
            n_head: 4,
            projection_dim: 64,
            image_size: 64,
            patch_size: 8,
            scale_factor: Some(2),
            image_mean: vec![0.5, 0.5, 0.5],
            image_std: vec![0.5, 0.5, 0.5],
            layer_norm_eps: 1e-6,
            matrix_type: TensorType::Q8_0,
            embd_type: TensorType::F32,
            legacy_ffn_names: true,
            post_ln: true,
            preproc_image_size: None,
            seed: 11,
        }
    }

    /// The same encoder with a Gemma-3 projector (average pool by 2, RMS norm, linear).
    pub fn gemma3_tiny() -> Self {
        Self {
            projector: MMPROJ_GEMMA3.into(),
            legacy_ffn_names: false,
            seed: 12,
            ..Self::smolvlm_tiny()
        }
    }

    fn merge(&self) -> u64 {
        self.scale_factor
            .unwrap_or(if self.projector == MMPROJ_GEMMA3 {
                4
            } else {
                1
            })
    }

    fn type_for(&self, k: u64) -> TensorType {
        let t = self.matrix_type;
        let bs = t.block_size();
        if bs != 0 && k.is_multiple_of(bs) {
            t
        } else {
            TensorType::F32
        }
    }

    /// `general.*` and `clip.*` metadata, in file order.
    pub fn metadata(&self) -> Vec<(String, MetadataValue)> {
        let s = |v: &str| MetadataValue::String(v.to_owned());
        let u = |v: u64| MetadataValue::U32(v as u32);
        let mut kv: Vec<(String, MetadataValue)> = vec![
            ("general.architecture".into(), s("clip")),
            ("general.type".into(), s("clip-vision")),
            ("general.name".into(), s("synthetic mmproj")),
            ("clip.has_vision_encoder".into(), MetadataValue::Bool(true)),
            ("clip.projector_type".into(), s(&self.projector)),
            ("clip.vision.image_size".into(), u(self.image_size)),
            ("clip.vision.patch_size".into(), u(self.patch_size)),
            ("clip.vision.embedding_length".into(), u(self.n_embd)),
            ("clip.vision.feed_forward_length".into(), u(self.n_ff)),
            ("clip.vision.block_count".into(), u(self.n_layer)),
            ("clip.vision.attention.head_count".into(), u(self.n_head)),
            ("clip.vision.projection_dim".into(), u(self.projection_dim)),
            (
                "clip.vision.attention.layer_norm_epsilon".into(),
                MetadataValue::F32(self.layer_norm_eps),
            ),
            ("clip.vision.image_mean".into(), f32_arr(&self.image_mean)),
            ("clip.vision.image_std".into(), f32_arr(&self.image_std)),
            ("clip.use_gelu".into(), MetadataValue::Bool(true)),
        ];
        if let Some(f) = self.scale_factor {
            kv.push(("clip.vision.projector.scale_factor".into(), u(f)));
        }
        if let Some(p) = self.preproc_image_size {
            kv.push(("clip.vision.preproc_image_size".into(), u(p)));
        }
        kv
    }

    /// (name, shape, type) of every tensor, in file order.
    pub fn tensor_specs(&self) -> Vec<(String, Vec<u64>, TensorType)> {
        let (d, ff, p) = (self.n_embd, self.n_ff, self.patch_size);
        let per_side = if p == 0 { 0 } else { self.image_size / p };
        let f32v = TensorType::F32;
        let mut out = vec![
            (
                "v.patch_embd.weight".to_owned(),
                vec![p, p, 3, d],
                self.embd_type,
            ),
            ("v.patch_embd.bias".to_owned(), vec![d], f32v),
            (
                "v.position_embd.weight".to_owned(),
                vec![d, per_side * per_side],
                self.embd_type,
            ),
        ];
        let (up, down) = if self.legacy_ffn_names {
            ("ffn_down", "ffn_up")
        } else {
            ("ffn_up", "ffn_down")
        };
        for i in 0..self.n_layer {
            let b = |s: &str| format!("v.blk.{i}.{s}");
            for m in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                out.push((b(&format!("{m}.weight")), vec![d, d], self.type_for(d)));
                out.push((b(&format!("{m}.bias")), vec![d], f32v));
            }
            for n in ["ln1", "ln2"] {
                out.push((b(&format!("{n}.weight")), vec![d], f32v));
                out.push((b(&format!("{n}.bias")), vec![d], f32v));
            }
            out.push((b(&format!("{up}.weight")), vec![d, ff], self.type_for(d)));
            out.push((b(&format!("{up}.bias")), vec![ff], f32v));
            out.push((b(&format!("{down}.weight")), vec![ff, d], self.type_for(ff)));
            out.push((b(&format!("{down}.bias")), vec![d], f32v));
        }
        if self.post_ln {
            out.push(("v.post_ln.weight".to_owned(), vec![d], f32v));
            out.push(("v.post_ln.bias".to_owned(), vec![d], f32v));
        }
        if self.projector == MMPROJ_GEMMA3 {
            out.push((
                "mm.input_projection.weight".to_owned(),
                vec![self.projection_dim, d],
                self.type_for(self.projection_dim),
            ));
            out.push(("mm.soft_emb_norm.weight".to_owned(), vec![d], f32v));
        } else {
            let k = d * self.merge() * self.merge();
            out.push((
                "mm.model.fc.weight".to_owned(),
                vec![k, self.projection_dim],
                self.type_for(k),
            ));
        }
        out
    }

    /// The tensors with their random payloads (norm weights near 1, everything else near 0).
    pub fn tensors(&self) -> Result<Vec<SynthTensor>, String> {
        let mut rng = Prng::new(self.seed);
        self.tensor_specs()
            .into_iter()
            .map(|(name, shape, ty)| {
                let n = shape.iter().product::<u64>() as usize;
                let norm = shape.len() == 1 && name.ends_with(".weight");
                let (scale, offset) = if norm { (0.2, 1.0) } else { (0.5, 0.0) };
                let data = random_tensor_bytes(ty, n, &mut rng, scale, offset)
                    .map_err(|e| format!("{name}: {e}"))?;
                Ok(SynthTensor {
                    name,
                    shape,
                    ty,
                    data,
                })
            })
            .collect()
    }

    /// The whole file.
    pub fn build(&self) -> Result<Vec<u8>, String> {
        gguf_bytes(&self.metadata(), &self.tensors()?)
    }

    /// The whole file after `edit` changes the metadata and tensor lists (negative tests).
    pub fn build_with(
        &self,
        edit: impl FnOnce(&mut Vec<(String, MetadataValue)>, &mut Vec<SynthTensor>),
    ) -> Result<Vec<u8>, String> {
        let mut kv = self.metadata();
        let mut t = self.tensors()?;
        edit(&mut kv, &mut t);
        gguf_bytes(&kv, &t)
    }

    /// [`Self::build`] written to `path`.
    pub fn write_to(&self, path: impl AsRef<std::path::Path>) -> Result<(), String> {
        let bytes = self.build()?;
        std::fs::write(path, bytes).map_err(|e| format!("synth: write failed: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GgufModel;

    #[test]
    fn build_is_deterministic_and_parses() {
        let m = SynthModel::with_shape(576, 9, 3);
        let a = m.build().unwrap();
        assert_eq!(a, m.build().unwrap());
        let g = GgufModel::from_bytes(a).unwrap();
        assert_eq!(g.version(), 3);
        assert_eq!(g.tensor_count(), m.tensor_specs().len());
        assert_eq!(g.total_tensor_elements(), m.param_count());
        let other = SynthModel {
            seed: 2,
            ..m.clone()
        }
        .build()
        .unwrap();
        assert_ne!(other, m.build().unwrap());
    }

    #[test]
    fn k_quant_falls_back_on_non_256_widths() {
        let m = SynthModel {
            matrix_type: TensorType::Q4_K,
            fallback_type: TensorType::Q5_0,
            ..SynthModel::with_shape(576, 9, 3)
        };
        let specs = m.tensor_specs();
        let q = specs.iter().find(|s| s.0 == "blk.0.attn_q.weight").unwrap();
        assert_eq!(q.2, TensorType::Q5_0, "576 is not a multiple of 256");
        let down = specs
            .iter()
            .find(|s| s.0 == "blk.0.ffn_down.weight")
            .unwrap();
        assert_eq!(1152 % 256, 128);
        assert_eq!(
            down.2,
            TensorType::Q5_0,
            "n_ff 1152 is not a multiple of 256 either"
        );
    }

    #[test]
    fn tied_embeddings_drop_output_weight() {
        let m = SynthModel {
            tied_embeddings: true,
            ..SynthModel::tiny()
        };
        let g = GgufModel::from_bytes(m.build().unwrap()).unwrap();
        assert!(g.find_tensor("output.weight").is_none());
        assert!(g.find_tensor("token_embd.weight").is_some());
    }

    #[test]
    fn every_synth_type_has_the_right_payload_size() {
        let mut rng = Prng::new(7);
        for ty in SYNTH_TYPES {
            let n = 512;
            let b = random_tensor_bytes(ty, n, &mut rng, 1.0, 0.0).unwrap();
            assert_eq!(
                b.len() as u64,
                ty.nbytes_for_elements(n as u64).unwrap(),
                "{ty:?}"
            );
        }
        assert!(random_tensor_bytes(TensorType::Q4_K, 576, &mut rng, 1.0, 0.0).is_err());
        assert!(random_tensor_bytes(TensorType::Q2_K, 256, &mut rng, 1.0, 0.0).is_err());
    }

    #[test]
    fn metadata_carries_template_and_stop_ids() {
        let m = SynthModel {
            special_tokens: vec!["<|im_start|>".into(), "<|im_end|>".into()],
            eot_id: Some(4),
            chat_template: Some("{{ messages[0].content }}".into()),
            ..SynthModel::tiny()
        };
        assert_eq!(m.token_id("<|im_end|>"), Some(4));
        let g = GgufModel::from_bytes(m.build().unwrap()).unwrap();
        let md = g.metadata();
        assert!(md.get("tokenizer.chat_template").is_some());
        assert!(md.get("tokenizer.ggml.eot_token_id").is_some());
    }
    #[test]
    fn synth_mmproj_is_deterministic_and_parses() {
        for m in [SynthMmproj::smolvlm_tiny(), SynthMmproj::gemma3_tiny()] {
            let a = m.build().unwrap();
            assert_eq!(a, m.build().unwrap());
            let g = GgufModel::from_bytes(a).unwrap();
            assert_eq!(g.tensor_count(), m.tensor_specs().len());
            assert_eq!(g.metadata().architecture().unwrap(), Some("clip"));
        }
        let s = SynthMmproj::smolvlm_tiny();
        // 3 patch/position tensors + 16 per block + 2 post-LN + 1 projector.
        assert_eq!(s.tensor_specs().len(), 3 + 16 * 2 + 2 + 1);
        let fc = s.tensor_specs().into_iter().last().unwrap();
        assert_eq!(fc.0, "mm.model.fc.weight");
        assert_eq!(fc.1, vec![64 * 2 * 2, 64]);
        // Legacy names: "ffn_down" holds the n_embd -> n_ff matrix.
        let specs = s.tensor_specs();
        let down = specs
            .iter()
            .find(|t| t.0 == "v.blk.0.ffn_down.weight")
            .unwrap();
        assert_eq!(down.1, vec![64, 128]);
    }

    #[test]
    fn synth_mmproj_edit_helpers() {
        let m = SynthMmproj::smolvlm_tiny();
        let bytes = m
            .build_with(|kv, t| {
                set_kv(kv, "clip.vision.patch_size", MetadataValue::U32(0));
                remove_kv(kv, "clip.use_gelu");
                t.retain(|x| x.name != "v.post_ln.bias");
            })
            .unwrap();
        let g = GgufModel::from_bytes(bytes).unwrap();
        assert_eq!(
            g.metadata().get_u64("clip.vision.patch_size").unwrap(),
            Some(0)
        );
        assert!(g.metadata().get("clip.use_gelu").is_none());
        assert!(g.find_tensor("v.post_ln.bias").is_none());
        let mut rng = Prng::new(1);
        let t = synth_tensor("x", vec![32, 2], TensorType::Q8_0, &mut rng).unwrap();
        assert_eq!(t.data.len(), 2 * 34);
    }
}
