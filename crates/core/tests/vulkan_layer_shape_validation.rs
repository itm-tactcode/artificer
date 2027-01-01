//! Regression tests for validation of hostile or inconsistent model shapes on the Vulkan
//! resident layer path and in GGUF configuration loading.

#![cfg(feature = "vulkan")]

use artificer_core::backend::vulkan::{KvMirror, ResidentLayer};
use artificer_core::{LlamaModel, VulkanBackend};
use gguf::synth::{gguf_bytes, SynthModel};
use gguf::GgufModel;
use gguf::{MetadataValue, TensorType};

fn require_device() -> bool {
    std::env::var("ARTIFICER_VULKAN_REQUIRE_DEVICE").is_ok_and(|v| v == "1")
}

fn vulkan() -> Option<VulkanBackend> {
    match VulkanBackend::try_new() {
        Ok(b) => Some(b),
        Err(e) => {
            if require_device() {
                panic!("ARTIFICER_VULKAN_REQUIRE_DEVICE=1 but the Vulkan backend failed: {e}");
            }
            eprintln!("skip: {e}");
            None
        }
    }
}

fn synth(n_head: u64, n_kv: u64) -> SynthModel {
    SynthModel {
        n_layer: 2,
        seed: 9001,
        ..SynthModel::with_shape(20, n_head, n_kv)
    }
}

fn load_with_kv_heads(spec: &SynthModel, kv: MetadataValue) -> artificer_core::Result<LlamaModel> {
    let mut kvs = spec.metadata();
    let key = format!("{}.attention.head_count_kv", spec.arch);
    for (k, v) in kvs.iter_mut() {
        if *k == key {
            *v = kv.clone();
        }
    }
    let bytes = gguf_bytes(&kvs, &spec.tensors().unwrap()).unwrap();
    LlamaModel::from_gguf(GgufModel::from_bytes(bytes).unwrap())
}

#[test]
fn config_rejects_kv_head_counts_that_do_not_divide_the_head_count() {
    let spec = synth(5, 5);
    assert!(
        load_with_kv_heads(&spec, MetadataValue::U32(5)).is_ok(),
        "a matching KV head count loads"
    );
    let err = load_with_kv_heads(&spec, MetadataValue::U32(2))
        .expect_err("n_head = 5 with n_head_kv = 2 must be rejected");
    assert!(
        format!("{err}").contains("head_count_kv"),
        "unexpected error: {err}"
    );
}

#[test]
fn config_rejects_zero_kv_head_counts_outside_hybrid_models() {
    let spec = synth(4, 4);
    let err = load_with_kv_heads(&spec, MetadataValue::U32(0))
        .expect_err("n_head_kv = 0 must be rejected");
    assert!(
        format!("{err}").contains("head_count_kv"),
        "unexpected error: {err}"
    );
}

struct Buffers {
    norm: Vec<f32>,
    w_d: Vec<u8>,
    w_ff: Vec<u8>,
}

impl Buffers {
    fn new(d: usize, ff: usize) -> Self {
        Self {
            norm: vec![1.0; d],
            w_d: vec![0u8; d * d * 4],
            w_ff: vec![0u8; d * ff * 4],
        }
    }
}

/// Small F32 layer: d = 20, head_dim = 4, n_ff = 32.
fn layer<'a>(
    b: &'a Buffers,
    layer_idx: usize,
    n_head: usize,
    n_head_kv: usize,
) -> ResidentLayer<'a> {
    ResidentLayer {
        layer_idx,
        attn_norm: &b.norm,
        gemma_norm: false,
        q: (&b.w_d, TensorType::F32),
        k: (&b.w_d, TensorType::F32),
        v: (&b.w_d, TensorType::F32),
        o: (&b.w_d, TensorType::F32),
        q_b: None,
        k_b: None,
        v_b: None,
        o_b: None,
        rope: None,
        q_scale: 1.0,
        att_scale: 0.5,
        softcap: 0.0,
        window: 0,
        ffn_norm: &b.norm,
        gate: (&b.w_ff, TensorType::F32),
        up: (&b.w_ff, TensorType::F32),
        down: (&b.w_ff, TensorType::F32),
        up_b: None,
        down_b: None,
        n_embd: 20,
        n_ff: 32,
        n_head,
        n_head_kv,
        head_dim: 4,
        eps: 1e-5,
    }
}

fn run(
    vk: &VulkanBackend,
    layer: &ResidentLayer<'_>,
    pos0: usize,
    n_layer: usize,
    n_ctx: usize,
    kv_dim: usize,
) -> artificer_core::Result<bool> {
    let read = |_: usize, _: usize, dst: &mut [f32]| dst.fill(0.0);
    let mut wk = |_: usize, _: usize, _: &[f32]| {};
    let mut wv = |_: usize, _: usize, _: &[f32]| {};
    let mut mirror = KvMirror {
        id: 77,
        n_layer,
        n_ctx,
        kv_dim,
        host_len: 0,
        read_k: &read,
        write_k: &mut wk,
        read_v: &read,
        write_v: &mut wv,
    };
    let mut x = vec![0.25f32; 20];
    vk.resident_layer(layer, pos0, 1, &mut x, &mut mirror)
}

#[test]
fn resident_layer_runs_a_consistent_shape() {
    let Some(vk) = vulkan() else { return };
    let b = Buffers::new(20, 32);
    let l = layer(&b, 0, 4, 2);
    assert!(run(&vk, &l, 3, 1, 4, 8).unwrap());
}

#[test]
fn resident_layer_rejects_head_counts_that_do_not_divide() {
    let Some(vk) = vulkan() else { return };
    let b = Buffers::new(20, 32);
    // n_head = 5, n_head_kv = 2: head 4 would map past the last KV head.
    let l = layer(&b, 0, 5, 2);
    let res = run(&vk, &l, 3, 1, 4, 8);
    assert!(
        res.is_err(),
        "non-divisible head counts must be rejected, got {res:?}"
    );
}

#[test]
fn resident_layer_rejects_zero_or_inverted_kv_head_counts() {
    let Some(vk) = vulkan() else { return };
    let b = Buffers::new(20, 32);
    let zero = layer(&b, 0, 4, 0);
    let res = run(&vk, &zero, 0, 1, 4, 8);
    assert!(res.is_err(), "n_head_kv = 0 must be rejected, got {res:?}");
    let inverted = layer(&b, 0, 2, 4);
    let res = run(&vk, &inverted, 0, 1, 4, 16);
    assert!(
        res.is_err(),
        "n_head < n_head_kv must be rejected, got {res:?}"
    );
}

#[test]
fn resident_layer_rejects_a_cache_row_width_that_differs_from_the_kv_width() {
    let Some(vk) = vulkan() else { return };
    let b = Buffers::new(20, 32);
    let l = layer(&b, 0, 4, 4);
    // kvd = 16, but the mirror stores rows of 4.
    let res = run(&vk, &l, 0, 1, 2, 4);
    assert!(
        res.is_err(),
        "mirror.kv_dim smaller than n_head_kv * head_dim must be rejected, got {res:?}"
    );
}

#[test]
fn resident_layer_rejects_a_layer_index_past_the_cache() {
    let Some(vk) = vulkan() else { return };
    let b = Buffers::new(20, 32);
    let l = layer(&b, 3, 4, 2);
    let res = run(&vk, &l, 0, 1, 4, 8);
    assert!(
        res.is_err(),
        "layer index past the cache must be rejected, got {res:?}"
    );
}

#[test]
fn resident_layer_rejects_short_norm_bias_and_rope_tensors() {
    let Some(vk) = vulkan() else { return };
    let b = Buffers::new(20, 32);
    let short_norm = vec![1.0f32; 19];
    let mut l = layer(&b, 0, 4, 2);
    l.attn_norm = &short_norm;
    let res = run(&vk, &l, 0, 1, 4, 8);
    assert!(
        res.is_err(),
        "an attention norm shorter than n_embd must be rejected, got {res:?}"
    );

    let mut l = layer(&b, 0, 4, 2);
    l.ffn_norm = &short_norm;
    let res = run(&vk, &l, 0, 1, 4, 8);
    assert!(
        res.is_err(),
        "an FFN norm shorter than n_embd must be rejected, got {res:?}"
    );

    let short_bias = vec![0.0f32; 7];
    let mut l = layer(&b, 0, 4, 2);
    l.k_b = Some(&short_bias);
    let res = run(&vk, &l, 0, 1, 4, 8);
    assert!(
        res.is_err(),
        "a K bias shorter than the KV width must be rejected, got {res:?}"
    );

    let short_factors = vec![1.0f32; 1];
    let mut l = layer(&b, 0, 4, 2);
    l.rope = Some(artificer_core::backend::vulkan::ResidentRope {
        n_rot: 4,
        freq_base: 10000.0,
        neox: false,
        factors: Some(&short_factors),
    });
    let res = run(&vk, &l, 0, 1, 4, 8);
    assert!(
        res.is_err(),
        "RoPE frequency factors shorter than n_rot / 2 must be rejected, got {res:?}"
    );
}

#[test]
fn resident_layer_rejects_a_position_that_overflows() {
    let Some(vk) = vulkan() else { return };
    let b = Buffers::new(20, 32);
    let l = layer(&b, 0, 4, 2);
    let res = run(&vk, &l, usize::MAX, 1, 4, 8);
    assert!(
        res.is_err(),
        "a start position that overflows when adding the row count must be rejected, got {res:?}"
    );
}
