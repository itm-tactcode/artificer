//! Regression tests for BF16 decoding in the device-resident feed-forward block.

#![cfg(feature = "vulkan")]

use artificer_core::backend::vulkan::FfnWeights;
use artificer_core::VulkanBackend;
use gguf::TensorType;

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

/// All-ones weights: 1.0 is 0x3C00 in F16 and 0x3F80 in BF16.
fn ones_16(n: usize, ty: TensorType) -> Vec<u8> {
    let bits: u16 = if ty == TensorType::BF16 {
        0x3F80
    } else {
        0x3C00
    };
    let mut v = Vec::with_capacity(n * 2);
    for _ in 0..n {
        v.extend_from_slice(&bits.to_le_bytes());
    }
    v
}

fn run_block(vk: &VulkanBackend, ty: TensorType, d: usize, ff: usize) -> Vec<f32> {
    let norm = vec![1.0f32; d];
    let gate = ones_16(d * ff, ty);
    let up = ones_16(d * ff, ty);
    let down = ones_16(ff * d, ty);
    let w = FfnWeights {
        norm: &norm,
        gate: (&gate, ty),
        up: (&up, ty),
        down: (&down, ty),
        n_embd: d,
        n_ff: ff,
        eps: 1e-5,
    };
    let mut x = vec![1.0f32; d];
    assert!(vk.ffn_silu_resident(&w, &mut x).unwrap());
    x
}

/// Reference: x = 1, norm = 1, so the normalized input is 1 / sqrt(1 + eps).
/// gate = up = d * xn, h = silu(gate) * up, down = ff * h, out = x + down.
fn expected(d: usize, ff: usize) -> f32 {
    let xn = 1.0 / (1.0f32 + 1e-5).sqrt();
    let g = d as f32 * xn;
    let h = (g / (1.0 + (-g).exp())) * g;
    1.0 + ff as f32 * h
}

#[test]
fn resident_feed_forward_decodes_bf16_weights_as_bf16() {
    let Some(vk) = vulkan() else { return };
    let (d, ff) = (64usize, 64usize);
    let want = expected(d, ff);
    let got = run_block(&vk, TensorType::BF16, d, ff);
    eprintln!("bf16 resident feed-forward: got {} want {want}", got[0]);
    for (i, v) in got.iter().enumerate() {
        assert!(
            (v - want).abs() <= 1e-2 * want.abs(),
            "BF16 output {i} is {v}, expected about {want}"
        );
    }
}

#[test]
fn resident_feed_forward_still_decodes_f16_weights_as_f16() {
    let Some(vk) = vulkan() else { return };
    let (d, ff) = (64usize, 64usize);
    let want = expected(d, ff);
    let got = run_block(&vk, TensorType::F16, d, ff);
    for (i, v) in got.iter().enumerate() {
        assert!(
            (v - want).abs() <= 1e-2 * want.abs(),
            "F16 output {i} is {v}, expected about {want}"
        );
    }
}
