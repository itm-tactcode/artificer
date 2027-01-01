//! Checks that matrix-vector products the Vulkan backend does not run itself still go to
//! the CPU backend and give the same result as the CPU backend.

#![cfg(feature = "vulkan")]

use artificer_core::{Backend, CpuBackend, VulkanBackend};
use gguf::synth::{random_tensor_bytes, Prng};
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

fn outcome(r: artificer_core::Result<()>, out: &[f32]) -> String {
    match r {
        Ok(()) => format!(
            "ok {:?}",
            out.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
        ),
        Err(e) => format!("err {e}"),
    }
}

/// A type without a Vulkan kernel is handed to the CPU backend, which reports the same
/// result (here, that the type is unsupported) as a direct CPU call.
#[test]
fn tensor_type_without_a_device_kernel_delegates_to_cpu() {
    let Some(vk) = vulkan() else { return };
    let mut rng = Prng::new(9100);
    let (k, n) = (256usize, 8usize);
    let ty = TensorType::IQ4_NL;
    let w: Vec<u8> = (0..k * n / 32 * 18).map(|_| rng.next_u8()).collect();
    let x: Vec<f32> = (0..k).map(|_| rng.unit() * 2.0 - 1.0).collect();
    let mut want = vec![0.0f32; n];
    let mut got = vec![0.0f32; n];
    let cpu = outcome(CpuBackend.matmul_vec(&w, ty, k, n, &x, &mut want), &want);
    let dev = outcome(vk.matmul_vec(&w, ty, k, n, &x, &mut got), &got);
    eprintln!("IQ4_NL cpu: {cpu}; vulkan: {dev}");
    assert_eq!(dev, cpu, "IQ4_NL must give the CPU backend's result");
}

/// A supported type with an empty shape is handed to the CPU backend, which reports the
/// same result as a direct CPU call.
#[test]
fn empty_shape_delegates_to_cpu() {
    let Some(vk) = vulkan() else { return };
    let mut rng = Prng::new(9101);
    let (k, n) = (256usize, 0usize);
    let ty = TensorType::Q8_0;
    let w = random_tensor_bytes(ty, k, &mut rng, 0.5, -0.25).unwrap();
    let x: Vec<f32> = (0..k).map(|_| rng.unit() * 2.0 - 1.0).collect();
    let mut want = Vec::new();
    let mut got = Vec::new();
    let cpu = outcome(CpuBackend.matmul_vec(&w, ty, k, n, &x, &mut want), &want);
    let dev = outcome(vk.matmul_vec(&w, ty, k, n, &x, &mut got), &got);
    eprintln!("empty shape cpu: {cpu}; vulkan: {dev}");
    assert_eq!(
        dev, cpu,
        "an empty shape must give the CPU backend's result"
    );
}

/// A supported type whose input width is not a whole number of blocks is handed to the
/// CPU backend and gives the same result as a direct CPU call.
#[test]
fn partial_block_width_delegates_to_cpu() {
    let Some(vk) = vulkan() else { return };
    let mut rng = Prng::new(9102);
    let (k, n) = (250usize, 4usize);
    let ty = TensorType::Q8_0;
    let w = random_tensor_bytes(TensorType::F32, k * n, &mut rng, 0.5, -0.25).unwrap();
    let x: Vec<f32> = (0..k).map(|_| rng.unit() * 2.0 - 1.0).collect();
    let mut want = vec![0.0f32; n];
    let mut got = vec![0.0f32; n];
    let cpu = outcome(CpuBackend.matmul_vec(&w, ty, k, n, &x, &mut want), &want);
    let dev = outcome(vk.matmul_vec(&w, ty, k, n, &x, &mut got), &got);
    eprintln!("partial block cpu: {cpu}; vulkan: {dev}");
    assert_eq!(
        dev, cpu,
        "a partial block width must give the CPU backend's result"
    );
}
