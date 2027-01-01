//! Experimental Vulkan compute backend: backend selection and fallback, and
//! per-op numerical parity against the CPU reference (F32 matvec and matmul, Q8_0 / Q4_K /
//! Q6_K matvec, RMSNorm, SiLU, gated SiLU, RoPE in both modes), plus a synthetic-GGUF
//! forward-pass parity check.
//!
//! The GPU tests skip (with a message) when no Vulkan 1.3 compute device is available, unless
//! ARTIFICER_VULKAN_REQUIRE_DEVICE=1 is set, in which case a missing device fails the test.

use artificer_core::{
    create_backend, resolve_backend_kind, vulkan_feature_enabled, Backend, BackendKind, CpuBackend,
};
#[cfg(feature = "vulkan")]
use artificer_core::{ForwardScratch, KvCache, LlamaModel};
#[cfg(feature = "vulkan")]
use gguf::synth::{random_tensor_bytes, Prng, SynthModel};
#[cfg(feature = "vulkan")]
use gguf::{GgufModel, TensorType};

#[cfg(feature = "vulkan")]
fn require_device() -> bool {
    std::env::var("ARTIFICER_VULKAN_REQUIRE_DEVICE").is_ok_and(|v| v == "1")
}

/// A Vulkan backend, or None (after printing why) when the GPU tests should skip.
#[cfg(feature = "vulkan")]
fn vulkan() -> Option<artificer_core::VulkanBackend> {
    match artificer_core::VulkanBackend::try_new() {
        Ok(b) => {
            eprintln!("vulkan device: {}", b.device_info());
            Some(b)
        }
        Err(e) => {
            if require_device() {
                panic!("ARTIFICER_VULKAN_REQUIRE_DEVICE=1 but the Vulkan backend failed: {e}");
            }
            eprintln!("skip: {e}");
            None
        }
    }
}

#[cfg(feature = "vulkan")]
struct Diff {
    max_abs: f32,
    max_rel: f32,
}

#[cfg(feature = "vulkan")]
fn diff(got: &[f32], want: &[f32]) -> Diff {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (g, w) in got.iter().zip(want) {
        assert!(g.is_finite(), "non-finite Vulkan result {g} (CPU {w})");
        let d = (g - w).abs();
        max_abs = max_abs.max(d);
        max_rel = max_rel.max(d / w.abs().max(1e-3));
    }
    Diff { max_abs, max_rel }
}

#[cfg(feature = "vulkan")]
fn assert_close(label: &str, got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32) {
    let d = diff(got, want);
    eprintln!(
        "{label}: max_abs={:.3e} max_rel={:.3e} (n={})",
        d.max_abs,
        d.max_rel,
        got.len()
    );
    let ok = got
        .iter()
        .zip(want)
        .all(|(g, w)| (g - w).abs() <= abs_tol + rel_tol * w.abs());
    assert!(
        ok,
        "{label}: Vulkan result differs from CPU reference (max_abs={:.3e}, max_rel={:.3e})",
        d.max_abs, d.max_rel
    );
}

#[cfg(feature = "vulkan")]
fn floats(rng: &mut Prng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.unit() * scale).collect()
}

#[cfg(feature = "vulkan")]
fn f16(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as f32;
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => {
            if man == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

#[cfg(feature = "vulkan")]
fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

/// Dequantize n elements of ty starting at element offset, following the GGUF block layouts
/// (independent copy of the CPU reference dequantization, in f32).
#[cfg(feature = "vulkan")]
fn dequant(data: &[u8], ty: TensorType, elem_offset: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    match ty {
        TensorType::F32 => {
            for (i, o_out) in out.iter_mut().enumerate() {
                let o = (elem_offset + i) * 4;
                *o_out = f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
            }
        }
        TensorType::Q4_0 => {
            for b in 0..n / 32 {
                let base = (elem_offset / 32 + b) * 18;
                let d = f16(u16_at(data, base));
                for j in 0..16 {
                    let q = data[base + 2 + j];
                    out[b * 32 + j] = ((q & 0xF) as i32 - 8) as f32 * d;
                    out[b * 32 + 16 + j] = ((q >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        TensorType::Q8_0 => {
            for b in 0..n / 32 {
                let base = (elem_offset / 32 + b) * 34;
                let d = f16(u16_at(data, base));
                for j in 0..32 {
                    out[b * 32 + j] = (data[base + 2 + j] as i8) as f32 * d;
                }
            }
        }
        TensorType::Q4_K => {
            for b in 0..n / 256 {
                let base = (elem_offset / 256 + b) * 144;
                let d = f16(u16_at(data, base));
                let min = f16(u16_at(data, base + 2));
                let q = &data[base + 4..base + 16];
                let qs = &data[base + 16..base + 144];
                let sm = |j: usize| -> (u8, u8) {
                    if j < 4 {
                        (q[j] & 63, q[j + 4] & 63)
                    } else {
                        (
                            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
                            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
                        )
                    }
                };
                for g in 0..4 {
                    let (sc1, m1) = sm(2 * g);
                    let (sc2, m2) = sm(2 * g + 1);
                    for l in 0..32 {
                        out[b * 256 + g * 64 + l] =
                            d * sc1 as f32 * (qs[g * 32 + l] & 0xF) as f32 - min * m1 as f32;
                        out[b * 256 + g * 64 + 32 + l] =
                            d * sc2 as f32 * (qs[g * 32 + l] >> 4) as f32 - min * m2 as f32;
                    }
                }
            }
        }
        TensorType::Q6_K => {
            for b in 0..n / 256 {
                let base = (elem_offset / 256 + b) * 210;
                let d = f16(u16_at(data, base + 208));
                for hh in 0..2 {
                    let ql = base + hh * 64;
                    let qh = base + 128 + hh * 32;
                    let sc = base + 192 + hh * 8;
                    let y = b * 256 + hh * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let h = data[qh + l];
                        let q1 = (((data[ql + l] & 0xF) | ((h & 3) << 4)) as i32) - 32;
                        let q2 = (((data[ql + l + 32] & 0xF) | (((h >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((data[ql + l] >> 4) | (((h >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((data[ql + l + 32] >> 4) | (((h >> 6) & 3) << 4)) as i32) - 32;
                        out[y + l] = d * (data[sc + is] as i8) as f32 * q1 as f32;
                        out[y + l + 32] = d * (data[sc + is + 2] as i8) as f32 * q2 as f32;
                        out[y + l + 64] = d * (data[sc + is + 4] as i8) as f32 * q3 as f32;
                        out[y + l + 96] = d * (data[sc + is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        other => panic!("no reference dequant for {other:?}"),
    }
    out
}

/// Reference matvec: dequantize every weight row to f32 and take the f64 dot product.
#[cfg(feature = "vulkan")]
fn reference_matvec(w: &[u8], ty: TensorType, k: usize, n: usize, x: &[f32]) -> Vec<f32> {
    (0..n)
        .map(|j| {
            let row = dequant(w, ty, j * k, k);
            row.iter()
                .zip(x)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum::<f64>() as f32
        })
        .collect()
}

// ----- selection and fallback (run with the feature on or off) -----

#[test]
fn backend_kind_parses_vulkan_and_auto() {
    assert_eq!(BackendKind::parse("vulkan").unwrap(), BackendKind::Vulkan);
    assert_eq!(BackendKind::parse("VULKAN").unwrap(), BackendKind::Vulkan);
    assert_eq!(BackendKind::parse("auto").unwrap(), BackendKind::Auto);
    assert_eq!(BackendKind::Vulkan.as_str(), "vulkan");
    assert_eq!(BackendKind::Auto.as_str(), "auto");
    let err = BackendKind::parse("metal").unwrap_err().to_string();
    assert!(err.contains("vulkan"), "unexpected: {err}");
    assert_eq!(
        resolve_backend_kind(Some("vulkan")).unwrap(),
        BackendKind::Vulkan
    );
}

#[test]
fn explicit_vulkan_without_feature_fails_loud() {
    if vulkan_feature_enabled() {
        return;
    }
    let err = create_backend(BackendKind::Vulkan)
        .expect_err("vulkan must fail without the vulkan feature")
        .to_string();
    assert!(
        err.contains("Vulkan") && err.contains("feature"),
        "unexpected: {err}"
    );
    assert!(err.contains("--features vulkan"), "unexpected: {err}");
}

#[test]
fn auto_selection_falls_back_to_cpu_when_vulkan_is_unavailable() {
    let b = create_backend(BackendKind::Auto).expect("auto never fails");
    match b.kind() {
        BackendKind::Vulkan => assert!(vulkan_feature_enabled()),
        BackendKind::Cpu => {}
        other => panic!("auto selected {other}"),
    }
}

#[test]
fn cpu_backend_elementwise_defaults_match_reference_ops() {
    // The default trait methods are the CPU reference code.
    let x: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
    let w: Vec<f32> = (0..64).map(|i| 1.0 + i as f32 * 0.01).collect();
    let mut a = vec![0.0f32; 64];
    let mut b = vec![0.0f32; 64];
    CpuBackend.rmsnorm(&x, &w, 1e-5, &mut a, false).unwrap();
    artificer_core_rmsnorm(&x, &w, 1e-5, &mut b);
    assert_eq!(a, b);

    let mut g1 = x.clone();
    let mut g2 = x.clone();
    CpuBackend.silu_mul_inplace(&mut g1, &w).unwrap();
    for (v, u) in g2.iter_mut().zip(&w) {
        *v = (*v / (1.0 + (-*v).exp())) * u;
    }
    assert_eq!(g1, g2);
}

fn artificer_core_rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let s = (ss / x.len() as f32 + eps).sqrt().recip();
    for i in 0..x.len() {
        out[i] = x[i] * s * w[i];
    }
}

// ----- GPU parity -----

#[cfg(feature = "vulkan")]
mod gpu {
    use super::*;

    fn matvec_case(ty: TensorType, k: usize, n: usize, seed: u64) {
        let Some(vk) = vulkan() else { return };
        let mut rng = Prng::new(seed);
        let w = random_tensor_bytes(ty, k * n, &mut rng, 0.5, -0.25).unwrap();
        let x = floats(&mut rng, k, 2.0);
        let mut cpu = vec![0.0f32; n];
        let mut got = vec![0.0f32; n];
        CpuBackend.matmul_vec(&w, ty, k, n, &x, &mut cpu).unwrap();
        vk.matmul_vec(&w, ty, k, n, &x, &mut got).unwrap();
        // Reference: exact dequantized weights with an f64 dot product. The CPU matvec
        // quantizes the activations to 8 bits first, so it is reported but not the bar.
        let want = reference_matvec(&w, ty, k, n, &x);
        let dc = diff(&cpu, &want);
        eprintln!(
            "{ty:?} matvec k={k} n={n}: CPU kernel vs dequantized reference max_abs={:.3e}",
            dc.max_abs
        );
        assert_close(
            &format!("{ty:?} matvec k={k} n={n}"),
            &got,
            &want,
            1e-4,
            1e-4,
        );
        // Second call hits the weight cache and must give the same result.
        let mut again = vec![0.0f32; n];
        vk.matmul_vec(&w, ty, k, n, &x, &mut again).unwrap();
        assert_eq!(got, again);
    }

    #[test]
    fn f32_matvec_matches_cpu() {
        matvec_case(TensorType::F32, 256, 70, 1);
        matvec_case(TensorType::F32, 33, 5, 2);
    }

    #[test]
    fn q8_0_matvec_matches_cpu() {
        matvec_case(TensorType::Q8_0, 256, 70, 3);
        matvec_case(TensorType::Q8_0, 64, 1, 4);
    }

    #[test]
    fn q4_k_matvec_matches_cpu() {
        matvec_case(TensorType::Q4_K, 512, 70, 5);
        matvec_case(TensorType::Q4_K, 256, 3, 6);
    }

    #[test]
    fn q6_k_matvec_matches_cpu() {
        matvec_case(TensorType::Q6_K, 512, 70, 7);
        matvec_case(TensorType::Q6_K, 256, 3, 8);
    }

    #[test]
    fn other_tensor_types_delegate_to_cpu() {
        let Some(vk) = vulkan() else { return };
        let mut rng = Prng::new(9);
        let (k, n) = (256, 8);
        let w = random_tensor_bytes(TensorType::Q4_0, k * n, &mut rng, 0.5, -0.25).unwrap();
        let x = floats(&mut rng, k, 2.0);
        let mut got = vec![0.0f32; n];
        vk.matmul_vec(&w, TensorType::Q4_0, k, n, &x, &mut got)
            .unwrap();
        // Q4_0 now runs on the device; compare with the dequantized reference, as for the
        // other quantized types.
        let want = reference_matvec(&w, TensorType::Q4_0, k, n, &x);
        assert_close("Q4_0 matvec k=256 n=8", &got, &want, 1e-4, 1e-4);
    }

    #[test]
    fn f32_matmul_matches_cpu() {
        let Some(vk) = vulkan() else { return };
        let mut rng = Prng::new(10);
        let (k, n, rows) = (128, 70, 9);
        let w = random_tensor_bytes(TensorType::F32, k * n, &mut rng, 0.5, -0.25).unwrap();
        let x = floats(&mut rng, rows * k, 2.0);
        let mut want = vec![0.0f32; rows * n];
        let mut got = vec![0.0f32; rows * n];
        CpuBackend
            .matmul_f32(&w, k, n, rows, &x, &mut want)
            .unwrap();
        vk.matmul_f32(&w, k, n, rows, &x, &mut got).unwrap();
        assert_close("F32 matmul", &got, &want, 1e-4, 1e-4);
    }

    #[test]
    fn rmsnorm_matches_cpu() {
        let Some(vk) = vulkan() else { return };
        let mut rng = Prng::new(11);
        for len in [64usize, 576, 1000] {
            let x = floats(&mut rng, len, 4.0);
            let w: Vec<f32> = floats(&mut rng, len, 1.0).iter().map(|v| v + 0.5).collect();
            let mut want = vec![0.0f32; len];
            let mut got = vec![0.0f32; len];
            CpuBackend.rmsnorm(&x, &w, 1e-5, &mut want, false).unwrap();
            vk.rmsnorm(&x, &w, 1e-5, &mut got, false).unwrap();
            assert_close(&format!("RMSNorm len={len}"), &got, &want, 1e-5, 1e-5);

            CpuBackend.rmsnorm(&x, &w, 1e-5, &mut want, true).unwrap();
            vk.rmsnorm(&x, &w, 1e-5, &mut got, true).unwrap();
            assert_close(&format!("Gemma RMSNorm len={len}"), &got, &want, 1e-5, 1e-5);
        }
    }

    #[test]
    fn silu_and_gated_silu_match_cpu() {
        let Some(vk) = vulkan() else { return };
        let mut rng = Prng::new(12);
        let len = 777;
        let x = floats(&mut rng, len, 16.0);
        let up = floats(&mut rng, len, 2.0);
        let mut want = x.clone();
        let mut got = x.clone();
        CpuBackend.silu_inplace(&mut want).unwrap();
        vk.silu_inplace(&mut got).unwrap();
        assert_close("SiLU", &got, &want, 1e-5, 1e-4);

        let mut want = x.clone();
        let mut got = x.clone();
        CpuBackend.silu_mul_inplace(&mut want, &up).unwrap();
        vk.silu_mul_inplace(&mut got, &up).unwrap();
        assert_close("gated SiLU", &got, &want, 1e-5, 1e-4);
    }

    #[test]
    fn rope_matches_cpu_in_every_mode() {
        let Some(vk) = vulkan() else { return };
        let mut rng = Prng::new(13);
        let cases: [(usize, usize, usize, bool, bool); 6] = [
            // n_heads, head_dim, n_rot, neox, freq factors
            (4, 64, 64, false, false),
            (4, 64, 64, false, true),
            (4, 64, 32, false, false),
            (3, 64, 64, true, false),
            (3, 64, 16, true, false),
            (2, 128, 128, true, false),
        ];
        for (n_heads, head_dim, n_rot, neox, with_ff) in cases {
            for pos in [0usize, 1, 17, 300] {
                let base = floats(&mut rng, n_heads * head_dim, 2.0);
                let ff: Vec<f32> = (0..n_rot / 2).map(|j| 1.0 + j as f32 * 0.37).collect();
                let ff = if with_ff { Some(ff.as_slice()) } else { None };
                let mut want = base.clone();
                let mut got = base.clone();
                CpuBackend
                    .rope(&mut want, n_heads, head_dim, pos, 10000.0, n_rot, ff, neox)
                    .unwrap();
                vk.rope(&mut got, n_heads, head_dim, pos, 10000.0, n_rot, ff, neox)
                    .unwrap();
                assert_close(
                    &format!("RoPE heads={n_heads} dim={head_dim} rot={n_rot} neox={neox} ff={with_ff} pos={pos}"),
                    &got,
                    &want,
                    1e-4,
                    1e-4,
                );
            }
        }
    }

    fn forward_logits(model: &LlamaModel, backend: &dyn Backend, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut cache = KvCache::new(&model.config);
        let mut scratch = ForwardScratch::new(model);
        let mut all = Vec::new();
        for (pos, &t) in tokens.iter().enumerate() {
            let logits = model
                .forward(t, pos, &mut cache, None, &mut scratch, true, backend)
                .unwrap()
                .expect("logits");
            all.push(logits.to_vec());
        }
        all
    }

    fn top2(v: &[f32]) -> (usize, f32) {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
        (idx[0], v[idx[0]] - v[idx[1]])
    }

    /// Run the synthetic model on CPU and Vulkan; returns the largest logit difference
    /// relative to the logit scale, and checks that the greedy token only differs where the
    /// CPU's top two logits are closer than the observed difference.
    fn forward_parity(
        spec: &SynthModel,
        label: &str,
        vk: &artificer_core::VulkanBackend,
        tokens: &[u32],
    ) -> f32 {
        let bytes = spec.build().unwrap();
        let model = LlamaModel::from_gguf(GgufModel::from_bytes(bytes).unwrap()).unwrap();
        let want = forward_logits(&model, &CpuBackend, tokens);
        let got = forward_logits(&model, vk, tokens);
        let mut worst = 0.0f32;
        let mut agree = 0;
        for (pos, (g, w)) in got.iter().zip(&want).enumerate() {
            let scale = w.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-3);
            let d = diff(g, w).max_abs;
            worst = worst.max(d / scale);
            let (wa, margin) = top2(w);
            let (ga, _) = top2(g);
            if ga == wa {
                agree += 1;
            } else {
                assert!(
                    margin <= 2.0 * d,
                    "{label} pos {pos}: greedy token {ga} differs from CPU {wa} with margin {margin:.3e} above the difference {d:.3e}"
                );
            }
        }
        eprintln!(
            "{label}: worst logit difference / scale = {worst:.3e}; greedy argmax agrees on {agree}/{} positions",
            tokens.len()
        );
        worst
    }

    #[test]
    fn synthetic_gguf_forward_pass_matches_cpu() {
        let Some(vk) = vulkan() else { return };
        let tokens: Vec<u32> = vec![1, 40, 41, 42, 43, 44, 45, 46];

        // F32 weights: both backends do the same float math, so logits must agree closely.
        let f32_spec = SynthModel {
            matrix_type: TensorType::F32,
            fallback_type: TensorType::F32,
            embd_type: TensorType::F32,
            output_type: TensorType::F32,
            n_layer: 2,
            seed: 100,
            ..SynthModel::with_shape(256, 4, 2)
        };
        let worst = forward_parity(&f32_spec, "synthetic forward F32", &vk, &tokens);
        assert!(
            worst <= 1e-4,
            "F32 forward logits differ from CPU: {worst:.3e}"
        );

        // Quantized weights: the CPU matvec kernels quantize activations to 8 bits, while the
        // Vulkan kernels use the f32 activations, so logits agree up to that quantization.
        for (i, matrix) in [TensorType::Q8_0, TensorType::Q4_K, TensorType::Q6_K]
            .into_iter()
            .enumerate()
        {
            let spec = SynthModel {
                matrix_type: matrix,
                fallback_type: TensorType::Q8_0,
                embd_type: TensorType::Q8_0,
                output_type: TensorType::Q8_0,
                n_layer: 2,
                seed: 101 + i as u64,
                ..SynthModel::with_shape(256, 4, 2)
            };
            let label = format!("synthetic forward {matrix:?}");
            let worst = forward_parity(&spec, &label, &vk, &tokens);
            assert!(
                worst <= 1e-1,
                "{label}: logits differ from CPU: {worst:.3e}"
            );
        }
        assert!(
            vk.cached_weights() > 0,
            "weights should be cached on the device"
        );
    }

    #[test]
    fn explicit_vulkan_backend_selection() {
        match create_backend(BackendKind::Vulkan) {
            Ok(b) => {
                assert_eq!(b.kind(), BackendKind::Vulkan);
                assert_eq!(b.name(), "vulkan");
                assert!(b.as_vulkan().is_some());
            }
            Err(e) => {
                if require_device() {
                    panic!("ARTIFICER_VULKAN_REQUIRE_DEVICE=1 but --backend vulkan failed: {e}");
                }
                let msg = e.to_string();
                assert!(
                    msg.contains("Vulkan backend requested but unavailable"),
                    "unexpected: {msg}"
                );
            }
        }
    }
}
