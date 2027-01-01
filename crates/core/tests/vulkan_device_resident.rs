//! Experimental Vulkan compute backend: parity for the additional matrix-vector kernels
//! (F16, BF16, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q5_K), batched matrix products including the
//! cooperative-matrix path, and the device-resident gated feed-forward block.
//!
//! The GPU tests skip (with a message) when no Vulkan 1.3 compute device is available, unless
//! ARTIFICER_VULKAN_REQUIRE_DEVICE=1 is set, in which case a missing device fails the test.

#![cfg(feature = "vulkan")]

use artificer_core::backend::vulkan::{FfnWeights, MatmulPath};
use artificer_core::{Backend, CpuBackend, VulkanBackend};
use gguf::synth::{f16_bits, random_tensor_bytes, Prng};
use gguf::TensorType;

fn require_device() -> bool {
    std::env::var("ARTIFICER_VULKAN_REQUIRE_DEVICE").is_ok_and(|v| v == "1")
}

fn vulkan() -> Option<VulkanBackend> {
    match VulkanBackend::try_new() {
        Ok(b) => {
            eprintln!(
                "vulkan device: {} cooperative_matrix_enabled={}",
                b.device_info(),
                b.cooperative_matrix_enabled()
            );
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

fn floats(rng: &mut Prng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| (rng.unit() * 2.0 - 1.0) * scale).collect()
}

fn bf16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let round = 0x7fff + ((b >> 16) & 1);
    ((b + round) >> 16) as u16
}

/// Weight bytes for `n` elements of `ty`, with finite scales.
fn weights(ty: TensorType, n: usize, rng: &mut Prng) -> Vec<u8> {
    match ty {
        TensorType::BF16 => (0..n)
            .flat_map(|_| bf16_bits(rng.unit() * 0.5 - 0.25).to_le_bytes())
            .collect(),
        TensorType::Q2_K | TensorType::Q3_K => {
            let (ts, d_off) = if ty == TensorType::Q2_K {
                (84usize, 80usize)
            } else {
                (110usize, 108usize)
            };
            let mut v: Vec<u8> = (0..n / 256 * ts).map(|_| rng.next_u8()).collect();
            for blk in v.chunks_mut(ts) {
                blk[d_off..d_off + 2].copy_from_slice(&f16_bits(0.01).to_le_bytes());
                if ty == TensorType::Q2_K {
                    blk[82..84].copy_from_slice(&f16_bits(0.02).to_le_bytes());
                }
            }
            v
        }
        _ => random_tensor_bytes(ty, n, rng, 0.5, -0.25).unwrap(),
    }
}

fn f16(b: &[u8], o: usize) -> f32 {
    let h = u16::from_le_bytes([b[o], b[o + 1]]);
    let sign = if h >> 15 == 1 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as f32;
    if exp == 0 {
        sign * man * 2f32.powi(-24)
    } else if exp == 31 {
        if man == 0.0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15)
    }
}

fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize `n` weights starting at element `elem_offset` (a multiple of the block size).
fn dequant(data: &[u8], ty: TensorType, elem_offset: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    match ty {
        TensorType::F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                let p = (elem_offset + i) * 4;
                *o = f32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]);
            }
        }
        TensorType::F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f16(data, (elem_offset + i) * 2);
            }
        }
        TensorType::BF16 => {
            for (i, o) in out.iter_mut().enumerate() {
                let p = (elem_offset + i) * 2;
                *o = f32::from_bits((u16::from_le_bytes([data[p], data[p + 1]]) as u32) << 16);
            }
        }
        TensorType::Q4_1 | TensorType::Q5_0 | TensorType::Q5_1 | TensorType::Q8_0 => {
            let ts = match ty {
                TensorType::Q4_1 => 20,
                TensorType::Q5_0 => 22,
                TensorType::Q5_1 => 24,
                _ => 34,
            };
            for b in 0..n / 32 {
                let base = (elem_offset / 32 + b) * ts;
                let d = f16(data, base);
                let y = &mut out[b * 32..(b + 1) * 32];
                match ty {
                    TensorType::Q8_0 => {
                        for j in 0..32 {
                            y[j] = (data[base + 2 + j] as i8) as f32 * d;
                        }
                    }
                    TensorType::Q4_1 => {
                        let m = f16(data, base + 2);
                        for j in 0..16 {
                            let q = data[base + 4 + j];
                            y[j] = (q & 0xF) as f32 * d + m;
                            y[j + 16] = (q >> 4) as f32 * d + m;
                        }
                    }
                    TensorType::Q5_0 => {
                        let qh = u32le(data, base + 2);
                        for j in 0..16 {
                            let q = data[base + 6 + j];
                            let x0 = ((q & 0xF) as u32 | (((qh >> j) << 4) & 0x10)) as i32 - 16;
                            let x1 = ((q >> 4) as u32 | ((qh >> (j + 12)) & 0x10)) as i32 - 16;
                            y[j] = x0 as f32 * d;
                            y[j + 16] = x1 as f32 * d;
                        }
                    }
                    _ => {
                        let m = f16(data, base + 2);
                        let qh = u32le(data, base + 4);
                        for j in 0..16 {
                            let q = data[base + 8 + j];
                            let x0 = (q & 0xF) as u32 | (((qh >> j) << 4) & 0x10);
                            let x1 = (q >> 4) as u32 | ((qh >> (j + 12)) & 0x10);
                            y[j] = x0 as f32 * d + m;
                            y[j + 16] = x1 as f32 * d + m;
                        }
                    }
                }
            }
        }
        TensorType::Q2_K => {
            for b in 0..n / 256 {
                let base = (elem_offset / 256 + b) * 84;
                let d = f16(data, base + 80);
                let min = f16(data, base + 82);
                let mut is = 0;
                for h in 0..2 {
                    for s in 0..4 {
                        let shift = 2 * s;
                        for half in 0..2 {
                            let sc = data[base + is];
                            is += 1;
                            let dl = d * (sc & 0xF) as f32;
                            let ml = min * (sc >> 4) as f32;
                            for l in 0..16 {
                                let q = data[base + 16 + h * 32 + half * 16 + l];
                                out[b * 256 + h * 128 + s * 32 + half * 16 + l] =
                                    dl * ((q >> shift) & 3) as f32 - ml;
                            }
                        }
                    }
                }
            }
        }
        TensorType::Q3_K => {
            for b in 0..n / 256 {
                let base = (elem_offset / 256 + b) * 110;
                let d_all = f16(data, base + 108);
                let mut aux = [0u32; 4];
                for (i, a) in aux.iter_mut().enumerate().take(3) {
                    *a = u32le(data, base + 96 + i * 4);
                }
                let kmask1 = 0x0303_0303u32;
                let kmask2 = 0x0f0f_0f0fu32;
                let tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (tmp & kmask1) << 4;
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                let scales: Vec<i8> = aux
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .map(|v| v as i8)
                    .collect();
                let mut is = 0;
                let mut m = 1u8;
                for h in 0..2 {
                    for s in 0..4 {
                        let shift = 2 * s;
                        for half in 0..2 {
                            let dl = d_all * (scales[is] as f32 - 32.0);
                            is += 1;
                            for l in 0..16 {
                                let idx = h * 128 + s * 32 + half * 16 + l;
                                let q = data[base + 32 + h * 32 + half * 16 + l];
                                let hbit = data[base + (idx % 32)] & m != 0;
                                let qv = ((q >> shift) & 3) as f32 - if hbit { 0.0 } else { 4.0 };
                                out[b * 256 + idx] = dl * qv;
                            }
                        }
                        // The high-bit mask advances once per 32 weights.
                        m <<= 1;
                    }
                }
            }
        }
        TensorType::Q4_K | TensorType::Q5_K => {
            let ts = if ty == TensorType::Q4_K { 144 } else { 176 };
            for b in 0..n / 256 {
                let base = (elem_offset / 256 + b) * ts;
                let d = f16(data, base);
                let min = f16(data, base + 2);
                let scales = &data[base + 4..base + 16];
                let (qh, ql) = if ty == TensorType::Q4_K {
                    (0, base + 16)
                } else {
                    (base + 16, base + 48)
                };
                let (mut u1, mut u2) = (1u8, 2u8);
                for g in 0..4 {
                    let (sc1, m1) = scale_min_k4(2 * g, scales);
                    let (sc2, m2) = scale_min_k4(2 * g + 1, scales);
                    for l in 0..32 {
                        let q = data[ql + g * 32 + l];
                        let (hi1, hi2) = if ty == TensorType::Q5_K {
                            (
                                if data[qh + l] & u1 != 0 { 16 } else { 0 },
                                if data[qh + l] & u2 != 0 { 16 } else { 0 },
                            )
                        } else {
                            (0, 0)
                        };
                        out[b * 256 + g * 64 + l] =
                            d * sc1 as f32 * ((q & 0xF) + hi1) as f32 - min * m1 as f32;
                        out[b * 256 + g * 64 + 32 + l] =
                            d * sc2 as f32 * ((q >> 4) + hi2) as f32 - min * m2 as f32;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        TensorType::Q6_K => {
            for b in 0..n / 256 {
                let base = (elem_offset / 256 + b) * 210;
                let d = f16(data, base + 208);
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

fn reference_rows(
    w: &[u8],
    ty: TensorType,
    k: usize,
    n: usize,
    rows: usize,
    x: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * n];
    let decoded: Vec<Vec<f32>> = (0..n).map(|j| dequant(w, ty, j * k, k)).collect();
    for r in 0..rows {
        for j in 0..n {
            let s: f64 = decoded[j]
                .iter()
                .zip(&x[r * k..(r + 1) * k])
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            out[r * n + j] = s as f32;
        }
    }
    out
}

fn assert_close(label: &str, got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let mut max_abs = 0.0f32;
    for (g, w) in got.iter().zip(want) {
        assert!(g.is_finite(), "{label}: non-finite result {g}");
        max_abs = max_abs.max((g - w).abs());
    }
    eprintln!("{label}: max_abs={max_abs:.3e} (n={})", got.len());
    let ok = got
        .iter()
        .zip(want)
        .all(|(g, w)| (g - w).abs() <= abs_tol + rel_tol * w.abs());
    assert!(
        ok,
        "{label}: differs from reference (max_abs={max_abs:.3e})"
    );
}

const NEW_TYPES: [TensorType; 8] = [
    TensorType::F16,
    TensorType::BF16,
    TensorType::Q4_1,
    TensorType::Q5_0,
    TensorType::Q5_1,
    TensorType::Q2_K,
    TensorType::Q3_K,
    TensorType::Q5_K,
];

#[test]
fn additional_matvec_kernels_match_dequantized_reference() {
    let Some(vk) = vulkan() else { return };
    for (i, ty) in NEW_TYPES.into_iter().enumerate() {
        for (k, n) in [(512usize, 70usize), (256, 3)] {
            let mut rng = Prng::new(1000 + i as u64 * 10 + k as u64);
            let w = weights(ty, k * n, &mut rng);
            let x = floats(&mut rng, k, 2.0);
            let mut got = vec![0.0f32; n];
            vk.matmul_vec(&w, ty, k, n, &x, &mut got).unwrap();
            let want = reference_rows(&w, ty, k, n, 1, &x);
            assert_close(
                &format!("{ty:?} matvec k={k} n={n}"),
                &got,
                &want,
                1e-4,
                1e-4,
            );
        }
    }
}

#[test]
fn additional_matvec_kernels_do_not_silently_use_the_cpu_path() {
    let Some(vk) = vulkan() else { return };
    // Q4_0 stays on the CPU reference path (an existing test pins that), so its result is
    // bit-identical to the CPU. The new kernels dequantize to float and differ from the CPU
    // kernels that quantize activations, which shows they ran on the device.
    let mut rng = Prng::new(77);
    let (k, n) = (256, 16);
    let mut differed = 0;
    for ty in [
        TensorType::Q4_1,
        TensorType::Q5_0,
        TensorType::Q5_1,
        TensorType::Q5_K,
    ] {
        let w = weights(ty, k * n, &mut rng);
        let x = floats(&mut rng, k, 2.0);
        let mut cpu = vec![0.0f32; n];
        let mut got = vec![0.0f32; n];
        CpuBackend.matmul_vec(&w, ty, k, n, &x, &mut cpu).unwrap();
        vk.matmul_vec(&w, ty, k, n, &x, &mut got).unwrap();
        if cpu != got {
            differed += 1;
        }
    }
    assert!(
        differed > 0,
        "new quantized kernels appear to run on the CPU"
    );
}

#[test]
fn batched_products_match_dequantized_reference() {
    let Some(vk) = vulkan() else { return };
    let types = [
        TensorType::F32,
        TensorType::F16,
        TensorType::BF16,
        TensorType::Q8_0,
        TensorType::Q4_1,
        TensorType::Q5_0,
        TensorType::Q5_1,
        TensorType::Q2_K,
        TensorType::Q3_K,
        TensorType::Q4_K,
        TensorType::Q5_K,
        TensorType::Q6_K,
    ];
    for (i, ty) in types.into_iter().enumerate() {
        let (k, n, rows) = (256usize, 37usize, 5usize);
        let mut rng = Prng::new(2000 + i as u64);
        let w = weights(ty, k * n, &mut rng);
        let x = floats(&mut rng, rows * k, 2.0);
        let mut got = vec![0.0f32; rows * n];
        let path = vk
            .matmul_rows(&w, ty, k, n, rows, &x, &mut got, false)
            .unwrap();
        assert_eq!(path, MatmulPath::Scalar);
        let want = reference_rows(&w, ty, k, n, rows, &x);
        assert_close(
            &format!("{ty:?} batched rows={rows}"),
            &got,
            &want,
            1e-4,
            1e-4,
        );
    }
}

#[test]
fn cooperative_matrix_batched_product_matches_reference_when_available() {
    let Some(vk) = vulkan() else { return };
    for (k, n, rows) in [(256usize, 64usize, 32usize), (100, 37, 5), (48, 16, 1)] {
        let mut rng = Prng::new(3000 + k as u64);
        let w = weights(TensorType::F32, k * n, &mut rng);
        let x = floats(&mut rng, rows * k, 1.0);
        let mut got = vec![0.0f32; rows * n];
        let path = vk
            .matmul_rows(&w, TensorType::F32, k, n, rows, &x, &mut got, true)
            .unwrap();
        let want = reference_rows(&w, TensorType::F32, k, n, rows, &x);
        if vk.cooperative_matrix_enabled() {
            assert_eq!(path, MatmulPath::CooperativeMatrix);
            // F16 inputs: relative error of a few units in the last place of F16.
            assert_close(
                &format!("cooperative F32 k={k} n={n} rows={rows}"),
                &got,
                &want,
                2e-2,
                2e-2,
            );
        } else {
            assert_eq!(path, MatmulPath::Scalar);
            assert_close(
                &format!("scalar fallback F32 k={k} n={n} rows={rows}"),
                &got,
                &want,
                1e-4,
                1e-4,
            );
        }
    }
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let s = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(a, b)| a * s * b).collect()
}

#[test]
fn device_resident_feed_forward_matches_reference_in_one_submission() {
    let Some(vk) = vulkan() else { return };
    let (d, ff) = (256usize, 512usize);
    for (i, ty) in [
        TensorType::F32,
        TensorType::Q8_0,
        TensorType::Q4_K,
        TensorType::Q5_K,
        TensorType::Q6_K,
    ]
    .into_iter()
    .enumerate()
    {
        let mut rng = Prng::new(4000 + i as u64);
        let norm: Vec<f32> = floats(&mut rng, d, 0.5).iter().map(|v| v + 1.0).collect();
        let gate = weights(ty, d * ff, &mut rng);
        let up = weights(ty, d * ff, &mut rng);
        let down = weights(ty, ff * d, &mut rng);
        let x0 = floats(&mut rng, d, 1.0);
        let eps = 1e-5;

        let xn = rmsnorm(&x0, &norm, eps);
        let g = reference_rows(&gate, ty, d, ff, 1, &xn);
        let u = reference_rows(&up, ty, d, ff, 1, &xn);
        let h: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(a, b)| (a / (1.0 + (-a).exp())) * b)
            .collect();
        let dwn = reference_rows(&down, ty, ff, d, 1, &h);
        let want: Vec<f32> = x0.iter().zip(&dwn).map(|(a, b)| a + b).collect();

        let before = vk.graph_submissions();
        let mut x = x0.clone();
        let w = FfnWeights {
            norm: &norm,
            gate: (&gate, ty),
            up: (&up, ty),
            down: (&down, ty),
            n_embd: d,
            n_ff: ff,
            eps,
        };
        assert!(vk.ffn_silu_resident(&w, &mut x).unwrap());
        assert_eq!(
            vk.graph_submissions(),
            before + 1,
            "one submission per block"
        );
        assert_close(
            &format!("resident feed-forward {ty:?}"),
            &x,
            &want,
            2e-3,
            2e-3,
        );
    }
}

#[test]
fn device_resident_feed_forward_declines_unsupported_weight_types() {
    let Some(vk) = vulkan() else { return };
    let (d, ff) = (256usize, 256usize);
    let mut rng = Prng::new(5000);
    let norm = vec![1.0f32; d];
    let q4_0 = random_tensor_bytes(TensorType::Q4_0, d * ff, &mut rng, 0.5, -0.25).unwrap();
    let x0 = floats(&mut rng, d, 1.0);
    let mut x = x0.clone();
    let w = FfnWeights {
        norm: &norm,
        gate: (&q4_0, TensorType::IQ4_NL),
        up: (&q4_0, TensorType::IQ4_NL),
        down: (&q4_0, TensorType::IQ4_NL),
        n_embd: d,
        n_ff: ff,
        eps: 1e-5,
    };
    assert!(!vk.ffn_silu_resident(&w, &mut x).unwrap());
    assert_eq!(x, x0, "declined block leaves the input unchanged");
}

#[test]
fn synthetic_model_forward_uses_the_device_resident_feed_forward_block() {
    use artificer_core::{ForwardScratch, KvCache, LlamaModel};
    use gguf::synth::SynthModel;
    use gguf::GgufModel;

    let Some(vk) = vulkan() else { return };
    let spec = SynthModel {
        matrix_type: TensorType::Q8_0,
        fallback_type: TensorType::Q8_0,
        embd_type: TensorType::Q8_0,
        output_type: TensorType::Q8_0,
        n_layer: 2,
        seed: 6000,
        ..SynthModel::with_shape(256, 4, 2)
    };
    let model =
        LlamaModel::from_gguf(GgufModel::from_bytes(spec.build().unwrap()).unwrap()).unwrap();
    let mut cache = KvCache::new(&model.config);
    let mut scratch = ForwardScratch::new(&model);
    let before = vk.graph_submissions();
    for (pos, t) in [1u32, 40, 41].into_iter().enumerate() {
        model
            .forward(t, pos, &mut cache, None, &mut scratch, true, &vk)
            .unwrap();
    }
    let used = vk.graph_submissions() - before;
    eprintln!("device-resident feed-forward submissions over 3 tokens x 2 layers: {used}");
    assert_eq!(
        used, 6,
        "each layer's feed-forward block should run as one device submission"
    );
}

#[test]
fn q3_k_products_match_cpu_backend_and_reference() {
    let Some(vk) = vulkan() else { return };
    let ty = TensorType::Q3_K;
    for (k, n) in [(512usize, 70usize), (256, 3)] {
        let mut rng = Prng::new(9000 + k as u64);
        let w = weights(ty, k * n, &mut rng);
        let x = floats(&mut rng, k, 2.0);
        let mut got = vec![0.0f32; n];
        vk.matmul_vec(&w, ty, k, n, &x, &mut got).unwrap();
        let want = reference_rows(&w, ty, k, n, 1, &x);
        assert_close(&format!("Q3_K matvec k={k} n={n}"), &got, &want, 1e-4, 1e-4);

        // Direct check against the CPU backend, which dequantizes Q3_K correctly.
        let mut cpu = vec![0.0f32; n];
        CpuBackend.matmul_vec(&w, ty, k, n, &x, &mut cpu).unwrap();
        let scale = cpu.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-3);
        let d = got
            .iter()
            .zip(&cpu)
            .fold(0.0f32, |m, (g, c)| m.max((g - c).abs()))
            / scale;
        eprintln!("Q3_K matvec k={k} n={n} vs CPU backend: difference / scale = {d:.3e}");
        assert!(
            d <= 1e-1,
            "Q3_K matvec k={k} n={n} differs from the CPU backend: {d:.3e}"
        );
    }
    let (k, n, rows) = (256usize, 37usize, 5usize);
    let mut rng = Prng::new(9100);
    let w = weights(ty, k * n, &mut rng);
    let x = floats(&mut rng, rows * k, 2.0);
    let mut got = vec![0.0f32; rows * n];
    vk.matmul_rows(&w, ty, k, n, rows, &x, &mut got, false)
        .unwrap();
    let want = reference_rows(&w, ty, k, n, rows, &x);
    assert_close("Q3_K batched rows=5", &got, &want, 1e-4, 1e-4);
    let mut cpu = vec![0.0f32; rows * n];
    for r in 0..rows {
        CpuBackend
            .matmul_vec(
                &w,
                ty,
                k,
                n,
                &x[r * k..(r + 1) * k],
                &mut cpu[r * n..(r + 1) * n],
            )
            .unwrap();
    }
    let scale = cpu.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-3);
    let d = got
        .iter()
        .zip(&cpu)
        .fold(0.0f32, |m, (g, c)| m.max((g - c).abs()))
        / scale;
    eprintln!("Q3_K batched vs CPU backend: difference / scale = {d:.3e}");
    assert!(
        d <= 1e-1,
        "Q3_K batched product differs from the CPU backend: {d:.3e}"
    );
}
