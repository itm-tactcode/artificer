//! Experimental Vulkan compute backend: Q4_0 matrix-vector and batched products, and
//! cooperative-matrix batched products for quantized weights.
//!
//! The GPU tests skip (with a message) when no Vulkan 1.3 compute device is available, unless
//! ARTIFICER_VULKAN_REQUIRE_DEVICE=1 is set, in which case a missing device fails the test.

#![cfg(feature = "vulkan")]

use artificer_core::backend::vulkan::MatmulPath;

use artificer_core::{Backend, CpuBackend, ForwardScratch, KvCache, LlamaModel, VulkanBackend};
use gguf::synth::{random_tensor_bytes, Prng, SynthModel};
use gguf::{GgufModel, TensorType};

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
fn dequant_ref(data: &[u8], ty: TensorType, elem_offset: usize, n: usize) -> Vec<f32> {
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
        TensorType::Q4_0 => {
            for b in 0..n / 32 {
                let base = (elem_offset / 32 + b) * 18;
                let d = f16(data, base);
                for j in 0..16 {
                    let q = data[base + 2 + j];
                    out[b * 32 + j] = ((q & 0xF) as i32 - 8) as f32 * d;
                    out[b * 32 + 16 + j] = ((q >> 4) as i32 - 8) as f32 * d;
                }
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

fn dequant_all(w: &[u8], ty: TensorType, n: usize) -> Vec<f32> {
    dequant_ref(w, ty, 0, n)
}

fn weights(ty: TensorType, n: usize, rng: &mut Prng) -> Vec<u8> {
    match ty {
        TensorType::Q2_K | TensorType::Q3_K => {
            let (ts, d_off) = if ty == TensorType::Q2_K {
                (84usize, 80usize)
            } else {
                (110usize, 108usize)
            };
            let mut v: Vec<u8> = (0..n / 256 * ts).map(|_| rng.next_u8()).collect();
            for blk in v.chunks_mut(ts) {
                blk[d_off..d_off + 2].copy_from_slice(&half_bits(0.01).to_le_bytes());
                if ty == TensorType::Q2_K {
                    blk[82..84].copy_from_slice(&half_bits(0.02).to_le_bytes());
                }
            }
            v
        }
        _ => random_tensor_bytes(ty, n, rng, 0.5, -0.25).unwrap(),
    }
}

fn half_bits(f: f32) -> u16 {
    gguf::synth::f16_bits(f)
}

fn f16_value(h: u16) -> f32 {
    let sign = if h >> 15 == 1 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as f32;
    if exp == 0 {
        sign * man * 2f32.powi(-24)
    } else {
        sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15)
    }
}

/// Round to F16 (round to nearest even) and back, as the device conversion does.
fn to_f16(v: f32) -> f32 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = bits & 0x7f_ffff;
    let h = if exp >= 31 {
        sign | 0x7c00
    } else if exp <= 0 {
        if exp < -10 {
            sign
        } else {
            let m = man | 0x80_0000;
            let shift = (14 - exp) as u32;
            let mut q = (m >> shift) as u16;
            let rem = m & ((1 << shift) - 1);
            let halfway = 1 << (shift - 1);
            if rem > halfway || (rem == halfway && q & 1 == 1) {
                q += 1;
            }
            sign | q
        }
    } else {
        let mut q = ((exp as u32) << 10) | (man >> 13);
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && q & 1 == 1) {
            q += 1;
        }
        sign | q as u16
    };
    f16_value(h)
}

/// Reference product with dequantized weights and an f64 dot product.
fn reference_rows(
    w: &[u8],
    ty: TensorType,
    k: usize,
    n: usize,
    rows: usize,
    x: &[f32],
) -> Vec<f32> {
    let decoded = dequant_all(w, ty, n * k);
    let mut out = vec![0.0f32; rows * n];
    for r in 0..rows {
        for j in 0..n {
            let s: f64 = decoded[j * k..(j + 1) * k]
                .iter()
                .zip(&x[r * k..(r + 1) * k])
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            out[r * n + j] = s as f32;
        }
    }
    out
}

/// Reference product as the cooperative-matrix path computes it: weights and activations
/// rounded to F16, f64 accumulation.
fn reference_rows_f16(
    w: &[u8],
    ty: TensorType,
    k: usize,
    n: usize,
    rows: usize,
    x: &[f32],
) -> Vec<f32> {
    let decoded = dequant_all(w, ty, n * k);
    let mut out = vec![0.0f32; rows * n];
    for r in 0..rows {
        for j in 0..n {
            let s: f64 = decoded[j * k..(j + 1) * k]
                .iter()
                .zip(&x[r * k..(r + 1) * k])
                .map(|(&a, &b)| to_f16(a) as f64 * to_f16(b) as f64)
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

const QUANT_TYPES: [TensorType; 10] = [
    TensorType::Q4_0,
    TensorType::Q4_1,
    TensorType::Q5_0,
    TensorType::Q5_1,
    TensorType::Q8_0,
    TensorType::Q2_K,
    TensorType::Q3_K,
    TensorType::Q4_K,
    TensorType::Q5_K,
    TensorType::Q6_K,
];

#[test]
fn q4_0_matvec_matches_dequantized_reference() {
    let Some(vk) = vulkan() else { return };
    for (k, n) in [(512usize, 70usize), (256, 3), (32, 1)] {
        let mut rng = Prng::new(8000 + k as u64);
        let w = weights(TensorType::Q4_0, k * n, &mut rng);
        let x = floats(&mut rng, k, 2.0);
        let mut got = vec![0.0f32; n];
        vk.matmul_vec(&w, TensorType::Q4_0, k, n, &x, &mut got)
            .unwrap();
        let want = reference_rows(&w, TensorType::Q4_0, k, n, 1, &x);
        assert_close(&format!("Q4_0 matvec k={k} n={n}"), &got, &want, 1e-4, 1e-4);
        let mut cpu = vec![0.0f32; n];
        CpuBackend
            .matmul_vec(&w, TensorType::Q4_0, k, n, &x, &mut cpu)
            .unwrap();
        let d = rel_diff(&got, &cpu);
        assert!(d <= 1e-1, "Q4_0 matvec differs from CPU: {d:.3e}");
    }
}

#[test]
fn q4_0_batched_product_matches_dequantized_reference() {
    let Some(vk) = vulkan() else { return };
    for (k, n, rows) in [(256usize, 37usize, 5usize), (512, 16, 20)] {
        let mut rng = Prng::new(8100 + rows as u64);
        let w = weights(TensorType::Q4_0, k * n, &mut rng);
        let x = floats(&mut rng, rows * k, 2.0);
        let mut got = vec![0.0f32; rows * n];
        let path = vk
            .matmul_rows(&w, TensorType::Q4_0, k, n, rows, &x, &mut got, false)
            .unwrap();
        assert_eq!(path, MatmulPath::Scalar);
        let want = reference_rows(&w, TensorType::Q4_0, k, n, rows, &x);
        assert_close(
            &format!("Q4_0 batched k={k} n={n} rows={rows}"),
            &got,
            &want,
            1e-4,
            1e-4,
        );
    }
}

#[test]
fn quantized_to_f16_conversion_matches_reference() {
    let Some(vk) = vulkan() else { return };
    for (i, ty) in QUANT_TYPES.into_iter().enumerate() {
        for (k, n) in [(256usize, 37usize), (512, 16)] {
            let mut rng = Prng::new(8200 + i as u64 * 10 + k as u64);
            let w = weights(ty, k * n, &mut rng);
            let got = vk.dequantize_to_f16(&w, ty, k, n).unwrap();
            let kpad = k.next_multiple_of(16);
            let npad = n.next_multiple_of(16);
            assert_eq!(got.len(), kpad * npad, "{ty:?}: padded size");

            let decoded = dequant_all(&w, ty, n * k);
            let mut want = vec![0.0f32; kpad * npad];
            for j in 0..n {
                for c in 0..k {
                    want[j * kpad + c] = to_f16(decoded[j * k + c]);
                }
            }
            let bad: Vec<String> = (0..got.len())
                .filter(|&i| got[i] != want[i])
                .take(12)
                .map(|i| format!("{}:{} got {} want {}", i / kpad, i % kpad, got[i], want[i]))
                .collect();
            assert!(
                bad.is_empty(),
                "{ty:?} conversion k={k} n={n}: {}",
                bad.join(", ")
            );
        }
    }
}

#[test]
fn quantized_cooperative_matrix_products_match_reference_when_available() {
    let Some(vk) = vulkan() else { return };
    for (i, ty) in QUANT_TYPES.into_iter().enumerate() {
        for (k, n, rows) in [(256usize, 64usize, 32usize), (512, 37, 5), (256, 16, 1)] {
            let mut rng = Prng::new(8300 + i as u64 * 10 + rows as u64);
            let w = weights(ty, k * n, &mut rng);
            let x = floats(&mut rng, rows * k, 1.0);
            let mut got = vec![0.0f32; rows * n];
            let path = vk
                .matmul_rows(&w, ty, k, n, rows, &x, &mut got, true)
                .unwrap();
            let label = format!("{ty:?} cooperative k={k} n={n} rows={rows}");
            if vk.cooperative_matrix_enabled() {
                assert_eq!(path, MatmulPath::CooperativeMatrix, "{label}");
                // F16 inputs: relative error of a few units in the last place of F16.
                let want = reference_rows_f16(&w, ty, k, n, rows, &x);
                assert_close(&label, &got, &want, 2e-2, 2e-2);
                let exact = reference_rows(&w, ty, k, n, rows, &x);
                assert_close(&format!("{label} vs dequantized"), &got, &exact, 2e-2, 2e-2);
            } else {
                assert_eq!(path, MatmulPath::Scalar, "{label}");
                let want = reference_rows(&w, ty, k, n, rows, &x);
                assert_close(&format!("{label} scalar fallback"), &got, &want, 1e-4, 1e-4);
            }
            // Against the CPU kernel, whose quantized products first quantize activations.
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
            let d = rel_diff(&got, &cpu);
            assert!(d <= 1e-1, "{label} differs from CPU: {d:.3e}");
            // The scalar path stays available when cooperative matrices are not requested.
            let mut scalar = vec![0.0f32; rows * n];
            let path = vk
                .matmul_rows(&w, ty, k, n, rows, &x, &mut scalar, false)
                .unwrap();
            assert_eq!(path, MatmulPath::Scalar);
            let want = reference_rows(&w, ty, k, n, rows, &x);
            assert_close(
                &format!("{ty:?} scalar k={k} n={n} rows={rows}"),
                &scalar,
                &want,
                1e-4,
                1e-4,
            );
        }
    }
}

fn spec(ty: TensorType, layers: u64, seed: u64) -> SynthModel {
    SynthModel {
        matrix_type: ty,
        fallback_type: ty,
        embd_type: ty,
        output_type: ty,
        n_layer: layers,
        seed,
        ..SynthModel::with_shape(256, 4, 2)
    }
}

fn load(spec: &SynthModel) -> LlamaModel {
    LlamaModel::from_gguf(GgufModel::from_bytes(spec.build().unwrap()).unwrap()).unwrap()
}

fn rel_diff(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-3);
    got.iter()
        .zip(want)
        .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()))
        / scale
}

const TOKENS: [u32; 8] = [1, 40, 41, 42, 43, 44, 45, 46];

fn decode_all(model: &LlamaModel, backend: &dyn Backend, tokens: &[u32]) -> Vec<f32> {
    let mut cache = KvCache::new(&model.config);
    let mut scratch = ForwardScratch::new(model);
    let mut last = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        last = model
            .forward(t, pos, &mut cache, None, &mut scratch, true, backend)
            .unwrap()
            .unwrap()
            .to_vec();
    }
    last
}

#[test]
fn q4_0_model_uses_resident_layers_and_batched_prefill() {
    let Some(vk) = vulkan() else { return };
    let model = load(&spec(TensorType::Q4_0, 3, 8400));
    let layers = model.config.n_layer as u64;

    let mut cache = KvCache::new(&model.config);
    let mut scratch = ForwardScratch::new(&model);
    let before = vk.graph_submissions();
    let mut got = Vec::new();
    for (pos, &t) in TOKENS.iter().enumerate() {
        got = model
            .forward(t, pos, &mut cache, None, &mut scratch, true, &vk)
            .unwrap()
            .unwrap()
            .to_vec();
    }
    let used = vk.graph_submissions() - before;
    eprintln!("Q4_0 resident decode submissions over 8 tokens x {layers} layers: {used}");
    assert!(
        used <= TOKENS.len() as u64 * (layers + 2) && used >= TOKENS.len() as u64 * layers,
        "Q4_0 layers should run as whole resident layers, got {used} submissions"
    );
    let want = decode_all(&model, &CpuBackend, &TOKENS);
    let d = rel_diff(&got, &want);
    eprintln!("Q4_0 resident decode: logit difference / scale = {d:.3e}");
    assert!(d <= 1e-1, "Q4_0 resident decode differs from CPU: {d:.3e}");

    let mut batch_cache = KvCache::new(&model.config);
    let mut bs = ForwardScratch::new(&model);
    let before = vk.graph_submissions();
    let pre = model
        .prefill(&TOKENS, 0, &mut batch_cache, None, &mut bs, &vk)
        .unwrap()
        .to_vec();
    let used = vk.graph_submissions() - before;
    let d = rel_diff(&pre, &got);
    eprintln!("Q4_0 batched prefill: difference / scale = {d:.3e}; submissions {used}");
    assert!(
        d <= 1e-1,
        "Q4_0 batched prefill differs from token by token: {d:.3e}"
    );
    assert!(
        used <= layers + 2,
        "Q4_0 batched prefill should run each layer in one submission, got {used}"
    );
    assert_eq!(batch_cache.len, cache.len);
}

#[test]
fn quantized_prefill_uses_cooperative_matrix_when_available() {
    let Some(vk) = vulkan() else { return };
    for (i, ty) in [
        TensorType::Q4_0,
        TensorType::Q8_0,
        TensorType::Q4_K,
        TensorType::Q6_K,
    ]
    .into_iter()
    .enumerate()
    {
        let model = load(&spec(ty, 2, 8500 + i as u64));
        let mut cache = KvCache::new(&model.config);
        let mut scratch = ForwardScratch::new(&model);
        let before = vk.resident_cooperative_products();
        let got = model
            .prefill(&TOKENS, 0, &mut cache, None, &mut scratch, &vk)
            .unwrap_or_else(|e| {
                panic!(
                    "{ty:?} prefill failed (resident={} coop_enabled={} coop_products={} submits={}): {e}",
                    std::env::var("ARTIFICER_VULKAN_RESIDENT").unwrap_or_else(|_| "1".into()),
                    vk.cooperative_matrix_enabled(),
                    vk.resident_cooperative_products(),
                    vk.graph_submissions()
                )
            })
            .to_vec();
        let coop = vk.resident_cooperative_products() - before;
        let want = decode_all(&model, &CpuBackend, &TOKENS);
        let d = rel_diff(&got, &want);
        eprintln!(
            "{ty:?} prefill: cooperative products {coop}; logit difference / scale = {d:.3e}"
        );
        if vk.cooperative_matrix_enabled() {
            assert!(
                coop > 0,
                "{ty:?} prefill should use cooperative-matrix products"
            );
        } else {
            assert_eq!(
                coop, 0,
                "{ty:?}: no cooperative products without the feature"
            );
        }
        assert!(d <= 1e-1, "{ty:?} prefill differs from CPU: {d:.3e}");
    }
}
