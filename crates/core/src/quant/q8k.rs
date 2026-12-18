//! Q8_K activation quantization + Q4_K × Q8_K integer vec_dot (ggml-compatible).
//!
//! Quantizing the shared activation once per matvec turns every weight-row dot into
//! an int8×nibble reduction plus scale/min correction — the main CPU lever llama.cpp uses.

use super::blocks::{get_scale_min_k4, BLOCK_Q4_K, BLOCK_Q8_K, QK_K};
use super::half::f16_to_f32;
use super::simd::cpu_features;
use crate::error::{CoreError, Result};

/// One ggml `block_q8_K` (292 bytes): d + qs[256] + bsums[16].
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
}

const _: () = assert!(std::mem::size_of::<BlockQ8K>() == BLOCK_Q8_K);

/// Quantize `x` (len multiple of 256) into ggml Q8_K blocks.
pub(crate) fn quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    debug_assert_eq!(x.len() % QK_K, 0);
    debug_assert_eq!(out.len(), x.len() / QK_K);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if cpu_features().avx2_fma() {
            // SAFETY: AVX2 and FMA, everything the kernel enables, were detected at run time by
            // `cpu_features()`.
            unsafe { quantize_row_q8_k_avx2(x, out) };
            return;
        }
    }
    quantize_row_q8_k_scalar(x, out);
}

fn quantize_row_q8_k_scalar(x: &[f32], out: &mut [BlockQ8K]) {
    for (bi, block) in out.iter_mut().enumerate() {
        let xb = &x[bi * QK_K..(bi + 1) * QK_K];
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            block.d = 0.0;
            block.qs.fill(0);
            block.bsums.fill(0);
            continue;
        }
        // ggml quantize_row_q8_K_ref: iscale = -127/max; d = 1/iscale
        let iscale = -127.0 / max;
        for j in 0..QK_K {
            let mut v = nearest_int(iscale * xb[j]);
            if v > 127 {
                v = 127;
            }
            if v < -127 {
                v = -127;
            }
            block.qs[j] = v as i8;
        }
        for j in 0..(QK_K / 16) {
            let mut sum = 0i32;
            for ii in 0..16 {
                sum += block.qs[j * 16 + ii] as i32;
            }
            block.bsums[j] = sum as i16;
        }
        block.d = 1.0 / iscale;
    }
}

/// AVX2 Q8_K act quant: SIMD amax + pack + bsums (paid once per Q4/Q6 matvec).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_row_q8_k_avx2(x: &[f32], out: &mut [BlockQ8K]) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let sign = _mm256_set1_ps(-0.0);
    for (bi, block) in out.iter_mut().enumerate() {
        let xb = x.as_ptr().add(bi * QK_K);
        // Find signed value with largest abs (ggml q8_K).
        let mut max_abs = 0.0f32;
        let mut max_val = 0.0f32;
        let mut j = 0usize;
        while j < QK_K {
            let v = _mm256_loadu_ps(xb.add(j));
            let ax = _mm256_andnot_ps(sign, v);
            let mut tmp = [0.0f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), ax);
            let mut vals = [0.0f32; 8];
            _mm256_storeu_ps(vals.as_mut_ptr(), v);
            for lane in 0..8 {
                if tmp[lane] > max_abs {
                    max_abs = tmp[lane];
                    max_val = vals[lane];
                }
            }
            j += 8;
        }
        if max_abs == 0.0 {
            block.d = 0.0;
            block.qs.fill(0);
            block.bsums.fill(0);
            continue;
        }
        let iscale = -127.0 / max_val;
        block.d = 1.0 / iscale;
        let mul = _mm256_set1_ps(iscale);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let mut off = 0usize;
        while off < QK_K {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(xb.add(off)), mul);
            let v1 = _mm256_mul_ps(_mm256_loadu_ps(xb.add(off + 8)), mul);
            let v2 = _mm256_mul_ps(_mm256_loadu_ps(xb.add(off + 16)), mul);
            let v3 = _mm256_mul_ps(_mm256_loadu_ps(xb.add(off + 24)), mul);
            let r0 = _mm256_round_ps(v0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let r1 = _mm256_round_ps(v1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let r2 = _mm256_round_ps(v2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let r3 = _mm256_round_ps(v3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let i0 = _mm256_cvtps_epi32(r0);
            let i1 = _mm256_cvtps_epi32(r1);
            let i2 = _mm256_cvtps_epi32(r2);
            let i3 = _mm256_cvtps_epi32(r3);
            let p01 = _mm256_packs_epi32(i0, i1);
            let p23 = _mm256_packs_epi32(i2, i3);
            let packed = _mm256_packs_epi16(p01, p23);
            let ordered = _mm256_permutevar8x32_epi32(packed, perm);
            // Clamp to [-127, 127] (packs can briefly hit -128).
            let lo = _mm256_set1_epi8(-127i8 as u8 as i8);
            let hi = _mm256_set1_epi8(127);
            let clamped = _mm256_max_epi8(_mm256_min_epi8(ordered, hi), lo);
            _mm256_storeu_si256(block.qs.as_mut_ptr().add(off) as *mut __m256i, clamped);
            off += 32;
        }
        // bsums: 16 groups of 16 i8 → i16
        for g in 0..(QK_K / 16) {
            let v = _mm_loadu_si128(block.qs.as_ptr().add(g * 16) as *const __m128i);
            let lo = _mm256_cvtepi8_epi16(v);
            let mut tmp = [0i16; 16];
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, lo);
            let mut sum = 0i32;
            for t in tmp.iter() {
                sum += *t as i32;
            }
            block.bsums[g] = sum as i16;
        }
    }
}

#[inline]
fn nearest_int(f: f32) -> i32 {
    // ggml nearest_int for |f| <= ~4e6
    let i = (f + 12582912.0).to_bits() as i32;
    (i & 0x007f_ffff) - 0x0040_0000
}

/// Allocate + quantize activations for a Q4_K matvec (`k` multiple of 256).
#[allow(dead_code)]
pub(crate) fn quantize_activations_q8_k(x: &[f32]) -> Result<Vec<BlockQ8K>> {
    if !x.len().is_multiple_of(QK_K) {
        return Err(CoreError::Shape(format!(
            "Q8_K quant: k={} not multiple of {QK_K}",
            x.len()
        )));
    }
    let nb = x.len() / QK_K;
    let mut out = vec![
        BlockQ8K {
            d: 0.0,
            qs: [0; QK_K],
            bsums: [0; QK_K / 16],
        };
        nb
    ];
    quantize_row_q8_k(x, &mut out);
    Ok(out)
}

/// Integer Q4_K × Q8_K dot for one weight row (`elem_offset` in elements, `k` multiple of 256).
pub(crate) fn vec_dot_q4_k_q8_k(
    weight: &[u8],
    elem_offset: usize,
    k: usize,
    y: &[BlockQ8K],
) -> Result<f32> {
    let start_block = elem_offset / QK_K;
    let nb = k / QK_K;
    if y.len() < nb {
        return Err(CoreError::Shape("Q8_K act too short".into()));
    }
    let feat = cpu_features();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if feat.avx512_vnni_avx2_fma() {
            // SAFETY: AVX-512 F/BW/VL/VNNI, AVX2 and FMA, everything the kernel enables, were
            // detected at run time by `cpu_features()`. It bounds-checks `weight` and `y`.
            return unsafe { vec_dot_q4_k_q8_k_avx512_zmm(weight, start_block, nb, y) };
        }
        if feat.avx2_fma() {
            // SAFETY: AVX2 and FMA, everything the kernel enables, were detected at run time by
            // `cpu_features()`. It bounds-checks `weight` and `y`.
            return unsafe { vec_dot_q4_k_q8_k_avx2(weight, start_block, nb, y) };
        }
    }
    let _ = feat;
    vec_dot_q4_k_q8_k_scalar(weight, start_block, nb, y)
}

fn vec_dot_q4_k_q8_k_scalar(
    weight: &[u8],
    start_block: usize,
    nb: usize,
    y: &[BlockQ8K],
) -> Result<f32> {
    let mut sum = 0.0f32;
    for b in 0..nb {
        let base = (start_block + b) * BLOCK_Q4_K;
        if base + BLOCK_Q4_K > weight.len() {
            return Err(CoreError::Shape("Q4_K OOB".into()));
        }
        let d = f16_to_f32(u16::from_le_bytes([weight[base], weight[base + 1]]));
        let min = f16_to_f32(u16::from_le_bytes([weight[base + 2], weight[base + 3]]));
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&weight[base + 4..base + 16]);
        let q = &weight[base + 16..base + 144];
        let yb = &y[b];
        let d8 = yb.d;

        let mut is = 0usize;
        let mut q_off = 0usize;
        let mut x_off = 0usize;
        let mut bs_off = 0usize;
        for _ in 0..(QK_K / 64) {
            let (sc, m) = get_scale_min_k4(is, &scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let (sc, m) = get_scale_min_k4(is + 1, &scales);
            let d2 = d * sc as f32;
            let m2 = min * m as f32;

            let mut sumi1 = 0i32;
            let mut sumi2 = 0i32;
            for l in 0..32 {
                let q4 = q[q_off + l];
                sumi1 += (q4 & 0x0F) as i32 * yb.qs[x_off + l] as i32;
                sumi2 += (q4 >> 4) as i32 * yb.qs[x_off + 32 + l] as i32;
            }
            let bsum1 = yb.bsums[bs_off] as i32 + yb.bsums[bs_off + 1] as i32;
            let bsum2 = yb.bsums[bs_off + 2] as i32 + yb.bsums[bs_off + 3] as i32;
            sum += d8 * (d1 * sumi1 as f32 - m1 * bsum1 as f32);
            sum += d8 * (d2 * sumi2 as f32 - m2 * bsum2 as f32);

            q_off += 32;
            x_off += 64;
            bs_off += 4;
            is += 2;
        }
    }
    Ok(sum)
}

/// ggml-style scale shuffle: replicate scale index `i` across 32 i16 lanes as bytes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn get_scale_shuffle_k4(i: usize) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    static K_SHUFFLE_GGML: [u8; 256] = [
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
        2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
        4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
        6, 7, 6, 7, 6, 7, 6, 7, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10,
        11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 12, 13, 12, 13, 12, 13,
        12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12,
        13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
        14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
    ];
    _mm256_loadu_si256(K_SHUFFLE_GGML.as_ptr().add(i * 32) as *const __m256i)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn hsum_float_8(x: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let mut res = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    _mm_cvtss_f32(res)
}

/// Unpack Q4_K packed scales into 8 scales + 8 mins (ggml utmp layout).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn unpack_q4k_scales_mins(scales12: &[u8]) -> [u32; 4] {
    const KMASK1: u32 = 0x3f3f_3f3f;
    const KMASK2: u32 = 0x0f0f_0f0f;
    const KMASK3: u32 = 0x0303_0303;
    let mut utmp = [0u32; 4];
    // scales12 is 12 bytes
    utmp[0] = u32::from_le_bytes([scales12[0], scales12[1], scales12[2], scales12[3]]);
    utmp[1] = u32::from_le_bytes([scales12[4], scales12[5], scales12[6], scales12[7]]);
    utmp[2] = u32::from_le_bytes([scales12[8], scales12[9], scales12[10], scales12[11]]);
    utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
    let uaux = utmp[1] & KMASK1;
    utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
    utmp[2] = uaux;
    utmp[0] &= KMASK1;
    utmp
}

/// ggml-style Q4_K×Q8_K: integer scale apply + YMM accumulate (no per-32 hsum).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q4_k_q8_k_avx2(
    weight: &[u8],
    start_block: usize,
    nb: usize,
    y: &[BlockQ8K],
) -> Result<f32> {
    use std::arch::x86_64::*;

    let m4 = _mm256_set1_epi8(0x0F);
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();

    for b in 0..nb {
        let base = (start_block + b) * BLOCK_Q4_K;
        if base + BLOCK_Q4_K > weight.len() {
            return Err(CoreError::Shape("Q4_K OOB".into()));
        }
        let d = f16_to_f32(u16::from_le_bytes([weight[base], weight[base + 1]]));
        let dmin = -f16_to_f32(u16::from_le_bytes([weight[base + 2], weight[base + 3]]));
        let d = d * y[b].d;
        let dmin = dmin * y[b].d;

        let utmp = unpack_q4k_scales_mins(&weight[base + 4..base + 16]);
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));
        let q8sums = _mm256_loadu_si256(y[b].bsums.as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8sums, 0),
            _mm256_extracti128_si256(q8sums, 1),
        );
        let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        let scales = _mm256_set_m128i(sc128, sc128);

        let mut q4 = weight.as_ptr().add(base + 16);
        let mut q8 = y[b].qs.as_ptr();
        let mut sumi = _mm256_setzero_si256();

        for j in 0..(QK_K / 64) {
            let scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            let scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));

            let q4bits = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            let q8l = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let mut p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            let q8h = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let mut p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }

        let vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
    }

    let mut acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    Ok(hsum_float_8(acc) + _mm_cvtss_f32(acc_m))
}

/// Main's AVX-512 VNNI-tier kernel before 0.2 hotspot 3: the same 256-bit ggml structure as
/// `vec_dot_q4_k_q8_k_avx2` (its VNNI note below explains why it never used `vpdpbusd`). Test-only now:
/// the bit-exact reference and microbench baseline for `vec_dot_q4_k_q8_k_avx512_zmm`.
#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q4_k_q8_k_avx512_vnni(
    weight: &[u8],
    start_block: usize,
    nb: usize,
    y: &[BlockQ8K],
) -> Result<f32> {
    use std::arch::x86_64::*;

    let m4 = _mm256_set1_epi8(0x0F);
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();

    for b in 0..nb {
        let base = (start_block + b) * BLOCK_Q4_K;
        if base + BLOCK_Q4_K > weight.len() {
            return Err(CoreError::Shape("Q4_K OOB".into()));
        }
        let d = f16_to_f32(u16::from_le_bytes([weight[base], weight[base + 1]])) * y[b].d;
        let dmin = -f16_to_f32(u16::from_le_bytes([weight[base + 2], weight[base + 3]])) * y[b].d;

        let utmp = unpack_q4k_scales_mins(&weight[base + 4..base + 16]);
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));
        let q8sums = _mm256_loadu_si256(y[b].bsums.as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8sums, 0),
            _mm256_extracti128_si256(q8sums, 1),
        );
        let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        let scales = _mm256_set_m128i(sc128, sc128);

        let mut q4 = weight.as_ptr().add(base + 16);
        let mut q8 = y[b].qs.as_ptr();
        let mut sumi = _mm256_setzero_si256();

        for j in 0..(QK_K / 64) {
            let scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            let scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));

            let q4bits = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            let q8l = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            // VNNI: dpbusd gives 8×i32 (groups of 4). Need i16 pairs for scale madd.
            // Fall back to maddubs (same as ggml) — VNNI doesn't directly replace
            // maddubs→madd_epi16(scale) chain without regrouping. Use maddubs.
            let mut p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            let q8h = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let mut p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    let mut acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    Ok(hsum_float_8(acc) + _mm_cvtss_f32(acc_m))
}

/// 512-bit Q4_K×Q8_K kernel (0.2 hotspot 3): the 256-bit ggml structure above, two 32-byte
/// nibble groups per ZMM (low half = sub-block pair j, high half = pair j + 1) and VNNI
/// `vpdpwssd` for the scale multiply-accumulate. Each i32 lane sums the same four-product groups
/// as the 256-bit kernel and the halves are added in integers before the one per-block
/// float FMA, so the result is bit-identical to `vec_dot_q4_k_q8_k_avx2`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q4_k_q8_k_avx512_zmm(
    weight: &[u8],
    start_block: usize,
    nb: usize,
    y: &[BlockQ8K],
) -> Result<f32> {
    use std::arch::x86_64::*;

    let m4 = _mm512_set1_epi8(0x0F);
    // Scale shuffles are the same for every block: hoist them. Pair p covers sub-blocks
    // 4p..4p+3: low nibbles use scales 4p (low half) and 4p + 2 (high half), high nibbles
    // 4p + 1 and 4p + 3.
    macro_rules! shuf {
        ($lo:expr, $hi:expr) => {
            _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(get_scale_shuffle_k4($lo)),
                get_scale_shuffle_k4($hi),
            )
        };
    }
    let ctrl = [(shuf!(0, 2), shuf!(1, 3)), (shuf!(4, 6), shuf!(5, 7))];
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();

    for b in 0..nb {
        let base = (start_block + b) * BLOCK_Q4_K;
        if base + BLOCK_Q4_K > weight.len() {
            return Err(CoreError::Shape("Q4_K OOB".into()));
        }
        let yb = &y[b];
        let d = f16_to_f32(u16::from_le_bytes([weight[base], weight[base + 1]])) * yb.d;
        let dmin = -f16_to_f32(u16::from_le_bytes([weight[base + 2], weight[base + 3]])) * yb.d;

        let utmp = unpack_q4k_scales_mins(&weight[base + 4..base + 16]);
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));
        let q8sums = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8sums, 0),
            _mm256_extracti128_si256(q8sums, 1),
        );
        let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        // The eight 6-bit scales as i16, repeated in every 128-bit lane for vpshufb.
        let scales = _mm512_broadcast_i32x4(_mm256_extracti128_si256(mins_and_scales, 0));

        let q4 = weight.as_ptr().add(base + 16);
        let q8 = yb.qs.as_ptr();
        let mut sumi = _mm512_setzero_si512();
        for (p, &(sl, sh)) in ctrl.iter().enumerate() {
            let scale_l = _mm512_shuffle_epi8(scales, sl);
            let scale_h = _mm512_shuffle_epi8(scales, sh);

            let q4bits = _mm512_loadu_si512(q4.add(64 * p) as *const __m512i);
            let q4l = _mm512_and_si512(q4bits, m4);
            let q4h = _mm512_and_si512(_mm512_srli_epi16::<4>(q4bits), m4);

            let q8p = q8.add(128 * p);
            let q8l = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_loadu_si256(q8p as *const __m256i)),
                _mm256_loadu_si256(q8p.add(64) as *const __m256i),
            );
            let q8h = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_loadu_si256(q8p.add(32) as *const __m256i)),
                _mm256_loadu_si256(q8p.add(96) as *const __m256i),
            );
            sumi = _mm512_dpwssd_epi32(sumi, scale_l, _mm512_maddubs_epi16(q4l, q8l));
            sumi = _mm512_dpwssd_epi32(sumi, scale_h, _mm512_maddubs_epi16(q4h, q8h));
        }
        let sumi = _mm256_add_epi32(
            _mm512_castsi512_si256(sumi),
            _mm512_extracti64x4_epi64::<1>(sumi),
        );
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    let mut acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    Ok(hsum_float_8(acc) + _mm_cvtss_f32(acc_m))
}

/// Weight rows (and activation rows) per call of [`vec_dot_q4_k_q8_k_4x4`].
pub(crate) const Q4K_TILE: usize = 4;

/// Kernel family of the 4×4 Q4_K×Q8_K tile. [`Q4kTileKernel::detected`] picks the same family
/// [`vec_dot_q4_k_q8_k`] picks on this CPU (so `ARTIFICER_SIMD` caps apply to both); tests force
/// each supported variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Q4kTileKernel {
    Scalar,
    Avx2,
    Avx512Vnni,
}

impl Q4kTileKernel {
    /// The family [`vec_dot_q4_k_q8_k`] dispatches to under the current `cpu_features()`.
    pub(crate) fn detected() -> Self {
        let feat = cpu_features();
        if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
            if feat.avx512_vnni_avx2_fma() {
                return Q4kTileKernel::Avx512Vnni;
            }
            if feat.avx2_fma() {
                return Q4kTileKernel::Avx2;
            }
        }
        Q4kTileKernel::Scalar
    }

    /// Whether this CPU (after `ARTIFICER_SIMD` / `ARTIFICER_DISABLE_FMA` caps) can run `self`.
    #[allow(dead_code)]
    pub(crate) fn supported(self) -> bool {
        let feat = cpu_features();
        let x86 = cfg!(any(target_arch = "x86", target_arch = "x86_64"));
        match self {
            Q4kTileKernel::Scalar => true,
            Q4kTileKernel::Avx2 => x86 && feat.avx2_fma(),
            Q4kTileKernel::Avx512Vnni => x86 && feat.avx512_vnni_avx2_fma(),
        }
    }
}

/// 4 activation rows × 4 consecutive weight rows of a Q4_K × Q8_K matmul: `out[a][w]` is
/// **bit-identical** to `vec_dot_q4_k_q8_k(weight, (w0 + w) * k, k, ys[a])`.
///
/// Each weight block's f16 scales, packed 6-bit scales/mins and nibbles are unpacked once per
/// tile and reused for all 4 activation rows (the per-cell kernel redoes that work for every
/// cell). Bit-identity holds because the integer partial sums are exact and every cell keeps the
/// per-cell kernel's f32 operations in the same order (the same 8-lane `acc` and 4-lane `acc_m`
/// FMAs per block and the same final reductions).
#[allow(dead_code)]
pub(crate) fn vec_dot_q4_k_q8_k_4x4(
    weight: &[u8],
    w0: usize,
    k: usize,
    ys: [&[BlockQ8K]; Q4K_TILE],
    out: &mut [[f32; Q4K_TILE]; Q4K_TILE],
) -> Result<()> {
    vec_dot_q4_k_q8_k_4x4_with(Q4kTileKernel::detected(), weight, w0, k, ys, out)
}

/// [`vec_dot_q4_k_q8_k_4x4`] with an explicit kernel family. An unsupported family is an error,
/// never undefined behaviour.
pub(crate) fn vec_dot_q4_k_q8_k_4x4_with(
    kernel: Q4kTileKernel,
    weight: &[u8],
    w0: usize,
    k: usize,
    ys: [&[BlockQ8K]; Q4K_TILE],
    out: &mut [[f32; Q4K_TILE]; Q4K_TILE],
) -> Result<()> {
    if !k.is_multiple_of(QK_K) {
        return Err(CoreError::Shape(format!(
            "Q4_K 4x4: k={k} not multiple of {QK_K}"
        )));
    }
    let nb = k / QK_K;
    let need = w0
        .checked_add(Q4K_TILE)
        .and_then(|r| r.checked_mul(nb))
        .and_then(|b| b.checked_mul(BLOCK_Q4_K));
    if need.is_none_or(|v| v > weight.len()) {
        return Err(CoreError::Shape("Q4_K OOB".into()));
    }
    if ys.iter().any(|y| y.len() < nb) {
        return Err(CoreError::Shape("Q8_K act too short".into()));
    }
    match kernel {
        Q4kTileKernel::Scalar => {
            q4k_q8k_4x4_scalar(weight, w0, nb, ys, out);
            Ok(())
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Q4kTileKernel::Avx2 if cpu_features().avx2_fma() => {
            // SAFETY: AVX2 and FMA, everything the kernel enables, were detected at run time by
            // `cpu_features()`; `weight` holds rows `w0..w0 + 4` and every `ys[a]` holds `nb`
            // blocks (checked above).
            unsafe { q4k_q8k_4x4_avx2(weight, w0, nb, ys, out) };
            Ok(())
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Q4kTileKernel::Avx512Vnni if cpu_features().avx512_vnni_avx2_fma() => {
            // SAFETY: AVX-512 F/BW/VL/VNNI, AVX2 and FMA, everything the kernel enables, were
            // detected at run time by `cpu_features()`; bounds checked above.
            unsafe { q4k_q8k_4x4_avx512_vnni(weight, w0, nb, ys, out) };
            Ok(())
        }
        _ => Err(CoreError::Shape(format!(
            "Q4_K 4x4: {kernel:?} kernel not supported on this CPU"
        ))),
    }
}

/// Scalar reference: the same f32 operation order per cell as `vec_dot_q4_k_q8_k_scalar`.
fn q4k_q8k_4x4_scalar(
    weight: &[u8],
    w0: usize,
    nb: usize,
    ys: [&[BlockQ8K]; Q4K_TILE],
    out: &mut [[f32; Q4K_TILE]; Q4K_TILE],
) {
    let mut sum = [[0.0f32; Q4K_TILE]; Q4K_TILE];
    for b in 0..nb {
        for w in 0..Q4K_TILE {
            let base = ((w0 + w) * nb + b) * BLOCK_Q4_K;
            let d = f16_to_f32(u16::from_le_bytes([weight[base], weight[base + 1]]));
            let min = f16_to_f32(u16::from_le_bytes([weight[base + 2], weight[base + 3]]));
            let mut scales = [0u8; 12];
            scales.copy_from_slice(&weight[base + 4..base + 16]);
            let q = &weight[base + 16..base + 144];
            // Unpacked once per tile: 8 (d * scale, min * m) pairs and the nibble split.
            let mut dm = [(0.0f32, 0.0f32); 8];
            for (is, v) in dm.iter_mut().enumerate() {
                let (sc, m) = get_scale_min_k4(is, &scales);
                *v = (d * sc as f32, min * m as f32);
            }
            let mut lo = [0u8; 128];
            let mut hi = [0u8; 128];
            for (i, &q4) in q.iter().enumerate() {
                lo[i] = q4 & 0x0F;
                hi[i] = q4 >> 4;
            }
            for (a, ya) in ys.iter().enumerate() {
                let yb = &ya[b];
                let d8 = yb.d;
                let s = &mut sum[a][w];
                for g in 0..(QK_K / 64) {
                    let (d1, m1) = dm[2 * g];
                    let (d2, m2) = dm[2 * g + 1];
                    let (q_off, x_off, bs_off) = (32 * g, 64 * g, 4 * g);
                    let mut sumi1 = 0i32;
                    let mut sumi2 = 0i32;
                    for l in 0..32 {
                        sumi1 += lo[q_off + l] as i32 * yb.qs[x_off + l] as i32;
                        sumi2 += hi[q_off + l] as i32 * yb.qs[x_off + 32 + l] as i32;
                    }
                    let bsum1 = yb.bsums[bs_off] as i32 + yb.bsums[bs_off + 1] as i32;
                    let bsum2 = yb.bsums[bs_off + 2] as i32 + yb.bsums[bs_off + 3] as i32;
                    *s += d8 * (d1 * sumi1 as f32 - m1 * bsum1 as f32);
                    *s += d8 * (d2 * sumi2 as f32 - m2 * bsum2 as f32);
                }
            }
        }
    }
    *out = sum;
}

/// The per-cell kernels' final reduction of the 4-lane mins accumulator, in the same order.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn hsum_acc_m(acc_m: std::arch::x86_64::__m128) -> f32 {
    use std::arch::x86_64::*;
    let mut acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    _mm_cvtss_f32(acc_m)
}

/// Q8_K block sums of one activation block, pairwise added (the per-cell kernels' `q8s`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn q8k_bsums_pairs(yb: &BlockQ8K) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let q8sums = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
    _mm_hadd_epi16(
        _mm256_extracti128_si256(q8sums, 0),
        _mm256_extracti128_si256(q8sums, 1),
    )
}

/// One Q4_K block's header, as the per-cell kernels decode it: `(d, -dmin, mins, scales)` with
/// `mins` the 8 mins as i16 and `scales` the 8 scales as i16 in both 128-bit halves.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn q4k_block_header(
    blk: &[u8],
) -> (
    f32,
    f32,
    std::arch::x86_64::__m128i,
    std::arch::x86_64::__m256i,
) {
    use std::arch::x86_64::*;
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmin = -f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let utmp = unpack_q4k_scales_mins(&blk[4..16]);
    let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
        utmp[3] as i32,
        utmp[2] as i32,
        utmp[1] as i32,
        utmp[0] as i32,
    ));
    let mins = _mm256_extracti128_si256(mins_and_scales, 1);
    let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
    (d, dmin, mins, _mm256_set_m128i(sc128, sc128))
}

/// AVX2 4×4 tile: the per-cell AVX2 kernel's arithmetic, with the weight unpack hoisted out of
/// the activation-row loop.
///
/// # Safety
/// AVX2 and FMA must be available; `weight` must hold Q4_K rows `w0..w0 + 4` of `nb` blocks
/// each, and every `ys[a]` at least `nb` blocks.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4k_q8k_4x4_avx2(
    weight: &[u8],
    w0: usize,
    nb: usize,
    ys: [&[BlockQ8K]; Q4K_TILE],
    out: &mut [[f32; Q4K_TILE]; Q4K_TILE],
) {
    use std::arch::x86_64::*;

    let m4 = _mm256_set1_epi8(0x0F);
    let mut acc = [[_mm256_setzero_ps(); Q4K_TILE]; Q4K_TILE];
    let mut acc_m = [[_mm_setzero_ps(); Q4K_TILE]; Q4K_TILE];

    for b in 0..nb {
        let mut q8s = [_mm_setzero_si128(); Q4K_TILE];
        for (s, ya) in q8s.iter_mut().zip(ys.iter()) {
            *s = q8k_bsums_pairs(&ya[b]);
        }
        for w in 0..Q4K_TILE {
            let base = ((w0 + w) * nb + b) * BLOCK_Q4_K;
            let blk = &weight[base..base + BLOCK_Q4_K];
            let (d, dmin, mins, scales) = q4k_block_header(blk);

            let q4 = blk.as_ptr().add(16);
            let mut q4l = [_mm256_setzero_si256(); 4];
            let mut q4h = [_mm256_setzero_si256(); 4];
            let mut scl = [_mm256_setzero_si256(); 4];
            let mut sch = [_mm256_setzero_si256(); 4];
            for j in 0..(QK_K / 64) {
                let q4bits = _mm256_loadu_si256(q4.add(32 * j) as *const __m256i);
                q4l[j] = _mm256_and_si256(q4bits, m4);
                q4h[j] = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
                scl[j] = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j));
                sch[j] = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
            }

            for a in 0..Q4K_TILE {
                let yb = &ys[a][b];
                let prod = _mm_madd_epi16(mins, q8s[a]);
                acc_m[a][w] =
                    _mm_fmadd_ps(_mm_set1_ps(dmin * yb.d), _mm_cvtepi32_ps(prod), acc_m[a][w]);

                let q8 = yb.qs.as_ptr();
                let mut sumi = _mm256_setzero_si256();
                for j in 0..(QK_K / 64) {
                    let q8l = _mm256_loadu_si256(q8.add(64 * j) as *const __m256i);
                    let p16l = _mm256_madd_epi16(scl[j], _mm256_maddubs_epi16(q4l[j], q8l));
                    let q8h = _mm256_loadu_si256(q8.add(64 * j + 32) as *const __m256i);
                    let p16h = _mm256_madd_epi16(sch[j], _mm256_maddubs_epi16(q4h[j], q8h));
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
                }
                acc[a][w] = _mm256_fmadd_ps(
                    _mm256_set1_ps(d * yb.d),
                    _mm256_cvtepi32_ps(sumi),
                    acc[a][w],
                );
            }
        }
    }

    for a in 0..Q4K_TILE {
        for w in 0..Q4K_TILE {
            out[a][w] = hsum_float_8(acc[a][w]) + hsum_acc_m(acc_m[a][w]);
        }
    }
}

/// AVX-512 VNNI 4×4 tile. One 512-bit register holds a 64-value Q4_K group (low nibbles in the
/// lower 256 bits, high nibbles in the upper), so each group costs one `vpmaddubsw` and one
/// `vpdpwssd` (scale multiply + accumulate) per activation row. The two 256-bit halves are
/// added before the per-block f32 FMA. That reproduces the per-cell kernel's 8 i32 lanes exactly
/// (lane `i` is the sum over groups of the low- and high-nibble products of bytes `4i..4i + 4`),
/// so the f32 side is unchanged.
///
/// # Safety
/// AVX-512 F/BW/VL/VNNI, AVX2 and FMA must be available; bounds as [`q4k_q8k_4x4_avx2`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn q4k_q8k_4x4_avx512_vnni(
    weight: &[u8],
    w0: usize,
    nb: usize,
    ys: [&[BlockQ8K]; Q4K_TILE],
    out: &mut [[f32; Q4K_TILE]; Q4K_TILE],
) {
    use std::arch::x86_64::*;

    let m4 = _mm256_set1_epi8(0x0F);
    let mut acc = [[_mm256_setzero_ps(); Q4K_TILE]; Q4K_TILE];
    let mut acc_m = [[_mm_setzero_ps(); Q4K_TILE]; Q4K_TILE];

    for b in 0..nb {
        let mut q8s = [_mm_setzero_si128(); Q4K_TILE];
        for (s, ya) in q8s.iter_mut().zip(ys.iter()) {
            *s = q8k_bsums_pairs(&ya[b]);
        }
        for w in 0..Q4K_TILE {
            let base = ((w0 + w) * nb + b) * BLOCK_Q4_K;
            let blk = &weight[base..base + BLOCK_Q4_K];
            let (d, dmin, mins, scales) = q4k_block_header(blk);

            let q4 = blk.as_ptr().add(16);
            let mut q4x = [_mm512_setzero_si512(); 4];
            let mut scx = [_mm512_setzero_si512(); 4];
            for j in 0..(QK_K / 64) {
                let q4bits = _mm256_loadu_si256(q4.add(32 * j) as *const __m256i);
                let lo = _mm256_and_si256(q4bits, m4);
                let hi = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
                q4x[j] = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                let sl = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j));
                let sh = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
                scx[j] = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(sl), sh);
            }

            for a in 0..Q4K_TILE {
                let yb = &ys[a][b];
                let prod = _mm_madd_epi16(mins, q8s[a]);
                acc_m[a][w] =
                    _mm_fmadd_ps(_mm_set1_ps(dmin * yb.d), _mm_cvtepi32_ps(prod), acc_m[a][w]);

                let q8 = yb.qs.as_ptr();
                let mut sumi = _mm512_setzero_si512();
                for j in 0..(QK_K / 64) {
                    let q8x = _mm512_loadu_si512(q8.add(64 * j) as *const __m512i);
                    let p16 = _mm512_maddubs_epi16(q4x[j], q8x);
                    sumi = _mm512_dpwssd_epi32(sumi, p16, scx[j]);
                }
                let sumi = _mm256_add_epi32(
                    _mm512_castsi512_si256(sumi),
                    _mm512_extracti64x4_epi64::<1>(sumi),
                );
                acc[a][w] = _mm256_fmadd_ps(
                    _mm256_set1_ps(d * yb.d),
                    _mm256_cvtepi32_ps(sumi),
                    acc[a][w],
                );
            }
        }
    }

    for a in 0..Q4K_TILE {
        for w in 0..Q4K_TILE {
            out[a][w] = hsum_float_8(acc[a][w]) + hsum_acc_m(acc_m[a][w]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::simd::q4k_sum_qx_x_scalar;

    #[test]
    fn q8_k_roundtrip_scale() {
        let x: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.01).collect();
        let mut blocks = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0; 256],
                bsums: [0; 16],
            };
            1
        ];
        quantize_row_q8_k(&x, &mut blocks);
        let mut err = 0.0f32;
        for i in 0..256 {
            let rec = blocks[0].d * blocks[0].qs[i] as f32;
            err += (rec - x[i]).abs();
        }
        assert!(err / 256.0 < 0.02, "mean abs err {}", err / 256.0);
    }

    #[test]
    fn int_dot_matches_f32_path_structure() {
        // Synthetic Q4_K block: d=1, min=0, all scales=1 for first 2 groups, qs = ascending
        let mut weight = vec![0u8; BLOCK_Q4_K];
        // d = 1.0f16 = 0x3C00, min = 0
        weight[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        weight[2..4].copy_from_slice(&0u16.to_le_bytes());
        // scales: first 4 scale bytes = 1, next 4 min bytes = 0
        for i in 0..4 {
            weight[4 + i] = 1;
            weight[8 + i] = 0;
        }
        // remaining scale packing zeros
        for i in 0..128 {
            weight[16 + i] = ((i % 16) | (((i + 3) % 16) << 4)) as u8;
        }
        let x: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let y = quantize_activations_q8_k(&x).unwrap();

        // f32 reference via existing fused formula
        let mut sum_f = 0.0f32;
        let d = 1.0f32;
        let min = 0.0f32;
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&weight[4..16]);
        let mut q = &weight[16..144];
        let mut x_off = 0usize;
        let mut is = 0usize;
        for _ in 0..4 {
            let (sc, m) = get_scale_min_k4(is, &scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let (sc, m) = get_scale_min_k4(is + 1, &scales);
            let d2 = d * sc as f32;
            let m2 = min * m as f32;
            let (sqx, sx) = q4k_sum_qx_x_scalar(q, &x[x_off..x_off + 32], false);
            sum_f += d1 * sqx - m1 * sx;
            let (sqx, sx) = q4k_sum_qx_x_scalar(q, &x[x_off + 32..x_off + 64], true);
            sum_f += d2 * sqx - m2 * sx;
            q = &q[32..];
            x_off += 64;
            is += 2;
        }

        let sum_i = vec_dot_q4_k_q8_k(&weight, 0, 256, &y).unwrap();
        let rel = (sum_i - sum_f).abs() / sum_f.abs().max(1e-3);
        assert!(rel < 0.05, "int={sum_i} f32={sum_f} rel={rel}");
    }

    /// Deterministic LCG for the 4×4 parity tests.
    struct Lcg(u32);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            self.0
        }
    }

    /// `rows` Q4_K rows of `nb` blocks: random scales/mins/nibbles, and f16 `d` / `dmin` drawn
    /// from ordinary values plus extremes (largest normal, subnormal, zero, negative).
    fn q4k_rows(rows: usize, nb: usize, rng: &mut Lcg) -> Vec<u8> {
        const F16S: [u16; 8] = [
            0x3C00, 0x2E66, 0x7BFF, 0x0001, 0x0000, 0xB800, 0x1400, 0xFBFF,
        ];
        let mut w = vec![0u8; rows * nb * BLOCK_Q4_K];
        for blk in w.chunks_mut(BLOCK_Q4_K) {
            for byte in blk.iter_mut() {
                *byte = (rng.next() >> 13) as u8;
            }
            let pick = |r: u32| {
                if r % 3 == 0 {
                    F16S[(r >> 4) as usize % F16S.len()]
                } else {
                    // Finite f16 of moderate magnitude, either sign.
                    (0x2000 + (r >> 8) % 0x1C00) as u16 | ((r & 0x8000) as u16)
                }
            };
            blk[0..2].copy_from_slice(&pick(rng.next()).to_le_bytes());
            blk[2..4].copy_from_slice(&pick(rng.next()).to_le_bytes());
        }
        w
    }

    /// `nb` Q8_K blocks: random `qs` (some blocks all ±127, some all zero with d = 0), bsums
    /// consistent with `qs` as `quantize_row_q8_k` writes them.
    fn q8k_row(nb: usize, rng: &mut Lcg) -> Vec<BlockQ8K> {
        (0..nb)
            .map(|b| {
                let mode = rng.next() % 5;
                let mut blk = BlockQ8K {
                    d: ((rng.next() >> 9) as f32 / 8_388_608.0 - 0.5) * 0.05,
                    qs: [0; QK_K],
                    bsums: [0; QK_K / 16],
                };
                for q in blk.qs.iter_mut() {
                    *q = match (mode, b % 2) {
                        (0, _) => 0,
                        (1, 0) => 127,
                        (1, _) => -127,
                        _ => (((rng.next() >> 16) % 255) as i32 - 127) as i8,
                    };
                }
                if mode == 0 {
                    blk.d = 0.0;
                }
                if mode == 2 {
                    blk.d = 1.0e4;
                }
                for g in 0..(QK_K / 16) {
                    blk.bsums[g] = blk.qs[g * 16..(g + 1) * 16]
                        .iter()
                        .map(|&q| q as i32)
                        .sum::<i32>() as i16;
                }
                blk
            })
            .collect()
    }

    /// The per-cell kernel of the same family as `kernel` (the 4×4 tile's bit-exact reference).
    fn per_cell(
        kernel: Q4kTileKernel,
        weight: &[u8],
        start_block: usize,
        nb: usize,
        y: &[BlockQ8K],
    ) -> f32 {
        match kernel {
            Q4kTileKernel::Scalar => vec_dot_q4_k_q8_k_scalar(weight, start_block, nb, y).unwrap(),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: callers only pass a supported kernel (AVX2 + FMA detected).
            Q4kTileKernel::Avx2 => unsafe {
                vec_dot_q4_k_q8_k_avx2(weight, start_block, nb, y).unwrap()
            },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: callers only pass a supported kernel (AVX-512 VNNI + AVX2 + FMA detected).
            Q4kTileKernel::Avx512Vnni => unsafe {
                vec_dot_q4_k_q8_k_avx512_vnni(weight, start_block, nb, y).unwrap()
            },
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            _ => unreachable!(),
        }
    }

    const ALL_TILE_KERNELS: [Q4kTileKernel; 3] = [
        Q4kTileKernel::Scalar,
        Q4kTileKernel::Avx2,
        Q4kTileKernel::Avx512Vnni,
    ];

    /// Every 4×4 kernel this CPU supports (after `ARTIFICER_SIMD` caps) is bit-identical to the
    /// per-cell kernel of its family, and the dispatched tile to the dispatched per-cell dot, over
    /// k from one block to 8192, two weight-row offsets, and extreme scales and activations.
    /// The forced-scalar tile is checked against the scalar per-cell kernel on every CPU.
    #[test]
    fn simd_parity_q4k_4x4_bit_identical_to_per_cell() {
        println!(
            "simd-kernel-path: {}",
            super::super::simd::simd_kernel_path()
        );
        let detected = Q4kTileKernel::detected();
        let mut rng = Lcg(0x5eed_4a4a);
        let mut checked = Vec::new();
        for nb in [1usize, 2, 3, 4, 5, 12, 32] {
            let k = nb * QK_K;
            let w = q4k_rows(7, nb, &mut rng);
            let yrows: Vec<Vec<BlockQ8K>> = (0..4).map(|_| q8k_row(nb, &mut rng)).collect();
            let ys = [&yrows[0][..], &yrows[1][..], &yrows[2][..], &yrows[3][..]];
            for w0 in [0usize, 3] {
                for kernel in ALL_TILE_KERNELS {
                    if !kernel.supported() {
                        continue;
                    }
                    let mut got = [[f32::NAN; 4]; 4];
                    vec_dot_q4_k_q8_k_4x4_with(kernel, &w, w0, k, ys, &mut got).unwrap();
                    for a in 0..4 {
                        for c in 0..4 {
                            let want = per_cell(kernel, &w, (w0 + c) * nb, nb, ys[a]);
                            assert_eq!(
                                got[a][c].to_bits(),
                                want.to_bits(),
                                "{kernel:?} nb={nb} w0={w0} a={a} w={c}: {} vs {want}",
                                got[a][c]
                            );
                        }
                    }
                    if !checked.contains(&kernel) {
                        checked.push(kernel);
                    }
                }
                let mut got = [[f32::NAN; 4]; 4];
                vec_dot_q4_k_q8_k_4x4(&w, w0, k, ys, &mut got).unwrap();
                for a in 0..4 {
                    for c in 0..4 {
                        let want = vec_dot_q4_k_q8_k(&w, (w0 + c) * k, k, ys[a]).unwrap();
                        assert_eq!(
                            got[a][c].to_bits(),
                            want.to_bits(),
                            "dispatched {detected:?} nb={nb} w0={w0} a={a} w={c}"
                        );
                    }
                }
            }
        }
        println!("q4k 4x4 kernels checked: {checked:?} (dispatch {detected:?})");
        assert!(checked.contains(&Q4kTileKernel::Scalar));
        assert!(checked.contains(&detected));
    }

    /// The AVX2 and AVX-512 VNNI tiles agree bit for bit (both reproduce the same per-cell
    /// arithmetic), so the dispatch choice between them never changes outputs.
    #[test]
    fn simd_parity_q4k_4x4_avx2_and_avx512_agree() {
        println!(
            "simd-kernel-path: {}",
            super::super::simd::simd_kernel_path()
        );
        if !(Q4kTileKernel::Avx2.supported() && Q4kTileKernel::Avx512Vnni.supported()) {
            println!("avx2 + avx512 vnni not both available; skipped");
            return;
        }
        let mut rng = Lcg(77);
        for nb in [1usize, 12] {
            let k = nb * QK_K;
            let w = q4k_rows(4, nb, &mut rng);
            let yrows: Vec<Vec<BlockQ8K>> = (0..4).map(|_| q8k_row(nb, &mut rng)).collect();
            let ys = [&yrows[0][..], &yrows[1][..], &yrows[2][..], &yrows[3][..]];
            let mut a2 = [[0.0f32; 4]; 4];
            let mut a5 = [[0.0f32; 4]; 4];
            vec_dot_q4_k_q8_k_4x4_with(Q4kTileKernel::Avx2, &w, 0, k, ys, &mut a2).unwrap();
            vec_dot_q4_k_q8_k_4x4_with(Q4kTileKernel::Avx512Vnni, &w, 0, k, ys, &mut a5).unwrap();
            for a in 0..4 {
                for c in 0..4 {
                    assert_eq!(
                        a2[a][c].to_bits(),
                        a5[a][c].to_bits(),
                        "nb={nb} a={a} w={c}"
                    );
                }
            }
        }
    }

    #[test]
    fn q4k_4x4_rejects_bad_shapes() {
        let mut rng = Lcg(9);
        let w = q4k_rows(4, 2, &mut rng);
        let y = q8k_row(2, &mut rng);
        let short = q8k_row(1, &mut rng);
        let ys = [&y[..], &y[..], &y[..], &y[..]];
        let mut out = [[0.0f32; 4]; 4];
        let k = 2 * QK_K;
        assert!(vec_dot_q4_k_q8_k_4x4(&w, 0, k, ys, &mut out).is_ok());
        // Weight rows 1..5 run past the 4-row buffer.
        assert!(vec_dot_q4_k_q8_k_4x4(&w, 1, k, ys, &mut out).is_err());
        assert!(vec_dot_q4_k_q8_k_4x4(&w, usize::MAX - 2, k, ys, &mut out).is_err());
        assert!(vec_dot_q4_k_q8_k_4x4(&w, 0, k + 32, ys, &mut out).is_err());
        let ys_short = [&y[..], &y[..], &short[..], &y[..]];
        assert!(vec_dot_q4_k_q8_k_4x4(&w, 0, k, ys_short, &mut out).is_err());
        for kernel in ALL_TILE_KERNELS {
            let r = vec_dot_q4_k_q8_k_4x4_with(kernel, &w, 0, k, ys, &mut out);
            assert_eq!(r.is_ok(), kernel.supported(), "{kernel:?}");
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    /// Random valid Q4_K rows: positive normal f16 d / dmin, random packed scales and nibbles.
    fn random_q4k(n_blocks: usize, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut w = vec![0u8; n_blocks * BLOCK_Q4_K];
        for blk in w.chunks_exact_mut(BLOCK_Q4_K) {
            let r = next();
            blk[0..2].copy_from_slice(&(0x1400u16 + (r as u16 & 0x0FFF)).to_le_bytes());
            blk[2..4].copy_from_slice(&(0x1400u16 + ((r >> 16) as u16 & 0x0FFF)).to_le_bytes());
            for chunk in blk[4..].chunks_mut(8) {
                let v = next().to_le_bytes();
                chunk.copy_from_slice(&v[..chunk.len()]);
            }
        }
        w
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn random_acts(k: usize, seed: u32) -> Vec<f32> {
        let mut r = seed;
        (0..k)
            .map(|i| {
                r = r.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = ((r >> 8) & 0xFFFF) as f32 / 32768.0 - 1.0;
                if i % 97 == 0 {
                    v * 40.0
                } else {
                    v
                }
            })
            .collect()
    }

    /// 0.2 hotspot 3: the 512-bit kernel must match main's 256-bit kernels bit for bit
    /// (shapes from one block to Llama-3.2-3B ffn_down width, nonzero start blocks, and the
    /// all-15-nibbles / max-scale / ±127 activation corner).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn zmm_q4k_dot_bit_identical_to_ymm_kernels() {
        if !cpu_features().avx512_vnni_avx2_fma() {
            eprintln!(
                "SKIPPED zmm_q4k_dot_bit_identical_to_ymm_kernels: no AVX-512 VNNI on this CPU, or capped by ARTIFICER_SIMD (kernel path {}); the ZMM kernel was NOT exercised",
                cpu_features().kernel_path()
            );
            return;
        }
        let mut checked = 0usize;
        for (k, rows, seed) in [
            (256usize, 9usize, 1u64),
            (512, 7, 2),
            (2304, 5, 3),
            (3072, 16, 4),
            (8192, 8, 5),
        ] {
            let nb = k / QK_K;
            let w = random_q4k(nb * rows, seed);
            let y = quantize_activations_q8_k(&random_acts(k, seed as u32 ^ 0xA5)).unwrap();
            for r in 0..rows {
                let sb = r * nb;
                // SAFETY: AVX-512 F/BW/VL/VNNI, AVX2 and FMA were detected above.
                let z = unsafe { vec_dot_q4_k_q8_k_avx512_zmm(&w, sb, nb, &y) }.unwrap();
                // SAFETY: as above.
                let v = unsafe { vec_dot_q4_k_q8_k_avx512_vnni(&w, sb, nb, &y) }.unwrap();
                // SAFETY: as above (AVX2 and FMA).
                let a = unsafe { vec_dot_q4_k_q8_k_avx2(&w, sb, nb, &y) }.unwrap();
                assert_eq!(
                    z.to_bits(),
                    v.to_bits(),
                    "k={k} row={r}: zmm {z} vs ymm-vnni {v}"
                );
                assert_eq!(
                    z.to_bits(),
                    a.to_bits(),
                    "k={k} row={r}: zmm {z} vs avx2 {a}"
                );
                let disp = vec_dot_q4_k_q8_k(&w, sb * QK_K, k, &y).unwrap();
                assert_eq!(
                    disp.to_bits(),
                    z.to_bits(),
                    "dispatch must pick the zmm kernel"
                );
                checked += 1;
            }
        }
        // Corner: every nibble 15, every 6-bit scale and min 63, activations at ±127.
        let mut w = vec![0xFFu8; 2 * BLOCK_Q4_K];
        for blk in w.chunks_exact_mut(BLOCK_Q4_K) {
            blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
            blk[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        }
        for sign in [1i8, -1] {
            let mut y = vec![
                BlockQ8K {
                    d: 0.5,
                    qs: [0; QK_K],
                    bsums: [0; QK_K / 16],
                };
                2
            ];
            for yb in y.iter_mut() {
                for (i, q) in yb.qs.iter_mut().enumerate() {
                    *q = if i % 3 == 0 { -127 * sign } else { 127 * sign };
                }
                for (g, s) in yb.bsums.iter_mut().enumerate() {
                    *s = yb.qs[g * 16..(g + 1) * 16].iter().map(|&q| q as i16).sum();
                }
            }
            // SAFETY: as above.
            let z = unsafe { vec_dot_q4_k_q8_k_avx512_zmm(&w, 0, 2, &y) }.unwrap();
            // SAFETY: as above.
            let a = unsafe { vec_dot_q4_k_q8_k_avx2(&w, 0, 2, &y) }.unwrap();
            assert_eq!(
                z.to_bits(),
                a.to_bits(),
                "corner sign={sign}: zmm {z} vs avx2 {a}"
            );
            // SAFETY: as above.
            let v = unsafe { vec_dot_q4_k_q8_k_avx512_vnni(&w, 0, 2, &y) }.unwrap();
            assert_eq!(
                z.to_bits(),
                v.to_bits(),
                "corner sign={sign}: zmm {z} vs ymm-vnni {v}"
            );
            checked += 1;
        }
        // Extreme f16 d / dmin from #47's q4k_rows set: zero, subnormal, negative, largest
        // finite; plus all-zero weight blocks, and all-zero activations.
        const F16S: [u16; 8] = [
            0x3C00, 0x2E66, 0x7BFF, 0x0001, 0x0000, 0xB800, 0x1400, 0xFBFF,
        ];
        let y_zero = quantize_activations_q8_k(&vec![0.0f32; 1024]).unwrap();
        for (i, &d16) in F16S.iter().enumerate() {
            for (j, &m16) in F16S.iter().enumerate() {
                let mut w = random_q4k(8, 50 + (i * 8 + j) as u64);
                for blk in w.chunks_exact_mut(BLOCK_Q4_K) {
                    blk[0..2].copy_from_slice(&d16.to_le_bytes());
                    blk[2..4].copy_from_slice(&m16.to_le_bytes());
                }
                let mut cases = vec![quantize_activations_q8_k(&random_acts(1024, 77)).unwrap()];
                if i == j {
                    cases.push(y_zero.clone());
                    let mut wz = w.clone();
                    for blk in wz.chunks_exact_mut(BLOCK_Q4_K) {
                        blk[4..].fill(0);
                    }
                    w = wz;
                }
                for (c, y) in cases.iter().enumerate() {
                    for sb in 0..4 {
                        // SAFETY: as above.
                        let z = unsafe { vec_dot_q4_k_q8_k_avx512_zmm(&w, sb * 2, 2, y) }.unwrap();
                        // SAFETY: as above.
                        let v = unsafe { vec_dot_q4_k_q8_k_avx512_vnni(&w, sb * 2, 2, y) }.unwrap();
                        // SAFETY: as above.
                        let a = unsafe { vec_dot_q4_k_q8_k_avx2(&w, sb * 2, 2, y) }.unwrap();
                        assert_eq!(
                            z.to_bits(),
                            v.to_bits(),
                            "d={d16:#06x} dmin={m16:#06x} case={c} sb={sb}: zmm {z} vs ymm-vnni {v}"
                        );
                        assert_eq!(
                            z.to_bits(),
                            a.to_bits(),
                            "d={d16:#06x} dmin={m16:#06x} case={c} sb={sb}: zmm {z} vs avx2 {a}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        // Short weight: same bounds error as the other kernels.
        let y = quantize_activations_q8_k(&random_acts(512, 9)).unwrap();
        // SAFETY: as above.
        assert!(
            unsafe { vec_dot_q4_k_q8_k_avx512_zmm(&w[..2 * BLOCK_Q4_K - 1], 0, 2, &y) }.is_err()
        );
        assert!(checked > 40);
    }

    /// Q4_K decode GEMV microbench for the 0.2 hotspot 3 gate (internal numbers only): main's
    /// 256-bit kernel vs the 512-bit kernel on Llama-3.2-3B decode shapes, through the matmul
    /// pool's real job split, at 1 and 8 threads, L3-warm (one matrix) and DRAM-cold (rotating
    /// over more than 256 MiB of matrices). Interleaved A/B samples, medians reported. On demand:
    /// ARTIFICER_POOL=8 cargo test -p artificer-core --release q4k_decode_microbench -- --ignored --nocapture
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    #[ignore = "microbench; run on demand"]
    fn q4k_decode_microbench() {
        use crate::quant::pool::parallel_rows_multi;
        use std::time::Instant;
        type Kern = unsafe fn(&[u8], usize, usize, &[BlockQ8K]) -> Result<f32>;
        if !cpu_features().avx512_vnni_avx2_fma() {
            eprintln!("skip: no AVX-512 VNNI");
            return;
        }
        let env = |key: &str, default: usize| {
            std::env::var(key)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default)
        };
        let reps = env("Q4K_BENCH_REPS", 9);
        let sample_ms = env("Q4K_BENCH_SAMPLE_MS", 60) as f64;
        let mhz = || -> f64 {
            let s = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
            let v: Vec<f64> = s
                .lines()
                .filter(|l| l.starts_with("cpu MHz"))
                .filter_map(|l| l.split(':').nth(1)?.trim().parse().ok())
                .collect();
            v.iter().sum::<f64>() / v.len().max(1) as f64
        };
        let arms: [(&str, Kern); 2] = [
            ("main-ymm", vec_dot_q4_k_q8_k_avx512_vnni),
            ("zmm", vec_dot_q4_k_q8_k_avx512_zmm),
        ];
        println!(
            "Q4KBENCH reps={reps} sample_ms={sample_ms} pool_env={:?}",
            std::env::var("ARTIFICER_POOL").ok()
        );
        for (k, n) in [(3072usize, 3072usize), (3072, 8192), (8192, 3072)] {
            let nb = k / QK_K;
            let mat_bytes = n * nb * BLOCK_Q4_K;
            let y = quantize_activations_q8_k(&random_acts(k, 7)).unwrap();
            for cold in [false, true] {
                let n_mats = if cold {
                    (256usize << 20) / mat_bytes + 1
                } else {
                    1
                };
                let mats: Vec<Vec<u8>> = (0..n_mats)
                    .map(|i| random_q4k(n * nb, 100 + i as u64))
                    .collect();
                for threads in [1usize, 8] {
                    let mut out = vec![0f32; n];
                    let mut cursor = [0usize; 2];
                    let mut call = |arm: usize, out: &mut [f32]| {
                        let kern = arms[arm].1;
                        let w = mats[cursor[arm] % n_mats].as_slice();
                        cursor[arm] += 1;
                        let op = out.as_mut_ptr() as usize;
                        let y = &y;
                        let f = move |rb: usize, nr: usize| -> Result<()> {
                            // SAFETY: rows rb..rb + nr are this job's disjoint share of out,
                            // which outlives the farm call.
                            let o = unsafe {
                                std::slice::from_raw_parts_mut((op as *mut f32).add(rb), nr)
                            };
                            for (i, v) in o.iter_mut().enumerate() {
                                // SAFETY: AVX-512 F/BW/VL/VNNI, AVX2 and FMA were detected above.
                                *v = unsafe { kern(w, (rb + i) * nb, nb, y) }?;
                            }
                            Ok(())
                        };
                        parallel_rows_multi(k, n, threads, &f).unwrap();
                    };
                    // Parity on the same matrix, then warm-up and per-arm calibration.
                    let mut ref_out = vec![0f32; n];
                    call(0, &mut ref_out);
                    call(1, &mut out);
                    assert!(ref_out
                        .iter()
                        .zip(&out)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                    let mut iters = [0usize; 2];
                    for arm in 0..2 {
                        let t = Instant::now();
                        let mut c = 0usize;
                        while t.elapsed().as_secs_f64() * 1e3 < sample_ms {
                            call(arm, &mut out);
                            c += 1;
                        }
                        iters[arm] = c.max(3);
                    }
                    let mhz0 = mhz();
                    let mut samples = [Vec::new(), Vec::new()];
                    for rep in 0..reps {
                        let order = if rep % 2 == 0 { [0, 1] } else { [1, 0] };
                        for arm in order {
                            let t = Instant::now();
                            for _ in 0..iters[arm] {
                                call(arm, &mut out);
                            }
                            samples[arm].push(t.elapsed().as_secs_f64() * 1e6 / iters[arm] as f64);
                        }
                    }
                    let mhz1 = mhz();
                    let med = |v: &[f64]| {
                        let mut s = v.to_vec();
                        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        s[s.len() / 2]
                    };
                    let paired: Vec<f64> = samples[0]
                        .iter()
                        .zip(&samples[1])
                        .map(|(a, b)| a / b)
                        .collect();
                    for arm in 0..2 {
                        let s = &samples[arm];
                        let lo = s.iter().cloned().fold(f64::INFINITY, f64::min);
                        let hi = s.iter().cloned().fold(0.0, f64::max);
                        let m = med(s);
                        println!(
                            "Q4KBENCH k={k} n={n} cache={} threads={threads} arm={} median_us={m:.1} min_us={lo:.1} max_us={hi:.1} spread_pct={:.1} gbs={:.1} iters={}",
                            if cold { "cold" } else { "warm" },
                            arms[arm].0,
                            (hi - lo) / m * 100.0,
                            mat_bytes as f64 / (m * 1e3),
                            iters[arm]
                        );
                    }
                    println!(
                        "Q4KGATE k={k} n={n} cache={} threads={threads} speedup_median={:.3} paired_median={:.3} paired_min={:.3} paired_max={:.3} mhz_avg_start={mhz0:.0} mhz_avg_end={mhz1:.0}",
                        if cold { "cold" } else { "warm" },
                        med(&samples[0]) / med(&samples[1]),
                        med(&paired),
                        paired.iter().cloned().fold(f64::INFINITY, f64::min),
                        paired.iter().cloned().fold(0.0, f64::max),
                    );
                }
            }
        }
    }
}
