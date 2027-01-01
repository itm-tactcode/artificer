//! Pre-submission checks for recorded Vulkan sequences.
//!
//! Every sequence submitted through Ctx::run_sequence is checked first: each step binds
//! the number of buffers its kernel declares, carries push constants of the length its
//! kernel declares, references only buffers that are still live, and binds buffers large
//! enough for every element the kernel reads or writes given its push constants. Uploads
//! and downloads must also stay inside live buffers. A sequence that fails a check is not
//! submitted.

use ash::vk;
use gguf::TensorType;

use super::{block_layout, Download, Kernel, Step, Upload};
use crate::error::{CoreError, Result};

fn bad(msg: String) -> CoreError {
    CoreError::Backend(format!("Vulkan sequence check: {msg}"))
}

fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| bad("size computation overflow".into()))
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| bad("size computation overflow".into()))
}

/// Bytes of elems 32-bit elements.
fn words(elems: u64) -> Result<u64> {
    mul(elems, 4)
}

fn pc(push: &[u8], i: usize) -> u64 {
    let o = i * 4;
    u32::from_le_bytes([push[o], push[o + 1], push[o + 2], push[o + 3]]) as u64
}

/// Weight tensor type read by a matrix-vector or batched matrix kernel.
fn weight_type(k: Kernel) -> Option<TensorType> {
    use Kernel::*;
    Some(match k {
        MatvecF32 | MatmulF32 => TensorType::F32,
        MatvecF16 | MatmulF16 => TensorType::F16,
        MatvecQ8_0 | MatmulQ8_0 => TensorType::Q8_0,
        MatvecQ4_0 | MatmulQ4_0 => TensorType::Q4_0,
        MatvecQ4_1 | MatmulQ4_1 => TensorType::Q4_1,
        MatvecQ5_0 | MatmulQ5_0 => TensorType::Q5_0,
        MatvecQ5_1 | MatmulQ5_1 => TensorType::Q5_1,
        MatvecQ2K | MatmulQ2K => TensorType::Q2_K,
        MatvecQ3K | MatmulQ3K => TensorType::Q3_K,
        MatvecQ4K | MatmulQ4K => TensorType::Q4_K,
        MatvecQ5K | MatmulQ5K => TensorType::Q5_K,
        MatvecQ6K | MatmulQ6K => TensorType::Q6_K,
        _ => return None,
    })
}

fn is_matvec(k: Kernel) -> bool {
    use Kernel::*;
    matches!(
        k,
        MatvecF32
            | MatvecF16
            | MatvecQ8_0
            | MatvecQ4_0
            | MatvecQ4_1
            | MatvecQ5_0
            | MatvecQ5_1
            | MatvecQ2K
            | MatvecQ3K
            | MatvecQ4K
            | MatvecQ5K
            | MatvecQ6K
    )
}

/// Bytes of an n by k weight matrix of type ty, rounded up to whole 32-bit words
/// (the shaders read weights as words).
fn weight_bytes(ty: TensorType, k: u64, n: u64) -> Result<u64> {
    let (bytes, per) =
        block_layout(ty).ok_or_else(|| bad(format!("no block layout for {ty:?}")))?;
    if per == 0 || !k.is_multiple_of(per as u64) {
        return Err(bad(format!("k {k} is not a whole number of {ty:?} blocks")));
    }
    let total = mul(mul(n, k / per as u64)?, bytes as u64)?;
    Ok(total.next_multiple_of(4))
}

/// Bytes of a quantized rows by k matrix for the conversion kernel's type code.
fn quant_kind_bytes(kind: u64, k: u64, rows: u64) -> Result<u64> {
    let ty = match kind {
        0 => TensorType::Q4_0,
        1 => TensorType::Q4_1,
        2 => TensorType::Q5_0,
        3 => TensorType::Q5_1,
        4 => TensorType::Q8_0,
        5 => TensorType::Q2_K,
        6 => TensorType::Q3_K,
        7 => TensorType::Q4_K,
        8 => TensorType::Q5_K,
        9 => TensorType::Q6_K,
        other => return Err(bad(format!("unknown conversion type code {other}"))),
    };
    weight_bytes(ty, k, rows)
}

/// Minimum bytes each bound buffer must hold for kernel with push constants push.
fn required_bytes(kernel: Kernel, push: &[u8]) -> Result<Vec<u64>> {
    use Kernel::*;
    let p = |i: usize| pc(push, i);
    if let Some(ty) = weight_type(kernel) {
        let (k, n) = (p(0), p(1));
        let rows = if is_matvec(kernel) { 1 } else { p(2) };
        return Ok(vec![
            weight_bytes(ty, k, n)?,
            words(mul(rows, k)?)?,
            words(mul(rows, n)?)?,
        ]);
    }
    Ok(match kernel {
        RmsNorm => {
            let all = words(mul(p(0), p(1))?)?;
            vec![all, words(p(0))?, all]
        }
        Silu | Scale => vec![words(p(0))?],
        SiluMul | Add => vec![words(p(0))?, words(p(0))?],
        Rope => {
            let (heads, dim, rot, use_ff) = (p(0), p(1), p(2), p(5));
            if rot > dim {
                return Err(bad(format!("RoPE n_rot {rot} exceeds head_dim {dim}")));
            }
            vec![
                words(mul(heads, dim)?)?,
                if use_ff == 1 { words(rot / 2)? } else { 0 },
            ]
        }
        RopeRows => {
            let (heads, dim, rot, use_ff, rows) = (p(0), p(1), p(2), p(5), p(7));
            if rot > dim {
                return Err(bad(format!("RoPE n_rot {rot} exceeds head_dim {dim}")));
            }
            vec![
                words(mul(mul(rows, heads)?, dim)?)?,
                if use_ff == 1 { words(rot / 2)? } else { 0 },
            ]
        }
        F32ToF16 => {
            let (k, rows, kpad, rpad) = (p(0), p(1), p(2), p(3));
            if kpad < k || rpad < rows || !kpad.is_multiple_of(2) {
                return Err(bad("F32 to F16 padding is inconsistent".into()));
            }
            vec![words(mul(rows, k)?)?, mul(mul(rpad, kpad)?, 2)?]
        }
        QuantToF16 => {
            let (k, rows, kpad, rpad, kind) = (p(0), p(1), p(2), p(3), p(4));
            if kpad < k || rpad < rows || !kpad.is_multiple_of(2) {
                return Err(bad("quantized to F16 padding is inconsistent".into()));
            }
            vec![quant_kind_bytes(kind, k, rows)?, mul(mul(rpad, kpad)?, 2)?]
        }
        MatmulCoopF16 => {
            let (kpad, npad, rpad) = (p(0), p(1), p(2));
            if !kpad.is_multiple_of(16) || !npad.is_multiple_of(16) || !rpad.is_multiple_of(16) {
                return Err(bad(
                    "cooperative-matrix dimensions are not multiples of 16".into()
                ));
            }
            vec![
                mul(mul(npad, kpad)?, 2)?,
                mul(mul(rpad, kpad)?, 2)?,
                words(mul(rpad, npad)?)?,
            ]
        }
        CopyRow => {
            let (width, src_off, dst_off) = (p(0), p(1), p(2));
            vec![words(add(src_off, width)?)?, words(add(dst_off, width)?)?]
        }
        AttnScores | AttnValues => {
            let (rows, pos0, start) = (p(0), p(1), p(2));
            let (heads, kv_heads, dim, stride) = (p(3), p(4), p(5), p(6));
            if kv_heads == 0 || heads < kv_heads || !heads.is_multiple_of(kv_heads) {
                return Err(bad(format!(
                    "attention head counts {heads} and {kv_heads} are not usable"
                )));
            }
            if start > pos0 {
                return Err(bad(format!(
                    "attention start {start} is past position {pos0}"
                )));
            }
            let end = add(pos0, rows)?;
            // Each score row holds positions start..end, so the row stride must cover them.
            if stride < end - start {
                return Err(bad(format!(
                    "attention score stride {stride} is smaller than the attended length {}",
                    end - start
                )));
            }
            let q_dim = mul(heads, dim)?;
            let kv_dim = mul(kv_heads, dim)?;
            let scores = words(mul(mul(rows, heads)?, stride)?)?;
            if kernel == AttnScores {
                vec![words(mul(rows, q_dim)?)?, words(mul(end, kv_dim)?)?, scores]
            } else {
                vec![scores, words(mul(end, kv_dim)?)?, words(mul(rows, q_dim)?)?]
            }
        }
        SoftmaxRows => {
            let (pos0, start, heads, stride) = (p(0), p(1), p(2), p(3));
            if start > pos0 {
                return Err(bad(format!(
                    "softmax start {start} is past position {pos0}"
                )));
            }
            // Multiplied by the row count (dispatch Y) in check_sequence.
            vec![words(mul(heads, stride)?)?]
        }
        PackRows => {
            let (rows, n, stride) = (p(0), p(1), p(2));
            if stride < n {
                return Err(bad(format!(
                    "row stride {stride} is smaller than width {n}"
                )));
            }
            vec![words(mul(rows, stride)?)?, words(mul(rows, n)?)?]
        }
        _ => return Err(bad(format!("no size rule for {kernel:?}"))),
    })
}

/// Check one recorded sequence against the live buffers reported by size_of.
pub(super) fn check_sequence(
    uploads: &[Upload],
    steps: &[Step],
    downloads: &[Download],
    size_of: &dyn Fn(vk::Buffer) -> Option<u64>,
    max_groups: [u32; 3],
) -> Result<()> {
    let live = |b: vk::Buffer, what: &str| -> Result<u64> {
        size_of(b).ok_or_else(|| bad(format!("{what} references a buffer that is not live")))
    };
    for (i, u) in uploads.iter().enumerate() {
        let size = live(u.dst, &format!("upload {i}"))?;
        let end = add(u.dst_offset, u.bytes.len() as u64)?;
        if end > size {
            return Err(bad(format!(
                "upload {i} writes bytes {}..{end} of a {size}-byte buffer",
                u.dst_offset
            )));
        }
    }
    for (i, s) in steps.iter().enumerate() {
        let k = s.kernel;
        if s.buffers.len() != k.bindings() as usize {
            return Err(bad(format!(
                "step {i} ({k:?}) binds {} buffers, expected {}",
                s.buffers.len(),
                k.bindings()
            )));
        }
        if s.push.len() != k.push_bytes() as usize {
            return Err(bad(format!(
                "step {i} ({k:?}) has {} push-constant bytes, expected {}",
                s.push.len(),
                k.push_bytes()
            )));
        }
        for (axis, (&g, &limit)) in s.groups.iter().zip(&max_groups).enumerate() {
            if g > limit {
                return Err(bad(format!(
                    "step {i} ({k:?}) dispatches {g} workgroups on axis {axis}, device limit {limit}"
                )));
            }
        }
        let mut sizes = Vec::with_capacity(s.buffers.len());
        for &b in &s.buffers {
            sizes.push(live(b, &format!("step {i} ({k:?})"))?);
        }
        let mut need = required_bytes(k, &s.push)?;
        if k == Kernel::SoftmaxRows {
            // Scores are (rows * n_head) x stride, and each row writes up to
            // pos0 + rows - start values, so the stride must cover that length.
            let (pos0, start, stride) = (pc(&s.push, 0), pc(&s.push, 1), pc(&s.push, 3));
            let rows = u64::from(s.groups[1]);
            let attended = add(pos0, rows)?.saturating_sub(start);
            if stride < attended {
                return Err(bad(format!(
                    "step {i} (SoftmaxRows) score stride {stride} is smaller than the attended length {attended}"
                )));
            }
            need[0] = mul(need[0], rows)?;
        }
        for (b, (&have, &want)) in sizes.iter().zip(&need).enumerate() {
            if have < want {
                return Err(bad(format!(
                    "step {i} ({k:?}) binding {b} has {have} bytes, needs {want}"
                )));
            }
        }
    }
    for (i, dl) in downloads.iter().enumerate() {
        let size = live(dl.src, &format!("download {i}"))?;
        let end = add(dl.src_offset, dl.len as u64)?;
        if end > size {
            return Err(bad(format!(
                "download {i} reads bytes {}..{end} of a {size}-byte buffer",
                dl.src_offset
            )));
        }
    }
    Ok(())
}
