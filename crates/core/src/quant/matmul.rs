//! Multi-threaded matrix-vector product with fused quant dots.
//!
//! Hot paths: Q4_K/Q6_K→Q8_K and Q5_0/Q8_0→Q8_0 activation quant + integer vec_dot
//! (AVX2 / AVX-512 VNNI when available) via a persistent worker pool.

use gguf::TensorType;

use super::blocks::{
    get_scale_min_k4, BLOCK_Q4_0, BLOCK_Q4_K, BLOCK_Q5_0, BLOCK_Q5_K, BLOCK_Q6_K, BLOCK_Q8_0,
    QK4_0, QK5_0, QK8_0, QK_K,
};
use super::dequant::dequantize;
use super::half::f16_to_f32;
use super::pool::{
    parallel_matmul_q4k_q8k, parallel_matmul_q50_q80, parallel_matmul_q6k_q8k,
    parallel_matmul_q80_q80,
};
use super::simd::{dot_f32_fast, q4k_sum_qx_x};
use crate::error::{CoreError, Result};
use crate::profile;

/// `out[j] = sum_i W[i, j] * x[i]` (GGML `mul_mat` layout).
pub fn matmul_vec(
    weight: &[u8],
    ty: TensorType,
    k: usize,
    n: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    matmul_vec_impl(weight, ty, k, n, x, out, true, dev_q6k_q8k())
}

/// Weight rows per inner tile of [`matmul_rows`]: the tile stays in L1/L2 while every activation
/// row is dotted against it. A multiple of 4 (and 2), so tiles start on the same 4-row / 2-row
/// groups as the multi-row `matmul_vec` kernels inside each pool job.
const ROWS_TILE: usize = 16;

/// Output pointer shared by the [`matmul_rows`] jobs; each job writes a disjoint set of columns.
#[derive(Clone, Copy)]
struct SyncOut(*mut f32);
// SAFETY: jobs write disjoint `(row, column)` cells and the farm joins every job before the
// borrow of `out` that produced the pointer ends.
unsafe impl Send for SyncOut {}
// SAFETY: as above.
unsafe impl Sync for SyncOut {}

impl SyncOut {
    /// `out[m * stride + j0 .. m * stride + j0 + len]` as a slice.
    ///
    /// # Safety
    /// The cells must be in bounds of the original buffer and written by this caller only.
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, m: usize, stride: usize, j0: usize, len: usize) -> &mut [f32] {
        std::slice::from_raw_parts_mut(self.0.add(m * stride + j0), len)
    }
}

/// Bytes of the quantized activation copy one [`matmul_rows`] call allocates for `rows` rows of
/// width `k`: the larger of the Q8_K (Q4_K / Q6_K weights) and Q8_0 (Q5_0 / Q8_0) layouts,
/// whole blocks per row. Used by the batched-prefill scratch bound.
pub(crate) fn matmul_rows_act_bytes(rows: usize, k: usize) -> usize {
    use super::q50::BlockQ80;
    use super::q8k::BlockQ8K;
    let q8k = k.div_ceil(QK_K) * std::mem::size_of::<BlockQ8K>();
    let q80 = k.div_ceil(QK8_0) * std::mem::size_of::<BlockQ80>();
    rows * q8k.max(q80)
}

/// One per-cell kernel of [`matmul_rows`]: `cell(m, j0, out)` fills `out` with
/// columns `j0..j0 + out.len()` of activation row `m`.
type CellFn<'a> = dyn Fn(usize, usize, &mut [f32]) -> Result<()> + Sync + 'a;

/// `rows` activation rows against one weight matrix: for every `m < rows`,
/// `out[m * out_stride + j] = sum_i W[i, j] * x[m * x_stride + i]` for `j < n` (the
/// [`matmul_vec`] layout, once per row).
///
/// Every output cell is **bit-identical** to `matmul_vec(weight, ty, k, n, x_m, out_m)` for the
/// same row: each activation row is quantized with the same `quantize_row_q8_k` /
/// `quantize_row_q8_0`, every cell is computed by the same integer-dot (or fused / dequant + f32
/// dot) kernel `matmul_vec` uses on this CPU, and the pool split is the one `matmul_vec` uses
/// (`parallel_rows_multi`), so 4-row / 2-row kernel groups start on the same rows. What changes
/// is the loop order: each pool job walks its weight rows in tiles of [`ROWS_TILE`] and dots
/// every activation row against a tile while it is cache-resident, so the weights are streamed
/// from RAM once per call instead of once per row.
///
/// Env-gated vendor paths (`ARTIFICER_GGML_FFI`, `ARTIFICER_CPU_REPACK`) keep their
/// `matmul_vec` behaviour and run `matmul_vec` once per row. Q6_K selects the same kernel as
/// `matmul_vec` (the retired `ARTIFICER_DEV_Q6K_Q8K` flag is a no-op).
#[allow(clippy::too_many_arguments)]
pub fn matmul_rows(
    weight: &[u8],
    ty: TensorType,
    k: usize,
    n: usize,
    rows: usize,
    x: &[f32],
    x_stride: usize,
    out: &mut [f32],
    out_stride: usize,
) -> Result<()> {
    matmul_rows_impl(
        weight,
        ty,
        k,
        n,
        rows,
        x,
        x_stride,
        out,
        out_stride,
        dev_q6k_q8k(),
    )
}

#[allow(clippy::too_many_arguments)]
fn matmul_rows_impl(
    weight: &[u8],
    ty: TensorType,
    k: usize,
    n: usize,
    rows: usize,
    x: &[f32],
    x_stride: usize,
    out: &mut [f32],
    out_stride: usize,
    q6k_q8k_dev: bool,
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let x_need = (rows - 1)
        .checked_mul(x_stride)
        .and_then(|v| v.checked_add(k));
    let out_need = (rows - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(n));
    if x_stride < k
        || out_stride < n
        || x_need.is_none_or(|v| v > x.len())
        || out_need.is_none_or(|v| v > out.len())
    {
        return Err(CoreError::Shape(format!(
            "matmul_rows: rows={rows} k={k} x_stride={x_stride} x.len={} n={n} \
             out_stride={out_stride} out.len={}",
            x.len(),
            out.len()
        )));
    }
    let x_row = |m: usize| &x[m * x_stride..m * x_stride + k];

    // One row, or an env-gated vendor kernel: plain `matmul_vec` per row (trivially identical).
    use super::ggml_ffi::{
        cpu_repack_q4k_active, ggml_ffi_active, ggml_ffi_q8_active, ggml_ffi_qk_active,
    };
    if rows == 1
        || ggml_ffi_active()
        || ggml_ffi_qk_active()
        || ggml_ffi_q8_active()
        || cpu_repack_q4k_active()
    {
        for m in 0..rows {
            let o = &mut out[m * out_stride..m * out_stride + n];
            matmul_vec_impl(weight, ty, k, n, x_row(m), o, true, q6k_q8k_dev)?;
        }
        return Ok(());
    }

    // Same thread count as `matmul_vec`.
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(16)
        .min(n)
        .max(1);
    let dst = SyncOut(out.as_mut_ptr());

    use super::pool::parallel_rows_multi;
    use super::q50::{
        quantize_row_q8_0, vec_dot_q5_0_q8_0_nrows, vec_dot_q8_0_q8_0_nrows, BlockQ80,
    };
    use super::q50_repack::{q5_0_x4_cached, vec_dot_q5_0x4_q8_0_nrows};
    use super::q6k::vec_dot_q6_k_q8_k;
    use super::q8k::{quantize_row_q8_k, vec_dot_q4_k_q8_k, BlockQ8K};

    let q8k_rows = |nb: usize| -> Vec<BlockQ8K> {
        let mut y = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0; QK_K],
                bsums: [0; QK_K / 16],
            };
            rows * nb
        ];
        for m in 0..rows {
            quantize_row_q8_k(x_row(m), &mut y[m * nb..(m + 1) * nb]);
        }
        y
    };
    let q80_rows = |nb: usize| -> Vec<BlockQ80> {
        let mut y = vec![
            BlockQ80 {
                d: 0.0,
                qs: [0; QK8_0],
            };
            rows * nb
        ];
        for m in 0..rows {
            quantize_row_q8_0(x_row(m), &mut y[m * nb..(m + 1) * nb]);
        }
        y
    };
    // Per-cell kernels over one job's weight rows, tiled: `cell(m, j0, len)` fills
    // `out[m][j0..j0 + len]`.
    let tiled = |j_base: usize, j_len: usize, cell: &CellFn<'_>| -> Result<()> {
        let mut t = 0;
        while t < j_len {
            let len = ROWS_TILE.min(j_len - t);
            for m in 0..rows {
                // SAFETY: `j_base + t + len <= n <= out_stride` and `m < rows` were bounds-checked
                // above; each job owns columns `j_base..j_base + j_len` of every row.
                let o = unsafe { dst.row(m, out_stride, j_base + t, len) };
                cell(m, j_base + t, o)?;
            }
            t += len;
        }
        Ok(())
    };

    // Q4_K: Q8_K activations + integer dots (as `matmul_vec`). Within each tile, 4 activation
    // rows × 4 weight rows go through the 4×4 kernel (weights unpacked once per tile, bit-identical
    // to the per-cell dot); row and column tails use the per-cell dot itself.
    if ty == TensorType::Q4_K && k.is_multiple_of(QK_K) && k >= QK_K {
        use super::q8k::{vec_dot_q4_k_q8_k_4x4_with, Q4kTileKernel, Q4K_TILE};
        let nb = k / QK_K;
        let y = q8k_rows(nb);
        let _t = profile::time_q4k();
        let kernel = Q4kTileKernel::detected();
        let ym = |m: usize| &y[m * nb..(m + 1) * nb];
        let run = |jb: usize, jl: usize| -> Result<()> {
            let mut t = 0;
            while t < jl {
                let len = ROWS_TILE.min(jl - t);
                let j0 = jb + t;
                let len4 = len - len % Q4K_TILE;
                let mut m = 0;
                while m + Q4K_TILE <= rows {
                    let ys = [ym(m), ym(m + 1), ym(m + 2), ym(m + 3)];
                    let mut c = 0;
                    while c < len4 {
                        let mut o4 = [[0.0f32; Q4K_TILE]; Q4K_TILE];
                        vec_dot_q4_k_q8_k_4x4_with(kernel, weight, j0 + c, k, ys, &mut o4)?;
                        for (a, row) in o4.iter().enumerate() {
                            // SAFETY: `j0 + c + 4 <= j_base + j_len <= n <= out_stride` and
                            // `m + a < rows` were bounds-checked above; this job owns these columns.
                            let o = unsafe { dst.row(m + a, out_stride, j0 + c, Q4K_TILE) };
                            o.copy_from_slice(row);
                        }
                        c += Q4K_TILE;
                    }
                    if len4 < len {
                        for (a, ya) in ys.iter().enumerate() {
                            // SAFETY: as above.
                            let o = unsafe { dst.row(m + a, out_stride, j0 + len4, len - len4) };
                            for (l, oj) in o.iter_mut().enumerate() {
                                *oj = vec_dot_q4_k_q8_k(weight, (j0 + len4 + l) * k, k, ya)?;
                            }
                        }
                    }
                    m += Q4K_TILE;
                }
                for m in m..rows {
                    // SAFETY: as above.
                    let o = unsafe { dst.row(m, out_stride, j0, len) };
                    for (l, oj) in o.iter_mut().enumerate() {
                        *oj = vec_dot_q4_k_q8_k(weight, (j0 + l) * k, k, ym(m))?;
                    }
                }
                t += len;
            }
            Ok(())
        };
        return parallel_rows_multi(k, n, n_threads, &run);
    }

    // Q5_0: Q8_0 activations; the Q5_0×4 interleave (fat-N) or the row-major 4-row kernel.
    if ty == TensorType::Q5_0 && k.is_multiple_of(QK5_0) && k >= QK5_0 {
        let nb = k / QK5_0;
        let y = q80_rows(nb);
        let _t = profile::time_q5();
        if let Some(packed) = q5_0_x4_cached(weight, k, n) {
            let n4 = n & !3usize;
            let packed = packed.as_slice();
            let cell = |m: usize, j0: usize, o: &mut [f32]| -> Result<()> {
                vec_dot_q5_0x4_q8_0_nrows(packed, j0, k, &y[m * nb..(m + 1) * nb], o)
            };
            parallel_rows_multi(k, n4, n_threads, &|jb, jl| tiled(jb, jl, &cell))?;
            if n4 < n {
                for m in 0..rows {
                    // SAFETY: in bounds (checked above); the farm has joined.
                    let o = unsafe { dst.row(m, out_stride, n4, n - n4) };
                    vec_dot_q5_0_q8_0_nrows(weight, n4 * k, k, &y[m * nb..(m + 1) * nb], o)?;
                }
            }
            return Ok(());
        }
        let cell = |m: usize, j0: usize, o: &mut [f32]| -> Result<()> {
            vec_dot_q5_0_q8_0_nrows(weight, j0 * k, k, &y[m * nb..(m + 1) * nb], o)
        };
        return parallel_rows_multi(k, n, n_threads, &|jb, jl| tiled(jb, jl, &cell));
    }

    // Q6_K: Q8_K activations when `matmul_vec` would use them; otherwise the fused f32 path below.
    if ty == TensorType::Q6_K && q6k_uses_q8k(k, n, q6k_q8k_dev) {
        let nb = k / QK_K;
        let y = q8k_rows(nb);
        let _t = profile::time_q6k();
        let cell = |m: usize, j0: usize, o: &mut [f32]| -> Result<()> {
            let ym = &y[m * nb..(m + 1) * nb];
            for (l, oj) in o.iter_mut().enumerate() {
                *oj = vec_dot_q6_k_q8_k(weight, (j0 + l) * k, k, ym)?;
            }
            Ok(())
        };
        return parallel_rows_multi(k, n, n_threads, &|jb, jl| tiled(jb, jl, &cell));
    }

    // Q8_0: Q8_0 activations + the 2-row integer kernel.
    if ty == TensorType::Q8_0 && k.is_multiple_of(QK8_0) && k >= QK8_0 {
        let nb = k / QK8_0;
        let y = q80_rows(nb);
        let _t = profile::time_q80();
        let cell = |m: usize, j0: usize, o: &mut [f32]| -> Result<()> {
            vec_dot_q8_0_q8_0_nrows(weight, j0 * k, k, &y[m * nb..(m + 1) * nb], o)
        };
        return parallel_rows_multi(k, n, n_threads, &|jb, jl| tiled(jb, jl, &cell));
    }

    // Everything else (F32, F16, BF16, Q4_0/1, Q5_1, Q2_K..Q6_K f32 paths): every cell is an
    // independent `matmul_vec_chunk` dot, so any split gives the same bits. Types whose
    // `matmul_vec_chunk` arm dequantizes a row and runs `dot_f32_fast` dequantize each tile
    // once and reuse it for every activation row (same row values, same dot).
    let _t = profile::time_mm_other();
    let dequant_dot = dequant_dot_path(ty, k);
    let cell_fused = |m: usize, j0: usize, o: &mut [f32]| -> Result<()> {
        matmul_vec_chunk(weight, ty, k, x_row(m), o, j0)
    };
    let run = |jb: usize, jl: usize| -> Result<()> {
        if !dequant_dot {
            return tiled(jb, jl, &cell_fused);
        }
        let mut wt = vec![0.0f32; ROWS_TILE * k];
        let mut t = 0;
        while t < jl {
            let len = ROWS_TILE.min(jl - t);
            for r in 0..len {
                dequantize(weight, ty, (jb + t + r) * k, k, &mut wt[r * k..(r + 1) * k])?;
            }
            for m in 0..rows {
                let xm = x_row(m);
                // SAFETY: in bounds (checked above); this job owns these columns.
                let o = unsafe { dst.row(m, out_stride, jb + t, len) };
                for (r, oj) in o.iter_mut().enumerate() {
                    *oj = dot_f32_fast(&wt[r * k..(r + 1) * k], xm);
                }
            }
            t += len;
        }
        Ok(())
    };
    if n_threads == 1 || n < 64 {
        return run(0, n);
    }
    super::pool::parallel_items(n, n_threads, &run)
}

/// `true` when `matmul_vec_chunk` computes a cell as `dequantize` row + `dot_f32_fast`
/// (keep in sync with its match arms).
fn dequant_dot_path(ty: TensorType, k: usize) -> bool {
    match ty {
        TensorType::Q4_K | TensorType::Q5_K | TensorType::Q6_K if k.is_multiple_of(QK_K) => false,
        TensorType::Q4_0 if k.is_multiple_of(QK4_0) => false,
        TensorType::Q5_0 if k.is_multiple_of(QK5_0) => false,
        TensorType::Q8_0 if k.is_multiple_of(QK8_0) => false,
        TensorType::F32 => false,
        _ => true,
    }
}

/// [`matmul_vec`] for a sub-slice of a larger tensor (MoE expert slices): identical
/// arithmetic paths, but never consults or fills the Q5_0×4 / Q4_K×8 repack caches,
/// which key on the weight pointer and would otherwise copy every expert into the heap.
pub fn matmul_vec_no_repack(
    weight: &[u8],
    ty: TensorType,
    k: usize,
    n: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    matmul_vec_impl(weight, ty, k, n, x, out, false, dev_q6k_q8k())
}

/// Retired env flag (diagnostic only; never a user option). `ARTIFICER_DEV_Q6K_Q8K=1` used to
/// make every CPU Q6_K matmul quantize its activations to Q8_K (integer Q6_K×Q8_K dots, as
/// ggml's CPU backend does) at every width, instead of only on the old k ≥ 8192 && n ≤ 8192
/// speed heuristic. That flag behaviour is now the default for every Q6_K matmul, so the
/// variable is still parsed (and still prints its one-line notice when set) but no longer
/// changes the selection. Read once per process.
pub(crate) const DEV_Q6K_Q8K_ENV: &str = "ARTIFICER_DEV_Q6K_Q8K";

static DEV_Q6K_Q8K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn dev_q6k_q8k() -> bool {
    *DEV_Q6K_Q8K.get_or_init(|| {
        let on = dev_q6k_q8k_from(std::env::var(DEV_Q6K_Q8K_ENV).ok().as_deref());
        if on {
            eprintln!(
                "[artificer] {DEV_Q6K_Q8K_ENV}=1: DEV-ONLY Q8_K activations on all Q6_K matmuls"
            );
        }
        on
    })
}

/// Parse the dev flag value: only `1` / `true` / `on` (trimmed, case-insensitive) enable it.
pub(crate) fn dev_q6k_q8k_from(v: Option<&str>) -> bool {
    match v.map(|s| s.trim().to_ascii_lowercase()) {
        Some(t) => t == "1" || t == "true" || t == "on",
        None => false,
    }
}

/// Whether a Q6_K matmul of input width `k` and `n` rows takes the Q8_K-activation path:
/// every Q6_K matmul whose width is a whole number of Q8_K blocks (all real Q6_K tensors),
/// whatever `k` and `n`. This was the `ARTIFICER_DEV_Q6K_Q8K=1` behaviour; the old default
/// speed heuristic (Q8_K only for k ≥ 8192 && n ≤ 8192) sent mid-width Q6_K, including tied
/// LM heads and attn_v, to the scalar fused-f32 loop. The fused-f32 path remains only for
/// widths that are not a whole number of blocks. `n` and `dev` are kept for the callers and
/// tests but no longer affect the choice.
#[inline]
fn q6k_uses_q8k(k: usize, _n: usize, _dev: bool) -> bool {
    k.is_multiple_of(QK_K) && k >= QK_K
}

#[cfg(test)]
thread_local! {
    /// Test-only: how many times this thread entered the per-call `thread::scope` fallback of
    /// [`matmul_vec_impl`] (thread-local, so parallel tests do not see each other's calls).
    static SCOPED_SPAWN_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn matmul_vec_impl(
    weight: &[u8],
    ty: TensorType,
    k: usize,
    n: usize,
    x: &[f32],
    out: &mut [f32],
    allow_repack: bool,
    q6k_q8k_dev: bool,
) -> Result<()> {
    if x.len() != k || out.len() != n {
        return Err(CoreError::Shape(format!(
            "matmul_vec: x.len={} k={k} out.len={} n={n}",
            x.len(),
            out.len()
        )));
    }

    // Cap threads: oversubscription on high core-count CPUs hurts tiny mats;
    // large LM-head / SSM projections benefit from more than the old hard cap of 8.
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(16)
        .min(n)
        .max(1);

    // Q4_K hot path: Q8_K activation quant + integer dots (biggest CPU lever).
    if ty == TensorType::Q4_K && k.is_multiple_of(QK_K) && k >= QK_K {
        use super::q8k::{quantize_row_q8_k, BlockQ8K};
        use std::cell::RefCell;
        thread_local! {
            static Q8_BUF: RefCell<Vec<BlockQ8K>> = const { RefCell::new(Vec::new()) };
        }
        return Q8_BUF.with(|cell| {
            let mut buf = cell.borrow_mut();
            let nb = k / QK_K;
            if buf.len() < nb {
                buf.resize(
                    nb,
                    BlockQ8K {
                        d: 0.0,
                        qs: [0; QK_K],
                        bsums: [0; QK_K / 16],
                    },
                );
            }
            quantize_row_q8_k(x, &mut buf[..nb]);
            let _t = profile::time_q4k();
            parallel_matmul_q4k_q8k(weight, k, &buf[..nb], out, n_threads, allow_repack)
        });
    }

    // Q5_0 hot path: Q8_0 activation quant + integer dots (Nemotron ssm_in / ffn_up).
    if ty == TensorType::Q5_0 && k.is_multiple_of(QK5_0) && k >= QK5_0 {
        use super::q50::{quantize_row_q8_0, BlockQ80};
        use std::cell::RefCell;
        thread_local! {
            static Q80_BUF: RefCell<Vec<BlockQ80>> = const { RefCell::new(Vec::new()) };
        }
        return Q80_BUF.with(|cell| {
            let mut buf = cell.borrow_mut();
            let nb = k / QK5_0;
            if buf.len() < nb {
                buf.resize(
                    nb,
                    BlockQ80 {
                        d: 0.0,
                        qs: [0; QK8_0],
                    },
                );
            }
            quantize_row_q8_0(x, &mut buf[..nb]);
            let _t = profile::time_q5();
            parallel_matmul_q50_q80(weight, k, &buf[..nb], out, n_threads, allow_repack)
        });
    }

    // Q6_K hot path: Q8_K act quant + int dots (AVX2+FMA kernel, or its scalar fallback
    // without AVX2), for every Q6_K width that is a whole number of Q8_K blocks.
    if ty == TensorType::Q6_K && q6k_uses_q8k(k, n, q6k_q8k_dev) {
        use super::q8k::{quantize_row_q8_k, BlockQ8K};
        use std::cell::RefCell;
        thread_local! {
            static Q8_BUF_Q6: RefCell<Vec<BlockQ8K>> = const { RefCell::new(Vec::new()) };
        }
        return Q8_BUF_Q6.with(|cell| {
            let mut buf = cell.borrow_mut();
            let nb = k / QK_K;
            if buf.len() < nb {
                buf.resize(
                    nb,
                    BlockQ8K {
                        d: 0.0,
                        qs: [0; QK_K],
                        bsums: [0; QK_K / 16],
                    },
                );
            }
            quantize_row_q8_k(x, &mut buf[..nb]);
            let _t = profile::time_q6k();
            parallel_matmul_q6k_q8k(weight, k, &buf[..nb], out, n_threads)
        });
    }

    // Q8_0 hot path: Q8_0 activation quant + integer dots (LM head).
    if ty == TensorType::Q8_0 && k.is_multiple_of(QK8_0) && k >= QK8_0 {
        use super::q50::{quantize_row_q8_0, BlockQ80};
        use std::cell::RefCell;
        thread_local! {
            static Q80_BUF_OUT: RefCell<Vec<BlockQ80>> = const { RefCell::new(Vec::new()) };
        }
        return Q80_BUF_OUT.with(|cell| {
            let mut buf = cell.borrow_mut();
            let nb = k / QK8_0;
            if buf.len() < nb {
                buf.resize(
                    nb,
                    BlockQ80 {
                        d: 0.0,
                        qs: [0; QK8_0],
                    },
                );
            }
            quantize_row_q8_0(x, &mut buf[..nb]);
            let _t = profile::time_q80();
            parallel_matmul_q80_q80(weight, k, &buf[..nb], out, n_threads)
        });
    }

    if n_threads == 1 || n < 64 {
        let _t = profile::time_mm_other();
        return matmul_vec_chunk(weight, ty, k, x, out, 0);
    }
    let _t = profile::time_mm_other();

    #[cfg(test)]
    SCOPED_SPAWN_CALLS.with(|c| c.set(c.get() + 1));
    let chunk = n.div_ceil(n_threads);
    std::thread::scope(|scope| -> Result<()> {
        let mut remaining = out;
        let mut start = 0usize;
        let mut handles = Vec::new();
        while start < n {
            let end = (start + chunk).min(n);
            let (part, rest) = remaining.split_at_mut(end - start);
            let part_start = start;
            handles.push(scope.spawn(move || matmul_vec_chunk(weight, ty, k, x, part, part_start)));
            remaining = rest;
            start = end;
        }
        for h in handles {
            h.join()
                .map_err(|_| CoreError::Other("matmul thread panicked".into()))??;
        }
        Ok(())
    })
}

fn matmul_vec_chunk(
    weight: &[u8],
    ty: TensorType,
    k: usize,
    x: &[f32],
    out_chunk: &mut [f32],
    row_base: usize,
) -> Result<()> {
    match ty {
        TensorType::Q4_K if k.is_multiple_of(QK_K) => {
            for (local_j, out_j) in out_chunk.iter_mut().enumerate() {
                *out_j = fused_dot_q4_k(weight, (row_base + local_j) * k, k, x)?;
            }
            Ok(())
        }
        TensorType::Q5_K if k.is_multiple_of(QK_K) => {
            for (local_j, out_j) in out_chunk.iter_mut().enumerate() {
                *out_j = fused_dot_q5_k(weight, (row_base + local_j) * k, k, x)?;
            }
            Ok(())
        }
        TensorType::Q6_K if k.is_multiple_of(QK_K) => {
            for (local_j, out_j) in out_chunk.iter_mut().enumerate() {
                *out_j = fused_dot_q6_k(weight, (row_base + local_j) * k, k, x)?;
            }
            Ok(())
        }
        TensorType::Q4_0 if k.is_multiple_of(QK4_0) => {
            for (local_j, out_j) in out_chunk.iter_mut().enumerate() {
                *out_j = fused_dot_q4_0(weight, (row_base + local_j) * k, k, x)?;
            }
            Ok(())
        }
        TensorType::Q4_1 if k.is_multiple_of(QK4_0) => {
            let mut row = vec![0.0f32; k];
            for (local_j, out_j) in out_chunk.iter_mut().enumerate() {
                let j = row_base + local_j;
                dequantize(weight, TensorType::Q4_1, j * k, k, &mut row)?;
                *out_j = dot_f32_fast(&row, x);
            }
            Ok(())
        }
        TensorType::Q5_0 if k.is_multiple_of(QK5_0) => {
            for (local_j, out_j) in out_chunk.iter_mut().enumerate() {
                *out_j = fused_dot_q5_0(weight, (row_base + local_j) * k, k, x)?;
            }
            Ok(())
        }
        TensorType::Q5_1 if k.is_multiple_of(QK5_0) => {
            let mut row = vec![0.0f32; k];
            for (local_j, out_j) in out_chunk.iter_mut().enumerate() {
                let j = row_base + local_j;
                dequantize(weight, TensorType::Q5_1, j * k, k, &mut row)?;
                *out_j = dot_f32_fast(&row, x);
            }
            Ok(())
        }
        TensorType::Q2_K | TensorType::Q3_K if k.is_multiple_of(QK_K) => {
            let mut row = vec![0.0f32; k];
            for (local_j, out_j) in out_chunk.iter_mut().enumerate() {
                let j = row_base + local_j;
                dequantize(weight, ty, j * k, k, &mut row)?;
                *out_j = dot_f32_fast(&row, x);
            }
            Ok(())
        }
        TensorType::Q8_0 if k.is_multiple_of(QK8_0) => {
            for (local_j, out_j) in out_chunk.iter_mut().enumerate() {
                *out_j = fused_dot_q8_0(weight, (row_base + local_j) * k, k, x)?;
            }
            Ok(())
        }
        TensorType::F32 => matmul_f32_chunk(weight, k, x, out_chunk, row_base),
        _ => {
            let mut row = vec![0.0f32; k];
            for (local_j, out_j) in out_chunk.iter_mut().enumerate() {
                let j = row_base + local_j;
                dequantize(weight, ty, j * k, k, &mut row)?;
                *out_j = dot_f32_fast(&row, x);
            }
            Ok(())
        }
    }
}

fn matmul_f32_chunk(
    weight: &[u8],
    k: usize,
    x: &[f32],
    out_chunk: &mut [f32],
    row_base: usize,
) -> Result<()> {
    for (local_j, out_j) in out_chunk.iter_mut().enumerate() {
        let base = (row_base + local_j)
            .checked_mul(k)
            .and_then(|e| e.checked_mul(4))
            .ok_or_else(|| CoreError::Shape("F32 matmul offset overflow".into()))?;
        let need = k
            .checked_mul(4)
            .ok_or_else(|| CoreError::Shape("F32 matmul size overflow".into()))?;
        if base.saturating_add(need) > weight.len() {
            return Err(CoreError::Shape("F32 matmul OOB".into()));
        }
        let row_bytes = &weight[base..base + need];
        // Prefer aligned f32 view when possible for AVX2 dots.
        if base % 4 == 0 {
            // SAFETY: `row_bytes` is k*4 in-bounds bytes. f32 alignment is NOT checked: `base` is
            // always a multiple of 4, so the `if` is always true, and alignment rests on the weight
            // buffer itself starting 4-byte aligned (GGUF tensor data in a page-aligned mmap).
            // FIXME(0.1.x): check `row_bytes.as_ptr()` alignment (or use align_to) instead.
            let row_f32 =
                unsafe { std::slice::from_raw_parts(row_bytes.as_ptr() as *const f32, k) };
            *out_j = dot_f32_fast(row_f32, x);
        } else {
            let mut sum = 0.0f32;
            let mut i = 0;
            while i + 8 <= k {
                let mut a = [0.0f32; 8];
                for t in 0..8 {
                    a[t] = le_f32(row_bytes, (i + t) * 4)?;
                }
                sum += a[0] * x[i]
                    + a[1] * x[i + 1]
                    + a[2] * x[i + 2]
                    + a[3] * x[i + 3]
                    + a[4] * x[i + 4]
                    + a[5] * x[i + 5]
                    + a[6] * x[i + 6]
                    + a[7] * x[i + 7];
                i += 8;
            }
            while i < k {
                sum += le_f32(row_bytes, i * 4)? * x[i];
                i += 1;
            }
            *out_j = sum;
        }
    }
    Ok(())
}

#[inline]
fn le_f32(data: &[u8], o: usize) -> Result<f32> {
    let bytes: [u8; 4] = data
        .get(o..o + 4)
        .ok_or_else(|| CoreError::Shape("F32 read OOB".into()))?
        .try_into()
        .map_err(|_| CoreError::Shape("F32 read".into()))?;
    Ok(f32::from_le_bytes(bytes))
}

#[inline]
fn fused_dot_q4_0(data: &[u8], elem_offset: usize, k: usize, x: &[f32]) -> Result<f32> {
    let start_block = elem_offset / QK4_0;
    let nb = k / QK4_0;
    let mut sum = 0.0f32;
    for b in 0..nb {
        let base = (start_block + b) * BLOCK_Q4_0;
        if base + BLOCK_Q4_0 > data.len() {
            return Err(CoreError::Shape("Q4_0 OOB".into()));
        }
        let d = f16_to_f32(u16::from_le_bytes([data[base], data[base + 1]]));
        let qs = &data[base + 2..base + 18];
        let x0 = &x[b * QK4_0..];
        for j in 0..16 {
            let q0 = (qs[j] & 0x0F) as i8 as f32 - 8.0;
            let q1 = (qs[j] >> 4) as i8 as f32 - 8.0;
            sum += q0 * d * x0[j] + q1 * d * x0[j + 16];
        }
    }
    Ok(sum)
}

#[inline]
fn fused_dot_q5_0(data: &[u8], elem_offset: usize, k: usize, x: &[f32]) -> Result<f32> {
    let start_block = elem_offset / QK5_0;
    let nb = k / QK5_0;
    let mut sum = 0.0f32;
    for b in 0..nb {
        let base = (start_block + b) * BLOCK_Q5_0;
        if base + BLOCK_Q5_0 > data.len() {
            return Err(CoreError::Shape("Q5_0 OOB".into()));
        }
        let d = f16_to_f32(u16::from_le_bytes([data[base], data[base + 1]]));
        let qh = u32::from_le_bytes([
            data[base + 2],
            data[base + 3],
            data[base + 4],
            data[base + 5],
        ]);
        let qs = &data[base + 6..base + 22];
        let x0 = &x[b * QK5_0..];
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as i32;
            let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
            let q0 = ((qs[j] & 0x0F) as i32 | xh0) as f32 - 16.0;
            let q1 = ((qs[j] >> 4) as i32 | xh1) as f32 - 16.0;
            sum += q0 * d * x0[j] + q1 * d * x0[j + 16];
        }
    }
    Ok(sum)
}

#[inline]
fn fused_dot_q8_0(data: &[u8], elem_offset: usize, k: usize, x: &[f32]) -> Result<f32> {
    let start_block = elem_offset / QK8_0;
    let nb = k / QK8_0;
    let mut sum = 0.0f32;
    for b in 0..nb {
        let base = (start_block + b) * BLOCK_Q8_0;
        if base + BLOCK_Q8_0 > data.len() {
            return Err(CoreError::Shape("Q8_0 OOB".into()));
        }
        let d = f16_to_f32(u16::from_le_bytes([data[base], data[base + 1]]));
        let x0 = &x[b * QK8_0..];
        for j in 0..32 {
            sum += (data[base + 2 + j] as i8 as f32) * d * x0[j];
        }
    }
    Ok(sum)
}

fn fused_dot_q4_k(data: &[u8], elem_offset: usize, k: usize, x: &[f32]) -> Result<f32> {
    let start_block = elem_offset / QK_K;
    let nb = k / QK_K;
    let mut sum = 0.0f32;
    for b in 0..nb {
        let base = (start_block + b) * BLOCK_Q4_K;
        if base + BLOCK_Q4_K > data.len() {
            return Err(CoreError::Shape("Q4_K OOB".into()));
        }
        let d = f16_to_f32(u16::from_le_bytes([data[base], data[base + 1]]));
        let min = f16_to_f32(u16::from_le_bytes([data[base + 2], data[base + 3]]));
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&data[base + 4..base + 16]);
        let mut q = &data[base + 16..base + 144];
        let mut x_off = b * QK_K;
        let mut is = 0usize;
        for _ in 0..(QK_K / 64) {
            let (sc, m) = get_scale_min_k4(is, &scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let (sc, m) = get_scale_min_k4(is + 1, &scales);
            let d2 = d * sc as f32;
            let m2 = min * m as f32;

            // sum += d * sum(nibble*x) - m * sum(x)  (SIMD when available)
            let (sqx, sx) = q4k_sum_qx_x(q, &x[x_off..x_off + 32], false);
            sum += d1 * sqx - m1 * sx;
            let (sqx, sx) = q4k_sum_qx_x(q, &x[x_off + 32..x_off + 64], true);
            sum += d2 * sqx - m2 * sx;

            q = &q[32..];
            x_off += 64;
            is += 2;
        }
    }
    Ok(sum)
}

fn fused_dot_q5_k(data: &[u8], elem_offset: usize, k: usize, x: &[f32]) -> Result<f32> {
    let start_block = elem_offset / QK_K;
    let nb = k / QK_K;
    let mut sum = 0.0f32;
    for b in 0..nb {
        let base = (start_block + b) * BLOCK_Q5_K;
        if base + BLOCK_Q5_K > data.len() {
            return Err(CoreError::Shape("Q5_K OOB".into()));
        }
        let d = f16_to_f32(u16::from_le_bytes([data[base], data[base + 1]]));
        let min = f16_to_f32(u16::from_le_bytes([data[base + 2], data[base + 3]]));
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&data[base + 4..base + 16]);
        let qh = &data[base + 16..base + 48];
        let mut ql = &data[base + 48..base + 176];
        let mut x_off = b * QK_K;
        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for _ in 0..(QK_K / 64) {
            let (sc, m) = get_scale_min_k4(is, &scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let (sc, m) = get_scale_min_k4(is + 1, &scales);
            let d2 = d * sc as f32;
            let m2 = min * m as f32;
            for l in 0..32 {
                let n1 = (ql[l] & 0x0F) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 };
                sum += (d1 * n1 as f32 - m1) * x[x_off + l];
            }
            for l in 0..32 {
                let n2 = (ql[l] >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 };
                sum += (d2 * n2 as f32 - m2) * x[x_off + 32 + l];
            }
            ql = &ql[32..];
            x_off += 64;
            is += 2;
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);
        }
    }
    Ok(sum)
}

fn fused_dot_q6_k(data: &[u8], elem_offset: usize, k: usize, x: &[f32]) -> Result<f32> {
    let start_block = elem_offset / QK_K;
    let nb = k / QK_K;
    let mut sum = 0.0f32;
    for b in 0..nb {
        let base = (start_block + b) * BLOCK_Q6_K;
        if base + BLOCK_Q6_K > data.len() {
            return Err(CoreError::Shape("Q6_K OOB".into()));
        }
        let ql_all = &data[base..base + 128];
        let qh_all = &data[base + 128..base + 192];
        let scales: [i8; 16] = std::array::from_fn(|i| data[base + 192 + i] as i8);
        let d = f16_to_f32(u16::from_le_bytes([data[base + 208], data[base + 209]]));

        let mut x_base = b * QK_K;
        let mut ql = ql_all;
        let mut qh = qh_all;
        let mut sc_off = 0usize;

        for _ in 0..(QK_K / 128) {
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i32) - 32;
                let q2 = (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                let sc = &scales[sc_off..];
                sum += d * sc[is] as f32 * q1 as f32 * x[x_base + l];
                sum += d * sc[is + 2] as f32 * q2 as f32 * x[x_base + l + 32];
                sum += d * sc[is + 4] as f32 * q3 as f32 * x[x_base + l + 64];
                sum += d * sc[is + 6] as f32 * q4 as f32 * x[x_base + l + 96];
            }
            x_base += 128;
            ql = &ql[64..];
            qh = &qh[32..];
            sc_off += 8;
        }
    }
    Ok(sum)
}

#[cfg(test)]
pub(super) mod dev_q6k_q8k_tests {
    //! Q6_K kernel selection: the default and the retired ARTIFICER_DEV_Q6K_Q8K flag (now a
    //! no-op) both take the Q8_K reference path; a partial-block width is refused with a shape error.
    use super::*;
    use crate::quant::half::f32_to_f16;
    use crate::quant::q6k::vec_dot_q6_k_q8_k;
    use crate::quant::q8k::{quantize_row_q8_k, BlockQ8K};

    /// Deterministic Q6_K rows (n × k) with a sane per-block scale d ≈ 0.01 (bytes 208..210).
    pub(super) fn q6k_rows(k: usize, n: usize, seed: u32) -> Vec<u8> {
        let nb = n * (k / QK_K);
        let mut s = seed;
        let mut v: Vec<u8> = (0..nb * BLOCK_Q6_K)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect();
        let d = f32_to_f16(0.01).to_le_bytes();
        for b in 0..nb {
            v[b * BLOCK_Q6_K + 208..b * BLOCK_Q6_K + 210].copy_from_slice(&d);
        }
        v
    }

    pub(super) fn act(k: usize) -> Vec<f32> {
        (0..k)
            .map(|i| (((i * 37 + 11) % 101) as f32) * 0.02 - 1.0)
            .collect()
    }

    /// Today's fused-f32 Q6_K path, row by row (`fused_dot_q6_k`).
    pub(super) fn ref_f32(w: &[u8], k: usize, n: usize, x: &[f32]) -> Vec<f32> {
        (0..n)
            .map(|j| fused_dot_q6_k(w, j * k, k, x).unwrap())
            .collect()
    }

    /// The Q8_K-activation path, row by row, from the existing helpers.
    pub(super) fn ref_q8k(w: &[u8], k: usize, n: usize, x: &[f32]) -> Vec<f32> {
        let mut y = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0; QK_K],
                bsums: [0; QK_K / 16]
            };
            k / QK_K
        ];
        quantize_row_q8_k(x, &mut y);
        (0..n)
            .map(|j| vec_dot_q6_k_q8_k(w, j * k, k, &y).unwrap())
            .collect()
    }

    pub(super) fn run(
        w: &[u8],
        k: usize,
        n: usize,
        x: &[f32],
        dev: bool,
        repack: bool,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        matmul_vec_impl(w, TensorType::Q6_K, k, n, x, &mut out, repack, dev).unwrap();
        out
    }

    pub(super) fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    // (k, n): below 8192 (OLMoE attn_v k=2048, tiny-vicuna ffn_down k=5632), at/above 8192 with
    // n ≤ 8192 (Nemotron ffn_down k=12544), and n > 8192 (LM-head-like, excluded by default).
    const SHAPES: [(usize, usize); 5] =
        [(2048, 72), (5632, 40), (8192, 24), (12544, 20), (256, 8200)];

    /// Updated for the intentional behaviour change (owner-approved 2026-12-16): the default
    /// is now the old flag-on selection, i.e. every whole-block Q6_K width takes the Q8_K path,
    /// whatever `n` and whether or not the retired flag is set.
    #[test]
    fn default_selection_is_q8k_at_every_whole_block_width() {
        for k in (0..=16384).step_by(128) {
            for n in [1usize, 64, 8192, 8193, 50304] {
                let want = k % QK_K == 0 && k >= QK_K;
                assert_eq!(q6k_uses_q8k(k, n, false), want, "k={k} n={n}");
                assert_eq!(q6k_uses_q8k(k, n, true), want, "k={k} n={n} (flag)");
            }
        }
    }

    /// Updated for the intentional behaviour change (owner-approved 2026-12-16): the default
    /// path is now byte-identical to the Q8_K-activation reference at every shape, including
    /// the widths below 8192 and the n > 8192 LM-head-like shape that used to take fused f32.
    #[test]
    fn default_is_byte_identical_to_q8k_path_below_and_above_8192() {
        for (i, &(k, n)) in SHAPES.iter().enumerate() {
            let w = q6k_rows(k, n, 7 + i as u32);
            let x = act(k);
            let want = ref_q8k(&w, k, n, &x);
            for repack in [true, false] {
                assert_eq!(
                    bits(&run(&w, k, n, &x, false, repack)),
                    bits(&want),
                    "k={k} n={n} repack={repack}"
                );
            }
            // Public entry points with the variable unset take the same default path.
            if std::env::var_os(DEV_Q6K_Q8K_ENV).is_none() {
                let mut a = vec![0.0f32; n];
                let mut b = vec![0.0f32; n];
                matmul_vec(&w, TensorType::Q6_K, k, n, &x, &mut a).unwrap();
                matmul_vec_no_repack(&w, TensorType::Q6_K, k, n, &x, &mut b).unwrap();
                assert_eq!(bits(&a), bits(&want), "matmul_vec k={k} n={n}");
                assert_eq!(bits(&b), bits(&want), "matmul_vec_no_repack k={k} n={n}");
            }
        }
    }

    #[test]
    fn flag_on_every_width_matches_q8k_activation_reference() {
        for (i, &(k, n)) in SHAPES.iter().enumerate() {
            let w = q6k_rows(k, n, 7 + i as u32);
            let x = act(k);
            let want = ref_q8k(&w, k, n, &x);
            for repack in [true, false] {
                assert_eq!(
                    bits(&run(&w, k, n, &x, true, repack)),
                    bits(&want),
                    "k={k} n={n} repack={repack}"
                );
            }
        }
        // The Q8_K path really changes arithmetic vs the fused-f32 reference (the 0.1.4 default).
        let (k, n) = (2048, 72);
        let w = q6k_rows(k, n, 7);
        let x = act(k);
        assert_ne!(
            bits(&run(&w, k, n, &x, true, true)),
            bits(&ref_f32(&w, k, n, &x))
        );
    }

    #[test]
    fn flag_env_parsing_and_default_read() {
        assert!(!dev_q6k_q8k_from(None));
        for off in ["", "0", "false", "off", "no", "2", "yes"] {
            assert!(!dev_q6k_q8k_from(Some(off)), "{off:?}");
        }
        for on in ["1", " 1 ", "true", "TRUE", "on", "On"] {
            assert!(dev_q6k_q8k_from(Some(on)), "{on:?}");
        }
        assert_eq!(DEV_Q6K_Q8K_ENV, "ARTIFICER_DEV_Q6K_Q8K");
        // Read-once value follows the process environment (unset in normal test runs).
        let expect = dev_q6k_q8k_from(std::env::var(DEV_Q6K_Q8K_ENV).ok().as_deref());
        assert_eq!(dev_q6k_q8k(), expect);
        // Non-Q6_K widths below one Q8_K block never take the Q8_K path, flag or not.
        assert!(!q6k_uses_q8k(128, 4, true));
    }
}

/// Q6_K default path (Q8_K activations) vs the fused-f32 reference, within a tolerance.
#[cfg(test)]
mod q6k_default_q8k_tolerance_tests {
    use super::dev_q6k_q8k_tests::*;
    use super::*;

    /// Bound justification: Q8_K stores each 256-value activation block as int8 with one f32
    /// scale, so each activation is rounded by at most half a quantization step, d/2 with
    /// d = max|x| / 127, i.e. up to about 0.4% of the block maximum per value. The existing
    /// kernel test q6_int_matmul_close_to_fused_f32 (q6k.rs) allows 5% relative error for
    /// Q6_K x Q8_K against the f32 dot. This test uses the same 5e-2 on the relative L2 norm of
    /// the whole output vector, which is above the expected quantization error (a few percent
    /// at most, larger for single-block k=256 where there is no averaging over blocks) and far
    /// below the error of a wrong kernel, row stride or block alignment.
    const REL_L2_BOUND: f64 = 5e-2;

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        let num: f64 = a
            .iter()
            .zip(b)
            .map(|(x, y)| ((*x - *y) as f64).powi(2))
            .sum();
        let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
        (num / den.max(1e-30)).sqrt()
    }

    fn max_abs_rel(a: &[f32], b: &[f32]) -> f64 {
        let scale = b
            .iter()
            .fold(0.0f64, |m, y| m.max(y.abs() as f64))
            .max(1e-30);
        a.iter()
            .zip(b)
            .map(|(x, y)| (*x - *y).abs() as f64 / scale)
            .fold(0.0, f64::max)
    }

    /// k ∈ {256, 3072, 5632, 8192}: one block, Llama attn_v / tied LM-head width, tiny-vicuna
    /// ffn_down, the old heuristic boundary. n ∈ {1, 7, 63, 64, 65, 1024, 4096}: single row,
    /// odd counts, pool chunk edges and tails, attn_v-like, LM-head-like (kept small for CI).
    #[test]
    fn q6k_default_matches_f32_reference_within_tolerance_narrow_wide_and_tails() {
        let mut worst = 0.0f64;
        for (i, &k) in [256usize, 3072, 5632, 8192].iter().enumerate() {
            for (j, &n) in [1usize, 7, 63, 64, 65, 1024, 4096].iter().enumerate() {
                let w = q6k_rows(k, n, 11 + (i * 16 + j) as u32);
                let x = act(k);
                let f32_ref = ref_f32(&w, k, n, &x);
                let q8k_ref = ref_q8k(&w, k, n, &x);
                for repack in [true, false] {
                    // Default selection (dev = false).
                    let got = run(&w, k, n, &x, false, repack);
                    assert_eq!(
                        bits(&got),
                        bits(&q8k_ref),
                        "k={k} n={n} repack={repack}: default is not the Q8_K path"
                    );
                    let e = rel_l2(&got, &f32_ref);
                    worst = worst.max(e);
                    assert!(
                        e <= REL_L2_BOUND,
                        "k={k} n={n} repack={repack}: rel L2 {e:.3e} > {REL_L2_BOUND:.1e}"
                    );
                    assert!(
                        max_abs_rel(&got, &f32_ref) <= 5.0 * REL_L2_BOUND,
                        "k={k} n={n} repack={repack}: max abs err too large"
                    );
                }
                // Public entry point, default environment.
                let mut a = vec![0.0f32; n];
                matmul_vec(&w, TensorType::Q6_K, k, n, &x, &mut a).unwrap();
                assert_eq!(bits(&a), bits(&q8k_ref), "matmul_vec k={k} n={n}");
            }
        }
        eprintln!("q6k default vs f32 reference: worst rel L2 {worst:.3e}");
    }

    /// Q6_K widths that are not a whole number of blocks skip the Q8_K kernel and fall through to
    /// the generic path, whose Q6_K dequantizer only accepts block-aligned rows: both
    /// `matmul_vec` and `matmul_rows` return a shape error instead of a wrong result. `k * n`
    /// is a whole number of blocks in every case, so only the row width is misaligned. (Real
    /// GGUF Q6_K tensors always have whole-block rows.)
    #[test]
    fn q6k_partial_block_widths_are_rejected_not_miscomputed() {
        for &(k, n) in &[(128usize, 2usize), (128, 66), (384, 2), (384, 64), (640, 4)] {
            assert!(
                !q6k_uses_q8k(k, n, false) && !q6k_uses_q8k(k, n, true),
                "k={k}"
            );
            let w = q6k_rows(k * n, 1, 31 + k as u32);
            let x = act(k);
            let mut out = vec![0.0f32; n];
            assert!(
                matmul_vec(&w, TensorType::Q6_K, k, n, &x, &mut out).is_err(),
                "matmul_vec k={k} n={n}"
            );
            let rows = 3;
            let xr: Vec<f32> = (0..rows * k).map(|i| (i % 7) as f32 * 0.1).collect();
            let mut out = vec![0.0f32; rows * n];
            assert!(
                matmul_rows(&w, TensorType::Q6_K, k, n, rows, &xr, k, &mut out, n).is_err(),
                "matmul_rows k={k} n={n}"
            );
        }
    }

    /// Whole-block Q6_K widths, narrow ones included (the tied LM head / attn_v width 3072 that
    /// used to take the scalar path), never enter `matmul_vec`'s per-call `thread::scope`
    /// fallback; they run on the persistent pool. A partial-block width with n >= 64 still enters
    /// it before its dequantizer rejects the width, which shows the counter works.
    #[test]
    fn q6k_whole_block_widths_do_not_spawn_per_call_threads() {
        let spawns = || SCOPED_SPAWN_CALLS.with(|c| c.get());
        for &(k, n) in &[
            (256usize, 64usize),
            (3072, 64),
            (3072, 1024),
            (5632, 65),
            (8192, 128),
        ] {
            let w = q6k_rows(k, n, 5);
            let x = act(k);
            let mut out = vec![0.0f32; n];
            let before = spawns();
            matmul_vec(&w, TensorType::Q6_K, k, n, &x, &mut out).unwrap();
            matmul_vec_no_repack(&w, TensorType::Q6_K, k, n, &x, &mut out).unwrap();
            assert_eq!(
                spawns(),
                before,
                "k={k} n={n}: Q6_K spawned per-call threads"
            );
        }
        let parallel = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1);
        if parallel > 1 {
            let (k, n) = (384usize, 64usize);
            let w = q6k_rows(k * n, 1, 6);
            let x = act(k);
            let mut out = vec![0.0f32; n];
            let before = spawns();
            assert!(matmul_vec(&w, TensorType::Q6_K, k, n, &x, &mut out).is_err());
            assert_eq!(
                spawns(),
                before + 1,
                "control: partial-block Q6_K fallback not counted"
            );
        }
    }

    /// `matmul_rows` (prefill) takes the same default Q6_K path as `matmul_vec`, bit for bit,
    /// at the narrow and wide shapes above, with row counts that are not multiples of the tile.
    #[test]
    fn q6k_default_matmul_rows_bit_identical_to_matmul_vec() {
        for &(k, n) in &[(3072usize, 65usize), (3072, 1024), (5632, 63), (256, 7)] {
            for rows in [1usize, 3, 17] {
                let w = q6k_rows(k, n, 99);
                let xs = k + 3;
                let x: Vec<f32> = (0..rows * xs)
                    .map(|i| (((i * 29 + 5) % 97) as f32) * 0.02 - 0.9)
                    .collect();
                let os = n + 2;
                let mut got = vec![f32::NAN; rows * os];
                matmul_rows(&w, TensorType::Q6_K, k, n, rows, &x, xs, &mut got, os).unwrap();
                for m in 0..rows {
                    let mut want = vec![0.0f32; n];
                    matmul_vec(
                        &w,
                        TensorType::Q6_K,
                        k,
                        n,
                        &x[m * xs..m * xs + k],
                        &mut want,
                    )
                    .unwrap();
                    assert_eq!(
                        bits(&got[m * os..m * os + n]),
                        bits(&want),
                        "k={k} n={n} rows={rows} row {m}"
                    );
                }
            }
        }
    }
}

/// [`matmul_rows`] vs [`matmul_vec`] per row, bit for bit, for every hot and generic path.
/// The name carries `simd_parity_`, so it also runs once per kernel path (scalar, AVX2,
/// AVX-512 VNNI) in the child processes of `all_simd_levels_run_the_parity_tests`.
#[cfg(test)]
mod rows_tests {
    use super::*;
    use crate::model::moe_slice_tests::fake_blocks;

    fn weights(ty: TensorType, k: usize, n: usize, seed: u32) -> Vec<u8> {
        let elems = k * n;
        let mut r = seed;
        let mut f = move || {
            r = r.wrapping_mul(1664525).wrapping_add(1013904223);
            ((r >> 8) & 0xFFFF) as f32 / 65536.0 - 0.5
        };
        match ty {
            TensorType::F32 => (0..elems).flat_map(|_| f().to_le_bytes()).collect(),
            TensorType::F16 => (0..elems)
                .flat_map(|_| super::super::f32_to_f16(f()).to_le_bytes())
                .collect(),
            TensorType::BF16 => (0..elems)
                .flat_map(|_| ((f().to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
            _ => fake_blocks(ty, elems / ty.block_size() as usize, seed),
        }
    }

    fn acts(rows: usize, stride: usize, seed: u32) -> Vec<f32> {
        let mut r = seed;
        (0..rows * stride)
            .map(|_| {
                r = r.wrapping_mul(22695477).wrapping_add(1);
                ((r >> 9) & 0x7FFF) as f32 / 16384.0 - 1.0
            })
            .collect()
    }

    fn check(ty: TensorType, k: usize, n: usize, rows: usize, dev: bool, seed: u32) {
        let w = weights(ty, k, n, seed);
        let (xs, os) = (k + 3, n + 5);
        let x = acts(rows, xs, seed ^ 0x55);
        let mut got = vec![f32::NAN; rows * os];
        matmul_rows_impl(&w, ty, k, n, rows, &x, xs, &mut got, os, dev).unwrap();
        for m in 0..rows {
            let mut want = vec![0.0f32; n];
            matmul_vec_impl(&w, ty, k, n, &x[m * xs..m * xs + k], &mut want, true, dev).unwrap();
            let g = &got[m * os..m * os + n];
            for j in 0..n {
                assert_eq!(
                    g[j].to_bits(),
                    want[j].to_bits(),
                    "{ty:?} k={k} n={n} rows={rows} dev={dev}: row {m} col {j}: {} vs {}",
                    g[j],
                    want[j]
                );
            }
            // Padding between rows untouched.
            assert!(got[m * os + n..(m + 1) * os].iter().all(|v| v.is_nan()));
        }
        // Test-side eviction: `w` is a bare buffer no storage owner manages (no `GgufModel`
        // whose Drop would evict it), so evict its repacks before it is freed.
        let (lo, hi) = (w.as_ptr() as usize, w.as_ptr() as usize + w.len());
        super::super::q50_repack::evict_in(lo, hi);
        super::super::q4k_repack::evict_in(lo, hi);
    }

    /// A repacked bare buffer freed (after `evict_in`, as `check` does) and a new one of the
    /// same size allocated, likely at the same address: the cached repack must be the new
    /// buffer's, equal to a fresh repack, not the old one.
    #[test]
    fn repack_after_free_and_realloc_equals_a_fresh_repack() {
        use super::super::{q4k_repack, q50_repack};
        let (k, n) = (256usize, 256usize);
        let mut same = 0;
        for t in 0..8u32 {
            for ty in [TensorType::Q5_0, TensorType::Q4_K] {
                let cached = |w: &[u8]| match ty {
                    TensorType::Q5_0 => q50_repack::q5_0_x4_cached(w, k, n),
                    _ => q4k_repack::q4_k_x8_cached(w, k, n),
                };
                let fresh = |w: &[u8]| match ty {
                    TensorType::Q5_0 => q50_repack::repack_q5_0_x4(w, k, n).unwrap(),
                    _ => q4k_repack::repack_q4_k_x8(w, k, n).unwrap(),
                };
                let a = weights(ty, k, n, 100 + t);
                let pa = cached(&a).expect("repacked");
                assert_eq!(*pa, fresh(&a));
                // Test-side eviction for bare buffers no storage owner manages.
                let (alo, ahi) = (a.as_ptr() as usize, a.as_ptr() as usize + a.len());
                assert_eq!(
                    q50_repack::evict_in(alo, ahi) + q4k_repack::evict_in(alo, ahi),
                    1
                );
                drop(a);
                let b = weights(ty, k, n, 200 + t);
                same += usize::from(b.as_ptr() as usize == alo);
                let pb = cached(&b).expect("repacked");
                assert_eq!(*pb, fresh(&b), "{ty:?}: stale repack served");
                assert_ne!(*pb, *pa, "{ty:?}: different weights repack differently");
                let (lo, hi) = (b.as_ptr() as usize, b.as_ptr() as usize + b.len());
                q50_repack::evict_in(lo, hi);
                q4k_repack::evict_in(lo, hi);
            }
        }
        eprintln!("repack_after_free: {same}/16 reallocations at the same address");
    }

    #[test]
    fn simd_parity_matmul_rows_bit_identical_to_matmul_vec() {
        println!(
            "simd-kernel-path: {}",
            super::super::simd::simd_kernel_path()
        );
        let small: &[(usize, usize)] = &[
            (256, 1),
            (256, 7),
            (256, 63),
            (256, 64),
            (256, 100),
            (256, 256),
            (512, 300),
            (512, 1030),
        ];
        let types = [
            TensorType::Q4_K,
            TensorType::Q5_0,
            TensorType::Q6_K,
            TensorType::Q8_0,
            TensorType::Q4_0,
            TensorType::Q5_K,
            TensorType::F32,
            TensorType::F16,
            TensorType::BF16,
        ];
        let mut seed = 1u32;
        for &ty in &types {
            for &(k, n) in small {
                for rows in [1usize, 2, 3, 5, 64, 65] {
                    seed += 1;
                    check(ty, k, n, rows, false, seed);
                }
            }
        }
        // Q6_K through the Q8_K-activation kernel (dev flag), as `matmul_vec` selects it.
        for &(k, n) in small {
            for rows in [2usize, 64] {
                seed += 1;
                check(TensorType::Q6_K, k, n, rows, true, seed);
            }
        }
        // Pool split edge cases: fat-K (k >= 6144) and fat-N (n >= 8192, the Q5_0×4 tiles
        // rounded to 4 rows, plus a 2-row tail outside the interleave).
        for (ty, k, n) in [
            (TensorType::Q4_K, 6400usize, 2000usize),
            (TensorType::Q6_K, 8192, 1000),
            (TensorType::Q5_0, 256, 8200),
            (TensorType::Q5_0, 256, 8194),
            (TensorType::Q8_0, 256, 8200),
        ] {
            for rows in [3usize, 64] {
                seed += 1;
                check(ty, k, n, rows, false, seed);
            }
        }
    }

    /// Q4_K through the 4×4 tile path: activation-row counts and column counts on and off the
    /// 4-multiple (row tails, column tails inside a 16-row tile, tiles smaller than 4), and a
    /// 524-row prefill-sized batch, all bit-identical to `matmul_vec` per row. Runs again under
    /// every `ARTIFICER_SIMD` cap via `all_simd_levels_run_the_parity_tests`.
    #[test]
    fn simd_parity_q4k_matmul_rows_4x4_tiles_and_tails() {
        println!(
            "simd-kernel-path: {}",
            super::super::simd::simd_kernel_path()
        );
        let mut seed = 0x4a4a;
        for k in [256usize, 768] {
            for n in [1usize, 2, 3, 4, 5, 15, 16, 17, 33, 67] {
                for rows in [2usize, 3, 4, 5, 7, 8, 9, 17] {
                    seed += 1;
                    check(TensorType::Q4_K, k, n, rows, false, seed);
                }
            }
        }
        for (k, n, rows) in [(3072usize, 40usize, 524usize), (3072, 130, 6)] {
            seed += 1;
            check(TensorType::Q4_K, k, n, rows, false, seed);
        }
    }

    /// The scratch bound's Q8 term covers both activation layouts `matmul_rows` allocates.
    #[test]
    fn matmul_rows_act_bytes_covers_q8_k_and_q8_0() {
        use super::super::q50::BlockQ80;
        use super::super::q8k::BlockQ8K;
        assert_eq!(std::mem::size_of::<BlockQ8K>(), 4 + 256 + 32);
        assert_eq!(std::mem::size_of::<BlockQ80>(), 4 + 32);
        for k in [32usize, 256, 3136, 5120, 12544, 17504] {
            for rows in [1usize, 64] {
                let b = matmul_rows_act_bytes(rows, k);
                if k % QK_K == 0 {
                    assert!(
                        b >= rows * (k / QK_K) * std::mem::size_of::<BlockQ8K>(),
                        "k={k}"
                    );
                }
                assert!(
                    b >= rows * (k / QK8_0) * std::mem::size_of::<BlockQ80>(),
                    "k={k}"
                );
            }
        }
        // Q8_K is the larger layout per value (292/256 > 36/32 bytes).
        assert_eq!(matmul_rows_act_bytes(64, 12544), 64 * 49 * 292);
    }

    #[test]
    fn matmul_rows_rejects_short_buffers() {
        let w = weights(TensorType::F32, 4, 3, 1);
        let x = vec![0.0f32; 8];
        let mut out = vec![0.0f32; 6];
        assert!(matmul_rows(&w, TensorType::F32, 4, 3, 2, &x, 4, &mut out, 3).is_ok());
        assert!(matmul_rows(&w, TensorType::F32, 4, 3, 3, &x, 4, &mut out, 3).is_err());
        assert!(matmul_rows(&w, TensorType::F32, 4, 3, 2, &x, 3, &mut out, 3).is_err());
        assert!(matmul_rows(&w, TensorType::F32, 4, 3, 2, &x, 4, &mut out, 2).is_err());
        assert!(matmul_rows(&w, TensorType::F32, 4, 3, 0, &x, 4, &mut out, 3).is_ok());
    }
}
