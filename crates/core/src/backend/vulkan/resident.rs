//! Device-resident decode layers and batched prefill for the experimental Vulkan backend.
//!
//! A supported dense layer runs its attention block and feed-forward block as one recorded
//! sequence: normalization, Q/K/V products, biases, RoPE, KV cache writes, attention scores,
//! softmax, the value accumulation, the output product, residual adds and the feed-forward
//! block. Intermediate activations stay in device buffers. The KV cache lives in device
//! buffers across steps; the host cache is kept as a mirror so the per-operation path can
//! take over for unsupported layers or after the cache is truncated or cleared.

use ash::vk;
use gguf::TensorType;

use super::{
    blocks_ok, checked_mul, f16_flag, f32_bytes, matmul_kernel, matvec_kernel, push_of, to_f32,
    u32_of, weight_bytes_needed, Buf, Ctx, Download, Kernel, Step, Upload, VulkanBackend,
    WORKGROUP_ELEMS, WORKGROUP_ROWS,
};
use crate::error::{CoreError, Result};

/// Rotary embedding settings for a resident layer.
#[derive(Clone, Copy, Debug)]
pub struct ResidentRope<'a> {
    pub n_rot: usize,
    pub freq_base: f32,
    pub neox: bool,
    /// Per-pair frequency factors (NORM mode only).
    pub factors: Option<&'a [f32]>,
}

/// One dense layer, as raw tensor bytes, for the device-resident path.
#[derive(Clone, Copy, Debug)]
pub struct ResidentLayer<'a> {
    pub layer_idx: usize,
    pub attn_norm: &'a [f32],
    /// Gemma RMSNorm variant, scaling by `(1 + weight)`.
    pub gemma_norm: bool,
    pub q: (&'a [u8], TensorType),
    pub k: (&'a [u8], TensorType),
    pub v: (&'a [u8], TensorType),
    pub o: (&'a [u8], TensorType),
    pub q_b: Option<&'a [f32]>,
    pub k_b: Option<&'a [f32]>,
    pub v_b: Option<&'a [f32]>,
    pub o_b: Option<&'a [f32]>,
    pub rope: Option<ResidentRope<'a>>,
    /// Scale applied to Q before attention (Gemma embedding scaling), 1.0 otherwise.
    pub q_scale: f32,
    pub att_scale: f32,
    pub softcap: f32,
    /// Sliding window size, 0 when the layer attends to the whole context.
    pub window: usize,
    pub ffn_norm: &'a [f32],
    pub gate: (&'a [u8], TensorType),
    pub up: (&'a [u8], TensorType),
    pub down: (&'a [u8], TensorType),
    pub up_b: Option<&'a [f32]>,
    pub down_b: Option<&'a [f32]>,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub eps: f32,
}

/// Host mirror of the KV cache for one call: the resident path reads host rows when the
/// device copy is missing or stale, and writes rows it computes back to the host.
pub struct KvMirror<'a> {
    /// Identity of the host cache (its address), so a different cache resyncs.
    pub id: usize,
    pub n_layer: usize,
    pub n_ctx: usize,
    pub kv_dim: usize,
    /// Filled length of the host cache before this call.
    pub host_len: usize,
    pub read_k: &'a dyn Fn(usize, usize, &mut [f32]),
    pub write_k: &'a mut dyn FnMut(usize, usize, &[f32]),
    pub read_v: &'a dyn Fn(usize, usize, &mut [f32]),
    pub write_v: &'a mut dyn FnMut(usize, usize, &[f32]),
}

/// Device copy of the KV cache.
pub(super) struct DeviceKv {
    id: usize,
    n_ctx: usize,
    kv_dim: usize,
    pub(super) k: Vec<Buf>,
    pub(super) v: Vec<Buf>,
    /// Per layer: rows `[0, synced[layer])` are valid on the device. Layers of one step
    /// advance one after another, so each layer tracks its own filled length.
    synced: Vec<usize>,
    resyncs: u64,
}

fn groups_for(n: usize, per: u32) -> u32 {
    // Oversized counts are rejected against the device limit before submission.
    u32::try_from(n).unwrap_or(u32::MAX).div_ceil(per)
}

fn bytes_of(elems: usize) -> Result<u64> {
    Ok(checked_mul(elems, 4)? as u64)
}

/// Shape checks for a resident layer call. Returns an error for head counts, cache
/// dimensions, layer indices or tensor lengths that would make the shaders read or write
/// outside their buffers, or that would panic on a slice.
fn check_layer_call(layer: &ResidentLayer<'_>, rows: usize, mirror: &KvMirror<'_>) -> Result<()> {
    let shape = |m: String| CoreError::Shape(format!("Vulkan resident layer: {m}"));
    if layer.n_embd == 0
        || layer.n_ff == 0
        || layer.n_head == 0
        || layer.n_head_kv == 0
        || layer.head_dim == 0
        || rows == 0
    {
        return Err(shape("zero dimension".into()));
    }
    if layer.n_head < layer.n_head_kv || !layer.n_head.is_multiple_of(layer.n_head_kv) {
        return Err(shape(format!(
            "head count {} is not a multiple of KV head count {}",
            layer.n_head, layer.n_head_kv
        )));
    }
    if layer.layer_idx >= mirror.n_layer {
        return Err(shape(format!(
            "layer index {} is out of range for {} layers",
            layer.layer_idx, mirror.n_layer
        )));
    }
    let kvd = checked_mul(layer.n_head_kv, layer.head_dim)?;
    // The cache stores rows of mirror.kv_dim values, while the shaders index rows of
    // n_head_kv * head_dim values, so the widths must agree.
    if mirror.kv_dim != kvd {
        return Err(shape(format!(
            "KV cache row width {} does not match {}",
            mirror.kv_dim, kvd
        )));
    }
    let d = layer.n_embd;
    if layer.attn_norm.len() < d || layer.ffn_norm.len() < d {
        return Err(shape(
            "norm weight is shorter than the embedding size".into(),
        ));
    }
    let qd = checked_mul(layer.n_head, layer.head_dim)?;
    for (bias, width, name) in [
        (layer.q_b, qd, "Q"),
        (layer.k_b, kvd, "K"),
        (layer.v_b, kvd, "V"),
        (layer.o_b, d, "output"),
        (layer.up_b, layer.n_ff, "up"),
        (layer.down_b, d, "down"),
    ] {
        if bias.is_some_and(|b| b.len() < width) {
            return Err(shape(format!("{name} bias is shorter than {width}")));
        }
    }
    if let Some(rp) = layer.rope {
        let half = rp.n_rot.min(layer.head_dim) / 2;
        if let Some(f) = rp.factors {
            if !rp.neox && f.len() < half {
                return Err(shape("RoPE frequency factors are too short".into()));
            }
        }
    }
    Ok(())
}

/// Whether a weight matrix of type `ty` with `len` bytes has a Vulkan kernel.
pub fn weight_type_supported(ty: TensorType, k: usize, n: usize, len: usize) -> bool {
    matmul_kernel(ty).is_some()
        && blocks_ok(ty, k)
        && len >= weight_bytes_needed(ty, k, n).unwrap_or(usize::MAX)
}

fn supported(w: (&[u8], TensorType), k: usize, n: usize) -> bool {
    matmul_kernel(w.1).is_some()
        && blocks_ok(w.1, k)
        && w.0.len() >= weight_bytes_needed(w.1, k, n).unwrap_or(usize::MAX)
}

impl Ctx {
    fn upload_weight(&mut self, w: (&[u8], TensorType), k: usize, n: usize) -> Result<vk::Buffer> {
        let need = weight_bytes_needed(w.1, k, n).expect("supported type");
        self.weight(&w.0[..need], w.1)
    }

    /// Make sure the device KV cache matches `mirror`, resyncing from the host when the
    /// cache is new, was replaced, or the host length moved backwards (clear or truncate)
    /// or forwards (rows written by the per-operation path).
    fn kv_prepare(
        &mut self,
        mirror: &KvMirror<'_>,
        layer: usize,
        pos0: usize,
        rows: usize,
    ) -> Result<()> {
        let fresh = self.kv.as_ref().is_none_or(|kv| {
            kv.id != mirror.id
                || kv.n_ctx != mirror.n_ctx
                || kv.kv_dim != mirror.kv_dim
                || kv.k.len() != mirror.n_layer
        });
        let mut resyncs = 0;
        if fresh {
            if let Some(old) = self.kv.take() {
                resyncs = old.resyncs;
                for b in old.k.into_iter().chain(old.v) {
                    self.destroy_buf(b);
                }
            }
            let size = bytes_of(checked_mul(mirror.n_ctx, mirror.kv_dim)?)?.max(4);
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let mut k = Vec::new();
            let mut v = Vec::new();
            for _ in 0..mirror.n_layer {
                k.push(self.create_buf(size, usage, false)?.0);
                v.push(self.create_buf(size, usage, false)?.0);
            }
            self.kv = Some(DeviceKv {
                id: mirror.id,
                n_ctx: mirror.n_ctx,
                kv_dim: mirror.kv_dim,
                k,
                v,
                synced: vec![0; mirror.n_layer],
                resyncs,
            });
        }
        // The host length is `pos0` at the start of a step, or `pos0 + rows` once an earlier
        // layer of the same step has mirrored its rows. Anything else means the host cache
        // was cleared, truncated or extended outside the resident path.
        let host_ok = mirror.host_len == pos0 || mirror.host_len == pos0 + rows;
        let layer_ok = self.kv.as_ref().expect("kv").synced[layer] == pos0;
        if !fresh && host_ok && layer_ok {
            return Ok(());
        }
        // Copy host rows [0, pos0) of every layer to the device.
        let n = pos0.min(mirror.host_len);
        if n > 0 {
            let mut uploads = Vec::new();
            let mut row = vec![0.0f32; mirror.kv_dim];
            let (kb, vb): (Vec<vk::Buffer>, Vec<vk::Buffer>) = {
                let kv = self.kv.as_ref().expect("kv");
                (
                    kv.k.iter().map(|b| b.buffer).collect(),
                    kv.v.iter().map(|b| b.buffer).collect(),
                )
            };
            let mut kdata = vec![0.0f32; n * mirror.kv_dim];
            let mut vdata = vec![0.0f32; n * mirror.kv_dim];
            for l in 0..mirror.n_layer {
                for p in 0..n {
                    (mirror.read_k)(l, p, &mut row);
                    kdata[p * mirror.kv_dim..(p + 1) * mirror.kv_dim].copy_from_slice(&row);
                    (mirror.read_v)(l, p, &mut row);
                    vdata[p * mirror.kv_dim..(p + 1) * mirror.kv_dim].copy_from_slice(&row);
                }
                uploads.push(Upload {
                    dst: kb[l],
                    dst_offset: 0,
                    bytes: f32_bytes(&kdata).to_vec(),
                });
                uploads.push(Upload {
                    dst: vb[l],
                    dst_offset: 0,
                    bytes: f32_bytes(&vdata).to_vec(),
                });
            }
            let before = self.graph_submits;
            self.run_sequence(&uploads, &[], &[])?;
            // Loading the cache is bookkeeping, not a layer submission.
            self.graph_submits = before;
        }
        let kv = self.kv.as_mut().expect("kv");
        kv.synced.iter_mut().for_each(|s| *s = pos0);
        kv.resyncs += 1;
        Ok(())
    }
}

/// Recorded steps for a batch of rows through one layer.
struct LayerPlan {
    steps: Vec<Step>,
    uploads: Vec<Upload>,
}

impl VulkanBackend {
    /// Number of times the device KV cache was (re)loaded from the host (tests).
    pub fn kv_resyncs(&self) -> u64 {
        self.ctx
            .lock()
            .ok()
            .and_then(|c| c.kv.as_ref().map(|k| k.resyncs))
            .unwrap_or(0)
    }

    /// Whether the resident layer path supports every weight type of `layer`.
    pub fn resident_layer_supported(layer: &ResidentLayer<'_>) -> bool {
        let d = layer.n_embd;
        let qd = layer.n_head * layer.head_dim;
        let kvd = layer.n_head_kv * layer.head_dim;
        supported(layer.q, d, qd)
            && supported(layer.k, d, kvd)
            && supported(layer.v, d, kvd)
            && supported(layer.o, qd, d)
            && supported(layer.gate, d, layer.n_ff)
            && supported(layer.up, d, layer.n_ff)
            && supported(layer.down, layer.n_ff, d)
    }

    /// Run `rows` consecutive positions of one dense layer on the device in one submission.
    /// `x` holds `rows * n_embd` floats (row r at position `pos0 + r`) and is replaced by the
    /// layer output. Returns `Ok(false)` without changing anything when a weight type has no
    /// Vulkan kernel.
    pub fn resident_layer(
        &self,
        layer: &ResidentLayer<'_>,
        pos0: usize,
        rows: usize,
        x: &mut [f32],
        mirror: &mut KvMirror<'_>,
    ) -> Result<bool> {
        if !Self::resident_layer_supported(layer) {
            return Ok(false);
        }
        check_layer_call(layer, rows, mirror)?;
        let d = layer.n_embd;
        if rows == 0 || x.len() < checked_mul(rows, d)? {
            return Err(CoreError::Shape(
                "Vulkan resident layer: shape mismatch".into(),
            ));
        }
        let end = pos0
            .checked_add(rows)
            .ok_or_else(|| CoreError::Shape("Vulkan resident layer: position overflow".into()))?;
        if end > mirror.n_ctx {
            return Err(CoreError::ContextExceeded {
                need: end,
                max: mirror.n_ctx,
            });
        }
        let mut ctx = self.lock()?;
        ctx.kv_prepare(mirror, layer.layer_idx, pos0, rows)?;
        let plan = Self::plan_layer(&mut ctx, layer, pos0, rows, x)?;
        let (kb, vb) = {
            let kv = ctx.kv.as_ref().expect("kv");
            (kv.k[layer.layer_idx].buffer, kv.v[layer.layer_idx].buffer)
        };
        let kv_dim = mirror.kv_dim;
        let xb = ctx.scratch_ensure(0, bytes_of(checked_mul(rows, d)?)?)?;
        let kv_off = bytes_of(checked_mul(pos0, kv_dim)?)?;
        let kv_len = checked_mul(checked_mul(rows, kv_dim)?, 4)?;
        let mut downloads = vec![Download {
            src: xb,
            src_offset: 0,
            len: checked_mul(checked_mul(rows, d)?, 4)?,
        }];
        downloads.push(Download {
            src: kb,
            src_offset: kv_off,
            len: kv_len,
        });
        downloads.push(Download {
            src: vb,
            src_offset: kv_off,
            len: kv_len,
        });
        ctx.verify_layer_plan(&plan, &downloads)?;
        let res = ctx.run_sequence(&plan.uploads, &plan.steps, &downloads)?;
        f32_bytes_mut_copy(&res[0], &mut x[..rows * d]);
        let kall = to_f32(&res[1]);
        let vall = to_f32(&res[2]);
        for rr in 0..rows {
            let s = rr * kv_dim;
            (mirror.write_k)(layer.layer_idx, pos0 + rr, &kall[s..s + kv_dim]);
            (mirror.write_v)(layer.layer_idx, pos0 + rr, &vall[s..s + kv_dim]);
        }
        if let Some(kv) = ctx.kv.as_mut() {
            kv.synced[layer.layer_idx] = pos0 + rows;
        }
        Ok(true)
    }
}

fn f32_bytes_mut_copy(src: &[u8], dst: &mut [f32]) {
    for (o, c) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
        *o = f32::from_le_bytes(*c);
    }
}

fn push_f32(v: &mut Vec<u8>, x: f32) {
    v.extend_from_slice(&x.to_le_bytes());
}

impl VulkanBackend {
    fn plan_layer(
        ctx: &mut Ctx,
        l: &ResidentLayer<'_>,
        pos0: usize,
        rows: usize,
        x: &[f32],
    ) -> Result<LayerPlan> {
        let d = l.n_embd;
        let qd = checked_mul(l.n_head, l.head_dim)?;
        let kvd = checked_mul(l.n_head_kv, l.head_dim)?;
        let ff = l.n_ff;
        let r = u32_of(rows)?;

        // Weights.
        let wq = ctx.upload_weight(l.q, d, qd)?;
        let wk = ctx.upload_weight(l.k, d, kvd)?;
        let wv = ctx.upload_weight(l.v, d, kvd)?;
        let wo = ctx.upload_weight(l.o, qd, d)?;
        let wg = ctx.upload_weight(l.gate, d, ff)?;
        let wu = ctx.upload_weight(l.up, d, ff)?;
        let wd = ctx.upload_weight(l.down, ff, d)?;
        let (kc, vc) = {
            let kv = ctx.kv.as_ref().expect("kv");
            (kv.k[l.layer_idx].buffer, kv.v[l.layer_idx].buffer)
        };

        // Scratch buffers.
        let rd = bytes_of(checked_mul(rows, d)?)?;
        let bx = ctx.scratch_ensure(0, rd)?;
        let bn = ctx.scratch_ensure(1, rd)?;
        let rq = bytes_of(checked_mul(rows, qd)?)?;
        let bq = ctx.scratch_ensure(2, rq)?;
        let rkv = bytes_of(checked_mul(rows, kvd)?)?;
        let bk = ctx.scratch_ensure(3, rkv)?;
        let bv = ctx.scratch_ensure(4, rkv)?;
        let batt = ctx.scratch_ensure(5, rq)?;
        let max_len = pos0
            .checked_add(rows)
            .ok_or_else(|| CoreError::Shape("Vulkan resident layer: position overflow".into()))?;
        let scores = checked_mul(checked_mul(rows, l.n_head)?, max_len)?;
        let bscores = ctx.scratch_ensure(6, bytes_of(scores)?.max(4))?;
        let bproj = ctx.scratch_ensure(7, rd)?;
        let rff = bytes_of(checked_mul(rows, ff)?)?;
        let bg = ctx.scratch_ensure(8, rff)?;
        let bu = ctx.scratch_ensure(9, rff)?;
        let bdown = ctx.scratch_ensure(10, rd)?;
        let b_attn_norm = ctx.scratch_ensure(11, bytes_of(d)?)?;
        let b_ffn_norm = ctx.scratch_ensure(12, bytes_of(d)?)?;
        let half = l.rope.map(|rp| rp.n_rot.min(l.head_dim) / 2).unwrap_or(0);
        let b_ff = ctx.scratch_ensure(13, bytes_of(half.max(1))?)?;
        let bias_slot = |i: usize| 14 + i;

        let mut uploads = vec![
            Upload {
                dst: bx,
                dst_offset: 0,
                bytes: f32_bytes(&x[..rows * d]).to_vec(),
            },
            Upload {
                dst: b_attn_norm,
                dst_offset: 0,
                bytes: f32_bytes(&l.attn_norm[..d]).to_vec(),
            },
            Upload {
                dst: b_ffn_norm,
                dst_offset: 0,
                bytes: f32_bytes(&l.ffn_norm[..d]).to_vec(),
            },
        ];
        let mut steps: Vec<Step> = Vec::new();

        let norm = |src: vk::Buffer,
                    w: vk::Buffer,
                    dst: vk::Buffer,
                    len: usize,
                    nrows: usize|
         -> Result<Step> {
            let mut push = push_of(&[u32_of(len)?, u32_of(nrows)?, u32::from(l.gemma_norm)]);
            push_f32(&mut push, l.eps);
            Ok(Step {
                kernel: Kernel::RmsNorm,
                buffers: vec![src, w, dst],
                push,
                groups: [u32_of(nrows)?, 1, 1],
            })
        };
        let add = |dst: vk::Buffer, src: vk::Buffer, len: usize| -> Result<Step> {
            Ok(Step {
                kernel: Kernel::Add,
                buffers: vec![dst, src],
                push: push_of(&[u32_of(len)?]),
                groups: [groups_for(len, WORKGROUP_ELEMS), 1, 1],
            })
        };

        // Attention norm.
        steps.push(norm(bx, b_attn_norm, bn, d, rows)?);

        // Pre-allocate cooperative-matrix scratch buffers once at the maximum size needed
        // by any projection in this layer so no later step can reallocate and destroy a
        // buffer handle already recorded by an earlier step.
        let rpad = rows.next_multiple_of(16);
        let (coop_wh, coop_xh, coop_out) = if ctx.cooperative_matrix && rows > 1 {
            let shapes = [(d, qd), (d, kvd), (qd, d), (d, ff), (ff, d)];
            let mut max_wh = 4usize;
            for &(k, n) in &shapes {
                let size = checked_mul(
                    checked_mul(k.next_multiple_of(16), n.next_multiple_of(16))?,
                    2,
                )?;
                max_wh = max_wh.max(size);
            }
            let max_kpad = shapes
                .iter()
                .map(|&(k, _)| k.next_multiple_of(16))
                .max()
                .unwrap_or(16);
            let max_npad = shapes
                .iter()
                .map(|&(_, n)| n.next_multiple_of(16))
                .max()
                .unwrap_or(16);
            (
                Some(ctx.scratch_ensure(20, max_wh as u64)?),
                Some(ctx.scratch_ensure(21, checked_mul(checked_mul(rpad, max_kpad)?, 2)? as u64)?),
                Some(ctx.scratch_ensure(22, bytes_of(checked_mul(rpad, max_npad)?)?)?),
            )
        } else {
            (None, None, None)
        };

        // Products, optionally cooperative-matrix for F32 and quantized weights.
        let matmul = |ctx: &mut Ctx,
                      steps: &mut Vec<Step>,
                      w: vk::Buffer,
                      ty: TensorType,
                      k: usize,
                      n: usize,
                      inp: vk::Buffer,
                      out: vk::Buffer|
         -> Result<()> {
            // Cooperative matrices are used for batched prefill (rows > 1) only; single-token
            // decode keeps the exact matrix-vector kernels.
            let quantized = super::quant_kind(ty).is_some();
            let use_coop =
                ctx.cooperative_matrix && rows > 1 && (ty == TensorType::F32 || quantized);
            if use_coop {
                let kpad = k.next_multiple_of(16);
                let npad = n.next_multiple_of(16);
                let wh = coop_wh.expect("pre-allocated coop weight scratch");
                let xh = coop_xh.expect("pre-allocated coop input scratch");
                steps.push(
                    super::coop_weight_conversion(ty, w, wh, k, n)?
                        .expect("cooperative-matrix type"),
                );
                steps.push(Step {
                    kernel: Kernel::F32ToF16,
                    buffers: vec![inp, xh],
                    push: push_of(&[u32_of(k)?, r, u32_of(kpad)?, u32_of(rpad)?]),
                    groups: [groups_for(checked_mul(rpad, kpad)?, WORKGROUP_ELEMS), 1, 1],
                });
                // MatmulCoopF16 always writes a full rpad x npad tile grid; write directly
                // into `out` only when both rows and n are exact multiples of 16.
                let direct = npad == n && rpad == rows;
                let target = if direct {
                    out
                } else {
                    coop_out.expect("pre-allocated coop output scratch")
                };
                steps.push(Step {
                    kernel: Kernel::MatmulCoopF16,
                    buffers: vec![wh, xh, target],
                    push: push_of(&[u32_of(kpad)?, u32_of(npad)?, u32_of(rpad)?]),
                    groups: [u32_of(npad / 16)?, u32_of(rpad / 16)?, 1],
                });
                if !direct {
                    steps.push(Step {
                        kernel: Kernel::PackRows,
                        buffers: vec![target, out],
                        push: push_of(&[r, u32_of(n)?, u32_of(npad)?]),
                        groups: [groups_for(checked_mul(rows, n)?, WORKGROUP_ELEMS), 1, 1],
                    });
                }
                ctx.resident_coop_products += 1;
                return Ok(());
            }
            let kernel = if rows == 1 {
                matvec_kernel(ty).expect("supported")
            } else {
                matmul_kernel(ty).expect("supported")
            };
            let mut push = if rows == 1 {
                vec![u32_of(k)?, u32_of(n)?]
            } else {
                vec![u32_of(k)?, u32_of(n)?, r]
            };
            if ty == TensorType::F16 || ty == TensorType::BF16 {
                push.push(f16_flag(ty));
            }
            let groups = if rows == 1 {
                groups_for(n, WORKGROUP_ROWS)
            } else {
                groups_for(checked_mul(rows, n)?, WORKGROUP_ROWS)
            };
            steps.push(Step {
                kernel,
                buffers: vec![w, inp, out],
                push: push_of(&push),
                groups: [groups, 1, 1],
            });
            Ok(())
        };

        matmul(ctx, &mut steps, wq, l.q.1, d, qd, bn, bq)?;
        matmul(ctx, &mut steps, wk, l.k.1, d, kvd, bn, bk)?;
        matmul(ctx, &mut steps, wv, l.v.1, d, kvd, bn, bv)?;

        // Biases, repeated for every row.
        for (i, (bias, target, width)) in [(l.q_b, bq, qd), (l.k_b, bk, kvd), (l.v_b, bv, kvd)]
            .into_iter()
            .enumerate()
        {
            if let Some(b) = bias {
                let bb = ctx.scratch_ensure(bias_slot(i), bytes_of(checked_mul(rows, width)?)?)?;
                let mut rep = Vec::with_capacity(checked_mul(rows, width)?);
                for _ in 0..rows {
                    rep.extend_from_slice(&b[..width]);
                }
                uploads.push(Upload {
                    dst: bb,
                    dst_offset: 0,
                    bytes: f32_bytes(&rep).to_vec(),
                });
                steps.push(add(target, bb, checked_mul(rows, width)?)?);
            }
        }

        // RoPE.
        if let Some(rp) = l.rope {
            let n_rot = rp.n_rot.min(l.head_dim);
            if n_rot >= 2 {
                let use_ff = rp.factors.is_some() && !rp.neox;
                let factors: Vec<f32> = match rp.factors {
                    Some(f) if use_ff => f[..half].to_vec(),
                    _ => vec![1.0f32; half.max(1)],
                };
                uploads.push(Upload {
                    dst: b_ff,
                    dst_offset: 0,
                    bytes: f32_bytes(&factors).to_vec(),
                });
                for (buf, heads) in [(bq, l.n_head), (bk, l.n_head_kv)] {
                    let mut push = push_of(&[
                        u32_of(heads)?,
                        u32_of(l.head_dim)?,
                        u32_of(n_rot)?,
                        u32_of(pos0)?,
                        u32::from(rp.neox),
                        u32::from(use_ff),
                    ]);
                    push_f32(&mut push, rp.freq_base);
                    push_of(&[r]).iter().for_each(|b| push.push(*b));
                    let count = checked_mul(checked_mul(rows, heads)?, n_rot / 2)?;
                    steps.push(Step {
                        kernel: Kernel::RopeRows,
                        buffers: vec![buf, b_ff],
                        push,
                        groups: [groups_for(count, WORKGROUP_ROWS), 1, 1],
                    });
                }
            }
        }

        if l.q_scale != 1.0 {
            let len = checked_mul(rows, qd)?;
            let mut push = push_of(&[u32_of(len)?]);
            push_f32(&mut push, l.q_scale);
            steps.push(Step {
                kernel: Kernel::Scale,
                buffers: vec![bq],
                push,
                groups: [groups_for(len, WORKGROUP_ELEMS), 1, 1],
            });
        }

        // Store K and V rows in the device cache (rows * kvd contiguous floats each).
        let kv_elems = checked_mul(rows, kvd)?;
        for (src, dst) in [(bk, kc), (bv, vc)] {
            steps.push(Step {
                kernel: Kernel::CopyRow,
                buffers: vec![src, dst],
                push: push_of(&[u32_of(kv_elems)?, 0, u32_of(checked_mul(pos0, kvd)?)?]),
                groups: [groups_for(kv_elems, WORKGROUP_ELEMS), 1, 1],
            });
        }

        // Sliding window start: depends on the row for decode rows = 1; for batches use the
        // start of the first row only when no window is set. Windowed batches fall back.
        let start = if l.window > 0 {
            (pos0 + rows - 1).saturating_sub(l.window - 1)
        } else {
            0
        };
        let mut push = push_of(&[
            r,
            u32_of(pos0)?,
            u32_of(start)?,
            u32_of(l.n_head)?,
            u32_of(l.n_head_kv)?,
            u32_of(l.head_dim)?,
            u32_of(max_len)?,
        ]);
        push_f32(&mut push, l.att_scale);
        push_f32(&mut push, l.softcap);
        steps.push(Step {
            kernel: Kernel::AttnScores,
            buffers: vec![bq, kc, bscores],
            push,
            groups: [u32_of(max_len)?, u32_of(l.n_head)?, r],
        });
        steps.push(Step {
            kernel: Kernel::SoftmaxRows,
            buffers: vec![bscores],
            push: push_of(&[
                u32_of(pos0)?,
                u32_of(start)?,
                u32_of(l.n_head)?,
                u32_of(max_len)?,
            ]),
            groups: [u32_of(l.n_head)?, r, 1],
        });
        steps.push(Step {
            kernel: Kernel::AttnValues,
            buffers: vec![bscores, vc, batt],
            push: push_of(&[
                r,
                u32_of(pos0)?,
                u32_of(start)?,
                u32_of(l.n_head)?,
                u32_of(l.n_head_kv)?,
                u32_of(l.head_dim)?,
                u32_of(max_len)?,
            ]),
            groups: [groups_for(checked_mul(rows, qd)?, WORKGROUP_ROWS), 1, 1],
        });

        // Output projection, bias, residual.
        matmul(ctx, &mut steps, wo, l.o.1, qd, d, batt, bproj)?;
        if let Some(b) = l.o_b {
            let bb = ctx.scratch_ensure(bias_slot(3), bytes_of(checked_mul(rows, d)?)?)?;
            let mut rep = Vec::with_capacity(rows * d);
            for _ in 0..rows {
                rep.extend_from_slice(&b[..d]);
            }
            uploads.push(Upload {
                dst: bb,
                dst_offset: 0,
                bytes: f32_bytes(&rep).to_vec(),
            });
            steps.push(add(bproj, bb, checked_mul(rows, d)?)?);
        }
        steps.push(add(bx, bproj, checked_mul(rows, d)?)?);

        // Feed-forward block.
        steps.push(norm(bx, b_ffn_norm, bn, d, rows)?);
        matmul(ctx, &mut steps, wg, l.gate.1, d, ff, bn, bg)?;
        matmul(ctx, &mut steps, wu, l.up.1, d, ff, bn, bu)?;
        if let Some(b) = l.up_b {
            let bb = ctx.scratch_ensure(bias_slot(4), bytes_of(checked_mul(rows, ff)?)?)?;
            let mut rep = Vec::with_capacity(rows * ff);
            for _ in 0..rows {
                rep.extend_from_slice(&b[..ff]);
            }
            uploads.push(Upload {
                dst: bb,
                dst_offset: 0,
                bytes: f32_bytes(&rep).to_vec(),
            });
            steps.push(add(bu, bb, checked_mul(rows, ff)?)?);
        }
        steps.push(Step {
            kernel: Kernel::SiluMul,
            buffers: vec![bg, bu],
            push: push_of(&[u32_of(checked_mul(rows, ff)?)?]),
            groups: [groups_for(checked_mul(rows, ff)?, WORKGROUP_ELEMS), 1, 1],
        });
        matmul(ctx, &mut steps, wd, l.down.1, ff, d, bg, bdown)?;
        if let Some(b) = l.down_b {
            let bb = ctx.scratch_ensure(bias_slot(5), bytes_of(checked_mul(rows, d)?)?)?;
            let mut rep = Vec::with_capacity(rows * d);
            for _ in 0..rows {
                rep.extend_from_slice(&b[..d]);
            }
            uploads.push(Upload {
                dst: bb,
                dst_offset: 0,
                bytes: f32_bytes(&rep).to_vec(),
            });
            steps.push(add(bdown, bb, checked_mul(rows, d)?)?);
        }
        steps.push(add(bx, bdown, checked_mul(rows, d)?)?);

        Ok(LayerPlan { steps, uploads })
    }
}

impl Ctx {
    /// Check a recorded layer plan, including its downloads, before submission.
    fn verify_layer_plan(&self, plan: &LayerPlan, downloads: &[Download]) -> Result<()> {
        super::verify::check_sequence(
            &plan.uploads,
            &plan.steps,
            downloads,
            &|b| self.live_buffer_size(b),
            self.max_groups,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression test for the cooperative-matrix GPU MMU fault: runs on lavapipe (without
    /// hardware cooperative matrices) by planning a layer with `cooperative_matrix = true`
    /// and verifying buffer lifetimes and padded output sizes.
    #[test]
    fn coop_layer_plan_buffers_stay_live_and_cover_padded_tiles() {
        let Ok(mut ctx) = Ctx::new() else {
            if std::env::var("ARTIFICER_VULKAN_REQUIRE_DEVICE").is_ok_and(|v| v == "1") {
                panic!("ARTIFICER_VULKAN_REQUIRE_DEVICE=1 but Vulkan context failed");
            }
            return;
        };
        // Simulate a cooperative-matrix-capable device for planning checks only (never submitted).
        ctx.cooperative_matrix = true;

        let (d, qd, kvd, ff) = (256usize, 256usize, 128usize, 688usize);
        let norm = vec![1.0f32; d];
        let w_dq = vec![0u8; d * qd * 4];
        let w_dkv = vec![0u8; d * kvd * 4];
        let w_qd = vec![0u8; qd * d * 4];
        let w_dff = vec![0u8; d * ff * 4];
        let w_ffd = vec![0u8; ff * d * 4];
        let layer = ResidentLayer {
            layer_idx: 0,
            attn_norm: &norm,
            gemma_norm: false,
            q: (&w_dq, TensorType::F32),
            k: (&w_dkv, TensorType::F32),
            v: (&w_dkv, TensorType::F32),
            o: (&w_qd, TensorType::F32),
            q_b: None,
            k_b: None,
            v_b: None,
            o_b: None,
            rope: None,
            q_scale: 1.0,
            att_scale: 1.0 / 8.0,
            softcap: 0.0,
            window: 0,
            ffn_norm: &norm,
            gate: (&w_dff, TensorType::F32),
            up: (&w_dff, TensorType::F32),
            down: (&w_ffd, TensorType::F32),
            up_b: None,
            down_b: None,
            n_embd: d,
            n_ff: ff,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 64,
            eps: 1e-5,
        };
        let noop_read = |_: usize, _: usize, _: &mut [f32]| {};
        let mut noop_wk = |_: usize, _: usize, _: &[f32]| {};
        let mut noop_wv = |_: usize, _: usize, _: &[f32]| {};
        let mirror = KvMirror {
            id: 1,
            n_layer: 1,
            n_ctx: 64,
            kv_dim: kvd,
            host_len: 0,
            read_k: &noop_read,
            write_k: &mut noop_wk,
            read_v: &noop_read,
            write_v: &mut noop_wv,
        };
        ctx.kv_prepare(&mirror, 0, 0, 1).unwrap();

        // 1. Single-token F32 decode (rows = 1) must stay on MatvecF32, not MatmulCoopF16.
        let x1 = vec![0.0f32; d];
        let plan1 = VulkanBackend::plan_layer(&mut ctx, &layer, 0, 1, &x1).unwrap();
        ctx.verify_layer_plan(&plan1, &[]).unwrap();
        assert!(
            !plan1
                .steps
                .iter()
                .any(|s| s.kernel == Kernel::MatmulCoopF16),
            "single-token decode must not dispatch MatmulCoopF16"
        );

        // 2. Non-multiple-of-16 prefill (rows = 5, rpad = 16) with n_embd = 256 (npad == n)
        //    and n_ff = 688 > n_embd: every MatmulCoopF16 must write to a padded scratch
        //    buffer (>= 16 * npad * 4 bytes), be followed by PackRows, and reference only
        //    live buffers.
        let x5 = vec![0.0f32; 5 * d];
        let plan5 = VulkanBackend::plan_layer(&mut ctx, &layer, 0, 5, &x5).unwrap();
        ctx.verify_layer_plan(&plan5, &[]).unwrap();
        let coop_indices: Vec<usize> = plan5
            .steps
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (s.kernel == Kernel::MatmulCoopF16).then_some(i))
            .collect();
        assert_eq!(coop_indices.len(), 7, "all 7 projections should use coop");
        for i in coop_indices {
            assert_eq!(
                plan5.steps.get(i + 1).map(|s| s.kernel),
                Some(Kernel::PackRows),
                "rows=5 (rpad=16) must unpack padded coop output via PackRows"
            );
        }

        // 3. Exact multiple-of-16 prefill (rows = 16, n_embd = 256, n_ff = 688): all 7
        //    projections write directly into their output buffers without PackRows.
        let x16 = vec![0.0f32; 16 * d];
        let plan16 = VulkanBackend::plan_layer(&mut ctx, &layer, 0, 16, &x16).unwrap();
        ctx.verify_layer_plan(&plan16, &[]).unwrap();
        assert!(
            !plan16.steps.iter().any(|s| s.kernel == Kernel::PackRows),
            "rows=16 with multiple-of-16 widths needs no PackRows"
        );
        ctx.destroy();
    }
}

#[cfg(test)]
mod sequence_check_tests {
    use super::*;
    use crate::backend::vulkan::{push_of, Download, Step, Upload};

    fn ctx() -> Option<Ctx> {
        match Ctx::new() {
            Ok(c) => Some(c),
            Err(e) => {
                if std::env::var("ARTIFICER_VULKAN_REQUIRE_DEVICE").is_ok_and(|v| v == "1") {
                    panic!("ARTIFICER_VULKAN_REQUIRE_DEVICE=1 but Vulkan context failed: {e}");
                }
                None
            }
        }
    }

    fn copy_row(src: vk::Buffer, dst: vk::Buffer, width: u32, groups: u32) -> Step {
        Step {
            kernel: Kernel::CopyRow,
            buffers: vec![src, dst],
            push: push_of(&[width, 0, 0]),
            groups: [groups, 1, 1],
        }
    }

    /// Sequences submitted outside resident layers (feed-forward blocks, batched and
    /// cooperative-matrix products, quantized conversion) are checked before submission.
    #[test]
    fn run_sequence_rejects_bindings_smaller_than_the_kernel_touches() {
        let Some(mut ctx) = ctx() else { return };
        let src = ctx.scratch_ensure(0, 256).unwrap();
        let dst = ctx.scratch_ensure(1, 64).unwrap();
        // CopyRow of 32 floats writes 128 bytes into a 64-byte destination.
        let res = ctx.run_sequence(&[], &[copy_row(src, dst, 32, 1)], &[]);
        assert!(
            res.is_err(),
            "a destination smaller than the copied row must be rejected, got {res:?}"
        );
        let ok = ctx.run_sequence(&[], &[copy_row(src, dst, 16, 1)], &[]);
        assert!(ok.is_ok(), "a fitting copy must still run: {ok:?}");
        let upload = Upload {
            dst,
            dst_offset: 0,
            bytes: vec![0u8; 128],
        };
        let res = ctx.run_sequence(&[upload], &[], &[]);
        assert!(
            res.is_err(),
            "an upload past the buffer end must be rejected, got {res:?}"
        );
        let download = Download {
            src: dst,
            src_offset: 32,
            len: 64,
        };
        let res = ctx.run_sequence(&[], &[], &[download]);
        assert!(
            res.is_err(),
            "a download past the buffer end must be rejected, got {res:?}"
        );
        ctx.destroy();
    }

    #[test]
    fn run_sequence_rejects_push_constants_of_the_wrong_length() {
        let Some(mut ctx) = ctx() else { return };
        let a = ctx.scratch_ensure(0, 256).unwrap();
        let b = ctx.scratch_ensure(1, 256).unwrap();
        let c = ctx.scratch_ensure(2, 256).unwrap();
        // MatvecF16 declares k, n and the BF16 flag: 12 bytes.
        let step = Step {
            kernel: Kernel::MatvecF16,
            buffers: vec![a, b, c],
            push: push_of(&[8, 4]),
            groups: [1, 1, 1],
        };
        let res = ctx.run_sequence(&[], &[step], &[]);
        assert!(
            res.is_err(),
            "8 push-constant bytes for a 12-byte kernel must be rejected, got {res:?}"
        );
        ctx.destroy();
    }

    #[test]
    fn run_sequence_rejects_workgroup_counts_above_the_device_limit() {
        let Some(mut ctx) = ctx() else { return };
        let src = ctx.scratch_ensure(0, 256).unwrap();
        let dst = ctx.scratch_ensure(1, 256).unwrap();
        // One more workgroup than the device allows on the X axis.
        // SAFETY: the physical device belongs to this context's instance.
        let limit = unsafe { ctx.instance.get_physical_device_properties(ctx.physical) }
            .limits
            .max_compute_work_group_count[0];
        let step = copy_row(src, dst, 16, limit.saturating_add(1));
        let res = ctx.run_sequence(&[], &[step], &[]);
        assert!(
            res.is_err(),
            "a workgroup count above the device limit must be rejected, got {res:?}"
        );
        ctx.destroy();
    }
}

#[cfg(test)]
mod env_switch_tests {
    use crate::backend::vulkan::env_switch_enabled;

    #[test]
    fn switches_treat_zero_false_off_and_no_as_disabled() {
        for v in ["0", "false", "off", "no", "FALSE", "Off", "NO", " no "] {
            assert!(!env_switch_enabled(Some(v)), "{v:?} should disable");
        }
        // Unset or empty keeps the default, which is enabled.
        assert!(env_switch_enabled(None));
        assert!(env_switch_enabled(Some("")));
        assert!(env_switch_enabled(Some("  ")));
        for v in ["1", "true", "on", "yes", "garbage"] {
            assert!(env_switch_enabled(Some(v)), "{v:?} should stay enabled");
        }
    }
}
