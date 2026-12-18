//! `attn_row_keys` (a row of a bidirectional span reading keys past its own position) against
//! `layer::multi_head_attn` run at the last key's position with the row's own window start: bit
//! for bit, f32 and f16 caches, GQA, windows and softcap.

use super::*;
use crate::backend::CpuBackend;
use crate::forward::layer::multi_head_attn;
use gguf::synth::SynthModel;
use gguf::GgufModel;

#[test]
fn attn_row_keys_matches_multi_head_attn_at_the_last_key() {
    let spec = SynthModel {
        n_embd: 256,
        n_head: 4,
        n_kv: 2,
        n_ff: 256,
        seed: 5,
        ..SynthModel::tiny()
    };
    let model =
        LlamaModel::from_gguf(GgufModel::from_bytes(spec.build().unwrap()).unwrap()).unwrap();
    let _ = CpuBackend;
    let cfg = &model.config;
    let (n_head, n_head_kv, hd) = (4usize, 2usize, 64usize);
    let n_ctx = cfg.n_ctx as usize;
    let mut seed = 9u32;
    let mut f = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 8) & 0xFFFF) as f32 / 65536.0 - 0.5
    };
    for elem in [KvElem::F32, KvElem::F16] {
        let mut cache = KvCache::with_elem(cfg, elem);
        for t in 0..90 {
            let k: Vec<f32> = (0..cache.n_embd_kv).map(|_| f()).collect();
            let v: Vec<f32> = (0..cache.n_embd_kv).map(|_| f()).collect();
            cache.write(0, t, &k, &v);
        }
        let mut scratch = ForwardScratch::new(&model);
        for (window, softcap) in [(None, 0.0f32), (Some(8usize), 0.0), (Some(30), 20.0)] {
            // (p0, row, last): last == pos is plain causal; last > pos reads ahead.
            for (p0, r, last) in [
                (0usize, 0usize, 0usize),
                (0, 0, 5),
                (10, 3, 13),
                (10, 3, 40),
                (20, 0, 89),
                (20, 50, 89),
                (60, 7, 70),
            ] {
                let pos = p0 + r;
                let q: Vec<f32> = (0..scratch.q.len()).map(|_| f() * 3.0).collect();
                scratch.q.copy_from_slice(&q);
                let start = window.map_or(0, |w| pos.saturating_sub(w - 1));
                multi_head_attn(
                    &mut scratch,
                    &cache,
                    0,
                    last,
                    start,
                    n_head,
                    n_head_kv,
                    hd,
                    n_ctx,
                    0.125,
                    softcap,
                );
                let geo = AttnGeo {
                    layer_idx: 0,
                    p0,
                    window,
                    n_head,
                    n_head_kv,
                    head_dim: hd,
                    n_kv: cache.n_embd_kv,
                    att_scale: 0.125,
                    softcap,
                    att_stride: last + 1,
                };
                let mut out = vec![7.0f32; scratch.xb2.len()];
                let mut w = AttnWork::default();
                attn_row_keys(&geo, &cache, r, last, &q, &mut out, &mut w).unwrap();
                let qd = n_head * hd;
                let a: Vec<u32> = out[..qd].iter().map(|x| x.to_bits()).collect();
                let b: Vec<u32> = scratch.xb2[..qd].iter().map(|x| x.to_bits()).collect();
                assert_eq!(a, b, "{elem:?} {window:?} p0 {p0} r {r} last {last}");
            }
        }
    }
}

/// A last key at or past the chunk's score stride (or before the row) is refused with an
/// error in every build, instead of reading cache rows the chunk has not written.
#[test]
fn attn_row_keys_refuses_a_last_key_outside_the_chunk() {
    let spec = SynthModel {
        n_embd: 256,
        n_head: 4,
        n_kv: 2,
        n_ff: 256,
        seed: 5,
        ..SynthModel::tiny()
    };
    let model =
        LlamaModel::from_gguf(GgufModel::from_bytes(spec.build().unwrap()).unwrap()).unwrap();
    let mut cache = KvCache::with_elem(&model.config, KvElem::F32);
    let (k, v) = (vec![0.1f32; cache.n_embd_kv], vec![0.2f32; cache.n_embd_kv]);
    for t in 0..20 {
        cache.write(0, t, &k, &v);
    }
    let geo = AttnGeo {
        layer_idx: 0,
        p0: 10,
        window: None,
        n_head: 4,
        n_head_kv: 2,
        head_dim: 64,
        n_kv: cache.n_embd_kv,
        att_scale: 0.125,
        softcap: 0.0,
        att_stride: 15,
    };
    let q = vec![0.3f32; 4 * 64];
    let mut w = AttnWork::default();
    for (last, ok) in [
        (12usize, true),
        (14, true),
        (15, false),
        (19, false),
        (11, false),
    ] {
        let mut out = vec![0.0f32; 4 * 64];
        let res = attn_row_keys(&geo, &cache, 2, last, &q, &mut out, &mut w);
        assert_eq!(res.is_ok(), ok, "last {last}: {res:?}");
    }
}
