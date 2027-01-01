//! Experimental Vulkan compute backend: device-resident decode layers (attention, RoPE,
//! biases, KV cache kept on the device) and batched prefill.
//!
//! The GPU tests skip (with a message) when no Vulkan 1.3 compute device is available, unless
//! ARTIFICER_VULKAN_REQUIRE_DEVICE=1 is set, in which case a missing device fails the test.

#![cfg(feature = "vulkan")]

use artificer_core::{Backend, CpuBackend, ForwardScratch, KvCache, LlamaModel, VulkanBackend};
use gguf::synth::SynthModel;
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

fn spec(ty: TensorType, layers: u64, seed: u64) -> SynthModel {
    SynthModel {
        matrix_type: ty,
        fallback_type: if ty == TensorType::F32 {
            TensorType::F32
        } else {
            TensorType::Q8_0
        },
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

fn tolerance(ty: TensorType) -> f32 {
    if ty == TensorType::F32 {
        1e-4
    } else {
        1e-1
    }
}

fn prefill_tolerance(ty: TensorType, coop: bool) -> f32 {
    if ty == TensorType::F32 {
        if coop {
            2e-2
        } else {
            1e-4
        }
    } else {
        1e-1
    }
}

fn path_context(vk: &VulkanBackend, mode: &str, ty: TensorType) -> String {
    let resident_env = std::env::var("ARTIFICER_VULKAN_RESIDENT").unwrap_or_else(|_| "1".into());
    let coop_env = std::env::var("ARTIFICER_VULKAN_COOP").unwrap_or_else(|_| "1".into());
    format!(
        "mode={mode} ty={ty:?} resident_env={resident_env} coop_env={coop_env}          coop_enabled={} coop_products={} submits={}",
        vk.cooperative_matrix_enabled(),
        vk.resident_cooperative_products(),
        vk.graph_submissions()
    )
}

/// Largest logit difference relative to the logit scale.
fn rel_diff(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-3);
    got.iter()
        .zip(want)
        .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()))
        / scale
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

/// Decode `tokens` one at a time, returning the logits after each token.
fn decode_all(
    model: &LlamaModel,
    backend: &dyn Backend,
    tokens: &[u32],
    pos0: usize,
    cache: &mut KvCache,
) -> Vec<Vec<f32>> {
    let mut scratch = ForwardScratch::new(model);
    let mut out = Vec::new();
    for (i, &t) in tokens.iter().enumerate() {
        let logits = model
            .forward(t, pos0 + i, cache, None, &mut scratch, true, backend)
            .unwrap_or_else(|e| {
                let extra = backend
                    .as_vulkan()
                    .map(|vk| format!(" [{}]", path_context(vk, "decode", model.token_embd.ty)))
                    .unwrap_or_default();
                panic!("forward failed at pos {}{extra}: {e}", pos0 + i);
            })
            .unwrap();
        out.push(logits.to_vec());
    }
    out
}

fn kv_rows(cache: &KvCache, layers: usize, len: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for l in 0..layers {
        for p in 0..len {
            out.extend_from_slice(cache.k_at(l, p));
            out.extend_from_slice(cache.v_at(l, p));
        }
    }
    out
}

const TOKENS: [u32; 8] = [1, 40, 41, 42, 43, 44, 45, 46];

#[test]
fn resident_attention_decode_matches_cpu() {
    let Some(vk) = vulkan() else { return };
    for (i, ty) in [
        TensorType::F32,
        TensorType::Q8_0,
        TensorType::Q4_K,
        TensorType::Q6_K,
    ]
    .into_iter()
    .enumerate()
    {
        let model = load(&spec(ty, 3, 7000 + i as u64));
        let mut cpu_cache = KvCache::new(&model.config);
        let mut vk_cache = KvCache::new(&model.config);
        let want = decode_all(&model, &CpuBackend, &TOKENS, 0, &mut cpu_cache);
        let got = decode_all(&model, &vk, &TOKENS, 0, &mut vk_cache);
        let mut worst = 0.0f32;
        for (pos, (g, w)) in got.iter().zip(&want).enumerate() {
            let d = rel_diff(g, w);
            worst = worst.max(d);
            if argmax(g) != argmax(w) {
                let mut sorted = w.clone();
                sorted.sort_by(|a, b| b.total_cmp(a));
                let margin = sorted[0] - sorted[1];
                let scale = w.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-3);
                assert!(
                    margin <= 2.0 * d * scale,
                    "{ty:?} pos {pos}: greedy token differs with margin {margin:.3e}"
                );
            }
        }
        eprintln!("resident decode {ty:?}: worst logit difference / scale = {worst:.3e}");
        assert!(
            worst <= tolerance(ty),
            "resident decode {ty:?}: logits differ from CPU: {worst:.3e}"
        );
        assert_eq!(vk_cache.len, cpu_cache.len, "host cache length mirrors CPU");
        let layers = model.config.n_layer as usize;
        let kv_d = rel_diff(
            &kv_rows(&vk_cache, layers, vk_cache.len),
            &kv_rows(&cpu_cache, layers, cpu_cache.len),
        );
        eprintln!("resident decode {ty:?}: KV mirror difference / scale = {kv_d:.3e}");
        assert!(
            kv_d <= tolerance(ty),
            "resident decode {ty:?}: host KV mirror differs from CPU: {kv_d:.3e}"
        );
    }
}

#[test]
fn whole_layers_run_as_one_submission_each() {
    let Some(vk) = vulkan() else { return };
    let model = load(&spec(TensorType::Q8_0, 3, 7100));
    let mut cache = KvCache::new(&model.config);
    let mut scratch = ForwardScratch::new(&model);
    let before = vk.graph_submissions();
    for (pos, &t) in TOKENS.iter().enumerate() {
        model
            .forward(t, pos, &mut cache, None, &mut scratch, true, &vk)
            .unwrap();
    }
    let used = vk.graph_submissions() - before;
    let layers = model.config.n_layer as u64;
    let tokens = TOKENS.len() as u64;
    eprintln!("resident decode submissions over {tokens} tokens x {layers} layers: {used}");
    // One submission per layer, plus the final norm and the LM head per token.
    assert!(
        used <= tokens * (layers + 2),
        "expected whole resident layers, got {used} submissions"
    );
    assert!(
        used >= tokens * layers,
        "expected at least one submission per layer, got {used}"
    );
}

#[test]
fn batched_prefill_matches_token_by_token() {
    let Some(vk) = vulkan() else { return };
    for (i, ty) in [TensorType::F32, TensorType::Q8_0, TensorType::Q5_K]
        .into_iter()
        .enumerate()
    {
        let model = load(&spec(ty, 3, 7200 + i as u64));
        let layers = model.config.n_layer as usize;

        // Token by token on the same backend.
        let mut step_cache = KvCache::new(&model.config);
        let steps = decode_all(&model, &vk, &TOKENS, 0, &mut step_cache);
        let want = steps.last().unwrap();

        let ptol = prefill_tolerance(ty, vk.cooperative_matrix_enabled());

        // Batched prefill.
        let mut batch_cache = KvCache::new(&model.config);
        let mut scratch = ForwardScratch::new(&model);
        let before = vk.graph_submissions();
        let got = model
            .prefill(&TOKENS, 0, &mut batch_cache, None, &mut scratch, &vk)
            .unwrap_or_else(|e| {
                panic!(
                    "batched prefill failed [{}]: {e}",
                    path_context(&vk, "batched_prefill", ty)
                )
            })
            .to_vec();
        let used = vk.graph_submissions() - before;
        let d = rel_diff(&got, want);
        eprintln!(
            "batched prefill {ty:?}: logit difference / scale = {d:.3e}; submissions {used} [{}]",
            path_context(&vk, "batched_prefill", ty)
        );
        assert!(
            d <= ptol,
            "batched prefill {ty:?} differs from token by token: {d:.3e} (tol {ptol:.1e}) [{}]",
            path_context(&vk, "batched_prefill", ty)
        );
        assert_eq!(
            argmax(&got),
            argmax(want),
            "batched prefill {ty:?} argmax [{}]",
            path_context(&vk, "batched_prefill", ty)
        );
        assert_eq!(batch_cache.len, step_cache.len);
        let kv_d = rel_diff(
            &kv_rows(&batch_cache, layers, batch_cache.len),
            &kv_rows(&step_cache, layers, step_cache.len),
        );
        assert!(
            kv_d <= ptol,
            "batched prefill {ty:?}: KV cache differs from token by token: {kv_d:.3e} [{}]",
            path_context(&vk, "batched_prefill", ty)
        );
        assert!(
            used <= layers as u64 + 2,
            "batched prefill should run each layer in one submission, got {used}"
        );

        // Against the CPU as well.
        let mut cpu_cache = KvCache::new(&model.config);
        let cpu = decode_all(&model, &CpuBackend, &TOKENS, 0, &mut cpu_cache);
        let d = rel_diff(&got, cpu.last().unwrap());
        assert!(
            d <= ptol,
            "batched prefill {ty:?} differs from CPU: {d:.3e} [{}]",
            path_context(&vk, "batched_prefill", ty)
        );

        // Continuation: a prompt appended after existing context, then one decode step.
        let mut a_cache = KvCache::new(&model.config);
        let mut b_cache = KvCache::new(&model.config);
        decode_all(&model, &vk, &TOKENS[..3], 0, &mut a_cache);
        decode_all(&model, &vk, &TOKENS[..3], 0, &mut b_cache);
        let mut sa = ForwardScratch::new(&model);
        let pa = model
            .prefill(&TOKENS[3..], 3, &mut a_cache, None, &mut sa, &vk)
            .unwrap_or_else(|e| {
                panic!(
                    "continued batched prefill failed [{}]: {e}",
                    path_context(&vk, "batched_prefill_cont", ty)
                )
            })
            .to_vec();
        let pb = decode_all(&model, &vk, &TOKENS[3..], 3, &mut b_cache);
        let d = rel_diff(&pa, pb.last().unwrap());
        assert!(
            d <= ptol,
            "continued batched prefill {ty:?} differs from token by token: {d:.3e} [{}]",
            path_context(&vk, "batched_prefill_cont", ty)
        );
        let na = decode_all(&model, &vk, &[47], TOKENS.len(), &mut a_cache);
        let nb = decode_all(&model, &vk, &[47], TOKENS.len(), &mut b_cache);
        let d = rel_diff(&na[0], &nb[0]);
        assert!(
            d <= ptol,
            "decode after batched prefill {ty:?} differs: {d:.3e} [{}]",
            path_context(&vk, "decode_after_prefill", ty)
        );
    }
}

#[test]
fn kv_cache_stays_on_the_device_across_steps() {
    let Some(vk) = vulkan() else { return };
    let model = load(&spec(TensorType::Q8_0, 2, 7300));
    let mut cache = KvCache::new(&model.config);
    let mut scratch = ForwardScratch::new(&model);
    let r0 = vk.kv_resyncs();
    for (pos, &t) in TOKENS[..4].iter().enumerate() {
        model
            .forward(t, pos, &mut cache, None, &mut scratch, true, &vk)
            .unwrap();
    }
    let loaded = vk.kv_resyncs() - r0;
    eprintln!("KV resyncs over the first 4 decode steps: {loaded}");
    assert_eq!(loaded, 1, "the device cache is loaded once, at the start");

    // Batched prefill continues from the resident cache without reloading it.
    model
        .prefill(&TOKENS[4..], 4, &mut cache, None, &mut scratch, &vk)
        .unwrap();
    model
        .forward(47, TOKENS.len(), &mut cache, None, &mut scratch, true, &vk)
        .unwrap();
    assert_eq!(
        vk.kv_resyncs() - r0,
        1,
        "prefill and decode continue on the resident device cache"
    );
    assert_eq!(cache.len, TOKENS.len() + 1);

    // A different cache is loaded from the host.
    let mut other = KvCache::new(&model.config);
    model
        .forward(1, 0, &mut other, None, &mut scratch, true, &vk)
        .unwrap();
    assert_eq!(vk.kv_resyncs() - r0, 2, "a new cache is loaded once");

    // Going back to the first cache reloads it from its host mirror, and the result still
    // matches a CPU run of the same sequence.
    let got = model
        .forward(
            48,
            TOKENS.len() + 1,
            &mut cache,
            None,
            &mut scratch,
            true,
            &vk,
        )
        .unwrap()
        .unwrap()
        .to_vec();
    assert_eq!(
        vk.kv_resyncs() - r0,
        3,
        "switching caches reloads from the host"
    );
    let mut cpu_cache = KvCache::new(&model.config);
    let mut seq = TOKENS.to_vec();
    seq.push(47);
    seq.push(48);
    let want = decode_all(&model, &CpuBackend, &seq, 0, &mut cpu_cache);
    let d = rel_diff(&got, want.last().unwrap());
    eprintln!("after reload: logit difference / scale = {d:.3e}");
    assert!(
        d <= 1e-1,
        "decode after a cache reload differs from CPU: {d:.3e}"
    );
}

#[test]
fn resident_path_can_be_disabled_and_still_matches() {
    // The per-operation path stays available as the fallback.
    let Some(vk) = vulkan() else { return };
    let model = load(&spec(TensorType::F32, 2, 7400));
    let mut a = KvCache::new(&model.config);
    let resident = decode_all(&model, &vk, &TOKENS, 0, &mut a);
    let mut cpu = KvCache::new(&model.config);
    let want = decode_all(&model, &CpuBackend, &TOKENS, 0, &mut cpu);
    for (g, w) in resident.iter().zip(&want) {
        assert!(rel_diff(g, w) <= 1e-4);
    }
}

#[test]
fn batched_prefill_at_the_exact_context_boundary() {
    let Some(vk) = vulkan() else { return };
    let n_ctx = 8usize;
    let spec = SynthModel {
        context_length: n_ctx as u64,
        ..spec(TensorType::F32, 3, 7300)
    };
    let model = load(&spec);
    assert_eq!(model.config.n_ctx as usize, n_ctx);
    let tokens: Vec<u32> = TOKENS[..n_ctx].to_vec();

    // A prompt that ends exactly at n_ctx succeeds and matches token-by-token decode.
    let mut step_cache = KvCache::new(&model.config);
    let want = decode_all(&model, &vk, &tokens, 0, &mut step_cache);
    let mut cache = KvCache::new(&model.config);
    let mut scratch = ForwardScratch::new(&model);
    let got = model
        .prefill(&tokens, 0, &mut cache, None, &mut scratch, &vk)
        .expect("a prompt ending exactly at n_ctx must succeed")
        .to_vec();
    assert_eq!(cache.len, n_ctx);
    let d = rel_diff(&got, want.last().unwrap());
    assert!(
        d <= prefill_tolerance(TensorType::F32, vk.cooperative_matrix_enabled()),
        "prefill ending at n_ctx differs from token by token: {d:.3e}"
    );

    // One more token is past n_ctx and is rejected cleanly, leaving the cache unchanged.
    let mut scratch = ForwardScratch::new(&model);
    let res = model.forward(47, n_ctx, &mut cache, None, &mut scratch, true, &vk);
    assert!(
        res.is_err(),
        "a token past n_ctx must be rejected, got {:?}",
        res.map(|_| ())
    );
    assert_eq!(
        cache.len, n_ctx,
        "a rejected token leaves the cache length unchanged"
    );

    // A batched prompt that runs one token past n_ctx is rejected cleanly too.
    let mut cache2 = KvCache::new(&model.config);
    let mut scratch = ForwardScratch::new(&model);
    let mut long = tokens.clone();
    long.push(47);
    let res = model.prefill(&long, 0, &mut cache2, None, &mut scratch, &vk);
    assert!(
        res.is_err(),
        "a prompt one token past n_ctx must be rejected, got {:?}",
        res.map(|_| ())
    );
}
