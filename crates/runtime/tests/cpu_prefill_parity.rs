//! Batched CPU prefill vs token-by-token prefill on real GGUFs (CPU only, no `cuda` feature).
//!
//! For every model below that exists in `$ARTIFICER_TEST_MODELS` (missing files skip; unset
//! skips all), a ~150-token prompt (two full 64-token chunks plus a tail) is prefilled twice
//! with `LlamaModel::prefill`: once with `set_cpu_batched_prefill(false)` (token path, the
//! reference) and once with it on. Asserted bit for bit: last-token logits, `cache.len`, every
//! K/V row of every layer, then 16 greedy decode steps (tokens and logits). Hybrid SSM state
//! is compared bit for bit by the core unit tests (`forward::prefill_cpu::tests`); here it is
//! covered through the decode logits, which read it.
//!
//! Kernel path: whatever `ARTIFICER_SIMD` selects (`scalar`, `avx2`, default `native`).
//!   ARTIFICER_TEST_MODELS=/dir cargo test --release -p artificer-runtime \
//!     --test cpu_prefill_parity -- --nocapture

mod common;

use artificer_core::{
    render_user_prompt, simd_kernel_path, CpuBackend, ForwardScratch, KvCache, LlamaModel, SsmCache,
};

const MODELS: &[&str] = &[
    "tiny-vicuna-1b.q4_k_m.gguf",
    "NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf",
    "Qwen3-0.6B-Q8_0.gguf",
    "qwen2.5-0.5b-instruct-q8_0.gguf",
    // Llama 3.x RoPE freq factors (`rope_freqs.weight`),.
    "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
];
const N_CTX: u32 = 256;
const DECODE: usize = 16;

struct Run {
    logits: Vec<Vec<f32>>,
    tokens: Vec<u32>,
    cache: KvCache,
}

fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in l.iter().enumerate() {
        if v > l[best] {
            best = i;
        }
    }
    best as u32
}

fn run(model: &LlamaModel, prompt: &[u32]) -> Run {
    let mut cache = KvCache::new(&model.config);
    let mut ssm = model
        .config
        .ssm
        .map(|_| SsmCache::from_model(model).expect("SSM statics"));
    let mut scratch = ForwardScratch::new(model);
    let first = model
        .prefill(
            prompt,
            0,
            &mut cache,
            ssm.as_mut(),
            &mut scratch,
            &CpuBackend,
        )
        .expect("prefill")
        .to_vec();
    let prefill_len = cache.len;
    let mut logits = vec![first];
    let mut tokens = Vec::new();
    for i in 0..DECODE {
        let t = argmax(logits.last().unwrap());
        tokens.push(t);
        if i + 1 == DECODE {
            break;
        }
        let l = model
            .forward(
                t,
                prompt.len() + i,
                &mut cache,
                ssm.as_mut(),
                &mut scratch,
                true,
                &CpuBackend,
            )
            .expect("decode")
            .expect("logits");
        logits.push(l.to_vec());
    }
    assert_eq!(prefill_len, prompt.len());
    Run {
        logits,
        tokens,
        cache,
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn cpu_batched_prefill_matches_token_path_on_real_models() {
    eprintln!("simd-kernel-path: {}", simd_kernel_path());
    let mut ran = 0;
    for name in MODELS {
        let Some(path) = common::test_model(name) else {
            continue;
        };
        let mut model = LlamaModel::load(&path).expect("load");
        model.config.n_ctx = N_CTX;
        let text = format!(
            "{} Summarize the passage above in one sentence.",
            "Light from the sun scatters off air molecules, and shorter blue wavelengths scatter more than red ones. "
                .repeat(6)
        );
        let (text, _) = render_user_prompt(&model.tokenizer, &text).expect("template");
        let mut prompt = model.tokenizer.encode(&text, true).expect("encode");
        prompt.truncate(150);
        assert!(
            prompt.len() > 128,
            "{name}: prompt has {} tokens",
            prompt.len()
        );

        if name.starts_with("Llama-3") {
            assert!(
                model.rope_freq_factors().is_some(),
                "{name}: expected rope_freqs.weight"
            );
        }
        model.set_cpu_batched_prefill(false);
        let want = run(&model, &prompt);
        model.set_cpu_batched_prefill(true);
        let (chunk, polls) = model.cpu_prefill_cancel_granularity();
        if chunk == 1 {
            eprintln!(
                "{name}: batched CPU prefill unsupported (MoE or uneven KV); token path only"
            );
            continue;
        }
        let got = run(&model, &prompt);

        assert_eq!(got.cache.len, want.cache.len, "{name}: cache.len");
        for l in 0..got.cache.n_layer {
            for t in 0..prompt.len() {
                // Prompt rows; decode rows are covered by the decode logits.
                assert_eq!(
                    bits(got.cache.k_at(l, t)),
                    bits(want.cache.k_at(l, t)),
                    "{name}: K layer {l} pos {t}"
                );
                assert_eq!(
                    bits(got.cache.v_at(l, t)),
                    bits(want.cache.v_at(l, t)),
                    "{name}: V layer {l} pos {t}"
                );
            }
        }
        for (i, (g, w)) in got.logits.iter().zip(&want.logits).enumerate() {
            assert_eq!(
                bits(g),
                bits(w),
                "{name}: logits at step {i} differ (max |Δ| {:e})",
                max_abs(g, w)
            );
        }
        assert_eq!(got.tokens, want.tokens, "{name}: greedy tokens");
        eprintln!(
            "{name}: {} prompt tokens, chunk {chunk}, {polls} polls/chunk: logits, KV and \
             {DECODE} greedy steps bit-identical",
            prompt.len()
        );
        ran += 1;
    }
    eprintln!("cpu_prefill_parity: {ran} model(s) compared");
}
