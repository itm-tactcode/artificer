//! Item T: end-to-end tiny synthetic models (`gguf::synth`, no model files, so these run in every
//! CI job). Load + forward + greedy generate on the non-256-multiple tiny shapes with the mixed
//! quant layouts small GGUFs carry, tied and untied embeddings; `max_tokens` and stop ids always
//! end a temperature-0 run; a ChatML-style end-of-turn id distinct from EOS stops generation;
//! the context is clamped to the GGUF `context_length`; and the parameter count is exact.

use artificer_core::ModelHandle;
use artificer_runtime::{BackendKind, Engine, EngineLoadOptions, FinishReason, GenerateConfig};
use gguf::synth::SynthModel;
use gguf::{GgufModel, TensorType};

fn engine(spec: &SynthModel, max_context: u32) -> Engine {
    let bytes = spec.build().unwrap();
    let handle = ModelHandle::from_gguf(GgufModel::from_bytes(bytes).unwrap()).unwrap();
    let opts = EngineLoadOptions {
        auto_context: false,
        max_context,
        backend: BackendKind::Cpu,
        ..EngineLoadOptions::default()
    };
    Engine::from_handle_with(handle, opts).unwrap()
}

fn greedy(max_tokens: usize, stop_on_eos: bool) -> GenerateConfig {
    GenerateConfig {
        max_tokens,
        temperature: 0.0,
        seed: Some(1),
        stop_on_eos,
        ..GenerateConfig::default()
    }
}

const PROMPT: [u32; 5] = [1, 40, 41, 42, 43];

/// A greedy run ends at `max_tokens` (Length), or earlier on `</s>` (id 2), which the runtime
/// always treats as a chat stop whatever `stop_on_eos` says; the stop id is the last token.
fn ends_cleanly(tokens: &[u32], finish: FinishReason, max_tokens: usize, label: &str) {
    match finish {
        FinishReason::Length => assert_eq!(tokens.len(), max_tokens, "{label}"),
        FinishReason::Stop => {
            assert!(tokens.len() <= max_tokens, "{label}");
            assert_eq!(tokens.last(), Some(&2), "{label}: Stop without </s>");
            assert!(!tokens[..tokens.len() - 1].contains(&2), "{label}");
        }
        other => panic!("{label}: {other:?}"),
    }
}

#[test]
fn tiny_shapes_load_forward_and_generate() {
    let layouts = [
        (TensorType::Q4_K, TensorType::Q5_0),
        (TensorType::Q6_K, TensorType::Q8_0),
        (TensorType::Q8_0, TensorType::Q8_0),
        (TensorType::Q4_0, TensorType::Q4_0),
    ];
    for (d, h, kv) in [(576, 9, 3), (960, 15, 5), (896, 14, 2)] {
        for (i, (matrix, fallback)) in layouts.into_iter().enumerate() {
            let spec = SynthModel {
                matrix_type: matrix,
                fallback_type: fallback,
                embd_type: TensorType::Q8_0,
                output_type: TensorType::Q6_K,
                tied_embeddings: i % 2 == 1,
                n_layer: 1,
                seed: d + i as u64,
                ..SynthModel::with_shape(d, h, kv)
            };
            let label = format!(
                "{d}/{h}/{kv} {matrix:?}+{fallback:?} tied={}",
                spec.tied_embeddings
            );
            let mut e = engine(&spec, 256);
            assert_eq!(e.model().n_params(), spec.param_count(), "{label}");
            let a = e.generate_tokens(&PROMPT, &greedy(6, false)).unwrap();
            ends_cleanly(&a.completion_tokens, a.finish_reason, 6, &label);
            assert!(
                a.completion_tokens
                    .iter()
                    .all(|&t| (t as u64) < spec.vocab_size),
                "{label}"
            );
            // Deterministic: the same weights and prompt give the same greedy run.
            let b = e.generate_tokens(&PROMPT, &greedy(6, false)).unwrap();
            assert_eq!(a.completion_tokens, b.completion_tokens, "{label}");
        }
    }
}

#[test]
fn max_tokens_always_ends_a_greedy_run() {
    let mut e = engine(&SynthModel::tiny(), 256);
    for n in [1usize, 2, 17, 64] {
        let out = e.generate_tokens(&PROMPT, &greedy(n, false)).unwrap();
        ends_cleanly(
            &out.completion_tokens,
            out.finish_reason,
            n,
            &format!("max_tokens {n}"),
        );
    }
}

#[test]
fn chatml_end_of_turn_id_distinct_from_eos_stops_generation() {
    // Find a token the untouched model emits mid-run, then rebuild the same weights (same seed
    // and tensor specs; only tokenizer metadata changes) with that id as the end of turn. EOS
    // stays </s> (2). Three spellings: <|im_end|> declared as the GGUF eot id, <|im_end|> by
    // name only (no eot key), and a plain-named token that is only the GGUF eot id.
    let base = SynthModel::tiny();
    let mut e = engine(&base, 256);
    let free = e
        .generate_tokens(&PROMPT, &greedy(24, false))
        .unwrap()
        .completion_tokens;
    let (cut, stop) = free
        .iter()
        .enumerate()
        .skip(1)
        .find(|&(i, &t)| t > 4 && !free[..i].contains(&t))
        .map(|(i, &t)| (i, t))
        .expect("a fresh token mid-run");
    assert!(
        !free[..cut].contains(&2),
        "the free run must not stop on </s> before the cut"
    );
    let variants = [
        (
            "named + eot key",
            vec![(stop, "<|im_end|>".to_owned())],
            Some(stop),
        ),
        ("named only", vec![(stop, "<|im_end|>".to_owned())], None),
        ("eot key only", Vec::new(), Some(stop)),
    ];
    for (label, control_tokens, eot_id) in variants {
        let chatml = SynthModel {
            control_tokens,
            eot_id,
            ..base.clone()
        };
        let mut e = engine(&chatml, 256);
        assert_ne!(e.model().tokenizer.eos_id, stop, "{label}");
        assert_eq!(e.model().tokenizer.eot_id, eot_id, "{label}");
        for stop_on_eos in [true, false] {
            let out = e
                .generate_tokens(&PROMPT, &greedy(24, stop_on_eos))
                .unwrap();
            assert_eq!(out.finish_reason, FinishReason::Stop, "{label}");
            // The stop id is the last completion token; it never reaches the text.
            assert_eq!(out.completion_tokens, free[..=cut].to_vec(), "{label}");
            assert!(!out.text.contains("im_end"), "{label}: {:?}", out.text);
        }
    }
    // The untouched vocab (no eot key, no <|im_end|>) runs past the same point.
    let out = engine(&base, 256)
        .generate_tokens(&PROMPT, &greedy(24, false))
        .unwrap();
    assert!(out.completion_tokens.len() > cut + 1);
}

#[test]
fn context_is_clamped_to_gguf_context_length() {
    let spec = SynthModel {
        context_length: 128,
        ..SynthModel::tiny()
    };
    // A larger --ctx (max_context) never raises n_ctx past the file's trained length.
    let e = engine(&spec, 8192);
    assert_eq!(e.model().config.n_ctx, 128);
    let e = engine(&spec, 64);
    assert_eq!(e.model().config.n_ctx, 64);
}

#[test]
fn param_count_matches_tensor_elements() {
    let spec = SynthModel::with_shape(576, 9, 3);
    let e = engine(&spec, 256);
    let d = 576u64;
    let per_layer = 2 * d + d * d + 2 * d * (3 * 64) + d * d + 3 * d * (2 * d);
    let expect = 2 * d * spec.vocab_size + d + spec.n_layer * per_layer;
    assert_eq!(spec.param_count(), expect);
    assert_eq!(e.model().n_params(), expect);
    let tied = SynthModel {
        tied_embeddings: true,
        ..spec
    };
    assert_eq!(tied.param_count(), expect - d * tied.vocab_size);
}
