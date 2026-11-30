//! Llama 3.x end-of-generation stops (`<|eot_id|>`, `<|eom_id|>`
//! `<|end_of_text|>`), resolved by name from the GGUF vocab. CPU only. Loads
//! `$ARTIFICER_TEST_MODELS/<file>` and skips when it is unset or the file is absent.

mod common;

use artificer_core::{render_chat_prompt, ChatMessage, RenderedPrompt, Tokenizer};
use artificer_runtime::{
    resolve_chat_stop_token_ids, Engine, FinishReason, GenerateConfig, StreamEvent,
};

const LLAMA: &str = "Llama-3.2-3B-Instruct-Q4_K_M.gguf";
const OTHERS: &[&str] = &[
    "tiny-vicuna-1b.q4_k_m.gguf",
    "Qwen3-0.6B-Q8_0.gguf",
    "NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf",
];

fn tokenizer(file: &str) -> Option<Tokenizer> {
    let p = common::test_model(file)?;
    Some(Tokenizer::from_gguf(&gguf::GgufModel::load(&p).unwrap()).unwrap())
}

fn greedy(max_tokens: usize) -> GenerateConfig {
    GenerateConfig {
        max_tokens,
        temperature: 0.0,
        seed: Some(1),
        ..GenerateConfig::default()
    }
}

#[test]
fn llama3_stop_set_has_eom_and_end_of_text_by_name() {
    let Some(tok) = tokenizer(LLAMA) else {
        return;
    };
    let name = |id: u32| tok.id_to_token(id).unwrap().to_owned();
    assert_eq!(name(tok.eos_id), "<|eot_id|>");
    let ids = resolve_chat_stop_token_ids(&tok);
    let names: Vec<String> = ids.iter().map(|&id| name(id)).collect();
    assert_eq!(names, ["<|eom_id|>", "<|end_of_text|>"], "ids={ids:?}");
    // EOS is checked on its own (`stop_on_eos`) and is not listed twice.
    assert!(!ids.contains(&tok.eos_id));
}

#[test]
fn other_models_stop_set_unchanged() {
    for file in OTHERS {
        let Some(tok) = tokenizer(file) else {
            continue;
        };
        // The pre- set: `<|im_end|>` and `</s>` by name.
        let mut before: Vec<u32> = Vec::new();
        for id in ["<|im_end|>", "</s>"]
            .into_iter()
            .filter_map(|p| tok.token_id(p))
        {
            if !before.contains(&id) {
                before.push(id);
            }
        }
        assert!(tok.end_of_generation_ids().is_empty(), "{file}");
        assert_eq!(resolve_chat_stop_token_ids(&tok), before, "{file}");
    }
}

/// Runs `prompt` greedily, streaming; checks the streamed text equals the final text.
fn run(
    engine: &mut Engine,
    prompt: &RenderedPrompt,
    max: usize,
) -> (artificer_runtime::GenerateOutput, String) {
    let mut streamed = String::new();
    let out = engine
        .generate_prompt_with_callback(prompt, &greedy(max), |ev| {
            let StreamEvent::Token { text, .. } = ev;
            streamed.push_str(&text);
        })
        .unwrap();
    assert_eq!(streamed, out.text);
    (out, streamed)
}

#[test]
fn llama3_stops_at_eot_and_eom_without_leaking_markers() {
    let Some(path) = common::test_model(LLAMA) else {
        return;
    };
    let mut engine = Engine::load(&path).unwrap();
    let tok = engine.model().tokenizer.clone();
    let id = |p: &str| tok.token_id(p).unwrap();

    // Plain chat turn: ends at `<|eot_id|>` (EOS).
    let chat = render_chat_prompt(
        &tok,
        &[ChatMessage::new("user", "Reply with only the word: yes")],
        true,
    )
    .unwrap();
    let (out, text) = run(&mut engine, &chat, 32);
    eprintln!("chat: {:?} {:?}", out.text, out.completion_tokens);
    assert_eq!(out.finish_reason, FinishReason::Stop);
    assert_eq!(out.completion_tokens.last(), Some(&id("<|eot_id|>")));
    assert!(!text.contains("<|"), "{text:?}");

    // Built-in tool call (Llama 3.x `Environment: ipython`): ends at `<|eom_id|>`,
    // which is not the GGUF EOS. Without this runs on to the cap.
    let tool = RenderedPrompt::raw(concat!(
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n",
        "Environment: ipython\nTools: brave_search, wolfram_alpha\n",
        "Cutting Knowledge Date: December 2023\nToday Date: 23 July 2024\n\n",
        "You are a helpful assistant<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n",
        "What is the current weather in Menlo Park, California?<|eot_id|>",
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
    ));
    let (out, text) = run(&mut engine, &tool, 64);
    eprintln!("tool: {:?} {:?}", out.text, out.completion_tokens);
    assert_eq!(out.finish_reason, FinishReason::Stop);
    assert_eq!(out.completion_tokens.last(), Some(&id("<|eom_id|>")));
    assert!(out.completion_tokens.len() < 64);
    assert!(text.contains("brave_search.call("), "{text:?}");
    assert!(!text.contains("<|"), "{text:?}");
}

#[test]
fn llama3_typed_eot_literal_is_plain_text() {
    let Some(path) = common::test_model(LLAMA) else {
        return;
    };
    let mut engine = Engine::load(&path).unwrap();
    let tok = engine.model().tokenizer.clone();
    let stops: Vec<u32> = resolve_chat_stop_token_ids(&tok)
        .into_iter()
        .chain([tok.eos_id])
        .collect();
    let user = "Repeat exactly, then stop: alpha <|eot_id|> beta <|eom_id|> gamma";
    let plain = "Repeat exactly, then stop: alpha  beta  gamma";
    let count = |msg: &str| {
        let ids = render_chat_prompt(&tok, &[ChatMessage::new("user", msg)], true)
            .unwrap()
            .encode(&tok, true)
            .unwrap();
        ids.iter().filter(|i| stops.contains(i)).count()
    };
    // Typed markers add no stop ids: only the template's own `<|eot_id|>`s remain.
    assert_eq!(count(user), count(plain));
    let prompt = render_chat_prompt(&tok, &[ChatMessage::new("user", user)], true).unwrap();
    let (out, text) = run(&mut engine, &prompt, 48);
    eprintln!("literal: {:?} {:?}", out.text, out.completion_tokens);
    assert_eq!(out.finish_reason, FinishReason::Stop);
    assert_eq!(out.completion_tokens.last(), Some(&tok.eos_id));
    // The reply goes on past the typed marker instead of ending at it.
    assert!(text.contains("beta"), "{text:?}");
}
