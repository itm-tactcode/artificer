//! through `POST /v1/chat/completions` (stream and non-stream, the paths the
//! desktop app uses too), a Llama 3.x built-in tool call ends at `<|eom_id|>` with
//! `finish_reason` "stop" and no control marker in the text. Reads
//! `$ARTIFICER_TEST_MODELS` and skips without it.

use std::sync::Arc;

use artificer_runtime::{Engine, EngineLoadOptions};
use axum::extract::State;
use axum::response::IntoResponse;
use axum::Json;
use serde_json::{json, Value};

use crate::metrics::ServerMetrics;
use crate::routes::{self, AppState, ChatControl};

fn state() -> Option<Arc<AppState>> {
    let model = crate::test_common::test_model("Llama-3.2-3B-Instruct-Q4_K_M.gguf")?;
    let engine = Engine::load(model).unwrap();
    Some(Arc::new(AppState {
        control: ChatControl::for_engine(&engine),
        backend: tokio::sync::RwLock::new(engine.backend_status().clone()),
        engine: tokio::sync::Mutex::new(engine),
        model_id: tokio::sync::RwLock::new("llama-tool-call-end-test.gguf".into()),
        load_opts: EngineLoadOptions::default(),
        limits: crate::RequestLimits::default(),
        metrics: ServerMetrics::default(),
    }))
}

async fn chat(state: &Arc<AppState>, stream: bool) -> String {
    let req = serde_json::from_value(json!({
        "messages": [
            {"role": "system", "content": "Environment: ipython\nTools: brave_search, wolfram_alpha\n\nYou are a helpful assistant"},
            {"role": "user", "content": "Search the web: who won the 2024 Euro final?"}
        ],
        "max_tokens": 64, "temperature": 0, "seed": 1, "stream": stream
    }))
    .unwrap();
    let resp = routes::chat_completions(State(Arc::clone(state)), Json(req))
        .await
        .into_response();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn check(text: &str, finish: &Value, completion_tokens: &Value) {
    assert_eq!(finish, "stop", "{text:?}");
    assert!(completion_tokens.as_u64().unwrap() < 64);
    assert!(text.contains("brave_search.call("), "{text:?}");
    assert!(!text.contains("<|"), "{text:?}");
    // Without the eom stop, main runs on into `assistant\n\nbrave_search.result`
    // (24 tokens); with it, generation ends right after the call (14 tokens).
    assert!(!text.contains("assistant"), "{text:?}");
    assert!(!text.contains("brave_search.result"), "{text:?}");
    assert!(text.trim_end().ends_with(')'), "{text:?}");
    assert!(
        completion_tokens.as_u64().unwrap() <= 20,
        "{completion_tokens}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn llama3_tool_call_stops_at_eom_stream_and_non_stream() {
    let Some(state) = state() else {
        return;
    };
    let j: Value = serde_json::from_str(&chat(&state, false).await).unwrap();
    eprintln!("non-stream: {j}");
    let text = j["choices"][0]["message"]["content"].as_str().unwrap();
    check(
        text,
        &j["choices"][0]["finish_reason"],
        &j["usage"]["completion_tokens"],
    );

    let body = chat(&state, true).await;
    let data: Vec<&str> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data:"))
        .map(str::trim)
        .collect();
    assert_eq!(data.last(), Some(&"[DONE]"));
    let chunks: Vec<Value> = data[..data.len() - 1]
        .iter()
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    let streamed: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    let last = chunks.last().unwrap();
    eprintln!("stream final: {last}");
    check(
        &streamed,
        &last["choices"][0]["finish_reason"],
        &last["usage"]["completion_tokens"],
    );
    assert_eq!(streamed, text);
}
