//! Model-backed checks for 0.1.2: the MCP `tools/call` result says why generation stopped
//! (`_meta["artificer/finish_reason"]`), including after a cancel. Reads
//! `$ARTIFICER_TEST_MODELS` and skips without it.

use std::sync::Arc;
use std::time::Duration;

use artificer_runtime::{Engine, EngineLoadOptions};
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use crate::metrics::ServerMetrics;
use crate::routes::{self, AppState, ChatControl};

fn state() -> Option<Arc<AppState>> {
    let model = crate::test_common::test_model("tiny-vicuna-1b.q4_k_m.gguf")?;
    let engine = Engine::load(model).unwrap();
    Some(Arc::new(AppState {
        control: ChatControl::for_engine(&engine),
        backend: tokio::sync::RwLock::new(engine.backend_status().clone()),
        engine: tokio::sync::Mutex::new(engine),
        model_id: tokio::sync::RwLock::new("tests-0-1-2.gguf".into()),
        load_opts: EngineLoadOptions::default(),
        limits: crate::RequestLimits::default(),
        metrics: ServerMetrics::default(),
    }))
}

async fn body(resp: Response) -> Value {
    let bytes = axum::body::to_bytes(resp.into_body(), 1_048_576)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

async fn rpc(state: &Arc<AppState>, method: &str, id: &str, args: Value) -> Value {
    let request = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":method,"arguments":args}});
    body(crate::mcp::mcp_http(State(Arc::clone(state)), request.to_string()).await).await
}

fn args(method: &str, max_tokens: usize) -> Value {
    let prompt = "Write a very long story about a dragon, at least 500 words.";
    if method == "chat" {
        json!({"messages":[{"role":"user","content":prompt}],"max_tokens":max_tokens,"temperature":0,"seed":1})
    } else {
        json!({"prompt":prompt,"max_tokens":max_tokens,"temperature":0,"seed":1})
    }
}

async fn wait_active(state: &AppState) {
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while state.metrics.snapshot().in_flight == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "MCP never became active"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_result_reports_length_and_cancelled() {
    let Some(state) = state() else { return };
    for method in ["chat", "complete"] {
        let resp = rpc(&state, method, "short", args(method, 4)).await;
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        assert_eq!(
            resp["result"]["_meta"]["artificer/finish_reason"], "length",
            "{resp}"
        );
    }
    for (i, method) in ["chat", "complete"].into_iter().enumerate() {
        let id = format!("finish-cancel-{i}");
        let st = Arc::clone(&state);
        let task_id = id.clone();
        let task = tokio::spawn(async move { rpc(&st, method, &task_id, args(method, 400)).await });
        wait_active(&state).await;
        let req = serde_json::from_value(json!({ "id": id })).unwrap();
        let reply = body(
            routes::cancel_chat(State(Arc::clone(&state)), Some(Json(req)))
                .await
                .into_response(),
        )
        .await;
        assert_eq!(reply["cancelled"], true, "{reply}");
        let resp = tokio::time::timeout(Duration::from_secs(30), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        assert_eq!(
            resp["result"]["_meta"]["artificer/finish_reason"], "cancelled",
            "{resp}"
        );
    }
}
