//! Per-session caps on what a client can make the server carry (security review).
//!
//! The server keeps no session state, so a "session" is one request plus the `history_summary`
//! the client sends back. The request caps are `RequestLimits` (256 messages, 200,000 bytes of
//! content, 1 MiB body); `history_summary` is capped at 30% of n_ctx in tokens
//! (`compress::history_summary_cap_tokens`), with a byte pre-check before the tokenizer.
//! The pure rules run everywhere; the end-to-end checks read `$ARTIFICER_TEST_MODELS` (the
//! 2,048-token tiny-vicuna) and skip without it. New tests only: no existing test or golden is
//! touched.

use std::cell::Cell;
use std::sync::Arc;
use std::time::Duration;

use artificer_runtime::{Engine, EngineLoadOptions};
use axum::extract::State;
use axum::http::StatusCode;
use axum::Json;
use serde_json::{json, Value};

use crate::api_types::ChatCompletionRequest;
use crate::compress::{
    check_history_summary, check_summary_bytes, check_summary_tokens, history_summary_cap_bytes,
    history_summary_cap_tokens, SUMMARY_BYTES_PER_TOKEN, SUMMARY_TARGET_RANGE,
};
use crate::metrics::ServerMetrics;
use crate::routes::{self, parse_overflow, AppState, ChatControl};
use crate::RequestLimits;

/// Text that must never appear in an error body.
const MARKER: &str = "ZQXMARKER";

fn parse(v: Value) -> Result<(), String> {
    let mut r: ChatCompletionRequest = serde_json::from_value(v).unwrap();
    parse_overflow(&mut r, &RequestLimits::default()).map(|_| ())
}

fn user(bytes: usize) -> Value {
    json!({"role": "user", "content": "a".repeat(bytes)})
}

/// `n` alternating user/assistant messages, starting (and for odd `n` ending) with the user.
fn alternating(n: usize) -> Vec<Value> {
    (0..n)
        .map(|i| json!({"role": if i % 2 == 0 {"user"} else {"assistant"}, "content": "x"}))
        .collect()
}

// ── Pure rules (no model) ───────────────────────────────────────────────────

#[test]
fn the_summary_cap_is_the_top_of_the_summary_target_range() {
    for n in [2048usize, 4096, 8192, 32768] {
        let want = (SUMMARY_TARGET_RANGE.1 * n as f64).round() as usize;
        assert_eq!(history_summary_cap_tokens(n), want, "n_ctx {n}");
        assert_eq!(
            history_summary_cap_bytes(n),
            want * SUMMARY_BYTES_PER_TOKEN,
            "n_ctx {n}"
        );
    }
    // 30% of 8,192 is 2,457.6 and of 2,048 is 614.4: rounded, not floored.
    assert_eq!(history_summary_cap_tokens(8192), 2458);
    assert_eq!(history_summary_cap_tokens(2048), 614);
    assert_eq!(SUMMARY_BYTES_PER_TOKEN, 16);
    assert_eq!(history_summary_cap_bytes(8192), 39328);
    // A summary the server wrote at the default 20% target is always inside the cap.
    assert!(8192 * 20 / 100 < history_summary_cap_tokens(8192));
}

#[test]
fn the_byte_precheck_rejects_before_any_tokenizer_call() {
    let n_ctx = 8192;
    let max = history_summary_cap_bytes(n_ctx);
    let calls = Cell::new(0usize);
    let count = |_: &str| {
        calls.set(calls.get() + 1);
        1
    };
    let over = "a".repeat(max + 1);
    let e = check_history_summary(&over, n_ctx, count).unwrap_err();
    assert_eq!(
        calls.get(),
        0,
        "the tokenizer ran on an over-limit summary: {e}"
    );
    assert!(e.contains(&format!("{} bytes received", max + 1)), "{e}");
    // Exactly at the byte limit it is read: the exact token count runs once.
    let at = "a".repeat(max);
    let count = |_: &str| {
        calls.set(calls.get() + 1);
        1
    };
    check_history_summary(&at, n_ctx, count).unwrap();
    assert_eq!(calls.get(), 1);
}

#[test]
fn both_summary_checks_use_the_engine_n_ctx() {
    // After a model swap the control's n_ctx can differ from the loaded
    // engine's. The route passes the engine's n_ctx to check_history_summary, which runs the
    // byte pre-check and the exact token check from that one value.
    let engine_n_ctx = 2048;
    let control_n_ctx = 8192; // stale, larger
    let engine_max = history_summary_cap_bytes(engine_n_ctx);
    let summary = "a".repeat(engine_max + 1);
    // The stale control value would let this summary through the byte pre-check.
    assert!(summary.len() <= history_summary_cap_bytes(control_n_ctx));
    check_summary_bytes(summary.len(), control_n_ctx).unwrap();
    // With the engine's n_ctx the byte pre-check refuses it, before the tokenizer.
    let calls = Cell::new(0usize);
    let e = check_history_summary(&summary, engine_n_ctx, |_| {
        calls.set(calls.get() + 1);
        1
    })
    .unwrap_err();
    assert_eq!(calls.get(), 0, "{e}");
    assert!(
        e.contains(&format!("{} bytes received", engine_max + 1)),
        "{e}"
    );
    assert!(e.contains(&format!("{engine_n_ctx}-token context")), "{e}");
    // The token check reports the same engine n_ctx.
    let cap = history_summary_cap_tokens(engine_n_ctx);
    let e = check_history_summary("short", engine_n_ctx, |_| cap + 1).unwrap_err();
    assert!(e.contains(&format!("{engine_n_ctx}-token context")), "{e}");
}

#[test]
fn a_multibyte_summary_under_the_token_cap_passes_the_byte_precheck() {
    // 4,097 CJK characters are 12,291 bytes (3 bytes each), about 100 tokens.
    // At 4 bytes per token the pre-check refused this; at 16 it does not, and the exact
    // token check (100 <= 2,458) decides.
    let n_ctx = 8192;
    let summary = "漢".repeat(4097);
    assert_eq!(summary.len(), 4097 * 3);
    assert!(summary.len() > 4 * history_summary_cap_tokens(n_ctx));
    assert!(summary.len() <= history_summary_cap_bytes(n_ctx));
    let calls = Cell::new(0usize);
    check_history_summary(&summary, n_ctx, |_| {
        calls.set(calls.get() + 1);
        100
    })
    .unwrap();
    assert_eq!(calls.get(), 1, "the exact token check ran");
}

#[test]
fn a_multibyte_summary_over_the_token_cap_is_still_refused_by_the_token_check() {
    let n_ctx = 8192;
    let cap = history_summary_cap_tokens(n_ctx);
    let summary = "漢".repeat(4097);
    assert!(summary.len() <= history_summary_cap_bytes(n_ctx));
    let e = check_history_summary(&summary, n_ctx, |_| cap + 1).unwrap_err();
    assert!(
        e.contains(&format!("{} tokens received, max {cap} tokens", cap + 1)),
        "{e}"
    );
    assert!(!e.contains("漢"), "{e}");
}

#[test]
fn the_token_cap_is_exact_at_the_limit() {
    let n_ctx = 8192;
    let cap = history_summary_cap_tokens(n_ctx);
    check_summary_tokens(cap, n_ctx).unwrap();
    let e = check_summary_tokens(cap + 1, n_ctx).unwrap_err();
    assert!(
        e.contains(&format!("{} tokens received, max {cap} tokens", cap + 1)),
        "{e}"
    );
    // Through the whole check: under the byte limit, over the token cap.
    let e = check_history_summary("short", n_ctx, |_| cap + 1).unwrap_err();
    assert!(e.contains("tokens received"), "{e}");
    check_history_summary("short", n_ctx, |_| cap).unwrap();
    // Nothing loaded (n_ctx 0): not checked here.
    check_summary_bytes(1 << 30, 0).unwrap();
    check_summary_tokens(1 << 30, 0).unwrap();
}

#[test]
fn the_400_text_states_the_limit_and_the_size_and_never_the_summary() {
    let n_ctx = 8192;
    let big = MARKER.repeat(5000); // 45,000 bytes, over the 39,328-byte pre-check
    let e = check_history_summary(&big, n_ctx, |_| 0).unwrap_err();
    assert!(e.starts_with("history_summary too large:"), "{e}");
    assert!(e.contains("45000 bytes received"), "{e}");
    assert!(e.contains("max 39328 bytes"), "{e}");
    assert!(e.contains("30%") && e.contains("8192-token context"), "{e}");
    assert!(!e.contains("ZQX") && !e.contains(MARKER), "{e}");
    let small = MARKER.to_string();
    let e = check_history_summary(&small, n_ctx, |_| 2459).unwrap_err();
    assert!(e.contains("2459 tokens received"), "{e}");
    assert!(e.contains("max 2458 tokens"), "{e}");
    assert!(!e.contains("ZQX") && !e.contains(MARKER), "{e}");
}

#[test]
fn the_request_caps_give_a_400_text_at_257_messages_and_200001_bytes() {
    // overflow=error never trims, so the plain caps apply (Drop and Compress trim the
    // oldest whole turns instead, which is not a 400: checked below).
    let e = parse(json!({"messages": alternating(257), "overflow": "error"})).unwrap_err();
    assert_eq!(e, "too many messages (max 256)");
    parse(json!({"messages": alternating(256), "overflow": "error"})).unwrap();
    let e = parse(json!({"messages": [user(200_001)], "overflow": "error"})).unwrap_err();
    assert_eq!(e, "prompt too large (200001 bytes, max 200000)");
    parse(json!({"messages": [user(200_000)], "overflow": "error"})).unwrap();
    // A single message over the cap cannot be trimmed in any mode.
    let e = parse(json!({"messages": [user(200_001)], "overflow": "drop"})).unwrap_err();
    assert_eq!(e, "prompt too large (200001 chars, max 200000)");
    // Over the message count, Drop trims whole turns instead of refusing.
    parse(json!({"messages": alternating(257), "overflow": "drop"})).unwrap();
}

#[test]
fn overflow_error_counts_the_summary_bytes_toward_the_prompt_cap() {
    let msg = user(199_900);
    // 199,900 + 100 = 200,000: at the cap, accepted.
    parse(json!({
        "messages": [msg.clone()], "overflow": "error", "history_summary": "s".repeat(100)
    }))
    .unwrap();
    // One more byte of summary: refused, in the same words as the plain cap.
    let e = parse(json!({
        "messages": [msg.clone()], "overflow": "error", "history_summary": "s".repeat(101)
    }))
    .unwrap_err();
    assert_eq!(e, "prompt too large (200001 bytes, max 200000)");
    // The same request without the summary is accepted: the summary is what tipped it.
    parse(json!({"messages": [msg.clone()], "overflow": "error"})).unwrap();
    // Drop counts it too (cap_trim), so the cap is the same in every mode.
    let e = parse(json!({
        "messages": [msg], "overflow": "drop", "history_summary": "s".repeat(101)
    }))
    .unwrap_err();
    assert_eq!(e, "prompt too large (200001 chars, max 200000)");
}

// ── End to end (tiny-vicuna; skipped without $ARTIFICER_TEST_MODELS) ───────

const TINY: &str = "tiny-vicuna-1b.q4_k_m.gguf";

fn state() -> Option<Arc<AppState>> {
    let p = crate::test_common::test_model(TINY)?;
    let engine = Engine::load(&p).unwrap();
    let control = ChatControl::for_engine(&engine);
    Some(Arc::new(AppState {
        control,
        backend: tokio::sync::RwLock::new(engine.backend_status().clone()),
        engine: tokio::sync::Mutex::new(engine),
        model_id: tokio::sync::RwLock::new("session-caps-test".into()),
        load_opts: EngineLoadOptions::default(),
        limits: RequestLimits::default(),
        metrics: ServerMetrics::default(),
    }))
}

async fn chat(state: &Arc<AppState>, v: Value) -> (StatusCode, Value, String) {
    let req: ChatCompletionRequest = serde_json::from_value(v).unwrap();
    let resp = routes::chat_completions(State(Arc::clone(state)), Json(req)).await;
    let code = resp.status();
    let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let b = String::from_utf8(b.to_vec()).unwrap();
    let j = if b.starts_with('{') {
        serde_json::from_str(&b).unwrap()
    } else {
        Value::Null
    };
    (code, j, b)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_an_oversized_summary_is_a_400_before_any_engine_or_summarizer_call() {
    let Some(state) = state() else {
        return;
    };
    let n_ctx = state.control.n_ctx();
    let over = MARKER.repeat(history_summary_cap_bytes(n_ctx) / MARKER.len() + 50);
    assert!(over.len() > history_summary_cap_bytes(n_ctx));
    // Both summary checks read the engine's n_ctx under its lock (single source), and no summarizer or model call may start before the 400.
    for mode in ["drop", "error"] {
        for stream in [false, true] {
            let call = chat(
                &state,
                json!({
                    "messages": [{"role": "user", "content": "Say OK."}],
                    "max_tokens": 2, "overflow": mode, "stream": stream,
                    "history_summary": over,
                }),
            );
            let (code, j, b) = tokio::time::timeout(Duration::from_secs(20), call)
                .await
                .unwrap_or_else(|_| panic!("{mode}/{stream}: waited for the engine"));
            assert_eq!(code, StatusCode::BAD_REQUEST, "{mode}/{stream}: {b}");
            let msg = j["error"]["message"].as_str().unwrap_or("");
            assert!(msg.starts_with("history_summary too large:"), "{b}");
            assert!(
                msg.contains(&format!("{} bytes received", over.len())),
                "{b}"
            );
            assert!(!b.contains("ZQX"), "the summary was echoed: {b}");
        }
    }
    assert_eq!(
        state.metrics.snapshot().requests_started,
        0,
        "a model or summarizer call started"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_a_summary_under_the_byte_limit_and_over_the_token_cap_is_a_400() {
    let Some(state) = state() else {
        return;
    };
    let n_ctx = state.control.n_ctx();
    // One-letter words: about two bytes a token, so this is under the byte limit and
    // well over the token cap (UNVERIFIED tokenizer assumption: one token per word).
    let words = history_summary_cap_bytes(n_ctx) / 2 - 8;
    let summary = "a ".repeat(words);
    assert!(summary.len() <= history_summary_cap_bytes(n_ctx));
    let (code, j, b) = chat(
        &state,
        json!({
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 2, "overflow": "drop", "history_summary": summary,
        }),
    )
    .await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{b}");
    let msg = j["error"]["message"].as_str().unwrap_or("");
    assert!(msg.contains("tokens received"), "{b}");
    assert_eq!(state.metrics.snapshot().requests_started, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_an_under_cap_summary_still_works() {
    let Some(state) = state() else {
        return;
    };
    for mode in ["drop", "error"] {
        let (code, j, b) = chat(
            &state,
            json!({
                "messages": [{"role": "user", "content": "Say OK."}],
                "max_tokens": 2, "overflow": mode,
                "history_summary": "FACTS: the user likes tea.",
            }),
        )
        .await;
        assert_eq!(code, StatusCode::OK, "{mode}: {b}");
        assert!(j["choices"][0]["message"].is_object(), "{mode}: {b}");
    }
    assert_eq!(state.metrics.snapshot().requests_started, 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_a_summary_over_the_cap_in_drop_and_compress_gets_the_summary_400_not_prompt_too_large(
) {
    // The summary cap runs before cap_trim, so a summary over the summary cap
    // and over the 200,000-byte prompt cap is refused with the summary's own 400.
    let Some(state) = state() else {
        return;
    };
    let big = MARKER.repeat(23_000); // 207,000 bytes: over both caps
    assert!(big.len() > 200_000);
    for mode in ["drop", "compress"] {
        let (code, j, b) = chat(
            &state,
            json!({
                "messages": [{"role": "user", "content": "Say OK."}],
                "max_tokens": 2, "overflow": mode, "history_summary": big,
            }),
        )
        .await;
        assert_eq!(code, StatusCode::BAD_REQUEST, "{mode}: {b}");
        let msg = j["error"]["message"].as_str().unwrap_or("");
        assert!(msg.starts_with("history_summary too large:"), "{mode}: {b}");
        assert!(!msg.contains("prompt too large"), "{mode}: {b}");
        assert!(!b.contains("ZQX"), "the summary was echoed: {b}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_compress_mode_refuses_a_summary_over_the_token_cap() {
    // Compress mode was not covered by the earlier http tests (only drop and error).
    let Some(state) = state() else {
        return;
    };
    let n_ctx = state.control.n_ctx();
    let over = MARKER.repeat(history_summary_cap_bytes(n_ctx) / MARKER.len() + 50);
    let (code, j, b) = chat(
        &state,
        json!({
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 2, "overflow": "compress", "history_summary": over,
        }),
    )
    .await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{b}");
    let msg = j["error"]["message"].as_str().unwrap_or("");
    assert!(msg.starts_with("history_summary too large:"), "{b}");
}
