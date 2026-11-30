//! 0.1.2: the `overflow` server default and `error` mode, the
//! request/serve trigger settings and `/v1/models` fields
//! and the reply cap. The pure rules run everywhere; the
//! end-to-end checks read `$ARTIFICER_TEST_MODELS` (CPU, the 2,048-token tiny-vicuna) and
//! skip without it.

use std::sync::Arc;

use artificer_runtime::{BackendKind, BackendStatus, Engine, EngineLoadOptions};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use crate::api_types::ChatCompletionRequest;
use crate::compress::{CompressSettings, Overflow};
use crate::metrics::ServerMetrics;
use crate::routes::{
    self, check_serve_settings, default_overflow, reply_cap, request_settings, resolve_overflow,
    AppState, ChatControl, ServeSettings,
};

fn cuda(active: BackendKind, fallback: Option<&str>) -> BackendStatus {
    BackendStatus {
        requested: BackendKind::Cuda,
        active,
        device: None,
        fallback_reason: fallback.map(str::to_owned),
    }
}

// ── Pure rules (no model) ───────────────────────────────────────────────────

#[test]
fn backend_default_is_compress_on_cuda_and_drop_on_cpu_or_under_4096() {
    let cpu = BackendStatus::cpu();
    assert_eq!(default_overflow(&cpu, 8192), Overflow::Drop);
    assert_eq!(
        default_overflow(&cuda(BackendKind::Cuda, None), 8192),
        Overflow::Compress
    );
    assert_eq!(
        default_overflow(&cuda(BackendKind::Cuda, None), 4096),
        Overflow::Compress
    );
    // Drop below 4,096 even on CUDA.
    assert_eq!(
        default_overflow(&cuda(BackendKind::Cuda, None), 4095),
        Overflow::Drop
    );
    // Keyed off the backend actually in use: a CUDA request that fell back to CPU drops.
    let fell_back = cuda(BackendKind::Cpu, Some("no CUDA device"));
    assert_eq!(default_overflow(&fell_back, 8192), Overflow::Drop);
}

#[test]
fn the_flag_beats_the_default_and_the_request_beats_both() {
    let cpu = BackendStatus::cpu();
    let gpu = cuda(BackendKind::Cuda, None);
    use Overflow::{Compress, Drop, Error};
    // Flag over default.
    assert_eq!(resolve_overflow(None, Some(Drop), &gpu, 8192), Drop);
    assert_eq!(resolve_overflow(None, Some(Compress), &cpu, 8192), Compress);
    assert_eq!(resolve_overflow(None, Some(Error), &gpu, 8192), Error);
    // Request over both, both directions (tests 4 and 12).
    assert_eq!(
        resolve_overflow(Some(Compress), Some(Drop), &cpu, 8192),
        Compress
    );
    assert_eq!(
        resolve_overflow(Some(Drop), Some(Compress), &gpu, 8192),
        Drop
    );
    assert_eq!(resolve_overflow(Some(Drop), None, &gpu, 8192), Drop);
    assert_eq!(resolve_overflow(Some(Error), Some(Drop), &cpu, 8192), Error);
    assert_eq!(resolve_overflow(Some(Drop), Some(Error), &cpu, 8192), Drop);
    assert_eq!(resolve_overflow(None, None, &gpu, 8192), Compress);
    assert_eq!(resolve_overflow(None, None, &cpu, 8192), Drop);
}

#[test]
fn reply_cap_is_half_the_context_unless_set() {
    assert_eq!(reply_cap(None, 8192), 4096);
    assert_eq!(reply_cap(None, 32768), 16384);
    assert_eq!(reply_cap(None, 2048), 1024);
    assert_eq!(reply_cap(Some(512), 8192), 512);
    // A flag over half of a later (swapped-in) model's context is held to that half.
    assert_eq!(reply_cap(Some(4096), 2048), 1024);
    let c = ChatControl::default();
    c.configure(ServeSettings {
        max_reply_tokens: Some(300),
        ..ServeSettings::default()
    });
    assert_eq!(c.serve_settings().max_reply_tokens, Some(300));
}

#[test]
fn serve_flags_are_checked_against_the_resolved_context() {
    let cpu = BackendStatus::cpu();
    let with = |overflow, max_reply_tokens, compress_at, summary_target| ServeSettings {
        overflow,
        max_reply_tokens,
        compress: CompressSettings {
            compress_at,
            summary_target,
        },
        compress_at_set: compress_at != 0.8,
        summary_target_set: summary_target != 0.2,
    };
    let ok = |s: ServeSettings, n_ctx| check_serve_settings(&s, &cpu, n_ctx);
    // --overflow compress below 4,096 is a startup error; drop and error are allowed.
    let e = ok(with(Some(Overflow::Compress), None, 0.8, 0.2), 2048).unwrap_err();
    assert!(
        e.contains("--overflow compress needs a context of at least 4,096"),
        "{e}"
    );
    assert!(e.contains("n_ctx=2048"), "{e}");
    assert!(ok(with(Some(Overflow::Error), None, 0.8, 0.2), 2048).is_ok());
    assert!(ok(with(Some(Overflow::Drop), None, 0.8, 0.2), 2048).is_ok());
    assert!(ok(with(Some(Overflow::Compress), None, 0.8, 0.2), 4096).is_ok());
    assert!(ok(ServeSettings::default(), 2048).is_ok());
    // --max-reply-tokens: 16..=n_ctx/2, the error names the resolved n_ctx.
    for n in [15, 4097] {
        let e = ok(with(None, Some(n), 0.8, 0.2), 8192).unwrap_err();
        assert!(
            e.contains("--max-reply-tokens must be between 16 and 4096"),
            "{e}"
        );
        assert!(e.contains("n_ctx=8192"), "{e}");
    }
    for n in [16, 4096] {
        assert!(ok(with(None, Some(n), 0.8, 0.2), 8192).is_ok(), "{n}");
    }
    // Auto-ctx shrank n_ctx below 2N: also refused, naming the n_ctx it got.
    let e = ok(with(None, Some(4096), 0.8, 0.2), 4096).unwrap_err();
    assert!(e.contains("n_ctx=4096"), "{e}");
    // --compress-at / --summary-target (rev2 §2.2).
    let e = ok(with(None, None, 0.95, 0.2), 8192).unwrap_err();
    assert!(
        e.contains("--compress-at must be between 0.50 and 0.90"),
        "{e}"
    );
    let e = ok(with(Some(Overflow::Compress), None, 0.8, 0.4), 8192).unwrap_err();
    assert!(
        e.contains("--summary-target must be between 0.05 and 0.30"),
        "{e}"
    );
    assert!(ok(with(None, None, 0.6, 0.1), 8192).is_ok());
}

#[test]
fn server_config_defaults_leave_every_new_flag_unset() {
    let c = crate::ServerConfig::default();
    assert_eq!(c.overflow_default, None);
    assert_eq!(c.max_reply_tokens, None);
    assert_eq!(c.compress_at, None);
    assert_eq!(c.summary_target, None);
    // The pre-startup placeholder stays the old ceiling.
    assert_eq!(
        crate::RequestLimits::default().max_tokens,
        artificer_core::MAX_TOKENS_CEILING as usize
    );
}

// ── End to end on a real model (CPU; skip without `$ARTIFICER_TEST_MODELS`) ──

const TINY: &str = "tiny-vicuna-1b.q4_k_m.gguf";

fn state_with(serve: ServeSettings) -> Option<Arc<AppState>> {
    let p = crate::test_common::test_model(TINY)?;
    let engine = Engine::load(&p).unwrap();
    let control = ChatControl::for_engine(&engine);
    control.configure(serve);
    Some(Arc::new(AppState {
        control,
        backend: tokio::sync::RwLock::new(engine.backend_status().clone()),
        engine: tokio::sync::Mutex::new(engine),
        model_id: tokio::sync::RwLock::new("pr2-test".into()),
        load_opts: EngineLoadOptions::default(),
        limits: crate::RequestLimits::default(),
        metrics: ServerMetrics::default(),
    }))
}

fn error_flag() -> ServeSettings {
    ServeSettings {
        overflow: Some(Overflow::Error),
        ..ServeSettings::default()
    }
}

async fn body(resp: Response) -> (StatusCode, String) {
    let code = resp.status();
    let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (code, String::from_utf8(b.to_vec()).unwrap())
}

async fn chat(state: &Arc<AppState>, v: Value) -> (StatusCode, Value, String) {
    let req = serde_json::from_value(v).unwrap();
    let (code, b) = body(routes::chat_completions(State(Arc::clone(state)), Json(req)).await).await;
    let j = if b.starts_with('{') {
        serde_json::from_str(&b).unwrap()
    } else {
        Value::Null
    };
    (code, j, b)
}

fn final_chunk(sse: &str) -> Value {
    let data: Vec<&str> = sse
        .lines()
        .filter_map(|l| l.strip_prefix("data:"))
        .map(str::trim)
        .collect();
    assert_eq!(data.last(), Some(&"[DONE]"), "{sse}");
    serde_json::from_str(data[data.len() - 2]).unwrap()
}

/// `pairs` user/assistant pairs of `n` words, then "Say OK."
fn history(pairs: usize, n: usize) -> Vec<Value> {
    let mut v = vec![json!({"role": "system", "content": "You are terse."})];
    for i in 0..pairs {
        let words = |t: &str| {
            (0..n)
                .map(|k| format!("{t}{i}w{k}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        v.push(json!({"role": "user", "content": words("u")}));
        v.push(json!({"role": "assistant", "content": words("a")}));
    }
    v.push(json!({"role": "user", "content": "Say OK."}));
    v
}

/// About 2,600 words: over the 80% trigger of the 2k model and over its whole context.
fn over_context() -> Vec<Value> {
    history(13, 100)
}

/// Over the 1,638-token trigger of the 2k model but under 2,048 - 256 (checked).
async fn over_trigger_but_fits(state: &Arc<AppState>) -> Vec<Value> {
    let engine = state.engine.lock().await;
    let tok = &engine.model().tokenizer;
    for n in 30..80 {
        let m = history(4, n);
        let msgs: Vec<crate::api_types::ChatMessage> =
            serde_json::from_value(Value::Array(m.clone())).unwrap();
        let (p, _) =
            crate::prompt::messages_to_prompt(tok, &msgs, &[], &crate::tools::ToolMode::None)
                .unwrap();
        let t = p.encode(tok, true).unwrap().len();
        if t > 1638 && t + 256 <= 2048 {
            return m;
        }
    }
    panic!("no history size lands between the trigger and the reserve");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_field_no_flag_drops_on_cpu_over_the_trigger_and_is_unchanged_under_it() {
    let Some(state) = state_with(ServeSettings::default()) else {
        return;
    };
    let (code, j, b) = chat(
        &state,
        json!({"messages": over_context(), "max_tokens": 2, "temperature": 0, "seed": 1}),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{b}");
    assert!(j["trimmed_messages"].as_u64().unwrap() > 0, "{j}");
    assert!(j.get("compressed").is_none() && j.get("compress_fallback").is_none());
    // Streamed too.
    let (code, _, sse) = chat(
        &state,
        json!({"messages": over_context(), "max_tokens": 2, "temperature": 0, "stream": true}),
    )
    .await;
    assert_eq!(code, StatusCode::OK);
    assert!(final_chunk(&sse)["trimmed_messages"].as_u64().unwrap() > 0);
    // Under the trigger the wire is exactly as before: no overflow fields at all.
    let (code, j, b) = chat(
        &state,
        json!({"messages": history(1, 5), "max_tokens": 2, "temperature": 0}),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{b}");
    for k in ["trimmed_messages", "compressed", "compress_fallback"] {
        assert!(j.get(k).is_none(), "{k}: {j}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn error_flag_passes_a_fitting_chat_through_and_refuses_one_over_the_context() {
    let Some(state) = state_with(error_flag()) else {
        return;
    };
    let fits = over_trigger_but_fits(&state).await;
    let (code, j, b) = chat(
        &state,
        json!({"messages": fits, "max_tokens": 2, "temperature": 0}),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{b}");
    for k in ["trimmed_messages", "compressed", "compress_fallback"] {
        assert!(j.get(k).is_none(), "unmodified, {k}: {j}");
    }
    // Over n_ctx: 400 context_length_exceeded (non-stream) ...
    let (code, j, b) = chat(&state, json!({"messages": over_context(), "max_tokens": 2})).await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{b}");
    assert_eq!(j["error"]["code"], "context_length_exceeded", "{j}");
    assert!(j["error"]["message"]
        .as_str()
        .unwrap()
        .contains("n_ctx=2048"));
    // ... and an error final chunk on a stream.
    let (code, _, sse) = chat(
        &state,
        json!({"messages": over_context(), "max_tokens": 2, "stream": true}),
    )
    .await;
    assert_eq!(code, StatusCode::OK);
    let last = final_chunk(&sse);
    assert_eq!(last["finish_reason"], "error", "{last}");
    assert_eq!(last["error"]["code"], "context_length_exceeded", "{last}");
    assert!(last["choices"][0]["finish_reason"].is_null());
    assert!(last.get("usage").is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_request_field_overrides_the_server_default_both_ways() {
    // Drop default (CPU), request error: refused.
    let Some(state) = state_with(ServeSettings::default()) else {
        return;
    };
    let (code, j, b) = chat(
        &state,
        json!({"messages": over_context(), "max_tokens": 2, "overflow": "error"}),
    )
    .await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{b}");
    assert_eq!(j["error"]["code"], "context_length_exceeded");
    // Error flag, request drop: served with the oldest turns dropped.
    let state = state_with(error_flag()).unwrap();
    let (code, j, b) = chat(
        &state,
        json!({"messages": over_context(), "max_tokens": 2, "temperature": 0, "overflow": "drop"}),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{b}");
    assert!(j["trimmed_messages"].as_u64().unwrap() > 0, "{j}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_single_message_too_long_for_the_context_is_400_on_the_default_path() {
    let Some(state) = state_with(ServeSettings::default()) else {
        return;
    };
    let huge = "hello ".repeat(9000);
    let (code, j, b) = chat(
        &state,
        json!({"messages": [{"role": "user", "content": huge}], "max_tokens": 8}),
    )
    .await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{b}");
    assert_eq!(j["error"]["code"], "context_length_exceeded", "{j}");
    assert!(j["error"]["message"]
        .as_str()
        .unwrap()
        .contains("latest message is too long"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bad_trigger_settings_in_a_request_are_400_naming_the_field() {
    let Some(state) = state_with(ServeSettings::default()) else {
        return;
    };
    for (field, value, text) in [
        (
            "compress_at",
            0.95,
            "compress_at must be between 0.50 and 0.90",
        ),
        (
            "summary_target",
            0.5,
            "summary_target must be between 0.05 and 0.30",
        ),
    ] {
        for overflow in [Value::Null, json!("drop")] {
            let mut v = json!({"messages": history(1, 5), "max_tokens": 2});
            v[field] = json!(value);
            if !overflow.is_null() {
                v["overflow"] = overflow.clone();
            }
            let (code, j, b) = chat(&state, v).await;
            assert_eq!(code, StatusCode::BAD_REQUEST, "{field} {overflow}: {b}");
            assert!(
                j["error"]["message"].as_str().unwrap().contains(text),
                "{j}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn models_list_reports_the_mode_reply_cap_and_trigger_settings() {
    let Some(state) = state_with(ServeSettings::default()) else {
        return;
    };
    let card = |state: Arc<AppState>| async move {
        let (_, b) = body(routes::list_models(State(state)).await.into_response()).await;
        let j: Value = serde_json::from_str(&b).unwrap();
        j["data"][0].clone()
    };
    let c = card(Arc::clone(&state)).await;
    assert_eq!(c["overflow"], "drop", "{c}");
    assert_eq!(c["n_ctx"], 2048);
    assert_eq!(c["max_reply_tokens"], 1024);
    assert_eq!(c["compress_at"], 0.8);
    assert_eq!(c["compress_at_tokens"], 1638);
    assert_eq!(c["summary_target"], 0.2);
    assert_eq!(c["summary_target_tokens"], 410);
    // Existing fields unchanged.
    assert_eq!(c["overflow_modes"], json!(["compress", "drop", "error"]));
    assert_eq!(c["backend"], "cpu");
    let state = state_with(ServeSettings {
        overflow: Some(Overflow::Error),
        max_reply_tokens: Some(64),
        compress: CompressSettings {
            compress_at: 0.6,
            summary_target: 0.1,
        },
        compress_at_set: true,
        summary_target_set: true,
    })
    .unwrap();
    let c = card(state).await;
    assert_eq!(c["overflow"], "error", "{c}");
    let compress = state_with(ServeSettings {
        overflow: Some(Overflow::Compress),
        ..ServeSettings::default()
    })
    .unwrap();
    // `--overflow compress` on a model under 4,096 (only after a swap; it is refused at
    // startup) resolves to drop, as the default does there.
    assert_eq!(card(compress).await["overflow"], "drop");
    assert_eq!(c["max_reply_tokens"], 64);
    assert_eq!(c["compress_at"], 0.6);
    assert_eq!(c["compress_at_tokens"], 1228);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_reply_cap_holds_max_tokens_and_the_plain_route_fits_the_room_left() {
    let Some(state) = state_with(ServeSettings {
        max_reply_tokens: Some(32),
        ..ServeSettings::default()
    }) else {
        return;
    };
    let (code, j, b) = chat(
        &state,
        json!({"messages": history(1, 5), "max_tokens": 500, "temperature": 0}),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{b}");
    assert_eq!(j["max_tokens"], 32, "{j}");
    // No flag: n_ctx/2 = 1024; a prompt under the trigger with less room than that gets
    // max_tokens fitted to n_ctx - prompt on the plain route.
    let state = state_with(ServeSettings::default()).unwrap();
    let mut m = history(2, 60);
    m.pop();
    m.push(json!({"role": "user", "content": "Reply with the single word OK."}));
    let (code, j, b) = chat(
        &state,
        json!({"messages": m, "max_tokens": 1000, "temperature": 0, "stop": ["\n"]}),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{b}");
    assert!(j.get("trimmed_messages").is_none(), "plain route: {j}");
    let prompt = j["usage"]["prompt_tokens"].as_u64().unwrap();
    let room = 2048 - prompt;
    assert!(room < 1000, "prompt {prompt}");
    assert_eq!(j["max_tokens"].as_u64().unwrap(), room, "{j}");
}

async fn rpc(state: &Arc<AppState>, method: &str, params: Value) -> Value {
    let request = json!({"jsonrpc": "2.0", "id": "pr2", "method": method, "params": params});
    let resp = crate::mcp::mcp_http(State(Arc::clone(state)), request.to_string()).await;
    serde_json::from_str(&body(resp).await.1).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_chat_follows_the_default_and_takes_error_and_its_schema_says_so() {
    let Some(state) = state_with(ServeSettings::default()) else {
        return;
    };
    let tools = rpc(&state, "tools/list", json!({})).await;
    let chat = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "chat")
        .unwrap()
        .clone();
    let props = &chat["inputSchema"]["properties"];
    assert_eq!(
        props["overflow"]["enum"],
        json!(["compress", "drop", "error"])
    );
    assert_eq!(props["max_tokens"]["maximum"], 1024);
    // No argument, CPU: the over-trigger chat takes the drop path and is answered.
    let call = |args: Value| json!({"name": "chat", "arguments": args});
    let r = rpc(
        &state,
        "tools/call",
        call(json!({"messages": over_context(), "max_tokens": 2, "temperature": 0})),
    )
    .await;
    assert_eq!(r["result"]["isError"], false, "{r}");
    // "error": refused with the code in the text.
    let r = rpc(
        &state,
        "tools/call",
        call(json!({"messages": over_context(), "max_tokens": 2, "overflow": "error"})),
    )
    .await;
    assert_eq!(r["result"]["isError"], true, "{r}");
    let text = r["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.starts_with("context_length_exceeded: "), "{text}");
    // A bad value is refused with the parse error.
    let r = rpc(
        &state,
        "tools/call",
        call(json!({"messages": history(1, 3), "overflow": "trim"})),
    )
    .await;
    assert_eq!(r["result"]["isError"], true, "{r}");
    assert!(r["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("\"error\""));
}

#[test]
fn mcp_stdio_state_checks_its_flags_against_the_model() {
    let Some(p) = crate::test_common::test_model(TINY) else {
        return;
    };
    let mut s = crate::McpState::from_engine(Engine::load(&p).unwrap(), "t".into());
    let e = s
        .configure(crate::McpOptions {
            overflow: Some(Overflow::Compress),
            max_reply_tokens: None,
        })
        .unwrap_err();
    assert!(
        e.contains("--overflow compress needs a context of at least 4,096"),
        "{e}"
    );
    assert!(s
        .configure(crate::McpOptions {
            overflow: Some(Overflow::Error),
            max_reply_tokens: Some(64),
        })
        .is_ok());
    assert_eq!(s.max_tokens, 64);
    assert!(s
        .configure(crate::McpOptions {
            overflow: None,
            max_reply_tokens: None,
        })
        .is_ok());
    assert_eq!(s.max_tokens, 1024);
}

// ── reply-cap follow-up ──

fn flags(
    overflow: Option<Overflow>,
    compress_at: Option<f64>,
    summary_target: Option<f64>,
) -> ServeSettings {
    let d = CompressSettings::default();
    ServeSettings {
        overflow,
        max_reply_tokens: None,
        compress: CompressSettings {
            compress_at: compress_at.unwrap_or(d.compress_at),
            summary_target: summary_target.unwrap_or(d.summary_target),
        },
        compress_at_set: compress_at.is_some(),
        summary_target_set: summary_target.is_some(),
    }
}

#[test]
fn no_flags_never_refuse_to_start_on_a_small_context() {
    // Below about 1,280 the default 0.80 trigger passes n_ctx - 256; main starts there.
    let cpu = BackendStatus::cpu();
    for n_ctx in [512, 768, 1024, 1279, 2048] {
        for overflow in [None, Some(Overflow::Drop), Some(Overflow::Error)] {
            let r = check_serve_settings(&flags(overflow, None, None), &cpu, n_ctx);
            assert!(r.is_ok(), "{n_ctx} {overflow:?}: {r:?}");
        }
        // A --summary-target alone is checked, but the default trigger is held, not named.
        let r = check_serve_settings(&flags(None, None, Some(0.1)), &cpu, n_ctx);
        assert!(r.is_ok(), "{n_ctx}: {r:?}");
    }
    // Passed flags are checked in every mode: a request can still pick compress or drop.
    let e = check_serve_settings(&flags(Some(Overflow::Error), Some(0.95), None), &cpu, 1024)
        .unwrap_err();
    assert!(e.starts_with("--compress-at must be between"), "{e}");
    // A --compress-at that was passed is still checked and named.
    let e = check_serve_settings(&flags(None, Some(0.9), None), &cpu, 1024).unwrap_err();
    assert!(e.starts_with("--compress-at must leave 256 tokens"), "{e}");
    let e = check_serve_settings(&flags(None, Some(0.95), None), &cpu, 8192).unwrap_err();
    assert!(e.starts_with("--compress-at must be between"), "{e}");
}

#[test]
fn the_trigger_is_held_to_leave_the_reply_reserve() {
    // n_ctx - 256 at most, a no-op where it already fits.
    for n_ctx in [300, 512, 1024, 1279, 1280, 2048, 8192, 32768] {
        for share in [0.5, 0.8, 0.9] {
            let s = CompressSettings {
                compress_at: share,
                summary_target: 0.2,
            };
            let c = s.clamped(n_ctx);
            assert!(c.trigger_tokens(n_ctx) <= n_ctx - 256, "{n_ctx} {share}");
            if s.trigger_tokens(n_ctx) <= n_ctx - 256 {
                assert_eq!(c, s, "{n_ctx} {share}");
            } else {
                assert!(c.trigger_tokens(n_ctx) >= n_ctx - 257, "{n_ctx} {share}");
            }
        }
    }
    let c = ChatControl::default();
    c.configure(flags(None, Some(0.9), None));
    // n_ctx is 0 before a model: unchanged.
    assert_eq!(c.compress_settings().compress_at, 0.9);
}

#[test]
fn a_compress_flag_resolves_to_drop_on_a_model_under_4096() {
    // N6: refused at startup; after a swap to a smaller model it resolves like the default.
    let gpu = cuda(BackendKind::Cuda, None);
    assert_eq!(
        resolve_overflow(None, Some(Overflow::Compress), &gpu, 2048),
        Overflow::Drop
    );
    assert_eq!(
        resolve_overflow(None, Some(Overflow::Compress), &gpu, 4096),
        Overflow::Compress
    );
    // A request's own compress is kept (refused below 4,096).
    assert_eq!(
        resolve_overflow(Some(Overflow::Compress), None, &gpu, 2048),
        Overflow::Compress
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_explicit_compress_under_4096_is_refused_once_the_chat_reaches_the_trigger() {
    // a 400, never a silent drop.
    let Some(state) = state_with(ServeSettings::default()) else {
        return;
    };
    let (code, j, b) = chat(
        &state,
        json!({"messages": over_context(), "max_tokens": 2, "overflow": "compress"}),
    )
    .await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{b}");
    assert_eq!(j["error"]["type"], "invalid_request_error");
    let msg = j["error"]["message"].as_str().unwrap();
    assert!(
        msg.starts_with("compress needs a context of at least 4,096 tokens (n_ctx=2048)"),
        "{msg}"
    );
    let (code, _, sse) = chat(
        &state,
        json!({"messages": over_context(), "max_tokens": 2, "overflow": "compress", "stream": true}),
    )
    .await;
    assert_eq!(code, StatusCode::OK);
    let last = final_chunk(&sse);
    assert_eq!(last["finish_reason"], "error", "{last}");
    assert!(last["error"]["message"]
        .as_str()
        .unwrap()
        .starts_with("compress needs a context of at least 4,096"));
    assert!(last.get("trimmed_messages").is_none(), "{last}");
    // Under the trigger nothing is compressed or dropped: served.
    let (code, j, b) = chat(
        &state,
        json!({"messages": history(1, 5), "max_tokens": 2, "temperature": 0, "overflow": "compress"}),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{b}");
    assert!(j.get("compress_fallback").is_none(), "{j}");
    // MCP chat: the same refusal.
    let r = rpc(
        &state,
        "tools/call",
        json!({"name": "chat", "arguments": {"messages": over_context(), "max_tokens": 2, "overflow": "compress"}}),
    )
    .await;
    assert_eq!(r["result"]["isError"], true, "{r}");
    assert!(r["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("compress needs a context of at least 4,096"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn too_long_errors_keep_the_desktops_words_on_both_paths() {
    // The desktop's "too long for the model" notice matches "context length exceeded".
    // N5: the stream chunk's `type` matches the non-stream 400.
    let Some(state) = state_with(error_flag()) else {
        return;
    };
    let (_, j, _) = chat(&state, json!({"messages": over_context(), "max_tokens": 2})).await;
    let non_stream = j["error"]["message"].as_str().unwrap().to_owned();
    assert_eq!(j["error"]["type"], "invalid_request_error");
    let (_, _, sse) = chat(
        &state,
        json!({"messages": over_context(), "max_tokens": 2, "stream": true}),
    )
    .await;
    let last = final_chunk(&sse);
    assert_eq!(last["error"]["code"], "context_length_exceeded");
    assert_eq!(last["error"]["type"], "invalid_request_error");
    let stream = last["error"]["message"].as_str().unwrap().to_owned();
    let huge = "hello ".repeat(9000);
    let (_, j, _) = chat(
        &state,
        json!({"messages": [{"role": "user", "content": huge}], "max_tokens": 2}),
    )
    .await;
    let latest = j["error"]["message"].as_str().unwrap().to_owned();
    for m in [non_stream, stream, latest] {
        assert!(m.starts_with("context length exceeded: "), "{m}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_chat_with_no_user_message_over_the_context_is_400_context_length_exceeded() {
    // N4: no user turn to drop or summarize; was a 500 with code null from the runtime.
    let Some(state) = state_with(ServeSettings::default()) else {
        return;
    };
    let huge = "hello ".repeat(3000);
    let system_only = json!([{"role": "system", "content": huge}]);
    let with_assistant = json!([
        {"role": "system", "content": huge},
        {"role": "assistant", "content": "ok"}
    ]);
    for (msgs, text) in [
        (
            system_only,
            "context length exceeded: the messages are too long",
        ),
        // An assistant turn counts as the latest turn: the latest-too-long text.
        (with_assistant, "context length exceeded: "),
    ] {
        let (code, j, b) = chat(&state, json!({"messages": msgs, "max_tokens": 2})).await;
        assert_eq!(code, StatusCode::BAD_REQUEST, "{b}");
        assert_eq!(j["error"]["code"], "context_length_exceeded", "{j}");
        let m = j["error"]["message"].as_str().unwrap();
        assert!(m.starts_with(text), "{m}");
        // On a stream: the error final chunk, as for the other too-long refusals.
        let (code, _, sse) = chat(
            &state,
            json!({"messages": msgs, "max_tokens": 2, "stream": true}),
        )
        .await;
        assert_eq!(code, StatusCode::OK, "{sse}");
        let last = final_chunk(&sse);
        assert_eq!(last["finish_reason"], "error", "{last}");
        assert_eq!(last["error"]["code"], "context_length_exceeded", "{last}");
        let m = last["error"]["message"].as_str().unwrap();
        assert!(m.starts_with(text), "{m}");
        assert!(last.get("usage").is_none(), "{last}");
    }
    // A short one with no user message still goes to the plain route.
    let (code, _, b) = chat(
        &state,
        json!({"messages": [{"role": "system", "content": "Say OK."}], "max_tokens": 2}),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{b}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_plain_stream_reports_a_generation_error_in_its_final_chunk() {
    // N8: the plain route's streaming generation-error branch, entered directly (the
    // server default now answers an over-context chat before it gets there).
    let Some(state) = state_with(ServeSettings::default()) else {
        return;
    };
    let huge = "hello ".repeat(9000);
    let req = serde_json::from_value(json!({
        "messages": [{"role": "user", "content": huge}],
        "max_tokens": 8,
        "stream": true
    }))
    .unwrap();
    let (code, sse) = body(routes::plain_chat_completions(Arc::clone(&state), req).await).await;
    assert_eq!(code, StatusCode::OK);
    let last = final_chunk(&sse);
    assert_eq!(last["finish_reason"], "error", "{last}");
    assert!(last["error"]["message"]
        .as_str()
        .unwrap()
        .contains("context length exceeded"));
    assert!(last["choices"][0]["finish_reason"].is_null(), "{last}");
    assert!(last.get("usage").is_none(), "{last}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn after_a_swap_the_trigger_leaves_the_reply_reserve_and_compress_resolves_to_drop() {
    // N6: flags checked against an 8k startup model (`--overflow compress --compress-at 0.9`),
    // then `POST /v1/models/load` of the 2k model.
    let Some(state) = state_with(flags(Some(Overflow::Compress), Some(0.9), None)) else {
        return;
    };
    let path = crate::test_common::test_model(TINY).unwrap();
    let load: routes::LoadModelRequest =
        serde_json::from_value(json!({"path": path.canonicalize().unwrap()})).unwrap();
    let (code, b) = body(routes::load_model(State(Arc::clone(&state)), Json(load)).await).await;
    assert_eq!(code, StatusCode::OK, "{b}");
    let (_, b) = body(
        routes::list_models(State(Arc::clone(&state)))
            .await
            .into_response(),
    )
    .await;
    let card: Value = serde_json::from_str::<Value>(&b).unwrap()["data"][0].clone();
    assert_eq!(card["overflow"], "drop", "{card}");
    let trigger = card["compress_at_tokens"].as_u64().unwrap();
    assert!(trigger <= 2048 - 256, "{card}");
    // A no-field chat over the trigger is dropped to it, leaving at least 256 for the reply.
    let (code, j, b) = chat(
        &state,
        json!({"messages": over_context(), "max_tokens": 2, "temperature": 0}),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{b}");
    assert!(j["trimmed_messages"].as_u64().unwrap() > 0, "{j}");
    let prompt = j["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(prompt + 256 <= 2048, "prompt {prompt}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn error_mode_ignores_request_trigger_fields() {
    // N11: "ignored under error" (request field docs): not checked either.
    let Some(state) = state_with(ServeSettings::default()) else {
        return;
    };
    let (code, _, b) = chat(
        &state,
        json!({"messages": history(1, 5), "max_tokens": 2, "temperature": 0,
               "overflow": "error", "compress_at": 0.99, "summary_target": 0.9}),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{b}");
}

// ── gate 46556e20 ──

#[test]
fn passed_trigger_flags_are_checked_as_compress_whatever_the_mode() {
    // a request can pick compress with its own field, so passed flags must pass the
    // compress rules wherever compress can run (n_ctx >= 4,096).
    let cpu = BackendStatus::cpu();
    for overflow in [None, Some(Overflow::Drop), Some(Overflow::Error)] {
        let e = check_serve_settings(&flags(overflow, Some(0.55), None), &cpu, 8192).unwrap_err();
        // L2: the no-loop rule reads from summary_target, which was not passed.
        assert!(
            e.starts_with("the default summary_target plus the kept turns"),
            "{e}"
        );
        assert!(!e.contains("--summary-target"), "{e}");
        assert!(check_serve_settings(&flags(overflow, Some(0.7), None), &cpu, 8192).is_ok());
    }
    // Under 4,096 compress can't run: only the range rules.
    assert!(check_serve_settings(&flags(None, Some(0.55), None), &cpu, 2048).is_ok());
}

#[test]
fn no_loop_startup_error_names_a_passed_compress_at_at_the_end() {
    // wording n1: leading clause is unchanged (summary_target was not passed)
    // a passed --compress-at is named at the end of the no-loop line.
    let cpu = BackendStatus::cpu();
    for overflow in [None, Some(Overflow::Drop), Some(Overflow::Error)] {
        let e = check_serve_settings(&flags(overflow, Some(0.55), None), &cpu, 4096).unwrap_err();
        assert!(
            e.starts_with("the default summary_target plus the kept turns"),
            "{e}"
        );
        assert!(
            e.contains("free under --compress-at (got") && e.ends_with(')'),
            "{e}"
        );
    }
}

#[test]
fn request_compress_at_errors_never_name_the_serve_flag() {
    // request-level errors from request_settings / validate_for (overflow.rs:389-408)
    // must not name the serve flag `--compress-at`.
    let server = CompressSettings::default();
    let req =
        |v: serde_json::Value| -> ChatCompletionRequest { serde_json::from_value(v).unwrap() };
    let messages = serde_json::json!([{"role": "user", "content": "hi"}]);

    let range = request_settings(
        &req(serde_json::json!({"messages": messages, "compress_at": 0.95})),
        server,
        Overflow::Drop,
        8192,
    )
    .unwrap_err();
    assert!(
        range.contains("compress_at must be between 0.50 and 0.90"),
        "{range}"
    );
    assert!(!range.contains("--compress-at"), "{range}");

    let no_loop = request_settings(
        &req(serde_json::json!({"messages": messages, "compress_at": 0.55})),
        server,
        Overflow::Compress,
        4096,
    )
    .unwrap_err();
    assert!(no_loop.contains("free under compress_at"), "{no_loop}");
    assert!(!no_loop.contains("--compress-at"), "{no_loop}");
}

#[test]
fn compress_runs_on_valid_settings_however_it_was_picked() {
    // / N6: server settings that fail the compress rules at this context (a flag
    // checked on another model, or a request picking compress) fall back to the defaults.
    let bad = CompressSettings {
        compress_at: 0.55,
        summary_target: 0.2,
    };
    assert!(bad.validate(4096).is_err());
    let used = routes::server_settings_for(bad, Overflow::Compress, 4096);
    assert_eq!(used, CompressSettings::default());
    assert!(used.validate(4096).is_ok());
    // Drop only needs the trigger: kept.
    assert_eq!(routes::server_settings_for(bad, Overflow::Drop, 4096), bad);
    let good = CompressSettings {
        compress_at: 0.7,
        summary_target: 0.1,
    };
    assert_eq!(
        routes::server_settings_for(good, Overflow::Compress, 8192),
        good
    );
}

#[test]
fn out_of_range_shares_are_echoed_readably() {
    //.
    let s = CompressSettings {
        compress_at: 1e308,
        summary_target: 0.2,
    };
    let e = s.validate_ranges(8192).unwrap_err();
    assert!(e.ends_with("(got 1e308)"), "{e}");
    let s = CompressSettings {
        compress_at: 0.95,
        summary_target: 0.2,
    };
    assert!(s.validate_ranges(8192).unwrap_err().ends_with("(got 0.95)"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn error_mode_never_trims_to_the_request_caps() {
    // over max_messages, error mode gets the plain route's 400, not a silent trim.
    let Some(state) = state_with(ServeSettings::default()) else {
        return;
    };
    let max = state.limits.max_messages;
    let mut m = vec![json!({"role": "system", "content": "s"})];
    for i in 0..(max / 2 + 23) {
        m.push(json!({"role": "user", "content": format!("u{i}")}));
        m.push(json!({"role": "assistant", "content": format!("a{i}")}));
    }
    m.push(json!({"role": "user", "content": "Say OK."}));
    assert!(m.len() > max);
    let (code, j, b) = chat(
        &state,
        json!({"messages": m, "max_tokens": 2, "overflow": "error"}),
    )
    .await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{b}");
    assert_eq!(
        j["error"]["message"],
        format!("too many messages (max {max})"),
        "{j}"
    );
    // The same as without the field.
    let (code, j2, _) = chat(&state, json!({"messages": m, "max_tokens": 2})).await;
    assert_eq!(code, StatusCode::BAD_REQUEST);
    assert_eq!(j2["error"]["message"], j["error"]["message"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_mcp_latest_too_long_and_no_user_message() {
    // MCP LatestTooLong (code prefix and text), and a chat with no user turn.
    let Some(state) = state_with(ServeSettings::default()) else {
        return;
    };
    let huge = "hello ".repeat(9000);
    let r = rpc(
        &state,
        "tools/call",
        json!({"name": "chat", "arguments": {"messages": [{"role": "user", "content": huge}], "max_tokens": 2}}),
    )
    .await;
    assert_eq!(r["result"]["isError"], true, "{r}");
    let text = r["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        text.starts_with("context_length_exceeded: the latest message is too long"),
        "{text}"
    );
    let r = rpc(
        &state,
        "tools/call",
        json!({"name": "chat", "arguments": {"messages": [{"role": "system", "content": "Say OK."}], "max_tokens": 2}}),
    )
    .await;
    assert_eq!(r["result"]["isError"], false, "{r}");
}
