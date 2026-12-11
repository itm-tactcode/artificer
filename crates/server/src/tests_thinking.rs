//! Checks for the per-request thinking switch (`think`, `chat_template_kwargs`,
//! `reasoning_effort`): strict parsing, bounded error messages, and what reaches the chat
//! template. The parser checks need no model; the model-backed checks read
//! `$ARTIFICER_TEST_MODELS` and skip without it.

use serde_json::{json, Value};

use crate::api_types::ChatCompletionRequest;
use crate::thinking::{self, Thinking};

const ALLOWED: &str = "\"none\", \"low\", \"medium\" or \"high\"";

fn request(extra: Value) -> ChatCompletionRequest {
    let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    serde_json::from_value(body).unwrap()
}

/// The request's thinking fields, resolved the way the chat handler does.
fn resolve(extra: Value) -> Result<Thinking, String> {
    let mut req = request(extra);
    thinking::resolve(&mut req).map(|()| req.thinking)
}

fn err(extra: Value) -> String {
    resolve(extra).unwrap_err()
}

#[test]
fn thinking_absent_is_default() {
    assert_eq!(resolve(json!({})), Ok(Thinking::Unset));
    assert_eq!(request(json!({})).thinking, Thinking::Unset);
    assert_eq!(Thinking::Unset.enable_thinking(), None);
}

#[test]
fn think_false_is_off_and_true_is_on() {
    assert_eq!(resolve(json!({"think": false})), Ok(Thinking::Off));
    assert_eq!(resolve(json!({"think": true})), Ok(Thinking::On));
    // Only Off writes a flag into the template context (D4: explicit on renders as unset).
    assert_eq!(Thinking::Off.enable_thinking(), Some(false));
    assert_eq!(Thinking::On.enable_thinking(), None);
}

#[test]
fn think_wrong_type_is_rejected() {
    for bad in [
        json!("false"),
        json!("off"),
        json!(0),
        json!(1.5),
        Value::Null,
        json!([]),
        json!({}),
        json!({"think": false}),
    ] {
        let e = err(json!({ "think": bad }));
        assert!(e.contains("think must be true or false"), "{bad}: {e}");
    }
}

#[test]
fn chat_template_kwargs_enable_thinking_false_is_off() {
    let got = resolve(json!({"chat_template_kwargs": {"enable_thinking": false}}));
    assert_eq!(got, Ok(Thinking::Off));
}

#[test]
fn chat_template_kwargs_enable_thinking_true_is_on() {
    let got = resolve(json!({"chat_template_kwargs": {"enable_thinking": true}}));
    assert_eq!(got, Ok(Thinking::On));
    // An empty object, or one without the key, says nothing.
    assert_eq!(
        resolve(json!({"chat_template_kwargs": {}})),
        Ok(Thinking::Unset)
    );
}

#[test]
fn chat_template_kwargs_unknown_key_is_rejected() {
    let e = err(json!({"chat_template_kwargs": {"enable_thinkng": false}}));
    assert!(e.contains("only supports \"enable_thinking\""), "{e}");
    assert!(e.contains("enable_thinkng"), "{e}");
    // A valid key next to a stray one is still refused.
    let e = err(json!({"chat_template_kwargs": {"enable_thinking": false, "foo": 1}}));
    assert!(e.contains("only supports \"enable_thinking\""), "{e}");
    // The flag itself must be a bool.
    for bad in [json!("false"), json!(0), Value::Null, json!([]), json!({})] {
        let e = err(json!({"chat_template_kwargs": {"enable_thinking": bad}}));
        assert!(
            e.contains("chat_template_kwargs.enable_thinking must be true or false"),
            "{bad}: {e}"
        );
    }
    // The container must be an object.
    for bad in [json!("x"), json!(true), json!(3), Value::Null, json!([])] {
        let e = err(json!({ "chat_template_kwargs": bad }));
        assert!(
            e.contains("chat_template_kwargs must be an object"),
            "{bad}: {e}"
        );
    }
}

#[test]
fn reasoning_effort_none_is_off_levels_are_on() {
    assert_eq!(
        resolve(json!({"reasoning_effort": "none"})),
        Ok(Thinking::Off)
    );
    for level in ["low", "medium", "high"] {
        assert_eq!(
            resolve(json!({ "reasoning_effort": level })),
            Ok(Thinking::On),
            "{level}"
        );
    }
}

#[test]
fn reasoning_effort_unknown_string_is_rejected() {
    // `minimal` and `xhigh` are other APIs' levels; they are refused like any unknown string.
    for bad in [
        json!("off"),
        json!("NONE"),
        json!("None"),
        json!(" none"),
        json!("minimal"),
        json!("xhigh"),
        json!(""),
        json!(0),
        json!(false),
        Value::Null,
        json!([]),
        json!({}),
    ] {
        let e = err(json!({ "reasoning_effort": bad }));
        assert!(e.contains("reasoning_effort must be"), "{bad}: {e}");
        assert!(e.contains(ALLOWED), "{bad}: {e}");
    }
}

#[test]
fn conflicting_thinking_fields_are_rejected() {
    let e = err(json!({"think": false, "reasoning_effort": "high"}));
    assert!(e.contains("conflicting thinking settings"), "{e}");
    assert!(
        e.contains("think=false") && e.contains("reasoning_effort=\"high\""),
        "{e}"
    );
    let e = err(json!({"think": true, "chat_template_kwargs": {"enable_thinking": false}}));
    assert!(e.contains("conflicting thinking settings"), "{e}");
    let e = err(json!({
        "chat_template_kwargs": {"enable_thinking": true},
        "reasoning_effort": "none",
    }));
    assert!(e.contains("conflicting thinking settings"), "{e}");
    // Fields that agree are fine, on or off.
    let off = json!({
        "think": false,
        "chat_template_kwargs": {"enable_thinking": false},
        "reasoning_effort": "none",
    });
    assert_eq!(resolve(off), Ok(Thinking::Off));
    let on = json!({
        "think": true,
        "chat_template_kwargs": {"enable_thinking": true},
        "reasoning_effort": "medium",
    });
    assert_eq!(resolve(on), Ok(Thinking::On));
    // A bad value is reported even when another field is fine.
    let e = err(json!({"think": false, "reasoning_effort": "off"}));
    assert!(e.contains("reasoning_effort must be"), "{e}");
}

#[test]
fn unknown_top_level_fields_still_ignored() {
    // D3: today's lenient reading of unknown top-level keys stays. A misspelled switch such
    // as `thinking` does nothing (documented in the README), and clients keep sending
    // fields like `user` or `stream_options`.
    for extra in [
        json!({"user": "x"}),
        json!({"stream_options": {"include_usage": true}}),
        json!({"thinking": false}),
        json!({"enable_thinking": false}),
        json!({"reasoning": {"effort": "none"}}),
    ] {
        assert_eq!(resolve(extra.clone()), Ok(Thinking::Unset), "{extra}");
    }
}

#[test]
fn error_messages_stay_small_for_huge_or_nested_values() {
    const SMALL: usize = 400;
    let huge = "x".repeat(1_200_000);
    let big_key = "k".repeat(1_200_000);
    let secret = "leaf-secret-marker";
    let mut nested = json!(secret);
    for _ in 0..64 {
        nested = json!({ "k": nested });
    }
    let mut nested_array = json!(secret);
    for _ in 0..64 {
        nested_array = json!([nested_array]);
    }

    let mut cases: Vec<(&str, String)> = vec![
        ("think string", err(json!({ "think": huge }))),
        (
            "kwargs flag string",
            err(json!({"chat_template_kwargs": {"enable_thinking": huge}})),
        ),
        ("effort string", err(json!({ "reasoning_effort": huge }))),
        (
            "kwargs key",
            err(json!({"chat_template_kwargs": { (big_key.clone()): 1 }})),
        ),
        ("think object", err(json!({ "think": nested }))),
        ("think array", err(json!({ "think": nested_array }))),
        (
            "kwargs flag object",
            err(json!({"chat_template_kwargs": {"enable_thinking": nested}})),
        ),
        (
            "kwargs object-in-array",
            err(json!({"chat_template_kwargs": [nested_array]})),
        ),
        ("effort object", err(json!({ "reasoning_effort": nested }))),
    ];
    // Conflict messages name only validated values, so they are small too.
    cases.push((
        "conflict",
        err(json!({"think": false, "reasoning_effort": "high"})),
    ));
    for (name, e) in &cases {
        assert!(e.len() < SMALL, "{name}: {} bytes", e.len());
        assert!(!e.contains(&"x".repeat(MAX_ECHO_PLUS)), "{name}: {e}");
        assert!(!e.contains(&"k".repeat(MAX_ECHO_PLUS)), "{name}: {e}");
        assert!(!e.contains(secret), "{name}: {e}");
        assert!(!e.contains("\"k\""), "{name}: {e}");
    }
    // A string is clipped to 32 characters plus an ellipsis; the clipped text is still shown.
    let e = err(json!({ "think": "y".repeat(1_200_000) }));
    assert!(e.contains(&format!("{}…", "y".repeat(32))), "{e}");
    assert!(!e.contains(&"y".repeat(33)), "{e}");
    // An unknown key name is clipped the same way.
    let e = err(json!({"chat_template_kwargs": { (big_key): 1 }}));
    assert!(e.contains(&format!("{}…", "k".repeat(32))), "{e}");
    // A short string is echoed whole, without an ellipsis.
    let e = err(json!({"reasoning_effort": "minimal"}));
    assert!(e.contains("string \"minimal\""), "{e}");
    assert!(!e.contains('…'), "{e}");
    // Non-strings report only their JSON type, never the value.
    let e = err(json!({"think": 12345678901234u64}));
    assert!(e.ends_with("(got number)"), "{e}");
    assert!(!e.contains("12345678901234"), "{e}");
    assert!(err(json!({"think": [1, 2]})).ends_with("(got array)"));
    assert!(err(json!({"think": {"a": 1}})).ends_with("(got object)"));
    assert!(err(json!({"think": Value::Null})).ends_with("(got null)"));
    assert!(err(json!({"reasoning_effort": true})).ends_with("(got bool)"));
}

/// More than the clip length: a run this long can only come from an unclipped echo.
const MAX_ECHO_PLUS: usize = thinking::MAX_ECHO_CHARS + 1;

#[test]
fn caller_keys_are_never_forwarded_to_the_template() {
    // `chat_template_kwargs` is never handed to the template as-is. Any key
    // except `enable_thinking` is refused, including the names the template already owns, so
    // a caller cannot overwrite `messages`, `bos_token` or `add_generation_prompt`.
    for key in [
        "messages",
        "bos_token",
        "eos_token",
        "add_generation_prompt",
        "tools",
        "foo",
    ] {
        let kwargs = json!({"enable_thinking": false, (key): "caller-value"});
        let e = err(json!({ "chat_template_kwargs": kwargs }));
        assert!(
            e.contains("only supports \"enable_thinking\""),
            "{key}: {e}"
        );
        assert!(!e.contains("caller-value"), "{key}: {e}");
    }
    // What the renderer is given is one of three states, and only Off sets a variable.
    let kwargs = json!({"chat_template_kwargs": {"enable_thinking": false}});
    let req = {
        let mut r = request(kwargs);
        thinking::resolve(&mut r).unwrap();
        r
    };
    assert_eq!(req.thinking, Thinking::Off);
    assert_eq!(req.thinking.enable_thinking(), Some(false));
}

// ── The 400 gate on the handler path ────────────────────────────────────────────────────

use std::sync::Arc;

use artificer_core::{RenderedPrompt, Segment, Tokenizer};
use artificer_runtime::{Engine, EngineLoadOptions, ThinkTracker};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::Response;
use axum::Json;

use crate::api_types::ChatMessage;
use crate::metrics::ServerMetrics;
use crate::prompt::{messages_to_prompt, messages_to_prompt_with};
use crate::routes::{self, AppState, ChatControl};
use crate::tools::ToolMode;

const TINY: &str = "tiny-vicuna-1b.q4_k_m.gguf";
const NEMOTRON: &str = "NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf";
const QWEN3_SMALL: &str = "Qwen3-0.6B-Q8_0.gguf";
const QWEN3_4B: &str = "Qwen_Qwen3-4B-Q4_K_M.gguf";
const LLAMA: &str = "Llama-3.2-3B-Instruct-Q4_K_M.gguf";
const NEMOTRON_OFF: &str = "<|im_start|>assistant\n<think></think>";
const QWEN3_OFF: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

/// Status, content type and body of a response.
async fn parts(resp: Response) -> (StatusCode, String, Vec<u8>) {
    let status = resp.status();
    let ctype = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let bytes = axum::body::to_bytes(resp.into_body(), 1_048_576)
        .await
        .unwrap();
    (status, ctype, bytes.to_vec())
}

/// The gate's answer to a request: it must be a plain JSON 400 in the server's error shape.
async fn gate_400(extra: Value) -> String {
    let mut req = request(extra);
    let resp = routes::thinking_gate(&mut req).expect("the gate must refuse this request");
    let (status, ctype, bytes) = parts(resp).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(ctype.starts_with("application/json"), "{ctype}");
    assert!(bytes.len() < 400, "{} bytes", bytes.len());
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    v["error"]["message"].as_str().unwrap().to_owned()
}

fn state_for(file: &str) -> Option<Arc<AppState>> {
    let model = crate::test_common::test_model(file)?;
    let engine = Engine::load(model).unwrap();
    Some(Arc::new(AppState {
        control: ChatControl::for_engine(&engine),
        backend: tokio::sync::RwLock::new(engine.backend_status().clone()),
        engine: tokio::sync::Mutex::new(engine),
        model_id: tokio::sync::RwLock::new("tests-thinking.gguf".into()),
        load_opts: EngineLoadOptions::default(),
        limits: crate::RequestLimits::default(),
        metrics: ServerMetrics::default(),
    }))
}

/// A request through the real handler.
async fn chat(state: &Arc<AppState>, body: Value) -> Response {
    let req = serde_json::from_value(body).unwrap();
    routes::chat_completions(State(Arc::clone(state)), Json(req)).await
}

#[tokio::test]
async fn chat_completions_bad_think_value_returns_400_json_error() {
    // 400 with the server's JSON error body, not axum's 422 plain text for a wrong type.
    let msg = gate_400(json!({"think": "false"})).await;
    assert!(msg.contains("think must be true or false"), "{msg}");
    let msg = gate_400(json!({"chat_template_kwargs": {"enable_thinking": 0}})).await;
    assert!(
        msg.contains("enable_thinking must be true or false"),
        "{msg}"
    );
    let msg = gate_400(json!({"reasoning_effort": "minimal"})).await;
    assert!(msg.contains(ALLOWED), "{msg}");
    // A good request passes the gate and carries its resolved setting.
    let mut ok = request(json!({"think": false}));
    assert!(routes::thinking_gate(&mut ok).is_none());
    assert_eq!(ok.thinking, Thinking::Off);
    // The same through the real handler (needs a model only to build the app state).
    if let Some(state) = state_for(TINY) {
        let resp = chat(
            &state,
            json!({"messages": [{"role": "user", "content": "hi"}], "think": "false"}),
        )
        .await;
        let (status, ctype, bytes) = parts(resp).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(ctype.starts_with("application/json"), "{ctype}");
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    }
}

#[tokio::test]
async fn chat_completions_bad_thinking_value_with_stream_returns_plain_400() {
    let body = |extra: Value| {
        let mut b = json!({"messages": [{"role": "user", "content": "hi"}], "stream": true});
        for (k, v) in extra.as_object().unwrap() {
            b[k] = v.clone();
        }
        b
    };
    // The gate does not look at `stream`: the answer is JSON, never an event stream.
    let mut req: ChatCompletionRequest =
        serde_json::from_value(body(json!({"reasoning_effort": "xhigh"}))).unwrap();
    assert_eq!(req.stream, Some(true));
    let resp = routes::thinking_gate(&mut req).expect("the gate must refuse this request");
    let (status, ctype, _) = parts(resp).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(!ctype.contains("event-stream"), "{ctype}");
    assert!(ctype.starts_with("application/json"), "{ctype}");
    // The same through the real handler.
    if let Some(state) = state_for(TINY) {
        let resp = chat(&state, body(json!({"reasoning_effort": "xhigh"}))).await;
        let (status, ctype, bytes) = parts(resp).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(!ctype.contains("event-stream"), "{ctype}");
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(
            v["error"]["message"].as_str().unwrap().contains(ALLOWED),
            "{v}"
        );
    }
}

#[tokio::test]
async fn chat_completions_bad_thinking_value_on_overflow_route_returns_400() {
    // The thinking check comes before the overflow branch: with a request that is also wrong
    // for the overflow route, the thinking message wins.
    let msg = gate_400(json!({
        "overflow": "bogus",
        "history_summary": "earlier",
        "think": "no",
    }))
    .await;
    assert!(msg.contains("think must be true or false"), "{msg}");
    if let Some(state) = state_for(TINY) {
        for overflow in ["compress", "drop", "error", "bogus"] {
            let resp = chat(
                &state,
                json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "overflow": overflow,
                    "reasoning_effort": "minimal",
                }),
            )
            .await;
            let (status, _, bytes) = parts(resp).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{overflow}");
            let v: Value = serde_json::from_slice(&bytes).unwrap();
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(
                msg.contains("reasoning_effort must be"),
                "{overflow}: {msg}"
            );
        }
    }
}

// ── What reaches the chat template (GGUF metadata only; skip when absent) ────────────────

fn tokenizer(name: &str) -> Option<Tokenizer> {
    let p = crate::test_common::test_model(name)?;
    let g = gguf::GgufModel::load(p).unwrap();
    Some(Tokenizer::from_gguf(&g).unwrap())
}

fn msg(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.into(),
        content: Some(content.into()),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }
}

fn msgs() -> Vec<ChatMessage> {
    vec![msg("system", "S"), msg("user", "U")]
}

/// The reply prompt for `thinking`, as the chat routes render it.
fn reply(tok: &Tokenizer, thinking: Thinking) -> RenderedPrompt {
    messages_to_prompt_with(
        tok,
        &msgs(),
        &[],
        &ToolMode::None,
        thinking.enable_thinking(),
    )
    .unwrap()
    .0
}

/// Whether generation would start inside an open think block.
fn starts_inside(tok: &Tokenizer, ids: &[u32]) -> bool {
    ThinkTracker::with_ids(tok.token_id("<think>"), tok.token_id("</think>"), ids).starts_inside()
}

#[test]
fn reply_think_off_uses_templates_think_off_cue() {
    for (name, cue) in [
        (NEMOTRON, NEMOTRON_OFF),
        (QWEN3_SMALL, QWEN3_OFF),
        (QWEN3_4B, QWEN3_OFF),
    ] {
        let Some(tok) = tokenizer(name) else {
            eprintln!("skip: {name} not available for this check");
            continue;
        };
        let p = reply(&tok, Thinking::Off);
        assert!(p.text().ends_with(cue), "{name}: {:?}", p.text());
        let ids = p.encode(&tok, true).unwrap();
        assert!(!starts_inside(&tok, &ids), "{name}");
        // The template's own cue already closes thinking: nothing is added.
        let extra = routes::think_off_extra(&tok, &p, Thinking::Off).unwrap();
        assert!(extra.is_empty(), "{name}: {extra:?}");
    }
}

#[test]
fn reply_default_and_on_match_todays_prompt_ids() {
    for name in [NEMOTRON, QWEN3_SMALL, QWEN3_4B, LLAMA, TINY] {
        let Some(tok) = tokenizer(name) else {
            eprintln!("skip: {name} not available for this check");
            continue;
        };
        let (today, _) = messages_to_prompt(&tok, &msgs(), &[], &ToolMode::None).unwrap();
        let today_ids = today.encode(&tok, true).unwrap();
        for thinking in [Thinking::Unset, Thinking::On] {
            let p = reply(&tok, thinking);
            assert_eq!(p.text(), today.text(), "{name} {thinking:?}");
            assert_eq!(
                p.encode(&tok, true).unwrap(),
                today_ids,
                "{name} {thinking:?}"
            );
            let extra = routes::think_off_extra(&tok, &p, thinking).unwrap();
            assert!(extra.is_empty(), "{name} {thinking:?}");
        }
        // Nemotron's template opens thinking when nothing is said (the reason for this switch).
        if name == NEMOTRON {
            assert!(starts_inside(&tok, &today_ids), "{name}");
        }
    }
}

#[test]
fn reply_think_off_byte_identical_on_non_thinking_templates() {
    for name in [LLAMA, TINY] {
        let Some(tok) = tokenizer(name) else {
            eprintln!("skip: {name} not available for this check");
            continue;
        };
        let (unset, off) = (reply(&tok, Thinking::Unset), reply(&tok, Thinking::Off));
        assert_eq!(off.text(), unset.text(), "{name}");
        assert_eq!(
            off.encode(&tok, true).unwrap(),
            unset.encode(&tok, true).unwrap(),
            "{name}"
        );
        // No think tokens in the vocabulary, so the closing-tag fallback never applies.
        assert!(
            routes::think_off_extra(&tok, &off, Thinking::Off)
                .unwrap()
                .is_empty(),
            "{name}"
        );
    }
}

#[test]
fn reply_think_off_prefill_only_when_prompt_still_opens_think() {
    // A model with <think> tokens, wearing synthetic templates.
    let Some(mut tok) = tokenizer(QWEN3_SMALL).or_else(|| tokenizer(NEMOTRON)) else {
        eprintln!("skip: reply_think_off_prefill_only_when_prompt_still_opens_think needs {QWEN3_SMALL} or {NEMOTRON}");
        return;
    };
    let turns =
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";
    // Ignores the flag and ends inside an open <think>.
    let opens = format!(
        "{turns}{{% if add_generation_prompt %}}<|im_start|>assistant\n<think>\n{{% endif %}}"
    );
    // Ignores the flag and closes the block itself.
    let closes = format!(
        "{turns}{{% if add_generation_prompt %}}<|im_start|>assistant\n<think>\n\n</think>\n\n{{% endif %}}"
    );
    // Reads the flag like Qwen3: closes the block only when it is false.
    let reads = format!(
        "{turns}{{% if add_generation_prompt %}}<|im_start|>assistant\n{{% if enable_thinking is defined and enable_thinking is false %}}<think>\n\n</think>\n\n{{% else %}}<think>\n{{% endif %}}{{% endif %}}"
    );

    tok.chat_template = Some(opens);
    let p = reply(&tok, Thinking::Off);
    let ids = p.encode(&tok, true).unwrap();
    assert!(
        starts_inside(&tok, &ids),
        "the synthetic prompt must open thinking"
    );
    let extra = routes::think_off_extra(&tok, &p, Thinking::Off).unwrap();
    let close = tok.token_id("</think>").unwrap();
    assert!(extra.contains(&close), "{extra:?}");
    let mut full = ids.clone();
    full.extend_from_slice(&extra);
    assert!(!starts_inside(&tok, &full));
    // The same prefill the summarizer uses.
    let want = tok
        .encode_segments(&[Segment::Template("\n</think>\n\n")], false)
        .unwrap();
    assert_eq!(extra, want);
    // Only a request that turned thinking off gets it.
    for thinking in [Thinking::Unset, Thinking::On] {
        let p = reply(&tok, thinking);
        assert!(routes::think_off_extra(&tok, &p, thinking)
            .unwrap()
            .is_empty());
    }

    tok.chat_template = Some(closes);
    let p = reply(&tok, Thinking::Off);
    assert!(routes::think_off_extra(&tok, &p, Thinking::Off)
        .unwrap()
        .is_empty());

    tok.chat_template = Some(reads);
    let p = reply(&tok, Thinking::Off);
    assert!(routes::think_off_extra(&tok, &p, Thinking::Off)
        .unwrap()
        .is_empty());
    let on = reply(&tok, Thinking::On);
    let on_ids = on.encode(&tok, true).unwrap();
    assert!(
        starts_inside(&tok, &on_ids),
        "explicit on leaves the template's open think"
    );
}

#[test]
fn caller_keys_never_reach_the_template_render() {
    // End to end: a request's `chat_template_kwargs` becomes the three-state
    // setting, and the only variable that setting adds to the template context is
    // `enable_thinking` (and only when off). Nothing else a caller names is defined there.
    let Some(mut tok) = tokenizer(QWEN3_SMALL)
        .or_else(|| tokenizer(NEMOTRON))
        .or_else(|| tokenizer(TINY))
    else {
        eprintln!("skip: caller_keys_never_reach_the_template_render needs {QWEN3_SMALL}, {NEMOTRON} or {TINY}");
        return;
    };
    tok.chat_template = Some(
        // 1/0 rather than printing the boolean: the template engine prints Python-style
        // `True`/`False`.
        concat!(
            "{% if enable_thinking is defined %}1{% else %}0{% endif %}|",
            "{% if foo is defined %}1{% else %}0{% endif %}|",
            "{% if extra_body is defined %}1{% else %}0{% endif %}|",
            "{% if chat_template_kwargs is defined %}1{% else %}0{% endif %}|",
            "{% if think is defined %}1{% else %}0{% endif %}|",
            "{% if reasoning_effort is defined %}1{% else %}0{% endif %}|",
            "{{ messages | length }}"
        )
        .into(),
    );
    let mut off = request(json!({"chat_template_kwargs": {"enable_thinking": false}}));
    thinking::resolve(&mut off).unwrap();
    let p = reply(&tok, off.thinking);
    assert_eq!(p.text(), "1|0|0|0|0|0|2");
    let mut unset = request(json!({"foo": 1, "extra_body": {"x": 1}}));
    thinking::resolve(&mut unset).unwrap();
    let p = reply(&tok, unset.thinking);
    assert_eq!(p.text(), "0|0|0|0|0|0|2");
    // And a request that tries to add a key is refused before any rendering.
    let e = err(json!({"chat_template_kwargs": {"enable_thinking": false, "foo": 1}}));
    assert!(e.contains("only supports"), "{e}");
}

// ── End to end (needs Nemotron 3 Nano 4B; skips without it) ──────────────────────────────

fn sse_events(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str(d).ok())
        .collect()
}

/// (thinking tokens, reply text) of a request, streamed or not.
async fn run_one(state: &Arc<AppState>, stream: bool, extra: Value) -> (u64, String) {
    let mut body = json!({
        "messages": [{"role": "user", "content": "What is 17 * 24?"}],
        "max_tokens": 48,
        "temperature": 0,
        "seed": 1,
        "stream": stream,
    });
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    let (status, _, bytes) = parts(chat(state, body).await).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    if !stream {
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        let text = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
        return (v["tokens"]["thinking"].as_u64().unwrap(), text.to_owned());
    }
    let events = sse_events(&String::from_utf8(bytes).unwrap());
    let text: String = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    let last = events
        .iter()
        .rev()
        .find(|e| e.get("tokens").is_some())
        .unwrap();
    (last["tokens"]["thinking"].as_u64().unwrap(), text)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nemotron_think_false_reply_has_no_thinking_stream_and_nonstream() {
    let Some(state) = state_for(NEMOTRON) else {
        eprintln!("skip: nemotron_think_false_reply_has_no_thinking_stream_and_nonstream needs {NEMOTRON}");
        return;
    };
    for stream in [false, true] {
        // Nothing said: Nemotron's template opens thinking, so the reply is all thinking.
        let (thinking, _) = run_one(&state, stream, json!({})).await;
        assert!(thinking > 0, "stream={stream}: baseline should think");
        for extra in [
            json!({"think": false}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"reasoning_effort": "none"}),
        ] {
            let (thinking, text) = run_one(&state, stream, extra.clone()).await;
            assert_eq!(thinking, 0, "stream={stream} {extra}");
            assert!(
                !text.contains("</think>"),
                "stream={stream} {extra}: {text}"
            );
        }
    }
}
