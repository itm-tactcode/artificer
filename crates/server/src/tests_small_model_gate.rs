//! 0.2 Item T: the small-model compress gate (Q5) on synthetic GGUFs (`gguf::synth`, no model
//! files, so these run in every CI job). Under 1B parameters the default overflow is drop,
//! compress is a 400 (request) or a startup error (`--overflow compress`) unless overridden, and
//! `/health` reports the parameter count, the gate and the chat template source.

use std::sync::Arc;

use artificer_core::ModelHandle;
use artificer_runtime::{BackendKind, BackendStatus, Engine, EngineLoadOptions};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use gguf::synth::SynthModel;
use gguf::GgufModel;
use serde_json::{json, Value};

use crate::compress::{
    allow_small_model_compress_from, below_compress_gate, Overflow, SMALL_MODEL_PARAMS,
};
use crate::metrics::ServerMetrics;
use crate::routes::{self, AppState, ChatControl, ServeSettings};

const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

fn cuda() -> BackendStatus {
    BackendStatus {
        requested: BackendKind::Cuda,
        active: BackendKind::Cuda,
        device: None,
        fallback_reason: None,
    }
}

/// A tiny synthetic model with an 8,192-token context (so the 4,096 compress floor is not
/// what decides), and its engine on the CPU.
fn tiny_engine(template: Option<&str>) -> (SynthModel, Engine) {
    let spec = SynthModel {
        context_length: 8192,
        chat_template: template.map(str::to_owned),
        special_tokens: vec!["<|im_start|>".into(), "<|im_end|>".into()],
        byte_fallback: true,
        vocab_size: 400,
        ..SynthModel::tiny()
    };
    let handle =
        ModelHandle::from_gguf(GgufModel::from_bytes(spec.build().unwrap()).unwrap()).unwrap();
    let opts = EngineLoadOptions {
        auto_context: false,
        max_context: 8192,
        backend: BackendKind::Cpu,
        ..EngineLoadOptions::default()
    };
    (spec, Engine::from_handle_with(handle, opts).unwrap())
}

fn state(engine: Engine, serve: ServeSettings) -> Arc<AppState> {
    let control = ChatControl::for_engine(&engine);
    control.configure(serve);
    Arc::new(AppState {
        control,
        backend: tokio::sync::RwLock::new(engine.backend_status().clone()),
        engine: tokio::sync::Mutex::new(engine),
        model_id: tokio::sync::RwLock::new("gate-test".into()),
        load_opts: EngineLoadOptions::default(),
        limits: crate::RequestLimits::default(),
        metrics: ServerMetrics::default(),
    })
}

async fn body(resp: Response) -> (StatusCode, String) {
    let code = resp.status();
    let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (code, String::from_utf8(b.to_vec()).unwrap())
}

#[test]
fn gate_threshold_is_exactly_one_billion() {
    assert_eq!(SMALL_MODEL_PARAMS, 1_000_000_000);
    assert!(below_compress_gate(135_000_000));
    assert!(below_compress_gate(999_999_999));
    assert!(!below_compress_gate(1_000_000_000));
    assert!(!below_compress_gate(1_100_048_384));
    // Unknown (0) is never gated.
    assert!(!below_compress_gate(0));
}

#[test]
fn override_env_values() {
    for on in ["1", "true", "ON", " on "] {
        assert!(allow_small_model_compress_from(Some(on)), "{on}");
    }
    for off in [None, Some(""), Some("0"), Some("false"), Some("yes")] {
        assert!(!allow_small_model_compress_from(off), "{off:?}");
    }
}

#[test]
fn default_control_is_never_gated() {
    let c = ChatControl::default();
    assert_eq!(c.n_params(), 0);
    assert!(!c.compress_gated());
    assert!(c.small_model_refusal().is_none());
}

#[test]
fn tiny_model_defaults_to_drop_even_where_compress_is_the_default() {
    let (spec, engine) = tiny_engine(None);
    let c = ChatControl::for_engine(&engine);
    assert_eq!(c.n_params(), spec.param_count());
    assert!(c.n_ctx() >= crate::compress::MIN_COMPRESS_CTX);
    assert!(c.compress_gated());
    // CUDA with a big enough context would compress; the gate makes it drop.
    assert_eq!(
        routes::default_overflow(&cuda(), c.n_ctx()),
        Overflow::Compress
    );
    assert_eq!(c.overflow_for(None, &cuda()), Overflow::Drop);
    // A --overflow compress flag (after a swap to a small model) resolves to drop too.
    c.configure(ServeSettings {
        overflow: Some(Overflow::Compress),
        ..ServeSettings::default()
    });
    assert_eq!(c.overflow_for(None, &cuda()), Overflow::Drop);
    // Other modes are untouched.
    assert_eq!(
        c.overflow_for(Some(Overflow::Error), &cuda()),
        Overflow::Error
    );
    assert!(c
        .small_model_refusal()
        .unwrap()
        .contains("--allow-small-model-compress"));
    // The override restores compress.
    c.set_allow_small_compress(true);
    assert!(!c.compress_gated());
    assert_eq!(c.overflow_for(None, &cuda()), Overflow::Compress);
    assert_eq!(
        c.overflow_for(Some(Overflow::Compress), &cuda()),
        Overflow::Compress
    );
    assert!(c.small_model_refusal().is_none());
}

#[test]
fn models_at_or_over_one_billion_are_not_gated() {
    let (_, engine) = tiny_engine(None);
    let c = ChatControl::for_engine(&engine);
    c.set_param_count(SMALL_MODEL_PARAMS);
    assert!(!c.compress_gated());
    assert_eq!(c.overflow_for(None, &cuda()), Overflow::Compress);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_for_compress_on_a_tiny_model_is_a_400() {
    let (_, engine) = tiny_engine(Some(CHATML));
    let st = state(engine, ServeSettings::default());
    let ask = |mode: &str| -> crate::api_types::ChatCompletionRequest {
        serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hello"}],
            "overflow": mode,
            "max_tokens": 2,
        }))
        .unwrap()
    };
    let (code, b) =
        body(routes::chat_completions(State(Arc::clone(&st)), Json(ask("compress"))).await).await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{b}");
    assert!(b.contains("under 1B parameters"), "{b}");
    assert!(b.contains("--allow-small-model-compress"), "{b}");
    // Drop on the same model is served.
    let (code, b) =
        body(routes::chat_completions(State(Arc::clone(&st)), Json(ask("drop"))).await).await;
    assert_eq!(code, StatusCode::OK, "{b}");
    // With the override, compress is no longer refused by the gate.
    st.control.set_allow_small_compress(true);
    let (code, b) =
        body(routes::chat_completions(State(Arc::clone(&st)), Json(ask("compress"))).await).await;
    assert!(!b.contains("under 1B parameters"), "{code} {b}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_reports_params_gate_and_template_source() {
    let (spec, engine) = tiny_engine(Some(CHATML));
    let st = state(engine, ServeSettings::default());
    let (code, b) = body(routes::health(State(Arc::clone(&st))).await.into_response()).await;
    assert_eq!(code, StatusCode::OK);
    let v: Value = serde_json::from_str(&b).unwrap();
    let m = &v["model"];
    assert_eq!(m["n_params"], json!(spec.param_count()));
    assert_eq!(m["template_source"], "gguf");
    assert_eq!(m["compress_gate"]["min_params"], json!(1_000_000_000u64));
    assert_eq!(m["compress_gate"]["below"], true);
    assert_eq!(m["compress_gate"]["override"], false);
    assert_eq!(m["compress_gate"]["compress_allowed"], false);
    assert_eq!(m["compress_gate"]["default_overflow"], "drop");
    // The existing fields are unchanged.
    assert_eq!(v["status"], "ok");
    assert!(v["backend"]["active"].is_string());

    // No template in the file: the Vicuna fallback is reported.
    let (_, engine) = tiny_engine(None);
    let st = state(engine, ServeSettings::default());
    let (_, b) = body(routes::health(State(st)).await.into_response()).await;
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["model"]["template_source"], "vicuna_fallback");
}

#[test]
fn mcp_overflow_compress_flag_is_refused_on_a_tiny_model() {
    let (_, engine) = tiny_engine(None);
    let mut s = crate::McpState::from_engine(engine, "gate".into());
    let e = s
        .configure(crate::McpOptions {
            overflow: Some(Overflow::Compress),
            max_reply_tokens: None,
        })
        .unwrap_err();
    assert!(e.contains("under 1B parameters"), "{e}");
    s.configure(crate::McpOptions {
        overflow: Some(Overflow::Drop),
        max_reply_tokens: None,
    })
    .unwrap();
}
