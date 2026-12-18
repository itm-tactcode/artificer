//! HTTP route handlers (OpenAI chat + health/models).

use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use artificer_runtime::{
    BackendStatus, Engine, EngineLoadOptions, FinishReason, GenerateConfig, GenerateTimings,
    StreamEvent,
};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::stream;
use tokio::sync::{mpsc, Mutex};

use crate::api_types::*;
use crate::config::RequestLimits;
use crate::error::{err_response, err_response_code};
use crate::metrics::ServerMetrics;
use crate::prompt::{messages_to_prompt, messages_to_prompt_with, total_content_chars};
use crate::thinking::Thinking;
use crate::tools::{
    declared_names, parse_declared_tool_calls, request_catalog_bytes, resolve_tools,
    tool_call_span, tools_active, ToolMode,
};

mod overflow;

pub(crate) use overflow::{
    fit_to_room, mcp_messages, server_settings_for, TurnError, CONTEXT_LENGTH_EXCEEDED_TEXT,
};
#[cfg(test)]
pub(crate) use overflow::{parse_overflow, request_settings, think_off_extra};

pub struct AppState {
    pub engine: Mutex<Engine>,
    /// Id reported by `GET /v1/models` (first card). Updated after a successful load.
    pub model_id: tokio::sync::RwLock<String>,
    /// Load options from process start (context cap, KV type). Reused on swap.
    pub load_opts: EngineLoadOptions,
    /// Request caps. `serve` sets `max_tokens` to the resolved reply cap at startup
    /// (`--max-reply-tokens`, else n_ctx/2); an embedder building `AppState` directly keeps
    /// its own value, and [`AppState::max_reply_tokens`] is never above it.
    pub limits: RequestLimits,
    pub metrics: ServerMetrics,
    /// Active backend snapshot (updated on load/swap). Read by `/health` without
    /// taking the engine lock, so health stays responsive mid-generation.
    pub backend: tokio::sync::RwLock<BackendStatus>,
    /// In-flight cancel flag + per-model facts readable without the engine lock.
    pub control: ChatControl,
}

impl AppState {
    /// The reply cap a request's `max_tokens` is held to: [`ChatControl::max_reply_tokens`]
    /// (`--max-reply-tokens`, else n_ctx/2 of the loaded model), never above
    /// `limits.max_tokens` (`serve` overwrites it with the startup cap; see `limits`).
    pub fn max_reply_tokens(&self) -> usize {
        self.control
            .max_reply_tokens()
            .min(self.limits.max_tokens)
            .max(1)
    }
}

/// Cancellation registry for the (single, engine-serialized) in-flight generation,
/// plus per-model facts that `/v1/models` reads without waiting on the engine lock.
#[derive(Default)]
pub struct ChatControl {
    active: std::sync::Mutex<Option<(String, Arc<AtomicBool>)>>,
    /// The overflow request's skip flag (0.1.2): read only by the summary's stop check.
    skip: std::sync::Mutex<Option<(String, Arc<AtomicBool>)>>,
    /// Set once the server is shutting down (SIGTERM / SIGINT): every generation that
    /// registers from then on starts already cancelled, so a request queued behind the
    /// engine lock ends at once instead of generating while the server drains.
    shutting_down: AtomicBool,
    template_opens_think: AtomicBool,
    n_ctx: AtomicUsize,
    /// The serve flags for overflow and the reply cap (0.1.2), set once at startup.
    serve: std::sync::RwLock<ServeSettings>,
    /// Parameter count of the loaded model (sum of GGUF tensor elements; 0 = unknown).
    n_params: AtomicU64,
    /// `--allow-small-model-compress` / its env: compress allowed under the small-model gate.
    allow_small_compress: AtomicBool,
    /// How the loaded model's chat prompts are built ([`template_source_str`]; 0 = unknown).
    template_source: AtomicU8,
    /// The vision projector (`serve --mmproj`, 0.2.0) when one is loaded and fits the current
    /// model. Read by the chat handler for the body cap and the image intake.
    vision: std::sync::RwLock<Option<Arc<crate::vision::VisionState>>>,
}

/// The wire name of a chat template source (`/health` `model.template_source`).
pub fn template_source_str(s: Option<artificer_core::TemplateSource>) -> &'static str {
    match s {
        Some(artificer_core::TemplateSource::GgufJinja) => "gguf",
        Some(artificer_core::TemplateSource::VicunaFallback) => "vicuna_fallback",
        Some(artificer_core::TemplateSource::Raw) => "raw",
        None => "unknown",
    }
}

fn template_source_code(s: Option<artificer_core::TemplateSource>) -> u8 {
    match s {
        None => 0,
        Some(artificer_core::TemplateSource::GgufJinja) => 1,
        Some(artificer_core::TemplateSource::VicunaFallback) => 2,
        Some(artificer_core::TemplateSource::Raw) => 3,
    }
}

/// The template source a model's chat prompts get, probed with one user turn.
pub fn probe_template_source(
    tokenizer: &artificer_core::Tokenizer,
) -> Option<artificer_core::TemplateSource> {
    artificer_core::render_user_chat_prompt(tokenizer, "Hi")
        .ok()
        .map(|p| p.source())
}

/// `serve` / `mcp` flags that shape every chat (0.1.2): `None` means the default.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ServeSettings {
    /// `--overflow`.
    pub overflow: Option<crate::compress::Overflow>,
    /// `--max-reply-tokens`.
    pub max_reply_tokens: Option<usize>,
    /// `--compress-at` / `--summary-target` (each defaults on its own).
    pub compress: crate::compress::CompressSettings,
    /// `--compress-at` was passed (else `compress.compress_at` is the default).
    pub compress_at_set: bool,
    /// `--summary-target` was passed (else `compress.summary_target` is the default).
    pub summary_target_set: bool,
}

/// The mode a chat gets with no `overflow` field and no `--overflow`:
/// compress on the CUDA backend actually in use (not the one requested), drop on
/// CPU, and drop below [`crate::compress::MIN_COMPRESS_CTX`] even on CUDA.
pub fn default_overflow(backend: &BackendStatus, n_ctx: usize) -> crate::compress::Overflow {
    use crate::compress::Overflow;
    if backend.active == artificer_runtime::BackendKind::Cuda
        && n_ctx >= crate::compress::MIN_COMPRESS_CTX
    {
        Overflow::Compress
    } else {
        Overflow::Drop
    }
}

/// A chat's effective mode: its own `overflow` field, else `--overflow`, else
/// [`default_overflow`]. `--overflow compress` is refused at startup below
/// [`crate::compress::MIN_COMPRESS_CTX`]; after a swap to such a model
/// (`POST /v1/models/load`) the flag resolves to drop, as the default does there.
pub fn resolve_overflow(
    request: Option<crate::compress::Overflow>,
    flag: Option<crate::compress::Overflow>,
    backend: &BackendStatus,
    n_ctx: usize,
) -> crate::compress::Overflow {
    use crate::compress::{Overflow, MIN_COMPRESS_CTX};
    let flag = match flag {
        Some(Overflow::Compress) if n_ctx < MIN_COMPRESS_CTX => Some(Overflow::Drop),
        f => f,
    };
    request
        .or(flag)
        .unwrap_or_else(|| default_overflow(backend, n_ctx))
}

/// Smallest `--max-reply-tokens`.
pub const MIN_REPLY_TOKENS: usize = 16;

/// The reply cap for `n_ctx`: `--max-reply-tokens`, else `floor(n_ctx / 2)`. A flag over
/// half of a later model's context (after `POST /v1/models/load`) is held to that half.
pub fn reply_cap(flag: Option<usize>, n_ctx: usize) -> usize {
    let half = n_ctx / 2;
    flag.map_or(half, |n| n.min(half)).max(1)
}

/// Check the serve flags against the context the model actually got (after auto-ctx) and
/// the backend in use: `--overflow compress` needs n_ctx of at least 4,096
/// `--max-reply-tokens` must be in `16..=n_ctx/2`, and `--compress-at` / `--summary-target`
/// must pass the rev2 §2.2 rules. The trigger settings are checked only when they are used
/// (not under `error`) and were passed or the mode is compress; an unpassed `--compress-at`
/// is the default held to `n_ctx - 256` ([`crate::compress::CompressSettings::clamped`]), so
/// no flag means no trigger error on a small context. The error is one line.
pub fn check_serve_settings(
    s: &ServeSettings,
    backend: &BackendStatus,
    n_ctx: usize,
) -> std::result::Result<(), String> {
    use crate::compress::{Overflow, MIN_COMPRESS_CTX};
    if s.overflow == Some(Overflow::Compress) && n_ctx < MIN_COMPRESS_CTX {
        return Err(format!(
            "--overflow compress needs a context of at least 4,096 tokens (n_ctx={n_ctx}); \
             use --overflow drop or error, or a larger --ctx"
        ));
    }
    if let Some(n) = s.max_reply_tokens {
        let half = n_ctx / 2;
        if n < MIN_REPLY_TOKENS || n > half {
            return Err(format!(
                "--max-reply-tokens must be between {MIN_REPLY_TOKENS} and {half}, half the \
                 context (got {n}; n_ctx={n_ctx})"
            ));
        }
    }
    let mode = resolve_overflow(None, s.overflow, backend, n_ctx);
    let passed = s.compress_at_set || s.summary_target_set;
    if !passed && mode != Overflow::Compress {
        return Ok(());
    }
    let c = if s.compress_at_set {
        s.compress
    } else {
        s.compress.clamped(n_ctx)
    };
    // Passed flags are checked as compress whenever compress can run here, whatever the
    // server's mode: a request can pick compress with its own field.
    let as_mode = if passed { Overflow::Compress } else { mode };
    c.validate_for(as_mode, n_ctx)
        .map_err(|e| flag_error(&e, s.compress_at_set, s.summary_target_set))
}

/// A settings error as a startup line: the field it starts with becomes its flag when that
/// flag was passed, else "the default …" (never name a flag the user didn't give).
/// A passed `--compress-at` is also named at the end of the no-loop rule.
fn flag_error(e: &str, compress_at_set: bool, summary_target_set: bool) -> String {
    let mut out = e.to_owned();
    for (field, flag, set) in [
        ("compress_at", "--compress-at", compress_at_set),
        ("summary_target", "--summary-target", summary_target_set),
    ] {
        if let Some(rest) = e.strip_prefix(field) {
            out = if set {
                format!("{flag}{rest}")
            } else {
                format!("the default {field}{rest}")
            };
            break;
        }
    }
    if compress_at_set {
        out = out.replacen("under compress_at", "under --compress-at", 1);
    }
    out
}

impl ChatControl {
    pub fn for_engine(engine: &Engine) -> Self {
        let c = Self::default();
        c.set_model(engine);
        c
    }

    /// Refresh per-model facts (call after load / swap).
    pub fn set_model(&self, engine: &Engine) {
        let opens = artificer_runtime::template_opens_think(&engine.model().tokenizer);
        self.template_opens_think.store(opens, Ordering::SeqCst);
        self.n_ctx
            .store(engine.model().config.n_ctx as usize, Ordering::SeqCst);
        self.set_param_count(engine.model().n_params());
        let source = probe_template_source(&engine.model().tokenizer);
        self.template_source
            .store(template_source_code(source), Ordering::SeqCst);
    }

    /// The loaded vision projector, if any.
    pub fn vision(&self) -> Option<Arc<crate::vision::VisionState>> {
        self.vision
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Install or remove the vision projector.
    pub fn set_vision(&self, v: Option<Arc<crate::vision::VisionState>>) {
        *self.vision.write().unwrap_or_else(|e| e.into_inner()) = v;
    }

    /// Parameter count of the loaded model (0 = unknown, never gated).
    pub fn n_params(&self) -> u64 {
        self.n_params.load(Ordering::SeqCst)
    }

    pub(crate) fn set_param_count(&self, n: u64) {
        self.n_params.store(n, Ordering::SeqCst);
    }

    /// Allow compress under the small-model gate (`--allow-small-model-compress`).
    pub fn set_allow_small_compress(&self, on: bool) {
        self.allow_small_compress.store(on, Ordering::SeqCst);
    }

    pub fn allow_small_compress(&self) -> bool {
        self.allow_small_compress.load(Ordering::SeqCst)
    }

    /// The loaded model is under [`crate::compress::SMALL_MODEL_PARAMS`] and no override is set:
    /// the default is drop and compress is refused.
    pub fn compress_gated(&self) -> bool {
        crate::compress::below_compress_gate(self.n_params()) && !self.allow_small_compress()
    }

    /// The 400 for a chat that asks for compress on a gated model; `None` when compress may run.
    pub fn small_model_refusal(&self) -> Option<String> {
        self.compress_gated()
            .then(|| crate::compress::small_model_compress_error(self.n_params()))
    }

    /// The loaded model's chat template source (`gguf`, `vicuna_fallback`, `raw`, `unknown`).
    pub fn template_source(&self) -> &'static str {
        use artificer_core::TemplateSource as T;
        template_source_str(match self.template_source.load(Ordering::SeqCst) {
            1 => Some(T::GgufJinja),
            2 => Some(T::VicunaFallback),
            3 => Some(T::Raw),
            _ => None,
        })
    }

    /// Context length of the loaded model (for `/v1/models`).
    pub fn n_ctx(&self) -> usize {
        self.n_ctx.load(Ordering::SeqCst)
    }

    /// Store the serve flags (startup, after [`check_serve_settings`]).
    pub fn configure(&self, s: ServeSettings) {
        *self.serve.write().unwrap_or_else(|e| e.into_inner()) = s;
    }

    pub fn serve_settings(&self) -> ServeSettings {
        *self.serve.read().unwrap_or_else(|e| e.into_inner())
    }

    /// The server's trigger settings for the loaded model: the flags (or defaults) with the
    /// trigger held to `n_ctx - 256` ([`crate::compress::CompressSettings::clamped`]).
    pub fn compress_settings(&self) -> crate::compress::CompressSettings {
        self.serve_settings().compress.clamped(self.n_ctx())
    }

    /// The reply cap for the loaded model ([`reply_cap`]).
    pub fn max_reply_tokens(&self) -> usize {
        reply_cap(self.serve_settings().max_reply_tokens, self.n_ctx())
    }

    /// The mode for a chat with this `request` field on `backend` ([`resolve_overflow`]).
    pub fn overflow_for(
        &self,
        request: Option<crate::compress::Overflow>,
        backend: &BackendStatus,
    ) -> crate::compress::Overflow {
        let mode = resolve_overflow(
            request,
            self.serve_settings().overflow,
            backend,
            self.n_ctx(),
        );
        // The small-model gate: a gated model never compresses (an explicit request for it is
        // refused with a 400 before it gets here; the default and the flag become drop).
        if mode == crate::compress::Overflow::Compress && self.compress_gated() {
            crate::compress::Overflow::Drop
        } else {
            mode
        }
    }

    pub fn template_opens_think(&self) -> bool {
        self.template_opens_think.load(Ordering::SeqCst)
    }

    /// Register `cancel` as the in-flight generation `id` until the guard drops.
    pub(crate) fn begin(&self, id: &str, cancel: Arc<AtomicBool>) -> ActiveGuard<'_> {
        *self.active.lock().unwrap_or_else(|e| e.into_inner()) =
            Some((id.to_owned(), Arc::clone(&cancel)));
        // Pairs with begin_shutdown: either it sees this registration and cancels it, or
        // this sees the shutdown flag and cancels here.
        if self.shutting_down.load(Ordering::SeqCst) {
            cancel.store(true, Ordering::SeqCst);
        }
        ActiveGuard {
            control: self,
            id: id.to_owned(),
        }
    }

    /// [`Self::begin`] for an overflow request, which also takes a Skip (`skip`).
    fn begin_overflow(
        &self,
        id: &str,
        cancel: Arc<AtomicBool>,
        skip: Arc<AtomicBool>,
    ) -> ActiveGuard<'_> {
        *self.skip.lock().unwrap_or_else(|e| e.into_inner()) = Some((id.to_owned(), skip));
        self.begin(id, cancel)
    }

    /// The summary phase of request `id` is over: from here `/v1/chat/skip` answers
    /// `skipped: false` (the Stop registration stays for the reply).
    fn end_skip(&self, id: &str) {
        let mut skip = self.skip.lock().unwrap_or_else(|e| e.into_inner());
        if skip.as_ref().is_some_and(|(cur, _)| cur == id) {
            *skip = None;
        }
    }

    /// Skip compressing for the in-flight overflow request (only if its id matches, when
    /// given). Sets the skip flag only, never the cancel flag: the reply ignores it.
    pub fn skip(&self, id: Option<&str>) -> Option<String> {
        let skip = self.skip.lock().unwrap_or_else(|e| e.into_inner());
        match skip.as_ref() {
            Some((cur, flag)) if id.is_none_or(|want| want == cur) => {
                flag.store(true, Ordering::SeqCst);
                Some(cur.clone())
            }
            _ => None,
        }
    }

    /// The server is shutting down: cancel the in-flight generation and start every later one
    /// already cancelled. Each ends as a user stop (a final chunk or body with
    /// `finish_reason: "user"`), the same as `POST /v1/chat/cancel`. Returns the id of the
    /// generation that was running, if any.
    pub fn begin_shutdown(&self) -> Option<String> {
        self.shutting_down.store(true, Ordering::SeqCst);
        self.cancel(None)
    }

    /// Cancel the in-flight generation (only if its id matches, when given).
    pub fn cancel(&self, id: Option<&str>) -> Option<String> {
        let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        match active.as_ref() {
            Some((cur, flag)) if id.is_none_or(|want| want == cur) => {
                flag.store(true, Ordering::SeqCst);
                Some(cur.clone())
            }
            _ => None,
        }
    }
}

pub(crate) struct ActiveGuard<'a> {
    control: &'a ChatControl,
    id: String,
}

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        let mut active = self
            .control
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if active.as_ref().is_some_and(|(cur, _)| *cur == self.id) {
            *active = None;
        }
        drop(active);
        let mut skip = self.control.skip.lock().unwrap_or_else(|e| e.into_inner());
        if skip.as_ref().is_some_and(|(cur, _)| *cur == self.id) {
            *skip = None;
        }
    }
}

/// Sets the flag when dropped: a non-streaming handler future that is dropped
/// (client hung up) cancels its blocking generation within one token, or within one
/// prefill chunk while the prompt is still being prefilled.
pub(crate) struct CancelOnDrop(pub(crate) Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// `backend` object on `GET /health` (additive). `active` is `cuda` or `cpu`;
/// `device` is the CUDA device name; `fallback_reason` is set only when CUDA was
/// requested and the server is running on CPU instead.
pub(crate) fn backend_json(st: &BackendStatus) -> serde_json::Value {
    serde_json::json!({
        "requested": st.requested.as_str(),
        "active": st.active.as_str(),
        "device": st.device,
        "fallback_reason": st.fallback_reason,
    })
}

/// Additive `timings` object on the final stream chunk and non-stream response.
/// OpenAI clients ignore unknown top-level keys.
pub(crate) fn timings_json(t: &GenerateTimings) -> serde_json::Value {
    serde_json::json!({
        "prefill_tokens": t.prefill_tokens,
        "prefill_ms": round3(t.prefill_ms),
        "decode_tokens": t.decode_tokens,
        "decode_ms": round3(t.decode_ms),
        "prefill_tok_s": t.prefill_tok_s().map(round3),
        "decode_tok_s": t.decode_tok_s().map(round3),
    })
}

/// [`timings_json`] plus `reused_prompt_tokens`: leading prompt positions kept from the
/// previous turn's KV cache (0 = cold prefill; `prefill_tokens` counts only the rest).
pub(crate) fn timings_json_with_reuse(t: &GenerateTimings, reused: usize) -> serde_json::Value {
    let mut j = timings_json(t);
    if let Some(o) = j.as_object_mut() {
        o.insert(
            "reused_prompt_tokens".to_owned(),
            serde_json::Value::from(reused),
        );
    }
    j
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

enum StreamMsg {
    Role,
    /// Plain content delta.
    Delta(String),
    /// Full tool_calls payload (emitted once when tools parsed).
    ToolCalls(Vec<ToolCall>),
    /// Final chunk: outcome + server-side counts (the UI never counts itself).
    /// `choice_reason` is the OpenAI `choices[0].finish_reason` (`None` on error).
    Finish {
        choice_reason: Option<&'static str>,
        usage: Option<Usage>,
        timings: Option<serde_json::Value>,
        outcome: Outcome,
    },
    DoneMarker,
    /// Artificer extension chunk (overflow handling): an empty delta plus these
    /// top-level fields (`artificer_status`, `artificer_compressed`).
    Ext(serde_json::Map<String, serde_json::Value>),
    /// [`StreamMsg::Finish`] plus extra top-level fields (`trimmed_messages`, …).
    FinishWith {
        choice_reason: Option<&'static str>,
        usage: Option<Usage>,
        timings: Option<serde_json::Value>,
        outcome: Outcome,
        extra: serde_json::Map<String, serde_json::Value>,
    },
}

pub async fn health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let backend = state.backend.read().await.clone();
    Json(serde_json::json!({
        "status": "ok",
        "metrics": state.metrics.snapshot(),
        "backend": backend_json(&backend),
        "model": model_json(&state.control, &backend),
    }))
}

/// `model` object on `GET /health` (additive, 0.2): the parameter count, the chat template
/// source, and the small-model compress gate (`below` the threshold, the `override` flag, whether
/// compress is allowed, and the overflow mode a chat without `overflow` gets).
pub fn model_json(control: &ChatControl, backend: &BackendStatus) -> serde_json::Value {
    let n_params = control.n_params();
    let mut j = serde_json::json!({
        "n_params": n_params,
        "template_source": control.template_source(),
        "compress_gate": {
            "min_params": crate::compress::SMALL_MODEL_PARAMS,
            "below": crate::compress::below_compress_gate(n_params),
            "override": control.allow_small_compress(),
            "compress_allowed": !control.compress_gated(),
            "default_overflow": control.overflow_for(None, backend).as_str(),
        },
    });
    // Additive (0.2.0): only while a vision projector is loaded; never a path.
    if let (Some(v), Some(obj)) = (control.vision(), j.as_object_mut()) {
        obj.insert("vision".into(), v.card());
    }
    j
}

/// After `POST /v1/models/load`: the serve flags were checked against the startup model,
/// so say when the new context changes what they do. The reply cap already
/// follows the new n_ctx ([`reply_cap`]); the trigger is held to `n_ctx - 256`
/// ([`ChatControl::compress_settings`]) and `--overflow compress` resolves to drop below
/// 4,096 ([`resolve_overflow`]).
fn note_swap_settings(control: &ChatControl, backend: &BackendStatus) {
    let n_ctx = control.n_ctx();
    let serve = control.serve_settings();
    let used = control.compress_settings();
    if used != serve.compress {
        tracing::warn!(
            "compress_at {:.2} would leave under {} tokens for the reply at n_ctx={n_ctx}; \
             using {:.3}",
            serve.compress.compress_at,
            crate::compress::REPLY_RESERVE,
            used.compress_at
        );
    }
    if serve.overflow == Some(crate::compress::Overflow::Compress)
        && n_ctx < crate::compress::MIN_COMPRESS_CTX
    {
        tracing::warn!("--overflow compress needs a context of at least 4,096 tokens (n_ctx={n_ctx}); this model uses drop");
    }
    if serve.overflow == Some(crate::compress::Overflow::Compress) && control.compress_gated() {
        tracing::warn!(
            n_params = control.n_params(),
            "--overflow compress: this model is under 1B parameters, so it uses drop \
             (--allow-small-model-compress allows compress)"
        );
    }
    tracing::info!(
        "overflow: {}, max reply tokens: {}, compress_at: {:.2}",
        control.overflow_for(None, backend).as_str(),
        control.max_reply_tokens(),
        used.compress_at
    );
}

pub async fn list_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let id = state.model_id.read().await.clone();
    let backend = state.backend.read().await.clone();
    let n_ctx = state.control.n_ctx();
    let compress = state.control.compress_settings();
    Json(ModelList {
        object: "list",
        data: vec![ModelCard {
            id,
            object: "model",
            created: now_secs(),
            owned_by: "local",
            template_opens_think: state.control.template_opens_think(),
            n_ctx,
            overflow_modes: ["compress", "drop", "error"],
            backend: backend.active.as_str(),
            overflow: state.control.overflow_for(None, &backend).as_str(),
            max_reply_tokens: state.max_reply_tokens(),
            compress_at: compress.compress_at,
            compress_at_tokens: compress.trigger_tokens(n_ctx),
            summary_target: compress.summary_target,
            summary_target_tokens: compress.target_tokens(n_ctx, None),
            vision: state.control.vision().map(|v| v.card()),
        }],
    })
}

#[derive(serde::Deserialize)]
pub(crate) struct LoadModelRequest {
    path: String,
}

/// `POST /v1/models/load` — swap weights in-process.
///
/// Body: `{"path": "<absolute path>"}`. On success the running engine is replaced
/// and `GET /v1/models` reports the new id (file stem). The previous engine is
/// kept if the new file fails to load. The success body is `id`, `object` and
/// `backend`; it does not repeat the path.
pub async fn load_model(
    State(state): State<Arc<AppState>>,
    Json(req): Json<LoadModelRequest>,
) -> Response {
    let path = match checked_model_path(&req.path) {
        Ok(p) => p,
        Err(msg) => return err_response(StatusCode::BAD_REQUEST, msg),
    };

    let model_id = model_id_from_path(&path);
    let opts = state.load_opts.clone();
    let path_for_load = path.clone();

    // Hold the engine lock across the load so a completion cannot start on the
    // old weights and finish after the swap, and so only one swap runs at a time.
    let mut engine = state.engine.lock().await;
    tracing::info!("swapping model to {} (id={})", path.display(), model_id);
    let t0 = std::time::Instant::now();
    let loaded = tokio::task::spawn_blocking(move || Engine::load_with(&path_for_load, opts)).await;

    let new_engine = match loaded {
        Ok(Ok(engine)) => {
            if let Some(w) = engine.moe_warning() {
                tracing::warn!("{w}");
            }
            engine
        }
        // The full error (it can name the path or quote bytes of the file) goes only to the
        // local log; the client gets `public_load_error`.
        Ok(Err(e)) => {
            tracing::error!("model load failed (previous model kept): {e}");
            return err_response(StatusCode::INTERNAL_SERVER_ERROR, public_load_error(&e));
        }
        Err(e) => {
            tracing::error!("model load task failed (previous model kept): {e}");
            return err_response(StatusCode::INTERNAL_SERVER_ERROR, LOAD_FAILED_GENERIC);
        }
    };

    // The new engine starts with an empty token log; the old one's goes with it.
    let mut new_engine = new_engine;
    new_engine.set_prefix_reuse(artificer_runtime::prefix_reuse_from_env());
    let status = new_engine.backend_status().clone();
    state.control.set_model(&new_engine);
    // A loaded vision projector stays only if it fits the new model (same checks as at
    // startup); otherwise image requests get the no-projector 400 until a restart.
    if let Some(v) = state.control.vision() {
        let rebound = if new_engine.backend_kind() == artificer_runtime::BackendKind::Cpu {
            v.rebind(new_engine.model())
        } else {
            Err("image input needs the CPU backend".to_owned())
        };
        match rebound {
            Ok(v) => state.control.set_vision(Some(Arc::new(v))),
            Err(e) => {
                tracing::warn!("vision projector turned off for the new model: {e}");
                state.control.set_vision(None);
            }
        }
    }
    *engine = new_engine;
    *state.backend.write().await = status.clone();
    {
        let mut id = state.model_id.write().await;
        *id = model_id.clone();
    }
    drop(engine);
    note_swap_settings(&state.control, &status);

    tracing::info!(
        "model swap ready in {:.2}s (id={})",
        t0.elapsed().as_secs_f32(),
        model_id
    );

    Json(serde_json::json!({
        "id": model_id,
        "object": "model",
        "backend": backend_json(&status),
    }))
    .into_response()
}

/// `POST /v1/models/load` answer for a path that is missing, not a regular file, or not
/// `.gguf`: one message for all three, with no path, so the endpoint cannot probe the disk.
pub(crate) const LOAD_PATH_ERROR: &str = "model file not found or not a .gguf file";

/// `POST /v1/models/load` answer for any load failure that is not one of our own refusals
/// (GGUF parse and I/O errors quote paths and file bytes; those stay in the server log).
pub(crate) const LOAD_FAILED_GENERIC: &str =
    "This file couldn't be loaded. It may be damaged or not a supported GGUF model.";

/// Architecture names the engine's own refusals spell out (`Architecture::parse`), besides the
/// ones it can load.
const NAMED_REFUSED_ARCHES: [&str; 4] = ["deepseek2", "qwen3moe", "jamba", "falcon-h1"];

/// Validate the requested path: absolute, an existing regular file, `.gguf`. Canonical on success.
pub(crate) fn checked_model_path(raw: &str) -> std::result::Result<PathBuf, &'static str> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Err("path is required");
    }
    let requested = PathBuf::from(raw);
    if !requested.is_absolute() {
        return Err("path must be an absolute filesystem path");
    }
    let path = match requested.canonicalize() {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!("model load refused: {} ({e})", requested.display());
            return Err(LOAD_PATH_ERROR);
        }
    };
    if !path.is_file() || !is_gguf(&path) {
        tracing::warn!("model load refused: {} is not a .gguf file", path.display());
        return Err(LOAD_PATH_ERROR);
    }
    Ok(path)
}

/// An architecture name the engine knows (one it loads, or one its refusals name). Only these
/// are echoed: the name is `general.architecture` from the file.
fn known_arch(name: &str) -> bool {
    artificer_core::Architecture::parse(name).is_ok() || NAMED_REFUSED_ARCHES.contains(&name)
}

/// What a client sees for a failed load. Our own fixed refusals pass through (MoE gate, CUDA
/// gate, unsupported architecture — the name only when [`known_arch`]; an unsupported
/// BPE `tokenizer.ggml.pre` — echoed through [`echo_pre`]); everything else is
/// [`LOAD_FAILED_GENERIC`].
pub(crate) fn public_load_error(e: &artificer_runtime::RuntimeError) -> String {
    use artificer_core::CoreError;
    use artificer_runtime::RuntimeError;
    let refusal = match e {
        RuntimeError::Core(CoreError::UnsupportedArchitecture(what)) => {
            let name = what.split(' ').next().unwrap_or("");
            Some(if known_arch(name) {
                format!("unsupported architecture `{name}`")
            } else {
                "unsupported model architecture".to_owned()
            })
        }
        RuntimeError::Core(CoreError::UnsupportedPreTokenizer { pre }) => Some(format!(
            "unsupported tokenizer pre-tokenizer `{}`",
            echo_pre(pre)
        )),
        RuntimeError::Core(CoreError::Other(msg)) if is_moe_gate(msg) => Some(msg.clone()),
        RuntimeError::Core(CoreError::Backend(msg)) if is_cuda_gate(msg) => Some(msg.clone()),
        _ => None,
    };
    match refusal {
        Some(r) => format!("failed to load model: {r}"),
        None => LOAD_FAILED_GENERIC.to_owned(),
    }
}

/// A BPE vocabulary whose `tokenizer.ggml.pre` the engine does not implement: the one cause a
/// client can act on, so its value is echoed. It comes from the file, so it is cut to at most
/// [`PRE_ECHO_MAX_BYTES`] bytes of output (including the `...`) and escaped like every other
/// echoed caller string (`echo_safe`: control and invisible format characters become escapes).
fn echo_pre(pre: &str) -> String {
    // A value over the cap is clipped, and each character costs at least one output byte, so
    // the first cap + 1 characters decide it however long the file's string is.
    let pieces: Vec<String> = pre
        .chars()
        .take(PRE_ECHO_MAX_BYTES + 1)
        .map(|c| crate::tools::echo_safe(&c.to_string()))
        .collect();
    if pieces.iter().map(String::len).sum::<usize>() <= PRE_ECHO_MAX_BYTES {
        return pieces.concat();
    }
    let mut out = String::new();
    for piece in pieces {
        if out.len() + piece.len() > PRE_ECHO_MAX_BYTES - 3 {
            break;
        }
        out.push_str(&piece);
    }
    out.push_str("...");
    out
}

/// Most bytes of a file-supplied `tokenizer.ggml.pre` a load error echoes to a client.
pub(crate) const PRE_ECHO_MAX_BYTES: usize = 64;

/// The experimental-MoE gate (`artificer_core::config::moe_gate`) for a known architecture.
fn is_moe_gate(msg: &str) -> bool {
    let tail = format!(
        "` is an MoE model; MoE support is experimental: pass {} to load it",
        artificer_core::EXPERIMENTAL_MOE_FLAG
    );
    msg.strip_prefix('`')
        .and_then(|m| m.strip_suffix(tail.as_str()))
        .is_some_and(known_arch)
}

/// The CUDA scope refusal (`cuda_refusal_reason` in core `model.rs`) for a known architecture.
/// Everything after the name is fixed text.
fn is_cuda_gate(msg: &str) -> bool {
    msg.strip_prefix("the CUDA backend does not support `")
        .and_then(|m| m.split_once("` models yet: "))
        .is_some_and(|(arch, _)| known_arch(arch))
}

fn is_gguf(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
}

fn model_id_from_path(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "local-model".into())
}

/// The thinking fields' check, first thing in [`chat_completions`]: resolves them into
/// `req.thinking`, or answers 400 in the server's error shape. It runs before overflow
/// handling and before the stream split, so a bad value is a plain JSON 400 (never a stream
/// that starts and then fails) on every route.
pub(crate) fn thinking_gate(req: &mut ChatCompletionRequest) -> Option<Response> {
    crate::thinking::resolve(req)
        .err()
        .map(|msg| err_response(StatusCode::BAD_REQUEST, msg))
}

pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(mut req): Json<ChatCompletionRequest>,
) -> Response {
    if let Some(bad) = thinking_gate(&mut req) {
        return bad;
    }
    // Artificer overflow handling (compress / drop) runs only when asked for; without
    // these fields the request is served exactly as before.
    if req.overflow.is_some() || req.history_summary.is_some() || req.summary_budget.is_some() {
        return overflow::chat_completions(state, req).await;
    }
    if let Err(msg) = validate_request(&req, &state.limits) {
        return err_response(StatusCode::BAD_REQUEST, msg);
    }
    // No `overflow` field: the server's default mode applies over the trigger (0.1.2);
    // under it the request is served below exactly as before.
    let req = match overflow::route_default(&state, req).await {
        overflow::Routed::Done(resp) => return resp,
        overflow::Routed::Plain(req) => *req,
    };
    plain_chat_completions(state, req).await
}

/// `POST /v1/chat/completions` as routed: reads the body under the right cap, then hands a
/// parsed request to [`chat_completions`].
///
/// - **Body cap, on the stream.** The body is read chunk by chunk and refused with a 413 as soon
///   as it passes the cap (a `Content-Length` over the cap is refused before reading). The cap
///   is [`RequestLimits::max_body_bytes`] (1 MiB) unless a vision projector is loaded, when it
///   grows by room for the image payloads ([`crate::vision::VisionLimits::body_cap`]). Even then
///   a request without image parts must fit the text cap.
/// - **String contents** (every request before 0.2.0): parsed by axum's `Json` extractor on the
///   same bytes, so they behave exactly as before.
/// - **Content-part arrays**: [`crate::vision::intake`] checks the parts and images (400s carry
///   no input bytes) and turns the arrays into text with image slots.
pub async fn chat_completions_http(
    State(state): State<Arc<AppState>>,
    request: axum::extract::Request,
) -> Response {
    use axum::extract::FromRequest;
    let text_cap = state.limits.max_body_bytes;
    let vision = state.control.vision();
    let cap = vision
        .as_ref()
        .map_or(text_cap, |v| v.limits().body_cap(text_cap));
    let (parts, body) = request.into_parts();
    let bytes = if vision.is_some() && cap > text_cap {
        match read_body_vision(&parts.headers, body, text_cap, cap).await {
            Ok(b) => b,
            Err(resp) => return resp,
        }
    } else {
        match read_body_capped(&parts.headers, body, cap).await {
            Ok(b) => b,
            Err(resp) => return resp,
        }
    };
    // Over the text cap and nothing in the body can be an image part: 413 without parsing.
    if vision.is_some() && bytes.len() > text_cap && !may_be_image_request(&bytes) {
        return body_too_large(text_cap, true);
    }
    let value: Option<serde_json::Value> = serde_json::from_slice(&bytes).ok();
    let has_parts = value.as_ref().is_some_and(crate::vision::has_content_parts);
    if !has_parts {
        if bytes.len() > text_cap {
            return body_too_large(text_cap, true);
        }
        // N2 / V5-06: strip slot delimiters here too, as the content-part path does.
        let bytes = strip_string_path(&bytes).unwrap_or(bytes);
        let req = axum::extract::Request::from_parts(parts, axum::body::Body::from(bytes));
        return match Json::<ChatCompletionRequest>::from_request(req, &state).await {
            Ok(json) => chat_completions(State(state), json).await,
            Err(rejection) => rejection.into_response(),
        };
    }
    if !json_content_type(&parts.headers) {
        return err_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected request with Content-Type: application/json",
        );
    }
    let body_len = bytes.len();
    drop(bytes);
    let Some(mut value) = value else {
        return err_response(StatusCode::BAD_REQUEST, "request body is not valid JSON");
    };
    let images = match crate::vision::intake(&mut value, vision.as_ref()) {
        Ok(i) => i,
        Err(msg) => return err_response(StatusCode::BAD_REQUEST, msg),
    };
    if images.is_none() && body_len > text_cap {
        return body_too_large(text_cap, true);
    }
    let mut req: ChatCompletionRequest = match serde_json::from_value(value) {
        Ok(r) => r,
        Err(e) => {
            return err_response(
                StatusCode::BAD_REQUEST,
                format!("invalid chat request: {e}"),
            )
        }
    };
    if let Some(i) = images.as_ref().filter(|i| !i.is_empty()) {
        tracing::info!(
            images = i.len(),
            image_positions = i.positions(),
            body_bytes = body_len,
            "chat request with images"
        );
    }
    req.images = images.map(Arc::new);
    chat_completions(State(state), Json(req)).await
}

fn body_too_large(cap: usize, text_only: bool) -> Response {
    let mut msg = format!("request body is larger than the limit of {cap} bytes");
    if text_only {
        msg.push_str(" (a larger body is accepted only for a request with images while a vision projector is loaded)");
    }
    err_response(StatusCode::PAYLOAD_TOO_LARGE, msg)
}

/// `application/json` or `application/*+json`, as axum's `Json` extractor accepts.
fn json_content_type(headers: &axum::http::HeaderMap) -> bool {
    let Some(ct) = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    let essence = ct
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let Some(sub) = essence.strip_prefix("application/") else {
        return false;
    };
    sub == "json" || sub.ends_with("+json")
}

/// Read a request body, refusing it with a 413 once it passes `cap` bytes: a declared
/// `Content-Length` over the cap before reading, otherwise as soon as the streamed chunks pass
/// it (chunked bodies have no length to trust).
pub(crate) async fn read_body_capped(
    headers: &axum::http::HeaderMap,
    body: axum::body::Body,
    cap: usize,
) -> Result<Vec<u8>, Response> {
    use futures_util::StreamExt;
    let declared = headers
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok());
    if declared.is_some_and(|n| n > cap as u64) {
        return Err(body_too_large(cap, false));
    }
    let mut buf: Vec<u8> = Vec::new();
    let reserve = declared.map_or(0, |n| n as usize).min(cap);
    if buf.try_reserve_exact(reserve).is_err() {
        return Err(err_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "not enough memory to read the request",
        ));
    }
    let mut stream = body.into_data_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|_| {
            err_response(StatusCode::BAD_REQUEST, "failed to read the request body")
        })?;
        if buf.len().saturating_add(chunk.len()) > cap {
            return Err(body_too_large(cap, false));
        }
        if buf.try_reserve(chunk.len()).is_err() {
            return Err(err_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "not enough memory to read the request",
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

/// Read a chat body on a vision server (V5-03), entirely in memory (V2-06: request bytes
/// are never written to disk). The body is buffered up to the vision cap, but as soon as it
/// passes the text cap and nothing in it so far can be an image part (no image_url key, no
/// data:image/ URL, and no JSON escape, backslash plus u, that could spell the key
/// differently), it is refused with a 413 and the rest of the body is not read. A marker
/// split across two chunks is still found, through a small overlap window.
pub(crate) async fn read_body_vision(
    headers: &axum::http::HeaderMap,
    body: axum::body::Body,
    text_cap: usize,
    cap: usize,
) -> Result<Vec<u8>, Response> {
    use futures_util::StreamExt;
    let declared = headers
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok());
    if declared.is_some_and(|n| n > cap as u64) {
        return Err(body_too_large(cap, false));
    }
    let mut buf: Vec<u8> = Vec::new();
    let mut stream = body.into_data_stream();
    let mut may_have_image = false;
    // Bytes already scanned, minus the overlap kept for the next chunk.
    let mut scanned = 0usize;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|_| {
            err_response(StatusCode::BAD_REQUEST, "failed to read the request body")
        })?;
        if buf.len().saturating_add(chunk.len()) > cap {
            return Err(body_too_large(cap, false));
        }
        if buf.try_reserve(chunk.len()).is_err() {
            return Err(err_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "not enough memory to read the request",
            ));
        }
        buf.extend_from_slice(&chunk);
        if !may_have_image {
            let from = scanned.saturating_sub(IMAGE_SCAN_OVERLAP);
            may_have_image = may_be_image_request(&buf[from..]);
            scanned = buf.len();
        }
        if !may_have_image && buf.len() > text_cap {
            return Err(body_too_large(text_cap, true));
        }
    }
    Ok(buf)
}

/// Bytes kept from the end of the scanned body so a marker split across chunks is found.
const IMAGE_SCAN_OVERLAP: usize = 16;

/// The data: URL prefix of an inline image.
pub(crate) const IMAGE_DATA_MARKER: &[u8] = b"data:image/";

/// The JSON key of an image part.
pub(crate) const IMAGE_KEY_MARKER: &[u8] = b"\"image_url\"";

/// Whether a body could carry an image part: it contains the image_url key, or a JSON
/// escape (backslash followed by u) that could spell it differently.
pub(crate) fn may_be_image_request(bytes: &[u8]) -> bool {
    bytes
        .windows(IMAGE_KEY_MARKER.len())
        .any(|w| w == IMAGE_KEY_MARKER)
        || bytes
            .windows(IMAGE_DATA_MARKER.len())
            .any(|w| w == IMAGE_DATA_MARKER)
        || bytes.windows(2).any(|w| w[0] == b'\\' && w[1] == b'u')
}

/// Whether any string in v holds a character that JSON writes as an escape and that could
/// be U+FDD3 or U+FDD4.
fn may_hide_slot_chars(v: &serde_json::Value) -> bool {
    let odd = |s: &str| {
        s.chars().any(|c| {
            let u = c as u32;
            c == '\\' || !((0x20..0xFDD0).contains(&u) || (0xFDF0..0x10000).contains(&u))
        })
    };
    match v {
        serde_json::Value::String(s) => odd(s),
        serde_json::Value::Array(a) => a.iter().any(may_hide_slot_chars),
        serde_json::Value::Object(m) => m.iter().any(|(k, v)| odd(k) || may_hide_slot_chars(v)),
        _ => false,
    }
}

/// Strip the slot delimiter characters from a string-content request (N2 / V5-06), so the
/// string path and the content-part path treat them the same. Returns the re-serialized
/// body when something was stripped, else None (the original bytes are parsed as before).
pub(crate) fn strip_string_path(bytes: &[u8]) -> Option<Vec<u8>> {
    const OPEN: &[u8] = "\u{FDD3}".as_bytes();
    const CLOSE: &[u8] = "\u{FDD4}".as_bytes();
    let has = |n: &[u8]| bytes.windows(n.len()).any(|w| w == n);
    let raw = has(OPEN) || has(CLOSE);
    let escaped = bytes.windows(2).any(|w| w[0] == b'\\' && w[1] == b'u');
    if !raw && !escaped {
        return None;
    }
    let mut v: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    if !raw && !may_hide_slot_chars(&v) {
        return None;
    }
    let before = v.clone();
    crate::vision::strip_value(&mut v);
    if v == before {
        return None;
    }
    serde_json::to_vec(&v).ok()
}

/// The plain route (no overflow handling): a checked request the server default left
/// alone. Its own entry point so its streaming and non-stream error branches can be tested
/// directly.
pub(crate) async fn plain_chat_completions(
    state: Arc<AppState>,
    req: ChatCompletionRequest,
) -> Response {
    let (tools, tool_mode) = match resolve_tools(
        &req.tools,
        &req.tool_choice,
        &req.functions,
        &req.function_call,
    ) {
        Ok(x) => x,
        Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
    };

    let model_id = match req.model.clone() {
        Some(m) => m,
        None => state.model_id.read().await.clone(),
    };
    let cfg = build_generate_config(&req, state.max_reply_tokens());
    let stream = req.stream.unwrap_or(false);
    let thinking = req.thinking;
    let created = now_secs();
    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let images = req.images.clone();

    if stream {
        return stream_chat(
            state,
            req.messages,
            tools,
            tool_mode,
            cfg,
            model_id,
            id,
            created,
            thinking,
            images,
        )
        .await;
    }

    // Generation runs on a blocking thread so this handler future stays cancellable:
    // if the client hangs up and the future is dropped, `_hangup` sets the flag and
    // decoding stops within one token (prefill within one chunk). `POST /v1/chat/cancel`
    // sets the same flag.
    let cancel = Arc::new(AtomicBool::new(false));
    let _hangup = CancelOnDrop(Arc::clone(&cancel));
    let messages = req.messages;
    let state_bg = Arc::clone(&state);
    let id_bg = id.clone();
    let tool_mode_bg = tool_mode.clone();
    let declared = declared_names(&tools);
    let mut cfg_bg = cfg.clone();
    let joined = tokio::task::spawn_blocking(move || {
        let guard = state_bg.metrics.begin_request();
        let mut engine = state_bg.engine.blocking_lock();
        let _active = state_bg.control.begin(&id_bg, Arc::clone(&cancel));
        let prompt = match messages_to_prompt_with(
            &engine.model().tokenizer,
            &messages,
            &tools,
            &tool_mode_bg,
            thinking.enable_thinking(),
        ) {
            Ok((p, src)) => {
                tracing::debug!(
                    ?src,
                    tools_active = tools_active(&tool_mode_bg),
                    "chat prompt formatted"
                );
                p
            }
            Err(e) => {
                guard.fail();
                return Err((StatusCode::BAD_REQUEST, e));
            }
        };
        // Thinking off: tokens that close a think block the template left open (usually none).
        let extra = match overflow::think_off_extra(&engine.model().tokenizer, &prompt, thinking) {
            Ok(x) => x,
            Err(e) => {
                guard.fail();
                return Err((StatusCode::BAD_REQUEST, e));
            }
        };
        overflow::fit_to_room_extra(&engine, &prompt, extra.len(), &mut cfg_bg);
        if let Err(msg) = crate::vision::check_kept_images_decode(
            &engine.model().tokenizer,
            &prompt,
            images.as_deref(),
        ) {
            guard.fail();
            return Err((StatusCode::BAD_REQUEST, msg));
        }
        match overflow::generate_reply(
            &mut engine,
            &prompt,
            &extra,
            images.as_deref(),
            &cfg_bg,
            |_| {},
            || cancel.load(Ordering::SeqCst),
        ) {
            Ok(out) => {
                guard.success(
                    out.prompt_tokens.len() as u64,
                    out.completion_tokens.len() as u64,
                );
                if out.finish_reason == FinishReason::Cancelled {
                    tracing::info!(tokens = out.completion_tokens.len(), "completion cancelled");
                }
                Ok((out, cfg_bg.max_tokens))
            }
            Err(e) => {
                guard.fail();
                let msg = e.to_string();
                let code = if crate::vision::is_undecodable_image_error(&msg) {
                    StatusCode::BAD_REQUEST
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                Err((code, msg))
            }
        }
    })
    .await;

    let (out, max_tokens) = match joined {
        Ok(Ok(x)) => x,
        Ok(Err((code, msg))) => return err_response(code, msg),
        Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let outcome = Outcome::from_output(&out, max_tokens);
    let (message, choice_reason) =
        build_assistant_message(&out.text, &outcome, &tool_mode, &declared);

    Json(ChatCompletionResponse {
        id,
        object: "chat.completion",
        created,
        model: model_id,
        choices: vec![Choice {
            index: 0,
            message,
            finish_reason: Some(choice_reason),
        }],
        usage: Usage::from_output(&out),
        timings: Some(timings_json_with_reuse(
            &out.timings,
            out.reused_prompt_tokens,
        )),
        outcome,
        compressed: None,
        trimmed_messages: None,
        compress_fallback: None,
    })
    .into_response()
}

#[derive(serde::Deserialize, Default)]
pub(crate) struct CancelRequest {
    #[serde(default)]
    id: Option<String>,
}

/// `POST /v1/chat/skip` (0.1.2) — skip compressing for the in-flight overflow request: the
/// summary stops and the turn falls back to Drop. Only the summary reads this; a Skip that
/// lands after the summary (or on a request without `overflow`) never stops a reply.
/// Body (optional): `{"id": "chatcmpl-…"}`.
pub async fn skip_chat(
    State(state): State<Arc<AppState>>,
    body: Option<Json<CancelRequest>>,
) -> impl IntoResponse {
    let req = body.map(|Json(r)| r).unwrap_or_default();
    let skipped = state.control.skip(req.id.as_deref());
    if let Some(id) = &skipped {
        tracing::info!(%id, "compress skip requested");
    }
    Json(serde_json::json!({ "skipped": skipped.is_some(), "id": skipped }))
}

/// `POST /v1/chat/cancel` — stop the in-flight completion (stream or not) within one
/// token, or within one prefill chunk while the prompt is still being prefilled. Body (optional): `{"id": "chatcmpl-…"}` to cancel only that completion.
/// The cancelled completion ends normally with top-level `finish_reason: "user"`.
pub async fn cancel_chat(
    State(state): State<Arc<AppState>>,
    body: Option<Json<CancelRequest>>,
) -> impl IntoResponse {
    let req = body.map(|Json(r)| r).unwrap_or_default();
    let cancelled = state.control.cancel(req.id.as_deref());
    if let Some(id) = &cancelled {
        tracing::info!(%id, "completion cancel requested");
    }
    Json(serde_json::json!({ "cancelled": cancelled.is_some(), "id": cancelled }))
}

/// The tool calls to return for a finished reply, or `None` to return its text as plain content.
/// Shared by the stream and non-stream routes, plain and overflow. Calls are parsed only from
/// the text after the reply's first `</think>` ([`tool_call_span`]; `outcome.prompt_opens_think`
/// says whether the template opened thinking): a call inside the thinking is never returned,
/// and a reply that is still inside an unclosed think block has no calls, whatever its finish
/// reason. `None` when tools are off, the
/// reply was cancelled, no call parsed, a call names a tool the request did not declare, or
/// the request named one tool (`tool_choice` with a function) and a call names any other tool,
/// declared or not. All or nothing in each case: a required or named mode with no
/// usable call still returns the text with the normal finish reason. The named tool is matched
/// exactly against the stored, trimmed name that `ToolMode::Named` carries.
pub(crate) fn reply_tool_calls(
    text: &str,
    outcome: &Outcome,
    tool_mode: &ToolMode,
    declared: &[String],
) -> Option<Vec<ToolCall>> {
    if !tools_active(tool_mode) || outcome.finish_reason == "user" {
        return None;
    }
    let answer = tool_call_span(text, outcome.prompt_opens_think)?;
    let calls = parse_declared_tool_calls(answer, declared)?;
    if let ToolMode::Named(only) = tool_mode {
        if calls.iter().any(|c| c.function.name != *only) {
            return None;
        }
    }
    Some(calls)
}

/// OpenAI `choices[0].finish_reason` for a reply returned as tool calls. Shared by the stream
/// and non-stream routes, plain and overflow, so all four decide the same way. A reply that
/// stopped at the token limit (`outcome.finish_reason == "length"`) reports `"length"`, even
/// when calls were parsed and kept: the calls are still returned, but clients that
/// check for `"length"` still see that the reply was cut off. Any other outcome reports
/// `"tool_calls"`, as before.
pub(crate) fn tool_calls_finish_reason(outcome: &Outcome) -> &'static str {
    if outcome.finish_reason == "length" {
        "length"
    } else {
        "tool_calls"
    }
}

pub(crate) fn build_assistant_message(
    text: &str,
    outcome: &Outcome,
    tool_mode: &ToolMode,
    declared: &[String],
) -> (ResponseMessage, &'static str) {
    if let Some(tool_calls) = reply_tool_calls(text, outcome, tool_mode, declared) {
        return (
            ResponseMessage {
                role: "assistant",
                content: None,
                tool_calls: Some(tool_calls),
            },
            tool_calls_finish_reason(outcome),
        );
    }
    (
        ResponseMessage {
            role: "assistant",
            content: Some(text.to_owned()),
            tool_calls: None,
        },
        outcome.openai_finish_reason(),
    )
}

/// The request's generation settings, with `max_tokens` held to the reply cap
/// ([`ChatControl::max_reply_tokens`]); each route then fits it to the room left.
fn build_generate_config(req: &ChatCompletionRequest, cap: usize) -> GenerateConfig {
    let max_tokens = req.max_tokens.clamp(1, cap.max(1));
    let temperature = req.temperature.unwrap_or(0.7).clamp(0.0, 2.0);
    let top_p = req.top_p.unwrap_or(0.95).clamp(0.0, 1.0);
    let top_k = req.top_k.unwrap_or(40).clamp(0, 100_000);

    let mut stop_strings = req
        .stop
        .as_ref()
        .map(|s| match s {
            StopValue::One(x) => vec![x.clone()],
            StopValue::Many(v) => v.clone(),
        })
        .unwrap_or_default()
        .into_iter()
        .filter(|s| !s.is_empty())
        .take(8)
        .collect::<Vec<_>>();

    if stop_strings.is_empty() {
        stop_strings.extend(["\nUSER:".into(), "\nUser:".into(), "\nASSISTANT:".into()]);
    }
    for s in artificer_runtime::CHAT_CONTROL_STOP_STRINGS {
        if !stop_strings.iter().any(|x| x == *s) {
            stop_strings.push((*s).to_owned());
        }
    }

    GenerateConfig {
        max_tokens,
        temperature,
        top_p,
        top_k,
        stop_on_eos: true,
        seed: req.seed,
        stop_token_ids: Vec::new(),
        stop_strings,
    }
}

/// True per-token SSE via blocking generation thread + mpsc.
///
/// When tools are active, tokens are buffered and emitted as either content
/// deltas or a single `tool_calls` delta (OpenAI-compatible), not raw XML mid-stream.
#[allow(clippy::too_many_arguments)]
async fn stream_chat(
    state: Arc<AppState>,
    messages: Vec<ChatMessage>,
    tools: Vec<Tool>,
    tool_mode: ToolMode,
    cfg: GenerateConfig,
    model_id: String,
    id: String,
    created: u64,
    thinking: Thinking,
    images: Option<Arc<crate::vision::RequestImages>>,
) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<StreamMsg>();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Option<String>>();
    let mut ready_tx = Some(ready_tx);
    let state_bg = Arc::clone(&state);
    let tools_on = tools_active(&tool_mode);
    let id_bg = id.clone();
    let has_images = images.is_some();

    tokio::task::spawn_blocking(move || {
        let guard = state_bg.metrics.begin_request();
        let mut engine = state_bg.engine.blocking_lock();
        let cancel = Arc::new(AtomicBool::new(false));
        let _active = state_bg.control.begin(&id_bg, Arc::clone(&cancel));
        let mut cfg = cfg;
        let max_tokens = cfg.max_tokens;
        let send_error = |msg: String| {
            let _ = tx.send(StreamMsg::Finish {
                choice_reason: None,
                usage: None,
                timings: None,
                outcome: Outcome::error(max_tokens, msg),
            });
        };

        let prompt = match messages_to_prompt_with(
            &engine.model().tokenizer,
            &messages,
            &tools,
            &tool_mode,
            thinking.enable_thinking(),
        ) {
            Ok((p, src)) => {
                tracing::debug!(
                    ?src,
                    tools_active = tools_on,
                    "chat prompt formatted (stream)"
                );
                p
            }
            Err(e) => {
                send_error(e);
                let _ = tx.send(StreamMsg::DoneMarker);
                guard.fail();
                return;
            }
        };
        let extra = match overflow::think_off_extra(&engine.model().tokenizer, &prompt, thinking) {
            Ok(x) => x,
            Err(e) => {
                send_error(e);
                let _ = tx.send(StreamMsg::DoneMarker);
                guard.fail();
                return;
            }
        };

        if let Some(r) = ready_tx.take() {
            let bad = crate::vision::check_kept_images_decode(
                &engine.model().tokenizer,
                &prompt,
                images.as_deref(),
            )
            .err();
            let failed = bad.is_some();
            let _ = r.send(bad);
            if failed {
                guard.fail();
                return;
            }
        }

        let _ = tx.send(StreamMsg::Role);
        overflow::fit_to_room_extra(&engine, &prompt, extra.len(), &mut cfg);
        let max_tokens = cfg.max_tokens;

        // A dropped SSE receiver (client disconnect / aborted fetch) or
        // `POST /v1/chat/cancel` stops decoding before the next token, and prefill
        // before the next chunk (no tokens; final chunk says `finish_reason: "user"`).
        let is_cancelled = || tx.is_closed() || cancel.load(Ordering::SeqCst);
        let images = images.as_deref();
        let result = if tools_on {
            // Buffer full generation so we can emit proper tool_calls shape.
            overflow::generate_reply(
                &mut engine,
                &prompt,
                &extra,
                images,
                &cfg,
                |_| {},
                is_cancelled,
            )
        } else {
            overflow::generate_reply(
                &mut engine,
                &prompt,
                &extra,
                images,
                &cfg,
                |ev| {
                    let StreamEvent::Token { text, .. } = ev;
                    if !text.is_empty() {
                        let _ = tx.send(StreamMsg::Delta(text));
                    }
                },
                is_cancelled,
            )
        };

        match result {
            Ok(out) => {
                guard.success(
                    out.prompt_tokens.len() as u64,
                    out.completion_tokens.len() as u64,
                );
                let outcome = Outcome::from_output(&out, max_tokens);
                if out.finish_reason == FinishReason::Cancelled {
                    tracing::info!(tokens = out.completion_tokens.len(), "stream cancelled");
                }
                let mut choice_reason = outcome.openai_finish_reason();
                if tools_on {
                    let declared = declared_names(&tools);
                    match reply_tool_calls(&out.text, &outcome, &tool_mode, &declared) {
                        Some(tcs) => {
                            let _ = tx.send(StreamMsg::ToolCalls(tcs));
                            choice_reason = tool_calls_finish_reason(&outcome);
                        }
                        _ => {
                            if !out.text.is_empty() {
                                let _ = tx.send(StreamMsg::Delta(out.text.clone()));
                            }
                        }
                    }
                }
                // Harmless no-op when the client is gone.
                let _ = tx.send(StreamMsg::Finish {
                    choice_reason: Some(choice_reason),
                    usage: Some(Usage::from_output(&out)),
                    timings: Some(timings_json_with_reuse(
                        &out.timings,
                        out.reused_prompt_tokens,
                    )),
                    outcome,
                });
            }
            Err(e) => {
                guard.fail();
                tracing::error!("generation failed mid-stream: {e}");
                send_error(e.to_string());
            }
        }
        let _ = tx.send(StreamMsg::DoneMarker);
    });

    if has_images {
        // V5-01: a kept image that does not decode is a 400, sent before the SSE response
        // starts. The task has checked it once the prompt is built.
        if let Ok(Some(msg)) = ready_rx.await {
            return err_response(StatusCode::BAD_REQUEST, msg);
        }
    }
    sse_response_rx(rx, id, model_id, created)
}

/// [`sse_response`] for an unbounded channel (image streams, which may hold the response
/// back until the kept images are checked, V5-01).
fn sse_response_rx(
    rx: mpsc::UnboundedReceiver<StreamMsg>,
    id: String,
    model_id: String,
    created: u64,
) -> Response {
    let (btx, brx) = mpsc::channel::<StreamMsg>(64);
    tokio::spawn(async move {
        let mut rx = rx;
        while let Some(m) = rx.recv().await {
            if btx.send(m).await.is_err() {
                break;
            }
        }
    });
    sse_response(brx, id, model_id, created)
}

/// The SSE response for one completion's [`StreamMsg`] channel.
fn sse_response(
    rx: mpsc::Receiver<StreamMsg>,
    id: String,
    model_id: String,
    created: u64,
) -> Response {
    let stream = stream::unfold(
        (rx, id, model_id, created),
        |(mut rx, id, model_id, created)| async move {
            let msg = rx.recv().await?;
            let event = match msg {
                StreamMsg::Role => {
                    let data = serde_json::json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": { "role": "assistant" },
                            "finish_reason": null
                        }]
                    });
                    Event::default().data(data.to_string())
                }
                StreamMsg::Delta(text) => {
                    let data = serde_json::json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": { "content": text },
                            "finish_reason": null
                        }]
                    });
                    Event::default().data(data.to_string())
                }
                StreamMsg::ToolCalls(tcs) => {
                    let data = serde_json::json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": tcs.iter().enumerate().map(|(i, tc)| {
                                    serde_json::json!({
                                        "index": i,
                                        "id": tc.id,
                                        "type": tc.type_,
                                        "function": {
                                            "name": tc.function.name,
                                            "arguments": tc.function.arguments
                                        }
                                    })
                                }).collect::<Vec<_>>()
                            },
                            "finish_reason": null
                        }]
                    });
                    Event::default().data(data.to_string())
                }
                StreamMsg::Finish {
                    choice_reason,
                    usage,
                    timings,
                    outcome,
                } => {
                    let data = final_chunk_json(
                        &id,
                        created,
                        &model_id,
                        choice_reason,
                        usage.as_ref(),
                        timings,
                        &outcome,
                    );
                    Event::default().data(data.to_string())
                }
                StreamMsg::Ext(extra) => {
                    let mut data = serde_json::json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": null
                        }]
                    });
                    data.as_object_mut().expect("object").extend(extra);
                    Event::default().data(data.to_string())
                }
                StreamMsg::FinishWith {
                    choice_reason,
                    usage,
                    timings,
                    outcome,
                    extra,
                } => {
                    let mut data = final_chunk_json(
                        &id,
                        created,
                        &model_id,
                        choice_reason,
                        usage.as_ref(),
                        timings,
                        &outcome,
                    );
                    data.as_object_mut().expect("object").extend(extra);
                    Event::default().data(data.to_string())
                }
                StreamMsg::DoneMarker => Event::default().data("[DONE]"),
            };
            Some((Ok::<Event, Infallible>(event), (rx, id, model_id, created)))
        },
    );

    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

/// Last SSE data event before `[DONE]`: OpenAI `choices[0].finish_reason`, `usage`,
/// `timings`, plus the top-level [`Outcome`] fields (`finish_reason`, `max_tokens`,
/// `tokens`, `thinking_ms`, `prefill_ms`, `limit_hit_in_thinking`, `error`).
fn final_chunk_json(
    id: &str,
    created: u64,
    model_id: &str,
    choice_reason: Option<&str>,
    usage: Option<&Usage>,
    timings: Option<serde_json::Value>,
    outcome: &Outcome,
) -> serde_json::Value {
    let mut data = serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": choice_reason
        }],
    });
    let obj = data.as_object_mut().expect("object");
    if let Some(u) = usage {
        obj.insert("usage".into(), serde_json::to_value(u).expect("usage"));
    }
    if let Some(t) = timings {
        obj.insert("timings".into(), t);
    }
    if let serde_json::Value::Object(extra) = serde_json::to_value(outcome).expect("outcome") {
        obj.extend(extra);
    }
    data
}

pub(crate) fn validate_request(
    req: &ChatCompletionRequest,
    limits: &RequestLimits,
) -> Result<(), String> {
    if req.messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    if req.messages.len() > limits.max_messages {
        return Err(format!("too many messages (max {})", limits.max_messages));
    }
    // The tools catalog is part of the prompt, so its bytes count inside the cap with the
    // messages. Zero when there are no tools, tools are off, or they fail to resolve
    // (the route reports that error itself).
    let bytes = total_content_chars(&req.messages)
        + request_catalog_bytes(
            &req.tools,
            &req.tool_choice,
            &req.functions,
            &req.function_call,
        );
    if bytes > limits.max_prompt_chars {
        return Err(format!(
            "prompt too large ({} bytes, max {})",
            bytes, limits.max_prompt_chars
        ));
    }
    for m in &req.messages {
        if m.role == "tool" && m.tool_call_id.as_deref().unwrap_or("").is_empty() {
            // Soft: OpenAI requires tool_call_id; we warn via reject for strictness.
            return Err("messages with role `tool` require tool_call_id".into());
        }
    }
    Ok(())
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use artificer_runtime::BackendKind;

    #[test]
    fn backend_json_cuda_and_fallback() {
        let cuda = BackendStatus {
            requested: BackendKind::Cuda,
            active: BackendKind::Cuda,
            device: Some("NVIDIA GeForce RTX 4050 Laptop GPU".into()),
            fallback_reason: None,
        };
        let j = backend_json(&cuda);
        assert_eq!(j["active"], "cuda");
        assert_eq!(j["device"], "NVIDIA GeForce RTX 4050 Laptop GPU");
        assert!(j["fallback_reason"].is_null());

        let fb = BackendStatus {
            requested: BackendKind::Cuda,
            active: BackendKind::Cpu,
            device: None,
            fallback_reason: Some("no CUDA device".into()),
        };
        let j = backend_json(&fb);
        assert_eq!(j["requested"], "cuda");
        assert_eq!(j["active"], "cpu");
        assert_eq!(j["fallback_reason"], "no CUDA device");
        assert_eq!(backend_json(&BackendStatus::cpu())["active"], "cpu");
    }

    #[test]
    fn timings_json_shape() {
        let t = GenerateTimings {
            prefill_tokens: 31,
            prefill_ms: 100.0,
            decode_tokens: 0,
            decode_ms: 0.0,
        };
        let j = timings_json(&t);
        assert_eq!(j["prefill_tokens"], 31);
        assert_eq!(j["prefill_ms"], 100.0);
        assert_eq!(j["prefill_tok_s"], 310.0);
        assert!(j["decode_tok_s"].is_null());
    }

    #[test]
    fn error_outcome_shape() {
        let o = Outcome::error(512, "boom");
        let j = serde_json::to_value(&o).unwrap();
        assert_eq!(j["finish_reason"], "error");
        assert_eq!(j["max_tokens"], 512);
        assert_eq!(
            j["tokens"],
            serde_json::json!({"thinking": 0, "answer": 0, "total": 0})
        );
        assert_eq!(j["error"]["message"], "boom");
        assert_eq!(j["error"]["type"], "server_error");
        let ok = Outcome {
            error: None,
            finish_reason: "user",
            ..o
        };
        assert!(serde_json::to_value(&ok).unwrap().get("error").is_none());
        assert_eq!(ok.openai_finish_reason(), "stop");
    }

    // ── End-to-end handler tests (CPU, `$ARTIFICER_TEST_MODELS` GGUFs; skip when absent) ──

    fn state_for(name: &str) -> Option<Arc<AppState>> {
        let p = crate::test_common::test_model(name)?;
        let engine = Engine::load(&p).unwrap();
        Some(Arc::new(AppState {
            control: ChatControl::for_engine(&engine),
            backend: tokio::sync::RwLock::new(engine.backend_status().clone()),
            engine: Mutex::new(engine),
            model_id: tokio::sync::RwLock::new("test-model".into()),
            load_opts: EngineLoadOptions::default(),
            limits: RequestLimits::default(),
            metrics: ServerMetrics::default(),
        }))
    }

    fn request(prompt: &str, max_tokens: usize, stream: bool) -> ChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "seed": 1,
            "stream": stream,
        }))
        .unwrap()
    }

    async fn body_bytes(resp: Response) -> Vec<u8> {
        axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec()
    }

    async fn body_json(resp: Response) -> serde_json::Value {
        serde_json::from_slice(&body_bytes(resp).await).unwrap()
    }

    /// SSE `data:` payloads in order.
    async fn sse_payloads(resp: Response) -> Vec<String> {
        let body = String::from_utf8(body_bytes(resp).await).unwrap();
        sse_data(&body)
    }

    fn sse_data(body: &str) -> Vec<String> {
        body.lines()
            .filter_map(|l| l.strip_prefix("data:"))
            .map(|d| d.trim().to_owned())
            .collect()
    }

    fn final_chunk(payloads: &[String]) -> serde_json::Value {
        assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"));
        serde_json::from_str(&payloads[payloads.len() - 2]).unwrap()
    }

    /// Top-level outcome fields present on both response modes.
    fn assert_outcome(j: &serde_json::Value, reason: &str, max: usize) {
        assert_eq!(j["finish_reason"], reason, "{j}");
        assert_eq!(j["max_tokens"], max);
        let t = &j["tokens"];
        let total = t["total"].as_u64().unwrap();
        assert_eq!(
            t["thinking"].as_u64().unwrap() + t["answer"].as_u64().unwrap(),
            total
        );
        assert_eq!(j["usage"]["completion_tokens"].as_u64().unwrap(), total);
        assert!(j["thinking_ms"].is_number());
        assert!(j["prefill_ms"].as_f64().unwrap() > 0.0);
        assert!(j["limit_hit_in_thinking"].is_boolean());
        assert!(j.get("error").is_none());
    }

    const SKY: &str = "What color is the sky on a clear day? Answer in one short sentence.";
    const LONG: &str = "Write a very long story about a dragon, at least 500 words.";

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn non_stream_reports_length_and_stop_with_usage() {
        let Some(state) = state_for("tiny-vicuna-1b.q4_k_m.gguf") else {
            return;
        };

        let j =
            body_json(chat_completions(State(state.clone()), Json(request(SKY, 3, false))).await)
                .await;
        assert_outcome(&j, "length", 3);
        assert_eq!(j["choices"][0]["finish_reason"], "length");
        assert_eq!(
            j["tokens"],
            serde_json::json!({"thinking": 0, "answer": 3, "total": 3})
        );
        assert_eq!(j["thinking_ms"], 0.0);
        assert_eq!(j["limit_hit_in_thinking"], false);
        let u = &j["usage"];
        assert_eq!(u["total_tokens"], u["prompt_tokens"].as_u64().unwrap() + 3);

        let j =
            body_json(chat_completions(State(state), Json(request(SKY, 64, false))).await).await;
        eprintln!("non-stream response: {j}");
        assert_outcome(&j, "stop", 64);
        assert_eq!(j["choices"][0]["finish_reason"], "stop");
        assert!(j["tokens"]["total"].as_u64().unwrap() < 64);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_final_chunk_carries_finish_and_usage() {
        let Some(state) = state_for("tiny-vicuna-1b.q4_k_m.gguf") else {
            return;
        };
        for (max, reason) in [(3usize, "length"), (64, "stop")] {
            let resp = chat_completions(State(state.clone()), Json(request(SKY, max, true))).await;
            let payloads = sse_payloads(resp).await;
            let last = final_chunk(&payloads);
            assert_outcome(&last, reason, max);
            assert_eq!(last["choices"][0]["finish_reason"], reason);
            assert_eq!(last["tokens"]["thinking"], 0);
            let n = last["tokens"]["total"].as_u64().unwrap();
            if reason == "length" {
                assert_eq!(n, 3);
            } else {
                assert!(n < 64);
            }
            assert!(last["timings"]["decode_ms"].is_number());
            // Earlier chunks carry no outcome.
            for p in &payloads[..payloads.len() - 2] {
                let c: serde_json::Value = serde_json::from_str(p).unwrap();
                assert!(c["choices"][0]["finish_reason"].is_null());
                assert!(c.get("usage").is_none());
                assert!(c.get("finish_reason").is_none());
                assert!(c.get("tokens").is_none());
            }
        }
    }

    /// Nemotron starts in `<think>`: a 3-token cap ends mid-think, and the final
    /// stream chunk says so.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_cap_mid_think_reports_thinking() {
        let Some(state) = state_for("NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf") else {
            return;
        };
        let resp = chat_completions(State(state), Json(request("What is 17 * 24?", 3, true))).await;
        let last = final_chunk(&sse_payloads(resp).await);
        eprintln!("final chunk: {last}");
        assert_outcome(&last, "length", 3);
        assert_eq!(last["choices"][0]["finish_reason"], "length");
        assert_eq!(
            last["tokens"],
            serde_json::json!({"thinking": 3, "answer": 0, "total": 3})
        );
        assert_eq!(last["limit_hit_in_thinking"], true);
        assert!(last["thinking_ms"].as_f64().unwrap() > 0.0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn models_report_template_opens_think() {
        for (name, opens) in [
            ("tiny-vicuna-1b.q4_k_m.gguf", false),
            ("NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf", true),
        ] {
            let Some(state) = state_for(name) else {
                continue;
            };
            let j: serde_json::Value =
                body_json(list_models(State(state)).await.into_response()).await;
            assert_eq!(j["data"][0]["template_opens_think"], opens, "{name}: {j}");
        }
    }

    /// A generation error in a stream ends with a final chunk carrying
    /// `finish_reason: "error"` and an `error` message (here: prompt > context).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_generation_error_reports_error_outcome() {
        let Some(state) = state_for("tiny-vicuna-1b.q4_k_m.gguf") else {
            return;
        };
        let huge = "hello ".repeat(9000);
        let resp = chat_completions(State(state), Json(request(&huge, 8, true))).await;
        let last = final_chunk(&sse_payloads(resp).await);
        assert_eq!(last["finish_reason"], "error", "{last}");
        assert_eq!(last["max_tokens"], 8);
        assert!(last["choices"][0]["finish_reason"].is_null());
        assert!(!last["error"]["message"].as_str().unwrap().is_empty());
        assert_eq!(last["error"]["type"], "invalid_request_error");
        assert!(last.get("usage").is_none());
    }

    /// Dropping the SSE body (client disconnect / user stop) cancels decoding.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_client_disconnect_cancels_generation() {
        use futures_util::StreamExt;
        let Some(state) = state_for("tiny-vicuna-1b.q4_k_m.gguf") else {
            return;
        };
        let resp = chat_completions(State(state.clone()), Json(request(LONG, 400, true))).await;
        let mut body = resp.into_body().into_data_stream();
        // Role chunk + first content delta, then hang up.
        let mut seen = String::new();
        while !seen.contains("\"content\"") {
            let frame = body.next().await.expect("stream ended early").unwrap();
            seen.push_str(&String::from_utf8_lossy(&frame));
        }
        drop(body);
        // The generation thread holds the engine lock until it stops.
        let t0 = std::time::Instant::now();
        let _engine = state.engine.lock().await;
        let done = state.metrics.snapshot();
        assert!(t0.elapsed() < std::time::Duration::from_secs(60));
        eprintln!("cancelled after {} tokens", done.completion_tokens_total);
        assert_eq!(done.requests_completed, 1);
        assert!(
            done.completion_tokens_total < 50,
            "generation was not cancelled: {} tokens",
            done.completion_tokens_total
        );
    }

    /// Shutdown (SIGTERM / SIGINT) cancels the running generation and starts every later one
    /// already cancelled, so a request queued behind the engine lock ends at once. Needs no
    /// model.
    #[test]
    fn begin_shutdown_cancels_running_and_later_generations() {
        assert_eq!(ChatControl::default().begin_shutdown(), None);
        let control = ChatControl::default();
        let running = Arc::new(AtomicBool::new(false));
        let g1 = control.begin("a", Arc::clone(&running));
        assert!(!running.load(Ordering::SeqCst));
        assert_eq!(control.begin_shutdown().as_deref(), Some("a"));
        assert!(running.load(Ordering::SeqCst));
        drop(g1);
        let late = Arc::new(AtomicBool::new(false));
        let _g2 = control.begin("b", Arc::clone(&late));
        assert!(
            late.load(Ordering::SeqCst),
            "a later generation must start cancelled"
        );
    }

    async fn wait_active(state: &AppState) {
        for _ in 0..600 {
            if state.control.active.lock().unwrap().is_some() {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        panic!("generation never started");
    }

    /// `POST /v1/chat/cancel` stops a live stream; the client still gets the final
    /// chunk with `finish_reason: "user"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancel_endpoint_stops_stream_with_user_reason() {
        use futures_util::StreamExt;
        let Some(state) = state_for("tiny-vicuna-1b.q4_k_m.gguf") else {
            return;
        };
        let resp = chat_completions(State(state.clone()), Json(request(LONG, 400, true))).await;
        let mut body = resp.into_body().into_data_stream();
        let mut seen = String::new();
        while !seen.contains("\"content\"") {
            let frame = body.next().await.expect("stream ended early").unwrap();
            seen.push_str(&String::from_utf8_lossy(&frame));
        }
        // Wrong id: no-op.
        let j = body_json(
            cancel_chat(
                State(state.clone()),
                Some(Json(CancelRequest {
                    id: Some("nope".into()),
                })),
            )
            .await
            .into_response(),
        )
        .await;
        assert_eq!(j["cancelled"], false);
        let j = body_json(
            cancel_chat(State(state.clone()), None)
                .await
                .into_response(),
        )
        .await;
        assert_eq!(j["cancelled"], true);
        assert!(j["id"].as_str().unwrap().starts_with("chatcmpl-"));
        while let Some(frame) = body.next().await {
            seen.push_str(&String::from_utf8_lossy(&frame.unwrap()));
        }
        let last = final_chunk(&sse_data(&seen));
        assert_outcome(&last, "user", 400);
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
        let n = last["tokens"]["total"].as_u64().unwrap();
        eprintln!("cancel endpoint: stopped after {n} tokens");
        assert!(n < 50, "not cancelled: {n} tokens");
        // Nothing in flight any more.
        let j = body_json(cancel_chat(State(state), None).await.into_response()).await;
        assert_eq!(j["cancelled"], false);
    }

    /// A Stop during a long prefill ends it within one chunk (one token on CPU):
    /// the stream's final chunk says `finish_reason: "user"` with no tokens, only part of
    /// the prompt was prefilled, and the next request on the same engine works.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancel_during_long_prefill_ends_stream_with_no_tokens() {
        use futures_util::StreamExt;
        let Some(state) = state_for("tiny-vicuna-1b.q4_k_m.gguf") else {
            return;
        };
        // ≈1500 prompt tokens: tens of seconds of CPU prefill in release, far more in debug.
        let long = "The quick brown fox jumps over the lazy dog. ".repeat(130);
        let resp = chat_completions(State(state.clone()), Json(request(&long, 64, true))).await;
        let mut body = resp.into_body().into_data_stream();
        wait_active(&state).await;
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        let t0 = std::time::Instant::now();
        assert!(state.control.cancel(None).is_some());
        let mut seen = String::new();
        while let Some(frame) = body.next().await {
            seen.push_str(&String::from_utf8_lossy(&frame.unwrap()));
        }
        let stop_s = t0.elapsed().as_secs_f64();
        let last = final_chunk(&sse_data(&seen));
        eprintln!("stop during prefill: final chunk after {stop_s:.2} s: {last}");
        assert_outcome(&last, "user", 64);
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            last["tokens"],
            serde_json::json!({"thinking": 0, "answer": 0, "total": 0})
        );
        let prompt_tokens = last["usage"]["prompt_tokens"].as_u64().unwrap();
        let prefilled = last["timings"]["prefill_tokens"].as_u64().unwrap();
        assert!(prompt_tokens > 1000, "prompt only {prompt_tokens} tokens");
        assert!(
            prefilled < prompt_tokens,
            "prefill was not interrupted: {prefilled}/{prompt_tokens}"
        );
        assert!(
            !seen.contains("\"content\""),
            "no text after a Stop during prefill"
        );
        // Nothing in flight; the engine is reusable.
        let j = body_json(
            cancel_chat(State(state.clone()), None)
                .await
                .into_response(),
        )
        .await;
        assert_eq!(j["cancelled"], false);
        let j = body_json(chat_completions(State(state), Json(request(SKY, 3, false))).await).await;
        assert_outcome(&j, "length", 3);
    }

    /// Non-streaming: the cancel endpoint yields `finish_reason: "user"`, and a
    /// dropped handler future (client hang-up) also stops the generation.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn non_stream_cancel_and_hangup() {
        let Some(state) = state_for("tiny-vicuna-1b.q4_k_m.gguf") else {
            return;
        };

        let task = tokio::spawn(chat_completions(
            State(state.clone()),
            Json(request(LONG, 400, false)),
        ));
        wait_active(&state).await;
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert!(state.control.cancel(None).is_some());
        let j = body_json(task.await.unwrap()).await;
        assert_outcome(&j, "user", 400);
        assert_eq!(j["choices"][0]["finish_reason"], "stop");
        let n = j["tokens"]["total"].as_u64().unwrap();
        assert!(n < 400, "not cancelled: {n}");

        // Hang-up: drop the handler future mid-generation.
        let before = state.metrics.snapshot().completion_tokens_total;
        let fut = chat_completions(State(state.clone()), Json(request(LONG, 400, false)));
        let st = state.clone();
        let dropper = tokio::spawn(async move {
            let _ = tokio::time::timeout(std::time::Duration::from_secs(3600), fut).await;
        });
        wait_active(&st).await;
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        dropper.abort();
        let _ = dropper.await;
        let t0 = std::time::Instant::now();
        let _engine = state.engine.lock().await;
        let n = state.metrics.snapshot().completion_tokens_total - before;
        eprintln!("hang-up: stopped after {n} tokens in {:?}", t0.elapsed());
        assert!(n < 400, "hang-up did not cancel: {n} tokens");
        assert!(t0.elapsed() < std::time::Duration::from_secs(30));
    }
}

#[cfg(test)]
mod prompt_cap_bytes_tests {
    use super::*;

    fn req(contents: &[&str]) -> ChatCompletionRequest {
        let messages: Vec<serde_json::Value> = contents
            .iter()
            .map(|c| serde_json::json!({"role": "user", "content": c}))
            .collect();
        serde_json::from_value(serde_json::json!({ "messages": messages })).unwrap()
    }

    #[test]
    fn http_prompt_cap_counts_utf8_bytes_and_says_so() {
        let limits = RequestLimits {
            max_prompt_chars: 10,
            ..Default::default()
        };
        // Five 2-byte characters: exactly 10 bytes, at the cap.
        assert!(validate_request(&req(&["ééééé"]), &limits).is_ok());
        // Six characters, 12 bytes: over, though only 6 characters.
        let err = validate_request(&req(&["éééééé"]), &limits).unwrap_err();
        assert_eq!(err, "prompt too large (12 bytes, max 10)");
        // Summed across messages: 4 + 9 bytes, 7 characters.
        let err = validate_request(&req(&["abcd", "€€€"]), &limits).unwrap_err();
        assert_eq!(err, "prompt too large (13 bytes, max 10)");
    }
}
