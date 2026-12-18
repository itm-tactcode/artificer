//! Model Context Protocol (MCP) server surface for Artificer.
//!
//! Implements JSON-RPC 2.0 over:
//! - **stdio** (`artificer mcp`) — newline-delimited messages (MCP stdio transport)
//! - **HTTP** `POST /mcp` — single JSON-RPC request/response (simple Streamable-HTTP style)
//!
//! Exposed tools (agentic use of the local model):
//! - `chat` — multi-turn chat completion
//! - `complete` — single-prompt completion

use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use artificer_runtime::{BackendStatus, Engine, FinishReason, GenerateConfig};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::api_types::ChatMessage;
use crate::compress::{CompressSettings, Overflow};
use crate::error::{err_response, Result, ServerError};
use crate::metrics::ServerMetrics;
use crate::prompt::{messages_to_prompt, total_content_chars};
use crate::routes::{
    fit_to_room, mcp_messages, resolve_overflow, AppState, CancelOnDrop, ServeSettings, TurnError,
    CONTEXT_LENGTH_EXCEEDED_TEXT,
};
use crate::tools::ToolMode;

const PROTOCOL_VERSION: &str = "2025-06-18";
const SERVER_NAME: &str = "artificer";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

// ── JSON-RPC types ──────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct JsonRpcRequest {
    #[serde(default)]
    #[allow(dead_code)]
    pub jsonrpc: Option<String>,
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Option<Value>,
}

#[derive(Debug, Serialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl JsonRpcResponse {
    fn result(id: Option<Value>, result: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        }
    }

    fn error(id: Option<Value>, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }

    /// Notifications have no response body (return None).
    fn is_notification_ack() -> Option<Self> {
        None
    }
}

// ── Shared handler ──────────────────────────────────────────────────────────

/// Process one JSON-RPC message. Returns `None` for notifications (no reply).
pub fn handle_rpc(state: &McpState, req: JsonRpcRequest) -> Option<JsonRpcResponse> {
    let id = req.id.clone();
    // Notifications have no id.
    let is_notification = id.is_none();

    match req.method.as_str() {
        "initialize" => Some(JsonRpcResponse::result(id, initialize_result())),
        "notifications/initialized" | "initialized" => JsonRpcResponse::is_notification_ack(),
        "ping" => Some(JsonRpcResponse::result(id, json!({}))),
        "tools/list" => Some(JsonRpcResponse::result(
            id,
            tools_list_for(Some(state.max_tokens)),
        )),
        "tools/call" => {
            let params = req.params.unwrap_or(json!({}));
            Some(tools_call(state, id, params))
        }
        "resources/list" => Some(JsonRpcResponse::result(id, json!({ "resources": [] }))),
        "prompts/list" => Some(JsonRpcResponse::result(id, prompts_list_result())),
        "prompts/get" => {
            let params = req.params.unwrap_or(json!({}));
            Some(prompts_get(id, params))
        }
        other => {
            if is_notification {
                // Ignore unknown notifications.
                None
            } else {
                Some(JsonRpcResponse::error(
                    id,
                    -32601,
                    format!("Method not found: {other}"),
                ))
            }
        }
    }
}

fn initialize_result() -> Value {
    json!({
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {
            "tools": {},
            "prompts": {}
        },
        "serverInfo": {
            "name": SERVER_NAME,
            "version": SERVER_VERSION
        },
        "instructions": "Artificer local LLM. Use the `chat` tool for multi-turn chat completions and `complete` for single-prompt generation against the loaded GGUF model."
    })
}

/// `tools/list` with the static schema (no reply cap known).
#[cfg(test)]
fn tools_list_result() -> Value {
    tools_list_for(None)
}

/// `tools/list`. With the server's reply cap, each `max_tokens` gets `"maximum"` and says
/// "default 1024, max N for this model"; `chat` takes `overflow`
/// (`compress`, `drop` or `error`).
fn tools_list_for(max_reply_tokens: Option<usize>) -> Value {
    let mut v = tools_schema();
    if let Some(tools) = v["tools"].as_array_mut() {
        for tool in tools {
            let is_chat = tool["name"] == "chat";
            let props = &mut tool["inputSchema"]["properties"];
            if is_chat {
                props["overflow"] = json!({
                    "type": "string",
                    "enum": ["compress", "drop", "error"],
                    "description": OVERFLOW_ARG_DESCRIPTION
                });
            }
            if let Some(max) = max_reply_tokens {
                props["max_tokens"]["maximum"] = json!(max);
                props["max_tokens"]["description"] = json!(format!(
                    "Max new tokens (default {}, max {max} for this model)",
                    artificer_core::DEFAULT_MAX_TOKENS
                ));
            }
        }
    }
    v
}

/// The `chat` tool's `overflow` argument (wording for review, 0.1.2).
const OVERFLOW_ARG_DESCRIPTION: &str = "What to do when the chat reaches the overflow \
     trigger (80% of the context by default): compress (summarize older turns), drop (remove \
     the oldest turns) or error (refuse with context_length_exceeded once the chat no longer \
     fits). Default: the server's --overflow, else compress on CUDA and drop on CPU (drop \
     below a 4,096-token context).";

fn tools_schema() -> Value {
    json!({
        "tools": [
            {
                "name": "chat",
                "title": "Chat completion",
                "description": "Run a multi-turn chat completion against the local Artificer model. Messages use OpenAI-style roles (system/user/assistant).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "messages": {
                            "type": "array",
                            "description": "Chat messages",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "role": { "type": "string", "description": "system | user | assistant" },
                                    "content": { "type": "string" }
                                },
                                "required": ["role", "content"]
                            }
                        },
                        "max_tokens": {
                            "type": "integer",
                            "description": "Max new tokens (default 1024)",
                            "minimum": 1
                        },
                        "temperature": {
                            "type": "number",
                            "description": "Sampling temperature (default 0.7)"
                        },
                        "top_p": { "type": "number" },
                        "top_k": { "type": "integer" },
                        "seed": { "type": "integer" }
                    },
                    "required": ["messages"]
                }
            },
            {
                "name": "complete",
                "title": "Text completion",
                "description": "Generate a completion from a single user prompt (chat-templated).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "User prompt text"
                        },
                        "max_tokens": {
                            "type": "integer",
                            "description": "Max new tokens (default 1024)",
                            "minimum": 1
                        },
                        "temperature": { "type": "number" },
                        "top_p": { "type": "number" },
                        "top_k": { "type": "integer" },
                        "seed": { "type": "integer" }
                    },
                    "required": ["prompt"]
                }
            }
        ]
    })
}

fn prompts_list_result() -> Value {
    json!({
        "prompts": [
            {
                "name": "chat",
                "title": "Simple chat",
                "description": "A single-user chat turn for the local model",
                "arguments": [
                    {
                        "name": "message",
                        "description": "User message",
                        "required": true
                    }
                ]
            }
        ]
    })
}

fn prompts_get(id: Option<Value>, params: Value) -> JsonRpcResponse {
    let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
    if name != "chat" {
        return JsonRpcResponse::error(id, -32602, format!("Unknown prompt: {name}"));
    }
    let message = params
        .get("arguments")
        .and_then(|a| a.get("message"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    JsonRpcResponse::result(
        id,
        json!({
            "description": "Simple chat",
            "messages": [
                {
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": message
                    }
                }
            ]
        }),
    )
}

fn tools_call(state: &McpState, id: Option<Value>, params: Value) -> JsonRpcResponse {
    let name = match params.get("name").and_then(|v| v.as_str()) {
        Some(n) => n,
        None => return JsonRpcResponse::error(id, -32602, "tools/call requires params.name"),
    };
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let result = match name {
        "chat" => call_chat(state, &args),
        "complete" => call_complete(state, &args),
        other => {
            return JsonRpcResponse::error(id, -32602, format!("Unknown tool: {other}"));
        }
    };

    tool_result(id, result)
}

/// A tool call's text and why generation stopped, or an error message.
type ToolOutcome = std::result::Result<(String, FinishReason), String>;

/// The `tools/call` result. A finished call is `isError: false` (a cancelled one too: its
/// partial text is a valid answer) with `_meta["artificer/finish_reason"]` set to `stop`,
/// `length` or `cancelled`, so a client can tell a cut-off answer from a complete one.
fn tool_result(id: Option<Value>, result: ToolOutcome) -> JsonRpcResponse {
    match result {
        Ok((text, finish)) => JsonRpcResponse::result(
            id,
            json!({
                "content": [
                    { "type": "text", "text": text }
                ],
                "isError": false,
                "_meta": { "artificer/finish_reason": finish_reason_str(finish) }
            }),
        ),
        Err(e) => JsonRpcResponse::result(
            id,
            json!({
                "content": [
                    { "type": "text", "text": e }
                ],
                "isError": true
            }),
        ),
    }
}

fn finish_reason_str(finish: FinishReason) -> &'static str {
    match finish {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::Cancelled => "cancelled",
    }
}

/// The `chat` tool's `overflow` argument, when sent.
fn overflow_arg(args: &Value) -> std::result::Result<Option<Overflow>, String> {
    match args.get("overflow") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Overflow::parse(s).map(Some),
        Some(_) => Err("overflow must be a string".into()),
    }
}

/// A refused or failed MCP turn as tool error text; a code leads (`context_length_exceeded:`).
/// If the message already starts with the desktop words, those are not repeated after the code.
fn turn_error_text(e: TurnError) -> String {
    match e.code {
        Some(code) => {
            let msg = e
                .message
                .strip_prefix(CONTEXT_LENGTH_EXCEEDED_TEXT)
                .and_then(|s| s.strip_prefix(": "))
                .unwrap_or(&e.message);
            format!("{code}: {msg}")
        }
        None => e.message,
    }
}

fn call_chat(state: &McpState, args: &Value) -> ToolOutcome {
    let messages_val = args
        .get("messages")
        .ok_or_else(|| "chat requires arguments.messages".to_string())?;
    let raw: Vec<ChatMessage> = serde_json::from_value(messages_val.clone())
        .map_err(|e| format!("invalid messages: {e}"))?;
    if raw.is_empty() {
        return Err("messages must not be empty".into());
    }
    if raw.len() > state.max_messages {
        return Err(format!("too many messages (max {})", state.max_messages));
    }

    check_prompt_size(&raw, state.max_prompt_chars)?;
    let requested = overflow_arg(args)?;

    let mut cfg = gen_cfg_from_args(args, state.max_tokens);
    let mut engine = state
        .engine
        .lock()
        .map_err(|_| "engine lock poisoned".to_string())?;

    let n_ctx = engine.model().config.n_ctx as usize;
    if requested == Some(Overflow::Compress) && state.compress_gated() {
        return Err(crate::compress::small_model_compress_error(state.n_params));
    }
    let mode = match resolve_overflow(requested, state.serve.overflow, &state.backend, n_ctx) {
        Overflow::Compress if state.compress_gated() => Overflow::Drop,
        m => m,
    };
    let messages = mcp_messages(
        &mut engine,
        &raw,
        mode,
        &crate::routes::server_settings_for(state.serve.compress.clamped(n_ctx), mode, n_ctx),
        &cfg,
        &|| false,
    )
    .map_err(turn_error_text)?;
    let prompt = messages_to_prompt(&engine.model().tokenizer, &messages, &[], &ToolMode::None)?;
    fit_to_room(&engine, &prompt.0, &mut cfg);

    let guard = state.metrics.begin_request();
    let out = match engine.generate_prompt(&prompt.0, &cfg) {
        Ok(o) => {
            guard.success(
                o.prompt_tokens.len() as u64,
                o.completion_tokens.len() as u64,
            );
            o
        }
        Err(e) => {
            guard.fail();
            return Err(e.to_string());
        }
    };
    Ok((out.text.trim().to_owned(), out.finish_reason))
}

fn call_complete(state: &McpState, args: &Value) -> ToolOutcome {
    let prompt_text = args
        .get("prompt")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "complete requires arguments.prompt".to_string())?;
    if prompt_text.is_empty() {
        return Err("prompt must not be empty".into());
    }
    check_prompt_len(prompt_text.len(), state.max_prompt_chars)?;

    let messages = vec![ChatMessage {
        role: "user".into(),
        content: Some(prompt_text.to_owned()),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }];
    let mut engine = state
        .engine
        .lock()
        .map_err(|_| "engine lock poisoned".to_string())?;

    let prompt = messages_to_prompt(&engine.model().tokenizer, &messages, &[], &ToolMode::None)?;
    let cfg = complete_config(state, &engine, &prompt.0, args);

    let guard = state.metrics.begin_request();
    let out = match engine.generate_prompt(&prompt.0, &cfg) {
        Ok(o) => {
            guard.success(
                o.prompt_tokens.len() as u64,
                o.completion_tokens.len() as u64,
            );
            o
        }
        Err(e) => {
            guard.fail();
            return Err(e.to_string());
        }
    };
    Ok((out.text.trim().to_owned(), out.finish_reason))
}

/// stdio `complete`'s config: the reply cap (`--max-reply-tokens`, else half the context)
/// and the room the prompt leaves, as on HTTP `/mcp`.
fn complete_config(
    state: &McpState,
    engine: &Engine,
    prompt: &artificer_core::RenderedPrompt,
    args: &Value,
) -> GenerateConfig {
    let mut cfg = gen_cfg_from_args(args, state.max_tokens);
    fit_to_room(engine, prompt, &mut cfg);
    cfg
}

fn gen_cfg_from_args(args: &Value, max_tokens_cap: usize) -> GenerateConfig {
    let max_tokens = args
        .get("max_tokens")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(artificer_core::DEFAULT_MAX_TOKENS as usize)
        .clamp(1, max_tokens_cap);
    let temperature = args
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(0.7)
        .clamp(0.0, 2.0);
    let top_p = args
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(0.95)
        .clamp(0.0, 1.0);
    let top_k = args
        .get("top_k")
        .and_then(|v| v.as_i64())
        .map(|n| n as i32)
        .unwrap_or(40)
        .clamp(0, 100_000);
    let seed = args.get("seed").and_then(|v| v.as_u64());

    GenerateConfig {
        max_tokens,
        temperature,
        top_p,
        top_k,
        stop_on_eos: true,
        seed,
        stop_token_ids: Vec::new(),
        stop_strings: {
            let mut s = vec!["\nUSER:".into(), "\nUser:".into(), "\nASSISTANT:".into()];
            for x in artificer_runtime::CHAT_CONTROL_STOP_STRINGS {
                if !s.iter().any(|y| y == *x) {
                    s.push((*x).to_owned());
                }
            }
            s
        },
    }
}

// ── State ───────────────────────────────────────────────────────────────────

/// MCP-facing engine state (stdio uses std Mutex; HTTP reuses AppState).
pub struct McpState {
    pub engine: std::sync::Mutex<Engine>,
    pub model_id: String,
    pub metrics: ServerMetrics,
    pub max_tokens: usize,
    pub max_messages: usize,
    /// Max total UTF-8 bytes of prompt text (the name is historical; it counts bytes).
    pub max_prompt_chars: usize,
    /// `artificer mcp --overflow` / `--max-reply-tokens` (0.1.2).
    serve: ServeSettings,
    /// The backend the model loaded on (the overflow default keys off `active`).
    backend: BackendStatus,
    /// Parameter count of the loaded model (0 = unknown; the small-model gate).
    n_params: u64,
    /// `ARTIFICER_ALLOW_SMALL_MODEL_COMPRESS` was set at startup.
    allow_small_compress: bool,
}

/// `artificer mcp` flags (0.1.2). `None` means the default, as on `serve`.
#[derive(Debug, Clone, Copy, Default)]
pub struct McpOptions {
    /// `--overflow`: compress on CUDA, drop on CPU (drop under 4,096) when unset.
    pub overflow: Option<Overflow>,
    /// `--max-reply-tokens`: `n_ctx / 2` when unset.
    pub max_reply_tokens: Option<usize>,
}

impl McpState {
    /// Under the small-model gate with no override (as `ChatControl::compress_gated`).
    fn compress_gated(&self) -> bool {
        crate::compress::below_compress_gate(self.n_params) && !self.allow_small_compress
    }

    pub fn from_engine(engine: Engine, model_id: String) -> Self {
        let backend = engine.backend_status().clone();
        let n_params = engine.model().n_params();
        Self {
            n_params,
            allow_small_compress: crate::compress::allow_small_model_compress_from_env(),
            engine: std::sync::Mutex::new(engine),
            model_id,
            metrics: ServerMetrics::default(),
            max_tokens: artificer_core::MAX_TOKENS_CEILING as usize,
            max_messages: 256,
            max_prompt_chars: 200_000,
            serve: ServeSettings::default(),
            backend,
        }
    }

    /// Check `opts` against the loaded model and apply them: the reply cap becomes
    /// `max_tokens`. The error is the one-line startup failure.
    pub fn configure(&mut self, opts: McpOptions) -> std::result::Result<(), String> {
        let n_ctx = self
            .engine
            .get_mut()
            .map(|e| e.model().config.n_ctx as usize)
            .map_err(|_| "engine lock poisoned".to_string())?;
        let serve = ServeSettings {
            overflow: opts.overflow,
            max_reply_tokens: opts.max_reply_tokens,
            compress: CompressSettings::default(),
            compress_at_set: false,
            summary_target_set: false,
        };
        crate::routes::check_serve_settings(&serve, &self.backend, n_ctx)?;
        if serve.overflow == Some(Overflow::Compress) && self.compress_gated() {
            return Err(small_model_flag_error(self.n_params));
        }
        self.serve = serve;
        self.max_tokens = crate::routes::reply_cap(serve.max_reply_tokens, n_ctx);
        tracing::info!(
            overflow = resolve_overflow(None, serve.overflow, &self.backend, n_ctx).as_str(),
            max_reply_tokens = self.max_tokens,
            "MCP chat settings"
        );
        Ok(())
    }
}

/// The startup error for `--overflow compress` on a model under the small-model gate.
pub(crate) fn small_model_flag_error(n_params: u64) -> String {
    format!(
        "--overflow compress is off for models under 1B parameters (this one has {n_params}); \
         use --overflow drop or error, or allow it with --allow-small-model-compress (serve) or {}=1",
        crate::compress::ALLOW_SMALL_MODEL_COMPRESS_ENV
    )
}

// ── stdio transport ─────────────────────────────────────────────────────────

/// Run MCP over stdin/stdout (newline-delimited JSON-RPC). Logging must go to stderr.
pub fn serve_stdio(state: McpState) -> Result<()> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    tracing::info!(
        "MCP stdio server ready (model_id={}, protocol={})",
        state.model_id,
        PROTOCOL_VERSION
    );

    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break; // EOF
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let resp = JsonRpcResponse::error(None, -32700, format!("Parse error: {e}"));
                write_rpc_line(&mut writer, &resp)?;
                continue;
            }
        };

        if let Some(resp) = handle_rpc(&state, req) {
            write_rpc_line(&mut writer, &resp)?;
        }
    }
    Ok(())
}

fn write_rpc_line(writer: &mut impl Write, resp: &JsonRpcResponse) -> Result<()> {
    serde_json::to_writer(&mut *writer, resp).map_err(|e| ServerError::Other(e.to_string()))?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

// ── HTTP transport ──────────────────────────────────────────────────────────

/// `POST /mcp` — one JSON-RPC request body → JSON-RPC response (or 204 for notifications).
pub async fn mcp_http(State(state): State<Arc<AppState>>, body: String) -> Response {
    let req: JsonRpcRequest = match serde_json::from_str(&body) {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(JsonRpcResponse::error(
                    None,
                    -32700,
                    format!("Parse error: {e}"),
                )),
            )
                .into_response();
        }
    };

    let method = req.method.clone();
    let cancel = Arc::new(AtomicBool::new(false));
    // Dropping this handler future (a hung-up HTTP client) stops the blocking generation.
    let _hangup = CancelOnDrop(Arc::clone(&cancel));
    // A string JSON-RPC id is also the id accepted by /v1/chat/cancel. Numeric ids use
    // their JSON representation. Id-less calls still register with an internal id, so
    // an id-less cancel always works.
    let generation_id = req.id.as_ref().map_or_else(
        || format!("mcp-{}", uuid::Uuid::new_v4()),
        |id| {
            id.as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| id.to_string())
        },
    );
    let state_bg = Arc::clone(&state);
    let result = tokio::task::spawn_blocking(move || {
        handle_rpc_from_app(&state_bg, req, &generation_id, cancel)
    })
    .await;

    match result {
        Ok(None) => {
            tracing::debug!(%method, "MCP notification");
            StatusCode::NO_CONTENT.into_response()
        }
        Ok(Some(resp)) => Json(resp).into_response(),
        Err(e) => err_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("MCP handler join error: {e}"),
        ),
    }
}

fn handle_rpc_from_app(
    state: &AppState,
    req: JsonRpcRequest,
    generation_id: &str,
    cancel: Arc<AtomicBool>,
) -> Option<JsonRpcResponse> {
    // Bridge tokio Mutex → std-style by blocking_lock for the duration of the call.
    // We implement tools/call specially so we can use AppState's engine mutex.
    let id = req.id.clone();
    let is_notification = id.is_none();

    match req.method.as_str() {
        "initialize" => Some(JsonRpcResponse::result(id, initialize_result())),
        "notifications/initialized" | "initialized" => None,
        "ping" => Some(JsonRpcResponse::result(id, json!({}))),
        "tools/list" => Some(JsonRpcResponse::result(
            id,
            tools_list_for(Some(state.max_reply_tokens())),
        )),
        "resources/list" => Some(JsonRpcResponse::result(id, json!({ "resources": [] }))),
        "prompts/list" => Some(JsonRpcResponse::result(id, prompts_list_result())),
        "prompts/get" => {
            let params = req.params.unwrap_or(json!({}));
            Some(prompts_get(id, params))
        }
        "tools/call" => {
            let params = req.params.unwrap_or(json!({}));
            Some(tools_call_app(state, id, params, generation_id, cancel))
        }
        other => {
            if is_notification {
                None
            } else {
                Some(JsonRpcResponse::error(
                    id,
                    -32601,
                    format!("Method not found: {other}"),
                ))
            }
        }
    }
}

fn tools_call_app(
    state: &AppState,
    id: Option<Value>,
    params: Value,
    generation_id: &str,
    cancel: Arc<AtomicBool>,
) -> JsonRpcResponse {
    let name = match params.get("name").and_then(|v| v.as_str()) {
        Some(n) => n.to_string(),
        None => return JsonRpcResponse::error(id, -32602, "tools/call requires params.name"),
    };
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let result = match name.as_str() {
        "chat" => call_chat_app(state, &args, generation_id, cancel),
        "complete" => call_complete_app(state, &args, generation_id, cancel),
        other => {
            return JsonRpcResponse::error(id, -32602, format!("Unknown tool: {other}"));
        }
    };

    tool_result(id, result)
}

/// The same total-content count as /v1/chat/completions (including tool-call strings).
fn check_prompt_size(messages: &[ChatMessage], cap: usize) -> std::result::Result<(), String> {
    check_prompt_len(total_content_chars(messages), cap)
}

/// `bytes` and `cap` are UTF-8 bytes (see [`crate::RequestLimits::max_prompt_chars`]).
fn check_prompt_len(bytes: usize, cap: usize) -> std::result::Result<(), String> {
    if bytes > cap {
        Err(format!("prompt too large ({bytes} bytes, max {cap})"))
    } else {
        Ok(())
    }
}

fn call_chat_app(
    state: &AppState,
    args: &Value,
    generation_id: &str,
    cancel: Arc<AtomicBool>,
) -> ToolOutcome {
    let messages_val = args
        .get("messages")
        .ok_or_else(|| "chat requires arguments.messages".to_string())?;
    let raw: Vec<ChatMessage> = serde_json::from_value(messages_val.clone())
        .map_err(|e| format!("invalid messages: {e}"))?;
    if raw.is_empty() {
        return Err("messages must not be empty".into());
    }
    if raw.len() > state.limits.max_messages {
        return Err(format!(
            "too many messages (max {})",
            state.limits.max_messages
        ));
    }
    check_prompt_size(&raw, state.limits.max_prompt_chars)?;
    let requested = overflow_arg(args)?;
    generate_app(state, &raw, args, Some(requested), generation_id, cancel)
}

fn call_complete_app(
    state: &AppState,
    args: &Value,
    generation_id: &str,
    cancel: Arc<AtomicBool>,
) -> ToolOutcome {
    let prompt_text = args
        .get("prompt")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "complete requires arguments.prompt".to_string())?;
    if prompt_text.is_empty() {
        return Err("prompt must not be empty".into());
    }
    check_prompt_len(prompt_text.len(), state.limits.max_prompt_chars)?;

    let messages = vec![ChatMessage {
        role: "user".into(),
        content: Some(prompt_text.to_owned()),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }];
    generate_app(state, &messages, args, None, generation_id, cancel)
}

/// One cancellable engine operation for either MCP tool. Register only after the engine
/// lock is held, so cancelling a queued call cannot replace the active generation's flag.
/// `overflow` is `Some(request field)` for `chat`, which follows the server's overflow
/// default; `complete` (`None`) has no history to compress or drop.
fn generate_app(
    state: &AppState,
    messages: &[ChatMessage],
    args: &Value,
    overflow: Option<Option<Overflow>>,
    generation_id: &str,
    cancel: Arc<AtomicBool>,
) -> ToolOutcome {
    let mut cfg = gen_cfg_from_args(args, state.max_reply_tokens());
    let backend = state.backend.blocking_read().clone();
    let mut engine = state.engine.blocking_lock();
    let _active = state.control.begin(generation_id, Arc::clone(&cancel));
    let owned;
    let messages = match overflow {
        Some(requested) => {
            if requested == Some(Overflow::Compress) {
                if let Some(e) = state.control.small_model_refusal() {
                    return Err(e);
                }
            }
            let mode = state.control.overflow_for(requested, &backend);
            let compress = crate::routes::server_settings_for(
                state.control.compress_settings(),
                mode,
                state.control.n_ctx(),
            );
            owned = mcp_messages(&mut engine, messages, mode, &compress, &cfg, &|| {
                cancel.load(Ordering::SeqCst)
            })
            .map_err(turn_error_text)?;
            &owned[..]
        }
        None => messages,
    };
    let prompt = messages_to_prompt(&engine.model().tokenizer, messages, &[], &ToolMode::None)?;
    fit_to_room(&engine, &prompt.0, &mut cfg);

    let guard = state.metrics.begin_request();
    match engine.generate_prompt_cancellable(
        &prompt.0,
        &cfg,
        |_| {},
        || cancel.load(Ordering::SeqCst),
    ) {
        Ok(o) => {
            guard.success(
                o.prompt_tokens.len() as u64,
                o.completion_tokens.len() as u64,
            );
            Ok((o.text.trim().to_owned(), o.finish_reason))
        }
        Err(e) => {
            guard.fail();
            Err(e.to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initialize_and_tools_list_shape() {
        // No engine needed for these methods — use a dummy state only if tools/call.
        // Test pure result builders.
        let init = initialize_result();
        assert_eq!(init["protocolVersion"], PROTOCOL_VERSION);
        assert!(init["capabilities"]["tools"].is_object());

        let tools = tools_list_result();
        let arr = tools["tools"].as_array().unwrap();
        assert!(arr.iter().any(|t| t["name"] == "chat"));
        assert!(arr.iter().any(|t| t["name"] == "complete"));
    }

    #[test]
    fn max_tokens_defaults_are_the_shared_constants() {
        let def = artificer_core::DEFAULT_MAX_TOKENS as usize;
        let ceil = artificer_core::MAX_TOKENS_CEILING as usize;
        assert_eq!(def, 1024);
        assert_eq!(ceil, 4096);
        // MCP tool args without max_tokens, and over-cap requests.
        assert_eq!(gen_cfg_from_args(&json!({}), ceil).max_tokens, def);
        assert_eq!(
            gen_cfg_from_args(&json!({"max_tokens": 100_000}), ceil).max_tokens,
            ceil
        );
        assert_eq!(crate::config::RequestLimits::default().max_tokens, ceil);
        assert_eq!(artificer_runtime::GenerateConfig::default().max_tokens, def);
        // OpenAI-style chat request without max_tokens.
        let req: crate::api_types::ChatCompletionRequest =
            serde_json::from_value(json!({"messages": [{"role": "user", "content": "hi"}]}))
                .unwrap();
        assert_eq!(req.max_tokens, def);
        // Advertised default in the tool schema matches.
        let tools = tools_list_result().to_string();
        assert!(tools.contains(&format!("(default {def})")));
    }

    #[test]
    fn method_not_found() {
        // Build a minimal McpState without loading a real model by not calling tools.
        // handle_rpc for unknown method with id:
        // We can't easily construct McpState without Engine — test response builder only.
        let resp = JsonRpcResponse::error(Some(json!(1)), -32601, "Method not found: foo");
        assert_eq!(resp.error.unwrap().code, -32601);
    }

    #[test]
    fn prompts_get_unknown() {
        let resp = prompts_get(Some(json!(1)), json!({"name": "nope"}));
        assert!(resp.error.is_some());
    }

    #[test]
    fn prompts_get_chat() {
        let resp = prompts_get(
            Some(json!(1)),
            json!({"name": "chat", "arguments": {"message": "hello"}}),
        );
        let result = resp.result.unwrap();
        assert_eq!(result["messages"][0]["content"]["text"], "hello");
    }
}

#[cfg(test)]
mod tests_0_1_2 {
    use super::*;

    fn msgs(contents: &[&str]) -> Vec<ChatMessage> {
        contents
            .iter()
            .map(|c| ChatMessage {
                role: "user".into(),
                content: Some((*c).to_owned()),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            })
            .collect()
    }

    #[test]
    fn mcp_prompt_cap_counts_utf8_bytes_and_says_so() {
        // `complete` checks the prompt string's byte length.
        assert!(check_prompt_len("ééééé".len(), 10).is_ok());
        assert_eq!(
            check_prompt_len("éééééé".len(), 10).unwrap_err(),
            "prompt too large (12 bytes, max 10)"
        );
        // `chat` sums message bytes: 5 + 6 = 11 bytes, 8 characters.
        assert!(check_prompt_size(&msgs(&["ééééé"]), 10).is_ok());
        assert_eq!(
            check_prompt_size(&msgs(&["abcde", "日本"]), 10).unwrap_err(),
            "prompt too large (11 bytes, max 10)"
        );
    }

    #[test]
    fn tool_result_marks_finish_reason_and_keeps_errors_unmarked() {
        for (finish, want) in [
            (FinishReason::Stop, "stop"),
            (FinishReason::Length, "length"),
            (FinishReason::Cancelled, "cancelled"),
        ] {
            let resp =
                serde_json::to_value(tool_result(Some(json!(7)), Ok(("partial".into(), finish))))
                    .unwrap();
            let result = &resp["result"];
            assert_eq!(result["isError"], false, "{resp}");
            assert_eq!(result["content"][0]["text"], "partial", "{resp}");
            assert_eq!(result["_meta"]["artificer/finish_reason"], want, "{resp}");
        }
        let resp = serde_json::to_value(tool_result(Some(json!(8)), Err("boom".into()))).unwrap();
        assert_eq!(resp["result"]["isError"], true, "{resp}");
        assert!(resp["result"].get("_meta").is_none(), "{resp}");
    }
}

/// 0.1.2: the `chat` tool's `overflow` argument and the reply cap in `tools/list`.
#[cfg(test)]
mod mcp_chat_overflow_tests {
    use super::*;

    #[test]
    fn tools_list_carries_the_overflow_enum_and_the_reply_cap() {
        let v = tools_list_for(Some(512));
        let tools = v["tools"].as_array().unwrap();
        let chat = tools.iter().find(|t| t["name"] == "chat").unwrap();
        let props = &chat["inputSchema"]["properties"];
        assert_eq!(
            props["overflow"]["enum"],
            json!(["compress", "drop", "error"])
        );
        for t in tools {
            let m = &t["inputSchema"]["properties"]["max_tokens"];
            assert_eq!(m["maximum"], 512, "{t}");
            assert_eq!(
                m["description"],
                "Max new tokens (default 1024, max 512 for this model)"
            );
        }
        let complete = tools.iter().find(|t| t["name"] == "complete").unwrap();
        assert!(complete["inputSchema"]["properties"]
            .get("overflow")
            .is_none());
        // Without a known cap the schema has no maximum.
        let v = tools_list_for(None);
        assert!(v["tools"][0]["inputSchema"]["properties"]["max_tokens"]
            .get("maximum")
            .is_none());
    }

    #[test]
    fn the_overflow_argument_is_parsed_like_the_request_field() {
        assert_eq!(overflow_arg(&json!({})), Ok(None));
        assert_eq!(overflow_arg(&json!({"overflow": null})), Ok(None));
        assert_eq!(
            overflow_arg(&json!({"overflow": "error"})),
            Ok(Some(Overflow::Error))
        );
        assert!(overflow_arg(&json!({"overflow": "trim"})).is_err());
        assert!(overflow_arg(&json!({"overflow": 1})).is_err());
    }

    #[test]
    fn the_mcp_cap_clamps_max_tokens() {
        assert_eq!(
            gen_cfg_from_args(&json!({"max_tokens": 9000}), 300).max_tokens,
            300
        );
        assert_eq!(gen_cfg_from_args(&json!({}), 300).max_tokens, 300);
        assert_eq!(
            gen_cfg_from_args(&json!({"max_tokens": 20}), 300).max_tokens,
            20
        );
    }
}

/// stdio `complete` gets the reply cap and the room left, as
/// HTTP `/mcp` does.
#[cfg(test)]
mod stdio_complete_reply_cap_tests {
    use super::*;

    #[test]
    fn stdio_complete_is_held_to_the_reply_cap_and_the_room_left() {
        let Some(p) = crate::test_common::test_model("tiny-vicuna-1b.q4_k_m.gguf") else {
            return;
        };
        let mut s = McpState::from_engine(Engine::load(&p).unwrap(), "t".into());
        s.configure(McpOptions {
            overflow: None,
            max_reply_tokens: None,
        })
        .unwrap();
        let engine = s.engine.lock().unwrap();
        let prompt_for = |text: &str| {
            let m = vec![ChatMessage {
                role: "user".into(),
                content: Some(text.to_owned()),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }];
            messages_to_prompt(&engine.model().tokenizer, &m, &[], &ToolMode::None)
                .unwrap()
                .0
        };
        // Default cap: half of the 2,048 context.
        let short = prompt_for("Say OK.");
        let cfg = complete_config(&s, &engine, &short, &json!({"max_tokens": 9000}));
        assert_eq!(cfg.max_tokens, 1024);
        // A long prompt: the room it leaves.
        let long = prompt_for(&"hello ".repeat(1500));
        let n = long.encode(&engine.model().tokenizer, true).unwrap().len();
        assert!(n > 1024 && n < 2048, "{n}");
        let cfg = complete_config(&s, &engine, &long, &json!({"max_tokens": 9000}));
        assert_eq!(cfg.max_tokens, 2048 - n);
        drop(engine);
        // --max-reply-tokens.
        s.configure(McpOptions {
            overflow: None,
            max_reply_tokens: Some(64),
        })
        .unwrap();
        let engine = s.engine.lock().unwrap();
        let cfg = complete_config(&s, &engine, &short, &json!({"max_tokens": 9000}));
        assert_eq!(cfg.max_tokens, 64);
    }

    #[test]
    fn the_chat_overflow_description_names_the_small_context_default() {
        assert!(OVERFLOW_ARG_DESCRIPTION.ends_with(
            "Default: the server's --overflow, else compress on CUDA and drop on CPU (drop \
             below a 4,096-token context)."
        ));
    }

    fn call(s: &McpState, args: Value) -> Value {
        let req: JsonRpcRequest = serde_json::from_value(json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "chat", "arguments": args}
        }))
        .unwrap();
        serde_json::to_value(handle_rpc(s, req).unwrap()).unwrap()
    }

    fn pairs(n: usize, words: usize) -> Vec<Value> {
        let mut v = vec![json!({"role": "system", "content": "You are terse."})];
        for i in 0..n {
            let w = |t: &str| {
                (0..words)
                    .map(|k| format!("{t}{i}w{k}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            v.push(json!({"role": "user", "content": w("u")}));
            v.push(json!({"role": "assistant", "content": w("a")}));
        }
        v.push(json!({"role": "user", "content": "Say OK."}));
        v
    }

    #[test]
    fn stdio_chat_takes_the_overflow_paths() {
        // stdio `artificer mcp` chat through `mcp_messages`: default drop over the
        // trigger, error refusal, latest-too-long, a chat with no user turn, row 3.
        let Some(p) = crate::test_common::test_model("tiny-vicuna-1b.q4_k_m.gguf") else {
            return;
        };
        let mut s = McpState::from_engine(Engine::load(&p).unwrap(), "t".into());
        s.configure(McpOptions {
            overflow: None,
            max_reply_tokens: None,
        })
        .unwrap();
        let long = pairs(13, 100);
        let r = call(
            &s,
            json!({"messages": long, "max_tokens": 2, "temperature": 0}),
        );
        assert_eq!(r["result"]["isError"], false, "{r}");
        let r = call(
            &s,
            json!({"messages": long, "max_tokens": 2, "overflow": "error"}),
        );
        assert_eq!(r["result"]["isError"], true, "{r}");
        let t = r["result"]["content"][0]["text"].as_str().unwrap();
        assert!(t.starts_with("context_length_exceeded: the chat"), "{t}");
        let huge = "hello ".repeat(9000);
        let r = call(
            &s,
            json!({"messages": [{"role": "user", "content": huge}], "max_tokens": 2}),
        );
        let t = r["result"]["content"][0]["text"].as_str().unwrap();
        assert!(t.contains("the latest message is too long"), "{t}");
        let r = call(
            &s,
            json!({"messages": [{"role": "system", "content": "Say OK."}], "max_tokens": 2}),
        );
        assert_eq!(r["result"]["isError"], false, "{r}");
        let r = call(
            &s,
            json!({"messages": long, "max_tokens": 2, "overflow": "compress"}),
        );
        let t = r["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            t.starts_with("compress needs a context of at least 4,096"),
            "{t}"
        );
    }
}
