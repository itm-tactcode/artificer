//! OpenAI-compatible request/response JSON shapes (including tools / function calling).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::thinking::Thinking;

// ── Messages ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    /// Present on assistant turns that requested tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Present on `role: "tool"` messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Optional tool/function name (legacy function-calling / tool messages).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

// ── Tools ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Tool {
    #[serde(rename = "type")]
    pub type_: String,
    pub function: FunctionDef,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FunctionDef {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    /// JSON Schema object for parameters (OpenAI `parameters`).
    #[serde(default)]
    pub parameters: Option<Value>,
}

/// OpenAI `tool_choice`: `"none"` | `"auto"` | `"required"` | `{ "type":"function", "function": { "name": "..." } }`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ToolChoice {
    Mode(String),
    Named(ToolChoiceNamed),
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolChoiceNamed {
    #[serde(rename = "type")]
    pub type_: String,
    pub function: ToolChoiceFunction,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolChoiceFunction {
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub type_: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    /// JSON-encoded arguments object (OpenAI wire format: string, not object).
    pub arguments: String,
}

// ── Request ─────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopValue {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopValue>,
    /// OpenAI tools (function definitions).
    #[serde(default)]
    pub tools: Option<Vec<Tool>>,
    #[serde(default)]
    pub tool_choice: Option<ToolChoice>,
    /// Legacy alias: single function (mapped to tools when `tools` is absent).
    #[serde(default)]
    pub functions: Option<Vec<FunctionDef>>,
    #[serde(default)]
    pub function_call: Option<Value>,
    /// Artificer extension: what to do when the chat reaches the trigger setting, 80% of
    /// the context by default (`"compress"`, `"drop"` or `"error"`). Absent: the server's
    /// default (`serve --overflow`, else compress on CUDA and drop on CPU) applies once the
    /// chat is over the trigger; a chat under it is served exactly as before.
    #[serde(default)]
    pub overflow: Option<String>,
    /// Artificer extension (needs `overflow`): a summary of earlier turns that the client
    /// already dropped from `messages`. Rendered as a user-role context block after the
    /// system messages, never with system authority. Capped at 30% of the model's context in
    /// tokens (a loose byte pre-check, 16 bytes per token, runs before the tokenizer as a DoS guard); over the cap the
    /// request gets a 400 that states the limit and the size received, before any model call.
    /// Its bytes also count toward the 200,000-byte prompt cap in every overflow mode,
    /// including `error`.
    #[serde(default)]
    pub history_summary: Option<String>,
    /// Artificer extension (needs `overflow`): an -set summary budget (at least 128).
    /// The server uses `min(summary_budget, round(0.20 * n_ctx), room_left)` in place of
    /// `min(round(0.15 * n_ctx), 2048, room_left)`.
    #[serde(default)]
    pub summary_budget: Option<u64>,
    /// Artificer extension: the trigger for compress and drop, as a share of n_ctx
    /// (0.50-0.90, default 0.80 or `serve --compress-at`). Ignored under `error`.
    #[serde(default)]
    pub compress_at: Option<f64>,
    /// Artificer extension: the summary's ceiling as a share of n_ctx (0.05-0.30, default
    /// 0.20 or `serve --summary-target`). Used by compress only.
    #[serde(default)]
    pub summary_target: Option<f64>,
    /// Artificer extension (Ollama style): `false` turns thinking off for this request,
    /// `true` leaves it to the model. Kept as raw JSON and checked by [`crate::thinking`], so a
    /// wrong type is a 400 in the server's error shape, not axum's 422 plain text.
    #[serde(default, deserialize_with = "crate::thinking::present_value")]
    pub think: Option<Value>,
    /// Artificer extension (llama.cpp style): an object whose only accepted key is the bool
    /// `enable_thinking`. Only that bool is ever used; the object is never given to the template.
    #[serde(default, deserialize_with = "crate::thinking::present_value")]
    pub chat_template_kwargs: Option<Value>,
    /// Artificer extension (OpenAI style): `"none"` turns thinking off; `"low"`, `"medium"`
    /// and `"high"` leave it to the model. Any other value is a 400.
    #[serde(default, deserialize_with = "crate::thinking::present_value")]
    pub reasoning_effort: Option<Value>,
    /// The three fields above, resolved by [`crate::thinking::resolve`] at the top of the chat
    /// handler. Never read from the wire.
    #[serde(skip)]
    pub thinking: Thinking,
    /// Images from `image_url` content parts (0.2.0 vision), checked at intake; each one's
    /// place in its message text is an image slot ([`crate::vision`]). Never read from the
    /// wire (the HTTP handler fills it) and never serialized.
    #[serde(skip)]
    pub images: Option<std::sync::Arc<crate::vision::RequestImages>>,
}

fn default_max_tokens() -> usize {
    artificer_core::DEFAULT_MAX_TOKENS as usize
}

// ── Response ────────────────────────────────────────────────────────────────

#[derive(Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
    /// Additive Artificer extension: prefill/decode timing (see `routes::timings_json`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<Value>,
    /// Additive top-level outcome: finish_reason, max_tokens, tokens, thinking_ms, …
    #[serde(flatten)]
    pub outcome: Outcome,
    /// Artificer overflow handling: `{replaced_messages, summary, kept_messages}` when this
    /// turn compressed the history.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compressed: Option<Value>,
    /// Artificer overflow handling: leading non-system messages dropped (0 when none).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trimmed_messages: Option<usize>,
    /// Why a Compress turn was served with Drop instead.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compress_fallback: Option<&'static str>,
}

#[derive(Serialize)]
pub struct Choice {
    pub index: u32,
    pub message: ResponseMessage,
    pub finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
pub struct ResponseMessage {
    pub role: &'static str,
    /// OpenAI sends `null` when the assistant only returned `tool_calls`.
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

/// OpenAI `usage` (unchanged shape).
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Usage {
    pub prompt_tokens: usize,
    /// Every sampled token, thinking included (this is what `max_tokens` limits).
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

impl Usage {
    pub fn from_output(out: &artificer_runtime::GenerateOutput) -> Self {
        Self {
            prompt_tokens: out.prompt_tokens.len(),
            completion_tokens: out.completion_tokens.len(),
            total_tokens: out.prompt_tokens.len() + out.completion_tokens.len(),
        }
    }
}

/// Completion token split. `total == thinking + answer == usage.completion_tokens`.
#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct TokenCounts {
    pub thinking: usize,
    pub answer: usize,
    pub total: usize,
}

/// Top-level Artificer outcome fields on the non-streaming response and on the final
/// streaming chunk (additive; OpenAI clients ignore them). The UI reads only these.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Outcome {
    /// `"stop"` | `"length"` | `"user"` (cancelled) | `"error"`.
    pub finish_reason: &'static str,
    /// Effective cap for this request; it counts thinking tokens too.
    pub max_tokens: usize,
    pub tokens: TokenCounts,
    /// First generated token → `</think>` (or the end if it never closed), prefill
    /// excluded. `0` when there was no thinking.
    pub thinking_ms: f64,
    /// Prompt prefill wall time.
    pub prefill_ms: f64,
    /// `finish_reason == "length"` while the model was still thinking.
    pub limit_hit_in_thinking: bool,
    /// The prompt ended inside an open <think> block (the template opened thinking), so the
    /// reply starts in thinking. Server-side input to the tool-call span rule; not serialized.
    #[serde(skip)]
    pub prompt_opens_think: bool,
    /// Present when `finish_reason == "error"`: `{"message": …, "type": "server_error"}`
    /// (OpenAI error shape, so existing clients surface the message). A refusal with a code
    /// (`context_length_exceeded`) has `type: "invalid_request_error"`, as its non-stream 400.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorInfo>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ErrorInfo {
    pub message: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    /// OpenAI-style error code, e.g. `context_length_exceeded` (absent when there is none).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<&'static str>,
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

impl Outcome {
    pub fn from_output(out: &artificer_runtime::GenerateOutput, max_tokens: usize) -> Self {
        use artificer_runtime::FinishReason;
        let total = out.completion_tokens.len();
        let thinking = out.thinking.tokens.min(total);
        Self {
            finish_reason: match out.finish_reason {
                FinishReason::Stop => "stop",
                FinishReason::Length => "length",
                FinishReason::Cancelled => "user",
            },
            max_tokens,
            tokens: TokenCounts {
                thinking,
                answer: total - thinking,
                total,
            },
            thinking_ms: round3(out.thinking.ms.unwrap_or(0.0)),
            prefill_ms: round3(out.timings.prefill_ms),
            limit_hit_in_thinking: out.limit_hit_in_thinking(),
            prompt_opens_think: out.prompt_opens_think,
            error: None,
        }
    }

    /// Generation failed; no reliable counts.
    pub fn error(max_tokens: usize, message: impl Into<String>) -> Self {
        Self {
            finish_reason: "error",
            max_tokens,
            tokens: TokenCounts {
                thinking: 0,
                answer: 0,
                total: 0,
            },
            thinking_ms: 0.0,
            prefill_ms: 0.0,
            limit_hit_in_thinking: false,
            prompt_opens_think: false,
            error: Some(ErrorInfo {
                message: message.into(),
                kind: "server_error",
                code: None,
            }),
        }
    }

    /// [`Self::error`] with an OpenAI-style `code` (`context_length_exceeded`). With a code,
    /// `type` is `invalid_request_error`, the same as the non-stream 400.
    pub fn error_with_code(
        max_tokens: usize,
        message: impl Into<String>,
        code: Option<&'static str>,
    ) -> Self {
        let mut o = Self::error(max_tokens, message);
        if let Some(e) = o.error.as_mut() {
            e.code = code;
            if code.is_some() {
                e.kind = "invalid_request_error";
            }
        }
        o
    }

    /// OpenAI `choices[0].finish_reason` for this outcome (`stop` / `length`).
    pub fn openai_finish_reason(&self) -> &'static str {
        if self.finish_reason == "length" {
            "length"
        } else {
            "stop"
        }
    }
}

#[derive(Serialize)]
pub struct ModelList {
    pub object: &'static str,
    pub data: Vec<ModelCard>,
}

#[derive(Serialize)]
pub struct ModelCard {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
    /// The chat template's generation prompt ends inside an open `<think>`, so every
    /// reply starts in thinking (Nemotron). Derived from an actual template render.
    pub template_opens_think: bool,
    /// Context length the loaded model runs with (positions), for client-side reply-length
    /// presets.
    pub n_ctx: usize,
    /// Values accepted in the request's `overflow` field.
    pub overflow_modes: [&'static str; 3],
    /// Backend the model is running on: `"cpu"` or `"cuda"`.
    pub backend: &'static str,
    /// The mode a request without `overflow` gets: `serve --overflow`, else compress on
    /// CUDA and drop on CPU (drop below a 4,096-token context).
    pub overflow: &'static str,
    /// Largest `max_tokens` a reply gets: `serve --max-reply-tokens`, else `n_ctx / 2`.
    pub max_reply_tokens: usize,
    /// The server's trigger share and its tokens (`floor(compress_at * n_ctx)`).
    pub compress_at: f64,
    pub compress_at_tokens: usize,
    /// The server's summary ceiling share and its tokens (`round(summary_target * n_ctx)`).
    pub summary_target: f64,
    pub summary_target_tokens: usize,
    /// Additive (0.2.0): the vision projector's facts and image limits while one is loaded
    /// (`serve --mmproj`); absent otherwise. Never a path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<Value>,
}
