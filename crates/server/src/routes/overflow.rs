//! `POST /v1/chat/completions` with the Artificer `overflow` field (0.1.2): compress or
//! drop the history when the prompt is over 80% of the context, then answer the latest
//! user turn in the same request. The planning is in [`crate::compress`]; this file runs it
//! on the engine and reports it on the wire:
//!
//! - stream: `artificer_status {phase, elapsed_ms, read, input_tokens, tokens, budget}`
//!   chunks while the summary is read and written (at most every 2 s, from the cancel check
//!   and the token callback, so `crates/core` is untouched), one `artificer_compressed
//!   {replaced_messages, summary, kept_messages}` chunk before any reply token, and
//!   `trimmed_messages` / `compress_fallback` on the final chunk;
//! - non-stream: the same objects as top-level fields of the response.
//!
//! Skip (`POST /v1/chat/skip`) sets a separate flag that only the summary's stop check
//! reads; the turn falls back to Drop and is still answered, with `compress_fallback:
//! "skipped"`. A Stop (`/v1/chat/cancel`) or a hang-up during the summary also ends the
//! summary that way, reported as `"cancelled"`. Whatever the summary's outcome, stale
//! Stop/Skip state is cleared when it returns, and a closing `artificer_status
//! {"phase":"done"}` follows, so a late Skip can never stop the reply. A Stop during the
//! reply stops it as usual.

use std::cell::{Cell, RefCell};
use std::time::Instant;

use artificer_core::RenderedPrompt;

use super::*;
use crate::compress::{
    self, CompressSettings, Counter, Decision, Fallback, Overflow, Split, SummaryEnd,
};

/// Heartbeat period for `artificer_status` while compressing.
const HEARTBEAT: Duration = Duration::from_secs(2);

/// One overflow-handled request, validated and ready for the engine.
struct Job {
    mode: Overflow,
    summary: Option<String>,
    /// The request's `summary_budget` override (already checked to be at least 128).
    budget_override: Option<usize>,
    split: Split,
    /// Leading non-system messages dropped to fit the request caps (count, chars).
    pre_trimmed: usize,
    tools: Vec<Tool>,
    tool_mode: ToolMode,
    cfg: GenerateConfig,
}

/// What the overflow handling did, for the response.
#[derive(Default)]
struct Report {
    compressed: Option<serde_json::Value>,
    trimmed_messages: Option<usize>,
    fallback: Option<&'static str>,
    /// A summary was lost while compressing: a chunk's calls failed even after the retry,
    /// so its summary is missing (`summary_failed` on the final chunk, so the client can
    /// tell the user; F5 notice). Not set when a retry succeeded or a piece was kept.
    summary_failed: bool,
}

impl Report {
    /// A summary stopped by a Skip is reported as `"skipped"`, apart from a Stop's
    /// `"cancelled"`. Only a `"cancelled"` fallback is relabelled.
    fn label_skip(&mut self, skipped: bool) {
        if skipped && self.fallback == Some(Fallback::Cancelled.as_str()) {
            self.fallback = Some(Fallback::Skipped.as_str());
        }
    }

    fn extra(&self) -> serde_json::Map<String, serde_json::Value> {
        let mut m = serde_json::Map::new();
        if let Some(n) = self.trimmed_messages {
            m.insert("trimmed_messages".into(), n.into());
        }
        if let Some(f) = self.fallback {
            m.insert("compress_fallback".into(), f.into());
        }
        if self.summary_failed {
            m.insert("summary_failed".into(), true.into());
        }
        m
    }
}

/// The request's Stop and Skip flags, by phase: the summary stops on either, the reply
/// only on Stop. `gone` is the client hang-up (closed stream / dropped handler).
#[derive(Clone, Default)]
struct PhaseFlags {
    cancel: Arc<AtomicBool>,
    skip: Arc<AtomicBool>,
    /// Set by [`Self::reset`] when a Skip, and no Stop, was pending as the summary returned.
    skipped: Arc<AtomicBool>,
}

impl PhaseFlags {
    fn summary_stopped(&self, gone: bool) -> bool {
        gone || self.cancel.load(Ordering::SeqCst) || self.skip.load(Ordering::SeqCst)
    }
    fn reply_stopped(&self, gone: bool) -> bool {
        gone || self.cancel.load(Ordering::SeqCst)
    }
    /// After the summary returns: a Stop or Skip that landed during it was for it.
    fn reset(&self) {
        let cancel = self.cancel.swap(false, Ordering::SeqCst);
        let skip = self.skip.swap(false, Ordering::SeqCst);
        if skip && !cancel {
            self.skipped.store(true, Ordering::SeqCst);
        }
    }
    /// A Skip (not a Stop) was pending when the summary returned.
    fn was_skipped(&self) -> bool {
        self.skipped.load(Ordering::SeqCst)
    }
}

/// Events the overflow handling emits before the reply.
enum Note {
    Status(serde_json::Value),
    Compressed(serde_json::Value),
}

/// What the overflow handling needs from the engine (a fake one in tests).
pub(super) trait TurnEngine {
    fn n_ctx(&self) -> usize;
    /// The GGUF chat template, for the no-thinking switch.
    fn chat_template(&self) -> Option<&str>;
    /// Rendered prompt tokens on the model's own template.
    fn count_prompt(
        &self,
        messages: &[ChatMessage],
        tools: &[Tool],
        mode: &ToolMode,
    ) -> Result<usize, String>;
    fn count_text(&self, text: &str) -> usize;
    fn head_tail(&self, text: &str, head: usize, tail: usize) -> (String, String);
    /// Run the summarizer on `messages` (no tools). `on_token` runs per sampled token,
    /// `is_cancelled` during prefill and before every sampling step.
    fn summarize(
        &mut self,
        messages: &[ChatMessage],
        cfg: &GenerateConfig,
        on_token: &mut dyn FnMut(),
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<SummaryOut, String>;
}

/// The summary generation's result.
pub(super) struct SummaryOut {
    pub text: String,
    pub finish: FinishReason,
    pub prompt_opens_think: bool,
    pub tokens: usize,
}

impl TurnEngine for Engine {
    fn n_ctx(&self) -> usize {
        self.model().config.n_ctx as usize
    }

    fn chat_template(&self) -> Option<&str> {
        self.model().tokenizer.chat_template.as_deref()
    }

    fn count_prompt(
        &self,
        messages: &[ChatMessage],
        tools: &[Tool],
        mode: &ToolMode,
    ) -> Result<usize, String> {
        let tok = &self.model().tokenizer;
        let (p, _) = messages_to_prompt(tok, messages, tools, mode)?;
        // Image slots count their positions from geometry (no decode or encode); a prompt
        // without images counts its tokens exactly as before.
        crate::vision::count_positions(tok, &p).map_err(|e| e.to_string())
    }

    fn count_text(&self, text: &str) -> usize {
        let tok = &self.model().tokenizer;
        tok.encode(text, false)
            .map(|ids| ids.len())
            .unwrap_or(text.len() / 4)
    }

    fn head_tail(&self, text: &str, head: usize, tail: usize) -> (String, String) {
        let tok = &self.model().tokenizer;
        match tok.encode(text, false) {
            Ok(ids) if ids.len() > head + tail => (
                tok.decode(&ids[..head], false),
                tok.decode(&ids[ids.len() - tail..], false),
            ),
            _ => (text.to_owned(), String::new()),
        }
    }

    fn summarize(
        &mut self,
        messages: &[ChatMessage],
        cfg: &GenerateConfig,
        on_token: &mut dyn FnMut(),
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<SummaryOut, String> {
        let ids = {
            let tok = &self.model().tokenizer;
            // The template's own think-off cue (Qwen3 `<think>\n\n</think>\n\n`, Nemotron
            // `<think></think>`); the prefill below is only a fallback for a template that
            // still ends inside an open `<think>`.
            let (prompt, _) = crate::prompt::messages_to_prompt_with(
                tok,
                messages,
                &[],
                &ToolMode::None,
                Some(false),
            )?;
            let mut ids = prompt.encode(tok, true).map_err(|e| e.to_string())?;
            let prefill = tok
                .encode_segments(
                    &[artificer_core::Segment::Template(SUMMARIZER_THINK_PREFILL)],
                    false,
                )
                .map_err(|e| e.to_string())?;
            prefill_empty_think(
                &mut ids,
                tok.token_id("<think>"),
                tok.token_id("</think>"),
                &prefill,
            );
            ids
        };
        let out = self.generate_tokens_cancellable(&ids, cfg, |_| on_token(), is_cancelled);
        // The summary prompt is not part of the chat: the next chat turn starts cold.
        self.invalidate_prefix_cache();
        let out = out.map_err(|e| e.to_string())?;
        Ok(SummaryOut {
            text: out.text,
            finish: out.finish_reason,
            prompt_opens_think: out.prompt_opens_think,
            tokens: out.completion_tokens.len(),
        })
    }
}

/// Fallback template text appended to the summarizer prompt when, even rendered with
/// `enable_thinking=false`, it still ends inside an open `<think>` (a template that ignores
/// the flag but opens thinking, like Nemotron's default `<|im_start|>assistant\n<think>\n`):
/// it closes an empty think block so the summary budget goes to the summary, not to
/// thinking. Only the summarizer call is prefilled; normal chat turns keep thinking.
pub(super) const SUMMARIZER_THINK_PREFILL: &str = "\n</think>\n\n";

/// Append `prefill` (the tokens of [`SUMMARIZER_THINK_PREFILL`]) to the summarizer prompt
/// `ids` when they end inside an open think block, by the same rule
/// [`artificer_runtime::ThinkTracker`] uses. Returns whether it was appended.
pub(super) fn prefill_empty_think(
    ids: &mut Vec<u32>,
    open: Option<u32>,
    close: Option<u32>,
    prefill: &[u32],
) -> bool {
    if !artificer_runtime::ThinkTracker::with_ids(open, close, ids).starts_inside() {
        return false;
    }
    ids.extend_from_slice(prefill);
    true
}

/// For a request with thinking off: the tokens to put after the rendered reply prompt, the
/// same fallback the summarizer uses ([`SUMMARIZER_THINK_PREFILL`]). Empty unless the prompt,
/// rendered with `enable_thinking=false`, still ends inside an open think block (a template
/// that ignores the flag but opens thinking). Templates that read the flag already close the
/// block themselves, and templates with no think tokens never match, so for them this is
/// always empty and the request runs exactly as without the switch.
pub(crate) fn think_off_extra(
    tok: &artificer_core::Tokenizer,
    prompt: &RenderedPrompt,
    thinking: Thinking,
) -> Result<Vec<u32>, String> {
    if thinking != Thinking::Off {
        return Ok(Vec::new());
    }
    let mut ids = prompt.encode(tok, true).map_err(|e| e.to_string())?;
    let prefill = tok
        .encode_segments(
            &[artificer_core::Segment::Template(SUMMARIZER_THINK_PREFILL)],
            false,
        )
        .map_err(|e| e.to_string())?;
    let before = ids.len();
    prefill_empty_think(
        &mut ids,
        tok.token_id("<think>"),
        tok.token_id("</think>"),
        &prefill,
    );
    Ok(ids.split_off(before))
}

/// Generate the reply for `prompt` followed by `extra` (see [`think_off_extra`]). With no
/// extra tokens and no images this is exactly [`Engine::generate_prompt_cancellable`]. When the
/// request has images and its prompt still holds image slots (the overflow handling may have
/// dropped every image turn), the images are encoded and spliced in
/// ([`crate::vision::generate_with_images`]).
pub(crate) fn generate_reply<F, C>(
    engine: &mut Engine,
    prompt: &RenderedPrompt,
    extra: &[u32],
    images: Option<&crate::vision::RequestImages>,
    cfg: &GenerateConfig,
    on_token: F,
    is_cancelled: C,
) -> artificer_runtime::Result<artificer_runtime::GenerateOutput>
where
    F: FnMut(StreamEvent),
    C: FnMut() -> bool,
{
    if let Some(images) = images.filter(|_| crate::vision::prompt_has_images(prompt)) {
        return crate::vision::generate_with_images(
            engine,
            prompt,
            extra,
            images,
            cfg,
            on_token,
            is_cancelled,
        );
    }
    if extra.is_empty() {
        return engine.generate_prompt_cancellable(prompt, cfg, on_token, is_cancelled);
    }
    let mut ids = prompt.encode(&engine.model().tokenizer, true)?;
    ids.extend_from_slice(extra);
    engine.generate_tokens_cancellable(&ids, cfg, on_token, is_cancelled)
}

/// [`Counter`] over a [`TurnEngine`] with the request's tools.
struct Counted<'a, E: ?Sized> {
    engine: &'a E,
    tools: &'a [Tool],
    mode: &'a ToolMode,
}

impl<E: TurnEngine + ?Sized> Counter for Counted<'_, E> {
    fn n_ctx(&self) -> usize {
        self.engine.n_ctx()
    }
    fn count_prompt(&self, messages: &[ChatMessage]) -> Result<usize, String> {
        self.engine.count_prompt(messages, self.tools, self.mode)
    }
    fn count_text(&self, text: &str) -> usize {
        self.engine.count_text(text)
    }
    fn head_tail(&self, text: &str, head: usize, tail: usize) -> (String, String) {
        self.engine.head_tail(text, head, tail)
    }
}

fn bad_request(msg: impl Into<String>) -> Response {
    err_response(StatusCode::BAD_REQUEST, msg.into())
}

/// OpenAI's error code for a prompt that can't fit the context (HTTP 400; on a stream, the
/// error final chunk's `error.code`).
pub(super) const CONTEXT_LENGTH_EXCEEDED: &str = "context_length_exceeded";

/// A turn the route refuses or fails before the reply: the status, an OpenAI-style `code`
/// when there is one, and the message.
#[derive(Debug)]
pub(crate) struct TurnError {
    pub(crate) status: StatusCode,
    pub(crate) code: Option<&'static str>,
    pub(crate) message: String,
}

impl From<(StatusCode, String)> for TurnError {
    fn from((status, message): (StatusCode, String)) -> Self {
        Self {
            status,
            code: None,
            message,
        }
    }
}

impl TurnError {
    fn context_exceeded(message: String) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code: Some(CONTEXT_LENGTH_EXCEEDED),
            message,
        }
    }

    fn response(self) -> Response {
        err_response_code(self.status, self.code, self.message)
    }
}

/// Every `context_length_exceeded` message starts with the runtime's words, which the
/// desktop matches for its "too long for the model" notice (`app-state.js`
/// `CONTEXT_OVERFLOW`).
pub(crate) const CONTEXT_LENGTH_EXCEEDED_TEXT: &str = "context length exceeded";

/// The latest turn with the system messages can't fit next to the reply reserve,
/// in any mode.
fn latest_too_long_error(need: usize, n_ctx: usize) -> TurnError {
    TurnError::context_exceeded(format!(
        "{CONTEXT_LENGTH_EXCEEDED_TEXT}: the latest message is too long for the context: \
         {need} tokens with the system messages, plus {} reserved for the reply, is more \
         than n_ctx={n_ctx}",
        compress::REPLY_RESERVE
    ))
}

/// `overflow: "error"`: the chat no longer fits next to the reply reserve.
fn chat_too_long_error(tokens: usize, n_ctx: usize) -> TurnError {
    TurnError::context_exceeded(format!(
        "{CONTEXT_LENGTH_EXCEEDED_TEXT}: the chat no longer fits the context: {tokens} prompt \
         tokens, plus {} reserved for the reply, is more than n_ctx={n_ctx}; shorten the \
         chat, or send \"overflow\": \"drop\" (or \"compress\" with a context of 4,096 or \
         more)",
        compress::REPLY_RESERVE
    ))
}

/// A chat with no user message (nothing to drop or summarize) that can't fit next to the
/// reply reserve: the same 400 as the other too-long cases, not the runtime's 500.
fn no_user_too_long_error(tokens: usize, n_ctx: usize) -> TurnError {
    TurnError::context_exceeded(format!(
        "{CONTEXT_LENGTH_EXCEEDED_TEXT}: the messages are too long for the context: {tokens} \
         prompt tokens, plus {} reserved for the reply, is more than n_ctx={n_ctx}",
        compress::REPLY_RESERVE
    ))
}

/// A request that asks for
/// compress on a context under 4,096 is refused once the chat reaches the trigger, never
/// served by dropping turns.
fn compress_small_context_error(n_ctx: usize) -> TurnError {
    TurnError::from((
        StatusCode::BAD_REQUEST,
        format!(
            "compress needs a context of at least 4,096 tokens (n_ctx={n_ctx}); send \
             \"overflow\": \"drop\" or \"error\""
        ),
    ))
}

/// Row 3 on a decided turn: compress was asked for and refused as SmallContext.
fn refuse_small_compress(mode: Overflow, report: &Report, n_ctx: usize) -> Result<(), TurnError> {
    if mode == Overflow::Compress
        && report.fallback == Some(compress::Fallback::SmallContext.as_str())
    {
        return Err(compress_small_context_error(n_ctx));
    }
    Ok(())
}

/// The overflow settings for this request: its `compress_at` / `summary_target` over the
/// server's (`--compress-at` / `--summary-target`). Sent values are checked for `mode` at
/// this `n_ctx`; a bad one is a 400 naming the field and its range.
pub(crate) fn request_settings(
    req: &ChatCompletionRequest,
    server: CompressSettings,
    mode: Overflow,
    n_ctx: usize,
) -> Result<CompressSettings, String> {
    // Error mode has no trigger: the fields are ignored, not checked.
    if mode == Overflow::Error {
        return Ok(server);
    }
    if req.compress_at.is_none() && req.summary_target.is_none() {
        return Ok(server_settings_for(server, mode, n_ctx));
    }
    let s = CompressSettings {
        compress_at: req.compress_at.unwrap_or(server.compress_at),
        summary_target: req.summary_target.unwrap_or(server.summary_target),
    };
    if req.compress_at.is_some() || req.summary_target.is_some() {
        s.validate_for(mode, n_ctx)?;
    }
    Ok(s)
}

/// The server's settings (already held to `n_ctx - 256`) for a chat in `mode`. Compress
/// needs the full rev2 §2.2 rules, and a chat can pick compress by its own field whatever
/// the server's mode, or the rules can fail on a smaller model after a swap: then it runs
/// on the defaults, which always pass at 4,096 and up.
pub(crate) fn server_settings_for(
    server: CompressSettings,
    mode: Overflow,
    n_ctx: usize,
) -> CompressSettings {
    if mode == Overflow::Compress
        && n_ctx >= compress::MIN_COMPRESS_CTX
        && server.validate(n_ctx).is_err()
    {
        tracing::warn!(
            compress_at = server.compress_at,
            summary_target = server.summary_target,
            n_ctx,
            "the server's compress settings don't pass the compress rules at this context; \
             compressing with the defaults"
        );
        return CompressSettings::default().clamped(n_ctx);
    }
    server
}

/// Prompt tokens past which `mode` acts: the trigger for compress and drop; for error, the
/// point where the prompt and [`compress::REPLY_RESERVE`] no longer fit.
fn over_limit(mode: Overflow, settings: &CompressSettings, tokens: usize, n_ctx: usize) -> bool {
    match mode {
        Overflow::Error => tokens + compress::REPLY_RESERVE > n_ctx,
        Overflow::Compress | Overflow::Drop => tokens > settings.trigger_tokens(n_ctx),
    }
}

/// Where [`route_default`] sends a request without `overflow`.
pub(super) enum Routed {
    /// Answered here (over the limit, or a bad `compress_at` / `summary_target`).
    Done(Response),
    /// Under the limit: serve it on the plain route, exactly as before.
    Plain(Box<ChatCompletionRequest>),
}

/// A request without `overflow` (API clients get the
/// default too): the server's mode (`--overflow`, else compress on CUDA and drop on CPU)
/// applies once the chat is over its limit ([`over_limit`]). Under it, or with no user
/// turn to keep, the request goes back to the plain route unchanged.
pub(super) async fn route_default(state: &Arc<AppState>, mut req: ChatCompletionRequest) -> Routed {
    let backend = state.backend.read().await.clone();
    let mode = state.control.overflow_for(None, &backend);
    let n_ctx = state.control.n_ctx();
    let server = state.control.compress_settings();
    let settings = match request_settings(&req, server, mode, n_ctx) {
        Ok(s) => s,
        Err(e) => return Routed::Done(bad_request(e)),
    };
    let no_user = compress::split(&req.messages).units.is_empty();
    let Ok((tools, tool_mode)) = resolve_tools(
        &req.tools,
        &req.tool_choice,
        &req.functions,
        &req.function_call,
    ) else {
        return Routed::Plain(Box::new(req));
    };
    let state_bg = Arc::clone(state);
    let messages = req.messages.clone();
    let counted = tokio::task::spawn_blocking(move || {
        let engine = state_bg.engine.blocking_lock();
        let counter = Counted {
            engine: &*engine,
            tools: &tools,
            mode: &tool_mode,
        };
        let tokens = counter.count_prompt(&messages).ok()?;
        let n_ctx = counter.n_ctx();
        // No user turn: nothing to drop or summarize, so only the reserve check applies.
        let limit = if no_user { Overflow::Error } else { mode };
        Some((tokens, over_limit(limit, &settings, tokens, n_ctx)))
    })
    .await
    .ok()
    .flatten();
    let over = matches!(counted, Some((_, true)));
    if over && no_user {
        let tokens = counted.map_or(0, |t| t.0);
        let err = no_user_too_long_error(tokens, n_ctx);
        if !req.stream.unwrap_or(false) {
            return Routed::Done(err.response());
        }
        // On a stream, the error final chunk, as for the other too-long refusals.
        let model_id = match req.model.clone() {
            Some(m) => m,
            None => state.model_id.read().await.clone(),
        };
        let max_tokens = build_generate_config(&req, state.max_reply_tokens()).max_tokens;
        let (tx, rx) = mpsc::channel::<StreamMsg>(4);
        let _ = tx.try_send(StreamMsg::Role);
        let _ = tx.try_send(StreamMsg::Finish {
            choice_reason: None,
            usage: None,
            timings: None,
            outcome: Outcome::error_with_code(max_tokens, err.message, err.code),
        });
        let _ = tx.try_send(StreamMsg::DoneMarker);
        drop(tx);
        let id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
        return Routed::Done(sse_response(rx, id, model_id, now_secs()));
    }
    if !over {
        return Routed::Plain(Box::new(req));
    }
    tracing::info!(mode = mode.as_str(), "overflow: server default applies");
    req.overflow = Some(mode.as_str().to_owned());
    Routed::Done(chat_completions(Arc::clone(state), req).await)
}

/// The request's overflow fields, checked, with the request caps applied by dropping
/// whole turns (oldest first). `req.messages` becomes the kept messages.
pub(crate) struct Parsed {
    mode: Overflow,
    summary: Option<String>,
    budget_override: Option<usize>,
    split: Split,
    pre_trimmed: usize,
}

pub(crate) fn parse_overflow(
    req: &mut ChatCompletionRequest,
    limits: &RequestLimits,
) -> Result<Parsed, String> {
    let Some(raw) = req.overflow.clone() else {
        let field = if req.summary_budget.is_some() && req.history_summary.is_none() {
            "summary_budget"
        } else {
            "history_summary"
        };
        return Err(format!(
            "{field} needs overflow (\"compress\", \"drop\" or \"error\")"
        ));
    };
    let mode = Overflow::parse(&raw)?;
    let budget_override = match req.summary_budget.take() {
        None => None,
        Some(n) if n < compress::SUMMARY_FLOOR as u64 => {
            return Err(format!(
                "summary_budget must be at least {} (got {n})",
                compress::SUMMARY_FLOOR
            ));
        }
        Some(n) => Some(usize::try_from(n).unwrap_or(usize::MAX)),
    };
    let summary = req.history_summary.take().filter(|s| !s.trim().is_empty());
    if req.messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    let full = compress::split(&req.messages);
    if full.units.is_empty() {
        return Err("overflow needs at least one user message".into());
    }
    // The tools catalog counts inside the prompt cap with the messages and is never trimmed
    // Messages are trimmed to what is left of the cap.
    let catalog = crate::tools::request_catalog_bytes(
        &req.tools,
        &req.tool_choice,
        &req.functions,
        &req.function_call,
    );
    // Error mode never drops: over a request cap it gets the plain route's 400
    // from `validate_request` below, not a trim.
    let pre = if mode == Overflow::Error {
        // The summary's bytes count toward the prompt cap in every mode: Drop and Compress
        // count them in cap_trim below; Error never trims, so the cap is checked here (the
        // summary is no longer in req.messages, so validate_request cannot see it).
        if let Some(s) = summary.as_deref() {
            let bytes = crate::prompt::total_content_chars(&req.messages) + s.len() + catalog;
            if bytes > limits.max_prompt_chars {
                return Err(format!(
                    "prompt too large ({} bytes, max {})",
                    bytes, limits.max_prompt_chars
                ));
            }
        }
        0
    } else {
        compress::cap_trim(
            &full,
            summary.as_deref(),
            limits.max_messages,
            limits.max_prompt_chars.saturating_sub(catalog),
        )
        .map_err(|e| {
            if catalog > 0 && e.starts_with("prompt too large") {
                format!(
                    "{e}; the tools catalog takes {catalog} of the {} bytes",
                    limits.max_prompt_chars
                )
            } else {
                e
            }
        })?
    };
    let pre_trimmed = compress::messages_before(&full, pre);
    let split = Split {
        systems: full.systems,
        units: full.units[pre..].to_vec(),
    };
    req.messages = compress::assemble(&split.systems, None, &split.units);
    validate_request(req, limits)?;
    Ok(Parsed {
        mode,
        summary,
        budget_override,
        split,
        pre_trimmed,
    })
}

/// The cap on an incoming `history_summary` ([`compress::history_summary_cap_tokens`]).
/// The byte pre-check runs first, inside the engine lock (it needs the engine only for its
/// n_ctx); only a summary under it is tokenized,
/// on the engine's own tokenizer (the same way `route_default` counts a prompt). The 400
/// states the limit and the size received and never repeats the summary.
async fn check_summary_cap(state: &Arc<AppState>, summary: &str) -> Result<(), Box<Response>> {
    // Both checks use one n_ctx: the loaded engine's. The control's
    // n_ctx can disagree with it after a model swap, so the byte pre-check runs inside the
    // engine lock, before the tokenizer, from the same value as the exact token check.
    let state_bg = Arc::clone(state);
    let text = summary.to_owned();
    tokio::task::spawn_blocking(move || {
        let engine = state_bg.engine.blocking_lock();
        compress::check_history_summary(&text, TurnEngine::n_ctx(&*engine), |t| {
            TurnEngine::count_text(&*engine, t)
        })
    })
    .await
    .map_err(|e| {
        Box::new(err_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            e.to_string(),
        ))
    })?
    .map_err(|e| Box::new(bad_request(e)))
}

pub(super) async fn chat_completions(
    state: Arc<AppState>,
    mut req: ChatCompletionRequest,
) -> Response {
    // The cap on an incoming `history_summary` (30% of n_ctx in tokens): refused with a 400
    // before parse_overflow, so before cap_trim on the drop and compress paths
    // (otherwise a summary that tips the 200,000-byte prompt cap got "prompt too large"
    // from cap_trim instead of "history_summary too large"), and before the summarizer, the
    // model or (for a stream) the SSE response starts. Same filter as parse_overflow: an
    // empty or whitespace-only summary is discarded there and is not checked here.
    if let Some(s) = req
        .history_summary
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        if let Err(resp) = check_summary_cap(&state, s).await {
            return *resp;
        }
    }
    let Parsed {
        mode,
        summary,
        budget_override,
        split,
        pre_trimmed,
    } = match parse_overflow(&mut req, &state.limits) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    if mode == Overflow::Compress {
        if let Some(e) = state.control.small_model_refusal() {
            return bad_request(e);
        }
    }
    let server = state.control.compress_settings();
    let settings = match request_settings(&req, server, mode, state.control.n_ctx()) {
        Ok(s) => s,
        Err(e) => return bad_request(e),
    };
    let (tools, tool_mode) = match resolve_tools(
        &req.tools,
        &req.tool_choice,
        &req.functions,
        &req.function_call,
    ) {
        Ok(x) => x,
        Err(e) => return bad_request(e),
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
    let images = req.images.take();
    let job = Job {
        mode,
        summary,
        budget_override,
        split,
        pre_trimmed,
        tools,
        tool_mode,
        cfg,
    };
    if stream {
        return stream_overflow(
            state, job, settings, model_id, id, created, thinking, images,
        )
        .await;
    }

    // Non-stream: no total timeout here while compressing; Stop (`/v1/chat/cancel`) is the
    // way out. A client hang-up is kept apart from Stop so a Skip can't swallow it.
    let declared = declared_names(&job.tools);
    let flags = PhaseFlags::default();
    let hangup = Arc::new(AtomicBool::new(false));
    let _hangup = CancelOnDrop(Arc::clone(&hangup));
    let state_bg = Arc::clone(&state);
    let id_bg = id.clone();
    let joined = tokio::task::spawn_blocking(move || {
        let guard = state_bg.metrics.begin_request();
        let mut engine = state_bg.engine.blocking_lock();
        let _active = state_bg.control.begin_overflow(
            &id_bg,
            Arc::clone(&flags.cancel),
            Arc::clone(&flags.skip),
        );
        let gone = || hangup.load(Ordering::SeqCst);
        let prepared = prepare(
            &mut engine,
            &job,
            thinking,
            &settings,
            &flags,
            &|| flags.summary_stopped(gone()),
            &|| {
                flags.reset();
                state_bg.control.end_skip(&id_bg);
            },
            &mut |_| {},
        );
        // The summary phase is over (or never ran): Skip is closed for the reply.
        state_bg.control.end_skip(&id_bg);
        let stopped = || flags.reply_stopped(gone());
        let (prompt, cfg, report, extra) = match prepared {
            Ok(p) => p,
            Err(e) => {
                guard.fail();
                return Err(e);
            }
        };
        if let Err(msg) = crate::vision::check_kept_images_decode(
            &engine.model().tokenizer,
            &prompt,
            images.as_deref(),
        ) {
            guard.fail();
            return Err(TurnError::from((StatusCode::BAD_REQUEST, msg)));
        }
        match generate_reply(
            &mut engine,
            &prompt,
            &extra,
            images.as_deref(),
            &cfg,
            |_| {},
            stopped,
        ) {
            Ok(out) => {
                guard.success(
                    out.prompt_tokens.len() as u64,
                    out.completion_tokens.len() as u64,
                );
                Ok((out, cfg, report, job.tool_mode))
            }
            Err(e) => {
                guard.fail();
                let msg = e.to_string();
                let code = if crate::vision::is_undecodable_image_error(&msg) {
                    StatusCode::BAD_REQUEST
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                Err(TurnError::from((code, msg)))
            }
        }
    })
    .await;

    let (out, cfg, report, tool_mode) = match joined {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => return e.response(),
        Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let outcome = Outcome::from_output(&out, cfg.max_tokens);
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
        compressed: report.compressed,
        trimmed_messages: report.trimmed_messages,
        compress_fallback: report.fallback,
    })
    .into_response()
}

#[allow(clippy::too_many_arguments)]
async fn stream_overflow(
    state: Arc<AppState>,
    job: Job,
    settings: CompressSettings,
    model_id: String,
    id: String,
    created: u64,
    thinking: Thinking,
    images: Option<Arc<crate::vision::RequestImages>>,
) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<StreamMsg>();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Option<String>>();
    let mut ready_tx = Some(ready_tx);
    let has_images = images.is_some();
    let state_bg = Arc::clone(&state);
    let tools_on = tools_active(&job.tool_mode);
    let id_bg = id.clone();

    tokio::task::spawn_blocking(move || {
        let guard = state_bg.metrics.begin_request();
        let mut engine = state_bg.engine.blocking_lock();
        let flags = PhaseFlags::default();
        let _active = state_bg.control.begin_overflow(
            &id_bg,
            Arc::clone(&flags.cancel),
            Arc::clone(&flags.skip),
        );
        // V5-01: with images, the SSE response waits until the kept images are checked, so
        // hold Role and the summary notes until then.
        let hold = has_images;
        let held: std::sync::Mutex<Vec<StreamMsg>> = std::sync::Mutex::new(Vec::new());
        let emit = |m: StreamMsg| {
            if hold && ready_tx.is_some() {
                held.lock().unwrap_or_else(|e| e.into_inner()).push(m);
            } else {
                let _ = tx.send(m);
            }
        };
        emit(StreamMsg::Role);
        let is_cancelled = || flags.reply_stopped(tx.is_closed());
        let prepared = prepare(
            &mut engine,
            &job,
            thinking,
            &settings,
            &flags,
            &|| flags.summary_stopped(tx.is_closed()),
            &|| {
                flags.reset();
                state_bg.control.end_skip(&id_bg);
            },
            &mut |note| {
                let mut m = serde_json::Map::new();
                match note {
                    Note::Status(v) => m.insert("artificer_status".into(), v),
                    Note::Compressed(v) => m.insert("artificer_compressed".into(), v),
                };
                emit(StreamMsg::Ext(m));
            },
        );
        if let Some(r) = ready_tx.take() {
            let bad = match &prepared {
                Ok((prompt, _, _, _)) => crate::vision::check_kept_images_decode(
                    &engine.model().tokenizer,
                    prompt,
                    images.as_deref(),
                )
                .err(),
                Err(_) => None,
            };
            let failed = bad.is_some();
            let _ = r.send(bad);
            if failed {
                guard.fail();
                return;
            }
            for m in held.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
                let _ = tx.send(m);
            }
        }
        // The summary phase is over (or never ran): Skip is closed for the reply.
        state_bg.control.end_skip(&id_bg);
        let (prompt, cfg, report, extra) = match prepared {
            Ok(p) => p,
            Err(e) => {
                let _ = tx.send(StreamMsg::Finish {
                    choice_reason: None,
                    usage: None,
                    timings: None,
                    outcome: Outcome::error_with_code(job.cfg.max_tokens, e.message, e.code),
                });
                let _ = tx.send(StreamMsg::DoneMarker);
                guard.fail();
                return;
            }
        };
        let max_tokens = cfg.max_tokens;
        let images = images.as_deref();
        let result = if tools_on {
            generate_reply(
                &mut engine,
                &prompt,
                &extra,
                images,
                &cfg,
                |_| {},
                is_cancelled,
            )
        } else {
            generate_reply(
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
                let mut choice_reason = outcome.openai_finish_reason();
                if tools_on {
                    let declared = declared_names(&job.tools);
                    match reply_tool_calls(&out.text, &outcome, &job.tool_mode, &declared) {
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
                let _ = tx.send(StreamMsg::FinishWith {
                    choice_reason: Some(choice_reason),
                    usage: Some(Usage::from_output(&out)),
                    timings: Some(timings_json_with_reuse(
                        &out.timings,
                        out.reused_prompt_tokens,
                    )),
                    outcome,
                    extra: report.extra(),
                });
            }
            Err(e) => {
                guard.fail();
                tracing::error!("generation failed mid-stream: {e}");
                let _ = tx.send(StreamMsg::FinishWith {
                    choice_reason: None,
                    usage: None,
                    timings: None,
                    outcome: Outcome::error(max_tokens, e.to_string()),
                    extra: report.extra(),
                });
            }
        }
        let _ = tx.send(StreamMsg::DoneMarker);
    });

    if has_images {
        if let Ok(Some(msg)) = ready_rx.await {
            return err_response(StatusCode::BAD_REQUEST, msg);
        }
    }
    sse_response_rx(rx, id, model_id, created)
}

/// The summarizer's generation settings: greedy, fixed seed, the pass's cap as
/// `max_tokens`, no tools, none of the user's sampling settings.
fn summary_config(budget: usize) -> GenerateConfig {
    GenerateConfig {
        max_tokens: budget,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        stop_on_eos: true,
        seed: Some(compress::SUMMARY_SEED),
        stop_token_ids: Vec::new(),
        stop_strings: artificer_runtime::CHAT_CONTROL_STOP_STRINGS
            .iter()
            .map(|s| (*s).to_owned())
            .collect(),
    }
}

/// The reply's prompt, its config, the report, and the extra tokens after the prompt that a
/// thinking-off request adds (see [`think_off_extra`]; empty otherwise).
type Prepared = (RenderedPrompt, GenerateConfig, Report, Vec<u32>);

/// [`prepare_messages`], then the reply's prompt and its config with `max_tokens` fitted
/// to the room left.
#[allow(clippy::too_many_arguments)]
fn prepare(
    engine: &mut Engine,
    job: &Job,
    thinking: Thinking,
    settings: &CompressSettings,
    flags: &PhaseFlags,
    stopped: &dyn Fn() -> bool,
    reset_stop: &dyn Fn(),
    note: &mut dyn FnMut(Note),
) -> Result<Prepared, TurnError> {
    let (messages, mut report) =
        prepare_messages_with(engine, job, settings, stopped, reset_stop, note, HEARTBEAT)?;
    refuse_small_compress(job.mode, &report, TurnEngine::n_ctx(&*engine))?;
    report.label_skip(flags.was_skipped());
    let tok = &engine.model().tokenizer;
    let (prompt, src) = messages_to_prompt_with(
        tok,
        &messages,
        &job.tools,
        &job.tool_mode,
        thinking.enable_thinking(),
    )
    .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    tracing::debug!(?src, "chat prompt formatted (overflow)");
    let extra =
        think_off_extra(tok, &prompt, thinking).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let mut cfg = job.cfg.clone();
    fit_to_room_extra(engine, &prompt, extra.len(), &mut cfg);
    Ok((prompt, cfg, report, extra))
}

/// [`fit_max_tokens`] for `prompt` on `engine` (every route fits
/// `min(request, cap, n_ctx - prompt)`; the cap is applied when `cfg` is built).
pub(crate) fn fit_to_room(engine: &Engine, prompt: &RenderedPrompt, cfg: &mut GenerateConfig) {
    fit_to_room_extra(engine, prompt, 0, cfg)
}

/// [`fit_to_room`] when `extra` more tokens follow the prompt (thinking off, see
/// [`think_off_extra`]).
pub(crate) fn fit_to_room_extra(
    engine: &Engine,
    prompt: &RenderedPrompt,
    extra: usize,
    cfg: &mut GenerateConfig,
) {
    if let Ok(n) = crate::vision::count_positions(&engine.model().tokenizer, prompt) {
        cfg.max_tokens = fit_max_tokens(cfg.max_tokens, n + extra, TurnEngine::n_ctx(engine));
    }
}

/// MCP `chat` (MCP follows the HTTP default). Under `mode`'s limit, or with no
/// user turn to keep, `messages` come back unchanged; over it they are compressed, dropped
/// or refused as on `/v1/chat/completions` (no Skip or status on MCP; a Stop during the
/// summary falls back to Drop and also stops the reply).
pub(crate) fn mcp_messages(
    engine: &mut Engine,
    messages: &[ChatMessage],
    mode: Overflow,
    settings: &CompressSettings,
    cfg: &GenerateConfig,
    stopped: &dyn Fn() -> bool,
) -> Result<Vec<ChatMessage>, TurnError> {
    let split = compress::split(messages);
    if split.units.is_empty() {
        return Ok(messages.to_vec());
    }
    let tokens = Counted {
        engine: &*engine,
        tools: &[],
        mode: &ToolMode::None,
    }
    .count_prompt(messages)
    .map_err(|e| TurnError::from((StatusCode::BAD_REQUEST, e)))?;
    if !over_limit(mode, settings, tokens, TurnEngine::n_ctx(engine)) {
        return Ok(messages.to_vec());
    }
    tracing::info!(mode = mode.as_str(), "MCP chat: overflow handling");
    let job = Job {
        mode,
        summary: None,
        budget_override: None,
        split,
        pre_trimmed: 0,
        tools: Vec::new(),
        tool_mode: ToolMode::None,
        cfg: cfg.clone(),
    };
    let (messages, report) = prepare_messages_with(
        engine,
        &job,
        settings,
        stopped,
        &|| {},
        &mut |_| {},
        HEARTBEAT,
    )?;
    refuse_small_compress(mode, &report, TurnEngine::n_ctx(&*engine))?;
    Ok(messages)
}

/// Fit: when the prompt plus `max_tokens` would pass n_ctx, the request's `max_tokens` is
/// cut to the room left for this turn (the saved setting on the client is unchanged).
fn fit_max_tokens(max_tokens: usize, prompt_tokens: usize, n_ctx: usize) -> usize {
    let room = n_ctx.saturating_sub(prompt_tokens);
    if room > 0 && max_tokens > room {
        room
    } else {
        max_tokens
    }
}

/// Decide the turn (fits / drop / compress), run the summary when compressing, and return
/// the reply's messages. `stopped` is the summary's stop check (Stop, Skip or hang-up);
/// `reset_stop` clears Stop/Skip state each time the summary returns, whatever the outcome
/// (a Stop or Skip during the summary was for it, not for the reply), and a closing
/// `artificer_status {"phase": "done"}` is noted. This runs on the default settings (the
/// tests); the handlers pass the request's to [`prepare_messages_with`].
#[cfg(test)]
fn prepare_messages<E: TurnEngine + ?Sized>(
    engine: &mut E,
    job: &Job,
    stopped: &dyn Fn() -> bool,
    reset_stop: &dyn Fn(),
    note: &mut dyn FnMut(Note),
    heartbeat: Duration,
) -> Result<(Vec<ChatMessage>, Report), TurnError> {
    prepare_messages_with(
        engine,
        job,
        &CompressSettings::default(),
        stopped,
        reset_stop,
        note,
        heartbeat,
    )
}

/// [`Counter`] over a [`TurnEngine`] that the summarizer also needs mutably: each count
/// borrows it only for the call, and the passes run one after another.
struct Shared<'a, E: ?Sized> {
    engine: &'a RefCell<&'a mut E>,
    tools: &'a [Tool],
    mode: &'a ToolMode,
}

impl<E: TurnEngine + ?Sized> Counter for Shared<'_, E> {
    fn n_ctx(&self) -> usize {
        self.engine.borrow().n_ctx()
    }
    fn count_prompt(&self, messages: &[ChatMessage]) -> Result<usize, String> {
        self.engine
            .borrow()
            .count_prompt(messages, self.tools, self.mode)
    }
    fn count_text(&self, text: &str) -> usize {
        self.engine.borrow().count_text(text)
    }
    fn head_tail(&self, text: &str, head: usize, tail: usize) -> (String, String) {
        self.engine.borrow().head_tail(text, head, tail)
    }
}

/// [`prepare_messages`] with the overflow settings.
#[allow(clippy::too_many_arguments)]
fn prepare_messages_with<E: TurnEngine + ?Sized>(
    engine: &mut E,
    job: &Job,
    settings: &CompressSettings,
    stopped: &dyn Fn() -> bool,
    reset_stop: &dyn Fn(),
    note: &mut dyn FnMut(Note),
    heartbeat: Duration,
) -> Result<(Vec<ChatMessage>, Report), TurnError> {
    let internal = |e: String| (StatusCode::INTERNAL_SERVER_ERROR, e);
    let summary = job.summary.as_deref();
    let no_think = compress::no_think_switch(engine.chat_template());
    let mut report = Report::default();
    let decision = {
        let counter = Counted {
            engine: &*engine,
            tools: &job.tools,
            mode: &job.tool_mode,
        };
        let n_ctx = counter.n_ctx();
        // Error mode: nothing is compressed or dropped; a chat that no longer
        // fits next to the reply reserve is refused, as before 0.1.2 (with a 400 now).
        if job.mode == Overflow::Error {
            let full = compress::assemble(&job.split.systems, summary, &job.split.units);
            let tokens = counter.count_prompt(&full).map_err(internal)?;
            if over_limit(Overflow::Error, settings, tokens, n_ctx) {
                // A latest turn too long on its own gets its own text: dropping or
                // compressing could not help it.
                if compress::latest_too_long(&job.split, &counter).map_err(internal)? {
                    let need =
                        compress::latest_alone_need(&job.split, &counter).map_err(internal)?;
                    return Err(latest_too_long_error(need, n_ctx));
                }
                return Err(chat_too_long_error(tokens, n_ctx));
            }
        }
        let decision = compress::decide_with_settings(
            job.mode,
            &job.split,
            summary,
            no_think,
            job.budget_override,
            settings,
            &counter,
        )
        .map_err(internal)?;
        // In every mode, a latest turn too long to fit on its own (with the system
        // messages and the reply reserve) is refused: no drop
        // or summary could make it fit. Compress decides this up front as LatestTooLong.
        let refused_latest = match &decision {
            Decision::Fits(_) => false,
            Decision::Refuse(compress::Refusal::LatestTooLong, _) => true,
            Decision::Drop(_) | Decision::Refuse(..) => {
                compress::latest_too_long(&job.split, &counter).map_err(internal)?
            }
            Decision::Compress(_) => false,
        };
        if refused_latest {
            let need = compress::latest_alone_need(&job.split, &counter).map_err(internal)?;
            return Err(latest_too_long_error(need, n_ctx));
        }
        decision
    };
    let messages = match decision {
        Decision::Fits(m) => {
            report.trimmed_messages = Some(job.pre_trimmed);
            m
        }
        Decision::Drop(p) => {
            tracing::info!(
                units = p.dropped_units,
                messages = p.dropped_messages,
                "overflow: dropped the oldest turns"
            );
            report.trimmed_messages = Some(job.pre_trimmed + p.dropped_messages);
            p.messages
        }
        // LatestTooLong is refused above with context_length_exceeded. SmallContext (a
        // compress under 4,096) is decided here as a drop with its label; the routes refuse
        // it with a 400 (`refuse_small_compress`).
        Decision::Refuse(r, p) => {
            let f = r.fallback();
            tracing::info!(reason = f.as_str(), "compress refused; dropping");
            report.fallback = Some(f.as_str());
            report.trimmed_messages = Some(job.pre_trimmed + p.dropped_messages);
            p.messages
        }
        Decision::Compress(plan) => {
            if plan.chunks.len() > compress::MAX_EXTRA_PASSES {
                tracing::warn!(
                    chunks = plan.chunks.len(),
                    "compress: many chunks; one pass each plus at most {} extra",
                    compress::MAX_EXTRA_PASSES
                );
            }
            tracing::info!(
                chunks = plan.chunks.len(),
                target = plan.target,
                first_budget = plan.budget,
                kept_from = plan.kept_from,
                "compress: folding the older turns, oldest first"
            );
            let started = Instant::now();
            let outcome = {
                let cell = RefCell::new(&mut *engine);
                let counter = Shared {
                    engine: &cell,
                    tools: &job.tools,
                    mode: &job.tool_mode,
                };
                compress::write_summary(&job.split, &plan, no_think, &counter, &mut |pass| {
                    let mut e = cell.borrow_mut();
                    summarize(&mut **e, pass, stopped, note, heartbeat)
                })
            };
            reset_stop();
            note(Note::Status(serde_json::json!({ "phase": "done" })));
            match outcome.map_err(internal)? {
                Ok(w) => {
                    let ms = started.elapsed().as_millis() as u64;
                    let mut debug = serde_json::to_value(&w.debug).unwrap_or_default();
                    if let Some(o) = debug.as_object_mut() {
                        o.insert("summarizer_ms".into(), ms.into());
                    }
                    tracing::info!(
                        passes = w.debug.passes,
                        extra_passes = w.debug.extra_passes,
                        inner_calls = w.debug.inner_calls,
                        failed_passes = w.debug.failed_passes,
                        chunks = w.debug.chunks,
                        cap_hits = w.debug.cap_hits.len(),
                        summary_tokens = w.debug.summary_tokens,
                        target = w.debug.target_tokens,
                        summary_cut = w.summary_cut,
                        summary_omitted = w.summary_omitted,
                        summary_failed = w.summary_failed,
                        retries = w.debug.retries,
                        max_pieces = w.debug.max_pieces,
                        call_bound = w.debug.call_bound,
                        ms,
                        "compressed"
                    );
                    let obj = serde_json::json!({
                        "replaced_messages": job.pre_trimmed
                            + compress::messages_before(&job.split, plan.kept_from),
                        "summary": w.summary,
                        "kept_messages": compress::messages_from(&job.split, plan.kept_from),
                        "summary_cut": w.summary_cut,
                        "summary_omitted": w.summary_omitted,
                        "summary_failed": w.summary_failed,
                        "compress_debug": debug,
                    });
                    report.summary_failed = w.summary_failed;
                    note(Note::Compressed(obj.clone()));
                    report.compressed = Some(obj);
                    w.messages
                }
                Err(f) => fall_back(&*engine, job, settings, f, &mut report)?,
            }
        }
    };
    Ok((messages, report))
}

fn fall_back<E: TurnEngine + ?Sized>(
    engine: &E,
    job: &Job,
    settings: &CompressSettings,
    f: Fallback,
    report: &mut Report,
) -> Result<Vec<ChatMessage>, (StatusCode, String)> {
    // Only a cancel (Stop or Skip) gets here: a failed summarizer call never Drops (S1).
    tracing::info!(reason = f.as_str(), "compress fell back to drop");
    let counter = Counted {
        engine,
        tools: &job.tools,
        mode: &job.tool_mode,
    };
    let p = compress::plan_drop_with(&job.split, job.summary.as_deref(), settings, &counter)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
    report.fallback = Some(f.as_str());
    report.trimmed_messages = Some(job.pre_trimmed + p.dropped_messages);
    Ok(p.messages)
}

/// Run one summarizer pass, emitting `artificer_status` at most every `heartbeat` from the
/// cancel check (reading) and the token callback (writing). `budget` in the status is the
/// pass's acceptance target; `max_tokens` is the generation cap (`min(2 * target,
/// room_left)`, bounded per call by [`compress::call_cap`], fix D).
///
/// `read` counts the cancel checks before the first token: on CPU the check runs once per
/// prompt token, so it tracks the input tokens processed (capped at `input_tokens`); on
/// CUDA it moves per prefill chunk. It is a progress hint, not an exact count.
fn summarize<E: TurnEngine + ?Sized>(
    engine: &mut E,
    pass: &compress::Pass,
    stopped: &dyn Fn() -> bool,
    note: &mut dyn FnMut(Note),
    heartbeat: Duration,
) -> Result<compress::Generation, Fallback> {
    let cfg = summary_config(pass.max_tokens);
    let input_tokens = pass.input_tokens;
    let start = Instant::now();
    let written = Cell::new(0usize);
    let read = Cell::new(0usize);
    let first_token = Cell::new(None::<Instant>);
    let last = Cell::new(start);
    let note = RefCell::new(note);
    let emit = |force: bool| {
        let now = Instant::now();
        if !force && now.duration_since(last.get()) < heartbeat {
            return;
        }
        last.set(now);
        let n = written.get();
        let status = serde_json::json!({
            "phase": if n == 0 { "reading" } else { "writing" },
            "elapsed_ms": now.duration_since(start).as_millis() as u64,
            "read": read.get().min(input_tokens),
            "input_tokens": input_tokens,
            "tokens": n,
            "budget": pass.target,
            "chunk": pass.chunk,
            "pass": pass.pass,
            "part": pass.part,
            "parts": pass.parts,
            "call": pass.call.as_str(),
        });
        (note.borrow_mut())(Note::Status(status));
    };
    emit(true);
    let out = engine.summarize(
        &pass.messages,
        &cfg,
        &mut || {
            if written.get() == 0 {
                first_token.set(Some(Instant::now()));
            }
            written.set(written.get() + 1);
            emit(false);
        },
        &mut || {
            if written.get() == 0 {
                read.set(read.get() + 1);
            }
            emit(false);
            stopped()
        },
    );
    let out = out.map_err(Fallback::Error)?;
    let end_at = Instant::now();
    let (prefill_ms, decode_ms) = match first_token.get() {
        Some(t) => (
            t.duration_since(start).as_millis() as u64,
            end_at.duration_since(t).as_millis() as u64,
        ),
        None => (end_at.duration_since(start).as_millis() as u64, 0),
    };
    let end = match out.finish {
        FinishReason::Stop => SummaryEnd::Stop,
        FinishReason::Length => SummaryEnd::Length,
        FinishReason::Cancelled => SummaryEnd::Cancelled,
    };
    tracing::info!(
        tokens = out.tokens,
        budget = pass.target,
        max_tokens = pass.max_tokens,
        ms = end_at.duration_since(start).as_millis() as u64,
        prefill_ms,
        decode_ms,
        chunk = pass.chunk,
        pass = pass.pass,
        part = pass.part,
        parts = pass.parts,
        instruction = ?pass.instruction,
        finish = ?end,
        "summary written"
    );
    if end != SummaryEnd::Cancelled {
        if let Some(cut) = compress::cut_at_repeated_line(&out.text) {
            tracing::warn!(
                kept_bytes = cut.len(),
                total_bytes = out.text.len(),
                fires = compress::record_repeat_stop(),
                raw_length = end == SummaryEnd::Length,
                "summary cut at a repeated line"
            );
        }
    }
    Ok(compress::Generation {
        text: out.text,
        end,
        prompt_opens_think: out.prompt_opens_think,
    })
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell as TestCell;
    use std::sync::atomic::AtomicUsize as Count;

    use super::*;
    use crate::compress::{text_message as msg, SUMMARY_ACK, SUMMARY_CONTEXT_HEADER};

    /// One scripted summary generation.
    #[derive(Clone)]
    struct Script {
        /// Time spent "reading" (polling `is_cancelled`) before any token.
        read_for: Duration,
        /// Tokens "written", each after `per_token`.
        tokens: usize,
        per_token: Duration,
        text: String,
        finish: FinishReason,
        opens_think: bool,
        error: Option<String>,
    }

    fn says(text: &str) -> Script {
        Script {
            read_for: Duration::ZERO,
            tokens: 3,
            per_token: Duration::ZERO,
            text: text.into(),
            finish: FinishReason::Stop,
            opens_think: false,
            error: None,
        }
    }

    /// Words as tokens (each rendered message costs 4 more, the prompt 3), like the
    /// `compress` tests; the summarizer is scripted and its calls are counted.
    struct Fake {
        n_ctx: usize,
        scripts: Vec<Script>,
        calls: usize,
        budgets: Vec<usize>,
        temperatures: Vec<f32>,
        /// Set just as the summary returns (a Stop or Skip landing after its last check).
        poke: Option<Arc<AtomicBool>>,
    }

    impl Fake {
        fn new(n_ctx: usize, scripts: Vec<Script>) -> Self {
            Self {
                n_ctx,
                scripts,
                calls: 0,
                budgets: Vec::new(),
                temperatures: Vec::new(),
                poke: None,
            }
        }
    }

    fn words(s: &str) -> usize {
        s.split_whitespace().count()
    }

    impl TurnEngine for Fake {
        fn n_ctx(&self) -> usize {
            self.n_ctx
        }
        fn chat_template(&self) -> Option<&str> {
            None
        }
        fn count_prompt(
            &self,
            m: &[ChatMessage],
            _: &[Tool],
            _: &ToolMode,
        ) -> Result<usize, String> {
            Ok(3 + m
                .iter()
                .map(|m| 4 + words(m.content.as_deref().unwrap_or("")))
                .sum::<usize>())
        }
        fn count_text(&self, t: &str) -> usize {
            words(t)
        }
        fn head_tail(&self, t: &str, h: usize, tl: usize) -> (String, String) {
            let w: Vec<&str> = t.split_whitespace().collect();
            (w[..h].join(" "), w[w.len() - tl..].join(" "))
        }
        fn summarize(
            &mut self,
            _: &[ChatMessage],
            cfg: &GenerateConfig,
            on_token: &mut dyn FnMut(),
            is_cancelled: &mut dyn FnMut() -> bool,
        ) -> Result<SummaryOut, String> {
            let s = self.scripts[self.calls].clone();
            self.calls += 1;
            self.budgets.push(cfg.max_tokens);
            self.temperatures.push(cfg.temperature);
            let cancelled = || SummaryOut {
                text: String::new(),
                finish: FinishReason::Cancelled,
                prompt_opens_think: false,
                tokens: 0,
            };
            let start = Instant::now();
            loop {
                if is_cancelled() {
                    return Ok(cancelled());
                }
                if start.elapsed() >= s.read_for {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            if let Some(e) = s.error {
                return Err(e);
            }
            for _ in 0..s.tokens {
                std::thread::sleep(s.per_token);
                if is_cancelled() {
                    return Ok(cancelled());
                }
                on_token();
            }
            if let Some(p) = &self.poke {
                p.store(true, Ordering::SeqCst);
            }
            Ok(SummaryOut {
                text: s.text,
                finish: s.finish,
                prompt_opens_think: s.opens_think,
                tokens: s.tokens,
            })
        }
    }

    fn filler(tag: &str, n: usize) -> String {
        (0..n)
            .map(|i| format!("{tag}{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// `pairs` user/assistant pairs of `n` words each, then a latest user turn.
    fn chat(pairs: usize, n: usize, latest: &str) -> Vec<ChatMessage> {
        let mut v = vec![msg("system", "You are terse.")];
        for i in 0..pairs {
            v.push(msg("user", &filler(&format!("u{i}w"), n)));
            v.push(msg("assistant", &filler(&format!("a{i}w"), n)));
        }
        v.push(msg("user", latest));
        v
    }

    fn job(mode: Overflow, messages: &[ChatMessage], summary: Option<&str>) -> Job {
        Job {
            mode,
            summary: summary.map(str::to_owned),
            budget_override: None,
            split: compress::split(messages),
            pre_trimmed: 0,
            tools: Vec::new(),
            tool_mode: ToolMode::None,
            cfg: summary_config(256),
        }
    }

    struct Run {
        messages: Vec<ChatMessage>,
        report: Report,
        notes: Vec<(&'static str, serde_json::Value)>,
        resets: usize,
    }

    fn run(engine: &mut Fake, job: &Job, stop: &AtomicBool, heartbeat: Duration) -> Run {
        let notes = TestCell::new(Vec::new());
        let resets = Count::new(0);
        let (messages, report) = prepare_messages(
            engine,
            job,
            &|| stop.load(Ordering::SeqCst),
            &|| {
                resets.fetch_add(1, Ordering::SeqCst);
                stop.store(false, Ordering::SeqCst);
            },
            &mut |n| {
                notes.borrow_mut().push(match n {
                    Note::Status(v) => ("status", v),
                    Note::Compressed(v) => ("compressed", v),
                })
            },
            heartbeat,
        )
        .unwrap();
        Run {
            messages,
            report,
            notes: notes.into_inner(),
            resets: resets.into_inner(),
        }
    }

    /// [`run`] wired like the handlers: the summary stops on Stop, Skip or hang-up, the
    /// reply only on Stop or hang-up; Stop/Skip state is reset when the summary returns.
    fn run_flags(engine: &mut Fake, job: &Job, flags: &PhaseFlags, gone: &AtomicBool) -> Run {
        let notes = TestCell::new(Vec::new());
        let resets = Count::new(0);
        let (messages, report) = prepare_messages(
            engine,
            job,
            &|| flags.summary_stopped(gone.load(Ordering::SeqCst)),
            &|| {
                resets.fetch_add(1, Ordering::SeqCst);
                flags.reset();
            },
            &mut |n| {
                notes.borrow_mut().push(match n {
                    Note::Status(v) => ("status", v),
                    Note::Compressed(v) => ("compressed", v),
                })
            },
            HEARTBEAT,
        )
        .unwrap();
        Run {
            messages,
            report,
            notes: notes.into_inner(),
            resets: resets.into_inner(),
        }
    }

    fn done_notes(r: &Run) -> usize {
        r.notes
            .iter()
            .filter(|n| n.0 == "status" && n.1["phase"] == "done")
            .count()
    }

    #[test]
    fn a_skip_after_the_summary_is_done_still_lets_the_reply_finish() {
        let m = chat(20, 80, "what was my name?");
        let mut e = Fake::new(4096, vec![says("FACTS: name Ada.")]);
        let flags = PhaseFlags::default();
        let gone = AtomicBool::new(false);
        let r = run_flags(&mut e, &job(Overflow::Compress, &m, None), &flags, &gone);
        assert!(r.report.compressed.is_some());
        // done closes the summary phase, before the compressed object and the reply.
        assert_eq!(done_notes(&r), 1);
        let done_at = r.notes.iter().position(|n| n.1["phase"] == "done").unwrap();
        let comp_at = r.notes.iter().position(|n| n.0 == "compressed").unwrap();
        assert!(done_at < comp_at);
        // A late Skip (and its re-sends) only sets the skip flag; the reply never reads it.
        flags.skip.store(true, Ordering::SeqCst);
        assert!(!flags.reply_stopped(false));
        assert!(flags.summary_stopped(false));
        // A real Stop of the reply still stops it.
        flags.cancel.store(true, Ordering::SeqCst);
        assert!(flags.reply_stopped(false));
    }

    #[test]
    fn the_skip_endpoint_never_sets_the_reply_stop_flag() {
        let control = ChatControl::default();
        // No overflow request in flight (or a plain one): a Skip is a no-op.
        let plain = Arc::new(AtomicBool::new(false));
        {
            let _g = control.begin("chatcmpl-plain", Arc::clone(&plain));
            assert_eq!(control.skip(None), None);
            assert_eq!(control.skip(Some("chatcmpl-plain")), None);
        }
        assert!(!plain.load(Ordering::SeqCst));
        let flags = PhaseFlags::default();
        {
            let _g = control.begin_overflow(
                "chatcmpl-o",
                Arc::clone(&flags.cancel),
                Arc::clone(&flags.skip),
            );
            assert_eq!(control.skip(Some("other")), None);
            assert_eq!(control.skip(Some("chatcmpl-o")), Some("chatcmpl-o".into()));
            assert!(flags.skip.load(Ordering::SeqCst));
            assert!(!flags.cancel.load(Ordering::SeqCst), "Skip is not a Stop");
        }
        // After the request: nothing registered.
        assert_eq!(control.skip(None), None);
    }

    #[test]
    fn the_skip_slot_closes_when_the_summary_phase_ends() {
        let control = ChatControl::default();
        let flags = PhaseFlags::default();
        let _g = control.begin_overflow(
            "chatcmpl-n1",
            Arc::clone(&flags.cancel),
            Arc::clone(&flags.skip),
        );
        let m = chat(20, 80, "what was my name?");
        let mut e = Fake::new(4096, vec![says("FACTS: x.")]);
        let notes = TestCell::new(0usize);
        prepare_messages(
            &mut e,
            &job(Overflow::Compress, &m, None),
            &|| flags.summary_stopped(false),
            &|| {
                flags.reset();
                control.end_skip("chatcmpl-n1");
            },
            &mut |_| *notes.borrow_mut() += 1,
            HEARTBEAT,
        )
        .unwrap();
        // During the reply: /v1/chat/skip answers skipped:false and sets nothing.
        assert_eq!(control.skip(Some("chatcmpl-n1")), None);
        assert_eq!(control.skip(None), None);
        assert!(!flags.skip.load(Ordering::SeqCst));
        // Stop still reaches the reply.
        assert_eq!(
            control.cancel(Some("chatcmpl-n1")),
            Some("chatcmpl-n1".into())
        );
        assert!(flags.reply_stopped(false));
        // end_skip for another id leaves a live slot alone.
        let other = PhaseFlags::default();
        let _g2 = control.begin_overflow(
            "chatcmpl-b",
            Arc::clone(&other.cancel),
            Arc::clone(&other.skip),
        );
        control.end_skip("chatcmpl-n1");
        assert_eq!(control.skip(Some("chatcmpl-b")), Some("chatcmpl-b".into()));
    }

    #[test]
    fn stop_or_skip_landing_as_an_empty_summary_returns_is_cleared_and_the_reply_comes_out() {
        let m = chat(20, 100, "what was my name?");
        for which in ["stop", "skip"] {
            let flags = PhaseFlags::default();
            let mut e = Fake::new(4096, vec![says("   "), says("   ")]);
            e.poke = Some(Arc::clone(if which == "stop" {
                &flags.cancel
            } else {
                &flags.skip
            }));
            let gone = AtomicBool::new(false);
            let r = run_flags(&mut e, &job(Overflow::Compress, &m, None), &flags, &gone);
            assert_eq!(r.report.fallback, Some("cancelled"), "{which}");
            assert_eq!(r.resets, 1, "{which}: reset on a fallback too");
            assert_eq!(done_notes(&r), 1, "{which}: done on a fallback too");
            assert!(!flags.reply_stopped(false), "{which}: the reply runs");
            assert_eq!(content(r.messages.last().unwrap()), "what was my name?");
        }
    }

    #[test]
    fn non_stream_wiring_is_the_same_and_a_hang_up_still_stops_the_reply() {
        // The non-stream handler: gone = the dropped-handler flag (CancelOnDrop).
        let m = chat(20, 80, "what was my name?");
        let flags = PhaseFlags::default();
        let hangup = AtomicBool::new(false);
        let mut e = Fake::new(4096, vec![says("FACTS: x.")]);
        e.poke = Some(Arc::clone(&flags.skip));
        let r = run_flags(&mut e, &job(Overflow::Compress, &m, None), &flags, &hangup);
        assert!(r.report.compressed.is_some());
        assert_eq!(r.resets, 1);
        assert!(!flags.reply_stopped(hangup.load(Ordering::SeqCst)));
        flags.skip.store(true, Ordering::SeqCst);
        assert!(!flags.reply_stopped(hangup.load(Ordering::SeqCst)));
        hangup.store(true, Ordering::SeqCst);
        assert!(flags.reply_stopped(hangup.load(Ordering::SeqCst)));
        // A skip during the summary on the non-stream path falls back and answers.
        let slow = Script {
            read_for: Duration::from_secs(30),
            ..says("never")
        };
        let flags = PhaseFlags::default();
        let hangup = AtomicBool::new(false);
        let mut e = Fake::new(4096, vec![slow]);
        let j = job(Overflow::Compress, &m, None);
        let r = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(50));
                flags.skip.store(true, Ordering::SeqCst);
            });
            run_flags(&mut e, &j, &flags, &hangup)
        });
        assert_eq!(r.report.fallback, Some("cancelled"));
        assert!(!flags.reply_stopped(false));
        assert_eq!(content(r.messages.last().unwrap()), "what was my name?");
    }

    fn content(m: &ChatMessage) -> &str {
        m.content.as_deref().unwrap_or("")
    }

    #[test]
    fn fix_d_caps_each_summary_call_by_its_own_target_and_never_the_chat_reply() {
        let m = chat(20, 100, "what was my name?");
        let good = says("FACTS: name Ada.\nU asked; A answered.");
        let mut e = Fake::new(4096, vec![good.clone(), good]);
        let mut j = job(Overflow::Compress, &m, None);
        // The chat reply's own config (here a 2000-token cap) rides on the job untouched.
        j.cfg = summary_config(2000);
        let stop = AtomicBool::new(false);
        let r = run(&mut e, &j, &stop, HEARTBEAT);
        assert!(r.report.compressed.is_some());
        assert_eq!(e.calls, 2);
        // Two chunks of one 819 target: each call is capped by its own share, under the
        // pass cap of 2 x 819 and never under SUMMARY_FLOOR.
        assert!(
            e.budgets
                .iter()
                .all(|b| (compress::SUMMARY_FLOOR..2 * 819).contains(b)),
            "{:?}",
            e.budgets
        );
        assert_eq!(j.cfg.max_tokens, 2000);
    }

    #[test]
    fn a_good_summary_replaces_old_turns_and_is_noted_before_the_reply() {
        let m = chat(20, 100, "what was my name?");
        // The older turns are two summarizer chunks: one call each.
        let good = says("FACTS: name Ada.\nU asked; A answered.");
        let mut e = Fake::new(4096, vec![good.clone(), good]);
        let stop = AtomicBool::new(false);
        let r = run(&mut e, &job(Overflow::Compress, &m, None), &stop, HEARTBEAT);
        assert_eq!(e.calls, 2);
        // max_tokens = min(2 x the 819 target, room left), then fix D's per-call cap
        // (compress::call_cap): each chunk gets twice its own share, at least SUMMARY_FLOOR.
        assert!(
            e.budgets
                .iter()
                .all(|b| (compress::SUMMARY_FLOOR..=2 * 819).contains(b)),
            "{:?}",
            e.budgets
        );
        assert_eq!(e.temperatures, vec![0.0, 0.0]);
        // The summary block follows the system message; the kept turns are word for word.
        assert_eq!(r.messages[0].role, "system");
        assert_eq!(r.messages[1].role, "user");
        assert!(content(&r.messages[1]).starts_with(SUMMARY_CONTEXT_HEADER));
        assert!(content(&r.messages[1]).contains("FACTS: name Ada."));
        assert_eq!(r.messages[2].role, "assistant");
        assert_eq!(content(&r.messages[2]), SUMMARY_ACK);
        assert_eq!(r.messages.len(), 3 + 11);
        assert_eq!(content(r.messages.last().unwrap()), "what was my name?");
        let c = r.report.compressed.as_ref().unwrap();
        assert_eq!(c["replaced_messages"], 30);
        assert_eq!(c["kept_messages"], 11);
        assert_eq!(
            c["summary"],
            "FACTS: name Ada.\nU asked; A answered.\nFACTS: name Ada.\nU asked; A answered."
        );
        assert!(r.report.fallback.is_none());
        assert!(r.report.extra().get("compress_fallback").is_none());
        // Status first, the compressed object last (the reply's tokens come after it).
        assert_eq!(r.notes.first().unwrap().0, "status");
        assert_eq!(r.notes.first().unwrap().1["phase"], "reading");
        assert_eq!(r.notes.first().unwrap().1["budget"], 678);
        assert_eq!(r.notes.last().unwrap().0, "compressed");
        assert_eq!(r.notes.iter().filter(|n| n.0 == "compressed").count(), 1);
    }

    #[test]
    fn every_bad_summary_falls_back_to_drop_and_still_answers() {
        let m = chat(20, 80, "what was my name?");
        let think = Script {
            opens_think: true,
            ..says("still thinking about it")
        };
        let long = Script {
            finish: FinishReason::Length,
            ..says("FACTS: a b c")
        };
        let broken = Script {
            error: Some("boom".into()),
            ..says("")
        };
        for (script, reason) in [
            (says("   "), "empty"),
            (think, "all_thinking"),
            (says("<think>x</think>"), "all_thinking"),
            (broken, "error"),
        ] {
            let mut e = Fake::new(4096, vec![script.clone(), script]);
            let stop = AtomicBool::new(false);
            let r = run(&mut e, &job(Overflow::Compress, &m, None), &stop, HEARTBEAT);
            assert_eq!(r.report.fallback, None, "{reason}");
            assert!(r.report.compressed.is_some());
            assert!(r.notes.iter().any(|n| n.0 == "compressed"));
            // Never Drop (S1): retried once within the extra passes, then no summary at
            // all, so the kept turns are served alone.
            let c = r.report.compressed.as_ref().unwrap();
            assert_eq!(c["summary_omitted"], true, "{reason}");
            assert_eq!(c["compress_debug"]["failed_passes"], 2, "{reason}");
            assert_eq!(e.calls, 2, "{reason}");
            assert!(r.report.trimmed_messages.is_none(), "{reason}");
            assert_eq!(content(r.messages.last().unwrap()), "what was my name?");
            assert!(r.report.extra().get("compress_fallback").is_none());
        }
        // A cap hit is no longer a fallback: it is retried, then cut to the target.
        let mut e = Fake::new(4096, vec![long.clone(), long.clone(), long]);
        let stop = AtomicBool::new(false);
        let r = run(&mut e, &job(Overflow::Compress, &m, None), &stop, HEARTBEAT);
        assert_eq!(r.report.fallback, None);
        let c = r.report.compressed.as_ref().unwrap();
        assert_eq!(c["summary_cut"], true);
        assert!(!c["compress_debug"]["cap_hits"]
            .as_array()
            .unwrap()
            .is_empty());
        assert_eq!(content(r.messages.last().unwrap()), "what was my name?");
    }

    #[test]
    fn a_summary_as_long_as_the_history_falls_back() {
        // A 4,000-word "summary" is over the target: re-condensed (the same text again
        // skips ahead), then cut to the target. No fallback.
        let m = chat(20, 80, "what was my name?");
        let s = says(&filler("s", 4000));
        let mut e = Fake::new(4096, vec![s; 20]);
        let stop = AtomicBool::new(false);
        let r = run(&mut e, &job(Overflow::Compress, &m, None), &stop, HEARTBEAT);
        assert_eq!(r.report.fallback, None);
        let c = r.report.compressed.as_ref().unwrap();
        assert_eq!(c["summary_cut"], true);
        assert!(words(c["summary"].as_str().unwrap()) <= 819);
    }

    #[test]
    fn skip_during_the_summary_drops_and_the_reply_is_not_stopped() {
        let m = chat(20, 100, "what was my name?");
        let slow = Script {
            read_for: Duration::from_secs(30),
            ..says("never")
        };
        let mut e = Fake::new(4096, vec![slow]);
        let stop = AtomicBool::new(false);
        let j = job(Overflow::Compress, &m, None);
        let started = Instant::now();
        let r = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(50));
                stop.store(true, Ordering::SeqCst);
            });
            run(&mut e, &j, &stop, HEARTBEAT)
        });
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(r.report.fallback, Some("cancelled"));
        assert_eq!(r.resets, 1);
        // The Stop flag is clear again, so the reply runs.
        assert!(!stop.load(Ordering::SeqCst));
        assert!(r.report.trimmed_messages.unwrap() > 0);
        assert_eq!(content(r.messages.last().unwrap()), "what was my name?");
    }

    #[test]
    fn m5_status_names_each_call_and_the_fix_1_append() {
        // M7 keys each call by (chunk, pass, part, call): the append reuses chunk 1's
        // numbers, so only `call` tells it from the call it replaces.
        let m = chat(20, 80, "what was my name?");
        let old = "FACTS:\n- name=Ada\n\nThe user set up a ledger.";
        let runaway = Script {
            finish: FinishReason::Length,
            ..says("FACTS:\n- name=Ada\nThe user set up a ledger.\nThe user set up a ledger.")
        };
        let mut scripts = vec![runaway, says("FACTS:\n- db=duckdb")];
        scripts.extend((0..6).map(|_| says("FACTS: later.")));
        let mut e = Fake::new(4096, scripts);
        let stop = AtomicBool::new(false);
        let r = run(
            &mut e,
            &job(Overflow::Compress, &m, Some(old)),
            &stop,
            HEARTBEAT,
        );
        assert_eq!(r.report.fallback, None);
        let calls: Vec<&str> = r
            .notes
            .iter()
            .filter(|n| n.0 == "status" && n.1["phase"] != "done")
            .map(|n| n.1["call"].as_str().unwrap())
            .collect();
        assert!(
            calls
                .iter()
                .all(|c| ["first", "retry", "append"].contains(c)),
            "{calls:?}"
        );
        assert_eq!(
            calls.iter().filter(|c| **c == "append").count(),
            1,
            "{calls:?}"
        );
        let c = r.report.compressed.as_ref().unwrap();
        assert_eq!(c["compress_debug"]["appends"], 1);
        assert_eq!(c["compress_debug"]["cap_hits"][0]["appended"], true);
        assert_eq!(c["summary_cut"], false);
        let summary = c["summary"].as_str().unwrap();
        assert!(
            summary.starts_with("FACTS:\n- name=Ada\n- db=duckdb"),
            "{summary}"
        );
    }

    #[test]
    fn status_is_at_most_every_heartbeat_and_moves_to_writing() {
        let m = chat(20, 80, "what was my name?");
        let script = Script {
            read_for: Duration::from_millis(250),
            tokens: 4,
            per_token: Duration::from_millis(60),
            ..says("FACTS: x.")
        };
        let mut e = Fake::new(4096, vec![script]);
        let stop = AtomicBool::new(false);
        let beat = Duration::from_millis(50);
        let r = run(&mut e, &job(Overflow::Compress, &m, None), &stop, beat);
        let status: Vec<&serde_json::Value> = r
            .notes
            .iter()
            .filter(|n| n.0 == "status" && n.1["phase"] != "done")
            .map(|n| &n.1)
            .collect();
        // ~490 ms total at one per 50 ms at most, plus the first.
        assert!(status.len() >= 4, "{}", status.len());
        assert!(status.len() <= 11, "{}", status.len());
        for w in status.windows(2) {
            let a = w[0]["elapsed_ms"].as_u64().unwrap();
            let b = w[1]["elapsed_ms"].as_u64().unwrap();
            assert!(b >= a + 49, "{a} -> {b}");
        }
        assert_eq!(status[0]["phase"], "reading");
        assert_eq!(status[0]["tokens"], 0);
        let input = status[0]["input_tokens"].as_u64().unwrap();
        assert!(input > 2000, "{input}");
        assert!(status[1]["read"].as_u64().unwrap() >= 1);
        assert!(status.iter().all(|s| s["read"].as_u64().unwrap() <= input));
        // The summary phase closes with "done" (no progress fields); the last progress
        // status is writing.
        assert_eq!(done_notes(&r), 1);
        assert_eq!(r.notes[r.notes.len() - 2].1["phase"], "done");
        assert_eq!(r.notes.last().unwrap().0, "compressed");
        let last = status.last().unwrap();
        assert_eq!(last["phase"], "writing");
        assert!(last["tokens"].as_u64().unwrap() >= 1);
        assert_eq!(last["budget"], 819);
    }

    #[test]
    fn after_compressing_the_next_turn_fits_without_another_summary() {
        let m = chat(20, 80, "what was my name?");
        let summary = "FACTS: name Ada.\nU asked; A answered.";
        let mut e = Fake::new(4096, vec![says(summary)]);
        let stop = AtomicBool::new(false);
        let r = run(&mut e, &job(Overflow::Compress, &m, None), &stop, HEARTBEAT);
        assert_eq!(e.calls, 1);
        // The desktop sends the kept turns, the reply and a new turn, with the summary.
        let kept = r.report.compressed.as_ref().unwrap()["kept_messages"]
            .as_u64()
            .unwrap() as usize;
        let mut next = vec![m[0].clone()];
        next.extend(m[m.len() - kept..].iter().cloned());
        next.push(msg("assistant", "Ada."));
        next.push(msg("user", "thanks"));
        let r2 = run(
            &mut e,
            &job(Overflow::Compress, &next, Some(summary)),
            &stop,
            HEARTBEAT,
        );
        assert_eq!(e.calls, 1, "no second summary");
        assert!(r2.report.compressed.is_none());
        assert_eq!(r2.report.trimmed_messages, Some(0));
        assert!(content(&r2.messages[1]).contains("FACTS: name Ada."));
        assert_eq!(r2.messages.len(), 3 + kept + 2);
    }

    #[test]
    fn drop_mode_and_small_contexts_never_summarize() {
        let m = chat(20, 100, "what was my name?");
        let stop = AtomicBool::new(false);
        let mut e = Fake::new(4096, vec![]);
        let r = run(&mut e, &job(Overflow::Drop, &m, None), &stop, HEARTBEAT);
        assert_eq!(e.calls, 0);
        assert!(r.report.fallback.is_none());
        assert!(r.report.trimmed_messages.unwrap() > 0);
        assert!(r.notes.is_empty());

        let m = chat(10, 100, "what was my name?");
        let mut e = Fake::new(2048, vec![]);
        let r = run(&mut e, &job(Overflow::Compress, &m, None), &stop, HEARTBEAT);
        assert_eq!(e.calls, 0);
        assert_eq!(r.report.fallback, Some("small_context"));
        assert!(r.report.trimmed_messages.unwrap() > 0);
    }

    #[test]
    fn a_turn_that_fits_reports_zero_trimmed_and_nothing_else() {
        let m = chat(2, 10, "hi");
        let stop = AtomicBool::new(false);
        let mut e = Fake::new(4096, vec![]);
        let r = run(&mut e, &job(Overflow::Compress, &m, None), &stop, HEARTBEAT);
        assert_eq!(e.calls, 0);
        assert_eq!(r.messages.len(), m.len());
        assert_eq!(r.report.trimmed_messages, Some(0));
        assert!(r.report.compressed.is_none() && r.report.fallback.is_none());
        assert!(r.notes.is_empty());
    }

    #[test]
    fn max_tokens_is_fitted_to_the_room_left() {
        assert_eq!(fit_max_tokens(1024, 3000, 4096), 1024);
        assert_eq!(fit_max_tokens(2048, 3000, 4096), 1096);
        assert_eq!(fit_max_tokens(2048, 4096, 4096), 2048);
    }

    fn req(v: serde_json::Value) -> ChatCompletionRequest {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn summary_budget_is_checked_and_needs_overflow() {
        let limits = RequestLimits::default();
        let user = serde_json::json!([{"role": "user", "content": "hi"}]);
        let mut r = req(serde_json::json!({ "messages": user, "summary_budget": 512 }));
        let e = parse_overflow(&mut r, &limits).err().unwrap();
        assert!(e.contains("summary_budget needs overflow"), "{e}");
        let mut r = req(serde_json::json!({
            "messages": user, "overflow": "compress", "summary_budget": 127
        }));
        let e = parse_overflow(&mut r, &limits).err().unwrap();
        assert!(e.contains("at least 128"), "{e}");
        let mut r = req(serde_json::json!({
            "messages": user, "overflow": "compress", "summary_budget": 128
        }));
        assert_eq!(
            parse_overflow(&mut r, &limits).unwrap().budget_override,
            Some(128)
        );
        let mut r = req(serde_json::json!({ "messages": user, "overflow": "compress" }));
        assert_eq!(
            parse_overflow(&mut r, &limits).unwrap().budget_override,
            None
        );
    }

    #[test]
    fn overflow_values_are_checked() {
        let limits = RequestLimits::default();
        let mut r = req(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}], "overflow": "trim"
        }));
        let e = parse_overflow(&mut r, &limits).err().unwrap();
        assert!(e.contains("\"compress\", \"drop\" or \"error\""), "{e}");
        let mut r = req(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}], "history_summary": "x"
        }));
        let e = parse_overflow(&mut r, &limits).err().unwrap();
        assert!(e.contains("history_summary needs overflow"), "{e}");
        let mut r = req(serde_json::json!({
            "messages": [{"role": "system", "content": "s"}], "overflow": "drop"
        }));
        assert!(parse_overflow(&mut r, &limits).is_err());
        let mut r = req(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "overflow": "compress", "history_summary": "  "
        }));
        let p = parse_overflow(&mut r, &limits).unwrap();
        assert!(p.summary.is_none() && p.pre_trimmed == 0 && p.mode == Overflow::Compress);
    }

    #[test]
    fn the_request_caps_drop_whole_old_turns_with_overflow() {
        let limits = RequestLimits::default(); // 256 messages
        let m = chat(150, 1, "latest");
        let mut r = req(serde_json::json!({ "messages": m, "overflow": "drop" }));
        let p = parse_overflow(&mut r, &limits).unwrap();
        assert!(r.messages.len() <= 256);
        assert_eq!(r.messages[0].role, "system");
        assert_eq!(content(r.messages.last().unwrap()), "latest");
        assert_eq!(p.pre_trimmed % 2, 0);
        assert_eq!(p.pre_trimmed + r.messages.len(), m.len());
        // Over the cap without overflow is still the unchanged 400.
        let mut plain = req(serde_json::json!({ "messages": m }));
        plain.overflow = None;
        assert!(validate_request(&plain, &limits).is_err());
    }

    #[test]
    fn requests_and_responses_without_overflow_are_unchanged_on_the_wire() {
        let r = req(serde_json::json!({ "messages": [{"role": "user", "content": "hi"}] }));
        assert!(r.overflow.is_none() && r.history_summary.is_none());
        let resp = ChatCompletionResponse {
            id: "x".into(),
            object: "chat.completion",
            created: 0,
            model: "m".into(),
            choices: Vec::new(),
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            timings: None,
            outcome: Outcome::error(4, "e"),
            compressed: None,
            trimmed_messages: None,
            compress_fallback: None,
        };
        let j = serde_json::to_value(&resp).unwrap();
        for k in ["compressed", "trimmed_messages", "compress_fallback"] {
            assert!(j.get(k).is_none(), "{k}");
        }
    }

    // ── The summary block on real chat templates (GGUF metadata only; skip when absent) ──

    fn tokenizer(name: &str) -> Option<artificer_core::Tokenizer> {
        let p = crate::test_common::test_model(name)?;
        let g = gguf::GgufModel::load(p).unwrap();
        Some(artificer_core::Tokenizer::from_gguf(&g).unwrap())
    }

    /// systems, summary block, kept turns: user/assistant alternate after the systems.
    fn compressed_turn() -> Vec<ChatMessage> {
        let m = vec![
            msg("system", "You are terse."),
            msg("user", "old question"),
            msg("assistant", "old answer"),
            msg("user", "kept question"),
            msg("assistant", "kept answer"),
            msg("user", "latest question"),
        ];
        let s = compress::split(&m);
        compress::assemble(&s.systems, Some("FACTS: name Ada."), &s.units[1..])
    }

    fn assert_block_renders(tok: &artificer_core::Tokenizer) -> String {
        let (p, src) =
            crate::prompt::messages_to_prompt(tok, &compressed_turn(), &[], &ToolMode::None)
                .unwrap();
        assert!(p.template_error().is_none(), "{:?}", p.template_error());
        assert_eq!(src, artificer_core::TemplateSource::GgufJinja);
        let text = p.text().to_owned();
        assert_eq!(text.matches(SUMMARY_CONTEXT_HEADER).count(), 1, "{text}");
        let sys = text.find("You are terse.").unwrap();
        let sum = text.find("FACTS: name Ada.").unwrap();
        let kept = text.find("kept question").unwrap();
        assert!(sys < sum && sum < kept, "{text}");
        text
    }

    #[test]
    fn summary_block_alternates_on_nemotron_llama_and_strict_qwen3_style_templates() {
        if let Some(tok) = tokenizer("NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf") {
            assert_block_renders(&tok);
            // A ChatML template that refuses anything but system?, then strict user/assistant
            // alternation (as Qwen3- and Mistral-family templates do).
            let mut strict = tok.clone();
            strict.chat_template = Some(STRICT_CHATML.into());
            let text = assert_block_renders(&strict);
            assert_eq!(
                text,
                format!(
                    "<|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\n{SUMMARY_CONTEXT_HEADER}\nFACTS: name Ada.<|im_end|>\n<|im_start|>assistant\n{SUMMARY_ACK}<|im_end|>\n<|im_start|>user\nkept question<|im_end|>\n<|im_start|>assistant\nkept answer<|im_end|>\n<|im_start|>user\nlatest question<|im_end|>\n<|im_start|>assistant\n"
                )
            );
        }
        if let Some(tok) = tokenizer("tiny-vicuna-1b.q4_k_m.gguf") {
            if tok.chat_template.is_some() {
                assert_block_renders(&tok);
            }
        }
    }

    const STRICT_CHATML: &str = "{%- set loop_messages = messages -%}\
{%- if messages[0]['role'] == 'system' -%}\
{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' -}}\
{%- set loop_messages = messages[1:] -%}\
{%- endif -%}\
{%- for message in loop_messages -%}\
{%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) -%}\
{{- raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') -}}\
{%- endif -%}\
{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' -}}\
{%- endfor -%}\
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}";

    // ── End-to-end on a real model (CPU, `$ARTIFICER_TEST_MODELS`; skip when absent) ──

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

    async fn body(resp: Response) -> (StatusCode, String) {
        let code = resp.status();
        let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        (code, String::from_utf8(b.to_vec()).unwrap())
    }

    fn long_history(overflow: Option<&str>, stream: bool) -> ChatCompletionRequest {
        // ~2,600 words over 13 pairs: past 80% of the 2k test model's context.
        let mut r = req(serde_json::json!({
            "messages": chat(13, 100, "Say OK."),
            "max_tokens": 2, "temperature": 0, "seed": 1, "stream": stream,
        }));
        r.overflow = overflow.map(str::to_owned);
        r
    }

    fn final_chunk(sse: &str) -> serde_json::Value {
        let data: Vec<&str> = sse
            .lines()
            .filter_map(|l| l.strip_prefix("data:"))
            .map(str::trim)
            .collect();
        assert_eq!(data.last(), Some(&"[DONE]"));
        serde_json::from_str(data[data.len() - 2]).unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn e2e_models_list_overflow_modes_backend_and_n_ctx() {
        let Some(state) = state_for("tiny-vicuna-1b.q4_k_m.gguf") else {
            return;
        };
        let (_, b) = body(
            super::super::list_models(State(state))
                .await
                .into_response(),
        )
        .await;
        let j: serde_json::Value = serde_json::from_str(&b).unwrap();
        let card = &j["data"][0];
        assert_eq!(
            card["overflow_modes"],
            serde_json::json!(["compress", "drop", "error"])
        );
        assert_eq!(card["backend"], "cpu");
        assert!(card["n_ctx"].as_u64().unwrap() >= 512);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn e2e_unknown_overflow_is_400_and_drop_and_fallback_report_on_both_paths() {
        let Some(state) = state_for("tiny-vicuna-1b.q4_k_m.gguf") else {
            return;
        };
        let call = |r| super::super::chat_completions(State(Arc::clone(&state)), Json(r));
        let mut bad = long_history(Some("trim"), false);
        bad.messages.truncate(2);
        let (code, b) = body(call(bad).await).await;
        assert_eq!(code, StatusCode::BAD_REQUEST, "{b}");

        // The 2k model is under the compress floor: compress is refused there.
        for (mode, fallback) in [("drop", None::<&str>)] {
            let (code, b) = body(call(long_history(Some(mode), false)).await).await;
            assert_eq!(code, StatusCode::OK, "{b}");
            let j: serde_json::Value = serde_json::from_str(&b).unwrap();
            assert!(j["trimmed_messages"].as_u64().unwrap() > 0, "{j}");
            assert_eq!(j["compress_fallback"].as_str(), fallback);
            assert!(j.get("compressed").is_none());

            let (_, sse) = body(call(long_history(Some(mode), true)).await).await;
            let last = final_chunk(&sse);
            assert!(last["trimmed_messages"].as_u64().unwrap() > 0, "{last}");
            assert_eq!(last["compress_fallback"].as_str(), fallback);
            assert!(last["finish_reason"].is_string());
        }
    }

    /// The summarizer renders each real template's own think-off cue, so the prefill
    /// fallback does not fire; the chat path (flag unset) is unchanged and still thinks.
    #[test]
    fn summarizer_uses_the_templates_think_off_cue_and_chat_path_is_unchanged() {
        let msgs = vec![msg("system", "S"), msg("user", "U")];
        let cases = [
            (
                "NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf",
                "<|im_start|>assistant\n<think></think>",
            ),
            (
                "Qwen3-0.6B-Q8_0.gguf",
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            ),
            (
                "Qwen_Qwen3-4B-Q4_K_M.gguf",
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            ),
        ];
        for (name, think_off) in cases {
            let Some(tok) = tokenizer(name) else { continue };
            let (open, close) = (tok.token_id("<think>"), tok.token_id("</think>"));
            assert!(open.is_some() && close.is_some(), "{name}");
            let prefill = tok
                .encode_segments(
                    &[artificer_core::Segment::Template(SUMMARIZER_THINK_PREFILL)],
                    false,
                )
                .unwrap();
            // Chat path: identical with the flag unset, and thinking stays on.
            let (chat, _) =
                crate::prompt::messages_to_prompt(&tok, &msgs, &[], &ToolMode::None).unwrap();
            let (unset, _) =
                crate::prompt::messages_to_prompt_with(&tok, &msgs, &[], &ToolMode::None, None)
                    .unwrap();
            assert_eq!(chat.text(), unset.text(), "{name}");
            let chat_ids = chat.encode(&tok, true).unwrap();
            assert_eq!(chat_ids, unset.encode(&tok, true).unwrap(), "{name}");
            assert!(!chat.text().ends_with(think_off), "{name}");
            // Summarizer path: the template's own think-off cue, no fallback prefill.
            let (summ, _) = crate::prompt::messages_to_prompt_with(
                &tok,
                &msgs,
                &[],
                &ToolMode::None,
                Some(false),
            )
            .unwrap();
            assert!(
                summ.text().ends_with(think_off),
                "{name}: {:?}",
                summ.text()
            );
            let mut ids = summ.encode(&tok, true).unwrap();
            let before = ids.clone();
            assert!(
                !prefill_empty_think(&mut ids, open, close, &prefill),
                "{name}"
            );
            assert_eq!(ids, before, "{name}");
            // Before the fix (flag unset), Nemotron opened thinking and needed the fallback.
            if name.starts_with("NVIDIA-Nemotron") {
                let mut old = chat_ids.clone();
                assert!(prefill_empty_think(&mut old, open, close, &prefill));
            }
        }
    }

    /// Templates that don't read `enable_thinking` (Llama 3.2, tiny-vicuna) render the
    /// summarizer prompt byte-identically with the flag false or unset. GGUF metadata only.
    #[test]
    fn summarizer_flag_is_byte_identical_on_templates_without_it() {
        let msgs = vec![msg("system", "S"), msg("user", "U")];
        for name in [
            "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            "tiny-vicuna-1b.q4_k_m.gguf",
        ] {
            let Some(tok) = tokenizer(name) else { continue };
            let render = |flag| {
                crate::prompt::messages_to_prompt_with(&tok, &msgs, &[], &ToolMode::None, flag)
                    .unwrap()
                    .0
            };
            let (off, unset) = (render(Some(false)), render(None));
            assert_eq!(off.text(), unset.text(), "{name}");
            assert_eq!(
                off.encode(&tok, true).unwrap(),
                unset.encode(&tok, true).unwrap(),
                "{name}"
            );
        }
    }

    #[test]
    fn summarizer_think_prefill_applied_only_when_the_template_opens_think() {
        use artificer_runtime::ThinkTracker;
        const OPEN: u32 = 900;
        const CLOSE: u32 = 901;
        const ASSIST: u32 = 7;
        const NL: u32 = 10;
        let prefill = [NL, CLOSE, NL, NL];
        // Nemotron-style: the generation prompt ends `assistant\n<think>\n`.
        let mut opens = vec![1, 2, ASSIST, NL, OPEN, NL];
        assert!(prefill_empty_think(
            &mut opens,
            Some(OPEN),
            Some(CLOSE),
            &prefill
        ));
        assert_eq!(opens, [1, 2, ASSIST, NL, OPEN, NL, NL, CLOSE, NL, NL]);
        // After the prefill the reply no longer starts in thinking.
        assert!(!ThinkTracker::with_ids(Some(OPEN), Some(CLOSE), &opens).starts_inside());
        // Llama-style: no think tokens at all.
        let mut plain = vec![1, 2, ASSIST, NL];
        assert!(!prefill_empty_think(
            &mut plain,
            Some(OPEN),
            Some(CLOSE),
            &prefill
        ));
        assert_eq!(plain, [1, 2, ASSIST, NL]);
        // A model without think tokens in its vocab.
        let mut none = vec![1, 2, ASSIST, NL];
        assert!(!prefill_empty_think(&mut none, None, None, &prefill));
        assert_eq!(none, [1, 2, ASSIST, NL]);
        // A closed think block earlier in the prompt does not count as open.
        let mut closed = vec![1, OPEN, 3, CLOSE, ASSIST, NL];
        assert!(!prefill_empty_think(
            &mut closed,
            Some(OPEN),
            Some(CLOSE),
            &prefill
        ));
        assert_eq!(closed, [1, OPEN, 3, CLOSE, ASSIST, NL]);
        assert_eq!(SUMMARIZER_THINK_PREFILL, "\n</think>\n\n");
    }

    // ── Skip is reported as "skipped", apart from a Stop's "cancelled" ──

    #[test]
    fn reset_remembers_a_skip_but_not_a_stop() {
        let cases = [
            (false, false, false),
            (true, false, true),
            (false, true, false),
            (true, true, false),
        ];
        for (skip, cancel, want) in cases {
            let f = PhaseFlags::default();
            f.skip.store(skip, Ordering::SeqCst);
            f.cancel.store(cancel, Ordering::SeqCst);
            f.reset();
            assert_eq!(f.was_skipped(), want, "skip {skip} cancel {cancel}");
            assert!(!f.skip.load(Ordering::SeqCst) && !f.cancel.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn only_a_cancelled_fallback_is_relabelled_skipped() {
        let mut r = Report {
            fallback: Some("cancelled"),
            ..Report::default()
        };
        r.label_skip(false);
        assert_eq!(r.fallback, Some("cancelled"));
        r.label_skip(true);
        assert_eq!(r.fallback, Some("skipped"));
        assert_eq!(r.extra()["compress_fallback"], "skipped");
        assert_eq!(Fallback::Skipped.as_str(), "skipped");
        for other in ["empty", "error", "all_thinking"] {
            let mut r = Report {
                fallback: Some(other),
                ..Report::default()
            };
            r.label_skip(true);
            assert_eq!(r.fallback, Some(other));
        }
        let mut none = Report::default();
        none.label_skip(true);
        assert_eq!(none.fallback, None);
    }

    #[test]
    fn a_skip_during_the_summary_reports_skipped_and_a_stop_cancelled() {
        let m = chat(20, 100, "what was my name?");
        for (which, want) in [("skip", "skipped"), ("stop", "cancelled")] {
            let slow = Script {
                read_for: Duration::from_secs(30),
                ..says("never")
            };
            let flags = PhaseFlags::default();
            let gone = AtomicBool::new(false);
            let mut e = Fake::new(4096, vec![slow]);
            let j = job(Overflow::Compress, &m, None);
            let mut r = std::thread::scope(|s| {
                s.spawn(|| {
                    std::thread::sleep(Duration::from_millis(50));
                    let flag = if which == "skip" {
                        &flags.skip
                    } else {
                        &flags.cancel
                    };
                    flag.store(true, Ordering::SeqCst);
                });
                run_flags(&mut e, &j, &flags, &gone)
            });
            // What `prepare` does on both handler paths after the summary phase.
            r.report.label_skip(flags.was_skipped());
            assert_eq!(r.report.fallback, Some(want), "{which}");
            assert_eq!(r.report.extra()["compress_fallback"], want, "{which}");
            assert!(!flags.reply_stopped(false), "{which}: the reply runs");
            assert_eq!(content(r.messages.last().unwrap()), "what was my name?");
        }
    }

    #[test]
    fn a_skip_landing_after_a_good_summary_keeps_it_and_reports_no_fallback() {
        // 80-word turns: over the trigger, and the old turns fit one summarizer chunk.
        let m = chat(20, 80, "what was my name?");
        let flags = PhaseFlags::default();
        let gone = AtomicBool::new(false);
        let mut e = Fake::new(4096, vec![says("FACTS: x.")]);
        e.poke = Some(Arc::clone(&flags.skip));
        let mut r = run_flags(&mut e, &job(Overflow::Compress, &m, None), &flags, &gone);
        r.report.label_skip(flags.was_skipped());
        assert!(r.report.compressed.is_some());
        assert_eq!(r.report.fallback, None);
        assert_eq!(e.calls, 1, "one chunk, one pass");
    }

    // ── route tests: guaranteed compress ──

    /// [`run`] on explicit settings, no Stop.
    fn run_settings(engine: &mut Fake, job: &Job, settings: &CompressSettings) -> Run {
        let notes = TestCell::new(Vec::new());
        let (messages, report) = prepare_messages_with(
            engine,
            job,
            settings,
            &|| false,
            &|| {},
            &mut |n| {
                notes.borrow_mut().push(match n {
                    Note::Status(v) => ("status", v),
                    Note::Compressed(v) => ("compressed", v),
                })
            },
            HEARTBEAT,
        )
        .unwrap();
        Run {
            messages,
            report,
            notes: notes.into_inner(),
            resets: 0,
        }
    }

    fn many(text: &str, n: usize) -> Vec<Script> {
        (0..n).map(|_| says(text)).collect()
    }

    /// T-jump: the history sits at ~99% of the window and the next turn takes it past
    /// 100%. Compress still runs and the summary is within its target: no Drop, no
    /// refusal, at the default 0.80 trigger and at 0.90.
    #[test]
    fn t11_a_jump_past_the_window_still_compresses_within_the_target() {
        let n_ctx = 4096;
        let latest = filler("L", 300);
        let m = chat(19, 102, &latest);
        let e0 = Fake::new(n_ctx, Vec::new());
        let history = e0
            .count_prompt(&m[..m.len() - 1], &[], &ToolMode::None)
            .unwrap();
        let all = e0.count_prompt(&m, &[], &ToolMode::None).unwrap();
        assert!(
            history * 100 >= 98 * n_ctx && history < n_ctx,
            "history {history}"
        );
        assert!(all > n_ctx, "the turn jumps past the window: {all}");
        for at in [None, Some(0.90)] {
            let settings = CompressSettings {
                compress_at: at.unwrap_or(0.80),
                ..CompressSettings::default()
            };
            let target = settings.target_tokens(n_ctx, None);
            let mut e = Fake::new(n_ctx, many("FACTS: the user is Ada.", 8));
            let j = job(Overflow::Compress, &m, None);
            let r = match at {
                None => run(&mut e, &j, &AtomicBool::new(false), HEARTBEAT),
                Some(_) => run_settings(&mut e, &j, &settings),
            };
            let c = r.report.compressed.as_ref().expect("compressed");
            assert_eq!(r.report.fallback, None, "{at:?}");
            assert_eq!(r.report.trimmed_messages, None, "{at:?}: no Drop");
            assert!(words(c["summary"].as_str().unwrap()) <= target);
            assert_eq!(c["summary_cut"], false);
            assert!(c["compress_debug"]["summary_tokens"].as_u64().unwrap() as usize <= target);
            assert_eq!(content(r.messages.last().unwrap()), latest);
            let fits = e.count_prompt(&r.messages, &[], &ToolMode::None).unwrap();
            assert!(fits + 256 <= n_ctx, "{at:?}: reply room ({fits})");
            assert!(r.notes.iter().any(|(k, _)| *k == "compressed"));
        }
    }

    /// Old turns over one summarizer input are folded in chunks, oldest first; each
    /// chunk is one call, the newest summary carries over, and nothing falls back.
    #[test]
    fn t13_a_multi_chunk_fold_is_one_call_per_chunk_and_no_fallback() {
        let m = chat(20, 100, "what was my name?");
        let s = compress::split(&m);
        let chunks = {
            let e = Fake::new(4096, Vec::new());
            let counter = Counted {
                engine: &e,
                tools: &[],
                mode: &ToolMode::None,
            };
            match compress::decide_with_settings(
                Overflow::Compress,
                &s,
                None,
                None,
                None,
                &CompressSettings::default(),
                &counter,
            )
            .unwrap()
            {
                Decision::Compress(p) => p.chunks.len(),
                _ => panic!("expected Compress"),
            }
        };
        assert!(chunks >= 2, "{chunks}");
        let scripts: Vec<Script> = (0..chunks).map(|i| says(&format!("FACTS {i}."))).collect();
        let mut e = Fake::new(4096, scripts);
        let r = run(
            &mut e,
            &job(Overflow::Compress, &m, None),
            &AtomicBool::new(false),
            HEARTBEAT,
        );
        assert_eq!(e.calls, chunks);
        assert_eq!(r.report.fallback, None);
        let c = r.report.compressed.as_ref().unwrap();
        // The chunk summaries joined in order.
        let joined: Vec<String> = (0..chunks).map(|i| format!("FACTS {i}.")).collect();
        assert_eq!(c["summary"], joined.join("\n"));
        assert_eq!(c["compress_debug"]["inner_calls"], chunks);
        assert_eq!(c["compress_debug"]["extra_passes"], 0);
        assert_eq!(c["compress_debug"]["chunks"], chunks);
        let target = CompressSettings::default().target_tokens(4096, None);
        assert!(
            e.budgets.iter().all(|&b| b <= 2 * target),
            "{:?}",
            e.budgets
        );
        assert_eq!(r.resets, 1, "one reset after the whole summary phase");
    }

    /// compress_debug at the route: every first pass, the extra passes apart, at most 3.
    #[test]
    fn t17_compress_debug_reports_the_extra_passes_at_the_route() {
        let m = chat(20, 80, "what was my name?");
        let over: Vec<Script> = (0..6)
            .map(|i| says(&filler(&format!("o{i}w"), 1500)))
            .collect();
        let mut e = Fake::new(4096, over);
        let r = run(
            &mut e,
            &job(Overflow::Compress, &m, None),
            &AtomicBool::new(false),
            HEARTBEAT,
        );
        assert_eq!(r.report.fallback, None);
        let d = &r.report.compressed.as_ref().unwrap()["compress_debug"];
        assert_eq!(d["chunks"], 1);
        assert_eq!(d["passes"], 1 + compress::MAX_EXTRA_PASSES);
        assert_eq!(d["extra_passes"], compress::MAX_EXTRA_PASSES);
        assert_eq!(e.calls, 1 + compress::MAX_EXTRA_PASSES);
        assert_eq!(r.report.compressed.as_ref().unwrap()["summary_cut"], true);
        // A good summary: one pass, no extra.
        let mut e = Fake::new(4096, vec![says("FACTS: x.")]);
        let r = run(
            &mut e,
            &job(Overflow::Compress, &m, None),
            &AtomicBool::new(false),
            HEARTBEAT,
        );
        let d = &r.report.compressed.as_ref().unwrap()["compress_debug"];
        assert_eq!(
            (d["passes"].as_u64(), d["extra_passes"].as_u64()),
            (Some(1), Some(0))
        );
    }

    /// Test at the route, stub model only: chunk
    /// summaries too big to re-condense in one call. The re-condense is re-chunked into
    /// more inner calls than passes, `extra_passes` stays 3, the summary is cut with
    /// `summary_cut`, and the answer is compressed: never a Drop.
    #[test]
    fn t24_rechunked_recondense_reports_inner_calls_and_extra_passes_and_never_drops() {
        // The default settings (summary_target 0.20, in range), 4 chunks.
        let settings = CompressSettings::default();
        let m = chat(40, 100, "what was my name?");
        // Distinct summaries of 2100 words in lines of 10: four are too big for one
        // re-condense call (3 pieces), and so are three (3 pieces again).
        let big: Vec<Script> = (0..40)
            .map(|i| {
                let w: Vec<String> = (0..2100).map(|j| format!("b{i}w{j}")).collect();
                let lines: Vec<String> = w.chunks(10).map(|c| c.join(" ")).collect();
                says(&lines.join("\n"))
            })
            .collect();
        let mut e = Fake::new(4096, big);
        let r = run_settings(&mut e, &job(Overflow::Compress, &m, None), &settings);
        assert_eq!(r.report.fallback, None);
        assert_eq!(r.report.trimmed_messages, None);
        let c = r.report.compressed.as_ref().expect("compressed");
        assert_eq!(c["summary_cut"], true);
        let d = &c["compress_debug"];
        let chunks = d["chunks"].as_u64().unwrap() as usize;
        let passes = d["passes"].as_u64().unwrap() as usize;
        let inner = d["inner_calls"].as_u64().unwrap() as usize;
        assert_eq!(d["extra_passes"], compress::MAX_EXTRA_PASSES);
        assert_eq!(passes, chunks + compress::MAX_EXTRA_PASSES);
        assert!(inner > passes, "inner {inner} passes {passes}");
        assert_eq!(e.calls, inner);
        // F1/F4: the bound is logged and met exactly: 4 chunks + 3 extra passes x 3 pieces.
        assert_eq!(chunks, 4);
        assert_eq!(d["max_pieces"], 3);
        assert_eq!(d["retries"], 0);
        assert_eq!(d["call_bound"], 13);
        assert_eq!(inner, 13);
        assert_eq!(c["summary_failed"], false);
        // The status notes name the inner calls of a re-chunked pass.
        assert!(r
            .notes
            .iter()
            .any(|(k, v)| *k == "status" && v["parts"].as_u64().is_some_and(|n| n > 1)));
        assert_eq!(content(r.messages.last().unwrap()), "what was my name?");
    }

    /// F5 notice: the summarizer fails on chunk 1 twice. The
    /// earlier summary is kept word for word, and the response says `summary_failed`
    /// (in `compressed` and on the final chunk) so the app can tell the user.
    #[test]
    fn t34_a_failed_summarizer_sets_summary_failed_and_keeps_the_earlier_summary() {
        let m = chat(20, 80, "what was my name?");
        let old = "FACTS: my name is Ada.";
        let broken = Script {
            error: Some("boom".into()),
            ..says("")
        };
        let mut e = Fake::new(4096, vec![broken.clone(), broken]);
        let r = run(
            &mut e,
            &job(Overflow::Compress, &m, Some(old)),
            &AtomicBool::new(false),
            HEARTBEAT,
        );
        assert_eq!(r.report.fallback, None);
        let c = r.report.compressed.as_ref().expect("compressed");
        assert_eq!(c["summary"], old);
        assert_eq!(c["summary_failed"], true);
        assert_eq!(c["summary_omitted"], false);
        assert_eq!(c["compress_debug"]["failed_passes"], 2);
        assert_eq!(r.report.extra()["summary_failed"], true);
        assert!(r
            .notes
            .iter()
            .any(|(k, v)| *k == "compressed" && v["summary_failed"] == true));
        // A good summary: no flag on the final chunk.
        let mut e = Fake::new(4096, vec![says("FACTS: x.")]);
        let r = run(
            &mut e,
            &job(Overflow::Compress, &m, Some(old)),
            &AtomicBool::new(false),
            HEARTBEAT,
        );
        assert_eq!(
            r.report.compressed.as_ref().unwrap()["summary_failed"],
            false
        );
        assert!(r.report.extra().get("summary_failed").is_none());
    }
}

/// 0.1.2: error mode, the
/// latest-too-long refusal in every mode, and the request's `compress_at` /
/// `summary_target`. No model: a word-counting engine.
#[cfg(test)]
mod pr2_tests {
    use super::*;

    /// One token per word, plus 3 per message and 3 for the generation prompt.
    struct Words {
        n_ctx: usize,
        calls: usize,
    }

    fn words(t: &str) -> usize {
        t.split_whitespace().count()
    }

    impl TurnEngine for Words {
        fn n_ctx(&self) -> usize {
            self.n_ctx
        }
        fn chat_template(&self) -> Option<&str> {
            None
        }
        fn count_prompt(
            &self,
            messages: &[ChatMessage],
            _tools: &[Tool],
            _mode: &ToolMode,
        ) -> Result<usize, String> {
            Ok(messages
                .iter()
                .map(|m| words(m.content.as_deref().unwrap_or("")) + 3)
                .sum::<usize>()
                + 3)
        }
        fn count_text(&self, text: &str) -> usize {
            words(text)
        }
        fn head_tail(&self, text: &str, head: usize, tail: usize) -> (String, String) {
            let w: Vec<&str> = text.split_whitespace().collect();
            let h = w[..head.min(w.len())].join(" ");
            let t = w[w.len().saturating_sub(tail)..].join(" ");
            (h, t)
        }
        fn summarize(
            &mut self,
            _messages: &[ChatMessage],
            _cfg: &GenerateConfig,
            _on_token: &mut dyn FnMut(),
            _is_cancelled: &mut dyn FnMut() -> bool,
        ) -> Result<SummaryOut, String> {
            self.calls += 1;
            Err("no summarizer in these tests".into())
        }
    }

    fn msg(role: &str, text: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: Some(text.into()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    fn text(n: usize) -> String {
        vec!["w"; n].join(" ")
    }

    /// A system message, `pairs` user/assistant pairs of `n` words, then a latest turn of
    /// `latest` words.
    fn chat(pairs: usize, n: usize, latest: usize) -> Vec<ChatMessage> {
        let mut v = vec![msg("system", "terse")];
        for _ in 0..pairs {
            v.push(msg("user", &text(n)));
            v.push(msg("assistant", &text(n)));
        }
        v.push(msg("user", &text(latest)));
        v
    }

    fn job(mode: Overflow, messages: &[ChatMessage]) -> Job {
        Job {
            mode,
            summary: None,
            budget_override: None,
            split: compress::split(messages),
            pre_trimmed: 0,
            tools: Vec::new(),
            tool_mode: ToolMode::None,
            cfg: summary_config(64),
        }
    }

    fn turn(
        e: &mut Words,
        mode: Overflow,
        m: &[ChatMessage],
        settings: &CompressSettings,
    ) -> Result<(Vec<ChatMessage>, Report), TurnError> {
        prepare_messages_with(
            e,
            &job(mode, m),
            settings,
            &|| false,
            &|| {},
            &mut |_| {},
            HEARTBEAT,
        )
    }

    fn tokens(e: &Words, m: &[ChatMessage]) -> usize {
        e.count_prompt(m, &[], &ToolMode::None).unwrap()
    }

    #[test]
    fn error_mode_passes_an_over_trigger_chat_through_unchanged() {
        let mut e = Words {
            n_ctx: 4096,
            calls: 0,
        };
        let m = chat(10, 170, 20);
        let n = tokens(&e, &m);
        // Over the 80% trigger (3276), but it still fits next to the reply reserve.
        assert!(n > 3276 && n + compress::REPLY_RESERVE <= 4096, "{n}");
        let (out, report) = turn(&mut e, Overflow::Error, &m, &CompressSettings::default())
            .expect("served unchanged");
        assert_eq!(out.len(), m.len());
        assert_eq!(report.trimmed_messages, Some(0));
        assert!(report.compressed.is_none() && report.fallback.is_none());
        assert_eq!(e.calls, 0, "no summary in error mode");
    }

    #[test]
    fn error_mode_refuses_a_chat_that_no_longer_fits_with_context_length_exceeded() {
        let mut e = Words {
            n_ctx: 4096,
            calls: 0,
        };
        let m = chat(11, 175, 20);
        let n = tokens(&e, &m);
        assert!(n + compress::REPLY_RESERVE > 4096, "{n}");
        let Err(err) = turn(&mut e, Overflow::Error, &m, &CompressSettings::default()) else {
            panic!("expected a refusal")
        };
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.code, Some(CONTEXT_LENGTH_EXCEEDED));
        assert!(err.message.contains("n_ctx=4096"), "{}", err.message);
        assert!(err.message.contains(&n.to_string()), "{}", err.message);
        assert_eq!(e.calls, 0);
        // Error mode also allows a context under 4,096 (only compress is refused there).
        let mut small = Words {
            n_ctx: 2048,
            calls: 0,
        };
        let fits = chat(4, 200, 20);
        assert!(turn(
            &mut small,
            Overflow::Error,
            &fits,
            &CompressSettings::default()
        )
        .is_ok());
    }

    #[test]
    fn a_latest_turn_too_long_on_its_own_is_refused_in_every_mode() {
        for (mode, n_ctx) in [
            (Overflow::Drop, 4096),
            (Overflow::Compress, 4096),
            (Overflow::Compress, 2048), // small context: checked here too
            (Overflow::Drop, 2048),
            (Overflow::Error, 4096),
        ] {
            let mut e = Words { n_ctx, calls: 0 };
            let m = chat(2, 50, n_ctx - 200);
            let Err(err) = turn(&mut e, mode, &m, &CompressSettings::default()) else {
                panic!("expected a refusal")
            };
            assert_eq!(err.status, StatusCode::BAD_REQUEST, "{mode:?}");
            assert_eq!(err.code, Some(CONTEXT_LENGTH_EXCEEDED), "{mode:?}");
            assert!(
                err.message.contains(&format!("n_ctx={n_ctx}")),
                "{mode:?}: {}",
                err.message
            );
            assert_eq!(e.calls, 0, "{mode:?}: no summarizer call");
        }
    }

    #[test]
    fn drop_still_serves_a_latest_turn_that_fits_next_to_the_reserve() {
        let mut e = Words {
            n_ctx: 4096,
            calls: 0,
        };
        let m = chat(10, 170, 3000);
        let (out, report) =
            turn(&mut e, Overflow::Drop, &m, &CompressSettings::default()).expect("dropped");
        assert!(report.trimmed_messages.unwrap() > 0);
        assert_eq!(out.last().unwrap().content.as_deref(), Some(&*text(3000)));
    }

    #[test]
    fn compress_at_moves_the_drop_trigger() {
        let mut e = Words {
            n_ctx: 4096,
            calls: 0,
        };
        let m = chat(8, 180, 20);
        let n = tokens(&e, &m);
        assert!(n < 3276 && n > 2457, "{n}");
        let (_, at_80) = turn(&mut e, Overflow::Drop, &m, &CompressSettings::default()).unwrap();
        assert_eq!(at_80.trimmed_messages, Some(0));
        let at_60 = CompressSettings {
            compress_at: 0.60,
            ..CompressSettings::default()
        };
        let (out, r) = turn(&mut e, Overflow::Drop, &m, &at_60).unwrap();
        assert!(r.trimmed_messages.unwrap() > 0);
        assert!(tokens(&e, &out) <= at_60.trigger_tokens(4096));
    }

    fn req(v: serde_json::Value) -> ChatCompletionRequest {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn request_settings_are_checked_and_name_the_field_and_range() {
        let server = CompressSettings::default();
        let m = serde_json::json!([{"role": "user", "content": "hi"}]);
        let bad = req(serde_json::json!({"messages": m, "compress_at": 0.95}));
        let e = request_settings(&bad, server, Overflow::Drop, 8192).unwrap_err();
        assert!(
            e.contains("compress_at must be between 0.50 and 0.90"),
            "{e}"
        );
        let bad = req(serde_json::json!({"messages": m, "summary_target": 0.01}));
        let e = request_settings(&bad, server, Overflow::Compress, 8192).unwrap_err();
        assert!(
            e.contains("summary_target must be between 0.05 and 0.30"),
            "{e}"
        );
        // The no-loop rule is a compress rule: drop takes the same values.
        let tight = req(serde_json::json!({
            "messages": m, "compress_at": 0.50, "summary_target": 0.30
        }));
        assert!(request_settings(&tight, server, Overflow::Compress, 8192).is_err());
        let s = request_settings(&tight, server, Overflow::Drop, 8192).unwrap();
        assert_eq!((s.compress_at, s.summary_target), (0.50, 0.30));
        // Fields not sent: the server's settings, unchecked.
        let plain = req(serde_json::json!({"messages": m}));
        let server = CompressSettings {
            compress_at: 0.7,
            summary_target: 0.1,
        };
        assert_eq!(
            request_settings(&plain, server, Overflow::Compress, 8192).unwrap(),
            server
        );
    }

    #[test]
    fn the_limit_is_the_trigger_for_compress_and_drop_and_the_context_for_error() {
        let s = CompressSettings::default();
        assert!(!over_limit(Overflow::Drop, &s, 3276, 4096));
        assert!(over_limit(Overflow::Drop, &s, 3277, 4096));
        assert!(over_limit(Overflow::Compress, &s, 3277, 4096));
        assert!(!over_limit(Overflow::Error, &s, 3840, 4096));
        assert!(over_limit(Overflow::Error, &s, 3841, 4096));
    }

    #[test]
    fn the_overflow_field_accepts_error_and_a_bad_value_names_all_three() {
        assert_eq!(Overflow::parse("error"), Ok(Overflow::Error));
        for m in [Overflow::Compress, Overflow::Drop, Overflow::Error] {
            assert_eq!(Overflow::parse(m.as_str()), Ok(m));
        }
        let e = Overflow::parse("trim").unwrap_err();
        for v in ["\"compress\"", "\"drop\"", "\"error\""] {
            assert!(e.contains(v), "{e}");
        }
    }

    #[test]
    fn error_outcomes_carry_the_code_only_when_set() {
        let j = serde_json::to_value(Outcome::error_with_code(
            8,
            "too long",
            Some(CONTEXT_LENGTH_EXCEEDED),
        ))
        .unwrap();
        assert_eq!(j["error"]["code"], CONTEXT_LENGTH_EXCEEDED);
        assert_eq!(j["error"]["type"], "invalid_request_error");
        assert_eq!(j["max_tokens"], 8);
        let j = serde_json::to_value(Outcome::error(8, "boom")).unwrap();
        assert!(j["error"].get("code").is_none(), "{j}");
    }

    // ── reply-cap follow-up ──

    #[test]
    fn too_long_texts_start_with_the_desktops_words() {
        // desktop/tests/pr2-too-long-notice.test.cjs feeds these exact texts to
        // `resetKind`; keep the two in step.
        assert_eq!(
            latest_too_long_error(3039, 2048).message,
            "context length exceeded: the latest message is too long for the context: 3039 \
             tokens with the system messages, plus 256 reserved for the reply, is more than \
             n_ctx=2048"
        );
        assert_eq!(
            chat_too_long_error(2100, 2048).message,
            "context length exceeded: the chat no longer fits the context: 2100 prompt tokens, \
             plus 256 reserved for the reply, is more than n_ctx=2048; shorten the chat, or \
             send \"overflow\": \"drop\" (or \"compress\" with a context of 4,096 or more)"
        );
        assert_eq!(
            no_user_too_long_error(2100, 2048).message,
            "context length exceeded: the messages are too long for the context: 2100 prompt \
             tokens, plus 256 reserved for the reply, is more than n_ctx=2048"
        );
        for e in [
            latest_too_long_error(1, 2),
            chat_too_long_error(1, 2),
            no_user_too_long_error(1, 2),
        ] {
            assert!(e.message.starts_with(CONTEXT_LENGTH_EXCEEDED_TEXT));
            assert_eq!(e.code, Some(CONTEXT_LENGTH_EXCEEDED));
        }
    }

    #[test]
    fn error_mode_gives_a_single_too_long_message_its_own_text() {
        // Drop or compress could not help it, so no such advice.
        let mut e = Words {
            n_ctx: 4096,
            calls: 0,
        };
        let m = chat(2, 50, 4096 - 200);
        let Err(err) = turn(&mut e, Overflow::Error, &m, &CompressSettings::default()) else {
            panic!("expected a refusal")
        };
        assert_eq!(err.code, Some(CONTEXT_LENGTH_EXCEEDED));
        assert!(
            err.message.contains("the latest message is too long"),
            "{}",
            err.message
        );
        assert!(!err.message.contains("\"drop\""), "{}", err.message);
    }

    #[test]
    fn error_mode_ignores_the_request_trigger_fields() {
        // N11.
        let server = CompressSettings::default();
        let m = serde_json::json!([{"role": "user", "content": "hi"}]);
        let bad =
            req(serde_json::json!({"messages": m, "compress_at": 0.99, "summary_target": 0.9}));
        assert_eq!(
            request_settings(&bad, server, Overflow::Error, 8192).unwrap(),
            server
        );
        assert!(request_settings(&bad, server, Overflow::Drop, 8192).is_err());
    }

    #[test]
    fn a_compress_turned_into_a_small_context_drop_is_refused() {
        // the route refuses what the decision labels small_context.
        let small = Report {
            fallback: Some(compress::Fallback::SmallContext.as_str()),
            ..Report::default()
        };
        let err = refuse_small_compress(Overflow::Compress, &small, 2048).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.code, None);
        assert_eq!(
            err.message,
            "compress needs a context of at least 4,096 tokens (n_ctx=2048); send \
             \"overflow\": \"drop\" or \"error\""
        );
        assert!(refuse_small_compress(Overflow::Drop, &small, 2048).is_ok());
        assert!(refuse_small_compress(Overflow::Compress, &Report::default(), 2048).is_ok());
        let mut e = Words {
            n_ctx: 2048,
            calls: 0,
        };
        let m = chat(10, 100, 20);
        let (_, report) = turn(&mut e, Overflow::Compress, &m, &CompressSettings::default())
            .expect("decided as a drop");
        assert!(refuse_small_compress(Overflow::Compress, &report, 2048).is_err());
    }
}
