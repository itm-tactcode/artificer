//! The per-request thinking switch on `POST /v1/chat/completions`.
//!
//! Three optional request fields can turn a reasoning model's thinking off for one request:
//!
//! - `think`: `true` or `false` (Ollama style);
//! - `chat_template_kwargs`: an object whose only accepted key is `enable_thinking` (a bool);
//! - `reasoning_effort`: `"none"` (off) or `"low"`, `"medium"`, `"high"` (on).
//!
//! The fields are read as raw JSON (see [`present_value`]) and checked here, so a wrong type
//! or an unknown value is an HTTP 400 in the server's error shape, never axum's 422 plain
//! text and never a quiet fall-back that could leave thinking on. Only an explicit, valid
//! off value gives [`Thinking::Off`]; the result is a three-state enum, so nothing a caller
//! sends (for example other `chat_template_kwargs` keys) can reach the chat template.
//!
//! Error messages echo no caller data beyond a clipped string (at most [`MAX_ECHO_CHARS`]
//! characters) or the JSON type name, so a huge or nested value cannot inflate the reply.

use serde::{Deserialize, Deserializer};
use serde_json::Value;

use crate::api_types::ChatCompletionRequest;

/// What a request asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Thinking {
    /// No thinking field was sent: the template decides, exactly as before this switch.
    #[default]
    Unset,
    /// Explicitly on. Rendered exactly like [`Thinking::Unset`] (no flag in the template).
    On,
    /// Explicitly off: the template's own think-off cue, plus the closing-tag prefill when the
    /// prompt still ends inside an open think block.
    Off,
}

impl Thinking {
    /// The `enable_thinking` value for the chat template's context. Only [`Thinking::Off`]
    /// sets it; `On` and `Unset` leave the variable undefined, as chat requests always have.
    pub fn enable_thinking(self) -> Option<bool> {
        match self {
            Thinking::Off => Some(false),
            Thinking::On | Thinking::Unset => None,
        }
    }
}

/// Longest stretch of a caller's string (or key name) that an error message repeats.
pub const MAX_ECHO_CHARS: usize = 32;

/// The values `reasoning_effort` accepts.
const EFFORTS: [&str; 4] = ["none", "low", "medium", "high"];

/// Serde helper: keeps a present JSON `null` as `Some(Value::Null)` (a plain `Option` would
/// read it as absent), so `"think": null` is refused instead of ignored.
pub fn present_value<'de, D>(d: D) -> Result<Option<Value>, D::Error>
where
    D: Deserializer<'de>,
{
    Value::deserialize(d).map(Some)
}

/// The first [`MAX_ECHO_CHARS`] characters of `s`, with an ellipsis when it was longer.
/// Stops counting after the limit, so a megabyte string costs nothing extra.
fn clip(s: &str) -> String {
    let mut out: String = s.chars().take(MAX_ECHO_CHARS).collect();
    if s.chars().nth(MAX_ECHO_CHARS).is_some() {
        out.push('…');
    }
    out
}

/// How an error names a bad value: a clipped, quoted string, or only the JSON type.
fn got(v: &Value) -> String {
    match v {
        Value::String(s) => format!("string {:?}", clip(s)),
        Value::Null => "null".into(),
        Value::Bool(_) => "bool".into(),
        Value::Number(_) => "number".into(),
        Value::Array(_) => "array".into(),
        Value::Object(_) => "object".into(),
    }
}

fn parse_think(v: &Value) -> Result<bool, String> {
    match v {
        Value::Bool(b) => Ok(*b),
        other => Err(format!("think must be true or false (got {})", got(other))),
    }
}

/// `Ok(None)` when the object has no `enable_thinking`. Any other key is refused (a typo
/// such as `enable_thinkng` must not leave thinking on), and the object itself is never
/// passed on: only the bool leaves this function.
fn parse_kwargs(v: &Value) -> Result<Option<bool>, String> {
    let Value::Object(map) = v else {
        return Err(format!(
            "chat_template_kwargs must be an object with enable_thinking (got {})",
            got(v)
        ));
    };
    if let Some(key) = map.keys().find(|k| k.as_str() != "enable_thinking") {
        return Err(format!(
            "chat_template_kwargs only supports \"enable_thinking\" (got key {:?})",
            clip(key)
        ));
    }
    match map.get("enable_thinking") {
        None => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(other) => Err(format!(
            "chat_template_kwargs.enable_thinking must be true or false (got {})",
            got(other)
        )),
    }
}

/// The accepted level (as a static string) and whether it means thinking is on.
fn parse_effort(v: &Value) -> Result<(&'static str, bool), String> {
    if let Value::String(s) = v {
        if let Some(e) = EFFORTS.iter().copied().find(|e| *e == s.as_str()) {
            return Ok((e, e != "none"));
        }
    }
    Err(format!(
        "reasoning_effort must be \"none\", \"low\", \"medium\" or \"high\" (got {})",
        got(v)
    ))
}

/// Check the three fields and fold them into one setting. Every present field must be valid;
/// fields that disagree (one on, one off) are refused rather than guessed at.
pub fn parse_thinking(
    think: Option<&Value>,
    chat_template_kwargs: Option<&Value>,
    reasoning_effort: Option<&Value>,
) -> Result<Thinking, String> {
    // (label for a conflict message, on?). Labels are built from validated values only.
    let mut set: Vec<(String, bool)> = Vec::new();
    if let Some(v) = think {
        let b = parse_think(v)?;
        set.push((format!("think={b}"), b));
    }
    if let Some(v) = chat_template_kwargs {
        if let Some(b) = parse_kwargs(v)? {
            set.push((format!("chat_template_kwargs.enable_thinking={b}"), b));
        }
    }
    if let Some(v) = reasoning_effort {
        let (level, on) = parse_effort(v)?;
        set.push((format!("reasoning_effort=\"{level}\""), on));
    }
    let Some(&(_, first)) = set.first() else {
        return Ok(Thinking::Unset);
    };
    if set.iter().any(|(_, on)| *on != first) {
        let labels: Vec<&str> = set.iter().map(|(l, _)| l.as_str()).collect();
        return Err(format!(
            "conflicting thinking settings: {}",
            labels.join(", ")
        ));
    }
    Ok(if first { Thinking::On } else { Thinking::Off })
}

/// Resolve the request's thinking fields into [`ChatCompletionRequest::thinking`]. Runs first
/// in the chat handler, before overflow handling and before the stream split.
pub fn resolve(req: &mut ChatCompletionRequest) -> Result<(), String> {
    req.thinking = parse_thinking(
        req.think.as_ref(),
        req.chat_template_kwargs.as_ref(),
        req.reasoning_effort.as_ref(),
    )?;
    Ok(())
}
