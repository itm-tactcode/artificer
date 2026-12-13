//! OpenAI tool / function-calling: prompt injection and model-output parsing.
//!
//! Model-facing format is Hermes-style XML (widely used by local instruct models):
//!
//! ```text
//! <tool_call>
//! {"name": "fn", "arguments": {...}}
//! </tool_call>
//! ```
//!
//! Parsed results are converted to OpenAI `tool_calls` wire shapes.

use artificer_core::ChatMessage as ChatTurn;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::api_types::{FunctionCall, FunctionDef, Tool, ToolCall, ToolChoice, ToolChoiceNamed};

/// Max tools accepted per request (DoS guard). The byte budgets below, not this count, are
/// the real bound on a request: a higher count only helps clients with many small tools.
pub const MAX_TOOLS: usize = 64;
/// Max characters for a single tool name.
pub const MAX_TOOL_NAME_LEN: usize = 64;
/// Max characters for tool description text.
pub const MAX_TOOL_DESC_LEN: usize = 4_096;
/// Max serialized size of a parameters JSON schema.
pub const MAX_TOOL_PARAMS_CHARS: usize = 16_384;
/// Max bytes of the tools catalog in one request, measured as the catalog JSON is rendered
/// into the prompt (pretty printed, with JSON escapes; see [`catalog_bytes`]). A fixed bound, checked in [`validate_tools`]: at the per-tool caps, 64 tools
/// could reach about 1.3 MB compact, and deep nesting or escaped characters render far larger
/// than their compact size. The catalog's bytes also count inside the prompt cap
/// (`RequestLimits::max_prompt_chars`) together with the messages, and are never trimmed.
pub const MAX_TOOLS_CATALOG_BYTES: usize = 100_000;
/// Max characters of a caller-supplied string (a `tool_choice` mode, type or function name,
/// or a tool type) echoed back in an error message.
pub const MAX_ECHO_CHARS: usize = 64;

/// Whether `c` is an invisible Unicode format character (general category Cf), or a line or
/// paragraph separator (U+2028, U+2029). Std has no category lookup and the crate takes no
/// dependency for one, so these are the Cf ranges of Unicode 16, written out: soft hyphen,
/// Arabic number signs and letter mark, Mongolian vowel separator, zero-width and bidi marks
/// and overrides, word joiner and invisible operators, deprecated format characters, BOM,
/// interlinear annotation, and the tag characters. New Cf characters in a later Unicode
/// version would pass through unescaped (cosmetic only: the echo goes back to the sender).
fn is_invisible_format_char(c: char) -> bool {
    matches!(
        c,
        '\u{00ad}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061c}'
            | '\u{06dd}'
            | '\u{070f}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08e2}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206f}'
            | '\u{feff}'
            | '\u{fff9}'..='\u{fffb}'
            | '\u{110bd}'
            | '\u{110cd}'
            | '\u{13430}'..='\u{1343f}'
            | '\u{1bca0}'..='\u{1bca3}'
            | '\u{1d173}'..='\u{1d17a}'
            | '\u{e0001}'
            | '\u{e0020}'..='\u{e007f}'
    )
}

/// A caller-supplied string made safe to put in an error message: at most
/// [`MAX_ECHO_CHARS`] characters (then `...`), with control and invisible format characters
/// (see [`is_invisible_format_char`]) written as escapes (`\n`, `\u{1}`) so the text can neither
/// bloat the response nor carry raw control bytes or characters that hide or reorder text.
pub(crate) fn echo_safe(s: &str) -> String {
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i == MAX_ECHO_CHARS {
            out.push_str("...");
            break;
        }
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() || is_invisible_format_char(c) => {
                out.push_str(&format!("\\u{{{:x}}}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Effective tool-calling mode after resolving `tool_choice` + available tools.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolMode {
    /// Do not advertise tools; model should answer normally.
    None,
    /// Model may call tools or answer in natural language.
    Auto,
    /// Model must produce at least one tool call.
    Required,
    /// Model must call this specific function name.
    Named(String),
}

/// Resolve tools list + tool_choice (including legacy `functions` / `function_call`).
pub fn resolve_tools(
    tools: &Option<Vec<Tool>>,
    tool_choice: &Option<ToolChoice>,
    functions: &Option<Vec<FunctionDef>>,
    function_call: &Option<Value>,
) -> Result<(Vec<Tool>, ToolMode), String> {
    let mut list = tools.clone().unwrap_or_default();
    if list.is_empty() {
        if let Some(fns) = functions {
            list = fns
                .iter()
                .map(|f| Tool {
                    type_: "function".into(),
                    function: f.clone(),
                })
                .collect();
        }
    }

    // Trim the names before validating, so validation and its catalog byte budget see the
    // spelling that is stored and rendered. The catalog, the named-choice line, the choice
    // lookup and the declared-name check all use that one spelling
    // (padding such as `\n` or `\t` used to reach the prompt raw). Counting the budget before
    // the trim let name padding count against the 100,000 bytes.
    for t in &mut list {
        let trimmed = t.function.name.trim();
        if trimmed.len() != t.function.name.len() {
            t.function.name = trimmed.to_string();
        }
    }
    validate_tools(&list)?;

    // Legacy function_call → tool_choice mapping when tool_choice absent.
    let choice = if tool_choice.is_none() {
        function_call
            .as_ref()
            .and_then(legacy_function_call_to_choice)
    } else {
        tool_choice.clone()
    };

    let mode = resolve_mode(&list, choice.as_ref())?;
    Ok((list, mode))
}

fn legacy_function_call_to_choice(v: &Value) -> Option<ToolChoice> {
    match v {
        Value::String(s) => Some(ToolChoice::Mode(s.clone())),
        Value::Object(map) => {
            let name = map.get("name")?.as_str()?.to_string();
            Some(ToolChoice::Named(ToolChoiceNamed {
                type_: "function".into(),
                function: crate::api_types::ToolChoiceFunction { name },
            }))
        }
        _ => None,
    }
}

fn resolve_mode(tools: &[Tool], choice: Option<&ToolChoice>) -> Result<ToolMode, String> {
    if tools.is_empty() {
        return Ok(ToolMode::None);
    }
    match choice {
        None => Ok(ToolMode::Auto),
        Some(ToolChoice::Mode(s)) => match s.to_ascii_lowercase().as_str() {
            "none" => Ok(ToolMode::None),
            "auto" => Ok(ToolMode::Auto),
            "required" | "any" => Ok(ToolMode::Required),
            other => Err(format!(
                "unsupported tool_choice mode: {}",
                echo_safe(other)
            )),
        },
        Some(ToolChoice::Named(n)) => {
            if n.type_ != "function" {
                return Err(format!(
                    "unsupported tool_choice type: {}",
                    echo_safe(&n.type_)
                ));
            }
            let want = n.function.name.trim();
            if !tools.iter().any(|t| t.function.name == want) {
                return Err(format!(
                    "tool_choice names unknown function `{}`",
                    echo_safe(&n.function.name)
                ));
            }
            Ok(ToolMode::Named(want.to_string()))
        }
    }
}

/// The catalog as a JSON value: one object per tool, exactly what [`render_catalog`] prints.
fn catalog_value(tools: &[Tool]) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.function.name,
                    "description": t.function.description.as_deref().unwrap_or(""),
                    "parameters": t.function.parameters.clone().unwrap_or_else(|| json!({"type":"object","properties":{}})),
                })
            })
            .collect(),
    )
}

/// The catalog text that goes into the prompt (pretty-printed JSON).
pub(crate) fn render_catalog(tools: &[Tool]) -> String {
    serde_json::to_string_pretty(&catalog_value(tools)).unwrap_or_else(|_| "[]".into())
}

/// An `io::Write` sink that only counts bytes, and fails once the count passes `limit` so
/// serialization stops early (a deep schema must not cost megabytes just to be refused).
struct CountUpTo {
    n: usize,
    limit: usize,
}

impl std::io::Write for CountUpTo {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.n = self.n.saturating_add(buf.len());
        if self.n > self.limit {
            return Err(std::io::Error::other("tools catalog over budget"));
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Bytes the tools catalog takes in the prompt: the length of [`render_catalog`], counted
/// without building the string. Exact up to [`MAX_TOOLS_CATALOG_BYTES`]; any larger catalog
/// reports `MAX_TOOLS_CATALOG_BYTES + 1` (counting stops there). This is the figure the
/// budget bounds and the one the prompt cap counts; the fixed tool instructions around the
/// catalog are not included.
pub fn catalog_bytes(tools: &[Tool]) -> usize {
    let mut w = CountUpTo {
        n: 0,
        limit: MAX_TOOLS_CATALOG_BYTES,
    };
    match serde_json::to_writer_pretty(&mut w, &catalog_value(tools)) {
        Ok(()) => w.n,
        Err(_) => MAX_TOOLS_CATALOG_BYTES + 1,
    }
}

/// Catalog bytes a request puts in the prompt, for the prompt cap: zero when the tools do not
/// resolve (the route reports that error itself) or when tools are off (`tool_choice: "none"`),
/// since no catalog is rendered then.
pub fn request_catalog_bytes(
    tools: &Option<Vec<Tool>>,
    tool_choice: &Option<ToolChoice>,
    functions: &Option<Vec<FunctionDef>>,
    function_call: &Option<Value>,
) -> usize {
    match resolve_tools(tools, tool_choice, functions, function_call) {
        Ok((list, mode)) if tools_active(&mode) => catalog_bytes(&list),
        _ => 0,
    }
}

/// Whether a (trimmed) tool name uses only the allowed characters: ASCII letters and digits,
/// `_`, `-` and `.`. Look-alike dots (U+2024, U+FF0E) and every other non-ASCII character fail.
fn name_charset_ok(name: &str) -> bool {
    name.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

/// Dots are allowed inside a name (`fs.read`, `mcp.server.tool`) but not at either end and not
/// twice in a row (`.a`, `a.`, `a..b`).
fn dot_placement_ok(name: &str) -> bool {
    !name.starts_with('.') && !name.ends_with('.') && !name.contains("..")
}

/// The spelling two names are compared in for the duplicate check: ASCII lowercase, with `.` read
/// as `_`. So `a.b`, `a_b` and `A.B` are one name. `-` is left alone (`a-b` and `a_b` differ).
fn duplicate_key(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c == '.' {
                '_'
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect()
}

/// Refuses a list in which two names are the same after [`duplicate_key`]. The names are the
/// trimmed spelling, and every name is already known to pass the charset check. The message
/// echoes names through [`echo_safe`], capped like the other name errors.
fn check_duplicate_names(tools: &[Tool]) -> Result<(), String> {
    let mut seen: std::collections::HashMap<String, &str> =
        std::collections::HashMap::with_capacity(tools.len());
    for t in tools {
        let name = t.function.name.trim();
        match seen.entry(duplicate_key(name)) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(name);
            }
            std::collections::hash_map::Entry::Occupied(o) => {
                let first = *o.get();
                return Err(if first == name {
                    format!("duplicate tool name `{}`", echo_safe(name))
                } else {
                    format!(
                        "tool name `{}` collides with `{}` (names are compared ignoring case, with `.` read as `_`)",
                        echo_safe(name),
                        echo_safe(first)
                    )
                });
            }
        }
    }
    Ok(())
}

/// Checks the tool list: at most [`MAX_TOOLS`] tools; each of type `function` with a name of
/// 1 to [`MAX_TOOL_NAME_LEN`] bytes (after trimming) made of `[A-Za-z0-9_.-]`, no dot first,
/// last or doubled; description and schema caps; no two names equal under [`duplicate_key`];
/// and the catalog within [`MAX_TOOLS_CATALOG_BYTES`].
pub fn validate_tools(tools: &[Tool]) -> Result<(), String> {
    if tools.len() > MAX_TOOLS {
        return Err(format!("too many tools (max {MAX_TOOLS})"));
    }
    for t in tools {
        if t.type_ != "function" {
            return Err(format!("unsupported tool type: {}", echo_safe(&t.type_)));
        }
        let name = t.function.name.trim();
        if name.is_empty() {
            return Err("tool function.name must not be empty".into());
        }
        if name.len() > MAX_TOOL_NAME_LEN {
            return Err(format!(
                "tool name too long (max {MAX_TOOL_NAME_LEN} chars)"
            ));
        }
        if !name_charset_ok(name) {
            return Err(format!(
                "tool name `{}` must be alphanumeric/underscore/hyphen/dot",
                echo_safe(name)
            ));
        }
        if !dot_placement_ok(name) {
            return Err(format!(
                "tool name `{}` must not start or end with `.` or contain `..`",
                echo_safe(name)
            ));
        }
        if let Some(desc) = &t.function.description {
            if desc.len() > MAX_TOOL_DESC_LEN {
                return Err(format!(
                    "tool description too long for `{name}` (max {MAX_TOOL_DESC_LEN})"
                ));
            }
        }
        if let Some(params) = &t.function.parameters {
            let s = params.to_string();
            if s.len() > MAX_TOOL_PARAMS_CHARS {
                return Err(format!(
                    "tool parameters schema too large for `{name}` (max {MAX_TOOL_PARAMS_CHARS} chars)"
                ));
            }
        }
    }
    // After the per-tool checks, so every per-tool error keeps its message.
    check_duplicate_names(tools)?;
    // Measured as rendered (pretty JSON with escapes), not as compact input.
    if catalog_bytes(tools) > MAX_TOOLS_CATALOG_BYTES {
        return Err(format!(
            "tools catalog too large (max {MAX_TOOLS_CATALOG_BYTES} bytes)"
        ));
    }
    Ok(())
}

/// Tool-use instructions as a system message (`None` when tools are off).
///
/// Our fixed prose (including the `<tool_call>` example) is trusted markup, so its tags
/// tokenize as the model's special ids; the client-supplied catalog and tool name are
/// plain text and can never forge control tokens.
pub fn tools_system_message(tools: &[Tool], mode: &ToolMode) -> Option<ChatTurn> {
    if matches!(mode, ToolMode::None) || tools.is_empty() {
        return None;
    }

    let catalog_str = render_catalog(tools);

    let mut m = ChatTurn::new("system", "");
    m.push_markup(
        "You are a helpful assistant with access to tools (functions). \
When you need to use a tool, respond with one or more tool calls using this exact format — \
and nothing else outside the tags:\n\n\
<tool_call>\n\
{\"name\": \"function_name\", \"arguments\": {\"arg\": \"value\"}}\n\
</tool_call>\n\n\
You may emit multiple <tool_call> blocks if several tools are needed. \
If you can answer without tools, respond with normal assistant text only.\n\n\
Available tools (JSON):\n",
    );
    m.push_text(&catalog_str);

    match mode {
        ToolMode::Required => {
            m.push_markup(
                "\n\nYou MUST call at least one tool. Do not answer with plain text only.",
            );
        }
        ToolMode::Named(name) => {
            m.push_markup("\n\nYou MUST call the tool named `");
            m.push_text(name);
            m.push_markup("` (and only that tool).");
        }
        ToolMode::Auto | ToolMode::None => {}
    }

    Some(m)
}

/// An assistant history turn that included tool_calls, as prompt text. The
/// `<tool_call>` tags are trusted markup; the content and call payloads are plain text.
pub fn assistant_tool_calls_message(content: Option<&str>, tool_calls: &[ToolCall]) -> ChatTurn {
    let mut m = ChatTurn::new("assistant", "");
    if let Some(c) = content {
        let t = c.trim();
        if !t.is_empty() {
            m.push_text(t);
            m.push_text("\n");
        }
    }
    for tc in tool_calls {
        let args = parse_arguments_value(&tc.function.arguments);
        let payload = json!({
            "name": tc.function.name,
            "arguments": args,
        });
        m.push_markup("<tool_call>\n");
        m.push_text(&payload.to_string());
        m.push_markup("\n</tool_call>\n");
    }
    m
}

/// A `role: tool` result as a user turn. The `<tool_response>` tags are trusted
/// markup; the header (name / id) and the tool output are plain text, so a tool result
/// containing e.g. `<|im_end|>` cannot inject control tokens.
pub fn tool_result_message(
    tool_call_id: Option<&str>,
    name: Option<&str>,
    content: &str,
) -> ChatTurn {
    let mut header = String::from("Tool result");
    if let Some(n) = name {
        if !n.is_empty() {
            header.push_str(" from ");
            header.push_str(n);
        }
    }
    if let Some(id) = tool_call_id {
        if !id.is_empty() {
            header.push_str(" (");
            header.push_str(id);
            header.push(')');
        }
    }
    let mut m = ChatTurn::new("user", "");
    m.push_markup("<tool_response>\n");
    m.push_text(&header);
    m.push_text(":\n");
    m.push_text(content);
    m.push_markup("\n</tool_response>");
    m
}

/// Parse model completion text into OpenAI-style tool calls (if any).
pub fn parse_tool_calls(text: &str) -> Option<Vec<ToolCall>> {
    let mut calls = Vec::new();

    // Primary: <tool_call>...</tool_call>. An opening tag with no closing tag (a reply cut off
    // at the token limit, say) ends the scan: its body is not parsed, and the calls already
    // collected before it are kept. With none collected, the fallbacks below still run
    // (this used to return None for the whole text).
    let lower = text.to_ascii_lowercase();
    let mut search_from = 0;
    while let Some(rel) = lower[search_from..].find("<tool_call>") {
        let start = search_from + rel + "<tool_call>".len();
        let Some(end_rel) = lower[start..].find("</tool_call>") else {
            break;
        };
        let body = text[start..start + end_rel].trim();
        if let Some(tc) = tool_call_from_json_body(body) {
            calls.push(tc);
        }
        search_from = start + end_rel + "</tool_call>".len();
    }

    if !calls.is_empty() {
        return Some(calls);
    }

    // Fallback: fenced ```json ... ``` containing name+arguments
    if let Some(body) = extract_json_fence(text) {
        if let Some(tc) = tool_call_from_json_body(body) {
            return Some(vec![tc]);
        }
        if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(body) {
            let mut multi = Vec::new();
            for item in arr {
                if let Some(tc) = tool_call_from_value(&item) {
                    multi.push(tc);
                }
            }
            if !multi.is_empty() {
                return Some(multi);
            }
        }
    }

    // Fallback: whole text is a single JSON object/array
    let trimmed = text.trim();
    if trimmed.starts_with('{') {
        if let Some(tc) = tool_call_from_json_body(trimmed) {
            return Some(vec![tc]);
        }
    }
    if trimmed.starts_with('[') {
        if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(trimmed) {
            let multi: Vec<_> = arr.iter().filter_map(tool_call_from_value).collect();
            if !multi.is_empty() {
                return Some(multi);
            }
        }
    }

    None
}

/// The part of a finished reply that tool calls may be parsed from, or `None` when the reply
/// ended while still inside its thinking.
///
/// A reply is inside a think block when the prompt opened one (`prompt_opens_think`, as for
/// templates that end in `<think>`) or the text starts with `<think>` (after leading
/// whitespace). Then only the text after the FIRST `</think>` counts: a call inside the
/// thinking is never returned, and a block that never closed has no answer at all, whatever the
/// finish reason. A later `</think>` or `<think>` in the answer is ordinary text, the same
/// first-close rule as the summarizer's `summary_from_output`. A reply that neither opened
/// thinking nor starts with `<think>` is all answer, even if it contains a stray `</think>`.
pub fn tool_call_span(text: &str, prompt_opens_think: bool) -> Option<&str> {
    const OPEN: &str = "<think>";
    const CLOSE: &str = "</think>";
    if !(prompt_opens_think || text.trim_start().starts_with(OPEN)) {
        return Some(text);
    }
    text.find(CLOSE).map(|i| &text[i + CLOSE.len()..])
}

/// The names the request declared (`tools`, or the legacy `functions`), for
/// [`parse_declared_tool_calls`].
pub fn declared_names(tools: &[Tool]) -> Vec<String> {
    tools.iter().map(|t| t.function.name.clone()).collect()
}

/// A call's name counts as declared only when it equals a declared name exactly: no trimming
/// (`resolve_tools` already stores names trimmed), no case folding and no `.` to `_` mapping.
fn is_declared(name: &str, declared: &[String]) -> bool {
    declared.iter().any(|d| d == name)
}

/// [`parse_tool_calls`], but only when every parsed call names a declared tool. If any call
/// names an undeclared tool (a hallucinated name, or one injected through a tool result), this
/// returns `None` and the caller returns the model's text as plain content, not as `tool_calls`.
/// All or nothing: a half-run plan is worse than text the client can read.
pub fn parse_declared_tool_calls(text: &str, declared: &[String]) -> Option<Vec<ToolCall>> {
    let calls = parse_tool_calls(text)?;
    calls
        .iter()
        .all(|c| is_declared(&c.function.name, declared))
        .then_some(calls)
}

fn extract_json_fence(text: &str) -> Option<&str> {
    let lower = text.to_ascii_lowercase();
    let start_key = "```json";
    let idx = lower.find(start_key)?;
    let after = idx + start_key.len();
    let rest = &text[after..];
    let end = rest.find("```")?;
    Some(rest[..end].trim())
}

fn tool_call_from_json_body(body: &str) -> Option<ToolCall> {
    let v: Value = serde_json::from_str(body).ok()?;
    tool_call_from_value(&v)
}

fn tool_call_from_value(v: &Value) -> Option<ToolCall> {
    let obj = v.as_object()?;
    // Accept {name, arguments} or {function: {name, arguments}}
    let (name, args_val) = if let Some(func) = obj.get("function").and_then(|f| f.as_object()) {
        let name = func.get("name")?.as_str()?.to_string();
        let args = func.get("arguments").cloned().unwrap_or(json!({}));
        (name, args)
    } else {
        let name = obj.get("name")?.as_str()?.to_string();
        let args = obj
            .get("arguments")
            .or_else(|| obj.get("parameters"))
            .cloned()
            .unwrap_or(json!({}));
        (name, args)
    };

    if name.is_empty() {
        return None;
    }

    let arguments = match args_val {
        Value::String(s) => s,
        other => other.to_string(),
    };

    Some(ToolCall {
        id: new_tool_call_id(),
        type_: "function".into(),
        function: FunctionCall { name, arguments },
    })
}

fn parse_arguments_value(arguments: &str) -> Value {
    serde_json::from_str(arguments).unwrap_or_else(|_| json!({}))
}

pub fn new_tool_call_id() -> String {
    format!("call_{}", Uuid::new_v4().simple())
}

/// Whether tools should be active for this request (injected + parse for tool_calls).
pub fn tools_active(mode: &ToolMode) -> bool {
    !matches!(mode, ToolMode::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_types::FunctionDef;

    fn sample_tool(name: &str) -> Tool {
        Tool {
            type_: "function".into(),
            function: FunctionDef {
                name: name.into(),
                description: Some("demo".into()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "q": { "type": "string" }
                    },
                    "required": ["q"]
                })),
            },
        }
    }

    #[test]
    fn parse_hermes_tool_call() {
        let text = r#"<tool_call>
{"name": "get_weather", "arguments": {"location": "NYC"}}
</tool_call>"#;
        let calls = parse_tool_calls(text).expect("parsed");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert!(calls[0].function.arguments.contains("NYC"));
        assert!(calls[0].id.starts_with("call_"));
    }

    #[test]
    fn parse_multiple_tool_calls() {
        let text = r#"
<tool_call>
{"name": "a", "arguments": {}}
</tool_call>
some noise
<tool_call>
{"name": "b", "arguments": {"x": 1}}
</tool_call>
"#;
        let calls = parse_tool_calls(text).expect("parsed");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "a");
        assert_eq!(calls[1].function.name, "b");
    }

    #[test]
    fn parse_raw_json_object() {
        let text = r#"{"name":"search","arguments":{"q":"rust"}}"#;
        let calls = parse_tool_calls(text).expect("parsed");
        assert_eq!(calls[0].function.name, "search");
    }

    #[test]
    fn no_tool_call_in_plain_text() {
        assert!(parse_tool_calls("The sky is blue.").is_none());
    }

    #[test]
    fn tools_instructions_for_auto() {
        let tools = vec![sample_tool("get_weather")];
        let instr = tools_system_message(&tools, &ToolMode::Auto)
            .unwrap()
            .content;
        assert!(instr.contains("get_weather"));
        assert!(instr.contains("<tool_call>"));
    }

    #[test]
    fn validate_rejects_bad_name() {
        let t = Tool {
            type_: "function".into(),
            function: FunctionDef {
                name: "bad name!".into(),
                description: None,
                parameters: None,
            },
        };
        assert!(validate_tools(&[t]).is_err());
    }

    #[test]
    fn resolve_named_choice() {
        let tools = vec![sample_tool("get_weather")];
        let choice = ToolChoice::Named(ToolChoiceNamed {
            type_: "function".into(),
            function: crate::api_types::ToolChoiceFunction {
                name: "get_weather".into(),
            },
        });
        let (list, mode) = resolve_tools(&Some(tools), &Some(choice), &None, &None).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(mode, ToolMode::Named("get_weather".into()));
    }
}
