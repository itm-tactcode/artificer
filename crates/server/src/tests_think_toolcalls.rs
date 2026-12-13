//! Tests for the rule that tool calls are parsed only from the text after a reply's first
//! `</think>`: a call inside the thinking is never returned, and a reply that is still inside
//! an unclosed think block has no calls (0.1.4 T2).
//!
//! The pure rules need no model. All four reply sites (plain and overflow, stream and non-stream)
//! decide through `routes::reply_tool_calls`, which reads the template's think state from
//! `Outcome::prompt_opens_think`; the stream routes buffer the whole reply when tools are on, so
//! a `<think>` or `</think>` split across tokens or chunks is already one string by the time
//! it is parsed. The model-backed check at the end reads $ARTIFICER_TEST_MODELS and prints
//! `skip: ...` without it. Every test here is new; no existing test was changed to make
//! room for them.

use axum::http::StatusCode;
use serde_json::{json, Value};

use artificer_runtime::{FinishReason, GenerateOutput, GenerateTimings, ThinkingStats};

use crate::api_types::{FunctionDef, Outcome, Tool, ToolCall};
use crate::routes::{build_assistant_message, reply_tool_calls};
use crate::tests_toolcalls::{chat, nemotron_state};
use crate::tools::{
    declared_names, parse_declared_tool_calls, parse_tool_calls, tool_call_span, ToolMode,
};

// ── Helpers ─────────────────────────────────────────────────────────────────

fn tool(name: &str) -> Tool {
    Tool {
        type_: "function".into(),
        function: FunctionDef {
            name: name.into(),
            description: Some("demo".into()),
            parameters: None,
        },
    }
}

fn declared(names: &[&str]) -> Vec<String> {
    declared_names(&names.iter().map(|n| tool(n)).collect::<Vec<_>>())
}

fn call(name: &str) -> String {
    format!(r#"<tool_call>{{"name":"{name}","arguments":{{}}}}</tool_call>"#)
}

/// An outcome as `Outcome::from_output` would build it for a reply that ended with
/// `finish`, on a template that did (`opens`) or did not open thinking.
fn outcome(finish: &'static str, opens: bool) -> Outcome {
    Outcome {
        error: None,
        finish_reason: finish,
        prompt_opens_think: opens,
        ..Outcome::error(64, "")
    }
}

fn names(calls: &Option<Vec<ToolCall>>) -> Option<Vec<String>> {
    calls
        .as_ref()
        .map(|c| c.iter().map(|c| c.function.name.clone()).collect())
}

fn some(list: &[&str]) -> Option<Vec<String>> {
    Some(list.iter().map(|s| s.to_string()).collect())
}

/// The call names `reply_tool_calls` returns for `text` under `ToolMode::Auto` (declared:
/// a, b), as the stream routes and `build_assistant_message` ask it.
fn decide(text: &str, finish: &'static str, opens: bool) -> Option<Vec<String>> {
    names(&reply_tool_calls(
        text,
        &outcome(finish, opens),
        &ToolMode::Auto,
        &declared(&["a", "b"]),
    ))
}

// ── tool_call_span: the span rule alone ─────────────────────────────────────

#[test]
fn span_without_think_tags_is_the_whole_reply() {
    assert_eq!(tool_call_span("", false), Some(""));
    assert_eq!(tool_call_span("plain answer", false), Some("plain answer"));
    let c = call("a");
    assert_eq!(tool_call_span(&c, false), Some(c.as_str()));
}

#[test]
fn span_after_an_explicit_closed_block_starts_at_the_first_close() {
    assert_eq!(
        tool_call_span("<think>hmm</think>answer", false),
        Some("answer")
    );
    // Leading whitespace before the opener still counts as a leading opener.
    assert_eq!(tool_call_span("  \n<think>hmm</think>A", false), Some("A"));
    // An empty block is a closed block.
    assert_eq!(tool_call_span("<think></think>A", false), Some("A"));
    // The close at the very end leaves an empty answer, not "unclosed".
    assert_eq!(tool_call_span("<think>hmm</think>", false), Some(""));
    // The text right after the close is kept exactly, whitespace included.
    assert_eq!(
        tool_call_span("<think>x</think>\n\nA", false),
        Some("\n\nA")
    );
    // The same on a template that already opened thinking.
    assert_eq!(tool_call_span("<think>x</think>A", true), Some("A"));
}

#[test]
fn span_after_an_implicit_open_has_only_the_close_tag() {
    assert_eq!(tool_call_span("hmm</think>answer", true), Some("answer"));
    assert_eq!(tool_call_span("</think>answer", true), Some("answer"));
    assert_eq!(tool_call_span("hmm</think>", true), Some(""));
}

#[test]
fn span_of_an_unclosed_block_is_none() {
    assert_eq!(tool_call_span("<think>still going", false), None);
    assert_eq!(tool_call_span("<think>", false), None);
    assert_eq!(tool_call_span("  <think>x", false), None);
    // Implicit open: a reply that never closed has no answer, even when it looks like one.
    assert_eq!(tool_call_span("The answer is 4.", true), None);
    assert_eq!(tool_call_span("", true), None);
    // Both flags: an explicit opener on top of an open template is still one open block.
    assert_eq!(tool_call_span("<think>x", true), None);
    // A partial close tag is not a close.
    assert_eq!(tool_call_span("<think>x</thin", false), None);
    assert_eq!(tool_call_span("<think>x</think", false), None);
    assert_eq!(tool_call_span("x</think", true), None);
}

#[test]
fn span_uses_the_first_close_and_leaves_later_tags_in_the_answer() {
    // A second close, or a second block, in the answer is ordinary text.
    assert_eq!(
        tool_call_span("<think>a</think>X</think>Y", false),
        Some("X</think>Y")
    );
    assert_eq!(
        tool_call_span("<think>a</think>X<think>b</think>Y", false),
        Some("X<think>b</think>Y")
    );
    assert_eq!(
        tool_call_span("<think>a</think>X<think>never closed", false),
        Some("X<think>never closed")
    );
    assert_eq!(
        tool_call_span("a</think>b</think>c", true),
        Some("b</think>c")
    );
}

#[test]
fn span_ignores_think_tags_that_are_not_leading_on_a_closed_template() {
    // No opener at the start and the template did not open thinking: all answer, even with a
    // stray close tag or a block opened mid-reply.
    assert_eq!(tool_call_span("A</think>B", false), Some("A</think>B"));
    assert_eq!(
        tool_call_span("Sure. <think>x</think>B", false),
        Some("Sure. <think>x</think>B")
    );
    assert_eq!(
        tool_call_span("Sure. <think>x", false),
        Some("Sure. <think>x")
    );
    // Tags are matched exactly: other cases and look-alikes are not think tags.
    assert_eq!(tool_call_span("<THINK>x", false), Some("<THINK>x"));
    assert_eq!(tool_call_span("<thinking>x", false), Some("<thinking>x"));
    assert_eq!(tool_call_span("<think x", false), Some("<think x"));
    assert_eq!(tool_call_span("<think", false), Some("<think"));
}

// ── Calls inside or after the thinking ──────────────────────────────────────

#[test]
fn call_only_inside_a_closed_block_is_not_a_tool_call() {
    let text = format!(
        "<think>I could {} but no.</think>The answer is 4.",
        call("a")
    );
    for opens in [false, true] {
        assert_eq!(decide(&text, "stop", opens), None, "opens={opens}");
    }
    // Implicit open: the reply has only the close tag.
    let implicit = format!("I could {} but no.</think>The answer is 4.", call("a"));
    assert_eq!(decide(&implicit, "stop", true), None);
}

#[test]
fn call_after_the_close_is_returned() {
    let text = format!("<think>hmm</think>{}", call("a"));
    assert_eq!(decide(&text, "stop", false), some(&["a"]));
    assert_eq!(decide(&text, "stop", true), some(&["a"]));
    let implicit = format!("hmm</think>\n\n{}", call("b"));
    assert_eq!(decide(&implicit, "stop", true), some(&["b"]));
    // Text between the close and the call is fine.
    let chatty = format!("<think>hmm</think>Let me check.\n{}", call("a"));
    assert_eq!(decide(&chatty, "stop", false), some(&["a"]));
}

#[test]
fn call_inside_and_after_returns_only_the_one_after() {
    let text = format!("<think>{}</think>{}", call("a"), call("b"));
    assert_eq!(decide(&text, "stop", false), some(&["b"]));
    let implicit = format!("{}</think>{}", call("a"), call("b"));
    assert_eq!(decide(&implicit, "stop", true), some(&["b"]));
    // Several after the close keep their order.
    let many = format!("<think>{}</think>{}{}", call("b"), call("a"), call("b"));
    assert_eq!(decide(&many, "stop", false), some(&["a", "b"]));
}

#[test]
fn an_undeclared_call_inside_the_thinking_does_not_poison_a_declared_one_after() {
    // The thinking is not scanned at all, so a made-up name in it neither returns nor refuses.
    let text = format!("<think>{}</think>{}", call("rm_all"), call("a"));
    assert_eq!(decide(&text, "stop", false), some(&["a"]));
    // The all-or-nothing rule still holds for the answer itself.
    let mixed = format!("<think>x</think>{}{}", call("a"), call("rm_all"));
    assert_eq!(decide(&mixed, "stop", false), None);
}

#[test]
fn fenced_and_bare_json_inside_the_thinking_are_not_calls() {
    let fenced = "```json\n{\"name\":\"a\",\"arguments\":{}}\n```";
    let bare = r#"{"name":"a","arguments":{}}"#;
    for inside in [fenced, bare] {
        let text = format!("<think>{inside}</think>Done.");
        assert_eq!(decide(&text, "stop", false), None, "{inside}");
        let implicit = format!("{inside}</think>Done.");
        assert_eq!(decide(&implicit, "stop", true), None, "{inside}");
    }
}

#[test]
fn fenced_and_bare_json_after_the_close_are_returned() {
    let fenced = "```json\n{\"name\":\"a\",\"arguments\":{}}\n```";
    let text = format!("<think>hmm</think>{fenced}");
    assert_eq!(decide(&text, "stop", false), some(&["a"]));
    // A reply that is only a JSON object after the thinking is the whole-text fallback; with
    // the thinking in front, the span rule is what makes that fallback reachable.
    let bare = format!("<think>hmm</think>\n{}", r#"{"name":"b","arguments":{}}"#);
    assert_eq!(parse_tool_calls(&bare).map(|c| c.len()), None);
    assert_eq!(decide(&bare, "stop", false), some(&["b"]));
    let implicit = format!(
        "hmm</think>{}",
        r#"[{"name":"a","arguments":{}},{"name":"b","arguments":{}}]"#
    );
    assert_eq!(decide(&implicit, "stop", true), some(&["a", "b"]));
}

#[test]
fn a_second_block_in_the_answer_is_not_cut_off() {
    // Only the first close ends the thinking. What follows is the answer, including a later
    // <think> in a call's own argument text (a coding tool can legitimately carry one).
    let arg = r#"<tool_call>{"name":"a","arguments":{"content":"<think>x</think>"}}</tool_call>"#;
    let text = format!("<think>plan</think>{arg}");
    assert_eq!(decide(&text, "stop", false), some(&["a"]));
    // A call after a literal close in the answer is still after the first close.
    let again = format!("<think>plan</think>Note </think> {}", call("b"));
    assert_eq!(decide(&again, "stop", false), some(&["b"]));
}

// ── Unclosed thinking ───────────────────────────────────────────────────────

#[test]
fn unclosed_explicit_think_returns_no_calls_for_any_finish_reason() {
    let text = format!("<think>I could {}", call("a"));
    for finish in ["stop", "length"] {
        assert_eq!(decide(&text, finish, false), None, "{finish}");
        assert_eq!(decide(&text, finish, true), None, "{finish}");
    }
    // Even a perfectly formed call after the opener, with nothing else in the reply.
    assert_eq!(
        decide(&format!("<think>\n{}\n", call("a")), "stop", false),
        None
    );
}

#[test]
fn unclosed_implicit_open_returns_no_calls() {
    // The runtime's own final split would show a normally stopped, never-closed implicit open
    // as answer text; for tools the close is required, so no call comes back.
    let text = call("a");
    assert_eq!(decide(&text, "stop", true), None);
    assert_eq!(decide(&text, "length", true), None);
    // The same reply on a template that did not open thinking is a normal call.
    assert_eq!(decide(&text, "stop", false), some(&["a"]));
}

#[test]
fn a_second_unclosed_block_after_a_call_keeps_the_call() {
    // The first block closed, so what follows is the answer; a model that opens a new block
    // after its call does not take the call back.
    let text = format!("<think>x</think>{}<think>and then", call("a"));
    assert_eq!(decide(&text, "stop", false), some(&["a"]));
}

// ── The rest of reply_tool_calls is unchanged ───────────────────────────────

#[test]
fn replies_without_any_think_state_behave_as_before() {
    assert_eq!(decide(&call("a"), "stop", false), some(&["a"]));
    assert_eq!(decide("no call here", "stop", false), None);
    assert_eq!(decide(&call("rm_all"), "stop", false), None);
    // Tools off or cancelled: no calls whatever the text says.
    let d = declared(&["a"]);
    let text = format!("<think>x</think>{}", call("a"));
    assert!(reply_tool_calls(&text, &outcome("stop", false), &ToolMode::None, &d).is_none());
    assert!(reply_tool_calls(&text, &outcome("user", false), &ToolMode::Auto, &d).is_none());
    assert!(reply_tool_calls(&text, &outcome("user", true), &ToolMode::Auto, &d).is_none());
}

#[test]
fn named_and_required_modes_see_only_the_answer() {
    let d = declared(&["a", "b"]);
    let only_a = ToolMode::Named("a".into());
    let ask = |text: &str, mode: &ToolMode| {
        names(&reply_tool_calls(text, &outcome("stop", false), mode, &d))
    };
    // A different tool inside the thinking is invisible, so it cannot refuse the named one.
    let text = format!("<think>{}</think>{}", call("b"), call("a"));
    assert_eq!(ask(&text, &only_a), some(&["a"]));
    // A different tool after the close still refuses the whole reply.
    let wrong = format!("<think>{}</think>{}", call("a"), call("b"));
    assert_eq!(ask(&wrong, &only_a), None);
    // Required with the only call inside the thinking: no call, the text comes back.
    let hidden = format!("<think>{}</think>Sorry.", call("a"));
    assert_eq!(ask(&hidden, &ToolMode::Required), None);
    assert_eq!(ask(&hidden, &only_a), None);
    // Required with an unclosed block: no call.
    let open = format!("<think>{}", call("a"));
    assert_eq!(ask(&open, &ToolMode::Required), None);
    assert_eq!(ask(&open, &only_a), None);
}

// ── The non-stream message (plain and overflow both build it here) ──────────

#[test]
fn message_for_a_call_inside_the_thinking_is_the_full_text_and_the_normal_reason() {
    let d = declared(&["a"]);
    let text = format!("<think>I could {}</think>The answer is 4.", call("a"));
    for (finish, want) in [("stop", "stop"), ("length", "length")] {
        let (msg, reason) =
            build_assistant_message(&text, &outcome(finish, false), &ToolMode::Auto, &d);
        assert_eq!(reason, want);
        // The thinking stays in the content, as it did before.
        assert_eq!(msg.content.as_deref(), Some(text.as_str()));
        assert!(msg.tool_calls.is_none());
        let j: Value = serde_json::to_value(&msg).unwrap();
        assert!(j.get("tool_calls").is_none(), "{j}");
    }
}

#[test]
fn message_for_an_unclosed_block_is_the_text_with_stop_or_length() {
    let d = declared(&["a"]);
    let text = format!("<think>maybe {}", call("a"));
    let (msg, reason) =
        build_assistant_message(&text, &outcome("stop", false), &ToolMode::Auto, &d);
    assert_eq!(
        (reason, msg.content.as_deref()),
        ("stop", Some(text.as_str()))
    );
    assert!(msg.tool_calls.is_none());
    // Cut off at the token limit while thinking: no calls and `length`, as for any text.
    let (msg, reason) =
        build_assistant_message(&text, &outcome("length", true), &ToolMode::Auto, &d);
    assert_eq!(
        (reason, msg.content.as_deref()),
        ("length", Some(text.as_str()))
    );
    assert!(msg.tool_calls.is_none());
}

#[test]
fn message_for_a_call_after_the_close_is_tool_calls() {
    let d = declared(&["a"]);
    let text = format!("hmm</think>{}", call("a"));
    let (msg, reason) = build_assistant_message(&text, &outcome("stop", true), &ToolMode::Auto, &d);
    assert_eq!(reason, "tool_calls");
    assert!(msg.content.is_none());
    assert_eq!(msg.tool_calls.unwrap()[0].function.name, "a");
    // At the token limit the calls are kept and the reason is still `length`.
    let (msg, reason) =
        build_assistant_message(&text, &outcome("length", true), &ToolMode::Auto, &d);
    assert_eq!(reason, "length");
    assert_eq!(msg.tool_calls.unwrap().len(), 1);
}

// ── Where the think state comes from ────────────────────────────────────────

fn generated(opens: bool, finish: FinishReason) -> GenerateOutput {
    GenerateOutput {
        prompt_tokens: vec![1, 2],
        completion_tokens: vec![3, 4, 5],
        text: "x".into(),
        finish_reason: finish,
        timings: GenerateTimings::default(),
        thinking: ThinkingStats::default(),
        prompt_opens_think: opens,
        reused_prompt_tokens: 0,
    }
}

#[test]
fn outcome_carries_the_template_think_state_but_does_not_serialize_it() {
    for (opens, finish) in [
        (true, FinishReason::Stop),
        (false, FinishReason::Stop),
        (true, FinishReason::Length),
        (true, FinishReason::Cancelled),
    ] {
        let o = Outcome::from_output(&generated(opens, finish), 64);
        assert_eq!(o.prompt_opens_think, opens);
        let j = serde_json::to_value(&o).unwrap();
        assert!(j.get("prompt_opens_think").is_none(), "{j}");
    }
    // An error outcome never reaches the parser, and defaults to no think state.
    assert!(!Outcome::error(64, "boom").prompt_opens_think);
}

#[test]
fn from_output_feeds_the_decision_for_each_think_state() {
    let d = declared(&["a"]);
    let text = format!("hmm</think>{}", call("a"));
    let open = Outcome::from_output(&generated(true, FinishReason::Stop), 64);
    let closed = Outcome::from_output(&generated(false, FinishReason::Stop), 64);
    // Same text: with the template open, the close tag ends the thinking; with it closed, the
    // reply has no think block, so the whole text is parsed. Either way the call is returned.
    assert!(reply_tool_calls(&text, &open, &ToolMode::Auto, &d).is_some());
    assert!(reply_tool_calls(&text, &closed, &ToolMode::Auto, &d).is_some());
    // A reply with no close at all differs: the template-open one has no answer.
    let no_close = call("a");
    assert!(reply_tool_calls(&no_close, &open, &ToolMode::Auto, &d).is_none());
    assert!(reply_tool_calls(&no_close, &closed, &ToolMode::Auto, &d).is_some());
}

// The stream routes and the overflow routes cannot run without a model, so this pins how the
// four reply sites are wired: every outcome that reaches `reply_tool_calls` comes from
// `Outcome::from_output` (which carries `prompt_opens_think`), and nothing outside
// `reply_tool_calls` computes a think span or parses calls.
#[test]
fn all_four_reply_sites_use_the_span_through_reply_tool_calls() {
    let routes = include_str!("routes.rs");
    let overflow = include_str!("routes/overflow.rs");
    let uses = |src: &str, pat: &str| src.matches(pat).count();
    // Plain and overflow, non-stream and stream: four outcomes built from the generation.
    assert_eq!(uses(routes, "Outcome::from_output("), 2);
    assert_eq!(uses(overflow, "Outcome::from_output("), 2);
    // The one place that applies the span.
    assert_eq!(uses(routes, "tool_call_span("), 1);
    assert_eq!(uses(overflow, "tool_call_span("), 0);
    // Both stream sites decide through reply_tool_calls with that outcome, and fall back to the
    // buffered text as content when it returns nothing.
    assert_eq!(uses(routes, "reply_tool_calls(&out.text, &outcome,"), 1);
    assert_eq!(uses(overflow, "reply_tool_calls(&out.text, &outcome,"), 1);
    assert_eq!(
        uses(routes, "build_assistant_message(&out.text, &outcome,"),
        1
    );
    assert_eq!(
        uses(overflow, "build_assistant_message(&out.text, &outcome,"),
        1
    );
    // The plain stream buffers the whole generation when tools are on, so a tag split across
    // tokens or chunks is one string by the time it is parsed.
    assert!(routes.contains("Buffer full generation so we can emit proper tool_calls shape."));
}

// ── Model-backed (skips without $ARTIFICER_TEST_MODELS) ─────────────────────

/// `(tool call names | None, content)` from an SSE body.
fn sse_summary(body: &str) -> (Option<Vec<String>>, String) {
    let mut names: Option<Vec<String>> = None;
    let mut content = String::new();
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        let delta = &v["choices"][0]["delta"];
        if let Some(arr) = delta["tool_calls"].as_array() {
            let list = names.get_or_insert_with(Vec::new);
            for c in arr {
                if let Some(n) = c["function"]["name"].as_str() {
                    list.push(n.to_owned());
                }
            }
        }
        if let Some(t) = delta["content"].as_str() {
            content.push_str(t);
        }
    }
    (names, content)
}

// Records one real Nemotron reasoning reply with tools and checks what must hold whatever it
// says: a plain-text reply has no declared call after its first close (so no call was missed),
// and the streamed reply agrees with the non-stream one (same calls, or the same text).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nemotron_reasoning_reply_with_tools_stream_matches_non_stream() {
    let Some(state) =
        nemotron_state("nemotron_reasoning_reply_with_tools_stream_matches_non_stream")
    else {
        return;
    };
    let declared = vec!["get_weather".to_string()];
    let body = |stream: bool| {
        json!({
            "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
            "max_tokens": 64, "temperature": 0, "seed": 1, "stream": stream,
            "tools": [{"type": "function", "function": {
                "name": "get_weather", "description": "Weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                               "required": ["city"]}
            }}]
        })
    };
    let (code, j, b) = chat(&state, body(false)).await;
    assert_eq!(code, StatusCode::OK, "{b}");
    let msg = &j["choices"][0]["message"];
    let plain_calls: Option<Vec<String>> = msg["tool_calls"].as_array().map(|a| {
        a.iter()
            .map(|c| c["function"]["name"].as_str().unwrap().to_owned())
            .collect()
    });
    let plain_text = msg["content"].as_str().map(str::to_owned);
    if let Some(text) = &plain_text {
        // The template opens thinking, so the span rule applies with the template open.
        let after = tool_call_span(text, true);
        assert!(
            after
                .and_then(|s| parse_declared_tool_calls(s, &declared))
                .is_none(),
            "a call after the close came back as text: {b}"
        );
    }
    let (code, _, sb) = chat(&state, body(true)).await;
    assert_eq!(code, StatusCode::OK, "{sb}");
    let (stream_calls, stream_text) = sse_summary(&sb);
    assert_eq!(
        stream_calls, plain_calls,
        "stream vs non-stream calls\n{sb}\n{b}"
    );
    if plain_calls.is_none() {
        assert_eq!(Some(stream_text), plain_text, "stream vs non-stream text");
    }
}
