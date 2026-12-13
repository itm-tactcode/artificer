//! Tests for the tools-catalog limits. The catalog is rendered into the prompt, so it is
//! bounded two ways: a fixed per-catalog budget in `validate_tools` (`MAX_TOOLS_CATALOG_BYTES`),
//! and its bytes count inside the 200,000-byte prompt cap together with the messages; the
//! overflow path trims messages to what is left and never trims the catalog. None of these
//! need a model.

use serde_json::{json, Value};

use crate::api_types::{FunctionDef, Tool, ToolChoice};
use crate::tools::{
    catalog_bytes, render_catalog, request_catalog_bytes, resolve_tools, tools_system_message,
    validate_tools, ToolMode, MAX_TOOLS, MAX_TOOLS_CATALOG_BYTES, MAX_TOOL_DESC_LEN,
    MAX_TOOL_PARAMS_CHARS,
};
use crate::RequestLimits;

/// A tool with a description of `desc_len` bytes and a parameters schema `{"d":"xxx"}` that
/// serializes compactly to `params_len` characters (so `params_len` must be at least 8).
fn sized_tool(name: &str, desc_len: usize, params_len: usize) -> Tool {
    Tool {
        type_: "function".into(),
        function: FunctionDef {
            name: name.into(),
            description: Some("d".repeat(desc_len)),
            parameters: Some(json!({"d": "x".repeat(params_len - 8)})),
        },
    }
}

/// Grows the last tool's description so the rendered catalog is exactly `target` bytes.
fn fit(mut tools: Vec<Tool>, target: usize) -> Vec<Tool> {
    let now = catalog_bytes(&tools);
    assert!(now <= target, "{now} > {target}");
    let last = tools.last_mut().unwrap();
    let len = last.function.description.as_deref().map_or(0, str::len) + (target - now);
    assert!(len <= MAX_TOOL_DESC_LEN, "{len}");
    last.function.description = Some("d".repeat(len));
    assert_eq!(catalog_bytes(&tools), target);
    tools
}

/// 20 tools named `t00`..`t19` whose rendered catalog is exactly the 100,000-byte budget.
fn twenty_tools() -> Vec<Tool> {
    let tools = (0..20)
        .map(|i| sized_tool(&format!("t{i:02}"), 1_900, 2_997))
        .collect();
    fit(tools, MAX_TOOLS_CATALOG_BYTES)
}

fn catalog_error() -> String {
    format!("tools catalog too large (max {MAX_TOOLS_CATALOG_BYTES} bytes)")
}

/// A schema `depth` arrays deep holding `n` ones at the bottom: small compact, large pretty.
fn deep_schema(depth: usize, n: usize) -> Value {
    let mut v = Value::Array(vec![json!(1); n]);
    for _ in 1..depth {
        v = Value::Array(vec![v]);
    }
    json!({"type": "object", "x-deep": v})
}

fn deep_tool(name: &str) -> Tool {
    Tool {
        type_: "function".into(),
        function: FunctionDef {
            name: name.into(),
            description: None,
            parameters: Some(deep_schema(120, 8_000)),
        },
    }
}

#[test]
fn budget_constants_are_pinned() {
    // The tool count is 64, and the byte budgets did not move with it. The catalog budget sits
    // below the prompt cap and well below what 64 tools at the per-tool caps could reach.
    assert_eq!(MAX_TOOLS, 64);
    assert_eq!(MAX_TOOLS_CATALOG_BYTES, 100_000);
    assert!(MAX_TOOLS_CATALOG_BYTES < RequestLimits::default().max_prompt_chars);
    assert!(MAX_TOOLS * (MAX_TOOL_DESC_LEN + MAX_TOOL_PARAMS_CHARS) > 6 * MAX_TOOLS_CATALOG_BYTES);
}

#[test]
fn catalog_bytes_are_the_rendered_catalog_in_the_prompt() {
    // The budget must count what is rendered (pretty JSON with
    // escapes), not the compact input. The counted bytes are exactly the catalog text inside
    // the tools system message.
    let plain = vec![sized_tool("t", 10, 20)];
    let escaped = vec![Tool {
        type_: "function".into(),
        function: FunctionDef {
            name: "esc".into(),
            description: Some("\u{1}\"\\\n".repeat(50)),
            parameters: Some(json!({"q": "\u{7f}\t"})),
        },
    }];
    let bare = vec![Tool {
        type_: "function".into(),
        function: FunctionDef {
            name: "bare".into(),
            description: None,
            parameters: None,
        },
    }];
    let nested = vec![Tool {
        type_: "function".into(),
        function: FunctionDef {
            name: "nested".into(),
            description: Some("n".into()),
            parameters: Some(deep_schema(10, 5)),
        },
    }];
    for tools in [plain, escaped, bare, nested] {
        let rendered = render_catalog(&tools);
        assert_eq!(catalog_bytes(&tools), rendered.len());
        let msg = tools_system_message(&tools, &ToolMode::Auto).unwrap().content;
        assert!(msg.contains(&rendered), "{rendered}");
    }
}

#[test]
fn deeply_nested_schemas_count_their_rendered_size() {
    // Example: about 16 KB compact per schema (under the per-tool cap), but each line
    // of the pretty catalog is indented by its depth, so one tool renders to about 2 MB.
    let one = vec![deep_tool("deep")];
    let compact = one[0].function.parameters.as_ref().unwrap().to_string().len();
    assert!(compact <= MAX_TOOL_PARAMS_CHARS, "{compact}");
    assert!(compact > 16_000, "{compact}");
    assert_eq!(catalog_bytes(&one), MAX_TOOLS_CATALOG_BYTES + 1);
    assert_eq!(validate_tools(&one).unwrap_err(), catalog_error());

    // Six such tools: about 96 KB compact in all, which the old count let through.
    let six: Vec<Tool> = (0..6).map(|i| deep_tool(&format!("deep{i}"))).collect();
    assert_eq!(validate_tools(&six).unwrap_err(), catalog_error());
    let e = resolve_tools(&Some(six), &None, &None, &None).unwrap_err();
    assert_eq!(e, catalog_error());

    // Shallow nesting of the same kind stays cheap and passes.
    let shallow = vec![Tool {
        type_: "function".into(),
        function: FunctionDef {
            name: "shallow".into(),
            description: None,
            parameters: Some(deep_schema(3, 100)),
        },
    }];
    validate_tools(&shallow).unwrap();
}

#[test]
fn escaped_description_characters_count_their_rendered_size() {
    // A control character is one byte of input and six (`\u0001`) in the prompt. Five tools
    // of 4,096 such characters are about 20 KB raw and about 120 KB rendered.
    let tools: Vec<Tool> = (0..5)
        .map(|i| Tool {
            type_: "function".into(),
            function: FunctionDef {
                name: format!("c{i}"),
                description: Some("\u{1}".repeat(MAX_TOOL_DESC_LEN)),
                parameters: None,
            },
        })
        .collect();
    let raw: usize = tools
        .iter()
        .map(|t| t.function.description.as_deref().unwrap().len())
        .sum();
    assert!(raw < 25_000, "{raw}");
    assert_eq!(validate_tools(&tools).unwrap_err(), catalog_error());
}

#[test]
fn catalog_at_the_budget_passes_and_one_byte_over_is_refused() {
    let mut tools = twenty_tools();
    assert_eq!(catalog_bytes(&tools), MAX_TOOLS_CATALOG_BYTES);
    validate_tools(&tools).unwrap();

    // One more description byte on the last tool: 100,001 bytes.
    let d = tools[19].function.description.clone().unwrap();
    tools[19].function.description = Some(format!("{d}d"));
    assert_eq!(catalog_bytes(&tools), MAX_TOOLS_CATALOG_BYTES + 1);
    assert_eq!(validate_tools(&tools).unwrap_err(), catalog_error());
}

#[test]
fn catalog_budget_counts_name_description_and_schema_bytes() {
    // Name bytes count: one more name byte on the last tool tips the exact-budget catalog.
    let mut tools = twenty_tools();
    tools[19].function.name = "t191".into();
    assert_eq!(validate_tools(&tools).unwrap_err(), catalog_error());

    // Schema bytes count: one more character in the last schema.
    let mut tools = twenty_tools();
    tools[19].function.parameters = Some(json!({"d": "x".repeat(2_990)}));
    assert_eq!(validate_tools(&tools).unwrap_err(), catalog_error());

    // A tool with no description and no schema is smaller, so it passes.
    let mut tools = twenty_tools();
    tools[19] = Tool {
        type_: "function".into(),
        function: FunctionDef {
            name: "t19".into(),
            description: None,
            parameters: None,
        },
    };
    validate_tools(&tools).unwrap();
}

#[test]
fn catalog_budget_sums_across_tools_each_under_its_own_caps() {
    // 64 tools of 3,200 compact bytes each (every one far below the per-tool caps): over
    // 204,800 bytes rendered in total.
    let tools: Vec<Tool> = (0..MAX_TOOLS)
        .map(|i| sized_tool(&format!("t{i:02}"), 1_000, 2_197))
        .collect();
    assert_eq!(tools.len(), 64);
    for t in &tools {
        assert!(catalog_bytes(std::slice::from_ref(t)) < 4_000);
    }
    assert_eq!(validate_tools(&tools).unwrap_err(), catalog_error());
}

#[test]
fn max_tools_at_the_per_tool_caps_are_refused() {
    // About 1.3 MB of catalog, which the prompt cap never saw.
    let tools: Vec<Tool> = (0..MAX_TOOLS)
        .map(|i| sized_tool(&format!("big_{i}"), MAX_TOOL_DESC_LEN, 16_008))
        .collect();
    let names: usize = tools.iter().map(|t| t.function.name.len()).sum();
    assert!(names + MAX_TOOLS * (MAX_TOOL_DESC_LEN + 16_008) > 1_280_000);
    assert_eq!(validate_tools(&tools).unwrap_err(), catalog_error());
}

#[test]
fn per_tool_errors_keep_their_messages_and_win_over_the_budget() {
    // A catalog far over budget whose last tool also breaks a per-tool cap still reports the
    // per-tool error: the budget check runs after the loop.
    let mut tools: Vec<Tool> = (0..31)
        .map(|i| sized_tool(&format!("t{i:02}"), 3_000, 3_000))
        .collect();
    tools.push(sized_tool("bad", MAX_TOOL_DESC_LEN + 1, 8));
    assert_eq!(
        validate_tools(&tools).unwrap_err(),
        format!("tool description too long for `bad` (max {MAX_TOOL_DESC_LEN})")
    );
    // The count check still runs first.
    let tools: Vec<Tool> = (0..MAX_TOOLS + 1)
        .map(|i| sized_tool(&format!("t{i:02}"), 3_000, 3_000))
        .collect();
    assert_eq!(
        validate_tools(&tools).unwrap_err(),
        format!("too many tools (max {MAX_TOOLS})")
    );
}

#[test]
fn ordinary_catalogs_are_unaffected() {
    // 64 small tools (a description and a small schema each, a few hundred bytes rendered)
    // pass through resolve_tools, the entry both routes use.
    let tools: Vec<Tool> = (0..MAX_TOOLS)
        .map(|i| Tool {
            type_: "function".into(),
            function: FunctionDef {
                name: format!("get_thing_{i}"),
                description: Some("Look up a thing by its id and return it.".into()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {"id": {"type": "string", "description": "The thing id"}},
                    "required": ["id"]
                })),
            },
        })
        .collect();
    assert!(catalog_bytes(&tools) < 40_000);
    let (list, _) = resolve_tools(&Some(tools), &None, &None, &None).unwrap();
    assert_eq!(list.len(), 64);
}

#[test]
fn sixty_four_tools_keep_the_catalog_and_prompt_caps() {
    assert_eq!(MAX_TOOLS, 64);
    assert_eq!(MAX_TOOLS_CATALOG_BYTES, 100_000);
    let limits = RequestLimits::default();
    assert_eq!(limits.max_prompt_chars, 200_000);
    // 64 dotted tools whose rendered catalog is exactly the 100,000-byte budget: accepted.
    let base: Vec<Tool> = (0..MAX_TOOLS)
        .map(|i| sized_tool(&format!("ns.tool_{i:02}"), 700, 740))
        .collect();
    let exact = fit(base, MAX_TOOLS_CATALOG_BYTES);
    assert_eq!(exact.len(), 64);
    validate_tools(&exact).unwrap();
    let (list, _) = resolve_tools(&Some(exact.clone()), &None, &None, &None).unwrap();
    assert_eq!(list.len(), 64);
    // One more byte of description: over the budget, same message as before.
    let mut over = exact.clone();
    let last = over.last_mut().unwrap();
    let desc = last.function.description.take().unwrap();
    last.function.description = Some(format!("{desc}d"));
    assert_eq!(catalog_bytes(&over), MAX_TOOLS_CATALOG_BYTES + 1);
    assert_eq!(validate_tools(&over).unwrap_err(), catalog_error());
    assert_eq!(
        resolve_tools(&Some(over), &None, &None, &None).unwrap_err(),
        catalog_error()
    );
    // The catalog's bytes count inside the 200,000-byte prompt cap with the messages.
    let tools = serde_json::to_value(&exact).unwrap();
    let mut req = request(json!({
        "messages": user(100_000), "overflow": "error", "tools": tools
    }));
    parse_overflow(&mut req, &limits).map(|_| ()).unwrap();
    let mut req = request(json!({
        "messages": user(100_001), "overflow": "error", "tools": tools
    }));
    let e = parse_overflow(&mut req, &limits).map(|_| ()).unwrap_err();
    assert_eq!(e, "prompt too large (200001 bytes, max 200000)");
    // 65 tools are refused on the count, however small they are.
    let sixty_five: Vec<Tool> = (0..MAX_TOOLS + 1)
        .map(|i| sized_tool(&format!("ns.tool_{i:02}"), 10, 20))
        .collect();
    assert_eq!(
        validate_tools(&sixty_five).unwrap_err(),
        format!("too many tools (max {MAX_TOOLS})")
    );
}

#[test]
fn resolve_tools_refuses_an_over_budget_catalog_in_tools_and_legacy_functions() {
    let over = |n: usize| -> Vec<Tool> {
        (0..n)
            .map(|i| sized_tool(&format!("t{i:02}"), 3_000, 3_000))
            .collect()
    };
    // `tools`: 20 x 6,003 compact bytes, over 120,000 rendered.
    let e = resolve_tools(&Some(over(20)), &None, &None, &None).unwrap_err();
    assert_eq!(e, catalog_error());

    // The legacy `functions` field feeds the same check.
    let functions: Vec<FunctionDef> = over(20).into_iter().map(|t| t.function).collect();
    let e = resolve_tools(&None, &None, &Some(functions), &None).unwrap_err();
    assert_eq!(e, catalog_error());

    // Tools are validated before tool_choice is applied, so an over-budget catalog is
    // refused even with `tool_choice: "none"` (which would render nothing).
    let none = Some(ToolChoice::Mode("none".into()));
    let e = resolve_tools(&Some(over(20)), &none, &None, &None).unwrap_err();
    assert_eq!(e, catalog_error());

    // Under the budget: 15 tools, about 92,000 bytes rendered.
    assert!(catalog_bytes(&over(15)) < MAX_TOOLS_CATALOG_BYTES);
    resolve_tools(&Some(over(15)), &None, &None, &None).unwrap();
}

// ── The catalog counts inside the 200,000-byte prompt cap ─────────────────

use crate::api_types::ChatCompletionRequest;
use crate::prompt::total_content_chars;
use crate::routes::{parse_overflow, validate_request};

const CAP: usize = 200_000;

/// 18 tools whose rendered catalog is exactly 90,000 bytes, inside the 100,000 budget.
fn catalog_90k() -> Vec<Tool> {
    let tools = (0..18)
        .map(|i| sized_tool(&format!("t{i:02}"), 1_900, 2_997))
        .collect();
    fit(tools, 90_000)
}

fn request(v: Value) -> ChatCompletionRequest {
    serde_json::from_value(v).unwrap()
}

fn user(n: usize) -> Value {
    json!([{"role": "user", "content": "a".repeat(n)}])
}

/// `pairs` user/assistant pairs of 1,000 bytes a message: 2,000 bytes per unit.
fn chat(pairs: usize) -> Value {
    let mut m = Vec::new();
    for i in 0..pairs {
        m.push(json!({"role": "user", "content": format!("{i:04}{}", "u".repeat(996))}));
        m.push(json!({"role": "assistant", "content": format!("{i:04}{}", "a".repeat(996))}));
    }
    m.push(json!({"role": "user", "content": format!("last{}", "l".repeat(996))}));
    Value::Array(m)
}

#[test]
fn plain_cap_counts_messages_and_catalog_together() {
    let limits = RequestLimits::default();
    let tools = serde_json::to_value(catalog_90k()).unwrap();
    // 110,000 message bytes + 90,000 catalog bytes = exactly the cap.
    let req = request(json!({"messages": user(110_000), "tools": tools}));
    validate_request(&req, &limits).unwrap();
    // One message byte more is over.
    let req = request(json!({"messages": user(110_001), "tools": tools}));
    assert_eq!(
        validate_request(&req, &limits).unwrap_err(),
        "prompt too large (200001 bytes, max 200000)"
    );
    // The same message with no tools is far under, so the catalog is what tipped it.
    let req = request(json!({"messages": user(110_001)}));
    validate_request(&req, &limits).unwrap();
    // Without tools the cap is unchanged: 200,000 passes, 200,001 does not.
    validate_request(&request(json!({"messages": user(CAP)})), &limits).unwrap();
    assert_eq!(
        validate_request(&request(json!({"messages": user(CAP + 1)})), &limits).unwrap_err(),
        "prompt too large (200001 bytes, max 200000)"
    );
}

#[test]
fn legacy_functions_count_and_tool_choice_none_does_not() {
    let limits = RequestLimits::default();
    let fns: Vec<FunctionDef> = catalog_90k().into_iter().map(|t| t.function).collect();
    let fns = serde_json::to_value(fns).unwrap();
    let req = request(json!({"messages": user(110_001), "functions": fns}));
    assert_eq!(
        validate_request(&req, &limits).unwrap_err(),
        "prompt too large (200001 bytes, max 200000)"
    );
    // With tools off no catalog is rendered, so none of its bytes count.
    let tools = serde_json::to_value(catalog_90k()).unwrap();
    let req = request(json!({"messages": user(CAP), "tools": tools, "tool_choice": "none"}));
    validate_request(&req, &limits).unwrap();
}

#[test]
fn catalog_that_does_not_resolve_adds_no_bytes_to_the_cap_check() {
    // The route reports the tools error itself; the cap check must not mask it.
    let limits = RequestLimits::default();
    let mut tools = catalog_90k();
    tools[0].function.name = "bad name!".into();
    let tools = serde_json::to_value(tools).unwrap();
    let req = request(json!({"messages": user(110_001), "tools": tools}));
    validate_request(&req, &limits).unwrap();
}

#[test]
fn error_overflow_counts_the_catalog_with_messages_and_summary() {
    let limits = RequestLimits::default();
    let tools = serde_json::to_value(catalog_90k()).unwrap();
    // 100,000 + 10,000 summary + 90,000 catalog = the cap.
    let mut req = request(json!({
        "messages": user(100_000), "overflow": "error",
        "history_summary": "s".repeat(10_000), "tools": tools
    }));
    parse_overflow(&mut req, &limits).map(|_| ()).unwrap();
    let mut req = request(json!({
        "messages": user(100_000), "overflow": "error",
        "history_summary": "s".repeat(10_001), "tools": tools
    }));
    let e = parse_overflow(&mut req, &limits).map(|_| ()).unwrap_err();
    assert_eq!(e, "prompt too large (200001 bytes, max 200000)");
    // Without a summary, validate_request makes the same call.
    let mut req = request(json!({
        "messages": user(110_001), "overflow": "error", "tools": tools
    }));
    let e = parse_overflow(&mut req, &limits).map(|_| ()).unwrap_err();
    assert_eq!(e, "prompt too large (200001 bytes, max 200000)");
}

#[test]
fn drop_and_compress_trim_messages_to_the_cap_minus_the_catalog() {
    let limits = RequestLimits::default();
    let tools = catalog_90k();
    let tools_json = serde_json::to_value(&tools).unwrap();
    for mode in ["drop", "compress"] {
        // 150 pairs plus the last turn: about 152,000 bytes of messages, under the cap alone.
        let mut plain = request(json!({"messages": chat(75), "overflow": mode}));
        let before = plain.messages.len();
        parse_overflow(&mut plain, &limits).map(|_| ()).unwrap();
        assert_eq!(
            plain.messages.len(),
            before,
            "{mode}: no tools, nothing trimmed"
        );

        // With a 90,000-byte catalog the messages get 110,000 bytes: whole old units go.
        let mut req = request(json!({
            "messages": chat(75), "overflow": mode, "tools": tools_json
        }));
        parse_overflow(&mut req, &limits).map(|_| ()).unwrap();
        let kept = total_content_chars(&req.messages);
        assert!(kept <= CAP - 90_000, "{mode}: {kept} message bytes kept");
        assert!(
            kept > CAP - 90_000 - 2_000,
            "{mode}: dropped more than needed: {kept}"
        );
        assert!(req.messages.len() < before, "{mode}");
        // Oldest units go first and the latest turn survives.
        assert_eq!(req.messages.first().unwrap().role, "user");
        assert!(req
            .messages
            .last()
            .unwrap()
            .content
            .as_deref()
            .unwrap()
            .starts_with("last"));
        // The catalog is never trimmed.
        assert_eq!(req.tools.as_ref().unwrap().len(), 18, "{mode}");
        assert_eq!(
            crate::tools::catalog_bytes(req.tools.as_ref().unwrap()),
            90_000
        );
        // Messages plus catalog are inside the cap.
        assert!(kept + 90_000 <= CAP, "{mode}");
    }
}

#[test]
fn drop_with_a_catalog_still_refuses_a_latest_turn_that_cannot_fit() {
    let limits = RequestLimits::default();
    let tools = serde_json::to_value(catalog_90k()).unwrap();
    for mode in ["drop", "compress"] {
        // The latest turn alone is over what is left: nothing more can be dropped.
        let mut req = request(json!({"messages": user(110_001), "overflow": mode, "tools": tools}));
        let e = parse_overflow(&mut req, &limits).map(|_| ()).unwrap_err();
        assert_eq!(
            e,
            "prompt too large (110001 chars, max 110000); the tools catalog takes 90000 of the 200000 bytes",
            "{mode}"
        );
        // Exactly what is left passes.
        let mut req = request(json!({"messages": user(110_000), "overflow": mode, "tools": tools}));
        parse_overflow(&mut req, &limits).map(|_| ()).unwrap();
    }
    // With no tools the message is unchanged (no suffix).
    let mut req = request(json!({"messages": user(CAP + 1), "overflow": "drop"}));
    let e = parse_overflow(&mut req, &limits).map(|_| ()).unwrap_err();
    assert_eq!(e, "prompt too large (200001 chars, max 200000)");
}

// ── Name padding is not counted ──────────────────────────────

/// The same tools with every name padded by `pad` on both sides.
fn padded_names(tools: &[Tool], pad: &str) -> Vec<Tool> {
    tools
        .iter()
        .cloned()
        .map(|mut t| {
            t.function.name = format!("{pad}{}{pad}", t.function.name);
            t
        })
        .collect()
}

#[test]
fn name_padding_does_not_count_toward_the_catalog_budget() {
    // twenty_tools() renders to exactly the budget with its names as they are.
    let exact = twenty_tools();
    assert_eq!(catalog_bytes(&exact), MAX_TOOLS_CATALOG_BYTES);
    for pad in [" ".repeat(20), "\r\n\t ".repeat(10)] {
        let padded = padded_names(&exact, &pad);
        // Counted as stored, the padding is real bytes and puts the catalog over the budget
        // (so this test is not vacuous)...
        assert_eq!(
            catalog_bytes(&padded),
            MAX_TOOLS_CATALOG_BYTES + 1,
            "{pad:?}"
        );
        // ...but resolve_tools trims first, so validation and the budget see trimmed names and
        // the catalog still fits at exactly 100,000 bytes.
        let (list, mode) = resolve_tools(&Some(padded.clone()), &None, &None, &None).unwrap();
        assert_eq!(mode, ToolMode::Auto);
        assert_eq!(list[0].function.name, "t00");
        assert_eq!(catalog_bytes(&list), MAX_TOOLS_CATALOG_BYTES, "{pad:?}");
        assert_eq!(render_catalog(&list), render_catalog(&exact), "{pad:?}");
        // The prompt-cap side counts the same trimmed catalog.
        assert_eq!(
            request_catalog_bytes(&Some(padded), &None, &None, &None),
            MAX_TOOLS_CATALOG_BYTES,
            "{pad:?}"
        );
    }
}

#[test]
fn one_byte_over_after_trimming_is_still_refused_whatever_the_padding() {
    // Padding is ignored, not the budget: one more byte of real catalog is refused, padded
    // or not.
    let mut over = twenty_tools();
    let last = over.last_mut().unwrap();
    let len = last.function.description.as_deref().map_or(0, str::len);
    last.function.description = Some("d".repeat(len + 1));
    assert_eq!(catalog_bytes(&over), MAX_TOOLS_CATALOG_BYTES + 1);
    for pad in [String::new(), " ".repeat(20), "\n\t".repeat(10)] {
        let tools = padded_names(&over, &pad);
        let e = resolve_tools(&Some(tools.clone()), &None, &None, &None).unwrap_err();
        assert_eq!(e, catalog_error(), "{pad:?}");
        assert_eq!(
            request_catalog_bytes(&Some(tools), &None, &None, &None),
            0,
            "{pad:?}"
        );
    }
}
