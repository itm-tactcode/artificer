// node --test desktop/tests/  (no dependencies)
// 0.1.1 Options helpers in app-state.js (r6.5 §12): reply-length presets, the manual box,
// the model clamp, the overflow default, Enter to send, and the overflow mapping.
const test = require("node:test");
const assert = require("node:assert/strict");
const s = require("../dist/app-state.js");

test("presets at 4k, 8k and 32k match the §12 table", () => {
  assert.deepEqual(s.presetTable(4096, false), { short: 128, medium: 512, long: 1024 });
  assert.deepEqual(s.presetTable(8192, false), { short: 256, medium: 1024, long: 2048 });
  assert.deepEqual(s.presetTable(32768, false), { short: 512, medium: 1024, long: 4096 });
  // Clamps at both ends.
  assert.deepEqual(s.presetTable(2048, false), { short: 128, medium: 512, long: 1024 });
  assert.deepEqual(s.presetTable(131072, false), { short: 512, medium: 1024, long: 4096 });
});

test("presets double for a model whose template opens <think>", () => {
  assert.deepEqual(s.presetTable(4096, true), { short: 256, medium: 1024, long: 2048 });
  assert.deepEqual(s.presetTable(8192, true), { short: 512, medium: 2048, long: 4096 });
  assert.deepEqual(s.presetTable(32768, true), { short: 1024, medium: 2048, long: 8192 });
  // Long there is over the server's 4,096 ceiling: sent as 4,096, with the limited line,
  // and the help shows the effective sizes.
  const long32 = s.replyMaxTokens({ reply_length: "long" }, 32768, true);
  assert.deepEqual(long32, { value: 4096, manual: false, limited: true, saved: null });
  assert.equal(s.limitedLine(long32.value), "Limited to 4,096 for this model.");
  assert.equal(s.replyMaxTokens({ reply_length: "medium" }, 32768, true).limited, false);
  assert.equal(s.presetHelp(32768, true), "This model (32k, thinking): 1,024 / 2,048 / 4,096 tokens.");
  assert.equal(s.presetHelp(8192, true), "This model (8k, thinking): 512 / 2,048 / 4,096 tokens.");
  assert.equal(s.presetHelp(4096, false), "This model (4k): 128 / 512 / 1,024 tokens.");
});

test("Medium is the default; at 8k without thinking that's today's 1024", () => {
  const d = s.defaultSettings();
  assert.deepEqual(d, { enter_to_send: true, reply_length: "medium", max_tokens: null, overflow: "auto", summary_budget: null });
  assert.deepEqual(s.replyMaxTokens(d, 8192, false), { value: 1024, manual: false, limited: false, saved: null });
  assert.equal(s.replyMaxTokens(d, 8192, true).value, 2048);
});

test("the manual box: 16 to n_ctx / 2; 15 and n_ctx / 2 + 1 are rejected; empty is the preset", () => {
  assert.deepEqual(s.checkMaxTokens("15", 8192), { ok: false, value: null });
  assert.deepEqual(s.checkMaxTokens("16", 8192), { ok: true, value: 16 });
  assert.deepEqual(s.checkMaxTokens("4096", 8192), { ok: true, value: 4096 });
  assert.deepEqual(s.checkMaxTokens("4097", 8192), { ok: false, value: null });
  assert.deepEqual(s.checkMaxTokens("2049", 4096), { ok: false, value: null });
  for (const bad of ["12.5", "-20", "1e3", "abc", "3 000"]) assert.equal(s.checkMaxTokens(bad, 8192).ok, false, bad);
  assert.deepEqual(s.checkMaxTokens("  ", 8192), { ok: true, value: null });
  assert.deepEqual(s.checkMaxTokens(" 300 ", 8192), { ok: true, value: 300 });
});

test("a manual value overrides the preset", () => {
  const m = s.replyMaxTokens({ reply_length: "short", max_tokens: 700 }, 8192, true);
  assert.deepEqual(m, { value: 700, manual: true, limited: false, saved: 700 });
});

test("a saved manual value over n_ctx / 2 is limited for this model only; the saved value stays", () => {
  const saved = { max_tokens: 3000 };
  const small = s.replyMaxTokens(saved, 4096, false);
  assert.deepEqual(small, { value: 2048, manual: true, limited: true, saved: 3000 });
  assert.equal(s.limitedLine(small.value), "Limited to 2,048 for this model.");
  assert.equal(saved.max_tokens, 3000);
  assert.deepEqual(s.replyMaxTokens(saved, 8192, false), { value: 3000, manual: true, limited: false, saved: 3000 });
  // The server's ceiling (4096) limits too.
  assert.equal(s.replyMaxTokens({ max_tokens: 6000 }, 32768, false).value, 4096);
  assert.equal(s.replyMaxTokens({ reply_length: "long" }, 32768, true).value, 4096);
});

test("a server without n_ctx (before 0.1.1) gets only a manual value", () => {
  assert.equal(s.replyMaxTokens(s.defaultSettings(), null, true).value, null);
  assert.equal(s.replyMaxTokens({ max_tokens: 300 }, null, true).value, 300);
});

test("readSettings: missing, corrupt or unknown values fall back per field", () => {
  assert.deepEqual(s.readSettings(null), s.defaultSettings());
  assert.deepEqual(s.readSettings("garbage"), s.defaultSettings());
  assert.deepEqual(s.readSettings({ enter_to_send: "yes", reply_length: "huge", max_tokens: 3.5, overflow: "skip" }), s.defaultSettings());
  assert.deepEqual(s.readSettings({ enter_to_send: false, reply_length: "long", max_tokens: 900, overflow: "drop", summary_budget: 2000 }), {
    enter_to_send: false, reply_length: "long", max_tokens: 900, overflow: "drop", summary_budget: 2000
  });
  assert.equal(s.readSettings({ max_tokens: 15 }).max_tokens, null);
});

test("overflow default follows the backend; an explicit choice wins; old servers get nothing", () => {
  const both = ["compress", "drop"];
  assert.equal(s.resolveOverflow("auto", "cuda", both), "compress");
  assert.equal(s.resolveOverflow("auto", "cpu", both), "drop");
  assert.equal(s.resolveOverflow("auto", null, both), "drop");
  assert.equal(s.resolveOverflow("drop", "cuda", both), "drop");
  assert.equal(s.resolveOverflow("compress", "cpu", both), "compress");
  assert.equal(s.resolveOverflow("compress", "cpu", ["drop"]), "drop");
  assert.equal(s.resolveOverflow("auto", "cuda", null), null);
  assert.equal(s.resolveOverflow("auto", "cuda", []), null);
  // Reset to defaults brings back the backend default.
  assert.equal(s.resolveOverflow(s.defaultSettings().overflow, "cuda", both), "compress");
});

test("Enter to send: on, Enter sends and Shift+Enter is a new line; off, Ctrl/Cmd+Enter sends", () => {
  const k = (o) => Object.assign({ key: "Enter" }, o);
  assert.equal(s.isSendKey(k({}), true, false), true);
  assert.equal(s.isSendKey(k({ shiftKey: true }), true, false), false);
  assert.equal(s.isSendKey(k({ isComposing: true }), true, false), false);
  assert.equal(s.isSendKey(k({ keyCode: 229 }), true, false), false);
  assert.equal(s.isSendKey({ key: "a" }, true, false), false);
  assert.equal(s.isSendKey(k({}), false, false), false);
  assert.equal(s.isSendKey(k({ ctrlKey: true }), false, false), true);
  assert.equal(s.isSendKey(k({ metaKey: true }), false, false), false);
  assert.equal(s.isSendKey(k({ metaKey: true }), false, true), true);
  assert.equal(s.isSendKey(k({ ctrlKey: true }), false, true), false);
});

test("applyOverflow maps onto the exact list that was sent (summary, trim, two trims in a row)", () => {
  const sent = ["u1", "a1", "u2", "a2", "u3"].map((c, i) => ({ role: i % 2 ? "assistant" : "user", content: c }));
  const c = s.applyOverflow(sent, null, { compressed: { replaced_messages: 3, summary: "S", kept_messages: 2 } });
  assert.equal(c.summary, "S");
  assert.deepEqual(c.turns.map((m) => m.content), ["a2", "u3"]);
  assert.equal(c.dropped, 3);
  assert.equal(c.kind, "compressed");
  const t1 = s.applyOverflow(sent, null, { trimmed_messages: 2 });
  assert.deepEqual(t1.turns.map((m) => m.content), ["u2", "a2", "u3"]);
  const next = t1.turns.concat([{ role: "assistant", content: "a3" }, { role: "user", content: "u4" }]);
  const t2 = s.applyOverflow(next, t1.summary, { trimmed_messages: 2 });
  assert.deepEqual(t2.turns.map((m) => m.content), ["u3", "a3", "u4"]);
  // A trim keeps an earlier summary; the latest user turn always stays.
  assert.equal(s.applyOverflow(sent, "old", { trimmed_messages: 2 }).summary, "old");
  assert.deepEqual(s.applyOverflow(sent, null, { trimmed_messages: 99 }).turns.map((m) => m.content), ["u3"]);
  assert.deepEqual(s.applyOverflow(sent, "old", {}), { summary: "old", turns: sent, dropped: 0, kind: null });
});

test("copy: dividers, fallback notes, the too-long reset", () => {
  assert.equal(s.DIVIDER_SUMMARIZED, "Earlier messages are summarized for the model.");
  assert.equal(s.DIVIDER_TRIMMED, "Earlier messages are no longer sent to the model.");
  assert.equal(s.fallbackNote("failed"), "Couldn\u2019t compress, so the oldest messages were dropped instead.");
  assert.equal(s.fallbackNote("cancelled"), "Compressing was skipped. Earlier messages are no longer sent to the model.");
  assert.equal(s.fallbackNote(null), "");
  // r5 tests 20, 22, 23: over the context alone, over a cap, a 413; only with a 0.1.1 server.
  for (const e of ["context length exceeded (9000 > 8192)", "prompt too large (200001 chars)", "too many messages", "prompt too large: the request is over the server's size limit (HTTP 413)"])
    assert.equal(s.resetKind(e, true), "too-long", e);
  assert.equal(s.resetKind("context length exceeded", false), "overflow");
  assert.equal(s.resetKind("prompt too large", false), null);
  assert.equal(s.resetKind("model crashed", true), null);
});

test("the compress row: reading, then writing with tokens of the budget", () => {
  assert.deepEqual(s.compressRow({ phase: "reading", elapsed_ms: 4000 }), { label: "Reading conversation\u2026", time: "0:04", fill: null });
  const w = s.compressRow({ phase: "writing", elapsed_ms: 42000, tokens: 212, budget: 1229 });
  assert.equal(w.label, "Compressing conversation\u2026");
  assert.equal(w.time, "0:42 \u00b7 212 / 1,229 tokens");
  assert.ok(Math.abs(w.fill - 212 / 1229) < 1e-9);
  assert.equal(s.compressRow({ phase: "writing" }, 61000).time, "1:01");
});

test("summary budget override: unset is the default, set is min(value, 20% of n_ctx), the box is 128 to 20%", () => {
  // Unset: nothing to send (the server keeps min(15%, 2048, room_left)).
  assert.deepEqual(s.summaryBudget(s.defaultSettings(), 8192), { value: null, limited: false, saved: null });
  // Set, under 20%: sent as is, over the 2,048 default ceiling too.
  assert.deepEqual(s.summaryBudget({ summary_budget: 4000 }, 32768), { value: 4000, limited: false, saved: 4000 });
  // The 20% clamp: round(0.20 * n_ctx), limited for this model only; the saved value stays.
  assert.equal(s.summaryBudgetMax(8192), 1638);
  assert.equal(s.summaryBudgetMax(32768), 6554);
  const small = s.summaryBudget({ summary_budget: 3000 }, 8192);
  assert.deepEqual(small, { value: 1638, limited: true, saved: 3000 });
  assert.equal(s.limitedLine(small.value), "Limited to 1,638 for this model.");
  // No n_ctx (a server before 0.1.1): the saved value, unclamped (the bridge only sends it with overflow).
  assert.deepEqual(s.summaryBudget({ summary_budget: 3000 }, null), { value: 3000, limited: false, saved: 3000 });
  // The box.
  assert.deepEqual(s.checkSummaryBudget("", 8192), { ok: true, value: null });
  assert.deepEqual(s.checkSummaryBudget("127", 8192), { ok: false, value: null });
  assert.deepEqual(s.checkSummaryBudget("128", 8192), { ok: true, value: 128 });
  assert.deepEqual(s.checkSummaryBudget("1638", 8192), { ok: true, value: 1638 });
  assert.deepEqual(s.checkSummaryBudget("1639", 8192), { ok: false, value: null });
  for (const bad of ["12.5", "-200", "1e3", "abc"]) assert.equal(s.checkSummaryBudget(bad, 8192).ok, false, bad);
  // Read back: under 128 or not a whole number is empty.
  assert.equal(s.readSettings({ summary_budget: 64 }).summary_budget, null);
  assert.equal(s.readSettings({ summary_budget: "big" }).summary_budget, null);
  assert.equal(s.readSettings({ summary_budget: 6000 }).summary_budget, 6000);
  assert.equal(s.summaryBudgetHelp(8192), "Advanced: how many tokens the summary can use when compressing. Leave empty for the default (15% of the context, up to 2,048). Allowed: 128 to 1,638.");
  assert.equal(s.summaryBudgetHelp(32768), "Advanced: how many tokens the summary can use when compressing. Leave empty for the default (15% of the context, up to 2,048). Allowed: 128 to 6,554.");
  // Under the floor after the clamp (n_ctx under 640): not sent.
  assert.deepEqual(s.summaryBudget({ summary_budget: 1500 }, 512), { value: null, limited: false, saved: 1500 });
  assert.equal(s.summaryBudget({ summary_budget: 1500 }, 640).value, 128);
});
