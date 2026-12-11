// node --test desktop/tests/  (no dependencies)
// 0.1.2, pure helpers (app-state.js): the trigger / summary-size ranges and rules,
// the server's reply cap with the 4,096 fallback, the send `limits`, and the context
// meter's states and strings.
const test = require("node:test");
const assert = require("node:assert/strict");
const S = require("../dist/app-state.js");

test("pr3: the % boxes take whole numbers in range only", () => {
  assert.deepEqual(S.checkPct("80", S.COMPRESS_AT_PCT), { ok: true, value: 80 });
  assert.deepEqual(S.checkPct(" 50 ", S.COMPRESS_AT_PCT), { ok: true, value: 50 });
  assert.equal(S.checkPct("90", S.COMPRESS_AT_PCT).ok, true);
  for (const bad of ["49", "91", "", "8o", "80.5", "-60", "1e2"]) assert.equal(S.checkPct(bad, S.COMPRESS_AT_PCT).ok, false, bad);
  assert.equal(S.checkPct("5", S.SUMMARY_SIZE_PCT).ok, true);
  assert.equal(S.checkPct("30", S.SUMMARY_SIZE_PCT).ok, true);
  assert.equal(S.checkPct("4", S.SUMMARY_SIZE_PCT).ok, false);
  assert.equal(S.checkPct("31", S.SUMMARY_SIZE_PCT).ok, false);
});

test("pr3: saved percentages read back in range, else follow the server", () => {
  assert.deepEqual(S.defaultOverflowSettings(), { compress_at: null, summary_size: null });
  assert.deepEqual(S.readOverflowSettings(null), { compress_at: null, summary_size: null });
  assert.deepEqual(S.readOverflowSettings({ compress_at: 70, summary_size: 10 }), { compress_at: 70, summary_size: 10 });
  assert.deepEqual(S.readOverflowSettings({ compress_at: 95, summary_size: 2 }), { compress_at: null, summary_size: null });
  assert.deepEqual(S.readOverflowSettings({ compress_at: "70", summary_size: 10.5 }), { compress_at: null, summary_size: null });
  assert.deepEqual(S.effectivePct(null, {}), { trigger: 80, summary: 20 });
  assert.deepEqual(S.effectivePct(null, { compressAt: 0.75, summaryTarget: 0.1 }), { trigger: 75, summary: 10 });
  assert.deepEqual(S.effectivePct({ compress_at: 60 }, { compressAt: 0.75, summaryTarget: 0.1 }), { trigger: 60, summary: 10 });
});

test("pr3: token counts as the server computes them (A5)", () => {
  assert.equal(S.triggerTokens(80, 8192), 6553);
  assert.equal(S.summaryTokens(20, 8192), 1638);
  assert.equal(S.triggerTokens(80, 2048), 1638);
  assert.equal(S.pctUnit(6553, 8192), "% \u00b7 6,553 tokens");
  assert.equal(S.pctUnit(0, null), "%");
  assert.equal(S.triggerLabel("compress"), "Compress at");
  assert.equal(S.triggerLabel("drop"), "Drop at");
  assert.equal(S.rangeLine("compress"), "Compress at: 50 to 90%. Summary: 5 to 30%.");
  assert.equal(S.rangeLine("drop"), "Drop at: 50 to 90%.");
  assert.equal(S.COMPRESS_ONLY, "Compress only");
  assert.equal(S.FALLBACK_FOOTNOTE, "If you skip compressing, Artificer drops the oldest messages instead.");
  assert.equal(S.COMPRESS_SMALL_NOTE, "Compress needs a context of at least 4,096 tokens.");
  assert.equal(S.compressAllowed(4096), true);
  assert.equal(S.compressAllowed(4095), false);
});

test("pr3: the no-loop rule (A9): a 30% summary at 8k needs Compress at 69% or higher", () => {
  assert.equal(S.minTriggerFor(30, 8192), 69);
  assert.equal(S.noLoopOk(69, 30, 8192), true);
  assert.equal(S.noLoopOk(68, 30, 8192), false);
  assert.equal(S.noLoopOk(80, 20, 8192), true);
  assert.deepEqual(S.pairConflict(60, 30, 8192, "compress"), { min: 69, line: "Not saved: a 30% summary needs Compress at 69% or higher." });
  assert.equal(S.pairConflict(69, 30, 8192, "compress"), null);
  assert.equal(S.pairConflict(80, 20, 8192, "compress"), null);
  // Drop never summarizes: only rule 4 applies, and 8k takes any trigger up to 90%.
  assert.equal(S.pairConflict(60, 30, 8192, "drop"), null);
  // n_ctx unknown: no check (the server has the last word).
  assert.equal(S.pairConflict(60, 30, null, "compress"), null);
});

test("pr3: rule 4 (A9b): on a 2k model Drop at can be 87% at most", () => {
  assert.equal(S.maxTriggerFor(2048), 87);
  assert.equal(S.maxTriggerFor(8192), 90);
  assert.equal(S.maxTriggerFor(null), 90);
  assert.deepEqual(S.pairConflict(90, 20, 2048, "drop"), { max: 87, line: "Not saved: on this model, Drop at can be 87% at most." });
  assert.equal(S.pairConflict(87, 20, 2048, "drop"), null);
  // Compress below 4,096 never runs, so only rule 4 too.
  assert.equal(S.pairConflict(88, 30, 2048, "compress").max, 87);
  assert.equal(S.pairConflict(60, 30, 2048, "compress"), null);
});

test("pr3: the reply cap follows the server's max_reply_tokens, 4,096 when it isn't reported", () => {
  const base = S.defaultSettings();
  assert.equal(S.replyCeiling(undefined), 4096);
  assert.equal(S.replyCeiling(null), 4096);
  assert.equal(S.replyCeiling(0), 4096);
  assert.equal(S.replyCeiling(2048), 2048);
  assert.equal(S.replyCeiling(8192), 8192);
  const custom = Object.assign({}, base, { max_tokens: 6000 });
  assert.deepEqual(S.replyMaxTokens(custom, 32768, false, 2048), { value: 2048, manual: true, limited: true, saved: 6000 });
  assert.deepEqual(S.replyMaxTokens(custom, 32768, false, 8192), { value: 6000, manual: true, limited: false, saved: 6000 });
  assert.deepEqual(S.replyMaxTokens(custom, 32768, false), { value: 4096, manual: true, limited: true, saved: 6000 });
  // Long on a 32k thinking model is 8,192: the server's cap wins over the old 4,096 ceiling.
  const long = Object.assign({}, base, { reply_length: "long" });
  assert.equal(S.replyMaxTokens(long, 32768, true, 16384).value, 8192);
  assert.equal(S.replyMaxTokens(long, 32768, true).value, 4096);
  assert.ok(S.presetHelp(32768, true, 16384).endsWith("8,192 tokens."));
  assert.equal(S.presetHelp(8192, true), "This model (8k, thinking): 512 / 2,048 / 4,096 tokens.");
});

test("pr3: send limits carry the saved shares, only with a mode the pair fits", () => {
  const info = { nCtx: 8192, maxReply: 4096 };
  assert.deepEqual(S.sendLimits(null, info, "compress"), { max_reply_tokens: 4096 });
  assert.deepEqual(S.sendLimits({ compress_at: 70, summary_size: 10 }, info, "compress"), { compress_at: 0.7, summary_target: 0.1, max_reply_tokens: 4096 });
  assert.deepEqual(S.sendLimits({ compress_at: 70, summary_size: 10 }, info, "drop"), { compress_at: 0.7, max_reply_tokens: 4096 });
  assert.deepEqual(S.sendLimits({ compress_at: 70, summary_size: 10 }, { nCtx: 8192 }, null), {});
  // Saved on a bigger model, 90% doesn't fit a 2k one: the server's defaults apply.
  assert.deepEqual(S.sendLimits({ compress_at: 90 }, { nCtx: 2048 }, "drop"), {});
});

test("pr3: meter numbers and the tick (fk, D1)", () => {
  assert.equal(S.fmtK(0), "0");
  assert.equal(S.fmtK(3180), "3.2k");
  assert.equal(S.fmtK(8192), "8.2k");
  assert.equal(S.fmtK(6000), "6k");
  assert.equal(S.fmtK(2048), "2k");
  assert.equal(S.meterTrigger({}, { nCtx: 8192 }), 6553);
  assert.equal(S.meterTrigger({}, { nCtx: 8192, compressAtTokens: 6144 }), 6144);
  assert.equal(S.meterTrigger({ compress_at: 0.69 }, { nCtx: 8192, compressAtTokens: 6144 }), 5652);
});

test("pr3: meter states and their tooltip lines (B1-B8)", () => {
  const base = { nCtx: 8192, trigger: 6553, mode: "compress" };
  assert.equal(S.meterView({ used: 10, nCtx: null }), null);
  let v = S.meterView(Object.assign({ used: 3180 }, base));
  assert.equal(v.text, "3,180 of 8,192 tokens in context. Compress starts at 6,553.");
  assert.equal(v.word, null);
  assert.equal(v.near, false);
  assert.equal(v.usedText + " / " + v.totalText, "3.2k / 8.2k");
  v = S.meterView(Object.assign({ used: 5900 }, base));
  assert.equal(v.near, true);
  assert.equal(v.word, "\u00b7 compress soon");
  v = S.meterView(Object.assign({}, base, { used: 5900, mode: "drop" }));
  assert.equal(v.word, "\u00b7 drop soon");
  assert.equal(v.text, "5,900 of 8,192 tokens in context. Older messages drop at 6,553.");
  v = S.meterView(Object.assign({}, base, { used: 5900, narrow: true }));
  assert.equal(v.text, "5,900 of 8,192 tokens in context. Compress starts at 6,553. Compress soon.");
  v = S.meterView(Object.assign({}, base, { used: 5900, mode: "drop", narrow: true }));
  assert.ok(v.text.endsWith(" Older messages drop soon."));
  v = S.meterView(Object.assign({}, base, { used: 3000, state: "compressed", summaryCut: true, narrow: true }));
  assert.equal(v.word, "\u00b7 compressed");
  assert.equal(v.near, false);
  assert.deepEqual(v.lines, ["3,000 of 8,192 tokens in context. Compress starts at 6,553.", "Summary shortened to fit.", "Compressed."]);
  v = S.meterView(Object.assign({}, base, { used: 3000, state: "compressed", summaryOmitted: true }));
  assert.deepEqual(v.lines.slice(1), ["No room for a summary this turn."]);
  v = S.meterView(Object.assign({}, base, { used: 7000, state: "dropped", mode: "drop", narrow: true }));
  assert.equal(v.word, "\u00b7 oldest dropped");
  assert.equal(v.near, false);
  assert.ok(v.text.endsWith(" Oldest messages dropped."));
  v = S.meterView(Object.assign({}, base, { used: 6000, state: "compressing" }));
  assert.equal(v.word, "compressing\u2026");
  assert.equal(v.busy, true);
  v = S.meterView(Object.assign({}, base, { used: null }));
  assert.equal(v.known, false);
  assert.equal(v.tick, null);
  assert.equal(v.usedText, "\u2014");
});

test("pr3: Compress is off below 4,096 tokens: the boundary is 4,095 / 4,096", () => {
  assert.equal(S.compressAllowed(4095), false);
  assert.equal(S.compressAllowed(4096), true);
  const both = ["compress", "drop"];
  assert.equal(S.resolveOverflow("compress", "cuda", both, 4095), "drop");
  assert.equal(S.resolveOverflow("compress", "cuda", both, 4096), "compress");
  assert.equal(S.resolveOverflow("auto", "cuda", both, 2048), "drop");
  assert.equal(S.resolveOverflow("auto", "cuda", both, 8192), "compress");
  assert.equal(S.resolveOverflow("compress", "cuda", both), "compress"); // n_ctx unknown: as before
  assert.equal(S.shownOverflow("compress", "cuda", 4095), "drop");
  assert.equal(S.shownOverflow("compress", "cuda", 4096), "compress");
  assert.equal(S.shownOverflow("auto", "cuda", 2048), "drop");
  assert.equal(S.shownOverflow("drop", "cpu", 2048), "drop");
});

test("pr3: max_reply_tokens is held to the u32 range before it reaches the bridge (Eng2 F2)", () => {
  assert.equal(S.sendLimits(null, { nCtx: 8192, maxReply: 1e12 }, "drop").max_reply_tokens, 4294967295);
  assert.equal(S.sendLimits(null, { nCtx: 8192, maxReply: 4294967295 }, "drop").max_reply_tokens, 4294967295);
  assert.equal(S.sendLimits(null, { nCtx: 8192, maxReply: 4294967296 }, "drop").max_reply_tokens, 4294967295);
  assert.equal(S.sendLimits(null, { nCtx: 8192, maxReply: 4096.7 }, "drop").max_reply_tokens, 4096);
  assert.equal("max_reply_tokens" in S.sendLimits(null, { nCtx: 8192, maxReply: 0 }, "drop"), false);
  assert.equal(S.replyCeiling(1e12), 4294967295);
  // The send's own max_tokens stays within n_ctx / 2 regardless.
  assert.equal(S.replyMaxTokens(Object.assign(S.defaultSettings(), { max_tokens: 4000 }), 8192, false, 1e12).value, 4000);
});

test("pr3: while compressing, 'Compressing.' ends the tooltip and aria text at every width (F3, Lawyer)", () => {
  const base = { nCtx: 8192, trigger: 6553, mode: "compress", used: 6400, state: "compressing" };
  for (const narrow of [false, true]) {
    const v = S.meterView(Object.assign({ narrow }, base));
    assert.equal(v.text, "6,400 of 8,192 tokens in context. Compress starts at 6,553. Compressing.", String(narrow));
    assert.equal(v.busy, true);
    assert.equal(v.word, "compressing\u2026");
  }
  const d = S.meterView(Object.assign({}, base, { mode: "drop" }));
  assert.equal(d.text, "6,400 of 8,192 tokens in context. Older messages drop at 6,553. Compressing.");
  // Other states don't carry it.
  assert.ok(!S.meterView(Object.assign({}, base, { state: "compressed", narrow: true })).text.includes("Compressing."));
  assert.ok(!S.meterView(Object.assign({}, base, { state: null })).text.includes("Compressing."));
});

test("pr3: an unknown token count keeps the visible '\u2014' and says so in the tooltip and aria (F7, Lawyer)", () => {
  const m = { nCtx: 8192, trigger: 6553, used: null };
  let v = S.meterView(Object.assign({ mode: "compress" }, m));
  assert.equal(v.text, "Token count not known yet. Compress starts at 6,553 tokens.");
  assert.equal(v.usedText + " / " + v.totalText, "\u2014 / 8.2k");
  v = S.meterView(Object.assign({ mode: "drop" }, m));
  assert.equal(v.text, "Token count not known yet. Older messages drop at 6,553 tokens.");
  assert.ok(!v.text.includes("\u2014"));
  // A known count still reads as before.
  assert.equal(S.meterView(Object.assign({ mode: "compress" }, m, { used: 0 })).text, "0 of 8,192 tokens in context. Compress starts at 6,553.");
});
