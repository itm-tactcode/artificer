// node --test desktop/tests/  (no dependencies)
// 0.1.3 desktop UI polish, the pure helpers: the live context meter (app-state.js liveMeterUsed and
// meterView's estimate), the dropped-question note (thinking.js noticeText dropped) and the live
// thinking timer (thinking.js liveThinkingMs). The window side is p013-ui-polish-window.test.cjs.
const test = require("node:test");
const assert = require("node:assert/strict");
const S = require("../dist/app-state.js");
const t = require("../dist/thinking.js");

test("liveMeterUsed: the count at send plus one per streamed chunk", () => {
  assert.equal(S.liveMeterUsed(1000, 0, 8192, null), 1000);
  assert.equal(S.liveMeterUsed(1000, 3, 8192, null), 1003);
  assert.equal(S.liveMeterUsed(0, 12, 8192, null), 12, "a fresh model starts at 0");
});

test("liveMeterUsed: unknown at send means no estimate (the strip keeps its dash)", () => {
  assert.equal(S.liveMeterUsed(null, 5, 8192, null), null);
  assert.equal(S.liveMeterUsed(undefined, 5, 8192, null), null);
  assert.equal(S.liveMeterUsed(-1, 5, 8192, null), null);
  assert.equal(S.liveMeterUsed("100", 5, 8192, null), null);
});

test("liveMeterUsed: only goes up, and never past n_ctx", () => {
  assert.equal(S.liveMeterUsed(1000, 2, 8192, 1010), 1010, "monotonic: an earlier live value wins");
  assert.equal(S.liveMeterUsed(8190, 10, 8192, null), 8192, "capped at n_ctx");
  assert.equal(S.liveMeterUsed(100, 10, null, null), 110, "no n_ctx: no cap");
  assert.equal(S.liveMeterUsed(100, -4, 8192, null), 100, "bad delta counts read as 0");
  assert.equal(S.liveMeterUsed(100, 2.7, 8192, null), 102);
});

test("meterView estimate: ~ in the strip and About in words; exact counts unchanged", () => {
  const base = { used: 1234, nCtx: 8192, trigger: 6553, mode: "compress", state: null };
  const exact = S.meterView(base);
  const est = S.meterView(Object.assign({}, base, { estimate: true }));
  assert.equal(exact.estimate, false);
  assert.equal(est.estimate, true);
  assert.equal(est.usedText, "~" + exact.usedText);
  assert.equal(exact.text, "1,234 of 8,192 tokens in context. Compress starts at 6,553.");
  assert.equal(est.text, "About 1,234 of 8,192 tokens in context (counting while the reply arrives). Compress starts at 6,553.");
  assert.equal(est.fill, exact.fill);
  assert.equal(est.tick, exact.tick);
  const drop = S.meterView(Object.assign({}, base, { mode: "drop", estimate: true }));
  assert.equal(drop.text, "About 1,234 of 8,192 tokens in context (counting while the reply arrives). Older messages drop at 6,553.");
});

test("meterView estimate: the near threshold still applies, and unknown stays unknown", () => {
  const near = S.meterView({ used: 6000, nCtx: 8192, trigger: 6553, mode: "compress", state: null, estimate: true });
  assert.equal(near.near, true);
  assert.equal(near.word, "\u00b7 compress soon");
  const unknown = S.meterView({ used: null, nCtx: 8192, trigger: 6553, mode: "compress", state: null, estimate: true });
  assert.equal(unknown.estimate, false);
  assert.equal(unknown.usedText, "\u2014");
  assert.equal(unknown.text, "Token count not known yet. Compress starts at 6,553 tokens.");
});

test("noticeText dropped: the limit before an answer says the question left the history", () => {
  assert.equal(t.noticeText("length", { maxTokens: 1024, answered: false, dropped: true }),
    "Stopped at the 1,024-token limit before an answer. This question isn\u2019t kept in the chat history.");
  assert.equal(t.noticeText("length", { answered: false, dropped: true }),
    "Stopped at the token limit before an answer. This question isn\u2019t kept in the chat history.");
  assert.equal(t.DROPPED_NOTE, "This question isn\u2019t kept in the chat history.");
});

test("noticeText dropped: unchanged without it, and an answered reply never gets the note", () => {
  assert.equal(t.noticeText("length", { maxTokens: 1024, answered: false }), "Stopped at the 1,024-token limit before an answer.");
  assert.equal(t.noticeText("length", { maxTokens: 1024, answered: true, dropped: true }), "Stopped at the 1,024-token limit.");
  assert.equal(t.noticeText("user", { dropped: true }), "Stopped by you.");
  assert.equal(t.noticeText("stop", { dropped: true }), null);
});

test("liveThinkingMs: from the first streamed delta, not the send; the server's thinking_ms wins", () => {
  assert.equal(t.liveThinkingMs(null, null, 9000), 0, "nothing streamed yet: 0, not the prompt read");
  assert.equal(t.liveThinkingMs(null, 6000, 9000), 3000);
  assert.equal(t.liveThinkingMs(null, 6000, 5000), 0, "never negative");
  assert.equal(t.liveThinkingMs(2500, 6000, 9000), 2500, "server-measured once done has it");
  assert.equal(t.liveThinkingMs(0, 6000, 9000), 0, "a server 0 is a real value");
  assert.equal(t.headerText({ streaming: true, elapsedMs: t.liveThinkingMs(null, 6000, 9400) }), "Thinking\u2026 3s");
});
