// node --test desktop/tests/  (no dependencies)
// 0.1.3 desktop UI polish in the whole window (launch-caps.test.cjs's fake DOM and bridge, with
// chat_stream held open so each test steps through a reply): the live context meter, the
// dropped-question note, the live thinking timer and the transcript scroll lock.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { boot, settle, REPLY_MS, MODEL, WEIGHTS } = require("./launch-caps.test.cjs");

const APP = fs.readFileSync(path.join(__dirname, "..", "dist", "app.js"), "utf8");
const S = require("../dist/app-state.js");

const PRELUDE = `
(function () {
  document.__win = window;
  window.__over = {};
  var base = window.__TAURI__.core.invoke;
  window.__TAURI__.core.invoke = function (cmd, args) {
    return Promise.resolve().then(function () {
      var f = window.__over[cmd];
      return f ? f(args || {}, base) : base(cmd, args);
    });
  };
})();
`;

const INFO = { id: MODEL, template_opens_think: true, n_ctx: 8192, overflow_modes: ["compress", "drop"], backend: "cuda" };
const wire = (v) => JSON.parse(JSON.stringify(v));

/* A window whose chat_stream stays open: w.turn() is the current stream's channel and its end. */
function open(opts) {
  opts = opts || {};
  const w = boot(PRELUDE + APP);
  const win = w.doc.__win;
  const streams = [];
  const sent = [];
  Object.assign(win.__over, {
    loaded_model_info: () => (opts.info === undefined ? INFO : opts.info),
    load_settings: () => S.defaultSettings(),
    save_settings: (args) => S.readSettings(wire(args.settings)),
    load_overflow_settings: () => S.defaultOverflowSettings(),
    save_overflow_settings: (args) => S.readOverflowSettings(wire(args.settings)),
    client_caps: () => ({ stream: true, loaded_model: true }),
    chat_stream: (args) => {
      sent.push(wire(args.messages));
      return new Promise((resolve) => streams.push({ ch: args.onDelta, end: resolve }));
    }
  });
  return Object.assign(w, {
    win, streams, sent,
    q: (sel) => w.doc.querySelector(sel),
    cur: () => streams[streams.length - 1],
    delta(...ds) { ds.forEach((d) => this.cur().ch.onmessage(d)); },
    async ready() { await settle(); w.load(WEIGHTS); await settle(60); },
    async ask(text) { w.send(text); await settle(150); },
    async end(turn) { this.cur().end(Object.assign({ model: MODEL, finish_reason: "stop" }, turn)); await settle(REPLY_MS); }
  });
}

const meterNow = (w) => w.q(".ctx-meter").getAttribute("aria-valuenow");
const meterText = (w) => w.q(".ctx-meter").getAttribute("aria-valuetext");
const fire = (el, type, ev) => (el.listeners[type] || []).forEach((fn) => fn(ev || {}));

test("live meter: counts up while the reply streams, then snaps to the server's total", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  assert.equal(meterNow(w), "0", "a model load starts the meter at 0");
  await w.ask("one");
  w.delta("a", "b");
  assert.equal(meterNow(w), "2");
  assert.ok(meterText(w).startsWith("About 2 of 8,192 tokens in context (counting while the reply arrives)."), meterText(w));
  assert.ok(w.q(".ctx-frac").textContent.startsWith("~"), w.q(".ctx-frac").textContent);
  await w.end({ content: "ab", total_tokens: 1000 });
  assert.equal(meterNow(w), "1000");
  assert.ok(meterText(w).startsWith("1,000 of 8,192 tokens in context."), meterText(w));
  assert.ok(!w.q(".ctx-frac").textContent.startsWith("~"));

  await w.ask("two");
  assert.equal(meterNow(w), "1000", "nothing streamed yet: the last real count");
  w.delta("x", "y", "z");
  assert.equal(meterNow(w), "1003", "from the count at send");
  await w.end({ content: "xyz", total_tokens: 1020 });
  assert.equal(meterNow(w), "1020");

  // A turn with no server count drops the estimate and holds the last real count.
  await w.ask("three");
  w.delta("p", "q");
  assert.equal(meterNow(w), "1022");
  await w.end({ content: "pq" });
  assert.equal(meterNow(w), "1020");
  assert.ok(!meterText(w).startsWith("About"));
});

test("live meter: no estimate while compressing or after a compress (the history it counted changed)", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  await w.ask("one");
  await w.end({ content: "a1", total_tokens: 5000 });
  await w.ask("two");
  w.delta({ artificer_status: { phase: "writing", elapsed_ms: 0, tokens: 5, budget: 100 } });
  w.delta({ artificer_compressed: { replaced_messages: 2, summary: "S", kept_messages: 1 } });
  w.delta("a", "b", "c");
  assert.equal(meterNow(w), "5000", "no live count over a compressed history");
  await w.end({ content: "abc", total_tokens: 1300, compressed: { replaced_messages: 2, summary: "S", kept_messages: 1 } });
  assert.equal(meterNow(w), "1300");
});

test("live meter: a model load mid-reply wins over the old stream's deltas (F6)", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  await w.ask("one");
  await w.end({ content: "a1", total_tokens: 700 });
  await w.ask("two");
  w.delta("a");
  assert.equal(meterNow(w), "701");
  const old = w.cur();
  w.load(WEIGHTS);
  await settle(60);
  assert.equal(meterNow(w), "0");
  old.ch.onmessage("b");
  assert.equal(meterNow(w), "0", "the old reply's delta doesn't move the new model's meter");
  old.end({ content: "ab", model: MODEL, finish_reason: "stop", total_tokens: 702 });
  await settle(REPLY_MS);
  assert.equal(meterNow(w), "0", "nor does its late total");
});

test("dropped note: the limit hit while thinking says the question isn't kept, and it isn't sent again", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  await w.ask("why is the sky blue");
  w.delta("thinking about light");
  await w.end({ content: "thinking about light", finish_reason: "length", max_tokens: 64, limit_hit_in_thinking: true });
  const n = w.lastAssistant().querySelector(".stream-notice");
  assert.equal(n.textContent, "Stopped at the 64-token limit before an answer. This question isn\u2019t kept in the chat history.");
  assert.equal(n.getAttribute("data-reason"), "length");
  await w.ask("next");
  assert.deepEqual(w.sent[1], [{ role: "user", content: "next" }], "the dropped question isn't in the next send");
  await w.end({ content: "ok" });
});

test("dropped note: closed thinking with an empty answer gets it; a partial answer doesn't", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  await w.ask("q1");
  w.delta("plan\n</think>\n");
  await w.end({ content: "plan\n</think>\n", finish_reason: "length", max_tokens: 64, limit_hit_in_thinking: false });
  assert.equal(w.lastAssistant().querySelector(".stream-notice").textContent,
    "Stopped at the 64-token limit before an answer. This question isn\u2019t kept in the chat history.");
  await w.ask("q2");
  w.delta("plan\n</think>\nPartial ans");
  await w.end({ content: "plan\n</think>\nPartial ans", finish_reason: "length", max_tokens: 64, limit_hit_in_thinking: false });
  assert.equal(w.lastAssistant().querySelector(".stream-notice").textContent, "Stopped at the 64-token limit.");
  await w.ask("q3");
  assert.deepEqual(w.sent[2], [{ role: "user", content: "q2" }, { role: "assistant", content: "Partial ans" }, { role: "user", content: "q3" }]);
  await w.end({ content: "ok" });
});

test("thinking timer: counts from the first delta, not the send, and keeps the server's thinking_ms", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  let clock = 1000;
  w.win.performance.now = () => clock;
  await w.ask("q");
  clock = 6000; // a 5 s prompt read: nothing streamed yet
  w.delta("hmm");
  const label = () => w.lastAssistant().querySelector(".thinking-label").textContent;
  assert.equal(label(), "Thinking\u2026 0s");
  clock = 9400;
  w.delta(" more");
  assert.equal(label(), "Thinking\u2026 3s", "3.4 s since the first delta, not 8.4 s since the send");
  clock = 9900;
  w.delta("\n</think>\nAnswer.");
  await w.end({ content: "hmm more\n</think>\nAnswer.", thinking_ms: 3200, tokens: { thinking: 40, answer: 2, total: 42 } });
  assert.equal(label(), "Thought for 3s \u00b7 40 tokens");
});

test("scroll lock: scrolling up stops the follow and shows Jump to latest; it and sending pin again", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  const tr = w.q(".transcript");
  const jump = w.q(".jump-latest");
  assert.ok(jump, "the button is built");
  assert.ok(!tr.querySelector(".jump-latest"), "outside the transcript, so turns stay its last children");
  assert.equal(jump.hidden, true);
  assert.equal(jump.textContent.replace("\u2193", ""), "Jump to latest");
  assert.equal(jump.getAttribute("aria-label"), "Jump to latest message");
  // A tall transcript; each scrollIntoView lands at the bottom, like the real one.
  tr.clientHeight = 500; tr.scrollHeight = 2000; tr.scrollTop = 1500;
  let scrolls = 0;
  const make = w.doc.createElement;
  w.doc.createElement = (tag) => {
    const e = make(tag);
    e.scrollIntoView = () => { scrolls++; tr.scrollTop = tr.scrollHeight - tr.clientHeight; fire(tr, "scroll"); };
    return e;
  };
  await w.ask("q1");
  const atSend = scrolls;
  assert.ok(atSend >= 2, "the user turn and the reply bubble");
  w.delta("a");
  assert.equal(scrolls, atSend + 1, "follows while pinned");
  assert.equal(jump.hidden, true);

  // The user scrolls up.
  tr.scrollTop = 300; fire(tr, "scroll");
  assert.equal(jump.hidden, false);
  tr.scrollHeight = 2100;
  w.delta("b", "c");
  assert.equal(scrolls, atSend + 1, "no pull back to the bottom while let go");
  assert.equal(tr.scrollTop, 300);

  // Jump to latest pins again and scrolls to the bottom.
  jump.click();
  assert.equal(jump.hidden, true);
  assert.equal(tr.scrollTop, 2100);
  w.delta("d");
  assert.equal(scrolls, atSend + 2, "follows again");

  // A wheel up lets go at once, even before a scroll event.
  fire(tr, "wheel", { deltaY: -40 });
  assert.equal(jump.hidden, false);
  w.delta("e");
  assert.equal(scrolls, atSend + 2);
  // Scrolling back down to the bottom by hand pins it too.
  tr.scrollTop = 1590; fire(tr, "scroll");
  assert.equal(jump.hidden, true);
  w.delta("f");
  assert.equal(scrolls, atSend + 3);

  // Let go with a key, finish, then a new message pins and scrolls to it.
  fire(tr, "keydown", { key: "PageUp" });
  assert.equal(jump.hidden, false);
  await w.end({ content: "abcdef" });
  const beforeSend = scrolls;
  await w.ask("q2");
  assert.equal(jump.hidden, true);
  assert.ok(scrolls > beforeSend, "sending scrolls to the new turn");
  w.delta("g");
  assert.ok(scrolls > beforeSend + 1);
  await w.end({ content: "g" });
});

test("scroll lock: no button when the transcript doesn't overflow; a downward wheel never lets go", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  const tr = w.q(".transcript");
  const jump = w.q(".jump-latest");
  tr.clientHeight = 500; tr.scrollHeight = 400; tr.scrollTop = 0;
  fire(tr, "wheel", { deltaY: -40 });
  assert.equal(jump.hidden, true, "nothing to jump to");
  tr.scrollHeight = 2000; tr.scrollTop = 1500; fire(tr, "scroll");
  assert.equal(jump.hidden, true, "at the bottom: pinned again");
  fire(tr, "wheel", { deltaY: 40 });
  fire(tr, "keydown", { key: "ArrowDown" });
  assert.equal(jump.hidden, true);
});

// 0.1.3 scroll-lock and context-meter fixes.
test("scroll lock (F1): a wheel-up before the transcript overflows doesn't stop the follow once the reply grows", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  const tr = w.q(".transcript");
  const jump = w.q(".jump-latest");
  tr.clientHeight = 500; tr.scrollHeight = 300; tr.scrollTop = 0;
  let scrolls = 0;
  const make = w.doc.createElement;
  w.doc.createElement = (tag) => {
    const e = make(tag);
    e.scrollIntoView = () => { scrolls++; tr.scrollTop = Math.max(0, tr.scrollHeight - tr.clientHeight); };
    return e;
  };
  await w.ask("q");
  fire(tr, "wheel", { deltaY: -10, target: tr }); // nothing can scroll yet
  fire(tr, "keydown", { key: "ArrowUp", target: tr });
  const before = scrolls;
  tr.scrollHeight = 2000; // the reply grows past the viewport
  w.delta("a", "b", "c");
  assert.equal(scrolls - before, 3, "still follows after the growth");
  assert.equal(jump.hidden, true, "no Jump to latest");
  await w.end({ content: "abc" });
});

test("scroll lock (F1): a wheel-up inside a scrollable Thinking body, or a key on it, leaves the transcript pinned", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  const tr = w.q(".transcript");
  const jump = w.q(".jump-latest");
  tr.clientHeight = 500; tr.scrollHeight = 2000; tr.scrollTop = 1500;
  let scrolls = 0;
  const make = w.doc.createElement;
  w.doc.createElement = (tag) => {
    const e = make(tag);
    e.scrollIntoView = () => { scrolls++; tr.scrollTop = tr.scrollHeight - tr.clientHeight; };
    return e;
  };
  await w.ask("q");
  w.delta("thinking");
  const body = w.lastAssistant().querySelector(".thinking-body");
  assert.ok(body, "the reply has a Thinking body");
  body.clientHeight = 240; body.scrollHeight = 600; body.scrollTop = 200;
  const before = scrolls;
  fire(tr, "wheel", { deltaY: -40, target: body });
  assert.equal(jump.hidden, true, "the wheel scrolled the Thinking body");
  w.delta(" more");
  assert.equal(scrolls, before + 1, "transcript still follows");
  fire(tr, "keydown", { key: "ArrowUp", target: body });
  w.delta(" more");
  assert.equal(scrolls, before + 2);
  assert.equal(jump.hidden, true);

  // At the Thinking body's top the wheel chains to the transcript, so it lets go as before.
  body.scrollTop = 0;
  fire(tr, "wheel", { deltaY: -40, target: body });
  assert.equal(jump.hidden, false);
  w.delta(" more");
  assert.equal(scrolls, before + 2, "let go");
  await w.end({ content: "thinking more more more" });
});

test("live meter (F2): a late chunk after chat_stream resolves keeps the server's total", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  await w.ask("one");
  w.delta("a");
  w.cur().end({ model: MODEL, finish_reason: "stop", content: "a", total_tokens: 500 });
  await settle(200); // inside the 900 ms hold, before finishStream sets done
  assert.equal(meterNow(w), "500");
  w.cur().ch.onmessage("late");
  assert.equal(meterNow(w), "500", "no estimate from the late chunk");
  assert.ok(!w.q(".ctx-frac").textContent.startsWith("~"), w.q(".ctx-frac").textContent);
  await settle(1200);
  assert.equal(meterNow(w), "500");
  assert.ok(meterText(w).startsWith("500 of 8,192 tokens in context."), meterText(w));
  assert.ok(!w.q(".ctx-frac").textContent.startsWith("~"));
});
