// node --test desktop/tests/  (no dependencies)
// 0.1.2 server (summary-failed notice): app.js wiring of the summary-failed note in the
// whole window (launch-caps.test.cjs's fake DOM and bridge). applyTurn shows one muted
// compress note above the reply when the final turn says summary_failed (also on the
// early-compressed path), and none when a fallback note is shown or the flag is absent.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { boot, settle, REPLY_MS, MODEL, WEIGHTS } = require("./launch-caps.test.cjs");

const APP = fs.readFileSync(path.join(__dirname, "..", "dist", "app.js"), "utf8");
const S = require("../dist/app-state.js");

/* Routes invoke through window.__over (filled right after boot). */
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

function open(script) {
  const w = boot(PRELUDE + APP);
  const win = w.doc.__win;
  const turns = script.slice();
  Object.assign(win.__over, {
    loaded_model_info: () => INFO,
    load_settings: () => S.defaultSettings(),
    save_settings: (args) => S.readSettings(JSON.parse(JSON.stringify(args.settings))),
    client_caps: () => ({ stream: true, loaded_model: true }),
    chat_stream: (args) => turns.shift()(args, args.onDelta)
  });
  return Object.assign(w, {
    notes: () => w.doc.querySelectorAll(".compress-note"),
    async ready() { await settle(); w.load(WEIGHTS); await settle(60); }
  });
}

const plain = (answer, extra) => (args, ch) => {
  if (ch) ch.onmessage(answer);
  return Object.assign({ content: answer, model: MODEL, finish_reason: "stop" }, extra || {});
};

/* Compress on the stream with the early compressed chunk; `final` adds fields to the
   final turn, which carries `compressed` unless `early` is set (the early path only). */
function compressing(answer, final, early) {
  return async (args, ch) => {
    const n = args.messages.length;
    const c = { replaced_messages: n - 1, summary: "FACTS: Ada.", kept_messages: 1 };
    ch.onmessage({ artificer_status: { phase: "writing", elapsed_ms: 10, tokens: 3, budget: 1229 } });
    await settle(20);
    ch.onmessage({ artificer_compressed: c });
    ch.onmessage(answer);
    return Object.assign({ content: answer, model: MODEL, finish_reason: "stop" }, early ? {} : { compressed: c }, final || {});
  };
}

async function chat(w, turns) {
  for (const t of turns) {
    w.send(t);
    await settle(REPLY_MS);
  }
}

test("summary_failed on the final turn shows the one note above the reply", { timeout: 40000 }, async () => {
  const w = open([plain("a1"), compressing("a2", { summary_failed: true })]);
  await w.ready();
  await chat(w, ["u1", "u2"]);
  const notes = w.notes();
  assert.equal(notes.length, 1);
  assert.equal(notes[0].textContent, S.SUMMARY_FAILED_NOTE);
  assert.equal(notes[0].textContent, "Some earlier messages couldn't be summarized and were left out, so the model can't see them.");
  assert.equal(notes[0].getAttribute("data-fallback"), "summary_failed");
  assert.equal(notes[0].getAttribute("role"), "status");
  assert.equal(notes[0].nextSibling, w.lastAssistant());
});

test("the early-compressed path keeps summary_failed (app.js applyTurn)", { timeout: 40000 }, async () => {
  const w = open([plain("a1"), compressing("a2", { summary_failed: true }, true)]);
  await w.ready();
  await chat(w, ["u1", "u2"]);
  const notes = w.notes();
  assert.equal(notes.length, 1);
  assert.equal(notes[0].textContent, S.SUMMARY_FAILED_NOTE);
});

test("no summary-failed note with a fallback note, or without the flag", { timeout: 40000 }, async () => {
  const w = open([plain("a1"), plain("a2", { trimmed_messages: 1, compress_fallback: "failed", summary_failed: true }), compressing("a3")]);
  await w.ready();
  await chat(w, ["u1", "u2", "u3"]);
  const notes = w.notes();
  assert.equal(notes.length, 1, "only the fallback note");
  assert.equal(notes[0].textContent, S.fallbackNote("failed"));
  assert.notEqual(notes[0].textContent, S.SUMMARY_FAILED_NOTE);
});
