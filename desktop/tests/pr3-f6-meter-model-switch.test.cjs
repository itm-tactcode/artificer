// node --test desktop/tests/*.test.cjs  (no dependencies)
// 0.1.2: a turn that is still running when another model is loaded must not write its
// token count (or its compress state) into the new model's meter. LOAD stays enabled while a turn
// runs, so the old turn can return after the meter was reset to 0 for the new model. New tests only.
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

const wire = (v) => JSON.parse(JSON.stringify(v));
const BIG = { id: MODEL, template_opens_think: true, n_ctx: 8192, overflow_modes: ["compress", "drop"], backend: "cuda" };
const SMALL = Object.assign({}, BIG, { n_ctx: 2048 });
const frac = (w) => w.q(".ctx-frac").textContent;
const title = (w) => w.q(".ctx-meter").getAttribute("title");

// A fake window whose chat call stays open until the test settles it (held.finish / held.fail).
function open(opts) {
  opts = opts || {};
  const w = boot(PRELUDE + APP);
  const win = w.doc.__win;
  const st = { info: BIG, held: [], sends: [] };
  Object.assign(win.__over, {
    loaded_model_info: () => st.info,
    load_settings: () => S.defaultSettings(),
    save_settings: (args) => S.readSettings(wire(args.settings)),
    load_overflow_settings: () => S.defaultOverflowSettings(),
    save_overflow_settings: (args) => S.readOverflowSettings(wire(args.settings)),
    client_caps: () => ({ stream: opts.stream !== false, loaded_model: true })
  });
  const hold = (args) => {
    return new Promise((resolve, reject) => {
      st.held.push({ ch: args.onDelta, finish: resolve, fail: reject });
    });
  };
  win.__over.chat_stream = (args) => { st.sends.push(wire(args.limits)); return hold(args); };
  win.__over.chat_complete = (args) => { st.sends.push(wire(args.limits)); return hold(args); };
  return Object.assign(w, {
    st,
    q: (sel) => w.doc.querySelector(sel),
    async ready() { await settle(); w.load(WEIGHTS); await settle(60); },
    async switchTo(info) { st.info = info; w.load(WEIGHTS); await settle(200); }
  });
}

const done = (extra) => Object.assign({ content: "ok", model: MODEL, finish_reason: "stop" }, extra || {});

test("pr3 F6: a streamed turn that returns after another model was loaded leaves the new meter at 0", { timeout: 60000 }, async () => {
  const w = open();
  await w.ready();
  assert.equal(frac(w), "0 / 8.2k");
  w.send("one"); // the turn starts on the 8k model and stays open
  await settle(250);
  assert.equal(w.st.held.length, 1);
  await w.switchTo(SMALL);
  assert.equal(frac(w), "0 / 2k");
  w.st.held[0].finish(done({ total_tokens: 7000 }));
  await settle(REPLY_MS);
  assert.equal(frac(w), "0 / 2k", "the old model's count is dropped");
  assert.equal(title(w), "0 of 2,048 tokens in context. Older messages drop at 1,638.");
  assert.equal(w.q(".ctx-meter").getAttribute("aria-valuenow"), "0");
  assert.equal(w.q(".ctx-word").hidden, true);
});

test("pr3 F6: a late 'compressing' status or a failure from the old turn doesn't touch the new meter either", { timeout: 60000 }, async () => {
  const w = open();
  await w.ready();
  w.send("one");
  await settle(250);
  await w.switchTo(SMALL);
  w.st.held[0].ch.onmessage({ artificer_status: { phase: "writing", elapsed_ms: 10, tokens: 1, budget: 1000 } });
  w.st.held[0].ch.onmessage({ artificer_compressed: { replaced_messages: 2, summary: "s", kept_messages: 1 } });
  await settle(20);
  assert.equal(w.q(".ctx-meter").classList.contains("is-busy"), false);
  assert.equal(w.q(".ctx-word").hidden, true, "no 'compressing' / 'compressed' word on the new model");
  w.st.held[0].fail("The runtime did not respond.");
  await settle(REPLY_MS);
  assert.equal(frac(w), "0 / 2k");
  assert.equal(w.q(".ctx-word").hidden, true);
});

test("pr3 F6: the same holds without streaming (chat_complete)", { timeout: 60000 }, async () => {
  const w = open({ stream: false });
  await w.ready();
  w.send("one");
  await settle(250);
  assert.equal(w.st.held.length, 1);
  await w.switchTo(SMALL);
  w.st.held[0].finish(done({ total_tokens: 7000 }));
  await settle(REPLY_MS);
  assert.equal(frac(w), "0 / 2k");
  assert.equal(title(w), "0 of 2,048 tokens in context. Older messages drop at 1,638.");
});

test("pr3 F6: with no model switch the turn's count still lands, and the new model's next turn reads its own", { timeout: 60000 }, async () => {
  const w = open();
  await w.ready();
  w.send("one");
  await settle(250);
  w.st.held[0].finish(done({ total_tokens: 6000 }));
  await settle(REPLY_MS);
  assert.equal(frac(w), "6k / 8.2k");
  await w.switchTo(SMALL);
  assert.equal(frac(w), "0 / 2k");
  w.send("two");
  await settle(250);
  w.st.held[1].finish(done({ total_tokens: 900 }));
  await settle(REPLY_MS);
  assert.equal(frac(w), "0.9k / 2k");
});
