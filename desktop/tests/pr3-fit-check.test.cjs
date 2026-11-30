// node --test desktop/tests/  (no dependencies)
// 0.1.2: a saved Compress at / Summary size pair that doesn't fit the model
// now loaded, or the mode now chosen, is shown as "Not used with this model: ..." (amber box + one muted
// line), is kept exactly as saved, and is not sent (the server's defaults apply) until the pair is edited
// to fit. 's condition: the chat calls' `limits` carry neither compress_at nor summary_target meanwhile.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { boot, settle, REPLY_MS, MODEL, WEIGHTS } = require("./launch-caps.test.cjs");

const APP = fs.readFileSync(path.join(__dirname, "..", "dist", "app.js"), "utf8");
const S = require("../dist/app-state.js");

const PRELUDE = `
(function () {
  var tb = document.createElement("header");
  tb.className = "titlebar";
  document.body.insertBefore(tb, document.body.firstChild);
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
const base = { id: MODEL, template_opens_think: true, overflow_modes: ["compress", "drop"] };
const GPU8 = Object.assign({}, base, { n_ctx: 8192, backend: "cuda" });
const CPU8 = Object.assign({}, base, { n_ctx: 8192, backend: "cpu" });

function open(opts) {
  const w = boot(PRELUDE + APP);
  const win = w.doc.__win;
  const st = { settings: S.defaultSettings(), overflow: opts.overflow, overflowSaves: [], sends: [], info: opts.info };
  Object.assign(win.__over, {
    loaded_model_info: () => st.info,
    load_settings: () => st.settings,
    save_settings: (args) => { st.settings = S.readSettings(wire(args.settings)); return st.settings; },
    load_overflow_settings: () => st.overflow,
    save_overflow_settings: (args) => { st.overflow = S.readOverflowSettings(wire(args.settings)); st.overflowSaves.push(st.overflow); return st.overflow; },
    chat_stream: (args) => {
      st.sends.push({ options: wire(args.options), limits: wire(args.limits) });
      args.onDelta.onmessage("answer");
      return { content: "answer", model: MODEL, finish_reason: "stop" };
    }
  });
  const q = (sel) => w.doc.querySelector(sel);
  return Object.assign(w, st, {
    st, q,
    radio: (m) => w.doc.querySelectorAll("[data-overflow]").filter((n) => n.getAttribute("data-overflow") === m)[0],
    type(sel, v) { const b = q(sel); b.value = v; (b.listeners.input || []).forEach((fn) => fn({})); },
    line: () => (q("#opt-conflict").hidden ? null : q("#opt-conflict").textContent),
    invalid: () => ["#opt-trigger", "#opt-summary"].filter((s) => q(s).getAttribute("aria-invalid") === "true"),
    async ready() { await settle(); w.load(WEIGHTS); await settle(120); },
    async reload() { w.load(WEIGHTS); await settle(200); },
    async turn(text) { w.send(text); await settle(REPLY_MS); return st.sends[st.sends.length - 1].limits; }
  });
}

const has = (o, k) => k in o;

test("pr3 fit: the sentence builders, with the prefix swapped and 'on this model,' dropped from the Drop line", () => {
  assert.equal(S.NOT_USED_PREFIX, "Not used with this model: ");
  assert.deepEqual(S.notUsedConflict(69, 30, 4096, "compress"), { field: "summary", line: "Not used with this model: a 30% summary needs Compress at 72% or higher." });
  assert.deepEqual(S.notUsedConflict(60, 30, 8192, "compress"), { field: "summary", line: "Not used with this model: a 30% summary needs Compress at 69% or higher." });
  assert.deepEqual(S.notUsedConflict(90, 20, 2048, "drop"), { field: "trigger", line: "Not used with this model: Drop at can be 87% at most." });
  assert.equal(S.notUsedConflict(80, 20, 8192, "compress"), null);
  assert.equal(S.notUsedConflict(50, 20, 8192, "drop"), null);
  // The Not saved: lines are unchanged.
  assert.equal(S.pairConflict(60, 30, 8192, "compress").line, "Not saved: a 30% summary needs Compress at 69% or higher.");
  assert.equal(S.pairConflict(90, 20, 2048, "drop").line, "Not saved: on this model, Drop at can be 87% at most.");
});

test("pr3 fit S1: 69 / 30 is fine at 8k, but on a 4k model it is flagged, kept, and not sent until edited to fit", { timeout: 60000 }, async () => {
  const pair = { compress_at: 69, summary_size: 30 };
  const w = open({ info: GPU8, overflow: pair });
  await w.ready();
  w.q(".opt-btn").click();
  assert.equal(w.line(), null);
  assert.deepEqual(w.invalid(), []);
  assert.deepEqual(await w.turn("one"), { compress_at: 0.69, summary_target: 0.3 });
  // A 4,096-token model loads (the same window, a new model).
  w.st.info = Object.assign({}, GPU8, { n_ctx: 4096 });
  await w.reload();
  w.q(".opt-btn").click();
  assert.equal(w.line(), "Not used with this model: a 30% summary needs Compress at 72% or higher.");
  assert.deepEqual(w.invalid(), ["#opt-summary"]);
  assert.equal(w.q("#opt-summary").getAttribute("aria-describedby"), "opt-conflict");
  assert.equal(w.q("#opt-trigger").value, "69");
  assert.equal(w.q("#opt-summary").value, "30");
  assert.deepEqual(w.st.overflow, pair, "kept exactly as saved");
  const n = w.st.overflowSaves.length;
  const lim = await w.turn("two");
  assert.equal(has(lim, "compress_at"), false);
  assert.equal(has(lim, "summary_target"), false);
  assert.equal(w.st.overflowSaves.length, n, "nothing was saved by showing it");
  // Edit it to fit: normal autosave, the line goes, both come back.
  w.q(".opt-btn").click();
  w.type("#opt-trigger", "72");
  await settle();
  assert.equal(w.line(), null);
  assert.deepEqual(w.invalid(), []);
  assert.deepEqual(w.st.overflow, { compress_at: 72, summary_size: 30 });
  assert.deepEqual(await w.turn("three"), { compress_at: 0.72, summary_target: 0.3 });
});

test("pr3 fit S2: 50% is valid under Drop; switching to Compress flags it and stops sending it, switching back restores it", { timeout: 60000 }, async () => {
  const w = open({ info: CPU8, overflow: { compress_at: 50, summary_size: null } }); // CPU: Drop by default
  await w.ready();
  w.q(".opt-btn").click();
  assert.equal(w.q("#opt-trigger").value, "50");
  assert.equal(w.line(), null);
  assert.deepEqual(await w.turn("one"), { compress_at: 0.5 });
  w.q(".opt-btn").click();
  w.radio("compress").click();
  await settle();
  assert.equal(w.line(), "Not used with this model: a 20% summary needs Compress at 59% or higher.");
  assert.deepEqual(w.invalid(), ["#opt-trigger"], "the box the user saved carries the border");
  assert.equal(w.q("#opt-trigger").value, "50");
  assert.deepEqual(w.st.overflow, { compress_at: 50, summary_size: null });
  const lim = await w.turn("two");
  assert.equal(has(lim, "compress_at"), false);
  assert.equal(has(lim, "summary_target"), false);
  assert.equal(w.st.sends[1].options.overflow, "compress");
  // Back to Drop: it fits again.
  w.q(".opt-btn").click();
  w.radio("drop").click();
  await settle();
  assert.equal(w.line(), null);
  assert.deepEqual(w.invalid(), []);
  assert.deepEqual(await w.turn("three"), { compress_at: 0.5 });
});

test("pr3 fit: the Drop variant, when a saved 90% meets a 2k model; the line goes when it is edited to 87%", { timeout: 60000 }, async () => {
  const w = open({ info: CPU8, overflow: { compress_at: 90, summary_size: null } });
  await w.ready();
  assert.deepEqual(await w.turn("one"), { compress_at: 0.9 });
  w.st.info = Object.assign({}, CPU8, { n_ctx: 2048 });
  await w.reload();
  w.q(".opt-btn").click();
  assert.equal(w.line(), "Not used with this model: Drop at can be 87% at most.");
  assert.deepEqual(w.invalid(), ["#opt-trigger"]);
  assert.deepEqual(w.st.overflow, { compress_at: 90, summary_size: null });
  assert.deepEqual(await w.turn("two"), {});
  w.q(".opt-btn").click();
  w.type("#opt-trigger", "87");
  await settle();
  assert.equal(w.line(), null);
  assert.deepEqual(w.st.overflow, { compress_at: 87, summary_size: null });
  assert.deepEqual(await w.turn("three"), { compress_at: 0.87 });
});

test("pr3 fit: a typed edit that is rejected keeps its own 'Not saved:' line, not the 'Not used' one", { timeout: 60000 }, async () => {
  const w = open({ info: GPU8, overflow: { compress_at: null, summary_size: null } });
  await w.ready();
  w.q(".opt-btn").click();
  w.type("#opt-trigger", "60");
  await settle();
  w.type("#opt-summary", "30");
  assert.equal(w.line(), "Not saved: a 30% summary needs Compress at 69% or higher.");
});
