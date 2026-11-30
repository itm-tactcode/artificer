// node --test desktop/tests/  (no dependencies)
// 0.1.2 in the whole window (launch-caps.test.cjs's fake DOM and bridge, plus a titlebar):
// the "Compress at" / "Summary size" boxes (O4), the send `limits`, the server's
// reply cap, and the context meter under the composer.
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
const INFO = { id: MODEL, template_opens_think: true, n_ctx: 8192, overflow_modes: ["compress", "drop"], backend: "cuda" };

function open(opts) {
  opts = opts || {};
  const w = boot(PRELUDE + APP);
  const win = w.doc.__win;
  const sends = [];
  const osaves = [];
  const script = (opts.script || []).slice();
  const reply = (args) => {
    const turn = script.length ? script.shift() : plain("answer");
    return turn(args, args.onDelta);
  };
  Object.assign(win.__over, {
    loaded_model_info: () => (opts.info === undefined ? INFO : opts.info),
    load_settings: () => (opts.saved === undefined ? S.defaultSettings() : opts.saved),
    save_settings: (args) => S.readSettings(wire(args.settings)),
    load_overflow_settings: () => (opts.overflow === undefined ? S.defaultOverflowSettings() : opts.overflow),
    save_overflow_settings: (args) => { osaves.push(wire(args.settings)); return S.readOverflowSettings(wire(args.settings)); },
    client_caps: () => ({ stream: opts.stream !== false, loaded_model: true }),
    chat_stream: (args) => { sends.push({ cmd: "chat_stream", options: wire(args.options), limits: wire(args.limits) }); return reply(args); },
    chat_complete: (args) => { sends.push({ cmd: "chat_complete", options: wire(args.options), limits: wire(args.limits) }); return reply(args); }
  });
  const doc = w.doc;
  return Object.assign(w, {
    win, sends, osaves,
    q: (sel) => doc.querySelector(sel),
    type(sel, v) { const box = doc.querySelector(sel); box.value = v; (box.listeners.input || []).forEach((fn) => fn({})); },
    async ready(p) { await settle(); w.load(p || WEIGHTS); await settle(60); }
  });
}

function plain(answer, extra) {
  return (args, ch) => {
    if (ch) ch.onmessage(answer);
    return Object.assign({ content: answer, model: MODEL, finish_reason: "stop" }, extra || {});
  };
}

function frac(w) { return w.q(".ctx-frac").textContent; }

test("pr3 window: defaults show Compress at 80% and Summary size 20% with token counts, and the new footnote", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  w.q(".opt-btn").click();
  assert.equal(w.q("#opt-trigger").value, "80");
  assert.equal(w.q("#opt-summary").value, "20");
  const pop = w.q(".opt-pop").textContent;
  assert.ok(pop.includes("Compress at% \u00b7 6,553 tokens"), pop);
  assert.ok(pop.includes("Summary size% \u00b7 1,638 tokens"), pop);
  assert.ok(pop.includes("Compress at: 50 to 90%. Summary: 5 to 30%."));
  assert.ok(pop.includes("If you skip compressing, Artificer drops the oldest messages instead."));
  assert.ok(!pop.includes("If compressing fails or you skip it"));
  assert.equal(w.q("#opt-conflict").hidden, true);
  assert.equal(w.q("#opt-trigger").className, "pct");
});

test("pr3 window: Drop relabels the trigger and turns the summary size off", { timeout: 40000 }, async () => {
  const w = open({ info: Object.assign({}, INFO, { backend: "cpu" }) });
  await w.ready();
  w.q(".opt-btn").click();
  const pop = w.q(".opt-pop").textContent;
  assert.ok(pop.includes("Drop at% \u00b7 6,553 tokens"), pop);
  assert.ok(pop.includes("Summary sizeCompress only"));
  assert.ok(pop.includes("Drop at: 50 to 90%."));
  assert.equal(w.q("#opt-summary").disabled, true);
  assert.ok(w.q("#opt-summary").closest(".field").classList.contains("is-off"));
});

test("pr3 window: a valid trigger saves and is sent as a share; a conflicting summary isn't saved", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  w.q(".opt-btn").click();
  w.type("#opt-trigger", "60");
  await settle();
  assert.deepEqual(w.osaves.at(-1), { compress_at: 60, summary_size: null });
  assert.equal(w.q("#opt-trigger").className, "pct is-custom");
  assert.ok(w.q(".opt-pop").textContent.includes("% \u00b7 4,915 tokens"));
  w.type("#opt-summary", "30");
  await settle();
  assert.equal(w.osaves.length, 1, "the conflicting pair is not saved");
  assert.equal(w.q("#opt-summary").getAttribute("aria-invalid"), "true");
  assert.equal(w.q("#opt-summary").getAttribute("aria-describedby"), "opt-conflict");
  assert.equal(w.q("#opt-conflict").hidden, false);
  assert.equal(w.q("#opt-conflict").textContent, "Not saved: a 30% summary needs Compress at 69% or higher.");
  // Out of range: marked, no line, no save.
  w.type("#opt-summary", "40");
  assert.equal(w.q("#opt-summary").getAttribute("aria-invalid"), "true");
  assert.equal(w.q("#opt-conflict").hidden, true);
  w.type("#opt-summary", "10");
  await settle();
  assert.equal(w.q("#opt-summary").getAttribute("aria-invalid"), null);
  assert.deepEqual(w.osaves.at(-1), { compress_at: 60, summary_size: 10 });
  w.send("hello");
  await settle(REPLY_MS);
  assert.deepEqual(w.sends[0].limits, { compress_at: 0.6, summary_target: 0.1 });
  assert.equal(w.sends[0].options.overflow, "compress");
});

test("pr3 window: Drop at on a 2k model is held to 87%", { timeout: 40000 }, async () => {
  const w = open({ info: Object.assign({}, INFO, { n_ctx: 2048, backend: "cpu" }) });
  await w.ready();
  w.q(".opt-btn").click();
  w.type("#opt-trigger", "90");
  await settle();
  assert.equal(w.osaves.length, 0);
  assert.equal(w.q("#opt-conflict").textContent, "Not saved: on this model, Drop at can be 87% at most.");
  w.type("#opt-trigger", "87");
  await settle();
  assert.deepEqual(w.osaves.at(-1), { compress_at: 87, summary_size: null });
  assert.equal(w.q("#opt-conflict").hidden, true);
});

test("pr3 window: saved percentages load, are sent, and Reset to defaults clears them", { timeout: 40000 }, async () => {
  const w = open({ overflow: { compress_at: 70, summary_size: 10 } });
  await w.ready();
  w.q(".opt-btn").click();
  assert.equal(w.q("#opt-trigger").value, "70");
  assert.equal(w.q("#opt-summary").value, "10");
  assert.equal(w.q("#opt-summary").className, "pct is-custom");
  w.send("hi");
  await settle(REPLY_MS);
  assert.deepEqual(w.sends[0].limits, { compress_at: 0.7, summary_target: 0.1 });
  w.q(".reset").click();
  await settle();
  assert.deepEqual(w.osaves.at(-1), { compress_at: null, summary_size: null });
  assert.equal(w.q("#opt-trigger").value, "80");
});

test("pr3 window: the server's max_reply_tokens caps the reply and is passed to the bridge", { timeout: 40000 }, async () => {
  const saved = Object.assign(S.defaultSettings(), { max_tokens: 6000 });
  const w = open({ saved, info: Object.assign({}, INFO, { n_ctx: 32768, max_reply_tokens: 2048 }) });
  await w.ready();
  w.q(".opt-btn").click();
  assert.ok(w.q(".opt-pop").textContent.includes("Limited to 2,048 for this model."));
  w.send("hi");
  await settle(REPLY_MS);
  assert.equal(w.sends[0].options.max_tokens, 2048);
  assert.deepEqual(w.sends[0].limits, { max_reply_tokens: 2048 });
});

test("pr3 window: the meter sits in a strip with the key hint and starts at 0 on a model load", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  const strip = w.q(".ctx-strip");
  assert.ok(strip, "strip");
  assert.ok(strip.querySelector(".ctx-meter"));
  assert.ok(strip.querySelector(".kbd-hint"));
  const m = w.q(".ctx-meter");
  assert.equal(m.hidden, false);
  assert.equal(m.getAttribute("role"), "meter");
  assert.equal(m.getAttribute("aria-valuemax"), "8192");
  assert.equal(m.getAttribute("aria-valuenow"), "0");
  assert.equal(frac(w), "0 / 8.2k");
  assert.equal(m.getAttribute("title"), "0 of 8,192 tokens in context. Compress starts at 6,553.");
  assert.equal(m.getAttribute("aria-valuetext"), m.getAttribute("title"));
  assert.equal(w.q(".ctx-word").hidden, true);
});

test("pr3 window: the meter follows total_tokens: near, compressed (with the cut line), then dropped", { timeout: 40000 }, async () => {
  const compressedTurn = async (args, ch) => {
    ch.onmessage({ artificer_status: { phase: "writing", elapsed_ms: 10, tokens: 1, budget: 1000 } });
    await settle(20);
    const c = { replaced_messages: 2, summary: "s", kept_messages: 1 };
    ch.onmessage({ artificer_compressed: c });
    ch.onmessage("ok");
    return { content: "ok", model: MODEL, finish_reason: "stop", compressed: c, total_tokens: 3000, summary_cut: true };
  };
  const w = open({
    script: [
      plain("a", { total_tokens: 6000 }),
      compressedTurn,
      plain("c", { total_tokens: 3100 }),
      plain("d", { total_tokens: 2000, trimmed_messages: 2 })
    ]
  });
  await w.ready();
  const m = w.q(".ctx-meter");
  w.send("one");
  await settle(REPLY_MS);
  assert.equal(frac(w), "6k / 8.2k");
  assert.ok(m.classList.contains("is-near"));
  assert.equal(w.q(".ctx-word").textContent, "\u00b7 compress soon");
  assert.equal(w.q(".ctx-fill").getAttribute("style"), "--u: 73.24%");
  assert.equal(w.q(".ctx-tick").getAttribute("style"), "--t: 79.99%");
  w.send("two");
  await settle(REPLY_MS);
  assert.equal(frac(w), "3k / 8.2k");
  assert.equal(m.classList.contains("is-near"), false);
  assert.equal(w.q(".ctx-word").textContent, "\u00b7 compressed");
  assert.equal(m.getAttribute("title"), "3,000 of 8,192 tokens in context. Compress starts at 6,553. Summary shortened to fit.");
  w.send("three");
  await settle(REPLY_MS);
  assert.equal(w.q(".ctx-word").hidden, true, "the word stays only until the next send");
  w.send("four");
  await settle(REPLY_MS);
  assert.equal(w.q(".ctx-word").textContent, "\u00b7 oldest dropped");
  assert.equal(m.getAttribute("aria-valuenow"), "2000");
});

test("pr3 window: the tick follows the server's compress_at_tokens and the user's trigger", { timeout: 40000 }, async () => {
  const w = open({ info: Object.assign({}, INFO, { compress_at: 0.75, compress_at_tokens: 6144 }) });
  await w.ready();
  const m = w.q(".ctx-meter");
  assert.equal(m.getAttribute("title"), "0 of 8,192 tokens in context. Compress starts at 6,144.");
  w.q(".opt-btn").click();
  assert.equal(w.q("#opt-trigger").value, "75");
  w.type("#opt-trigger", "70");
  await settle();
  assert.equal(m.getAttribute("title"), "0 of 8,192 tokens in context. Compress starts at 5,734.");
});

test("pr3 window (O2): at n_ctx 4095 Compress is off with the note and Drop is in force; at 4096 it is on", { timeout: 40000 }, async () => {
  const compressRadio = (w) => w.doc.querySelectorAll("[data-overflow]").filter((n) => n.getAttribute("data-overflow") === "compress")[0];
  const dropRadio = (w) => w.doc.querySelectorAll("[data-overflow]").filter((n) => n.getAttribute("data-overflow") === "drop")[0];
  const w = open({ info: Object.assign({}, INFO, { n_ctx: 4095 }) }); // CUDA: Compress is the default
  await w.ready();
  w.q(".opt-btn").click();
  const c = compressRadio(w);
  assert.equal(c.getAttribute("aria-disabled"), "true");
  assert.equal(c.getAttribute("aria-checked"), "false");
  assert.equal(dropRadio(w).getAttribute("aria-checked"), "true");
  assert.equal(c.getAttribute("aria-describedby"), "opt-compress-note");
  const note = w.q("#opt-compress-note");
  assert.equal(note.hidden, false);
  assert.equal(note.textContent, "Compress needs a context of at least 4,096 tokens.");
  // The label, the off summary row and the range line follow Drop.
  const pop = w.q(".opt-pop").textContent;
  assert.ok(pop.includes("Drop at") && pop.includes("Compress only") && pop.includes("Drop at: 50 to 90%."));
  assert.equal(w.q("#opt-summary").disabled, true);
  // Clicking the disabled radio does nothing.
  c.click();
  await settle();
  assert.equal(dropRadio(w).getAttribute("aria-checked"), "true");
  w.send("hi");
  await settle(REPLY_MS);
  assert.equal(w.sends[0].options.overflow, "drop");
  assert.equal("summary_target" in w.sends[0].limits, false);

  const w2 = open({ info: Object.assign({}, INFO, { n_ctx: 4096 }) });
  await w2.ready();
  w2.q(".opt-btn").click();
  const c2 = compressRadio(w2);
  assert.equal(c2.getAttribute("aria-disabled"), null);
  assert.equal(c2.getAttribute("aria-describedby"), null);
  assert.equal(c2.getAttribute("aria-checked"), "true");
  assert.equal(w2.q("#opt-compress-note").hidden, true);
  assert.equal(w2.q("#opt-summary").disabled, false);
  w2.send("hi");
  await settle(REPLY_MS);
  assert.equal(w2.sends[0].options.overflow, "compress");
});

test("pr3 window (O3): the token count beside a box follows the number typed in it, even while 'Not saved:' shows", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  w.q(".opt-btn").click();
  const unit = (id) => w.q(id).closest(".field").querySelector("span").textContent;
  assert.equal(unit("#opt-summary"), "% \u00b7 1,638 tokens");
  w.type("#opt-trigger", "60");
  await settle();
  assert.equal(unit("#opt-trigger"), "% \u00b7 4,915 tokens");
  w.type("#opt-summary", "30"); // conflicts with 60: not saved
  await settle();
  assert.equal(w.osaves.length, 1);
  assert.equal(w.q("#opt-conflict").hidden, false);
  assert.equal(unit("#opt-summary"), "% \u00b7 2,458 tokens", "the typed 30%, not the saved 20%");
  assert.equal(unit("#opt-trigger"), "% \u00b7 4,915 tokens");
  // A value out of range isn't a number to count: the count stays on the value in force.
  w.type("#opt-summary", "40");
  assert.equal(unit("#opt-summary"), "% \u00b7 1,638 tokens");
  // Editing it to fit counts and saves.
  w.type("#opt-summary", "10");
  await settle();
  assert.equal(unit("#opt-summary"), "% \u00b7 819 tokens");
  // A conflicting trigger counts too (Drop at on a 2k model, 90% is held to 87%).
  const w2 = open({ info: Object.assign({}, INFO, { n_ctx: 2048, backend: "cpu" }) });
  await w2.ready();
  w2.q(".opt-btn").click();
  w2.type("#opt-trigger", "90");
  assert.equal(w2.q("#opt-trigger").closest(".field").querySelector("span").textContent, "% \u00b7 1,843 tokens");
  assert.equal(w2.q("#opt-conflict").hidden, false);
});

test("pr3 window (F3, F7): aria-valuetext and title say 'Compressing.' mid-compress and aria-label stays Context (the unknown-count text is in the state tests)", { timeout: 40000 }, async () => {
  let release;
  const gate = new Promise((r) => { release = r; });
  const turn = async (args, ch) => {
    ch.onmessage({ artificer_status: { phase: "writing", elapsed_ms: 10, tokens: 1, budget: 1000 } });
    await gate;
    ch.onmessage("ok");
    return { content: "ok", model: MODEL, finish_reason: "stop" }; // no total_tokens: the count stays as it was
  };
  const w = open({ script: [turn] });
  await w.ready();
  const m = w.q(".ctx-meter");
  assert.equal(m.getAttribute("aria-label"), "Context");
  w.send("hello");
  await settle(300);
  assert.equal(m.getAttribute("aria-valuetext"), "0 of 8,192 tokens in context. Compress starts at 6,553. Compressing.");
  assert.equal(m.getAttribute("title"), m.getAttribute("aria-valuetext"));
  assert.ok(m.classList.contains("is-busy"));
  release();
  await settle(REPLY_MS);
  assert.ok(!m.getAttribute("aria-valuetext").includes("Compressing."));
  assert.equal(m.getAttribute("aria-label"), "Context");
});
