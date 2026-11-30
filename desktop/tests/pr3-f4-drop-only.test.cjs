// node --test desktop/tests/*.test.cjs  (no dependencies)
// 0.1.2: the Options panel and the chat calls resolve the overflow mode the same
// way. A server that advertises only "drop" in overflow_modes gets Drop sent, so the radios show Drop
// and the saved pair is checked against Drop: a "Not used" line is never shown beside a compress_at
// that is sent, and a Compress-only summary_target is never sent under Drop. New tests only.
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
const info = (extra) => Object.assign({ id: MODEL, template_opens_think: true, overflow_modes: ["drop"], n_ctx: 8192, backend: "cuda" }, extra);

function open(opts) {
  const w = boot(PRELUDE + APP);
  const win = w.doc.__win;
  const st = { settings: S.defaultSettings(), overflow: opts.overflow, sends: [], info: opts.info };
  Object.assign(win.__over, {
    loaded_model_info: () => st.info,
    load_settings: () => st.settings,
    save_settings: (args) => { st.settings = S.readSettings(wire(args.settings)); return st.settings; },
    load_overflow_settings: () => st.overflow,
    save_overflow_settings: (args) => { st.overflow = S.readOverflowSettings(wire(args.settings)); return st.overflow; },
    chat_stream: (args) => {
      st.sends.push({ options: wire(args.options), limits: wire(args.limits) });
      args.onDelta.onmessage("answer");
      return { content: "answer", model: MODEL, finish_reason: "stop" };
    }
  });
  const q = (sel) => w.doc.querySelector(sel);
  return Object.assign(w, {
    st, q,
    radio: (m) => w.doc.querySelectorAll("[data-overflow]").filter((n) => n.getAttribute("data-overflow") === m)[0],
    line: () => (q("#opt-conflict").hidden ? null : q("#opt-conflict").textContent),
    async ready() { await settle(); w.load(WEIGHTS); await settle(120); },
    async turn(text) { w.send(text); await settle(REPLY_MS); return st.sends[st.sends.length - 1]; }
  });
}

test("pr3 F4: shownOverflow follows what resolveOverflow sends, and is unchanged without overflow_modes", () => {
  // Drop-only server: the panel shows Drop whatever the choice.
  assert.equal(S.shownOverflow("compress", "cuda", 8192, ["drop"]), "drop");
  assert.equal(S.shownOverflow("auto", "cuda", 8192, ["drop"]), "drop");
  assert.equal(S.shownOverflow("drop", "cpu", 8192, ["drop"]), "drop");
  // Compress-only server: Compress is shown, and Drop wanted has nothing to fall back to.
  assert.equal(S.shownOverflow("compress", "cuda", 8192, ["compress"]), "compress");
  assert.equal(S.resolveOverflow("drop", "cpu", ["compress"], 8192), null);
  assert.equal(S.shownOverflow("drop", "cpu", 8192, ["compress"]), "drop", "nothing is sent, so the choice is shown");
  // A full server, and no overflow_modes at all (the 3-argument form): as before.
  assert.equal(S.shownOverflow("compress", "cuda", 8192, ["compress", "drop", "error"]), "compress");
  assert.equal(S.shownOverflow("compress", "cuda", 8192, null), "compress");
  assert.equal(S.shownOverflow("compress", "cuda", 8192, []), "compress");
  assert.equal(S.shownOverflow("compress", "cuda", 4095, ["compress", "drop"]), "drop");
  assert.equal(S.shownOverflow("compress", "cuda", 8192), "compress");
});

test("pr3 F4: whenever a mode is sent, the panel shows that mode; a flagged pair sends neither compress_at nor summary_target", () => {
  const settings = ["auto", "compress", "drop"];
  const backends = ["cuda", "cpu", null];
  const modeSets = [null, [], ["drop"], ["compress"], ["compress", "drop"], ["compress", "drop", "error"], ["error"]];
  const ctxs = [0, 2048, 4095, 4096, 8192, 32768];
  const pairs = [[null, null], [50, null], [60, 30], [69, 30], [80, 20], [90, 20], [90, 5], [20, 30]];
  let cases = 0;
  for (const set of settings) for (const be of backends) for (const modes of modeSets) for (const n of ctxs) {
    const sent = S.resolveOverflow(set, be, modes, n);
    const shown = S.shownOverflow(set, be, n, modes);
    if (sent) assert.equal(shown, sent, [set, be, modes, n].join(" "));
    for (const [ca, ss] of pairs) {
      const ov = { compress_at: ca, summary_size: ss };
      const lim = S.sendLimits(ov, { nCtx: n, backend: be, modes }, sent);
      const eff = S.effectivePct(S.readOverflowSettings(ov), { nCtx: n });
      const flagged = n && S.notUsedConflict(eff.trigger, eff.summary, n, shown);
      if (sent && flagged) {
        assert.equal("compress_at" in lim, false, "flagged but sent: " + JSON.stringify([set, be, modes, n, ca, ss]));
        assert.equal("summary_target" in lim, false);
      }
      if (shown !== "compress") assert.equal("summary_target" in lim, false, "summary_target only under Compress");
      cases++;
    }
  }
  assert.ok(cases > 3000);
});

test("pr3 F4: a drop-only server on a GPU model shows Drop, checks the saved pair against Drop, and sends Drop's limits", { timeout: 60000 }, async () => {
  const w = open({ info: info(), overflow: { compress_at: 60, summary_size: 30 } });
  await w.ready();
  w.q(".opt-btn").click();
  assert.equal(w.radio("drop").getAttribute("aria-checked"), "true");
  assert.equal(w.radio("compress").getAttribute("aria-checked"), "false");
  assert.equal(w.line(), null, "60 / 30 is fine under Drop, so no 'Not used' line");
  const sent = await w.turn("one");
  assert.equal(sent.options.overflow, "drop");
  assert.deepEqual(sent.limits, { compress_at: 0.6 }, "Drop's trigger only; the Compress summary size is not sent");
  assert.deepEqual(w.st.overflow, { compress_at: 60, summary_size: 30 }, "the saved pair is untouched");
});

test("pr3 F4: a drop-only server with a saved Drop trigger the model can't take shows 'Not used' and sends no compress_at", { timeout: 60000 }, async () => {
  const w = open({ info: info({ n_ctx: 2048 }), overflow: { compress_at: 90, summary_size: 30 } });
  await w.ready();
  w.q(".opt-btn").click();
  assert.equal(w.radio("drop").getAttribute("aria-checked"), "true");
  assert.equal(w.line(), "Not used with this model: Drop at can be 87% at most.");
  const sent = await w.turn("one");
  assert.equal(sent.options.overflow, "drop");
  assert.equal("compress_at" in sent.limits, false);
  assert.equal("summary_target" in sent.limits, false);
  assert.deepEqual(w.st.overflow, { compress_at: 90, summary_size: 30 });
});

test("pr3 F4: a server that advertises Compress too is unchanged: the same pair is flagged under Compress and not sent", { timeout: 60000 }, async () => {
  const w = open({ info: info({ overflow_modes: ["compress", "drop"] }), overflow: { compress_at: 60, summary_size: 30 } });
  await w.ready();
  w.q(".opt-btn").click();
  assert.equal(w.radio("compress").getAttribute("aria-checked"), "true");
  assert.equal(w.line(), "Not used with this model: a 30% summary needs Compress at 69% or higher.");
  const sent = await w.turn("one");
  assert.equal(sent.options.overflow, "compress");
  assert.equal("compress_at" in sent.limits, false);
  assert.equal("summary_target" in sent.limits, false);
});
