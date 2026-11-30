// node --test desktop/tests/  (no dependencies)
// 0.1.2, design call 3: the Summary budget box is gone; a budget saved by 0.1.1 moves once into
// "Summary size" = clamp(round(100 * budget / n_ctx), 5, 30) once, at the first model load where n_ctx
// is known; the move is recorded in overflow-settings.json (budget_migrated) and the old key stays in
// settings.json, so a downgrade is safe.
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

/* opts: budget (saved summary_budget), overflow (saved pair), info (mutable), failOverflowSave. */
function open(opts) {
  opts = opts || {};
  const w = boot(PRELUDE + APP);
  const win = w.doc.__win;
  const st = {
    settings: Object.assign(S.defaultSettings(), { summary_budget: opts.budget === undefined ? null : opts.budget }),
    overflow: opts.overflow || { compress_at: null, summary_size: null },
    settingsSaves: [],
    overflowSaves: [],
    sends: []
  };
  Object.assign(win.__over, {
    loaded_model_info: () => (opts.info === undefined ? INFO : opts.info),
    load_settings: () => st.settings,
    save_settings: (args) => { st.settings = S.readSettings(wire(args.settings)); st.settingsSaves.push(st.settings); return st.settings; },
    load_overflow_settings: () => st.overflow,
    save_overflow_settings: (args) => {
      if (opts.failOverflowSave) throw new Error("disk full");
      st.overflow = S.readOverflowSettings(wire(args.settings));
      st.overflowSaves.push(st.overflow);
      return st.overflow;
    },
    chat_stream: (args) => {
      st.sends.push({ options: wire(args.options), limits: wire(args.limits) });
      args.onDelta.onmessage("answer");
      return { content: "answer", model: MODEL, finish_reason: "stop" };
    }
  });
  return Object.assign(w, st, {
    st,
    opts,
    q: (sel) => w.doc.querySelector(sel),
    async ready() { await settle(); w.load(WEIGHTS); await settle(120); }
  });
}

test("pr3 migration: the clamp, at both ends and in between", () => {
  assert.equal(S.migrateSummarySize(128, 8192), 5); // 1.6% -> 5
  assert.equal(S.migrateSummarySize(6000, 8192), 30); // 73% -> 30
  assert.equal(S.migrateSummarySize(1000, 8192), 12); // 12.2% -> 12
  assert.equal(S.migrateSummarySize(1638, 8192), 20);
  assert.equal(S.migrateSummarySize(410, 8192), 5); // 5.0% exactly the low end
  assert.equal(S.migrateSummarySize(2458, 8192), 30); // 30.0% exactly the high end
  assert.equal(S.migrateSummarySize(1500, 512), 30);
  assert.equal(S.migrateSummarySize(1000, null), null);
  assert.equal(S.migrateSummarySize(0, 8192), null);
});

test("pr3 migration: a saved budget lands in overflow-settings.json, is recorded, and settings.json keeps the old key", { timeout: 40000 }, async () => {
  for (const [budget, want] of [[128, 5], [1000, 12], [6000, 30]]) {
    const w = open({ budget });
    await w.ready();
    assert.deepEqual(w.st.overflowSaves.at(-1), { compress_at: null, summary_size: want, budget_migrated: true }, String(budget));
    assert.equal(w.st.settings.summary_budget, budget, String(budget));
    assert.equal(w.st.settingsSaves.length, 0);
    w.q(".opt-btn").click();
    assert.equal(w.q("#opt-summary").value, String(want));
    w.send("hi");
    await settle(REPLY_MS);
    assert.equal("summary_budget" in w.st.sends[0].options, false);
    assert.equal(w.st.sends[0].limits.summary_target, want / 100);
  }
});

test("pr3 migration: with no n_ctx yet nothing moves; the budget waits for a model load and is not lost", { timeout: 40000 }, async () => {
  const w = open({ budget: 1000, info: { id: MODEL } }); // an older server: no n_ctx
  await w.ready();
  assert.equal(w.st.overflowSaves.length, 0);
  assert.equal(w.st.settingsSaves.length, 0);
  assert.equal(w.st.settings.summary_budget, 1000);
  // Other edits meanwhile keep the pending budget.
  w.q(".opt-btn").click();
  w.doc.querySelectorAll("[data-length]").filter((n) => n.getAttribute("data-length") === "long")[0].click();
  await settle();
  assert.equal(w.st.settings.summary_budget, 1000);
  // A model with a known context loads.
  w.opts.info = INFO;
  w.load(WEIGHTS);
  await settle(200);
  assert.deepEqual(w.st.overflowSaves.at(-1), { compress_at: null, summary_size: 12, budget_migrated: true });
  assert.equal(w.st.settings.summary_budget, 1000);
  assert.equal(w.st.settings.reply_length, "long");
});

test("pr3 migration: a Summary size the user already set wins; the move is still recorded", { timeout: 40000 }, async () => {
  const w = open({ budget: 6000, overflow: { compress_at: 70, summary_size: 10 } });
  await w.ready();
  assert.equal(w.st.overflowSaves.at(-1).summary_size, 10);
  assert.equal(w.st.overflowSaves.at(-1).compress_at, 70);
  assert.equal(w.st.overflowSaves.at(-1).budget_migrated, true);
});

test("pr3 migration: if the new value can't be saved, the old budget stays", { timeout: 40000 }, async () => {
  const w = open({ budget: 1000, failOverflowSave: true });
  await w.ready();
  assert.equal(w.st.settings.summary_budget, 1000);
  assert.equal(w.st.settingsSaves.length, 0);
  // A later model load tries again, and this time it saves.
  w.opts.failOverflowSave = false;
  w.load(WEIGHTS);
  await settle(200);
  assert.deepEqual(w.st.overflowSaves.at(-1), { compress_at: null, summary_size: 12, budget_migrated: true });
});

test("pr3 migration: once only: a recorded move isn't repeated, and Reset to defaults keeps the record", { timeout: 40000 }, async () => {
  // The old key is still in settings.json, the record says it moved, the user has since set 20.
  const w = open({ budget: 6000, overflow: { compress_at: null, summary_size: 20, budget_migrated: true } });
  await w.ready();
  assert.equal(w.st.overflowSaves.length, 0);
  assert.equal(w.q("#opt-summary") && w.q("#opt-summary").value, "20");
  w.q(".opt-btn").click();
  w.q(".reset").click();
  await settle();
  assert.deepEqual(w.st.overflowSaves.at(-1), { compress_at: null, summary_size: null, budget_migrated: true });
  // A later model load doesn't bring the old 6000 back (Reset cleared it from settings too).
  w.load(WEIGHTS);
  await settle(200);
  assert.equal(w.st.overflowSaves.length, 1);
  assert.equal(w.st.overflowSaves.at(-1).summary_size, null);
});

test("pr3 migration: no budget, nothing to do", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  assert.equal(w.st.overflowSaves.length, 0);
  assert.equal(w.st.settingsSaves.length, 0);
});
