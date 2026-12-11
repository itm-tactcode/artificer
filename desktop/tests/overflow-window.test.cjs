// node --test desktop/tests/  (no dependencies)
// 0.1.1 in the whole window (launch-caps.test.cjs's fake DOM and bridge, plus a titlebar and
// the 0.1.1 commands): Options and what each send carries, Enter to send, the compressing row
// and SKIP, the summary cache (r6 §6, §11.1), dividers, fallback notes, and the real reset.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { boot, settle, REPLY_MS, MODEL, WEIGHTS } = require("./launch-caps.test.cjs");

const APP = fs.readFileSync(path.join(__dirname, "..", "dist", "app.js"), "utf8");
const S = require("../dist/app-state.js");

/* Runs before app.js in the window: adds the titlebar the menu goes in, and routes invoke
   through window.__over (filled by the test right after boot, before any reply settles). */
const PRELUDE = `
(function () {
  var tb = document.createElement("header");
  tb.className = "titlebar";
  document.body.insertBefore(tb, document.body.firstChild);
  document.__win = window;
  window.__over = {};
  window.__log = [];
  var base = window.__TAURI__.core.invoke;
  window.__TAURI__.core.invoke = function (cmd, args) {
    return Promise.resolve().then(function () {
      window.__log.push(cmd);
      var f = window.__over[cmd];
      return f ? f(args || {}, base) : base(cmd, args);
    });
  };
})();
`;

const wire = (v) => JSON.parse(JSON.stringify(v));
const INFO_CUDA = { id: MODEL, template_opens_think: true, n_ctx: 8192, overflow_modes: ["compress", "drop"], backend: "cuda" };
const INFO_CPU = Object.assign({}, INFO_CUDA, { backend: "cpu" });

/* A window with the 0.1.1 commands. `opts.info` is loaded_model_info, `opts.saved` what
   load_settings returns, `opts.script` the chat_stream / chat_complete turns (oldest first;
   each gets (args, channel) and returns the turn or a Promise of it). */
function open(opts) {
  opts = opts || {};
  const w = boot(PRELUDE + APP);
  const win = w.doc.__win;
  const sends = [];
  const saves = [];
  let skips = 0;
  let stops = 0;
  const script = (opts.script || []).slice();
  const stateHooks = { onSkip: null, onStop: null };
  const reply = (args) => {
    const turn = script.length ? script.shift() : plain("answer");
    return turn(args, args.onDelta);
  };
  Object.assign(win.__over, {
    loaded_model_info: () => opts.info === undefined ? INFO_CUDA : opts.info,
    load_settings: () => (opts.saved === undefined ? S.defaultSettings() : opts.saved),
    save_settings: (args) => { saves.push(wire(args.settings)); return S.readSettings(wire(args.settings)); },
    skip_compress: () => { skips++; if (stateHooks.onSkip) stateHooks.onSkip(); return true; },
    stop_stream: () => { stops++; if (stateHooks.onStop) stateHooks.onStop(); return { requested: true, server_ack: true, dropped: false }; },
    client_caps: () => ({ stream: opts.stream !== false, loaded_model: true }),
    chat_stream: (args) => { sends.push({ cmd: "chat_stream", args: wire({ messages: args.messages, options: args.options }) }); return reply(args); },
    chat_complete: (args) => { sends.push({ cmd: "chat_complete", args: wire(args) }); return reply(args); }
  });
  const doc = w.doc;
  return Object.assign(w, {
    win, sends, saves, script, hooks: stateHooks,
    skips: () => skips, stops: () => stops,
    textarea: () => doc.querySelector("textarea"),
    sendBtn: () => doc.querySelector(".composer-send"),
    pop: () => doc.querySelector(".opt-pop"),
    key(o) { (doc.querySelector("textarea").listeners.keydown || []).forEach((fn) => fn(Object.assign({ key: "Enter", preventDefault() {} }, o))); },
    at: (name, value, inner) => {
      const hit = doc.querySelectorAll("[" + name + "]").filter((n) => n.getAttribute(name) === value)[0] || null;
      return hit && inner ? hit.querySelector(inner) : hit;
    },
    texts: (sel) => doc.querySelectorAll(sel).map((n) => n.textContent),
    async ready(p) { await settle(); w.load(p || WEIGHTS); await settle(60); }
  });
}

/* Turn makers for the script. */
function plain(answer, extra) {
  return (args, ch) => {
    if (ch) ch.onmessage(answer);
    return Object.assign({ content: answer, model: MODEL, finish_reason: "stop" }, extra || {});
  };
}
const COMPRESSED = (n, kept, summary) => ({ replaced_messages: n - kept, summary: summary, kept_messages: kept });

/* Compress on the stream: status (reading, then writing), the early compressed chunk, then
   the reply. `gate` (optional) is awaited between writing and the compressed chunk. */
function compressing(summary, kept, answer, gate) {
  return async (args, ch) => {
    const n = args.messages.length;
    ch.onmessage({ artificer_status: { phase: "reading", elapsed_ms: 0, read: 40, input_tokens: 6000, tokens: 0, budget: 0 } });
    await settle(30);
    ch.onmessage({ artificer_status: { phase: "writing", elapsed_ms: 2000, tokens: 12, budget: 1229 } });
    if (gate) await gate();
    await settle(30);
    const c = COMPRESSED(n, kept, summary);
    ch.onmessage({ artificer_compressed: c });
    ch.onmessage(answer);
    return { content: answer, model: MODEL, finish_reason: "stop", compressed: c };
  };
}

async function chat(w, turns) {
  for (const t of turns) {
    w.send(t);
    await settle(REPLY_MS);
  }
}

test("Options: the menu is in the titlebar, Medium is default, and each send carries overflow and max_tokens", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  const btn = w.doc.querySelector(".titlebar").querySelector(".opt-btn");
  assert.ok(btn, "Options button");
  assert.equal(w.pop().hidden, true);
  btn.click();
  assert.equal(w.pop().hidden, false);
  assert.equal(btn.getAttribute("aria-expanded"), "true");
  assert.equal(w.at("data-length", "medium").getAttribute("aria-checked"), "true");
  assert.equal(w.doc.querySelector("#opt-max-tokens").value, "2048"); // 8k, thinking
  assert.ok(w.pop().textContent.includes("This model (8k, thinking): 512 / 2,048 / 4,096 tokens."));
  assert.equal(w.at("data-overflow", "compress").getAttribute("aria-checked"), "true");
  assert.equal(w.at("data-overflow", "compress", ".def").hidden, false);
  assert.equal(w.at("data-overflow", "drop", ".def").hidden, true);
  (w.pop().listeners.keydown || []).forEach((fn) => fn({ key: "Escape", preventDefault() {} }));
  assert.equal(w.pop().hidden, true);
  await chat(w, ["hi"]);
  assert.deepEqual(w.sends[0].args.options, { overflow: "compress", max_tokens: 2048 });
  assert.equal(w.textarea().placeholder, "Message Artificer");
});

test("Options: CPU defaults to Drop; an explicit Compress sticks and survives a reload", { timeout: 40000 }, async () => {
  const w = open({ info: INFO_CPU });
  await w.ready();
  await chat(w, ["hi"]);
  assert.equal(w.sends[0].args.options.overflow, "drop");
  w.at("data-overflow", "compress").click();
  await settle();
  assert.equal(w.saves[w.saves.length - 1].overflow, "compress");
  await chat(w, ["again"]);
  assert.equal(w.sends[1].args.options.overflow, "compress");
  // Restart with what was saved, on a CPU model: still Compress.
  const w2 = open({ info: INFO_CPU, saved: w.saves[w.saves.length - 1] });
  await w2.ready();
  await chat(w2, ["hello"]);
  assert.equal(w2.sends[0].args.options.overflow, "compress");
  assert.equal(w2.at("data-overflow", "compress").getAttribute("aria-checked"), "true");
  assert.equal(w2.at("data-overflow", "drop", ".def").hidden, false); // CPU default chip
});

test("Options: presets, the manual box bounds, and Reset to defaults bringing back Medium and auto", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  w.at("data-length", "long").click();
  await settle();
  assert.equal(w.saves[w.saves.length - 1].reply_length, "long");
  const input = w.doc.querySelector("#opt-max-tokens");
  const type = (v) => { input.value = v; (input.listeners.input || []).forEach((fn) => fn({})); };
  type("15");
  assert.equal(input.getAttribute("aria-invalid"), "true");
  type("4097"); // n_ctx / 2 + 1
  assert.equal(input.getAttribute("aria-invalid"), "true");
  const before = w.saves.length;
  assert.equal(w.saves.length, before);
  type("4096");
  await settle();
  assert.equal(input.getAttribute("aria-invalid"), null);
  assert.equal(w.saves[w.saves.length - 1].max_tokens, 4096);
  type("300");
  await settle();
  assert.equal(w.at("data-length", "long").getAttribute("aria-checked"), "false"); // custom
  await chat(w, ["hi"]);
  assert.equal(w.sends[0].args.options.max_tokens, 300);
  w.at("data-overflow", "drop").click();
  w.doc.querySelector(".reset").click();
  await settle();
  assert.deepEqual(w.saves[w.saves.length - 1], S.defaultSettings());
  assert.equal(w.at("data-length", "medium").getAttribute("aria-checked"), "true");
  await chat(w, ["again"]);
  assert.deepEqual(w.sends[1].args.options, { overflow: "compress", max_tokens: 2048 });
});

test("Options: a saved max over this model's n_ctx / 2 stays in the box, is limited per send, and survives", { timeout: 40000 }, async () => {
  const saved = Object.assign(S.defaultSettings(), { max_tokens: 3000 });
  const w = open({ saved: saved, info: Object.assign({}, INFO_CUDA, { n_ctx: 4096 }) });
  await w.ready();
  const input = w.doc.querySelector("#opt-max-tokens");
  assert.equal(input.value, "3000");
  const limit = w.doc.querySelector(".opt-limit");
  assert.equal(limit.hidden, false);
  assert.equal(limit.textContent, "Limited to 2,048 for this model.");
  await chat(w, ["hi"]);
  assert.equal(w.sends[0].args.options.max_tokens, 2048);
  assert.ok(w.saves.every((s) => s.max_tokens === 3000), "the saved value is never overwritten");
  // A bigger model: the saved value is back, no limit line.
  const w2 = open({ saved: saved });
  await w2.ready();
  assert.equal(w2.doc.querySelector(".opt-limit").hidden, true);
  await chat(w2, ["hi"]);
  assert.equal(w2.sends[0].args.options.max_tokens, 3000);
});

test("Options: a server before 0.1.1 (no overflow_modes, no n_ctx) gets no new fields", { timeout: 40000 }, async () => {
  const w = open({ info: { id: MODEL, template_opens_think: true } });
  await w.ready();
  await chat(w, ["hi"]);
  assert.deepEqual(w.sends[0].args.options, {});
});

test("Enter to send: Enter sends, Shift+Enter doesn't; off, Ctrl+Enter sends and the hint shows; one send, one reply", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  const hint = w.doc.querySelector(".kbd-hint");
  assert.equal(hint.hidden, true);
  w.textarea().value = "line";
  w.key({ shiftKey: true });
  await settle(120);
  assert.equal(w.sends.length, 0);
  w.key({});
  w.key({}); // while busy: ignored, never a Stop
  w.sendBtn().click(); // a click while streaming is a Stop; make sure Enter didn't also send twice
  await settle(REPLY_MS);
  assert.equal(w.sends.length, 1);
  assert.equal(w.doc.querySelectorAll(".turn-assistant").length, 1);
  w.doc.querySelector(".switch").click();
  await settle();
  assert.equal(w.saves[w.saves.length - 1].enter_to_send, false);
  assert.equal(hint.hidden, false);
  assert.ok(hint.textContent.includes("Ctrl+Enter to send"));
  w.textarea().value = "two";
  w.key({});
  await settle(120);
  assert.equal(w.sends.length, 1);
  w.key({ ctrlKey: true });
  await settle(REPLY_MS);
  assert.equal(w.sends.length, 2);
  assert.equal(w.sends[1].args.messages[w.sends[1].args.messages.length - 1].content, "two");
});

test("Compress: the row and SKIP while summarizing, the divider, and the cache on the next send with no second compress", { timeout: 40000 }, async () => {
  let release;
  const gate = () => new Promise((r) => { release = r; });
  const w = open({ script: [plain("a1"), plain("a2"), compressing("SUMMARY-1", 2, "a3", gate), plain("a4")] });
  await w.ready();
  await chat(w, ["u1", "u2"]);
  w.send("u3");
  await settle(200);
  const row = w.doc.querySelector(".compress-row");
  assert.ok(row, "compress row");
  assert.equal(row.querySelector(".lbl").textContent, "Compressing conversation\u2026");
  assert.ok(row.querySelector(".time").textContent.includes("12 / 1,229 tokens"));
  assert.equal(w.doc.querySelector(".cpu-line"), null); // CUDA: no CPU line
  assert.equal(w.textarea().disabled, true);
  assert.ok(w.sendBtn().classList.contains("stop"));
  assert.equal(w.sendBtn().getAttribute("aria-label"), S.SKIP_LABEL);
  assert.equal(w.sendBtn().textContent, "Skip");
  assert.equal(w.lastAssistant().hidden, true);
  release();
  await settle(REPLY_MS);
  assert.equal(w.doc.querySelector(".compress-row"), null);
  assert.equal(w.lastAssistant().hidden, false);
  assert.equal(w.textarea().disabled, false);
  // sent [u1 a1 u2 a2 u3], kept 2 → the divider sits above a2; u1 a1 u2 dim.
  assert.deepEqual(w.texts(".trim-div"), [S.DIVIDER_SUMMARIZED]);
  const div = w.doc.querySelector(".trim-div");
  assert.ok(div.nextSibling.textContent.includes("a2"));
  assert.equal(w.doc.querySelectorAll(".turn.is-trimmed").length, 3);
  await chat(w, ["u4"]);
  const next = w.sends[3].args;
  assert.equal(next.options.history_summary, "SUMMARY-1");
  assert.deepEqual(next.messages.map((m) => m.content), ["a2", "u3", "a3", "u4"]);
  assert.equal(w.sends.filter((s) => !s.args.options.history_summary && s.args.messages.length >= 5).length, 1, "one compress");
});

test("Compress: SKIP sends skip_compress, shows Skipping…, and the reply's fallback note says it was skipped", { timeout: 40000 }, async () => {
  const w = open({ info: INFO_CPU, saved: Object.assign(S.defaultSettings(), { overflow: "compress" }) });
  w.script.push(plain("a1"), plain("a2"));
  w.script.push(async (args, ch) => {
    ch.onmessage({ artificer_status: { phase: "reading", elapsed_ms: 0 } });
    await Promise.race([new Promise((r) => { w.hooks.onSkip = r; }), settle(8000)]);
    ch.onmessage("a3");
    return { content: "a3", model: MODEL, finish_reason: "stop", trimmed_messages: 2, compress_fallback: "cancelled" };
  });
  await w.ready();
  await chat(w, ["u1", "u2"]);
  w.send("u3");
  await settle(200);
  assert.equal(w.doc.querySelector(".compress-row").querySelector(".lbl").textContent, "Reading conversation\u2026");
  assert.equal(w.doc.querySelector(".cpu-line").textContent, S.CPU_LINE);
  w.key({}); // Enter never skips
  assert.equal(w.skips(), 0);
  w.sendBtn().click();
  assert.equal(w.sendBtn().textContent, "Skipping\u2026");
  assert.equal(w.sendBtn().disabled, true);
  await settle(REPLY_MS);
  assert.equal(w.skips(), 1);
  assert.equal(w.stops(), 0, "Skip is not a Stop");
  // A muted system note on its own line just above the reply, not inside it.
  const note = w.doc.querySelector(".sys-note");
  assert.equal(note.textContent, "Compressing was skipped. Earlier messages are no longer sent to the model.");
  assert.equal(note.nextSibling, w.lastAssistant());
  assert.equal(w.lastAssistant().querySelector(".sys-note"), null);
  assert.ok(w.lastAssistant().textContent.includes("a3"));
  assert.deepEqual(w.texts(".trim-div"), [S.DIVIDER_TRIMMED]);
  await chat(w, ["u4"]);
  assert.deepEqual(w.sends[3].args.messages.map((m) => m.content), ["u2", "a2", "u3", "a3", "u4"]);
  assert.equal("history_summary" in w.sends[3].args.options, false);
});

test("Compress: a failed summary shows the couldn't-compress note", { timeout: 40000 }, async () => {
  const w = open({ script: [plain("a1", { trimmed_messages: 0 }), plain("a2", { trimmed_messages: 1, compress_fallback: "failed" })] });
  await w.ready();
  await chat(w, ["u1", "u2"]);
  assert.equal(w.doc.querySelector(".sys-note").textContent, "Couldn\u2019t compress, so the oldest messages were dropped instead.");
  assert.equal(w.doc.querySelector(".sys-note").nextSibling, w.lastAssistant());
});

test("Drop: never shows Compressing; the divider shows once and moves on a second trim (r5 11, 12)", { timeout: 40000 }, async () => {
  const w = open({ info: INFO_CPU, script: [plain("a1"), plain("a2"), plain("a3", { trimmed_messages: 2 }), plain("a4", { trimmed_messages: 2 })] });
  await w.ready();
  await chat(w, ["u1", "u2", "u3"]);
  assert.equal(w.sends[2].args.options.overflow, "drop");
  assert.deepEqual(w.texts(".trim-div"), [S.DIVIDER_TRIMMED]);
  await chat(w, ["u4"]);
  assert.deepEqual(w.sends[3].args.messages.map((m) => m.content), ["u2", "a2", "u3", "a3", "u4"]);
  assert.equal(w.doc.querySelectorAll(".trim-div").length, 1);
  assert.ok(w.doc.querySelector(".trim-div").nextSibling.textContent.includes("u3"));
  await chat(w, ["u5"]);
  assert.deepEqual(w.sends[4].args.messages.map((m) => m.content), ["u3", "a3", "u4", "a4", "u5"]);
  assert.ok(w.win.__log.indexOf("skip_compress") === -1);
  assert.equal(w.doc.querySelector(".compress-row"), null);
  assert.equal(w.doc.querySelector(".compress-note"), null);
});

test("Stop during the reply after the early summary keeps it (r6 §11.1, QA 19)", { timeout: 40000 }, async () => {
  const w = open();
  w.script.push(plain("a1"), plain("a2"));
  w.script.push(async (args, ch) => {
    const c = COMPRESSED(args.messages.length, 2, "EARLY");
    ch.onmessage({ artificer_status: { phase: "writing", elapsed_ms: 0, tokens: 5, budget: 100 } });
    ch.onmessage({ artificer_compressed: c });
    ch.onmessage("thought\n</think>\npartial");
    await Promise.race([new Promise((r) => { w.hooks.onStop = r; }), settle(8000)]);
    return { content: "thought\n</think>\npartial", model: MODEL, finish_reason: "user" }; // the final chunk never carried `compressed`
  });
  await w.ready();
  await chat(w, ["u1", "u2"]);
  w.send("u3");
  await settle(200);
  assert.equal(w.doc.querySelector(".compress-row"), null);
  w.sendBtn().click(); // Stop
  await settle(REPLY_MS);
  assert.equal(w.stops(), 1);
  await chat(w, ["u4"]);
  const next = w.sends[3].args;
  assert.equal(next.options.history_summary, "EARLY");
  // A Stop keeps the partial answer (historyFinish's Stop rule), after the summary's kept turns.
  assert.deepEqual(next.messages.map((m) => m.content), ["a2", "u3", "partial", "u4"]);
});

test("the cache is cleared on model load", { timeout: 40000 }, async () => {
  const w = open({ script: [plain("a1"), plain("a2"), compressing("S", 2, "a3")] });
  await w.ready();
  await chat(w, ["u1", "u2", "u3"]);
  w.load("/models/other-Q4_K_M.gguf");
  await settle(60);
  await chat(w, ["fresh"]);
  const last = w.sends[w.sends.length - 1].args;
  assert.deepEqual(last.messages, [{ role: "user", content: "fresh" }]);
  assert.equal("history_summary" in last.options, false);
  assert.equal(w.doc.querySelector(".trim-div"), null);
  assert.equal(w.doc.querySelectorAll(".is-trimmed").length, 0);
});

test("real reset (r5 13, 20): too long on its own clears the bubbles and the cache and refills the composer", { timeout: 40000 }, async () => {
  const tooLong = (args, ch) => ({ content: "", model: MODEL, finish_reason: "error", error: { message: "context length exceeded (9000 > 8192)" } });
  const w = open({ script: [plain("a1"), plain("a2"), compressing("S", 2, "a3"), tooLong] });
  await w.ready();
  await chat(w, ["u1", "u2", "u3", "huge"]);
  assert.equal(w.doc.querySelectorAll(".turn-user").length, 0);
  assert.equal(w.doc.querySelectorAll(".turn-assistant").length, 1);
  assert.ok(w.lastAssistant().textContent.includes(S.TOO_LONG_NOTICE));
  assert.equal(w.doc.querySelector(".trim-div"), null);
  assert.equal(w.textarea().value, "huge");
  await chat(w, ["short"]);
  const last = w.sends[w.sends.length - 1].args;
  assert.deepEqual(last.messages, [{ role: "user", content: "short" }]);
  assert.equal("history_summary" in last.options, false);
});

test("over a cap or a 413 (r5 22): the real reset on the stream path and the non-stream path", { timeout: 40000 }, async () => {
  const fail = (msg) => () => Promise.reject(msg);
  for (const msg of ["prompt too large (200001 chars > 200000)", "prompt too large: the request is over the server's size limit (HTTP 413)"]) {
    const w = open({ script: [plain("a1"), fail(msg)] });
    await w.ready();
    await chat(w, ["u1", "big"]);
    assert.equal(w.doc.querySelectorAll(".turn-user").length, 0, msg);
    assert.ok(w.lastAssistant().textContent.includes(S.TOO_LONG_NOTICE), msg);
    assert.equal(w.textarea().value, "big");
    const n = open({ stream: false, script: [plain("a1"), fail(msg)] });
    await n.ready();
    await chat(n, ["u1", "big"]);
    assert.equal(n.sends[1].cmd, "chat_complete");
    assert.equal(n.doc.querySelectorAll(".turn-user").length, 0, msg);
    assert.ok(n.lastAssistant().textContent.includes(S.TOO_LONG_NOTICE), msg);
    assert.equal(n.textarea().value, "big");
  }
});

test("non-stream path: options are sent and trimmed_messages / compressed apply to what was sent (r5 18)", { timeout: 40000 }, async () => {
  const w = open({ stream: false, script: [plain("a1"), plain("a2"), plain("a3", { trimmed_messages: 2 }), plain("a4", { compressed: { replaced_messages: 3, summary: "NS", kept_messages: 2 } }), plain("a5")] });
  await w.ready();
  await chat(w, ["u1", "u2", "u3"]);
  assert.equal(w.sends[0].cmd, "chat_complete");
  assert.deepEqual(w.sends[0].args.options, { overflow: "compress", max_tokens: 2048 });
  assert.deepEqual(w.texts(".trim-div"), [S.DIVIDER_TRIMMED]);
  await chat(w, ["u4"]);
  assert.deepEqual(w.sends[3].args.messages.map((m) => m.content), ["u2", "a2", "u3", "a3", "u4"]);
  assert.deepEqual(w.texts(".trim-div"), [S.DIVIDER_SUMMARIZED]);
  await chat(w, ["u5"]);
  assert.equal(w.sends[4].args.options.history_summary, "NS");
  assert.deepEqual(w.sends[4].args.messages.map((m) => m.content), ["a3", "u4", "a4", "u5"]);
  assert.equal(w.textarea().placeholder, "Message Artificer");
});

test("STOP while a reply streams is Art's amber button, and goes back to Send after", { timeout: 40000 }, async () => {
  let release;
  const gate = new Promise((r) => { release = r; });
  const w = open({
    script: [async (args, ch) => {
      ch.onmessage("part");
      await gate;
      return { content: "part", model: MODEL, finish_reason: "stop" };
    }]
  });
  await w.ready();
  const idle = w.sendBtn().textContent; // "Send" in index.html; the fake DOM's button is empty
  w.send("hi");
  await settle(200);
  assert.ok(w.sendBtn().classList.contains("stop"));
  assert.equal(w.sendBtn().getAttribute("aria-label"), "Stop generating");
  assert.equal(w.sendBtn().textContent, "Stop");
  assert.ok(w.sendBtn().querySelector(".sq"));
  release();
  await settle(REPLY_MS);
  assert.equal(w.sendBtn().classList.contains("stop"), false);
  assert.equal(w.sendBtn().getAttribute("aria-label"), null);
  assert.equal(w.sendBtn().textContent, idle);
});

test("Options: there is no summary budget box any more, and summary_budget is never sent", { timeout: 40000 }, async () => {
  const w = open();
  await w.ready();
  assert.equal(w.doc.querySelector("#opt-summary-budget"), null);
  assert.ok(w.doc.querySelector("#opt-summary"), "Summary size box");
  assert.equal(w.doc.querySelectorAll(".opt-limit").length, 1); // only the Max tokens line
  await chat(w, ["hi"]);
  assert.equal("summary_budget" in w.sends[0].args.options, false);
});

test("Options: a summary size is sent as summary_target with Compress only, checked 5 to 30%, persisted, and Reset clears it", { timeout: 40000 }, async () => {
  const w = open(); // 8k CUDA: Compress
  let kept = { compress_at: null, summary_size: null };
  Object.assign(w.win.__over, {
    load_overflow_settings: () => kept,
    save_overflow_settings: (args) => { kept = wire(args.settings); return kept; },
    chat_stream: (args) => { w.sends.push({ cmd: "chat_stream", args: wire({ messages: args.messages, options: args.options, limits: args.limits }) }); return plain("answer")(args, args.onDelta); }
  });
  await w.ready();
  const box = w.doc.querySelector("#opt-summary");
  const type = (v) => { box.value = v; (box.listeners.input || []).forEach((fn) => fn({})); };
  type("4");
  assert.equal(box.getAttribute("aria-invalid"), "true");
  type("31");
  assert.equal(box.getAttribute("aria-invalid"), "true");
  type("15");
  await settle();
  assert.equal(box.getAttribute("aria-invalid"), null);
  assert.equal(kept.summary_size, 15);
  await chat(w, ["hi"]);
  assert.equal(w.sends[0].args.limits.summary_target, 0.15);
  assert.equal("summary_budget" in w.sends[0].args.options, false);
  // Drop doesn't carry it.
  w.at("data-overflow", "drop").click();
  await settle();
  await chat(w, ["again"]);
  assert.equal("summary_target" in w.sends[1].args.limits, false);
  // Reset to defaults clears it.
  w.doc.querySelector(".reset").click();
  await settle();
  assert.equal(kept.summary_size, null);
  assert.equal(box.value, "20");
});

test("Options: a legacy summary budget moves into Summary size once, stays in settings.json, and is never sent as summary_budget", { timeout: 40000 }, async () => {
  const saved = Object.assign(S.defaultSettings(), { summary_budget: 6000 });
  const w = open({ saved: saved }); // 8k: 6000 is 73% of the context, so it clamps to 30
  let kept = { compress_at: null, summary_size: null };
  Object.assign(w.win.__over, {
    load_overflow_settings: () => kept,
    save_overflow_settings: (args) => { kept = wire(args.settings); return kept; }
  });
  await w.ready();
  assert.equal(kept.summary_size, 30);
  assert.equal(kept.budget_migrated, true);
  assert.equal(w.saves.length, 0, "the old key is left alone, so a downgrade stays safe");
  assert.equal(w.doc.querySelector("#opt-summary").value, "30");
  await chat(w, ["hi"]);
  assert.equal("summary_budget" in w.sends[0].args.options, false);
});

test("Compress: the composer stays dimmed and disabled until the waiting message has sent, and Enter can't send meanwhile", { timeout: 40000 }, async () => {
  let release;
  const gate = () => new Promise((r) => { release = r; });
  const w = open({ info: INFO_CPU, saved: Object.assign(S.defaultSettings(), { overflow: "compress" }), script: [plain("a1"), compressing("S", 1, "a2", gate)] });
  await w.ready();
  await chat(w, ["u1"]);
  w.send("u2");
  await settle(200);
  assert.ok(w.doc.querySelector(".compress-row"));
  assert.equal(w.textarea().disabled, true);
  // Past a couple of row ticks (and a repaint), still disabled.
  await settle(2200);
  assert.equal(w.textarea().disabled, true);
  w.textarea().value = "next";
  w.key({});
  await settle(100);
  assert.equal(w.sends.length, 2, "Enter doesn't send while compressing");
  release();
  await settle(REPLY_MS);
  assert.equal(w.doc.querySelector(".compress-row"), null);
  assert.equal(w.textarea().disabled, false);
  // The dim style is the disabled one (text-dim, 0.6).
  const css = fs.readFileSync(path.join(__dirname, "..", "dist", "chrome.css"), "utf8");
  assert.ok(/\.composer textarea:disabled \{ color: var\(--text-dim\); opacity: 0\.6; \}/.test(css));
});

test("the shortcut hint shows only with Enter to send OFF, also while compressing", { timeout: 40000 }, async () => {
  for (const on of [true, false]) {
    let release;
    const gate = () => new Promise((r) => { release = r; });
    const w = open({ saved: Object.assign(S.defaultSettings(), { enter_to_send: on }), script: [plain("a1"), compressing("S", 1, "a2", gate)] });
    await w.ready();
    const hint = w.doc.querySelector(".kbd-hint");
    assert.equal(hint.hidden, on);
    await chat(w, ["u1"]);
    w.send("u2");
    await settle(200);
    assert.ok(w.doc.querySelector(".compress-row"));
    assert.equal(hint.hidden, on, "while compressing");
    release();
    await settle(REPLY_MS);
    assert.equal(hint.hidden, on);
  }
});

test("compress pip glow matches the health pip (0.55)", () => {
  const css = fs.readFileSync(path.join(__dirname, "..", "dist", "chrome.css"), "utf8");
  const pip = css.split("\n").find((l) => l.startsWith(".compress-row .pip {"));
  assert.ok(pip.includes("rgba(0, 229, 255, 0.55)"), pip);
  assert.ok(!/rgba\(0, 229, 255, 0\.7\)/.test(css));
});

test("Compress: the closing done status switches SKIP to STOP before the reply, and a late click is a Stop, not a Skip", { timeout: 40000 }, async () => {
  let release;
  const gate = new Promise((r) => { release = r; });
  const w = open({ script: [plain("a1"), async (args, ch) => {
    ch.onmessage({ artificer_status: { phase: "writing", elapsed_ms: 2000, tokens: 12, budget: 1229 } });
    await settle(50);
    ch.onmessage({ artificer_status: { phase: "done" } });
    await gate;
    ch.onmessage("a2");
    return { content: "a2", model: MODEL, finish_reason: "stop", trimmed_messages: 2, compress_fallback: "empty" };
  }] });
  await w.ready();
  await chat(w, ["u1"]);
  w.send("u2");
  await settle(300);
  assert.equal(w.doc.querySelector(".compress-row"), null, "the row is gone at done");
  assert.ok(w.sendBtn().classList.contains("stop"));
  assert.equal(w.sendBtn().getAttribute("aria-label"), "Stop generating");
  assert.equal(w.sendBtn().textContent, "Stop");
  assert.equal(w.textarea().disabled, false);
  w.sendBtn().click();
  await settle(50);
  assert.equal(w.skips(), 0, "no skip after done");
  assert.equal(w.stops(), 1);
  release();
  await settle(REPLY_MS);
});

test("Options: a Long preset over the 4,096 ceiling shows the limited line", { timeout: 40000 }, async () => {
  const w = open({ saved: Object.assign(S.defaultSettings(), { reply_length: "long" }), info: Object.assign({}, INFO_CUDA, { n_ctx: 32768 }) });
  await w.ready();
  const line = w.doc.querySelector(".opt-limit");
  assert.equal(line.hidden, false);
  assert.equal(line.textContent, "Limited to 4,096 for this model.");
  assert.equal(w.doc.querySelector("#opt-max-tokens").value, "4096");
  await chat(w, ["hi"]);
  assert.equal(w.sends[0].args.options.max_tokens, 4096);
});

test("Options: a corrupt saved summary budget falls back to unset", { timeout: 40000 }, async () => {
  for (const bad of [64, "big", 12.5, -300]) {
    const w = open({ saved: Object.assign(S.defaultSettings(), { summary_budget: bad }) });
    await w.ready();
    assert.equal(w.doc.querySelector("#opt-summary-budget"), null, String(bad));
    assert.equal(w.saves.length, 0, "nothing to migrate: " + String(bad));
    await chat(w, ["hi"]);
    assert.equal("summary_budget" in w.sends[0].args.options, false, String(bad));
  }
});

test("the skipped / fallback note is a muted system line like the dividers, in the sans font", () => {
  const css = fs.readFileSync(path.join(__dirname, "..", "dist", "chrome.css"), "utf8");
  const rule = css.split("\n").find((l) => l.startsWith(".sys-note {"));
  assert.ok(rule, ".sys-note rule");
  assert.ok(rule.includes("color: var(--text-muted)"), rule);
  assert.ok(rule.includes("font-family: var(--font)"), rule);
  assert.ok(!rule.includes("var(--mono)"), rule);
  assert.ok(rule.includes("font-size: 0.7rem"), rule);
  assert.ok(css.includes(".sys-note::before, .sys-note::after"));
});

test("Options: under 4,096 tokens of context Compress is off, so a saved Compress choice sends Drop (n_ctx 512 and 640)", { timeout: 40000 }, async () => {
  const saved = Object.assign(S.defaultSettings(), { overflow: "compress", summary_budget: 1500 });
  const w = open({ saved: saved, info: Object.assign({}, INFO_CUDA, { n_ctx: 512 }) }); // 20% = 102
  await w.ready();
  await chat(w, ["hi"]);
  assert.equal(w.sends[0].args.options.overflow, "drop");
  assert.equal("summary_budget" in w.sends[0].args.options, false);
  // At 640 the same.
  const w2 = open({ saved: saved, info: Object.assign({}, INFO_CUDA, { n_ctx: 640 }) });
  await w2.ready();
  await chat(w2, ["hi"]);
  assert.equal(w2.sends[0].args.options.overflow, "drop");
  assert.equal("summary_budget" in w2.sends[0].args.options, false); // the budget moved to Summary size
});

test("non-stream path (QA note 1): no compressing status arrives, so SKIP never shows and skip_compress is never sent", { timeout: 40000 }, async () => {
  let release;
  const gate = new Promise((r) => { release = r; });
  const saved = Object.assign(S.defaultSettings(), { overflow: "compress" });
  const w = open({ stream: false, saved: saved, script: [async () => { await gate; return { content: "a1", model: MODEL, finish_reason: "stop", trimmed_messages: 0 }; }] });
  await w.ready();
  w.send("u1");
  await settle(300);
  assert.equal(w.sends.length, 1);
  assert.equal(w.sends[0].cmd, "chat_complete");
  assert.equal(w.sends[0].args.options.overflow, "compress");
  assert.equal(w.doc.querySelector(".compress-row"), null);
  assert.notEqual(w.sendBtn().getAttribute("aria-label"), S.SKIP_LABEL);
  w.sendBtn().click();
  w.key({});
  await settle(50);
  assert.equal(w.skips(), 0);
  release();
  await settle(REPLY_MS);
  assert.equal(w.skips(), 0);
  assert.ok(w.win.__log.indexOf("skip_compress") === -1);
  assert.notEqual(w.sendBtn().getAttribute("aria-label"), S.SKIP_LABEL);
  assert.ok(w.lastAssistant().textContent.includes("a1"));
});
