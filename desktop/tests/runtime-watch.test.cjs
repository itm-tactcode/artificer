// node --test desktop/tests/  (no dependencies)
// 0.1.2: CHANGE while starting, the watchdog states and the keyed-server notice, as
// pure view logic (dist/runtime-watch.js).
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const S = require("../dist/app-state.js");
const W = require("../dist/runtime-watch.js");

const DIST = path.join(__dirname, "..", "dist");
const QWEN = "/models/Qwen3-4B-Q4_K_M.gguf";
const LLAMA = "/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf";

test("copy is exactly the approved text", () => {
  assert.equal(W.SWITCHING, "Switching to {file}…");
  assert.equal(W.STOPPED_LINE, "The runtime stopped responding.");
  assert.equal(W.STOPPED_DETAIL, "No answer from {endpoint} for {N} s.");
  assert.equal(W.STOPPED_RUNTIME, "runtime: stopped responding");
  assert.equal(W.EXITED_LINE, "The runtime exited.");
  assert.equal(W.EXITED_DETAIL, "Exit code {code}.");
  assert.equal(W.EXITED_RUNTIME, "runtime: exited");
  assert.equal(W.KEY_NEEDED, "The server already running on port {port} needs an API key, so Artificer started its own.");
  assert.equal(W.KEY_REJECTED, "The server already running on port {port} didn’t accept the API key, so Artificer started its own.");
});

test("no notice copy names a backend, a CLI command, a picker tool or an env variable", () => {
  const banned = [/\bcpu\b/i, /\bcuda\b/i, /\bgpu\b/i, /artificer serve/i, /\bserve\b/i, /zenity/i, /ARTIFICER_API_KEY/, /--api-key/, /:\d{2,5}\b/];
  for (const k of ["SWITCHING", "STOPPED_LINE", "STOPPED_DETAIL", "STOPPED_RUNTIME", "EXITED_LINE", "EXITED_DETAIL", "EXITED_RUNTIME", "KEY_NEEDED", "KEY_REJECTED"]) {
    for (const re of banned) assert.doesNotMatch(W[k], re, k);
  }
});

test("CHANGE is enabled (outline) while the runtime starts; WEIGHTS Loading… is the one spinner", () => {
  const ctx = { path: QWEN, runtimeUp: false };
  const base = S.viewFor("starting", ctx);
  assert.equal(base.changeDisabled, true, "0.1.1 behaviour before the runtime watch changes");
  const v = W.adjustView(base, "starting", ctx, { server: null });
  assert.equal(v.changeDisabled, false);
  assert.equal(v.changeEmphasis, null, "outline, not primary");
  assert.equal(v.weightsStatus, "Loading…");
  assert.equal(v.line, "Starting runtime… Loading Qwen3-4B-Q4_K_M.gguf");
  assert.equal(v.runtime, "runtime: starting…");
  assert.equal(v.pathRow, false);
  assert.equal(base.changeDisabled, true, "viewFor's object is not changed");
  assert.equal(S.controlsFor(v, false).changeDisabled, false);
  assert.equal(S.controlsFor(v, true).changeDisabled, true, "still off while the picker is open");
});

test("No CHANGE while a file loads into a server that is already up (cancellable load is deferred)", () => {
  for (const [ctx, server] of [[{ path: QWEN, runtimeUp: true }, null], [{ path: QWEN, runtimeUp: false }, { endpoint: "127.0.0.1:8080", reused: true }]]) {
    const v = W.adjustView(S.viewFor("starting", Object.assign({ server }, ctx)), "starting", ctx, { server });
    assert.equal(v.changeDisabled, true);
  }
  for (const st of S.STATES) if (st !== "starting") assert.equal(W.changeDuringStart(st, {}, null), false, st);
});

test("After CHANGE during a start the line reads the switching text with the new file name", () => {
  const ctx = { path: LLAMA, runtimeUp: false };
  const v = W.adjustView(S.viewFor("starting", ctx), "starting", ctx, { switchingTo: LLAMA });
  assert.equal(v.line, "Switching to Llama-3.2-3B-Instruct-Q4_K_M.gguf…");
  assert.equal(v.sub, "Large files can take a while.");
  assert.equal(v.weightsStatus, "Loading…");
  const win = W.adjustView(S.viewFor("starting", ctx), "starting", ctx, { switchingTo: "C:\\models\\b.gguf" });
  assert.equal(win.line, "Switching to b.gguf…");
});

test("superseded ensure results are recognised (never shown)", () => {
  assert.equal(W.isSuperseded("superseded: a newer model was chosen"), true);
  assert.equal(W.isSuperseded({ message: "superseded: x" }), true);
  assert.equal(W.isSuperseded("runtime-failed: the runtime stopped"), false);
  assert.equal(W.isSuperseded(null), false);
});

test("Watchdog: stopped responding mid-chat is state 4 with the stopped copy as a card", () => {
  const watch = W.watchdogFromEvent({ kind: "unresponsive", endpoint: "127.0.0.1:41873", reused: false, window_s: 30 });
  assert.deepEqual(watch, {
    kind: "stopped",
    line: "The runtime stopped responding.",
    detail: "No answer from 127.0.0.1:41873 for 30 s.",
    runtime: "runtime: stopped responding"
  });
  const ctx = { path: QWEN, error: watch.detail };
  const v = W.adjustView(S.viewFor("runtime-failed", ctx), "runtime-failed", ctx, { watch, hasTurns: true });
  assert.equal(v.pipTone, "warn");
  assert.equal(v.model, "model: none");
  assert.equal(v.runtime, "runtime: stopped responding");
  assert.equal(v.runtimeTone, "warn");
  assert.equal(v.line, "The runtime stopped responding.");
  assert.equal(v.detail, "No answer from 127.0.0.1:41873 for 30 s.");
  assert.equal(v.retry, true);
  assert.equal(v.retryCard, true);
  assert.equal(v.composerDisabled, true);
  assert.equal(v.weightsValue, QWEN);
});

test("The endpoint in the stopped detail is host:port only; anything else is cut down or dropped", () => {
  assert.equal(W.hostPort("127.0.0.1:41873"), "127.0.0.1:41873");
  assert.equal(W.hostPort("http://user:s3cret@127.0.0.1:41873/v1"), "127.0.0.1:41873");
  assert.equal(W.hostPort("[::1]:8080"), "[::1]:8080");
  assert.equal(W.hostPort("no port here"), null);
  assert.equal(W.hostPort(null), null);
  const w = W.watchdogFromEvent({ kind: "unresponsive", endpoint: "http://k:s3cret@127.0.0.1:9/", window_s: 30 });
  assert.equal(w.detail, "No answer from 127.0.0.1:9 for 30 s.");
  assert.equal(W.watchdogFromEvent({ kind: "unresponsive", endpoint: "???", window_s: 30 }).detail, null);
  assert.equal(W.watchdogFromEvent({ kind: "unresponsive", endpoint: "127.0.0.1:9" }).detail, null);
});

test("Watchdog: exited in an empty transcript is state 4 in place with the exited copy", () => {
  const os = W.watchdogFromEvent({ kind: "exited", error: "Connection refused (os error 111)", reused: true });
  assert.equal(os.line, "The runtime exited.");
  assert.equal(os.detail, "Connection refused (os error 111)", "the OS's own error text");
  assert.equal(os.runtime, "runtime: exited");
  assert.equal(W.watchdogFromEvent({ kind: "exited", exit_code: 137 }).detail, "Exit code 137.");
  assert.equal(W.watchdogFromEvent({ kind: "exited" }).detail, null);
  const ctx = { path: QWEN, error: os.detail };
  const v = W.adjustView(S.viewFor("runtime-failed", ctx), "runtime-failed", ctx, { watch: os, hasTurns: false });
  assert.equal(v.line, "The runtime exited.");
  assert.equal(v.detail, "Connection refused (os error 111)");
  assert.equal(v.runtime, "runtime: exited");
  assert.equal(v.retry, true);
  assert.equal(v.retryCard, false);
});

test("other events are not watchdog events; state 4 without a watch keeps the 0.1.1 copy", () => {
  for (const ev of [null, { kind: "starting" }, { kind: "ready" }, { kind: "failed", error: "x" }]) {
    assert.equal(W.watchdogFromEvent(ev), null);
  }
  const ctx = { path: QWEN, error: "could not listen on a local port" };
  const v = W.adjustView(S.viewFor("runtime-failed", ctx), "runtime-failed", ctx, { hasTurns: false });
  assert.equal(v.line, "The runtime didn’t start.");
  assert.equal(v.detail, "could not listen on a local port");
  // With turns, any state-4 RETRY becomes the card (RETRY was unreachable mid-chat before).
  assert.equal(W.adjustView(S.viewFor("runtime-failed", ctx), "runtime-failed", ctx, { hasTurns: true }).retryCard, true);
});

test("Keyed server: the key notices with the detected port, only in state 3", () => {
  assert.equal(W.keyedNotice({ kind: "needs-key", port: 8080 }), "The server already running on port 8080 needs an API key, so Artificer started its own.");
  assert.equal(W.keyedNotice({ kind: "key-rejected", port: 8080 }), "The server already running on port 8080 didn’t accept the API key, so Artificer started its own.");
  for (const bad of [null, {}, { kind: "needs-key" }, { kind: "needs-key", port: 0 }, { kind: "needs-key", port: 70000 }, { kind: "needs-key", port: 80.5 }, { kind: "other", port: 8080 }]) {
    assert.equal(W.keyedNotice(bad), null, JSON.stringify(bad));
  }
  const hint = W.keyedNotice({ kind: "needs-key", port: 8080 });
  const ready = W.adjustView(S.viewFor("ready", { model: "Qwen3-4B-Q4_K_M", path: QWEN }), "ready", {}, { hint });
  assert.equal(ready.hint, hint);
  for (const st of ["starting", "runtime-failed", "reused", "no-model"]) {
    assert.equal(W.adjustView(S.viewFor(st, { path: QWEN }), st, {}, { hint }).hint, null, st);
  }
});

test("index.html loads runtime-watch.js between app-state.js and app.js, its CSS, and a hidden HEALTH hint", () => {
  const html = fs.readFileSync(path.join(DIST, "index.html"), "utf8");
  const a = html.indexOf('src="app-state.js"');
  const r = html.indexOf('src="runtime-watch.js"');
  const b = html.indexOf('src="app.js"');
  assert.ok(a >= 0 && a < r && r < b);
  assert.match(html, /<link rel="stylesheet" href="runtime-watch\.css">/);
  assert.match(html, /<span class="health-hint" role="status" data-health-hint hidden><\/span>/);
});

test("runtime-watch.css: the dashed card is the only new style, existing tokens only", () => {
  const css = fs.readFileSync(path.join(DIST, "runtime-watch.css"), "utf8");
  assert.match(css, /\.empty-state\.retry-card\s*\{[^}]*border:\s*1px dashed var\(--border\)/);
  assert.match(css, /\.health-hint\[hidden\]\s*\{\s*display:\s*none;\s*\}/);
  assert.doesNotMatch(css, /#[0-9a-f]{3,8}\b|rgb\(/i, "no new colours");
});

test("An unusable env key uses a distinct line in the same keyed-server HEALTH hint; nothing new is drawn", () => {
  const c9 = "The server already running on port 8080 didn’t accept the API key, so Artificer started its own.";
  const line = "The server on port 8080 needs an API key, and the one set for Artificer can’t be used, so Artificer started its own.";
  assert.equal(W.KEY_UNUSABLE, "The server on port {port} needs an API key, and the one set for Artificer can’t be used, so Artificer started its own.");
  const hint = W.keyedNotice({ kind: "key-unusable", port: 8080 });
  assert.equal(hint, line);
  assert.notEqual(hint, c9);
  assert.equal(W.keyedNotice({ kind: "key-rejected", port: 8080 }), c9);
  assert.doesNotMatch(hint, /didn’t accept|didn't accept/);
  const unusableKey = "a b";
  assert.doesNotMatch(hint, new RegExp(unusableKey));
  const ready = W.adjustView(S.viewFor("ready", { model: "Qwen3-4B-Q4_K_M", path: QWEN }), "ready", {}, { hint });
  assert.equal(ready.hint, hint);
  const css = fs.readFileSync(path.join(DIST, "runtime-watch.css"), "utf8");
  assert.doesNotMatch(css, /key-unusable|unusable/, "no new CSS for this kind");
});

test("0.1.4: a key that is set but not allowed gets its own HEALTH hint line", () => {
  const line = "The server on port 8080 needs an API key. Artificer doesn’t send its key to another server unless you allow it (see the README), so Artificer started its own.";
  assert.equal(W.KEY_NOT_TRUSTED, "The server on port {port} needs an API key. Artificer doesn’t send its key to another server unless you allow it (see the README), so Artificer started its own.");
  const hint = W.keyedNotice({ kind: "key-not-trusted", port: 8080 });
  assert.equal(hint, line);
  assert.notEqual(hint, W.keyedNotice({ kind: "needs-key", port: 8080 }));
  assert.notEqual(hint, W.keyedNotice({ kind: "key-rejected", port: 8080 }));
  assert.doesNotMatch(hint, /didn’t accept|didn't accept/);
  for (const re of [/\bcpu\b/i, /\bcuda\b/i, /\bgpu\b/i, /\bserve\b/i, /zenity/i, /ARTIFICER_/, /--api-key/, /:\d{2,5}\b/]) {
    assert.doesNotMatch(W.KEY_NOT_TRUSTED, re);
  }
  assert.equal(W.keyedNotice({ kind: "key-not-trusted" }), null);
  assert.equal(W.keyedNotice({ kind: "key-not-trusted", port: 0 }), null);
  const ready = W.adjustView(S.viewFor("ready", { model: "Qwen3-4B-Q4_K_M", path: QWEN }), "ready", {}, { hint });
  assert.equal(ready.hint, hint);
});
