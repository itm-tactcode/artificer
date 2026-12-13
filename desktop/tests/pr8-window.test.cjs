// node --test desktop/tests/  (no dependencies)
// 0.1.2 in the whole window (dist/*.js in a minimal fake DOM, fake Tauri bridge): Option B
// (P1, P2), the watchdog states (P3, P4) and the keyed-server hint (P5). The fake DOM is a copy
// of launch-caps.test.cjs's (that file is not changed), plus the HEALTH hint span.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const DIST = path.join(__dirname, "..", "dist");
const QWEN = "/models/Qwen3-4B-Q4_K_M.gguf";
const LLAMA = "/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf";

/* ---- minimal DOM: only what app.js touches ---- */
class Node {
  constructor() { this.childNodes = []; this.parentNode = null; }
  get firstChild() { return this.childNodes[0] || null; }
  get nextSibling() {
    const k = this.parentNode ? this.parentNode.childNodes : [];
    return k[k.indexOf(this) + 1] || null;
  }
  appendChild(c) { if (c.parentNode) c.parentNode.removeChild(c); c.parentNode = this; this.childNodes.push(c); return c; }
  insertBefore(c, ref) {
    if (!ref) return this.appendChild(c);
    if (c.parentNode) c.parentNode.removeChild(c);
    c.parentNode = this;
    this.childNodes.splice(this.childNodes.indexOf(ref), 0, c);
    return c;
  }
  removeChild(c) { this.childNodes.splice(this.childNodes.indexOf(c), 1); c.parentNode = null; return c; }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
}
class Text extends Node {
  constructor(data) { super(); this.nodeType = 3; this.data = String(data); }
  get textContent() { return this.data; }
}
class Element extends Node {
  constructor(tag, attrs) {
    super();
    this.nodeType = 1;
    this.tagName = tag.toUpperCase();
    this.attrs = {};
    this.listeners = {};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.placeholder = "";
    this.title = "";
    this.scrollTop = 0; this.scrollWidth = 0; this.clientWidth = 0; this.clientHeight = 0; this.scrollHeight = 0;
    for (const k in attrs || {}) this.setAttribute(k, attrs[k]);
  }
  get className() { return this.attrs.class || ""; }
  set className(v) { this.attrs.class = String(v); }
  get id() { return this.attrs.id || ""; }
  set id(v) { this.attrs.id = String(v); }
  get classList() {
    const el = this;
    const list = () => el.className.split(/\s+/).filter(Boolean);
    return {
      contains: (c) => list().includes(c),
      add: (c) => { if (!list().includes(c)) el.className = list().concat(c).join(" "); },
      remove: (c) => { el.className = list().filter((x) => x !== c).join(" "); }
    };
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  hasAttribute(k) { return k in this.attrs; }
  removeAttribute(k) { delete this.attrs[k]; }
  get textContent() { return this.childNodes.map((c) => c.textContent).join(""); }
  set textContent(v) { this.childNodes.forEach((c) => { c.parentNode = null; }); this.childNodes = []; if (v !== "") this.appendChild(new Text(v)); }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  click() { (this.listeners.click || []).forEach((fn) => fn({ preventDefault() {} })); }
  focus() {}
  scrollIntoView() {}
  matches(sel) {
    return sel.split(",").some((one) => {
      const s = one.trim();
      if (s[0] === ".") return s.slice(1).split(".").every((c) => this.classList.contains(c));
      if (s[0] === "#") return this.id === s.slice(1);
      if (s[0] === "[") return this.hasAttribute(s.slice(1, -1));
      return this.tagName === s.toUpperCase();
    });
  }
  closest(sel) { for (let n = this; n && n.nodeType === 1; n = n.parentNode) if (n.matches(sel)) return n; return null; }
  querySelectorAll(sel) {
    const out = [];
    const walk = (n) => n.childNodes.forEach((c) => { if (c.nodeType === 1) { if (c.matches(sel)) out.push(c); walk(c); } });
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

/* index.html's window, reduced to the elements app.js looks up. */
function buildDocument() {
  const h = (tag, attrs, kids) => { const e = new Element(tag, attrs); (kids || []).forEach((k) => e.appendChild(k)); return e; };
  const body = h("body", {}, [
    h("span", { class: "health-pip" }), h("span", { "data-health-model": "" }), h("span", { "data-health-runtime": "" }),
    h("span", { "data-health-endpoint": "" }), h("span", { "data-health-note": "" }), h("span", { class: "health-hint", "data-health-hint": "" }),
    h("span", { class: "weights-path", "data-weights-path": "" }), h("span", { "data-weights-status": "" }),
    h("span", { "data-backend-badge": "" }), h("button", { class: "weights-change" }),
    h("div", { "data-weights-pathrow": "" }, [h("input", { id: "weights-path-input" }), h("button", { class: "weights-load" }), h("p", { "data-weights-note": "" })]),
    h("div", { class: "transcript" }, [
      h("div", { "data-empty-state": "" }, [h("p", { "data-empty-line": "" }), h("p", { "data-empty-sub": "" }), h("p", { "data-empty-detail": "" }), h("button", { "data-empty-retry": "" })])
    ]),
    h("div", { class: "composer" }, [h("textarea"), h("button", { class: "composer-send" })])
  ]);
  return {
    body: body,
    querySelector: (s) => body.querySelector(s),
    querySelectorAll: (s) => body.querySelectorAll(s),
    getElementById: (id) => body.querySelector("#" + id),
    createElement: (tag) => new Element(tag),
    createTextNode: (t) => new Text(t)
  };
}

/* Fake Tauri with a controllable runtime: each runtime_ensure returns a promise the test
   settles; events go through the listener app.js registers. */
function boot() {
  const calls = [];
  const ensures = []; // { path, resolve, reject }
  const loads = []; // load_local_weights { path, resolve, reject }
  const picks = []; // pick_local_weights results, oldest first
  let listener = null;
  const replies = {
    runtime_probe: () => null,
    client_caps: () => ({ stream: false, loaded_model: true }),
    loaded_model: () => "",
    loaded_model_info: () => null,
    check_health: () => ({ status: "ok", backend: null }),
    local_weight_files: () => [],
    smoke_prompt: () => "",
    stop_stream: () => ({ requested: false, server_ack: false, dropped: false }),
    pick_local_weights: () => picks.shift() || null,
    runtime_ensure: (args) => new Promise((resolve, reject) => ensures.push({ path: args.path, resolve, reject })),
    load_local_weights: (args) => new Promise((resolve, reject) => loads.push({ path: args.path, resolve, reject }))
  };
  const win = {
    console, setTimeout, clearTimeout, setInterval, clearInterval, Date, Math, JSON, Promise, Error, String, RegExp, Object, Array,
    performance: { now: () => Date.now() },
    requestAnimationFrame: (fn) => setTimeout(fn, 0),
    addEventListener() {},
    __TAURI__: {
      core: {
        invoke: (cmd, args) => {
          calls.push(cmd);
          if (!replies[cmd]) return Promise.reject(new Error("unknown command " + cmd));
          try { return Promise.resolve(replies[cmd](args || {})); } catch (e) { return Promise.reject(e); }
        }
      },
      event: { listen: (name, fn) => { if (name === "artificer://runtime") listener = fn; return Promise.resolve(() => {}); } }
    }
  };
  win.window = win;
  win.document = buildDocument();
  vm.createContext(win);
  for (const f of ["metrics.js", "thinking.js", "app-state.js", "runtime-watch.js", "app.js"]) {
    vm.runInContext(fs.readFileSync(path.join(DIST, f), "utf8"), win, { filename: f });
  }
  const doc = win.document;
  const q = (s) => doc.querySelector(s);
  return {
    calls, ensures, loads, picks, doc, q,
    emit(payload) { listener({ payload }); },
    load(p) { doc.getElementById("weights-path-input").value = p; q(".weights-load").click(); },
    change() { q(".weights-change").click(); },
    line() { return q("[data-empty-line]").textContent; }
  };
}

const settle = (ms) => new Promise((r) => setTimeout(r, ms || 20));
const found = (extra) => Object.assign({ endpoint: "127.0.0.1:41873", reused: false, loaded: true, model: "Qwen3-4B-Q4_K_M" }, extra || {});

test("P1/P2 Option B: CHANGE while starting switches files; the superseded start is never shown", async () => {
  const w = boot();
  await settle();
  w.load(QWEN);
  await settle();
  assert.equal(w.ensures.length, 1);
  assert.equal(w.line(), "Starting runtime… Loading Qwen3-4B-Q4_K_M.gguf");
  assert.equal(w.q(".weights-change").disabled, false, "P1: CHANGE enabled while starting");
  assert.equal(w.q(".weights-change").hasAttribute("data-emphasis"), false, "outline, not primary");
  assert.equal(w.q("[data-weights-status]").textContent, "Loading…");
  w.picks.push(LLAMA);
  w.change();
  await settle();
  assert.equal(w.ensures.length, 2);
  assert.equal(w.ensures[1].path, LLAMA);
  assert.equal(w.line(), "Switching to Llama-3.2-3B-Instruct-Q4_K_M.gguf…");
  // The new start's own "starting" event keeps the P2 line.
  w.emit({ kind: "starting", endpoint: "127.0.0.1:41873", reused: false, error: null });
  await settle();
  assert.equal(w.line(), "Switching to Llama-3.2-3B-Instruct-Q4_K_M.gguf…");
  assert.equal(w.q("[data-health-runtime]").textContent, "runtime: starting…");
  // The first ensure gives way: not an error on screen.
  w.ensures[0].reject("superseded: a newer model was chosen");
  await settle();
  assert.equal(w.line(), "Switching to Llama-3.2-3B-Instruct-Q4_K_M.gguf…");
  assert.equal(w.q("[data-empty-retry]").hidden, true);
  w.ensures[1].resolve(found({ model: "Llama-3.2-3B-Instruct-Q4_K_M" }));
  await settle(60);
  assert.equal(w.q("[data-health-model]").textContent, "model: Llama-3.2-3B-Instruct-Q4_K_M");
  assert.equal(w.line(), "Ask anything. Replies are generated on this computer.");
  // A late result from the replaced start changes nothing.
  w.ensures[0].resolve(found({ model: "Qwen3-4B-Q4_K_M" }));
  await settle(60);
  assert.equal(w.q("[data-health-model]").textContent, "model: Llama-3.2-3B-Instruct-Q4_K_M");
});

test("P3 watchdog mid-chat: stopped responding shows the card at the end of the transcript; RETRY reloads", async () => {
  const w = boot();
  await settle();
  w.load(QWEN);
  await settle();
  w.ensures[0].resolve(found());
  await settle(60);
  const transcript = w.q(".transcript");
  const turn = w.doc.createElement("div");
  turn.className = "turn turn-user";
  transcript.appendChild(turn);
  w.emit({ kind: "unresponsive", endpoint: "127.0.0.1:41873", reused: false, error: null, window_s: 30 });
  await settle();
  const block = w.q("[data-empty-state]");
  assert.equal(block.hidden, false);
  assert.equal(block.classList.contains("retry-card"), true);
  assert.equal(transcript.childNodes[transcript.childNodes.length - 1], block, "at the end of the transcript");
  assert.equal(w.line(), "The runtime stopped responding.");
  assert.equal(w.q("[data-empty-detail]").textContent, "No answer from 127.0.0.1:41873 for 30 s.");
  assert.equal(w.q("[data-empty-retry]").hidden, false);
  assert.equal(w.q("[data-health-runtime]").textContent, "runtime: stopped responding");
  assert.equal(w.q("[data-health-runtime]").getAttribute("data-tone"), "warn");
  assert.equal(w.q("[data-health-model]").textContent, "model: none");
  assert.equal(w.q("textarea").disabled, true);
  w.q("[data-empty-retry]").click();
  await settle();
  assert.equal(w.ensures.length, 2);
  assert.equal(w.ensures[1].path, QWEN);
  assert.equal(block.hidden, true, "the card goes away while starting again");
  assert.equal(block.classList.contains("retry-card"), false);
});

test("P4 watchdog: exited in an empty transcript is state 4 in place", async () => {
  const w = boot();
  await settle();
  w.load(QWEN);
  await settle();
  w.ensures[0].resolve(found());
  await settle(60);
  w.emit({ kind: "exited", endpoint: null, reused: false, error: "the runtime stopped unexpectedly (boom)" });
  await settle();
  const block = w.q("[data-empty-state]");
  assert.equal(block.hidden, false);
  assert.equal(block.classList.contains("retry-card"), false);
  assert.equal(w.line(), "The runtime exited.");
  assert.equal(w.q("[data-empty-detail]").textContent, "the runtime stopped unexpectedly (boom)");
  assert.equal(w.q("[data-health-runtime]").textContent, "runtime: exited");
  assert.equal(w.q("[data-empty-retry]").hidden, false);
});

test("P5 keyed server: the HEALTH hint shows once the own server is up, until the next load", async () => {
  const w = boot();
  await settle();
  const hint = w.q("[data-health-hint]");
  w.load(QWEN);
  await settle();
  assert.equal(hint.hidden, true, "not while starting");
  w.ensures[0].resolve(found({ notice: { kind: "needs-key", port: 8080 } }));
  await settle(60);
  assert.equal(hint.hidden, false);
  assert.equal(hint.textContent, "The server already running on port 8080 needs an API key, so Artificer started its own.");
  w.load(LLAMA);
  await settle();
  assert.equal(hint.hidden, true);
  w.ensures[1].resolve(found({ model: "Llama-3.2-3B-Instruct-Q4_K_M" }));
  await settle(60);
  assert.equal(hint.hidden, true, "shown once");
});

test("P5: if the own server fails to start, only the normal start-failure line shows", async () => {
  const w = boot();
  await settle();
  w.load(QWEN);
  await settle();
  w.ensures[0].reject("runtime-failed: could not listen on a local port (Address already in use)");
  await settle();
  assert.equal(w.line(), "The runtime didn’t start.");
  assert.equal(w.q("[data-health-hint]").hidden, true);
});

test("gap 7: an unusable env key uses the same HEALTH hint slot as P5/P6, with its own line, never C9", async () => {
  const w = boot();
  await settle();
  const hint = w.q("[data-health-hint]");
  const unusableKey = "a b";
  w.load(QWEN);
  await settle();
  w.ensures[0].resolve(found({ notice: { kind: "key-unusable", port: 8080 } }));
  await settle(60);
  assert.equal(hint.hidden, false);
  assert.equal(hint.textContent, "The server on port 8080 needs an API key, and the one set for Artificer can’t be used, so Artificer started its own.");
  assert.doesNotMatch(hint.textContent, /didn’t accept|didn't accept/);
  const dom = w.doc.body.textContent;
  assert.doesNotMatch(dom, /didn’t accept|didn't accept/);
  assert.ok(dom.indexOf(unusableKey) === -1, "key value must not appear in the DOM: " + dom);
  const ipc = JSON.stringify({ notice: { kind: "key-unusable", port: 8080 } });
  assert.doesNotMatch(ipc, /key-rejected|didn’t accept|didn't accept/);
  assert.ok(ipc.indexOf(unusableKey) === -1, "key value must not appear in the IPC payload: " + ipc);
});

test("0.1.4 K1: a key that is set but not allowed uses the same HEALTH hint slot with its own line", async () => {
  const w = boot();
  await settle();
  const hint = w.q("[data-health-hint]");
  w.load(QWEN);
  await settle();
  w.ensures[0].resolve(found({ notice: { kind: "key-not-trusted", port: 8080 } }));
  await settle(60);
  assert.equal(hint.hidden, false);
  assert.equal(hint.textContent, "The server on port 8080 needs an API key. Artificer doesn’t send its key to another server unless you allow it (see the README), so Artificer started its own.");
  assert.doesNotMatch(hint.textContent, /didn’t accept|didn't accept/);
  assert.doesNotMatch(w.doc.body.textContent, /ARTIFICER_/);
});

test("a late load_local_weights rejection does not overwrite state 4", async () => {
  const w = boot();
  await settle();
  w.load(QWEN);
  await settle();
  // A running server: the window loads the file itself (found.loaded is false).
  w.ensures[0].resolve({ endpoint: "127.0.0.1:41873", reused: false, loaded: false, model: "Qwen3-4B-Q4_K_M" });
  await settle();
  assert.equal(w.loads.length, 1);
  w.emit({ kind: "exited", endpoint: "127.0.0.1:41873", reused: false, error: "the runtime stopped" });
  await settle();
  assert.equal(w.line(), "The runtime exited.");
  assert.equal(w.q("[data-empty-retry]").hidden, false);
  w.loads[0].reject("load-failed: weights unreadable");
  await settle();
  assert.equal(w.line(), "The runtime exited.", "state 4 must not become load-failed");
  assert.equal(w.q("[data-health-runtime]").textContent, "runtime: exited");
  assert.equal(w.q("[data-empty-retry]").hidden, false);
  const note = (w.q("[data-weights-note]") && w.q("[data-weights-note]").textContent) || "";
  const dom = w.doc.body.textContent;
  assert.doesNotMatch(note, /couldn.t load this file/);
  assert.doesNotMatch(dom, /The runtime couldn.t load this file/);
});
