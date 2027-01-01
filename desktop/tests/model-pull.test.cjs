// node --test desktop/tests/  (no dependencies)
// Desktop model pulling: model-pull.js helpers and panel in a minimal fake DOM with a fake
// Tauri bridge, plus checks that the window only starts a pull from the Pull button, and that
// the Tauri capabilities and CSP gain only the four new commands.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const DIST = path.join(__dirname, "..", "dist");
const P = require("../dist/model-pull.js");

/* ---- minimal DOM ---- */
class Node {
  constructor() { this.childNodes = []; this.parentNode = null; }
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
}
class Text extends Node {
  constructor(d) { super(); this.data = String(d); }
  get textContent() { return this.data; }
}
class Element extends Node {
  constructor(tag) {
    super();
    this.tagName = tag.toUpperCase();
    this.attrs = {};
    this.listeners = {};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
  }
  get className() { return this.attrs.class || ""; }
  set className(v) { this.attrs.class = String(v); }
  get id() { return this.attrs.id || ""; }
  set id(v) { this.attrs.id = String(v); }
  get textContent() { return this.childNodes.map((c) => c.textContent).join(""); }
  set textContent(v) { this.childNodes.forEach((c) => { c.parentNode = null; }); this.childNodes = []; if (v !== "") this.appendChild(new Text(v)); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); }
  dispatchEvent(ev) {
    if (!ev || typeof ev.type !== "string") throw new TypeError("dispatchEvent expects an event");
    const event = Object.assign({ preventDefault() {} }, ev);
    for (const f of this.listeners[ev.type] || []) {
      if (typeof f === "function") f.call(this, event);
      else f.handleEvent(event);
    }
    return true;
  }
  click() { if (!this.disabled) this.dispatchEvent({ type: "click" }); }
  matches(sel) { return matchSelector(this, sel); }
  closest(sel) {
    for (let n = this; n instanceof Element; n = n.parentNode) if (matchSelector(n, sel)) return n;
    return null;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  querySelectorAll(sel) {
    matchSelector(this, sel); // Reject unsupported selectors even when there are no children.
    return descendants(this).filter((e) => matchSelector(e, sel));
  }
}
function descendants(n) {
  return n.childNodes.flatMap((c) => (c instanceof Element ? [c, ...descendants(c)] : []));
}
/* Simple selectors only: tag, #id, .class, [attr] or [attr="value"], alone or combined,
   as a comma-separated list. Anything else throws instead of silently matching nothing. */
function matchSelector(e, sel) {
  let matched = false;
  for (const part of String(sel).split(",").map((p) => p.trim())) {
    if (!part) throw new SyntaxError("unsupported selector: " + sel);
    const re = /^([a-zA-Z][a-zA-Z0-9-]*|\*)|#([a-zA-Z0-9_-]+)|\.([a-zA-Z0-9_-]+)|\[([a-zA-Z0-9_-]+)(?:=(?:"([^"]*)"|'([^']*)'))?\]/g;
    let m, end = 0, ok = true;
    while ((m = re.exec(part)) !== null) {
      if (m.index !== end) throw new SyntaxError("unsupported selector: " + sel);
      end = re.lastIndex;
      if (m[1]) { if (m[1] !== "*" && e.tagName !== m[1].toUpperCase()) ok = false; }
      else if (m[2]) { if (e.id !== m[2]) ok = false; }
      else if (m[3]) { if (!e.className.split(/\s+/).includes(m[3])) ok = false; }
      else if (m[4]) {
        const v = m[5] !== undefined ? m[5] : m[6];
        if (!(m[4] in e.attrs) || (v !== undefined && e.attrs[m[4]] !== v)) ok = false;
      }
    }
    if (end !== part.length) throw new SyntaxError("unsupported selector: " + sel);
    if (ok) matched = true;
  }
  return matched;
}
function fakeDocument() {
  const doc = { readyState: "complete" };
  doc.createElement = (t) => new Element(t);
  const parent = new Element("div");
  const anchor = new Element("div");
  anchor.setAttribute("data-weights-pathrow", "");
  parent.appendChild(anchor);
  const input = new Element("input");
  input.setAttribute("id", "weights-path-input");
  const load = new Element("button");
  load.className = "weights-load";
  parent.appendChild(input);
  parent.appendChild(load);
  doc.body = parent;
  doc.anchor = anchor;
  doc.pathInput = input;
  doc.pathLoad = load;
  doc.getElementById = (id) => descendants(parent).find((e) => e.id === id) || null;
  doc.querySelector = (sel) => {
    if (sel === "[data-weights-pathrow]") return anchor;
    if (sel.startsWith(".")) return descendants(parent).find((e) => e.className.split(/\s+/).includes(sel.slice(1))) || null;
    return null;
  };
  return doc;
}

const tick = () => new Promise((r) => setImmediate(r));
async function settle() { for (let i = 0; i < 6; i++) await tick(); }

function fakeInvoke(handlers) {
  const calls = [];
  const invoke = (cmd, args) => {
    calls.push({ cmd, args });
    const h = handlers[cmd];
    if (!h) return Promise.reject("unknown command " + cmd);
    try { return Promise.resolve(h(args)); } catch (e) { return Promise.reject(e); }
  };
  invoke.calls = calls;
  invoke.cmds = () => calls.map((c) => c.cmd);
  return invoke;
}
class FakeChannel {
  constructor() { this.onmessage = null; FakeChannel.last = this; }
}

const MODEL = {
  reference: "org/repo:m.gguf",
  size_bytes: 300000,
  size: "293.0 KiB",
  sha256: "0123456789ab",
  mmproj_ref: "org/repo:mmproj.gguf",
  path: "/store/org/repo/m.gguf",
  mmproj_path: "/store/org/repo/mmproj.gguf",
  present: true
};

function setup(handlers) {
  const doc = fakeDocument();
  const invoke = fakeInvoke(Object.assign({ pulled_models: () => [] }, handlers || {}));
  const loaded = [];
  const ui = P.mount({ document: doc, invoke, Channel: FakeChannel, anchor: doc.anchor, loadPath: (p) => loaded.push(p) });
  return { doc, invoke, ui, loaded };
}

test("splitModel accepts both reference forms and explains bad input", () => {
  assert.deepEqual(P.splitModel("org/repo:m.gguf"), { model: "org/repo:m.gguf", file: null });
  assert.deepEqual(P.splitModel("  org/repo   m.gguf "), { model: "org/repo", file: "m.gguf" });
  assert.match(P.splitModel("").error, /Enter a model/);
  assert.match(P.splitModel("org/repo").error, /Add the file name/);
  assert.match(P.splitModel("org/repo:m.gguf x.gguf").error, /not both/);
  assert.match(P.splitModel("a b c").error, /Too many words/);
});

test("progressText shows bytes, total and percent", () => {
  assert.equal(P.progressText({ file: "org/repo:m.gguf", done: 12 * 1048576, total: 48 * 1048576 }), "org/repo:m.gguf: 12.0 / 48.0 MiB (25%)");
  assert.equal(P.progressText({ file: "f", done: 3 * 1048576, total: null }), "f: 3.0 MiB");
  assert.equal(P.progressText({ file: "f", done: 10, total: 5 }), "f: 0.0 / 0.0 MiB (100%)");
  assert.equal(P.progressText(null), "");
});

test("rowText lists reference, size, digest, projector and a missing file", () => {
  assert.equal(P.rowText(MODEL), "org/repo:m.gguf  293.0 KiB  0123456789ab  projector: org/repo:mmproj.gguf");
  assert.match(P.rowText(Object.assign({}, MODEL, { present: false })), /file missing/);
});

test("mounting and opening the panel lists pulled models and never starts a pull", async () => {
  const { invoke, ui } = setup({ pulled_models: () => [MODEL] });
  await settle();
  assert.equal(ui.elements.body.hidden, true);
  ui.elements.toggle.click();
  await settle();
  assert.equal(ui.elements.body.hidden, false);
  assert.deepEqual(invoke.cmds().filter((c) => c === "pull_model"), []);
  assert.ok(invoke.cmds().every((c) => c === "pulled_models"));
  assert.equal(ui.models().length, 1);
  assert.match(ui.elements.list.textContent, /org\/repo:m\.gguf/);
});

test("Pull sends the fields once, shows progress, and refreshes the list", async () => {
  let resolvePull;
  let listed = [];
  const { invoke, ui } = setup({
    pulled_models: () => listed,
    pull_model: () => new Promise((r) => { resolvePull = r; })
  });
  await settle();
  ui.elements.model.value = "org/repo m.gguf";
  ui.elements.mmproj.value = "mmproj.gguf";
  ui.elements.pull.click();
  await settle();
  const call = invoke.calls.find((c) => c.cmd === "pull_model");
  assert.ok(call, "pull_model called");
  assert.equal(call.args.model, "org/repo");
  assert.equal(call.args.file, "m.gguf");
  assert.equal(call.args.mmproj, "mmproj.gguf");
  assert.equal(call.args.revision, null);
  assert.equal(ui.pulling(), true);
  assert.equal(ui.elements.cancel.hidden, false);
  assert.equal(ui.elements.pull.disabled, true);
  ui.elements.pull.click(); // ignored while a pull runs
  assert.equal(invoke.cmds().filter((c) => c === "pull_model").length, 1);
  FakeChannel.last.onmessage({ file: "org/repo:m.gguf", done: 1048576, total: 4194304 });
  assert.equal(ui.elements.progress.textContent, "org/repo:m.gguf: 1.0 / 4.0 MiB (25%)");
  listed = [MODEL];
  resolvePull({ reference: "org/repo:m.gguf", cancelled: false });
  await settle();
  assert.equal(ui.pulling(), false);
  assert.equal(ui.elements.cancel.hidden, true);
  assert.equal(ui.elements.note.textContent, "Pulled org/repo:m.gguf.");
  assert.equal(ui.models().length, 1);
});

test("bad input is reported without calling pull_model", async () => {
  const { invoke, ui } = setup();
  await settle();
  ui.elements.model.value = "org/repo";
  ui.elements.pull.click();
  await settle();
  assert.equal(invoke.cmds().includes("pull_model"), false);
  assert.match(ui.elements.note.textContent, /Add the file name/);
});

test("Cancel asks the app to cancel and the result says the partial download is kept", async () => {
  let resolvePull;
  const { invoke, ui } = setup({
    pull_model: () => new Promise((r) => { resolvePull = r; }),
    cancel_model_pull: () => true
  });
  await settle();
  ui.elements.model.value = "org/repo:m.gguf";
  ui.elements.pull.click();
  await settle();
  ui.elements.cancel.click();
  await settle();
  assert.ok(invoke.cmds().includes("cancel_model_pull"));
  assert.equal(ui.elements.progress.textContent, "Cancelling...");
  resolvePull({ reference: "org/repo:m.gguf", cancelled: true });
  await settle();
  assert.match(ui.elements.note.textContent, /Pull cancelled.*kept/);
  assert.equal(ui.pulling(), false);
});

test("a failed pull shows the error", async () => {
  const { ui } = setup({ pull_model: () => { throw "org/repo:m.gguf: SHA-256 mismatch"; } });
  await settle();
  ui.elements.model.value = "org/repo:m.gguf";
  ui.elements.pull.click();
  await settle();
  assert.equal(ui.elements.note.textContent, "Pull failed: org/repo:m.gguf: SHA-256 mismatch");
  assert.equal(ui.pulling(), false);
});

test("Load hands the pulled model's path to the existing load path; Remove updates the list", async () => {
  let listed = [MODEL];
  const { invoke, ui, loaded } = setup({
    pulled_models: () => listed,
    remove_pulled_model: () => { listed = []; return []; }
  });
  await settle();
  const buttons = descendants(ui.elements.list).filter((e) => e.tagName === "BUTTON");
  assert.deepEqual(buttons.map((b) => b.textContent), ["Load", "Remove"]);
  buttons[0].click();
  assert.deepEqual(loaded, ["/store/org/repo/m.gguf"]);
  buttons[1].click();
  await settle();
  const rm = invoke.calls.find((c) => c.cmd === "remove_pulled_model");
  assert.equal(rm.args.reference, "org/repo:m.gguf");
  assert.equal(ui.models().length, 0);
  assert.equal(ui.elements.note.textContent, "Removed org/repo:m.gguf.");
});

test("index.html loads model-pull.js and its stylesheet", () => {
  const html = fs.readFileSync(path.join(DIST, "index.html"), "utf8");
  assert.match(html, /<script src="model-pull\.js"><\/script>/);
  assert.match(html, /<link rel="stylesheet" href="model-pull\.css">/);
  assert.ok(html.indexOf('src="app.js"') < html.indexOf('src="model-pull.js"'));
});

test("only the Pull click handler invokes pull_model", () => {
  const src = fs.readFileSync(path.join(DIST, "model-pull.js"), "utf8");
  const hits = src.split("\n").map((l, i) => [i, l]).filter(([, l]) => l.includes('invoke("pull_model"'));
  assert.equal(hits.length, 1);
  const before = src.slice(0, src.indexOf('invoke("pull_model"'));
  const lastHandler = before.lastIndexOf("addEventListener");
  assert.match(before.slice(lastHandler - 8, lastHandler + 60), /pullBtn\.addEventListener\("click"/);
  for (const f of fs.readdirSync(DIST).filter((n) => n.endsWith(".js") && n !== "model-pull.js")) {
    assert.equal(fs.readFileSync(path.join(DIST, f), "utf8").includes("pull_model"), false, f);
  }
});

test("capabilities add only the four model commands; CSP gains no origin", () => {
  const caps = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "capabilities", "default.json"), "utf8"));
  const added = caps.permissions.filter((p) => /pull|pulled/.test(p));
  assert.deepEqual(added.sort(), ["allow-cancel-model-pull", "allow-pull-model", "allow-pulled-models", "allow-remove-pulled-model"]);
  assert.equal(caps.permissions.some((p) => /^(fs|shell|http):/.test(p) || p.includes("*")), false);
  const conf = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "tauri.conf.json"), "utf8"));
  assert.equal(
    conf.app.security.csp,
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self' ipc: http://ipc.localhost"
  );
});

test("Remove is disabled while a pull runs and enabled again afterwards", async () => {
  let resolvePull;
  const { invoke, ui } = setup({
    pulled_models: () => [MODEL],
    pull_model: () => new Promise((r) => { resolvePull = r; })
  });
  await settle();
  const removeButtons = () => descendants(ui.elements.list).filter((e) => e.tagName === "BUTTON" && e.textContent === "Remove");
  assert.equal(removeButtons().length, 1);
  assert.equal(removeButtons()[0].disabled, false);
  ui.elements.model.value = "org/repo:m.gguf";
  ui.elements.pull.click();
  await settle();
  assert.equal(ui.pulling(), true);
  assert.equal(removeButtons()[0].disabled, true);
  removeButtons()[0].click();
  await settle();
  assert.equal(invoke.cmds().includes("remove_pulled_model"), false);
  resolvePull({ reference: "org/repo:m.gguf", cancelled: false });
  await settle();
  assert.equal(ui.pulling(), false);
  assert.equal(removeButtons()[0].disabled, false);
});

test("a Cancel that arrives before the pull is registered is asked again", async () => {
  let resolvePull;
  let answers = [false, false, true];
  const { invoke, ui } = setup({
    pull_model: () => new Promise((r) => { resolvePull = r; }),
    cancel_model_pull: () => answers.shift()
  });
  await settle();
  ui.elements.model.value = "org/repo:m.gguf";
  ui.elements.pull.click();
  await settle();
  ui.elements.cancel.click();
  await settle();
  assert.equal(ui.elements.progress.textContent, "Cancelling...");
  await new Promise((r) => setTimeout(r, 250));
  assert.equal(invoke.cmds().filter((c) => c === "cancel_model_pull").length, 3);
  resolvePull({ reference: "org/repo:m.gguf", cancelled: true });
  await settle();
  assert.match(ui.elements.note.textContent, /Pull cancelled/);
});
