// The pull panel against a DOM that exposes only standard properties.
const test = require("node:test");
const assert = require("node:assert/strict");
const P = require("../dist/model-pull.js");

class DomNode {
  #parent = null;
  #children = [];
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.attrs = {};
    this.listeners = {};
    this.className = "";
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.text = "";
  }
  get parentNode() { return this.#parent; }
  get childNodes() { return this.#children.slice(); }
  get nextSibling() {
    if (!this.#parent) return null;
    const siblings = this.#parent.#children;
    return siblings[siblings.indexOf(this) + 1] || null;
  }
  get textContent() { return this.text + this.#children.map((c) => c.textContent).join(""); }
  set textContent(v) {
    for (const c of this.#children) c.#parent = null;
    this.#children = [];
    this.text = String(v);
  }
  #detach() {
    if (this.#parent) {
      const list = this.#parent.#children;
      list.splice(list.indexOf(this), 1);
      this.#parent = null;
    }
  }
  appendChild(c) { c.#detach(); c.#parent = this; this.#children.push(c); return c; }
  insertBefore(c, ref) {
    c.#detach();
    const i = ref ? this.#children.indexOf(ref) : -1;
    c.#parent = this;
    if (i < 0) this.#children.push(c); else this.#children.splice(i, 0, c);
    return c;
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); }
  click() { if (!this.disabled) for (const f of this.listeners.click || []) f({ type: "click", preventDefault() {} }); }
  querySelectorAll(sel) {
    const m = /^([a-z]+)\.([a-z0-9-]+)$/.exec(sel);
    if (!m) throw new SyntaxError("unsupported selector: " + sel);
    const found = [];
    const walk = (n) => {
      for (const c of n.childNodes) {
        if (c.tagName === m[1].toUpperCase() && c.className.split(/\s+/).includes(m[2])) found.push(c);
        walk(c);
      }
    };
    walk(this);
    return found;
  }
}

// Test-side inspection. The panel receives only the wrapped nodes below.
const fixture = new WeakMap();
const ALLOWED = new Set([
  "parentNode", "nextSibling", "childNodes", "textContent", "appendChild",
  "insertBefore", "setAttribute", "removeAttribute", "addEventListener",
  "click", "querySelectorAll", "className", "hidden", "disabled", "value", "tagName"
]);

test("the panel mounts, lists models and starts a pull using only standard DOM members", async () => {
  const unknown = [];
  const cache = new WeakMap();
  const unwrap = (x) => (x && typeof x === "object" && fixture.has(x) ? fixture.get(x) : x);
  function expose(n) {
    if (!n) return n;
    if (cache.has(n)) return cache.get(n);
    const p = new Proxy(Object.create(null), {
      get(_, k) {
        if (k === "then") return undefined;
        if (!ALLOWED.has(k)) {
          unknown.push(String(k));
          throw new TypeError("non-standard DOM member: " + String(k));
        }
        const v = n[k];
        if (typeof v === "function") {
          return (...args) => {
            const r = v.apply(n, args.map(unwrap));
            if (k === "querySelectorAll") return r.map(expose);
            return expose(r);
          };
        }
        if (k === "childNodes") return v.map(expose);
        return v instanceof DomNode ? expose(v) : v;
      },
      set(_, k, v) {
        if (!ALLOWED.has(k)) {
          unknown.push(String(k));
          throw new TypeError("non-standard DOM member: " + String(k));
        }
        n[k] = v;
        return true;
      }
    });
    cache.set(n, p);
    fixture.set(p, n);
    return p;
  }

  const parent = new DomNode("div");
  const anchor = parent.appendChild(new DomNode("div"));
  const created = [];
  const doc = {
    createElement(tag) { const n = new DomNode(tag); created.push(n); return expose(n); },
    querySelector() { return null; },
    getElementById() { return null; }
  };
  const strictDoc = new Proxy(doc, {
    get(t, k) {
      if (!(k in t)) { unknown.push(String(k)); throw new TypeError("unknown document member: " + String(k)); }
      return t[k];
    }
  });
  const calls = [];
  let finish;
  const model = { reference: "other/repo:n.gguf", path: "/store/other/repo/n.gguf", present: true };
  const invoke = (cmd, args) => {
    calls.push({ cmd, args });
    if (cmd === "pulled_models") return Promise.resolve([model]);
    if (cmd === "pull_model") return new Promise((r) => { finish = r; });
    return Promise.reject("unexpected command " + cmd);
  };
  const ui = P.mount({ document: strictDoc, invoke, anchor: expose(anchor) });
  const settle = async () => { for (let i = 0; i < 6; i++) await new Promise((r) => setImmediate(r)); };
  await settle();

  assert.equal(anchor.nextSibling.className, "model-pull");
  assert.equal(ui.models().length, 1);
  const remove = created.find((n) => n.className === "model-pull-remove");
  assert.ok(remove);
  assert.equal(remove.disabled, false);
  assert.deepEqual(calls.map((c) => c.cmd), ["pulled_models"]);

  created.find((n) => n.attrs.id === "model-pull-model").value = "org/repo:m.gguf";
  created.find((n) => n.className === "model-pull-start").click();
  await settle();
  const pulls = calls.filter((c) => c.cmd === "pull_model");
  assert.equal(pulls.length, 1);
  assert.equal(pulls[0].args.model, "org/repo:m.gguf");
  assert.equal(remove.disabled, true);

  finish({ reference: "org/repo:m.gguf", cancelled: false });
  await settle();
  const after = created.filter((n) => n.className === "model-pull-remove").pop();
  assert.equal(after.disabled, false);
  assert.deepEqual(unknown, []);
});
