// node --test desktop/tests/  (no dependencies)
// 0.2.0 Vision V6 in the whole window (dist/*.js with images.js, in a minimal fake DOM with a fake
// Tauri bridge): attach by picker, paste, drag-drop, thumbnails, per-image errors, "Reading
// image..." with Stop, the text-only history with "[image not stored]", and the Projector control.
// The fake DOM is a copy of launch-caps.test.cjs's (that file is not changed), plus the weights row.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const DIST = path.join(__dirname, "..", "dist");
const MODEL = "SmolVLM-256M-Instruct-Q8_0";
const WEIGHTS = "/models/" + MODEL + ".gguf";
const PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==";
const JPEG = "data:image/jpeg;base64,/9j/4AAQSkZJRg==";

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

/* index.html's window, reduced to the elements app.js and images.js look up. */
function buildDocument() {
  const h = (tag, attrs, kids) => { const e = new Element(tag, attrs); (kids || []).forEach((k) => e.appendChild(k)); return e; };
  const body = h("body", {}, [
    h("span", { class: "health-pip" }), h("span", { "data-health-model": "" }), h("span", { "data-health-runtime": "" }),
    h("span", { "data-health-endpoint": "" }), h("span", { "data-health-note": "" }),
    h("div", { class: "weights" }, [
      h("span", { class: "weights-path", "data-weights-path": "" }), h("span", { "data-weights-status": "" }),
      h("span", { "data-backend-badge": "" }), h("button", { class: "weights-change" })
    ]),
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

/* A FileReader that reads a fake File's data URL after a short delay (or fails). */
class FakeReader {
  readAsDataURL(f) {
    this.t = setTimeout(() => {
      if (f.fail) this.onerror();
      else { this.result = f.url; this.onload(); }
    }, f.delay || 10);
  }
  abort() { clearTimeout(this.t); if (this.onabort) this.onabort(); }
}

function boot() {
  const calls = [];
  const sends = []; // chat_stream / chat_stream_images, args as the bridge gets them
  const pending = []; // held chat_stream_images: { args, resolve, reject }
  const picks = []; // pick_images replies, oldest first
  const mmprojPicks = [];
  let holdImages = false;
  let releaseErr = null;
  class Channel { constructor() { this.onmessage = null; } toJSON() { return "channel"; } }
  const wire = (args) => JSON.parse(JSON.stringify(args));
  const replies = {
    runtime_probe: () => null,
    client_caps: () => ({ stream: true, loaded_model: true }),
    loaded_model: () => MODEL,
    loaded_model_info: () => ({ id: MODEL, template_opens_think: false }),
    check_health: () => ({ status: "ok", backend: { active: "cpu" } }),
    local_weight_files: () => [],
    smoke_prompt: () => "",
    runtime_ensure: () => ({ endpoint: "127.0.0.1:54289", reused: false, loaded: true, model: MODEL }),
    stop_stream: () => ({ requested: true, server_ack: true, dropped: false }),
    pick_images: () => picks.shift() || [],
    pick_mmproj: () => (mmprojPicks.length ? mmprojPicks.shift() : null),
    clear_mmproj: () => null,
    vision_release_runtime: () => { if (releaseErr) throw new Error(releaseErr); return null; },
    chat_stream: (args) => {
      sends.push({ cmd: "chat_stream", args: wire(args) });
      args.onDelta.onmessage("plain answer");
      return { content: "plain answer", model: MODEL, finish_reason: "stop" };
    },
    chat_stream_images: (args) => {
      sends.push({ cmd: "chat_stream_images", args: wire(args) });
      if (holdImages) return new Promise((resolve, reject) => pending.push({ args, resolve, reject }));
      args.onDelta.onmessage("a red square");
      return { content: "a red square", model: MODEL, finish_reason: "stop" };
    }
  };
  const win = {
    console, setTimeout, clearTimeout, setInterval, clearInterval, Date, Math, JSON, Promise, Error, String, RegExp, Object, Array, Number,
    performance: { now: () => Date.now() },
    requestAnimationFrame: (fn) => setTimeout(fn, 0),
    addEventListener() {},
    FileReader: FakeReader,
    __TAURI__: {
      core: {
        Channel,
        invoke: (cmd, args) => {
          calls.push({ cmd, args: args ? wire(Object.assign({}, args, { onDelta: undefined })) : null });
          if (!replies[cmd]) return Promise.reject(new Error("unknown command " + cmd));
          try { return Promise.resolve(replies[cmd](args || {})); } catch (e) { return Promise.reject(e); }
        }
      },
      event: { listen: () => Promise.resolve(() => {}) }
    }
  };
  win.window = win;
  win.document = buildDocument();
  vm.createContext(win);
  for (const f of ["metrics.js", "thinking.js", "app-state.js", "runtime-watch.js", "images.js", "app.js"]) {
    vm.runInContext(fs.readFileSync(path.join(DIST, f), "utf8"), win, { filename: f });
  }
  const doc = win.document;
  const q = (s) => doc.querySelector(s);
  const fire = (el, type, ev) => {
    const e = Object.assign({ prevented: false, preventDefault() { e.prevented = true; } }, ev || {});
    (el.listeners[type] || []).forEach((fn) => fn(e));
    return e;
  };
  return {
    calls, sends, pending, picks, mmprojPicks, doc, q, fire,
    hold(on) { holdImages = on; },
    failRelease(msg) { releaseErr = msg; },
    cmds() { return calls.map((c) => c.cmd); },
    load(p) { doc.getElementById("weights-path-input").value = p; q(".weights-load").click(); },
    send(text) { q("textarea").value = text; q(".composer-send").click(); },
    figures() { return doc.querySelectorAll(".attachment"); },
    lastAssistant() { const a = doc.querySelectorAll(".turn-assistant"); return a[a.length - 1] || null; }
  };
}

const settle = (ms) => new Promise((r) => setTimeout(r, ms || 20));
const REPLY_MS = 1200; // startStream's 80 ms start and finishStream's 900 ms hold

async function loaded() {
  const w = boot();
  await settle();
  w.load(WEIGHTS);
  await settle(50);
  assert.equal(w.q("textarea").disabled, false, "model loaded");
  return w;
}

test("images.js adds Attach, the strip and Projector; Attach waits for a model", async () => {
  const w = boot();
  await settle();
  const attach = w.q(".composer-attach");
  assert.ok(attach, "attach button");
  assert.equal(attach.disabled, true, "no model yet");
  assert.ok(w.q(".attachments"));
  assert.equal(w.q(".attachments").hidden, true);
  assert.ok(w.q(".projector-change"));
  assert.equal(w.q(".projector-name").textContent, "No image projector");
  assert.equal(w.cmds().some((c) => /image|mmproj|vision/.test(c)), false, "no image command at launch");
  w.load(WEIGHTS);
  await settle(50);
  assert.equal(attach.disabled, false);
});

test("attach by picker: thumbnails for good images, an error for the rest", async () => {
  const w = await loaded();
  w.picks.push([
    { name: "cat.png", bytes: 120, data_url: PNG },
    { name: "anim.gif", bytes: 50, error: "Only PNG or JPEG images can be attached." }
  ]);
  w.q(".composer-attach").click();
  await settle();
  const figs = w.figures();
  assert.equal(figs.length, 2);
  assert.equal(w.q(".attachments").hidden, false);
  const img = figs[0].querySelector("img");
  assert.equal(img.getAttribute("src"), PNG, "thumbnail is the data URL (img-src data:)");
  assert.equal(img.getAttribute("alt"), "cat.png");
  assert.equal(figs[1].getAttribute("data-state"), "error");
  const err = figs[1].querySelector(".attachment-error");
  assert.equal(err.textContent, "Only PNG or JPEG images can be attached.");
  assert.equal(err.getAttribute("role"), "alert");
  // Remove drops it.
  figs[1].querySelector(".attachment-remove").click();
  assert.equal(w.figures().length, 1);
});

test("paste: an image file shows Reading image... then its thumbnail; text paste is left alone", async () => {
  const w = await loaded();
  const file = { name: "", type: "image/png", size: 64, url: PNG, delay: 40 };
  const ev = w.fire(w.q("textarea"), "paste", { clipboardData: { items: [{ kind: "file", type: "image/png", getAsFile: () => file }] } });
  assert.equal(ev.prevented, true);
  assert.equal(w.q(".attach-status").textContent, "Reading image...");
  assert.equal(w.q(".attach-status").hidden, false);
  assert.equal(w.figures()[0].getAttribute("data-state"), "reading");
  // No send while an image is still reading.
  w.send("too soon");
  await settle(100);
  assert.equal(w.sends.length, 0);
  assert.equal(w.figures()[0].getAttribute("data-state"), "ready");
  assert.equal(w.q(".attach-status").hidden, true);
  assert.equal(w.figures()[0].querySelector("img").getAttribute("src"), PNG);
  const textPaste = w.fire(w.q("textarea"), "paste", { clipboardData: { items: [{ kind: "string", type: "text/plain" }] } });
  assert.equal(textPaste.prevented, false);
});

test("drag-drop: files dropped on the composer are attached, non-images refused", async () => {
  const w = await loaded();
  const over = w.fire(w.q(".composer"), "dragover", { dataTransfer: { types: ["Files"] } });
  assert.equal(over.prevented, true);
  assert.ok(w.q(".composer").classList.contains("drop-target"));
  w.fire(w.q(".composer"), "drop", {
    dataTransfer: {
      types: ["Files"],
      files: [
        { name: "photo.jpg", type: "image/jpeg", size: 900, url: JPEG },
        { name: "doc.pdf", type: "application/pdf", size: 10 },
        { name: "huge.png", type: "image/png", size: 9 * 1024 * 1024 }
      ]
    }
  });
  assert.equal(w.q(".composer").classList.contains("drop-target"), false);
  await settle(40);
  const figs = w.figures();
  assert.equal(figs.length, 3);
  assert.equal(figs[0].getAttribute("data-state"), "ready");
  assert.equal(figs[1].querySelector(".attachment-error").textContent, "Only PNG or JPEG images can be attached.");
  assert.equal(figs[2].querySelector(".attachment-error").textContent, "This image is over 8 MiB.");
});

test("a fifth image is refused in the strip", async () => {
  const w = await loaded();
  w.picks.push([1, 2, 3, 4, 5].map((k) => ({ name: "i" + k + ".png", bytes: 10, data_url: PNG })));
  w.q(".composer-attach").click();
  await settle();
  const figs = w.figures();
  assert.equal(figs.length, 5);
  assert.equal(figs[4].querySelector(".attachment-error").textContent, "Only 4 images can go with one message.");
});

test("send with images: data URLs ride beside a text-only history; the transcript keeps no picture", async () => {
  const w = await loaded();
  w.picks.push([{ name: "cat.png", bytes: 120, data_url: PNG }]);
  w.q(".composer-attach").click();
  await settle();
  w.send("what is this?");
  await settle(REPLY_MS);
  assert.equal(w.sends.length, 1);
  const s = w.sends[0];
  assert.equal(s.cmd, "chat_stream_images");
  assert.deepEqual(s.args.images, [PNG]);
  assert.deepEqual(s.args.messages, [{ role: "user", content: "what is this?" }]);
  assert.equal(w.figures().length, 0, "the strip empties at send");
  const user = w.doc.querySelectorAll(".turn-user")[0];
  assert.equal(user.querySelector("img"), null, "no thumbnail kept in the transcript");
  assert.equal(user.querySelector(".turn-image").textContent, "cat.png \u00b7 image not stored");
  assert.equal(w.lastAssistant().querySelector("p").textContent, "a red square");
  // The next turn's history is text only, with the placeholder.
  w.send("and its color?");
  await settle(REPLY_MS);
  const next = w.sends[1];
  assert.equal(next.cmd, "chat_stream");
  assert.deepEqual(next.args.messages, [
    { role: "user", content: "what is this?\n[image not stored]" },
    { role: "assistant", content: "a red square" },
    { role: "user", content: "and its color?" }
  ]);
  assert.equal(JSON.stringify(next.args).includes("base64"), false);
});

test("an image-only message is sent with an empty text turn and kept as the placeholder", async () => {
  const w = await loaded();
  w.picks.push([{ name: "a.png", bytes: 10, data_url: PNG }, { name: "b.jpg", bytes: 10, data_url: JPEG }]);
  w.q(".composer-attach").click();
  await settle();
  w.send("");
  await settle(REPLY_MS);
  assert.equal(w.sends.length, 1);
  assert.deepEqual(w.sends[0].args.messages, [{ role: "user", content: "" }]);
  assert.deepEqual(w.sends[0].args.images, [PNG, JPEG]);
  w.send("ok");
  await settle(REPLY_MS);
  assert.equal(w.sends[1].args.messages[0].content, "[image not stored] [image not stored]");
});

test("Reading image... while the server reads; Stop goes through stop_stream", async () => {
  const w = await loaded();
  w.hold(true);
  w.picks.push([{ name: "cat.png", bytes: 120, data_url: PNG }]);
  w.q(".composer-attach").click();
  await settle();
  w.send("describe");
  await settle(150);
  const view = w.lastAssistant();
  const note = view.querySelector(".stream-note");
  assert.equal(note.textContent, "Reading image...");
  assert.ok(note.hasAttribute("data-reading"));
  assert.equal(w.q(".composer-send").getAttribute("aria-label"), "Stop generating");
  w.q(".composer-send").click(); // Stop
  await settle();
  assert.ok(w.cmds().includes("stop_stream"));
  w.pending[0].resolve({ content: "", model: MODEL, finish_reason: "user" });
  await settle(200);
  assert.equal(w.q(".composer-send").hasAttribute("aria-label"), false, "back to Send");
  // Stopped before any answer: the turn leaves the history (as any Stop before a reply).
  w.hold(false);
  w.send("next");
  await settle(REPLY_MS);
  assert.deepEqual(w.sends[w.sends.length - 1].args.messages, [{ role: "user", content: "next" }]);
});

test("the first delta replaces Reading image...", async () => {
  const w = await loaded();
  w.hold(true);
  w.picks.push([{ name: "cat.png", bytes: 120, data_url: PNG }]);
  w.q(".composer-attach").click();
  await settle();
  w.send("describe");
  await settle(150);
  w.pending[0].args.onDelta.onmessage("A ");
  const note = w.lastAssistant().querySelector(".stream-note");
  assert.notEqual(note.textContent, "Reading image...");
  assert.equal(note.hasAttribute("data-reading"), false);
  w.pending[0].resolve({ content: "A cat", model: MODEL, finish_reason: "stop" });
  await settle(REPLY_MS);
});

test("a per-image server error puts the images back, the named one marked", async () => {
  const w = await loaded();
  w.hold(true);
  w.picks.push([{ name: "ok.png", bytes: 10, data_url: PNG }, { name: "wide.png", bytes: 10, data_url: PNG }]);
  w.q(".composer-attach").click();
  await settle();
  w.send("compare");
  await settle(150);
  const body = JSON.stringify({ error: { message: "messages[0].content[1]: image is 9000x8 pixels; the limit is 8192 pixels per side" } });
  w.pending[0].reject("HTTP 400: " + body);
  await settle(100);
  const figs = w.figures();
  assert.equal(figs.length, 2);
  assert.equal(figs[0].getAttribute("data-state"), "ready");
  assert.equal(figs[1].getAttribute("data-state"), "error");
  assert.equal(figs[1].querySelector(".attachment-error").textContent, "Image 2 (wide.png): image is 9000x8 pixels; the limit is 8192 pixels per side");
  assert.equal(figs[1].querySelector("img"), null);
});

test("a model without a projector: the strip says to choose one", async () => {
  const w = await loaded();
  w.hold(true);
  w.picks.push([{ name: "cat.png", bytes: 10, data_url: PNG }]);
  w.q(".composer-attach").click();
  await settle();
  w.send("hi");
  await settle(150);
  w.pending[0].reject("HTTP 400: " + JSON.stringify({ error: { message: "this model does not accept images: no vision projector is loaded (start the server with --mmproj)" } }));
  await settle(100);
  const errs = w.doc.querySelectorAll(".attachment-error").map((e) => e.textContent);
  assert.ok(errs.some((t) => /Choose its image projector/.test(t)), errs.join(" | "));
});

test("Projector: the chosen file name shows, and the built-in runtime is started again with it", async () => {
  const w = await loaded();
  const ensuresBefore = w.cmds().filter((c) => c === "runtime_ensure").length;
  w.mmprojPicks.push("SmolVLM-256M-mmproj-Q8_0.gguf");
  w.q(".projector-change").click();
  await settle(80);
  assert.equal(w.q(".projector-name").textContent, "Projector: SmolVLM-256M-mmproj-Q8_0.gguf");
  assert.equal(w.q(".projector-clear").hidden, false);
  assert.ok(w.cmds().includes("vision_release_runtime"));
  assert.equal(w.cmds().filter((c) => c === "runtime_ensure").length, ensuresBefore + 1);
  const ensure = w.calls.filter((c) => c.cmd === "runtime_ensure").pop();
  assert.equal(ensure.args.path, WEIGHTS);
  // Cancel changes nothing.
  w.q(".projector-change").click();
  await settle(80);
  assert.equal(w.cmds().filter((c) => c === "vision_release_runtime").length, 1);
  // Clear.
  w.q(".projector-clear").click();
  await settle(80);
  assert.ok(w.cmds().includes("clear_mmproj"));
  assert.equal(w.q(".projector-name").textContent, "No image projector");
  assert.equal(w.cmds().filter((c) => c === "vision_release_runtime").length, 2);
});

test("no image command ever carries a file path from the window", async () => {
  const w = await loaded();
  w.picks.push([{ name: "cat.png", bytes: 120, data_url: PNG }]);
  w.q(".composer-attach").click();
  await settle();
  w.send("x");
  await settle(REPLY_MS);
  for (const c of w.calls.filter((c) => /image|mmproj|vision/.test(c.cmd))) {
    assert.equal(/\/models\/|[A-Za-z]:\\\\/.test(JSON.stringify(c.args || {})), false, c.cmd);
  }
});

test("N1/V6-02: 0-based bridge error restores a single bad image with its badge (and marks image 1 of 2)", async () => {
  const w = await loaded();
  w.hold(true);
  w.picks.push([{ name: "photo.jpg", bytes: 10, data_url: JPEG }]);
  w.q(".composer-attach").click();
  await settle();
  w.send("describe");
  await settle(150);
  w.pending.shift().reject("image 0: Only PNG or JPEG images can be attached.");
  await settle(100);
  let figs = w.figures();
  assert.equal(figs.length, 1);
  assert.equal(figs[0].getAttribute("data-state"), "error");
  assert.equal(figs[0].querySelector(".attachment-error").textContent, "Image 1 (photo.jpg): Only PNG or JPEG images can be attached.");

  // Clear and try 2 images where image 0 fails.
  figs[0].querySelector(".attachment-remove").click();
  w.picks.push([{ name: "photo.jpg", bytes: 10, data_url: JPEG }, { name: "good.png", bytes: 10, data_url: PNG }]);
  w.q(".composer-attach").click();
  await settle();
  w.send("compare");
  await settle(150);
  w.pending.shift().reject("image 0: Only PNG or JPEG images can be attached.");
  await settle(100);
  figs = w.figures();
  assert.equal(figs.length, 2);
  assert.equal(figs[0].getAttribute("data-state"), "error");
  assert.equal(figs[0].querySelector(".attachment-error").textContent, "Image 1 (photo.jpg): Only PNG or JPEG images can be attached.");
  assert.equal(figs[1].getAttribute("data-state"), "ready");
});

test("N2/V6-04: refused vision_release_runtime keeps the Projector label unchanged and shows the error", async () => {
  const w = await loaded();
  w.failRelease("This runtime was started outside Artificer; restart it with --mmproj to change the image projector.");
  w.mmprojPicks.push("SmolVLM-256M-mmproj-Q8_0.gguf");
  w.q(".projector-change").click();
  await settle(80);
  assert.equal(w.q(".projector-name").textContent, "No image projector");
  assert.equal(w.q(".projector-clear").hidden, true);
  assert.ok(/started outside Artificer/.test(w.q("[data-weights-note]").textContent));

  // If a projector was previously set and clear is later refused, the label stays on the old projector.
  w.failRelease(null);
  w.mmprojPicks.push("SmolVLM-256M-mmproj-Q8_0.gguf");
  w.q(".projector-change").click();
  await settle(80);
  assert.equal(w.q(".projector-name").textContent, "Projector: SmolVLM-256M-mmproj-Q8_0.gguf");
  w.failRelease("This runtime was started outside Artificer; restart it with --mmproj to change the image projector.");
  w.q(".projector-clear").click();
  await settle(80);
  assert.equal(w.q(".projector-name").textContent, "Projector: SmolVLM-256M-mmproj-Q8_0.gguf");
  assert.equal(w.q(".projector-clear").hidden, false);
});

test("N2/V6-04: Projector button is disabled while a reply is streaming", async () => {
  const w = await loaded();
  w.hold(true);
  w.picks.push([{ name: "cat.png", bytes: 10, data_url: PNG }]);
  w.q(".composer-attach").click();
  await settle();
  w.send("describe");
  await settle(150);
  assert.equal(w.q(".projector-change").disabled, true);
  w.mmprojPicks.push("SmolVLM-256M-mmproj-Q8_0.gguf");
  w.q(".projector-change").click();
  await settle(40);
  assert.equal(w.q(".projector-name").textContent, "No image projector");
  w.pending[0].resolve({ content: "done", model: MODEL, finish_reason: "stop" });
  await settle(REPLY_MS);
  assert.equal(w.q(".projector-change").disabled, false);
});
