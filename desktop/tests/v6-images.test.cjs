// node --test desktop/tests/  (no dependencies)
// 0.2.0 Vision V6: images.js state helpers (attach, paste, drop, per-image errors, "Reading
// image...", the text-only history with "[image not stored]").
const test = require("node:test");
const assert = require("node:assert/strict");
const I = require("../dist/images.js");

const PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==";
const JPEG = "data:image/jpeg;base64,/9j/4AAQSkZJRg==";
const GIF = "data:image/gif;base64,R0lGODlhAQABAAAAACw=";

test("attach: ready images keep their data URL; limits are the server's defaults", () => {
  assert.equal(I.MAX_IMAGES, 4);
  assert.equal(I.MAX_IMAGE_BYTES, 8 * 1024 * 1024);
  let s = I.empty();
  s = I.add(s, { name: "a.png", dataUrl: PNG, size: 100 });
  s = I.add(s, { name: "b.jpg", dataUrl: JPEG });
  assert.deepEqual(I.ready(s).map((i) => i.name), ["a.png", "b.jpg"]);
  assert.equal(I.ready(s)[0].dataUrl, PNG);
  assert.equal(s.items[0].error, null);
});

test("per-image errors: type, size, count and unreadable stay in the strip with their reason", () => {
  let s = I.empty();
  s = I.add(s, { name: "x.gif", type: "image/gif", size: 10 });
  s = I.add(s, { name: "y.gif", dataUrl: GIF });
  s = I.add(s, { name: "big.png", type: "image/png", size: I.MAX_IMAGE_BYTES + 1, reading: true });
  s = I.add(s, { name: "fake.png", dataUrl: "data:image/png;base64,SGVsbG8=" }); // "Hello", not a PNG
  s = I.add(s, { name: "bad", error: "This image could not be read." });
  assert.deepEqual(s.items.map((i) => i.error), [I.TYPE_ERROR, I.TYPE_ERROR, I.SIZE_ERROR, I.TYPE_ERROR, I.READ_ERROR]);
  assert.equal(I.ready(s).length, 0);
  for (let k = 0; k < 4; k++) s = I.add(s, { name: "ok" + k + ".png", dataUrl: PNG });
  s = I.add(s, { name: "fifth.png", dataUrl: PNG });
  assert.equal(I.ready(s).length, 4, "refused images do not use up the limit");
  assert.equal(s.items[s.items.length - 1].error, I.COUNT_ERROR);
  // A reading image counts toward the limit too.
  let r = I.empty();
  for (let k = 0; k < 4; k++) r = I.add(r, { name: "p" + k, type: "image/png", size: 5, reading: true });
  r = I.add(r, { name: "p5", type: "image/png", size: 5, reading: true });
  assert.equal(r.items[4].error, I.COUNT_ERROR);
});

test("Reading image...: Send waits for every read; a finished read becomes a thumbnail or an error", () => {
  assert.equal(I.READING, "Reading image...");
  let s = I.add(I.empty(), { name: "paste.png", type: "image/png", size: 50, reading: true });
  const id = s.items[0].id;
  assert.equal(I.isReading(s), true);
  assert.equal(I.canSend(s, "hello"), false, "no send while an image is reading");
  s = I.finishReading(s, id, PNG, null);
  assert.equal(I.isReading(s), false);
  assert.equal(I.canSend(s, ""), true, "an image-only message can be sent");
  let t = I.add(I.empty(), { name: "q.png", type: "image/png", size: 50, reading: true });
  t = I.finishReading(t, t.items[0].id, null, "This image could not be read.");
  assert.equal(t.items[0].error, I.READ_ERROR);
  assert.equal(I.canSend(t, ""), false);
  assert.equal(I.canSend(t, "text"), true);
  // A removed image's late read is ignored.
  let u = I.add(I.empty(), { name: "r.png", type: "image/png", size: 5, reading: true });
  const rid = u.items[0].id;
  u = I.remove(u, rid);
  u = I.finishReading(u, rid, PNG, null);
  assert.equal(u.items.length, 0);
});

test("history: text only, one [image not stored] per image, never image data", () => {
  assert.equal(I.NOT_STORED, "image not stored");
  assert.equal(I.historyText("what is this?", 1), "what is this?\n[image not stored]");
  assert.equal(I.historyText("", 2), "[image not stored] [image not stored]");
  assert.equal(I.historyText("plain", 0), "plain");
  assert.equal(I.isTextOnly([{ role: "user", content: I.historyText("a", 1) }]), true);
  assert.equal(I.isTextOnly([{ role: "user", content: "x " + PNG }]), false);
});

test("server errors map to the image they name (images are the first parts)", () => {
  const body = JSON.stringify({ error: { message: "messages[2].content[1]: image is 9000x8 pixels; the limit is 8192 pixels per side", type: "invalid_request_error" } });
  assert.deepEqual(I.serverError("HTTP 400: " + body, ["a.png", "b.png"]), {
    index: 1,
    text: "Image 2 (b.png): image is 9000x8 pixels; the limit is 8192 pixels per side"
  });
  assert.deepEqual(I.serverError("HTTP 400: " + JSON.stringify({ error: { message: "image 0: the PNG data is truncated" } }), ["a.png"]), {
    index: 0,
    text: "Image 1 (a.png): the PNG data is truncated"
  });
  const np = I.serverError("HTTP 400: " + JSON.stringify({ error: { message: "this model does not accept images: no vision projector is loaded (start the server with --mmproj)" } }), []);
  assert.equal(np.index, null);
  assert.equal(np.text, I.NO_PROJECTOR);
  assert.equal(I.serverError("HTTP 400: request has 5 images; the limit is 4", []).text, I.COUNT_ERROR);
  assert.equal(I.serverError("connection refused", []), null);
  // A cut-off body still yields its message.
  assert.equal(I.serverError('HTTP 400: {"error":{"message":"messages[0].content[0]: bad', ["z.png"]).text, "Image 1 (z.png): bad");
});

test("paste and drop: image files from the clipboard, every file from a drop", () => {
  const png = { name: "a.png", type: "image/png" };
  const cd = {
    items: [
      { kind: "string", type: "text/plain", getAsFile: () => null },
      { kind: "file", type: "image/png", getAsFile: () => png },
      { kind: "file", type: "application/pdf", getAsFile: () => ({ name: "x.pdf" }) }
    ]
  };
  assert.deepEqual(I.clipboardFiles(cd), [png]);
  assert.deepEqual(I.clipboardFiles({ items: [], files: [png, { type: "text/plain" }] }), [png]);
  assert.deepEqual(I.clipboardFiles(null), []);
  const gif = { name: "b.gif", type: "image/gif" };
  assert.deepEqual(I.dropFiles({ files: [png, gif] }), [png, gif]);
  assert.deepEqual(I.dropFiles(null), []);
});

test("readFile: resolves with the data URL, an error, or aborted after Stop", async () => {
  class Reader {
    readAsDataURL(f) { this.t = setTimeout(() => { if (f.fail) this.onerror(); else { this.result = f.url; this.onload(); } }, 5); }
    abort() { clearTimeout(this.t); this.onabort(); }
  }
  assert.deepEqual(await I.readFile({ url: PNG }, Reader).promise, { dataUrl: PNG });
  assert.deepEqual(await I.readFile({ fail: true }, Reader).promise, { error: I.READ_ERROR });
  const r = I.readFile({ url: PNG }, Reader);
  r.abort();
  assert.deepEqual(await r.promise, { aborted: true });
  assert.deepEqual(await I.readFile({}, null).promise, { error: I.READ_ERROR });
});

test("magic bytes decide PNG or JPEG, not the declared type", () => {
  assert.equal(I.dataUrlProblem(PNG), null);
  assert.equal(I.dataUrlProblem(JPEG), null);
  assert.equal(I.dataUrlProblem("data:image/jpeg;base64,iVBORw0KGgo="), null);
  assert.equal(I.dataUrlProblem(GIF), I.TYPE_ERROR);
  assert.equal(I.dataUrlProblem("https://example.com/a.png"), I.READ_ERROR);
  assert.equal(I.dataUrlProblem("data:image/png;base64,"), I.READ_ERROR);
});

test("N1/V6-02: 0-based bridge image errors map to the exact image (including single-image sends)", () => {
  assert.deepEqual(
    I.serverError("image 0: Only PNG or JPEG images can be attached.", ["photo.jpg"]),
    { index: 0, text: "Image 1 (photo.jpg): Only PNG or JPEG images can be attached." }
  );
  assert.deepEqual(
    I.serverError("image 1: This image is over 8 MiB.", ["a.png", "big.jpg"]),
    { index: 1, text: "Image 2 (big.jpg): This image is over 8 MiB." }
  );
});
