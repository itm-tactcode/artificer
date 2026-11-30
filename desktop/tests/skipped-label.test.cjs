// node --test desktop/tests/  (no dependencies)
// 0.1.2 server: a Skip during the summary is reported as compress_fallback "skipped"
// apart from a Stop's "cancelled". Both read as "Compressing was skipped" in the window.
const test = require("node:test");
const assert = require("node:assert/strict");
const s = require("../dist/app-state.js");

test("a skipped fallback gets the skipped note, like cancelled", () => {
  const skipped = "Compressing was skipped. Earlier messages are no longer sent to the model.";
  assert.equal(s.fallbackNote("skipped"), skipped);
  assert.equal(s.fallbackNote("cancelled"), skipped);
  assert.equal(s.fallbackNote("over_budget"), "Couldn\u2019t compress, so the oldest messages were dropped instead.");
});
