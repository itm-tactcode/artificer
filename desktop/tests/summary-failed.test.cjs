// node --test desktop/tests/  (no dependencies)
// 0.1.2 server (summary-failed notice): a turn whose summarizer failed carries summary_failed on
// the final chunk; the window shows one note for it, unless a fallback note is shown.
const test = require("node:test");
const assert = require("node:assert/strict");
const s = require("../dist/app-state.js");

test("summary_failed gets the one notice string", () => {
  assert.equal(
    s.SUMMARY_FAILED_NOTE,
    "Some earlier messages couldn't be summarized and were left out, so the model can't see them."
  );
  assert.equal(s.summaryFailedNote({ summary_failed: true }), s.SUMMARY_FAILED_NOTE);
  assert.equal(
    s.summaryFailedNote({ summary_failed: true, compressed: { summary: "FACTS: x.", kept_messages: 2 } }),
    s.SUMMARY_FAILED_NOTE
  );
});

test("no notice without the flag, or when a fallback note already shows", () => {
  assert.equal(s.summaryFailedNote({}), "");
  assert.equal(s.summaryFailedNote(null), "");
  assert.equal(s.summaryFailedNote({ summary_failed: false }), "");
  assert.equal(s.summaryFailedNote({ summary_failed: "yes" }), "");
  assert.equal(s.summaryFailedNote({ summary_failed: true, compress_fallback: "error" }), "");
});
