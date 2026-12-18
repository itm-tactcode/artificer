// node --test desktop/tests/  (no dependencies)
// 0.1.2: the server's context_length_exceeded texts still give the
// desktop's "too long for the model" reset, non-stream (the error body's message) and
// streaming (the final chunk's error.message, read by thinking.js readDone). The texts are
// the server's own, pinned in crates/server/src/routes/overflow.rs
// `too_long_texts_start_with_the_desktops_words`.
const test = require("node:test");
const assert = require("node:assert/strict");
const s = require("../dist/app-state.js");
const t = require("../dist/thinking.js");

const TEXTS = [
  "context length exceeded: the latest message is too long for the context: 3039 tokens with the system messages, plus 256 reserved for the reply, is more than n_ctx=2048",
  "context length exceeded: the chat no longer fits the context: 2100 prompt tokens, plus 256 reserved for the reply, is more than n_ctx=2048; shorten the chat, or send \"overflow\": \"drop\" (or \"compress\" with a context of 4,096 or more)",
  "context length exceeded: the messages are too long for the context: 2100 prompt tokens, plus 256 reserved for the reply, is more than n_ctx=2048",
];

test("non-stream: a 0.1.2 server's too-long 400 gives the too-long reset", () => {
  for (const message of TEXTS) {
    const body = { error: { message, type: "invalid_request_error", code: "context_length_exceeded" } };
    assert.equal(s.resetKind(body.error.message, true), "too-long", message);
  }
});

test("stream: the error final chunk gives the too-long reset", () => {
  for (const message of TEXTS) {
    const done = t.readDone({
      finish_reason: "error",
      choices: [{ index: 0, delta: {}, finish_reason: null }],
      error: { message, type: "invalid_request_error", code: "context_length_exceeded" },
    });
    assert.equal(done.finishReason, "error");
    assert.equal(s.resetKind(done.errorMessage, true), "too-long", message);
  }
});
