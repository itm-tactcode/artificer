// node --test desktop/tests/  (no dependencies)
// The non-stream fallback (no client stream caps or no Channel) renders a reply through the
// same Thinking split and fold as a streamed one: `<think>…</think>` and Nemotron's bare
// `</think>` both fold, a plain reply stays plain. Reuses launch-caps' fake window; the
// window script is run with its stream branch turned off and a fixed chat_complete reply.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { boot, settle, WEIGHTS } = require("./launch-caps.test.cjs");

const SOURCE = fs.readFileSync(path.join(__dirname, "..", "dist", "app.js"), "utf8");
const STREAM_BRANCH = "if (caps.stream && tauri.core.Channel) {";
const CONTENT_LINE = 'var content = (turn && turn.content) || "";';

function fallbackSource(content) {
  assert.equal(SOURCE.split(STREAM_BRANCH).length, 2, "stream branch found once");
  assert.equal(SOURCE.split(CONTENT_LINE).length, 2, "fallback content line found once");
  return SOURCE.replace(STREAM_BRANCH, "if (false) {").replace(CONTENT_LINE, "var content = " + JSON.stringify(content) + ";");
}

async function fallbackReply(content) {
  const w = boot(fallbackSource(content));
  await settle();
  w.load(WEIGHTS);
  await settle();
  w.send("hi");
  await settle(100);
  assert.deepEqual(w.sends.map((s) => s.cmd), ["chat_complete"]);
  return w;
}

test("fallback reply with <think>…</think> folds into a collapsed Thinking", async () => {
  const w = await fallbackReply("<think>\nreasoning...\n</think>\nanswer");
  const a = w.lastAssistant();
  assert.equal(a.querySelector(".thinking").hidden, false);
  assert.equal(a.querySelector(".thinking-body").hidden, true);
  assert.equal(a.querySelector(".thinking-body").textContent, "reasoning...");
  assert.equal(a.querySelector(".thinking-toggle").getAttribute("aria-expanded"), "false");
  assert.match(a.querySelector(".thinking-label").textContent, /^Thought for /);
  assert.equal(a.querySelector("p").textContent, "answer");
  assert.equal(a.textContent.indexOf("<think>"), -1);
  assert.equal(a.textContent.indexOf("</think>"), -1);
});

test("fallback reply with Nemotron's bare </think> folds too", async () => {
  const w = await fallbackReply("reasoning...\n</think>\nanswer");
  const a = w.lastAssistant();
  assert.equal(a.querySelector(".thinking").hidden, false);
  assert.equal(a.querySelector(".thinking-body").textContent, "reasoning...");
  assert.equal(a.querySelector("p").textContent, "answer");
  assert.equal(a.textContent.indexOf("</think>"), -1);
});

test("fallback reply with no thinking stays plain, and the follow-up carries the answer only", async () => {
  const w = await fallbackReply("just an answer");
  const a = w.lastAssistant();
  assert.equal(a.querySelector(".thinking"), null);
  assert.equal(a.querySelector("p").textContent, "just an answer");
  const folded = await fallbackReply("reasoning...\n</think>\nanswer");
  folded.send("thanks");
  await settle(100);
  assert.deepEqual(folded.sends[1].args.messages, [
    { role: "user", content: "hi" },
    { role: "assistant", content: "answer" },
    { role: "user", content: "thanks" }
  ]);
});
