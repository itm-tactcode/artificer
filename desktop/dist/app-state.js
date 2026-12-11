/* Artificer window view states (first-launch empty state).
   Pure: viewFor(state, ctx) returns every string and on/off flag the window shows for one state;
   app.js applies it to the DOM. Loaded by index.html before app.js (window.ArtificerAppState)
   and by desktop/tests/app-state.test.cjs under `node --test` (module.exports).

   States (SPEC.md numbering):
     "no-model"           1  no model loaded (also the resting markup in index.html)
     "starting"           2  starting the runtime and/or loading a file
     "ready"              3  model loaded, empty transcript
     "runtime-failed"     4  the runtime did not start (error + RETRY)
     "load-failed"        5  the runtime could not load the file (inline under the path box)
     "picker-unavailable" 6  no file picker on this system (inline under the path box)
     "reused"             7  ready, on a server that was already running
     "path-invalid"          not in the mock: the typed or picked path is not an existing
                             absolute .gguf (checked before the runtime sees it); as 6, with one
                             line per cause and the OS error text as the muted detail (like 5).

   ctx: { server: { endpoint, reused } | null, model, path, error, runtimeUp }.
   Copy never names a compute backend, a CLI command or a picker tool, and never names a fixed port; may name a detected one. */
(function (root) {
  var NO_MODEL_LINE = "Choose a .gguf model file with {CHANGE} to start.";
  var NO_MODEL_SUB = "Artificer runs models on this computer. It doesn\u2019t download any.";
  var READY_LINE = "Ask anything. Replies are generated on this computer.";
  var COMPOSER_OFF = "Load a model to start chatting";
  var COMPOSER_ON = "Message Artificer";
  var NO_MODEL_SELECTED = "No model selected";
  var PICKER_UNAVAILABLE_TEXT =
    "No file picker is available on this system. Paste the path to a .gguf file instead.";
  var LOAD_FAILED_TEXT = "The runtime couldn\u2019t load this file.";
  var RUNTIME_FAILED_LINE = "The runtime didn\u2019t start.";
  var REUSED_NOTE = "Connected to your running server";
  var PATH_NOT_FULL = "That isn\u2019t a full path. Paste the full path to a .gguf file.";
  var PATH_NOT_GGUF = "That isn\u2019t a .gguf file.";
  var PATH_NOT_FOUND = "No file was found at this path.";
  /* The bridge's own error text for "no picker on this system" (client_bridge::PICKER_UNAVAILABLE). */
  var PICKER_UNAVAILABLE = "picker-unavailable";
  /* Prefixes of the bridge's path checks (client_bridge::checked_weights_path). */
  var PATH_ERROR_PREFIXES = [
    "model path must be absolute",
    "no file at this path",
    "only an existing .gguf file can be selected"
  ];
  var STATES = [
    "no-model", "starting", "ready", "runtime-failed", "load-failed",
    "picker-unavailable", "reused", "path-invalid"
  ];

  function fileName(path) {
    var s = String(path || "");
    var parts = s.split(/[\\/]/);
    return parts[parts.length - 1] || s;
  }

  function errorText(err) {
    var s = typeof err === "string" ? err : err && err.message ? String(err.message) : "";
    s = s.replace(/^\s+|\s+$/g, "");
    return s || "No error message was reported.";
  }

  function isPathError(err) {
    var s = typeof err === "string" ? err : "";
    for (var i = 0; i < PATH_ERROR_PREFIXES.length; i++) {
      if (s.indexOf(PATH_ERROR_PREFIXES[i]) === 0) return true;
    }
    return false;
  }

  /* Quick check before anything is sent: a non-empty absolute path ending in .gguf
     (POSIX `/…`, Windows `C:\…` / `C:/…`, or a UNC `\\server\…`). The bridge checks again. */
  function typedPathProblem(text) {
    var s = String(text || "").replace(/^\s+|\s+$/g, "");
    if (!s) return "model path must be absolute";
    if (!/^(\/|[A-Za-z]:[\\/]|\\\\)/.test(s)) return "model path must be absolute";
    if (!/\.gguf$/i.test(s)) return "only an existing .gguf file can be selected";
    return null;
  }

  /* path-invalid copy: one line per cause, the OS error text (if any) as the muted detail. */
  function pathProblem(err) {
    var text = errorText(err);
    if (text.indexOf(PATH_ERROR_PREFIXES[0]) === 0) return { line: PATH_NOT_FULL, detail: null };
    if (text.indexOf(PATH_ERROR_PREFIXES[2]) === 0) return { line: PATH_NOT_GGUF, detail: null };
    if (text.indexOf(PATH_ERROR_PREFIXES[1]) === 0) {
      var os = text.slice(PATH_ERROR_PREFIXES[1].length).replace(/^\s*\(/, "").replace(/\)\s*$/, "");
      os = os.replace(/^\s+|\s+$/g, "");
      return { line: PATH_NOT_FOUND, detail: os || null };
    }
    return { line: text, detail: null };
  }

  /* CHANGE / LOAD enabled flags: the state's own, and both off while the picker is open. */
  function controlsFor(view, pickerOpen) {
    return {
      changeDisabled: !!(view.changeDisabled || pickerOpen),
      loadDisabled: !!(view.pathRowDisabled || pickerOpen)
    };
  }

  /* The backend badge shows only where the state allows it and once it has text. */
  function badgeVisible(view, text) {
    return !!(view.backendBadge && String(text || "").replace(/^\s+|\s+$/g, ""));
  }

  function serverBits(ctx, v) {
    var server = ctx.server || null;
    if (server) {
      v.runtime = "runtime: ready";
      v.endpoint = server.endpoint ? "endpoint: " + server.endpoint : null;
    }
  }

  /* No model loaded: states 1, 5, 6 and path-invalid share this base. */
  function noModelBase(ctx) {
    var v = base();
    serverBits(ctx, v);
    return v;
  }

  function base() {
    return {
      pipTone: "idle",
      model: "model: none",
      runtime: "runtime: not started",
      runtimeTone: null,
      endpoint: null, // null → the endpoint span is hidden (no server yet)
      note: null, // health note; null → hidden
      weightsValue: NO_MODEL_SELECTED,
      weightsEmpty: true,
      weightsStatus: null, // "Loading…" while loading; null → hidden
      backendBadge: false,
      changeEmphasis: "primary",
      changeDisabled: false,
      pathRow: true,
      pathRowDisabled: false,
      pathInvalid: false,
      pathValue: null, // null → leave the input as the user typed it
      pathError: null,
      pathErrorDetail: null,
      line: NO_MODEL_LINE, // {CHANGE} marks the inline CHANGE reference
      sub: NO_MODEL_SUB,
      detail: null,
      retry: false,
      composerDisabled: true,
      placeholder: COMPOSER_OFF,
      sendDisabled: true,
      focusComposer: false
    };
  }

  function viewFor(state, ctx) {
    ctx = ctx || {};
    var v;
    switch (state) {
      case "starting": {
        v = base();
        var up = !!(ctx.runtimeUp || ctx.server);
        v.pipTone = "busy";
        v.model = "model: loading\u2026";
        v.runtime = up ? "runtime: ready" : "runtime: starting\u2026";
        if (ctx.server && ctx.server.endpoint) v.endpoint = "endpoint: " + ctx.server.endpoint;
        v.weightsValue = ctx.path || "";
        v.weightsEmpty = !ctx.path;
        v.weightsStatus = "Loading\u2026";
        v.changeEmphasis = null;
        v.changeDisabled = true;
        v.pathRow = false;
        v.pathRowDisabled = true;
        var loading = "Loading " + fileName(ctx.path);
        v.line = up ? loading : "Starting runtime\u2026 " + loading;
        v.sub = "Large files can take a while.";
        return v;
      }
      case "ready":
      case "reused": {
        v = base();
        serverBits(ctx, v);
        v.pipTone = "ok";
        v.model = "model: " + (ctx.model || "");
        v.runtime = "runtime: ready";
        v.note = state === "reused" ? REUSED_NOTE : null;
        v.weightsValue = ctx.path || ctx.model || "";
        v.weightsEmpty = false;
        v.backendBadge = true;
        v.changeEmphasis = null;
        v.pathRow = false;
        v.line = READY_LINE;
        v.sub = null;
        v.composerDisabled = false;
        v.placeholder = COMPOSER_ON;
        v.sendDisabled = false;
        v.focusComposer = true;
        return v;
      }
      case "runtime-failed": {
        v = base();
        var err = errorText(ctx.error);
        v.pipTone = "warn";
        v.runtime = "runtime: " + err;
        v.runtimeTone = "warn";
        v.weightsValue = ctx.path || NO_MODEL_SELECTED;
        v.weightsEmpty = !ctx.path;
        v.changeEmphasis = null;
        v.line = RUNTIME_FAILED_LINE;
        v.sub = null;
        v.detail = err;
        v.retry = true;
        return v;
      }
      case "load-failed":
        v = noModelBase(ctx);
        v.pathInvalid = true;
        v.pathValue = ctx.path || "";
        v.pathError = LOAD_FAILED_TEXT;
        v.pathErrorDetail = errorText(ctx.error);
        return v;
      case "picker-unavailable":
        v = noModelBase(ctx);
        v.pathInvalid = true;
        v.pathError = PICKER_UNAVAILABLE_TEXT;
        return v;
      case "path-invalid":
        v = noModelBase(ctx);
        v.pathInvalid = true;
        if (ctx.path != null) v.pathValue = ctx.path;
        var problem = pathProblem(ctx.error);
        v.pathError = problem.line;
        v.pathErrorDetail = problem.detail;
        return v;
      case "no-model":
      default:
        return noModelBase(ctx);
    }
  }

  /* What one CHANGE click ends in, from pick_local_weights' result:
       resolved path → { load: path }   (load it)
       resolved null → null             (a real Cancel: the window changes nothing, shows nothing)
       "picker-unavailable" rejection → state 6 (no file picker; points at the typed path box)
       any other rejection → path-invalid with the bridge's reason (never swallowed). */
  function pickResult(ok, value) {
    if (ok) {
      if (value == null || value === "") return null;
      return { load: String(value) };
    }
    var text = errorText(value);
    if (text === PICKER_UNAVAILABLE) return { state: "picker-unavailable", ctx: {}, focusPath: true };
    return { state: "path-invalid", ctx: { error: text } };
  }

  /* runtime_ensure rejection → the state it means. The bridge prefixes its own errors:
       "load-failed: " (the runtime could not load the file, state 5) and "runtime-failed: " (the
       runtime did not start or stopped, state 4 with RETRY). A path-check line is path-invalid. */
  var LOAD_FAILED = "load-failed: ";
  var RUNTIME_FAILED = "runtime-failed: ";
  function ensureFailure(err) {
    var text = errorText(err);
    if (text.indexOf(LOAD_FAILED) === 0) return { state: "load-failed", error: text.slice(LOAD_FAILED.length) };
    if (text.indexOf(RUNTIME_FAILED) === 0) return { state: "runtime-failed", error: text.slice(RUNTIME_FAILED.length) };
    if (isPathError(text)) return { state: "path-invalid", error: text };
    return { state: "runtime-failed", error: text };
  }

  /* A server event → { state, ctx } to show, or null (only remembered: "ready").
     "starting" → state 2; "exited" / "failed" → state 4 (RETRY). */
  function runtimeEventState(ev, path) {
    if (!ev) return null;
    if (ev.kind === "starting") return { state: "starting", ctx: { path: path, runtimeUp: false } };
    if (ev.kind === "failed" || ev.kind === "exited") return { state: "runtime-failed", ctx: { path: path, error: ev.error } };
    return null;
  }

  /* `client_caps` → { stream, loaded_model }. Read at launch whether or not a server is running
     (a cold launch has none until a model is loaded). Missing or failed → no streaming. */
  function readCaps(reported) {
    var c = reported && typeof reported === "object" ? reported : {};
    return { stream: c.stream === true, loaded_model: c.loaded_model === true };
  }

  /* Chat history sent with each turn, oldest first, the new user message last:
     [{ role: "user" | "assistant", content }]. Assistant turns hold the answer only, never the
     thinking. Each call returns a new list. */
  function historyAdd(turns, text) {
    return (turns || []).concat([{ role: "user", content: String(text) }]);
  }

  /* A reply ended. answer: the reply without its thinking (replyAnswer). Empty (a failed send,
     a Stop before any answer, the limit hit while thinking) drops the user turn too, so the next
     send never carries a question without its answer. */
  function historyFinish(turns, answer) {
    var list = (turns || []).slice();
    if (!list.length || list[list.length - 1].role !== "user") return list;
    var text = String(answer == null ? "" : answer).replace(/^\s+|\s+$/g, "");
    if (text) list.push({ role: "assistant", content: text });
    else list.pop();
    return list;
  }

  /* A reply that failed because the chat no longer fits the model's context: the runtime's
     "context length exceeded: need N, max M" (not the request check's "prompt too long").
     The history is cleared and the error notice says so. */
  var CONTEXT_OVERFLOW = "context length exceeded";
  var CONTEXT_OVERFLOW_NOTICE =
    "This conversation got too long for the model, so it was cleared. Send your message again to start fresh.";
  function isContextOverflow(text) {
    return typeof text === "string" && text.indexOf(CONTEXT_OVERFLOW) !== -1;
  }

  /* ---- 0.1.2: Options (reply length, Enter to send, overflow) and the compress cache ---- */

  /* Saved Options (desktop settings.json via load_settings / save_settings). overflow is
     "auto" | "compress" | "drop"; auto follows the backend each time a model loads. */
  var DEFAULT_SETTINGS = { enter_to_send: true, reply_length: "medium", max_tokens: null, overflow: "auto", summary_budget: null };
  var REPLY_LENGTHS = ["short", "medium", "long"];
  var MIN_MAX_TOKENS = 16;
  /* The server's hard cap on max_tokens (artificer_core::MAX_TOKENS_CEILING). */
  var MAX_TOKENS_CEILING = 4096;

  function defaultSettings() {
    return { enter_to_send: true, reply_length: "medium", max_tokens: null, overflow: "auto", summary_budget: null };
  }

  /* Legacy (0.1.1): the advanced summary-budget box is gone from Options in 0.1.2; a saved
     budget moves once into Summary size (migrateSummarySize) and these helpers are no longer used
     by the window. Kept for the saved-settings shape and their tests.
     The advanced summary-budget box: empty keeps the server's
     min(15% of n_ctx, 2048, room left); a value means min(value, 20% of n_ctx, room left). */
  var MIN_SUMMARY_BUDGET = 128;
  var SUMMARY_OVERRIDE_SHARE = 0.2;
  function summaryBudgetMax(nCtx) {
    return Math.round(SUMMARY_OVERRIDE_SHARE * (Number(nCtx) || 0));
  }

  /* Anything from the bridge (or nothing) → a full settings object; unknown values → defaults. */
  function readSettings(raw) {
    var s = defaultSettings();
    var r = raw && typeof raw === "object" ? raw : {};
    if (typeof r.enter_to_send === "boolean") s.enter_to_send = r.enter_to_send;
    if (REPLY_LENGTHS.indexOf(r.reply_length) !== -1) s.reply_length = r.reply_length;
    if (typeof r.max_tokens === "number" && r.max_tokens === Math.floor(r.max_tokens) && r.max_tokens >= MIN_MAX_TOKENS) s.max_tokens = r.max_tokens;
    if (r.overflow === "auto" || r.overflow === "compress" || r.overflow === "drop") s.overflow = r.overflow;
    if (typeof r.summary_budget === "number" && r.summary_budget === Math.floor(r.summary_budget) && r.summary_budget >= MIN_SUMMARY_BUDGET) s.summary_budget = r.summary_budget;
    return s;
  }

  function clamp(x, lo, hi) {
    return Math.max(lo, Math.min(hi, x));
  }

  /* Reply-length presets (r6 §12): Short clamp(n/32, 128, 512), Medium clamp(n/8, 512, 1024),
     Long clamp(n/4, 1024, 4096), each doubled for a model whose template opens <think>. */
  function presetTokens(length, nCtx, thinks) {
    var n = Number(nCtx) || 0;
    var v;
    if (length === "short") v = clamp(Math.floor(n / 32), 128, 512);
    else if (length === "long") v = clamp(Math.floor(n / 4), 1024, 4096);
    else v = clamp(Math.floor(n / 8), 512, 1024);
    return thinks ? v * 2 : v;
  }

  function presetTable(nCtx, thinks) {
    return { short: presetTokens("short", nCtx, thinks), medium: presetTokens("medium", nCtx, thinks), long: presetTokens("long", nCtx, thinks) };
  }

  /* The manual box: a whole number from 16 to n_ctx / 2. Empty clears it (back to the preset). */
  function checkMaxTokens(text, nCtx) {
    var t = String(text == null ? "" : text).replace(/^\s+|\s+$/g, "");
    if (t === "") return { ok: true, value: null };
    if (!/^\d+$/.test(t)) return { ok: false, value: null };
    var v = parseInt(t, 10);
    var hi = nCtx ? Math.floor(nCtx / 2) : MAX_TOKENS_CEILING;
    if (v < MIN_MAX_TOKENS || v > hi) return { ok: false, value: null };
    return { ok: true, value: v };
  }

  /* The server's reply cap (0.1.2): /v1/models `max_reply_tokens`
     (`--max-reply-tokens`, else n_ctx / 2); a server before 0.1.2 doesn't report it, so the
     old 4,096 ceiling stays the fallback. */
  /* The bridge takes max_reply_tokens as a u32; a larger number from a foreign server is held to
     that range instead of failing every send. */
  var U32_MAX = 4294967295;
  function replyCeiling(maxReplyTokens) {
    var n = Number(maxReplyTokens);
    return typeof maxReplyTokens === "number" && n >= 1 && n === Math.floor(n) ? Math.min(n, U32_MAX) : MAX_TOKENS_CEILING;
  }

  /* max_tokens for this send. nCtx unknown (a server before 0.1.2): only a manual value is sent,
     else null (the bridge's default). A saved manual value over n_ctx / 2 (a smaller model) or
     over the server's ceiling is limited for this turn only; the saved value is kept, and
     `limited` drives "Limited to N for this model." `maxReply`: the server's max_reply_tokens
     (replyCeiling; 4,096 when it isn't reported). */
  function replyMaxTokens(settings, nCtx, thinks, maxReply) {
    var s = readSettings(settings);
    var ceiling = replyCeiling(maxReply);
    var cap = nCtx ? Math.min(Math.floor(nCtx / 2), ceiling) : ceiling;
    if (s.max_tokens != null) {
      var v = Math.min(s.max_tokens, cap);
      return { value: v, manual: true, limited: v < s.max_tokens, saved: s.max_tokens };
    }
    if (!nCtx) return { value: null, manual: false, limited: false, saved: null };
    var p = presetTokens(s.reply_length, nCtx, thinks);
    // A preset over the server's ceiling (Long on a 32k thinking model under an operator cap,
    // or any server before 0.1.2: 4,096) is limited too, with the same line.
    return { value: Math.min(p, ceiling), manual: false, limited: p > ceiling, saved: null };
  }

  /* The summary-budget box: empty (the default formula) or a whole number from 128 to
     round(0.20 * n_ctx); without n_ctx (a server before 0.1.2) only the 128 floor applies. */
  function checkSummaryBudget(text, nCtx) {
    var t = String(text == null ? "" : text).replace(/^\s+|\s+$/g, "");
    if (t === "") return { ok: true, value: null };
    if (!/^\d+$/.test(t)) return { ok: false, value: null };
    var v = parseInt(t, 10);
    if (v < MIN_SUMMARY_BUDGET || (nCtx && v > summaryBudgetMax(nCtx))) return { ok: false, value: null };
    return { ok: true, value: v };
  }

  /* summary_budget for this send: null when the box is empty; a saved value over this model's
     20% is limited for this model only (the saved value stays) and drives the limited line. */
  function summaryBudget(settings, nCtx) {
    var s = readSettings(settings);
    if (s.summary_budget == null) return { value: null, limited: false, saved: null };
    if (!nCtx) return { value: s.summary_budget, limited: false, saved: s.summary_budget };
    var v = Math.min(s.summary_budget, summaryBudgetMax(nCtx));
    // Under the 128 floor after the clamp (a context under 640): not sent, so the server's
    // default and its fallback apply (never a 400).
    if (v < MIN_SUMMARY_BUDGET) return { value: null, limited: false, saved: s.summary_budget };
    return { value: v, limited: v < s.summary_budget, saved: s.summary_budget };
  }

  /* Help under the summary-budget box. */
  function summaryBudgetHelp(nCtx) {
    var top = nCtx ? formatInt(summaryBudgetMax(nCtx)) : "20% of the context";
    return "Advanced: how many tokens the summary can use when compressing. Leave empty for the default (15% of the context, up to 2,048). Allowed: 128 to " + top + ".";
  }

  function formatInt(n) {
    return String(Math.round(Number(n) || 0)).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }

  function limitedLine(n) {
    return "Limited to " + formatInt(n) + " for this model.";
  }

  /* "This model (8k, thinking): 512 / 2,048 / 4,096 tokens." `maxReply` as for
     replyMaxTokens. */
  function presetHelp(nCtx, thinks, maxReply) {
    if (!nCtx) return "Sizes follow the loaded model.";
    var t = presetTable(nCtx, thinks);
    var ceiling = replyCeiling(maxReply);
    // The effective sizes: each preset as sent, after the server's ceiling.
    for (var key in t) t[key] = Math.min(t[key], ceiling);
    var k = nCtx >= 1024 ? Math.round(nCtx / 1024) + "k" : String(nCtx);
    return "This model (" + k + (thinks ? ", thinking" : "") + "): " + formatInt(t.short) + " / " + formatInt(t.medium) + " / " + formatInt(t.long) + " tokens.";
  }
  var CUSTOM_HELP = "Typing a number clears the preset. Allowed: 16 to half the context.";

  /* ---- 0.1.2: the trigger and the summary size (O3) ----
     Saved separately from readSettings (overflow-settings.json) as whole percentages; null
     follows the server (/v1/models compress_at / summary_target, 80% / 20% by default). */
  var COMPRESS_AT_PCT = [50, 90];
  var SUMMARY_SIZE_PCT = [5, 30];
  var DEFAULT_COMPRESS_AT_PCT = 80;
  var DEFAULT_SUMMARY_SIZE_PCT = 20;
  /* The server's compress constants (compress.rs): KEEP_RECENT_FRACTION, FREE_AFTER_COMPRESS,
     REPLY_RESERVE, MIN_COMPRESS_CTX. */
  var KEEP_RECENT_SHARE = 0.25;
  var FREE_AFTER_COMPRESS = 0.10;
  var REPLY_RESERVE = 256;
  var MIN_COMPRESS_CTX = 4096;
  var COMPRESS_SMALL_NOTE = "Compress needs a context of at least 4,096 tokens.";
  var COMPRESS_ONLY = "Compress only";
  var FALLBACK_FOOTNOTE = "If you skip compressing, Artificer drops the oldest messages instead.";

  function inPct(v, range) {
    return typeof v === "number" && v === Math.floor(v) && v >= range[0] && v <= range[1];
  }

  function defaultOverflowSettings() {
    return { compress_at: null, summary_size: null };
  }

  /* The 0.1.1 summary budget has been moved into Summary size (once). Kept off the object
     until it's true, so a pair with nothing migrated reads { compress_at, summary_size }. */
  function budgetMigrated(raw) {
    return !!(raw && typeof raw === "object" && raw.budget_migrated === true);
  }

  /* Anything from the bridge (or nothing) → { compress_at, summary_size }; out of range → null. */
  function readOverflowSettings(raw) {
    var r = raw && typeof raw === "object" ? raw : {};
    var out = {
      compress_at: inPct(r.compress_at, COMPRESS_AT_PCT) ? r.compress_at : null,
      summary_size: inPct(r.summary_size, SUMMARY_SIZE_PCT) ? r.summary_size : null
    };
    if (budgetMigrated(r)) out.budget_migrated = true;
    return out;
  }

  /* A server share (0.8) as a whole percent in range, else the default. */
  function serverPct(share, range, fallback) {
    var p = typeof share === "number" ? Math.round(share * 100) : NaN;
    return p >= range[0] && p <= range[1] ? p : fallback;
  }

  /* The percentages in force: the saved value, else the server's, else 80 / 20. */
  function effectivePct(ov, info) {
    var o = readOverflowSettings(ov);
    var i = info || {};
    return {
      trigger: o.compress_at != null ? o.compress_at : serverPct(i.compressAt, COMPRESS_AT_PCT, DEFAULT_COMPRESS_AT_PCT),
      summary: o.summary_size != null ? o.summary_size : serverPct(i.summaryTarget, SUMMARY_SIZE_PCT, DEFAULT_SUMMARY_SIZE_PCT)
    };
  }

  /* floor(trigger · n_ctx) and round(summary · n_ctx), as the server computes them. */
  function triggerTokens(pct, nCtx) {
    return Math.floor((pct / 100) * (Number(nCtx) || 0));
  }
  function summaryTokens(pct, nCtx) {
    return Math.round((pct / 100) * (Number(nCtx) || 0));
  }

  /* Compress runs only at n_ctx >= 4,096. */
  function compressAllowed(nCtx) {
    return !nCtx || nCtx >= MIN_COMPRESS_CTX;
  }

  /* A % box: a whole number in range. Empty is not a value here (the box always shows one). */
  function checkPct(text, range) {
    var t = String(text == null ? "" : text).replace(/^\s+|\s+$/g, "");
    if (!/^\d+$/.test(t)) return { ok: false, value: null };
    var v = parseInt(t, 10);
    if (v < range[0] || v > range[1]) return { ok: false, value: null };
    return { ok: true, value: v };
  }

  /* (no re-trigger loop), as the server checks it. */
  function noLoopOk(trigger, summary, nCtx) {
    var n = Math.max(1, Number(nCtx) || 1);
    var need = summary / 100 + KEEP_RECENT_SHARE + REPLY_RESERVE / n;
    return need <= trigger / 100 - FREE_AFTER_COMPRESS + 1e-9;
  }

  /* The smallest whole "Compress at" that passes rule 3 for this summary size (null if none
     up to 90%). At 8k with a 30% summary that's 69. */
  function minTriggerFor(summary, nCtx) {
    for (var t = COMPRESS_AT_PCT[0]; t <= COMPRESS_AT_PCT[1]; t++) if (noLoopOk(t, summary, nCtx)) return t;
    return null;
  }

  /* : floor(trigger · n_ctx) <= n_ctx - 256. The largest whole % that passes
     (87 at 2,048), or 90 when every allowed value passes. */
  function maxTriggerFor(nCtx) {
    var n = Number(nCtx) || 0;
    if (!n) return COMPRESS_AT_PCT[1];
    var m = Math.floor(((n - REPLY_RESERVE) / n) * 100);
    while (m > 0 && triggerTokens(m, n) > n - REPLY_RESERVE) m--;
    return Math.min(COMPRESS_AT_PCT[1], m);
  }

  /* The pair's conflict for this mode and n_ctx, or null. Compress at n_ctx >= 4,096 has the
     full rules; Drop (and a context where Compress never runs) only rule 4. Returns
     { line, min } (A9) or { line, max } (A9b). */
  function pairConflict(trigger, summary, nCtx, mode) {
    if (!nCtx) return null;
    if (mode === "compress" && nCtx >= MIN_COMPRESS_CTX) {
      if (!noLoopOk(trigger, summary, nCtx)) {
        var t = minTriggerFor(summary, nCtx);
        return { min: t, line: "Not saved: a " + summary + "% summary needs Compress at " + t + "% or higher." };
      }
      return null;
    }
    var m = maxTriggerFor(nCtx);
    if (trigger > m) return { max: m, line: "Not saved: on this model, Drop at can be " + m + "% at most." };
    return null;
  }

  /* A pair that is saved (or in force) but doesn't fit the model that is loaded, or the mode now
     chosen: { field: "summary" | "trigger", line }, or null when it fits. The pair is then not
     sent. The line is the A9 / A9b sentence with the "Not used with this model: " prefix; the
     Drop variant drops "on this model,": it would repeat the prefix. `culprit` names
     the box that carries the amber border: the Summary size for A9, the trigger for A9b. */
  var NOT_USED = "Not used with this model: ";
  function notUsedConflict(trigger, summary, nCtx, mode) {
    var c = pairConflict(trigger, summary, nCtx, mode);
    if (!c) return null;
    if (c.min != null) return { field: "summary", line: NOT_USED + "a " + summary + "% summary needs Compress at " + c.min + "% or higher." };
    return { field: "trigger", line: NOT_USED + "Drop at can be " + c.max + "% at most." };
  }

  function triggerLabel(mode) {
    return mode === "drop" ? "Drop at" : "Compress at";
  }

  /* "% · 6,553 tokens" (A5); just "%" when n_ctx isn't known. */
  function pctUnit(tokens, nCtx) {
    return nCtx ? "% \u00b7 " + formatInt(tokens) + " tokens" : "%";
  }

  /* The range line under the two boxes (A7 / A8). */
  function rangeLine(mode) {
    return mode === "drop" ? "Drop at: 50 to 90%." : "Compress at: 50 to 90%. Summary: 5 to 30%.";
  }

  /* ---- 0.1.2: context meter ---- */

  /* 3,180 → "3.2k", 8,192 → "8.2k", 6,000 → "6k", 0 → "0" (one decimal, no ".0"). */
  function fmtK(n) {
    var v = Math.max(0, Number(n) || 0);
    if (!v) return "0";
    var s = (v / 1000).toFixed(1);
    return (/\.0$/.test(s) ? s.slice(0, -2) : s) + "k";
  }

  /* The one-time move of a 0.1.1 "Summary budget" (tokens) into "Summary size" (%):
     clamp(round(100 · budget / n_ctx), 5, 30). */
  function migrateSummarySize(budget, nCtx) {
    var n = Number(nCtx) || 0;
    if (!n || !(budget > 0)) return null;
    return clamp(Math.round((100 * budget) / n), SUMMARY_SIZE_PCT[0], SUMMARY_SIZE_PCT[1]);
  }

  /* chat_stream / chat_complete `limits` (0.1.2; the bridge's SendLimits). The saved
     percentages as shares, only with an overflow mode; the summary size only under Compress.
     A saved pair that this model can't take (rule 3 or 4, e.g. saved on a larger model) is
     left out, so the server's defaults apply instead of a 400. `max_reply_tokens`: the
     server's reply cap, for the bridge's max_tokens clamp. */
  function sendLimits(ov, info, mode) {
    var o = readOverflowSettings(ov);
    var i = info || {};
    var out = {};
    if (mode === "compress" || mode === "drop") {
      var eff = effectivePct(o, i);
      var fits = !i.nCtx || !pairConflict(eff.trigger, eff.summary, i.nCtx, mode);
      if (fits && o.compress_at != null) out.compress_at = o.compress_at / 100;
      if (fits && mode === "compress" && o.summary_size != null) out.summary_target = o.summary_size / 100;
    }
    if (typeof i.maxReply === "number" && i.maxReply >= 1) out.max_reply_tokens = Math.min(Math.floor(i.maxReply), U32_MAX);
    return out;
  }

  /* D1: the tick sits at the trigger in force: the sent "Compress at" (limits.compress_at),
     else the server's compress_at_tokens, else floor(0.8 · n_ctx) for an older server. */
  function meterTrigger(limits, info) {
    var i = info || {};
    var n = Number(i.nCtx) || 0;
    var l = limits || {};
    if (typeof l.compress_at === "number") return triggerTokens(Math.round(l.compress_at * 100), n);
    if (typeof i.compressAtTokens === "number" && i.compressAtTokens > 0) return i.compressAtTokens;
    return triggerTokens(DEFAULT_COMPRESS_AT_PCT, n);
  }

  /* 0.1.3: the meter while a reply streams. base: what the context held when the message was
     sent (the last turn's usage.total_tokens; null = unknown, and then there is no estimate);
     deltas: chunks streamed so far (the server streams one token per chunk, so this is an
     estimate, never shown as exact); prev: the last live value, so the count only goes up;
     nCtx caps it. The done event's usage.total_tokens replaces it (meterAfterTurn). */
  function liveMeterUsed(base, deltas, nCtx, prev) {
    if (typeof base !== "number" || !(base >= 0)) return null;
    var n = typeof deltas === "number" && deltas > 0 ? Math.floor(deltas) : 0;
    var v = base + n;
    if (typeof prev === "number" && prev > v) v = prev;
    var cap = Number(nCtx) || 0;
    if (cap > 0 && v > cap) v = cap;
    return v;
  }

  /* Everything the meter shows for one state, or null (hidden: no n_ctx).
     m: { used (tokens or null = unknown), nCtx, trigger (tokens), mode ("compress" | "drop"),
     state (null | "compressing" | "compressed" | "dropped"), summaryCut, summaryOmitted,
     narrow (683 short form: the state word moves into the tooltip as a sentence),
     estimate (0.1.3: a live count while a reply streams; "~" in the strip, "About" in words) }. */
  function meterView(m) {
    var n = Number(m && m.nCtx) || 0;
    if (!n) return null;
    var drop = m.mode === "drop";
    var trig = Math.max(0, Number(m.trigger) || 0);
    var known = typeof m.used === "number" && m.used >= 0;
    var used = known ? m.used : null;
    var state = m.state || null;
    var est = known && m.estimate === true;
    var near = known && !state && trig > 0 && used >= 0.9 * trig; // D4: 90% of the trigger
    var word = null;
    var sentence = null;
    if (state === "compressing") word = "compressing\u2026";
    else if (state === "compressed") { word = "\u00b7 compressed"; sentence = "Compressed."; }
    else if (state === "dropped") { word = "\u00b7 oldest dropped"; sentence = "Oldest messages dropped."; }
    else if (near) {
      word = drop ? "\u00b7 drop soon" : "\u00b7 compress soon";
      sentence = drop ? "Older messages drop soon." : "Compress soon.";
    }
    // Token count unknown: the strip keeps "\u2014"; the tooltip / aria say so in words.
    var lines = [
      known
        ? (est ? "About " : "") + formatInt(used) + " of " + formatInt(n) + " tokens in context" + (est ? " (counting while the reply arrives). " : ". ") + (drop ? "Older messages drop at " + formatInt(trig) + "." : "Compress starts at " + formatInt(trig) + ".")
        : "Token count not known yet. " + (drop ? "Older messages drop at " + formatInt(trig) + " tokens." : "Compress starts at " + formatInt(trig) + " tokens.")
    ];
    if (state === "compressed" && m.summaryCut === true) lines.push("Summary shortened to fit.");
    if (state === "compressed" && m.summaryOmitted === true) lines.push("No room for a summary this turn.");
    if (m.narrow && sentence) lines.push(sentence);
    // F3: while a compress runs the tooltip and aria say so at every width, so the busy state
    // doesn't depend on the pulse (off under reduced motion) or on the word (hidden at 683).
    if (state === "compressing") lines.push("Compressing.");
    return {
      used: used,
      nCtx: n,
      known: known,
      estimate: est,
      near: near,
      busy: state === "compressing",
      word: word,
      usedText: known ? (est ? "~" : "") + fmtK(used) : "\u2014",
      totalText: fmtK(n),
      fill: known ? Math.min(1, used / n) * 100 : 0,
      tick: known && trig > 0 ? Math.min(1, trig / n) * 100 : null,
      lines: lines,
      text: lines.join(" ")
    };
  }

  /* The overflow default for a backend: Compress on CUDA, Drop on CPU (or unknown). */
  function backendDefault(backend) {
    return backend === "cuda" ? "compress" : "drop";
  }

  /* The mode the choice asks for: the saved choice (auto = the backend's default), Drop when this
     model's context is under 4,096. The saved choice itself is never changed. */
  function wantedOverflow(setting, backend, nCtx) {
    var want = setting === "compress" || setting === "drop" ? setting : backendDefault(backend);
    return want === "compress" && !compressAllowed(nCtx) ? "drop" : want;
  }

  /* The `overflow` to send: null when the server doesn't take it (no overflow_modes). The ONE place
     a mode is resolved against what the server advertises; the Options panel shows the same one. */
  function resolveOverflow(setting, backend, modes, nCtx) {
    if (!modes || typeof modes.indexOf !== "function" || !modes.length) return null;
    var want = wantedOverflow(setting, backend, nCtx);
    if (modes.indexOf(want) !== -1) return want;
    return modes.indexOf("drop") !== -1 ? "drop" : null;
  }

  /* The mode the Options radios show (F4): what resolveOverflow sends, so a drop-only server shows
     Drop and checks the pair against Drop. With no `modes` (a server without overflow_modes, where
     nothing is sent) it is the choice itself. */
  function shownOverflow(setting, backend, nCtx, modes) {
    return resolveOverflow(setting, backend, modes, nCtx) || wantedOverflow(setting, backend, nCtx);
  }

  /* Composer keys. Enter to send ON: Enter sends, Shift+Enter is a new line. OFF: Ctrl+Enter
     (Cmd+Enter on macOS) sends, Enter is a new line. Never while an IME is composing. */
  function isSendKey(ev, enterToSend, mac) {
    if (!ev || ev.key !== "Enter" || ev.isComposing || ev.keyCode === 229) return false;
    if (enterToSend) return !ev.shiftKey && !ev.ctrlKey && !ev.metaKey && !ev.altKey;
    return mac ? !!ev.metaKey && !ev.ctrlKey : !!ev.ctrlKey && !ev.metaKey;
  }

  function kbdHint(mac) {
    return [{ kbd: mac ? "\u2318" : "Ctrl" }, "+", { kbd: "Enter" }, " to send \u00b7 ", { kbd: "Enter" }, " adds a new line"];
  }

  /* After a reply: what the model still sees of the list that was SENT (before the reply is
     appended). compressed { summary, kept_messages }: the summary plus the last kept turns.
     trimmed_messages n: the first n are gone; the summary (if any) is kept. Nothing: as sent.
     Returns { summary, turns, dropped } (dropped: how many leading sent turns went). */
  function applyOverflow(sent, summary, turn) {
    var list = (sent || []).slice();
    var t = turn || {};
    var c = t.compressed;
    if (c && typeof c.summary === "string" && c.summary && typeof c.kept_messages === "number") {
      var kept = clamp(Math.floor(c.kept_messages), 1, list.length);
      return { summary: c.summary, turns: list.slice(list.length - kept), dropped: list.length - kept, kind: "compressed" };
    }
    var n = typeof t.trimmed_messages === "number" ? Math.floor(t.trimmed_messages) : 0;
    if (n > 0) {
      n = Math.min(n, Math.max(0, list.length - 1)); // the latest user turn always stays
      return { summary: summary || null, turns: list.slice(n), dropped: n, kind: "trimmed" };
    }
    return { summary: summary || null, turns: list, dropped: 0, kind: null };
  }

  var DIVIDER_SUMMARIZED = "Earlier messages are summarized for the model.";
  var DIVIDER_TRIMMED = "Earlier messages are no longer sent to the model.";
  var FALLBACK_NOTE = "Couldn\u2019t compress, so the oldest messages were dropped instead.";
  var SKIPPED_NOTE = "Compressing was skipped. Earlier messages are no longer sent to the model.";
  function fallbackNote(reason) {
    if (!reason) return "";
    return reason === "cancelled" || reason === "skipped" ? SKIPPED_NOTE : FALLBACK_NOTE;
  }
  /* F5 notice (wording -passed, draft for counsel
     review): a summary was lost this turn (summary_failed on the final chunk). The one
     user-facing string; none when a fallback note is already shown for the turn. */
  var SUMMARY_FAILED_NOTE = "Some earlier messages couldn't be summarized and were left out, so the model can't see them.";
  function summaryFailedNote(turn) {
    var t = turn || {};
    return t.summary_failed === true && !t.compress_fallback ? SUMMARY_FAILED_NOTE : "";
  }

  /* The real reset (r5): the latest message alone is over the model's context or a request
     cap (or the 413 body limit). "too-long" with a 0.1.2 server (overflow_modes), "overflow"
     (the pre-0.1.2 copy) for a context overflow on an older server, else null. */
  var TOO_LONG_NOTICE = "This message is too long for the model on its own. Shorten it and send it again.";
  function isTooLongForModel(text) {
    return typeof text === "string" && /prompt too large|too many messages|HTTP 413/.test(text);
  }
  function resetKind(text, overflowServer) {
    if (overflowServer && (isContextOverflow(text) || isTooLongForModel(text))) return "too-long";
    if (isContextOverflow(text)) return "overflow";
    return null;
  }

  /* artificer_status → the compress row: label, time line and the determinate fill (0..1, or
     null while reading). */
  function compressRow(status, elapsedMs) {
    var st = status || {};
    var ms = elapsedMs != null ? elapsedMs : Number(st.elapsed_ms) || 0;
    var sec = Math.max(0, Math.floor(ms / 1000));
    var clock = Math.floor(sec / 60) + ":" + (sec % 60 < 10 ? "0" : "") + (sec % 60);
    if (st.phase === "writing") {
      var budget = Number(st.budget) || 0;
      var tokens = Number(st.tokens) || 0;
      return {
        label: "Compressing conversation\u2026",
        time: clock + (budget ? " \u00b7 " + formatInt(tokens) + " / " + formatInt(budget) + " tokens" : ""),
        fill: budget ? clamp(tokens / budget, 0, 1) : null
      };
    }
    return { label: "Reading conversation\u2026", time: clock, fill: null };
  }
  var CPU_LINE = "On CPU this can take a few minutes. Your message sends when it finishes.";
  var SKIP_LABEL = "Skip compressing and drop the oldest messages instead";

  /* The answer part of a finished reply (thinking.js finalSplit), the whole text without T. */
  function replyAnswer(T, text, implicitOpen, finishReason) {
    if (!T) return String(text == null ? "" : text);
    return T.finalSplit(text, { implicitOpen: !!implicitOpen }, finishReason).answer;
  }

  var api = {
    STATES: STATES,
    readCaps: readCaps,
    historyAdd: historyAdd,
    historyFinish: historyFinish,
    replyAnswer: replyAnswer,
    isContextOverflow: isContextOverflow,
    CONTEXT_OVERFLOW_NOTICE: CONTEXT_OVERFLOW_NOTICE,
    DEFAULT_SETTINGS: DEFAULT_SETTINGS,
    MAX_TOKENS_CEILING: MAX_TOKENS_CEILING,
    defaultSettings: defaultSettings,
    readSettings: readSettings,
    presetTokens: presetTokens,
    presetTable: presetTable,
    presetHelp: presetHelp,
    CUSTOM_HELP: CUSTOM_HELP,
    checkMaxTokens: checkMaxTokens,
    replyMaxTokens: replyMaxTokens,
    replyCeiling: replyCeiling,
    COMPRESS_AT_PCT: COMPRESS_AT_PCT,
    SUMMARY_SIZE_PCT: SUMMARY_SIZE_PCT,
    MIN_COMPRESS_CTX: MIN_COMPRESS_CTX,
    COMPRESS_SMALL_NOTE: COMPRESS_SMALL_NOTE,
    COMPRESS_ONLY: COMPRESS_ONLY,
    FALLBACK_FOOTNOTE: FALLBACK_FOOTNOTE,
    defaultOverflowSettings: defaultOverflowSettings,
    budgetMigrated: budgetMigrated,
    readOverflowSettings: readOverflowSettings,
    effectivePct: effectivePct,
    triggerTokens: triggerTokens,
    summaryTokens: summaryTokens,
    compressAllowed: compressAllowed,
    checkPct: checkPct,
    noLoopOk: noLoopOk,
    minTriggerFor: minTriggerFor,
    maxTriggerFor: maxTriggerFor,
    pairConflict: pairConflict,
    notUsedConflict: notUsedConflict,
    NOT_USED_PREFIX: NOT_USED,
    triggerLabel: triggerLabel,
    pctUnit: pctUnit,
    rangeLine: rangeLine,
    fmtK: fmtK,
    migrateSummarySize: migrateSummarySize,
    sendLimits: sendLimits,
    meterTrigger: meterTrigger,
    meterView: meterView,
    liveMeterUsed: liveMeterUsed,
    MIN_SUMMARY_BUDGET: MIN_SUMMARY_BUDGET,
    summaryBudgetMax: summaryBudgetMax,
    checkSummaryBudget: checkSummaryBudget,
    summaryBudget: summaryBudget,
    summaryBudgetHelp: summaryBudgetHelp,
    formatInt: formatInt,
    limitedLine: limitedLine,
    backendDefault: backendDefault,
    resolveOverflow: resolveOverflow,
    shownOverflow: shownOverflow,
    isSendKey: isSendKey,
    kbdHint: kbdHint,
    applyOverflow: applyOverflow,
    DIVIDER_SUMMARIZED: DIVIDER_SUMMARIZED,
    DIVIDER_TRIMMED: DIVIDER_TRIMMED,
    fallbackNote: fallbackNote,
    SUMMARY_FAILED_NOTE: SUMMARY_FAILED_NOTE,
    summaryFailedNote: summaryFailedNote,
    TOO_LONG_NOTICE: TOO_LONG_NOTICE,
    isTooLongForModel: isTooLongForModel,
    resetKind: resetKind,
    compressRow: compressRow,
    CPU_LINE: CPU_LINE,
    SKIP_LABEL: SKIP_LABEL,
    ensureFailure: ensureFailure,
    runtimeEventState: runtimeEventState,
    pickResult: pickResult,
    pathProblem: pathProblem,
    controlsFor: controlsFor,
    badgeVisible: badgeVisible,
    PICKER_UNAVAILABLE: PICKER_UNAVAILABLE,
    viewFor: viewFor,
    fileName: fileName,
    errorText: errorText,
    isPathError: isPathError,
    typedPathProblem: typedPathProblem
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ArtificerAppState = api;
})(typeof window !== "undefined" ? window : this);
