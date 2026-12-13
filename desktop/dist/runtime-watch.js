/* Artificer 0.1.2 window pieces: Option B (CHANGE
   while the runtime starts), the dead-listener watchdog and the keyed-server notice (key L2).
   Pure, like app-state.js: app.js applies the result to the DOM. Loaded by index.html after
   app-state.js and before app.js (window.ArtificerRuntimeWatch), and by
   desktop/tests/pr8-runtime-watch.test.cjs under `node --test` (module.exports).

   The notice strings are used exactly, plus the
   gap-7 line for an unusable env key (key-unusable). Copy never names a compute backend, a
   CLI command or a picker tool, and never a fixed port; it may name a detected one (C8, C9,
   and the gap-7 line). No string ever holds an API key. */
(function (root) {
  var SWITCHING = "Switching to {file}\u2026"; // C1
  var STOPPED_LINE = "The runtime stopped responding."; // C2
  var STOPPED_DETAIL = "No answer from {endpoint} for {N} s."; // C3
  var STOPPED_RUNTIME = "runtime: stopped responding"; // C4
  var EXITED_LINE = "The runtime exited."; // C5
  var EXITED_DETAIL = "Exit code {code}."; // C6 (or the OS's own error text)
  var EXITED_RUNTIME = "runtime: exited"; // C7
  var KEY_NEEDED =
    "The server already running on port {port} needs an API key, so Artificer started its own."; // C8
  var KEY_REJECTED =
    "The server already running on port {port} didn\u2019t accept the API key, so Artificer started its own."; // C9
  var KEY_UNUSABLE =
    "The server on port {port} needs an API key, and the one set for Artificer can\u2019t be used, so Artificer started its own.";
  /* 0.1.4: a key is set, but the opt-in to send it to another server is off (README). */
  var KEY_NOT_TRUSTED =
    "The server on port {port} needs an API key. Artificer doesn\u2019t send its key to another server unless you allow it (see the README), so Artificer started its own.";
  /* The bridge's prefix for an ensure() that a newer one replaced (server.rs SUPERSEDED). */
  var SUPERSEDED = "superseded: ";

  function fileName(path) {
    var s = String(path || "");
    var parts = s.split(/[\\/]/);
    return parts[parts.length - 1] || s;
  }

  function fill(template, key, value) {
    return template.split("{" + key + "}").join(String(value));
  }

  function errText(err) {
    var s = typeof err === "string" ? err : err && err.message ? String(err.message) : "";
    return s.replace(/^\s+|\s+$/g, "");
  }

  /* A rejected runtime_ensure that only means "a newer CHANGE took over" (never shown). */
  function isSuperseded(err) {
    return errText(err).indexOf(SUPERSEDED) === 0;
  }

  /* Option B: CHANGE stays usable while the runtime itself starts (the built-in server is
     starting with a file), not while a file loads into a server that is already up
     (cancellable load is deferred). */
  function changeDuringStart(state, ctx, server) {
    return state === "starting" && !(ctx && ctx.runtimeUp) && !server;
  }

  /* Host:port only (C3): anything else (a URL, credentials) is cut down or dropped. */
  function hostPort(endpoint) {
    var s = String(endpoint || "").replace(/^\s+|\s+$/g, "");
    s = s.replace(/^[a-z]+:\/\//i, "");
    if (s.indexOf("@") !== -1) s = s.slice(s.lastIndexOf("@") + 1);
    s = s.split("/")[0];
    return /^(\[[0-9a-f:.]+\]|[a-z0-9.-]+):\d{1,5}$/i.test(s) ? s : null;
  }

  /* A runtime event from the watchdog or the server thread → what the window shows, or null.
       { kind: "unresponsive", endpoint, window_s } → C2 / C3 / C4
       { kind: "exited", error, exit_code? }        → C5 / C6 / C7 */
  function watchdogFromEvent(ev) {
    if (!ev) return null;
    if (ev.kind === "unresponsive") {
      var ep = hostPort(ev.endpoint);
      var n = Number(ev.window_s);
      var detail = ep && n > 0 ? fill(fill(STOPPED_DETAIL, "endpoint", ep), "N", Math.round(n)) : null;
      return { kind: "stopped", line: STOPPED_LINE, detail: detail, runtime: STOPPED_RUNTIME };
    }
    if (ev.kind === "exited") {
      var code = typeof ev.exit_code === "number" && isFinite(ev.exit_code) ? ev.exit_code : null;
      var os = errText(ev.error);
      return {
        kind: "exited",
        line: EXITED_LINE,
        detail: code != null ? fill(EXITED_DETAIL, "code", code) : os || null,
        runtime: EXITED_RUNTIME
      };
    }
    return null;
  }

  /* runtime_ensure's `notice` (server.rs KeyedNotice) → the HEALTH hint line, or null. */
  function keyedNotice(notice) {
    if (!notice || typeof notice !== "object") return null;
    var port = Number(notice.port);
    if (!(port >= 1 && port <= 65535 && Math.floor(port) === port)) return null;
    if (notice.kind === "needs-key") return fill(KEY_NEEDED, "port", port);
    if (notice.kind === "key-rejected") return fill(KEY_REJECTED, "port", port);
    if (notice.kind === "key-unusable") return fill(KEY_UNUSABLE, "port", port);
    if (notice.kind === "key-not-trusted") return fill(KEY_NOT_TRUSTED, "port", port);
    return null;
  }

  /* app-state.js viewFor's result, adjusted for (a new object; v is not changed).
     extra: { server, switchingTo, watch, hasTurns, hint }
       - Option B (P1, P2): CHANGE enabled in its outline look while the runtime starts; after a
         CHANGE there, the line reads C1. WEIGHTS "Loading…" stays the only spinner.
       - Watchdog (P3, P4): state 4 with the C2–C7 copy. With turns in the transcript the
         line/detail/RETRY block becomes a dashed card at its end (retryCard).
       - Keyed server (P5, P6): the hint shows under HEALTH in state 3. */
  function adjustView(v, state, ctx, extra) {
    var out = {};
    for (var k in v) if (Object.prototype.hasOwnProperty.call(v, k)) out[k] = v[k];
    extra = extra || {};
    out.hint = null;
    out.retryCard = false;
    if (changeDuringStart(state, ctx, extra.server)) {
      out.changeDisabled = false;
      out.changeEmphasis = null;
      if (extra.switchingTo) out.line = fill(SWITCHING, "file", fileName(extra.switchingTo));
    }
    if (state === "runtime-failed") {
      var w = extra.watch;
      if (w) {
        out.model = "model: none";
        out.runtime = w.runtime;
        out.runtimeTone = "warn";
        out.line = w.line;
        out.detail = w.detail;
        out.sub = null;
      }
      out.retryCard = !!(out.retry && extra.hasTurns);
    }
    if (state === "ready" && extra.hint) out.hint = extra.hint;
    return out;
  }

  var api = {
    SWITCHING: SWITCHING,
    STOPPED_LINE: STOPPED_LINE,
    STOPPED_DETAIL: STOPPED_DETAIL,
    STOPPED_RUNTIME: STOPPED_RUNTIME,
    EXITED_LINE: EXITED_LINE,
    EXITED_DETAIL: EXITED_DETAIL,
    EXITED_RUNTIME: EXITED_RUNTIME,
    KEY_NEEDED: KEY_NEEDED,
    KEY_REJECTED: KEY_REJECTED,
    KEY_UNUSABLE: KEY_UNUSABLE,
    KEY_NOT_TRUSTED: KEY_NOT_TRUSTED,
    SUPERSEDED: SUPERSEDED,
    isSuperseded: isSuperseded,
    changeDuringStart: changeDuringStart,
    hostPort: hostPort,
    watchdogFromEvent: watchdogFromEvent,
    keyedNotice: keyedNotice,
    adjustView: adjustView
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ArtificerRuntimeWatch = api;
})(typeof window !== "undefined" ? window : this);
