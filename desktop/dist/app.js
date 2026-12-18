/* Artificer window. Styles are in desktop/dist/chrome.css and empty-state.css.
   Resting markup matches index.html (state 1, no model); app-state.js holds each state's strings.
   The still-arriving assistant bubble (caret plus "Still arriving" label) is created only when
   chat-stream delivers a chunk.
   No typewriter. No second HTTP client. */
(function () {
  var healthModel = document.querySelector("[data-health-model]");
  var healthRuntime = document.querySelector("[data-health-runtime]");
  var weightsPath = document.querySelector("[data-weights-path]");
  var transcript = document.querySelector(".transcript");
  var composer = document.querySelector(".composer");
  var draft = composer ? composer.querySelector("textarea") : null;
  var send = composer ? composer.querySelector(".composer-send") : null;
  var change = document.querySelector(".weights-change");
  var S = window.ArtificerAppState;
  if (!healthModel || !healthRuntime || !weightsPath || !transcript || !draft || !send || !change || !S) {
    return;
  }
  var healthPip = document.querySelector(".health-pip");
  var healthEndpoint = document.querySelector("[data-health-endpoint]");
  var healthNote = document.querySelector("[data-health-note]");
  var weightsStatus = document.querySelector("[data-weights-status]");
  var pathRow = document.querySelector("[data-weights-pathrow]");
  var pathInput = document.getElementById("weights-path-input");
  var pathLoad = document.querySelector(".weights-load");
  var emptyState = document.querySelector("[data-empty-state]");
  var emptyLine = document.querySelector("[data-empty-line]");
  var emptySub = document.querySelector("[data-empty-sub]");
  var emptyDetail = document.querySelector("[data-empty-detail]");
  var retry = document.querySelector("[data-empty-retry]");
  /* 0.1.2 (runtime-watch.js): Option B, watchdog, keyed-server notice. Absent → as 0.1.1. */
  var RW = window.ArtificerRuntimeWatch || null;
  var healthHint = document.querySelector("[data-health-hint]");
  var switchingTo = ""; // the file a CHANGE during a start switched to (P2)
  var watchState = null; // the watchdog's copy while state 4 shows it (P3, P4)
  var keyedHint = null; // C8 / C9 for the model loaded last (P5, P6)
  var loadToken = 0; // the newest loadChosen; older results are ignored (Option B)

  var tauri = window.__TAURI__;
  var invoke = tauri && tauri.core && tauri.core.invoke;
  var caps = { stream: false, loaded_model: false };
  var weightFiles = [];
  var launchModel = "";
  var templateOpensThink = null; // /v1/models `template_opens_think`, when the server reports it
  var weightsNote = document.querySelector("[data-weights-note]");
  var backendBadgeEl = document.querySelector("[data-backend-badge]");
  var M = window.ArtificerMetrics;
  var T = window.ArtificerThinking;
  var THINK_TICK_MS = 1000;
  var messageSeq = 0;
  /* Open/closed Thinking state per message id. Collapsed unless the user opened it. */
  var thinkingOpen = {};
  var RATE_TICK_MS = 500;
  var busy = false;
  var activeStream = null;
  var appState = "no-model";
  var appCtx = {};
  var chatEnabled = false; // composer + Send: only once a model is loaded
  var server = null; // { endpoint, reused } once a server answers /health
  var pendingPath = ""; // last picked or typed path, for RETRY
  var pickerOpen = false; // CHANGE and LOAD stay disabled while the native dialog is open
  var lastView = null; // the view setAppState applied last
  var history = []; // turns sent with each message (app-state.js historyAdd/historyFinish)
  /* 0.1.2. historyNodes: the transcript article of each history entry, so the divider can sit
     above the first turn the model still sees. summary: the text from the last
     artificer_compressed, sent as history_summary; in memory only, cleared on a model load, a
     real reset and quit. */
  var historyNodes = [];
  var summary = null;
  var settings = S.defaultSettings();
  /* 0.1.2: the saved "Compress at" / "Summary size" percentages (overflow-settings.json
     kept apart from `settings`); null follows the server. */
  var overflowPrefs = S.defaultOverflowSettings();
  var modelInfo = emptyModelInfo();
  /* The context meter: used = the last turn's usage.total_tokens (null = unknown, held when a
     turn has no count); state = the word kept until the next send. live (0.1.3): the estimate
     while a reply streams (app-state.js liveMeterUsed), shown instead of used until the turn
     ends; never written into used, so a turn without a server count keeps the last real one. */
  var meter = { used: null, state: null, summaryCut: false, summaryOmitted: false, live: null };
  /* F6: counts the meter's resets (a model load, a new conversation). A turn remembers the epoch it
     started in; if the meter was reset since, its count and states belong to the old model and are
     dropped. */
  var meterEpoch = 0;
  var meterEls = null;
  var ctxStripEl = null;
  var nav = window.navigator || {};
  var isMac = /Mac|iPhone|iPad/.test(String(nav.platform || nav.userAgent || ""));
  var options = null; // the Options popover, once built (needs the title bar)
  var pctEdit = false; // a % box holds an edit that was rejected (its own marks and line show)
  var kbdHintEl = null;
  /* 0.2.0 V6 (images.js): attach, paste, drop, thumbnails and the Projector control. Absent
     (or no Tauri bridge) → text only, as before. Image bytes stay in images.js until a send;
     the history keeps text with "[image not stored]" placeholders. */
  var IM = window.ArtificerImages || null;
  var images = IM && invoke
    ? IM.mount({
        document: document,
        composer: composer,
        draft: draft,
        weights: document.querySelector(".weights"),
        invoke: invoke,
        FileReader: window.FileReader,
        onProjector: projectorChanged,
        onProjectorError: function (text) { showText(weightsNote, text); }
      })
    : null;

  function emptyModelInfo() {
    return { nCtx: null, modes: null, backend: null, maxReply: null, compressAt: null, compressAtTokens: null, summaryTarget: null };
  }

  function posNum(v) {
    return typeof v === "number" && v > 0 ? v : null;
  }

  /* Weights-row badge from /health `backend`. Missing → "Backend unknown", never CPU. */
  function showBackend(backend) {
    if (!backendBadgeEl || !M) return;
    var b = M.backendBadge(backend);
    backendBadgeEl.textContent = b.text;
    backendBadgeEl.setAttribute("data-tone", b.tone);
    backendBadgeEl.title = b.title;
    backendBadgeEl.hidden = !(lastView && S.badgeVisible(lastView, b.text));
    fitWeightsPath(); // badge width changed → room for the path changed
  }

  /* Weights path: full absolute path in data-full-path + title; shown middle-truncated
     (filename intact) to the longest form that fits the row. */
  function getWeightsPath() {
    return weightsPath.getAttribute("data-full-path") || weightsPath.textContent;
  }

  function fitWeightsPath() {
    var full = getWeightsPath();
    var forms = M && M.pathCandidates ? M.pathCandidates(full) : [full];
    for (var i = 0; i < forms.length; i++) {
      weightsPath.textContent = forms[i];
      if (weightsPath.scrollWidth <= weightsPath.clientWidth) return;
    }
  }

  function setWeightsPath(text) {
    weightsPath.setAttribute("data-full-path", text);
    weightsPath.title = text;
    fitWeightsPath();
  }
  window.addEventListener("resize", fitWeightsPath);

  function hasTurns() {
    return !!transcript.querySelector(".turn");
  }

  /* Empty-state line: "{CHANGE}" becomes the inline CHANGE reference (text only, not a button). */
  function setEmptyLine(text) {
    while (emptyLine.firstChild) emptyLine.removeChild(emptyLine.firstChild);
    var parts = String(text || "").split("{CHANGE}");
    for (var i = 0; i < parts.length; i++) {
      if (i > 0) {
        var ref = document.createElement("span");
        ref.className = "ref-change";
        ref.textContent = "Change";
        emptyLine.appendChild(ref);
      }
      if (parts[i]) emptyLine.appendChild(document.createTextNode(parts[i]));
    }
  }

  function showText(el, text) {
    if (!el) return;
    el.hidden = text == null || text === "";
    el.textContent = el.hidden ? "" : text;
  }

  /* One view state from app-state.js onto the DOM (states 1-7 of the first-launch empty state). */
  function setAppState(state, ctx) {
    appState = state;
    appCtx = ctx || {};
    var v = S.viewFor(state, { server: server, model: appCtx.model, path: appCtx.path, error: appCtx.error, runtimeUp: appCtx.runtimeUp });
    if (state !== "starting") switchingTo = "";
    if (state !== "runtime-failed") watchState = null;
    if (RW) v = RW.adjustView(v, state, appCtx, { server: server, switchingTo: switchingTo, watch: watchState, hasTurns: hasTurns(), hint: keyedHint });
    if (healthPip) healthPip.setAttribute("data-tone", v.pipTone);
    healthModel.textContent = v.model;
    healthRuntime.textContent = v.runtime;
    if (v.runtimeTone) healthRuntime.setAttribute("data-tone", v.runtimeTone);
    else healthRuntime.removeAttribute("data-tone");
    showText(healthEndpoint, v.endpoint);
    showText(healthNote, v.note);
    showText(healthHint, v.hint);
    if (v.weightsEmpty) weightsPath.setAttribute("data-empty", "");
    else weightsPath.removeAttribute("data-empty");
    setWeightsPath(v.weightsValue);
    showText(weightsStatus, v.weightsStatus);
    lastView = v;
    if (backendBadgeEl) backendBadgeEl.hidden = !S.badgeVisible(v, backendBadgeEl.textContent);
    if (v.changeEmphasis) change.setAttribute("data-emphasis", v.changeEmphasis);
    else change.removeAttribute("data-emphasis");
    var controls = S.controlsFor(v, pickerOpen);
    change.disabled = controls.changeDisabled;
    if (pathRow) pathRow.hidden = !v.pathRow;
    if (pathInput) {
      pathInput.disabled = v.pathRowDisabled;
      if (v.pathValue != null) pathInput.value = v.pathValue;
      if (v.pathInvalid) {
        pathInput.setAttribute("aria-invalid", "true");
        pathInput.setAttribute("aria-describedby", "weights-error");
      } else {
        pathInput.removeAttribute("aria-invalid");
        pathInput.removeAttribute("aria-describedby");
      }
    }
    if (pathLoad) pathLoad.disabled = controls.loadDisabled;
    if (weightsNote) {
      weightsNote.hidden = !v.pathError;
      weightsNote.textContent = v.pathError || "";
      if (v.pathErrorDetail) {
        var detail = document.createElement("span");
        detail.className = "weights-error-detail";
        detail.textContent = v.pathErrorDetail;
        weightsNote.appendChild(detail);
      }
    }
    // The empty-state block shows only while the transcript has no turns.
    var empty = !hasTurns();
    if (emptyState) emptyState.hidden = !empty && !v.retryCard;
    placeRetryCard(!!v.retryCard);
    if (empty) transcript.setAttribute("data-empty", "");
    else transcript.removeAttribute("data-empty");
    if (emptyLine) setEmptyLine(v.line);
    showText(emptySub, v.sub);
    showText(emptyDetail, v.detail);
    if (retry) retry.hidden = !v.retry;
    chatEnabled = !v.composerDisabled;
    if (images) images.setEnabled(chatEnabled);
    // While compressing, the composer stays dimmed and disabled until the waiting message
    // has sent (endCompressing); a state repaint (health, runtime) must not re-enable it.
    draft.disabled = v.composerDisabled || !!(activeStream && activeStream.compressing);
    if (v.composerDisabled || !hasTurns()) draft.placeholder = v.placeholder;
    if (!busy) send.disabled = v.sendDisabled;
    if (v.focusComposer && draft.focus) draft.focus();
  }

  /* P3: with turns in the transcript, state 4's line/detail/RETRY block shows as a dashed card
     at the end of the transcript (the same element, so RETRY keeps its handler). */
  function placeRetryCard(card) {
    if (!emptyState) return;
    if (card) {
      emptyState.classList.add("retry-card");
      if (transcript.lastChild !== emptyState) transcript.appendChild(emptyState);
    } else if (emptyState.classList.contains("retry-card")) {
      emptyState.classList.remove("retry-card");
    }
  }

  function leaveEmptyState() {
    if (emptyState) emptyState.hidden = true;
    transcript.removeAttribute("data-empty");
  }

  function refreshBackend() {
    return invoke("check_health")
      .then(function (view) {
        showBackend(view && view.backend);
        return view;
      })
      .catch(function () {
        showBackend(null);
        return null;
      });
  }

  function setModel(id) {
    if (!id) return;
    launchModel = id;
    if (appState === "ready" || appState === "reused") healthModel.textContent = "model: " + id;
  }

  /* 0.1.3: main-transcript scroll lock. follow: the transcript is pinned to its bottom, so new
     turns and deltas scroll into view. Scrolling up (wheel, keys, the scroll bar) lets go; the
     "Jump to latest" button (shown only while let go and the transcript overflows) or scrolling
     back to the bottom pins it again, and so does sending a message. */
  var FOLLOW_SLACK_PX = 24;
  var follow = true;
  var lastScrollTop = 0;
  var jumpBtn = null;

  function transcriptAtBottom() {
    return !T || T.atBottom(transcript.scrollTop || 0, transcript.clientHeight || 0, transcript.scrollHeight || 0, FOLLOW_SLACK_PX);
  }

  function transcriptOverflows() {
    return (transcript.scrollHeight || 0) > (transcript.clientHeight || 0) + FOLLOW_SLACK_PX;
  }

  function updateJump() {
    if (jumpBtn) jumpBtn.hidden = follow || !transcriptOverflows();
  }

  function letGo() {
    if (!follow) return;
    follow = false;
    updateJump();
  }

  function scrollToLatest() {
    follow = true;
    transcript.scrollTop = transcript.scrollHeight || 0;
    lastScrollTop = transcript.scrollTop || 0;
    updateJump();
  }

  function buildJump() {
    var wrap = document.createElement("div");
    wrap.className = "jump-latest-wrap";
    var b = document.createElement("button");
    b.type = "button";
    b.className = "jump-latest";
    b.hidden = true;
    b.setAttribute("aria-label", "Jump to latest message");
    var glyph = document.createElement("span");
    glyph.className = "jump-latest-glyph";
    glyph.setAttribute("aria-hidden", "true");
    glyph.textContent = "\u2193";
    b.appendChild(glyph);
    b.appendChild(document.createTextNode("Jump to latest"));
    b.addEventListener("click", function () {
      scrollToLatest();
      if (draft && draft.focus) draft.focus(); // the button hides; keep keyboard focus somewhere useful
    });
    wrap.appendChild(b);
    if (transcript.parentNode) transcript.parentNode.insertBefore(wrap, transcript.nextSibling);
    return b;
  }

  jumpBtn = buildJump();
  transcript.addEventListener("scroll", function () {
    var top = transcript.scrollTop || 0;
    if (transcriptAtBottom()) follow = true;
    else if (top < lastScrollTop - 1) follow = false; // content only grows, so moving up is the user
    lastScrollTop = top;
    updateJump();
  });
  // A wheel or key scroll up lets go at once, before a delta's scroll can pull the view back.
  // 0.1.3 fix: a wheel or key up only lets go if the transcript could actually scroll up.
  function transcriptCanScrollUp() {
    return transcriptOverflows() && (transcript.scrollTop || 0) > 0;
  }

  // A wheel inside an expanded Thinking body that can still scroll up scrolls that body, not the
  // transcript. At the body's top the wheel chains to the transcript, so then it counts.
  function wheelInScrolledThinking(ev) {
    var t = ev && ev.target;
    var body = t && t.closest ? t.closest(".thinking-body") : null;
    return !!body && (body.scrollHeight || 0) > (body.clientHeight || 0) && (body.scrollTop || 0) > 0;
  }

  // Arrow keys on a Thinking header button or inside a Thinking body don't scroll the transcript.
  function keyInThinking(ev) {
    var t = ev && ev.target;
    return !!(t && t.closest && t.closest(".thinking"));
  }

  transcript.addEventListener("wheel", function (ev) {
    if (ev && ev.deltaY < 0 && transcriptCanScrollUp() && !wheelInScrolledThinking(ev)) letGo();
  });
  transcript.addEventListener("keydown", function (ev) {
    var k = ev && ev.key;
    if ((k === "ArrowUp" || k === "PageUp" || k === "Home") && transcriptCanScrollUp() && !keyInThinking(ev)) letGo();
  });

  function scrollTurn(node) {
    if (!follow) {
      updateJump(); // the reply grew below the view: the button shows once it overflows
      return;
    }
    if (node && node.scrollIntoView) node.scrollIntoView(false);
    lastScrollTop = transcript.scrollTop || 0;
    updateJump();
  }

  function appendUser(text) {
    var article = document.createElement("article");
    article.className = "turn turn-user";
    var role = document.createElement("span");
    role.className = "turn-role";
    role.textContent = "User";
    var p = document.createElement("p");
    p.textContent = text;
    article.appendChild(role);
    article.appendChild(p);
    leaveEmptyState();
    transcript.appendChild(article);
    follow = true; // sending pins the transcript again (0.1.3)
    scrollTurn(article);
    return article;
  }

  /* A whole reply at once (no stream). reply: {implicitOpen, elapsedMs} for a model reply,
     which gets the same Thinking split and fold as a streamed one; omitted for a notice. */
  function appendFinished(text, reply) {
    var article = document.createElement("article");
    article.className = "turn turn-assistant";
    var role = document.createElement("span");
    role.className = "turn-role";
    role.textContent = "Assistant";
    article.appendChild(role);
    var answer = text;
    if (reply && T) {
      var id = "m" + ++messageSeq;
      article.setAttribute("data-message-id", id);
      var parse = T.finalSplit(text, { implicitOpen: reply.implicitOpen }, null);
      if (parse.thinking) {
        var thinking = buildThinking(id);
        thinking.section.hidden = false;
        thinking.body.textContent = parse.thinking;
        thinking.label.textContent = T.headerText({ streaming: false, elapsedMs: reply.elapsedMs, state: parse.state, finishReason: null });
        article.appendChild(thinking.section);
      }
      answer = parse.answer;
    }
    var p = document.createElement("p");
    p.textContent = answer;
    article.appendChild(p);
    transcript.appendChild(article);
    scrollTurn(article);
    return article;
  }

  /* Streaming reply: assistant bubble, caret, "Still arriving" label. */
  function beginStream() {
    var article = document.createElement("article");
    article.className = "turn turn-assistant turn-streaming";
    article.setAttribute("aria-busy", "true");
    var role = document.createElement("span");
    role.className = "turn-role";
    role.textContent = "Assistant";
    var p = document.createElement("p");
    var answerNode = document.createTextNode("");
    p.appendChild(answerNode);
    var caret = document.createElement("span");
    caret.className = "caret";
    caret.setAttribute("aria-hidden", "true");
    p.appendChild(caret);
    var id = "m" + ++messageSeq;
    article.setAttribute("data-message-id", id);
    var thinking = buildThinking(id);
    var note = document.createElement("span");
    note.className = "stream-note stream-rate";
    note.setAttribute("data-stream-rate", "");
    note.setAttribute("aria-live", "off");
    note.textContent = "Still arriving";
    article.appendChild(role);
    article.appendChild(thinking.section);
    article.appendChild(p);
    article.appendChild(note);
    transcript.appendChild(article);
    scrollTurn(article);
    draft.value = "";
    draft.placeholder = "Message Artificer";
    var view = {
      id: id, article: article, p: p, answerNode: answerNode, caret: caret, note: note, text: "",
      meter: null, tick: null, thinking: thinking, parse: null, implicitOpen: T ? T.implicitOpenFor(launchModel, templateOpensThink) : false,
      startMs: nowMs(), thinkStartMs: null, thinkEndMs: null, thinkTick: null, stopped: false, done: false,
      liveTokens: 0, meterBase: null, meterEpoch: null
    };
    article.__view = view;
    if (T) {
      view.thinkTick = setInterval(function () { renderThinkingHeader(view); }, THINK_TICK_MS);
    }
    if (M) {
      view.meter = new M.RollingRate(2000);
      // Re-render the rolling average ~every 500 ms (not per delta) so the number is readable.
      view.tick = setInterval(function () {
        if (view.meter.count > 0) note.textContent = M.liveReadout(view.meter.rate());
      }, RATE_TICK_MS);
    }
    return view;
  }

  function nowMs() {
    return window.performance && performance.now ? performance.now() : Date.now();
  }

  function appendDelta(view, chunk) {
    if (!view || !chunk || view.frozen || view.done) return;
    // 0.1.3: the first delta is when the model starts writing; the live thinking timer counts from
    // here, so the prompt read (prefill) isn't in it, like the server's thinking_ms.
    if (view.thinkStartMs == null) view.thinkStartMs = nowMs();
    view.text += chunk;
    if (view.meter) view.meter.push(nowMs()); // arrival times for tok/s only; never a token count
    view.liveTokens++;
    liveMeter(view);
    renderReply(view, false, null);
    scrollTurn(view.article);
  }

  /* Thinking section: a real <button> header (Enter/Space are native), body below it.
     Hidden until the reply has thinking text. Collapsed by default. */
  function buildThinking(id) {
    var section = document.createElement("div");
    section.className = "thinking";
    section.hidden = true;
    var toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "thinking-toggle";
    toggle.setAttribute("aria-expanded", "false");
    toggle.setAttribute("aria-controls", id + "-thinking");
    var chevron = document.createElement("span");
    chevron.className = "thinking-chevron";
    chevron.setAttribute("aria-hidden", "true");
    chevron.textContent = "\u25b8";
    var label = document.createElement("span");
    label.className = "thinking-label";
    toggle.appendChild(chevron);
    toggle.appendChild(label);
    var body = document.createElement("div");
    body.className = "thinking-body";
    body.id = id + "-thinking";
    body.setAttribute("role", "region");
    body.setAttribute("aria-label", "Thinking");
    body.hidden = true;
    var t = { section: section, toggle: toggle, chevron: chevron, label: label, body: body, stick: true };
    body.addEventListener("scroll", function () {
      t.stick = T.atBottom(body.scrollTop, body.clientHeight, body.scrollHeight);
    });
    toggle.addEventListener("click", function () {
      setThinkingOpen(id, t, toggle.getAttribute("aria-expanded") !== "true");
    });
    section.appendChild(toggle);
    section.appendChild(body);
    setThinkingOpen(id, t, !!thinkingOpen[id]);
    return t;
  }

  function setThinkingOpen(id, t, open) {
    thinkingOpen[id] = open;
    t.toggle.setAttribute("aria-expanded", open ? "true" : "false");
    t.chevron.textContent = open ? "\u25be" : "\u25b8";
    t.body.hidden = !open;
    if (open && t.stick) t.body.scrollTop = t.body.scrollHeight;
  }

  function renderThinkingHeader(view) {
    if (!T || !view.parse || !view.parse.thinking) return;
    var end = view.thinkEndMs != null ? view.thinkEndMs : nowMs();
    var serverMs = view.finish ? view.finish.thinkingMs : null; // server-measured, prefill excluded
    view.thinking.label.textContent = T.headerText({
      streaming: !view.done && view.parse.state === "open",
      elapsedMs: T.liveThinkingMs(serverMs, view.thinkStartMs, end),
      state: view.parse.state,
      finishReason: view.finish ? view.finish.finishReason : null,
      thinkingTokens: view.finish ? view.finish.thinkingTokens : null,
      maxTokens: view.finish ? view.finish.maxTokens : null,
      limitHitInThinking: view.finish ? view.finish.limitHitInThinking : null
    });
  }

  /* Re-split the whole reply and paint thinking + answer. final: stream has ended. */
  function renderReply(view, final, finishReason) {
    if (!T) {
      view.answerNode.data = view.text;
      return;
    }
    var opts = { implicitOpen: view.implicitOpen };
    var parse = final ? T.finalSplit(view.text, opts, finishReason) : T.split(view.text, opts);
    if (view.thinkEndMs == null && (parse.state === "closed" || final)) view.thinkEndMs = nowMs();
    view.parse = parse;
    var t = view.thinking;
    if (parse.thinking) {
      t.section.hidden = false;
      if (t.body.textContent !== parse.thinking) t.body.textContent = parse.thinking;
      if (t.stick && !t.body.hidden) t.body.scrollTop = t.body.scrollHeight;
    } else {
      t.section.hidden = true;
    }
    view.answerNode.data = parse.answer;
    renderThinkingHeader(view);
  }

  /* The one notice row under the reply (limit / Stop / error). detail: optional second
     line in muted mono (the server's error message). */
  function showNotice(view, text, reason, detail) {
    var old = view.article.querySelectorAll(".stream-notice");
    for (var i = 0; i < old.length; i++) old[i].remove();
    if (!text) return;
    var n = document.createElement("p");
    n.className = "stream-notice";
    n.setAttribute("data-reason", reason);
    n.setAttribute("role", reason === "error" ? "alert" : "status");
    n.appendChild(document.createTextNode(text));
    if (detail) {
      var d = document.createElement("span");
      d.className = "stream-notice-detail";
      d.textContent = detail;
      n.appendChild(d);
    }
    view.p.parentNode.insertBefore(n, view.p.nextSibling);
  }

  function showError(view, message) {
    var e = T ? T.errorNotice(message) : { main: "Couldn\u2019t generate a reply.", detail: message };
    if (S.isContextOverflow(message)) e.main = S.CONTEXT_OVERFLOW_NOTICE; // same notice, detail unchanged
    if (view.note.parentNode) view.note.remove(); // no readout on an error
    showNotice(view, e.main, "error", e.detail);
    scrollTurn(view.article);
  }

  function stopLive(view) {
    if (view.tick) clearInterval(view.tick);
    view.tick = null;
    if (view.thinkTick) clearInterval(view.thinkTick);
    view.thinkTick = null;
    view.article.classList.remove("turn-streaming");
    view.article.removeAttribute("aria-busy");
    if (view.caret.parentNode) view.caret.remove();
  }

  /* Stop pressed: freeze what the user sees now (caret gone, "Stopped by you."), ignore
     later deltas, and wait for the server's final chunk (finish_reason "user" + its
     counts) to fill in the header count and readout. Prefill can't be interrupted, so a
     Stop during prefill shows "Stopping…" until prefill ends (or the bridge's grace
     period cuts the stream). */
  function freezeForStop(view) {
    if (!view || view.frozen || view.done) return;
    view.frozen = true;
    view.stopped = true;
    stopLive(view);
    if (view.thinkEndMs == null) view.thinkEndMs = nowMs();
    view.finish = T ? T.readDone({ finish_reason: "user" }) : { finishReason: "user" };
    renderReply(view, true, "user");
    // "Stopping…" until the server confirms (final chunk) or the bridge's grace cut.
    if (T) showNotice(view, T.noticeText("user", { pending: true }), "user");
    if (view.note.parentNode) view.note.remove(); // no readout while pending
    scrollTurn(view.article);
  }

  function finishStream(view, content, timings, done) {
    if (!view || view.done) return;
    view.done = true;
    stopLive(view);
    var finish = T ? T.readDone(done) : { finishReason: null, totalTokens: null };
    if (view.stopped && !finish.finishReason) finish.finishReason = "user";
    if (finish.finishReason !== "error" && M && view.meter && (timings || view.meter.count > 0 || finish.totalTokens != null)) {
      // Freeze: server prefill/decode split when present, else the client rate.
      // Token count: server total only; none after a Stop unless the server sent one.
      view.note.textContent = M.finalReadout(timings, { rate: view.meter.rate(), totalTokens: finish.totalTokens });
      if (!view.note.parentNode) view.article.appendChild(view.note);
    } else if (view.note.parentNode) {
      view.note.remove();
    }
    // After a Stop that the server confirmed, keep the text the user saw (the server
    // stops within one token). Any other outcome: the server's text is the truth.
    var keepFrozen = view.stopped && finish.finishReason === "user";
    if (!keepFrozen && typeof content === "string" && content.length && content !== view.text) {
      view.text = content;
    }
    view.finish = finish;
    renderReply(view, true, finish.finishReason);
    if (finish.finishReason === "error") {
      showError(view, finish.errorMessage);
      return;
    }
    if (T) {
      var inThinking = T.limitInThinking(finish.finishReason, finish.limitHitInThinking, view.parse && view.parse.state);
      // 0.1.3: no answer at the limit means finishHistory drops the question too (historyFinish,
      // same answer as finishHistory reads); say so in the notice.
      var kept = S.replyAnswer(T, view.text, view.implicitOpen, finish.finishReason).replace(/\s+/g, "");
      showNotice(view, T.noticeText(finish.finishReason, {
        maxTokens: finish.maxTokens,
        answered: !inThinking && !!(view.parse && view.parse.answer.replace(/\s+/g, "")),
        dropped: finish.finishReason === "length" && !kept,
        beforeReply: finish.finishReason === "user" && T.stoppedBeforeReply(finish.totalTokens, view.text)
      }), finish.finishReason);
    }
    scrollTurn(view.article);
  }

  /* Copying a reply copies the answer only. A selection that touches a Thinking
     section has those parts dropped; a selection wholly inside one body is left alone. */
  transcript.addEventListener("copy", function (ev) {
    if (!T || !window.getSelection || !ev.clipboardData) return;
    var sel = window.getSelection();
    if (!sel || sel.rangeCount === 0 || sel.isCollapsed) return;
    var range = sel.getRangeAt(0);
    var anc = range.commonAncestorContainer;
    var el = anc.nodeType === 1 ? anc : anc.parentNode;
    if (el && el.closest && el.closest(".thinking-body")) return;
    var frag = range.cloneContents();
    if (!frag.querySelector(".thinking, .thinking-body, .thinking-toggle, .stream-notice, .stream-note, .turn-role") && !(el && el.closest && el.closest(".thinking"))) return;
    var segments = [];
    var kids = frag.childNodes;
    for (var i = 0; i < kids.length; i++) collectSegments(kids[i], segments);
    ev.clipboardData.setData("text/plain", T.joinCopySegments(segments));
    ev.preventDefault();
  });

  function collectSegments(node, out) {
    if (node.nodeType === 3) {
      if (node.data) out.push({ kind: "other", text: node.data });
      return;
    }
    if (node.nodeType !== 1) return;
    if (node.classList.contains("thinking") || node.classList.contains("thinking-body") || node.classList.contains("thinking-toggle")) {
      out.push({ kind: "thinking", text: node.textContent });
      return;
    }
    if (node.classList.contains("stream-notice") || node.classList.contains("stream-note") || node.classList.contains("caret") || node.classList.contains("turn-role")) {
      out.push({ kind: "chrome", text: node.textContent });
      return;
    }
    if (node.tagName === "P") {
      out.push({ kind: "answer", text: node.textContent });
      return;
    }
    for (var c = node.firstChild; c; c = c.nextSibling) collectSegments(c, out);
  }

  /* `.gguf` files in the weights folder: only used to show the full path of a model a running
     server already has loaded. Never shown as if it were loaded. */
  function showWeights(files) {
    weightFiles = files || [];
  }

  function fileForModel(id) {
    if (!id) return "";
    return weightFiles.filter(function (file) {
      return file.indexOf(id) !== -1;
    })[0] || "";
  }

  setAppState("no-model");
  if (!invoke) {
    setAppState("runtime-failed", { error: "The window cannot reach the app (no Tauri IPC)." });
    return;
  }

  /* ---- Runtime hook (in-process server) -------------------------------------------------
     The only two places the window learns about a server:
       runtime.probe()   at launch: is a server already answering? Never starts one.
       runtime.ensure()  before a load (CHANGE, LOAD, RETRY): resolve once a server answers,
                         starting the built-in one if there is none; reject with its error text.
       runtime.onEvent({ kind: "starting" | "ready" | "failed" | "exited", endpoint, reused, error })
                         push updates from the server (e.g. a Tauri event) into the view.
     The bridge (src/server.rs) reuses an Artificer server already on 127.0.0.1:8080, else runs the
     server in the app on a free local port with the picked file; its events arrive on
     "artificer://runtime". ensure(path) resolves { endpoint, reused, loaded, model }: loaded is
     true when the built-in server was just started with that file (no second load). */
  var runtime = {
    probe: function () {
      return invoke("runtime_probe").then(function (found) {
        if (!found) throw new Error("no runtime is running");
        return refreshBackend().then(function () {
          return { endpoint: found.endpoint, reused: !!found.reused };
        });
      });
    },
    ensure: function (path) {
      return invoke("runtime_ensure", { path: path });
    },
    onEvent: function (ev) {
      if (!ev) return;
      var watch = RW ? RW.watchdogFromEvent(ev) : null;
      if (watch) {
        // The server died or went silent: state 4 with RETRY, never a send that hangs.
        server = null;
        chatEnabled = false;
        if (busy) stopStream();
        watchState = watch;
        setAppState("runtime-failed", { path: pendingPath, error: watch.detail });
        return;
      }
      if (ev.kind === "ready") {
        server = { endpoint: ev.endpoint || null, reused: !!ev.reused };
        return;
      }
      var shown = S.runtimeEventState(ev, pendingPath);
      if (!shown) return;
      if (shown.state === "runtime-failed") {
        server = null;
        chatEnabled = false;
      }
      setAppState(shown.state, shown.ctx);
    }
  };
  window.ArtificerRuntime = runtime;
  if (tauri.event && tauri.event.listen) {
    tauri.event.listen("artificer://runtime", function (e) {
      runtime.onEvent(e && e.payload);
    });
  }
  /* ---- end runtime hook ------------------------------------------------------------------------ */

  /* Client caps come from this build, not from a server: read them even on a cold launch (no
     server until a model is loaded), or every send takes the non-streaming path. */
  var capsReady = invoke("client_caps").then(
    function (reported) {
      caps = S.readCaps(reported);
    },
    function () {}
  );

  /* Launch: show state 1, then look for a server that is already running (state 7 when it has a
     model). No server is not an error: one is needed only once a model is picked. */
  var launchReady = runtime
    .probe()
    .then(function (found) {
      server = found;
      return capsReady.then(function () {
        if (!caps.loaded_model) return "";
        return invoke("loaded_model");
      });
    })
    .then(function (id) {
      if (!id) {
        setAppState("no-model");
        return "";
      }
      launchModel = id;
      return Promise.all([refreshModelInfo(), invoke("local_weight_files").then(showWeights).catch(function () {})])
        .then(function () {
          setAppState(server && server.reused ? "reused" : "ready", { model: id, path: fileForModel(id) || id });
          return id;
        });
    })
    .catch(function () {
      server = null;
      setAppState("no-model");
      return "";
    });

  Promise.all([launchReady, invoke("smoke_prompt").catch(function () { return ""; })])
    .then(function (result) {
      var modelId = result[0];
      var smoke = (result[1] || "").replace(/^\s+|\s+$/g, "");
      if (!modelId || !smoke || !chatEnabled) return;
      if (!caps.stream || !tauri.core.Channel) return;
      // After the resting frame has painted, then stream. Unset env never reaches here.
      requestAnimationFrame(function () {
        requestAnimationFrame(function () {
          startStream(smoke);
        });
      });
    });

  invoke("local_weight_files").then(showWeights).catch(function () {});

  /* /v1/models `template_opens_think` (optional). Missing → name match in thinking.js. */
  function refreshModelInfo() {
    return invoke("loaded_model_info")
      .then(function (info) {
        templateOpensThink = info && typeof info.template_opens_think === "boolean" ? info.template_opens_think : null;
        modelInfo = {
          nCtx: info && typeof info.n_ctx === "number" && info.n_ctx > 0 ? info.n_ctx : null,
          modes: info && Array.isArray(info.overflow_modes) ? info.overflow_modes.slice() : null,
          backend: info && typeof info.backend === "string" ? info.backend : null,
          // 0.1.2: the server's reply cap and trigger settings (absent before 0.1.2).
          maxReply: info ? posNum(info.max_reply_tokens) : null,
          compressAt: info ? posNum(info.compress_at) : null,
          compressAtTokens: info ? posNum(info.compress_at_tokens) : null,
          summaryTarget: info ? posNum(info.summary_target) : null
        };
        // A model load starts the meter at 0.
        meterEpoch++;
        meter = { used: modelInfo.nCtx ? 0 : null, state: null, summaryCut: false, summaryOmitted: false, live: null };
        if (typeof renderOptions === "function") renderOptions();
        if (typeof migrateBudget === "function") migrateBudget();
      })
      .catch(function () {
        templateOpensThink = null;
        modelInfo = emptyModelInfo();
        meterEpoch++;
        meter = { used: null, state: null, summaryCut: false, summaryOmitted: false, live: null };
        if (typeof renderMeter === "function") renderMeter();
      });
  }

  /* Chat turns on only once the caps and the template flag are in, so the first reply streams
     and its thinking folds. A state change meanwhile (a server event) wins. */
  function showLoadedId(id, path) {
    if (!id) return;
    launchModel = id;
    refreshBackend();
    return Promise.all([capsReady, refreshModelInfo()]).then(function () {
      if (appState !== "starting") return;
      setAppState(server && server.reused ? "reused" : "ready", { model: id, path: path });
    });
  }

  /* One load: runtime first (state 2 → 4 on failure), then the file (→ 3/7, or 5 on failure). */
  function loadChosen(path) {
    path = String(path || "").replace(/^\s+|\s+$/g, "");
    var problem = S.typedPathProblem(path);
    if (problem) {
      setAppState("path-invalid", { path: path, error: problem });
      return;
    }
    // Option B: a CHANGE while the runtime starts replaces that start (P2 "Switching to …").
    var switching = RW && RW.changeDuringStart(appState, appCtx, server) ? path : "";
    var token = ++loadToken;
    keyedHint = null; // C8 / C9 show until the next model load
    pendingPath = path;
    chatEnabled = false;
    resetConversation(); // a new model starts a new conversation (and drops the cached summary)
    switchingTo = switching;
    setAppState("starting", { path: path, runtimeUp: !!server });
    runtime
      .ensure(path)
      .then(
        function (found) {
          if (token !== loadToken) return; // a newer CHANGE owns the window
          server = { endpoint: found.endpoint, reused: !!found.reused };
          keyedHint = RW ? RW.keyedNotice(found.notice) : null;
          if (found.loaded && found.model) {
            showLoadedId(found.model, path); // the built-in server started with this file
            return;
          }
          setAppState("starting", { path: path, runtimeUp: true });
          return invoke("load_local_weights", { path: path }).then(
            function (id) {
              if (token !== loadToken) return;
              showLoadedId(id, path);
            },
            function (err) {
              if (token !== loadToken) return;
              // Watchdog exited/unresponsive already set state 4 (RETRY). A late
              // load_local_weights rejection must not replace that with load-failed.
              if (appState === "runtime-failed") return;
              var text = S.errorText(err);
              setAppState(S.isPathError(text) ? "path-invalid" : "load-failed", { path: path, error: text });
            }
          );
        },
        function (err) {
          if (token !== loadToken || (RW && RW.isSuperseded(err))) return;
          var failed = S.ensureFailure(err);
          if (failed.state === "runtime-failed") server = null;
          setAppState(failed.state, { path: path, error: failed.error });
        }
      );
  }

  /* Picker open/closed: CHANGE and LOAD off while it is open (same disabled style as loading). */
  function setPickerOpen(open) {
    pickerOpen = open;
    if (!lastView) return;
    var controls = S.controlsFor(lastView, open);
    change.disabled = controls.changeDisabled;
    if (pathLoad) pathLoad.disabled = controls.loadDisabled;
  }

  function applyPick(result) {
    setPickerOpen(false); // pick, cancel or error: re-enable before anything else
    if (!result) return; // a real Cancel
    if (result.load) {
      loadChosen(result.load);
      return;
    }
    setAppState(result.state, result.ctx);
    if (result.focusPath && pathInput && pathInput.focus) pathInput.focus();
  }

  /* CHANGE: native picker. Cancel keeps the current state; errors are shown, never swallowed. */
  change.addEventListener("click", function () {
    if (change.disabled || pickerOpen) return;
    setPickerOpen(true);
    invoke("pick_local_weights").then(
      function (picked) {
        applyPick(S.pickResult(true, picked));
      },
      function (err) {
        applyPick(S.pickResult(false, err));
      }
    );
  });

  if (pathLoad && pathInput) {
    pathLoad.addEventListener("click", function () {
      if (pickerOpen) return;
      loadChosen(pathInput.value);
    });
    pathInput.addEventListener("keydown", function (ev) {
      if (ev.key === "Enter" && !pickerOpen) {
        ev.preventDefault();
        loadChosen(pathInput.value);
      }
    });
  }

  /* RETRY (state 4): check for / start the runtime again, then reload the last file, if any. */
  if (retry) {
    retry.addEventListener("click", function () {
      watchState = null; // the watchdog's copy is for the server that died, not this attempt
      if (pendingPath) {
        loadChosen(pendingPath);
        return;
      }
      runtime
        .probe()
        .then(function (found) {
          server = found;
          setAppState("no-model");
        })
        .catch(function (err) {
          setAppState("runtime-failed", { error: S.errorText(err) });
        });
    });
  }

  function startStream(text, sentImages) {
    var withImages = !!(IM && sentImages && sentImages.length);
    if (busy || (!text && !withImages) || !chatEnabled) return;
    if (!caps.stream || !tauri.core.Channel) return;
    busy = true;
    if (images && images.setBusy) images.setBusy(true);
    var userNode = appendUser(text);
    var imageNames = withImages ? sentImages.map(function (i) { return i.name; }) : [];
    if (withImages) IM.appendNotStored(document, userNode, imageNames);
    // The history keeps text only: an image turn is its text plus one placeholder per image.
    history = S.historyAdd(history, withImages ? IM.historyText(text, sentImages.length) : text);
    historyNodes = historyNodes.concat([userNode]);
    var sent = history;
    var opts = sendOptions();
    var limits = sendLimitsNow();
    clearMeterWord();
    var epoch = meterEpoch;
    activeStream = beginStream();
    var view = activeStream;
    view.meterBase = meter.used;
    view.meterEpoch = epoch;
    view.sent = sent;
    view.sentText = text;
    view.images = withImages ? sentImages : null;
    if (withImages) {
      // The server reads (decodes and encodes) the images before the first token; Stop works.
      view.reading = true;
      view.note.textContent = IM.READING;
      view.note.setAttribute("data-reading", "");
    }
    setStopButton();
    var channel = new tauri.core.Channel();
    channel.onmessage = function (chunk) {
      if (typeof chunk === "string") {
        endCompressing(view);
        if (view.reading) {
          view.reading = false;
          view.note.removeAttribute("data-reading");
          if (view.note.textContent === (IM && IM.READING)) view.note.textContent = "Still arriving";
        }
        appendDelta(view, chunk);
        return;
      }
      if (!chunk || typeof chunk !== "object") return;
      if (chunk.artificer_status) {
        // "done" closes the summary phase (any outcome): SKIP becomes STOP right away.
        if (chunk.artificer_status.phase === "done") endCompressing(view);
        else showCompressing(view, chunk.artificer_status);
        if (epoch === meterEpoch) setMeterState(chunk.artificer_status.phase === "done" ? null : "compressing");
      }
      if (chunk.artificer_compressed) {
        // Kept from here on even if the reply is stopped (r6 §11.1).
        view.compressed = chunk.artificer_compressed;
        endCompressing(view);
        if (epoch === meterEpoch) setMeterState("compressed");
      }
    };
    // Let the caret paint, then read real deltas. Leave the streaming chrome
    // up briefly after the last chunk so a frame can show it.
    setTimeout(function () {
      var call = withImages
        ? invoke("chat_stream_images", {
            // The new turn goes out with its own text; the images ride beside it (data URLs).
            messages: sent.slice(0, -1).concat([{ role: "user", content: text }]),
            images: sentImages.map(function (i) { return i.dataUrl; }),
            onDelta: channel,
            options: opts,
            limits: limits
          })
        : invoke("chat_stream", { messages: sent, onDelta: channel, options: opts, limits: limits });
      sentImages = null; // the view holds them until the turn ends
      call
        .then(function (turn) {
          view.ended = true; // 0.1.3 fix: no live estimate from a chunk after the turn resolved
          view.reading = false;
          endCompressing(view);
          meterAfterTurn(turn, view.compressed, epoch);
          setTimeout(function () {
            finishStream(view, turn && turn.content, turn && turn.timings, turn);
            if (view.images && view.finish && view.finish.finishReason === "error") {
              images.restore(view.images, IM.serverError(view.finish.errorMessage, imageNames));
              view.imagesRestored = true;
            }
            finishHistory(view, turn);
            view.images = null;
            if (turn && turn.model) setModel(turn.model);
            endBusy();
          }, view.stopped ? 0 : 900);
        })
        .catch(function (err) {
          view.ended = true; // 0.1.3 fix
          view.reading = false;
          endCompressing(view);
          meterAfterTurn(null, view.compressed, epoch);
          if (view.images && !view.stopped) {
            // The images go back to the strip, the one the error names marked.
            images.restore(view.images, IM.serverError(errText(err), imageNames));
          }
          view.images = null;
          if (view.stopped) {
            // The stream was cut after our Stop: finish with what we have (no server count).
            finishStream(view, null, null, { finish_reason: "user" });
            finishHistory(view, null);
            endBusy();
            return;
          }
          // The request itself failed: same error notice, the bridge's message as detail.
          finishStream(view, null, null, { finish_reason: "error", error: { message: errText(err) } });
          finishHistory(view, null);
          endBusy();
        });
    }, 80);
  }

  /* The finished reply's answer joins the history (after the server's trim or summary is
     applied to what was sent); an error drops the user turn, and a message that can't fit on
     its own resets the conversation with the message back in the composer. */
  function finishHistory(view, turn) {
    var reason = view.finish ? view.finish.finishReason : null;
    var kind = reason === "error" ? S.resetKind(view.finish.errorMessage, overflowServer()) : null;
    if (kind) {
      if (kind === "too-long") showNotice(view, S.TOO_LONG_NOTICE, "error", view.finish.errorMessage);
      realReset(view.article, view.sentText);
      if (view.images && images && !view.imagesRestored) images.restore(view.images, null); // back with the text
      return;
    }
    var answer = reason === "error" ? "" : S.replyAnswer(T, view.text, view.implicitOpen, reason);
    applyTurn(view.sent || history, turn, answer, view.article, view.compressed);
  }

  var sendLabel = send.textContent;
  function setSendLabel(text) {
    send.classList.remove("stop");
    send.removeAttribute("aria-label");
    send.textContent = text;
  }

  /* STOP while a reply streams: amber filled button with a square glyph (mock 06). */
  function setStopButton() {
    send.classList.add("stop");
    send.setAttribute("aria-label", "Stop generating");
    send.textContent = "";
    var sq = document.createElement("span");
    sq.className = "sq";
    sq.setAttribute("aria-hidden", "true");
    send.appendChild(sq);
    send.appendChild(document.createTextNode("Stop"));
  }

  function endBusy() {
    busy = false;
    if (images && images.setBusy) images.setBusy(false);
    activeStream = null;
    send.disabled = !chatEnabled;
    setSendLabel(sendLabel);
  }

  function errText(err) {
    var s = typeof err === "string" ? err : err && err.message ? err.message : "";
    return s || "The runtime did not respond.";
  }

  /* Stop while streaming: freeze the reply now, then the bridge posts
     /v1/chat/cancel and keeps reading until the server's final chunk (or cuts the
     stream after its grace period). chat_stream's result finishes the turn. */
  function stopStream() {
    var view = activeStream;
    if (!view || view.done || view.frozen) return;
    freezeForStop(view);
    setSendLabel("Stopping\u2026");
    send.disabled = true; // disabled style until the server confirms
    invoke("stop_stream").catch(function () {});
  }

  send.addEventListener("click", function () {
    if (busy && activeStream && activeStream.compressing) {
      skipCompress();
      return;
    }
    if (busy && activeStream && !activeStream.done) {
      stopStream(); // a second click while "Stopping…" is ignored
      return;
    }
    if (busy || !chatEnabled) return;
    var text = draft.value.replace(/^\s+|\s+$/g, "");
    if (images && images.hasItems()) {
      if (!images.canSend(text)) return; // an image is still reading, or nothing to send
      var picked = images.ready().length ? images.take() : [];
      if (picked.length) {
        if (caps.stream && tauri.core.Channel) startStream(text, picked);
        else images.restore(picked, { index: null, text: "Images need a runtime that streams replies." });
        return;
      }
      images.clear(); // only refused images were left: send the text alone
    }
    if (!text) return;
    if (caps.stream && tauri.core.Channel) {
      startStream(text);
      return;
    }
    busy = true;
    if (images && images.setBusy) images.setBusy(true);
    var userNode = appendUser(text);
    history = S.historyAdd(history, text);
    historyNodes = historyNodes.concat([userNode]);
    var sent = history;
    var opts = sendOptions();
    var limits = sendLimitsNow();
    clearMeterWord();
    var epoch = meterEpoch;
    draft.value = "";
    draft.placeholder = "Message Artificer";
    var sentMs = nowMs();
    invoke("chat_complete", { messages: sent, options: opts, limits: limits })
      .then(function (turn) {
        meterAfterTurn(turn, null, epoch);
        var content = (turn && turn.content) || "";
        var implicitOpen = T ? T.implicitOpenFor(launchModel, templateOpensThink) : false;
        var article = appendFinished(content, { implicitOpen: implicitOpen, elapsedMs: nowMs() - sentMs });
        var answer = S.replyAnswer(T, content, implicitOpen, null);
        applyTurn(sent, turn, answer, article);
        if (turn && turn.model) setModel(turn.model);
        busy = false;
        if (images && images.setBusy) images.setBusy(false);
      })
      .catch(function (err) {
        // The bridge's error string; a context overflow (or a message over a cap) resets.
        var kind = S.resetKind(errText(err), overflowServer());
        meterAfterTurn(null, null, epoch);
        var article = appendFinished(kind === "too-long" ? S.TOO_LONG_NOTICE : kind ? S.CONTEXT_OVERFLOW_NOTICE : "The runtime did not respond.");
        if (kind) realReset(article, text);
        else applyTurn(sent, null, "", null);
        busy = false;
        if (images && images.setBusy) images.setBusy(false);
      });
  });

  /* ---- 0.1.2: overflow (compress / drop), Options, Enter to send -------------------------- */

  /* The server takes `overflow` (it reported overflow_modes). */
  function overflowServer() {
    return !!(modelInfo.modes && modelInfo.modes.length);
  }

  function thinks() {
    return T ? T.implicitOpenFor(launchModel, templateOpensThink) : templateOpensThink === true;
  }

  /* chat_stream / chat_complete `options`: the resolved overflow mode (only for a server that
     takes it), the cached summary with it, and this model's max_tokens. */
  function sendOptions() {
    var o = {};
    var mode = S.resolveOverflow(settings.overflow, modelInfo.backend, modelInfo.modes, modelInfo.nCtx);
    if (mode) {
      o.overflow = mode;
      if (summary) o.history_summary = summary;
    }
    var m = S.replyMaxTokens(settings, modelInfo.nCtx, thinks(), modelInfo.maxReply);
    if (m.value != null) o.max_tokens = m.value;
    return o;
  }

  /* The overflow mode the Options panel shows (the radios' choice), for labels and checks. */
  function shownMode() {
    return S.shownOverflow(settings.overflow, modelInfo.backend, modelInfo.nCtx, modelInfo.modes);
  }

  /* chat_stream / chat_complete `limits` (0.1.2): the saved trigger / summary size and the
     server's reply cap (app-state.js sendLimits). */
  function sendLimitsNow() {
    return S.sendLimits(overflowPrefs, modelInfo, S.resolveOverflow(settings.overflow, modelInfo.backend, modelInfo.modes, modelInfo.nCtx));
  }

  /* ---- Context meter (0.1.2) ---- */
  function meterNarrow() {
    try {
      return !!(window.matchMedia && window.matchMedia("(max-width: 700px)").matches);
    } catch (e) {
      return false;
    }
  }

  function setStyleVar(node, name, value) {
    if (node.style && node.style.setProperty) node.style.setProperty(name, value);
    else node.setAttribute("style", name + ": " + value);
  }

  function buildMeter() {
    var root = document.createElement("span");
    root.className = "ctx-meter";
    root.setAttribute("role", "meter");
    root.setAttribute("aria-label", "Context");
    root.setAttribute("aria-valuemin", "0");
    var label = document.createElement("span");
    label.className = "ctx-label";
    label.textContent = "Context";
    var bar = document.createElement("span");
    bar.className = "ctx-bar";
    var fill = document.createElement("span");
    fill.className = "ctx-fill";
    var tick = document.createElement("span");
    tick.className = "ctx-tick";
    bar.appendChild(fill);
    bar.appendChild(tick);
    var frac = document.createElement("span");
    frac.className = "ctx-frac";
    var word = document.createElement("span");
    word.className = "ctx-word";
    root.appendChild(label);
    root.appendChild(bar);
    root.appendChild(frac);
    root.appendChild(word);
    return { root: root, fill: fill, tick: tick, frac: frac, word: word };
  }

  function fillFrac(node, used, total) {
    node.textContent = "";
    node.appendChild(document.createTextNode(used));
    var a = document.createElement("span");
    a.className = "sp";
    a.textContent = " ";
    node.appendChild(a);
    node.appendChild(document.createTextNode("/"));
    var b = document.createElement("span");
    b.className = "sp";
    b.textContent = " ";
    node.appendChild(b);
    node.appendChild(document.createTextNode(total));
  }

  function renderMeter() {
    if (!meterEls) return;
    var mode = S.resolveOverflow(settings.overflow, modelInfo.backend, modelInfo.modes, modelInfo.nCtx) || shownMode();
    var live = typeof meter.live === "number";
    var v = S.meterView({
      used: live ? meter.live : meter.used,
      estimate: live,
      nCtx: modelInfo.nCtx,
      trigger: S.meterTrigger(sendLimitsNow(), modelInfo),
      mode: mode,
      state: meter.state,
      summaryCut: meter.summaryCut,
      summaryOmitted: meter.summaryOmitted,
      narrow: meterNarrow()
    });
    var r = meterEls.root;
    r.hidden = !v;
    if (ctxStripEl) ctxStripEl.hidden = !v && (!kbdHintEl || kbdHintEl.hidden);
    if (!v) return;
    r.className = "ctx-meter" + (v.near ? " is-near" : "") + (v.busy ? " is-busy" : "");
    r.setAttribute("aria-valuemax", String(v.nCtx));
    if (v.known) r.setAttribute("aria-valuenow", String(v.used));
    else r.removeAttribute("aria-valuenow");
    r.setAttribute("aria-valuetext", v.text);
    r.setAttribute("title", v.text);
    setStyleVar(meterEls.fill, "--u", v.fill.toFixed(2) + "%");
    meterEls.tick.hidden = v.tick == null;
    if (v.tick != null) setStyleVar(meterEls.tick, "--t", v.tick.toFixed(2) + "%");
    fillFrac(meterEls.frac, v.usedText, v.totalText);
    meterEls.word.hidden = !v.word;
    meterEls.word.textContent = v.word || "";
  }

  function setMeterState(state) {
    if (meter.state === state) return;
    meter.state = state;
    renderMeter();
  }

  /* A send clears the last turn's word ("· compressed" stays until the next send). */
  function clearMeterWord() {
    meter.state = null;
    meter.summaryCut = false;
    meter.summaryOmitted = false;
    renderMeter();
  }

  /* A reply finished: the server's total_tokens (held when the turn has none) and the word. */
  /* 0.1.3: a delta arrived: the live estimate (app-state.js liveMeterUsed) from the count at send.
     Not while a compress runs or after one (the history it counted from was replaced; the done
     event brings the real count), and not for a turn from before a meter reset (F6). */
  function liveMeter(view) {
    if (!view || view.ended || view.meterEpoch !== meterEpoch || view.compressed || view.compressing) return;
    if (meter.state === "compressing" || meter.state === "compressed") return;
    var u = S.liveMeterUsed(view.meterBase, view.liveTokens, modelInfo.nCtx, meter.live);
    if (u == null || u === meter.live) return;
    meter.live = u;
    renderMeter();
  }

  function meterAfterTurn(turn, early, epoch) {
    if (epoch !== meterEpoch) return; // F6: the meter was reset (another model) since this turn started
    meter.live = null; // the server's count (or the last real one) replaces the estimate
    var t = turn || {};
    if (typeof t.total_tokens === "number" && t.total_tokens >= 0) meter.used = t.total_tokens;
    var fellBack = !!t.compress_fallback;
    if ((t.compressed || early) && !fellBack) meter.state = "compressed";
    else if (t.trimmed_messages > 0) meter.state = "dropped";
    else meter.state = null;
    meter.summaryCut = t.summary_cut === true;
    meter.summaryOmitted = t.summary_omitted === true;
    renderMeter();
  }

  function resetMeter() {
    meterEpoch++;
    meter = { used: modelInfo.nCtx ? 0 : null, state: null, summaryCut: false, summaryOmitted: false, live: null };
    renderMeter();
  }

  /* A reply finished (any outcome). `sent` is the exact list that was sent; the server's
     trimmed_messages / compressed apply to it before the answer joins (r5 test 18). */
  function applyTurn(sent, turn, answer, article, early) {
    var t = turn || {};
    if (early && !t.compressed) t = { compressed: early, trimmed_messages: t.trimmed_messages, compress_fallback: t.compress_fallback, summary_failed: t.summary_failed };
    var r = S.applyOverflow(sent, summary, t);
    summary = r.summary;
    var nodes = historyNodes.slice(0, sent.length);
    if (r.dropped > 0) markDivider(nodes.slice(0, r.dropped), nodes[r.dropped], r.kind);
    history = r.turns;
    historyNodes = nodes.slice(r.dropped);
    var before = history.length;
    history = S.historyFinish(history, answer);
    if (history.length > before) historyNodes.push(article);
    else if (history.length < before) historyNodes.pop();
    if (article && t.compress_fallback) showFallbackNote(article, t.compress_fallback);
    else if (article && S.summaryFailedNote(t)) showCompressNote(article, S.summaryFailedNote(t), "summary_failed");
  }

  /* One divider, above the first turn the model still sees verbatim; the turns above it dim. */
  function markDivider(gone, firstKept, kind) {
    var old = transcript.querySelectorAll(".trim-div");
    for (var i = 0; i < old.length; i++) old[i].remove();
    for (var j = 0; j < gone.length; j++) if (gone[j]) gone[j].classList.add("is-trimmed");
    if (!firstKept || !firstKept.parentNode) return;
    var text = kind === "compressed" ? S.DIVIDER_SUMMARIZED : S.DIVIDER_TRIMMED;
    var div = document.createElement("div");
    div.className = "trim-div";
    div.setAttribute("role", "separator");
    div.setAttribute("aria-label", text);
    div.textContent = text;
    firstKept.parentNode.insertBefore(div, firstKept);
  }

  function showFallbackNote(article, reason) {
    showCompressNote(article, S.fallbackNote(reason), reason);
  }

  function showCompressNote(article, text, reason) {
    if (!text || !article) return;
    // A muted system note on its own line above the reply (like the dividers), not
    // part of what the model said.
    var n = document.createElement("div");
    n.className = "sys-note compress-note";
    n.setAttribute("data-fallback", reason);
    n.setAttribute("role", "status");
    n.textContent = text;
    if (article.parentNode) article.parentNode.insertBefore(n, article);
    else article.appendChild(n);
  }

  /* The real reset: the latest message alone doesn't fit (or is over a cap). The earlier
     bubbles go, the history and the summary are cleared, and the message goes back in the
     composer. `keep` is the reply bubble that shows why. */
  function realReset(keep, text) {
    history = [];
    historyNodes = [];
    summary = null;
    resetMeter();
    var gone = transcript.querySelectorAll(".turn, .trim-div, .compress-row");
    for (var i = 0; i < gone.length; i++) if (gone[i] !== keep) gone[i].remove();
    draft.value = text;
  }

  /* 0.2.0 V6: a projector was chosen or cleared. The built-in runtime picks it up when it
     starts, so a loaded model is loaded again (a new conversation); a runtime started outside
     the app keeps its own --mmproj (the bridge says so). With no model yet it waits for the load. */
  function projectorChanged() {
    if (busy) return Promise.reject("Wait for the reply to finish before changing the image projector.");
    if (!pendingPath || !chatEnabled) return Promise.resolve();
    return invoke("vision_release_runtime").then(function () {
      server = null;
      loadChosen(pendingPath);
    });
  }

  /* Model load: a new conversation, so no summary and no divider. */
  function resetConversation() {
    if (images) images.clear();
    history = [];
    historyNodes = [];
    summary = null;
    resetMeter();
    // The bubbles stay (as before 0.1.2); a divider about the old model's summary doesn't.
    var old = transcript.querySelectorAll(".trim-div");
    for (var i = 0; i < old.length; i++) old[i].remove();
    var dim = transcript.querySelectorAll(".is-trimmed");
    for (var j = 0; j < dim.length; j++) dim[j].classList.remove("is-trimmed");
  }

  /* ---- Compressing row and SKIP ---- */
  function showCompressing(view, status) {
    if (!view || view.done || view.frozen) return;
    if (!view.compress) {
      var row = document.createElement("div");
      row.className = "compress-row";
      row.setAttribute("role", "status");
      row.setAttribute("aria-live", "polite");
      var pip = document.createElement("span");
      pip.className = "pip";
      pip.setAttribute("aria-hidden", "true");
      var lbl = document.createElement("span");
      lbl.className = "lbl";
      var bar = document.createElement("span");
      bar.className = "bar";
      bar.setAttribute("aria-hidden", "true");
      var time = document.createElement("span");
      time.className = "time";
      row.appendChild(pip);
      row.appendChild(lbl);
      row.appendChild(bar);
      row.appendChild(time);
      if (modelInfo.backend === "cpu") {
        var cpu = document.createElement("span");
        cpu.className = "cpu-line";
        cpu.textContent = S.CPU_LINE;
        row.appendChild(cpu);
      }
      transcript.insertBefore(row, view.article);
      view.article.hidden = true;
      view.compress = { row: row, lbl: lbl, bar: bar, time: time, status: status, at: nowMs(), tick: null };
      view.compressing = true;
      view.composerWasDisabled = draft.disabled;
      draft.disabled = true;
      setSkipButton();
      view.compress.tick = setInterval(function () { renderCompress(view); }, 1000);
    }
    view.compress.status = status || {};
    view.compress.at = nowMs();
    renderCompress(view);
    scrollTurn(view.compress.row);
  }

  function renderCompress(view) {
    var c = view.compress;
    if (!c) return;
    var r = S.compressRow(c.status, (Number(c.status.elapsed_ms) || 0) + (nowMs() - c.at));
    c.lbl.textContent = r.label;
    c.time.textContent = r.time;
    c.bar.className = r.fill == null ? "bar" : "bar det";
    if (c.bar.style && c.bar.style.setProperty) {
      if (r.fill == null) c.bar.style.removeProperty("--p");
      else c.bar.style.setProperty("--p", (r.fill * 100).toFixed(1) + "%");
    }
  }

  function endCompressing(view) {
    if (!view || !view.compress) return;
    if (view.compress.tick) clearInterval(view.compress.tick);
    view.compress.row.remove();
    view.compress = null;
    view.compressing = false;
    view.article.hidden = false;
    draft.disabled = !!view.composerWasDisabled || !chatEnabled;
    if (!view.frozen && !view.done) {
      setStopButton();
      send.disabled = false;
    }
  }

  function setSkipButton() {
    send.classList.add("stop");
    send.setAttribute("aria-label", S.SKIP_LABEL);
    send.textContent = "";
    if (document.createElementNS) {
      var NS = "http://www.w3.org/2000/svg";
      var svg = document.createElementNS(NS, "svg");
      svg.setAttribute("class", "skip");
      svg.setAttribute("viewBox", "0 0 11 9");
      svg.setAttribute("aria-hidden", "true");
      var path = document.createElementNS(NS, "path");
      path.setAttribute("d", "M0 0l4.5 4.5L0 9zM4.5 0L9 4.5 4.5 9z");
      path.setAttribute("fill", "currentColor");
      var rect = document.createElementNS(NS, "rect");
      rect.setAttribute("x", "9.4");
      rect.setAttribute("y", "0");
      rect.setAttribute("width", "1.6");
      rect.setAttribute("height", "9");
      rect.setAttribute("fill", "currentColor");
      svg.appendChild(path);
      svg.appendChild(rect);
      send.appendChild(svg);
    }
    send.appendChild(document.createTextNode("Skip"));
    send.disabled = false;
  }

  /* SKIP while compressing: the server drops the oldest messages instead and still answers on
     this stream; the button shows "Skipping…" until the first reply token. */
  function skipCompress() {
    var view = activeStream;
    if (!view || !view.compressing || view.skipping) return;
    view.skipping = true;
    send.classList.remove("stop");
    send.removeAttribute("aria-label");
    setSendLabel("Skipping\u2026");
    send.disabled = true;
    invoke("skip_compress").catch(function () {});
  }

  /* ---- Enter to send ---- */
  draft.addEventListener("keydown", function (ev) {
    if (!S.isSendKey(ev, settings.enter_to_send, isMac)) return;
    if (ev.preventDefault) ev.preventDefault();
    if (busy) return; // never a Stop or Skip from the keyboard
    send.click();
  });

  function renderKbdHint() {
    if (!kbdHintEl) {
      if (!composer.parentNode) return;
      // 0.1.2: one strip under the composer, the context meter left, the hint right.
      ctxStripEl = document.createElement("div");
      ctxStripEl.className = "ctx-strip";
      meterEls = buildMeter();
      ctxStripEl.appendChild(meterEls.root);
      kbdHintEl = document.createElement("div");
      kbdHintEl.className = "kbd-hint";
      ctxStripEl.appendChild(kbdHintEl);
      composer.parentNode.insertBefore(ctxStripEl, composer.nextSibling);
      // The 683 short form moves the state word into the tooltip: repaint when it flips.
      try {
        var mq = window.matchMedia ? window.matchMedia("(max-width: 700px)") : null;
        if (mq && mq.addEventListener) mq.addEventListener("change", renderMeter);
      } catch (e) {}
    }
    kbdHintEl.textContent = "";
    fillKeys(kbdHintEl, S.kbdHint(isMac));
    kbdHintEl.hidden = settings.enter_to_send;
    renderMeter();
  }

  function fillKeys(el, parts) {
    for (var i = 0; i < parts.length; i++) {
      if (typeof parts[i] === "string") {
        el.appendChild(document.createTextNode(parts[i]));
      } else {
        var k = document.createElement("kbd");
        k.textContent = parts[i].kbd;
        el.appendChild(k);
      }
    }
  }

  /* ---- Options menu ---- */
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  function buildOptions() {
    var titlebar = document.querySelector(".titlebar");
    if (!titlebar) return null;
    var btn = titlebar.querySelector(".opt-btn");
    if (!btn) {
      btn = el("button", "opt-btn", "Options");
      btn.type = "button";
      titlebar.appendChild(btn);
    }
    btn.setAttribute("aria-haspopup", "dialog");
    btn.setAttribute("aria-expanded", "false");
    btn.setAttribute("aria-controls", "options-pop");
    var host = document.querySelector(".window") || titlebar.parentNode;
    var pop = el("div", "opt-pop");
    pop.id = "options-pop";
    pop.setAttribute("role", "dialog");
    pop.setAttribute("aria-label", "Options");
    pop.hidden = true;
    var head = el("div", "opt-head");
    head.appendChild(el("span", null, "Options"));
    head.appendChild(el("span", "esc", "Esc to close"));
    pop.appendChild(head);

    // Enter to send
    var s1 = el("div", "opt-sec");
    var r1 = el("div", "opt-row");
    r1.appendChild(el("span", "opt-label", "Enter to send"));
    var sw = el("button", "switch");
    sw.type = "button";
    sw.setAttribute("role", "switch");
    sw.setAttribute("aria-label", "Enter to send");
    r1.appendChild(sw);
    s1.appendChild(r1);
    var keysHelp = el("p", "opt-help");
    s1.appendChild(keysHelp);
    pop.appendChild(s1);

    // Reply length
    var s2 = el("div", "opt-sec");
    var r2 = el("div", "opt-row");
    r2.appendChild(el("span", "opt-label", "Reply length"));
    s2.appendChild(r2);
    var seg = el("div", "seg");
    seg.setAttribute("role", "radiogroup");
    seg.setAttribute("aria-label", "Reply length");
    var segButtons = {};
    ["short", "medium", "long"].forEach(function (k) {
      var b = el("button", null, k.charAt(0).toUpperCase() + k.slice(1));
      b.type = "button";
      b.setAttribute("role", "radio");
      b.setAttribute("data-length", k);
      b.addEventListener("click", function () {
        settings.reply_length = k;
        settings.max_tokens = null;
        saveSettings();
      });
      segButtons[k] = b;
      seg.appendChild(b);
    });
    s2.appendChild(seg);
    var field = el("div", "field");
    var flabel = el("label", "flabel", "Max tokens");
    flabel.setAttribute("for", "opt-max-tokens");
    var input = el("input");
    input.id = "opt-max-tokens";
    input.setAttribute("inputmode", "numeric");
    input.setAttribute("aria-label", "Max reply tokens");
    input.setAttribute("aria-describedby", "opt-max-help");
    var mode = el("span", null, "preset");
    field.appendChild(flabel);
    field.appendChild(input);
    field.appendChild(mode);
    s2.appendChild(field);
    var limit = el("p", "opt-help opt-limit");
    limit.hidden = true;
    s2.appendChild(limit);
    var lengthHelp = el("p", "opt-help");
    lengthHelp.id = "opt-max-help";
    s2.appendChild(lengthHelp);
    input.addEventListener("input", function () {
      var c = S.checkMaxTokens(input.value, modelInfo.nCtx);
      if (!c.ok) {
        input.setAttribute("aria-invalid", "true");
        return;
      }
      input.removeAttribute("aria-invalid");
      settings.max_tokens = c.value;
      saveSettings();
    });
    pop.appendChild(s2);

    // When a chat gets too long
    var s3 = el("div", "opt-sec");
    var r3 = el("div", "opt-row");
    r3.appendChild(el("span", "opt-label", "When a chat gets too long"));
    s3.appendChild(r3);
    var group = el("div");
    group.setAttribute("role", "radiogroup");
    group.setAttribute("aria-label", "When a chat gets too long");
    var radios = {};
    [
      ["compress", "Compress", "Summarize earlier messages (keeps recent turns in detail). Can be slow on CPU."],
      ["drop", "Drop", "Remove the oldest messages. Instant."]
    ].forEach(function (o) {
      var r = el("div", "radio");
      r.setAttribute("role", "radio");
      r.setAttribute("data-overflow", o[0]);
      r.appendChild(el("span", "dot"));
      var body = el("span");
      var t = el("span", "t", o[1]);
      var chip = el("span", "def", "Default");
      chip.hidden = true;
      t.appendChild(chip);
      body.appendChild(t);
      body.appendChild(el("span", "h", o[2]));
      // Under 4,096 tokens of context Compress is off, with the reason right under it (O2).
      var note = null;
      if (o[0] === "compress") {
        note = el("span", "note", S.COMPRESS_SMALL_NOTE);
        note.id = "opt-compress-note";
        note.hidden = true;
        body.appendChild(note);
      }
      r.appendChild(body);
      var off = function () { return r.getAttribute("aria-disabled") === "true"; };
      var pick = function () {
        if (off()) return;
        settings.overflow = o[0];
        saveSettings();
      };
      r.addEventListener("click", pick);
      r.addEventListener("keydown", function (ev) {
        if (ev.key === " " || ev.key === "Enter") {
          if (ev.preventDefault) ev.preventDefault();
          pick();
        } else if (ev.key === "ArrowDown" || ev.key === "ArrowUp" || ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
          if (ev.preventDefault) ev.preventDefault();
          var to = o[0] === "compress" ? "drop" : "compress";
          if (radios[to] && radios[to].el.getAttribute("aria-disabled") === "true") return;
          settings.overflow = to;
          saveSettings();
          var other = radios[settings.overflow];
          if (other && other.el.focus) other.el.focus();
        }
      });
      radios[o[0]] = { el: r, chip: chip, note: note };
      group.appendChild(r);
    });
    s3.appendChild(group);
    s3.appendChild(el("p", "hint", "Default is Drop on CPU only, Compress with an NVIDIA GPU."));
    // 0.1.2 (O4): the trigger and the summary size, as whole percentages.
    var pct = {};
    [
      ["trigger", "opt-trigger", "Compress at", S.COMPRESS_AT_PCT],
      ["summary", "opt-summary", "Summary size", S.SUMMARY_SIZE_PCT]
    ].forEach(function (f) {
      var row = el("div", "field pctf");
      var lab = el("label", "flabel", f[2]);
      lab.setAttribute("for", f[1]);
      var box = el("input", "pct");
      box.id = f[1];
      box.setAttribute("inputmode", "numeric");
      var unit = el("span", null, "%");
      row.appendChild(lab);
      row.appendChild(box);
      row.appendChild(unit);
      s3.appendChild(row);
      pct[f[0]] = { row: row, label: lab, input: box, unit: unit, range: f[3] };
      box.addEventListener("input", function () { pctInput(f[0]); });
    });
    var rangeHelp = el("p", "opt-help");
    s3.appendChild(rangeHelp);
    var conflict = el("p", "opt-conflict");
    conflict.id = "opt-conflict";
    conflict.setAttribute("role", "status");
    conflict.hidden = true;
    s3.appendChild(conflict);
    s3.appendChild(el("p", "opt-help", S.FALLBACK_FOOTNOTE));
    pop.appendChild(s3);

    function markPct(key, invalid, describe) {
      var box = pct[key].input;
      if (invalid) box.setAttribute("aria-invalid", "true");
      else box.removeAttribute("aria-invalid");
      if (describe) box.setAttribute("aria-describedby", "opt-conflict");
      else box.removeAttribute("aria-describedby");
    }

    /* A % box changed: a whole number in range, then the pair's rules for this mode and
       model. A conflict marks the box just edited and shows one line; nothing is saved and
       sends keep the last saved pair. A valid pair saves what differs from what's in force. */
    function pctInput(key) {
      var other = key === "trigger" ? "summary" : "trigger";
      var a = S.checkPct(pct[key].input.value, pct[key].range);
      pctEdit = true;
      paintUnits(options);
      conflict.hidden = true;
      conflict.textContent = "";
      if (!a.ok) {
        markPct(key, true, false);
        return;
      }
      var eff = S.effectivePct(overflowPrefs, modelInfo);
      var b = pct[other].input.disabled ? { ok: true, value: eff[other] } : S.checkPct(pct[other].input.value, pct[other].range);
      if (!b.ok) {
        markPct(key, false, false);
        return;
      }
      var trig = key === "trigger" ? a.value : b.value;
      var summ = key === "trigger" ? b.value : a.value;
      var c = S.pairConflict(trig, summ, modelInfo.nCtx, shownMode());
      if (c) {
        markPct(key, true, true);
        markPct(other, false, false);
        conflict.textContent = c.line;
        conflict.hidden = false;
        return;
      }
      markPct(key, false, false);
      markPct(other, false, false);
      var next = S.readOverflowSettings(overflowPrefs);
      if (trig !== eff.trigger || next.compress_at != null) next.compress_at = trig;
      if (!pct.summary.input.disabled && (summ !== eff.summary || next.summary_size != null)) next.summary_size = summ;
      pctEdit = false;
      saveOverflow(next);
    }

    var foot = el("div", "opt-foot");
    foot.appendChild(el("span", null, "Options are kept after restart."));
    var reset = el("button", "reset", "Reset to defaults");
    reset.type = "button";
    reset.addEventListener("click", function () {
      settings = S.defaultSettings();
      for (var k in pct) markPct(k, false, false);
      pctEdit = false;
      conflict.hidden = true;
      conflict.textContent = "";
      // The old budget moved once already (or never will): a reset doesn't bring it back.
      var cleared = S.defaultOverflowSettings();
      if (S.budgetMigrated(overflowPrefs)) cleared.budget_migrated = true;
      saveOverflow(cleared);
      saveSettings();
    });
    foot.appendChild(reset);
    pop.appendChild(foot);
    var cue = el("div", "scroll-cue", "More \u25be");
    cue.setAttribute("aria-hidden", "true");
    pop.appendChild(cue);
    pop.addEventListener("scroll", function () { renderCue(); });
    host.appendChild(pop);

    sw.addEventListener("click", function () {
      settings.enter_to_send = !settings.enter_to_send;
      saveSettings();
    });
    seg.addEventListener("keydown", function (ev) {
      var order = ["short", "medium", "long"];
      var i = order.indexOf(settings.max_tokens == null ? settings.reply_length : "");
      var d = ev.key === "ArrowRight" || ev.key === "ArrowDown" ? 1 : ev.key === "ArrowLeft" || ev.key === "ArrowUp" ? -1 : 0;
      if (!d) return;
      if (ev.preventDefault) ev.preventDefault();
      var next = order[(Math.max(0, i) + d + 3) % 3];
      settings.reply_length = next;
      settings.max_tokens = null;
      saveSettings();
      if (segButtons[next].focus) segButtons[next].focus();
    });

    function setOpen(open) {
      pop.hidden = !open;
      btn.setAttribute("aria-expanded", open ? "true" : "false");
      if (open) {
        renderOptions();
        var first = pop.querySelector(".switch");
        if (first && first.focus) first.focus();
      } else if (btn.focus) {
        btn.focus();
      }
    }
    btn.addEventListener("click", function () { setOpen(pop.hidden); });
    pop.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape") {
        if (ev.preventDefault) ev.preventDefault();
        setOpen(false);
      }
    });
    window.addEventListener("keydown", function (ev) {
      if (ev && ev.key === "Escape" && !pop.hidden) setOpen(false);
    });
    window.addEventListener("mousedown", function (ev) {
      if (pop.hidden || !ev || !ev.target || !pop.contains) return;
      if (!pop.contains(ev.target) && !(btn.contains && btn.contains(ev.target))) setOpen(false);
    });

    function renderCue() {
      cue.hidden = pop.scrollHeight <= pop.clientHeight + 1 || pop.scrollTop + pop.clientHeight >= pop.scrollHeight - 1;
    }

    return {
      btn: btn, pop: pop, sw: sw, keysHelp: keysHelp, segButtons: segButtons, input: input, mode: mode,
      limit: limit, lengthHelp: lengthHelp, radios: radios, renderCue: renderCue, setOpen: setOpen,
      pct: pct, rangeHelp: rangeHelp, conflict: conflict
    };
  }

  /* Paint the saved settings and the loaded model's sizes into the menu and the composer. */
  function renderOptions() {
    renderKbdHint();
    if (!options) return;
    var o = options;
    o.sw.setAttribute("aria-checked", settings.enter_to_send ? "true" : "false");
    o.keysHelp.textContent = "";
    if (settings.enter_to_send) fillKeys(o.keysHelp, [{ kbd: "Shift" }, "+", { kbd: "Enter" }, " adds a new line"]);
    else {
      fillKeys(o.keysHelp, [{ kbd: isMac ? "\u2318" : "Ctrl" }, "+", { kbd: "Enter" }, " to send;"]);
      o.keysHelp.appendChild(document.createElement("br"));
      fillKeys(o.keysHelp, [{ kbd: "Enter" }, " adds a new line"]);
    }
    var custom = settings.max_tokens != null;
    for (var k in o.segButtons) o.segButtons[k].setAttribute("aria-checked", !custom && settings.reply_length === k ? "true" : "false");
    var m = S.replyMaxTokens(settings, modelInfo.nCtx, thinks(), modelInfo.maxReply);
    var focused = document.activeElement === o.input;
    if (!focused || o.input.getAttribute("aria-invalid") !== "true") {
      // The box keeps the saved number, even when this model limits it.
      if (!focused) o.input.value = custom ? String(settings.max_tokens) : m.value != null ? String(m.value) : "";
    }
    o.input.className = custom ? "is-custom" : "";
    o.mode.textContent = custom ? "custom" : "preset";
    o.limit.hidden = !m.limited;
    o.limit.textContent = m.limited ? S.limitedLine(m.value) : "";
    o.lengthHelp.textContent = custom ? S.CUSTOM_HELP : S.presetHelp(modelInfo.nCtx, thinks(), modelInfo.maxReply);
    var def = S.backendDefault(modelInfo.backend);
    var chosen = shownMode();
    var small = !S.compressAllowed(modelInfo.nCtx);
    for (var r in o.radios) {
      o.radios[r].el.setAttribute("aria-checked", r === chosen ? "true" : "false");
      o.radios[r].el.setAttribute("tabindex", r === chosen ? "0" : "-1");
      o.radios[r].chip.hidden = r !== def;
    }
    var cr = o.radios.compress;
    if (small) {
      cr.el.setAttribute("aria-disabled", "true");
      cr.el.setAttribute("aria-describedby", "opt-compress-note");
    } else {
      cr.el.removeAttribute("aria-disabled");
      cr.el.removeAttribute("aria-describedby");
    }
    cr.note.hidden = !small;
    renderPct(o, chosen);
    o.renderCue();
    renderMeter();
  }

  /* The "% · N tokens" next to each box follows the number in the box: a typed
     value in range counts at once, even while "Not saved:" shows; anything else counts the value
     in force. The summary row says "Compress only" while it is off. */
  function paintUnits(o) {
    var eff = S.effectivePct(overflowPrefs, modelInfo);
    var t = S.checkPct(o.pct.trigger.input.value, S.COMPRESS_AT_PCT);
    var m = S.checkPct(o.pct.summary.input.value, S.SUMMARY_SIZE_PCT);
    o.pct.trigger.unit.textContent = S.pctUnit(S.triggerTokens(t.ok ? t.value : eff.trigger, modelInfo.nCtx), modelInfo.nCtx);
    if (!o.pct.summary.input.disabled) {
      o.pct.summary.unit.textContent = S.pctUnit(S.summaryTokens(m.ok ? m.value : eff.summary, modelInfo.nCtx), modelInfo.nCtx);
    }
  }

  /* The trigger and summary-size boxes for the shown mode (O4). A box being
     edited with a rejected value keeps its text. */
  function renderPct(o, mode) {
    var eff = S.effectivePct(overflowPrefs, modelInfo);
    var saved = S.readOverflowSettings(overflowPrefs);
    var drop = mode === "drop";
    var tf = o.pct.trigger;
    var sf = o.pct.summary;
    tf.label.textContent = S.triggerLabel(mode);
    var keepT = document.activeElement === tf.input && tf.input.getAttribute("aria-invalid") === "true";
    if (!keepT && document.activeElement !== tf.input) tf.input.value = String(eff.trigger);
    var serverT = S.effectivePct(null, modelInfo).trigger;
    tf.input.className = "pct" + (saved.compress_at != null && saved.compress_at !== serverT ? " is-custom" : "");
    sf.row.className = "field pctf" + (drop ? " is-off" : "");
    sf.input.disabled = drop;
    if (drop) {
      sf.input.removeAttribute("inputmode");
      sf.input.removeAttribute("aria-invalid");
      sf.input.removeAttribute("aria-describedby");
      sf.input.value = String(eff.summary);
      sf.input.className = "pct";
      sf.unit.textContent = S.COMPRESS_ONLY;
    } else {
      sf.input.setAttribute("inputmode", "numeric");
      var keepS = document.activeElement === sf.input && sf.input.getAttribute("aria-invalid") === "true";
      if (!keepS && document.activeElement !== sf.input) sf.input.value = String(eff.summary);
      var serverS = S.effectivePct(null, modelInfo).summary;
      sf.input.className = "pct" + (saved.summary_size != null && saved.summary_size !== serverS ? " is-custom" : "");
    }
    paintUnits(o);
    o.rangeHelp.textContent = S.rangeLine(mode);
    paintNotUsed(o, mode, saved, eff);
  }

  /* A saved pair that doesn't fit the model now loaded, or the mode now chosen (a model load,
     a changed context, a Drop / Compress switch): the O3 look, an amber border on the box that
     doesn't fit and one muted line, "Not used with this model: ...". The values stay as saved
     and the pair isn't sent (sendLimits). Editing the pair so that it fits clears it. A rejected
     edit being typed keeps its own "Not saved:" marks and line instead. */
  function paintNotUsed(o, mode, saved, eff) {
    var typing = document.activeElement === o.pct.trigger.input || document.activeElement === o.pct.summary.input;
    if (!typing) pctEdit = false;
    if (pctEdit) return;
    var c = modelInfo.nCtx ? S.notUsedConflict(eff.trigger, eff.summary, modelInfo.nCtx, mode) : null;
    var field = null;
    if (c) field = c.field === "summary" && saved.summary_size == null && saved.compress_at != null ? "trigger" : c.field;
    for (var k in o.pct) {
      var on = k === field;
      if (on) o.pct[k].input.setAttribute("aria-invalid", "true");
      else o.pct[k].input.removeAttribute("aria-invalid");
      if (on) o.pct[k].input.setAttribute("aria-describedby", "opt-conflict");
      else o.pct[k].input.removeAttribute("aria-describedby");
    }
    o.conflict.hidden = !c;
    o.conflict.textContent = c ? c.line : "";
  }

  function saveSettings() {
    settings = S.readSettings(settings);
    renderOptions();
    invoke("save_settings", { settings: settings })
      .then(function (saved) {
        settings = S.readSettings(saved);
        renderOptions();
      })
      .catch(function () {});
  }

  /* 0.1.2 (design call 3): the old Summary budget box is gone. A budget saved by 0.1.1 moves
     once into "Summary size" (app-state migrateSummarySize), at the first model load where n_ctx
     is known and both settings files have loaded; the move is recorded in
     overflow-settings.json (budget_migrated). The old key stays in settings.json, so a
     downgrade is safe, and it is never sent. A Summary size the user already set wins. */
  var settingsLoaded = false;
  var overflowLoaded = false;
  var migrating = false;
  function migrateBudget() {
    if (migrating || !settingsLoaded || !overflowLoaded) return;
    if (S.budgetMigrated(overflowPrefs) || settings.summary_budget == null || !modelInfo.nCtx) return;
    migrating = true;
    var next = S.readOverflowSettings(overflowPrefs);
    if (next.summary_size == null) next.summary_size = S.migrateSummarySize(settings.summary_budget, modelInfo.nCtx);
    next.budget_migrated = true;
    invoke("save_overflow_settings", { settings: next })
      .then(function (saved) {
        overflowPrefs = S.readOverflowSettings(saved);
      })
      .catch(function () {})
      .then(function () {
        migrating = false;
        renderOptions();
      });
  }

  /* 0.1.2: save the trigger / summary size (overflow-settings.json). */
  function saveOverflow(next) {
    overflowPrefs = S.readOverflowSettings(next);
    renderOptions();
    invoke("save_overflow_settings", { settings: overflowPrefs })
      .then(function (saved) {
        overflowPrefs = S.readOverflowSettings(saved);
        renderOptions();
      })
      .catch(function () {});
  }

  options = buildOptions();
  invoke("load_overflow_settings")
    .then(function (saved) {
      overflowPrefs = S.readOverflowSettings(saved);
      overflowLoaded = true;
      renderOptions();
      migrateBudget();
    })
    .catch(function () {});
  invoke("load_settings")
    .then(function (saved) {
      settings = S.readSettings(saved);
      settingsLoaded = true;
    }, function () {})
    .then(function () {
      renderOptions();
      migrateBudget();
    });
})();
