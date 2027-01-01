/* Artificer window: pull models from Hugging Face into the local model store.
   Pure helpers (exported for desktop/tests/ under node --test) plus mount(), which adds a
   "Pull a model" panel under the weights rows: a model reference, an optional projector
   file, an optional revision, Pull and Cancel, a progress line, and the list of pulled
   models with Load and Remove.

   Network: the window calls pull_model only from the Pull button's click handler. Listing
   and removing read and change the local store only. Downloads run in the app, not in the
   window, so the content security policy needs no new origin. */
(function (root) {
  var REF_HINT = "<org>/<repo>:<file.gguf> or <org>/<repo> <file.gguf>";

  function trim(s) {
    return String(s == null ? "" : s).replace(/^\s+|\s+$/g, "");
  }

  /* Splits the model field into the arguments pull_model takes. Accepts
     "<org>/<repo>:<file.gguf>" or "<org>/<repo> <file.gguf>". The app checks the names. */
  function splitModel(text) {
    var t = trim(text);
    if (!t) return { error: "Enter a model: " + REF_HINT + "." };
    var parts = t.split(/\s+/);
    if (parts.length === 1) {
      if (parts[0].indexOf(":") === -1) return { error: "Add the file name: " + REF_HINT + "." };
      return { model: parts[0], file: null };
    }
    if (parts.length === 2) {
      if (parts[0].indexOf(":") !== -1) return { error: "Give either " + REF_HINT + ", not both." };
      return { model: parts[0], file: parts[1] };
    }
    return { error: "Too many words. Enter " + REF_HINT + "." };
  }

  function mib(bytes) {
    return (bytes / (1024 * 1024)).toFixed(1);
  }

  /* "org/repo:file.gguf: 12.0 / 48.0 MiB (25%)" */
  function progressText(p) {
    if (!p) return "";
    var done = typeof p.done === "number" && p.done >= 0 ? p.done : 0;
    var name = p.file ? p.file + ": " : "";
    if (typeof p.total === "number" && p.total > 0) {
      var pct = Math.min(100, Math.floor((done * 100) / p.total));
      return name + mib(done) + " / " + mib(p.total) + " MiB (" + pct + "%)";
    }
    return name + mib(done) + " MiB";
  }

  function errorText(err) {
    if (err == null) return "unknown error";
    if (typeof err === "string") return err;
    if (typeof err.message === "string") return err.message;
    return String(err);
  }

  /* One list row's text: reference, size, short digest, projector. */
  function rowText(m) {
    var s = m.reference + "  " + (m.size || "") + "  " + (m.sha256 || "");
    if (m.mmproj_ref) s += "  projector: " + m.mmproj_ref;
    if (m.present === false) s += "  (file missing; pull it again)";
    return s;
  }

  function mount(o) {
    var doc = o.document;
    var invoke = o.invoke;
    var anchor = o.anchor;
    var Channel = o.Channel;
    var loadPath = o.loadPath || function () {};
    if (!doc || !invoke || !anchor || !anchor.parentNode) return null;

    function el(tag, cls, text) {
      var n = doc.createElement(tag);
      if (cls) n.className = cls;
      if (text != null) n.textContent = text;
      return n;
    }
    function input(id, label, placeholder) {
      var wrap = el("label", "model-pull-field");
      wrap.setAttribute("for", id);
      wrap.appendChild(el("span", "model-pull-label", label));
      var i = el("input", "model-pull-input");
      i.setAttribute("type", "text");
      i.setAttribute("id", id);
      i.setAttribute("spellcheck", "false");
      i.setAttribute("autocomplete", "off");
      i.setAttribute("placeholder", placeholder);
      wrap.appendChild(i);
      return { wrap: wrap, input: i };
    }
    function button(cls, text) {
      var b = el("button", cls, text);
      b.setAttribute("type", "button");
      return b;
    }

    var panel = el("section", "model-pull");
    panel.setAttribute("aria-label", "Pull a model from Hugging Face");
    var toggle = button("model-pull-toggle", "Pull a model");
    toggle.setAttribute("aria-expanded", "false");
    var body = el("div", "model-pull-body");
    body.hidden = true;

    var modelF = input("model-pull-model", "Model", "<org>/<repo>:<file.gguf>");
    var projF = input("model-pull-mmproj", "Projector (optional)", "mmproj file in the same repository");
    var revF = input("model-pull-revision", "Revision (optional)", "main");
    var pullBtn = button("model-pull-start", "Pull");
    var cancelBtn = button("model-pull-cancel", "Cancel");
    cancelBtn.hidden = true;
    var progress = el("p", "model-pull-progress");
    progress.setAttribute("role", "status");
    progress.hidden = true;
    var note = el("p", "model-pull-note");
    note.setAttribute("role", "status");
    note.hidden = true;
    var list = el("ul", "model-pull-list");
    list.setAttribute("aria-label", "Pulled models");
    var emptyNote = el("p", "model-pull-empty", "No models pulled yet.");

    var form = el("div", "model-pull-form");
    form.appendChild(modelF.wrap);
    form.appendChild(projF.wrap);
    form.appendChild(revF.wrap);
    form.appendChild(pullBtn);
    form.appendChild(cancelBtn);
    body.appendChild(form);
    body.appendChild(progress);
    body.appendChild(note);
    body.appendChild(el("p", "model-pull-heading", "Pulled models"));
    body.appendChild(list);
    body.appendChild(emptyNote);
    body.appendChild(
      el(
        "p",
        "model-pull-help",
        "Downloads go to the local model store, the same one artificer pull uses, and are checked against the repository's SHA-256. Nothing is downloaded until you click Pull."
      )
    );
    panel.appendChild(toggle);
    panel.appendChild(body);
    anchor.parentNode.insertBefore(panel, anchor.nextSibling);

    var pulling = false;
    var models = [];

    function setNote(text, isError) {
      note.textContent = text || "";
      note.hidden = !text;
      if (isError) note.setAttribute("data-error", "");
      else note.removeAttribute("data-error");
    }
    function setProgress(text) {
      progress.textContent = text || "";
      progress.hidden = !text;
    }
    function setPulling(on) {
      pulling = !!on;
      pullBtn.disabled = pulling;
      cancelBtn.hidden = !pulling;
      cancelBtn.disabled = false;
      modelF.input.disabled = pulling;
      projF.input.disabled = pulling;
      revF.input.disabled = pulling;
      setRemoveDisabled(pulling);
    }
    /* Remove stays off while a pull runs, so a removal cannot race the pull. */
    function setRemoveDisabled(on) {
      Array.prototype.forEach.call(list.querySelectorAll("button.model-pull-remove"), function (e) {
        e.disabled = !!on;
      });
    }

    function renderList(items) {
      models = Array.isArray(items) ? items : [];
      list.textContent = "";
      emptyNote.hidden = models.length > 0;
      models.forEach(function (m) {
        var li = el("li", "model-pull-item");
        li.appendChild(el("span", "model-pull-ref", rowText(m)));
        var load = button("model-pull-load", "Load");
        load.setAttribute("aria-label", "Load " + m.reference);
        load.disabled = m.present === false || !m.path;
        load.addEventListener("click", function () {
          if (load.disabled) return;
          loadPath(m.path);
        });
        var rm = button("model-pull-remove", "Remove");
        rm.setAttribute("aria-label", "Remove " + m.reference);
        rm.disabled = pulling;
        rm.addEventListener("click", function () {
          if (pulling || rm.disabled) return;
          invoke("remove_pulled_model", { reference: m.reference }).then(
            function (next) {
              renderList(next);
              setNote("Removed " + m.reference + ".", false);
            },
            function (err) {
              setNote("Could not remove " + m.reference + ": " + errorText(err), true);
            }
          );
        });
        li.appendChild(load);
        li.appendChild(rm);
        list.appendChild(li);
      });
    }

    function refresh() {
      return invoke("pulled_models").then(
        function (items) {
          renderList(items);
        },
        function (err) {
          setNote("Could not list pulled models: " + errorText(err), true);
        }
      );
    }

    toggle.addEventListener("click", function () {
      var open = body.hidden;
      body.hidden = !open;
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
      if (open) refresh();
    });

    /* The only place the window starts a download. */
    pullBtn.addEventListener("click", function () {
      if (pulling) return;
      var split = splitModel(modelF.input.value);
      if (split.error) {
        setNote(split.error, true);
        return;
      }
      var args = {
        model: split.model,
        file: split.file,
        mmproj: trim(projF.input.value) || null,
        revision: trim(revF.input.value) || null
      };
      if (Channel) {
        var channel = new Channel();
        channel.onmessage = function (p) {
          if (pulling) setProgress(progressText(p));
        };
        args.onProgress = channel;
      }
      setPulling(true);
      setNote("", false);
      setProgress("Starting...");
      invoke("pull_model", args).then(
        function (done) {
          setPulling(false);
          setProgress("");
          if (done && done.cancelled) {
            setNote("Pull cancelled. The partial download is kept; pull the same model again to resume.", false);
          } else {
            setNote("Pulled " + ((done && done.reference) || split.model) + ".", false);
          }
          return refresh();
        },
        function (err) {
          setPulling(false);
          setProgress("");
          setNote("Pull failed: " + errorText(err), true);
          return refresh();
        }
      );
    });

    /* Asks the app to cancel. The app answers false when no pull is registered yet,
       which can happen if Cancel arrives before the pull starts; ask again shortly
       while the pull is still running, so that early Cancel is not lost. */
    function requestCancel(attempt) {
      invoke("cancel_model_pull").then(
        function (accepted) {
          if (accepted === false && pulling && attempt < 40) {
            setTimeout(function () {
              if (pulling) requestCancel(attempt + 1);
            }, 50);
            return;
          }
          if (accepted === false && pulling) {
            cancelBtn.disabled = false;
            setNote("Could not cancel: no pull is running yet. Try Cancel again.", true);
          }
        },
        function (err) {
          cancelBtn.disabled = false;
          setNote("Could not cancel: " + errorText(err), true);
        }
      );
    }

    cancelBtn.addEventListener("click", function () {
      if (!pulling) return;
      cancelBtn.disabled = true;
      setProgress("Cancelling...");
      requestCancel(0);
    });

    [modelF, projF, revF].forEach(function (f) {
      f.input.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter") {
          ev.preventDefault();
          if (!pulling) pullBtn.click();
        }
      });
    });

    setPulling(false);
    refresh();

    return {
      refresh: refresh,
      elements: {
        panel: panel,
        toggle: toggle,
        body: body,
        model: modelF.input,
        mmproj: projF.input,
        revision: revF.input,
        pull: pullBtn,
        cancel: cancelBtn,
        progress: progress,
        note: note,
        list: list
      },
      models: function () {
        return models.slice();
      },
      pulling: function () {
        return pulling;
      }
    };
  }

  function autoMount() {
    var doc = root.document;
    var tauri = root.__TAURI__;
    if (!doc || !tauri || !tauri.core || !tauri.core.invoke) return null;
    var anchor = doc.querySelector("[data-weights-pathrow]");
    return mount({
      document: doc,
      invoke: tauri.core.invoke,
      Channel: tauri.core.Channel,
      anchor: anchor,
      loadPath: function (path) {
        var input = doc.getElementById("weights-path-input");
        var load = doc.querySelector(".weights-load");
        if (!input || !load) return;
        input.value = path;
        load.click();
      }
    });
  }

  var api = {
    splitModel: splitModel,
    progressText: progressText,
    rowText: rowText,
    errorText: errorText,
    mount: mount,
    autoMount: autoMount
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else {
    root.ArtificerModelPull = api;
    if (root.document) {
      if (root.document.readyState === "loading") root.document.addEventListener("DOMContentLoaded", autoMount);
      else autoMount();
    }
  }
})(typeof window !== "undefined" ? window : this);
