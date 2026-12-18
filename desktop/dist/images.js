/* Artificer window: image attachments (0.2.0 vision, V6).
   Pure state helpers (exported for desktop/tests/ under node --test) plus mount(), which adds the
   attach button, the thumbnail strip, paste and drag-drop to the composer and the Projector
   control to the weights row. Loaded by index.html after app-state.js and before app.js
   (window.ArtificerImages); app.js leaves images off when this file is absent.

   Privacy (scope Q8, review note V2-06): image bytes live only in memory, in this file's state,
   until the message is sent (or fails and is put back). The chat history keeps text only, with
   one "[image not stored]" placeholder per image; the transcript shows the file name and
   "image not stored", never the picture. Nothing is written to disk or to storage, and no file
   path reaches the window: the picker returns file names and data URLs only, and paste and
   drop read the browser's File objects. */
(function (root) {
  var MAX_IMAGES = 4; // the server's default per-request limit (scope Q4)
  var MAX_IMAGE_BYTES = 8 * 1024 * 1024; // 8 MiB per image, as the server
  var NOT_STORED = "image not stored";
  var PLACEHOLDER = "[" + NOT_STORED + "]";
  var READING = "Reading image...";
  var NO_PROJECTOR =
    "This model can\u2019t read images yet. Choose its image projector (an mmproj .gguf file) with Projector, then send again.";
  var TYPE_ERROR = "Only PNG or JPEG images can be attached.";
  var SIZE_ERROR = "This image is over 8 MiB.";
  var COUNT_ERROR = "Only " + MAX_IMAGES + " images can go with one message.";
  var READ_ERROR = "This image could not be read.";
  var PICKER_UNAVAILABLE = "picker-unavailable";

  function empty() {
    return { items: [], nextId: 1 };
  }

  /* Images that count toward the limit: ready or still reading (not the ones with an error). */
  function live(state) {
    return state.items.filter(function (i) { return !i.error; });
  }

  function mediaType(dataUrl) {
    var m = /^data:(image\/[a-z0-9.+-]+)[;,]/i.exec(String(dataUrl || ""));
    return m ? m[1].toLowerCase() : "";
  }

  /* PNG or JPEG by the decoded magic bytes, not by the declared type (the server trusts magic). */
  function dataUrlProblem(dataUrl) {
    var s = String(dataUrl || "");
    var comma = s.indexOf(",");
    if (!/^data:image\/[a-z0-9.+-]+;base64,/i.test(s) || comma < 0 || comma === s.length - 1) return READ_ERROR;
    var head = s.slice(comma + 1, comma + 12);
    if (head.indexOf("iVBORw0KGgo") === 0 || head.indexOf("/9j/") === 0) return null;
    return TYPE_ERROR;
  }

  function typeProblem(type) {
    var t = String(type || "").toLowerCase();
    if (!t) return null; // unknown: decided by the bytes once read
    return t === "image/png" || t === "image/jpeg" || t === "image/jpg" ? null : TYPE_ERROR;
  }

  /* Add one candidate: { name, type, size, dataUrl, error, reading }. Checks the type, the size
     and the count; a refused image stays in the strip with its error so the user sees why. */
  function add(state, entry) {
    var e = entry || {};
    var item = {
      id: state.nextId,
      name: String(e.name || "image"),
      dataUrl: null,
      error: e.error ? String(e.error) : null,
      reading: false
    };
    if (!item.error) item.error = typeProblem(e.type || mediaType(e.dataUrl));
    if (!item.error && typeof e.size === "number" && e.size > MAX_IMAGE_BYTES) item.error = SIZE_ERROR;
    if (!item.error && live(state).length >= MAX_IMAGES) item.error = COUNT_ERROR;
    if (!item.error && e.dataUrl) {
      item.error = dataUrlProblem(e.dataUrl);
      if (!item.error) item.dataUrl = String(e.dataUrl);
    }
    if (!item.error && !item.dataUrl) item.reading = !!e.reading;
    if (!item.error && !item.dataUrl && !item.reading) item.error = READ_ERROR;
    return { items: state.items.concat([item]), nextId: state.nextId + 1 };
  }

  function update(state, id, fn) {
    return {
      items: state.items.map(function (i) { return i.id === id ? fn(Object.assign({}, i)) : i; }),
      nextId: state.nextId
    };
  }

  /* A read finished (dataUrl) or failed (error). An id that was removed meanwhile is ignored. */
  function finishReading(state, id, dataUrl, error) {
    return update(state, id, function (i) {
      i.reading = false;
      var problem = error ? String(error) : dataUrlProblem(dataUrl);
      if (problem) {
        i.error = problem;
        i.dataUrl = null;
      } else {
        i.dataUrl = String(dataUrl);
      }
      return i;
    });
  }

  function remove(state, id) {
    return { items: state.items.filter(function (i) { return i.id !== id; }), nextId: state.nextId };
  }

  function ready(state) {
    return state.items.filter(function (i) { return !!i.dataUrl && !i.error && !i.reading; });
  }

  function isReading(state) {
    return state.items.some(function (i) { return i.reading; });
  }

  /* Send needs text or at least one ready image, and no image still reading. */
  function canSend(state, text) {
    if (isReading(state)) return false;
    return !!String(text || "").replace(/\s+/g, "") || ready(state).length > 0;
  }

  /* The text the chat history keeps for a turn sent with count images. */
  function historyText(text, count) {
    var t = String(text || "");
    var marks = [];
    for (var k = 0; k < count; k++) marks.push(PLACEHOLDER);
    if (!marks.length) return t;
    return t ? t + "\n" + marks.join(" ") : marks.join(" ");
  }

  /* True when a history entry holds no image data (only text and placeholders). */
  function isTextOnly(turns) {
    return (turns || []).every(function (t) {
      return t && typeof t.content === "string" && !/data:image\//i.test(t.content) && !/;base64,/i.test(t.content);
    });
  }

  /* The bridge's "HTTP 400: {json}" text: the JSON error's message, else the text as is. */
  function bodyMessage(s) {
    var brace = s.indexOf("{");
    if (brace < 0) return s;
    try {
      var v = JSON.parse(s.slice(brace));
      if (v && v.error && typeof v.error.message === "string") return v.error.message;
    } catch (e) {
      var m = /"message"\s*:\s*"((?:[^"\\]|\\.)*)"/.exec(s);
      if (m) {
        try { return JSON.parse('"' + m[1] + '"'); } catch (e2) { return m[1]; }
      }
    }
    return s;
  }

  /* A server or bridge error after a send, for the image it names: the images are the first
     parts of the message, so "messages[m].content[k]: reason" is image k + 1. */
  function serverError(message, names) {
    var s = bodyMessage(String(message || ""));
    if (/does not accept images|no vision projector/i.test(s)) return { index: null, text: NO_PROJECTOR };
    var m = /messages\[\d+\]\.content\[(\d+)\]:\s*([\s\S]*)$/.exec(s);
    if (m) {
      var k = Number(m[1]);
      var n = names && names[k] ? " (" + names[k] + ")" : "";
      return { index: k, text: "Image " + (k + 1) + n + ": " + m[2] };
    }
    var d = /\bimage (\d+): ([\s\S]*)$/.exec(s);
    if (d) {
      var j = Number(d[1]);
      return { index: j, text: "Image " + (j + 1) + (names && names[j] ? " (" + names[j] + ")" : "") + ": " + d[2] };
    }
    if (/request has \d+ images/i.test(s)) return { index: null, text: COUNT_ERROR };
    return null;
  }

  /* Image files from a paste (ClipboardEvent.clipboardData). */
  function clipboardFiles(cd) {
    var out = [];
    if (!cd) return out;
    var items = cd.items || [];
    for (var k = 0; k < items.length; k++) {
      var it = items[k];
      if (it && it.kind === "file" && /^image\//i.test(String(it.type || ""))) {
        var f = it.getAsFile ? it.getAsFile() : null;
        if (f) out.push(f);
      }
    }
    if (!out.length && cd.files) {
      for (var j = 0; j < cd.files.length; j++) {
        if (/^image\//i.test(String(cd.files[j].type || ""))) out.push(cd.files[j]);
      }
    }
    return out;
  }

  /* Every file of a drop (DataTransfer.files); non-images get the type error in the strip. */
  function dropFiles(dt) {
    var out = [];
    var files = (dt && dt.files) || [];
    for (var k = 0; k < files.length; k++) out.push(files[k]);
    return out;
  }

  function hasFiles(dt) {
    var types = (dt && dt.types) || [];
    for (var k = 0; k < types.length; k++) if (types[k] === "Files") return true;
    return false;
  }

  /* Read one File as a data URL. abort() stops it (Stop, remove, a model change). */
  function readFile(file, Reader) {
    var reader = null;
    var settled = false;
    var promise = new Promise(function (resolve) {
      if (!Reader) {
        resolve({ error: READ_ERROR });
        return;
      }
      reader = new Reader();
      var done = function (v) {
        if (settled) return;
        settled = true;
        resolve(v);
      };
      reader.onload = function () { done({ dataUrl: reader.result }); };
      reader.onerror = function () { done({ error: READ_ERROR }); };
      reader.onabort = function () { done({ aborted: true }); };
      try {
        reader.readAsDataURL(file);
      } catch (e) {
        done({ error: READ_ERROR });
      }
    });
    return {
      promise: promise,
      abort: function () {
        if (reader && !settled && reader.abort) reader.abort();
      }
    };
  }

  /* ---- DOM ------------------------------------------------------------------------------ */

  function mount(o) {
    var doc = o.document;
    var composer = o.composer;
    var draft = o.draft;
    var invoke = o.invoke;
    var Reader = o.FileReader || null;
    var onChange = o.onChange || function () {};
    if (!doc || !composer || !draft || !invoke || !composer.parentNode) return null;
    var state = empty();
    var readers = {};
    var enabled = false;
    var projectorName = null;

    function el(tag, cls, text) {
      var n = doc.createElement(tag);
      if (cls) n.className = cls;
      if (text != null) n.textContent = text;
      return n;
    }

    var strip = el("div", "attachments");
    strip.setAttribute("aria-label", "Attached images");
    strip.hidden = true;
    var status = el("p", "attach-status");
    status.setAttribute("role", "status");
    status.hidden = true;
    composer.parentNode.insertBefore(strip, composer);
    composer.parentNode.insertBefore(status, composer);

    var attach = el("button", "composer-attach", "Attach");
    attach.setAttribute("type", "button");
    attach.setAttribute("aria-label", "Attach images (PNG or JPEG)");
    attach.title = "Attach up to " + MAX_IMAGES + " PNG or JPEG images. You can also paste or drop them here.";
    attach.disabled = true;
    composer.insertBefore(attach, draft);

    var projBtn = null;
    var projName = null;
    var projClear = null;
    if (o.weights) {
      projBtn = el("button", "projector-change", "Projector");
      projBtn.setAttribute("type", "button");
      projBtn.title = "Choose the image projector (mmproj .gguf) that lets this model read images.";
      projName = el("span", "projector-name", "No image projector");
      projName.setAttribute("data-empty", "");
      projClear = el("button", "projector-clear", "\u00d7");
      projClear.setAttribute("type", "button");
      projClear.setAttribute("aria-label", "Stop using the image projector");
      projClear.hidden = true;
      o.weights.appendChild(projName);
      o.weights.appendChild(projClear);
      o.weights.appendChild(projBtn);
    }

    function setStatus(text) {
      status.textContent = text || "";
      status.hidden = !text;
    }

    function render() {
      strip.textContent = "";
      state.items.forEach(function (item) {
        var fig = el("figure", "attachment");
        fig.setAttribute("data-state", item.error ? "error" : item.reading ? "reading" : "ready");
        if (item.dataUrl) {
          var img = el("img", "attachment-thumb");
          img.setAttribute("src", item.dataUrl);
          img.setAttribute("alt", item.name);
          fig.appendChild(img);
        }
        fig.appendChild(el("span", "attachment-name", item.name));
        if (item.reading) fig.appendChild(el("span", "attachment-reading", READING));
        if (item.error) {
          var err = el("p", "attachment-error", item.error);
          err.setAttribute("role", "alert");
          fig.appendChild(err);
        }
        var rm = el("button", "attachment-remove", "\u00d7");
        rm.setAttribute("type", "button");
        rm.setAttribute("aria-label", "Remove " + item.name);
        rm.addEventListener("click", function () { removeItem(item.id); });
        fig.appendChild(rm);
        strip.appendChild(fig);
      });
      strip.hidden = state.items.length === 0;
      setStatus(isReading(state) ? READING : "");
      onChange();
    }

    function removeItem(id) {
      if (readers[id]) {
        readers[id].abort();
        delete readers[id];
      }
      state = remove(state, id);
      render();
    }

    function addFiles(files) {
      if (!enabled) return;
      (files || []).forEach(function (file) {
        var id = state.nextId;
        state = add(state, { name: file.name || "pasted image", type: file.type, size: file.size, reading: true });
        var item = state.items[state.items.length - 1];
        if (!item.reading) return;
        var r = readFile(file, Reader);
        readers[id] = r;
        r.promise.then(function (res) {
          delete readers[id];
          if (res.aborted) return;
          state = finishReading(state, id, res.dataUrl, res.error);
          render();
        });
      });
      render();
    }

    attach.addEventListener("click", function () {
      if (!enabled) return;
      attach.disabled = true;
      invoke("pick_images").then(
        function (picked) {
          attach.disabled = !enabled;
          (picked || []).forEach(function (p) {
            state = add(state, { name: p.name, size: p.bytes, dataUrl: p.data_url, error: p.error });
          });
          render();
        },
        function (err) {
          attach.disabled = !enabled;
          var text = typeof err === "string" ? err : (err && err.message) || "";
          state = add(state, {
            name: "Attach",
            error: text === PICKER_UNAVAILABLE ? "No file picker on this system: paste or drop the image instead." : text || READ_ERROR
          });
          render();
        }
      );
    });

    draft.addEventListener("paste", function (ev) {
      var files = clipboardFiles(ev && ev.clipboardData);
      if (!files.length) return; // text paste as usual
      if (ev.preventDefault) ev.preventDefault();
      addFiles(files);
    });

    [composer, strip].forEach(function (target) {
      target.addEventListener("dragover", function (ev) {
        if (!enabled || !hasFiles(ev && ev.dataTransfer)) return;
        if (ev.preventDefault) ev.preventDefault();
        composer.classList.add("drop-target");
      });
      target.addEventListener("dragleave", function () { composer.classList.remove("drop-target"); });
      target.addEventListener("drop", function (ev) {
        composer.classList.remove("drop-target");
        if (!ev || !ev.dataTransfer) return;
        if (ev.preventDefault) ev.preventDefault();
        addFiles(dropFiles(ev.dataTransfer));
      });
    });

    function showProjector(name) {
      projectorName = name || null;
      if (!projName) return;
      projName.textContent = projectorName ? "Projector: " + projectorName : "No image projector";
      if (projectorName) projName.removeAttribute("data-empty");
      else projName.setAttribute("data-empty", "");
      projClear.hidden = !projectorName;
    }

    var projectorBusy = false;
    var projectorPicking = false;
    function syncProjectorButtons() {
      if (!projBtn) return;
      var off = projectorBusy || projectorPicking;
      projBtn.disabled = off;
      projClear.disabled = off;
    }
    function reportProjectorError(err) {
      var text = typeof err === "string" ? err : (err && err.message) || "";
      if (o.onProjectorError) o.onProjectorError(text === PICKER_UNAVAILABLE ? "No file picker on this system." : text);
    }

    if (projBtn) {
      projBtn.addEventListener("click", function () {
        if (projectorBusy || projectorPicking) return;
        projectorPicking = true;
        syncProjectorButtons();
        invoke("pick_mmproj").then(
          function (name) {
            if (!name) {
              projectorPicking = false;
              syncProjectorButtons();
              return; // Cancel
            }
            return Promise.resolve(o.onProjector ? o.onProjector(name) : null).then(
              function () {
                projectorPicking = false;
                syncProjectorButtons();
                showProjector(name);
              },
              function (err) {
                projectorPicking = false;
                syncProjectorButtons();
                reportProjectorError(err);
              }
            );
          },
          function (err) {
            projectorPicking = false;
            syncProjectorButtons();
            reportProjectorError(err);
          }
        );
      });
      projClear.addEventListener("click", function () {
        if (projectorBusy || projectorPicking) return;
        projectorPicking = true;
        syncProjectorButtons();
        invoke("clear_mmproj").then(
          function () {
            return Promise.resolve(o.onProjector ? o.onProjector(null) : null).then(
              function () {
                projectorPicking = false;
                syncProjectorButtons();
                showProjector(null);
              },
              function (err) {
                projectorPicking = false;
                syncProjectorButtons();
                reportProjectorError(err);
              }
            );
          },
          function (err) {
            projectorPicking = false;
            syncProjectorButtons();
            reportProjectorError(err);
          }
        );
      });
    }

    return {
      /* Data URLs and names of the ready images, in order. */
      ready: function () { return ready(state); },
      canSend: function (text) { return canSend(state, text); },
      hasItems: function () { return state.items.length > 0; },
      isReading: function () { return isReading(state); },
      /* At Send: the ready images leave the strip (state cleared, readers stopped). */
      take: function () {
        var out = ready(state).map(function (i) { return { name: i.name, dataUrl: i.dataUrl }; });
        Object.keys(readers).forEach(function (id) { readers[id].abort(); });
        readers = {};
        state = empty();
        render();
        return out;
      },
      /* A send that failed: the images come back to the strip, the one the error names marked. */
      restore: function (sent, error) {
        state = empty();
        (sent || []).forEach(function (s, k) {
          state = add(state, { name: s.name, dataUrl: s.dataUrl });
          if (error && error.index === k) {
            state = update(state, state.items[state.items.length - 1].id, function (i) {
              i.error = error.text;
              i.dataUrl = null;
              return i;
            });
          }
        });
        if (error && error.index == null && error.text) state = add(state, { name: "Images", error: error.text });
        render();
      },
      /* Stop the reads of pasted or dropped files (Stop, a model change). */
      stopReading: function () {
        Object.keys(readers).forEach(function (id) {
          readers[id].abort();
          state = remove(state, Number(id));
        });
        readers = {};
        render();
      },
      clear: function () {
        Object.keys(readers).forEach(function (id) { readers[id].abort(); });
        readers = {};
        state = empty();
        render();
      },
      setEnabled: function (on) {
        enabled = !!on;
        attach.disabled = !enabled;
      },
      setBusy: function (on) {
        projectorBusy = !!on;
        syncProjectorButtons();
      },
      showProjector: showProjector,
      projector: function () { return projectorName; },
      addFiles: addFiles,
      elements: { strip: strip, status: status, attach: attach, projBtn: projBtn, projName: projName, projClear: projClear }
    };
  }

  /* The transcript's user turn for a message with images: one chip per image, the file name
     and "image not stored" (no thumbnail: the picture is not kept). */
  function appendNotStored(doc, article, names) {
    if (!doc || !article || !names || !names.length) return;
    var list = doc.createElement("ul");
    list.className = "turn-images";
    list.setAttribute("aria-label", "Images sent with this message");
    names.forEach(function (name) {
      var li = doc.createElement("li");
      li.className = "turn-image";
      li.textContent = name + " \u00b7 " + NOT_STORED;
      list.appendChild(li);
    });
    article.appendChild(list);
  }

  var api = {
    MAX_IMAGES: MAX_IMAGES,
    MAX_IMAGE_BYTES: MAX_IMAGE_BYTES,
    NOT_STORED: NOT_STORED,
    PLACEHOLDER: PLACEHOLDER,
    READING: READING,
    NO_PROJECTOR: NO_PROJECTOR,
    TYPE_ERROR: TYPE_ERROR,
    SIZE_ERROR: SIZE_ERROR,
    COUNT_ERROR: COUNT_ERROR,
    READ_ERROR: READ_ERROR,
    empty: empty,
    add: add,
    finishReading: finishReading,
    remove: remove,
    ready: ready,
    isReading: isReading,
    canSend: canSend,
    historyText: historyText,
    isTextOnly: isTextOnly,
    serverError: serverError,
    dataUrlProblem: dataUrlProblem,
    clipboardFiles: clipboardFiles,
    dropFiles: dropFiles,
    readFile: readFile,
    mount: mount,
    appendNotStored: appendNotStored
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ArtificerImages = api;
})(typeof window !== "undefined" ? window : this);
