// Browser smoke test: loads the real desktop page in headless Chrome or Chromium with a
// stubbed Tauri bridge. Fails in CI when no supported browser is installed; skipped locally.
// Set CHROME_BIN to the path of a Chrome or Chromium executable to use that browser.
// Otherwise the test searches PATH and the standard installation locations.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const http = require("node:http");
const { spawn } = require("node:child_process");

const DIST = path.resolve(__dirname, "..", "dist");

function findBrowser() {
  const isFile = (c) => {
    try { return fs.statSync(c).isFile(); } catch { return false; }
  };
  const dirs = (process.env.PATH || "").split(path.delimiter).filter(Boolean);
  if (process.env.CHROME_BIN) {
    const configured = process.env.CHROME_BIN;
    const options = [configured];
    if (!configured.includes("/") && !configured.includes(path.sep)) {
      for (const dir of dirs) options.push(path.join(dir, configured));
    }
    return options.find(isFile) || null;
  }
  const candidates = [];
  const names = process.platform === "win32"
    ? ["chrome.exe", "msedge.exe"]
    : ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"];
  for (const dir of dirs) {
    for (const n of names) candidates.push(path.join(dir, n));
  }
  if (process.platform === "win32") {
    for (const base of [process.env.PROGRAMFILES, process.env["PROGRAMFILES(X86)"], process.env.LOCALAPPDATA, "C:\\Program Files"]) {
      if (base) {
        candidates.push(path.join(base, "Google", "Chrome", "Application", "chrome.exe"));
        candidates.push(path.join(base, "Microsoft", "Edge", "Application", "msedge.exe"));
      }
    }
  } else if (process.platform === "darwin") {
    candidates.push("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome");
    candidates.push("/Applications/Chromium.app/Contents/MacOS/Chromium");
  } else if (process.platform === "linux") {
    candidates.push("/usr/bin/google-chrome", "/usr/bin/google-chrome-stable",
      "/usr/bin/chromium", "/usr/bin/chromium-browser", "/opt/google/chrome/chrome");
  }
  return candidates.find(isFile) || null;
}

const browser = findBrowser();

/* Injected into the page before its own scripts. */
function installBridge() {
  var calls = [];
  var errors = [];
  window.__smoke = { calls: calls, errors: errors };
  window.addEventListener("error", function (e) { errors.push(String(e.message || e.error)); });
  window.addEventListener("unhandledrejection", function (e) { errors.push(String(e.reason)); });
  window.__TAURI__ = {
    core: {
      Channel: function () {},
      invoke: function (cmd, args) {
        calls.push({ cmd: cmd, args: cmd === "pull_model" ? { model: args.model, file: args.file } : null });
        if (cmd === "pulled_models") {
          return Promise.resolve([{ reference: "other/repo:n.gguf", size: "1.0 KiB", sha256: "0123456789ab", path: "/store/other/repo/n.gguf", present: true }]);
        }
        if (cmd === "pull_model") return new Promise(function () {});
        return Promise.reject("no stub response for " + cmd);
      }
    },
    event: {
      listen: function () { return Promise.resolve(function () {}); }
    }
  };
}

/* Injected into the page after its own scripts. */
function drivePage() {
  function tick() { return new Promise(function (r) { setTimeout(r, 50); }); }
  function run() {
    var result = {};
    var calls = window.__smoke.calls;
    function count(cmd) { return calls.filter(function (c) { return c.cmd === cmd; }).length; }
    (async function () {
      await tick();
      var panel = document.querySelector(".model-pull");
      result.mounted = !!panel;
      var list = panel && panel.querySelector(".model-pull-list");
      result.listedOnMount = !!(list && list.textContent.indexOf("other/repo:n.gguf") >= 0);
      result.pullsBeforeClick = count("pull_model");
      var remove = panel && panel.querySelector("button.model-pull-remove");
      result.removeBefore = remove ? remove.disabled : null;
      panel.querySelector(".model-pull-toggle").click();
      await tick();
      document.getElementById("model-pull-model").value = "org/repo:m.gguf";
      panel.querySelector(".model-pull-start").click();
      await tick();
      result.pulls = calls.filter(function (c) { return c.cmd === "pull_model"; }).map(function (c) { return c.args; });
      remove = panel.querySelector("button.model-pull-remove");
      result.removeDuring = remove ? remove.disabled : null;
    })().catch(function (e) {
      window.__smoke.errors.push(String(e && e.stack || e));
    }).then(function () {
      result.errors = window.__smoke.errors;
      fetch("/__smoke_result", { method: "POST", body: JSON.stringify(result) });
    });
  }
  if (document.readyState === "complete") run();
  else window.addEventListener("load", run);
}

const types = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png"
};

async function stopBrowser(child) {
  const exited = () => child.exitCode !== null || child.signalCode !== null || child.pid === undefined;
  const grouped = process.platform !== "win32" && Number.isInteger(child.pid) && child.pid > 0;
  const groupSignal = (sig) => {
    try {
      process.kill(-child.pid, sig);
      return true;
    } catch (e) {
      if (e.code === "ESRCH" || e.code === "EPERM") return false;
      throw e;
    }
  };
  const signal = (sig) => {
    if (grouped && groupSignal(sig)) return;
    if (!exited()) child.kill(sig);
  };
  if (exited()) {
    if (grouped) groupSignal("SIGKILL");
    return;
  }
  let onExit;
  const done = new Promise((r) => {
    onExit = r;
    child.once("exit", onExit);
    child.once("error", onExit);
  });
  const wait = async (ms) => {
    let timer;
    try {
      await Promise.race([done, new Promise((r) => { timer = setTimeout(r, ms); })]);
    } finally {
      clearTimeout(timer);
    }
  };
  try {
    signal("SIGTERM");
    await wait(3000);
    if (!exited()) {
      signal("SIGKILL");
      await wait(3000);
    }
    if (grouped && exited()) groupSignal("SIGKILL");
    if (!exited()) throw new Error("browser did not exit after SIGKILL");
  } finally {
    child.removeListener("exit", onExit);
    child.removeListener("error", onExit);
  }
}

test("headless browser: the desktop page mounts the pull panel and Pull invokes pull_model", {
  timeout: 60000
}, async (t) => {
  if (!browser) {
    const detail = process.env.CHROME_BIN
      ? "CHROME_BIN is set to " + JSON.stringify(process.env.CHROME_BIN) + ", which is not an existing browser executable"
      : "no Chrome or Chromium found in PATH or the standard installation locations";
    if (process.env.CI) {
      assert.fail("The headless browser test requires Chrome or Chromium in CI: " + detail +
        ". Install a browser or set CHROME_BIN to its executable path.");
    }
    t.skip("no Chrome or Chromium found");
    return;
  }
  t.diagnostic("browser: " + browser);
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), "artificer-browser-"));
  let child = null;
  let resolveResult;
  const result = new Promise((r) => { resolveResult = r; });
  let sawIndex = false;
  let sawResultPost = false;
  let spawnedAt = null;
  let startupMs = null;
  let stderrTail = Buffer.alloc(0);
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, "http://127.0.0.1");
    if (spawnedAt !== null && startupMs === null && req.method === "GET" &&
        (url.pathname === "/" || url.pathname === "/index.html")) {
      startupMs = Math.round(performance.now() - spawnedAt);
    }
    if (req.method === "POST" && url.pathname === "/__smoke_result") {
      sawResultPost = true;
      let body = "";
      req.on("data", (c) => { body += c; });
      req.on("end", () => {
        res.end("ok");
        try { resolveResult(JSON.parse(body)); } catch (e) { resolveResult({ errors: [String(e)] }); }
      });
      return;
    }
    let name;
    try { name = decodeURIComponent(url.pathname).replace(/^\/+/, "") || "index.html"; }
    catch { res.writeHead(400).end(); return; }
    const file = path.resolve(DIST, name);
    if (!file.startsWith(DIST + path.sep)) { res.writeHead(403).end(); return; }
    fs.readFile(file, (err, data) => {
      if (err) { res.writeHead(404).end(); return; }
      if (name === "index.html") {
        sawIndex = true;
        data = String(data)
          .replace("<head>", () => "<head><script>(" + installBridge.toString() + ")()<\/script>")
          .replace("</body>", () => "<script>(" + drivePage.toString() + ")()<\/script></body>");
      }
      res.writeHead(200, { "Content-Type": types[path.extname(file)] || "application/octet-stream" });
      res.end(data);
    });
  });
  let timer;
  try {
    await new Promise((r) => server.listen(0, "127.0.0.1", r));
    const port = server.address().port;
    const args = [
      "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
      "--disable-background-networking", "--disable-extensions", "--disable-sync",
      "--disable-dev-shm-usage", "--password-store=basic", "--use-mock-keychain",
      "--mute-audio", "--disable-component-update", "--user-data-dir=" + profile,
      "http://127.0.0.1:" + port + "/index.html"
    ];
    if (process.platform === "linux" && typeof process.getuid === "function" && process.getuid() === 0) {
      args.unshift("--no-sandbox");
    }
    const spawnEnv = process.platform === "linux"
      ? { ...process.env, DBUS_SESSION_BUS_ADDRESS: "/dev/null" }
      : process.env;
    spawnedAt = performance.now();
    child = spawn(browser, args, {
      stdio: ["ignore", "ignore", "pipe"], env: spawnEnv,
      detached: process.platform !== "win32"
    });
    child.stderr.on("data", (chunk) => {
      stderrTail = Buffer.concat([stderrTail, chunk]).subarray(-4096);
    });
    const diag = () => {
      const stderr = stderrTail.toString("utf8").trim();
      return " [sawIndex=" + sawIndex + ", sawResultPost=" + sawResultPost +
        (stderr ? ", stderr=" + JSON.stringify(stderr) : "") + "]";
    };
    const failed = new Promise((_, reject) => {
      child.on("error", reject);
      child.on("exit", (code, signal) => reject(new Error("browser exited before reporting (" + (signal || code) + ")" + diag())));
      timer = setTimeout(() => reject(new Error("browser did not report a result" + diag())), 45000);
    });
    const r = await Promise.race([result, failed]);
    assert.deepEqual(r.errors, []);
    assert.equal(r.mounted, true);
    assert.equal(r.listedOnMount, true);
    assert.equal(r.pullsBeforeClick, 0);
    assert.equal(r.removeBefore, false);
    assert.deepEqual(r.pulls, [{ model: "org/repo:m.gguf", file: null }]);
    assert.equal(r.removeDuring, true);
  } finally {
    clearTimeout(timer);
    try {
      if (child) await stopBrowser(child);
    } catch (e) {
      console.error("could not stop the browser: " + (e && e.message || e));
    } finally {
      if (child && child.stderr) child.stderr.destroy();
    }
    if (spawnedAt !== null) {
      t.diagnostic(startupMs === null
        ? "browser start-up: no page request received"
        : "browser start-up: " + startupMs + " ms from spawn to first page request");
      if (process.platform === "linux") {
        const inherited = process.env.DBUS_SESSION_BUS_ADDRESS ? "set" : "unset";
        const matches = stderrTail.toString("utf8").split(/\r?\n/)
          .filter((line) => /dbus|d-bus|keyring|keychain|password.store|org\.freedesktop\.secrets/i.test(line));
        t.diagnostic("browser linux integration: inherited DBUS_SESSION_BUS_ADDRESS " + inherited +
          ", Chrome DBUS_SESSION_BUS_ADDRESS set to /dev/null; D-Bus/keychain messages in stderr tail: " +
          matches.length + (matches.length ? " " + JSON.stringify(matches.slice(-3).map((line) => line.slice(0, 300))) : ""));
      }
    }
    try {
      server.closeAllConnections();
      if (server.listening) await new Promise((r) => server.close(r));
    } catch (e) {
      console.error("could not close the test server: " + (e && e.message || e));
    }
    try {
      fs.rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
    } catch (e) {
      console.error("could not remove the browser profile " + profile + ": " + (e && e.message || e));
    }
  }
});
