//! The window's runtime: reuse an `artificer serve` that is already answering on
//! `127.0.0.1:8080`, or run the server in this process on a free loopback port.
//!
//! - Reuse only a real Artificer server: `GET /health` must parse as the client's
//!   [`artificer_client::HealthStatus`] with `status == "ok"` and a `backend` object, and
//!   `GET /v1/models` must list a model. A reused server is never stopped.
//! - Built-in: [`artificer_server::bind`] on `127.0.0.1:0` (one retry on a new port), then
//!   [`artificer_server::serve_with_listener_blocking`] on a dedicated thread with the picked
//!   `.gguf`. The thread's result decides the window state: a model load error is "load-failed"
//!   (state 5), a bind error, panic or any other exit is "runtime-failed" (state 4, RETRY).
//! - App exit sends the shutdown signal and joins the thread with a timeout.
//! - CPU only: the server's default load options (`EngineLoadOptions::default()`).
//!
//! The base URL every `client_bridge` call uses comes from [`Runtime::base_url`]; the client
//! itself from [`Runtime::client`].
//!
//! 0.1.2:
//! - An `ensure` while a start is running supersedes it. The running start stops its
//!   thread and joins it (the load itself can't be cancelled, so this waits for it), then the
//!   new file starts. Never two built-in servers; the old call ends with [`SUPERSEDED`].
//! - Watchdog ([`watchdog`]): a dead or silent server becomes an `exited` / `unresponsive`
//!   event (RETRY), never a hung send. Started by [`install`] only.
//! - Reuse API key ([`api_key`]): `ARTIFICER_API_KEY` is sent to the server on `127.0.0.1:8080` (the
//!   reuse address) when that server asks for a key: it answered `/health` in the Artificer
//!   shape and `401` to an unkeyed `/v1/models`. That is a shape check, not proof of who
//!   answers, so a program that copies those two answers on that port would get the key. The
//!   key is dropped on any connect error or reset, and on any watchdog tick
//!   where the shape check (including the unkeyed `401`) fails; only a fresh handshake
//!   brings it back. A keyed server that can't be reused yields a one-time [`KeyedNotice`] in
//!   the [`Found`] of the built-in server that then started (only once it is up).
//! - Key opt-in (0.1.4): the key is offered to a server the app did not start only when
//!   `ARTIFICER_DESKTOP_TRUST_REUSE_KEY` is exactly `1` or `true` (see [`api_key::TRUST_ENV`]).
//!   Without it the reuse check, a RETRY, the re-handshake in `ensure` and every client call
//!   send no key at all; a server that asks for one is reported as `key-not-trusted` and the app
//!   starts its own. A server that needs no key is reused as before.

use std::future::Future;
use std::net::TcpListener;
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::task::{Context, Poll, Waker};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use artificer_server::{ServerConfig, ServerError};
use serde::Serialize;

pub mod api_key;
pub mod watchdog;

/// Where a user-started `artificer serve` answers (the client's default address).
pub const REUSE_ADDR: &str = "127.0.0.1:8080";
/// Prefix of an `ensure` error the window shows as state 5 (the runtime could not load the file).
pub const LOAD_FAILED: &str = "load-failed: ";
/// Prefix of an `ensure` error the window shows as state 4 (the runtime did not start; RETRY).
pub const RUNTIME_FAILED: &str = "runtime-failed: ";
/// How long app exit waits for the server thread after the shutdown signal.
pub const EXIT_JOIN: Duration = Duration::from_secs(3);
/// Prefix of an `ensure` error for a start that a newer `ensure` replaced. The window
/// ignores it: the newer call owns the state.
pub const SUPERSEDED: &str = "superseded: ";
/// Tauri event name for [`RuntimeEvent`]s (`window.ArtificerRuntime.onEvent`).
pub const EVENT: &str = "artificer://runtime";

const PROBE_TIMEOUT: Duration = Duration::from_secs(1);
const READY_POLL: Duration = Duration::from_millis(100);
const READY_LIMIT: Duration = Duration::from_secs(120);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Test-only pause used by a regression test. Armed with [`set_shutdown_gap`].
/// In the fixed `shutdown` this runs *after* take-and-flag are already one lock
/// step, so it cannot open a race. A scratch revert can place the same hook
/// between two lock acquisitions to show the old bug.
#[cfg(test)]
static SHUTDOWN_GAP: Mutex<Option<Duration>> = Mutex::new(None);

#[cfg(test)]
pub(crate) fn set_shutdown_gap(pause: Option<Duration>) {
    *lock(&SHUTDOWN_GAP) = pause;
}

#[cfg(test)]
fn shutdown_gap() {
    if let Some(pause) = *lock(&SHUTDOWN_GAP) {
        std::thread::sleep(pause);
    }
}

/// Test-only hook used by the key-on-builtin regression. Armed with
/// [`set_client_gap`]. In the fixed [`Runtime::client`] this runs *after* the
/// snapshot of (url, whether to send the key, serial) is already taken under
/// one lock, so a swap of the active server cannot attach the key to a
/// built-in client. A scratch tree can place the same hook between the old
/// lock acquisitions to show the bug.
#[cfg(test)]
static CLIENT_GAP: Mutex<Option<std::sync::Arc<dyn Fn() + Send + Sync>>> = Mutex::new(None);

#[cfg(test)]
pub(crate) fn set_client_gap(hook: Option<std::sync::Arc<dyn Fn() + Send + Sync>>) {
    *lock(&CLIENT_GAP) = hook;
}

#[cfg(test)]
fn client_gap() {
    let hook = lock(&CLIENT_GAP).clone();
    if let Some(hook) = hook {
        hook();
    }
}

/// One-shot shutdown signal (no tokio dependency in this crate).
#[derive(Clone, Default)]
pub struct Shutdown(Arc<Mutex<(bool, Option<Waker>)>>);

impl Shutdown {
    pub fn trigger(&self) {
        let mut g = lock(&self.0);
        g.0 = true;
        if let Some(w) = g.1.take() {
            w.wake();
        }
    }

    pub fn is_triggered(&self) -> bool {
        lock(&self.0).0
    }

    /// A future that completes once [`Shutdown::trigger`] has been called.
    pub fn wait(&self) -> ShutdownWait {
        ShutdownWait(self.clone())
    }
}

/// Future side of [`Shutdown`], handed to the server.
pub struct ShutdownWait(Shutdown);

impl ShutdownWait {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn is_triggered(&self) -> bool {
        self.0.is_triggered()
    }
}

impl Future for ShutdownWait {
    type Output = ();
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let mut g = lock(&(self.0).0);
        if g.0 {
            Poll::Ready(())
        } else {
            g.1 = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

/// Pushed to the window (`onEvent`): `starting` / `ready` / `exited` / `unresponsive`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RuntimeEvent {
    pub kind: &'static str,
    pub endpoint: Option<String>,
    pub reused: bool,
    pub error: Option<String>,
    /// `unresponsive` only: the watchdog window in seconds (`{N}`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_s: Option<u64>,
}

/// Why a server already running on the reuse address wasn't used.
/// `kind` is `needs-key` (401 and the app has no key), `key-rejected` (401 after the key
/// was sent), or `key-unusable` (a key is set but cannot be sent, so it is never offered
/// to the server), or `key-not-trusted` (a usable key is set but the opt-in
/// [`api_key::TRUST_ENV`] is off, so it is never offered). Never carries the key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct KeyedNotice {
    pub kind: &'static str,
    pub port: u16,
}

/// A server the window can use. `loaded`: the built-in server was just started with the
/// requested file, so the window must not load it a second time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Found {
    pub endpoint: String,
    pub reused: bool,
    pub loaded: bool,
    pub model: Option<String>,
    /// Set once, on the built-in server's first `Found` after a keyed server wasn't reused.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notice: Option<KeyedNotice>,
}

/// Why the server thread ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Stopped,
    LoadFailed(String),
    Failed(String),
    Panicked(String),
}

impl Outcome {
    fn from_result(result: std::thread::Result<Result<(), ServerError>>) -> Self {
        match result {
            Ok(Ok(())) => Outcome::Stopped,
            // serve_with_listener returns Runtime only for the model load.
            Ok(Err(ServerError::Runtime(e))) => Outcome::LoadFailed(e.to_string()),
            Ok(Err(e)) => Outcome::Failed(e.to_string()),
            Err(payload) => Outcome::Panicked(panic_text(
                payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("panic"),
            )),
        }
    }

    /// The `ensure` error text for an exit before the server answered.
    fn start_error(&self) -> String {
        match self {
            Outcome::LoadFailed(m) => format!("{LOAD_FAILED}{m}"),
            Outcome::Failed(m) => format!("{RUNTIME_FAILED}{m}"),
            Outcome::Panicked(m) => {
                format!("{RUNTIME_FAILED}the runtime stopped unexpectedly ({m})")
            }
            Outcome::Stopped => format!("{RUNTIME_FAILED}the runtime stopped"),
        }
    }

    /// The `exited` event text for an exit after the server was ready.
    fn exit_error(&self) -> String {
        match self {
            Outcome::LoadFailed(m) | Outcome::Failed(m) => m.clone(),
            Outcome::Panicked(m) => format!("the runtime stopped unexpectedly ({m})"),
            Outcome::Stopped => "the runtime stopped".into(),
        }
    }
}

/// Longest panic text the window shows, the `…` included.
const PANIC_TEXT_MAX: usize = 120;

/// A panic message for one window line: its first line only, at most [`PANIC_TEXT_MAX`]
/// characters; `…` marks that something was left out (later lines or the rest of the line).
fn panic_text(message: &str) -> String {
    let mut lines = message.lines();
    let first = lines.next().unwrap_or("").trim_end();
    let more_lines = lines.next().is_some();
    if more_lines || first.chars().count() > PANIC_TEXT_MAX {
        let mut cut: String = first.chars().take(PANIC_TEXT_MAX - 1).collect();
        cut.push('…');
        cut
    } else {
        first.to_string()
    }
}

/// Binds the built-in server's listener (`127.0.0.1:0` in the app).
pub type BindFn = dyn Fn() -> std::io::Result<TcpListener> + Send + Sync;
/// Runs the server until shutdown (`serve_with_listener_blocking` in the app).
pub type ServeFn =
    dyn Fn(TcpListener, ServerConfig, ShutdownWait) -> Result<(), ServerError> + Send + Sync;
/// Delivers a [`RuntimeEvent`] to the window.
pub type EmitFn = dyn Fn(&RuntimeEvent) + Send + Sync;

struct Thread {
    endpoint: String,
    shutdown: Shutdown,
    ready: Arc<AtomicBool>,
    done: Arc<(Mutex<Option<Outcome>>, Condvar)>,
    handle: Option<JoinHandle<()>>,
    /// The watchdog gave up on it: never handed out again (RETRY starts a new one).
    dead: bool,
}

impl Thread {
    fn outcome(&self) -> Option<Outcome> {
        lock(&self.done.0).clone()
    }

    /// Up, answering at the last check, and not given up on.
    fn usable(&self) -> bool {
        !self.dead && self.outcome().is_none() && self.ready.load(Ordering::SeqCst)
    }

    /// Signal, then wait at most `limit` for the thread. True when it has ended.
    fn stop(&mut self, limit: Duration) -> bool {
        self.shutdown.trigger();
        let deadline = Instant::now() + limit;
        while let Some(h) = &self.handle {
            if h.is_finished() {
                let _ = self.handle.take().map(JoinHandle::join);
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        true
    }
}

enum Active {
    None,
    Reused(String),
    Builtin(Thread),
}

struct State {
    active: Active,
    starting: bool,
    /// A built-in thread is out of `active` only while it is being stopped. Concurrent
    /// `ensure`s must not start a second server: they return the state-4 "still stopping" error.
    stopping: bool,
    /// Bumped by every `ensure`; a start whose ticket is no longer current was superseded.
    ticket: u64,
    /// Bumped each time a server becomes active (the watchdog's identity for it).
    serial: u64,
    /// The active reused server answered 401 without the key: client calls send it.
    reuse_key: bool,
    /// A keyed server on the reuse address wasn't used; shown once the built-in one is up.
    keyed: Option<KeyedNotice>,
}

/// The server the watchdog checks: the active one, once it is up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatchTarget {
    pub serial: u64,
    pub endpoint: String,
    pub reused: bool,
}

/// How the reuse address answered the reuse check.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Reuse {
    /// An Artificer server with this model; `keyed`: it needed the key.
    Model {
        id: String,
        keyed: bool,
    },
    NeedsKey,
    KeyRejected,
    KeyUnusable,
    /// A key is set, but the opt-in is off: nothing was sent.
    KeyNotTrusted,
    No,
}

static APP: std::sync::OnceLock<Runtime> = std::sync::OnceLock::new();

/// Install the app's runtime (Tauri setup, with an emitter for the window). First call wins;
/// that call also starts the watchdog thread.
pub fn install(runtime: Runtime) {
    if APP.set(runtime).is_ok() {
        if let Some(rt) = APP.get() {
            let _ = std::thread::Builder::new()
                .name("artificer-watchdog".into())
                .spawn(move || rt.watch_forever());
        }
    }
}

/// The app's runtime ([`install`]ed in setup; without a window it emits nowhere).
pub fn app() -> &'static Runtime {
    APP.get_or_init(|| Runtime::for_app(Arc::new(|_: &RuntimeEvent| {})))
}

/// Reuse-or-start logic. The app holds one; tests make their own with fakes.
/// [`Runtime::release_for_projector`] on a server the app did not start.
pub const REUSED_PROJECTOR: &str =
    "the runtime was started outside the app, so it uses its own image projector (--mmproj)";

pub struct Runtime {
    reuse_addr: String,
    bind: Box<BindFn>,
    serve: Arc<ServeFn>,
    emit: Arc<EmitFn>,
    ready_limit: Duration,
    state: Arc<Mutex<State>>,
    /// `ARTIFICER_API_KEY` (app only; tests set their own).
    key: Option<&'static api_key::ApiKey>,
    /// The opt-in ([`api_key::TRUST_ENV`]): without it `key` is never sent to any server.
    trust_key: bool,
}

impl Runtime {
    pub fn new(
        reuse_addr: impl Into<String>,
        bind: Box<BindFn>,
        serve: Arc<ServeFn>,
        emit: Arc<EmitFn>,
    ) -> Self {
        Self {
            reuse_addr: reuse_addr.into(),
            bind,
            serve,
            emit,
            ready_limit: READY_LIMIT,
            state: Arc::new(Mutex::new(State {
                active: Active::None,
                starting: false,
                stopping: false,
                ticket: 0,
                serial: 0,
                reuse_key: false,
                keyed: None,
            })),
            key: None,
            trust_key: false,
        }
    }

    /// Test helper: a key, with the opt-in on (the pre-0.1.4 behaviour).
    #[cfg(test)]
    fn with_key(mut self, key: &'static api_key::ApiKey) -> Self {
        self.key = Some(key);
        self.trust_key = true;
        self
    }

    /// Test helper: a key, with the opt-in off (the 0.1.4 default).
    #[cfg(test)]
    fn with_untrusted_key(mut self, key: &'static api_key::ApiKey) -> Self {
        self.key = Some(key);
        self.trust_key = false;
        self
    }

    /// The key, only when the opt-in is on. Every place that attaches the key goes through here
    /// (or passes `trust_key` to [`reuse_check`]).
    fn sendable_key(&self) -> Option<&'static api_key::ApiKey> {
        if self.trust_key {
            self.key
        } else {
            None
        }
    }

    #[cfg(test)]
    fn with_ready_limit(mut self, limit: Duration) -> Self {
        self.ready_limit = limit;
        self
    }

    /// The app's runtime: reuse on [`REUSE_ADDR`], built-in server on `127.0.0.1:0`, the key
    /// from `ARTIFICER_API_KEY` and the opt-in from `ARTIFICER_DESKTOP_TRUST_REUSE_KEY`.
    pub fn for_app(emit: Arc<EmitFn>) -> Self {
        let mut rt = Self::new(
            REUSE_ADDR,
            Box::new(|| artificer_server::bind("127.0.0.1", 0)),
            Arc::new(|listener, cfg, shutdown| {
                artificer_server::serve_with_listener_blocking(listener, cfg, shutdown)
            }),
            emit,
        );
        rt.key = api_key::from_env();
        rt.trust_key = api_key::trust_from_env();
        rt
    }

    /// The client every `client_bridge` call uses: [`Runtime::base_url`], plus the key when the
    /// active server is a reused one that asked for it.
    ///
    /// The URL, whether to send the key, and the serial the error hook is bound
    /// to are read under one lock. If they were read in separate
    /// acquisitions, a swap of the active server in between could attach the
    /// key to a built-in server's client.
    pub fn client(&self) -> artificer_client::Client {
        let (base_url, send_key, serial) = {
            let st = lock(&self.state);
            let base_url = match &st.active {
                Active::Reused(addr) => format!("http://{addr}"),
                Active::Builtin(t) => format!("http://{}", t.endpoint),
                Active::None => format!("http://{REUSE_ADDR}"),
            };
            let send_key = matches!(st.active, Active::Reused(_)) && st.reuse_key;
            (base_url, send_key, st.serial)
        };
        // After the snapshot: a test may swap `active` here; the client is
        // already committed to the snapshotted server.
        #[cfg(test)]
        client_gap();
        let mut client = artificer_client::Client::with_base_url(base_url)
            .unwrap_or_else(|_| artificer_client::Client::new());
        if send_key {
            if let Some(key) = self.sendable_key() {
                if key.apply(&mut client) {
                    // 0.1.2: a connect error or a reset from this server
                    // takes the key away at once. It comes back only through `probe` /
                    // `ensure`, which pass the reuse handshake (unkeyed 401 check) again.
                    let state = Arc::clone(&self.state);
                    client.set_connection_error_hook(move || {
                        let mut st = lock(&state);
                        if st.serial == serial {
                            st.reuse_key = false;
                        }
                    });
                }
            }
        }
        client
    }

    /// The reuse address's port (for the keyed-server notice).
    fn reuse_port(&self) -> u16 {
        self.reuse_addr
            .rsplit_once(':')
            .and_then(|(_, p)| p.parse().ok())
            .unwrap_or(0)
    }

    /// Base URL for `artificer_client`: the reused or built-in server, else the client's
    /// default address (nothing is running yet).
    pub fn base_url(&self) -> String {
        match &lock(&self.state).active {
            Active::Reused(addr) => format!("http://{addr}"),
            Active::Builtin(t) => format!("http://{}", t.endpoint),
            Active::None => format!("http://{REUSE_ADDR}"),
        }
    }

    /// Launch / RETRY: a server that already answers. Never starts one.
    pub fn probe(&self) -> Option<Found> {
        {
            let mut st = lock(&self.state);
            if let Active::Builtin(t) = &st.active {
                if t.usable() {
                    return Some(Found {
                        endpoint: t.endpoint.clone(),
                        reused: false,
                        loaded: false,
                        model: None,
                        notice: None,
                    });
                }
            } else {
                st.active = Active::None;
                st.reuse_key = false;
            }
        }
        let reuse = reuse_check(&self.reuse_addr, self.key, self.trust_key);
        let mut st = lock(&self.state);
        let (model, keyed) = match reuse {
            Reuse::Model { id, keyed } => (id, keyed),
            Reuse::NeedsKey | Reuse::KeyRejected | Reuse::KeyUnusable | Reuse::KeyNotTrusted => {
                st.keyed = Some(KeyedNotice {
                    kind: match reuse {
                        Reuse::NeedsKey => "needs-key",
                        Reuse::KeyRejected => "key-rejected",
                        Reuse::KeyUnusable => "key-unusable",
                        Reuse::KeyNotTrusted => "key-not-trusted",
                        _ => unreachable!(),
                    },
                    port: self.reuse_port(),
                });
                return None;
            }
            Reuse::No => {
                st.keyed = None;
                return None;
            }
        };
        st.keyed = None;
        if matches!(st.active, Active::Builtin(_)) {
            return None; // a start raced in; the window will use that one via ensure
        }
        st.active = Active::Reused(self.reuse_addr.clone());
        st.reuse_key = keyed;
        st.serial += 1;
        Some(Found {
            endpoint: self.reuse_addr.clone(),
            reused: true,
            loaded: false,
            model: Some(model),
            notice: None,
        })
    }

    fn still_stopping() -> String {
        format!("{RUNTIME_FAILED}the previous runtime is still stopping; try again in a moment")
    }

    /// Clear `stopping`. A thread that did not end is always put back; it is never dropped.
    fn finish_stop(&self, t: Thread, ended: bool) {
        let mut st = lock(&self.state);
        st.stopping = false;
        if !ended {
            debug_assert!(
                matches!(st.active, Active::None),
                "a concurrent start ran while a stop was in progress"
            );
            if matches!(st.active, Active::None) {
                st.active = Active::Builtin(t);
            }
        }
    }

    /// Re-run the reuse handshake on a reused server whose key was dropped. `reuse_key`
    /// becomes true only if the handshake passes (Artificer-shaped `/health` and, when
    /// needed, an unkeyed 401 then a keyed model list). On failure the key stays off and
    /// any notice is recorded the same way as [`Runtime::probe`].
    fn rehandshake_reused(&self, addr: &str) -> Found {
        let reuse = reuse_check(addr, self.key, self.trust_key);
        let mut st = lock(&self.state);
        let still = matches!(&st.active, Active::Reused(a) if a == addr);
        match reuse {
            Reuse::Model { id, keyed } if still => {
                st.reuse_key = keyed;
                st.keyed = None;
                Found {
                    endpoint: addr.to_string(),
                    reused: true,
                    loaded: false,
                    model: Some(id),
                    notice: None,
                }
            }
            Reuse::NeedsKey | Reuse::KeyRejected | Reuse::KeyUnusable | Reuse::KeyNotTrusted
                if still =>
            {
                st.reuse_key = false;
                st.keyed = Some(KeyedNotice {
                    kind: match reuse {
                        Reuse::NeedsKey => "needs-key",
                        Reuse::KeyRejected => "key-rejected",
                        Reuse::KeyUnusable => "key-unusable",
                        Reuse::KeyNotTrusted => "key-not-trusted",
                        _ => unreachable!(),
                    },
                    port: self.reuse_port(),
                });
                Found {
                    endpoint: addr.to_string(),
                    reused: true,
                    loaded: false,
                    model: None,
                    notice: None,
                }
            }
            _ => {
                // Handshake failed, or the reused server was replaced while we checked.
                // No key; the Reused entry is left as it is (today's ensure behaviour).
                if still {
                    st.reuse_key = false;
                }
                Found {
                    endpoint: addr.to_string(),
                    reused: still,
                    loaded: false,
                    model: None,
                    notice: None,
                }
            }
        }
    }

    /// Before a load: the server to load into, starting the built-in one with `path` when
    /// there is none. Errors start with [`LOAD_FAILED`] or [`RUNTIME_FAILED`], or are the
    /// bridge's own path-check text.
    pub fn ensure(&self, path: &str) -> Result<Found, String> {
        // A start that is still running gives way to this call. It sees the newer
        // ticket, stops and joins its thread, and returns SUPERSEDED.
        let ticket = {
            let mut st = lock(&self.state);
            st.ticket += 1;
            if st.starting {
                if let Active::Builtin(t) = &st.active {
                    t.shutdown.trigger();
                }
            }
            st.ticket
        };
        if !self.wait_for_start_to_end(self.ready_limit + EXIT_JOIN) {
            return Err(format!(
                "{RUNTIME_FAILED}the previous model is still loading; try again"
            ));
        }
        {
            let mut st = lock(&self.state);
            if st.ticket != ticket {
                return Err(format!("{SUPERSEDED}a newer model was chosen"));
            }
            if st.starting {
                return Err(format!("{RUNTIME_FAILED}the runtime is already starting"));
            }
            // A stop is already in progress (this thread is out of `active`): do not spawn.
            if st.stopping {
                return Err(Self::still_stopping());
            }
            let stuck = matches!(&st.active, Active::Builtin(t)
                if t.dead && t.handle.as_ref().is_some_and(|h| !h.is_finished()));
            if stuck {
                // Given up on but not ended yet: never start a second server beside it.
                // Keep a `stopping` flag while the thread is out, so a second ensure
                // returns "still stopping" instead of seeing `Active::None` and spawning.
                if let Active::Builtin(mut t) = std::mem::replace(&mut st.active, Active::None) {
                    st.stopping = true;
                    drop(st);
                    let ended = t.stop(EXIT_JOIN);
                    self.finish_stop(t, ended);
                    if !ended {
                        return Err(Self::still_stopping());
                    }
                    st = lock(&self.state);
                }
            }
            // A reused server whose key was dropped must pass the reuse handshake
            // again before the key is sent. If it already has the key, return as today.
            if let Active::Reused(addr) = &st.active {
                let addr = addr.clone();
                if st.reuse_key {
                    return Ok(Found {
                        endpoint: addr,
                        reused: true,
                        loaded: false,
                        model: None,
                        notice: None,
                    });
                }
                drop(st);
                return Ok(self.rehandshake_reused(&addr));
            }
            match &mut st.active {
                Active::Reused(_) => unreachable!("reused servers return above"),
                Active::Builtin(t) if t.usable() => {
                    return Ok(Found {
                        endpoint: t.endpoint.clone(),
                        reused: false,
                        loaded: false,
                        model: None,
                        notice: None,
                    })
                }
                Active::Builtin(t) => {
                    // Ended (or never became ready): reap it before starting a new one.
                    t.stop(EXIT_JOIN);
                    st.active = Active::None;
                }
                Active::None => {}
            }
        }
        // A server the user started since launch is still preferred over a second runtime.
        if let Some(found) = self.probe() {
            return Ok(found);
        }
        let path = crate::client_bridge::checked_weights_path(path.trim())?;
        {
            let mut st = lock(&self.state);
            if st.starting {
                return Err(format!("{RUNTIME_FAILED}the runtime is already starting"));
            }
            if st.stopping {
                return Err(Self::still_stopping());
            }
            if st.ticket != ticket {
                return Err(format!("{SUPERSEDED}a newer model was chosen"));
            }
            st.starting = true;
        }
        let result = self.start(&path, ticket);
        lock(&self.state).starting = false;
        result
    }

    /// Wait (lock released) until no start is running. False when `limit` passed first.
    fn wait_for_start_to_end(&self, limit: Duration) -> bool {
        let deadline = Instant::now() + limit;
        loop {
            if !lock(&self.state).starting {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// True when a newer `ensure` replaced the start holding `ticket`.
    fn superseded(&self, ticket: u64) -> bool {
        lock(&self.state).ticket != ticket
    }

    fn start(&self, path: &str, ticket: u64) -> Result<Found, String> {
        let listener = match (self.bind)().or_else(|_| (self.bind)()) {
            Ok(l) => l,
            Err(e) => {
                return Err(format!(
                    "{RUNTIME_FAILED}could not listen on a local port ({e})"
                ))
            }
        };
        let port = listener
            .local_addr()
            .map_err(|e| format!("{RUNTIME_FAILED}{e}"))?
            .port();
        let endpoint = format!("127.0.0.1:{port}");
        let model_id = Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("local-model")
            .to_string();
        let cfg = ServerConfig {
            host: "127.0.0.1".into(),
            port,
            model_path: path.into(),
            model_id,
            // 0.2.0 vision: only the projector the user chose (no file next to the model).
            mmproj_path: crate::vision::mmproj_path(),
            ..ServerConfig::default()
        };
        let shutdown = Shutdown::default();
        let ready = Arc::new(AtomicBool::new(false));
        let done: Arc<(Mutex<Option<Outcome>>, Condvar)> = Arc::default();
        (self.emit)(&RuntimeEvent {
            kind: "starting",
            endpoint: Some(endpoint.clone()),
            reused: false,
            error: None,
            window_s: None,
        });
        let handle = {
            let (serve, emit) = (Arc::clone(&self.serve), Arc::clone(&self.emit));
            let (shutdown, ready, done) = (shutdown.clone(), Arc::clone(&ready), Arc::clone(&done));
            let wait = shutdown.wait();
            std::thread::Builder::new()
                .name("artificer-server".into())
                .spawn(move || {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        serve(listener, cfg, wait)
                    }));
                    let outcome = Outcome::from_result(result);
                    let after_ready = ready.load(Ordering::SeqCst);
                    let error = outcome.exit_error();
                    *lock(&done.0) = Some(outcome);
                    done.1.notify_all();
                    if after_ready && !shutdown.is_triggered() {
                        emit(&RuntimeEvent {
                            kind: "exited",
                            endpoint: None,
                            reused: false,
                            error: Some(error),
                            window_s: None,
                        });
                    }
                })
                .map_err(|e| format!("{RUNTIME_FAILED}{e}"))?
        };
        {
            let mut st = lock(&self.state);
            st.active = Active::Builtin(Thread {
                endpoint: endpoint.clone(),
                shutdown,
                ready: Arc::clone(&ready),
                done: Arc::clone(&done),
                handle: Some(handle),
                dead: false,
            });
            st.reuse_key = false;
            st.serial += 1;
        }

        let deadline = Instant::now() + self.ready_limit;
        loop {
            let outcome = {
                let guard = lock(&done.0);
                let (guard, _) = done
                    .1
                    .wait_timeout_while(guard, READY_POLL, |o| o.is_none())
                    .unwrap_or_else(|e| e.into_inner());
                guard.clone()
            };
            if self.superseded(ticket) {
                // The load can't be cut short, so wait for it, then free the port.
                return Err(self.give_way());
            }
            if let Some(outcome) = outcome {
                self.reap();
                return Err(outcome.start_error());
            }
            if let Some(model) = artificer_model_at(&endpoint) {
                if self.superseded(ticket) {
                    return Err(self.give_way());
                }
                ready.store(true, Ordering::SeqCst);
                // An exit between the check and the flag is reported by ensure/probe next time.
                (self.emit)(&RuntimeEvent {
                    kind: "ready",
                    endpoint: Some(endpoint.clone()),
                    reused: false,
                    error: None,
                    window_s: None,
                });
                // The key notices show only now that Artificer's own server is up.
                let notice = lock(&self.state).keyed.take();
                return Ok(Found {
                    endpoint,
                    reused: false,
                    loaded: true,
                    model: Some(model),
                    notice,
                });
            }
            if Instant::now() >= deadline {
                self.reap();
                // A newer `ensure` can arrive while `reap` waits for the thread (up to
                // `EXIT_JOIN`). That start gives way like any other superseded start.
                if self.superseded(ticket) {
                    return Err(format!("{SUPERSEDED}a newer model was chosen"));
                }
                return Err(format!(
                    "{RUNTIME_FAILED}the runtime did not answer within {} minutes",
                    self.ready_limit.as_secs() / 60
                ));
            }
        }
    }

    /// A superseded start: stop its thread and wait for it (at most the ready limit, as the
    /// load itself can't be interrupted). A thread that is still loading stays in the state, so
    /// the next `ensure` refuses to start a second server and app exit still stops it.
    fn give_way(&self) -> String {
        if let Some(mut t) = self.take_builtin() {
            t.dead = true;
            // `starting` is still true, so a concurrent ensure will not spawn; still
            // never drop the thread if the stop times out.
            let ended = t.stop(self.ready_limit);
            let mut st = lock(&self.state);
            if !ended && matches!(st.active, Active::None) {
                st.active = Active::Builtin(t);
            }
        }
        format!("{SUPERSEDED}a newer model was chosen")
    }

    /// The server the watchdog should check, if one is up and no start is running.
    pub fn watch_target(&self) -> Option<WatchTarget> {
        let st = lock(&self.state);
        if st.starting {
            return None;
        }
        match &st.active {
            Active::Reused(addr) => Some(WatchTarget {
                serial: st.serial,
                endpoint: addr.clone(),
                reused: true,
            }),
            // An ended thread reports its own `exited` event.
            Active::Builtin(t) if t.usable() => Some(WatchTarget {
                serial: st.serial,
                endpoint: t.endpoint.clone(),
                reused: false,
            }),
            _ => None,
        }
    }

    /// The watchdog gave up on server `serial`: forget a reused one (never stopped), stop a
    /// built-in one. False when another server became active meanwhile (nothing changes).
    pub fn give_up_on(&self, serial: u64) -> bool {
        let mut st = lock(&self.state);
        if st.serial != serial || st.starting || st.stopping {
            return false;
        }
        match std::mem::replace(&mut st.active, Active::None) {
            Active::Reused(_) => {
                st.reuse_key = false;
                true
            }
            Active::Builtin(mut t) => {
                t.dead = true;
                st.stopping = true;
                drop(st);
                let ended = t.stop(EXIT_JOIN);
                self.finish_stop(t, ended);
                true
            }
            Active::None => false,
        }
    }

    /// Stop sending the API key to a reused server. `probe` / `ensure` must pass the reuse
    /// handshake again before the key is sent. The reused server itself is left in place.
    fn drop_reuse_key(&self) {
        lock(&self.state).reuse_key = false;
    }

    /// One watchdog step for `watch` at `now` (the check already made). The event to emit, if
    /// any; the server is given up on before it is returned.
    ///
    /// On a reused server, a refused or silent check, a /health that is no longer
    /// Artificer-shaped, or a `/v1/models` that no longer answers 401 without the key, drops
    /// the API key. The key is not restored on a later ok check:
    /// `probe` / `ensure` must pass the reuse handshake again before it is sent.
    fn watch_step(
        &self,
        target: &WatchTarget,
        watch: &mut watchdog::Watch,
        now: Instant,
        check: watchdog::Check,
    ) -> Option<RuntimeEvent> {
        // Any failed check, a /health that is no longer Artificer-shaped, or an unkeyed
        // /v1/models that is no longer 401, drops the key. A later Check::Ok does not put it
        // back: probe / ensure must handshake.
        if target.reused && !reuse_key_still_ok(&target.endpoint, &check) {
            self.drop_reuse_key();
        }
        let verdict = watch.judge(now, check)?;
        if !self.give_up_on(target.serial) {
            return None;
        }
        Some(match verdict {
            watchdog::Verdict::Exited(text) => RuntimeEvent {
                kind: "exited",
                endpoint: Some(target.endpoint.clone()),
                reused: target.reused,
                error: Some(text),
                window_s: None,
            },
            watchdog::Verdict::Unresponsive => RuntimeEvent {
                kind: "unresponsive",
                endpoint: Some(target.endpoint.clone()),
                reused: target.reused,
                error: None,
                window_s: Some(watchdog::WINDOW.as_secs()),
            },
        })
    }

    /// The watchdog thread ([`install`]): check the active server every
    /// [`watchdog::POLL_EVERY`] until the app exits.
    fn watch_forever(&self) {
        let mut watch: Option<watchdog::Watch> = None;
        loop {
            // After a verdict the old server is never checked again; only a new one is.
            let delay = watch.as_ref().and_then(watchdog::Watch::next_delay);
            std::thread::sleep(delay.unwrap_or(watchdog::POLL_EVERY));
            let Some(target) = self.watch_target() else {
                watch = None;
                continue;
            };
            let w = match &mut watch {
                Some(w) if w.serial == target.serial => w,
                _ => watch.insert(watchdog::Watch::new(target.serial, Instant::now())),
            };
            if w.judged() {
                continue;
            }
            let check = watchdog::check(&target.endpoint);
            if let Some(ev) = self.watch_step(&target, w, Instant::now(), check) {
                (self.emit)(&ev);
            }
        }
    }

    /// Stop the built-in thread (start failures). The thread is taken and `stopping`
    /// is set under one lock; a failed stop puts it back (never dropped) so a later
    /// `ensure` cannot start a second server beside it.
    fn reap(&self) {
        let mut t = {
            let mut st = lock(&self.state);
            if st.stopping {
                return;
            }
            match std::mem::replace(&mut st.active, Active::None) {
                Active::Builtin(t) => {
                    st.stopping = true;
                    t
                }
                other => {
                    st.active = other;
                    return;
                }
            }
        };
        // Given up on: if the join times out, the stuck-stop path must see it.
        t.dead = true;
        let ended = t.stop(EXIT_JOIN);
        self.finish_stop(t, ended);
    }

    /// The built-in thread, taken out of the state (left `None`) under the lock, so the
    /// caller can signal and join it with the lock released.
    fn take_builtin(&self) -> Option<Thread> {
        let mut st = lock(&self.state);
        match std::mem::replace(&mut st.active, Active::None) {
            Active::Builtin(t) => Some(t),
            other => {
                st.active = other;
                None
            }
        }
    }

    /// 0.2.0 vision: stop the built-in server so the next load starts it again with the
    /// projector the user chose (or without one they cleared). A reused server (started outside
    /// the app) is never stopped: it keeps its own `--mmproj`, and this returns an error that
    /// says so.
    /// True when the active runtime was started outside the app (reused).
    pub fn is_reused(&self) -> bool {
        matches!(lock(&self.state).active, Active::Reused(_))
    }

    pub fn release_for_projector(&self) -> Result<(), String> {
        if self.is_reused() {
            return Err(REUSED_PROJECTOR.into());
        }
        if self.shutdown(EXIT_JOIN) {
            Ok(())
        } else {
            Err(Self::still_stopping())
        }
    }

    /// App exit: stop the built-in server (never a reused one) and join it for at most
    /// `limit`, with the state lock released while it waits. True when no built-in thread is
    /// left running; a thread that did not end in time is put back for a later call.
    ///
    /// The thread is taken out of `active` and `stopping` is set under one lock, so a
    /// concurrent `ensure` cannot see `Active::None` and start a second server in the gap.
    pub fn shutdown(&self, limit: Duration) -> bool {
        let mut t = {
            let mut st = lock(&self.state);
            match std::mem::replace(&mut st.active, Active::None) {
                Active::Builtin(t) => {
                    st.stopping = true;
                    t
                }
                other => {
                    st.active = other;
                    return true;
                }
            }
        };
        // Test-only: no-op unless a test armed a pause. After the flag is set, so
        // a concurrent ensure cannot start a second server here.
        #[cfg(test)]
        shutdown_gap();
        let ended = t.stop(limit);
        self.finish_stop(t, ended);
        ended
    }
}

/// Keep sending the key only while the watchdog check is ok, `/health` still has the Artificer
/// shape (status ok and a `backend` object) *and* the server still answers `401` to an unkeyed
/// `/v1/models` (0.1.2: the same unkeyed check as the reuse handshake, repeated every tick).
/// `watchdog::check` itself treats any status-ok body as `Check::Ok`; that is not enough to
/// keep the key flowing. This is a shape check, not proof of who answers: a program that
/// copies both answers still passes (see the reuse API key note in the module docs).
fn reuse_key_still_ok(endpoint: &str, check: &watchdog::Check) -> bool {
    matches!(check, watchdog::Check::Ok)
        && health_is_artificer(endpoint)
        && unkeyed_models_is_401(endpoint)
}

/// `GET /v1/models` without the key answers `401` (a server that wants a key). Anything else,
/// including an error, is a no.
fn unkeyed_models_is_401(endpoint: &str) -> bool {
    let Ok(mut client) = artificer_client::Client::with_base_url(format!("http://{endpoint}"))
    else {
        return false;
    };
    client.set_timeout(PROBE_TIMEOUT);
    matches!(
        client.loaded_model(),
        Err(artificer_client::ClientError::Status { status: 401, .. })
    )
}

/// Artificer-shaped `/health`: status ok and a `backend` object. Unkeyed, like the reuse check.
fn health_is_artificer(endpoint: &str) -> bool {
    let Ok(mut client) = artificer_client::Client::with_base_url(format!("http://{endpoint}"))
    else {
        return false;
    };
    client.set_timeout(PROBE_TIMEOUT);
    matches!(client.health(), Ok(h) if h.status == "ok" && h.backend.is_some())
}

/// The reuse check with the key: `/health` must have the Artificer shape (it is open, so it is
/// asked without the key). `/v1/models` is asked without the key first; only a `401` makes the
/// app send the key (so a server that does not ask for a key never sees it). A server that
/// copies both answers still gets the key when the opt-in is on: this checks shape, not
/// identity. With `trust` off the key is never applied to the client, so nothing keyed is sent;
/// a server that asks for a key is `KeyNotTrusted` (or `NeedsKey` when no key is set).
fn reuse_check(addr: &str, key: Option<&api_key::ApiKey>, trust: bool) -> Reuse {
    let Ok(mut client) = artificer_client::Client::with_base_url(format!("http://{addr}")) else {
        return Reuse::No;
    };
    client.set_timeout(PROBE_TIMEOUT);
    match client.health() {
        Ok(h) if h.status == "ok" && h.backend.is_some() => {}
        _ => return Reuse::No,
    }
    let model = |c: &artificer_client::Client| match c.loaded_model() {
        Ok(Some(id)) if !id.is_empty() => Ok(Some(id)),
        Ok(_) => Ok(None),
        Err(artificer_client::ClientError::Status { status: 401, .. }) => Err(()),
        Err(_) => Ok(None),
    };
    match model(&client) {
        Ok(Some(id)) => return Reuse::Model { id, keyed: false },
        Ok(None) => return Reuse::No,
        Err(()) => {}
    }
    let Some(key) = key else {
        return Reuse::NeedsKey;
    };
    if !trust {
        return Reuse::KeyNotTrusted;
    }
    if !key.apply(&mut client) {
        // The key was never sent, so this is not a rejection.
        return Reuse::KeyUnusable;
    }
    match model(&client) {
        Ok(Some(id)) => Reuse::Model { id, keyed: true },
        Ok(None) => Reuse::No,
        Err(()) => Reuse::KeyRejected,
    }
}

/// The loaded model id when an Artificer server answers at `addr`: `/health` has the
/// Artificer shape (status ok, metrics, backend) and `/v1/models` lists a model.
fn artificer_model_at(addr: &str) -> Option<String> {
    let mut client = artificer_client::Client::with_base_url(format!("http://{addr}")).ok()?;
    client.set_timeout(PROBE_TIMEOUT);
    let health = client.health().ok()?;
    if health.status != "ok" || health.backend.is_none() {
        return None;
    }
    client
        .loaded_model()
        .ok()
        .flatten()
        .filter(|id| !id.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::path::PathBuf;
    use std::sync::atomic::AtomicUsize;

    const ARTIFICER_HEALTH: &str = r#"{"status":"ok","metrics":{"requests_started":0,"requests_completed":0,"requests_failed":0,"prompt_tokens_total":0,"completion_tokens_total":0,"in_flight":0,"peak_in_flight":0},"backend":{"requested":"cpu","active":"cpu"}}"#;
    const MODELS: &str = r#"{"object":"list","data":[{"id":"fake-model","object":"model","created":0,"owned_by":"artificer"}]}"#;
    const NO_MODELS: &str = r#"{"object":"list","data":[]}"#;

    /// Answer one HTTP request with `health` for `/health`, `models` for `/v1/models`.
    fn answer(mut s: std::net::TcpStream, health: &str, models: &str) {
        let _ = s.set_nonblocking(false);
        let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
        let mut buf = Vec::new();
        let mut chunk = [0u8; 1024];
        while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
            match s.read(&mut chunk) {
                Ok(0) | Err(_) => return,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }
        let req = String::from_utf8_lossy(&buf);
        let path = req.split_whitespace().nth(1).unwrap_or("");
        let (status, body) = match path {
            "/health" => ("200 OK", health),
            "/v1/models" => ("200 OK", models),
            _ => ("404 Not Found", "{}"),
        };
        let _ = write!(
            s,
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
    }

    /// Serve `listener` until `stop()` (or `crash` makes it panic).
    fn fake_http(
        listener: TcpListener,
        health: &str,
        models: &str,
        stop: impl Fn() -> bool,
        crash: Option<&AtomicBool>,
    ) -> Result<(), ServerError> {
        listener.set_nonblocking(true)?;
        loop {
            if stop() {
                return Ok(());
            }
            if crash.is_some_and(|c| c.load(Ordering::SeqCst)) {
                panic!("forced server panic");
            }
            match listener.accept() {
                Ok((s, _)) => answer(s, health, models),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10))
                }
                Err(e) => return Err(e.into()),
            }
        }
    }

    /// A user-started server on its own port (never stopped by a Runtime).
    struct External {
        addr: String,
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl External {
        fn start(health: &'static str, models: &'static str) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap().to_string();
            let stop = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&stop);
            let handle = std::thread::spawn(move || {
                let _ = fake_http(
                    listener,
                    health,
                    models,
                    || flag.load(Ordering::SeqCst),
                    None,
                );
            });
            Self {
                addr,
                stop,
                handle: Some(handle),
            }
        }

        fn running(&self) -> bool {
            !self.handle.as_ref().unwrap().is_finished()
        }
    }

    impl Drop for External {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn unused_addr() -> String {
        TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .to_string()
    }

    type Events = Arc<Mutex<Vec<RuntimeEvent>>>;

    fn recorder() -> (Events, Arc<EmitFn>) {
        let events: Events = Arc::default();
        let sink = Arc::clone(&events);
        (
            events,
            Arc::new(move |ev: &RuntimeEvent| lock(&sink).push(ev.clone())),
        )
    }

    fn kinds(events: &Events) -> Vec<&'static str> {
        lock(events).iter().map(|e| e.kind).collect()
    }

    fn real_bind() -> Box<BindFn> {
        Box::new(|| artificer_server::bind("127.0.0.1", 0))
    }

    /// An Artificer-shaped fake for the built-in server; `crash` panics it on demand.
    fn fake_serve(crash: Arc<AtomicBool>, calls: Arc<AtomicUsize>) -> Arc<ServeFn> {
        Arc::new(move |listener, _cfg, wait| {
            calls.fetch_add(1, Ordering::SeqCst);
            fake_http(
                listener,
                ARTIFICER_HEALTH,
                MODELS,
                || wait.is_triggered(),
                Some(&crash),
            )
        })
    }

    /// A `.gguf` file in a fresh temp dir (contents as given).
    fn gguf_file(tag: &str, bytes: &[u8]) -> (PathBuf, String) {
        let dir = std::env::temp_dir().join(format!(
            "artificer-desktop-runtime-{tag}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("model.gguf");
        std::fs::write(&file, bytes).unwrap();
        (dir, file.to_string_lossy().into_owned())
    }

    fn wait_for(mut cond: impl FnMut() -> bool) -> bool {
        let end = Instant::now() + Duration::from_secs(10);
        while Instant::now() < end {
            if cond() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        false
    }

    #[test]
    fn start_serves_on_a_dynamic_port_and_shutdown_joins() {
        let (events, emit) = recorder();
        let calls = Arc::new(AtomicUsize::new(0));
        let rt = Runtime::new(
            unused_addr(),
            real_bind(),
            fake_serve(Arc::default(), Arc::clone(&calls)),
            emit,
        );
        assert_eq!(rt.probe(), None, "nothing is running yet");
        let (dir, path) = gguf_file("start", b"fake");
        let found = rt.ensure(&path).unwrap();
        assert!(!found.reused && found.loaded);
        assert_eq!(found.model.as_deref(), Some("fake-model"));
        assert_ne!(found.endpoint, REUSE_ADDR);
        assert_eq!(rt.base_url(), format!("http://{}", found.endpoint));
        assert_eq!(kinds(&events), ["starting", "ready"]);
        // A second load uses the same server (no second start, no second model load).
        let again = rt.ensure(&path).unwrap();
        assert_eq!(again.endpoint, found.endpoint);
        assert!(!again.loaded);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(rt.probe().map(|f| f.endpoint), Some(found.endpoint.clone()));

        assert!(
            rt.shutdown(EXIT_JOIN),
            "the server thread joins after the signal"
        );
        assert_eq!(
            kinds(&events),
            ["starting", "ready"],
            "a requested stop is not an exit"
        );
        assert!(
            artificer_model_at(&found.endpoint).is_none(),
            "nothing answers after shutdown"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_artificer_server_on_the_reuse_address_is_reused_and_never_stopped() {
        let ext = External::start(ARTIFICER_HEALTH, MODELS);
        let (events, emit) = recorder();
        let calls = Arc::new(AtomicUsize::new(0));
        let rt = Runtime::new(
            ext.addr.clone(),
            real_bind(),
            fake_serve(Arc::default(), Arc::clone(&calls)),
            emit,
        );
        let found = rt.probe().unwrap();
        assert!(found.reused && !found.loaded);
        assert_eq!(found.endpoint, ext.addr);
        assert_eq!(found.model.as_deref(), Some("fake-model"));
        assert_eq!(rt.base_url(), format!("http://{}", ext.addr));
        let (dir, path) = gguf_file("reuse", b"fake");
        let found = rt.ensure(&path).unwrap();
        assert!(
            found.reused && !found.loaded,
            "the window loads into the reused server"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0, "no built-in server");
        assert!(rt.shutdown(EXIT_JOIN));
        assert!(ext.running(), "a reused server is never stopped");
        assert!(artificer_model_at(&ext.addr).is_some());
        assert!(kinds(&events).is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_non_artificer_server_or_one_without_a_model_is_not_reused() {
        for (health, models) in [
            (r#"{"status":"ok"}"#, MODELS),
            (r#"{"status":"ok","uptime":3}"#, MODELS),
            (ARTIFICER_HEALTH, NO_MODELS),
            ("<html>ok</html>", "<html></html>"),
        ] {
            let ext = External::start(health, models);
            let calls = Arc::new(AtomicUsize::new(0));
            let (_events, emit) = recorder();
            let rt = Runtime::new(
                ext.addr.clone(),
                real_bind(),
                fake_serve(Arc::default(), Arc::clone(&calls)),
                emit,
            );
            assert_eq!(rt.probe(), None, "{health} / {models}");
            let (dir, path) = gguf_file("not-reused", b"fake");
            let found = rt.ensure(&path).unwrap();
            assert!(!found.reused, "{health}: started its own");
            assert_ne!(found.endpoint, ext.addr);
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            assert!(rt.shutdown(EXIT_JOIN));
            assert!(ext.running());
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn a_bad_gguf_is_a_load_failure_state_5() {
        let (events, emit) = recorder();
        // The real server: bind, then the model load fails.
        let rt = Runtime::for_app(emit);
        let rt = Runtime {
            reuse_addr: unused_addr(),
            ..rt
        };
        let (dir, path) = gguf_file("bad", b"this is not a gguf file");
        let err = rt.ensure(&path).unwrap_err();
        assert!(err.starts_with(LOAD_FAILED), "{err}");
        assert_eq!(kinds(&events), ["starting"]);
        assert_eq!(rt.probe(), None);
        assert!(rt.shutdown(EXIT_JOIN));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_path_the_bridge_refuses_never_starts_a_server() {
        let calls = Arc::new(AtomicUsize::new(0));
        let (events, emit) = recorder();
        let rt = Runtime::new(
            unused_addr(),
            real_bind(),
            fake_serve(Arc::default(), Arc::clone(&calls)),
            emit,
        );
        let err = rt.ensure("relative/model.gguf").unwrap_err();
        assert!(err.starts_with("model path must be absolute"), "{err}");
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(kinds(&events).is_empty());
    }

    #[test]
    fn a_port_collision_is_retried_once_on_a_new_port() {
        let binds = Arc::new(AtomicUsize::new(0));
        let n = Arc::clone(&binds);
        let bind: Box<BindFn> = Box::new(move || {
            if n.fetch_add(1, Ordering::SeqCst) == 0 {
                Err(std::io::Error::from(std::io::ErrorKind::AddrInUse))
            } else {
                artificer_server::bind("127.0.0.1", 0)
            }
        });
        let (_events, emit) = recorder();
        let rt = Runtime::new(
            unused_addr(),
            bind,
            fake_serve(Arc::default(), Arc::default()),
            emit,
        );
        let (dir, path) = gguf_file("collision", b"fake");
        let found = rt.ensure(&path).unwrap();
        assert!(found.loaded);
        assert_eq!(binds.load(Ordering::SeqCst), 2);
        assert!(rt.shutdown(EXIT_JOIN));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn two_bind_failures_are_a_runtime_failure_state_4() {
        let binds = Arc::new(AtomicUsize::new(0));
        let n = Arc::clone(&binds);
        let held = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = held.local_addr().unwrap().port();
        // Always the same busy port: a real collision, twice.
        let bind: Box<BindFn> = Box::new(move || {
            n.fetch_add(1, Ordering::SeqCst);
            artificer_server::bind("127.0.0.1", port)
        });
        let (events, emit) = recorder();
        let rt = Runtime::new(
            unused_addr(),
            bind,
            fake_serve(Arc::default(), Arc::default()),
            emit,
        );
        let (dir, path) = gguf_file("bindfail", b"fake");
        let err = rt.ensure(&path).unwrap_err();
        assert!(err.starts_with(RUNTIME_FAILED), "{err}");
        assert!(err.contains("could not listen"), "{err}");
        assert!(
            !err.contains(&port.to_string()),
            "no port number in window text: {err}"
        );
        assert_eq!(binds.load(Ordering::SeqCst), 2, "one retry");
        assert!(kinds(&events).is_empty());
        drop(held);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_panic_before_ready_is_a_runtime_failure_state_4() {
        let (events, emit) = recorder();
        let serve: Arc<ServeFn> = Arc::new(|_l, _c, _w| panic!("forced server panic"));
        let rt = Runtime::new(unused_addr(), real_bind(), serve, emit);
        let (dir, path) = gguf_file("panic", b"fake");
        let err = rt.ensure(&path).unwrap_err();
        assert!(err.starts_with(RUNTIME_FAILED), "{err}");
        assert!(err.contains("stopped unexpectedly"), "{err}");
        assert!(err.contains("forced server panic"), "{err}");
        assert_eq!(kinds(&events), ["starting"]);
        assert!(rt.shutdown(EXIT_JOIN));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_panic_after_ready_emits_exited_and_retry_starts_again() {
        let (events, emit) = recorder();
        let crash = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let rt = Runtime::new(
            unused_addr(),
            real_bind(),
            fake_serve(Arc::clone(&crash), Arc::clone(&calls)),
            emit,
        );
        let (dir, path) = gguf_file("exit", b"fake");
        rt.ensure(&path).unwrap();
        crash.store(true, Ordering::SeqCst);
        assert!(wait_for(|| kinds(&events).contains(&"exited")));
        let exited = lock(&events).last().cloned().unwrap();
        assert_eq!(exited.kind, "exited");
        assert!(
            exited
                .error
                .as_deref()
                .unwrap_or("")
                .contains("stopped unexpectedly"),
            "{exited:?}"
        );
        assert_eq!(rt.probe(), None, "a dead server is not offered");
        // RETRY: a fresh start.
        crash.store(false, Ordering::SeqCst);
        let found = rt.ensure(&path).unwrap();
        assert!(found.loaded);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(rt.shutdown(EXIT_JOIN));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_start_that_never_answers_is_state_4_and_retry_starts_again() {
        assert_eq!(READY_LIMIT, Duration::from_secs(120));
        assert_eq!(READY_LIMIT.as_secs() / 60, 2, "the window says 2 minutes");
        let (events, emit) = recorder();
        let calls = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&calls);
        // First start: bound (connections wait in the backlog) but never answers, like a
        // hung load. Later starts answer like a healthy server.
        let serve: Arc<ServeFn> = Arc::new(move |listener, _c, wait| {
            if c.fetch_add(1, Ordering::SeqCst) == 0 {
                while !wait.is_triggered() {
                    std::thread::sleep(Duration::from_millis(10));
                }
                return Ok(());
            }
            fake_http(
                listener,
                ARTIFICER_HEALTH,
                MODELS,
                || wait.is_triggered(),
                None,
            )
        });
        let rt = Runtime::new(unused_addr(), real_bind(), serve, emit)
            .with_ready_limit(Duration::from_millis(300));
        let (dir, path) = gguf_file("hang", b"fake");
        let t0 = Instant::now();
        let err = rt.ensure(&path).unwrap_err();
        let took = t0.elapsed();
        assert!(err.starts_with(RUNTIME_FAILED), "{err}");
        assert!(err.contains("did not answer within"), "{err}");
        assert!(
            took >= Duration::from_millis(300) && took < Duration::from_secs(20),
            "{took:?}"
        );
        assert_eq!(kinds(&events), ["starting"]);
        // RETRY: the hung thread was stopped and joined; a fresh start becomes ready.
        let found = rt.ensure(&path).unwrap();
        assert!(found.loaded && !found.reused);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(kinds(&events), ["starting", "starting", "ready"]);
        assert!(rt.shutdown(EXIT_JOIN));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_server_that_ignores_shutdown_is_not_waited_on_forever() {
        let (_events, emit) = recorder();
        let release = Arc::new(AtomicBool::new(false));
        let r = Arc::clone(&release);
        let serve: Arc<ServeFn> = Arc::new(move |listener, _c, _w| {
            fake_http(
                listener,
                ARTIFICER_HEALTH,
                MODELS,
                || r.load(Ordering::SeqCst),
                None,
            )
        });
        let rt = Runtime::new(unused_addr(), real_bind(), serve, emit);
        let (dir, path) = gguf_file("stuck", b"fake");
        rt.ensure(&path).unwrap();
        let t0 = Instant::now();
        assert!(!rt.shutdown(Duration::from_millis(200)));
        assert!(t0.elapsed() < Duration::from_secs(2));
        release.store(true, Ordering::SeqCst);
        assert!(rt.shutdown(EXIT_JOIN));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn shutdown_waits_with_the_state_lock_released() {
        let (_events, emit) = recorder();
        let release = Arc::new(AtomicBool::new(false));
        let r = Arc::clone(&release);
        let serve: Arc<ServeFn> = Arc::new(move |listener, _c, _w| {
            fake_http(
                listener,
                ARTIFICER_HEALTH,
                MODELS,
                || r.load(Ordering::SeqCst),
                None,
            )
        });
        let rt = Runtime::new(unused_addr(), real_bind(), serve, emit);
        let (dir, path) = gguf_file("unlocked", b"fake");
        rt.ensure(&path).unwrap();
        std::thread::scope(|s| {
            let waiting = s.spawn(|| rt.shutdown(Duration::from_millis(1500)));
            std::thread::sleep(Duration::from_millis(200));
            // The state is free while shutdown waits: a call that only takes the state lock
            // does not block behind it. Only that call is timed: probe() also connects to the
            // reuse address, and a refused connect alone can take ~1 s on Windows.
            let t0 = Instant::now();
            let base = rt.base_url();
            let took = t0.elapsed();
            assert!(took < Duration::from_millis(1000), "{took:?}");
            assert_eq!(
                base,
                format!("http://{REUSE_ADDR}"),
                "the thread is out of the state"
            );
            assert!(rt.probe().is_none());
            release.store(true, Ordering::SeqCst);
            assert!(waiting.join().unwrap(), "the thread ends once released");
        });
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn panic_text_is_one_short_line() {
        assert_eq!(panic_text("boom"), "boom");
        assert_eq!(panic_text("first line\nsecond line\nthird"), "first line…");
        assert_eq!(panic_text("trailing  \n"), "trailing");
        let long = "x".repeat(300);
        let cut = panic_text(&long);
        assert_eq!(cut.chars().count(), PANIC_TEXT_MAX);
        assert!(cut.ends_with('…'));
        assert_eq!(
            panic_text(&"y".repeat(PANIC_TEXT_MAX)),
            "y".repeat(PANIC_TEXT_MAX)
        );
        let long_multi = format!("{}\nmore", "é".repeat(200));
        let cut = panic_text(&long_multi);
        assert_eq!(cut.chars().count(), PANIC_TEXT_MAX);
        assert!(cut.starts_with('é') && cut.ends_with('…') && !cut.contains('\n'));
        let payload: Box<dyn std::any::Any + Send> =
            Box::new(format!("bad state\n{}", "z".repeat(500)));
        let err = Outcome::from_result(Err(payload)).start_error();
        assert_eq!(
            err,
            format!("{RUNTIME_FAILED}the runtime stopped unexpectedly (bad state…)")
        );
    }

    /// The real server with a real model (skipped without `ARTIFICER_TEST_MODELS`).
    #[test]
    fn the_real_server_starts_with_a_model_and_shuts_down() {
        let Some(dir) = std::env::var_os("ARTIFICER_TEST_MODELS") else {
            eprintln!("skip: ARTIFICER_TEST_MODELS not set");
            return;
        };
        let model = PathBuf::from(dir).join("tiny-vicuna-1b.q4_k_m.gguf");
        if !model.is_file() {
            eprintln!("skip: {} missing", model.display());
            return;
        }
        let (events, emit) = recorder();
        let rt = Runtime {
            reuse_addr: unused_addr(),
            ..Runtime::for_app(emit)
        };
        let found = rt.ensure(&model.to_string_lossy()).unwrap();
        assert!(found.loaded && !found.reused);
        assert_eq!(found.model.as_deref(), Some("tiny-vicuna-1b.q4_k_m"));
        assert_eq!(kinds(&events), ["starting", "ready"]);
        assert!(rt.shutdown(EXIT_JOIN));
        assert!(artificer_model_at(&found.endpoint).is_none());
        assert_eq!(kinds(&events), ["starting", "ready"]);
    }

    // Server runtime and projector test modules in desktop/src/server/tests/.
    mod watchdog_and_keyed_notice;
    mod key_drop_and_rehandshake;
    mod watchdog_slow_peer;
    mod client_snapshot_lock;
    mod vision_projector;
    mod superseded_after_ready_limit;
}
