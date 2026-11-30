//! 0.1.2: the key is dropped on a client connect error, the unkeyed 401
//! check is repeated on every watchdog tick, and the key comes back only after a fresh
//! handshake. New tests only; they reuse the helpers of `server::tests`.

use super::*;
use crate::server::api_key::ApiKey;
use crate::server::watchdog::{Check, Watch};

const KEY: &str = "f1-s3cret-key";

fn leak_key(value: &str) -> &'static ApiKey {
    Box::leak(Box::new(ApiKey::from_value(Some(value.into())).unwrap()))
}

/// How the mock answers `/v1/models`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Models {
    /// Like `artificer serve --api-key KEY`: 401 without the bearer.
    Keyed,
    /// No key needed (a key-less server, or an impostor that does not ask for one).
    Open,
    /// Keyed, but a request that has the key waits `SLOW` before it is answered.
    SlowWithKey,
}

const SLOW: Duration = Duration::from_millis(900);

/// A loopback server with an Artificer-shaped `/health`. Records every request head.
struct Mock {
    addr: String,
    heads: Arc<Mutex<Vec<String>>>,
    mode: Arc<Mutex<Models>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Mock {
    fn start(mode: Models) -> Self {
        Self::start_on("127.0.0.1:0", mode)
    }

    fn start_on(addr: &str, mode: Models) -> Self {
        let listener = TcpListener::bind(addr).unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let heads: Arc<Mutex<Vec<String>>> = Arc::default();
        let mode = Arc::new(Mutex::new(mode));
        let stop = Arc::new(AtomicBool::new(false));
        let (h, m, st) = (Arc::clone(&heads), Arc::clone(&mode), Arc::clone(&stop));
        let handle = std::thread::spawn(move || {
            while !st.load(Ordering::SeqCst) {
                let Ok((mut s, _)) = listener.accept() else {
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                };
                let _ = s.set_nonblocking(false);
                let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut chunk = [0u8; 1024];
                while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    match s.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                    }
                }
                let head = String::from_utf8_lossy(&buf).into_owned();
                let path = head.split_whitespace().nth(1).unwrap_or("").to_string();
                let has_key = head.contains(&format!("\r\nAuthorization: Bearer {KEY}\r\n"));
                let mode = *lock(&m);
                lock(&h).push(head);
                if path == "/v1/models" && mode == Models::SlowWithKey && has_key {
                    std::thread::sleep(SLOW);
                }
                let (status, body) = match path.as_str() {
                    "/health" => ("200 OK", ARTIFICER_HEALTH),
                    "/v1/models" if mode == Models::Open || has_key => ("200 OK", MODELS),
                    "/v1/models" => (
                        "401 Unauthorized",
                        r#"{"error":"missing or invalid API key"}"#,
                    ),
                    _ => ("404 Not Found", "{}"),
                };
                let _ = write!(
                    s,
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        Self {
            addr,
            heads,
            mode,
            stop,
            handle: Some(handle),
        }
    }

    fn set_mode(&self, mode: Models) {
        *lock(&self.mode) = mode;
    }

    fn head_count(&self) -> usize {
        lock(&self.heads).len()
    }

    fn keyed_since(&self, after: usize) -> usize {
        lock(&self.heads)
            .iter()
            .skip(after)
            .filter(|h| h.to_ascii_lowercase().contains("authorization"))
            .count()
    }

    /// Requests since `after` for `/v1/models` that carried no key.
    fn unkeyed_models_since(&self, after: usize) -> usize {
        lock(&self.heads)
            .iter()
            .skip(after)
            .filter(|h| {
                h.starts_with("GET /v1/models") && !h.to_ascii_lowercase().contains("authorization")
            })
            .count()
    }
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn runtime(addr: &str) -> Runtime {
    let (_events, emit) = recorder();
    Runtime::new(
        addr,
        real_bind(),
        fake_serve(Arc::default(), Arc::default()),
        emit,
    )
    .with_key(leak_key(KEY))
}

/// A runtime that reused a keyed mock and sends the key.
fn armed(mock: &Mock) -> (Runtime, crate::server::WatchTarget) {
    let rt = runtime(&mock.addr);
    assert!(rt.probe().unwrap().reused);
    assert!(rt.client().has_bearer_token(), "the handshake arms the key");
    let target = rt.watch_target().unwrap();
    (rt, target)
}

fn is_io(err: &artificer_client::ClientError) -> bool {
    matches!(err, artificer_client::ClientError::Io(_))
}

#[test]
fn f1_a_client_connect_error_drops_the_key_before_any_watchdog_tick() {
    let mock = Mock::start(Models::Keyed);
    let addr = mock.addr.clone();
    let (rt, _target) = armed(&mock);
    drop(mock); // the server is gone; no watchdog step runs in this test

    let err = rt.client().loaded_model().unwrap_err();
    assert!(is_io(&err), "a refused connect is an Io error: {err}");
    assert!(
        !rt.client().has_bearer_token(),
        "a connect error must disarm the key at once"
    );

    // Something else binds the port: the next call is unkeyed.
    let squatter = Mock::start_on(&addr, Models::Keyed);
    let before = squatter.head_count();
    let err = rt.client().loaded_model().unwrap_err();
    assert!(
        matches!(
            err,
            artificer_client::ClientError::Status { status: 401, .. }
        ),
        "{err}"
    );
    assert_eq!(
        squatter.keyed_since(before),
        0,
        "no key may reach whatever answers after a connect error"
    );
}

#[test]
fn f1_a_stale_client_error_does_not_disarm_a_newer_server_key() {
    // A client made for server #1 fails after server #2 was handshaken: serial differs.
    let first = Mock::start(Models::Keyed);
    let addr = first.addr.clone();
    let (rt, _t) = armed(&first);
    let stale = rt.client(); // carries the hook for serial N
    drop(first);
    // New server on the same address, found by a fresh probe: a new serial, key armed.
    assert!(rt.give_up_on(rt.watch_target().unwrap().serial));
    let second = Mock::start_on(&addr, Models::Keyed);
    assert!(rt.probe().unwrap().reused);
    assert!(rt.client().has_bearer_token());
    // The old client's connection error fires its hook now, for the old serial.
    drop(second);
    let _ = stale.loaded_model();
    let st = lock(&rt.state);
    assert!(
        st.reuse_key,
        "an error on a client from an older server must not disarm the newer key"
    );
}

#[test]
fn f1_the_key_comes_back_only_after_a_fresh_unkeyed_401_check() {
    let mock = Mock::start(Models::Keyed);
    let addr = mock.addr.clone();
    let (rt, _t) = armed(&mock);
    drop(mock);
    assert!(is_io(&rt.client().loaded_model().unwrap_err()));
    assert!(!rt.client().has_bearer_token());

    let (d, p) = gguf_file("f1-rearm", b"fake");

    // 1. An impostor with the Artificer shape that does NOT ask for a key (no 401): ensure
    //    runs the handshake, sees no 401, and never sends or re-arms the key.
    let impostor = Mock::start_on(&addr, Models::Open);
    let found = rt.ensure(&p).unwrap();
    assert!(found.reused && !found.loaded);
    assert!(
        !rt.client().has_bearer_token(),
        "no 401 on the unkeyed check: the key stays off"
    );
    assert_eq!(impostor.keyed_since(0), 0, "the key was never sent to it");
    drop(impostor);

    // 2. The real keyed server is back: only now does ensure re-arm it, and the unkeyed
    //    check came first.
    let real = Mock::start_on(&addr, Models::Keyed);
    let found = rt.ensure(&p).unwrap();
    assert!(found.reused && !found.loaded);
    assert!(
        rt.client().has_bearer_token(),
        "a fresh 401 check re-arms the key"
    );
    let heads = lock(&real.heads).clone();
    let first_models = heads
        .iter()
        .position(|h| h.starts_with("GET /v1/models"))
        .unwrap();
    assert!(
        !heads[first_models]
            .to_ascii_lowercase()
            .contains("authorization"),
        "the first /v1/models request of the handshake is unkeyed: {:?}",
        heads[first_models]
    );
    assert!(real.keyed_since(0) > 0, "and the key follows the 401");
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn f1_every_watchdog_tick_repeats_the_unkeyed_401_check() {
    let mock = Mock::start(Models::Keyed);
    let (rt, target) = armed(&mock);
    let t0 = Instant::now();
    let mut w = Watch::new(target.serial, t0);

    // Healthy keyed server: each tick makes one more unkeyed /v1/models request, and the
    // key stays armed.
    for i in 1..=3 {
        let before = mock.head_count();
        let check = crate::server::watchdog::check(&target.endpoint);
        assert!(matches!(check, Check::Ok), "{check:?}");
        assert_eq!(rt.watch_step(&target, &mut w, t0, check), None);
        assert!(
            mock.unkeyed_models_since(before) >= 1,
            "tick {i}: the unkeyed /v1/models check was not repeated"
        );
        assert_eq!(
            mock.keyed_since(before),
            0,
            "tick {i}: ticks never send the key"
        );
        assert!(rt.client().has_bearer_token(), "tick {i}: key stays armed");
    }

    // The server stops asking for a key (Artificer-shaped /health, no 401): the next tick
    // disarms the key even though the watchdog check itself is still Ok.
    mock.set_mode(Models::Open);
    let check = crate::server::watchdog::check(&target.endpoint);
    assert!(matches!(check, Check::Ok), "{check:?}");
    assert_eq!(rt.watch_step(&target, &mut w, t0, check), None);
    assert!(
        !rt.client().has_bearer_token(),
        "no 401 on the tick's unkeyed check: the key is dropped"
    );
    let before = mock.head_count();
    assert!(rt.client().loaded_model().is_ok());
    assert_eq!(
        mock.keyed_since(before),
        0,
        "and no later call carries the key"
    );

    // A later tick that sees 401 again does not restore it: only a handshake does.
    mock.set_mode(Models::Keyed);
    let check = crate::server::watchdog::check(&target.endpoint);
    assert_eq!(rt.watch_step(&target, &mut w, t0, check), None);
    assert!(
        !rt.client().has_bearer_token(),
        "a tick never re-arms the key"
    );
}

#[test]
fn f1_a_slow_reply_that_times_out_does_not_drop_the_key() {
    // Only a connect error or a broken connection disarms the key; a reply that is merely
    // slow (a long generation) must not, or every slow turn would end in a 401.
    // Arm against a prompt keyed server, then turn slow: the handshake in `armed` runs under
    // the app's 1 s probe timeout, which a `SLOW` keyed reply can miss on a slow macOS runner.
    let mock = Mock::start(Models::Keyed);
    let (rt, _t) = armed(&mock);
    mock.set_mode(Models::SlowWithKey);
    let mut c = rt.client();
    c.set_timeout(Duration::from_millis(300));
    let err = c.loaded_model().unwrap_err();
    assert!(is_io(&err), "the slow reply times out: {err}");
    assert!(
        rt.client().has_bearer_token(),
        "a read timeout is not a connect error"
    );
}
