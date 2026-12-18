//! 0.1.2: CHANGE while starting, the watchdog and the key with the keyed-server notice.
//! New tests only; they reuse the helpers of `server::tests`.

use super::*;
use crate::server::api_key::ApiKey;
use crate::server::watchdog::{Check, Watch, WINDOW};

fn leak_key(value: &str) -> &'static ApiKey {
    Box::leak(Box::new(ApiKey::from_value(Some(value.into())).unwrap()))
}

/// A serve fn whose first call is a "load" that ignores shutdown for `load` and then ends
/// (like `Engine::load_with`, which can't be interrupted), and whose later calls are healthy.
/// Records each call's model path and whether two calls ever overlapped.
struct SlowFirst {
    serve: Arc<ServeFn>,
    paths: Arc<Mutex<Vec<String>>>,
    overlap: Arc<AtomicBool>,
    calls: Arc<AtomicUsize>,
}

fn slow_first(load: Duration, block_until_shutdown: usize) -> SlowFirst {
    let paths: Arc<Mutex<Vec<String>>> = Arc::default();
    let overlap = Arc::new(AtomicBool::new(false));
    let calls = Arc::new(AtomicUsize::new(0));
    let running = Arc::new(AtomicUsize::new(0));
    let (p, o, c) = (Arc::clone(&paths), Arc::clone(&overlap), Arc::clone(&calls));
    let serve: Arc<ServeFn> = Arc::new(move |listener, cfg: ServerConfig, wait| {
        if running.fetch_add(1, Ordering::SeqCst) > 0 {
            o.store(true, Ordering::SeqCst);
        }
        lock(&p).push(cfg.model_path.to_string_lossy().into_owned());
        let n = c.fetch_add(1, Ordering::SeqCst);
        let result = if n < block_until_shutdown {
            // Still "loading": no answers. The load runs to its end, then sees the shutdown.
            let t0 = Instant::now();
            while t0.elapsed() < load || !wait.is_triggered() {
                std::thread::sleep(Duration::from_millis(10));
            }
            drop(listener);
            Ok(())
        } else {
            fake_http(
                listener,
                ARTIFICER_HEALTH,
                MODELS,
                || wait.is_triggered(),
                None,
            )
        };
        running.fetch_sub(1, Ordering::SeqCst);
        result
    });
    SlowFirst {
        serve,
        paths,
        overlap,
        calls,
    }
}

#[test]
fn change_mid_start_supersedes_it_and_exactly_one_server_runs_the_new_file() {
    let (events, emit) = recorder();
    let f = slow_first(Duration::from_millis(400), 1);
    let rt = Runtime::new(unused_addr(), real_bind(), Arc::clone(&f.serve), emit);
    let (d1, p1) = gguf_file("midstart-first", b"fake");
    let (d2, p2) = gguf_file("midstart-second", b"fake");
    std::thread::scope(|s| {
        let first = s.spawn(|| rt.ensure(&p1));
        assert!(wait_for(|| f.calls.load(Ordering::SeqCst) == 1));
        let t0 = Instant::now();
        let found = rt.ensure(&p2).unwrap();
        // It waited for the first load to finish (no second load beside it).
        assert!(
            t0.elapsed() >= Duration::from_millis(200),
            "{:?}",
            t0.elapsed()
        );
        assert!(found.loaded && !found.reused);
        let err = first.join().unwrap().unwrap_err();
        assert!(err.starts_with(SUPERSEDED), "{err}");
    });
    assert_eq!(*lock(&f.paths), [p1.clone(), p2.clone()]);
    assert!(!f.overlap.load(Ordering::SeqCst), "two servers ran at once");
    assert_eq!(kinds(&events), ["starting", "starting", "ready"]);
    assert!(rt.probe().is_some_and(|x| !x.reused));
    assert!(rt.shutdown(EXIT_JOIN));
    let _ = std::fs::remove_dir_all(d1);
    let _ = std::fs::remove_dir_all(d2);
}

#[test]
fn quick_changes_during_start_end_on_the_last_file() {
    let (_events, emit) = recorder();
    let f = slow_first(Duration::from_millis(50), 2);
    let rt = Runtime::new(unused_addr(), real_bind(), Arc::clone(&f.serve), emit);
    let (d1, p1) = gguf_file("midstart-q1", b"fake");
    let (d2, p2) = gguf_file("midstart-q2", b"fake");
    let (d3, p3) = gguf_file("midstart-q3", b"fake");
    std::thread::scope(|s| {
        let a = s.spawn(|| rt.ensure(&p1));
        assert!(wait_for(|| f.calls.load(Ordering::SeqCst) == 1));
        let b = s.spawn(|| rt.ensure(&p2));
        assert!(wait_for(|| f.calls.load(Ordering::SeqCst) == 2));
        let found = rt.ensure(&p3).unwrap();
        assert!(found.loaded);
        for r in [a.join().unwrap(), b.join().unwrap()] {
            assert!(r.unwrap_err().starts_with(SUPERSEDED));
        }
    });
    assert_eq!(lock(&f.paths).last(), Some(&p3));
    assert!(!f.overlap.load(Ordering::SeqCst));
    assert!(rt.shutdown(EXIT_JOIN));
    for d in [d1, d2, d3] {
        let _ = std::fs::remove_dir_all(d);
    }
}

#[test]
fn a_load_that_outlasts_the_limit_is_never_doubled() {
    let (_events, emit) = recorder();
    // The first "load" outlasts the (shortened) ready limit plus the exit join (3 s).
    let f = slow_first(Duration::from_millis(4500), 1);
    let rt = Runtime::new(unused_addr(), real_bind(), Arc::clone(&f.serve), emit)
        .with_ready_limit(Duration::from_millis(300));
    let (d1, p1) = gguf_file("midstart-long1", b"fake");
    let (d2, p2) = gguf_file("midstart-long2", b"fake");
    std::thread::scope(|s| {
        let first = s.spawn(|| rt.ensure(&p1));
        assert!(wait_for(|| f.calls.load(Ordering::SeqCst) == 1));
        let err = rt.ensure(&p2).unwrap_err();
        assert!(err.starts_with(RUNTIME_FAILED), "{err}");
        assert!(first.join().unwrap().unwrap_err().starts_with(SUPERSEDED));
    });
    assert_eq!(
        f.calls.load(Ordering::SeqCst),
        1,
        "no second server beside the load"
    );
    // Once the old load has ended, RETRY starts the new file.
    assert!(wait_for(|| rt.ensure(&p2).is_ok()));
    assert_eq!(lock(&f.paths).last(), Some(&p2));
    assert!(!f.overlap.load(Ordering::SeqCst));
    assert!(rt.shutdown(EXIT_JOIN));
    let _ = std::fs::remove_dir_all(d1);
    let _ = std::fs::remove_dir_all(d2);
}

#[test]
fn watchdog_has_no_target_before_a_server_or_while_starting() {
    let (_events, emit) = recorder();
    let f = slow_first(Duration::from_millis(100), 1);
    let rt = Runtime::new(unused_addr(), real_bind(), Arc::clone(&f.serve), emit);
    assert_eq!(rt.watch_target(), None);
    let (d, p) = gguf_file("wd-starting", b"fake");
    std::thread::scope(|s| {
        let t = s.spawn(|| rt.ensure(&p));
        assert!(wait_for(|| f.calls.load(Ordering::SeqCst) == 1));
        assert_eq!(rt.watch_target(), None, "nothing is checked during a start");
        let (d2, p2) = gguf_file("wd-starting2", b"fake");
        rt.ensure(&p2).unwrap();
        let _ = t.join();
        let target = rt.watch_target().unwrap();
        assert!(!target.reused);
        assert_eq!(rt.watchdog_check(&target), Check::Ok);
        let _ = std::fs::remove_dir_all(d2);
    });
    assert!(rt.shutdown(EXIT_JOIN));
    let _ = std::fs::remove_dir_all(d);
}

impl Runtime {
    fn watchdog_check(&self, t: &WatchTarget) -> Check {
        crate::server::watchdog::check(&t.endpoint)
    }
}

#[test]
fn watchdog_a_silent_built_in_server_is_unresponsive_then_retry_starts_a_new_one() {
    let (events, emit) = recorder();
    let calls = Arc::new(AtomicUsize::new(0));
    let rt = Runtime::new(
        unused_addr(),
        real_bind(),
        fake_serve(Arc::default(), Arc::clone(&calls)),
        emit,
    );
    let (d, p) = gguf_file("wd-silent", b"fake");
    let first = rt.ensure(&p).unwrap();
    let target = rt.watch_target().unwrap();
    assert_eq!(target.endpoint, first.endpoint);
    let t0 = Instant::now();
    let mut w = Watch::new(target.serial, t0);
    assert_eq!(
        rt.watch_step(&target, &mut w, t0 + WINDOW / 2, Check::Silent),
        None
    );
    let ev = rt
        .watch_step(&target, &mut w, t0 + WINDOW, Check::Silent)
        .unwrap();
    assert_eq!(ev.kind, "unresponsive");
    assert_eq!(ev.window_s, Some(30));
    assert_eq!(ev.endpoint.as_deref(), Some(first.endpoint.as_str()));
    assert!(!ev.reused);
    // Host:port only, never credentials.
    let json = serde_json::to_string(&ev).unwrap();
    assert!(!json.contains('@') && !json.contains("http"), "{json}");
    // Given up on: no longer handed out, and the built-in thread was stopped.
    assert_eq!(rt.watch_target(), None);
    assert!(artificer_model_at(&first.endpoint).is_none());
    assert_eq!(rt.probe(), None);
    // RETRY: a fresh built-in server.
    let again = rt.ensure(&p).unwrap();
    assert!(again.loaded);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(kinds(&events), ["starting", "ready", "starting", "ready"]);
    // A verdict about the old server can't touch the new one.
    assert!(!rt.give_up_on(target.serial));
    assert!(rt.watch_target().is_some());
    assert!(rt.shutdown(EXIT_JOIN));
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn watchdog_a_reused_server_that_went_away_is_exited_and_never_restarted() {
    let (events, emit) = recorder();
    let ext = External::start(ARTIFICER_HEALTH, MODELS);
    let calls = Arc::new(AtomicUsize::new(0));
    let rt = Runtime::new(
        ext.addr.clone(),
        real_bind(),
        fake_serve(Arc::default(), Arc::clone(&calls)),
        emit,
    );
    assert!(rt.probe().unwrap().reused);
    let target = rt.watch_target().unwrap();
    assert!(target.reused);
    drop(ext); // the user's server exits
    let t0 = Instant::now();
    let mut w = Watch::new(target.serial, t0);
    let c1 = crate::server::watchdog::check(&target.endpoint);
    assert!(matches!(c1, Check::Refused(_)), "{c1:?}");
    assert_eq!(rt.watch_step(&target, &mut w, t0, c1), None);
    let c2 = crate::server::watchdog::check(&target.endpoint);
    let ev = rt.watch_step(&target, &mut w, t0, c2).unwrap();
    assert_eq!(ev.kind, "exited");
    assert!(ev.reused);
    assert!(ev.error.as_deref().is_some_and(|e| !e.is_empty()));
    assert_eq!(ev.window_s, None);
    assert_eq!(rt.watch_target(), None);
    assert_eq!(rt.base_url(), format!("http://{REUSE_ADDR}"));
    // Nothing was started on its own; the only events are the watchdog's (returned, not emitted).
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(kinds(&events).is_empty());
}

/// A server like `artificer serve --api-key KEY` (when `key` is set): `/health` open,
/// `/v1/models` 401 without the right bearer. Records every request head.
struct Keyed {
    addr: String,
    heads: Arc<Mutex<Vec<String>>>,
    health: Arc<Mutex<&'static str>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Keyed {
    fn start(key: Option<&'static str>) -> Self {
        Self::start_on("127.0.0.1:0", key)
    }

    fn start_on(addr: &str, key: Option<&'static str>) -> Self {
        let listener = TcpListener::bind(addr).unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let heads: Arc<Mutex<Vec<String>>> = Arc::default();
        let health: Arc<Mutex<&'static str>> = Arc::new(Mutex::new(ARTIFICER_HEALTH));
        let stop = Arc::new(AtomicBool::new(false));
        let (h, st, hp) = (Arc::clone(&heads), Arc::clone(&stop), Arc::clone(&health));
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
                let authed = key
                    .is_none_or(|k| head.contains(&format!("\r\nAuthorization: Bearer {k}\r\n")));
                lock(&h).push(head);
                let (status, body) = match path.as_str() {
                    "/health" => ("200 OK", *lock(&hp)),
                    "/v1/models" if authed => ("200 OK", MODELS),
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
            health,
            stop,
            handle: Some(handle),
        }
    }

    fn port(&self) -> u16 {
        self.addr.rsplit_once(':').unwrap().1.parse().unwrap()
    }

    fn heads_with_auth(&self) -> Vec<String> {
        lock(&self.heads)
            .iter()
            .filter(|h| h.to_ascii_lowercase().contains("authorization"))
            .cloned()
            .collect()
    }

    fn head_count(&self) -> usize {
        lock(&self.heads).len()
    }

    fn auth_since(&self, after: usize) -> Vec<String> {
        lock(&self.heads)
            .iter()
            .skip(after)
            .filter(|h| h.to_ascii_lowercase().contains("authorization"))
            .cloned()
            .collect()
    }

    fn set_health(&self, body: &'static str) {
        *lock(&self.health) = body;
    }
}

impl Drop for Keyed {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn keyed_runtime(addr: &str, key: Option<&'static ApiKey>) -> (Runtime, Events) {
    let (events, emit) = recorder();
    let rt = Runtime::new(
        addr,
        real_bind(),
        fake_serve(Arc::default(), Arc::default()),
        emit,
    );
    (
        match key {
            Some(k) => rt.with_key(k),
            None => rt,
        },
        events,
    )
}

#[test]
fn keyed_no_key_a_keyed_server_is_not_reused_and_the_notice_comes_once_the_own_server_is_up() {
    let ext = Keyed::start(Some("s3cret-key"));
    let (rt, events) = keyed_runtime(&ext.addr, None);
    assert_eq!(rt.probe(), None, "launch: not reused, nothing started");
    assert!(kinds(&events).is_empty());
    let (d, p) = gguf_file("key-nokey", b"fake");
    let found = rt.ensure(&p).unwrap();
    assert!(found.loaded && !found.reused);
    assert_eq!(
        found.notice,
        Some(KeyedNotice {
            kind: "needs-key",
            port: ext.port()
        })
    );
    assert_eq!(kinds(&events), ["starting", "ready"]);
    let json = serde_json::to_value(&found).unwrap();
    assert_eq!(json["notice"]["kind"], "needs-key");
    assert_eq!(json["notice"]["port"], ext.port());
    // Once only: the next ensure on the running server has none.
    assert_eq!(rt.ensure(&p).unwrap().notice, None);
    assert!(ext.heads_with_auth().is_empty());
    assert!(rt.shutdown(EXIT_JOIN));
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn keyed_wrong_key_is_key_rejected_and_the_key_is_never_in_any_text() {
    let ext = Keyed::start(Some("s3cret-key"));
    let (rt, _events) = keyed_runtime(&ext.addr, Some(leak_key("wrong-key-value")));
    assert_eq!(rt.probe(), None);
    let (d, p) = gguf_file("key-wrong", b"fake");
    let found = rt.ensure(&p).unwrap();
    let notice = found.notice.clone().unwrap();
    assert_eq!(notice.kind, "key-rejected");
    let shown = format!("{found:?} {}", serde_json::to_string(&found).unwrap());
    assert!(!shown.contains("wrong-key-value"), "{shown}");
    // The key went only to /v1/models on the keyed server, never to /health.
    let authed = ext.heads_with_auth();
    assert!(!authed.is_empty());
    assert!(authed.iter().all(|h| h.starts_with("GET /v1/models ")));
    assert!(rt.shutdown(EXIT_JOIN));
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn keyed_right_key_reuses_the_keyed_server_and_every_client_call_sends_it() {
    let ext = Keyed::start(Some("s3cret-key"));
    let (rt, _events) = keyed_runtime(&ext.addr, Some(leak_key("s3cret-key")));
    let found = rt.probe().unwrap();
    assert!(found.reused);
    assert_eq!(found.model.as_deref(), Some("fake-model"));
    assert_eq!(found.notice, None);
    let client = rt.client();
    assert!(client.has_bearer_token());
    assert!(!format!("{client:?}").contains("s3cret"));
    assert_eq!(
        client.loaded_model().unwrap().as_deref(),
        Some("fake-model")
    );
    assert!(client.health().is_ok());
    // The watchdog's checks never carry it.
    let target = rt.watch_target().unwrap();
    assert_eq!(crate::server::watchdog::check(&target.endpoint), Check::Ok);
    let heads = lock(&ext.heads).clone();
    let health_with_key = heads
        .iter()
        .filter(|h| h.starts_with("GET /health ") && h.contains("Authorization"))
        .count();
    // Only the client's own /health call above (a client call) carried it.
    assert_eq!(health_with_key, 1);
}

#[test]
fn keyed_a_key_less_server_never_sees_the_key_and_the_built_in_one_never_gets_it() {
    let ext = Keyed::start(None);
    let (rt, _events) = keyed_runtime(&ext.addr, Some(leak_key("s3cret-key")));
    assert!(rt.probe().unwrap().reused);
    assert!(!rt.client().has_bearer_token());
    assert!(ext.heads_with_auth().is_empty());
    drop(ext);
    // No reuse server: the built-in one; its client has no key either.
    let (rt, _events) = keyed_runtime(&unused_addr(), Some(leak_key("s3cret-key")));
    let (d, p) = gguf_file("key-builtin", b"fake");
    let found = rt.ensure(&p).unwrap();
    assert_eq!(found.notice, None);
    assert!(!rt.client().has_bearer_token());
    assert!(rt.shutdown(EXIT_JOIN));
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn keyed_if_the_own_server_fails_to_start_there_is_no_notice_only_the_start_failure() {
    let ext = Keyed::start(Some("s3cret-key"));
    let held = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = held.local_addr().unwrap().port();
    let (events, emit) = recorder();
    let rt = Runtime::new(
        ext.addr.clone(),
        Box::new(move || artificer_server::bind("127.0.0.1", port)),
        fake_serve(Arc::default(), Arc::default()),
        emit,
    );
    let (d, p) = gguf_file("key-startfail", b"fake");
    let err = rt.ensure(&p).unwrap_err();
    assert!(err.starts_with(RUNTIME_FAILED), "{err}");
    assert!(
        !err.contains("API key") && !err.contains(&ext.port().to_string()),
        "{err}"
    );
    assert!(kinds(&events).is_empty());
    drop(held);
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn reuse_port_is_the_detected_port() {
    let (rt, _e) = keyed_runtime("127.0.0.1:8080", None);
    assert_eq!(rt.reuse_port(), 8080);
    let (rt, _e) = keyed_runtime("127.0.0.1:41873", None);
    assert_eq!(rt.reuse_port(), 41873);
}

#[test]
fn keyed_an_unusable_env_key_is_never_sent_and_is_reported_as_key_unusable() {
    // Spaces / non-ASCII are never put in a header. The notice is
    // key-unusable, not key-rejected (the key was never sent, so the server did not reject it).
    let unusable = "a b";
    let ext = Keyed::start(Some("s3cret-key"));
    let (rt, events) = keyed_runtime(&ext.addr, Some(leak_key(unusable)));
    assert_eq!(rt.probe(), None);
    let (d, p) = gguf_file("key-unusable", b"fake");
    let found = rt.ensure(&p).unwrap();
    assert!(found.loaded && !found.reused);
    assert_eq!(
        found.notice,
        Some(KeyedNotice {
            kind: "key-unusable",
            port: ext.port()
        })
    );
    assert_eq!(kinds(&events), ["starting", "ready"]);
    assert!(
        ext.heads_with_auth().is_empty(),
        "the unusable key was never sent"
    );
    let json = serde_json::to_string(&found).unwrap();
    let shown = format!("{found:?} {json}");
    assert!(!shown.contains("key-rejected"), "{shown}");
    assert!(
        !shown.contains("didn't accept") && !shown.contains("didn’t accept"),
        "the rejected-key notice must not appear for an unusable key: {shown}"
    );
    assert!(!shown.contains(unusable), "{shown}");
    assert!(rt.shutdown(EXIT_JOIN));
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn keyed_a_401_mid_session_does_not_receive_the_key_after_the_first_refused_connect() {
    // After a keyed reuse, one refused connect drops reuse_key (before the two-refuse
    // "exited" verdict). A mid-session 401 from whatever then answers is unkeyed.
    let ext = Keyed::start(Some("s3cret-key"));
    let addr = ext.addr.clone();
    let (rt, _events) = keyed_runtime(&addr, Some(leak_key("s3cret-key")));
    assert!(rt.probe().unwrap().reused);
    assert!(rt.client().has_bearer_token());
    assert_eq!(
        rt.client().loaded_model().unwrap().as_deref(),
        Some("fake-model")
    );
    let target = rt.watch_target().unwrap();
    assert!(target.reused);
    drop(ext);

    let t0 = Instant::now();
    let mut w = Watch::new(target.serial, t0);
    let ev = rt.watch_step(
        &target,
        &mut w,
        t0,
        Check::Refused("Connection refused (os error 111)".into()),
    );
    assert_eq!(ev, None, "one refuse is not yet an exited verdict");
    assert!(
        rt.watch_target().is_some(),
        "the reused server is still the active one"
    );
    assert!(
        !rt.client().has_bearer_token(),
        "the key was dropped on the first refuse"
    );

    let again = Keyed::start_on(&addr, Some("s3cret-key"));
    let before = again.head_count();
    let err = rt.client().loaded_model().unwrap_err();
    assert!(
        matches!(
            err,
            artificer_client::ClientError::Status { status: 401, .. }
        ),
        "{err}"
    );
    assert!(
        again.auth_since(before).is_empty(),
        "the mid-session 401 must not have been sent the key: {:?}",
        again.auth_since(before)
    );
    drop(again);
}

#[test]
fn keyed_a_health_that_is_not_artificer_never_receives_the_key() {
    // /health with status ok but no Artificer `backend` object: reuse_check must not
    // send the key, even though /v1/models would 401 and look like a keyed server.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let heads: Arc<Mutex<Vec<String>>> = Arc::default();
    let stop = Arc::new(AtomicBool::new(false));
    let (h, st) = (Arc::clone(&heads), Arc::clone(&stop));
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
            lock(&h).push(head);
            let (status, body) = match path.as_str() {
                "/health" => ("200 OK", r#"{"status":"ok"}"#),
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
    let (rt, events) = keyed_runtime(&addr, Some(leak_key("s3cret-key")));
    assert_eq!(rt.probe(), None);
    let (d, p) = gguf_file("key-not-artificer", b"fake");
    let found = rt.ensure(&p).unwrap();
    assert!(found.loaded && !found.reused);
    assert_eq!(found.notice, None);
    assert!(kinds(&events).contains(&"ready"));
    let authed: Vec<_> = lock(&heads)
        .iter()
        .filter(|h| h.to_ascii_lowercase().contains("authorization"))
        .cloned()
        .collect();
    assert!(
        authed.is_empty(),
        "a non-Artificer /health must never see the key: {authed:?}"
    );
    assert!(rt.shutdown(EXIT_JOIN));
    let _ = std::fs::remove_dir_all(d);
    stop.store(true, Ordering::SeqCst);
    let _ = handle.join();
}

#[test]
fn keyed_a_stand_in_with_no_refused_connect_does_not_keep_receiving_the_key() {
    // The original keyed server is replaced in place: same listener, /health becomes
    // status-ok with no Artificer `backend`. The watchdog still sees Check::Ok, but
    // the identity change drops the key; it is not sent to the stand-in.
    let ext = Keyed::start(Some("s3cret-key"));
    let (rt, _events) = keyed_runtime(&ext.addr, Some(leak_key("s3cret-key")));
    assert!(rt.probe().unwrap().reused);
    assert!(rt.client().has_bearer_token());
    assert_eq!(
        rt.client().loaded_model().unwrap().as_deref(),
        Some("fake-model")
    );
    let target = rt.watch_target().unwrap();
    assert!(target.reused);

    // Status ok + metrics, no `backend`: watchdog Check::Ok, but not Artificer-shaped.
    ext.set_health(r#"{"status":"ok","metrics":{"requests_started":0,"requests_completed":0,"requests_failed":0,"prompt_tokens_total":0,"completion_tokens_total":0,"in_flight":0,"peak_in_flight":0}}"#);
    let check = crate::server::watchdog::check(&target.endpoint);
    assert!(
        matches!(check, Check::Ok),
        "the stand-in still looks healthy to the watchdog: {check:?}"
    );
    let t0 = Instant::now();
    let mut w = Watch::new(target.serial, t0);
    assert_eq!(rt.watch_step(&target, &mut w, t0, check), None);
    assert!(rt.watch_target().is_some(), "no refused-connect verdict");
    assert!(
        !rt.client().has_bearer_token(),
        "an identity change must drop the key"
    );

    let before = ext.head_count();
    let err = rt.client().loaded_model().unwrap_err();
    assert!(
        matches!(
            err,
            artificer_client::ClientError::Status { status: 401, .. }
        ),
        "{err}"
    );
    assert!(
        ext.auth_since(before).is_empty(),
        "the stand-in must not have been sent the key: {:?}",
        ext.auth_since(before)
    );
}

#[test]
fn keyed_refused_then_back_requires_the_reuse_handshake_before_the_key_is_sent() {
    // After a refuse drops the key, the original Artificer-shaped server coming back
    // is not enough: a watchdog Check::Ok must not restore it. Only probe/ensure
    // (the reuse handshake) may send the key again.
    let ext = Keyed::start(Some("s3cret-key"));
    let addr = ext.addr.clone();
    let (rt, _events) = keyed_runtime(&addr, Some(leak_key("s3cret-key")));
    assert!(rt.probe().unwrap().reused);
    assert!(rt.client().has_bearer_token());
    let target = rt.watch_target().unwrap();
    drop(ext);

    let t0 = Instant::now();
    let mut w = Watch::new(target.serial, t0);
    assert_eq!(
        rt.watch_step(
            &target,
            &mut w,
            t0,
            Check::Refused("Connection refused (os error 111)".into()),
        ),
        None
    );
    assert!(!rt.client().has_bearer_token());

    let back = Keyed::start_on(&addr, Some("s3cret-key"));
    let check = crate::server::watchdog::check(&target.endpoint);
    assert!(matches!(check, Check::Ok), "{check:?}");
    assert_eq!(rt.watch_step(&target, &mut w, t0, check), None);
    assert!(
        !rt.client().has_bearer_token(),
        "Check::Ok must not restore the key without a handshake"
    );
    let before = back.head_count();
    let err = rt.client().loaded_model().unwrap_err();
    assert!(
        matches!(
            err,
            artificer_client::ClientError::Status { status: 401, .. }
        ),
        "{err}"
    );
    assert!(
        back.auth_since(before).is_empty(),
        "the key must not be sent before the handshake: {:?}",
        back.auth_since(before)
    );

    assert!(rt.probe().unwrap().reused);
    assert!(rt.client().has_bearer_token());
    assert_eq!(
        rt.client().loaded_model().unwrap().as_deref(),
        Some("fake-model")
    );
    assert!(
        !back.auth_since(before).is_empty(),
        "the handshake must send the key again"
    );
    drop(back);
}

#[test]
fn two_ensures_during_a_stuck_stop_start_a_second_server_beside_the_hung_one() {
    // Probe: two ensures while a hung server is being stopped must not start
    // a second built-in server. After the fix, both callers get state 4 and peak == 1.
    let (_events, emit) = recorder();
    let release = Arc::new(AtomicBool::new(false));
    let running = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let (r, run, pk, c) = (
        Arc::clone(&release),
        Arc::clone(&running),
        Arc::clone(&peak),
        Arc::clone(&calls),
    );
    // The first server is "hung": it answers, but ignores shutdown until released.
    // Later servers are healthy and obey shutdown.
    let serve: Arc<ServeFn> = Arc::new(move |listener, _cfg: ServerConfig, wait| {
        let n = c.fetch_add(1, Ordering::SeqCst);
        let now = run.fetch_add(1, Ordering::SeqCst) + 1;
        pk.fetch_max(now, Ordering::SeqCst);
        let res = if n == 0 {
            fake_http(
                listener,
                ARTIFICER_HEALTH,
                MODELS,
                || r.load(Ordering::SeqCst),
                None,
            )
        } else {
            fake_http(
                listener,
                ARTIFICER_HEALTH,
                MODELS,
                || wait.is_triggered(),
                None,
            )
        };
        run.fetch_sub(1, Ordering::SeqCst);
        res
    });
    let rt = Runtime::new(unused_addr(), real_bind(), serve, emit);
    let (d1, p1) = gguf_file("stuck-stop-1", b"fake");
    let (d2, p2) = gguf_file("stuck-stop-2", b"fake");
    let (d3, p3) = gguf_file("stuck-stop-3", b"fake");
    rt.ensure(&p1).unwrap();
    let target = rt.watch_target().unwrap();
    // Watchdog gives up on the hung built-in server: dead, stop() waits 3 s and fails, it is put back.
    assert!(rt.give_up_on(target.serial));
    assert_eq!(
        running.load(Ordering::SeqCst),
        1,
        "hung server still running"
    );
    // Double RETRY: B enters the stuck branch (stop 3 s), C arrives 500 ms later.
    std::thread::scope(|s| {
        let b = s.spawn(|| rt.ensure(&p2));
        std::thread::sleep(Duration::from_millis(500));
        let c_res = rt.ensure(&p3);
        let b_res = b.join().unwrap();
        for (name, res) in [("B", b_res), ("C", c_res)] {
            let err = res.expect_err(&format!("{name} must not start a server"));
            assert!(err.contains("still stopping"), "{name} = {err}");
        }
    });
    assert_eq!(
        peak.load(Ordering::SeqCst),
        1,
        "a second built-in server ran beside the hung one"
    );
    release.store(true, Ordering::SeqCst);
    let _ = rt.shutdown(EXIT_JOIN);
    for d in [d1, d2, d3] {
        let _ = std::fs::remove_dir_all(d);
    }
}

#[test]
fn an_exit_during_start_stops_the_thread_and_does_not_hang() {
    // App exit while ensure is still waiting for ready: shutdown joins the
    // start thread, ensure returns state 4, and nothing is left running.
    let (events, emit) = recorder();
    let calls = Arc::new(AtomicUsize::new(0));
    let running = Arc::new(AtomicUsize::new(0));
    let c = Arc::clone(&calls);
    let run = Arc::clone(&running);
    let serve: Arc<ServeFn> = Arc::new(move |listener, _cfg: ServerConfig, wait| {
        c.fetch_add(1, Ordering::SeqCst);
        run.fetch_add(1, Ordering::SeqCst);
        while !wait.is_triggered() {
            std::thread::sleep(Duration::from_millis(10));
        }
        drop(listener);
        run.fetch_sub(1, Ordering::SeqCst);
        Ok(())
    });
    let rt = Runtime::new(unused_addr(), real_bind(), serve, emit)
        .with_ready_limit(Duration::from_secs(30));
    let (d, p) = gguf_file("exit-during-start", b"fake");
    std::thread::scope(|s| {
        let starting = s.spawn(|| rt.ensure(&p));
        assert!(wait_for(|| calls.load(Ordering::SeqCst) >= 1));
        // The thread is in state; exit now, before it answers.
        assert!(rt.shutdown(EXIT_JOIN), "the start thread must end on exit");
        let err = starting.join().unwrap().unwrap_err();
        assert!(err.starts_with(RUNTIME_FAILED), "{err}");
        assert!(
            err.contains("stopped") || err.contains("still stopping"),
            "{err}"
        );
    });
    assert_eq!(running.load(Ordering::SeqCst), 0);
    assert!(kinds(&events).contains(&"starting"));
    assert!(!kinds(&events).contains(&"ready"));
    // A later ensure can start a fresh server (the old thread was not dropped in a wedged way).
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn ensure_during_shutdown_never_starts_a_second_server() {
    // Shutdown used to take the thread out and only then set `stopping`, so a
    // concurrent ensure could see Active::None and start a second server. The first
    // server ignores shutdown until `release`, so shutdown stays in join and the
    // race window is observable. Hammers loop ensure for the whole join. A
    // test-only pause (set_shutdown_gap) is armed around shutdown: on a two-lock
    // revert it sits in the gap and this test fails every time; here it runs
    // after the flag and the test passes.
    struct ClearGap;
    impl Drop for ClearGap {
        fn drop(&mut self) {
            crate::server::set_shutdown_gap(None);
        }
    }
    let _clear_gap = ClearGap;
    let (_events, emit) = recorder();
    let release = Arc::new(AtomicBool::new(false));
    let running = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let (r, run, pk, c) = (
        Arc::clone(&release),
        Arc::clone(&running),
        Arc::clone(&peak),
        Arc::clone(&calls),
    );
    let serve: Arc<ServeFn> = Arc::new(move |listener, _cfg: ServerConfig, wait| {
        let n = c.fetch_add(1, Ordering::SeqCst);
        let now = run.fetch_add(1, Ordering::SeqCst) + 1;
        pk.fetch_max(now, Ordering::SeqCst);
        let res = if n == 0 {
            fake_http(
                listener,
                ARTIFICER_HEALTH,
                MODELS,
                || r.load(Ordering::SeqCst),
                None,
            )
        } else {
            fake_http(
                listener,
                ARTIFICER_HEALTH,
                MODELS,
                || wait.is_triggered(),
                None,
            )
        };
        run.fetch_sub(1, Ordering::SeqCst);
        res
    });
    let rt = Runtime::new(unused_addr(), real_bind(), serve, emit);
    let (d1, p1) = gguf_file("shutdown-race-a", b"fake");
    let (d2, p2) = gguf_file("shutdown-race-b", b"fake");
    rt.ensure(&p1).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(running.load(Ordering::SeqCst), 1);

    let stop_hammer = AtomicBool::new(false);
    let started_after = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let hammers: Vec<_> = (0..8)
            .map(|_| {
                s.spawn(|| {
                    while !stop_hammer.load(Ordering::SeqCst) {
                        match rt.ensure(&p2) {
                            Ok(found) if found.loaded => {
                                started_after.fetch_add(1, Ordering::SeqCst);
                            }
                            _ => {}
                        }
                    }
                })
            })
            .collect();
        // Let the hammers start calling ensure, then exit. A 2 s test-only
        // pause in shutdown makes a two-lock take/flag gap fail every time; on
        // this commit the pause is after the flag, so the test still passes.
        std::thread::sleep(Duration::from_millis(20));
        crate::server::set_shutdown_gap(Some(Duration::from_secs(2)));
        let sh = s.spawn(|| rt.shutdown(Duration::from_secs(3)));
        // Stay in t.stop (hung server) long enough for hammers to contend.
        std::thread::sleep(Duration::from_millis(300));
        let calls_during = calls.load(Ordering::SeqCst);
        let peak_during = peak.load(Ordering::SeqCst);
        let slipped = started_after.load(Ordering::SeqCst);
        stop_hammer.store(true, Ordering::SeqCst);
        for h in hammers {
            let _ = h.join();
        }
        release.store(true, Ordering::SeqCst);
        let _ = sh.join();
        assert_eq!(
            calls_during, 1,
            "a server started after shutdown began (calls={calls_during}, slipped={slipped})"
        );
        assert_eq!(
            peak_during, 1,
            "a second built-in server ran beside the one being shut down (peak={peak_during})"
        );
        assert_eq!(slipped, 0, "ensure started a new server during shutdown");
    });
    assert_eq!(peak.load(Ordering::SeqCst), 1);
    release.store(true, Ordering::SeqCst);
    let _ = rt.shutdown(EXIT_JOIN);
    for d in [d1, d2] {
        let _ = std::fs::remove_dir_all(d);
    }
}

#[test]
fn reap_of_a_hung_start_does_not_start_a_second_server() {
    // A start that never answers is reaped on the ready-limit. If the thread
    // ignores shutdown, reap used to drop it and a later ensure started a second
    // server beside the hung one. Peak must stay 1.
    let (_events, emit) = recorder();
    let release = Arc::new(AtomicBool::new(false));
    let running = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let (r, run, pk, c) = (
        Arc::clone(&release),
        Arc::clone(&running),
        Arc::clone(&peak),
        Arc::clone(&calls),
    );
    let serve: Arc<ServeFn> = Arc::new(move |listener, _cfg: ServerConfig, wait| {
        let n = c.fetch_add(1, Ordering::SeqCst);
        let now = run.fetch_add(1, Ordering::SeqCst) + 1;
        pk.fetch_max(now, Ordering::SeqCst);
        let res = if n == 0 {
            // Bound but never answers, and ignores shutdown until `release`.
            while !r.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(10));
            }
            drop(listener);
            Ok(())
        } else {
            fake_http(
                listener,
                ARTIFICER_HEALTH,
                MODELS,
                || wait.is_triggered(),
                None,
            )
        };
        run.fetch_sub(1, Ordering::SeqCst);
        res
    });
    let rt = Runtime::new(unused_addr(), real_bind(), serve, emit)
        .with_ready_limit(Duration::from_millis(200));
    let (d1, p1) = gguf_file("n2-a", b"fake");
    let (d2, p2) = gguf_file("n2-b", b"fake");
    let err = rt.ensure(&p1).unwrap_err();
    assert!(err.contains("did not answer within"), "{err}");
    assert_eq!(
        running.load(Ordering::SeqCst),
        1,
        "the hung start must still be running after reap"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let err2 = rt
        .ensure(&p2)
        .expect_err("a second ensure must not start a server beside the hung one");
    assert!(err2.contains("still stopping"), "{err2}");
    assert_eq!(
        peak.load(Ordering::SeqCst),
        1,
        "a second built-in server ran beside the hung start"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    release.store(true, Ordering::SeqCst);
    let _ = rt.shutdown(EXIT_JOIN);
    for d in [d1, d2] {
        let _ = std::fs::remove_dir_all(d);
    }
}

#[test]
fn keyed_a_transient_failed_check_is_restored_by_ensure_after_a_new_handshake() {
    // A Silent check drops the key; a later Check::Ok does not put it back.
    // The next ensure must re-run the reuse handshake and only then send the key.
    let ext = Keyed::start(Some("s3cret-key"));
    let (rt, _events) = keyed_runtime(&ext.addr, Some(leak_key("s3cret-key")));
    assert!(rt.probe().unwrap().reused);
    assert!(rt.client().has_bearer_token());
    let target = rt.watch_target().unwrap();
    let t0 = Instant::now();
    let mut w = Watch::new(target.serial, t0);
    assert_eq!(rt.watch_step(&target, &mut w, t0, Check::Silent), None);
    let ok = crate::server::watchdog::check(&target.endpoint);
    assert!(matches!(ok, Check::Ok), "{ok:?}");
    assert_eq!(rt.watch_step(&target, &mut w, t0, ok), None);
    assert!(
        !rt.client().has_bearer_token(),
        "a later ok check must not restore the key"
    );

    let before = ext.head_count();
    let err = rt.client().loaded_model().unwrap_err();
    assert!(
        matches!(
            err,
            artificer_client::ClientError::Status { status: 401, .. }
        ),
        "{err}"
    );
    assert!(
        ext.auth_since(before).is_empty(),
        "no key must be sent before the handshake: {:?}",
        ext.auth_since(before)
    );

    let (d, p) = gguf_file("na-recover", b"fake");
    let found = rt.ensure(&p).unwrap();
    assert!(found.reused && !found.loaded);
    assert!(
        rt.client().has_bearer_token(),
        "ensure must restore the key after a new handshake"
    );
    assert_eq!(
        rt.client().loaded_model().unwrap().as_deref(),
        Some("fake-model")
    );
    assert!(
        !ext.auth_since(before).is_empty(),
        "the handshake must send the key"
    );
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn keyed_ensure_does_not_restore_the_key_if_the_rehandshake_fails() {
    // After the drop, /health is no longer Artificer-shaped: reuse_check fails,
    // reuse_key stays false, and the key is never sent.
    let ext = Keyed::start(Some("s3cret-key"));
    let (rt, _events) = keyed_runtime(&ext.addr, Some(leak_key("s3cret-key")));
    assert!(rt.probe().unwrap().reused);
    assert!(rt.client().has_bearer_token());
    let target = rt.watch_target().unwrap();
    let t0 = Instant::now();
    let mut w = Watch::new(target.serial, t0);
    assert_eq!(rt.watch_step(&target, &mut w, t0, Check::Silent), None);
    assert!(!rt.client().has_bearer_token());

    ext.set_health(r#"{"status":"ok","metrics":{"requests_started":0,"requests_completed":0,"requests_failed":0,"prompt_tokens_total":0,"completion_tokens_total":0,"in_flight":0,"peak_in_flight":0}}"#);
    let before = ext.head_count();
    let (d, p) = gguf_file("na-fail", b"fake");
    let found = rt.ensure(&p).unwrap();
    assert!(
        found.reused,
        "a failed handshake still leaves the reused server"
    );
    assert!(
        !rt.client().has_bearer_token(),
        "a failed handshake must not restore the key"
    );
    assert!(
        ext.auth_since(before).is_empty(),
        "the key must not be sent when the handshake fails: {:?}",
        ext.auth_since(before)
    );
    let err = rt.client().loaded_model().unwrap_err();
    assert!(
        matches!(
            err,
            artificer_client::ClientError::Status { status: 401, .. }
        ),
        "{err}"
    );
    assert!(ext.auth_since(before).is_empty());
    let _ = std::fs::remove_dir_all(d);
}

// ---- 0.1.4: the key is sent only after the opt-in (ARTIFICER_DESKTOP_TRUST_REUSE_KEY) ----
// Tests that use `keyed_runtime` / `with_key` run with the opt-in on, so they pin the behaviour
// that is unchanged once it is on. The tests below pin the default (opt-in off).

fn untrusted_runtime(addr: &str, key: &'static ApiKey) -> (Runtime, Events) {
    let (events, emit) = recorder();
    let rt = Runtime::new(
        addr,
        real_bind(),
        fake_serve(Arc::default(), Arc::default()),
        emit,
    )
    .with_untrusted_key(key);
    (rt, events)
}

fn not_trusted(port: u16) -> Option<KeyedNotice> {
    Some(KeyedNotice {
        kind: "key-not-trusted",
        port,
    })
}

#[test]
fn key_opt_in_default_probe_and_retry_never_send_the_key_to_a_keyed_server() {
    let ext = Keyed::start(Some("s3cret-key"));
    let (rt, events) = untrusted_runtime(&ext.addr, leak_key("s3cret-key"));
    assert_eq!(rt.probe(), None, "launch: not reused, nothing started");
    // RETRY is another probe.
    assert_eq!(rt.probe(), None, "retry: still not reused");
    assert!(ext.head_count() >= 4, "both probes asked, unkeyed");
    assert!(
        ext.heads_with_auth().is_empty(),
        "no Authorization header on the wire: {:?}",
        ext.heads_with_auth()
    );
    {
        let st = lock(&rt.state);
        assert!(!st.reuse_key && matches!(st.active, Active::None));
        assert_eq!(st.keyed, not_trusted(ext.port()));
    }
    assert!(!rt.client().has_bearer_token());
    assert!(kinds(&events).is_empty());

    // The window then starts its own server and shows the notice, once.
    let (d, p) = gguf_file("optin-probe", b"fake");
    let found = rt.ensure(&p).unwrap();
    assert!(found.loaded && !found.reused);
    assert_eq!(found.notice, not_trusted(ext.port()));
    let json = serde_json::to_value(&found).unwrap();
    assert_eq!(json["notice"]["kind"], "key-not-trusted");
    assert_eq!(json["notice"]["port"], ext.port());
    let shown = format!("{found:?} {json}");
    assert!(!shown.contains("s3cret-key"), "{shown}");
    assert_eq!(rt.ensure(&p).unwrap().notice, None, "once only");
    assert!(ext.heads_with_auth().is_empty());
    assert!(
        !rt.client().has_bearer_token(),
        "the built-in server never gets it"
    );
    assert!(rt.shutdown(EXIT_JOIN));
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn key_opt_in_default_never_sends_any_kind_of_key_not_a_wrong_one_and_not_an_unusable_one() {
    for (name, value) in [
        ("right", "s3cret-key"),
        ("wrong", "wrong-key-value"),
        ("unusable", "a b"),
    ] {
        let ext = Keyed::start(Some("s3cret-key"));
        let (rt, _events) = untrusted_runtime(&ext.addr, leak_key(value));
        assert_eq!(rt.probe(), None, "{name}");
        let (d, p) = gguf_file("optin-kinds", b"fake");
        let found = rt.ensure(&p).unwrap();
        assert_eq!(
            found.notice,
            not_trusted(ext.port()),
            "{name}: neither key-rejected nor key-unusable"
        );
        assert!(ext.heads_with_auth().is_empty(), "{name}");
        let shown = format!("{found:?} {}", serde_json::to_string(&found).unwrap());
        assert!(!shown.contains(value), "{name}: {shown}");
        assert!(rt.shutdown(EXIT_JOIN));
        let _ = std::fs::remove_dir_all(d);
    }
}

#[test]
fn key_opt_in_default_ensure_on_an_active_reused_server_does_not_rehandshake_with_the_key() {
    // A reused server whose key was dropped goes through `rehandshake_reused` on the next
    // ensure; with the opt-in off that handshake must not send the key either.
    let ext = Keyed::start(Some("s3cret-key"));
    let (rt, _events) = untrusted_runtime(&ext.addr, leak_key("s3cret-key"));
    {
        let mut st = lock(&rt.state);
        st.active = Active::Reused(ext.addr.clone());
        st.reuse_key = false;
        st.serial = 1;
    }
    let (d, p) = gguf_file("optin-rehandshake", b"fake");
    let found = rt.ensure(&p).unwrap();
    assert!(found.reused && !found.loaded);
    assert_eq!(found.model, None);
    assert!(ext.head_count() >= 2, "the handshake ran");
    assert!(ext.heads_with_auth().is_empty());
    {
        let st = lock(&rt.state);
        assert!(!st.reuse_key);
        assert_eq!(st.keyed, not_trusted(ext.port()));
    }
    assert!(!rt.client().has_bearer_token());
    // Calling it again, and through the client, still sends nothing.
    let again = rt.rehandshake_reused(&ext.addr);
    assert!(again.reused && again.model.is_none());
    let _ = rt.client().loaded_model();
    assert!(ext.heads_with_auth().is_empty());
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn key_opt_in_default_client_never_attaches_the_key_even_if_reuse_key_were_set() {
    // Defence in depth: `client()` asks the opt-in itself, not only the handshake.
    let ext = Keyed::start(Some("s3cret-key"));
    let (rt, _events) = untrusted_runtime(&ext.addr, leak_key("s3cret-key"));
    {
        let mut st = lock(&rt.state);
        st.active = Active::Reused(ext.addr.clone());
        st.reuse_key = true;
        st.serial = 1;
    }
    let client = rt.client();
    assert!(!client.has_bearer_token());
    let err = client.loaded_model().unwrap_err();
    assert!(
        matches!(
            err,
            artificer_client::ClientError::Status { status: 401, .. }
        ),
        "{err}"
    );
    assert!(ext.heads_with_auth().is_empty());
}

#[test]
fn key_opt_in_default_still_reuses_a_server_that_needs_no_key_and_sends_it_nothing() {
    let ext = Keyed::start(None);
    let (rt, _events) = untrusted_runtime(&ext.addr, leak_key("s3cret-key"));
    let found = rt.probe().unwrap();
    assert!(found.reused && found.notice.is_none());
    assert_eq!(found.model.as_deref(), Some("fake-model"));
    assert!(!rt.client().has_bearer_token());
    assert!(ext.heads_with_auth().is_empty());
}

#[test]
fn key_opt_in_default_without_a_key_a_keyed_server_is_still_needs_key() {
    // No key set at all: the notice is the existing "needs-key", not "key-not-trusted".
    let ext = Keyed::start(Some("s3cret-key"));
    let (rt, _events) = keyed_runtime(&ext.addr, None);
    assert_eq!(rt.probe(), None);
    assert_eq!(
        lock(&rt.state).keyed,
        Some(KeyedNotice {
            kind: "needs-key",
            port: ext.port()
        })
    );
    assert!(ext.heads_with_auth().is_empty());
}

#[test]
fn key_opt_in_enabled_sends_the_key_on_the_reuse_check_and_on_the_rehandshake() {
    let ext = Keyed::start(Some("s3cret-key"));
    let (rt, _events) = keyed_runtime(&ext.addr, Some(leak_key("s3cret-key")));
    let found = rt.probe().unwrap();
    assert!(found.reused);
    assert_eq!(found.model.as_deref(), Some("fake-model"));
    let authed = ext.heads_with_auth();
    assert!(!authed.is_empty());
    assert!(
        authed.iter().all(|h| h.starts_with("GET /v1/models ")),
        "the key goes only to /v1/models, after the unkeyed 401: {authed:?}"
    );
    assert!(rt.client().has_bearer_token());

    // The key was dropped (a connect error, a failed watchdog tick): ensure re-handshakes and
    // sends it again.
    rt.drop_reuse_key();
    assert!(!rt.client().has_bearer_token());
    let before = ext.head_count();
    let (d, p) = gguf_file("optin-enabled", b"fake");
    let found = rt.ensure(&p).unwrap();
    assert!(found.reused && !found.loaded);
    assert_eq!(found.model.as_deref(), Some("fake-model"));
    let again = ext.auth_since(before);
    assert!(!again.is_empty(), "the opted-in handshake sends the key");
    assert!(again.iter().all(|h| h.starts_with("GET /v1/models ")));
    assert!(rt.client().has_bearer_token());
    let _ = std::fs::remove_dir_all(d);
}
