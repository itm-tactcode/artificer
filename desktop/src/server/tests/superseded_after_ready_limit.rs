//! A start that passes its ready limit and is then replaced by a newer `ensure` while it
//! stops its thread returns the superseded error, not the timeout. New tests only; they reuse
//! the helpers of `server::tests`.

use super::*;

/// A serve fn whose first call is a "load" that ignores shutdown until the test opens the
/// gate (like `Engine::load_with`, which can't be interrupted), and whose later calls are
/// healthy. `entered` counts the calls that began.
struct GatedLoad {
    serve: Arc<ServeFn>,
    entered: Arc<AtomicUsize>,
    open: Arc<(Mutex<bool>, Condvar)>,
}

fn gated_load() -> GatedLoad {
    let entered = Arc::new(AtomicUsize::new(0));
    let open: Arc<(Mutex<bool>, Condvar)> = Arc::default();
    let (e, o) = (Arc::clone(&entered), Arc::clone(&open));
    let serve: Arc<ServeFn> = Arc::new(move |listener, _cfg: ServerConfig, wait| {
        let n = e.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            let mut released = lock(&o.0);
            while !*released {
                released = o.1.wait(released).unwrap_or_else(|p| p.into_inner());
            }
            drop(listener);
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
    GatedLoad {
        serve,
        entered,
        open,
    }
}

impl GatedLoad {
    fn release(&self) {
        *lock(&self.open.0) = true;
        self.open.1.notify_all();
    }
}

fn stopping(rt: &Runtime) -> bool {
    lock(&rt.state).stopping
}

fn ticket(rt: &Runtime) -> u64 {
    lock(&rt.state).ticket
}

#[test]
fn a_start_past_its_ready_limit_returns_superseded_when_replaced_while_stopping() {
    let (_events, emit) = recorder();
    let g = gated_load();
    let rt = Runtime::new(unused_addr(), real_bind(), Arc::clone(&g.serve), emit)
        .with_ready_limit(Duration::from_millis(300));
    let (d1, p1) = gguf_file("superseded-after-limit-first", b"fake");
    let (d2, p2) = gguf_file("superseded-after-limit-second", b"fake");
    std::thread::scope(|s| {
        let first = s.spawn(|| rt.ensure(&p1));
        assert!(wait_for(|| g.entered.load(Ordering::SeqCst) == 1));
        // The ready limit passes while the load is held, so the start gives up and stops
        // its thread: `stopping` is set while it waits for the held thread.
        assert!(wait_for(|| stopping(&rt)), "the start never began stopping");
        let before = ticket(&rt);
        // The newer call bumps the ticket before it waits for the start to end.
        let second = s.spawn(|| rt.ensure(&p2));
        assert!(
            wait_for(|| ticket(&rt) != before),
            "the newer call never began"
        );
        assert!(
            stopping(&rt),
            "the first start left the stop before it was replaced"
        );
        // Let the held load end, so the stop finishes and the first call returns.
        g.release();
        let err = first.join().unwrap().unwrap_err();
        assert!(err.starts_with(SUPERSEDED), "{err}");
        let _ = second.join().unwrap();
    });
    assert!(rt.shutdown(EXIT_JOIN));
    let _ = std::fs::remove_dir_all(d1);
    let _ = std::fs::remove_dir_all(d2);
}

#[test]
fn a_start_past_its_ready_limit_still_returns_the_timeout_when_not_replaced() {
    let (_events, emit) = recorder();
    let g = gated_load();
    let rt = Runtime::new(unused_addr(), real_bind(), Arc::clone(&g.serve), emit)
        .with_ready_limit(Duration::from_millis(300));
    let (dir, path) = gguf_file("timeout-after-limit", b"fake");
    std::thread::scope(|s| {
        let first = s.spawn(|| rt.ensure(&path));
        assert!(wait_for(|| g.entered.load(Ordering::SeqCst) == 1));
        assert!(wait_for(|| stopping(&rt)), "the start never began stopping");
        g.release();
        let err = first.join().unwrap().unwrap_err();
        assert!(err.starts_with(RUNTIME_FAILED), "{err}");
        assert!(err.contains("did not answer within"), "{err}");
    });
    assert!(rt.shutdown(EXIT_JOIN));
    let _ = std::fs::remove_dir_all(dir);
}
