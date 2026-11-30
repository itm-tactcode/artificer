//! 0.1.2: a peer that drips one byte per second must not stall the
//! watchdog's 2 s check. New tests only; they reuse the helpers of `server::tests`.

use super::*;
use crate::server::watchdog::{self, Check};

/// A listener that sends a valid header and then one byte per second for `drip_for`.
fn drip_listener(drip_for: Duration) -> (String, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let handle = std::thread::spawn(move || {
        let Ok((mut s, _)) = listener.accept() else {
            return;
        };
        let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
        let mut buf = Vec::new();
        let mut chunk = [0u8; 1024];
        while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
            match s.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }
        let head = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100000\r\nConnection: close\r\n\r\n";
        if s.write_all(head.as_bytes()).is_err() {
            return;
        }
        let t0 = Instant::now();
        while t0.elapsed() < drip_for {
            std::thread::sleep(Duration::from_secs(1));
            if s.write_all(b" ").is_err() || s.flush().is_err() {
                return;
            }
        }
    });
    (addr, handle)
}

#[test]
fn f2_the_watchdog_check_ends_within_twice_its_probe_timeout_against_a_drip() {
    let (addr, server) = drip_listener(Duration::from_secs(9));
    let t0 = Instant::now();
    let check = watchdog::check(&addr);
    let took = t0.elapsed();
    assert!(matches!(check, Check::Silent), "{check:?}");
    assert!(
        took < watchdog::PROBE_TIMEOUT * 2,
        "one watchdog check took {took:?} against a 1 byte/s drip"
    );
    let _ = server.join();
}

#[test]
fn f2_the_launch_probe_is_not_held_by_a_drip_either() {
    // `probe` / RETRY / the key handshake all call `Client::health` with PROBE_TIMEOUT.
    let (addr, server) = drip_listener(Duration::from_secs(9));
    let (rt, _events) = {
        let (events, emit) = recorder();
        (
            Runtime::new(
                addr,
                real_bind(),
                fake_serve(Arc::default(), Arc::default()),
                emit,
            ),
            events,
        )
    };
    let t0 = Instant::now();
    assert_eq!(rt.probe(), None);
    let took = t0.elapsed();
    assert!(
        took < PROBE_TIMEOUT * 3,
        "probe took {took:?} against a 1 byte/s drip"
    );
    let _ = server.join();
}
