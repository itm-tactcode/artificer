//! Dead-listener watchdog (0.1.2): notices that the server the
//! window uses (built-in or reused) died or went silent, and tells the window, so a send never
//! hangs on a dead server.
//!
//! - One `GET /health` (always open, never sent with the API key) every [`POLL_EVERY`], with a
//!   [`PROBE_TIMEOUT`]. Nothing is polled while a start is running or before a server is up.
//! - Two refused connects in a row: the listener is gone, an `exited` event (the OS error text
//!   as the detail). No successful answer for [`WINDOW`]: an `unresponsive` event with the
//! window in seconds ("No answer from {endpoint} for {N} s.").
//! - After a verdict it stops polling that server for good. A reused server is never stopped
//!   or restarted; a built-in one is stopped, so RETRY starts a fresh one.
//! - A built-in thread that ended reports its own `exited` event (`server.rs`); the watchdog
//!   skips it.

use std::time::{Duration, Instant};

/// Time between two `/health` checks of a healthy server.
pub const POLL_EVERY: Duration = Duration::from_secs(5);
/// Connect / read limit of one check.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
/// No answer for this long: "stopped responding". Shown to the user as `{N} s`.
pub const WINDOW: Duration = Duration::from_secs(30);
/// Refused connects in a row before the listener counts as gone.
pub const REFUSED_LIMIT: u32 = 2;

/// One `/health` check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Check {
    Ok,
    /// Connection refused: no listener (OS error text).
    Refused(String),
    /// Timeout, reset, a non-Artificer answer or any other failure.
    Silent,
}

/// What the watchdog tells the window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Exited(String),
    Unresponsive,
}

/// Watch state for one server (`serial`: which activation of the runtime it is).
#[derive(Debug, Clone)]
pub struct Watch {
    pub serial: u64,
    last_ok: Instant,
    refused: u32,
    judged: bool,
}

impl Watch {
    pub fn new(serial: u64, now: Instant) -> Self {
        Self {
            serial,
            last_ok: now,
            refused: 0,
            judged: false,
        }
    }

    /// True once a verdict was given: no more checks of this server.
    pub fn judged(&self) -> bool {
        self.judged
    }

    /// Fold in one check made at `now`.
    pub fn judge(&mut self, now: Instant, check: Check) -> Option<Verdict> {
        if self.judged {
            return None;
        }
        let verdict = match check {
            Check::Ok => {
                self.last_ok = now;
                self.refused = 0;
                None
            }
            Check::Refused(text) => {
                self.refused += 1;
                (self.refused >= REFUSED_LIMIT).then_some(Verdict::Exited(text))
            }
            Check::Silent => {
                self.refused = 0;
                (now.saturating_duration_since(self.last_ok) >= WINDOW)
                    .then_some(Verdict::Unresponsive)
            }
        };
        self.judged = verdict.is_some();
        verdict
    }

    /// How long to wait before the next check: [`POLL_EVERY`], or `None` after a verdict.
    pub fn next_delay(&self) -> Option<Duration> {
        (!self.judged).then_some(POLL_EVERY)
    }
}

/// `GET /health` on `endpoint` (host:port), without any key.
pub fn check(endpoint: &str) -> Check {
    let Ok(mut client) = artificer_client::Client::with_base_url(format!("http://{endpoint}"))
    else {
        return Check::Silent;
    };
    client.set_timeout(PROBE_TIMEOUT);
    // On Windows a refused connect is only reported after SYN retries (~2 s).
    // Using PROBE_TIMEOUT (2 s) for the connect phase therefore returns TimedOut,
    // which this function maps to Silent. Give the connect phase 4 s on Windows
    // so the real refusal can arrive. This is a Windows connect budget, not a
    // loopback-only special case. The 2 s write/read deadline is unchanged, and a
    // connect that actually times out is still Silent. Other Client callers keep
    // their own timeouts.
    #[cfg(windows)]
    client.set_connect_timeout(Duration::from_secs(4));
    match client.health() {
        Ok(h) if h.status == "ok" => Check::Ok,
        Ok(_) => Check::Silent,
        Err(artificer_client::ClientError::Io(e))
            if e.kind() == std::io::ErrorKind::ConnectionRefused =>
        {
            Check::Refused(e.to_string())
        }
        Err(_) => Check::Silent,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_is_30_s_with_a_5_s_poll_and_a_2_s_probe() {
        assert_eq!(WINDOW.as_secs(), 30);
        assert_eq!(POLL_EVERY.as_secs(), 5);
        assert_eq!(PROBE_TIMEOUT.as_secs(), 2);
        // At most one /health per POLL_EVERY: a 30 s window is ~6 checks, not a flood.
        assert!(WINDOW.as_secs() / POLL_EVERY.as_secs() <= 6);
    }

    #[test]
    fn a_healthy_server_is_polled_every_5_s_forever() {
        let t0 = Instant::now();
        let mut w = Watch::new(1, t0);
        for i in 1..100u64 {
            assert_eq!(w.judge(t0 + Duration::from_secs(5 * i), Check::Ok), None);
            assert_eq!(w.next_delay(), Some(POLL_EVERY));
        }
    }

    #[test]
    fn silence_shorter_than_the_window_is_not_a_verdict_and_an_answer_resets_it() {
        let t0 = Instant::now();
        let mut w = Watch::new(1, t0);
        assert_eq!(w.judge(t0 + Duration::from_secs(10), Check::Silent), None);
        assert_eq!(w.judge(t0 + Duration::from_secs(29), Check::Silent), None);
        assert_eq!(w.judge(t0 + Duration::from_secs(31), Check::Ok), None);
        assert_eq!(w.judge(t0 + Duration::from_secs(60), Check::Silent), None);
        assert_eq!(
            w.judge(t0 + Duration::from_secs(61), Check::Silent),
            Some(Verdict::Unresponsive)
        );
    }

    #[test]
    fn one_refused_connect_is_tolerated_two_in_a_row_mean_exited() {
        let t0 = Instant::now();
        let mut w = Watch::new(1, t0);
        let r = || Check::Refused("Connection refused (os error 111)".into());
        assert_eq!(w.judge(t0, r()), None);
        assert_eq!(w.judge(t0, Check::Ok), None);
        assert_eq!(w.judge(t0, r()), None);
        assert_eq!(
            w.judge(t0, r()),
            Some(Verdict::Exited("Connection refused (os error 111)".into()))
        );
    }

    #[test]
    fn after_a_verdict_the_server_is_never_checked_again() {
        let t0 = Instant::now();
        let mut w = Watch::new(7, t0);
        assert_eq!(
            w.judge(t0 + WINDOW, Check::Silent),
            Some(Verdict::Unresponsive)
        );
        assert!(w.judged());
        assert_eq!(w.next_delay(), None);
        assert_eq!(w.judge(t0 + WINDOW * 2, Check::Silent), None);
        assert_eq!(w.judge(t0 + WINDOW * 2, Check::Refused("x".into())), None);
    }

    #[test]
    fn check_tells_refused_from_ok_and_never_sends_a_key() {
        use std::io::{Read, Write};
        // Nothing listening: refused.
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = free.local_addr().unwrap().to_string();
        drop(free);
        assert!(matches!(check(&addr), Check::Refused(_)));
        // A health answer: ok, and the request carries no Authorization header.
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let t = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 512];
            while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = s.read(&mut chunk).unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            let body = r#"{"status":"ok","metrics":{"requests_started":0,"requests_completed":0,"requests_failed":0,"prompt_tokens_total":0,"completion_tokens_total":0,"in_flight":0,"peak_in_flight":0}}"#;
            let _ = write!(
                s,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            String::from_utf8_lossy(&buf).into_owned()
        });
        assert_eq!(check(&addr), Check::Ok);
        let req = t.join().unwrap();
        assert!(req.starts_with("GET /health "), "{req}");
        assert!(!req.to_ascii_lowercase().contains("authorization"), "{req}");
    }
}
