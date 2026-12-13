//! `artificer serve` stops gracefully on SIGTERM and SIGINT (Ctrl+C), run against the real
//! binary: idle it exits 0 promptly, and a reply that is streaming when the signal arrives
//! is stopped (final chunk `finish_reason: "user"`, then `[DONE]`) before the process exits 0.
//!
//! Unix only. Windows has no POSIX signals: there `artificer serve` handles Ctrl+C alone
//! (tokio `ctrl_c`), and closing the console window or `taskkill` ends the
//! process at once, so this file compiles to nothing on Windows. The tests that load a
//! model read `$ARTIFICER_TEST_MODELS` (the tiny-vicuna) and skip without it.
#![cfg(unix)]

use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn tiny() -> Option<PathBuf> {
    let dir = std::env::var_os("ARTIFICER_TEST_MODELS")?;
    let p = PathBuf::from(dir).join("tiny-vicuna-1b.q4_k_m.gguf");
    p.is_file().then_some(p)
}

struct Server {
    child: Child,
    port: u16,
    log: Arc<Mutex<String>>,
}

impl Server {
    fn start(model: &std::path::Path) -> Server {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_artificer"));
        cmd.arg("serve")
            .arg(model)
            .args(["--host", "127.0.0.1", "--port", "0"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        for var in [
            "ARTIFICER_API_KEY",
            "ARTIFICER_ALLOWED_HOSTS",
            "ARTIFICER_ALLOWED_ORIGINS",
        ] {
            cmd.env_remove(var);
        }
        let mut child = cmd.spawn().expect("run artificer");
        let stderr = child.stderr.take().unwrap();
        let log = Arc::new(Mutex::new(String::new()));
        let (tx, rx) = std::sync::mpsc::channel::<u16>();
        let log_bg = Arc::clone(&log);
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if let Some(rest) = line.split("listening on http://127.0.0.1:").nth(1) {
                    if let Ok(port) = rest.trim().parse::<u16>() {
                        let _ = tx.send(port);
                    }
                }
                let mut log = log_bg.lock().unwrap();
                log.push_str(&line);
                log.push('\n');
            }
        });
        let port = rx
            .recv_timeout(Duration::from_secs(180))
            .unwrap_or_else(|_| panic!("server never listened:\n{}", log.lock().unwrap()));
        Server { child, port, log }
    }

    fn signal(&self, sig: &str) {
        let st = Command::new("kill")
            .arg(format!("-{sig}"))
            .arg(self.child.id().to_string())
            .status()
            .expect("run kill");
        assert!(st.success(), "kill -{sig} failed");
    }

    /// Wait for exit, up to `within`; the exit status must be success.
    fn expect_clean_exit(&mut self, within: Duration) -> Duration {
        let t0 = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                // Let the log thread drain the pipe.
                std::thread::sleep(Duration::from_millis(100));
                assert!(status.success(), "{status}\n{}", self.log.lock().unwrap());
                return t0.elapsed();
            }
            if t0.elapsed() > within {
                let _ = self.child.kill();
                panic!(
                    "server still running {within:?} after the signal:\n{}",
                    self.log.lock().unwrap()
                );
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn health(port: u16) -> String {
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    write!(
        s,
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    out
}

fn read_until(s: &mut std::net::TcpStream, seen: &mut String, needle: &str) {
    let mut buf = [0u8; 4096];
    while !seen.contains(needle) {
        let n = s.read(&mut buf).expect("read from the server");
        assert!(n > 0, "connection closed before {needle:?}; got: {seen}");
        seen.push_str(&String::from_utf8_lossy(&buf[..n]));
    }
}

#[test]
fn an_idle_server_exits_0_promptly_on_sigterm_and_on_sigint() {
    let Some(model) = tiny() else {
        return;
    };
    for sig in ["TERM", "INT"] {
        let mut server = Server::start(&model);
        assert!(health(server.port).contains("\"status\":\"ok\""));
        server.signal(sig);
        let took = server.expect_clean_exit(Duration::from_secs(10));
        eprintln!("SIG{sig}: idle server exited in {took:?}");
        let log = server.log.lock().unwrap().clone();
        assert!(
            log.contains(&format!("received SIG{sig}: shutting down")),
            "{log}"
        );
        assert!(
            std::net::TcpStream::connect(("127.0.0.1", server.port)).is_err(),
            "the port still accepts connections"
        );
    }
}

#[test]
fn a_streaming_reply_is_stopped_cleanly_by_sigterm() {
    let Some(model) = tiny() else {
        return;
    };
    let mut server = Server::start(&model);
    let port = server.port;
    let body = r#"{"messages":[{"role":"user","content":"Write a very long story about a dragon, at least 500 words."}],"max_tokens":400,"temperature":0,"stream":true}"#;
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
         Content-Type: application/json\r\nConnection: close\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut seen = String::new();
    read_until(&mut s, &mut seen, "\"content\":\"");
    server.signal("TERM");
    read_until(&mut s, &mut seen, "[DONE]");
    assert!(
        seen.contains("\"finish_reason\":\"user\""),
        "the stream did not end as a user stop: {seen}"
    );
    let took = server.expect_clean_exit(Duration::from_secs(10));
    eprintln!("streaming server exited {took:?} after SIGTERM");
}
