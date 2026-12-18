//! 0.1.2: the client's timeout is a TOTAL deadline for connect + write +
//! read, not a per-read limit. A peer that drips one byte per second used to keep a 2 s
//! `health()` alive for as long as it kept dripping. New tests; loopback servers only.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use artificer_client::{Client, ClientError};

const HEALTH: &str = r#"{"status":"ok","metrics":{"requests_started":0,"requests_completed":0,"requests_failed":0,"prompt_tokens_total":0,"completion_tokens_total":0,"in_flight":0,"peak_in_flight":0},"backend":{"requested":"cpu","active":"cpu"}}"#;

fn read_request(s: &mut TcpStream) {
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
        match s.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    }
}

/// A server that sends a valid header and then one byte per second for `drip_for`
/// (it stops early when the client hangs up). Serves one connection.
fn drip_server(drip_for: Duration) -> (u16, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = std::thread::spawn(move || {
        let Ok((mut s, _)) = listener.accept() else {
            return;
        };
        read_request(&mut s);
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
    (port, handle)
}

fn client(port: u16, timeout: Duration) -> Client {
    let mut c = Client::with_base_url(format!("http://127.0.0.1:{port}")).unwrap();
    c.set_timeout(timeout);
    c
}

#[test]
fn a_one_byte_per_second_drip_cannot_stall_health_past_its_deadline() {
    let deadline = Duration::from_secs(2);
    let (port, server) = drip_server(Duration::from_secs(8));
    let t0 = Instant::now();
    let res = client(port, deadline).health();
    let took = t0.elapsed();
    assert!(res.is_err(), "a drip is not a health answer: {res:?}");
    assert!(
        took < deadline * 2,
        "health() must fail near its {deadline:?} deadline, took {took:?}"
    );
    assert!(
        took >= Duration::from_millis(1500),
        "it should not give up early either: {took:?}"
    );
    match res {
        Err(ClientError::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::TimedOut, "{e}"),
        other => panic!("expected a timeout, got {other:?}"),
    }
    let _ = server.join();
}

#[test]
fn the_deadline_covers_other_client_calls_too() {
    let deadline = Duration::from_secs(2);
    let (port, server) = drip_server(Duration::from_secs(8));
    let t0 = Instant::now();
    let res = client(port, deadline).loaded_model();
    let took = t0.elapsed();
    assert!(res.is_err(), "{res:?}");
    assert!(took < deadline * 2, "loaded_model() took {took:?}");
    let _ = server.join();
}

#[test]
fn a_reply_that_arrives_in_pieces_within_the_deadline_still_works() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        read_request(&mut s);
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            HEALTH.len()
        );
        s.write_all(head.as_bytes()).unwrap();
        s.flush().unwrap();
        std::thread::sleep(Duration::from_millis(300));
        s.write_all(HEALTH.as_bytes()).unwrap();
    });
    let h = client(port, Duration::from_secs(2)).health().unwrap();
    assert_eq!(h.status, "ok");
    server.join().unwrap();
}

#[test]
fn a_server_that_never_answers_fails_at_the_deadline() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        read_request(&mut s);
        std::thread::sleep(Duration::from_secs(4));
    });
    let t0 = Instant::now();
    let res = client(port, Duration::from_secs(1)).health();
    assert!(res.is_err());
    assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
    server.join().unwrap();
}
