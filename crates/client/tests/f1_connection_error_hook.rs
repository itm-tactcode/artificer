//! 0.1.2: `Client::set_connection_error_hook` runs when a request cannot connect or
//! the connection breaks, and not for a slow reply or a success. New tests; loopback only.

use std::io::Read;
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use artificer_client::Client;

fn counted(port: u16) -> (Client, Arc<AtomicUsize>) {
    let n = Arc::new(AtomicUsize::new(0));
    let mut c = Client::with_base_url(format!("http://127.0.0.1:{port}")).unwrap();
    c.set_timeout(Duration::from_millis(400));
    let n2 = Arc::clone(&n);
    c.set_connection_error_hook(move || {
        n2.fetch_add(1, Ordering::SeqCst);
    });
    (c, n)
}

#[test]
fn a_refused_connect_runs_the_hook_for_every_call_and_for_clones() {
    let port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    }; // closed: nothing listens
    let (c, n) = counted(port);
    assert!(c.health().is_err());
    assert_eq!(n.load(Ordering::SeqCst), 1);
    assert!(c.loaded_model().is_err());
    assert_eq!(n.load(Ordering::SeqCst), 2);
    assert!(c.clone().health().is_err());
    assert_eq!(n.load(Ordering::SeqCst), 3, "a clone keeps the hook");
}

#[test]
fn a_slow_reply_that_only_times_out_does_not_run_the_hook() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        let mut buf = [0u8; 1024];
        let _ = s.read(&mut buf);
        std::thread::sleep(Duration::from_millis(1200));
    });
    let (c, n) = counted(port);
    assert!(c.health().is_err());
    assert_eq!(n.load(Ordering::SeqCst), 0);
    server.join().unwrap();
}

#[test]
fn a_client_without_a_hook_is_unchanged() {
    let port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let mut c = Client::with_base_url(format!("http://127.0.0.1:{port}")).unwrap();
    c.set_timeout(Duration::from_millis(400));
    assert!(c.health().is_err());
}
