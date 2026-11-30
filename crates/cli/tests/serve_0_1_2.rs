//! 0.1.2 `artificer serve` flag handling, run against the real binary: `--api-key` values
//! starting with `-` / `--`, and bare IPv6 `--host` literals. A missing model ends each run.

use std::net::TcpListener;
use std::process::Command;

fn serve(args: &[&str]) -> (bool, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_artificer"));
    cmd.arg("serve").arg("no-such-model.gguf").args(args);
    for var in [
        "ARTIFICER_API_KEY",
        "ARTIFICER_ALLOWED_HOSTS",
        "ARTIFICER_ALLOWED_ORIGINS",
    ] {
        cmd.env_remove(var);
    }
    let out = cmd.output().expect("run artificer");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn an_api_key_may_start_with_one_dash() {
    for args in [
        &[
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--api-key",
            "-s3cr3t-one",
        ][..],
        &[
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--api-key=-s3cr3t-two",
        ][..],
    ] {
        let (ok, err) = serve(args);
        assert!(!ok, "{err}");
        // Accepted: the run got past flag checks and the bind, to the missing model.
        assert!(err.contains("no-such-model"), "{args:?}: {err}");
        assert!(!err.contains("--api-key"), "{args:?}: {err}");
        assert!(!err.contains("s3cr3t"), "the key is never printed: {err}");
    }
}

#[test]
fn an_api_key_starting_with_two_dashes_is_refused_without_echo() {
    for args in [
        &["--port", "0", "--api-key", "--s3cr3t-xyz"][..],
        &["--port", "0", "--api-key", "--allow-insecure-bind"][..],
        &["--port", "0", "--api-key=--s3cr3t-xyz"][..],
    ] {
        let (ok, err) = serve(args);
        assert!(!ok, "{args:?}: {err}");
        assert!(
            err.contains("--api-key must be followed by the key"),
            "{err}"
        );
        assert!(!err.contains("s3cr3t"), "never echoed: {err}");
        assert!(
            !err.contains("--allow-insecure-bind\""),
            "never echoed: {err}"
        );
        assert!(!err.contains("no-such-model"), "never loaded: {err}");
    }
}

fn ipv6_loopback() -> Option<TcpListener> {
    TcpListener::bind("[::1]:0").ok()
}

#[test]
fn bare_ipv6_hosts_bind() {
    let Some(probe) = ipv6_loopback() else {
        eprintln!("skipping: no IPv6 loopback");
        return;
    };
    drop(probe);
    // Loopback literal, no flag needed: binds, then stops at the missing model.
    let (ok, err) = serve(&["--host", "::1", "--port", "0"]);
    assert!(!ok, "{err}");
    assert!(!err.contains("could not listen"), "{err}");
    assert!(err.contains("no-such-model"), "{err}");

    // `::` with the insecure flag, on a port held on [::1], so it stops at the bind with the
    // bracketed address (never `:::port`) and nothing is served on all interfaces.
    let held = TcpListener::bind("[::1]:0").unwrap();
    let port = held.local_addr().unwrap().port().to_string();
    let (ok, err) = serve(&["--host", "::", "--port", &port, "--allow-insecure-bind"]);
    assert!(!ok, "{err}");
    assert!(!err.contains(":::"), "{err}");
    assert!(
        err.contains(&format!("could not listen on [::]:{port} ("))
            || err.contains("no-such-model"),
        "{err}"
    );
    drop(held);
}
