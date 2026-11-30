//! 0.1.2: `--overflow`, `--max-reply-tokens`, `--compress-at` and `--summary-target`
//! on `artificer serve` / `artificer mcp`, run against the real binary. Flag parsing ends at
//! the missing model; the startup checks against a real model read `$ARTIFICER_TEST_MODELS`
//! (the 2,048-token tiny-vicuna) and skip without it.

use std::path::PathBuf;
use std::process::{Command, Stdio};

fn run(sub: &str, model: &str, args: &[&str]) -> (bool, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_artificer"));
    cmd.arg(sub).arg(model).args(args).stdin(Stdio::null());
    if sub == "serve" {
        cmd.args(["--host", "127.0.0.1", "--port", "0"]);
    }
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

fn tiny() -> Option<PathBuf> {
    let dir = std::env::var_os("ARTIFICER_TEST_MODELS")?;
    let p = PathBuf::from(dir).join("tiny-vicuna-1b.q4_k_m.gguf");
    p.is_file().then_some(p)
}

#[test]
fn each_overflow_mode_is_accepted_on_serve_and_mcp() {
    for sub in ["serve", "mcp"] {
        for mode in ["compress", "drop", "error"] {
            let (ok, err) = run(sub, "no-such-model.gguf", &["--overflow", mode]);
            assert!(!ok, "{err}");
            assert!(err.contains("no-such-model"), "{sub} {mode}: {err}");
        }
    }
}

#[test]
fn a_bad_or_missing_overflow_value_is_refused_listing_the_modes() {
    for sub in ["serve", "mcp"] {
        let (ok, err) = run(sub, "no-such-model.gguf", &["--overflow", "trim"]);
        assert!(!ok);
        assert!(!err.contains("no-such-model"), "never loaded: {err}");
        for m in ["compress", "drop", "error"] {
            assert!(err.contains(m), "{sub}: {err}");
        }
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_artificer"));
        let out = cmd
            .args([sub, "no-such-model.gguf", "--overflow"])
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("--overflow"));
    }
}

#[test]
fn the_new_numeric_flags_parse_and_reach_the_model_load() {
    let (ok, err) = run(
        "serve",
        "no-such-model.gguf",
        &[
            "--max-reply-tokens",
            "512",
            "--compress-at",
            "0.7",
            "--summary-target",
            "0.1",
        ],
    );
    assert!(!ok);
    assert!(err.contains("no-such-model"), "{err}");
    let (ok, err) = run("mcp", "no-such-model.gguf", &["--max-reply-tokens", "512"]);
    assert!(!ok);
    assert!(err.contains("no-such-model"), "{err}");
    let (ok, err) = run(
        "serve",
        "no-such-model.gguf",
        &["--max-reply-tokens", "lots"],
    );
    assert!(!ok);
    assert!(!err.contains("no-such-model"), "never loaded: {err}");
}

#[test]
fn startup_refuses_flags_the_loaded_context_cannot_take() {
    let Some(p) = tiny() else {
        return;
    };
    let p = p.to_str().unwrap();
    for (args, text) in [
        (
            &["--overflow", "compress"][..],
            "--overflow compress needs a context of at least 4,096 tokens (n_ctx=2048)",
        ),
        (
            &["--max-reply-tokens", "8"][..],
            "--max-reply-tokens must be between 16 and 1024",
        ),
        (
            &["--max-reply-tokens", "2000"][..],
            "--max-reply-tokens must be between 16 and 1024",
        ),
        (
            &["--compress-at", "0.95"][..],
            "--compress-at must be between 0.50 and 0.90",
        ),
    ] {
        let (ok, err) = run("serve", p, args);
        assert!(!ok, "{args:?}: {err}");
        assert!(err.contains(text), "{args:?}: {err}");
    }
    let (ok, err) = run("mcp", p, &["--overflow", "compress"]);
    assert!(!ok, "{err}");
    assert!(err.contains("--overflow compress needs"), "{err}");
}

#[test]
fn mcp_starts_with_overflow_error_and_exits_when_stdin_closes() {
    let Some(p) = tiny() else {
        return;
    };
    let (ok, err) = run(
        "mcp",
        p.to_str().unwrap(),
        &["--overflow", "error", "--max-reply-tokens", "64"],
    );
    assert!(ok, "{err}");
}

/// with no trigger flags, contexts down to the auto-ctx
/// floor (512) start in every mode that can run there, as on main (the default trigger is
/// held to n_ctx - 256, not refused). `--overflow compress` under 4,096 stays a startup
/// error by design.
#[test]
fn a_small_context_starts_without_flags() {
    let Some(p) = tiny() else {
        return;
    };
    let p = p.to_str().unwrap();
    for ctx in ["512", "1024"] {
        for mode in [None, Some("drop"), Some("error")] {
            let mut args = vec!["--ctx", ctx, "--no-auto-ctx"];
            if let Some(m) = mode {
                args.extend(["--overflow", m]);
            }
            let (ok, err) = run("mcp", p, &args);
            assert!(ok, "mcp {args:?}: {err}");
            assert!(!err.contains("--compress-at"), "{args:?}: {err}");
            let seen = serve_until_listening(p, &args);
            assert!(seen.contains("listening on"), "serve {args:?}: {seen}");
            assert!(!seen.contains("--compress-at"), "{args:?}: {seen}");
            let want = format!("overflow: {} (", mode.unwrap_or("drop"));
            assert!(seen.contains(&want), "{args:?}: {seen}");
        }
    }
}

/// `serve` past the checks to the listener, then stopped; its stderr up to that line (or
/// to its exit).
fn serve_until_listening(model: &str, args: &[&str]) -> String {
    use std::io::{BufRead, BufReader};
    let mut child = Command::new(env!("CARGO_BIN_EXE_artificer"))
        .args(["serve", model, "--host", "127.0.0.1", "--port", "0"])
        .args(args)
        .env_remove("ARTIFICER_API_KEY")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut seen = String::new();
    for line in BufReader::new(child.stderr.take().unwrap()).lines() {
        let line = line.unwrap();
        seen.push_str(&line);
        seen.push('\n');
        if line.contains("listening on") {
            break;
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    seen
}

/// `--compress-at` / `--summary-target` are `serve` flags
/// `artificer mcp` does not take them.
#[test]
fn compress_at_and_summary_target_are_serve_only() {
    for flag in ["--compress-at", "--summary-target"] {
        let (ok, err) = run("mcp", "no-such-model.gguf", &[flag, "0.7"]);
        assert!(!ok);
        assert!(!err.contains("no-such-model"), "{flag}: {err}");
        assert!(err.contains(flag), "{flag}: {err}");
    }
}
