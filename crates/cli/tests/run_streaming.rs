//! `artificer run` streams generated text to stdout as tokens arrive.
//!
//! Uses a synthetic tiny GGUF (no model files). Stdout and stderr share one terminal
//! (a pseudo-terminal), so their order is the order the process wrote them: text that
//! shows up before the `generated N tokens` summary line was written while generation
//! was still running. The streamed bytes must equal the buffered reply plus one newline.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use gguf::synth::SynthModel;

struct Dir(PathBuf);

impl Dir {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "run-streaming-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn model(dir: &Dir) -> PathBuf {
    let p = dir.0.join("tiny.gguf");
    SynthModel {
        context_length: 1024,
        byte_fallback: true,
        vocab_size: 400,
        ..SynthModel::tiny()
    }
    .write_to(&p)
    .unwrap();
    p
}

fn base_args(model: &Path) -> Vec<String> {
    vec![
        "run".into(),
        model.to_str().unwrap().into(),
        "-p".into(),
        "hello there".into(),
        "--max-tokens".into(),
        "24".into(),
        "--ctx".into(),
        "1024".into(),
        "--seed".into(),
        "1".into(),
    ]
}

fn piped(model: &Path, extra: &[&str]) -> (Option<i32>, Vec<u8>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_artificer"))
        .args(base_args(model))
        .args(extra)
        .env_remove("ARTIFICER_BACKEND")
        .output()
        .unwrap();
    (
        out.status.code(),
        out.stdout,
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Run with stdout and stderr on one terminal through a Python pseudo-terminal, so
/// the captured order is the order the process wrote them. `None` when Python 3 is
/// not installed.
#[cfg(unix)]
fn on_terminal(model: &Path, extra: &[&str]) -> Option<(Option<i32>, Vec<u8>)> {
    const DRIVER: &str = r#"
import os, pty, sys
pid, fd = pty.fork()
if pid == 0:
    pass
else:
    import termios
    attrs = termios.tcgetattr(fd)
    attrs[1] = attrs[1] & ~termios.OPOST
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
if pid == 0:
    os.execv(sys.argv[1], sys.argv[1:])
out = bytearray()
while True:
    try:
        chunk = os.read(fd, 4096)
    except OSError:
        break
    if not chunk:
        break
    out += chunk
_, status = os.waitpid(pid, 0)
sys.stdout.buffer.write(bytes([os.waitstatus_to_exitcode(status) & 0xff]) + bytes(out))
"#;
    let out = match Command::new("python3")
        .arg("-c")
        .arg(DRIVER)
        .arg(env!("CARGO_BIN_EXE_artificer"))
        .args(base_args(model))
        .args(extra)
        .env_remove("ARTIFICER_BACKEND")
        .output()
    {
        Ok(o) => o,
        Err(_) => return None,
    };
    assert!(out.status.success(), "terminal driver failed");
    let (code, rest) = out.stdout.split_first().expect("driver exit byte");
    Some((Some(i32::from(*code)), rest.to_vec()))
}

#[test]
fn piped_stdout_is_reply_plus_newline_and_summary_on_stderr() {
    let dir = Dir::new();
    let m = model(&dir);
    for extra in [&[][..], &["--hide-thinking"][..], &["--stop", "t30"][..]] {
        let (code, stdout, stderr) = piped(&m, extra);
        assert_eq!(code, Some(0), "{extra:?}: {stderr}");
        assert_eq!(stdout.last(), Some(&b'\n'), "{extra:?}: {stdout:?}");
        assert!(!stdout.ends_with(b"\n\n"), "{extra:?}: {stdout:?}");
        assert!(stderr.contains("generated "), "{stderr}");
        assert!(stdout.len() > 4, "tiny model reply too short: {stdout:?}");
    }
    // A stop string cuts the reply before it.
    let (_, stopped, _) = piped(&m, &["--stop", "t30"]);
    assert!(!stopped.windows(3).any(|w| w == b"t30"), "{stopped:?}");
}

/// Position of `needle` in `hay`, or None.
fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

#[cfg(unix)]
#[test]
fn terminal_shows_reply_text_before_the_timing_summary() {
    let dir = Dir::new();
    let m = model(&dir);
    let (code, piped_out, stderr) = piped(&m, &[]);
    assert_eq!(code, Some(0), "{stderr}");
    let reply = piped_out.strip_suffix(b"\n").unwrap().to_vec();
    assert!(reply.len() > 8, "reply too short: {reply:?}");

    let Some((code, term)) = on_terminal(&m, &[]) else {
        eprintln!("python3 not found; skipping the terminal ordering check");
        return;
    };
    assert_eq!(code, Some(0));
    let summary = find_bytes(&term, b"generated ").expect("summary line");
    let at = find_bytes(&term, &reply).expect("whole reply on the terminal");
    assert!(
        at < summary,
        "reply text was not written before the timing summary"
    );
}

#[test]
fn closed_stdout_pipe_exits_cleanly() {
    let dir = Dir::new();
    let m = model(&dir);
    let mut child = Command::new(env!("CARGO_BIN_EXE_artificer"))
        .args(base_args(&m))
        .env_remove("ARTIFICER_BACKEND")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let out = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
}
