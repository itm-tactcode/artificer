//! Experimental Vulkan compute backend (Phase 1): `--backend vulkan` and `--backend auto`
//! through the real `artificer` binary, on a synthetic GGUF.

use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use gguf::synth::SynthModel;

struct Dir(PathBuf);

impl Dir {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "vulkan-backend-cli-{}-{}",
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

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_artificer"))
        .args(args)
        .env_remove("ARTIFICER_BACKEND")
        .output()
        .expect("run artificer")
}

fn model(dir: &Dir) -> PathBuf {
    let p = dir.0.join("tiny.gguf");
    std::fs::write(&p, SynthModel::tiny().build().unwrap()).unwrap();
    p
}

#[test]
fn help_lists_vulkan_and_auto() {
    let out = run(&["run", "--help"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("vulkan"), "{text}");
    assert!(text.contains("auto"), "{text}");
}

#[cfg(not(feature = "vulkan"))]
#[test]
fn vulkan_without_feature_fails_loud() {
    let dir = Dir::new();
    let m = model(&dir);
    let out = run(&[
        "run",
        m.to_str().unwrap(),
        "--backend",
        "vulkan",
        "--raw",
        "-p",
        "t40",
        "--max-tokens",
        "2",
    ]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "expected failure, stderr: {err}");
    assert!(err.contains("--features vulkan"), "stderr: {err}");
}

#[cfg(not(feature = "vulkan"))]
#[test]
fn auto_without_feature_runs_on_cpu() {
    let dir = Dir::new();
    let m = model(&dir);
    let out = run(&[
        "run",
        m.to_str().unwrap(),
        "--backend",
        "auto",
        "--raw",
        "-p",
        "t40",
        "--max-tokens",
        "2",
    ]);
    let err = String::from_utf8_lossy(&out.stderr);
    // Backend selection happens at load; the banner reports the active backend.
    assert!(err.contains("loaded in"), "stderr: {err}");
    assert!(err.contains("backend=cpu"), "stderr: {err}");
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_with_feature_runs_or_fails_loud() {
    let dir = Dir::new();
    let m = model(&dir);
    let out = run(&[
        "run",
        m.to_str().unwrap(),
        "--backend",
        "vulkan",
        "--raw",
        "-p",
        "t40",
        "--max-tokens",
        "2",
    ]);
    let err = String::from_utf8_lossy(&out.stderr);
    if err.contains("loaded in") {
        assert!(err.contains("backend=vulkan"), "stderr: {err}");
        assert!(
            err.contains("experimental Vulkan compute backend"),
            "stderr: {err}"
        );
    } else {
        assert!(
            err.contains("Vulkan backend requested but unavailable"),
            "stderr: {err}"
        );
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn auto_with_feature_runs_on_vulkan_or_cpu() {
    let dir = Dir::new();
    let m = model(&dir);
    let out = run(&[
        "run",
        m.to_str().unwrap(),
        "--backend",
        "auto",
        "--raw",
        "-p",
        "t40",
        "--max-tokens",
        "2",
    ]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("loaded in"), "stderr: {err}");
    assert!(
        err.contains("backend=vulkan") || err.contains("backend=cpu"),
        "stderr: {err}"
    );
}
