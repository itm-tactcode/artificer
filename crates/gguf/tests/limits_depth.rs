//! Hostile-input tests for the GGUF metadata array nesting limit.
//!
//! The reader allows arrays of arrays (the spec does) but only up to
//! `MAX_ARRAY_DEPTH` (= 4) levels. The value is deliberately repeated here as a literal so a
//! silent change of the limit shows up as a test failure.
//!
//! Each nesting level costs a hostile file 12 bytes (`u32` element type + `u64` count), so a
//! file of about 1.2 MB used to recurse the parser off the end of the stack, which aborts the
//! whole process. That case runs in a child process so a regression is reported as one failed
//! test instead of killing the test harness.

use std::process::Command;

use gguf::{GgufModel, MetadataValue};

const MAX_DEPTH: usize = 4;
const CHILD_ENV: &str = "GGUF_LIMITS_DEPTH_CHILD";

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

/// A GGUF v3 file with no tensors and one key `x` whose value is `levels` nested arrays:
/// array(array(...(array<u8>[0]))), the innermost one empty.
fn gguf_nested(levels: usize) -> Vec<u8> {
    assert!(levels >= 1);
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes()); // tensors
    b.extend(1u64.to_le_bytes()); // kv count
    put_str(&mut b, "x");
    b.extend(9u32.to_le_bytes()); // value type: array
    for _ in 0..levels - 1 {
        b.extend(9u32.to_le_bytes()); // element type: array
        b.extend(1u64.to_le_bytes()); // one element
    }
    b.extend(0u32.to_le_bytes()); // innermost: u8 elements
    b.extend(0u64.to_le_bytes()); // none of them
    b
}

fn nesting_of(v: &MetadataValue) -> usize {
    match v {
        MetadataValue::Array(a) => 1 + a.values.first().map_or(0, nesting_of),
        _ => 0,
    }
}

#[test]
fn nesting_at_the_limit_still_loads() {
    for levels in 1..=MAX_DEPTH {
        let m = GgufModel::from_bytes(gguf_nested(levels))
            .unwrap_or_else(|e| panic!("{levels} levels must load: {e}"));
        let x = m.metadata().get("x").expect("key x");
        assert_eq!(nesting_of(x), levels, "shape of the {levels}-level value");
    }
}

#[test]
fn nesting_one_past_the_limit_is_a_clean_error() {
    let err = GgufModel::from_bytes(gguf_nested(MAX_DEPTH + 1))
        .map(|_| ())
        .expect_err("5 levels must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("nest") && msg.contains(&MAX_DEPTH.to_string()),
        "the error must say it is about nesting and name the limit: {msg}"
    );
}

/// Runs inside the child process only (see `deep_chain_does_not_overflow_the_stack`).
#[test]
fn deep_chain_child() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    // A deliberately small stack: with the old unbounded recursion even a few thousand levels
    // overflow it, so the outcome does not depend on how roomy the platform's main stack is.
    let t = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| {
            let bytes = gguf_nested(100_000); // about 1.2 MB, the size of the reported PoC
            GgufModel::from_bytes(bytes)
                .map(|_| ())
                .map_err(|e| e.to_string())
        })
        .unwrap();
    let r = t.join().expect("the parser must not panic");
    let msg = r.expect_err("100,000 levels must be refused, not parsed");
    assert!(msg.contains("nest"), "unexpected error text: {msg}");
    println!("CHILD_DEPTH_OK");
}

#[test]
fn deep_chain_does_not_overflow_the_stack() {
    let exe = std::env::current_exe().unwrap();
    let out = Command::new(exe)
        .args([
            "--exact",
            "deep_chain_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("CHILD_DEPTH_OK"),
        "child process failed (status {:?}); a stack overflow shows as SIGABRT/SIGSEGV.\n\
         stdout:\n{stdout}\nstderr:\n{stderr}",
        out.status
    );
}
