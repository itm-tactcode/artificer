//! Hostile-input tests for GGUF metadata memory use.
//!
//! The metadata reader decodes every array element into a 32-byte enum, so a 1-byte `u8`
//! element costs 32 bytes of RAM, and counts taken from the file used to size allocations
//! before any bytes were checked. These tests count heap bytes allocated by the thread that
//! runs the parse (a counting global allocator), so they are deterministic and independent of
//! the test harness running other tests in parallel.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use gguf::{GgufModel, MetadataValue};

struct Counting;

thread_local! {
    static LIVE: Cell<i64> = const { Cell::new(0) };
    static PEAK: Cell<i64> = const { Cell::new(0) };
}

fn add(delta: i64) {
    // `try_with`: allocations during thread teardown must not panic.
    let _ = LIVE.try_with(|l| {
        let n = l.get() + delta;
        l.set(n);
        let _ = PEAK.try_with(|p| {
            if n > p.get() {
                p.set(n);
            }
        });
    });
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            add(l.size() as i64);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            add(l.size() as i64);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        add(-(l.size() as i64));
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, new) };
        if !q.is_null() {
            add(new as i64 - l.size() as i64);
        }
        q
    }
}

#[global_allocator]
static A: Counting = Counting;

/// Run `f` and return its result with the peak number of heap bytes it held live at once
/// (on this thread, above what was live when it started).
fn peak_of<T>(f: impl FnOnce() -> T) -> (T, i64) {
    let start = LIVE.with(|l| l.get());
    PEAK.with(|p| p.set(start));
    let r = f();
    let peak = PEAK.with(|p| p.get());
    (r, peak - start)
}

const MIB: i64 = 1024 * 1024;

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

fn header(tensors: u64, kvs: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(tensors.to_le_bytes());
    b.extend(kvs.to_le_bytes());
    b
}

/// One key `x` holding an array of `elem_type` that claims `count` elements, followed by
/// `payload` (which may be shorter than the claim).
fn gguf_array(elem_type: u32, count: u64, payload: &[u8]) -> Vec<u8> {
    let mut b = header(0, 1);
    put_str(&mut b, "x");
    b.extend(9u32.to_le_bytes());
    b.extend(elem_type.to_le_bytes());
    b.extend(count.to_le_bytes());
    b.extend(payload);
    b
}

// Element type ids from the GGUF spec.
const T_U8: u32 = 0;
const T_I32: u32 = 5;
const T_F32: u32 = 6;
const T_STRING: u32 = 8;

#[test]
fn array_count_larger_than_the_file_is_refused_before_allocating() {
    // Each claim needs far more bytes than the 16 that follow it.
    for (ty, count) in [
        (T_U8, 50_000_000u64),
        (T_F32, 20_000_000),
        (T_I32, 1_000_000),
        (T_STRING, 1_000_000),
    ] {
        let bytes = gguf_array(ty, count, &[0u8; 16]);
        let (r, peak) = peak_of(move || GgufModel::from_bytes(bytes).map(|_| ()));
        let msg = r
            .expect_err("a count the file cannot hold must be refused")
            .to_string();
        assert!(
            msg.contains("array") && msg.contains("remaining"),
            "type {ty}: the error should say the array exceeds the remaining bytes: {msg}"
        );
        assert!(
            peak < MIB,
            "type {ty}, count {count}: allocated {peak} bytes before refusing (limit {MIB})"
        );
    }
}

#[test]
fn large_primitive_array_cannot_inflate_past_the_metadata_budget() {
    // 's G2 shape, scaled down: a u8 array that exactly fits its file. Decoded one
    // enum per element it needs 32x the file in RAM: 8 MiB of file -> 256 MiB.
    let n = 8 * 1024 * 1024usize;
    let bytes = gguf_array(T_U8, n as u64, &vec![1u8; n]);
    let file_len = bytes.len() as i64;
    let (r, peak) = peak_of(move || GgufModel::from_bytes(bytes).map(|_| ()));
    let msg = r.expect_err("32x inflation must be refused").to_string();
    assert!(msg.contains("metadata"), "unexpected error text: {msg}");
    // Refused up front: nothing close to the 256 MiB the decoded array would need.
    assert!(
        peak < 2 * MIB,
        "peak {peak} bytes for a {file_len}-byte file; it must be refused before decoding"
    );
}

#[test]
fn many_small_arrays_share_one_metadata_budget() {
    // Eight u8 arrays of 2 MiB each: individually 64 MiB decoded (inside the floor), together
    // 512 MiB. The budget is for the whole file's metadata, not per key.
    let n = 2 * 1024 * 1024usize;
    let mut b = header(0, 8);
    for i in 0..8 {
        put_str(&mut b, &format!("k{i}"));
        b.extend(9u32.to_le_bytes());
        b.extend(T_U8.to_le_bytes());
        b.extend((n as u64).to_le_bytes());
        b.extend(vec![0u8; n]);
    }
    let (r, peak) = peak_of(move || GgufModel::from_bytes(b).map(|_| ()));
    let msg = r.expect_err("the shared budget must trip").to_string();
    assert!(msg.contains("metadata"), "unexpected error text: {msg}");
    assert!(
        peak < 300 * MIB,
        "peak {peak} bytes: decoded past the budget before stopping"
    );
}

#[test]
fn huge_tensor_count_does_not_preallocate() {
    // 2^40 tensors claimed, none present. The tensor table used to reserve 100,000 entries
    // up front regardless of the file size.
    let bytes = header(1 << 40, 0);
    let (r, peak) = peak_of(move || GgufModel::from_bytes(bytes).map(|_| ()));
    assert!(r.is_err());
    assert!(
        peak < MIB,
        "allocated {peak} bytes for a header-only file (limit {MIB})"
    );
}

/// Valid models must load exactly as before: a synthetic file shaped like a 150k-vocabulary
/// model's metadata (tokens, scores, token types, merges) with a couple of tensors.
#[test]
fn realistic_vocab_metadata_loads_unchanged() {
    const VOCAB: usize = 150_000;
    let mut b = header(2, 9);
    let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
        put_str(b, k);
        b.extend(8u32.to_le_bytes());
        put_str(b, v);
    };
    kv_str(&mut b, "general.architecture", "llama");
    kv_str(&mut b, "tokenizer.ggml.model", "gpt2");
    put_str(&mut b, "general.alignment");
    b.extend(4u32.to_le_bytes());
    b.extend(32u32.to_le_bytes());
    // tokenizer.ggml.tokens: string array
    put_str(&mut b, "tokenizer.ggml.tokens");
    b.extend(9u32.to_le_bytes());
    b.extend(T_STRING.to_le_bytes());
    b.extend((VOCAB as u64).to_le_bytes());
    for i in 0..VOCAB {
        put_str(&mut b, &format!("tok{i}"));
    }
    // tokenizer.ggml.scores: f32 array
    put_str(&mut b, "tokenizer.ggml.scores");
    b.extend(9u32.to_le_bytes());
    b.extend(T_F32.to_le_bytes());
    b.extend((VOCAB as u64).to_le_bytes());
    for i in 0..VOCAB {
        b.extend((i as f32 * 0.5).to_le_bytes());
    }
    // tokenizer.ggml.token_type: i32 array
    put_str(&mut b, "tokenizer.ggml.token_type");
    b.extend(9u32.to_le_bytes());
    b.extend(T_I32.to_le_bytes());
    b.extend((VOCAB as u64).to_le_bytes());
    for i in 0..VOCAB {
        b.extend(((i % 6) as i32).to_le_bytes());
    }
    // tokenizer.ggml.merges: string array
    put_str(&mut b, "tokenizer.ggml.merges");
    b.extend(9u32.to_le_bytes());
    b.extend(T_STRING.to_le_bytes());
    b.extend((VOCAB as u64).to_le_bytes());
    for i in 0..VOCAB {
        put_str(&mut b, &format!("a{i} b{i}"));
    }
    // a small u8 array (some real files carry one) and a bool array
    put_str(&mut b, "x.bytes");
    b.extend(9u32.to_le_bytes());
    b.extend(T_U8.to_le_bytes());
    b.extend(1000u64.to_le_bytes());
    b.extend((0..1000u32).map(|i| (i % 251) as u8));
    put_str(&mut b, "x.flags");
    b.extend(9u32.to_le_bytes());
    b.extend(7u32.to_le_bytes());
    b.extend(4u64.to_le_bytes());
    b.extend([1u8, 0, 1, 0]);
    // two tensors (f32 [4], f32 [2,2]) at offsets 0 and 32
    for (name, dims, off) in [("a.weight", vec![4u64], 0u64), ("b.weight", vec![2, 2], 32)] {
        put_str(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(off.to_le_bytes());
    }
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    b.extend(vec![0u8; 64]);

    let m = GgufModel::from_bytes(b).expect("a valid model must load");
    let md = m.metadata();
    assert_eq!(md.len(), 9);
    let arr = |k: &str| match md.get(k) {
        Some(MetadataValue::Array(a)) => a,
        other => panic!("{k}: {other:?}"),
    };
    let toks = arr("tokenizer.ggml.tokens");
    assert_eq!(toks.values.len(), VOCAB);
    assert_eq!(
        toks.values[149_999],
        MetadataValue::String("tok149999".into())
    );
    let scores = arr("tokenizer.ggml.scores");
    assert_eq!(scores.values[7], MetadataValue::F32(3.5));
    let types = arr("tokenizer.ggml.token_type");
    assert_eq!(types.values[13], MetadataValue::I32(1));
    let merges = arr("tokenizer.ggml.merges");
    assert_eq!(merges.values[2], MetadataValue::String("a2 b2".into()));
    assert_eq!(arr("x.bytes").values.len(), 1000);
    assert_eq!(arr("x.flags").values[2], MetadataValue::Bool(true));
    assert_eq!(m.tensor_count(), 2);
}
