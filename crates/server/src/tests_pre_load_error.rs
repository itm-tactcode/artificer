//! E1: what a client sees when a BPE vocabulary names a `tokenizer.ggml.pre` the engine does not
//! implement (`POST /v1/models/load` via `public_load_error`). No model needed.

use artificer_core::CoreError;
use artificer_runtime::RuntimeError;

use crate::routes::{self, public_load_error};

const PREFIX: &str = "failed to load model: unsupported tokenizer pre-tokenizer `";

fn map(pre: &str) -> String {
    public_load_error(&RuntimeError::Core(CoreError::UnsupportedPreTokenizer {
        pre: pre.to_owned(),
    }))
}

/// The echoed value: what sits between the fixed prefix and the closing backtick.
fn echoed(msg: &str) -> &str {
    msg.strip_prefix(PREFIX)
        .and_then(|m| m.strip_suffix('`'))
        .unwrap_or_else(|| panic!("not the fixed template: {msg:?}"))
}

#[test]
fn unknown_pre_gets_the_fixed_template_with_the_value() {
    for pre in ["smollm", "smollm2", "qwen35", "some-future-scheme"] {
        assert_eq!(
            map(pre),
            format!("failed to load model: unsupported tokenizer pre-tokenizer `{pre}`")
        );
    }
    // An empty value is still the template, not the generic message.
    assert_eq!(echoed(&map("")), "");
}

#[test]
fn echoed_pre_is_escaped_like_echo_safe() {
    assert_eq!(echoed(&map("a\nb\r\tc")), "a\\nb\\r\\tc");
    assert_eq!(echoed(&map("x\u{1b}[31my\u{0}z")), "x\\u{1b}[31my\\u{0}z");
    // Unicode format (Cf) characters, including bidi overrides and tag characters.
    assert_eq!(
        echoed(&map("a\u{202e}b\u{200b}c\u{2060}d\u{e0041}")),
        "a\\u{202e}b\\u{200b}c\\u{2060}d\\u{e0041}"
    );
    let msg = map("evil\n\u{202e}pre\u{7f}");
    assert!(
        !msg.contains(|c: char| c.is_control() || c == '\u{202e}'),
        "{msg:?}"
    );
    assert!(msg.is_ascii(), "{msg:?}");
}

#[test]
fn echoed_pre_is_at_most_64_bytes_for_every_kind_of_input() {
    let cap = routes::PRE_ECHO_MAX_BYTES;
    assert_eq!(cap, 64);
    let inputs = [
        "a".repeat(10_000),
        "é".repeat(500),         // 2-byte characters
        "€".repeat(500),         // 3-byte
        "😀".repeat(500),        // 4-byte
        "\u{e0041}".repeat(500), // Cf: escapes to 9 bytes each
        "\u{1}".repeat(500),     // control: escapes to 5 bytes each
        "\n".repeat(500),        // 2-byte escape
        format!("{}😀tail", "a".repeat(62)),
    ];
    for pre in inputs {
        let out = echoed(&map(&pre)).to_owned();
        assert!(
            out.len() <= cap,
            "{} bytes for {:?}",
            out.len(),
            &pre[..pre.len().min(20)]
        );
        assert!(out.ends_with("..."), "{out:?}");
        assert!(std::str::from_utf8(out.as_bytes()).is_ok());
        // Never a half escape: every `\u{` opened is closed.
        assert_eq!(
            out.matches("\\u{").count(),
            out.matches('}').count(),
            "{out:?}"
        );
    }
}

#[test]
fn echoed_pre_at_or_under_the_cap_is_not_clipped() {
    for n in [1, 63, 64] {
        let pre = "p".repeat(n);
        assert_eq!(echoed(&map(&pre)), pre);
    }
    let out = echoed(&map(&"p".repeat(65))).to_owned();
    assert_eq!(out.len(), 64);
    assert_eq!(out, format!("{}...", "p".repeat(61)));
    // Exactly 64 bytes of escapes still fits.
    let pre = "\n".repeat(32);
    assert_eq!(echoed(&map(&pre)), "\\n".repeat(32));
}

#[test]
fn only_the_typed_error_gets_the_template() {
    // The same text in any other error stays the generic message: nothing is parsed out of
    // strings, and nothing from the file or its path leaks.
    for e in [
        CoreError::Tokenizer(
            "unsupported tokenizer pre-tokenizer `smollm` at /home/you/x/m.gguf".into(),
        ),
        CoreError::BadMetadata {
            key: "tokenizer.ggml.pre".into(),
            msg: "/home/you/x/private.gguf".into(),
        },
        CoreError::Other("unsupported tokenizer pre-tokenizer `smollm`".into()),
    ] {
        assert_eq!(
            public_load_error(&RuntimeError::Core(e)),
            routes::LOAD_FAILED_GENERIC
        );
    }
    assert_eq!(
        public_load_error(&RuntimeError::Other(
            "unsupported tokenizer pre-tokenizer `x`".into()
        )),
        routes::LOAD_FAILED_GENERIC
    );
}

#[test]
fn template_never_carries_a_path_or_the_raw_error_text() {
    let err = CoreError::UnsupportedPreTokenizer {
        pre: "smollm".into(),
    };
    let raw = err.to_string();
    let msg = public_load_error(&RuntimeError::Core(err));
    assert!(!msg.contains(raw.as_str()), "{msg}");
    assert!(
        !msg.contains('/') && !msg.contains(".gguf") && !msg.contains("engine implements"),
        "{msg}"
    );
}
