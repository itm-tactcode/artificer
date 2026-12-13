//! Errors for the inference core.

use thiserror::Error;

pub type Result<T> = std::result::Result<T, CoreError>;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error(transparent)]
    Gguf(#[from] gguf::Error),

    #[error("unsupported architecture `{0}`")]
    UnsupportedArchitecture(String),

    #[error("missing required metadata key `{0}`")]
    MissingMetadata(String),

    #[error("metadata key `{key}`: {msg}")]
    BadMetadata { key: String, msg: String },

    #[error("missing required tensor `{0}`")]
    MissingTensor(String),

    #[error("tensor `{name}`: {msg}")]
    BadTensor { name: String, msg: String },

    #[error("unsupported tensor type {ty} for tensor `{name}`")]
    UnsupportedTensorType { name: String, ty: String },

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// A BPE vocabulary names a pre-tokenizer (`tokenizer.ggml.pre`) this engine does not
    /// implement. `pre` is the raw string from the file (an untrusted value): it carries no
    /// file path, and its [`Display`] form is capped and escaped. Callers that show it to
    /// clients (the server) must still sanitize it themselves.
    #[error("unsupported tokenizer pre-tokenizer `{}` (this BPE vocabulary needs a tokenizer.ggml.pre this engine implements)", pre_for_display(.pre))]
    UnsupportedPreTokenizer { pre: String },

    #[error("context length exceeded: need {need}, max {max}")]
    ContextExceeded { need: usize, max: usize },

    #[error("shape mismatch: {0}")]
    Shape(String),

    #[error("backend: {0}")]
    Backend(String),

    #[error("{0}")]
    Other(String),
}

/// At most 64 bytes of an untrusted `tokenizer.ggml.pre` value, cut on a character boundary and
/// escaped (`escape_default`: no raw control bytes or non-ASCII), then `...` if cut.
fn pre_for_display(pre: &str) -> String {
    const CAP: usize = 64;
    let mut end = pre.len().min(CAP);
    while !pre.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = pre[..end].escape_default().to_string();
    if end < pre.len() {
        out.push_str("...");
    }
    out
}

#[cfg(test)]
mod pre_display_tests {
    use super::*;

    #[test]
    fn unsupported_pre_tokenizer_message_is_capped_and_escaped() {
        let e = CoreError::UnsupportedPreTokenizer {
            pre: format!("a\nb\u{1b}[31m\u{202e}{}", "é".repeat(100)),
        };
        let msg = e.to_string();
        assert!(!msg.contains(['\n', '\u{1b}', '\u{202e}']), "{msg:?}");
        assert!(msg.is_ascii(), "{msg:?}");
        assert!(msg.contains("...`"), "{msg:?}");
        assert!(msg.len() < 400, "{}", msg.len());
        let short = CoreError::UnsupportedPreTokenizer {
            pre: "smollm".into(),
        }
        .to_string();
        assert!(
            short.starts_with("unsupported tokenizer pre-tokenizer `smollm` "),
            "{short}"
        );
    }
}
