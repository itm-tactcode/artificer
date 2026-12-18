//! BPE pre-tokenizers (regex-style split before merges).
//!
//! Hand-rolled approximations of llama.cpp / HuggingFace schemes — enough for
//! GPT-2, Llama-3 family (`pixtral`, …), and Qwen2-style pre-types.

/// Which pre-tokenizer scheme to apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreType {
    /// Classic GPT-2: `'s|'t|…| ?\p{L}+| ?\p{N}+| …`
    Gpt2,
    /// Llama-3 / pixtral / Falcon-H1 style (case-insensitive contractions, digit groups of 1–3).
    Llama3,
    /// Qwen2 / StableLM2: like Llama-3 but single digits (`\p{N}` not `{1,3}`).
    Qwen2,
    /// SmolLM / SmolLM2 / SmolVLM (`smollm`): every `\p{N}` character is isolated first, then
    /// the classic GPT-2 split runs inside each piece (llama.cpp `LLAMA_VOCAB_PRE_TYPE_SMOLLM`).
    SmolLm,
}

impl PreType {
    /// The pre-tokenizer for a GGUF `tokenizer.ggml.pre` value, or `None` when this engine does
    /// not implement it. A missing key (`None` in) is the classic GPT-2 default, as in llama.cpp.
    /// Names follow llama.cpp `llama-vocab.cpp` (8642541); `llama-bpe` is its Llama-3 type.
    /// There is deliberately no fallback for an unknown name: guessing a scheme changes token
    /// ids with no error (the SmolLM2 case), so callers decide what an unknown name means.
    pub fn try_from_gguf_pre(pre: Option<&str>) -> Option<Self> {
        Some(match pre.unwrap_or("default") {
            "default" | "gpt2" | "gpt-2" | "mpt" | "olmo" | "jais" | "trillion"
            | "granite-docling" => Self::Gpt2,
            "llama3" | "llama-3" | "llama-v3" | "llama-bpe" | "robotrons" | "dbrx" | "smaug"
            | "pixtral" | "falcon3" | "falcon-h1" | "midm-2.0" | "lfm2" | "jina-v5-nano"
            | "chatglm-bpe" | "chatglm4" => Self::Llama3,
            "qwen2" | "stablelm2" | "hunyuan" | "solar-open" | "qwen2vl" => Self::Qwen2,
            "smollm" => Self::SmolLm,
            _ => return None,
        })
    }

    /// Lenient form kept for unit tests of the name table only; unknown names map to
    /// Llama-3. Production code uses [`Self::try_from_gguf_pre`].
    #[cfg(test)]
    pub fn from_gguf_pre(pre: Option<&str>) -> Self {
        Self::try_from_gguf_pre(pre).unwrap_or(Self::Llama3)
    }

    /// Whether whole-word vocab hits should skip BPE merges (Llama-3 / pixtral).
    pub fn ignore_merges(self) -> bool {
        matches!(self, Self::Llama3)
    }
}

/// Split `text` into pre-tokens (before GPT-2 byte encoding).
pub fn pre_tokenize(text: &str, pre: PreType) -> Vec<String> {
    match pre {
        PreType::Gpt2 => split_gpt2(text),
        PreType::Llama3 => split_llama3(text, true),
        PreType::Qwen2 => split_llama3(text, false),
        PreType::SmolLm => split_smollm(text),
    }
}

/// SmolLM: llama.cpp applies `\p{N}` first, which cuts every number character out as its own
/// piece (matches and the gaps between them), then runs the GPT-2 regex inside each piece
/// (`unicode_regex_split`, sequential offsets). A space before a digit therefore never joins it.
fn split_smollm(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut gap = String::new();
    for c in text.chars() {
        if is_number(c) {
            if !gap.is_empty() {
                out.extend(split_gpt2(&gap));
                gap.clear();
            }
            out.push(c.to_string());
        } else {
            gap.push(c);
        }
    }
    if !gap.is_empty() {
        out.extend(split_gpt2(&gap));
    }
    out
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}
fn is_number(c: char) -> bool {
    c.is_ascii_digit() || c.is_numeric()
}
fn is_space(c: char) -> bool {
    c.is_whitespace()
}

fn split_gpt2(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        // 's|'t|'re|'ve|'m|'ll|'d
        if chars[i] == '\'' && i + 1 < n {
            let c1 = chars[i + 1];
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                out.push(chars[i..=i + 1].iter().collect());
                i += 2;
                continue;
            }
            if i + 2 < n {
                let c2 = chars[i + 2];
                if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')
                {
                    out.push(chars[i..=i + 2].iter().collect());
                    i += 3;
                    continue;
                }
            }
        }

        // ?\p{L}+
        if chars[i] == ' ' && i + 1 < n && is_letter(chars[i + 1]) {
            let mut j = i + 1;
            while j < n && is_letter(chars[j]) {
                j += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        if is_letter(chars[i]) {
            let mut j = i;
            while j < n && is_letter(chars[j]) {
                j += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        // ?\p{N}+
        if chars[i] == ' ' && i + 1 < n && is_number(chars[i + 1]) {
            let mut j = i + 1;
            while j < n && is_number(chars[j]) {
                j += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        if is_number(chars[i]) {
            let mut j = i;
            while j < n && is_number(chars[j]) {
                j += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        // ?[^\s\p{L}\p{N}]+
        if chars[i] == ' '
            && i + 1 < n
            && !is_space(chars[i + 1])
            && !is_letter(chars[i + 1])
            && !is_number(chars[i + 1])
        {
            let mut j = i + 1;
            while j < n && !is_space(chars[j]) && !is_letter(chars[j]) && !is_number(chars[j]) {
                j += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        if !is_space(chars[i]) && !is_letter(chars[i]) && !is_number(chars[i]) {
            let mut j = i;
            while j < n && !is_space(chars[j]) && !is_letter(chars[j]) && !is_number(chars[j]) {
                j += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        // whitespace runs
        if is_space(chars[i]) {
            let mut j = i;
            while j < n && is_space(chars[j]) {
                j += 1;
            }
            // \s+(?!\S) keeps last space with following non-space — GPT-2 custom:
            // if multiple spaces and more text, emit all but last, then continue.
            if j - i > 1 && j < n {
                out.push(chars[i..j - 1].iter().collect());
                i = j - 1;
            } else {
                out.push(chars[i..j].iter().collect());
                i = j;
            }
            continue;
        }

        out.push(chars[i].to_string());
        i += 1;
    }
    out
}

/// Llama-3 style (and Qwen2 when `digit_groups` is false).
fn split_llama3(text: &str, digit_groups: bool) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        // case-insensitive contractions
        if chars[i] == '\'' && i + 1 < n {
            let c1 = chars[i + 1].to_ascii_lowercase();
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                out.push(chars[i..=i + 1].iter().collect());
                i += 2;
                continue;
            }
            if i + 2 < n {
                let c2 = chars[i + 2].to_ascii_lowercase();
                let c1l = chars[i + 1].to_ascii_lowercase();
                if (c1l == 'r' && c2 == 'e')
                    || (c1l == 'v' && c2 == 'e')
                    || (c1l == 'l' && c2 == 'l')
                {
                    out.push(chars[i..=i + 2].iter().collect());
                    i += 3;
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        let start = i;
        if !matches!(chars[i], '\r' | '\n')
            && !is_letter(chars[i])
            && !is_number(chars[i])
            && i + 1 < n
            && is_letter(chars[i + 1])
        {
            i += 1;
            while i < n && is_letter(chars[i]) {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }
        if is_letter(chars[i]) {
            while i < n && is_letter(chars[i]) {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }

        // \p{N}{1,3} or \p{N}
        if is_number(chars[i]) {
            let limit = if digit_groups { 3 } else { usize::MAX };
            let mut j = i;
            let mut count = 0usize;
            while j < n && is_number(chars[j]) && count < limit {
                j += 1;
                count += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        //  ?[^\s\p{L}\p{N}]+[\r\n]*
        if chars[i] == ' '
            && i + 1 < n
            && !is_space(chars[i + 1])
            && !is_letter(chars[i + 1])
            && !is_number(chars[i + 1])
        {
            let mut j = i + 1;
            while j < n && !is_space(chars[j]) && !is_letter(chars[j]) && !is_number(chars[j]) {
                j += 1;
            }
            while j < n && matches!(chars[j], '\r' | '\n') {
                j += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        if !is_space(chars[i]) && !is_letter(chars[i]) && !is_number(chars[i]) {
            let mut j = i;
            while j < n && !is_space(chars[j]) && !is_letter(chars[j]) && !is_number(chars[j]) {
                j += 1;
            }
            while j < n && matches!(chars[j], '\r' | '\n') {
                j += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        // \s*[\r\n]+
        if is_space(chars[i]) {
            let mut j = i;
            while j < n && is_space(chars[j]) && !matches!(chars[j], '\r' | '\n') {
                j += 1;
            }
            if j < n && matches!(chars[j], '\r' | '\n') {
                while j < n && matches!(chars[j], '\r' | '\n') {
                    j += 1;
                }
                out.push(chars[i..j].iter().collect());
                i = j;
                continue;
            }
            // \s+(?!\S) / \s+
            let mut k = i;
            while k < n && is_space(chars[k]) {
                k += 1;
            }
            if k - i > 1 && k < n {
                out.push(chars[i..k - 1].iter().collect());
                i = k - 1;
            } else {
                out.push(chars[i..k].iter().collect());
                i = k;
            }
            continue;
        }

        out.push(chars[i].to_string());
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_splits_words() {
        let p = pre_tokenize("Hello world!", PreType::Gpt2);
        assert!(p.iter().any(|s| s.contains("Hello")));
        assert!(p.iter().any(|s| s.contains("world")));
    }

    /// llama.cpp names the GPT-2 pre-tokenizer "gpt-2" (`ggml-vocab-gpt-2.gguf`); without the
    /// alias it fell through to the Llama-3 default (digit groups, `\p{N}` without leading space).
    #[test]
    fn gpt_2_alias_resolves_like_gpt2() {
        assert_eq!(
            PreType::from_gguf_pre(Some("gpt-2")),
            PreType::from_gguf_pre(Some("gpt2"))
        );
        assert_eq!(PreType::from_gguf_pre(Some("gpt-2")), PreType::Gpt2);
        assert_eq!(
            pre_tokenize("ied 4 ½ months 3333", PreType::from_gguf_pre(Some("gpt-2"))),
            pre_tokenize("ied 4 ½ months 3333", PreType::Gpt2)
        );
    }

    #[test]
    fn llama3_digit_groups() {
        let p = pre_tokenize("12345", PreType::Llama3);
        // 1–3 digit chunks
        assert!(p.iter().all(|s| s.chars().all(|c| c.is_ascii_digit())));
        let joined: String = p.concat();
        assert_eq!(joined, "12345");
        assert!(p.iter().all(|s| s.len() <= 3));
    }
    /// E1: the supported names and their schemes, unchanged from before except `llama-bpe`
    /// (llama.cpp `LLAMA_VOCAB_PRE_TYPE_LLAMA3`, the old silent fallback's answer).
    #[test]
    fn try_from_gguf_pre_known_names() {
        use PreType::*;
        let table: &[(&str, PreType)] = &[
            ("default", Gpt2),
            ("gpt2", Gpt2),
            ("gpt-2", Gpt2),
            ("mpt", Gpt2),
            ("olmo", Gpt2),
            ("jais", Gpt2),
            ("trillion", Gpt2),
            ("granite-docling", Gpt2),
            ("llama3", Llama3),
            ("llama-3", Llama3),
            ("llama-v3", Llama3),
            ("llama-bpe", Llama3),
            ("robotrons", Llama3),
            ("dbrx", Llama3),
            ("smaug", Llama3),
            ("pixtral", Llama3),
            ("falcon3", Llama3),
            ("falcon-h1", Llama3),
            ("midm-2.0", Llama3),
            ("lfm2", Llama3),
            ("jina-v5-nano", Llama3),
            ("chatglm-bpe", Llama3),
            ("chatglm4", Llama3),
            ("qwen2", Qwen2),
            ("stablelm2", Qwen2),
            ("hunyuan", Qwen2),
            ("solar-open", Qwen2),
            ("qwen2vl", Qwen2),
        ];
        for (name, want) in table {
            assert_eq!(
                PreType::try_from_gguf_pre(Some(name)),
                Some(*want),
                "{name}"
            );
        }
        assert_eq!(
            PreType::try_from_gguf_pre(None),
            Some(Gpt2),
            "missing key is GPT-2"
        );
    }

    /// E1: no silent guess. These real or plausible names are not implemented.
    #[test]
    fn try_from_gguf_pre_refuses_unknown_names() {
        for name in [
            "smollm2",
            "qwen35",
            "",
            "LLAMA-BPE",
            "llama-bpe ",
            " qwen2",
            "command-r",
            "deepseek-llm",
            "falcon",
            "starcoder",
            "refact",
            "\u{0}",
            "no-such-scheme",
        ] {
            assert_eq!(PreType::try_from_gguf_pre(Some(name)), None, "{name:?}");
        }
    }

    /// 0.2: `smollm` (SmolLM / SmolLM2 / SmolVLM) is llama.cpp `LLAMA_VOCAB_PRE_TYPE_SMOLLM`;
    /// `smollm2` is not a llama.cpp name and stays refused.
    #[test]
    fn smollm_pre_name_resolves_to_smollm() {
        assert_eq!(
            PreType::try_from_gguf_pre(Some("smollm")),
            Some(PreType::SmolLm)
        );
        assert_eq!(PreType::try_from_gguf_pre(Some("smollm2")), None);
        assert_eq!(PreType::try_from_gguf_pre(Some("SmolLM")), None);
        assert!(!PreType::SmolLm.ignore_merges());
    }

    /// SmolLM = isolate every `\p{N}` character, then the GPT-2 split inside each piece.
    /// Token-id parity with llama.cpp on the real SmolVLM vocabulary is checked by
    /// `real_smolvlm_ids_match_llama_cpp_smollm`.
    #[test]
    fn smollm_isolates_digits_then_splits_like_gpt2() {
        let p = |t: &str| pre_tokenize(t, PreType::SmolLm);
        assert_eq!(p("12345"), ["1", "2", "3", "4", "5"]);
        assert_eq!(p(" 123"), [" ", "1", "2", "3"]);
        assert_eq!(p("x 42 y"), ["x", " ", "4", "2", " y"]);
        assert_eq!(p("3.14"), ["3", ".", "1", "4"]);
        assert_eq!(p("a1b22"), ["a", "1", "b", "2", "2"]);
        // GPT-2 rules still apply away from digits: case-sensitive contractions, leading spaces.
        // GPT-2 contractions are case-sensitive, so "'M" is not one piece.
        assert_eq!(
            p("it's I'M we'll"),
            ["it", "'s", " I", "'", "M", " we", "'ll"]
        );
        assert_eq!(p("Hello world!"), ["Hello", " world", "!"]);
        assert_eq!(p("a  \n\nb"), ["a", "  \n", "\n", "b"]);
        assert_eq!(p("a  \n\nb"), pre_tokenize("a  \n\nb", PreType::Gpt2));
        assert_eq!(p("  "), ["  "]);
        assert_eq!(p(""), Vec::<String>::new());
        // Image placeholder text is ordinary text to the pre-tokenizer.
        assert_eq!(p("<image>"), ["<", "image", ">"]);
        assert_eq!(p("<global-img>"), ["<", "global", "-", "img", ">"]);
        // Unicode numbers are `\p{N}` too; letters with accents stay words.
        assert_eq!(p("½ ² x٣"), ["½", " ", "²", " x", "٣"]);
        assert_eq!(p("café 7"), ["café", " ", "7"]);
        // Without digits, SmolLM and GPT-2 agree.
        for t in ["it's a test", "  spaced\tout\n", "Ünïcödé words?!", "'S"] {
            assert_eq!(p(t), pre_tokenize(t, PreType::Gpt2), "{t:?}");
        }
        // Every split rejoins to the input.
        for t in ["", "1", " 12 3", "<image> 4\n", "🙂 5"] {
            assert_eq!(p(t).concat(), t, "{t:?}");
        }
    }
}
