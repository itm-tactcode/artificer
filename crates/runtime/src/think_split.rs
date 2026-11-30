//! Text-level `<think>…</think>` split, matching `desktop/dist/thinking.js`.
//!
//! A leading `<think>` opener is optional when the prompt already opened thinking
//! (`implicit_open`): the reply starts inside the block and only `</think>` appears.
//! Like thinking.js (and unlike the server's `summary_from_output`), a bare `</think>`
//! with no opener and `implicit_open == false` still ends a thinking section: the text
//! before the first `</think>` is thinking. Used by `artificer run --hide-thinking` to
//! drop the thinking from stdout.
//!
//! [`ThinkHider`] streams the same result: its concatenated output always equals
//! [`hide_thinking`] on the whole text.

use crate::FinishReason;

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

/// Parse state of a (possibly incomplete) reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkState {
    /// No thinking section (`thinking` is empty).
    None,
    /// Still inside the thinking (no `</think>` yet).
    Open,
    /// `</think>` seen; `answer` is what follows it.
    Closed,
}

/// Result of [`split_thinking`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkSplit {
    pub thinking: String,
    pub answer: String,
    pub state: ThinkState,
    /// The visible text started with `<think>` (after leading whitespace).
    pub explicit: bool,
    /// Held back: the text so far is a proper prefix of `<think>` and may still
    /// become an opener. Only set while [`ThinkState::None`].
    pub held: bool,
}

/// Length of the longest suffix of `s` that is a proper prefix of `tag`.
fn partial_tag_suffix(s: &str, tag: &str) -> usize {
    let max = tag.len().saturating_sub(1).min(s.len());
    for k in (1..=max).rev() {
        // Tags are ASCII, so byte slices are char-aligned.
        if s.as_bytes().ends_with(&tag.as_bytes()[..k]) {
            return k;
        }
    }
    0
}

/// Incremental split of a reply. `implicit_open` is [`crate::GenerateOutput::prompt_opens_think`].
pub fn split_thinking(text: &str, implicit_open: bool) -> ThinkSplit {
    let lead = text.trim_start();
    let explicit = lead.starts_with(OPEN);
    let body = if explicit { &lead[OPEN.len()..] } else { text };
    if let Some(end) = body.find(CLOSE) {
        let thinking = body[..end].trim().to_owned();
        let answer = body[end + CLOSE.len()..].trim_start().to_owned();
        if thinking.is_empty() {
            return ThinkSplit {
                thinking,
                answer,
                state: ThinkState::None,
                explicit,
                held: false,
            };
        }
        return ThinkSplit {
            thinking,
            answer,
            state: ThinkState::Closed,
            explicit,
            held: false,
        };
    }
    if explicit || implicit_open {
        let cut = partial_tag_suffix(body, CLOSE);
        let open = body[..body.len() - cut].trim().to_owned();
        // While streaming an implicit-open reply, a lone "<" might be the start of "</think>".
        if !explicit && open.is_empty() {
            return ThinkSplit {
                thinking: String::new(),
                answer: String::new(),
                state: ThinkState::Open,
                explicit: false,
                held: false,
            };
        }
        return ThinkSplit {
            thinking: open,
            answer: String::new(),
            state: ThinkState::Open,
            explicit,
            held: false,
        };
    }
    // A reply that so far is only "<th" may still become "<think>": hold it back.
    if !lead.is_empty() && OPEN.starts_with(lead) {
        return ThinkSplit {
            thinking: String::new(),
            answer: String::new(),
            state: ThinkState::None,
            explicit: false,
            held: true,
        };
    }
    ThinkSplit {
        thinking: String::new(),
        answer: text.to_owned(),
        state: ThinkState::None,
        explicit: false,
        held: false,
    }
}

/// Final split once the stream has ended.
///
/// An implicit-open reply that ended normally ([`FinishReason::Stop`]) without ever
/// closing its thinking was not thinking: the text is the answer. At the token
/// limit or a user cancel, an open thinking stays thinking (hidden).
pub fn final_split_thinking(text: &str, implicit_open: bool, finish: FinishReason) -> ThinkSplit {
    let p = split_thinking(text, implicit_open);
    if p.state == ThinkState::Open && !p.explicit && finish == FinishReason::Stop {
        return ThinkSplit {
            thinking: String::new(),
            answer: text.trim_start().to_owned(),
            state: ThinkState::None,
            explicit: false,
            held: false,
        };
    }
    if p.state == ThinkState::Open && p.thinking.is_empty() {
        return ThinkSplit {
            thinking: String::new(),
            answer: String::new(),
            state: ThinkState::None,
            explicit: p.explicit,
            held: false,
        };
    }
    if p.held {
        return ThinkSplit {
            thinking: String::new(),
            answer: text.to_owned(),
            state: ThinkState::None,
            explicit: false,
            held: false,
        };
    }
    p
}

/// Visible (non-thinking) text after applying the final-split rules.
pub fn hide_thinking(text: &str, implicit_open: bool, finish: FinishReason) -> String {
    final_split_thinking(text, implicit_open, finish).answer
}

/// Incremental filter: holds back thinking and partial tags, emits the answer as
/// soon as it is committed. [`ThinkHider::finish`] applies the final-split rules
/// and flushes any remaining answer.
///
/// Latency: with `implicit_open == false` and no `<think>` opener, nothing is emitted
/// until a `</think>` appears or the stream ends, because under the thinking.js rule a
/// later bare `</think>` turns all earlier text into thinking. On a plain (non-thinking)
/// model the whole reply therefore arrives at [`ThinkHider::finish`]. If live streaming
/// for plain models is ever needed, switch to the server rule (`summary_from_output`):
/// a close only counts after an explicit or implicit opener.
#[derive(Debug)]
pub struct ThinkHider {
    implicit_open: bool,
    buf: String,
    emitted: String,
}

impl ThinkHider {
    pub fn new(implicit_open: bool) -> Self {
        Self {
            implicit_open,
            buf: String::new(),
            emitted: String::new(),
        }
    }

    /// Absorb one chunk; return any newly committed answer text (empty if still
    /// inside thinking, or if the chunk is a partial tag).
    pub fn push(&mut self, chunk: &str) -> String {
        self.buf.push_str(chunk);
        let p = split_thinking(&self.buf, self.implicit_open);
        // With no opener and no implicit open, any later `</think>` turns everything
        // before it into thinking, so nothing is committed until one is seen (or the
        // stream ends).
        if !self.implicit_open && !p.explicit && !self.buf.contains(CLOSE) {
            return String::new();
        }
        self.take_new(&committed_visible(&p))
    }

    /// End of stream: apply [`final_split_thinking`] and return any not-yet-emitted
    /// answer.
    pub fn finish(mut self, finish: FinishReason) -> String {
        let visible = final_split_thinking(&self.buf, self.implicit_open, finish).answer;
        self.take_new(&visible)
    }
}

fn committed_visible(p: &ThinkSplit) -> String {
    if p.held || p.state == ThinkState::Open {
        String::new()
    } else {
        p.answer.clone()
    }
}

impl ThinkHider {
    fn take_new(&mut self, visible: &str) -> String {
        // Committed text only ever grows; emitting a non-prefix would print text the
        // one-shot split hides.
        debug_assert!(
            visible.starts_with(&self.emitted),
            "ThinkHider emitted {:?}, final visible {:?}",
            self.emitted,
            visible
        );
        if !visible.starts_with(&self.emitted) {
            return String::new();
        }
        let new = visible[self.emitted.len()..].to_owned();
        self.emitted.push_str(&new);
        new
    }
}

/// Push each chunk through [`ThinkHider`] and finish; the concatenation is the
/// hidden/stripped stdout body (before the CLI's trailing `trim`).
pub fn hide_thinking_chunks<I, S>(chunks: I, implicit_open: bool, finish: FinishReason) -> String
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut h = ThinkHider::new(implicit_open);
    let mut out = String::new();
    for c in chunks {
        out.push_str(&h.push(c.as_ref()));
    }
    out.push_str(&h.finish(finish));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hide_on(text: &str, implicit: bool, finish: FinishReason) -> String {
        hide_thinking(text, implicit, finish)
    }

    #[test]
    fn flag_off_is_the_callers_problem() {
        // hide_thinking is only used when the flag is on. The identity case:
        // no tags, any implicit/finish, equals the input (the CLI then trims).
        let s = "Hello there. 1 < 2 and that's fine.";
        assert_eq!(hide_on(s, false, FinishReason::Stop), s);
        assert_eq!(hide_on(s, true, FinishReason::Stop), s);
    }

    #[test]
    fn no_tags_unchanged() {
        let s = "Hello there. 1 < 2 and that's fine.";
        assert_eq!(hide_on(s, false, FinishReason::Stop), s);
        assert_eq!(
            hide_thinking_chunks(
                ["Hel", "lo there. 1 < 2 and that's fine."],
                false,
                FinishReason::Stop
            ),
            s
        );
    }

    #[test]
    fn explicit_think_block_stripped() {
        let s = "<think>\nplan it\n</think>\n\nThe sky is blue.";
        assert_eq!(hide_on(s, false, FinishReason::Stop), "The sky is blue.");
        assert_eq!(
            hide_on("  <think>plan</think>Answer", true, FinishReason::Stop),
            "Answer"
        );
    }

    #[test]
    fn bare_close_with_implicit_open() {
        let s = "We need a factorial.\nUse a loop.\n</think>\n```python\ndef f(n): ...\n```";
        assert_eq!(
            hide_on(s, true, FinishReason::Stop),
            "```python\ndef f(n): ...\n```"
        );
    }

    #[test]
    fn empty_think_block_leaves_the_answer() {
        assert_eq!(
            hide_on(
                "<think>\n\n</think>\n\nJust the answer.",
                false,
                FinishReason::Stop
            ),
            "Just the answer."
        );
    }

    #[test]
    fn unterminated_explicit_think_is_hidden() {
        assert_eq!(
            hide_on("<think>step 1, step 2", false, FinishReason::Stop),
            ""
        );
        assert_eq!(
            hide_on("<think>half a thought", false, FinishReason::Length),
            ""
        );
        assert_eq!(
            hide_on("<think>half a thought", false, FinishReason::Cancelled),
            ""
        );
    }

    #[test]
    fn unterminated_implicit_is_answer_on_stop_and_hidden_on_cap() {
        let s = "Let me think about blue light scattering";
        assert_eq!(hide_on(s, true, FinishReason::Stop), s);
        assert_eq!(hide_on(s, true, FinishReason::Length), "");
        assert_eq!(hide_on(s, true, FinishReason::Cancelled), "");
    }

    #[test]
    fn tags_split_across_chunks_explicit() {
        let out = hide_thinking_chunks(
            ["<thi", "nk>\nsecret plan\n</th", "ink>\nanswer"],
            false,
            FinishReason::Stop,
        );
        assert_eq!(out, "answer");
        // Same as the one-shot hide.
        assert_eq!(
            out,
            hide_on(
                "<think>\nsecret plan\n</think>\nanswer",
                false,
                FinishReason::Stop
            )
        );
    }

    #[test]
    fn tags_split_across_chunks_bare_close() {
        let out = hide_thinking_chunks(
            ["reason", "ing...</thi", "nk>\nThe answer."],
            true,
            FinishReason::Stop,
        );
        assert_eq!(out, "The answer.");
    }

    #[test]
    fn partial_open_tag_is_held_then_released_if_not_a_tag() {
        let mut h = ThinkHider::new(false);
        assert_eq!(h.push("<th"), "");
        // Not an opener, but a later bare "</think>" could still make it thinking,
        // so it is only released at the end of the stream.
        assert_eq!(h.push("is is text"), "");
        assert_eq!(h.finish(FinishReason::Stop), "<this is text");
    }

    #[test]
    fn partial_open_tag_at_end_of_stream_is_shown() {
        // finalSplit of a held prefix at any finish reason shows the raw text
        // (it never became a think block).
        assert_eq!(hide_on("<th", false, FinishReason::Length), "<th");
        assert_eq!(hide_on("<th", false, FinishReason::Stop), "<th");
    }

    #[test]
    fn flag_on_vs_off_body() {
        let raw = "<think>plan</think>\nanswer\n";
        // Off: the caller prints raw.trim(). On: the stripped answer, then trim.
        assert_eq!(raw.trim(), "<think>plan</think>\nanswer");
        assert_eq!(hide_on(raw, false, FinishReason::Stop).trim(), "answer");
    }
    /// Every way of cutting `text` into two or three chunks gives the one-shot result.
    fn assert_chunked_matches(text: &str, implicit: bool, finish: FinishReason) {
        let want = hide_on(text, implicit, finish);
        let cuts: Vec<usize> = (0..=text.len())
            .filter(|&i| text.is_char_boundary(i))
            .collect();
        for &a in &cuts {
            for &b in cuts.iter().filter(|&&b| b >= a) {
                let got =
                    hide_thinking_chunks([&text[..a], &text[a..b], &text[b..]], implicit, finish);
                assert_eq!(got, want, "text {text:?} cuts {a},{b} implicit {implicit}");
            }
        }
    }

    #[test]
    fn split_close_without_opener_does_not_leak() {
        // Repro.
        assert_eq!(
            hide_thinking_chunks(["hello</th", "ink>answer"], false, FinishReason::Stop),
            "answer"
        );
        assert_eq!(
            hide_on("hello</think>answer", false, FinishReason::Stop),
            "answer"
        );
    }

    #[test]
    fn mid_text_open_is_text_streamed_or_not() {
        let s = "a <think> b";
        assert_eq!(hide_on(s, false, FinishReason::Stop), s);
        assert_eq!(
            hide_thinking_chunks(["a <th", "ink> b"], false, FinishReason::Stop),
            s
        );
    }

    #[test]
    fn stray_close_without_opener_matches_thinking_js() {
        // Text before the first bare close is thinking (thinking.js), even with
        // implicit_open false; the server's summary_from_output would keep it.
        assert_eq!(
            hide_on("plan</think>\nanswer", false, FinishReason::Stop),
            "answer"
        );
        assert_eq!(
            hide_on("</think>answer", false, FinishReason::Stop),
            "answer"
        );
    }

    #[test]
    fn multiple_and_nested_blocks_split_on_first_close() {
        assert_eq!(
            hide_on(
                "<think>a</think>b<think>c</think>d",
                false,
                FinishReason::Stop
            ),
            "b<think>c</think>d"
        );
        assert_eq!(
            hide_on(
                "<think>a<think>b</think>c</think>d",
                false,
                FinishReason::Stop
            ),
            "c</think>d"
        );
    }

    #[test]
    fn chunked_always_matches_one_shot() {
        let cases = [
            "hello</think>answer",
            "a <think> b",
            "plain text, 1 < 2",
            "  <think>plan</think>  answer",
            "<think>a</think>b<think>c</think>d",
            "<think>a<think>b</think>c</think>d",
            "</think>x",
            "<thinking about it",
            "<think>never closed",
            "reasoning only",
        ];
        for text in cases {
            for implicit in [false, true] {
                for finish in [
                    FinishReason::Stop,
                    FinishReason::Length,
                    FinishReason::Cancelled,
                ] {
                    assert_chunked_matches(text, implicit, finish);
                }
            }
        }
    }
}
