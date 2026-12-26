//! Live stdout streaming for `artificer run`.
//!
//! The runtime reports each decoded piece through its per-token callback. Those pieces
//! are not always part of the final text: the piece that completes a stop string (or a
//! ChatML turn marker) is reported before the runtime cuts it, and residual
//! `<|im_start|>` / `<|im_end|>` markers are removed from the final text. So the
//! streamer keeps the reported text, works out the prefix that is already committed to
//! the final reply, applies `--hide-thinking` incrementally, holds back leading and
//! trailing whitespace (stdout is trimmed), and writes and flushes only what is new.
//! When generation ends, `finish` writes whatever is still missing compared with the
//! buffered stdout body, so stdout gets exactly the buffered output and one newline.

use std::io::{self, Write};

use artificer_runtime::ThinkHider;

/// Markers removed from the final text by the runtime.
const CONTROL_MARKERS: [&str; 2] = ["<|im_start|>", "<|im_end|>"];

/// Length of the longest suffix of `s` that is a proper prefix of `needle`.
fn partial_suffix(s: &str, needle: &str) -> usize {
    let max = needle.len().saturating_sub(1).min(s.len());
    for k in (1..=max).rev() {
        let at = s.len() - k;
        if s.is_char_boundary(at) && s.as_bytes()[at..] == needle.as_bytes()[..k] {
            return k;
        }
    }
    0
}

/// Byte length of the prefix of the reported text that no later stop, marker or final
/// cleanup can remove.
fn committed_len(seen: &str, stops: &[String]) -> usize {
    let needles = || {
        stops
            .iter()
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .chain(CONTROL_MARKERS)
    };
    let mut cut = seen.len();
    for n in needles() {
        if let Some(i) = seen.find(n) {
            cut = cut.min(i);
        }
    }
    if cut < seen.len() {
        return cut;
    }
    let hold = needles()
        .map(|n| partial_suffix(seen, n))
        .max()
        .unwrap_or(0);
    seen.len() - hold
}

/// ChatML turn marker that the runtime treats as a turn boundary.
const CHAT_START_MARKER: &str = "<|im_start|>";

/// What follows a leading `<|im_start|>`, mirroring the runtime's role-header check.
enum RoleHeader {
    /// Still a possible role line (`assistant\n`, `user\n`, `system\n`).
    Prefix,
    /// A full role line; the value is its byte length including the newline.
    Complete,
    /// Cannot be a role line.
    NotRole,
}

fn role_header(buf: &str) -> RoleHeader {
    const ROLES: [&str; 3] = ["assistant", "user", "system"];
    if buf.is_empty() {
        return RoleHeader::Prefix;
    }
    for role in ROLES {
        if let Some(rest) = buf.strip_prefix(role) {
            if rest.is_empty() {
                return RoleHeader::Prefix;
            }
            if rest.starts_with('\n') {
                return RoleHeader::Complete;
            }
            return RoleHeader::NotRole;
        }
        if role.starts_with(buf) {
            return RoleHeader::Prefix;
        }
    }
    RoleHeader::NotRole
}

/// State of leading `<|im_start|>` handling between reported pieces.
#[derive(Debug, Default)]
enum LeadingMarker {
    #[default]
    None,
    /// A leading marker was swallowed and the text right after it was a role-line
    /// prefix. The runtime buffers that prefix (and later role-line pieces, which are
    /// not reported), so the prefix is not reply text. It is dropped together with the
    /// marker once the next reported text arrives.
    BufferedRolePrefix(String),
}

/// Mirror the runtime swallowing a leading `<|im_start|>` spelled as ordinary pieces.
///
/// The runtime reports those pieces (and any text right after the marker in the same
/// piece) before it checks for the marker (`crates/runtime/src/lib.rs`, the BPE
/// `<|im_start|>` check). When the marker is at the very start of its visible text, it
/// removes the marker and continues generating:
/// - if the text after the marker is a full role line, that line is swallowed too;
/// - if it is still a possible role line (for example `ass`), it is buffered, and later
///   role-line pieces are buffered without being reported, so the next reported text is
///   either the reply or a flushed buffer that starts with the same prefix;
/// - otherwise the text after the marker is reply text.
///
/// Drop the same text from `seen` so the reply keeps streaming and no partial role line
/// leaks. A marker with anything before it, even whitespace, is a turn boundary that
/// ends generation, so it is left in place and `committed_len` cuts there.
/// Returns the number of leading bytes removed.
fn swallow_leading_markers(seen: &mut String, state: &mut LeadingMarker) -> usize {
    let mut removed = 0;
    loop {
        if let LeadingMarker::BufferedRolePrefix(prefix) = state {
            let Some(after) = seen.strip_prefix(CHAT_START_MARKER) else {
                *state = LeadingMarker::None;
                continue;
            };
            // Still only the marker and the buffered prefix: keep holding.
            if after.len() <= prefix.len() {
                break;
            }
            // Still building the role line: keep holding.
            if matches!(role_header(after), RoleHeader::Prefix) {
                break;
            }
            // The runtime never reports the buffered role-line pieces, whether the role
            // line completes or not. So later reported text is reply text (or a flushed
            // buffer that starts with the same prefix) and is kept in full. Only the
            // marker and the buffered prefix are dropped.
            let drop = CHAT_START_MARKER.len() + prefix.len();
            seen.drain(..drop);
            removed += drop;
            *state = LeadingMarker::None;
            continue;
        }
        let Some(after) = seen.strip_prefix(CHAT_START_MARKER) else {
            break;
        };
        let drop = match role_header(after) {
            RoleHeader::Prefix => {
                *state = LeadingMarker::BufferedRolePrefix(after.to_owned());
                break;
            }
            // The role line and anything after its newline in the same piece are
            // swallowed together by the runtime.
            RoleHeader::Complete => seen.len(),
            RoleHeader::NotRole => CHAT_START_MARKER.len(),
        };
        seen.drain(..drop);
        removed += drop;
    }
    removed
}

/// Streams committed reply text to a writer, flushing after every write.
pub struct RunStreamer<W: Write> {
    out: W,
    stops: Vec<String>,
    hide: bool,
    hider: Option<ThinkHider>,
    /// Leading `<|im_start|>` handling across reported pieces.
    leading: LeadingMarker,
    /// All text reported by the callback so far.
    seen: String,
    /// Bytes of `seen` already passed on as committed.
    passed: usize,
    /// Committed visible text (after hiding) not written yet, including whitespace
    /// held back for trimming.
    pending: String,
    /// Leading whitespace is dropped until the first non-whitespace character.
    started: bool,
    /// Trimmed visible text written so far.
    written: String,
    broken: bool,
}

impl<W: Write> RunStreamer<W> {
    /// `implicit_open`: the prompt ended inside an open `<think>`.
    pub fn new(out: W, stops: Vec<String>, hide: bool, implicit_open: bool) -> Self {
        Self {
            out,
            stops,
            hide,
            hider: hide.then(|| ThinkHider::new(implicit_open)),
            leading: LeadingMarker::None,
            seen: String::new(),
            passed: 0,
            pending: String::new(),
            started: false,
            written: String::new(),
            broken: false,
        }
    }

    /// One decoded piece from the generation callback.
    pub fn push(&mut self, piece: &str) -> io::Result<()> {
        self.seen.push_str(piece);
        let removed = swallow_leading_markers(&mut self.seen, &mut self.leading);
        self.passed = self.passed.saturating_sub(removed);
        let committed = committed_len(&self.seen, &self.stops);
        if committed <= self.passed {
            return Ok(());
        }
        let delta = self.seen[self.passed..committed].to_owned();
        self.passed = committed;
        let shown = match self.hider.as_mut() {
            Some(h) => h.push(&delta),
            None => delta,
        };
        self.pending.push_str(&shown);
        self.emit_pending()
    }

    /// Generation finished: `body` is the buffered stdout body (already trimmed by the
    /// caller or not); write whatever of it is still missing, then the trailing newline.
    pub fn finish(&mut self, body: &str) -> io::Result<()> {
        let body = body.trim().to_owned();
        if let Some(rest) = body.strip_prefix(self.written.as_str()) {
            let rest = rest.to_owned();
            self.write(&rest)?;
        } else {
            // Streamed text must always be a prefix of the final body.
            debug_assert!(false, "streamed stdout is not a prefix of the final body");
        }
        self.write("\n")
    }

    /// Whether `--hide-thinking` is on for this stream.
    pub fn hide_thinking(&self) -> bool {
        self.hide
    }

    fn emit_pending(&mut self) -> io::Result<()> {
        if !self.started {
            let lead = self.pending.trim_start().len();
            if lead == 0 {
                return Ok(());
            }
            self.started = true;
            self.pending.drain(..self.pending.len() - lead);
        }
        let keep = self.pending.trim_end().len();
        if keep == 0 {
            return Ok(());
        }
        let chunk: String = self.pending.drain(..keep).collect();
        self.written.push_str(&chunk);
        self.write(&chunk)
    }

    fn write(&mut self, s: &str) -> io::Result<()> {
        if self.broken || s.is_empty() {
            return Ok(());
        }
        match self
            .out
            .write_all(s.as_bytes())
            .and_then(|()| self.out.flush())
        {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::BrokenPipe => {
                self.broken = true;
                Ok(())
            }
            Err(e) => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone, Default)]
    struct Recorder {
        bytes: Rc<RefCell<Vec<u8>>>,
        flushes: Rc<RefCell<usize>>,
        writes: Rc<RefCell<usize>>,
        fail: Option<io::ErrorKind>,
    }

    impl Write for Recorder {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if let Some(kind) = self.fail {
                return Err(io::Error::from(kind));
            }
            self.bytes.borrow_mut().extend_from_slice(buf);
            *self.writes.borrow_mut() += 1;
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            if let Some(kind) = self.fail {
                return Err(io::Error::from(kind));
            }
            *self.flushes.borrow_mut() += 1;
            Ok(())
        }
    }

    fn stops() -> Vec<String> {
        vec!["\nUSER:".into(), "<|im_end|>".into(), "<|im_start|>".into()]
    }

    /// Feed pieces, finish with `final_text`, return (bytes, writes, flushes).
    fn run(
        pieces: &[&str],
        final_text: &str,
        hide: bool,
        implicit: bool,
        finish: FinishReason,
        stops: Vec<String>,
    ) -> (String, usize, usize) {
        let rec = Recorder::default();
        let mut s = RunStreamer::new(rec.clone(), stops, hide, implicit);
        for p in pieces {
            s.push(p).unwrap();
        }
        let body = run_body(final_text, hide, implicit, finish);
        s.finish(&body).unwrap();
        let bytes = String::from_utf8(rec.bytes.borrow().clone()).unwrap();
        let w = *rec.writes.borrow();
        let f = *rec.flushes.borrow();
        (bytes, w, f)
    }

    fn run_body(text: &str, hide: bool, implicit: bool, finish: FinishReason) -> String {
        let body = if hide {
            hide_thinking(text, implicit, finish)
        } else {
            text.to_owned()
        };
        body.trim().to_owned()
    }

    use artificer_runtime::{hide_thinking, FinishReason};

    #[test]
    fn each_emitted_chunk_is_flushed_and_output_matches_buffered() {
        let pieces = ["Hello", " there", " friend", "!"];
        let (bytes, writes, flushes) = run(
            &pieces,
            "Hello there friend!",
            false,
            false,
            FinishReason::Length,
            stops(),
        );
        assert_eq!(bytes, "Hello there friend!\n");
        assert!(
            writes >= 4,
            "expected several incremental writes, got {writes}"
        );
        assert_eq!(writes, flushes, "every write is flushed");
    }

    #[test]
    fn multibyte_characters_are_written_whole() {
        // The runtime decoder hands over whole characters; each write must be valid UTF-8.
        let pieces = ["caf", "\u{e9}", " ", "\u{4f60}", "\u{597d}", " \u{1f600}"];
        let (bytes, _, _) = run(
            &pieces,
            "caf\u{e9} \u{4f60}\u{597d} \u{1f600}",
            false,
            false,
            FinishReason::Stop,
            stops(),
        );
        assert_eq!(bytes, "caf\u{e9} \u{4f60}\u{597d} \u{1f600}\n");
    }

    #[test]
    fn leading_and_trailing_whitespace_are_trimmed_like_buffered_output() {
        let pieces = ["\n", "\n  ", "Hi", " ", "\n", "there", "  ", "\n\n"];
        let (bytes, _, _) = run(
            &pieces,
            "\n\n  Hi \nthere  \n\n",
            false,
            false,
            FinishReason::Stop,
            stops(),
        );
        assert_eq!(bytes, "Hi \nthere\n");
    }

    #[test]
    fn empty_reply_still_ends_with_one_newline() {
        let (bytes, _, _) = run(
            &["  ", "\n"],
            "  \n",
            false,
            false,
            FinishReason::Stop,
            stops(),
        );
        assert_eq!(bytes, "\n");
    }

    #[test]
    fn stop_string_split_across_pieces_is_never_shown() {
        // The runtime reports the pieces that complete a stop string, then cuts it.
        let pieces = ["Answer", " done", "\nUS", "ER:", " next"];
        let rec = Recorder::default();
        let mut s = RunStreamer::new(rec.clone(), stops(), false, false);
        for p in &pieces[..4] {
            s.push(p).unwrap();
            let so_far = String::from_utf8(rec.bytes.borrow().clone()).unwrap();
            assert!(!so_far.contains("US"), "partial stop leaked: {so_far:?}");
        }
        s.finish("Answer done").unwrap();
        let bytes = String::from_utf8(rec.bytes.borrow().clone()).unwrap();
        assert_eq!(bytes, "Answer done\n");
    }

    #[test]
    fn partial_stop_prefix_that_turns_out_to_be_text_is_released() {
        let pieces = ["a", "\nUS", "age"];
        let (bytes, _, _) = run(
            &pieces,
            "a\nUSage",
            false,
            false,
            FinishReason::Length,
            stops(),
        );
        assert_eq!(bytes, "a\nUSage\n");
    }

    #[test]
    fn hide_thinking_streams_the_answer_after_the_close_tag() {
        let pieces = [
            "<think>",
            "plan",
            "</think>",
            "\n\n",
            "The",
            " sky",
            " is blue.",
            "\n",
        ];
        let (bytes, writes, _) = run(
            &pieces,
            "<think>plan</think>\n\nThe sky is blue.\n",
            true,
            false,
            FinishReason::Stop,
            stops(),
        );
        assert_eq!(bytes, "The sky is blue.\n");
        assert!(writes >= 3, "answer should stream in pieces, got {writes}");
    }

    #[test]
    fn hide_thinking_implicit_open_matches_buffered() {
        let pieces = ["reasoning", "</think>", "Answer", " here"];
        let (bytes, _, _) = run(
            &pieces,
            "reasoning</think>Answer here",
            true,
            true,
            FinishReason::Stop,
            stops(),
        );
        assert_eq!(bytes, "Answer here\n");
    }

    #[test]
    fn broken_pipe_stops_writing_without_error() {
        let rec = Recorder {
            fail: Some(io::ErrorKind::BrokenPipe),
            ..Recorder::default()
        };
        let mut s = RunStreamer::new(rec, stops(), false, false);
        s.push("Hello").unwrap();
        s.push(" world").unwrap();
        assert!(s.broken);
        s.finish("Hello world").unwrap();
    }

    #[test]
    fn other_write_errors_are_reported() {
        let rec = Recorder {
            fail: Some(io::ErrorKind::PermissionDenied),
            ..Recorder::default()
        };
        let mut s = RunStreamer::new(rec, stops(), false, false);
        let err = s.push("Hello").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn text_held_back_by_the_runtime_is_settled_at_finish() {
        // Leading ChatML marker spelled as pieces is reported, then dropped by the runtime.
        // The role line that follows is buffered by the runtime and not reported.
        let pieces = ["<|im_start|>", "Real answer"];
        let (bytes, _, _) = run(
            &pieces,
            "Real answer",
            false,
            false,
            FinishReason::Stop,
            stops(),
        );
        assert_eq!(bytes, "Real answer\n");
    }

    /// Bytes written so far by a recorder.
    fn written(rec: &Recorder) -> String {
        String::from_utf8(rec.bytes.borrow().clone()).unwrap()
    }

    #[test]
    fn swallowed_leading_marker_split_across_pieces_keeps_streaming() {
        let rec = Recorder::default();
        let mut s = RunStreamer::new(rec.clone(), stops(), false, false);
        for p in ["<|im_", "start|>", "Real", " answer", " here"] {
            s.push(p).unwrap();
        }
        let before_finish = written(&rec);
        assert_eq!(before_finish, "Real answer here");
        s.finish("Real answer here").unwrap();
        assert_eq!(written(&rec), "Real answer here\n");
    }

    #[test]
    fn swallowed_leading_marker_without_role_line_keeps_streaming() {
        let rec = Recorder::default();
        let mut s = RunStreamer::new(rec.clone(), stops(), false, false);
        for p in ["<|im_start|>", "Hello", " world"] {
            s.push(p).unwrap();
        }
        assert_eq!(written(&rec), "Hello world");
        s.finish("Hello world").unwrap();
        assert_eq!(written(&rec), "Hello world\n");
    }

    #[test]
    fn swallowed_leading_marker_with_role_line_split_across_pieces() {
        let rec = Recorder::default();
        let mut s = RunStreamer::new(rec.clone(), stops(), false, false);
        // The partial role line arrives in the marker piece; the rest of the role line
        // is buffered by the runtime and not reported.
        for p in ["<|im_start|>ass", "Answer", " yes"] {
            s.push(p).unwrap();
            assert!(!written(&rec).contains("ass"), "role line leaked");
        }
        assert_eq!(written(&rec), "Answer yes");
        s.finish("Answer yes").unwrap();
        assert_eq!(written(&rec), "Answer yes\n");
    }

    #[test]
    fn second_swallowed_leading_marker_keeps_streaming() {
        let rec = Recorder::default();
        let mut s = RunStreamer::new(rec.clone(), stops(), false, false);
        for p in ["<|im_start|>ass", "<|im_start|>us", "Second", " answer"] {
            s.push(p).unwrap();
        }
        assert_eq!(written(&rec), "Second answer");
        s.finish("Second answer").unwrap();
        assert_eq!(written(&rec), "Second answer\n");
    }

    #[test]
    fn marker_after_leading_whitespace_stops_like_the_runtime() {
        // Whitespace before the marker makes it non-leading: the runtime keeps the
        // whitespace and stops, and stdout trims it away.
        let rec = Recorder::default();
        let mut s = RunStreamer::new(rec.clone(), stops(), false, false);
        for p in ["\n", "<|im_start|>", "assistant\n", "ignored"] {
            s.push(p).unwrap();
        }
        assert_eq!(written(&rec), "");
        s.finish("\n").unwrap();
        assert_eq!(written(&rec), "\n");
    }

    #[test]
    fn mid_reply_marker_still_cuts_the_stream() {
        let rec = Recorder::default();
        let mut s = RunStreamer::new(rec.clone(), stops(), false, false);
        for p in ["Hello", " there", "<|im_", "start|>", "assistant\n", "next"] {
            s.push(p).unwrap();
        }
        assert_eq!(written(&rec), "Hello there");
        s.finish("Hello there").unwrap();
        assert_eq!(written(&rec), "Hello there\n");
    }

    #[test]
    fn swallowed_leading_marker_with_hidden_thinking_streams_answer() {
        let rec = Recorder::default();
        let mut s = RunStreamer::new(rec.clone(), stops(), true, false);
        for p in [
            "<|im_start|>",
            "assistant\n",
            "<think>",
            "plan",
            "</think>",
            "Shown",
            " answer",
        ] {
            s.push(p).unwrap();
        }
        assert_eq!(written(&rec), "Shown answer");
        s.finish("Shown answer").unwrap();
        assert_eq!(written(&rec), "Shown answer\n");
    }
}

#[cfg(test)]
mod leading_marker_role_prefix_tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone, Default)]
    struct Sink(Rc<RefCell<Vec<u8>>>);

    impl Write for Sink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.borrow_mut().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn text(s: &Sink) -> String {
        String::from_utf8(s.0.borrow().clone()).unwrap()
    }

    fn stops() -> Vec<String> {
        vec!["\nUSER:".into(), "<|im_end|>".into(), "<|im_start|>".into()]
    }

    /// Returns (written before finish, written after finish).
    fn drive(pieces: &[&str], final_text: &str, hide: bool) -> (String, String) {
        let sink = Sink::default();
        let mut s = RunStreamer::new(sink.clone(), stops(), hide, false);
        for p in pieces {
            s.push(p).unwrap();
        }
        let before = text(&sink);
        s.finish(final_text).unwrap();
        (before, text(&sink))
    }

    #[test]
    fn partial_role_in_marker_piece_is_not_leaked_and_reply_streams() {
        let (before, after) = drive(
            &["<|im_start|>ass", "Real", " answer"],
            "Real answer",
            false,
        );
        assert_eq!(before, "Real answer");
        assert_eq!(after, "Real answer\n");
    }

    #[test]
    fn role_name_without_newline_in_marker_piece_is_not_leaked() {
        let (before, after) = drive(
            &["<|im_start|>assistant", "Real", " answer"],
            "Real answer",
            false,
        );
        assert_eq!(before, "Real answer");
        assert_eq!(after, "Real answer\n");
    }

    #[test]
    fn flushed_role_buffer_after_partial_role_is_kept_once() {
        // Buffered "ass" then "embly": not a role line, so the runtime flushes "assembly".
        let (before, after) = drive(
            &["<|im_start|>ass", "assembly", " grows"],
            "assembly grows",
            false,
        );
        assert_eq!(before, "assembly grows");
        assert_eq!(after, "assembly grows\n");
    }

    #[test]
    fn partial_role_in_marker_piece_with_hidden_thinking() {
        let (before, after) = drive(
            &[
                "<|im_start|>us",
                "<think>",
                "plan",
                "</think>",
                "Shown",
                " answer",
            ],
            "Shown answer",
            true,
        );
        assert_eq!(before, "Shown answer");
        assert_eq!(after, "Shown answer\n");
    }

    #[test]
    fn buffered_partial_role_holds_until_more_text_or_finish() {
        let (before, after) = drive(&["<|im_start|>ass"], "", false);
        assert_eq!(before, "");
        assert_eq!(after, "\n");
    }
}

#[cfg(test)]
mod reply_continuing_role_prefix_tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone, Default)]
    struct Sink(Rc<RefCell<Vec<u8>>>);

    impl Write for Sink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.borrow_mut().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn stops() -> Vec<String> {
        vec!["\nUSER:".into(), "<|im_end|>".into(), "<|im_start|>".into()]
    }

    /// Returns (written before finish, written after finish).
    fn drive(pieces: &[&str], final_text: &str) -> (String, String) {
        let sink = Sink::default();
        let mut s = RunStreamer::new(sink.clone(), stops(), false, false);
        for p in pieces {
            s.push(p).unwrap();
        }
        let before = String::from_utf8(sink.0.borrow().clone()).unwrap();
        s.finish(final_text).unwrap();
        let after = String::from_utf8(sink.0.borrow().clone()).unwrap();
        (before, after)
    }

    #[test]
    fn reply_completing_buffered_assistant_prefix_is_kept() {
        let (before, after) = drive(&["<|im_start|>ass", "istant\n", "Hello"], "istant\nHello");
        assert_eq!(before, "istant\nHello");
        assert_eq!(after, "istant\nHello\n");
    }

    #[test]
    fn reply_completing_buffered_user_prefix_is_kept() {
        let (before, after) = drive(&["<|im_start|>u", "ser\nnext"], "ser\nnext");
        assert_eq!(before, "ser\nnext");
        assert_eq!(after, "ser\nnext\n");
    }

    #[test]
    fn reply_with_carriage_return_after_buffered_prefix_is_kept() {
        let (before, after) = drive(
            &["<|im_start|>ass", "istant\r\n", "Hello"],
            "istant\r\nHello",
        );
        assert_eq!(before, "istant\r\nHello");
        assert_eq!(after, "istant\r\nHello\n");
    }

    #[test]
    fn reply_spelling_role_line_after_marker_only_is_kept() {
        // After a marker with nothing after it, the runtime buffers the role line
        // without reporting it, so a reported "assistant\n" is reply text.
        let (before, after) = drive(
            &["<|im_start|>", "assistant\n", "Hello"],
            "assistant\nHello",
        );
        assert_eq!(before, "assistant\nHello");
        assert_eq!(after, "assistant\nHello\n");
    }

    #[test]
    fn role_line_in_the_marker_piece_is_dropped_with_its_remainder() {
        let (before, after) = drive(
            &["<|im_start|>assistant\n", "Real", " answer"],
            "Real answer",
        );
        assert_eq!(before, "Real answer");
        assert_eq!(after, "Real answer\n");
        let (before, after) = drive(&["<|im_start|>assistant\nDropped", "Real"], "Real");
        assert_eq!(before, "Real");
        assert_eq!(after, "Real\n");
    }

    #[test]
    fn flushed_buffer_completing_role_text_is_kept_once() {
        // Buffered "assistant" then "\nHello": the runtime treats the buffer as a full
        // role line and swallows it, so nothing is reported. A flushed buffer is never a
        // complete role line, so reported text after the prefix is kept.
        let (before, after) = drive(&["<|im_start|>assistant", "\nHello"], "Hello");
        assert_eq!(after, "Hello\n");
        let _ = before;
    }
}
