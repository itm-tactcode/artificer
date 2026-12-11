//! Summarizer capture: NEW tests only, in their own file so no existing test
//! is touched. Every newest-tier fact was never written into
//! the summary at its first compression. Without a model, these tests check what the model
//! is *given* after a stage-4-style compression: the facts freshly added in the later turns
//! (including a changed value) are in the summarizer's input, on both paths (the first
//! compression, and the summary of the earlier summary), and the prompt asks for capture,
//! with the newer value replacing the older one. The real-model check is the gated test in
//! crates/cli/tests/summarizer_capture.rs.

use super::*;

/// Words as tokens; each rendered message costs 4 more, the generation prompt 3 (the same
/// counter the other compress tests use).
struct Words {
    n_ctx: usize,
}

fn words(s: &str) -> usize {
    s.split_whitespace().count()
}

impl Counter for Words {
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn count_prompt(&self, m: &[ChatMessage]) -> Result<usize, String> {
        Ok(3 + m
            .iter()
            .map(|m| 4 + words(m.content.as_deref().unwrap_or("")))
            .sum::<usize>())
    }
    fn count_text(&self, t: &str) -> usize {
        words(t)
    }
    fn head_tail(&self, t: &str, h: usize, tl: usize) -> (String, String) {
        let w: Vec<&str> = t.split_whitespace().collect();
        (w[..h].join(" "), w[w.len() - tl..].join(" "))
    }
}

/// The summary a stage-3 compression left (the client sends it back as the earlier summary).
const STAGE3: &str =
    "FACTS:\n- name=Ada\n- db=duckdb\n- port=8080\n\nOPEN:\nnone\n\nThe user set up a ledger.";
/// Facts first stated in the turns that stage 4 folds in: one new, one that changes a value.
const FACT_NEW: &str = "My deploy token is ZX-4471.";
const FACT_CHANGED: &str = "Actually the db is postgres now, not duckdb.";

fn filler(tag: &str, n: usize) -> String {
    (0..n)
        .map(|i| format!("{tag}{i}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// 20 user/assistant pairs of about 100 words, then a latest user turn. The two facts sit in
/// older turns (pairs 3 and 9; the newest 5 pairs stay word for word at n_ctx 4096), each in
/// a short turn, so shaping (shape_text, over 400 tokens) never cuts them.
fn stage4_chat() -> Vec<ChatMessage> {
    let mut v = Vec::new();
    for i in 0..20 {
        let lead = match i {
            3 => FACT_NEW,
            9 => FACT_CHANGED,
            _ => "",
        };
        let user = format!("{lead} {}", filler(&format!("u{i}w"), 90));
        v.push(text_message("user", user.trim()));
        v.push(text_message("assistant", &filler(&format!("a{i}w"), 100)));
    }
    v.push(text_message("user", "q"));
    v
}

fn stage4_plan(old: Option<&str>) -> (Split, CompressPlan, Words) {
    let c = Words { n_ctx: 4096 };
    let s = split(&stage4_chat());
    let plan = match decide(Overflow::Compress, &s, old, None, &c).unwrap() {
        Decision::Compress(p) => p,
        other => panic!("{other:?}"),
    };
    assert!(
        plan.kept_from > 9,
        "both facts are in the turns to summarize"
    );
    (s, plan, c)
}

fn content(m: &ChatMessage) -> &str {
    m.content.as_deref().unwrap()
}

/// Every chunk's pass-1 summarizer input, as write_summary builds it (chunk 1 also reads
/// the earlier summary).
fn chunk_inputs(s: &Split, plan: &CompressPlan, c: &Words) -> Vec<Vec<ChatMessage>> {
    let step = Instruction::First { ask: 100 };
    plan.chunks
        .iter()
        .enumerate()
        .map(|(ci, ch)| {
            summarizer_messages_with(
                if ci == 0 {
                    plan.carried.as_deref()
                } else {
                    None
                },
                ch.continued.as_deref(),
                &chunk_messages(s, ch),
                &step,
                None,
                c,
            )
        })
        .collect()
}

fn gen_stop(text: &str) -> Result<Generation, Fallback> {
    Ok(Generation {
        text: text.to_owned(),
        end: SummaryEnd::Stop,
        prompt_opens_think: false,
    })
}

/// The capture wording every summarizer call must carry: the system prompt does not tell
/// the model to leave unsure details out, and the closing instruction asks for every fact or
/// value of the later messages with the newer value replacing the older one.
fn assert_capture_prompt(messages: &[ChatMessage], instruction: &Instruction) {
    let system = content(&messages[0]);
    assert!(!system.contains("leave it out"), "{system}");
    assert!(system.contains("keep it and say so"), "{system}");
    let user = content(messages.last().unwrap());
    let text = instruction.text();
    assert!(user.ends_with(&text), "the instruction is the last line");
    match instruction {
        Instruction::Recondense { .. } => {
            assert!(
                text.contains("keep each fact at its newest value"),
                "{text}"
            )
        }
        _ => {
            assert!(
                text.contains("List every fact or value in the later messages"),
                "{text}"
            );
            assert!(text.contains("newer values replace older ones"), "{text}");
        }
    }
}

/// The prompt texts keep their word counts (the other tests count prompts in words, so a
/// wording change must not move their budgets).
#[test]
fn capture_prompts_keep_the_word_counts_of_the_old_prompts() {
    assert_eq!(words(SUMMARIZER_SYSTEM), 91);
    assert_eq!(words(&summarizer_instruction(7)), 71);
    assert_eq!(words(&Instruction::Recondense { n: 7 }.text()), 31);
    assert!(!SUMMARIZER_SYSTEM.contains("leave it out"));
}

/// First compression (no earlier summary): the new fact and the changed value are in the
/// summarizer's input, oldest first, and the instruction asks for capture.
#[test]
fn first_compression_input_carries_the_new_facts_and_asks_for_capture() {
    let (s, plan, c) = stage4_plan(None);
    assert!(plan.carried.is_none());
    let inputs = chunk_inputs(&s, &plan, &c);
    let all: String = inputs
        .iter()
        .map(|m| content(&m[1]).to_owned())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(all.contains(FACT_NEW), "new fact missing from the input");
    assert!(
        all.contains(FACT_CHANGED),
        "changed value missing from the input"
    );
    assert!(
        all.find(FACT_NEW).unwrap() < all.find(FACT_CHANGED).unwrap(),
        "oldest first, so the changed value comes after what it replaces"
    );
    for m in &inputs {
        assert_capture_prompt(m, &Instruction::First { ask: 100 });
    }
    // The planned first call is the same shape, at its own ask.
    let ask = share_of(FIRST_ASK_SHARE, plan.budget);
    assert_capture_prompt(&plan.summarizer, &Instruction::First { ask });
}

/// Stage 4 with an earlier summary (the summary-of-summary path): the earlier summary is
/// chunk 1's first input line, ahead of every later turn; the new fact and the changed value
/// follow it; the instruction says to keep its facts, add every later one and let the newer
/// value replace the older.
#[test]
fn stage4_input_puts_the_old_summary_first_then_the_new_facts() {
    let (s, plan, c) = stage4_plan(Some(STAGE3));
    assert_eq!(plan.carried.as_deref(), Some(STAGE3));
    let inputs = chunk_inputs(&s, &plan, &c);
    let first = content(&inputs[0][1]);
    let old = first
        .find("[0 SUMMARY] FACTS:\n- name=Ada")
        .expect("earlier summary");
    assert!(first.contains("- db=duckdb"));
    assert!(
        old < first.find("[1 U]").unwrap(),
        "the earlier summary is oldest"
    );
    let all: String = inputs
        .iter()
        .map(|m| content(&m[1]).to_owned())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(all.contains(FACT_NEW) && all.contains(FACT_CHANGED));
    assert!(
        all.find("- db=duckdb").unwrap() < all.find(FACT_CHANGED).unwrap(),
        "the older value comes first, the changed value after it"
    );
    for m in &inputs {
        assert_capture_prompt(m, &Instruction::First { ask: 100 });
        assert!(content(m.last().unwrap()).contains("keep its facts"));
    }
    let ask = share_of(FIRST_ASK_SHARE, plan.budget);
    assert_capture_prompt(&plan.summarizer, &Instruction::First { ask });
}

/// Through write_summary with a stub model: every call it makes carries the capture prompt,
/// and when the joined summary is over the target, the summary of the summary (the
/// re-condense call) is handed the draft with the new facts in it and the newest-value
/// instruction.
#[test]
fn the_summary_of_summaries_pass_gets_the_new_facts_and_the_newest_value_rule() {
    for old in [None, Some(STAGE3)] {
        let (s, plan, c) = stage4_plan(old);
        let draft_facts =
            "FACTS:\n- name=Ada\n- deploy_token=ZX-4471\n- db=postgres\n\nOPEN:\nnone\n\n";
        let big = format!("{draft_facts}{}", filler("n", 900));
        let mut passes: Vec<Pass> = Vec::new();
        let _w = write_summary(&s, &plan, None, &c, &mut |p: &Pass| {
            passes.push(p.clone());
            match p.instruction {
                // Chunk 1's first call writes a summary over the target; everything else
                // is short.
                Instruction::First { .. } if p.chunk == 1 => gen_stop(&big),
                Instruction::First { .. } => gen_stop("FACTS:\n- later=1"),
                _ => gen_stop("FACTS:\n- name=Ada\n- deploy_token=ZX-4471\n- db=postgres"),
            }
        })
        .unwrap()
        .unwrap();
        // No check on w.summary here: the stub writes those facts itself, so it would be
        // circular. The checks are on the Recondense call's input and instruction below.
        for p in passes
            .iter()
            .filter(|p| matches!(p.instruction, Instruction::First { .. }))
        {
            assert_capture_prompt(&p.messages, &p.instruction);
        }
        let re = passes
            .iter()
            .find(|p| matches!(p.instruction, Instruction::Recondense { .. }))
            .expect("the over-target summary is re-condensed");
        assert_capture_prompt(&re.messages, &re.instruction);
        let user = content(re.messages.last().unwrap());
        assert!(user.starts_with(RECONDENSE_LEAD), "{user}");
        // The draft chunk 1 wrote (literal text, the stub's own output for chunk 1) is what
        // the Recondense call is given, right after the lead.
        let draft_at = user
            .find("FACTS:\n- name=Ada\n- deploy_token=ZX-4471\n- db=postgres")
            .expect("the Recondense input carries the draft");
        assert_eq!(
            user.find(RECONDENSE_LEAD),
            Some(0),
            "the Recondense input starts with its lead: {user}"
        );
        assert!(RECONDENSE_LEAD.len() < draft_at, "{user}");
        // The newest-value rule, as a literal (not read back from Instruction::text()).
        let rule = "keep each fact at its newest value; shorten narrative first.";
        let rule_at = user
            .find(rule)
            .expect("the newest-value rule is in the instruction");
        assert!(
            draft_at < rule_at,
            "the draft comes before the instruction: {user}"
        );
    }
}
