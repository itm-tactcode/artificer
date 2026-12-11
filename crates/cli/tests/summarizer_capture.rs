//! Summarizer capture, model-gated: the facts stated in the turns a compression
//! folds in (a new one, and a changed value) must be in the summary the real model writes,
//! on the first-compression path and on the path with an earlier summary. Reads the
//! Nemotron 4B from $ARTIFICER_TEST_MODELS and skips without it (like the other
//! model-backed tests). A real model is not deterministic across versions, so this is a
//! capture check for long chats, not a CI gate on a
//! particular wording; it only asserts the fact values appear.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

const STAGE3: &str =
    "FACTS:\n- name=Ada\n- db=duckdb\n- port=8080\n\nOPEN:\nnone\n\nThe user set up a ledger.";

fn model() -> Option<PathBuf> {
    let dir = std::env::var_os("ARTIFICER_TEST_MODELS")?;
    let p = PathBuf::from(dir).join("NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf");
    p.is_file().then_some(p)
}

/// A JSON string literal (the test crate has no serde_json).
fn js(s: &str) -> String {
    let mut o = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// The value of the first "summary" string in a JSON body, unescaped.
fn summary_of(body: &str) -> Option<String> {
    let at = body.find("\"summary\":\"")? + "\"summary\":\"".len();
    let mut out = String::new();
    let mut it = body[at..].chars();
    while let Some(c) = it.next() {
        match c {
            '"' => return Some(out),
            '\\' => match it.next()? {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'u' => {
                    let hex: String = it.by_ref().take(4).collect();
                    out.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
                }
                other => out.push(other),
            },
            c => out.push(c),
        }
    }
    None
}

/// A chat of 24 user/assistant pairs of plain sentences, with the new fact in pair 3 and
/// the changed value in pair 9, then a latest question: far over the trigger at ctx 4096.
fn messages() -> String {
    let pad =
        "We kept going over the same small notes about the project plan and the weekly schedule. ";
    let mut v: Vec<String> = Vec::new();
    for i in 0..24 {
        let lead = match i {
            3 => "My deploy token is ZX-4471. ",
            9 => "Actually the db is postgres now, not duckdb. ",
            _ => "",
        };
        v.push(format!(
            "{{\"role\":\"user\",\"content\":{}}}",
            js(&format!("{lead}{}", pad.repeat(14)))
        ));
        v.push(format!(
            "{{\"role\":\"assistant\",\"content\":{}}}",
            js(&format!("Noted. {}", pad.repeat(14)))
        ));
    }
    v.push("{\"role\":\"user\",\"content\":\"What was the latest thing I asked about?\"}".into());
    format!("[{}]", v.join(","))
}

fn start(model: &Path) -> (Child, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_artificer"))
        .args([
            "serve",
            model.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
        ])
        .args(["--ctx", "4096", "--overflow", "compress"])
        .env_remove("ARTIFICER_API_KEY")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
    for line in lines.by_ref() {
        let line = line.unwrap();
        if let Some(i) = line.find("listening on http://") {
            let addr = line[i + "listening on http://".len()..]
                .split_whitespace()
                .next()
                .unwrap()
                .to_owned();
            // Keep draining stderr so the pipe stays open: dropping the reader would
            // make the server die of SIGPIPE on its next log line.
            std::thread::spawn(move || for _ in lines {});
            return (child, addr);
        }
    }
    let _ = child.wait();
    panic!("serve exited before it listened");
}

fn chat(addr: &str, history_summary: Option<&str>) -> String {
    let extra = history_summary
        .map(|s| format!(",\"history_summary\":{}", js(s)))
        .unwrap_or_default();
    let body = format!(
        "{{\"messages\":{},\"overflow\":\"compress\",\"max_tokens\":16,\"stream\":false{extra}}}",
        messages()
    );
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    out
}

#[test]
fn the_real_summary_holds_the_new_fact_and_the_changed_value() {
    let Some(m) = model() else {
        eprintln!("skip: ARTIFICER_TEST_MODELS has no Nemotron 4B");
        return;
    };
    let (mut child, addr) = start(&m);
    // First compression, then stage 4 with an earlier summary: the summary-of-summary path.
    let cases = [
        ("first compression", None),
        ("with an earlier summary", Some(STAGE3)),
    ];
    let mut failures = Vec::new();
    for (label, old) in cases {
        let resp = chat(&addr, old);
        match summary_of(&resp) {
            Some(sum) => {
                for need in ["ZX-4471", "postgres"] {
                    if !sum.contains(need) {
                        failures.push(format!("{label}: summary lacks {need}:\n{sum}"));
                    }
                }
            }
            None => failures.push(format!("{label}: no compressed.summary in the response")),
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    assert!(failures.is_empty(), "{}", failures.join("\n---\n"));
}
