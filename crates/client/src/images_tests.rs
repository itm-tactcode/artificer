//! Wire shape of image requests (0.2.0 V6) and one round trip against a scripted server.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::time::Duration;

use serde_json::{json, Value};

use super::*;
use crate::ChatMessage;

const PNG_URL: &str = "data:image/png;base64,iVBORw0KGgo=";
const JPEG_URL: &str = "data:image/jpeg;base64,/9j/4AAQ";

fn request(turns: &[(&str, &str)]) -> ChatCompletionRequest {
    let mut r = ChatCompletionRequest::user("x", 64);
    r.messages = turns
        .iter()
        .map(|(role, content)| ChatMessage {
            role: (*role).into(),
            content: Some((*content).into()),
        })
        .collect();
    r
}

fn body(r: &ChatCompletionRequest, images: &[&str], stream: bool) -> Value {
    let images: Vec<String> = images.iter().map(|s| (*s).to_owned()).collect();
    serde_json::from_slice(&request_body_with_images(r, &images, stream).unwrap()).unwrap()
}

#[test]
fn images_go_first_on_the_last_user_turn_and_earlier_turns_stay_text() {
    let r = request(&[
        ("user", "earlier [image not stored]"),
        ("assistant", "ok"),
        ("user", "what is in these?"),
    ]);
    let v = body(&r, &[PNG_URL, JPEG_URL], true);
    assert_eq!(v["stream"], json!(true));
    assert_eq!(v["max_tokens"], json!(64));
    assert_eq!(
        v["messages"][0]["content"],
        json!("earlier [image not stored]")
    );
    assert_eq!(v["messages"][1]["content"], json!("ok"));
    assert_eq!(
        v["messages"][2]["content"],
        json!([
            { "type": "image_url", "image_url": { "url": PNG_URL } },
            { "type": "image_url", "image_url": { "url": JPEG_URL } },
            { "type": "text", "text": "what is in these?" }
        ])
    );
    // The caller's request is untouched (text-only).
    assert_eq!(r.messages[2].content.as_deref(), Some("what is in these?"));
    assert!(!r.stream);
}

#[test]
fn an_image_only_turn_has_no_text_part() {
    let v = body(&request(&[("user", "")]), &[PNG_URL], false);
    assert_eq!(v["stream"], json!(false));
    assert_eq!(
        v["messages"][0]["content"],
        json!([{ "type": "image_url", "image_url": { "url": PNG_URL } }])
    );
}

#[test]
fn only_base64_image_data_urls_are_sent_and_errors_do_not_echo_them() {
    let r = request(&[("user", "hi")]);
    for bad in [
        "https://example.com/cat.png",
        "file:///tmp/cat.png",
        "data:text/plain;base64,aGk=",
        "data:image/png,rawbytes",
        "data:image/png;base64,",
        "DATA:IMAGE/PNG",
        "",
    ] {
        let err = request_body_with_images(&r, &[bad.to_owned()], true).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("data:image/...;base64"), "{bad}: {text}");
        if !bad.is_empty() {
            assert!(!text.contains(bad), "{bad} echoed: {text}");
        }
    }
    assert!(check_image_data_url("DATA:IMAGE/PNG;BASE64,AAAA").is_ok());
}

#[test]
fn images_need_a_last_user_turn_and_at_least_one_image() {
    let err = request_body_with_images(
        &request(&[("user", "a"), ("assistant", "b")]),
        &[PNG_URL.into()],
        true,
    )
    .unwrap_err();
    assert!(err.to_string().contains("user turn"), "{err}");
    let err = request_body_with_images(&request(&[("user", "a")]), &[], true).unwrap_err();
    assert!(err.to_string().contains("no image"), "{err}");
    let mut empty = request(&[("user", "a")]);
    empty.messages.clear();
    assert!(request_body_with_images(&empty, &[PNG_URL.into()], true).is_err());
}

#[test]
fn content_parts_round_trip_as_openai_json() {
    let parts = vec![ContentPart::image(PNG_URL), ContentPart::text("hi")];
    let v = serde_json::to_value(&parts).unwrap();
    assert_eq!(v[0]["type"], json!("image_url"));
    assert!(v[0]["image_url"].get("detail").is_none());
    let back: Vec<ContentPart> = serde_json::from_value(v).unwrap();
    assert_eq!(back, parts);
}

/// One request read off a local socket, answered with a two-chunk SSE reply.
fn scripted_server() -> (u16, std::thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        loop {
            let n = sock.read(&mut tmp).unwrap_or(0);
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
            let text = String::from_utf8_lossy(&buf);
            if let Some(end) = text.find("\r\n\r\n") {
                let len = text[..end]
                    .lines()
                    .find_map(|l| {
                        l.split_once(':')
                            .filter(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                            .and_then(|(_, v)| v.trim().parse::<usize>().ok())
                    })
                    .unwrap_or(0);
                if buf.len() >= end + 4 + len {
                    break;
                }
            }
        }
        let chunk = |s: &str| format!("data: {s}\n\n");
        let mut resp = String::from(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n",
        );
        resp.push_str(&chunk(r#"{"id":"chatcmpl-v6","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"a cat"},"finish_reason":null}]}"#));
        resp.push_str(&chunk(r#"{"id":"chatcmpl-v6","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":90,"completion_tokens":2,"total_tokens":92}}"#));
        resp.push_str(&chunk("[DONE]"));
        let _ = sock.write_all(resp.as_bytes());
        String::from_utf8_lossy(&buf).into_owned()
    });
    (port, handle)
}

#[test]
fn a_stream_with_images_posts_content_parts_and_reads_the_reply() {
    let (port, server) = scripted_server();
    let client = Client::with_base_url(format!("http://127.0.0.1:{port}")).unwrap();
    let mut deltas = String::new();
    let (resp, _) = client
        .chat_completion_stream_events_with_images(
            &request(&[("user", "what is this?")]),
            &[PNG_URL.to_owned()],
            &StreamCancel::new(),
            |ev| {
                if let ChatEvent::Delta(d) = ev {
                    deltas.push_str(d);
                }
            },
        )
        .unwrap();
    let raw = server.join().unwrap();
    assert!(raw.starts_with("POST /v1/chat/completions "), "{raw}");
    let body: Value = serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(body["stream"], json!(true));
    assert_eq!(
        body["messages"][0]["content"][0]["image_url"]["url"],
        json!(PNG_URL)
    );
    assert_eq!(
        body["messages"][0]["content"][1]["text"],
        json!("what is this?")
    );
    assert_eq!(deltas, "a cat");
    assert_eq!(resp.choices[0].message.content.as_deref(), Some("a cat"));
}
