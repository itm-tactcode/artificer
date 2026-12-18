//! 0.2.0 Vision V5: the chat API's image input on synthetic GGUFs (`gguf::synth`: a tiny llama
//! with the SmolVLM image tokens and a tiny Idefics3 projector), so these run in every CI job.
//! Real-model smoke checks live in the V5 report (SmolVLM-256M).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use artificer_core::vision::Mmproj;
use artificer_core::ModelHandle;
use artificer_runtime::{BackendKind, Engine, EngineLoadOptions};
use axum::body::Body;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use gguf::synth::{SynthMmproj, SynthModel};
use gguf::GgufModel;
use serde_json::{json, Value};

use super::*;
use crate::metrics::ServerMetrics;
use crate::routes::{self, AppState, ChatControl};

const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

// ── Fixtures ─────────────────────────────────────────────────────────────────

fn synth_text_model(ctx: u64) -> SynthModel {
    let mut specials: Vec<String> = vec![
        "<|im_start|>".into(),
        "<|im_end|>".into(),
        "<fake_token_around_image>".into(),
        "<global-img>".into(),
        "<image>".into(),
        // SmolVLM has a "\n\n" token (llama.cpp mtmd looks it up for the overview wrapper).
        "\n\n".into(),
    ];
    for y in 1..=4 {
        for x in 1..=4 {
            specials.push(format!("<row_{y}_col_{x}>"));
        }
    }
    SynthModel {
        context_length: ctx,
        chat_template: Some(CHATML.into()),
        special_tokens: specials,
        byte_fallback: true,
        vocab_size: 400,
        ..SynthModel::tiny()
    }
}

fn engine(ctx: u64) -> Engine {
    let spec = synth_text_model(ctx);
    let handle =
        ModelHandle::from_gguf(GgufModel::from_bytes(spec.build().unwrap()).unwrap()).unwrap();
    let opts = EngineLoadOptions {
        auto_context: false,
        max_context: ctx as u32,
        backend: BackendKind::Cpu,
        ..EngineLoadOptions::default()
    };
    Engine::from_handle_with(handle, opts).unwrap()
}

fn mmproj() -> Mmproj {
    Mmproj::from_bytes(SynthMmproj::smolvlm_tiny().build().unwrap()).unwrap()
}

fn vision_for(engine: &Engine, limits: VisionLimits) -> Arc<VisionState> {
    Arc::new(VisionState::new(mmproj(), engine.model(), limits).unwrap())
}

fn app(ctx: u64, limits: Option<VisionLimits>) -> Arc<AppState> {
    let engine = engine(ctx);
    let control = ChatControl::for_engine(&engine);
    if let Some(l) = limits {
        control.set_vision(Some(vision_for(&engine, l)));
    }
    Arc::new(AppState {
        control,
        backend: tokio::sync::RwLock::new(engine.backend_status().clone()),
        engine: tokio::sync::Mutex::new(engine),
        model_id: tokio::sync::RwLock::new("vision-test".into()),
        load_opts: EngineLoadOptions::default(),
        limits: crate::RequestLimits::default(),
        metrics: ServerMetrics::default(),
    })
}

fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend((data.len() as u32).to_be_bytes());
    let mut body = kind.to_vec();
    body.extend_from_slice(data);
    out.extend_from_slice(&body);
    out.extend(crc32(&body).to_be_bytes());
}

/// A valid RGB PNG with stored (uncompressed) deflate blocks; `idat` replaces the zlib stream.
fn png_with(w: u32, h: u32, idat: Option<Vec<u8>>) -> Vec<u8> {
    let mut raw = Vec::new();
    for y in 0..h {
        raw.push(0u8);
        for x in 0..w {
            raw.extend([(x * 7) as u8, (y * 5) as u8, ((x ^ y) * 3) as u8]);
        }
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (i, b) in blocks.iter().enumerate() {
        z.push(u8::from(i + 1 == blocks.len()));
        let n = b.len() as u16;
        z.extend(n.to_le_bytes());
        z.extend((!n).to_le_bytes());
        z.extend_from_slice(b);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + u32::from(x)) % 65_521;
        b = (b + a) % 65_521;
    }
    z.extend(((b << 16) | a).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend(w.to_be_bytes());
    ihdr.extend(h.to_be_bytes());
    ihdr.extend([8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &idat.unwrap_or(z));
    chunk(&mut out, b"IEND", &[]);
    out
}

fn png(w: u32, h: u32) -> Vec<u8> {
    png_with(w, h, None)
}

/// Probes fine (valid header and size) but cannot decode: proves an image was never decoded.
fn undecodable_png(w: u32, h: u32) -> Vec<u8> {
    png_with(w, h, Some(vec![0xFF; 64]))
}

fn b64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        s.push(T[(n >> 18) as usize & 63] as char);
        s.push(T[(n >> 12) as usize & 63] as char);
        s.push(if c.len() > 1 {
            T[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        s.push(if c.len() > 2 {
            T[n as usize & 63] as char
        } else {
            '='
        });
    }
    s
}

fn data_url(bytes: &[u8]) -> String {
    format!("data:image/png;base64,{}", b64(bytes))
}

fn image_part(url: &str) -> Value {
    json!({ "type": "image_url", "image_url": { "url": url } })
}

fn text_part(t: &str) -> Value {
    json!({ "type": "text", "text": t })
}

fn http(body: &Value) -> axum::extract::Request {
    axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(body).unwrap()))
        .unwrap()
}

async fn send(state: &Arc<AppState>, body: &Value) -> (StatusCode, String) {
    read(routes::chat_completions_http(State(Arc::clone(state)), http(body)).await).await
}

async fn read(resp: Response) -> (StatusCode, String) {
    let code = resp.status();
    let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (code, String::from_utf8_lossy(&b).into_owned())
}

fn prompt_tokens(body: &str) -> usize {
    let v: Value = serde_json::from_str(body).unwrap();
    v["usage"]["prompt_tokens"].as_u64().unwrap() as usize
}

fn chat(messages: Value) -> Value {
    json!({ "model": "vision-test", "messages": messages, "max_tokens": 2, "temperature": 0.0 })
}

/// Positions the synthetic projector's expansion of a `gx` x `gy` slice grid takes: each slice
/// `<fake><row_y_col_x>` + 16 rows, `\n` between grid rows, then `\n\n` `<fake><global-img>`,
/// 16 overview rows and `<fake>` (llama.cpp mtmd's Idefics3 layout).
fn expected_positions(gx: usize, gy: usize) -> usize {
    gx * gy * (2 + 16) + (gy - 1) + 3 + 16 + 1
}

// ── Pure pieces ──────────────────────────────────────────────────────────────

#[test]
fn base64_is_strict() {
    assert_eq!(decode_base64(b"aGVsbG8=").as_deref(), Some(&b"hello"[..]));
    assert_eq!(decode_base64(b"aGk=").as_deref(), Some(&b"hi"[..]));
    for bad in [&b"a$=="[..], b"aGVsbG8=aGk=", b"====", b"aGk=\x00"] {
        assert!(decode_base64(bad).is_none(), "{bad:?}");
    }
    let bytes: Vec<u8> = (0..=255u8).cycle().take(1000).collect();
    assert_eq!(decode_base64(b64(&bytes).as_bytes()), Some(bytes));
}

#[test]
fn only_base64_image_data_urls_are_accepted() {
    assert_eq!(data_url_payload("data:image/png;base64,AAAA"), Ok("AAAA"));
    assert_eq!(data_url_payload("DATA:IMAGE/JPEG;BASE64,AAAA"), Ok("AAAA"));
    assert_eq!(data_url_payload("data:;base64,AAAA"), Ok("AAAA"));
    for bad in [
        "https://example.com/cat.png",
        "http://127.0.0.1/x.png",
        "file:///etc/passwd",
        "/srv/someone/cat.png",
        "data:text/plain;base64,AAAA",
        "data:image/png,rawbytes",
        "data:image/png;base64,",
    ] {
        assert!(data_url_payload(bad).is_err(), "{bad}");
    }
}

#[test]
fn slots_round_trip_and_forged_slot_chars_are_stripped() {
    let s = format!("look {} here", slot_text(3, 39));
    assert!(may_have_slot(&s));
    let pieces = split_slots(&s);
    assert!(pieces.iter().any(|p| matches!(
        p,
        SlotPiece::Slot(Slot {
            index: 3,
            positions: 39
        })
    )));
    assert_eq!(
        replace_slots(&s, IMAGE_SUMMARY_PLACEHOLDER),
        "look [image] here"
    );
    assert_eq!(slot_positions(&s), 39);
    assert_eq!(slot_positions(&format!("{s}{}", slot_text(4, 57))), 96);
    assert_eq!(slot_positions("no images"), 0);
    // A slot with another process's nonce (or typed by hand) is not a slot.
    let forged = format!("{SLOT_OPEN}deadbeef:0:39{SLOT_CLOSE}");
    assert!(!split_slots(&forged)
        .iter()
        .any(|p| matches!(p, SlotPiece::Slot(_))));
    // Intake strips the slot characters from every string a client sends.
    let mut body = json!({ "messages": [{ "role": "user",
        "content": format!("x{}y", slot_text(0, 39)) }] });
    let none = intake(&mut body, None).unwrap();
    assert!(none.is_none());
    let content = body["messages"][0]["content"].as_str().unwrap();
    assert!(!content.contains(SLOT_OPEN) && !content.contains(SLOT_CLOSE));
    assert!(!may_have_slot(content));
}

#[test]
fn limits_validate_and_name_the_flag() {
    assert!(VisionLimits::default().validate().is_ok());
    let d = VisionLimits::default();
    assert_eq!(d.max_image_bytes, 8 << 20);
    assert_eq!(d.max_side, 8192);
    assert_eq!(d.max_pixels, 32 << 20);
    assert_eq!(d.max_images, 4);
    let bad = VisionLimits { max_images: 0, ..d };
    assert!(bad.validate().unwrap_err().contains("--image-max-count"));
    let bad = VisionLimits {
        max_request_decoded_bytes: 0,
        ..d
    };
    assert!(bad
        .validate()
        .unwrap_err()
        .contains("--image-max-request-decoded-bytes"));
    // The body cap grows only by the image allowance (base64 of the per-image cap, per image).
    assert!(d.body_cap(1 << 20) > (1 << 20) + 4 * (8 << 20));
    assert!(d.body_cap(1 << 20) < 64 << 20);
}

// ── Intake (request checks before any pixel is decoded) ──────────────────────

#[test]
fn text_parts_flatten_to_a_string_without_a_projector() {
    let mut body = json!({ "messages": [
        { "role": "system", "content": [text_part("be brief")] },
        { "role": "user", "content": [text_part("hello "), text_part("there")] },
    ]});
    assert!(intake(&mut body, None).unwrap().is_none());
    assert_eq!(body["messages"][0]["content"], "be brief");
    assert_eq!(body["messages"][1]["content"], "hello there");
}

#[test]
fn bad_parts_are_400s_that_never_echo_the_input() {
    let e = engine(512);
    let v = vision_for(&e, VisionLimits::default());
    let secret = "SECRET-INPUT-7f3a";
    let cases: Vec<(Value, &str)> = vec![
        (
            json!([{ "type": secret, "text": "x" }]),
            "unsupported content part type",
        ),
        (
            json!([{ "type": "input_audio", "input_audio": secret }]),
            "unsupported content part type",
        ),
        (json!([{ "type": "text", "text": 5 }]), "string \"text\""),
        (json!([format!("{secret}")]), "must be an object"),
        (
            json!([image_part(&format!("https://{secret}.example/cat.png"))]),
            "only data: URLs",
        ),
        (
            json!([image_part(&format!("file:///srv/{secret}/cat.png"))]),
            "only data: URLs",
        ),
        (
            json!([{ "type": "image_url", "image_url": { "url": data_url(&png(8, 8)), "detail": secret } }]),
            "detail",
        ),
        (
            json!([image_part(&format!(
                "data:image/png;base64,{}",
                b64(secret.as_bytes())
            ))]),
            "messages[0].content[0]",
        ),
        (
            json!([image_part(&format!("data:image/png;base64,{secret}!!"))]),
            "not valid base64",
        ),
    ];
    for (content, want) in cases {
        let mut body = json!({ "messages": [{ "role": "user", "content": content }] });
        let err = intake(&mut body, Some(&v)).unwrap_err();
        assert!(err.contains(want), "{err} (wanted {want})");
        assert!(!err.contains(secret), "400 echoed the input: {err}");
        assert!(!err.contains("/srv"), "{err}");
    }
    // Image parts only in user messages.
    let mut body = json!({ "messages": [{ "role": "assistant",
        "content": [image_part(&data_url(&png(8, 8)))] }] });
    assert!(intake(&mut body, Some(&v))
        .unwrap_err()
        .contains("only accepted in user messages"));
}

#[test]
fn an_image_without_a_projector_is_a_400() {
    let mut body = json!({ "messages": [{ "role": "user",
        "content": [text_part("what is this"), image_part(&data_url(&png(8, 8)))] }] });
    let err = intake(&mut body, None).unwrap_err();
    assert!(err.contains("does not accept images"), "{err}");
    assert!(err.contains("--mmproj"), "{err}");
}

#[test]
fn magic_bytes_decide_the_format_not_the_media_type() {
    let e = engine(512);
    let v = vision_for(&e, VisionLimits::default());
    // PNG bytes declared as JPEG: accepted as the PNG they are.
    let url = format!("data:image/jpeg;base64,{}", b64(&png(16, 16)));
    let mut body = json!({ "messages": [{ "role": "user", "content": [image_part(&url)] }] });
    let imgs = intake(&mut body, Some(&v)).unwrap().unwrap();
    assert_eq!(imgs.len(), 1);
    // A GIF declared as PNG, and text declared as PNG: refused.
    let gif = include_bytes!("../../image/tests/fixtures/animated_4x4.gif");
    for bytes in [&gif[..], b"just some text, not an image at all"] {
        let mut body = json!({ "messages": [{ "role": "user",
            "content": [image_part(&data_url(bytes))] }] });
        let err = intake(&mut body, Some(&v)).unwrap_err();
        assert!(err.starts_with("messages[0].content[0]"), "{err}");
        assert!(!err.contains("just some text"), "{err}");
    }
}

#[test]
fn count_size_and_decoded_budget_limits() {
    let e = engine(512);
    let tiny = png(8, 8);
    // Count.
    let v = vision_for(&e, VisionLimits::default());
    let parts: Vec<Value> = (0..5).map(|_| image_part(&data_url(&tiny))).collect();
    let mut body = json!({ "messages": [{ "role": "user", "content": parts }] });
    assert!(intake(&mut body, Some(&v))
        .unwrap_err()
        .contains("5 images; the limit is 4"));
    // Bytes per image (checked on the base64 length before decoding).
    let v = vision_for(
        &e,
        VisionLimits {
            max_image_bytes: 4096,
            ..VisionLimits::default()
        },
    );
    let mut body = json!({ "messages": [{ "role": "user",
        "content": [image_part(&data_url(&png(64, 64)))] }] });
    assert!(intake(&mut body, Some(&v))
        .unwrap_err()
        .contains("over the limit of 4096 bytes"));
    // Side and pixels.
    let v = vision_for(
        &e,
        VisionLimits {
            max_side: 32,
            ..VisionLimits::default()
        },
    );
    let mut body = json!({ "messages": [{ "role": "user",
        "content": [image_part(&data_url(&png(40, 8)))] }] });
    assert!(intake(&mut body, Some(&v)).is_err());
    // Total decoded RGB per request: two 32x32 images are 6,144 bytes.
    let v = vision_for(
        &e,
        VisionLimits {
            max_request_decoded_bytes: 5000,
            ..VisionLimits::default()
        },
    );
    let one = image_part(&data_url(&png(32, 32)));
    let mut body = json!({ "messages": [{ "role": "user", "content": [one.clone()] }] });
    assert!(intake(&mut body, Some(&v)).unwrap().is_some());
    let mut body = json!({ "messages": [{ "role": "user", "content": [one.clone(), one] }] });
    assert!(intake(&mut body, Some(&v))
        .unwrap_err()
        .contains("more than 5000 bytes of RGB"));
}

#[test]
fn image_positions_come_from_geometry_before_decode() {
    let e = engine(512);
    let v = vision_for(&e, VisionLimits::default());
    assert_eq!(v.tokens_per_tile(), 16);
    // An undecodable body with a valid header still gets planned: nothing is decoded here.
    for (w, h, gx, gy) in [
        (64u32, 64u32, 1, 1),
        (128, 64, 2, 1),
        (64, 128, 1, 2),
        (128, 128, 2, 2),
    ] {
        let mut body = json!({ "messages": [{ "role": "user",
            "content": [text_part("see"), image_part(&data_url(&undecodable_png(w, h)))] }] });
        let imgs = intake(&mut body, Some(&v)).unwrap().unwrap();
        assert_eq!(imgs.positions(), expected_positions(gx, gy), "{w}x{h}");
        let content = body["messages"][0]["content"].as_str().unwrap();
        assert!(content.starts_with("see"));
        assert!(may_have_slot(content));
    }
    // detail: low is one slice.
    let mut body = json!({ "messages": [{ "role": "user", "content": [
        { "type": "image_url", "image_url": { "url": data_url(&undecodable_png(128, 128)), "detail": "low" } }
    ] }] });
    let imgs = intake(&mut body, Some(&v)).unwrap().unwrap();
    assert_eq!(imgs.positions(), expected_positions(1, 1));
}

// ── End to end through the HTTP handler ──────────────────────────────────────

#[tokio::test]
async fn usage_counts_the_image_positions() {
    let state = app(1024, Some(VisionLimits::default()));
    let (c1, b1) = send(
        &state,
        &chat(json!([{ "role": "user", "content": "describe" }])),
    )
    .await;
    assert_eq!(c1, StatusCode::OK, "{b1}");
    let (c2, b2) = send(
        &state,
        &chat(json!([{ "role": "user",
            "content": [text_part("describe"), image_part(&data_url(&png(128, 64)))] }])),
    )
    .await;
    assert_eq!(c2, StatusCode::OK, "{b2}");
    assert_eq!(
        prompt_tokens(&b2),
        prompt_tokens(&b1) + expected_positions(2, 1)
    );
    // Nothing of the image comes back: no base64, no slot characters.
    assert!(!b2.contains("base64") && !b2.contains("iVBOR"), "{b2}");
    assert!(!b2.contains(SLOT_OPEN) && !b2.contains(SLOT_CLOSE));
}

#[tokio::test]
async fn streaming_with_an_image_works_and_counts_the_same() {
    let state = app(1024, Some(VisionLimits::default()));
    let mut body = chat(json!([{ "role": "user",
        "content": [image_part(&data_url(&png(64, 64))), text_part("what is it")] }]));
    body["stream"] = json!(true);
    body["stream_options"] = json!({ "include_usage": true });
    let (code, text) = send(&state, &body).await;
    assert_eq!(code, StatusCode::OK, "{text}");
    assert!(text.contains("[DONE]"), "{text}");
    assert!(text.contains("prompt_tokens"), "{text}");
}

#[tokio::test]
async fn text_parts_work_on_a_text_only_server() {
    let state = app(512, None);
    let (code, body) = send(
        &state,
        &chat(json!([{ "role": "user", "content": [text_part("hi "), text_part("there")] }])),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{body}");
    let (code2, body2) = send(
        &state,
        &chat(json!([{ "role": "user", "content": "hi there" }])),
    )
    .await;
    assert_eq!(code2, StatusCode::OK, "{body2}");
    assert_eq!(prompt_tokens(&body), prompt_tokens(&body2));
    let (code, body) = send(
        &state,
        &chat(json!([{ "role": "user", "content": [image_part(&data_url(&png(8, 8)))] }])),
    )
    .await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("does not accept images"), "{body}");
}

#[tokio::test]
async fn body_cap_grows_only_for_images_with_a_projector() {
    let big_text = "a".repeat((1 << 20) + 10);
    // Text-only server: 1 MiB, as before.
    let state = app(512, None);
    let (code, _) = send(
        &state,
        &chat(json!([{ "role": "user", "content": big_text }])),
    )
    .await;
    assert_eq!(code, StatusCode::PAYLOAD_TOO_LARGE);
    // Vision server: a text-only request still has 1 MiB (string or parts) ...
    let state = app(2048, Some(VisionLimits::default()));
    let (code, body) = send(
        &state,
        &chat(json!([{ "role": "user", "content": big_text }])),
    )
    .await;
    assert_eq!(code, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
    let (code, _) = send(
        &state,
        &chat(json!([{ "role": "user", "content": [text_part(&big_text)] }])),
    )
    .await;
    assert_eq!(code, StatusCode::PAYLOAD_TOO_LARGE);
    // ... while a request with an image may pass 1 MiB (a 1.2 MB PNG).
    let big_png = png(640, 640);
    assert!(big_png.len() > 1 << 20);
    let (code, body) = send(
        &state,
        &chat(json!([{ "role": "user", "content": [text_part("hi"), image_part(&data_url(&big_png))] }])),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{body}");
    // Over the vision cap: refused while streaming in, before parsing.
    let limits = VisionLimits {
        max_image_bytes: 1 << 20,
        max_images: 1,
        ..VisionLimits::default()
    };
    let state = app(512, Some(limits));
    let (code, _) = send(
        &state,
        &chat(json!([{ "role": "user", "content": [image_part(&data_url(&vec![0u8; 3 << 20]))] }])),
    )
    .await;
    assert_eq!(code, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn context_overflow_is_found_before_any_image_is_decoded() {
    // 2x2 grid = 93 positions per image; 3 of them overflow 256. The images cannot decode, so
    // a decode attempt would be a 500, not context_length_exceeded.
    let state = app(256, Some(VisionLimits::default()));
    let img = image_part(&data_url(&undecodable_png(128, 128)));
    let mut body = chat(json!([{ "role": "user", "content": [img.clone(), img.clone(), img] }]));
    body["overflow"] = json!("error");
    let (code, text) = send(&state, &body).await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{text}");
    assert!(text.contains("context_length_exceeded"), "{text}");
}

#[tokio::test]
async fn drop_removes_old_turns_with_their_images() {
    // The old turn's image cannot decode: the request only succeeds if that turn is dropped
    // whole (text and image) and its image never reaches the encoder.
    // 1,024 context with 256 held for the reply: two 2x2 images (2 x 92) plus the new turn do
    // not fit, the new turn alone does.
    let state = app(1024, Some(VisionLimits::default()));
    let new_turn = "b".repeat(600);
    let old = image_part(&data_url(&undecodable_png(128, 128)));
    let mut body = chat(json!([
        { "role": "user", "content": [text_part(&"a".repeat(100)), old.clone(), old] },
        { "role": "assistant", "content": "ok" },
        { "role": "user", "content": new_turn },
    ]));
    body["overflow"] = json!("drop");
    let (code, text) = send(&state, &body).await;
    assert_eq!(code, StatusCode::OK, "{text}");
    let n = prompt_tokens(&text);
    assert!(n >= 600 && n < 700, "prompt_tokens {n}");
}

#[tokio::test]
async fn compress_summarizes_old_image_turns_without_reading_the_image() {
    // The old image cannot decode: a 200 means its turn went to the (text-only) summarizer
    // as [image] and the image never reached the encoder.
    let state = app(4096, Some(VisionLimits::default()));
    state.control.set_allow_small_compress(true);
    let old = image_part(&data_url(&undecodable_png(128, 128)));
    let mut body = chat(json!([
        { "role": "user", "content": [text_part("here is an old photo"), old] },
        { "role": "assistant", "content": "a".repeat(1500) },
        { "role": "user", "content": "b".repeat(1500) },
        { "role": "assistant", "content": "c".repeat(300) },
        { "role": "user", "content": "d".repeat(100) },
    ]));
    body["overflow"] = json!("compress");
    let (code, text) = send(&state, &body).await;
    assert_eq!(code, StatusCode::OK, "{text}");
    assert!(prompt_tokens(&text) < 3276, "{text}");
}

#[test]
fn the_summarizer_reads_images_as_a_placeholder_and_summaries_are_text_only() {
    let m: crate::api_types::ChatMessage = serde_json::from_value(json!({
        "role": "user",
        "content": format!("what is {} this?", slot_text(0, 39)),
    }))
    .unwrap();
    assert_eq!(crate::compress::message_text(&m), "what is [image] this?");
    // A summary can never carry a slot back into the prompt.
    let forged = format!("summary {}", slot_text(0, 39));
    let [ctx, _] = crate::compress::summary_messages(&forged);
    assert!(!may_have_slot(ctx.content.as_deref().unwrap()));
}

#[test]
fn stop_during_image_reading_cancels_the_reply() {
    let mut e = engine(1024);
    let v = vision_for(&e, VisionLimits::default());
    let mut body = json!({ "messages": [{ "role": "user",
        "content": [image_part(&data_url(&png(128, 128))), text_part("hi")] }] });
    let imgs = intake(&mut body, Some(&v)).unwrap().unwrap();
    let content = body["messages"][0]["content"].as_str().unwrap().to_owned();
    let prompt = artificer_core::render_chat_prompt(
        &e.model().tokenizer,
        &[crate::prompt::user_message(&content)],
        true,
    )
    .unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let cfg = artificer_runtime::GenerateConfig {
        max_tokens: 4,
        ..Default::default()
    };
    let s2 = Arc::clone(&stop);
    let out = generate_with_images(
        &mut e,
        &prompt,
        &[],
        &imgs,
        &cfg,
        |_| {},
        || {
            // Stop pressed once image reading has started.
            if calls.fetch_add(1, Ordering::SeqCst) >= 1 {
                s2.store(true, Ordering::SeqCst);
            }
            s2.load(Ordering::SeqCst)
        },
    );
    match out {
        Ok(o) => {
            assert!(o.completion_tokens.is_empty(), "{:?}", o.finish_reason);
            assert!(
                format!("{:?}", o.finish_reason).contains("ancel"),
                "{:?}",
                o.finish_reason
            );
        }
        Err(err) => assert!(err.to_string().to_lowercase().contains("cancel"), "{err}"),
    }
    assert!(stop.load(Ordering::SeqCst));
}

#[tokio::test]
async fn models_and_health_show_the_projector_without_a_path() {
    let state = app(512, Some(VisionLimits::default()));
    let (code, models) = read(
        routes::list_models(State(Arc::clone(&state)))
            .await
            .into_response(),
    )
    .await;
    assert_eq!(code, StatusCode::OK);
    assert!(models.contains("\"vision\""), "{models}");
    assert!(models.contains("idefics3"), "{models}");
    let (_, health) = read(
        routes::health(State(Arc::clone(&state)))
            .await
            .into_response(),
    )
    .await;
    for body in [&models, &health] {
        assert!(
            !body.contains(".gguf") && !body.contains("/home") && !body.contains("mmproj"),
            "{body}"
        );
    }
    // No projector: no vision card.
    let plain = app(512, None);
    let (_, models) = read(routes::list_models(State(plain)).await.into_response()).await;
    assert!(!models.contains("\"vision\""), "{models}");
}

#[test]
fn a_projector_that_does_not_fit_the_model_is_refused_without_a_path() {
    // Text model width 128 vs projector output 64.
    let spec = SynthModel {
        n_embd: 128,
        n_ff: 256,
        ..synth_text_model(512)
    };
    let handle =
        ModelHandle::from_gguf(GgufModel::from_bytes(spec.build().unwrap()).unwrap()).unwrap();
    let e = Engine::from_handle_with(
        handle,
        EngineLoadOptions {
            auto_context: false,
            max_context: 512,
            backend: BackendKind::Cpu,
            ..EngineLoadOptions::default()
        },
    )
    .unwrap();
    let err = VisionState::new(mmproj(), e.model(), VisionLimits::default()).unwrap_err();
    assert!(err.contains("does not fit"), "{err}");
    assert!(!err.contains('/'), "{err}");
    // Without the image tokens in the vocabulary.
    let spec = SynthModel {
        special_tokens: vec![],
        ..synth_text_model(512)
    };
    let handle =
        ModelHandle::from_gguf(GgufModel::from_bytes(spec.build().unwrap()).unwrap()).unwrap();
    let e = Engine::from_handle_with(
        handle,
        EngineLoadOptions {
            auto_context: false,
            max_context: 512,
            backend: BackendKind::Cpu,
            ..EngineLoadOptions::default()
        },
    )
    .unwrap();
    assert!(
        VisionState::new(mmproj(), e.model(), VisionLimits::default())
            .unwrap_err()
            .contains("<fake_token_around_image>")
    );
    // Gemma-3 projectors have no encoder yet.
    let g = Mmproj::from_bytes(SynthMmproj::gemma3_tiny().build().unwrap()).unwrap();
    let e = engine(512);
    assert!(VisionState::new(g, e.model(), VisionLimits::default()).is_err());
}

#[test]
fn request_images_debug_never_shows_bytes() {
    let e = engine(512);
    let v = vision_for(&e, VisionLimits::default());
    let mut body = json!({ "messages": [{ "role": "user", "content": [image_part(&data_url(&png(16, 16)))] }] });
    let imgs = intake(&mut body, Some(&v)).unwrap().unwrap();
    let dbg = format!("{imgs:?} {v:?}");
    assert!(dbg.contains("count: 1"), "{dbg}");
    assert!(
        !dbg.contains("137, 80, 78, 71") && !dbg.contains("iVBOR"),
        "{dbg}"
    );
}

// ── Delta: V5-01 / N1, V5-03 / N2 ─────────────────────────────────────────────

fn error_type(body: &str) -> String {
    let v: Value = serde_json::from_str(body).unwrap_or(Value::Null);
    v["error"]["type"].as_str().unwrap_or("").to_owned()
}

/// A JPEG whose header probes but whose scan data is corrupt.
fn undecodable_jpeg() -> Vec<u8> {
    let mut j = include_bytes!("../../image/tests/fixtures/rgb420_16x16.jpg").to_vec();
    let n = j.len();
    for b in &mut j[n / 2..n - 2] {
        *b = 0xFF;
    }
    j
}

#[tokio::test]
async fn kept_corrupt_png_is_a_400_not_a_500() {
    let state = app(1024, Some(VisionLimits::default()));
    for stream in [false, true] {
        let mut body = chat(json!([{ "role": "user",
            "content": [text_part("what is this"), image_part(&data_url(&undecodable_png(64, 48)))] }]));
        body["stream"] = json!(stream);
        let (code, text) = send(&state, &body).await;
        assert_eq!(code, StatusCode::BAD_REQUEST, "stream={stream}: {text}");
        assert_eq!(error_type(&text), "invalid_request_error", "{text}");
        assert!(text.contains("image 0"), "{text}");
        assert!(
            !text.contains("iVBOR") && !text.contains("/srv") && !text.contains(".gguf"),
            "{text}"
        );
    }
}

#[tokio::test]
async fn kept_corrupt_jpeg_is_a_400_not_a_500() {
    let state = app(1024, Some(VisionLimits::default()));
    let jpg = undecodable_jpeg();
    // Only meaningful if the header still probes (otherwise intake already answers 400).
    let mut body = chat(json!([{ "role": "user",
        "content": [image_part(&format!("data:image/jpeg;base64,{}", b64(&jpg)))] }]));
    let (code, text) = send(&state, &body).await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{text}");
    assert_eq!(error_type(&text), "invalid_request_error", "{text}");
    body["stream"] = json!(true);
    let (code, text) = send(&state, &body).await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{text}");
}

#[tokio::test]
async fn kept_corrupt_image_is_a_400_on_the_overflow_routes_too() {
    let state = app(1024, Some(VisionLimits::default()));
    for mode in ["drop", "error"] {
        for stream in [false, true] {
            let mut body = chat(json!([{ "role": "user",
                "content": [image_part(&data_url(&undecodable_png(64, 48)))] }]));
            body["overflow"] = json!(mode);
            body["stream"] = json!(stream);
            let (code, text) = send(&state, &body).await;
            assert_eq!(
                code,
                StatusCode::BAD_REQUEST,
                "{mode} stream={stream}: {text}"
            );
        }
    }
}

#[tokio::test]
async fn a_corrupt_image_in_a_dropped_turn_is_still_not_read() {
    let state = app(1024, Some(VisionLimits::default()));
    let old = image_part(&data_url(&undecodable_png(128, 128)));
    let mut body = chat(json!([
        { "role": "user", "content": [text_part(&"a".repeat(100)), old.clone(), old] },
        { "role": "assistant", "content": "ok" },
        { "role": "user", "content": "b".repeat(600) },
    ]));
    body["overflow"] = json!("drop");
    let (code, text) = send(&state, &body).await;
    assert_eq!(code, StatusCode::OK, "{text}");
}

/// A request body delivered in chunks, counting how many chunks were pulled.
fn chunked(
    bytes: Vec<u8>,
    chunk: usize,
    pulled: Arc<std::sync::atomic::AtomicUsize>,
) -> axum::extract::Request {
    let chunks: Vec<Result<Vec<u8>, std::io::Error>> =
        bytes.chunks(chunk).map(|c| Ok(c.to_vec())).collect();
    let s = futures_util::StreamExt::inspect(futures_util::stream::iter(chunks), move |_| {
        pulled.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    });
    axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from_stream(s))
        .unwrap()
}

#[tokio::test]
async fn vision_server_refuses_a_big_text_only_body_before_reading_it_all() {
    let state = app(2048, Some(VisionLimits::default()));
    let big = serde_json::to_vec(&chat(
        json!([{ "role": "user", "content": "a".repeat(6 << 20) }]),
    ))
    .unwrap();
    let total = big.len().div_ceil(64 << 10);
    let pulled = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let req = chunked(big, 64 << 10, Arc::clone(&pulled));
    let (code, text) =
        read(routes::chat_completions_http(State(Arc::clone(&state)), req).await).await;
    assert_eq!(code, StatusCode::PAYLOAD_TOO_LARGE, "{text}");
    let n = pulled.load(std::sync::atomic::Ordering::SeqCst);
    assert!(n < total / 2, "pulled {n} of {total} chunks");
    // Text parts only, same result.
    let big = serde_json::to_vec(&chat(
        json!([{ "role": "user", "content": [text_part(&"a".repeat(6 << 20))] }]),
    ))
    .unwrap();
    let pulled = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let req = chunked(big, 64 << 10, Arc::clone(&pulled));
    let (code, _) = read(routes::chat_completions_http(State(Arc::clone(&state)), req).await).await;
    assert_eq!(code, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn vision_requests_over_1_mib_still_work_with_the_image_in_the_first_mib() {
    let state = app(4096, Some(VisionLimits::default()));
    let big_png = data_url(&png(700, 700));
    // Image first, then lots of text.
    let (code, text) = send(
        &state,
        &chat(json!([{ "role": "user",
        "content": [image_part(&big_png), text_part(&"a".repeat(1500))] }])),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{text}");
    // A second image in a later turn.
    let (code, text) = send(
        &state,
        &chat(json!([
            { "role": "user", "content": [image_part(&data_url(&png(700, 700)))] },
            { "role": "user", "content": [text_part("what"), image_part(&big_png)] },
        ])),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{text}");
    // Chunked body whose first turn holds an image.
    let bytes = serde_json::to_vec(&chat(json!([
        { "role": "user", "content": [image_part(&data_url(&png(700, 700)))] },
        { "role": "user", "content": [image_part(&big_png)] },
    ])))
    .unwrap();
    let pulled = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let req = chunked(bytes, 64 << 10, pulled);
    let (code, text) =
        read(routes::chat_completions_http(State(Arc::clone(&state)), req).await).await;
    assert_eq!(code, StatusCode::OK, "{text}");
    // The image_url key spelled with JSON escapes still counts as an image request.
    let raw = serde_json::to_string(&chat(json!([{ "role": "user",
        "content": [image_part(&big_png)] }])))
    .unwrap();
    let escaped = raw.replacen("\"image_url\"", "\"image\\u005furl\"", 1);
    assert!(escaped.len() > 1 << 20);
    let req = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(escaped))
        .unwrap();
    let (code, text) =
        read(routes::chat_completions_http(State(Arc::clone(&state)), req).await).await;
    assert_eq!(code, StatusCode::OK, "{text}");
}

#[tokio::test]
async fn string_content_path_strips_slot_delimiters_like_the_parts_path() {
    let state = app(1024, Some(VisionLimits::default()));
    let plain = "hello world";
    let with = "hello\\ufdd3 world\\ufdd4";
    let (c1, b1) = send(&state, &chat(json!([{ "role": "user", "content": plain }]))).await;
    assert_eq!(c1, StatusCode::OK, "{b1}");
    for content in [with.to_owned(), "hello\u{FDD3} world\u{FDD4}".to_owned()] {
        let (c2, b2) = send(
            &state,
            &chat(json!([{ "role": "user", "content": content }])),
        )
        .await;
        assert_eq!(c2, StatusCode::OK, "{b2}");
        if content.contains('\u{FDD3}') {
            assert_eq!(prompt_tokens(&b2), prompt_tokens(&b1), "{content:?}");
        } else {
            // A literal backslash-u sequence is six characters of text, not a delimiter.
            assert!(prompt_tokens(&b2) > prompt_tokens(&b1));
        }
        let (c3, b3) = send(
            &state,
            &chat(json!([{ "role": "user", "content": [text_part(&content)] }])),
        )
        .await;
        assert_eq!(c3, StatusCode::OK, "{b3}");
        if content.contains('\u{FDD3}') {
            assert_eq!(prompt_tokens(&b3), prompt_tokens(&b1));
        } else {
            assert!(prompt_tokens(&b3) > prompt_tokens(&b1));
        }
    }
    // A forged slot in string content is inert and matches the text without delimiters.
    let forged = format!("x{}y", slot_text(0, 39));
    let stripped = strip_slot_chars(&forged);
    let (c4, b4) = send(
        &state,
        &chat(json!([{ "role": "user", "content": forged }])),
    )
    .await;
    let (c5, b5) = send(
        &state,
        &chat(json!([{ "role": "user", "content": stripped }])),
    )
    .await;
    assert_eq!((c4, c5), (StatusCode::OK, StatusCode::OK));
    assert_eq!(prompt_tokens(&b4), prompt_tokens(&b5));
    // Text-only server: same stripping.
    let plain_state = app(1024, None);
    let (c6, b6) = send(
        &plain_state,
        &chat(json!([{ "role": "user", "content": with }])),
    )
    .await;
    let (c7, b7) = send(
        &plain_state,
        &chat(json!([{ "role": "user", "content": plain }])),
    )
    .await;
    assert_eq!((c6, c7), (StatusCode::OK, StatusCode::OK));
    // with holds a literal backslash-u sequence: text, not a delimiter.
    assert!(prompt_tokens(&b6) > prompt_tokens(&b7));
    let real = "hello\u{FDD3} world\u{FDD4}";
    let (c8, b8) = send(
        &plain_state,
        &chat(json!([{ "role": "user", "content": real }])),
    )
    .await;
    assert_eq!(c8, StatusCode::OK, "{b8}");
    assert_eq!(prompt_tokens(&b8), prompt_tokens(&b7));
}

#[test]
fn image_marker_scan_and_string_path_strip() {
    assert!(routes::may_be_image_request(
        br#"{"content":[{"type":"image_url"}]}"#
    ));
    assert!(routes::may_be_image_request(br#"{"image\u005furl":1}"#));
    assert!(!routes::may_be_image_request(
        br#"{"content":"image_url without quotes"}"#
    ));
    let body = b"{\"messages\":[{\"role\":\"user\",\"content\":\"a\\ufdd3b\\ufdd4\"}]}";
    let out = routes::strip_string_path(body).unwrap();
    let v: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(v["messages"][0]["content"], "ab");
    assert_eq!(v["messages"][0]["role"], "user");
    assert!(routes::strip_string_path(
        b"{\"messages\":[{\"role\":\"user\",\"content\":\"plain\"}]}"
    )
    .is_none());
    assert!(
        routes::strip_string_path("{\"content\":\"caf\u{e9} \u{1F600}\"}".as_bytes()).is_none()
    );
}
