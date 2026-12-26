//! One-shot generation with images for `artificer run --image` (0.2.0 vision).
//!
//! The CLI reads the image files (the user's own act) and hands the bytes here. They take the
//! same route as the images of a `/v1/chat/completions` request: the chat API intake
//! ([`crate::vision::intake`]: data URL, size, header-first dimension and pixel
//! checks, decoded-bytes budget, tile plan, activation budget), the kept-image decode check and
//! [`crate::vision::generate_with_images`] (context counted from geometry before any
//! encode, Stop polled inside the encode, the encode timeout). So `run --image` and
//! `serve` refuse exactly the same images.
//!
//! Errors name images by their 1-based position (`image 2: ...`), sizes and fixed
//! text only: never a path, never image bytes or base64. The projector is loaded through the
//! server's own loader, so its errors carry no path either.

use std::path::Path;
use std::sync::Arc;

use artificer_runtime::{Engine, GenerateConfig, GenerateOutput, StreamEvent};
use serde_json::{json, Value};

use crate::error::{Result, ServerError};
use crate::vision::{self, VisionLimits};

/// Generate one reply to a single user turn of `images` (in order) followed by
/// `text`, with the vision projector at `mmproj` (an explicit path from the
/// user: no sibling file is ever looked for).
///
/// The image count and byte sizes are checked before the projector is read; every other check is
/// the chat API intake's. `is_cancelled` is polled while the images are read and during
/// prefill and decode, as for a server request.
#[allow(clippy::too_many_arguments)]
pub fn generate_once_with_images<F, C>(
    engine: &mut Engine,
    mmproj: &Path,
    limits: VisionLimits,
    text: &str,
    images: Vec<Vec<u8>>,
    cfg: &GenerateConfig,
    on_token: F,
    is_cancelled: C,
) -> Result<GenerateOutput>
where
    F: FnMut(StreamEvent),
    C: FnMut() -> bool,
{
    limits.validate().map_err(ServerError::Other)?;
    precheck(&images, &limits)?;
    let state = Arc::new(crate::load_vision(mmproj, engine, limits)?);

    let mut parts: Vec<Value> = Vec::with_capacity(images.len() + 1);
    for bytes in images {
        // Each file's bytes are dropped as soon as its data URL exists.
        parts.push(json!({ "type": "image_url", "image_url": { "url": data_url(&bytes) } }));
    }
    parts.push(json!({ "type": "text", "text": text }));
    let mut body = json!({ "messages": [{ "role": "user", "content": parts }] });
    let request_images = vision::intake(&mut body, Some(&state))
        .map_err(|e| ServerError::Other(image_error(&e)))?
        .ok_or_else(|| ServerError::Other("no image was given".into()))?;
    let content = body["messages"][0]["content"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    drop(body);

    let tokenizer = &engine.model().tokenizer;
    let prompt = artificer_core::render_chat_prompt(
        tokenizer,
        &[crate::prompt::user_message(&content)],
        true,
    )
    .map_err(|e| ServerError::Other(format!("chat template formatting failed: {e}")))?;
    vision::check_kept_images_decode(tokenizer, &prompt, Some(&request_images))
        .map_err(|e| ServerError::Other(image_error(&e)))?;
    vision::generate_with_images(
        engine,
        &prompt,
        &[],
        &request_images,
        cfg,
        on_token,
        is_cancelled,
    )
    .map_err(|e| ServerError::Other(image_error(&e.to_string())))
}

/// Count and byte-size checks that need no projector (one line naming the limit's flag).
fn precheck(images: &[Vec<u8>], limits: &VisionLimits) -> Result<()> {
    if images.is_empty() {
        return Err(ServerError::Other("no image was given".into()));
    }
    if images.len() > limits.max_images {
        return Err(ServerError::Other(format!(
            "{} images given; the limit is {} (--image-max-count)",
            images.len(),
            limits.max_images
        )));
    }
    for (k, bytes) in images.iter().enumerate() {
        if bytes.is_empty() {
            return Err(ServerError::Other(format!(
                "image {}: the file is empty",
                k + 1
            )));
        }
        if bytes.len() > limits.max_image_bytes {
            return Err(ServerError::Other(format!(
                "image {}: {} bytes is over the limit of {} bytes (--image-max-bytes)",
                k + 1,
                bytes.len(),
                limits.max_image_bytes
            )));
        }
    }
    Ok(())
}

/// The intake's and the encoder's image errors with 1-based image numbers. The request is one
/// message whose parts are the images first, so `messages[0].content[k]` and
/// `image k` (0-based) both mean image `k + 1`. Other text is kept as is.
pub(crate) fn image_error(msg: &str) -> String {
    const PART: &str = "messages[0].content[";
    if let Some(rest) = msg.strip_prefix(PART) {
        if let Some((k, tail)) = rest.split_once("]: ") {
            if let Ok(k) = k.parse::<usize>() {
                return format!("image {}: {tail}", k.saturating_add(1));
            }
        }
    }
    if let Some(rest) = msg.strip_prefix(vision::UNDECODABLE_PREFIX) {
        let digits = rest.chars().take_while(char::is_ascii_digit).count();
        if digits > 0 && rest[digits..].starts_with(": ") {
            if let Ok(k) = rest[..digits].parse::<usize>() {
                return format!("image {}{}", k.saturating_add(1), &rest[digits..]);
            }
        }
    }
    msg.to_owned()
}

/// A base64 `data:` URL for `bytes`. The media type is only a label (the intake
/// trusts the magic bytes, not the declared type): PNG or JPEG by magic, else `image/png`.
pub(crate) fn data_url(bytes: &[u8]) -> String {
    let media = if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else {
        "image/png"
    };
    let mut s = String::with_capacity(bytes.len().div_ceil(3) * 4 + 32);
    s.push_str("data:");
    s.push_str(media);
    s.push_str(";base64,");
    base64_into(bytes, &mut s);
    s
}

/// Standard base64 with `=` padding (RFC 4648), the alphabet the intake accepts.
fn base64_into(bytes: &[u8], out: &mut String) {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(c.get(1).copied().unwrap_or(0)) << 8)
            | u32::from(c.get(2).copied().unwrap_or(0));
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 {
            T[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if c.len() > 2 {
            T[n as usize & 63] as char
        } else {
            '='
        });
    }
}

#[cfg(test)]
#[path = "run_images_tests.rs"]
mod tests;
