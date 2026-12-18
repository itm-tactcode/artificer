//! 0.2.0 vision: a chat request whose newest user turn carries images (OpenAI content parts),
//! for `artificer serve --mmproj` and the desktop app's built-in runtime.
//!
//! Additive: [`ChatMessage`] and [`ChatCompletionRequest`] stay text-only. The
//! images go only on the wire body of [`Client::chat_completion_stream_events_with_images`]:
//! the request's last message (a user turn) is sent as an array of `image_url` parts (base64
//! `data:` URLs, in order) followed by its text, if any. Every earlier turn is sent as before.
//! Only `data:image/...;base64,` URLs leave this crate (no http, https or file URL); the
//! server checks the pixels. Errors never echo an image or its URL.

use serde::{Deserialize, Serialize};

use super::{
    exchange_sse_events, ChatCompletionRequest, ChatCompletionResponse, ChatEvent, ChatExtras,
    Client, ClientError, FinishOnDrop, StreamCancel,
};

/// One OpenAI content part: `{"type":"text","text":…}` or
/// `{"type":"image_url","image_url":{"url":…}}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

/// The `image_url` object of an image part.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageUrl {
    pub url: String,
    /// `"auto"`, `"low"` or `"high"`; not sent when `None` (the server uses auto).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

impl ContentPart {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    /// An image part for a `data:image/...;base64,` URL (see [`check_image_data_url`]).
    pub fn image(url: impl Into<String>) -> Self {
        Self::ImageUrl {
            image_url: ImageUrl {
                url: url.into(),
                detail: None,
            },
        }
    }
}

/// Is `url` a base64 image `data:` URL with a payload (`data:image/<type>;base64,<data>`)?
/// The error is fixed text: it never quotes the URL.
pub fn check_image_data_url(url: &str) -> Result<(), ClientError> {
    const BAD: &str = "an image must be a data:image/...;base64 URL";
    let rest = url
        .get(..11)
        .filter(|p| p.eq_ignore_ascii_case("data:image/"))
        .map(|_| &url[11..])
        .ok_or_else(|| ClientError::Invalid(BAD.into()))?;
    let (header, payload) = rest
        .split_once(',')
        .ok_or_else(|| ClientError::Invalid(BAD.into()))?;
    let base64 = header
        .split(';')
        .skip(1)
        .any(|p| p.trim().eq_ignore_ascii_case("base64"));
    if !base64 || payload.is_empty() {
        return Err(ClientError::Invalid(BAD.into()));
    }
    Ok(())
}

/// The JSON body for `request` with `images` (data URLs, in order) on its last message,
/// which must be a user turn. `stream` replaces the request's flag. The last message's text
/// follows the images as a text part (left out when empty, so an image-only turn is valid).
pub fn request_body_with_images(
    request: &ChatCompletionRequest,
    images: &[String],
    stream: bool,
) -> Result<Vec<u8>, ClientError> {
    let Some(last) = request.messages.last() else {
        return Err(ClientError::Invalid("messages must not be empty".into()));
    };
    if last.role != "user" {
        return Err(ClientError::Invalid(
            "images go on the newest message, which must be a user turn".into(),
        ));
    }
    if images.is_empty() {
        return Err(ClientError::Invalid("no image to send".into()));
    }
    for url in images {
        check_image_data_url(url)?;
    }
    let mut parts: Vec<ContentPart> = images.iter().map(ContentPart::image).collect();
    if let Some(text) = last.content.as_deref().filter(|t| !t.is_empty()) {
        parts.push(ContentPart::text(text));
    }
    let mut wire = request.clone();
    wire.stream = stream;
    let mut value = serde_json::to_value(&wire).map_err(|e| ClientError::Json(e.to_string()))?;
    let parts = serde_json::to_value(parts).map_err(|e| ClientError::Json(e.to_string()))?;
    match value
        .get_mut("messages")
        .and_then(serde_json::Value::as_array_mut)
        .and_then(|m| m.last_mut())
        .and_then(serde_json::Value::as_object_mut)
    {
        Some(obj) => {
            obj.insert("content".into(), parts);
        }
        None => return Err(ClientError::Json("request has no messages array".into())),
    }
    serde_json::to_vec(&value).map_err(|e| ClientError::Json(e.to_string()))
}

impl Client {
    /// [`Client::chat_completion_stream_events`] with `images` (base64 `data:image/` URLs)
    /// on the request's last message, a user turn (see [`request_body_with_images`]). Stop works
    /// the same way, including while the server is still reading the images (no chunk yet: the
    /// cancel goes out without an id and stops whatever is running).
    pub fn chat_completion_stream_events_with_images(
        &self,
        request: &ChatCompletionRequest,
        images: &[String],
        cancel: &StreamCancel,
        mut on_event: impl FnMut(ChatEvent<'_>),
    ) -> Result<(ChatCompletionResponse, ChatExtras), ClientError> {
        let _done = FinishOnDrop(cancel);
        let payload = request_body_with_images(request, images, true)?;
        let mut tracked = |ev: ChatEvent<'_>| {
            cancel.note_event(&ev);
            on_event(ev);
        };
        exchange_sse_events(
            &self.endpoint,
            self.timeout,
            "/v1/chat/completions",
            &payload,
            &mut tracked,
            Some(cancel),
        )
    }
}

#[cfg(test)]
#[path = "images_tests.rs"]
mod tests;
