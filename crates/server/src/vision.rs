//! Images in chat requests (Artificer 0.2.0 vision, stage V5): OpenAI `content` parts, `data:`
//! URLs only, the request limits, image placeholders in the prompt, token counting from geometry
//! and the encode under the engine lock.
//!
//! # Flow
//!
//! 1. **Intake** ([`intake`], in the HTTP handler, before the engine lock). A message `content`
//!    may be a string or an array of parts: `{"type":"text","text":...}` and
//!    `{"type":"image_url","image_url":{"url":"data:image/...;base64,...","detail":"auto|low|high"}}`.
//!    Any other part type is a 400 (never dropped). Image parts are accepted only in `user`
//!    messages, only as `data:` URLs with base64 data (http, https, file and every other scheme
//!    are a 400: no network, no local file reads), and only when a vision projector is loaded
//!    (otherwise a 400). In order, before any pixel is decoded: the image count, each payload's
//!    size from its base64 length (before decoding), the base64 itself, the format from the
//!    **magic bytes** (the declared media type is never used to pick a decoder) and the header
//!    dimensions ([`artificer_image::probe`]), the tile plan and its activation budget, and the
//!    total decoded RGB8 bytes of the request. Errors carry message/part indices, sizes and
//!    fixed text only: never input bytes, base64 or paths.
//! 2. **Prompt.** Each image part becomes a *slot* inside the message text: U+FDD3, this process's
//!    random nonce, the image index and the image's position count, U+FDD4. Untrusted text has
//!    U+FDD3 / U+FDD4 removed at intake, and a slot is only recognized with the right nonce, so
//!    a client cannot forge one. [`crate::prompt::to_core_messages`] turns slots in `user`
//!    messages into trusted markup (`push_markup`), so the chat template never sees them as
//!    message text and they end up in template segments of the rendered prompt.
//! 3. **Counting** ([`count_positions`]): the rendered prompt is tokenized in runs split at the
//!    slots (the first run with BOS), exactly as for generation, and each slot adds the
//!    position count computed at intake from the image geometry (wrapper tokens plus
//!    `tiles x tokens_per_tile` embedding rows). The overflow code (`drop`, `compress`,
//!    `error`, the reply fit and `context_length_exceeded`) therefore counts images before any
//!    image is decoded or encoded. A prompt without slots counts exactly as before.
//! 4. **Generation** ([`generate_with_images`], on the blocking thread that holds the engine
//!    lock): the runs become token items and each slot expands, in llama.cpp `mtmd` order for
//!    Idefics3/SmolVLM, to `<fake_token_around_image><row_Y_col_X>` + slice embeddings per
//!    slice, `\n` between grid rows, then `\n\n<fake_token_around_image><global-img>` + overview
//!    embeddings + `<fake_token_around_image>`. Embedding spans are filled by [`ImageEmbedder`]
//!    (one image decoded and encoded at a time, its raw bytes dropped as soon as they are
//!    decoded and its pixels as soon as they are encoded), with Stop and the request's encode
//!    timeout polled before every tile, every encoder block and the projector.
//!
//! Raw uploaded bytes are never stored, logged or sent back: they live in memory for the
//! request only. Logs carry image counts, sizes and token counts only.

use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use artificer_core::vision::{
    plan_tiles, EncodedImage, Mmproj, ProjectorType, RgbImage as EncoderImage, TilePlan,
    VisionEncodeOptions, VisionEncoder, VisionError, DEFAULT_ACTIVATION_BUDGET_BYTES,
    DEFAULT_MAX_TILES,
};
use artificer_core::{LlamaModel, RenderedPrompt, Segment, Tokenizer};
use artificer_runtime::{
    EmbedStatus, EmbeddingSpan, Engine, GenerateConfig, GenerateOutput, PromptItem, RuntimeError,
    SpanAttention, SpanEmbedder, StreamEvent,
};
use serde_json::Value;

/// Start of an image slot in message text (Unicode noncharacter, removed from client text).
pub(crate) const SLOT_OPEN: char = '\u{FDD3}';
/// End of an image slot.
pub(crate) const SLOT_CLOSE: char = '\u{FDD4}';

/// What the compress summarizer sees in place of an image (it cannot see pixels).
pub const IMAGE_SUMMARY_PLACEHOLDER: &str = "[image]";

/// Default encode timeout for all images of one request.
pub const DEFAULT_ENCODE_TIMEOUT_SECS: u64 = 120;

/// Default cap on the decoded RGB8 bytes of all images of one request: four 32 MP images
/// (4 x 96 MiB). Images are decoded one at a time, so the peak at any moment is one image's
/// RGB8 output plus its decoder working memory (up to about 3x the output for progressive
/// JPEG and interlaced PNG, red-team note V2-02) plus the encoder's activation budget.
pub const DEFAULT_MAX_REQUEST_DECODED_BYTES: u64 = artificer_image::DEFAULT_MAX_PIXELS
    * 3
    * artificer_image::DEFAULT_MAX_IMAGES_PER_REQUEST as u64;

/// Image limits for vision requests (scope Q4 defaults, every one adjustable by a `serve` flag).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionLimits {
    /// Most encoded bytes per image (after base64 decoding). Default 8 MiB.
    pub max_image_bytes: usize,
    /// Most pixels per side. Default 8,192.
    pub max_side: u32,
    /// Most pixels per image. Default 32 MP (33,554,432).
    pub max_pixels: u64,
    /// Most images per request. Default 4.
    pub max_images: usize,
    /// Most decoded RGB8 bytes summed over the request's images. Default 384 MiB.
    pub max_request_decoded_bytes: u64,
    /// Most slices per image (the overview tile is extra). Default 16.
    pub max_tiles: u32,
    /// Encoder activation budget per image. Default 512 MiB.
    pub activation_budget_bytes: u64,
    /// Time allowed for decoding and encoding all images of one request.
    pub encode_timeout: Duration,
}

impl Default for VisionLimits {
    fn default() -> Self {
        Self {
            max_image_bytes: artificer_image::DEFAULT_MAX_ENCODED_BYTES,
            max_side: artificer_image::DEFAULT_MAX_SIDE,
            max_pixels: artificer_image::DEFAULT_MAX_PIXELS,
            max_images: artificer_image::DEFAULT_MAX_IMAGES_PER_REQUEST,
            max_request_decoded_bytes: DEFAULT_MAX_REQUEST_DECODED_BYTES,
            max_tiles: DEFAULT_MAX_TILES,
            activation_budget_bytes: DEFAULT_ACTIVATION_BUDGET_BYTES,
            encode_timeout: Duration::from_secs(DEFAULT_ENCODE_TIMEOUT_SECS),
        }
    }
}

/// Base64 characters for `n` bytes (padded).
fn base64_len(n: usize) -> usize {
    n.div_ceil(3).saturating_mul(4)
}

impl VisionLimits {
    /// Ranges a flag may set (one line naming the flag on error).
    pub fn validate(&self) -> Result<(), String> {
        fn range<T: PartialOrd + fmt::Display>(
            name: &str,
            v: T,
            lo: T,
            hi: T,
        ) -> Result<(), String> {
            if v < lo || v > hi {
                return Err(format!("{name} must be between {lo} and {hi} (got {v})"));
            }
            Ok(())
        }
        range("--image-max-bytes", self.max_image_bytes, 1, 64 << 20)?;
        range("--image-max-side", self.max_side, 1, 16_384)?;
        range("--image-max-pixels", self.max_pixels, 1, 128 << 20)?;
        range("--image-max-count", self.max_images, 1, 16)?;
        range(
            "--image-max-request-decoded-bytes",
            self.max_request_decoded_bytes,
            1,
            4 << 30,
        )?;
        range("--image-max-tiles", self.max_tiles, 1, 64)?;
        range(
            "--image-activation-budget-bytes",
            self.activation_budget_bytes,
            1 << 20,
            8 << 30,
        )?;
        range(
            "--image-encode-timeout",
            self.encode_timeout.as_secs(),
            1,
            3600,
        )?;
        Ok(())
    }

    /// The request body cap while a vision projector is loaded: the text-only cap plus room for
    /// `max_images` base64 payloads of `max_image_bytes` (and their JSON framing). The text-only
    /// cap still applies to requests without image parts.
    pub fn body_cap(&self, text_cap: usize) -> usize {
        let per_image = base64_len(self.max_image_bytes).saturating_add(256);
        text_cap.saturating_add(per_image.saturating_mul(self.max_images))
    }

    /// Limits for `artificer_image` (probe and decode).
    pub fn image_limits(&self) -> artificer_image::ImageLimits {
        artificer_image::ImageLimits {
            max_encoded_bytes: self.max_image_bytes,
            max_side: self.max_side,
            max_pixels: self.max_pixels,
            max_images_per_request: self.max_images,
            max_total_pixels_per_request: self.max_request_decoded_bytes / 3,
            ..artificer_image::ImageLimits::default()
        }
    }

    fn encode_opts(&self, detail: Detail) -> VisionEncodeOptions {
        VisionEncodeOptions {
            // "low": one slice plus the overview (the smallest Idefics3 plan).
            max_tiles: if detail == Detail::Low {
                1
            } else {
                self.max_tiles
            },
            activation_budget_bytes: self.activation_budget_bytes,
            max_input_side: self.max_side,
            max_input_pixels: self.max_pixels,
        }
    }
}

/// OpenAI `image_url.detail`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Detail {
    Auto,
    Low,
    High,
}

// ── Slots ────────────────────────────────────────────────────────────────────

fn nonce() -> &'static str {
    static NONCE: OnceLock<String> = OnceLock::new();
    NONCE.get_or_init(|| uuid::Uuid::new_v4().simple().to_string())
}

/// An image slot found in text: the request image it stands for and its position count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Slot {
    pub index: usize,
    pub positions: usize,
}

/// The slot text for image `index` taking `positions` positions.
pub(crate) fn slot_text(index: usize, positions: usize) -> String {
    format!("{SLOT_OPEN}{}:{index}:{positions}{SLOT_CLOSE}", nonce())
}

/// Text or a slot, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotPiece<'a> {
    Text(&'a str),
    Slot(Slot),
}

/// Parse a slot body (between the delimiters).
fn parse_slot(body: &str) -> Option<Slot> {
    let mut it = body.splitn(3, ':');
    if it.next()? != nonce() {
        return None;
    }
    let index = it.next()?;
    let positions = it.next()?;
    let digits = |s: &str| !s.is_empty() && s.len() <= 12 && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(index) || !digits(positions) {
        return None;
    }
    Some(Slot {
        index: index.parse().ok()?,
        positions: positions.parse().ok()?,
    })
}

/// True when `s` may hold a slot (cheap check before [`split_slots`]).
pub(crate) fn may_have_slot(s: &str) -> bool {
    s.contains(SLOT_OPEN)
}

/// Split `s` at the valid slots. Anything that is not a well-formed slot with this process's
/// nonce stays text.
pub(crate) fn split_slots(s: &str) -> Vec<SlotPiece<'_>> {
    let mut out = Vec::new();
    let mut text_start = 0;
    let mut search = 0;
    while let Some(off) = s[search..].find(SLOT_OPEN) {
        let open = search + off;
        let body_start = open + SLOT_OPEN.len_utf8();
        let parsed = s[body_start..].find(SLOT_CLOSE).and_then(|len| {
            parse_slot(&s[body_start..body_start + len])
                .map(|slot| (slot, body_start + len + SLOT_CLOSE.len_utf8()))
        });
        match parsed {
            Some((slot, end)) => {
                if open > text_start {
                    out.push(SlotPiece::Text(&s[text_start..open]));
                }
                out.push(SlotPiece::Slot(slot));
                text_start = end;
                search = end;
            }
            None => search = body_start,
        }
    }
    if text_start < s.len() {
        out.push(SlotPiece::Text(&s[text_start..]));
    }
    out
}

/// Prompt positions of the images whose slots are in `s` (0 without slots).
pub(crate) fn slot_positions(s: &str) -> usize {
    if !may_have_slot(s) {
        return 0;
    }
    split_slots(s)
        .iter()
        .map(|p| match p {
            SlotPiece::Slot(slot) => slot.positions,
            SlotPiece::Text(_) => 0,
        })
        .sum()
}

/// `s` with every valid slot replaced by `with` (the summarizer's `[image]`).
pub(crate) fn replace_slots(s: &str, with: &str) -> String {
    if !may_have_slot(s) {
        return s.to_owned();
    }
    split_slots(s)
        .into_iter()
        .map(|p| match p {
            SlotPiece::Text(t) => t,
            SlotPiece::Slot(_) => with,
        })
        .collect()
}

/// `s` without the slot delimiter characters (client and model text).
pub(crate) fn strip_slot_chars(s: &str) -> String {
    s.chars()
        .filter(|&c| c != SLOT_OPEN && c != SLOT_CLOSE)
        .collect()
}

/// Remove the slot delimiters from every string in `v` (keys too).
pub(crate) fn strip_value(v: &mut Value) {
    match v {
        Value::String(s) => {
            if s.contains([SLOT_OPEN, SLOT_CLOSE]) {
                *s = strip_slot_chars(s);
            }
        }
        Value::Array(a) => a.iter_mut().for_each(strip_value),
        Value::Object(m) => {
            if m.keys().any(|k| k.contains([SLOT_OPEN, SLOT_CLOSE])) {
                let old = std::mem::take(m);
                for (k, mut val) in old {
                    strip_value(&mut val);
                    m.insert(strip_slot_chars(&k), val);
                }
            } else {
                m.values_mut().for_each(strip_value);
            }
        }
        _ => {}
    }
}

// ── Prompt encoding with slots ───────────────────────────────────────────────

/// A rendered prompt as token runs and image slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PromptPiece {
    Tokens(Vec<u32>),
    Image(Slot),
}

/// Tokenize `prompt` split at its image slots: each run between slots is encoded on its own
/// (the first with BOS / EOS per the GGUF flags, the rest without), as llama.cpp `mtmd`
/// tokenizes the text chunks around an image. Slots are only looked for in template
/// segments (trusted markup). Without slots this is exactly `prompt.encode(tok, true)`.
pub(crate) fn encode_prompt(
    tok: &Tokenizer,
    prompt: &RenderedPrompt,
) -> artificer_core::Result<Vec<PromptPiece>> {
    let segments = prompt.segments();
    let has_slot = segments.iter().any(|s| match s {
        Segment::Template(t) => {
            may_have_slot(t)
                && split_slots(t)
                    .iter()
                    .any(|p| matches!(p, SlotPiece::Slot(_)))
        }
        Segment::Text(_) => false,
    });
    if !has_slot {
        return Ok(vec![PromptPiece::Tokens(prompt.encode(tok, true)?)]);
    }
    let mut out = Vec::new();
    let mut run: Vec<Segment<'_>> = Vec::new();
    let mut first = true;
    let flush = |run: &mut Vec<Segment<'_>>, first: &mut bool, out: &mut Vec<PromptPiece>| {
        let ids = tok.encode_segments(run, *first);
        run.clear();
        *first = false;
        ids.map(|ids| {
            if !ids.is_empty() {
                out.push(PromptPiece::Tokens(ids));
            }
        })
    };
    for seg in segments {
        match seg {
            Segment::Text(t) => run.push(Segment::Text(t)),
            Segment::Template(t) => {
                for piece in split_slots(t) {
                    match piece {
                        SlotPiece::Text(x) => run.push(Segment::Template(x)),
                        SlotPiece::Slot(slot) => {
                            flush(&mut run, &mut first, &mut out)?;
                            out.push(PromptPiece::Image(slot));
                        }
                    }
                }
            }
        }
    }
    if first || !run.is_empty() {
        flush(&mut run, &mut first, &mut out)?;
    }
    Ok(out)
}

/// Positions `prompt` takes: its tokens plus each image slot's position count (from the
/// image geometry, before any decode or encode). Without slots, `prompt.encode(tok, true)`'s
/// length.
pub(crate) fn count_positions(
    tok: &Tokenizer,
    prompt: &RenderedPrompt,
) -> artificer_core::Result<usize> {
    Ok(encode_prompt(tok, prompt)?
        .iter()
        .map(|p| match p {
            PromptPiece::Tokens(ids) => ids.len(),
            PromptPiece::Image(s) => s.positions,
        })
        .fold(0usize, usize::saturating_add))
}

/// True when the rendered prompt still holds an image slot (an image turn may have been
/// dropped by the overflow handling).
pub(crate) fn prompt_has_images(prompt: &RenderedPrompt) -> bool {
    prompt.segments().iter().any(|s| match s {
        Segment::Template(t) => {
            may_have_slot(t)
                && split_slots(t)
                    .iter()
                    .any(|p| matches!(p, SlotPiece::Slot(_)))
        }
        Segment::Text(_) => false,
    })
}

// ── Loaded projector ─────────────────────────────────────────────────────────

/// One step of an image's expansion: wrapper tokens or a tile's embedding rows.
enum Step<'a> {
    Tokens(&'a [u32]),
    Tile(Tile),
}

/// One tile of an image's expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tile {
    /// Slice `k` in row-major grid order.
    Slice(usize),
    Overview,
}

/// A vision projector loaded next to the text model, with its request limits.
pub struct VisionState {
    mmproj: Arc<Mmproj>,
    limits: VisionLimits,
    tokens_per_tile: usize,
    /// Text-model tokens of the Idefics3 wrappers (llama.cpp `mtmd` lookups).
    row_end: Vec<u32>,
    overview_start: Vec<u32>,
    overview_end: Vec<u32>,
    /// The text model's tokenizer, for the per-slice `<row_Y_col_X>` wrappers.
    tokenizer: Tokenizer,
}

impl fmt::Debug for VisionState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisionState")
            .field("projector", &self.mmproj.projector().as_str())
            .field("tokens_per_tile", &self.tokens_per_tile)
            .field("limits", &self.limits)
            .finish()
    }
}

/// The id whose piece is exactly `piece` (first match, as llama.cpp `mtmd` `lookup_token`),
/// else the plain encoding of `piece`.
fn lookup_piece(tok: &Tokenizer, piece: &str) -> artificer_core::Result<Vec<u32>> {
    for id in 0..tok.vocab_size() as u32 {
        if tok.decode_token(id, false) == piece {
            return Ok(vec![id]);
        }
    }
    tok.encode(piece, false)
}

impl VisionState {
    /// Check `mmproj` against the loaded text model and set up the prompt wrappers. Errors
    /// never name a path.
    pub fn new(mmproj: Mmproj, text: &LlamaModel, limits: VisionLimits) -> Result<Self, String> {
        Self::with_shared(Arc::new(mmproj), text, limits)
    }

    fn with_shared(
        mmproj: Arc<Mmproj>,
        text: &LlamaModel,
        limits: VisionLimits,
    ) -> Result<Self, String> {
        limits.validate()?;
        mmproj
            .validate_against_text_model(&text.config)
            .map_err(|e| format!("the vision projector does not fit this model: {e}"))?;
        if mmproj.projector() != ProjectorType::Idefics3 {
            return Err(format!(
                "vision projector type {} has no encoder yet (supported: idefics3)",
                mmproj.projector().as_str()
            ));
        }
        VisionEncoder::new(&mmproj).map_err(|e| format!("vision projector: {e}"))?;
        let tok = &text.tokenizer;
        let fake = tok.special_token_id("<fake_token_around_image>");
        let global = tok.special_token_id("<global-img>");
        let (Some(fake), Some(global)) = (fake, global) else {
            return Err(
                "the text model's vocabulary has no <fake_token_around_image> and \
                        <global-img> tokens; an idefics3 projector needs its SmolVLM text model"
                    .into(),
            );
        };
        let tokens_per_tile = usize::try_from(mmproj.geometry().tokens_per_tile)
            .map_err(|_| "vision projector: tokens per tile overflow".to_owned())?;
        let row_end = lookup_piece(tok, "\n").map_err(|e| e.to_string())?;
        let mut overview_start = lookup_piece(tok, "\n\n").map_err(|e| e.to_string())?;
        overview_start.extend([fake, global]);
        Ok(Self {
            mmproj,
            limits,
            tokens_per_tile,
            row_end,
            overview_start,
            overview_end: vec![fake],
            tokenizer: tok.clone(),
        })
    }

    pub fn limits(&self) -> &VisionLimits {
        &self.limits
    }

    pub fn projector(&self) -> ProjectorType {
        self.mmproj.projector()
    }

    pub fn tokens_per_tile(&self) -> usize {
        self.tokens_per_tile
    }

    /// Re-check this projector against a newly loaded text model (`POST /v1/models/load`).
    pub fn rebind(&self, text: &LlamaModel) -> Result<Self, String> {
        Self::with_shared(Arc::clone(&self.mmproj), text, self.limits)
    }

    /// `GET /v1/models` / `/health` facts (no path).
    pub fn card(&self) -> Value {
        serde_json::json!({
            "projector": self.mmproj.projector().as_str(),
            "tokens_per_tile": self.tokens_per_tile,
            "max_images": self.limits.max_images,
            "max_image_bytes": self.limits.max_image_bytes,
            "max_side": self.limits.max_side,
            "max_pixels": self.limits.max_pixels,
            "max_tiles": self.limits.max_tiles,
            "image_url": "data: URLs only (base64 PNG or JPEG)",
        })
    }

    fn slice_start(&self, y: u32, x: u32) -> artificer_core::Result<Vec<u32>> {
        self.tokenizer.encode(
            &format!("<fake_token_around_image><row_{}_col_{}>", y + 1, x + 1),
            false,
        )
    }

    /// Walk the Idefics3 expansion of `plan` in llama.cpp `mtmd` order: slices row by row
    /// (`\n` between rows), then the overview.
    fn expand(
        &self,
        plan: &TilePlan,
        step: &mut dyn FnMut(Step<'_>),
    ) -> artificer_core::Result<()> {
        let mut k = 0usize;
        for y in 0..plan.grid_y {
            for x in 0..plan.grid_x {
                step(Step::Tokens(&self.slice_start(y, x)?));
                step(Step::Tile(Tile::Slice(k)));
                k += 1;
            }
            if y + 1 != plan.grid_y {
                step(Step::Tokens(&self.row_end));
            }
        }
        step(Step::Tokens(&self.overview_start));
        step(Step::Tile(Tile::Overview));
        step(Step::Tokens(&self.overview_end));
        Ok(())
    }

    /// Positions one image with `plan` takes in the prompt.
    fn positions(&self, plan: &TilePlan) -> Result<usize, String> {
        let mut n = 0usize;
        let tpt = self.tokens_per_tile;
        self.expand(plan, &mut |s| {
            n = n.saturating_add(match s {
                Step::Tokens(t) => t.len(),
                Step::Tile(_) => tpt,
            })
        })
        .map_err(|e| e.to_string())?;
        Ok(n)
    }
}

// ── Request images ───────────────────────────────────────────────────────────

/// One accepted image, probed and planned, waiting for the engine. The raw bytes are taken
/// (and dropped) when the image is decoded.
struct PendingImage {
    bytes: Mutex<Option<Vec<u8>>>,
    width: u32,
    height: u32,
    plan: TilePlan,
    opts: VisionEncodeOptions,
    positions: usize,
}

/// The images of one request, in the order their parts appeared.
pub struct RequestImages {
    vision: Arc<VisionState>,
    images: Vec<PendingImage>,
}

impl fmt::Debug for RequestImages {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Sizes only: never the bytes.
        let dims: Vec<(u32, u32, usize)> = self
            .images
            .iter()
            .map(|i| (i.width, i.height, i.positions))
            .collect();
        f.debug_struct("RequestImages")
            .field("count", &self.images.len())
            .field("width_height_positions", &dims)
            .finish()
    }
}

impl RequestImages {
    pub fn len(&self) -> usize {
        self.images.len()
    }

    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    /// Prompt positions of all images.
    pub fn positions(&self) -> usize {
        self.images.iter().map(|i| i.positions).sum()
    }
}

/// True when some message's `content` is an array of parts (the request takes the
/// [`intake`] path; string-only requests are parsed exactly as before 0.2.0).
pub(crate) fn has_content_parts(body: &Value) -> bool {
    body.get("messages")
        .and_then(Value::as_array)
        .is_some_and(|ms| {
            ms.iter()
                .any(|m| m.get("content").is_some_and(Value::is_array))
        })
}

/// Strict standard base64 (RFC 4648 alphabet, `=` padding optional, no whitespace).
pub(crate) fn decode_base64(s: &[u8]) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    }
    let body = match s {
        [rest @ .., b'=', b'='] => rest,
        [rest @ .., b'='] => rest,
        _ => s,
    };
    let padded = body.len() != s.len();
    if padded && s.len() % 4 != 0 {
        return None;
    }
    if body.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(body.len() / 4 * 3 + 2).ok()?;
    for chunk in body.chunks(4) {
        let mut acc = 0u32;
        for &c in chunk {
            acc = (acc << 6) | val(c)?;
        }
        match chunk.len() {
            4 => out.extend_from_slice(&[(acc >> 16) as u8, (acc >> 8) as u8, acc as u8]),
            3 => {
                if acc & 0b11 != 0 {
                    return None;
                }
                let acc = acc >> 2;
                out.extend_from_slice(&[(acc >> 8) as u8, acc as u8]);
            }
            2 => {
                if acc & 0b1111 != 0 {
                    return None;
                }
                out.push((acc >> 4) as u8);
            }
            _ => return None,
        }
    }
    Some(out)
}

/// Parse a `data:` URL into its base64 payload. Never echoes the URL.
fn data_url_payload(url: &str) -> Result<&str, &'static str> {
    let Some(scheme) = url.get(..5) else {
        return Err("only data: URLs are accepted for images (no http, https or file URLs)");
    };
    if !scheme.eq_ignore_ascii_case("data:") {
        return Err("only data: URLs are accepted for images (no http, https or file URLs)");
    }
    let rest = &url[5..];
    let Some(comma) = rest.find(',') else {
        return Err("the data: URL has no data");
    };
    let header = &rest[..comma];
    let mut params = header.split(';');
    let media = params.next().unwrap_or("").trim();
    let base64 = params.any(|p| p.trim().eq_ignore_ascii_case("base64"));
    if !base64 {
        return Err("the data: URL must be base64 (data:image/png;base64,...)");
    }
    let is_image = media.is_empty()
        || media
            .get(..6)
            .is_some_and(|p| p.eq_ignore_ascii_case("image/"));
    if !is_image {
        return Err("the data: URL must have an image media type (data:image/...)");
    }
    let payload = &rest[comma + 1..];
    if payload.is_empty() {
        return Err("the data: URL has no data");
    }
    Ok(payload)
}

/// One image part found by the first pass.
struct ImagePart {
    message: usize,
    part: usize,
    url: String,
    detail: Detail,
}

fn part_error(message: usize, part: usize, what: impl fmt::Display) -> String {
    format!("messages[{message}].content[{part}]: {what}")
}

/// Turn `content` arrays into strings (image parts into slots) and check every image. On
/// success, every message `content` is a string or null and the request deserializes as a
/// text request; the result holds the images (`None` when there are none). The error is a
/// 400 message with indices, sizes and fixed text only.
pub(crate) fn intake(
    body: &mut Value,
    vision: Option<&Arc<VisionState>>,
) -> Result<Option<RequestImages>, String> {
    strip_value(body);
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return Ok(None);
    };

    // Pass 1: shape of every part, no decoding.
    let mut parts_found: Vec<ImagePart> = Vec::new();
    for (mi, m) in messages.iter().enumerate() {
        let Some(parts) = m.get("content").and_then(Value::as_array) else {
            continue;
        };
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        for (pi, p) in parts.iter().enumerate() {
            let Some(obj) = p.as_object() else {
                return Err(part_error(
                    mi,
                    pi,
                    "a content part must be an object with a type",
                ));
            };
            match obj.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if !obj.get("text").is_some_and(Value::is_string) {
                        return Err(part_error(mi, pi, "a text part needs a string \"text\""));
                    }
                }
                Some("image_url") => {
                    if role != "user" {
                        return Err(part_error(
                            mi,
                            pi,
                            "image parts are only accepted in user messages",
                        ));
                    }
                    let Some(iu) = obj.get("image_url").and_then(Value::as_object) else {
                        return Err(part_error(
                            mi,
                            pi,
                            "an image_url part needs an \"image_url\" object with a \"url\"",
                        ));
                    };
                    let Some(url) = iu.get("url").and_then(Value::as_str) else {
                        return Err(part_error(mi, pi, "image_url.url must be a string"));
                    };
                    let detail = match iu.get("detail") {
                        None | Some(Value::Null) => Detail::Auto,
                        Some(Value::String(d)) if d == "auto" => Detail::Auto,
                        Some(Value::String(d)) if d == "low" => Detail::Low,
                        Some(Value::String(d)) if d == "high" => Detail::High,
                        Some(_) => {
                            return Err(part_error(
                                mi,
                                pi,
                                "image_url.detail must be \"auto\", \"low\" or \"high\"",
                            ))
                        }
                    };
                    parts_found.push(ImagePart {
                        message: mi,
                        part: pi,
                        url: url.to_owned(),
                        detail,
                    });
                }
                Some(_) => {
                    return Err(part_error(
                        mi,
                        pi,
                        "unsupported content part type (supported: text, image_url)",
                    ))
                }
                None => {
                    return Err(part_error(
                        mi,
                        pi,
                        "a content part must have a string \"type\"",
                    ))
                }
            }
        }
    }

    let vision = match (parts_found.is_empty(), vision) {
        (true, _) => None,
        (false, Some(v)) => Some(v),
        (false, None) => {
            return Err(
                "this model does not accept images: no vision projector is loaded \
                        (start the server with --mmproj)"
                    .into(),
            )
        }
    };

    // Pass 2: check every image before any pixel is decoded.
    let mut images: Vec<PendingImage> = Vec::new();
    let mut slots: Vec<(usize, usize, String)> = Vec::new();
    if let Some(v) = vision {
        let limits = v.limits;
        if parts_found.len() > limits.max_images {
            return Err(format!(
                "request has {} images; the limit is {}",
                parts_found.len(),
                limits.max_images
            ));
        }
        let ilimits = limits.image_limits();
        let mut decoded_total: u64 = 0;
        for (k, part) in parts_found.iter().enumerate() {
            let (mi, pi) = (part.message, part.part);
            let payload = data_url_payload(&part.url).map_err(|e| part_error(mi, pi, e))?;
            if payload.len() > base64_len(limits.max_image_bytes) {
                return Err(part_error(
                    mi,
                    pi,
                    format!(
                        "image is over the limit of {} bytes (before base64)",
                        limits.max_image_bytes
                    ),
                ));
            }
            let bytes = decode_base64(payload.as_bytes())
                .ok_or_else(|| part_error(mi, pi, "image data is not valid base64"))?;
            let info =
                artificer_image::probe(&bytes, &ilimits).map_err(|e| part_error(mi, pi, e))?;
            decoded_total = decoded_total.saturating_add(info.pixels().saturating_mul(3));
            if decoded_total > limits.max_request_decoded_bytes {
                return Err(format!(
                    "the request's images decode to more than {} bytes of RGB pixels",
                    limits.max_request_decoded_bytes
                ));
            }
            let opts = limits.encode_opts(part.detail);
            let plan = plan_tiles(&v.mmproj, info.width, info.height, &opts)
                .map_err(|e| part_error(mi, pi, e))?;
            let encoder = VisionEncoder::new(&v.mmproj).map_err(|e| part_error(mi, pi, e))?;
            let needed = encoder
                .image_activation_bytes(&plan, info.width, info.height)
                .ok_or_else(|| part_error(mi, pi, "image is too large to encode"))?;
            if needed > opts.activation_budget_bytes {
                return Err(part_error(
                    mi,
                    pi,
                    VisionError::ActivationBudget {
                        needed,
                        budget: opts.activation_budget_bytes,
                    },
                ));
            }
            let positions = v.positions(&plan)?;
            slots.push((mi, pi, slot_text(k, positions)));
            images.push(PendingImage {
                bytes: Mutex::new(Some(bytes)),
                width: info.width,
                height: info.height,
                plan,
                opts,
                positions,
            });
        }
    }

    // Pass 3: content arrays become strings.
    let mut slot_iter = slots.into_iter().peekable();
    for (mi, m) in messages.iter_mut().enumerate() {
        let Some(parts) = m.get("content").and_then(Value::as_array) else {
            continue;
        };
        let mut text = String::new();
        for (pi, p) in parts.iter().enumerate() {
            match p.get("type").and_then(Value::as_str) {
                Some("text") => text.push_str(p.get("text").and_then(Value::as_str).unwrap_or("")),
                _ => {
                    if let Some((_, _, s)) = slot_iter.next_if(|(a, b, _)| *a == mi && *b == pi) {
                        text.push_str(&s);
                    }
                }
            }
        }
        if let Some(obj) = m.as_object_mut() {
            obj.insert("content".into(), Value::String(text));
        }
    }

    Ok(vision.map(|v| RequestImages {
        vision: Arc::clone(v),
        images,
    }))
}

// ── Generation ───────────────────────────────────────────────────────────────

/// Fills the image spans: decodes and encodes one image at a time on first use.
struct ImageEmbedder<'a> {
    encoder: VisionEncoder<'a>,
    images: &'a RequestImages,
    spans: Vec<(usize, Tile)>,
    current: Option<(usize, EncodedImage)>,
    deadline: Instant,
    timeout: Duration,
}

impl ImageEmbedder<'_> {
    fn encode(
        &mut self,
        index: usize,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> artificer_runtime::Result<Option<EncodedImage>> {
        let img = self
            .images
            .images
            .get(index)
            .ok_or_else(|| RuntimeError::Other("image index out of range".into()))?;
        let bytes = img
            .bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or_else(|| RuntimeError::Other("an image was used twice in one prompt".into()))?;
        let limits = self.images.vision.limits.image_limits();
        let rgb = artificer_image::decode(&bytes, &limits)
            .map_err(|e| RuntimeError::Other(format!("image {index}: {e}")))?;
        drop(bytes);
        let rgb = EncoderImage::new(rgb.width, rgb.height, rgb.pixels)
            .map_err(|e| RuntimeError::Other(format!("image {index}: {e}")))?;
        let deadline = self.deadline;
        let mut timed_out = false;
        let result = {
            let mut cancel = || {
                if Instant::now() >= deadline {
                    timed_out = true;
                    return true;
                }
                is_cancelled()
            };
            self.encoder
                .encode_image(&rgb, &img.opts, Some(&mut cancel))
        };
        drop(rgb);
        match result {
            Ok(e) => Ok(Some(e)),
            Err(VisionError::Cancelled) if timed_out => Err(RuntimeError::Other(format!(
                "reading the images took longer than the {} s limit (--image-encode-timeout)",
                self.timeout.as_secs()
            ))),
            Err(VisionError::Cancelled) => Ok(None),
            Err(e) => Err(RuntimeError::Other(format!("image {index}: {e}"))),
        }
    }
}

impl SpanEmbedder for ImageEmbedder<'_> {
    fn embed(
        &mut self,
        span: usize,
        out: &mut [f32],
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> artificer_runtime::Result<EmbedStatus> {
        let (index, tile) = *self
            .spans
            .get(span)
            .ok_or_else(|| RuntimeError::Other("image span out of range".into()))?;
        if self.current.as_ref().map(|c| c.0) != Some(index) {
            self.current = None;
            match self.encode(index, is_cancelled)? {
                Some(e) => self.current = Some((index, e)),
                None => return Ok(EmbedStatus::Cancelled),
            }
        }
        let Some((_, enc)) = self.current.as_ref() else {
            return Err(RuntimeError::Other("image encode missing".into()));
        };
        let rows: &[f32] = match tile {
            Tile::Overview => &enc.overview,
            Tile::Slice(k) => enc
                .slices
                .get(k)
                .map(Vec::as_slice)
                .ok_or_else(|| RuntimeError::Other("image slice out of range".into()))?,
        };
        if rows.len() != out.len() {
            return Err(RuntimeError::Other(format!(
                "image embedding has {} values, the prompt span {}",
                rows.len(),
                out.len()
            )));
        }
        out.copy_from_slice(rows);
        Ok(EmbedStatus::Complete)
    }
}

/// Decode error text for a kept image whose pixels do not decode (V5-01): a 400, not a
/// 500. Fixed text from the image decoder plus the image index; never input bytes.
pub(crate) const UNDECODABLE_PREFIX: &str = "image ";

/// Check that every image the final prompt still holds (after overflow dropping or
/// compressing) decodes. Images whose turns were dropped are not read. The decoded pixels
/// are dropped again; generation decodes each kept image once more, one at a time, under
/// the engine lock, so peak memory stays one image. Err is the 400 message.
pub(crate) fn check_kept_images_decode(
    tokenizer: &Tokenizer,
    prompt: &RenderedPrompt,
    images: Option<&RequestImages>,
) -> Result<(), String> {
    let Some(images) = images.filter(|_| prompt_has_images(prompt)) else {
        return Ok(());
    };
    let pieces = encode_prompt(tokenizer, prompt).map_err(|e| e.to_string())?;
    let mut checked = vec![false; images.images.len()];
    for piece in pieces {
        let PromptPiece::Image(slot) = piece else {
            continue;
        };
        let Some(img) = images.images.get(slot.index) else {
            continue;
        };
        if std::mem::replace(&mut checked[slot.index], true) {
            continue;
        }
        let bytes = img.bytes.lock().unwrap_or_else(|e| e.into_inner());
        let Some(bytes) = bytes.as_deref() else {
            continue;
        };
        let limits = images.vision.limits.image_limits();
        if let Err(e) = artificer_image::decode(bytes, &limits) {
            return Err(format!("{UNDECODABLE_PREFIX}{}: {e}", slot.index));
        }
    }
    Ok(())
}

/// True for the same decode failure raised later inside generation (a kept image that does
/// not decode), so that path answers 400 as well. Timeouts and encoder errors stay 5xx.
pub(crate) fn is_undecodable_image_error(msg: &str) -> bool {
    let Some(rest) = msg.strip_prefix(UNDECODABLE_PREFIX) else {
        return false;
    };
    let digits = rest.chars().take_while(char::is_ascii_digit).count();
    if digits == 0 || !rest[digits..].starts_with(": ") {
        return false;
    }
    let reason = &rest[digits + 2..];
    reason.contains("could not be decoded")
        || reason.contains("is truncated")
        || reason.contains("is malformed")
        || reason.contains("trailing data")
        || reason.contains("unsupported feature")
        || reason.contains("not supported")
}

/// Generate the reply for `prompt` (with image slots) followed by `extra` tokens: the
/// prompt is tokenized around the slots, each slot expanded and checked against the image
/// it names, then [`Engine::generate_spliced_cancellable`] counts positions against the
/// context (before any decode or encode), encodes the images through [`ImageEmbedder`] and
/// prefills. Stop (`is_cancelled`) is polled inside the encode; the request's encode timeout
/// is an error.
pub(crate) fn generate_with_images<F, C>(
    engine: &mut Engine,
    prompt: &RenderedPrompt,
    extra: &[u32],
    images: &RequestImages,
    cfg: &GenerateConfig,
    on_token: F,
    is_cancelled: C,
) -> artificer_runtime::Result<GenerateOutput>
where
    F: FnMut(StreamEvent),
    C: FnMut() -> bool,
{
    let vision = &images.vision;
    let pieces = encode_prompt(&engine.model().tokenizer, prompt)?;
    let mut items: Vec<PromptItem> = Vec::new();
    let mut spans: Vec<(usize, Tile)> = Vec::new();
    let mut used = vec![false; images.images.len()];
    let mut rows = 0usize;
    let tpt = vision.tokens_per_tile;
    for piece in pieces {
        match piece {
            PromptPiece::Tokens(ids) => items.extend(ids.into_iter().map(PromptItem::Token)),
            PromptPiece::Image(slot) => {
                let img = images.images.get(slot.index).ok_or_else(|| {
                    RuntimeError::Other(
                        "the prompt names an image the request does not have".into(),
                    )
                })?;
                if std::mem::replace(&mut used[slot.index], true) {
                    return Err(RuntimeError::Other(
                        "an image appears twice in the prompt".into(),
                    ));
                }
                if slot.positions != img.positions {
                    return Err(RuntimeError::Other(
                        "image slot does not match its image".into(),
                    ));
                }
                let before = items.len();
                // Idefics3 images attend causally (llama.cpp only makes Gemma 3 images
                // bidirectional).
                vision.expand(&img.plan, &mut |s| match s {
                    Step::Tokens(t) => items.extend(t.iter().copied().map(PromptItem::Token)),
                    Step::Tile(tile) => {
                        items.push(PromptItem::Embedding(EmbeddingSpan {
                            rows: rows..rows + tpt,
                            attention: SpanAttention::Causal,
                        }));
                        rows += tpt;
                        spans.push((slot.index, tile));
                    }
                })?;
                let added: usize = items[before..].iter().map(PromptItem::positions).sum();
                if added != img.positions {
                    return Err(RuntimeError::Other(
                        "image expansion does not match its slot".into(),
                    ));
                }
            }
        }
    }
    items.extend(extra.iter().copied().map(PromptItem::Token));
    tracing::info!(
        images = spans.iter().filter(|(_, t)| *t == Tile::Overview).count(),
        embedding_rows = rows,
        "vision request: encoding images"
    );
    let encoder = VisionEncoder::new(&vision.mmproj)
        .map_err(|e| RuntimeError::Other(format!("vision projector: {e}")))?;
    let timeout = vision.limits.encode_timeout;
    let mut embedder = ImageEmbedder {
        encoder,
        images,
        spans,
        current: None,
        deadline: Instant::now() + timeout,
        timeout,
    };
    engine.generate_spliced_cancellable(&items, &mut embedder, cfg, on_token, is_cancelled)
}

#[cfg(test)]
#[path = "vision_tests.rs"]
mod tests;
