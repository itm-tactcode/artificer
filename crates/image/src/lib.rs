//! Image intake for vision models (Artificer 0.2.0, item V2).
//!
//! Turns untrusted encoded bytes (from a request body, a file the user picked, ...) into an [`RgbImage`]: 8-bit RGB,
//! row-major, no padding. Nothing here does I/O, logs, spawns threads or touches the network.
//!
//! # What is accepted
//!
//! **PNG and JPEG only**, identified by their magic bytes ([`sniff`]); a declared MIME type or file extension is never
//! consulted. WebP, GIF, AVIF/HEIF, BMP, TIFF, JPEG XL, ICO and QOI are recognized and refused with
//! [`ImageError::UnsupportedFormat`]; anything else is [`ImageError::UnknownFormat`]. Animated images are refused:
//! any APNG chunk (`acTL`, `fcTL`, `fdAT`) gives [`ImageError::Animated`], even for a one-frame APNG, and GIF is
//! refused as a format. JPEG processes other than baseline, extended sequential and progressive Huffman (lossless,
//! hierarchical, arithmetic-coded, 12-bit) are refused with [`ImageError::UnsupportedFeature`].
//!
//! # Order of checks
//!
//! All of these run before any pixel buffer is allocated:
//!
//! 1. Encoded size: empty input and input over [`ImageLimits::max_encoded_bytes`] are refused.
//! 2. Magic sniff (above).
//! 3. A structural walk of the container that allocates nothing: the PNG chunk list (`IHDR` first, `IEND` last) or
//!    the JPEG marker/segment list through `EOI`. Width and height are checked against
//!    [`ImageLimits::max_side`] and [`ImageLimits::max_pixels`] **as soon as the `IHDR`/`SOFn` header is read**,
//!    before the rest of the file is looked at, so a tiny file declaring huge dimensions fails here. The walk also
//!    refuses truncated files (no `IEND`/`EOI`, or a chunk/segment running past the end). A PNG with **trailing
//!    data** after `IEND` is refused (polyglot files, appended payloads). For a JPEG, only the first image is used:
//!    the walk finds the `EOI` that ends it (structurally, never by searching for `FF D9`, so an `FF D9` inside an
//!    EXIF thumbnail or MPF index does not end it early), and every byte after it is discarded without being parsed,
//!    stored, logged or forwarded (owner decision, 9:51 PM ET Dec 16; this accepts motion photos and MPO). The 8 MiB
//!    cap applies to the whole upload, before slicing; the pixel limits apply to the decoded first image. The same
//!    walk refuses JPEG **Extended XMP** APP1 segments and caps the number (`ImageLimits::max_jpeg_metadata_segments`,
//!    default 64) and bytes (`ImageLimits::max_jpeg_metadata_bytes`, default 1 MiB) of APPn/COM segments of the first
//!    image, before the decoder sees them (red-team finding V2-01: unbounded Extended XMP made zune-jpeg quadratic in CPU).
//! 4. Decode into a buffer reserved with `try_reserve_exact` (allocation failure is [`ImageError::OutOfMemory`],
//!    not an abort). The decoders are configured with the exact dimensions from step 3 as their own limits, and
//!    their headers must agree with the walk.
//!
//! [`decode_request`] adds the per-request checks: the image count first, then every image is probed (steps 1-3)
//! and the total pixel count checked before any image is decoded.
//!
//! # Pixels
//!
//! - Gray, gray+alpha, palette (with or without `tRNS`), RGB and RGBA PNGs at any bit depth are converted to RGB8;
//!   16-bit samples keep their high byte. Gray and CMYK/YCCK JPEGs are converted to RGB by the JPEG decoder.
//! - **Alpha is composited onto white**: `out = round((c * a + 255 * (255 - a)) / 255)` per channel, so `a = 0`
//!   gives white and `a = 255` gives the color unchanged.
//! - **Metadata is ignored**: EXIF (including Orientation: no rotation or flip is applied, width and height are as
//!   stored), ICC profiles, `gAMA`/`cHRM`/`sRGB`/`iCCP` and text chunks. Samples are used as stored, which is sRGB
//!   for almost every real image; no color management is done.
//!
//! # Safety properties
//!
//! - No panics on bad input: every error is an [`ImageError`]. As a backstop, the third-party decoder calls run
//!   under `catch_unwind` and a panic inside them becomes [`ImageError::DecoderPanic`] (the default panic hook may
//!   still print the decoder's panic message to stderr; it never contains image bytes from this crate).
//! - No image bytes or base64 in errors or `Debug` output: error messages carry only sizes, formats and fixed
//!   reasons, and `RgbImage`'s `Debug` prints its geometry, not its pixels. This crate has no logging.
//! - A file may declare more pixels than its data covers (a tiny JPEG can declare up to the pixel cap). It is
//!   either refused or decoded to exactly the declared size; the per-image and per-request pixel caps bound it.
//! - Peak memory for one decode is about the RGB8 output (3 bytes per pixel) plus a row for non-interlaced PNG;
//!   interlaced (Adam7) PNG also holds the expanded 8-bit frame (up to 4 bytes per pixel), and JPEG adds the
//!   decoder's own per-component working buffers (largest for progressive JPEG, roughly 2 bytes per sample).

mod container;
mod jpeg;
mod pngdec;
mod sniff;

use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};

pub use sniff::{sniff, Sniffed};

/// Default cap on one encoded image: 8 MiB.
pub const DEFAULT_MAX_ENCODED_BYTES: usize = 8 * 1024 * 1024;
/// Default cap on width and on height: 8,192 pixels.
pub const DEFAULT_MAX_SIDE: u32 = 8192;
/// Default cap on width x height: 32 MP, taken as 32 x 2^20 = 33,554,432 pixels (8,192 x 4,096), which is 96 MiB as
/// RGB8 (the "about 100 MiB decoded" cap).
pub const DEFAULT_MAX_PIXELS: u64 = 32 * 1024 * 1024;
/// Default cap on images in one request: 4.
pub const DEFAULT_MAX_IMAGES_PER_REQUEST: usize = 4;
/// Default cap on the summed pixels of one request: four full-size images (no extra restriction by default).
pub const DEFAULT_MAX_TOTAL_PIXELS_PER_REQUEST: u64 =
    DEFAULT_MAX_PIXELS * DEFAULT_MAX_IMAGES_PER_REQUEST as u64;
/// Default cap on APPn + COM metadata segments in one JPEG (first image only): 64.
pub const DEFAULT_MAX_JPEG_METADATA_SEGMENTS: usize = 64;
/// Default cap on the bytes of APPn + COM metadata segments in one JPEG (first image only): 1 MiB.
pub const DEFAULT_MAX_JPEG_METADATA_BYTES: usize = 1024 * 1024;

/// Most scans a JPEG may have (the walk and the decoder both enforce it).
pub(crate) const MAX_JPEG_SCANS: usize = 100;

/// Resource limits for image intake. Every field is a hard cap; a value exactly at the cap is accepted.
///
/// The defaults are the 0.2.0 decisions (8 MiB encoded per image, 8,192 px per side, 32 MP, 4 images per request);
/// callers that expose them as flags construct this struct with their own values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageLimits {
    /// Most encoded bytes per image.
    pub max_encoded_bytes: usize,
    /// Most pixels per side (applies to width and to height).
    pub max_side: u32,
    /// Most pixels (width x height) per image; RGB8 output is 3 bytes per pixel.
    pub max_pixels: u64,
    /// Most images per request ([`decode_request`]).
    pub max_images_per_request: usize,
    /// Most pixels summed over all images of one request ([`decode_request`]).
    pub max_total_pixels_per_request: u64,
    /// Most APPn (APP0-APP15) and COM segments in one JPEG, counted over the first image only. Bounds decoder work on
    /// metadata, which is ignored anyway (red-team finding V2-01).
    pub max_jpeg_metadata_segments: usize,
    /// Most bytes of APPn and COM segments in one JPEG (marker, length field and payload), first image only.
    pub max_jpeg_metadata_bytes: usize,
}

impl Default for ImageLimits {
    fn default() -> Self {
        ImageLimits {
            max_encoded_bytes: DEFAULT_MAX_ENCODED_BYTES,
            max_side: DEFAULT_MAX_SIDE,
            max_pixels: DEFAULT_MAX_PIXELS,
            max_images_per_request: DEFAULT_MAX_IMAGES_PER_REQUEST,
            max_total_pixels_per_request: DEFAULT_MAX_TOTAL_PIXELS_PER_REQUEST,
            max_jpeg_metadata_segments: DEFAULT_MAX_JPEG_METADATA_SEGMENTS,
            max_jpeg_metadata_bytes: DEFAULT_MAX_JPEG_METADATA_BYTES,
        }
    }
}

impl ImageLimits {
    /// Largest RGB8 output one image may decode to (`max_pixels * 3`).
    pub fn max_decoded_bytes(&self) -> u64 {
        self.max_pixels.saturating_mul(3)
    }
}

/// An accepted encoded format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageFormat {
    Png,
    Jpeg,
}

impl ImageFormat {
    /// Short display name ("PNG", "JPEG").
    pub fn name(self) -> &'static str {
        match self {
            ImageFormat::Png => "PNG",
            ImageFormat::Jpeg => "JPEG",
        }
    }
}

/// What a header-only [`probe`] learned: format and dimensions, already checked against the limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageInfo {
    pub format: ImageFormat,
    pub width: u32,
    pub height: u32,
}

impl ImageInfo {
    /// Width x height.
    pub fn pixels(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }
}

/// A decoded image: 8-bit RGB, row-major, `width * height * 3` bytes, no row padding.
#[derive(Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    /// `width * height * 3` bytes: R, G, B per pixel, rows top to bottom.
    pub pixels: Vec<u8>,
}

impl RgbImage {
    /// The pixel at (`x`, `y`), or `None` outside the image.
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 3]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let i = (y as usize * self.width as usize + x as usize) * 3;
        self.pixels.get(i..i + 3).map(|p| [p[0], p[1], p[2]])
    }
}

/// Geometry only: pixel data must never reach logs.
impl fmt::Debug for RgbImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RgbImage")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("bytes", &self.pixels.len())
            .finish()
    }
}

/// Why one image was refused. Messages carry sizes, formats and fixed reasons only, never image content.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ImageError {
    #[error("image data is empty")]
    Empty,
    #[error("image is {bytes} bytes encoded; the limit is {max}")]
    EncodedTooLarge { bytes: usize, max: usize },
    #[error("{0} images are not supported; send PNG or JPEG")]
    UnsupportedFormat(&'static str),
    #[error("image data is not a recognized format; send PNG or JPEG")]
    UnknownFormat,
    #[error("animated {0} images are not supported")]
    Animated(&'static str),
    #[error("{0} image has a zero width or height")]
    ZeroDimension(&'static str),
    #[error("image is {width}x{height} pixels; the limit is {max_side} pixels per side")]
    DimensionsTooLarge {
        width: u32,
        height: u32,
        max_side: u32,
    },
    #[error("image has {pixels} pixels; the limit is {max}")]
    TooManyPixels { pixels: u64, max: u64 },
    #[error("{0} image is truncated")]
    Truncated(&'static str),
    #[error("{0} image has trailing data after its end marker")]
    // Only PNG raises this: JPEG trailing bytes are discarded (owner decision, 9:51 PM ET Dec 16).
    TrailingData(&'static str),
    #[error("{format} image is malformed: {reason}")]
    Malformed {
        format: &'static str,
        reason: &'static str,
    },
    #[error("{format} image uses an unsupported feature: {feature}")]
    UnsupportedFeature {
        format: &'static str,
        feature: &'static str,
    },
    #[error("{0} image data could not be decoded")]
    DecodeFailed(&'static str),
    #[error("JPEG has more than {max} metadata (APPn/COM) segments")]
    TooManyMetadataSegments { count: usize, max: usize },
    #[error("JPEG metadata (APPn/COM) is {bytes} bytes; the limit is {max}")]
    MetadataTooLarge { bytes: usize, max: usize },
    #[error("not enough memory to decode the image")]
    OutOfMemory,
    #[error("{0} decoder failed internally")]
    DecoderPanic(&'static str),
}

/// Why a request's images were refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RequestError {
    #[error("request has {count} images; the limit is {max}")]
    TooManyImages { count: usize, max: usize },
    #[error("request images total {pixels} pixels; the limit is {max}")]
    TotalPixelsTooLarge { pixels: u64, max: u64 },
    /// `index` is the 0-based position of the refused image in the request.
    #[error("image {index}: {error}")]
    Image { index: usize, error: ImageError },
}

/// Header-only check: size, magic, container structure and dimensions against `limits`. Allocates nothing.
pub fn probe(bytes: &[u8], limits: &ImageLimits) -> Result<ImageInfo, ImageError> {
    probe_end(bytes, limits).map(|(info, _)| info)
}

/// [`probe`], plus the length of the image itself: all of `bytes` for PNG, the first image (`SOI`..`EOI`) for JPEG.
fn probe_end(bytes: &[u8], limits: &ImageLimits) -> Result<(ImageInfo, usize), ImageError> {
    let format = precheck(bytes, limits)?;
    match format {
        ImageFormat::Png => container::walk_png(bytes, limits).map(|h| (h.info, bytes.len())),
        ImageFormat::Jpeg => container::walk_jpeg(bytes, limits).map(|h| (h.info, h.end)),
    }
}

/// [`probe`], then decode to RGB8 with alpha composited onto white.
pub fn decode(bytes: &[u8], limits: &ImageLimits) -> Result<RgbImage, ImageError> {
    let (info, end) = probe_end(bytes, limits)?;
    // Only the first JPEG image reaches the decoder; trailing bytes are dropped here.
    decode_probed(&bytes[..end], info)
}

/// Decode every image of one request, all or nothing. Checks the image count, then probes every image and checks the
/// summed pixel count, and only then decodes; the first refusal is returned with its image index.
pub fn decode_request<B: AsRef<[u8]>>(
    images: &[B],
    limits: &ImageLimits,
) -> Result<Vec<RgbImage>, RequestError> {
    if images.len() > limits.max_images_per_request {
        return Err(RequestError::TooManyImages {
            count: images.len(),
            max: limits.max_images_per_request,
        });
    }
    let mut infos = Vec::with_capacity(images.len());
    let mut total: u64 = 0;
    for (index, img) in images.iter().enumerate() {
        let (info, end) = probe_end(img.as_ref(), limits)
            .map_err(|error| RequestError::Image { index, error })?;
        total = total.saturating_add(info.pixels());
        infos.push((info, end));
    }
    if total > limits.max_total_pixels_per_request {
        return Err(RequestError::TotalPixelsTooLarge {
            pixels: total,
            max: limits.max_total_pixels_per_request,
        });
    }
    let mut out = Vec::with_capacity(images.len());
    for (index, (img, (info, end))) in images.iter().zip(infos).enumerate() {
        let first = img.as_ref().get(..end).unwrap_or(&[]);
        out.push(decode_probed(first, info).map_err(|error| RequestError::Image { index, error })?);
    }
    Ok(out)
}

fn precheck(bytes: &[u8], limits: &ImageLimits) -> Result<ImageFormat, ImageError> {
    if bytes.is_empty() {
        return Err(ImageError::Empty);
    }
    if bytes.len() > limits.max_encoded_bytes {
        return Err(ImageError::EncodedTooLarge {
            bytes: bytes.len(),
            max: limits.max_encoded_bytes,
        });
    }
    match sniff(bytes) {
        Sniffed::Png => Ok(ImageFormat::Png),
        Sniffed::Jpeg => Ok(ImageFormat::Jpeg),
        Sniffed::Unknown => Err(ImageError::UnknownFormat),
        other => Err(ImageError::UnsupportedFormat(other.name())),
    }
}

/// Decode bytes that already passed [`probe`] (which produced `info`).
fn decode_probed(bytes: &[u8], info: ImageInfo) -> Result<RgbImage, ImageError> {
    let name = info.format.name();
    let result = catch_unwind(AssertUnwindSafe(|| match info.format {
        ImageFormat::Png => pngdec::decode(bytes, info),
        ImageFormat::Jpeg => jpeg::decode(bytes, info),
    }));
    let img = result.unwrap_or(Err(ImageError::DecoderPanic(name)))?;
    if img.width != info.width
        || img.height != info.height
        || Some(img.pixels.len()) != rgb_len(info)
    {
        return Err(ImageError::Malformed {
            format: name,
            reason: "decoded size does not match the header",
        });
    }
    Ok(img)
}

/// `width * height * 3`, or `None` if it does not fit in `usize`.
pub(crate) fn rgb_len(info: ImageInfo) -> Option<usize> {
    usize::try_from(info.pixels().checked_mul(3)?).ok()
}

/// A zeroed buffer of `len` bytes, or `OutOfMemory` instead of aborting.
pub(crate) fn alloc_zeroed(len: usize) -> Result<Vec<u8>, ImageError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| ImageError::OutOfMemory)?;
    v.resize(len, 0);
    Ok(v)
}

/// Composite one channel onto white: `round((c * a + 255 * (255 - a)) / 255)`.
#[inline]
pub(crate) fn over_white(c: u8, a: u8) -> u8 {
    let (c, a) = (u32::from(c), u32::from(a));
    ((c * a + 255 * (255 - a) + 127) / 255) as u8
}
