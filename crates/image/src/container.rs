//! Allocation-free structural walks of PNG and JPEG containers.
//!
//! These run before any decoder sees the data. They read the dimensions and check them against the limits the
//! moment the header (`IHDR` / `SOFn`) is read, refuse animation chunks, and refuse truncated files (no `IEND` /
//! `EOI`, or a chunk/segment running past the end). A PNG must end exactly at `IEND` (anything after it is refused).
//! A JPEG ends at the `EOI` of its first image; every byte after that is ignored (owner decision, 9:51 PM ET Dec 16:
//! motion photos and MPO append a video or more JPEGs there). Pixel data (`IDAT` payloads, JPEG entropy-coded segments) is
//! stepped over, not decoded; CRCs are checked later by the PNG decoder.

use crate::sniff::PNG_SIGNATURE;
use crate::{ImageError, ImageFormat, ImageInfo, ImageLimits, MAX_JPEG_SCANS};

const PNG: &str = "PNG";
const JPEG: &str = "JPEG";

/// Result of the PNG walk.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PngHeader {
    pub info: ImageInfo,
}

/// Result of the JPEG walk.
#[derive(Clone, Copy, Debug)]
pub(crate) struct JpegHeader {
    pub info: ImageInfo,
    /// Offset just past the `EOI` that ends the first image; `bytes[..end]` is that image.
    pub end: usize,
}

fn malformed(format: &'static str, reason: &'static str) -> ImageError {
    ImageError::Malformed { format, reason }
}

/// Width and height against the limits: zero, then per side, then pixel count.
pub(crate) fn check_dims(
    format: &'static str,
    width: u32,
    height: u32,
    limits: &ImageLimits,
) -> Result<(), ImageError> {
    if width == 0 || height == 0 {
        return Err(ImageError::ZeroDimension(format));
    }
    if width > limits.max_side || height > limits.max_side {
        return Err(ImageError::DimensionsTooLarge {
            width,
            height,
            max_side: limits.max_side,
        });
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > limits.max_pixels {
        return Err(ImageError::TooManyPixels {
            pixels,
            max: limits.max_pixels,
        });
    }
    Ok(())
}

fn be32(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn be16(b: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([b[at], b[at + 1]])
}

/// Walk the PNG chunk list: signature, `IHDR` first (dimensions checked at once), no APNG chunks, contiguous
/// `IDAT`, `IEND` last and nothing after it.
pub(crate) fn walk_png(b: &[u8], limits: &ImageLimits) -> Result<PngHeader, ImageError> {
    if !b.starts_with(&PNG_SIGNATURE) {
        return Err(malformed(PNG, "bad signature"));
    }
    let mut pos = PNG_SIGNATURE.len();
    let mut header: Option<PngHeader> = None;
    let mut seen_idat = false;
    let mut idat_ended = false;
    loop {
        if b.len() - pos < 8 {
            return Err(ImageError::Truncated(PNG));
        }
        let len = be32(b, pos);
        if len > 0x7FFF_FFFF {
            return Err(malformed(PNG, "chunk length out of range"));
        }
        let ty = [b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7]];
        if !ty.iter().all(u8::is_ascii_alphabetic) {
            return Err(malformed(PNG, "invalid chunk type"));
        }
        let data = pos + 8;
        let end = match data
            .checked_add(len as usize)
            .and_then(|e| e.checked_add(4))
        {
            Some(e) if e <= b.len() => e,
            _ => return Err(ImageError::Truncated(PNG)),
        };
        let Some(hdr) = header else {
            if &ty != b"IHDR" || len != 13 {
                return Err(malformed(PNG, "first chunk is not IHDR"));
            }
            header = Some(parse_ihdr(&b[data..data + 13], limits)?);
            pos = end;
            continue;
        };
        match &ty {
            b"IHDR" => return Err(malformed(PNG, "duplicate IHDR")),
            b"acTL" | b"fcTL" | b"fdAT" => return Err(ImageError::Animated(PNG)),
            b"IDAT" => {
                if idat_ended {
                    return Err(malformed(PNG, "IDAT chunks are not contiguous"));
                }
                seen_idat = true;
            }
            b"IEND" => {
                if !seen_idat {
                    return Err(malformed(PNG, "no image data"));
                }
                if end != b.len() {
                    return Err(ImageError::TrailingData(PNG));
                }
                return Ok(hdr);
            }
            _ => idat_ended |= seen_idat,
        }
        pos = end;
    }
}

fn parse_ihdr(d: &[u8], limits: &ImageLimits) -> Result<PngHeader, ImageError> {
    let (width, height) = (be32(d, 0), be32(d, 4));
    check_dims(PNG, width, height, limits)?;
    if width > 0x7FFF_FFFF || height > 0x7FFF_FFFF {
        return Err(malformed(PNG, "dimension out of range"));
    }
    let (depth, color, compression, filter, interlace) = (d[8], d[9], d[10], d[11], d[12]);
    let depth_ok = match color {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        2 | 4 | 6 => matches!(depth, 8 | 16),
        _ => return Err(malformed(PNG, "invalid color type")),
    };
    if !depth_ok {
        return Err(malformed(PNG, "invalid bit depth for color type"));
    }
    if compression != 0 || filter != 0 || interlace > 1 {
        return Err(malformed(
            PNG,
            "invalid compression, filter or interlace method",
        ));
    }
    Ok(PngHeader {
        info: ImageInfo {
            format: ImageFormat::Png,
            width,
            height,
        },
    })
}

/// Walk the JPEG marker list from `SOI` to the `EOI` of the first image: one supported `SOFn` (dimensions checked
/// at once), scans only after it, entropy-coded data stepped over, at most [`MAX_JPEG_SCANS`] scans. The end is
/// found structurally (segments skipped by their length, entropy data scanned honoring `0xFF00` stuffing and
/// `RSTn`), never by searching for `FF D9`, so an `FF D9` inside an APP segment (EXIF thumbnail, MPF index) does not
/// end the image. Bytes after that `EOI` are not looked at. Each step moves forward by at least one byte and stays
/// within the input, and nothing is allocated.
pub(crate) fn walk_jpeg(b: &[u8], limits: &ImageLimits) -> Result<JpegHeader, ImageError> {
    if !b.starts_with(&[0xFF, 0xD8]) {
        return Err(malformed(JPEG, "bad signature"));
    }
    let mut pos = 2usize;
    let mut header: Option<JpegHeader> = None;
    let mut scans = 0usize;
    // APPn/COM metadata budget of the first image (red-team finding V2-01).
    let mut meta_segments = 0usize;
    let mut meta_bytes = 0usize;
    loop {
        // Marker: 0xFF, optional 0xFF fill bytes, then the marker code.
        match b.get(pos) {
            None => return Err(ImageError::Truncated(JPEG)),
            Some(0xFF) => {}
            Some(_) => return Err(malformed(JPEG, "expected a marker")),
        }
        while b.get(pos) == Some(&0xFF) {
            pos += 1;
        }
        let Some(&m) = b.get(pos) else {
            return Err(ImageError::Truncated(JPEG));
        };
        pos += 1;
        match m {
            0xD9 => {
                // EOI
                let Some(hdr) = header else {
                    return Err(malformed(JPEG, "no frame header"));
                };
                if scans == 0 {
                    return Err(malformed(JPEG, "no scan data"));
                }
                // Owner decision (9:51 PM ET Dec 16): trailing bytes after the first image are discarded.
                return Ok(JpegHeader { end: pos, ..hdr });
            }
            0xD8 => return Err(malformed(JPEG, "unexpected SOI")),
            0x00 => return Err(malformed(JPEG, "invalid marker")),
            // TEM and RSTn carry no length.
            0x01 | 0xD0..=0xD7 => continue,
            _ => {}
        }
        if b.len() - pos < 2 {
            return Err(ImageError::Truncated(JPEG));
        }
        let len = usize::from(be16(b, pos));
        if len < 2 {
            return Err(malformed(JPEG, "segment length too small"));
        }
        let seg = pos + 2;
        let end = pos + len;
        if end > b.len() {
            return Err(ImageError::Truncated(JPEG));
        }
        match m {
            // SOFn (C4 = DHT, C8 = JPG, CC = DAC are not frame headers).
            0xC0..=0xCF if !matches!(m, 0xC4 | 0xC8 | 0xCC) => {
                if header.is_some() {
                    return Err(malformed(JPEG, "more than one frame header"));
                }
                if len < 8 {
                    return Err(malformed(JPEG, "frame header too short"));
                }
                let precision = b[seg];
                let height = u32::from(be16(b, seg + 1));
                let width = u32::from(be16(b, seg + 3));
                let components = b[seg + 5];
                if height == 0 {
                    // Height defined later by a DNL marker; not supported (and not checkable up front).
                    return Err(ImageError::UnsupportedFeature {
                        format: JPEG,
                        feature: "height defined by DNL",
                    });
                }
                check_dims(JPEG, width, height, limits)?;
                if !matches!(m, 0xC0..=0xC2) {
                    return Err(ImageError::UnsupportedFeature {
                        format: JPEG,
                        feature: "lossless, hierarchical or arithmetic-coded JPEG",
                    });
                }
                if precision != 8 {
                    return Err(ImageError::UnsupportedFeature {
                        format: JPEG,
                        feature: "sample precision other than 8 bits",
                    });
                }
                if !matches!(components, 1 | 3 | 4) {
                    return Err(ImageError::UnsupportedFeature {
                        format: JPEG,
                        feature: "component count",
                    });
                }
                if len != 8 + 3 * usize::from(components) {
                    return Err(malformed(JPEG, "frame header length"));
                }
                header = Some(JpegHeader {
                    info: ImageInfo {
                        format: ImageFormat::Jpeg,
                        width,
                        height,
                    },
                    end: 0, // set when the first image's EOI is reached
                });
                pos = end;
            }
            0xDA => {
                // SOS: header, then entropy-coded data up to the next marker that is not a stuffed 0xFF00 or RSTn.
                if header.is_none() {
                    return Err(malformed(JPEG, "scan before frame header"));
                }
                scans += 1;
                if scans > MAX_JPEG_SCANS {
                    return Err(ImageError::UnsupportedFeature {
                        format: JPEG,
                        feature: "more than 100 scans",
                    });
                }
                pos = end;
                loop {
                    match b.get(pos) {
                        None => return Err(ImageError::Truncated(JPEG)),
                        Some(0xFF) => match b.get(pos + 1) {
                            None => return Err(ImageError::Truncated(JPEG)),
                            Some(0x00) | Some(0xD0..=0xD7) => pos += 2,
                            // Fill byte before a marker: let the marker loop above skip it.
                            Some(_) => break,
                        },
                        Some(_) => pos += 1,
                    }
                }
            }
            _ => {
                if matches!(m, 0xE0..=0xEF | 0xFE) {
                    // Refuse Extended XMP (APP1): zune-jpeg re-sorts every stored Extended XMP segment after each
                    // marker, which is quadratic in their number (red-team finding V2-01, CPU DoS). Metadata is ignored
                    // anyway.
                    if m == 0xE1 && b[seg..end].starts_with(EXT_XMP_ID) {
                        return Err(ImageError::UnsupportedFeature {
                            format: JPEG,
                            feature: "Extended XMP metadata",
                        });
                    }
                    meta_segments += 1;
                    meta_bytes = meta_bytes.saturating_add(end - (pos - 2));
                    if meta_segments > limits.max_jpeg_metadata_segments {
                        return Err(ImageError::TooManyMetadataSegments {
                            count: meta_segments,
                            max: limits.max_jpeg_metadata_segments,
                        });
                    }
                    if meta_bytes > limits.max_jpeg_metadata_bytes {
                        return Err(ImageError::MetadataTooLarge {
                            bytes: meta_bytes,
                            max: limits.max_jpeg_metadata_bytes,
                        });
                    }
                }
                pos = end;
            }
        }
    }
}

/// Identifier of an Extended XMP APP1 segment.
const EXT_XMP_ID: &[u8] = b"http://ns.adobe.com/xmp/extension/\0";
