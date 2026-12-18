//! JPEG decode (`zune-jpeg`, scalar build) to RGB8.

use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::errors::DecodeErrors;
use zune_jpeg::JpegDecoder;

use crate::{alloc_zeroed, rgb_len, ImageError, ImageInfo, RgbImage, MAX_JPEG_SCANS};

const JPEG: &str = "JPEG";

fn map_err(e: DecodeErrors) -> ImageError {
    match e {
        DecodeErrors::ExhaustedData => ImageError::Truncated(JPEG),
        DecodeErrors::Unsupported(_) => ImageError::UnsupportedFeature {
            format: JPEG,
            feature: "a coding mode the JPEG decoder does not support",
        },
        // No decoder text is passed on (some messages quote values read from the file).
        _ => ImageError::DecodeFailed(JPEG),
    }
}

/// Decode a JPEG that passed the header walk (which produced `info`).
pub(crate) fn decode(bytes: &[u8], info: ImageInfo) -> Result<RgbImage, ImageError> {
    let options = DecoderOptions::default()
        // Refuse corrupt entropy data where the decoder can tell. (It may still fill blocks missing at the end of
        // the data; the output size is fixed by the walked, already-limited dimensions either way.)
        .set_strict_mode(true)
        // Scalar code paths only (the SIMD features are also compiled out).
        .set_use_unsafe(false)
        // The walk already checked the limits; the decoder may not exceed what the walk saw.
        .set_max_width(info.width as usize)
        .set_max_height(info.height as usize)
        .jpeg_set_max_scans(MAX_JPEG_SCANS)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    dec.decode_headers().map_err(map_err)?;
    if dec.dimensions() != Some((info.width as usize, info.height as usize)) {
        return Err(ImageError::Malformed {
            format: JPEG,
            reason: "decoder header does not match",
        });
    }
    if dec.output_colorspace() != Some(ColorSpace::RGB) {
        return Err(ImageError::UnsupportedFeature {
            format: JPEG,
            feature: "color space",
        });
    }
    let len = rgb_len(info).ok_or(ImageError::OutOfMemory)?;
    if dec.output_buffer_size() != Some(len) {
        return Err(ImageError::Malformed {
            format: JPEG,
            reason: "unexpected output size",
        });
    }
    let mut out = alloc_zeroed(len)?;
    dec.decode_into(&mut out).map_err(map_err)?;
    Ok(RgbImage {
        width: info.width,
        height: info.height,
        pixels: out,
    })
}
