//! PNG decode (image-rs `png`) to RGB8 with alpha composited onto white.

use std::io::Cursor;

use png::{BitDepth, ColorType, Decoder, DecodingError, Limits, Transformations};

use crate::{alloc_zeroed, over_white, rgb_len, ImageError, ImageInfo, RgbImage};

const PNG: &str = "PNG";

/// Budget for the `png` crate's own working buffers (row and inflate state). Our output buffer is not counted here;
/// its size was bounded by the header walk.
const PNG_INTERNAL_BYTES: usize = 32 * 1024 * 1024;

fn map_err(e: DecodingError) -> ImageError {
    match e {
        DecodingError::IoError(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
            ImageError::Truncated(PNG)
        }
        // Format, Parameter, LimitsExceeded, other I/O: no decoder text is passed on (it can quote file bytes).
        _ => ImageError::DecodeFailed(PNG),
    }
}

/// Decode a PNG that passed the header walk (which produced `info`).
pub(crate) fn decode(bytes: &[u8], info: ImageInfo) -> Result<RgbImage, ImageError> {
    let mut dec = Decoder::new_with_limits(
        Cursor::new(bytes),
        Limits {
            bytes: PNG_INTERNAL_BYTES,
        },
    );
    // Palette and low bit depths expand to 8 bits, tRNS becomes an alpha channel, 16-bit keeps the high byte.
    dec.set_transformations(Transformations::EXPAND | Transformations::STRIP_16);
    dec.set_ignore_text_chunk(true);
    dec.set_ignore_iccp_chunk(true);
    let mut reader = dec.read_info().map_err(map_err)?;
    let (width, height, interlaced, animated) = {
        let i = reader.info();
        (
            i.width,
            i.height,
            i.interlaced,
            i.animation_control.is_some(),
        )
    };
    if animated {
        return Err(ImageError::Animated(PNG));
    }
    if (width, height) != (info.width, info.height) {
        return Err(ImageError::Malformed {
            format: PNG,
            reason: "decoder header does not match",
        });
    }
    let (color, depth) = reader.output_color_type();
    if depth != BitDepth::Eight {
        return Err(ImageError::Malformed {
            format: PNG,
            reason: "unexpected output bit depth",
        });
    }
    let spp: usize = match color {
        ColorType::Grayscale => 1,
        ColorType::GrayscaleAlpha => 2,
        ColorType::Rgb => 3,
        ColorType::Rgba => 4,
        ColorType::Indexed => {
            return Err(ImageError::Malformed {
                format: PNG,
                reason: "palette was not expanded",
            })
        }
    };
    let w = width as usize;
    let line = w.checked_mul(spp).ok_or(ImageError::OutOfMemory)?;
    let mut out = alloc_zeroed(rgb_len(info).ok_or(ImageError::OutOfMemory)?)?;
    let out_line = w * 3;
    if !interlaced {
        // Row by row: peak memory is the RGB8 output plus one row.
        let mut row = alloc_zeroed(line)?;
        for dst in out.chunks_exact_mut(out_line) {
            match reader.read_row(&mut row).map_err(map_err)? {
                Some(_) => convert_row(&row, spp, dst),
                None => return Err(ImageError::Truncated(PNG)),
            }
        }
        if reader.read_row(&mut row).map_err(map_err)?.is_some() {
            return Err(ImageError::Malformed {
                format: PNG,
                reason: "more rows than the header declares",
            });
        }
    } else {
        // Adam7: let the decoder de-interlace into a full 8-bit frame, then convert.
        let frame_len = reader.output_buffer_size().ok_or(ImageError::OutOfMemory)?;
        if Some(frame_len) != line.checked_mul(height as usize) {
            return Err(ImageError::Malformed {
                format: PNG,
                reason: "unexpected frame size",
            });
        }
        let mut frame = alloc_zeroed(frame_len)?;
        reader.next_frame(&mut frame).map_err(map_err)?;
        for (src, dst) in frame.chunks_exact(line).zip(out.chunks_exact_mut(out_line)) {
            convert_row(src, spp, dst);
        }
    }
    // Read through IEND so CRC and structure errors after the image data are caught too.
    reader.finish().map_err(map_err)?;
    Ok(RgbImage {
        width,
        height,
        pixels: out,
    })
}

/// One row of 8-bit gray / gray+alpha / RGB / RGBA (`spp` samples per pixel) to RGB8, alpha over white.
fn convert_row(src: &[u8], spp: usize, dst: &mut [u8]) {
    let px = dst.as_chunks_mut::<3>().0.iter_mut();
    match spp {
        1 => src.iter().zip(px).for_each(|(&g, d)| *d = [g; 3]),
        2 => src
            .as_chunks::<2>()
            .0
            .iter()
            .zip(px)
            .for_each(|(&[g, a], d)| *d = [over_white(g, a); 3]),
        3 => src
            .as_chunks::<3>()
            .0
            .iter()
            .zip(px)
            .for_each(|(s, d)| *d = *s),
        _ => src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(px)
            .for_each(|(&[r, g, b, a], d)| {
                *d = [over_white(r, a), over_white(g, a), over_white(b, a)];
            }),
    }
}
