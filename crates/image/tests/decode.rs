//! artificer-image: format gate, header-first limits, decompression bombs, truncation, trailing data, animation,
//! color conversion, alpha over white, request caps, and a deterministic mutation pass (no panics).
//!
//! PNG fixtures are built in code (the `png` encoder, or by hand with stored-deflate zlib where a test needs exact
//! bytes: interlacing, huge declared sizes). JPEG/GIF fixtures are tiny files under `tests/fixtures/` made by
//! `tests/fixtures/gen_fixtures.py`.

use artificer_image::{
    decode, decode_request, probe, sniff, ImageError, ImageFormat, ImageLimits, RequestError,
    Sniffed, DEFAULT_MAX_PIXELS,
};

const RGB444: &[u8] = include_bytes!("fixtures/rgb444_16x16.jpg");
const RGB420: &[u8] = include_bytes!("fixtures/rgb420_16x16.jpg");
const PROGRESSIVE: &[u8] = include_bytes!("fixtures/progressive_32x16.jpg");
const GRAY: &[u8] = include_bytes!("fixtures/gray_8x8.jpg");
const CMYK: &[u8] = include_bytes!("fixtures/cmyk_8x8.jpg");
const EXIF6: &[u8] = include_bytes!("fixtures/exif_orient6_16x8.jpg");
const GIF_ANIMATED: &[u8] = include_bytes!("fixtures/animated_4x4.gif");

fn lim() -> ImageLimits {
    ImageLimits::default()
}

// ---------- PNG builders ----------

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn chunk(ty: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut v = (data.len() as u32).to_be_bytes().to_vec();
    v.extend_from_slice(ty);
    v.extend_from_slice(data);
    let mut c = ty.to_vec();
    c.extend_from_slice(data);
    v.extend_from_slice(&crc32(&c).to_be_bytes());
    v
}

/// zlib stream with stored (uncompressed) deflate blocks.
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut v = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = if data.is_empty() {
        vec![&[][..]]
    } else {
        data.chunks(65535).collect()
    };
    for (i, blk) in blocks.iter().enumerate() {
        v.push(u8::from(i + 1 == blocks.len()));
        let n = blk.len() as u16;
        v.extend_from_slice(&n.to_le_bytes());
        v.extend_from_slice(&(!n).to_le_bytes());
        v.extend_from_slice(blk);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    v.extend_from_slice(&((b << 16) | a).to_be_bytes());
    v
}

fn ihdr(w: u32, h: u32, depth: u8, color: u8, interlace: u8) -> Vec<u8> {
    let mut d = w.to_be_bytes().to_vec();
    d.extend_from_slice(&h.to_be_bytes());
    d.extend_from_slice(&[depth, color, 0, 0, interlace]);
    chunk(b"IHDR", &d)
}

const SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// A hand-built PNG: signature, IHDR, the given chunks, IEND.
fn png_from_chunks(ihdr_chunk: Vec<u8>, chunks: &[Vec<u8>]) -> Vec<u8> {
    let mut v = SIG.to_vec();
    v.extend(ihdr_chunk);
    for c in chunks {
        v.extend_from_slice(c);
    }
    v.extend(chunk(b"IEND", &[]));
    v
}

/// Hand-built 8-bit RGB PNG (filter 0 rows, stored zlib), optionally Adam7-interlaced.
fn png_rgb8_raw(w: u32, h: u32, px: &[u8], interlaced: bool) -> Vec<u8> {
    let mut raw = Vec::new();
    if !interlaced {
        for y in 0..h as usize {
            raw.push(0);
            raw.extend_from_slice(&px[y * w as usize * 3..(y + 1) * w as usize * 3]);
        }
    } else {
        const P: [(usize, usize, usize, usize); 7] = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ];
        for (x0, y0, dx, dy) in P {
            let (w, h) = (w as usize, h as usize);
            if x0 >= w || y0 >= h {
                continue;
            }
            for y in (y0..h).step_by(dy) {
                raw.push(0);
                for x in (x0..w).step_by(dx) {
                    raw.extend_from_slice(&px[(y * w + x) * 3..(y * w + x) * 3 + 3]);
                }
            }
        }
    }
    png_from_chunks(
        ihdr(w, h, 8, 2, u8::from(interlaced)),
        &[chunk(b"IDAT", &zlib_stored(&raw))],
    )
}

/// PNG via the `png` encoder.
fn png_enc(
    w: u32,
    h: u32,
    color: png::ColorType,
    depth: png::BitDepth,
    data: &[u8],
    palette: Option<(&[u8], Option<&[u8]>)>,
) -> Vec<u8> {
    let mut buf = Vec::new();
    {
        let mut e = png::Encoder::new(&mut buf, w, h);
        e.set_color(color);
        e.set_depth(depth);
        if let Some((plte, trns)) = palette {
            e.set_palette(plte.to_vec());
            if let Some(t) = trns {
                e.set_trns(t.to_vec());
            }
        }
        let mut wr = e.write_header().unwrap();
        wr.write_image_data(data).unwrap();
        wr.finish().unwrap();
    }
    buf
}

fn gradient_rgb(w: u32, h: u32) -> Vec<u8> {
    let mut v = Vec::new();
    for y in 0..h {
        for x in 0..w {
            v.extend_from_slice(&[(x * 7 + y) as u8, (y * 13 + x * 3) as u8, (x ^ y) as u8]);
        }
    }
    v
}

fn expect_white_over(c: u8, a: u8) -> u8 {
    ((f64::from(c) * f64::from(a) + 255.0 * (255.0 - f64::from(a))) / 255.0).round() as u8
}

// ---------- defaults, sniffing, format gate ----------

#[test]
fn default_limits_are_the_q4_decisions() {
    let l = lim();
    assert_eq!(l.max_encoded_bytes, 8 * 1024 * 1024);
    assert_eq!(l.max_side, 8192);
    assert_eq!(l.max_pixels, 33_554_432);
    assert_eq!(DEFAULT_MAX_PIXELS, 8192 * 4096);
    assert_eq!(l.max_decoded_bytes(), 96 * 1024 * 1024);
    assert_eq!(l.max_images_per_request, 4);
    assert_eq!(l.max_total_pixels_per_request, 4 * 33_554_432);
}

#[test]
fn sniff_names_formats_from_magic_only() {
    let png = png_rgb8_raw(1, 1, &[1, 2, 3], false);
    assert_eq!(sniff(&png), Sniffed::Png);
    assert_eq!(sniff(RGB444), Sniffed::Jpeg);
    assert_eq!(sniff(GIF_ANIMATED), Sniffed::Gif);
    assert_eq!(sniff(b"RIFF\x1a\0\0\0WEBPVP8 "), Sniffed::WebP);
    assert_eq!(sniff(b"\0\0\0\x1cftypavif\0\0\0\0"), Sniffed::Avif);
    assert_eq!(sniff(b"\0\0\0\x18ftypheic\0\0\0\0"), Sniffed::Heif);
    assert_eq!(sniff(b"BM\x3a\0\0\0"), Sniffed::Bmp);
    assert_eq!(sniff(b"II*\0\x08\0\0\0"), Sniffed::Tiff);
    assert_eq!(sniff(b"\xff\x0a\xfa\x7f"), Sniffed::JpegXl);
    assert_eq!(sniff(b"qoif\0\0\0\x01"), Sniffed::Qoi);
    assert_eq!(sniff(b"\0\0\x01\0\x01\0"), Sniffed::Ico);
    assert_eq!(sniff(b"<svg xmlns="), Sniffed::Unknown);
    assert_eq!(sniff(b""), Sniffed::Unknown);
}

#[test]
fn non_png_jpeg_formats_are_refused_by_magic() {
    let cases: &[(&[u8], &'static str)] = &[
        (GIF_ANIMATED, "GIF"),
        (b"GIF87a\x01\0\x01\0\0\0\0;", "GIF"),
        (b"RIFF\x1a\0\0\0WEBPVP8 \0\0\0\0", "WebP"),
        (b"\0\0\0\x1cftypavif\0\0\0\0", "AVIF"),
        (b"\0\0\0\x18ftypmif1\0\0\0\0", "HEIF"),
        (b"BM\x3a\0\0\0\0\0", "BMP"),
        (b"MM\0*\0\0\0\x08", "TIFF"),
        (b"\xff\x0a\xfa\x7f", "JPEG XL"),
        (b"qoif\0\0\0\x01", "QOI"),
    ];
    for (bytes, name) in cases {
        assert_eq!(
            decode(bytes, &lim()),
            Err(ImageError::UnsupportedFormat(name)),
            "{name}"
        );
    }
    assert_eq!(
        decode(b"<svg></svg>", &lim()),
        Err(ImageError::UnknownFormat)
    );
    assert_eq!(decode(b"", &lim()), Err(ImageError::Empty));
}

#[test]
fn bad_magic_is_refused() {
    let mut png = png_rgb8_raw(2, 2, &[9; 12], false);
    png[1] = b'Q';
    assert_eq!(decode(&png, &lim()), Err(ImageError::UnknownFormat));
    let mut jpg = RGB444.to_vec();
    jpg[2] = 0x00; // FF D8 00: not a JPEG start
    assert_eq!(decode(&jpg, &lim()), Err(ImageError::UnknownFormat));
    // JPEG magic on PNG content: sniffed as JPEG, then refused by the JPEG walk.
    let mut fake = vec![0xFF, 0xD8, 0xFF];
    fake.extend_from_slice(&png_rgb8_raw(2, 2, &[9; 12], false));
    assert!(matches!(
        decode(&fake, &lim()),
        Err(ImageError::Truncated("JPEG")) | Err(ImageError::Malformed { format: "JPEG", .. })
    ));
}

// ---------- PNG color handling ----------

#[test]
fn png_rgb8_decodes_exactly() {
    let px = gradient_rgb(13, 7);
    let img = decode(
        &png_enc(13, 7, png::ColorType::Rgb, png::BitDepth::Eight, &px, None),
        &lim(),
    )
    .unwrap();
    assert_eq!((img.width, img.height), (13, 7));
    assert_eq!(img.pixels, px);
    let img2 = decode(&png_rgb8_raw(13, 7, &px, false), &lim()).unwrap();
    assert_eq!(img2.pixels, px);
}

#[test]
fn png_interlaced_matches_non_interlaced() {
    for (w, h) in [(1, 1), (3, 2), (9, 9), (17, 5)] {
        let px = gradient_rgb(w, h);
        let a = decode(&png_rgb8_raw(w, h, &px, true), &lim()).unwrap();
        assert_eq!(a.pixels, px, "{w}x{h}");
    }
}

#[test]
fn png_gray_depths_expand_to_rgb() {
    // 1-bit: 0,1,0,1... -> 0 / 255
    let img = decode(
        &png_enc(
            8,
            1,
            png::ColorType::Grayscale,
            png::BitDepth::One,
            &[0b0101_0101],
            None,
        ),
        &lim(),
    )
    .unwrap();
    assert_eq!(img.pixel(0, 0), Some([0, 0, 0]));
    assert_eq!(img.pixel(1, 0), Some([255, 255, 255]));
    // 4-bit 0x3 -> 0x33
    let img = decode(
        &png_enc(
            2,
            1,
            png::ColorType::Grayscale,
            png::BitDepth::Four,
            &[0x3F],
            None,
        ),
        &lim(),
    )
    .unwrap();
    assert_eq!(img.pixel(0, 0), Some([0x33; 3]));
    assert_eq!(img.pixel(1, 0), Some([0xFF; 3]));
    // 8-bit
    let img = decode(
        &png_enc(
            2,
            1,
            png::ColorType::Grayscale,
            png::BitDepth::Eight,
            &[7, 200],
            None,
        ),
        &lim(),
    )
    .unwrap();
    assert_eq!(img.pixels, vec![7, 7, 7, 200, 200, 200]);
    // 16-bit keeps the high byte
    let img = decode(
        &png_enc(
            2,
            1,
            png::ColorType::Grayscale,
            png::BitDepth::Sixteen,
            &[0x12, 0x34, 0xAB, 0xFF],
            None,
        ),
        &lim(),
    )
    .unwrap();
    assert_eq!(img.pixels, vec![0x12, 0x12, 0x12, 0xAB, 0xAB, 0xAB]);
}

#[test]
fn png_rgb16_keeps_high_byte() {
    let data = [0x10, 0x01, 0x20, 0x02, 0x30, 0x03];
    let img = decode(
        &png_enc(
            1,
            1,
            png::ColorType::Rgb,
            png::BitDepth::Sixteen,
            &data,
            None,
        ),
        &lim(),
    )
    .unwrap();
    assert_eq!(img.pixels, vec![0x10, 0x20, 0x30]);
}

#[test]
fn png_palette_with_and_without_trns() {
    let plte = [255, 0, 0, 0, 255, 0, 0, 0, 255];
    let img = decode(
        &png_enc(
            3,
            1,
            png::ColorType::Indexed,
            png::BitDepth::Eight,
            &[0, 1, 2],
            Some((&plte, None)),
        ),
        &lim(),
    )
    .unwrap();
    assert_eq!(img.pixels, vec![255, 0, 0, 0, 255, 0, 0, 0, 255]);
    // tRNS: entry 0 transparent, entry 1 half, entry 2 opaque (implicit)
    let img = decode(
        &png_enc(
            3,
            1,
            png::ColorType::Indexed,
            png::BitDepth::Eight,
            &[0, 1, 2],
            Some((&plte, Some(&[0, 128]))),
        ),
        &lim(),
    )
    .unwrap();
    assert_eq!(img.pixel(0, 0), Some([255, 255, 255]));
    assert_eq!(
        img.pixel(1, 0),
        Some([expect_white_over(0, 128), 255, expect_white_over(0, 128)])
    );
    assert_eq!(img.pixel(2, 0), Some([0, 0, 255]));
    // 2-bit palette
    let img = decode(
        &png_enc(
            4,
            1,
            png::ColorType::Indexed,
            png::BitDepth::Two,
            &[0b00_01_10_00],
            Some((&plte, None)),
        ),
        &lim(),
    )
    .unwrap();
    assert_eq!(img.pixels, vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 0, 0]);
}

#[test]
fn alpha_is_composited_onto_white_exactly() {
    // Every (c, a) pair over 256 x 256 RGBA pixels: R = c, G = 255 - c, B = 0, A = a.
    let mut data = Vec::with_capacity(256 * 256 * 4);
    for a in 0..=255u8 {
        for c in 0..=255u8 {
            data.extend_from_slice(&[c, 255 - c, 0, a]);
        }
    }
    let img = decode(
        &png_enc(
            256,
            256,
            png::ColorType::Rgba,
            png::BitDepth::Eight,
            &data,
            None,
        ),
        &lim(),
    )
    .unwrap();
    for a in 0..=255u8 {
        for c in 0..=255u8 {
            let want = [
                expect_white_over(c, a),
                expect_white_over(255 - c, a),
                expect_white_over(0, a),
            ];
            assert_eq!(
                img.pixel(u32::from(c), u32::from(a)),
                Some(want),
                "c={c} a={a}"
            );
        }
    }
    assert_eq!(img.pixel(0, 0), Some([255, 255, 255])); // a = 0 -> white
    assert_eq!(img.pixel(10, 255), Some([10, 245, 0])); // a = 255 -> unchanged
}

#[test]
fn gray_alpha_and_16_bit_alpha_composite() {
    let img = decode(
        &png_enc(
            2,
            1,
            png::ColorType::GrayscaleAlpha,
            png::BitDepth::Eight,
            &[0, 0, 100, 128],
            None,
        ),
        &lim(),
    )
    .unwrap();
    assert_eq!(img.pixel(0, 0), Some([255; 3]));
    assert_eq!(img.pixel(1, 0), Some([expect_white_over(100, 128); 3]));
    // RGBA16: high bytes R=0x80 G=0 B=0xFF A=0x40
    let data = [0x80, 0x11, 0x00, 0x22, 0xFF, 0x33, 0x40, 0x44];
    let img = decode(
        &png_enc(
            1,
            1,
            png::ColorType::Rgba,
            png::BitDepth::Sixteen,
            &data,
            None,
        ),
        &lim(),
    )
    .unwrap();
    assert_eq!(
        img.pixels,
        vec![
            expect_white_over(0x80, 0x40),
            expect_white_over(0, 0x40),
            255
        ]
    );
}

#[test]
fn png_metadata_chunks_are_ignored() {
    let px = gradient_rgb(4, 4);
    let raw: Vec<u8> = px
        .chunks(12)
        .flat_map(|r| std::iter::once(0).chain(r.iter().copied()))
        .collect();
    let png = png_from_chunks(
        ihdr(4, 4, 8, 2, 0),
        &[
            chunk(b"gAMA", &45455u32.to_be_bytes()),
            chunk(b"tEXt", b"Comment\0hello"),
            chunk(b"eXIf", b"MM\0*\0\0\0\x08\0\0"),
            chunk(b"IDAT", &zlib_stored(&raw)),
            chunk(b"tIME", &[0x07, 0xEA, 12, 16, 20, 0, 0]),
        ],
    );
    assert_eq!(decode(&png, &lim()).unwrap().pixels, px);
}

// ---------- animation ----------

fn apng(frames: u32) -> Vec<u8> {
    let mut buf = Vec::new();
    {
        let mut e = png::Encoder::new(&mut buf, 2, 2);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        e.set_animated(frames, 0).unwrap();
        let mut wr = e.write_header().unwrap();
        for i in 0..frames {
            wr.write_image_data(&[i as u8; 12]).unwrap();
        }
        wr.finish().unwrap();
    }
    buf
}

#[test]
fn animated_png_and_gif_are_refused() {
    assert_eq!(decode(&apng(2), &lim()), Err(ImageError::Animated("PNG")));
    assert_eq!(probe(&apng(2), &lim()), Err(ImageError::Animated("PNG")));
    // A one-frame APNG is still an APNG.
    assert_eq!(decode(&apng(1), &lim()), Err(ImageError::Animated("PNG")));
    // fcTL/fdAT after IDAT with no acTL: still refused.
    let px = [5u8; 12];
    let raw: Vec<u8> = px
        .chunks(6)
        .flat_map(|r| std::iter::once(0).chain(r.iter().copied()))
        .collect();
    let png = png_from_chunks(
        ihdr(2, 2, 8, 2, 0),
        &[
            chunk(b"IDAT", &zlib_stored(&raw)),
            chunk(b"fdAT", &[0, 0, 0, 1]),
        ],
    );
    assert_eq!(decode(&png, &lim()), Err(ImageError::Animated("PNG")));
    assert_eq!(
        decode(GIF_ANIMATED, &lim()),
        Err(ImageError::UnsupportedFormat("GIF"))
    );
}

// ---------- decompression bombs (huge declared sizes in tiny files) ----------

#[test]
fn png_bomb_huge_dimensions_refused_before_decode() {
    let tiny_idat = chunk(b"IDAT", &zlib_stored(&[0]));
    let big = png_from_chunks(
        ihdr(100_000, 100_000, 8, 6, 0),
        std::slice::from_ref(&tiny_idat),
    );
    assert!(big.len() < 100);
    assert_eq!(
        decode(&big, &lim()),
        Err(ImageError::DimensionsTooLarge {
            width: 100_000,
            height: 100_000,
            max_side: 8192
        })
    );
    let max = png_from_chunks(
        ihdr(0x7FFF_FFFF, 1, 8, 2, 0),
        std::slice::from_ref(&tiny_idat),
    );
    assert!(matches!(
        decode(&max, &lim()),
        Err(ImageError::DimensionsTooLarge { .. })
    ));
    // Within the per-side cap, over the pixel cap: 8192 x 8192 = 64 MP.
    let sq = png_from_chunks(ihdr(8192, 8192, 16, 6, 0), &[tiny_idat]);
    assert_eq!(
        decode(&sq, &lim()),
        Err(ImageError::TooManyPixels {
            pixels: 8192 * 8192,
            max: 33_554_432
        })
    );
    // Dimensions are checked as soon as IHDR is read: a file cut right after IHDR still reports the size.
    let cut = &sq[..8 + 25];
    assert!(matches!(
        decode(cut, &lim()),
        Err(ImageError::TooManyPixels { .. })
    ));
}

#[test]
fn png_bomb_zlib_expanding_far_past_the_image_is_contained() {
    // 4x4 RGB declares 52 raw bytes; the IDAT inflates to 2 MiB. The decoder stops at the image; no panic, no blowup.
    let mut raw = Vec::new();
    for _ in 0..4 {
        raw.push(0);
        raw.extend_from_slice(&[1; 12]);
    }
    raw.resize(2 * 1024 * 1024, 0);
    let png = png_from_chunks(ihdr(4, 4, 8, 2, 0), &[chunk(b"IDAT", &zlib_stored(&raw))]);
    match decode(&png, &lim()) {
        Ok(img) => assert_eq!(img.pixels, vec![1; 48]),
        Err(e) => assert!(matches!(e, ImageError::DecodeFailed("PNG")), "{e:?}"),
    }
}

fn find(hay: &[u8], needle: &[u8]) -> usize {
    hay.windows(needle.len())
        .position(|w| w == needle)
        .expect("marker present")
}

/// Rewrite the SOF dimensions of a JPEG fixture.
fn jpeg_with_dims(src: &[u8], sof: u8, w: u16, h: u16) -> Vec<u8> {
    let mut v = src.to_vec();
    let at = find(&v, &[0xFF, sof]);
    v[at + 5..at + 7].copy_from_slice(&h.to_be_bytes());
    v[at + 7..at + 9].copy_from_slice(&w.to_be_bytes());
    v
}

#[test]
fn jpeg_bomb_huge_dimensions_refused_before_decode() {
    let big = jpeg_with_dims(RGB444, 0xC0, 65535, 65535);
    assert!(big.len() < 1024);
    assert_eq!(
        decode(&big, &lim()),
        Err(ImageError::DimensionsTooLarge {
            width: 65535,
            height: 65535,
            max_side: 8192
        })
    );
    let sq = jpeg_with_dims(RGB444, 0xC0, 8192, 8192);
    assert_eq!(
        decode(&sq, &lim()),
        Err(ImageError::TooManyPixels {
            pixels: 8192 * 8192,
            max: 33_554_432
        })
    );
    let prog = jpeg_with_dims(PROGRESSIVE, 0xC2, 60000, 2);
    assert!(matches!(
        decode(&prog, &lim()),
        Err(ImageError::DimensionsTooLarge { .. })
    ));
    // Cut right after the frame header: the size is still what gets reported.
    let at = find(&sq, &[0xFF, 0xC0]);
    assert!(matches!(
        decode(&sq[..at + 19], &lim()),
        Err(ImageError::TooManyPixels { .. })
    ));
}

#[test]
fn jpeg_declaring_more_pixels_than_its_data_is_bounded() {
    // Within limits (2048 x 2048), but the entropy data covers only 16 x 16. The decoder may refuse it or fill the
    // missing blocks; either way the output is exactly the declared size (already within the limits) and nothing
    // panics. The per-image and per-request pixel caps are what bound this case.
    for (lie, w, h) in [
        (jpeg_with_dims(RGB444, 0xC0, 2048, 2048), 2048u32, 2048u32),
        (jpeg_with_dims(PROGRESSIVE, 0xC2, 2048, 1024), 2048, 1024),
    ] {
        assert_eq!(probe(&lie, &lim()).unwrap().width, w);
        match decode(&lie, &lim()) {
            Ok(img) => assert_eq!(
                (img.width, img.height, img.pixels.len()),
                (w, h, (w * h * 3) as usize)
            ),
            Err(e) => assert!(!matches!(e, ImageError::DecoderPanic(_)), "{e:?}"),
        }
    }
}

#[test]
fn jpeg_unsupported_processes_are_refused() {
    let mut v = RGB444.to_vec();
    let at = find(&v, &[0xFF, 0xC0]);
    for (m, want) in [
        (0xC3u8, "lossless"),
        (0xC9, "arithmetic"),
        (0xC5, "hierarchical"),
    ] {
        v[at + 1] = m;
        match decode(&v, &lim()) {
            Err(ImageError::UnsupportedFeature {
                format: "JPEG",
                feature,
            }) => assert!(feature.contains(want), "{feature}"),
            other => panic!("SOF {m:#x}: {other:?}"),
        }
    }
    let mut v = RGB444.to_vec();
    v[at + 4] = 12; // precision
    assert!(matches!(
        decode(&v, &lim()),
        Err(ImageError::UnsupportedFeature { .. })
    ));
    let v = jpeg_with_dims(RGB444, 0xC0, 16, 0); // DNL-defined height
    assert!(matches!(
        decode(&v, &lim()),
        Err(ImageError::UnsupportedFeature { .. })
    ));
}

// ---------- zero sizes and structural errors ----------

#[test]
fn zero_dimensions_are_refused() {
    let png = png_from_chunks(ihdr(0, 5, 8, 2, 0), &[chunk(b"IDAT", &zlib_stored(&[0]))]);
    assert_eq!(decode(&png, &lim()), Err(ImageError::ZeroDimension("PNG")));
    let jpg = jpeg_with_dims(RGB444, 0xC0, 0, 16);
    assert_eq!(decode(&jpg, &lim()), Err(ImageError::ZeroDimension("JPEG")));
}

#[test]
fn png_structure_errors() {
    let px = [3u8; 12];
    let raw: Vec<u8> = px
        .chunks(6)
        .flat_map(|r| std::iter::once(0).chain(r.iter().copied()))
        .collect();
    let idat = chunk(b"IDAT", &zlib_stored(&raw));
    // First chunk not IHDR
    let mut v = SIG.to_vec();
    v.extend(idat.clone());
    v.extend(chunk(b"IEND", &[]));
    assert!(matches!(
        decode(&v, &lim()),
        Err(ImageError::Malformed {
            reason: "first chunk is not IHDR",
            ..
        })
    ));
    // No IDAT
    let v = png_from_chunks(ihdr(2, 2, 8, 2, 0), &[]);
    assert!(matches!(
        decode(&v, &lim()),
        Err(ImageError::Malformed {
            reason: "no image data",
            ..
        })
    ));
    // Bad CRC on IDAT: caught by the decoder
    let mut v = png_from_chunks(ihdr(2, 2, 8, 2, 0), std::slice::from_ref(&idat));
    let n = v.len();
    v[n - 12 - 1] ^= 0xFF; // last CRC byte of IDAT (IEND is 12 bytes)
    assert_eq!(decode(&v, &lim()), Err(ImageError::DecodeFailed("PNG")));
    // Invalid bit depth for color type
    let v = png_from_chunks(ihdr(2, 2, 4, 2, 0), std::slice::from_ref(&idat));
    assert!(matches!(
        decode(&v, &lim()),
        Err(ImageError::Malformed { .. })
    ));
    // Split IDAT with another chunk in between
    let v = png_from_chunks(
        ihdr(2, 2, 8, 2, 0),
        &[idat.clone(), chunk(b"tEXt", b"a\0b"), idat],
    );
    assert!(matches!(
        decode(&v, &lim()),
        Err(ImageError::Malformed { .. })
    ));
}

// ---------- truncation and trailing data ----------

#[test]
fn truncated_png_every_prefix_errors() {
    let png = png_enc(
        6,
        5,
        png::ColorType::Rgba,
        png::BitDepth::Eight,
        &[77; 120],
        None,
    );
    for n in 1..png.len() {
        let r = decode(&png[..n], &lim());
        assert!(r.is_err(), "prefix {n}");
        assert!(!matches!(r, Err(ImageError::DecoderPanic(_))), "prefix {n}");
    }
    // Cut inside IDAT: truncated
    let at = find(&png, b"IDAT");
    assert_eq!(
        decode(&png[..at + 10], &lim()),
        Err(ImageError::Truncated("PNG"))
    );
    // Missing IEND
    assert_eq!(
        decode(&png[..png.len() - 12], &lim()),
        Err(ImageError::Truncated("PNG"))
    );
}

#[test]
fn truncated_jpeg_every_prefix_errors() {
    for f in [RGB444, RGB420, PROGRESSIVE, GRAY, CMYK] {
        for n in 1..f.len() {
            let r = decode(&f[..n], &lim());
            assert!(r.is_err(), "prefix {n}");
            assert!(!matches!(r, Err(ImageError::DecoderPanic(_))), "prefix {n}");
        }
        assert_eq!(
            decode(&f[..f.len() - 2], &lim()),
            Err(ImageError::Truncated("JPEG"))
        ); // no EOI
        assert_eq!(
            decode(&f[..f.len() / 2], &lim()),
            Err(ImageError::Truncated("JPEG"))
        );
    }
}

#[test]
fn png_trailing_data_is_refused() {
    let mut png = png_rgb8_raw(2, 2, &[1; 12], false);
    png.push(0);
    assert_eq!(decode(&png, &lim()), Err(ImageError::TrailingData("PNG")));
    let mut png2 = png_rgb8_raw(2, 2, &[1; 12], false);
    png2.extend_from_slice(b"PK\x03\x04 polyglot");
    assert_eq!(decode(&png2, &lim()), Err(ImageError::TrailingData("PNG")));
}

// ---------- JPEG trailing data: only the first image (owner decision, 9:51 PM ET Dec 16) ----------

/// `FF E1`/`FF E2` segment carrying `payload`.
fn app_segment(marker: u8, payload: &[u8]) -> Vec<u8> {
    let mut v = vec![0xFF, marker];
    v.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    v.extend_from_slice(payload);
    v
}

/// Insert segments right after SOI.
fn jpeg_with_segments_after_soi(jpg: &[u8], segs: &[Vec<u8>]) -> Vec<u8> {
    let mut v = jpg[..2].to_vec();
    for s in segs {
        v.extend_from_slice(s);
    }
    v.extend_from_slice(&jpg[2..]);
    v
}

fn appended(jpg: &[u8], tail: &[u8]) -> Vec<u8> {
    let mut v = jpg.to_vec();
    v.extend_from_slice(tail);
    v
}

/// Minimal big-endian TIFF with one IFD (Orientation = 1), then the thumbnail.
fn exif_with_thumbnail(thumb: &[u8]) -> Vec<u8> {
    let mut tiff = b"MM\0*".to_vec();
    tiff.extend_from_slice(&8u32.to_be_bytes()); // IFD0 at 8
    tiff.extend_from_slice(&1u16.to_be_bytes()); // one entry
    tiff.extend_from_slice(&0x0112u16.to_be_bytes()); // Orientation
    tiff.extend_from_slice(&3u16.to_be_bytes()); // SHORT
    tiff.extend_from_slice(&1u32.to_be_bytes());
    tiff.extend_from_slice(&[0, 1, 0, 0]);
    tiff.extend_from_slice(&26u32.to_be_bytes()); // IFD1 offset (the thumbnail follows)
    tiff.extend_from_slice(thumb);
    let mut v = b"Exif\0\0".to_vec();
    v.extend_from_slice(&tiff);
    v
}

#[test]
fn jpeg_trailing_data_is_discarded_and_first_image_decoded() {
    let first = decode(RGB444, &lim()).unwrap();
    // Junk, an extra EOI, and another whole JPEG after EOI (the old test expected TrailingData here).
    for extra in [&b"\0"[..], b"\xff\xd9", RGB420, b"PK\x03\x04 polyglot"] {
        let j = appended(RGB444, extra);
        assert_eq!(decode(&j, &lim()).unwrap(), first);
        assert_eq!(probe(&j, &lim()).unwrap().width, 16);
    }
    // Every fixture: junk after EOI changes nothing.
    for f in [RGB420, PROGRESSIVE, GRAY, CMYK, EXIF6] {
        let want = decode(f, &lim()).unwrap();
        assert_eq!(
            decode(&appended(f, b"junk after EOI"), &lim()).unwrap(),
            want
        );
    }
}

#[test]
fn jpeg_motion_photo_decodes_first_image() {
    // Synthetic motion photo: the JPEG, then an MP4 'ftyp' box and a fake 'mdat' holding a copy of the JPEG
    // (its own SOI/EOI bytes inside the video data must not matter).
    let mut mp4 = 24u32.to_be_bytes().to_vec();
    mp4.extend_from_slice(b"ftypmp42\0\0\0\0mp42isom");
    mp4.extend_from_slice(&((RGB444.len() + 8) as u32).to_be_bytes());
    mp4.extend_from_slice(b"mdat");
    mp4.extend_from_slice(RGB444);
    let motion = appended(RGB444, &mp4);
    let want = decode(RGB444, &lim()).unwrap();
    assert_eq!(decode(&motion, &lim()).unwrap(), want);
    // Also through the request path.
    assert_eq!(
        decode_request(&[motion.as_slice()], &lim()).unwrap()[0],
        want
    );
}

#[test]
fn jpeg_mpo_decodes_first_image() {
    let first = decode(RGB444, &lim()).unwrap();
    // Plain concatenation of two JPEGs.
    assert_eq!(decode(&appended(RGB444, RGB420), &lim()).unwrap(), first);
    // With an MPF APP2 index that itself contains FF D9 bytes, then the second picture.
    let mut mpf = b"MPF\0MM\0*".to_vec();
    mpf.extend_from_slice(&[0, 0, 0, 8, 0xFF, 0xD9, 0xFF, 0xD9]);
    let with_app2 = appended(
        &jpeg_with_segments_after_soi(RGB444, &[app_segment(0xE2, &mpf)]),
        GRAY,
    );
    assert_eq!(decode(&with_app2, &lim()).unwrap(), first);
    // An MPO whose first picture is the gray JPEG.
    let g = decode(&appended(GRAY, RGB444), &lim()).unwrap();
    assert_eq!((g.width, g.height), (8, 8));
    assert_eq!(g, decode(GRAY, &lim()).unwrap());
}

#[test]
fn jpeg_exif_thumbnail_with_eoi_does_not_end_image_early() {
    // APP1 holds a complete JPEG thumbnail (ending in FF D9) before the main image's own data.
    assert!(GRAY.windows(2).any(|w| w == [0xFF, 0xD9]));
    let exif = app_segment(0xE1, &exif_with_thumbnail(GRAY));
    let j = jpeg_with_segments_after_soi(RGB444, std::slice::from_ref(&exif));
    let img = decode(&j, &lim()).unwrap();
    assert_eq!((img.width, img.height), (16, 16));
    assert_eq!(img, decode(RGB444, &lim()).unwrap());
    // Same, plus trailing data after the main image's EOI.
    let jt = appended(&j, PROGRESSIVE);
    assert_eq!(decode(&jt, &lim()).unwrap(), img);
    // Progressive main image with the thumbnail-bearing APP1.
    let p = jpeg_with_segments_after_soi(PROGRESSIVE, std::slice::from_ref(&exif));
    assert_eq!(
        decode(&p, &lim()).unwrap(),
        decode(PROGRESSIVE, &lim()).unwrap()
    );
    // Request path too.
    assert_eq!(decode_request(&[jt.as_slice()], &lim()).unwrap()[0], img);
}

#[test]
fn jpeg_upload_over_8_mib_is_refused_even_if_the_image_is_small() {
    let mut big = appended(RGB444, &vec![0u8; 8 * 1024 * 1024]);
    assert!(big.len() > 8 * 1024 * 1024);
    assert_eq!(
        decode(&big, &lim()),
        Err(ImageError::EncodedTooLarge {
            bytes: big.len(),
            max: 8 * 1024 * 1024
        })
    );
    // Exactly 8 MiB including trailing bytes passes the size gate and decodes the first image.
    big.truncate(8 * 1024 * 1024);
    assert_eq!(
        decode(&big, &lim()).unwrap(),
        decode(RGB444, &lim()).unwrap()
    );
}

// ---------- JPEG decode ----------

fn near(p: [u8; 3], want: [u8; 3], tol: u8) -> bool {
    p.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= tol)
}

#[test]
fn jpeg_fixtures_decode_to_rgb() {
    for (f, w, h) in [(RGB444, 16, 16), (RGB420, 16, 16), (PROGRESSIVE, 32, 16)] {
        let img = decode(f, &lim()).unwrap();
        assert_eq!(
            (img.width, img.height, img.pixels.len()),
            (w, h, (w * h * 3) as usize)
        );
        assert!(
            near(img.pixel(0, 0).unwrap(), [255, 0, 0], 24),
            "{:?}",
            img.pixel(0, 0)
        );
        assert!(
            near(img.pixel(w - 1, 0).unwrap(), [0, 0, 255], 24),
            "{:?}",
            img.pixel(w - 1, 0)
        );
        assert!(
            near(img.pixel(0, h - 1).unwrap(), [0, 255, 0], 24),
            "{:?}",
            img.pixel(0, h - 1)
        );
    }
    let g = decode(GRAY, &lim()).unwrap();
    assert_eq!((g.width, g.height), (8, 8));
    assert!(g
        .pixels
        .chunks(3)
        .all(|p| near([p[0], p[1], p[2]], [200, 200, 200], 3)));
    let c = decode(CMYK, &lim()).unwrap();
    assert_eq!((c.width, c.height), (8, 8));
    assert!(
        near(c.pixel(3, 3).unwrap(), [255, 0, 0], 40),
        "{:?}",
        c.pixel(3, 3)
    );
}

#[test]
fn jpeg_exif_orientation_is_ignored() {
    // Orientation = 6 would rotate to 8x16; the stored 16x8 is returned as is (left half red, right half blue).
    let img = decode(EXIF6, &lim()).unwrap();
    assert_eq!((img.width, img.height), (16, 8));
    assert!(near(img.pixel(0, 0).unwrap(), [255, 0, 0], 24));
    assert!(near(img.pixel(15, 0).unwrap(), [0, 0, 255], 24));
}

// ---------- limit boundaries: at the cap passes, one over fails ----------

#[test]
fn per_side_boundary() {
    let ok = png_rgb8_raw(8192, 1, &vec![4; 8192 * 3], false);
    assert_eq!(decode(&ok, &lim()).unwrap().width, 8192);
    let over = png_rgb8_raw(8193, 1, &vec![4; 8193 * 3], false);
    assert_eq!(
        decode(&over, &lim()),
        Err(ImageError::DimensionsTooLarge {
            width: 8193,
            height: 1,
            max_side: 8192
        })
    );
    let tall = png_rgb8_raw(1, 8193, &vec![4; 8193 * 3], false);
    assert!(matches!(
        decode(&tall, &lim()),
        Err(ImageError::DimensionsTooLarge { .. })
    ));
    let l = ImageLimits {
        max_side: 16,
        ..lim()
    };
    assert!(decode(RGB444, &l).is_ok());
    let l = ImageLimits {
        max_side: 15,
        ..lim()
    };
    assert!(matches!(
        decode(RGB444, &l),
        Err(ImageError::DimensionsTooLarge { .. })
    ));
}

#[test]
fn pixel_count_boundary() {
    // Defaults, header-only: exactly 32 MP (8192 x 4096) passes the probe; one more row fails.
    let idat = chunk(b"IDAT", &zlib_stored(&[0]));
    let at = png_from_chunks(ihdr(8192, 4096, 8, 2, 0), std::slice::from_ref(&idat));
    assert_eq!(probe(&at, &lim()).unwrap().format, ImageFormat::Png);
    let over = png_from_chunks(ihdr(8192, 4097, 8, 2, 0), &[idat]);
    assert_eq!(
        probe(&over, &lim()),
        Err(ImageError::TooManyPixels {
            pixels: 8192 * 4097,
            max: 33_554_432
        })
    );
    // Small cap, full decode.
    let l = ImageLimits {
        max_pixels: 100,
        ..lim()
    };
    assert!(decode(&png_rgb8_raw(10, 10, &[1; 300], false), &l).is_ok());
    assert!(decode(&png_rgb8_raw(100, 1, &[1; 300], false), &l).is_ok());
    assert_eq!(
        decode(&png_rgb8_raw(101, 1, &[1; 303], false), &l),
        Err(ImageError::TooManyPixels {
            pixels: 101,
            max: 100
        })
    );
    assert!(matches!(
        decode(&png_rgb8_raw(11, 10, &[1; 330], false), &l),
        Err(ImageError::TooManyPixels { .. })
    ));
    let l = ImageLimits {
        max_pixels: 256,
        ..lim()
    };
    assert!(decode(RGB444, &l).is_ok());
    let l = ImageLimits {
        max_pixels: 255,
        ..lim()
    };
    assert_eq!(
        decode(RGB444, &l),
        Err(ImageError::TooManyPixels {
            pixels: 256,
            max: 255
        })
    );
}

#[test]
fn encoded_size_boundary() {
    let png = png_rgb8_raw(3, 3, &[8; 27], false);
    let l = ImageLimits {
        max_encoded_bytes: png.len(),
        ..lim()
    };
    assert!(decode(&png, &l).is_ok());
    let l = ImageLimits {
        max_encoded_bytes: png.len() - 1,
        ..lim()
    };
    assert_eq!(
        decode(&png, &l),
        Err(ImageError::EncodedTooLarge {
            bytes: png.len(),
            max: png.len() - 1
        })
    );
    // Default: 8 MiB exactly is allowed through the size gate, 8 MiB + 1 is not (checked before the magic).
    let mut big = vec![0u8; 8 * 1024 * 1024];
    assert_eq!(probe(&big, &lim()), Err(ImageError::UnknownFormat));
    big.push(0);
    assert_eq!(
        probe(&big, &lim()),
        Err(ImageError::EncodedTooLarge {
            bytes: 8 * 1024 * 1024 + 1,
            max: 8 * 1024 * 1024
        })
    );
}

// ---------- per-request caps ----------

#[test]
fn request_image_count_boundary() {
    let png = png_rgb8_raw(2, 2, &[1; 12], false);
    let four = vec![png.clone(), RGB444.to_vec(), png.clone(), GRAY.to_vec()];
    let out = decode_request(&four, &lim()).unwrap();
    assert_eq!(out.len(), 4);
    assert_eq!((out[1].width, out[3].width), (16, 8));
    let mut five = four.clone();
    five.push(png);
    assert_eq!(
        decode_request(&five, &lim()),
        Err(RequestError::TooManyImages { count: 5, max: 4 })
    );
    let none: [&[u8]; 0] = [];
    assert_eq!(decode_request(&none, &lim()).unwrap().len(), 0);
}

#[test]
fn request_total_pixel_boundary_and_index() {
    let a = png_rgb8_raw(10, 10, &[1; 300], false); // 100 px
    let imgs: [&[u8]; 3] = [&a, RGB444, &a]; // 100 + 256 + 100 = 456
    let l = ImageLimits {
        max_total_pixels_per_request: 456,
        ..lim()
    };
    assert!(decode_request(&imgs, &l).is_ok());
    let l = ImageLimits {
        max_total_pixels_per_request: 455,
        ..lim()
    };
    assert_eq!(
        decode_request(&imgs, &l),
        Err(RequestError::TotalPixelsTooLarge {
            pixels: 456,
            max: 455
        })
    );
    // The refused image is named by index; every image is probed before any is decoded.
    let bomb = jpeg_with_dims(RGB444, 0xC0, 65535, 65535);
    let imgs: [&[u8]; 3] = [&a, &a, &bomb];
    match decode_request(&imgs, &lim()) {
        Err(RequestError::Image {
            index: 2,
            error: ImageError::DimensionsTooLarge { .. },
        }) => {}
        other => panic!("{other:?}"),
    }
}

// ---------- nothing leaks image content ----------

#[test]
fn debug_and_errors_do_not_carry_pixels() {
    let img = decode(
        &png_rgb8_raw(2, 1, &[0xAB, 0xCD, 0xEF, 0x12, 0x34, 0x56], false),
        &lim(),
    )
    .unwrap();
    let dbg = format!("{img:?}");
    assert_eq!(dbg, "RgbImage { width: 2, height: 1, bytes: 6 }");
    let mut v = png_rgb8_raw(2, 2, &[1; 12], false);
    let n = v.len();
    v[n - 13] ^= 0xFF;
    let msg = decode(&v, &lim()).unwrap_err().to_string();
    assert_eq!(msg, "PNG image data could not be decoded");
    let msg = RequestError::Image {
        index: 1,
        error: ImageError::Truncated("JPEG"),
    }
    .to_string();
    assert_eq!(msg, "image 1: JPEG image is truncated");
}

// ---------- deterministic mutation pass: errors are fine, panics are not ----------

#[test]
fn mutated_inputs_never_panic() {
    let rgba = png_enc(
        9,
        7,
        png::ColorType::Rgba,
        png::BitDepth::Eight,
        &gradient_rgb(9, 7).repeat(2)[..9 * 7 * 4],
        None,
    );
    let inter = png_rgb8_raw(9, 9, &gradient_rgb(9, 9), true);
    let pal = png_enc(
        4,
        1,
        png::ColorType::Indexed,
        png::BitDepth::Two,
        &[0b00_01_10_00],
        Some((&[1, 2, 3, 4, 5, 6, 7, 8, 9], Some(&[9]))),
    );
    let corpus: Vec<&[u8]> = vec![
        &rgba,
        &inter,
        &pal,
        RGB444,
        RGB420,
        PROGRESSIVE,
        GRAY,
        CMYK,
        EXIF6,
    ];
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut ok = 0usize;
    for base in &corpus {
        for _ in 0..600 {
            let mut v = base.to_vec();
            match rnd() % 4 {
                0 => {
                    for _ in 0..=(rnd() % 4) {
                        let i = (rnd() as usize) % v.len();
                        v[i] ^= 1 << (rnd() % 8);
                    }
                }
                1 => {
                    let i = (rnd() as usize) % v.len();
                    v[i] = rnd() as u8;
                }
                2 => {
                    // Skip the 2-8 magic bytes so the mutation reaches the parsers.
                    let i = 8 + (rnd() as usize) % (v.len() - 8);
                    v.insert(i, rnd() as u8);
                }
                _ => {
                    let i = 8 + (rnd() as usize) % (v.len() - 8);
                    v.remove(i);
                }
            }
            match decode(&v, &lim()) {
                Ok(img) => {
                    assert_eq!(
                        img.pixels.len(),
                        img.width as usize * img.height as usize * 3
                    );
                    ok += 1;
                }
                Err(ImageError::DecoderPanic(f)) => {
                    panic!("{f} decoder panicked on a mutated input")
                }
                Err(_) => {}
            }
        }
    }
    // Sanity: some mutations land in pixel data and still decode.
    assert!(ok > 0);
}

// ---------- JPEG metadata budget (red-team finding V2-01) ----------

/// One Extended XMP APP1 segment as in the red-team repro: identifier, 32-byte GUID, declared total size, offset.
fn ext_xmp_segment() -> Vec<u8> {
    let mut p = b"http://ns.adobe.com/xmp/extension/\0".to_vec();
    p.extend_from_slice(&[0u8; 32]);
    p.extend_from_slice(&100_000u32.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes());
    app_segment(0xE1, &p)
}

#[test]
fn jpeg_extended_xmp_dos_repro_is_refused() {
    // red-team finding V2-01 repro, regenerated: a baseline JPEG with Extended XMP APP1 segments up to just under 8 MiB
    // (about 106k segments). zune-jpeg took about 36 s on it; the walk must refuse it at the first such segment.
    let seg = ext_xmp_segment();
    assert_eq!(seg.len(), 79);
    let n = (8 * 1024 * 1024 - RGB444.len()) / seg.len();
    let mut v = RGB444[..2].to_vec();
    for _ in 0..n {
        v.extend_from_slice(&seg);
    }
    v.extend_from_slice(&RGB444[2..]);
    assert!(
        v.len() <= 8 * 1024 * 1024 && v.len() > 8 * 1024 * 1024 - 79,
        "{}",
        v.len()
    );
    assert!(matches!(
        decode(&v, &lim()),
        Err(ImageError::UnsupportedFeature {
            format: "JPEG",
            feature: "Extended XMP metadata"
        })
    ));
    assert!(matches!(
        probe(&v, &lim()),
        Err(ImageError::UnsupportedFeature { .. })
    ));
    // A single Extended XMP segment is refused too.
    let one = jpeg_with_segments_after_soi(RGB444, &[seg]);
    assert!(matches!(
        decode(&one, &lim()),
        Err(ImageError::UnsupportedFeature { .. })
    ));
    // Ordinary XMP (APP1 "http://ns.adobe.com/xap/1.0/") is still accepted.
    let xmp = jpeg_with_segments_after_soi(
        RGB444,
        &[app_segment(0xE1, b"http://ns.adobe.com/xap/1.0/\0<x/>")],
    );
    assert_eq!(
        decode(&xmp, &lim()).unwrap(),
        decode(RGB444, &lim()).unwrap()
    );
}

/// APPn/COM segments of a JPEG: (count, bytes including marker and length field), by an independent scan.
fn metadata_of(jpg: &[u8]) -> (usize, usize) {
    let (mut i, mut n, mut b) = (2usize, 0usize, 0usize);
    while i + 1 < jpg.len() {
        assert_eq!(jpg[i], 0xFF);
        while jpg[i] == 0xFF {
            i += 1;
        }
        let m = jpg[i];
        i += 1;
        if m == 0xD9 {
            break;
        }
        if m == 0x01 || (0xD0..=0xD7).contains(&m) {
            continue;
        }
        let len = usize::from(u16::from_be_bytes([jpg[i], jpg[i + 1]]));
        if (0xE0..=0xEF).contains(&m) || m == 0xFE {
            n += 1;
            b += len + 2;
        }
        i += len;
        if m == 0xDA {
            while i + 1 < jpg.len()
                && !(jpg[i] == 0xFF && jpg[i + 1] != 0x00 && !(0xD0..=0xD7).contains(&jpg[i + 1]))
            {
                i += 1;
            }
        }
    }
    (n, b)
}

#[test]
fn jpeg_metadata_segment_count_boundary() {
    assert_eq!(lim().max_jpeg_metadata_segments, 64);
    let (base, _) = metadata_of(RGB444);
    let com = app_segment(0xFE, b"comment");
    let with = |k: usize| jpeg_with_segments_after_soi(RGB444, &vec![com.clone(); k]);
    let want = decode(RGB444, &lim()).unwrap();
    assert_eq!(decode(&with(64 - base), &lim()).unwrap(), want); // exactly 64
    assert_eq!(
        decode(&with(65 - base), &lim()),
        Err(ImageError::TooManyMetadataSegments { count: 65, max: 64 })
    );
    // Custom cap.
    let l = ImageLimits {
        max_jpeg_metadata_segments: base,
        ..lim()
    };
    assert!(decode(RGB444, &l).is_ok());
    let l = ImageLimits {
        max_jpeg_metadata_segments: base - 1,
        ..lim()
    };
    assert_eq!(
        decode(RGB444, &l),
        Err(ImageError::TooManyMetadataSegments {
            count: base,
            max: base - 1
        })
    );
}

#[test]
fn jpeg_metadata_byte_boundary() {
    assert_eq!(lim().max_jpeg_metadata_bytes, 1024 * 1024);
    // APP0 (18 bytes) + EXIF APP1 (36 bytes), read independently.
    let base = 54;
    let want = decode(EXIF6, &lim()).unwrap();
    let l = ImageLimits {
        max_jpeg_metadata_bytes: base,
        ..lim()
    };
    assert_eq!(decode(EXIF6, &l).unwrap(), want); // exactly at the cap
    let l = ImageLimits {
        max_jpeg_metadata_bytes: base - 1,
        ..lim()
    };
    assert_eq!(
        decode(EXIF6, &l),
        Err(ImageError::MetadataTooLarge {
            bytes: base,
            max: base - 1
        })
    );
    // Default cap: one APP13 segment that pushes the total to exactly 1 MiB passes, +1 fails.
    // Default cap, spread over APP13 segments (a segment holds at most 65,533 payload bytes): totals of exactly
    // 1 MiB pass, +1 fails.
    let fill = |total: usize| {
        let (_, b) = metadata_of(RGB444);
        let mut left = total - b;
        let mut segs = Vec::new();
        while left > 0 {
            let n = left.min(60_000);
            segs.push(app_segment(0xED, &vec![0u8; n - 4]));
            left -= n;
        }
        segs
    };
    let at = jpeg_with_segments_after_soi(RGB444, &fill(1024 * 1024));
    assert_eq!(metadata_of(&at).1, 1024 * 1024);
    assert_eq!(
        decode(&at, &lim()).unwrap(),
        decode(RGB444, &lim()).unwrap()
    );
    let over = jpeg_with_segments_after_soi(RGB444, &fill(1024 * 1024 + 1));
    assert_eq!(
        decode(&over, &lim()),
        Err(ImageError::MetadataTooLarge {
            bytes: 1024 * 1024 + 1,
            max: 1024 * 1024
        })
    );
}

#[test]
fn jpeg_metadata_caps_apply_to_first_image_only() {
    // A motion photo whose appended video carries lots of APP-looking bytes: trailing data is not counted.
    let mut tail = Vec::new();
    for _ in 0..200 {
        tail.extend_from_slice(&app_segment(0xE1, b"http://ns.adobe.com/xmp/extension/\0"));
    }
    let mp = appended(RGB444, &tail);
    assert_eq!(
        decode(&mp, &lim()).unwrap(),
        decode(RGB444, &lim()).unwrap()
    );
    // ...but the same segments inside the first image are refused.
    let inside = jpeg_with_segments_after_soi(
        RGB444,
        &[app_segment(0xE1, b"http://ns.adobe.com/xmp/extension/\0")],
    );
    assert!(matches!(
        decode(&appended(&inside, RGB420), &lim()),
        Err(ImageError::UnsupportedFeature { .. })
    ));
}
