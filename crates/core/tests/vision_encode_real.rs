//! The V3 vision encoder on the published SmolVLM-256M-Instruct mmproj (ggml-org GGUF repo).
//! Ignored by default (about ten seconds of CPU); run with `--ignored` and
//! `$ARTIFICER_TEST_MODELS` holding `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`. Skips cleanly
//! when the file is absent.

mod common;

use artificer_core::vision::{
    plan_tiles, Mmproj, RgbImage, TileMethod, VisionEncodeOptions, VisionEncoder, VisionError,
};

fn gradient(w: u32, h: u32) -> RgbImage {
    let mut px = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = (x * 255 / (w - 1)) as u8;
            let g = (y * 255 / (h - 1)) as u8;
            let b = if (x / 8 + y / 8) % 2 == 0 { 220 } else { 30 };
            px.extend_from_slice(&[r, g, b]);
        }
    }
    RgbImage::new(w, h, px).unwrap()
}

#[test]
#[ignore = "needs the SmolVLM-256M mmproj in ARTIFICER_TEST_MODELS"]
fn smolvlm_256m_encodes_a_synthetic_image() {
    let Some(path) = common::test_model("mmproj-SmolVLM-256M-Instruct-Q8_0.gguf") else {
        return;
    };
    let mp = Mmproj::load(&path).unwrap();
    let enc = VisionEncoder::new(&mp).unwrap();
    let opts = VisionEncodeOptions::default();
    let img = gradient(96, 64);

    // The published file has no preproc_image_size: llama.cpp's aligned path, 1 x 1 grid,
    // overview plus one slice, 64 tokens each, 576 wide (SmolLM2-135M's embedding width).
    let plan = plan_tiles(&mp, 96, 64, &opts).unwrap();
    assert_eq!(plan.method, TileMethod::Aligned);
    assert_eq!((plan.grid_x, plan.grid_y, plan.tiles), (1, 1, 2));
    assert_eq!(plan.image_tokens, 128);
    // Slice counts llama.cpp's preprocessor gives square inputs (checked with llama-mtmd-debug
    // -p preproc at 8642541b): 700 -> 1, 768 -> 4 (1.5 rounds up), 1100 -> 4, 2600 -> 25.
    let uncapped = VisionEncodeOptions {
        max_tiles: 1000,
        ..opts
    };
    for (side, slices) in [(700, 1), (768, 4), (1100, 4), (2600, 25)] {
        assert_eq!(
            plan_tiles(&mp, side, side, &uncapped).unwrap().slices(),
            slices,
            "{side}"
        );
    }
    let capped = plan_tiles(&mp, 2600, 2600, &opts).unwrap();
    assert!(capped.capped && capped.slices() <= 16, "{capped:?}");
    let need = enc.image_activation_bytes(&plan, 96, 64).unwrap();
    assert!(need < opts.activation_budget_bytes, "{need}");

    let t0 = std::time::Instant::now();
    let a = enc.encode_image(&img, &opts, None).unwrap();
    let dt = t0.elapsed();
    assert_eq!(a.plan, plan);
    assert_eq!((a.tokens_per_tile, a.projected_width), (64, 576));
    assert_eq!(a.slices.len(), 1);
    assert_eq!(a.n_tokens(), 128);
    let all: Vec<f32> = a.overview.iter().chain(&a.slices[0]).copied().collect();
    assert_eq!(all.len(), 128 * 576);
    assert!(all.iter().all(|v| v.is_finite()));
    let n = all.len() as f64;
    let mean = all.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = all
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    let max = all.iter().fold(0f32, |m, v| m.max(v.abs()));
    // Tokens differ from one another (not a constant or collapsed output).
    let t0v = &a.overview[..576];
    let t5v = &a.overview[5 * 576..6 * 576];
    let diff: f32 = t0v.iter().zip(t5v).map(|(x, y)| (x - y).abs()).sum();
    eprintln!(
        "smolvlm encode: {} tokens x {} in {:.2?}; mean {mean:.4} var {var:.4} max|v| {max:.3}; \
         token0 vs token5 L1 {diff:.3}; activation estimate {need} bytes",
        a.n_tokens(),
        a.projected_width,
        dt
    );
    assert!(var > 1e-3, "variance {var}");
    assert!(diff > 1e-2, "tokens collapsed");

    let b = enc.encode_image(&img, &opts, None).unwrap();
    assert!(a == b, "encode is not deterministic");

    // Stop is honoured on the real file too, and nothing echoes the path.
    let mut polls = 0;
    let mut stop = || {
        polls += 1;
        polls > 3
    };
    let e = enc.encode_image(&img, &opts, Some(&mut stop)).unwrap_err();
    assert!(matches!(e, VisionError::Cancelled), "{e:?}");
    let shown = format!("{e} {e:?} {enc:?} {a:?}");
    let dir = path.parent().unwrap().to_string_lossy().into_owned();
    assert!(
        !shown.contains(&dir) && !shown.contains("mmproj-SmolVLM"),
        "{shown}"
    );
}

/// llama.cpp `mtmd-debug`'s synthetic encode inputs (raw floats fed to the encoder, no
/// normalization): checkerboard, flat gray and the HSV rainbow.
fn debug_input(kind: &str, n: usize) -> Vec<f32> {
    let mut img = vec![0f32; n * n * 3];
    let cx = n as f32 / 2.0;
    let cy = n as f32 / 2.0;
    let max_dist = (cx * cx + cy * cy).sqrt();
    for y in 0..n {
        for x in 0..n {
            let rgb = match kind {
                "cb" => {
                    let v = if (x + y) % 2 == 1 { 0.0 } else { 1.0 };
                    [v, v, v]
                }
                "gray" => [0.5; 3],
                _ => {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    let mut hue = dy.atan2(dx) / (2.0 * 3.141_592_7_f32);
                    if hue < 0.0 {
                        hue += 1.0;
                    }
                    let sat = ((dx * dx + dy * dy).sqrt() / max_dist).min(1.0);
                    let h6 = hue * 6.0;
                    let i6 = h6 as i32;
                    let f = h6 - i6 as f32;
                    let (p, q, t) = (1.0 - sat, 1.0 - sat * f, 1.0 - sat * (1.0 - f));
                    match i6 % 6 {
                        0 => [1.0, t, p],
                        1 => [q, 1.0, p],
                        2 => [p, 1.0, t],
                        3 => [p, q, 1.0],
                        4 => [t, p, 1.0],
                        _ => [1.0, p, q],
                    }
                }
            };
            img[(y * n + x) * 3..(y * n + x) * 3 + 3].copy_from_slice(&rgb);
        }
    }
    img
}

/// Parity against embeddings dumped by the pinned llama.cpp (`8642541b`). Local-only oracle:
/// build `llama-mtmd-debug`, then for each input and flash-attention setting run
/// `MTMD_DEBUG_EMBEDDINGS=$DIR/<input>-512-fa<on|off>.bin llama-mtmd-debug -m <SmolVLM text
/// GGUF> --mmproj <mmproj> -p encode -n 512 --image <cb|gray|rainbow> -fa <on|off>` and point
/// `$ARTIFICER_VISION_ORACLE` at `$DIR`. Skips only when `$ARTIFICER_VISION_ORACLE` is unset or
/// empty, or the mmproj is absent. Once the variable names a directory, every expected dump
/// (`<cb|gray|rainbow>-512-fa<on|off>.bin`, all six) must be readable, or the test fails; no
/// dump is committed.
#[test]
#[ignore = "needs the SmolVLM-256M mmproj and llama.cpp embedding dumps"]
fn smolvlm_256m_matches_llama_cpp_embeddings() {
    let Some(path) = common::test_model("mmproj-SmolVLM-256M-Instruct-Q8_0.gguf") else {
        return;
    };
    let Some(dir) = std::env::var_os("ARTIFICER_VISION_ORACLE").filter(|d| !d.is_empty()) else {
        eprintln!("skip: ARTIFICER_VISION_ORACLE is unset");
        return;
    };
    let mp = Mmproj::load(&path).unwrap();
    let enc = VisionEncoder::new(&mp).unwrap();
    let opts = VisionEncodeOptions::default();
    let mut compared = 0;
    for kind in ["cb", "gray", "rainbow"] {
        let ours = enc
            .encode_tile(&debug_input(kind, 512), 512, 512, &opts, None)
            .unwrap();
        for fa in ["off", "on"] {
            let file = std::path::Path::new(&dir).join(format!("{kind}-512-fa{fa}.bin"));
            let bytes = std::fs::read(&file).unwrap_or_else(|e| {
                panic!(
                    "ARTIFICER_VISION_ORACLE is set but dump {kind}-512-fa{fa}.bin is not readable: {:?}",
                    e.kind()
                )
            });
            let word = |i: usize| i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!((word(0), word(1)), (64, 576), "dump header");
            let theirs: Vec<f32> = bytes[8..]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(theirs.len(), ours.len());
            let dot: f64 = ours
                .iter()
                .zip(&theirs)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            let na: f64 = ours
                .iter()
                .map(|a| f64::from(*a).powi(2))
                .sum::<f64>()
                .sqrt();
            let nb: f64 = theirs
                .iter()
                .map(|b| f64::from(*b).powi(2))
                .sum::<f64>()
                .sqrt();
            let cos = dot / (na * nb);
            let err: f64 = ours
                .iter()
                .zip(&theirs)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            let rel = err / nb;
            // Worst per-token cosine.
            let mut worst = 1f64;
            for (a, b) in ours.chunks(576).zip(theirs.chunks(576)) {
                let d: f64 = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| f64::from(*x) * f64::from(*y))
                    .sum();
                let x: f64 = a.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
                let y: f64 = b.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
                worst = worst.min(d / (x * y));
            }
            eprintln!("llama.cpp parity {kind} fa={fa}: cos {cos:.6} worst-token cos {worst:.6} rel_l2 {rel:.3e}");
            assert!(
                cos > 0.9995 && worst > 0.998,
                "{kind} fa={fa}: cos {cos} worst {worst}"
            );
            compared += 1;
        }
    }
    assert!(
        compared >= 1,
        "ARTIFICER_VISION_ORACLE is set but no dump was compared"
    );
    assert_eq!(compared, 6, "expected all six dumps to be compared");
    eprintln!("llama.cpp parity: {compared} dumps compared");
}
