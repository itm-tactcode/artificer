//! Unit tests for the V3 vision encoder on synthetic mmproj files: geometry and token counts,
//! determinism, f32 / F16 / Q8_0 weight parity, Stop, the activation budget, preprocessing and
//! the tile cap, and the unsupported Gemma 3 projector.

use gguf::synth::{SynthMmproj, SynthTensor};
use gguf::TensorType;

use super::encoder::{interpolate_pos_embd, pixel_shuffle};
use super::preprocess::{crop, normalize_into, resize, Pad, ResizeAlgo, Rgb};
use super::*;
use crate::quant::{dequantize, f32_to_f16};

fn load(m: &SynthMmproj) -> Mmproj {
    Mmproj::from_bytes(m.build().unwrap()).unwrap()
}

/// A deterministic test pattern (gradients plus a little hash noise).
fn rgb(w: u32, h: u32, seed: u32) -> RgbImage {
    let mut px = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            for c in 0..3u32 {
                let n =
                    (x.wrapping_mul(73) ^ y.wrapping_mul(151) ^ (c + seed).wrapping_mul(29)) % 61;
                let v = (x * 255 / w.max(1)) * (c + 1) / 3 + (y * 255 / h.max(1)) / 3 + n;
                px.push((v % 256) as u8);
            }
        }
    }
    RgbImage::new(w, h, px).unwrap()
}

fn opts() -> VisionEncodeOptions {
    VisionEncodeOptions::default()
}

fn all_tokens(e: &EncodedImage) -> Vec<f32> {
    let mut v = e.overview.clone();
    for s in &e.slices {
        v.extend_from_slice(s);
    }
    v
}

fn assert_no_path(e: &VisionError) {
    let shown = format!("{e} | {e:?}");
    for n in ["/", "\\", ".gguf", "C:"] {
        assert!(!shown.contains(n), "error shows {n:?}: {shown}");
    }
}

// 1. Output shape and token count follow the geometry.

#[test]
fn single_tile_shape_matches_geometry() {
    let mp = load(&SynthMmproj::smolvlm_tiny());
    let enc = VisionEncoder::new(&mp).unwrap();
    let g = *mp.geometry();
    assert_eq!((g.patches_per_tile, g.tokens_per_tile), (64, 16));
    let out = enc.encode_image(&rgb(64, 64, 1), &opts(), None).unwrap();
    let p = out.plan;
    assert_eq!((p.grid_x, p.grid_y, p.tiles), (1, 1, 2));
    assert_eq!(p.method, TileMethod::Aligned);
    assert!(!p.capped);
    assert_eq!(p.image_tokens, g.tokens_for_tiles(2).unwrap());
    assert_eq!(out.n_tokens() as u64, p.image_tokens);
    assert_eq!(out.tokens_per_tile as u64, g.tokens_per_tile);
    assert_eq!(out.projected_width as u64, g.projected_width);
    assert_eq!(
        out.overview.len() as u64,
        g.tokens_per_tile * g.projected_width
    );
    assert_eq!(out.slices.len(), 1);
    assert_eq!(out.slices[0].len(), out.overview.len());
    assert!(all_tokens(&out).iter().all(|v| v.is_finite()));
    // A native-size tile straight through encode_tile gives the geometry's token count too.
    let mut norm = Vec::new();
    let px = rgb(64, 64, 2);
    normalize_into(px.data(), &[0.5; 3], &[0.5; 3], &mut norm);
    let t = enc.encode_tile(&norm, 64, 64, &opts(), None).unwrap();
    assert_eq!(t.len() as u64, g.tokens_per_tile * g.projected_width);
}

#[test]
fn multi_tile_shape_matches_geometry() {
    let mp = load(&SynthMmproj::smolvlm_tiny());
    let enc = VisionEncoder::new(&mp).unwrap();
    let g = *mp.geometry();
    // Aligned rule: each side rounds to the nearest whole tile (64 px), at least one:
    // 150 / 64 = 2.34 -> 2, 70 / 64 = 1.09 -> 1.
    let out = enc.encode_image(&rgb(150, 70, 3), &opts(), None).unwrap();
    let p = out.plan;
    assert_eq!((p.grid_x, p.grid_y, p.tiles), (2, 1, 3));
    assert_eq!((p.refined_width, p.refined_height), (128, 64));
    assert_eq!(p.image_tokens, g.tokens_for_tiles(3).unwrap());
    assert_eq!(out.slices.len(), 2);
    assert_eq!(
        all_tokens(&out).len() as u64,
        p.image_tokens * g.projected_width
    );
    // The plan is available without pixels and agrees with the encoder's.
    assert_eq!(plan_tiles(&mp, 150, 70, &opts()).unwrap(), p);
    // Different slices see different pixels.
    assert_ne!(out.slices[0], out.slices[1]);
}

#[test]
fn aligned_plan_rounds_half_away_from_zero() {
    let mp = load(&SynthMmproj::smolvlm_tiny());
    let p = plan_tiles(&mp, 96, 32, &opts()).unwrap();
    // 96 / 64 = 1.5 -> 2 (std::round), 32 / 64 = 0.5 -> 1.
    assert_eq!((p.grid_x, p.grid_y), (2, 1));
    let p = plan_tiles(&mp, 1, 1, &opts()).unwrap();
    assert_eq!((p.grid_x, p.grid_y, p.tiles), (1, 1, 2));
}

#[test]
fn longest_edge_plan_follows_preproc_image_size() {
    let m = SynthMmproj {
        preproc_image_size: Some(128),
        ..SynthMmproj::smolvlm_tiny()
    };
    let mp = load(&m);
    let enc = VisionEncoder::new(&mp).unwrap();
    // Landscape 200 x 100: longest edge 128, height 128 / 2 = 64 (even) -> 2 x 1 tiles.
    let p = enc.plan(200, 100, &opts()).unwrap();
    assert_eq!(
        p.method,
        TileMethod::LongestEdge {
            resized_width: 128,
            resized_height: 64
        }
    );
    assert_eq!((p.grid_x, p.grid_y, p.tiles), (2, 1, 3));
    // Portrait 100 x 300: width int(128 / 3) = 42 (already even) -> 1 x 2 tiles.
    let p = enc.plan(100, 300, &opts()).unwrap();
    assert_eq!(
        p.method,
        TileMethod::LongestEdge {
            resized_width: 42,
            resized_height: 128
        }
    );
    assert_eq!((p.grid_x, p.grid_y), (1, 2));
    // Odd heights round up to even: 128 / (200 / 61) = 39.04 -> 39 -> 40.
    let p = enc.plan(200, 61, &opts()).unwrap();
    assert_eq!(
        p.method,
        TileMethod::LongestEdge {
            resized_width: 128,
            resized_height: 40
        }
    );
    let out = enc.encode_image(&rgb(200, 100, 4), &opts(), None).unwrap();
    assert_eq!(out.n_tokens() as u64, out.plan.image_tokens);
    assert_eq!(out.n_tokens(), 3 * 16);
}

#[test]
fn non_native_tile_interpolates_positions_and_shuffles() {
    let mp = load(&SynthMmproj::smolvlm_tiny());
    let enc = VisionEncoder::new(&mp).unwrap();
    let px = rgb(128, 64, 5);
    let mut norm = Vec::new();
    normalize_into(px.data(), &[0.5; 3], &[0.5; 3], &mut norm);
    let out = enc.encode_tile(&norm, 128, 64, &opts(), None).unwrap();
    // 16 x 8 patches -> 8 x 4 tokens after a 2 x 2 shuffle.
    assert_eq!(out.len(), 32 * 64);
    assert!(out.iter().all(|v| v.is_finite()));
    let e = enc.encode_tile(&norm, 120, 64, &opts(), None).unwrap_err();
    assert!(matches!(e, VisionError::BadImage(_)), "{e:?}");
    let e = enc
        .encode_tile(&norm[1..], 128, 64, &opts(), None)
        .unwrap_err();
    assert!(matches!(e, VisionError::BadImage(_)), "{e:?}");
}

#[test]
fn pixel_shuffle_order_matches_llama_cpp() {
    // 4 x 4 patches, width 2, x[p][e] = 10 p + e. Token 1 is block (row 0, col 1): patches 2, 3
    // (top row) then 6, 7 (second row), each 2 wide.
    let x: Vec<f32> = (0..16)
        .flat_map(|p| [10.0 * p as f32, 10.0 * p as f32 + 1.0])
        .collect();
    let out = pixel_shuffle(&x, 2, 4, 4, 2);
    assert_eq!(out.len(), 4 * 8);
    assert_eq!(
        &out[8..16],
        &[20.0, 21.0, 30.0, 31.0, 60.0, 61.0, 70.0, 71.0]
    );
    assert_eq!(&out[0..8], &[0.0, 1.0, 10.0, 11.0, 40.0, 41.0, 50.0, 51.0]);
    assert_eq!(
        &out[24..32],
        &[100.0, 101.0, 110.0, 111.0, 140.0, 141.0, 150.0, 151.0]
    );
    // Non-square: 4 x 2 patches -> 2 x 1 tokens.
    let out = pixel_shuffle(&x[..16], 2, 4, 2, 2);
    assert_eq!(
        &out[8..16],
        &[20.0, 21.0, 30.0, 31.0, 60.0, 61.0, 70.0, 71.0]
    );
}

#[test]
fn position_interpolation_identity_constant_and_monotone() {
    let side = 4;
    let d = 2;
    let pos: Vec<f32> = (0..side * side)
        .flat_map(|i| [(i % side) as f32, 7.0])
        .collect();
    assert_eq!(interpolate_pos_embd(&pos, d, side, side, side), pos);
    for (w, h) in [(8, 8), (2, 2), (8, 4), (3, 5)] {
        let out = interpolate_pos_embd(&pos, d, side, w, h);
        assert_eq!(out.len(), w * h * d);
        for y in 0..h {
            for x in 0..w {
                let v = &out[(y * w + x) * d..(y * w + x + 1) * d];
                assert!((v[1] - 7.0).abs() < 1e-5, "constant channel drifts: {v:?}");
                if x > 0 {
                    assert!(v[0] >= out[(y * w + x - 1) * d] - 1e-6, "not monotone in x");
                }
            }
        }
    }
    // Upscale 2x: the first output column sits a quarter pixel left of source column 0's centre
    // (clamped), so it equals column 0; the second blends columns 0 and 1 three to one.
    let out = interpolate_pos_embd(&pos, d, side, 8, 4);
    assert!((out[0] - 0.0).abs() < 1e-6);
    assert!((out[d] - 0.25).abs() < 1e-6, "{}", out[d]);
}

// 2. Determinism.

#[test]
fn encode_is_deterministic() {
    let mp = load(&SynthMmproj::smolvlm_tiny());
    let enc = VisionEncoder::new(&mp).unwrap();
    let img = rgb(150, 70, 6);
    let a = enc.encode_image(&img, &opts(), None).unwrap();
    let b = enc.encode_image(&img, &opts(), None).unwrap();
    let enc2 = VisionEncoder::new(&mp).unwrap();
    let c = enc2.encode_image(&img, &opts(), None).unwrap();
    let bits = |e: &EncodedImage| {
        all_tokens(e)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(bits(&a), bits(&c));
    // A different image gives different embeddings.
    let d = enc.encode_image(&rgb(150, 70, 7), &opts(), None).unwrap();
    assert_ne!(bits(&a), bits(&d));
}

// 3. f32 reference vs F16 and Q8_0 weights.

/// ggml's reference Q8_0 quantizer (`quantize_row_q8_0_ref`): per 32 values, d = amax / 127
/// stored as f16, q = round(x / d).
fn quantize_q8_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 34);
    for blk in x.chunks(32) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend(blk.iter().map(|v| ((v * id).round() as i8) as u8));
    }
    out
}

/// The F32 synthetic file with every F32 matrix (two or more dimensions, not an embedding)
/// rewritten as `ty` from the same f32 values.
fn requantized(base: &SynthMmproj, ty: TensorType) -> Vec<u8> {
    base.build_with(|_, tensors: &mut Vec<SynthTensor>| {
        for t in tensors.iter_mut() {
            let matrix = t.shape.len() == 2 && t.name != "v.position_embd.weight";
            if t.ty != TensorType::F32 || !matrix || !t.shape[0].is_multiple_of(32) {
                continue;
            }
            let n = t.shape.iter().product::<u64>() as usize;
            let mut f = vec![0f32; n];
            dequantize(&t.data, TensorType::F32, 0, n, &mut f).unwrap();
            t.data = match ty {
                TensorType::F16 => f
                    .iter()
                    .flat_map(|v| f32_to_f16(*v).to_le_bytes())
                    .collect(),
                TensorType::Q8_0 => quantize_q8_0(&f),
                _ => unreachable!(),
            };
            t.ty = ty;
        }
    })
    .unwrap()
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
    let den: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum();
    (num / den).sqrt()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

#[test]
fn f16_and_q8_0_weights_match_the_f32_reference() {
    // Random (non-dyadic) f32 weights are the reference; the F16 and Q8_0 files round the same
    // values, so the differences are weight rounding (plus Q8_0 activation rounding).
    let base = SynthMmproj {
        matrix_type: TensorType::F32,
        ..SynthMmproj::smolvlm_tiny()
    };
    let f32m = load(&base);
    let f16m = Mmproj::from_bytes(requantized(&base, TensorType::F16)).unwrap();
    let q8m = Mmproj::from_bytes(requantized(&base, TensorType::Q8_0)).unwrap();
    let ty = |m: &Mmproj, n: &str| m.gguf().find_tensor(n).unwrap().tensor_type;
    for n in [
        "v.blk.0.attn_q.weight",
        "v.blk.1.ffn_up.weight",
        "mm.model.fc.weight",
    ] {
        assert_eq!(ty(&f32m, n), TensorType::F32);
        assert_eq!(ty(&f16m, n), TensorType::F16);
        assert_eq!(ty(&q8m, n), TensorType::Q8_0);
    }
    let img = rgb(150, 70, 8);
    let run = |m: &Mmproj| {
        all_tokens(
            &VisionEncoder::new(m)
                .unwrap()
                .encode_image(&img, &opts(), None)
                .unwrap(),
        )
    };
    let r = run(&f32m);
    let h = run(&f16m);
    let q = run(&q8m);
    let (rl_h, cos_h) = (rel_l2(&h, &r), cosine(&h, &r));
    let (rl_q, cos_q) = (rel_l2(&q, &r), cosine(&q, &r));
    eprintln!("parity vs f32: f16 rel_l2 {rl_h:.3e} cos {cos_h:.8}; q8_0 rel_l2 {rl_q:.3e} cos {cos_q:.8}");
    assert!(
        rl_h > 0.0,
        "the F16 file should not hold exactly the f32 values"
    );
    assert!(rl_h < 2e-3 && cos_h > 0.999_99, "f16: {rl_h} {cos_h}");
    assert!(rl_q < 3e-2 && cos_q > 0.9995, "q8_0: {rl_q} {cos_q}");
}

// 4. Stop.

#[test]
fn preset_cancel_stops_before_any_work() {
    let mp = load(&SynthMmproj::smolvlm_tiny());
    let enc = VisionEncoder::new(&mp).unwrap();
    let mut calls = 0;
    let mut stop = || {
        calls += 1;
        true
    };
    let e = enc
        .encode_image(&rgb(150, 70, 9), &opts(), Some(&mut stop))
        .unwrap_err();
    assert!(matches!(e, VisionError::Cancelled), "{e:?}");
    assert_eq!(calls, 1);
    assert_no_path(&e);
}

#[test]
fn cancel_mid_encode_stops_between_layers_and_tiles() {
    let mp = load(&SynthMmproj::smolvlm_tiny());
    let enc = VisionEncoder::new(&mp).unwrap();
    let img = rgb(150, 70, 10);
    // Count the polls of a full run: 1 up front, then per tile 1 + n_layer + 1.
    let mut polls = 0;
    let mut count = || {
        polls += 1;
        false
    };
    let full = enc.encode_image(&img, &opts(), Some(&mut count)).unwrap();
    let per_tile = 1 + mp.hparams().n_layer as usize + 1;
    assert_eq!(polls, 1 + 3 * per_tile);
    // Stop at every later poll: always a clean Cancelled, never a partial result.
    for at in 2..=polls {
        let mut n = 0;
        let mut stop_at = || {
            n += 1;
            n >= at
        };
        let e = enc
            .encode_image(&img, &opts(), Some(&mut stop_at))
            .unwrap_err();
        assert!(matches!(e, VisionError::Cancelled), "poll {at}: {e:?}");
    }
    // The encoder is reusable after a stop.
    let again = enc.encode_image(&img, &opts(), None).unwrap();
    assert_eq!(all_tokens(&again), all_tokens(&full));
    // encode_tile polls too.
    let mut norm = Vec::new();
    normalize_into(rgb(64, 64, 11).data(), &[0.5; 3], &[0.5; 3], &mut norm);
    let mut stop = || true;
    let e = enc
        .encode_tile(&norm, 64, 64, &opts(), Some(&mut stop))
        .unwrap_err();
    assert!(matches!(e, VisionError::Cancelled));
}

// 5. Activation budget.

#[test]
fn activation_budget_is_checked_before_allocation() {
    let mp = load(&SynthMmproj::smolvlm_tiny());
    let enc = VisionEncoder::new(&mp).unwrap();
    let img = rgb(150, 70, 12);
    let plan = enc.plan(150, 70, &opts()).unwrap();
    let need = enc.image_activation_bytes(&plan, 150, 70).unwrap();
    assert!(need > 0);
    let tiny = VisionEncodeOptions {
        activation_budget_bytes: 1024,
        ..opts()
    };
    // The budget check runs before the first Stop poll, so nothing was resized or encoded.
    let mut polled = false;
    let mut cb = || {
        polled = true;
        false
    };
    let e = enc.encode_image(&img, &tiny, Some(&mut cb)).unwrap_err();
    match e {
        VisionError::ActivationBudget { needed, budget } => {
            assert_eq!((needed, budget), (need, 1024));
        }
        ref other => panic!("{other:?}"),
    }
    assert!(!polled);
    assert_no_path(&e);
    // Exactly the estimate is enough.
    let exact = VisionEncodeOptions {
        activation_budget_bytes: need,
        ..opts()
    };
    enc.encode_image(&img, &exact, None).unwrap();
    // encode_tile has its own per-tile check.
    let mut norm = Vec::new();
    normalize_into(rgb(64, 64, 13).data(), &[0.5; 3], &[0.5; 3], &mut norm);
    let e = enc.encode_tile(&norm, 64, 64, &tiny, None).unwrap_err();
    assert!(matches!(e, VisionError::ActivationBudget { .. }), "{e:?}");
    // The real SmolVLM shape (768 wide, 1,024 patches, 3,072 FFN) fits the default budget
    // with room for a capped image: checked on the real file in tests/vision_encode_real.rs.
    assert!(enc.tile_activation_bytes(64, 64).unwrap() < DEFAULT_ACTIVATION_BUDGET_BYTES);
}

// 6. Preprocessing and the tile cap.

#[test]
fn tile_cap_bounds_tiles_and_tokens() {
    let mp = load(&SynthMmproj::smolvlm_tiny());
    let enc = VisionEncoder::new(&mp).unwrap();
    let tpt = mp.geometry().tokens_per_tile;
    // Uncapped: 1000 / 64 = 15.6 -> 16, 400 / 64 = 6.25 -> 6: 96 slices.
    let wide = VisionEncodeOptions {
        max_tiles: 1000,
        ..opts()
    };
    let p = enc.plan(1000, 400, &wide).unwrap();
    assert_eq!((p.grid_x, p.grid_y, p.capped), (16, 6, false));
    // Default cap 16: llama.cpp's max_pixels rule with 16 tiles: beta = sqrt(400000 / 65536),
    // 1000 / beta = 404.8 -> 6 tiles, 400 / beta = 161.9 -> 2 tiles.
    let p = enc.plan(1000, 400, &opts()).unwrap();
    assert_eq!((p.grid_x, p.grid_y, p.capped), (6, 2, true));
    assert!(p.slices() <= DEFAULT_MAX_TILES);
    assert_eq!(p.image_tokens, tpt * 13);
    // Extreme aspect ratios still respect the cap (the final clamp).
    for (w, h, cap) in [
        (4000, 10, 4),
        (10, 4000, 4),
        (8000, 64, 3),
        (5000, 5000, 1),
        (700, 700, 2),
    ] {
        let o = VisionEncodeOptions {
            max_tiles: cap,
            ..opts()
        };
        let p = enc.plan(w, h, &o).unwrap();
        assert!(p.slices() <= cap, "{w}x{h} cap {cap}: {p:?}");
        assert!(p.grid_x >= 1 && p.grid_y >= 1);
        assert_eq!(p.image_tokens, tpt * u64::from(p.tiles));
        assert!(p.image_tokens <= tpt * (u64::from(cap) + 1));
    }
    // A capped encode produces exactly the capped plan.
    let o = VisionEncodeOptions {
        max_tiles: 2,
        ..opts()
    };
    let out = enc.encode_image(&rgb(300, 200, 14), &o, None).unwrap();
    assert!(out.plan.capped);
    assert!(out.slices.len() <= 2);
    assert_eq!(out.n_tokens() as u64, out.plan.image_tokens);
    // A cap of zero is refused.
    let e = enc
        .plan(
            10,
            10,
            &VisionEncodeOptions {
                max_tiles: 0,
                ..opts()
            },
        )
        .unwrap_err();
    assert!(matches!(e, VisionError::BadOptions(_)), "{e:?}");
}

#[test]
fn longest_edge_files_fall_back_to_capped_aligned_plan() {
    let m = SynthMmproj {
        preproc_image_size: Some(512),
        ..SynthMmproj::smolvlm_tiny()
    };
    let mp = load(&m);
    // Longest edge 512 on 64 px tiles is 8 x 4 = 32 slices for 2:1; the cap of 16 re-plans.
    let p = plan_tiles(&mp, 1000, 500, &opts()).unwrap();
    assert_eq!(p.method, TileMethod::Aligned);
    assert!(p.capped && p.slices() <= 16, "{p:?}");
    let p = plan_tiles(
        &mp,
        1000,
        500,
        &VisionEncodeOptions {
            max_tiles: 32,
            ..opts()
        },
    )
    .unwrap();
    assert!(matches!(p.method, TileMethod::LongestEdge { .. }));
    assert_eq!((p.grid_x, p.grid_y), (8, 4));
}

#[test]
fn input_limits_are_enforced() {
    let mp = load(&SynthMmproj::smolvlm_tiny());
    let e = plan_tiles(&mp, 8193, 10, &opts()).unwrap_err();
    assert!(matches!(e, VisionError::ImageTooLarge { .. }), "{e:?}");
    let e = plan_tiles(&mp, 8192, 8192, &opts()).unwrap_err();
    assert!(matches!(e, VisionError::ImageTooLarge { .. }), "{e:?}");
    assert!(plan_tiles(&mp, 8192, 4096, &opts()).is_ok());
    let e = plan_tiles(&mp, 0, 10, &opts()).unwrap_err();
    assert!(matches!(e, VisionError::BadImage(_)), "{e:?}");
    let e = RgbImage::new(2, 2, vec![0; 11]).unwrap_err();
    assert!(matches!(e, VisionError::BadImage(_)), "{e:?}");
    assert!(RgbImage::new(0, 2, vec![]).is_err());
    let img = RgbImage::new(2, 1, vec![1, 2, 3, 4, 5, 6]).unwrap();
    assert_eq!(format!("{img:?}"), "RgbImage { width: 2, height: 1, .. }");
}

#[test]
fn normalize_matches_clip_image_f32() {
    let mut out = Vec::new();
    normalize_into(
        &[0, 255, 128],
        &[0.5, 0.25, 0.0],
        &[0.5, 0.25, 2.0],
        &mut out,
    );
    assert_eq!(out[0], (0.0 - 0.5) / 0.5);
    assert_eq!(out[1], (1.0 - 0.25) / 0.25);
    assert_eq!(out[2], (128.0f32 / 255.0 - 0.0) / 2.0);
}

#[test]
fn resize_keeps_flat_colours_and_pads_ceil() {
    let flat: Vec<u8> = [10u8, 200, 77].repeat(37 * 23);
    let src = Rgb {
        w: 37,
        h: 23,
        px: &flat,
    };
    for algo in [
        ResizeAlgo::Bilinear,
        ResizeAlgo::Bicubic,
        ResizeAlgo::Lanczos,
    ] {
        for (tw, th) in [(64, 64), (11, 5), (100, 23), (37, 70)] {
            let out = resize(src, tw, th, algo, Pad::None);
            assert_eq!(out.len(), tw * th * 3);
            assert!(
                out.chunks(3).all(|p| p == [10, 200, 77]),
                "{algo:?} {tw}x{th}"
            );
        }
    }
    assert_eq!(resize(src, 37, 23, ResizeAlgo::Lanczos, Pad::None), flat);
    // Fit 37 x 23 into 64 x 64: scale 64 / 37, height ceil(23 * 1.7297) = 40, centred at
    // y = 12, black above and below.
    let out = resize(src, 64, 64, ResizeAlgo::Bicubic, Pad::Ceil);
    let at = |x: usize, y: usize| &out[(y * 64 + x) * 3..(y * 64 + x) * 3 + 3];
    assert_eq!(at(5, 11), [0, 0, 0]);
    assert_eq!(at(5, 12), [10, 200, 77]);
    assert_eq!(at(63, 51), [10, 200, 77]);
    assert_eq!(at(5, 52), [0, 0, 0]);
    // Crop returns the right square.
    let grid: Vec<u8> = (0..4 * 4).flat_map(|i| [i as u8, 0, 0]).collect();
    let g = Rgb {
        w: 4,
        h: 4,
        px: &grid,
    };
    let c = crop(g, 2, 2, 2);
    assert_eq!(
        c.chunks(3).map(|p| p[0]).collect::<Vec<_>>(),
        [10, 11, 14, 15]
    );
}

#[test]
fn lanczos_downscale_matches_pillow_taps() {
    // Pillow / llama.cpp: 4 -> 2 averages pairs with Lanczos-3 taps widened by 2; a step edge
    // 0 0 255 255 becomes symmetric about 127.5 (the taps are symmetric).
    let row: Vec<u8> = [0u8, 0, 255, 255].iter().flat_map(|&v| [v, v, v]).collect();
    let src = Rgb {
        w: 4,
        h: 1,
        px: &row,
    };
    let out = resize(src, 2, 1, ResizeAlgo::Lanczos, Pad::None);
    let sum = i32::from(out[0]) + i32::from(out[3]);
    assert!((sum - 255).abs() <= 1, "{out:?}");
    assert!(out[0] < 40 && out[3] > 215, "{out:?}");
}

// 7. Unsupported projector.

#[test]
fn gemma3_projector_is_refused_cleanly() {
    let mp = load(&SynthMmproj::gemma3_tiny());
    let e = VisionEncoder::new(&mp).unwrap_err();
    assert!(
        matches!(e, VisionError::UnsupportedProjector("gemma3")),
        "{e:?}"
    );
    assert!(e.to_string().contains("gemma3"));
    assert_no_path(&e);
    let e = plan_tiles(&mp, 64, 64, &opts()).unwrap_err();
    assert!(
        matches!(e, VisionError::UnsupportedProjector("gemma3")),
        "{e:?}"
    );
}

#[test]
fn quick_gelu_is_used_without_use_gelu() {
    // llama.cpp: neither clip.use_gelu nor clip.use_silu selects FFN_GELU_QUICK. The output
    // must change when the flag flips, and stay finite.
    let base = SynthMmproj::smolvlm_tiny();
    let flipped = base
        .build_with(|kv, _| {
            gguf::synth::set_kv(kv, "clip.use_gelu", gguf::MetadataValue::Bool(false))
        })
        .unwrap();
    let a = load(&base);
    let b = Mmproj::from_bytes(flipped).unwrap();
    assert!(!b.hparams().use_gelu);
    let img = rgb(64, 64, 15);
    let ea = all_tokens(
        &VisionEncoder::new(&a)
            .unwrap()
            .encode_image(&img, &opts(), None)
            .unwrap(),
    );
    let eb = all_tokens(
        &VisionEncoder::new(&b)
            .unwrap()
            .encode_image(&img, &opts(), None)
            .unwrap(),
    );
    assert!(eb.iter().all(|v| v.is_finite()));
    assert_ne!(ea, eb);
}

// N2 (review note on #54): committed preprocessing reference. Pillow 13.0.0 outputs
// (Image.resize with BICUBIC and LANCZOS) on a deterministic 13x9 RGB pattern; llama.cpp's
// resize_pillow ports the same Pillow code. The padded case follows llama.cpp
// img_tool::resize with PAD_CEIL: fit with the size rounded up, centred, black border.
// Normalized values are (v / 255 - 0.5) / 0.5, SmolVLM's mean and std.

const PILLOW_SRC_13X9: &[u8] = &[
    26, 55, 23, 36, 12, 52, 27, 73, 42, 37, 91, 71, 31, 83, 88, 41, 102, 118, 93, 101, 168, 103,
    120, 137, 107, 127, 214, 97, 126, 200, 108, 145, 234, 101, 144, 246, 112, 216, 24, 18, 53, 15,
    30, 69, 46, 43, 87, 74, 55, 103, 105, 92, 89, 133, 43, 106, 165, 56, 123, 131, 68, 140, 163,
    99, 125, 206, 111, 142, 238, 124, 159, 205, 99, 197, 236, 112, 222, 8, 29, 59, 38, 84, 61, 51,
    34, 73, 114, 89, 75, 127, 76, 74, 129, 70, 138, 143, 81, 149, 144, 75, 152, 158, 94, 176, 213,
    100, 191, 215, 99, 190, 229, 142, 184, 35, 141, 191, 49, 64, 34, 63, 82, 56, 88, 53, 101, 94,
    71, 123, 119, 114, 107, 157, 71, 130, 183, 103, 113, 188, 121, 136, 214, 90, 173, 187, 125,
    152, 254, 140, 179, 24, 117, 219, 8, 140, 185, 26, 72, 40, 83, 72, 109, 90, 105, 90, 134, 105,
    98, 141, 85, 137, 140, 85, 146, 148, 118, 126, 191, 118, 135, 199, 95, 176, 204, 127, 156, 244,
    128, 226, 0, 160, 203, 2, 169, 212, 67, 52, 84, 47, 70, 106, 72, 77, 118, 106, 95, 140, 131,
    115, 115, 170, 133, 138, 196, 140, 149, 168, 97, 172, 194, 152, 175, 245, 158, 186, 27, 116,
    209, 244, 143, 244, 22, 154, 206, 52, 69, 102, 58, 63, 104, 132, 123, 104, 146, 117, 106, 159,
    111, 167, 160, 105, 170, 174, 104, 169, 187, 159, 172, 201, 147, 171, 246, 141, 174, 4, 140,
    234, 18, 137, 237, 71, 189, 236, 93, 110, 77, 107, 122, 93, 138, 111, 95, 126, 123, 111, 157,
    112, 169, 169, 124, 186, 201, 113, 187, 188, 125, 204, 220, 130, 210, 237, 183, 207, 30, 131,
    228, 62, 184, 228, 73, 193, 241, 105, 118, 83, 103, 112, 146, 116, 139, 121, 166, 133, 123,
    179, 120, 175, 165, 114, 178, 179, 141, 213, 228, 135, 216, 242, 183, 200, 22, 148, 235, 7,
    143, 238, 25, 190, 236, 67, 185, 231, 85,
];
const PILLOW_BICUBIC_7X5: &[u8] = &[
    27, 48, 32, 40, 78, 68, 50, 92, 115, 69, 116, 145, 99, 129, 192, 108, 146, 236, 108, 194, 128,
    54, 55, 52, 61, 84, 105, 82, 101, 144, 78, 136, 161, 93, 161, 207, 115, 180, 174, 131, 196, 44,
    70, 71, 77, 88, 107, 119, 97, 128, 154, 113, 133, 187, 114, 161, 214, 133, 195, 103, 151, 212,
    23, 72, 98, 87, 104, 110, 136, 114, 149, 169, 120, 169, 191, 145, 177, 193, 141, 212, 62, 162,
    235, 75, 116, 100, 116, 127, 114, 155, 119, 167, 173, 125, 201, 218, 152, 209, 138, 154, 229,
    26, 186, 236, 84,
];
const PILLOW_BICUBIC_20X14: &[u8] = &[
    26, 58, 22, 32, 31, 37, 36, 11, 52, 27, 58, 40, 30, 84, 50, 36, 90, 71, 28, 84, 80, 29, 89, 93,
    42, 102, 116, 80, 100, 158, 103, 104, 162, 105, 119, 135, 108, 125, 187, 105, 127, 215, 96,
    124, 197, 102, 136, 219, 106, 144, 245, 101, 137, 255, 107, 182, 123, 113, 221, 10, 21, 55, 16,
    26, 44, 31, 32, 39, 51, 33, 70, 51, 37, 90, 65, 44, 98, 86, 56, 88, 101, 51, 91, 120, 41, 102,
    140, 65, 106, 150, 81, 115, 149, 87, 128, 148, 99, 125, 188, 105, 124, 216, 103, 129, 217, 112,
    140, 218, 113, 153, 231, 99, 164, 255, 104, 198, 121, 111, 224, 2, 17, 52, 14, 25, 60, 27, 35,
    73, 50, 40, 83, 72, 48, 94, 91, 60, 101, 110, 89, 90, 127, 78, 93, 149, 45, 109, 165, 51, 120,
    139, 58, 133, 135, 66, 142, 162, 87, 133, 190, 103, 131, 217, 110, 145, 238, 120, 154, 220,
    120, 168, 211, 104, 194, 230, 108, 212, 104, 115, 222, 3, 21, 59, 30, 48, 61, 35, 72, 65, 53,
    39, 73, 96, 53, 77, 119, 85, 78, 124, 82, 72, 127, 72, 94, 136, 64, 133, 146, 71, 144, 139, 72,
    149, 140, 69, 151, 155, 86, 160, 193, 99, 171, 218, 101, 183, 218, 99, 186, 241, 108, 185, 211,
    132, 185, 93, 137, 193, 49, 135, 198, 41, 39, 49, 47, 65, 51, 53, 85, 59, 69, 44, 78, 99, 53,
    89, 117, 85, 92, 125, 91, 82, 136, 83, 102, 147, 72, 137, 158, 84, 138, 159, 92, 139, 166, 93,
    147, 178, 91, 168, 194, 95, 181, 213, 108, 179, 228, 110, 183, 197, 117, 189, 124, 132, 196,
    21, 140, 191, 20, 142, 184, 43, 64, 32, 62, 74, 41, 75, 80, 62, 91, 58, 92, 93, 57, 114, 103,
    74, 123, 121, 108, 111, 147, 101, 116, 169, 71, 130, 183, 92, 117, 187, 113, 117, 198, 122,
    135, 215, 99, 163, 193, 95, 170, 207, 123, 151, 255, 137, 164, 120, 136, 190, 2, 118, 217, 6,
    130, 202, 17, 143, 183, 27, 72, 30, 80, 73, 60, 84, 77, 97, 95, 90, 93, 118, 95, 95, 131, 96,
    105, 136, 95, 125, 141, 85, 138, 147, 78, 142, 157, 102, 125, 182, 119, 120, 200, 122, 131,
    206, 99, 163, 195, 95, 171, 218, 123, 151, 255, 131, 187, 99, 137, 216, 0, 147, 207, 0, 157,
    205, 33, 163, 205, 59, 66, 48, 74, 67, 79, 76, 74, 114, 87, 94, 100, 119, 104, 100, 135, 103,
    111, 140, 94, 126, 145, 92, 138, 151, 101, 144, 161, 121, 135, 176, 123, 135, 189, 110, 145,
    196, 109, 167, 213, 118, 174, 213, 135, 164, 188, 127, 200, 122, 129, 225, 68, 155, 215, 10,
    165, 212, 35, 167, 211, 68, 51, 81, 46, 60, 92, 56, 71, 108, 75, 75, 115, 99, 84, 129, 117, 96,
    140, 134, 110, 120, 160, 121, 121, 182, 133, 138, 195, 142, 144, 175, 126, 155, 172, 96, 171,
    193, 130, 174, 243, 158, 177, 194, 159, 185, 35, 131, 198, 161, 118, 217, 218, 140, 242, 40,
    151, 224, 25, 155, 203, 54, 59, 99, 45, 58, 102, 74, 65, 106, 114, 98, 110, 127, 109, 114, 139,
    108, 122, 150, 113, 140, 160, 115, 152, 172, 116, 157, 182, 116, 160, 179, 123, 165, 182, 137,
    171, 196, 149, 170, 249, 153, 170, 192, 146, 176, 9, 136, 205, 59, 130, 231, 106, 133, 242, 58,
    158, 234, 63, 178, 223, 78, 78, 98, 64, 74, 99, 99, 79, 100, 142, 115, 100, 143, 126, 99, 151,
    119, 108, 160, 113, 156, 160, 110, 178, 167, 107, 176, 178, 100, 174, 184, 118, 175, 191, 155,
    178, 204, 149, 179, 253, 143, 177, 197, 149, 177, 19, 143, 212, 0, 139, 238, 23, 143, 235, 69,
    172, 237, 92, 196, 240, 101, 106, 78, 102, 112, 84, 120, 119, 92, 139, 111, 93, 127, 116, 98,
    137, 122, 113, 157, 114, 155, 164, 115, 179, 181, 123, 185, 200, 114, 184, 189, 114, 189, 194,
    127, 201, 217, 125, 207, 254, 143, 206, 198, 180, 202, 38, 151, 218, 35, 137, 229, 63, 176,
    228, 71, 190, 235, 92, 195, 242, 107, 116, 76, 106, 118, 99, 114, 120, 124, 128, 125, 112, 143,
    129, 109, 159, 128, 121, 170, 119, 160, 167, 116, 179, 174, 119, 183, 190, 127, 197, 204, 129,
    208, 223, 129, 213, 234, 149, 208, 163, 164, 210, 82, 166, 223, 21, 145, 231, 26, 145, 234, 49,
    185, 232, 67, 192, 234, 85, 189, 236, 96, 119, 79, 102, 114, 114, 105, 113, 151, 120, 137, 129,
    159, 141, 118, 179, 133, 126, 180, 124, 164, 168, 116, 178, 166, 113, 179, 179, 134, 204, 215,
    142, 219, 246, 136, 217, 246, 172, 203, 90, 181, 207, 0, 148, 235, 5, 139, 240, 12, 152, 239,
    31, 186, 237, 62, 190, 233, 78, 184, 230, 85,
];
const PILLOW_BICUBIC_PAD_16X16: &[u8] = &[
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    26, 57, 22, 34, 17, 45, 31, 39, 45, 29, 82, 48, 36, 90, 72, 28, 83, 85, 35, 99, 107, 74, 100,
    154, 102, 107, 157, 107, 121, 147, 107, 127, 215, 97, 124, 198, 104, 138, 222, 105, 140, 255,
    103, 161, 191, 112, 219, 16, 20, 53, 15, 26, 47, 39, 33, 66, 54, 40, 91, 69, 49, 100, 95, 70,
    88, 115, 44, 99, 144, 55, 108, 147, 74, 121, 145, 85, 131, 163, 103, 122, 209, 106, 130, 225,
    117, 144, 215, 110, 163, 246, 99, 191, 194, 111, 224, 2, 19, 55, 20, 41, 66, 36, 44, 77, 70,
    48, 87, 102, 73, 91, 119, 89, 82, 133, 58, 110, 157, 56, 129, 140, 62, 141, 138, 71, 146, 171,
    98, 143, 210, 106, 159, 230, 112, 167, 228, 115, 182, 203, 117, 201, 126, 123, 213, 17, 30, 57,
    40, 76, 58, 46, 59, 67, 86, 48, 77, 123, 91, 77, 128, 79, 75, 131, 71, 127, 143, 79, 147, 147,
    83, 148, 152, 81, 156, 171, 93, 179, 212, 101, 189, 217, 98, 191, 229, 120, 189, 124, 145, 186,
    16, 142, 189, 50, 60, 35, 59, 79, 46, 78, 64, 78, 90, 52, 110, 101, 77, 119, 124, 112, 103,
    154, 76, 126, 177, 85, 121, 182, 111, 121, 196, 113, 145, 207, 90, 174, 189, 118, 156, 252,
    135, 167, 112, 128, 199, 11, 121, 211, 12, 140, 183, 27, 72, 31, 80, 74, 76, 87, 83, 94, 108,
    92, 97, 127, 94, 109, 135, 95, 129, 145, 77, 141, 154, 97, 126, 179, 120, 120, 202, 116, 141,
    205, 89, 175, 195, 120, 151, 255, 133, 191, 71, 139, 213, 0, 150, 206, 16, 160, 203, 55, 65,
    52, 71, 68, 98, 76, 85, 107, 105, 101, 102, 132, 102, 115, 139, 93, 129, 149, 100, 142, 160,
    121, 137, 174, 121, 137, 188, 107, 154, 202, 116, 176, 219, 137, 166, 180, 126, 205, 121, 137,
    224, 58, 162, 215, 15, 164, 210, 65, 51, 87, 45, 64, 100, 66, 75, 112, 93, 85, 127, 117, 99,
    138, 138, 115, 118, 170, 130, 135, 194, 139, 147, 178, 121, 160, 173, 108, 175, 210, 155, 174,
    244, 160, 184, 29, 128, 201, 174, 125, 230, 152, 147, 239, 19, 156, 206, 56, 65, 102, 52, 58,
    103, 107, 92, 105, 139, 123, 105, 149, 114, 115, 158, 111, 161, 161, 108, 167, 172, 103, 166,
    181, 126, 168, 189, 158, 171, 213, 149, 169, 244, 142, 170, 29, 139, 213, 14, 134, 239, 51,
    148, 238, 74, 188, 233, 90, 96, 86, 89, 100, 91, 128, 109, 94, 137, 118, 97, 139, 120, 114,
    160, 111, 169, 165, 116, 182, 189, 108, 180, 187, 119, 184, 193, 139, 194, 226, 132, 197, 253,
    168, 191, 47, 144, 218, 22, 145, 232, 55, 176, 233, 85, 195, 242, 105, 116, 76, 108, 121, 104,
    124, 122, 109, 135, 123, 105, 148, 126, 122, 167, 115, 170, 167, 120, 182, 190, 123, 192, 199,
    124, 204, 218, 130, 211, 221, 149, 209, 153, 173, 218, 35, 143, 228, 36, 157, 232, 61, 194,
    232, 80, 190, 238, 99, 118, 80, 102, 112, 134, 108, 128, 138, 144, 141, 119, 176, 131, 130,
    179, 120, 174, 165, 113, 176, 172, 132, 201, 210, 139, 218, 251, 144, 213, 205, 186, 199, 8,
    152, 232, 3, 140, 240, 15, 166, 238, 44, 192, 235, 75, 185, 230, 85, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
const PILLOW_LANCZOS_7X5: &[u8] = &[
    24, 48, 29, 40, 78, 68, 50, 93, 116, 67, 117, 143, 99, 129, 186, 108, 144, 249, 108, 195, 129,
    54, 55, 53, 64, 84, 107, 83, 103, 147, 75, 137, 159, 93, 160, 212, 116, 182, 175, 133, 197, 36,
    70, 70, 76, 88, 110, 118, 97, 128, 154, 115, 131, 187, 116, 158, 220, 132, 196, 100, 151, 213,
    13, 70, 98, 85, 104, 108, 136, 115, 149, 168, 119, 171, 193, 146, 175, 195, 140, 212, 62, 161,
    237, 82, 117, 99, 117, 128, 113, 156, 118, 167, 170, 123, 203, 223, 153, 209, 139, 155, 228,
    16, 187, 236, 88,
];
const PILLOW_LANCZOS_20X14: &[u8] = &[
    26, 62, 21, 33, 28, 38, 38, 7, 54, 27, 54, 41, 30, 89, 49, 36, 88, 70, 28, 81, 80, 24, 89, 89,
    43, 102, 114, 82, 100, 164, 106, 103, 160, 107, 118, 134, 109, 128, 186, 104, 128, 218, 95,
    125, 196, 101, 139, 210, 105, 140, 255, 102, 132, 249, 107, 181, 116, 114, 222, 4, 22, 56, 15,
    24, 42, 32, 30, 38, 52, 34, 69, 50, 36, 96, 62, 42, 99, 85, 58, 90, 100, 50, 90, 120, 39, 101,
    141, 62, 104, 154, 83, 113, 147, 88, 127, 149, 100, 125, 187, 104, 120, 219, 104, 126, 220,
    115, 139, 204, 114, 149, 238, 97, 162, 255, 101, 200, 122, 111, 226, 0, 16, 53, 14, 24, 61, 25,
    36, 76, 50, 42, 84, 74, 46, 95, 93, 63, 100, 111, 93, 90, 127, 80, 92, 152, 44, 110, 166, 47,
    122, 139, 57, 135, 130, 64, 143, 162, 86, 133, 191, 104, 131, 220, 110, 147, 239, 121, 155,
    217, 119, 169, 220, 104, 195, 237, 108, 215, 101, 116, 221, 5, 17, 60, 32, 48, 64, 31, 72, 70,
    53, 41, 73, 99, 51, 76, 124, 88, 75, 126, 86, 70, 127, 71, 94, 136, 65, 134, 145, 70, 149, 139,
    69, 149, 133, 66, 153, 153, 84, 159, 196, 100, 172, 218, 102, 186, 216, 97, 189, 251, 108, 186,
    218, 134, 185, 98, 140, 193, 41, 135, 200, 49, 36, 51, 48, 69, 48, 51, 88, 54, 70, 43, 76, 98,
    45, 93, 116, 85, 91, 125, 94, 78, 134, 82, 99, 148, 73, 138, 158, 85, 141, 161, 95, 136, 165,
    94, 147, 178, 91, 170, 192, 96, 184, 212, 108, 183, 221, 109, 181, 209, 115, 188, 125, 131,
    196, 11, 140, 189, 11, 141, 181, 48, 62, 32, 62, 75, 39, 74, 80, 62, 91, 60, 93, 94, 53, 117,
    101, 75, 122, 122, 111, 111, 147, 101, 115, 170, 71, 130, 183, 87, 117, 185, 117, 113, 199,
    123, 134, 215, 98, 166, 183, 93, 169, 215, 122, 152, 255, 142, 159, 124, 136, 193, 0, 118, 219,
    1, 128, 203, 23, 144, 182, 28, 76, 26, 83, 73, 58, 86, 76, 99, 100, 92, 96, 120, 98, 91, 132,
    96, 105, 137, 96, 127, 142, 83, 143, 145, 75, 142, 156, 96, 124, 183, 124, 114, 207, 128, 128,
    209, 97, 165, 180, 90, 168, 231, 121, 146, 255, 136, 184, 91, 138, 220, 0, 145, 208, 0, 157,
    204, 45, 164, 207, 60, 65, 46, 75, 65, 81, 72, 75, 118, 85, 93, 103, 119, 106, 96, 137, 104,
    110, 139, 92, 123, 145, 90, 137, 150, 104, 144, 159, 125, 137, 175, 124, 134, 185, 106, 146,
    193, 104, 170, 210, 121, 174, 217, 137, 166, 187, 125, 202, 134, 125, 229, 88, 157, 215, 14,
    168, 210, 33, 164, 212, 73, 50, 80, 47, 60, 92, 55, 72, 109, 76, 76, 114, 100, 83, 130, 116,
    96, 139, 133, 109, 120, 158, 121, 119, 185, 134, 139, 195, 146, 144, 176, 123, 155, 165, 96,
    171, 192, 125, 175, 254, 163, 176, 183, 161, 185, 33, 130, 195, 161, 116, 220, 229, 139, 244,
    46, 154, 224, 12, 154, 201, 61, 57, 102, 39, 53, 104, 69, 63, 107, 114, 97, 113, 130, 110, 117,
    138, 107, 124, 149, 114, 139, 160, 117, 150, 174, 117, 155, 183, 117, 159, 181, 123, 166, 176,
    138, 172, 195, 154, 170, 255, 157, 167, 179, 146, 176, 0, 136, 202, 61, 128, 233, 124, 128,
    247, 62, 156, 233, 57, 177, 220, 78, 81, 97, 64, 73, 98, 100, 79, 98, 147, 115, 100, 147, 129,
    93, 149, 119, 105, 161, 111, 156, 159, 108, 183, 165, 105, 177, 177, 93, 173, 185, 118, 173,
    186, 158, 177, 202, 149, 181, 255, 137, 175, 207, 149, 174, 30, 146, 211, 0, 137, 240, 18, 141,
    234, 67, 175, 236, 99, 199, 242, 102, 106, 78, 100, 112, 84, 122, 118, 90, 142, 111, 94, 128,
    116, 94, 135, 122, 112, 158, 113, 155, 163, 115, 182, 181, 122, 186, 200, 112, 184, 190, 114,
    188, 186, 128, 200, 215, 122, 208, 255, 143, 205, 202, 182, 201, 41, 153, 217, 22, 132, 230,
    66, 173, 227, 72, 193, 235, 95, 194, 243, 109, 118, 73, 108, 119, 99, 114, 123, 126, 127, 124,
    116, 141, 129, 106, 159, 129, 122, 170, 120, 160, 167, 116, 179, 174, 120, 182, 192, 130, 197,
    200, 128, 209, 228, 126, 215, 236, 146, 208, 165, 168, 211, 76, 169, 226, 21, 143, 233, 26,
    144, 232, 56, 187, 232, 66, 196, 234, 84, 186, 235, 95, 119, 77, 101, 111, 115, 101, 112, 155,
    119, 136, 135, 159, 144, 114, 183, 133, 127, 180, 125, 165, 169, 114, 179, 162, 112, 177, 177,
    136, 203, 207, 140, 221, 255, 136, 217, 247, 175, 199, 87, 184, 205, 0, 147, 235, 0, 133, 243,
    14, 154, 238, 29, 186, 238, 61, 191, 233, 80, 182, 230, 82,
];
const PILLOW_LANCZOS_PAD_16X16: &[u8] = &[
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    26, 59, 22, 36, 16, 46, 31, 35, 46, 28, 87, 46, 36, 87, 73, 26, 82, 85, 33, 99, 103, 76, 101,
    158, 105, 105, 154, 106, 122, 145, 107, 128, 216, 96, 125, 199, 103, 141, 214, 105, 135, 253,
    104, 160, 178, 114, 219, 14, 21, 53, 15, 24, 45, 40, 33, 64, 54, 38, 95, 64, 48, 101, 93, 70,
    89, 115, 44, 98, 146, 53, 105, 150, 77, 120, 143, 87, 130, 164, 103, 120, 209, 105, 127, 228,
    121, 142, 201, 109, 158, 255, 96, 193, 194, 110, 225, 0, 16, 56, 20, 42, 70, 32, 45, 81, 73,
    47, 85, 107, 79, 88, 121, 92, 81, 135, 61, 111, 161, 53, 134, 139, 57, 146, 130, 67, 147, 172,
    98, 144, 211, 106, 163, 230, 112, 171, 233, 115, 182, 219, 119, 204, 117, 123, 213, 20, 29, 57,
    41, 79, 55, 45, 58, 67, 87, 44, 79, 123, 93, 75, 126, 79, 74, 131, 70, 127, 143, 81, 150, 149,
    84, 145, 150, 81, 155, 172, 94, 180, 212, 102, 190, 212, 97, 190, 237, 119, 187, 123, 145, 185,
    9, 141, 187, 53, 59, 37, 58, 82, 44, 77, 65, 78, 91, 46, 113, 99, 81, 117, 123, 112, 101, 155,
    78, 126, 179, 83, 123, 181, 115, 119, 196, 112, 149, 205, 91, 175, 191, 117, 160, 246, 138,
    164, 122, 125, 203, 14, 121, 210, 12, 141, 180, 28, 76, 28, 82, 73, 73, 90, 85, 99, 111, 95,
    93, 128, 94, 109, 135, 96, 133, 144, 74, 144, 153, 91, 125, 181, 127, 113, 210, 119, 141, 201,
    86, 174, 194, 118, 146, 255, 138, 189, 58, 139, 217, 0, 149, 203, 32, 162, 204, 55, 64, 51, 72,
    68, 99, 72, 86, 113, 103, 102, 98, 134, 102, 114, 138, 92, 126, 148, 100, 142, 159, 126, 139,
    173, 121, 136, 183, 100, 156, 201, 117, 177, 220, 140, 167, 176, 122, 206, 136, 134, 227, 76,
    167, 211, 13, 163, 211, 69, 50, 88, 42, 63, 99, 64, 75, 112, 96, 83, 129, 115, 99, 138, 138,
    116, 118, 170, 130, 134, 198, 142, 147, 180, 118, 161, 165, 108, 175, 221, 157, 173, 242, 162,
    184, 18, 128, 197, 173, 121, 234, 171, 147, 239, 7, 156, 205, 59, 65, 103, 49, 54, 105, 102,
    93, 108, 143, 125, 105, 148, 113, 116, 157, 112, 161, 161, 109, 168, 173, 102, 165, 182, 126,
    169, 183, 159, 171, 222, 150, 169, 239, 141, 169, 26, 140, 213, 17, 130, 242, 61, 149, 236, 74,
    188, 232, 88, 96, 86, 88, 98, 88, 131, 109, 92, 142, 120, 91, 136, 120, 111, 159, 110, 171,
    164, 116, 187, 189, 102, 179, 188, 117, 181, 183, 140, 193, 238, 127, 197, 255, 169, 187, 58,
    148, 218, 6, 139, 233, 53, 179, 231, 92, 198, 245, 109, 117, 74, 109, 123, 104, 122, 122, 114,
    133, 122, 102, 148, 126, 124, 166, 115, 169, 168, 121, 183, 191, 127, 191, 198, 123, 206, 218,
    126, 212, 226, 151, 210, 145, 176, 220, 34, 142, 229, 36, 155, 231, 67, 198, 232, 78, 188, 237,
    99, 119, 80, 102, 109, 133, 105, 126, 145, 144, 143, 113, 181, 131, 131, 178, 121, 174, 165,
    111, 176, 168, 133, 199, 203, 139, 221, 255, 146, 210, 201, 187, 198, 2, 152, 231, 0, 134, 241,
    15, 166, 238, 41, 192, 234, 75, 183, 230, 83, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
const PILLOW_BICUBIC_7X5_NORM: &[f32] = &[
    -0.7882353,
    -0.62352943,
    -0.7490196,
    -0.6862745,
    -0.3882353,
    -0.46666667,
    -0.60784316,
    -0.2784314,
    -0.09803922,
    -0.45882353,
    -0.09019608,
    0.13725491,
    -0.22352941,
    0.011764706,
    0.5058824,
    -0.15294118,
    0.14509805,
    0.8509804,
    -0.15294118,
    0.52156866,
    0.003921569,
    -0.5764706,
    -0.5686275,
    -0.5921569,
    -0.52156866,
    -0.34117648,
    -0.1764706,
    -0.35686275,
    -0.20784314,
    0.12941177,
    -0.3882353,
    0.06666667,
    0.2627451,
    -0.27058825,
    0.2627451,
    0.62352943,
    -0.09803922,
    0.4117647,
    0.3647059,
    0.02745098,
    0.5372549,
    -0.654902,
    -0.4509804,
    -0.44313726,
    -0.39607844,
    -0.30980393,
    -0.16078432,
    -0.06666667,
    -0.23921569,
    0.003921569,
    0.20784314,
    -0.11372549,
    0.043137256,
    0.46666667,
    -0.105882354,
    0.2627451,
    0.6784314,
    0.043137256,
    0.5294118,
    -0.19215687,
    0.18431373,
    0.6627451,
    -0.81960785,
    -0.43529412,
    -0.23137255,
    -0.31764707,
    -0.18431373,
    -0.13725491,
    0.06666667,
    -0.105882354,
    0.16862746,
    0.3254902,
    -0.05882353,
    0.3254902,
    0.49803922,
    0.13725491,
    0.3882353,
    0.5137255,
    0.105882354,
    0.6627451,
    -0.5137255,
    0.27058825,
    0.84313726,
    -0.4117647,
    -0.09019608,
    -0.21568628,
    -0.09019608,
    -0.003921569,
    -0.105882354,
    0.21568628,
    -0.06666667,
    0.30980393,
    0.35686275,
    -0.019607844,
    0.5764706,
    0.70980394,
    0.19215687,
    0.6392157,
    0.08235294,
    0.20784314,
    0.79607844,
    -0.79607844,
    0.45882353,
    0.8509804,
    -0.34117648,
];

fn pillow_src() -> Vec<u8> {
    let (w, h) = (13u32, 9u32);
    let mut px = Vec::new();
    for y in 0..h {
        for x in 0..w {
            for c in 0..3u32 {
                let n = (x.wrapping_mul(73) ^ y.wrapping_mul(151) ^ (c + 3).wrapping_mul(29)) % 61;
                let v = (x * 255 / w) * (c + 1) / 3 + (y * 255 / h) / 3 + n;
                px.push((v % 256) as u8);
            }
        }
    }
    assert_eq!(
        px, PILLOW_SRC_13X9,
        "pattern differs from the reference input"
    );
    px
}

#[test]
fn resize_and_normalize_match_pillow_reference() {
    let src_px = pillow_src();
    let src = Rgb {
        w: 13,
        h: 9,
        px: &src_px,
    };
    let cases: [(ResizeAlgo, usize, usize, &[u8]); 4] = [
        (ResizeAlgo::Bicubic, 7, 5, PILLOW_BICUBIC_7X5),
        (ResizeAlgo::Bicubic, 20, 14, PILLOW_BICUBIC_20X14),
        (ResizeAlgo::Lanczos, 7, 5, PILLOW_LANCZOS_7X5),
        (ResizeAlgo::Lanczos, 20, 14, PILLOW_LANCZOS_20X14),
    ];
    for (algo, tw, th, want) in cases {
        let got = resize(src, tw, th, algo, Pad::None);
        assert_eq!(got.len(), want.len());
        assert!(got == want, "{algo:?} {tw}x{th} differs from Pillow");
    }
    // Fit-and-pad into 16x16: 13 -> 16, height ceil(9 * 16 / 13) = 12, centred at y = 2.
    for (algo, want) in [
        (ResizeAlgo::Bicubic, PILLOW_BICUBIC_PAD_16X16),
        (ResizeAlgo::Lanczos, PILLOW_LANCZOS_PAD_16X16),
    ] {
        let got = resize(src, 16, 16, algo, Pad::Ceil);
        assert!(
            got == want,
            "{algo:?} padded 16x16 differs from the reference"
        );
    }
    // Normalize the bicubic 7x5 output with SmolVLM's mean/std.
    let mut norm = Vec::new();
    normalize_into(PILLOW_BICUBIC_7X5, &[0.5; 3], &[0.5; 3], &mut norm);
    assert_eq!(norm.len(), PILLOW_BICUBIC_7X5_NORM.len());
    for (i, (a, b)) in norm.iter().zip(PILLOW_BICUBIC_7X5_NORM).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6,
            "normalized value {i}: {a} vs reference {b}"
        );
    }
}
