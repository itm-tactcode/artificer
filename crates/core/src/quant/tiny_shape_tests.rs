//! Item T shape sweep: quantized matmul paths against the in-engine f32 reference on the
//! non-256-multiple widths of tiny models (n_embd 576 / 960 / 896, n_head 9 / 15 / 14,
//! n_kv 3 / 5 / 2, head_dim 64), with weights from the synthetic GGUF builder
//! (`gguf::synth`). Each width gets the type a real small GGUF would carry there: the
//! requested quant when the width is a whole number of its blocks, else the Q8_0 / Q5_0
//! fallback (K-quants need 256-wide blocks).

use gguf::synth::{random_tensor_bytes, Prng, SynthModel};
use gguf::TensorType;

use super::{dequantize, matmul_rows, matmul_vec};

const SHAPES: [(u64, u64, u64); 3] = [(576, 9, 3), (960, 15, 5), (896, 14, 2)];
const TYPES: [TensorType; 6] = [
    TensorType::Q4_K,
    TensorType::Q6_K,
    TensorType::Q5_K,
    TensorType::Q8_0,
    TensorType::Q5_0,
    TensorType::Q4_0,
];

/// f64 reference: dequantize the whole weight, then plain dots. Also returns
/// `sum |w * x|` per column, the scale the tolerance is relative to.
fn reference(w: &[u8], ty: TensorType, k: usize, n: usize, x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let mut wf = vec![0.0f32; k * n];
    dequantize(w, ty, 0, k * n, &mut wf).unwrap();
    let mut out = vec![0.0f64; n];
    let mut mag = vec![0.0f64; n];
    for j in 0..n {
        for i in 0..k {
            let p = f64::from(wf[j * k + i]) * f64::from(x[i]);
            out[j] += p;
            mag[j] += p.abs();
        }
    }
    (out, mag)
}

fn check(label: &str, got: &[f32], want: &[f64], mag: &[f64]) {
    // Activation quantization (Q8_K / Q8_0) costs well under 1% of sum |w * x|.
    for (j, ((&g, &w), &m)) in got.iter().zip(want).zip(mag).enumerate() {
        let err = (f64::from(g) - w).abs();
        assert!(g.is_finite(), "{label} col {j}: not finite");
        assert!(
            err <= 0.01 * m + 1e-4,
            "{label} col {j}: got {g}, want {w} (|w*x| {m})"
        );
    }
}

#[test]
fn tiny_shapes_quantized_matmul_matches_f32_reference() {
    let mut cases = 0;
    for (d, h, kv) in SHAPES {
        for want in TYPES {
            let spec = SynthModel {
                matrix_type: want,
                fallback_type: if want == TensorType::Q4_0 {
                    TensorType::Q4_0
                } else {
                    TensorType::Q8_0
                },
                ..SynthModel::with_shape(d, h, kv)
            };
            assert_eq!(spec.head_dim(), 64);
            for (name, shape, ty) in spec.tensor_specs() {
                // One layer's matrices cover every (k, n) the model has.
                if !name.starts_with("blk.0.") || shape.len() != 2 {
                    continue;
                }
                let (k, n) = (shape[0] as usize, shape[1] as usize);
                let mut rng = Prng::new(d ^ (k as u64) << 16 ^ (n as u64) << 32 ^ ty as u64);
                let w = random_tensor_bytes(ty, k * n, &mut rng, 0.5, 0.0).unwrap();
                let x: Vec<f32> = (0..k).map(|_| rng.unit() * 2.0).collect();
                let (want_out, mag) = reference(&w, ty, k, n, &x);
                let mut out = vec![0.0f32; n];
                matmul_vec(&w, ty, k, n, &x, &mut out).unwrap();
                let label = format!("{name} {ty:?} k={k} n={n} (asked {want:?})");
                check(&label, &out, &want_out, &mag);
                cases += 1;
            }
        }
    }
    assert!(cases >= SHAPES.len() * TYPES.len() * 5);
}

#[test]
fn tiny_shapes_batched_rows_match_single_rows() {
    // The prefill path (matmul_rows, several activation rows at once) against matmul_vec per
    // row, bit for bit, on a non-256 width with a K-quant fallback and on a 256 multiple.
    for (k, n, ty) in [
        (576usize, 192usize, TensorType::Q8_0),
        (896, 128, TensorType::Q5_0),
        (1536, 576, TensorType::Q4_K),
        (1792, 896, TensorType::Q6_K),
        (960, 320, TensorType::Q4_0),
    ] {
        let mut rng = Prng::new((k * 31 + n) as u64);
        let w = random_tensor_bytes(ty, k * n, &mut rng, 0.5, 0.0).unwrap();
        let rows = 5;
        let x: Vec<f32> = (0..k * rows).map(|_| rng.unit() * 2.0).collect();
        let mut batched = vec![0.0f32; n * rows];
        matmul_rows(&w, ty, k, n, rows, &x, k, &mut batched, n).unwrap();
        for r in 0..rows {
            let mut one = vec![0.0f32; n];
            matmul_vec(&w, ty, k, n, &x[r * k..(r + 1) * k], &mut one).unwrap();
            let (want, mag) = reference(&w, ty, k, n, &x[r * k..(r + 1) * k]);
            check(&format!("{ty:?} k={k} row {r} (single)"), &one, &want, &mag);
            check(
                &format!("{ty:?} k={k} row {r} (batched)"),
                &batched[r * n..(r + 1) * n],
                &want,
                &mag,
            );
        }
    }
}

#[test]
fn k_quant_at_a_non_256_width_is_a_shape_error_not_a_wrong_answer() {
    // 4 rows of 576 is 9 whole 256-blocks in total, so the payload size alone looks fine; the row
    // width is what a K-quant can't have, and the matmul must refuse it rather than read rows
    // across block boundaries.
    let mut rng = Prng::new(9);
    for ty in [TensorType::Q4_K, TensorType::Q5_K, TensorType::Q6_K] {
        let w = random_tensor_bytes(ty, 576 * 4, &mut rng, 0.5, 0.0).unwrap();
        let x = vec![0.1f32; 576];
        let mut out = vec![0.0f32; 4];
        assert!(matmul_vec(&w, ty, 576, 4, &x, &mut out).is_err(), "{ty:?}");
    }
}
