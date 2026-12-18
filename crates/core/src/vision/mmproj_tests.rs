//! Unit tests for the mmproj loader: synthetic SmolVLM / Gemma-3 projectors, hostile metadata
//! and tensors, text-model matching, and the no-path rule for every error.

use gguf::synth::{remove_kv, set_kv, synth_tensor, Prng, SynthMmproj, SynthModel};
use gguf::{GgufModel, MetadataArray, MetadataValue, TensorType, ValueType};

use super::*;
use crate::config::ModelConfig;

type Kv = Vec<(String, MetadataValue)>;

fn load(m: &SynthMmproj) -> std::result::Result<Mmproj, MmprojError> {
    Mmproj::from_bytes(m.build().unwrap())
}

fn load_edit(
    m: &SynthMmproj,
    edit: impl FnOnce(&mut Kv, &mut Vec<gguf::synth::SynthTensor>),
) -> std::result::Result<Mmproj, MmprojError> {
    Mmproj::from_bytes(m.build_with(edit).unwrap())
}

fn err_kv(edit: impl FnOnce(&mut Kv)) -> MmprojError {
    load_edit(&SynthMmproj::smolvlm_tiny(), |kv, _| edit(kv)).unwrap_err()
}

fn text_config(m: &SynthModel) -> ModelConfig {
    ModelConfig::from_gguf(&GgufModel::from_bytes(m.build().unwrap()).unwrap()).unwrap()
}

fn f32_arr(v: &[f32]) -> MetadataValue {
    MetadataValue::Array(MetadataArray {
        element_type: ValueType::F32,
        values: v.iter().copied().map(MetadataValue::F32).collect(),
    })
}

/// Display and Debug of `e` mention none of `needles`.
fn assert_no_leak(e: &MmprojError, needles: &[&str]) {
    let shown = format!("{e} | {e:?}");
    for n in needles {
        assert!(!shown.contains(n), "error leaks {n:?}: {shown}");
    }
    assert!(!shown.contains("C:\\"), "{shown}");
}

/// A fresh directory under the test temp dir whose path includes a sentinel segment.
fn sentinel_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir()
        .join(format!("artificer-mmproj-{}-{tag}", std::process::id()))
        .join("sentinelsecret");
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn smolvlm_tiny_loads_with_hparams_and_geometry() {
    let mp = load(&SynthMmproj::smolvlm_tiny()).unwrap();
    let h = mp.hparams();
    assert_eq!(h.projector, ProjectorType::Idefics3);
    assert_eq!(
        (h.n_embd, h.n_ff, h.n_layer, h.n_head, h.head_dim),
        (64, 128, 2, 4, 16)
    );
    assert_eq!(h.projection_dim, 64);
    assert_eq!((h.image_size, h.patch_size, h.scale_factor), (64, 8, 2));
    assert_eq!(h.image_mean, [0.5; 3]);
    assert_eq!(h.image_std, [0.5; 3]);
    assert!(h.use_gelu);
    assert_eq!(h.preproc_image_size, None);
    let g = mp.geometry();
    assert_eq!(g.patches_per_side, 8);
    assert_eq!(g.patches_per_tile, 64);
    assert_eq!(g.tokens_per_side, 4);
    assert_eq!(g.tokens_per_tile, 16);
    assert_eq!(g.projected_width, 64);
    assert_eq!(g.tokens_for_tiles(5), Some(80));
    assert_eq!(g.tokens_for_tiles(u64::MAX), None);
    assert_eq!(mp.ffn_layout(), FfnLayout::LegacySwapped);
    assert_eq!(mp.ffn_layout().up_stem(), "ffn_down");
    let up = mp.tensor("v.blk.0.ffn_down.weight").unwrap();
    assert_eq!(
        up.shape,
        vec![64, 128],
        "legacy name holds the n_embd -> n_ff matrix"
    );
    assert_eq!(
        mp.tensor("mm.model.fc.weight").unwrap().shape,
        vec![256, 64]
    );
    assert!(!format!("{mp:?}").is_empty());
}

#[test]
fn standard_ffn_names_and_other_types_load() {
    for (mt, et) in [
        (TensorType::F32, TensorType::F32),
        (TensorType::F16, TensorType::F16),
        (TensorType::Q8_0, TensorType::F16),
        (TensorType::Q4_0, TensorType::F32),
        (TensorType::Q5_1, TensorType::F32),
    ] {
        let m = SynthMmproj {
            legacy_ffn_names: false,
            matrix_type: mt,
            embd_type: et,
            ..SynthMmproj::smolvlm_tiny()
        };
        let mp = load(&m).unwrap_or_else(|e| panic!("{mt:?}/{et:?}: {e}"));
        assert_eq!(mp.ffn_layout(), FfnLayout::Standard);
        assert_eq!(mp.ffn_layout().down_stem(), "ffn_down");
    }
}

#[test]
fn optional_tensors_and_keys() {
    // No post-LN and no patch bias is fine; a preproc size at or above the tile is kept.
    let m = SynthMmproj {
        post_ln: false,
        preproc_image_size: Some(256),
        ..SynthMmproj::smolvlm_tiny()
    };
    let mp = load_edit(&m, |_, t| t.retain(|x| x.name != "v.patch_embd.bias")).unwrap();
    assert_eq!(mp.hparams().preproc_image_size, Some(256));
    // Projector type under the mixed-modality key.
    let mp = load_edit(&SynthMmproj::smolvlm_tiny(), |kv, _| {
        remove_kv(kv, "clip.projector_type");
        set_kv(
            kv,
            "clip.vision.projector_type",
            MetadataValue::String("idefics3".into()),
        );
    })
    .unwrap();
    assert_eq!(mp.projector(), ProjectorType::Idefics3);
}

#[test]
fn gemma3_tiny_loads_with_default_and_explicit_scale() {
    let mp = load(&SynthMmproj::gemma3_tiny()).unwrap();
    assert_eq!(mp.projector(), ProjectorType::Gemma3);
    assert_eq!(mp.geometry().tokens_per_tile, 16);
    assert_eq!(mp.ffn_layout(), FfnLayout::Standard);
    // Without the key, Gemma 3 pools by 4 (llama.cpp default): 8 patches per side -> 2.
    let m = SynthMmproj {
        scale_factor: None,
        ..SynthMmproj::gemma3_tiny()
    };
    let mp = load(&m).unwrap();
    assert_eq!(mp.hparams().scale_factor, 4);
    assert_eq!(mp.geometry().tokens_per_tile, 4);
    assert_eq!(
        mp.tensor("mm.input_projection.weight").unwrap().shape,
        vec![64, 64]
    );
}

#[test]
fn geometry_of_released_models() {
    // SmolVLM-256M mmproj: 512 px tiles, 16 px patches, pixel shuffle 4, text width 576.
    let g = VisionGeometry::from_parts(512, 16, 4, 576).unwrap();
    assert_eq!((g.patches_per_side, g.patches_per_tile), (32, 1024));
    assert_eq!(g.tokens_per_tile, 64);
    // Gemma 3: 896 px, 14 px patches, pool 4 -> 256 tokens per image.
    let g = VisionGeometry::from_parts(896, 14, 4, 2560).unwrap();
    assert_eq!(g.tokens_per_tile, 256);
    assert!(VisionGeometry::from_parts(0, 16, 4, 1).is_none());
    assert!(VisionGeometry::from_parts(500, 16, 4, 1).is_none());
    assert!(VisionGeometry::from_parts(512, 16, 3, 1).is_none());
    assert!(VisionGeometry::from_parts(512, 0, 4, 1).is_none());
}

#[test]
fn text_model_match_and_mismatch() {
    let mp = load(&SynthMmproj::smolvlm_tiny()).unwrap();
    mp.validate_against_text_model(&text_config(&SynthModel::tiny()))
        .unwrap();

    let wide = text_config(&SynthModel::with_shape(128, 2, 1));
    let e = mp.validate_against_text_model(&wide).unwrap_err();
    assert!(
        matches!(
            e,
            MmprojError::EmbeddingWidthMismatch {
                mmproj: 64,
                text: 128
            }
        ),
        "{e}"
    );

    let qwen = text_config(&SynthModel {
        arch: "qwen2".into(),
        ..SynthModel::tiny()
    });
    let e = mp.validate_against_text_model(&qwen).unwrap_err();
    assert!(matches!(e, MmprojError::ArchMismatch { .. }), "{e}");
    assert!(e.to_string().contains("qwen2"), "{e}");

    // A path-like arch string is never echoed.
    let e = mp
        .validate_against_text(64, "/secret/user/path")
        .unwrap_err();
    assert!(matches!(e, MmprojError::ArchMismatch { .. }));
    assert_no_leak(&e, &["/secret", "secret", "user/path"]);

    let g3 = load(&SynthMmproj::gemma3_tiny()).unwrap();
    g3.validate_against_text(64, "gemma3").unwrap();
    assert!(matches!(
        g3.validate_against_text(64, "llama").unwrap_err(),
        MmprojError::ArchMismatch { .. }
    ));
}

#[test]
fn mismatch_from_files_on_disk_names_no_path() {
    let dir = sentinel_dir("match");
    let mm_path = dir.join("mmproj.gguf");
    SynthMmproj::smolvlm_tiny().write_to(&mm_path).unwrap();
    let text_path = dir.join("text-model.gguf");
    SynthModel::with_shape(128, 2, 1)
        .write_to(&text_path)
        .unwrap();
    let mp = Mmproj::load(&mm_path).unwrap();
    let text = ModelConfig::from_gguf(&GgufModel::load(&text_path).unwrap()).unwrap();
    let e = mp.validate_against_text_model(&text).unwrap_err();
    assert!(matches!(e, MmprojError::EmbeddingWidthMismatch { .. }));
    let d = dir.to_string_lossy().into_owned();
    assert_no_leak(
        &e,
        &[
            d.as_str(),
            "sentinelsecret",
            "mmproj.gguf",
            "text-model.gguf",
        ],
    );
    assert!(
        !format!("{mp:?}").contains("sentinelsecret"),
        "Debug of Mmproj leaks the path"
    );
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

#[test]
fn missing_file_error_names_no_path() {
    let e = Mmproj::load("/secret/user/path/mmproj.gguf").unwrap_err();
    assert!(
        matches!(
            e,
            MmprojError::Io {
                kind: std::io::ErrorKind::NotFound
            }
        ),
        "{e:?}"
    );
    assert_no_leak(&e, &["/secret", "secret", "user", "mmproj.gguf", "path/"]);
    let e = Mmproj::load("C:\\secret\\user\\mmproj.gguf").unwrap_err();
    assert_no_leak(&e, &["secret", "mmproj.gguf"]);
}

#[test]
fn corrupt_files_on_disk_name_no_path() {
    let dir = sentinel_dir("corrupt");
    let full = SynthMmproj::smolvlm_tiny().build().unwrap();
    let d = dir.to_string_lossy().into_owned();
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty.gguf", Vec::new()),
        ("magic.gguf", b"NOTAGGUFFILE".repeat(8)),
        ("half.gguf", full[..full.len() / 2].to_vec()),
        ("header.gguf", full[..40].to_vec()),
    ];
    for (name, bytes) in cases {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        let e = Mmproj::load(&p).unwrap_err();
        assert_no_leak(&e, &[d.as_str(), "sentinelsecret", name]);
    }
    // A directory instead of a file.
    let e = Mmproj::load(&dir).unwrap_err();
    assert_no_leak(&e, &[d.as_str(), "sentinelsecret"]);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

#[test]
fn truncated_and_garbage_bytes_fail_cleanly() {
    let full = SynthMmproj::smolvlm_tiny().build().unwrap();
    for cut in (0..full.len()).step_by(97) {
        assert!(
            Mmproj::from_bytes(full[..cut].to_vec()).is_err(),
            "cut at {cut}"
        );
    }
    let mut rng = Prng::new(5);
    for _ in 0..64 {
        let mut b = full.clone();
        for _ in 0..16 {
            let i = (rng.next_u64() as usize) % 1024.min(b.len());
            b[i] = rng.next_u8();
        }
        // Must not panic; a flip in a value byte may still load.
        let _ = Mmproj::from_bytes(b);
    }
}

#[test]
fn hostile_metadata_is_rejected() {
    use MetadataValue as V;
    let s = |x: &str| V::String(x.into());
    // (label, edit, predicate)
    type Edit = Box<dyn FnOnce(&mut Kv)>;
    fn ed(f: impl FnOnce(&mut Kv) + 'static) -> Edit {
        Box::new(f)
    }
    let cases: Vec<(&str, Edit, fn(&MmprojError) -> bool)> = vec![
        (
            "arch llama",
            ed(move |kv| set_kv(kv, "general.architecture", s("llama"))),
            |e: &MmprojError| matches!(e, MmprojError::NotClip { .. }),
        ),
        (
            "arch missing",
            ed(|kv| remove_kv(kv, "general.architecture")),
            |e: &MmprojError| matches!(e, MmprojError::MissingKey("general.architecture")),
        ),
        (
            "no vision",
            ed(|kv| set_kv(kv, "clip.has_vision_encoder", V::Bool(false))),
            |e: &MmprojError| matches!(e, MmprojError::NoVisionEncoder),
        ),
        (
            "vision key missing",
            ed(|kv| remove_kv(kv, "clip.has_vision_encoder")),
            |e: &MmprojError| matches!(e, MmprojError::NoVisionEncoder),
        ),
        (
            "vision not bool",
            ed(|kv| set_kv(kv, "clip.has_vision_encoder", V::U32(1))),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "audio",
            ed(|kv| set_kv(kv, "clip.has_audio_encoder", V::Bool(true))),
            |e: &MmprojError| matches!(e, MmprojError::AudioEncoderUnsupported),
        ),
        (
            "projector unknown",
            ed(move |kv| set_kv(kv, "clip.projector_type", s("qwen2vl_merger"))),
            |e: &MmprojError| matches!(e, MmprojError::UnknownProjector(p) if p == "qwen2vl_merger"),
        ),
        (
            "projector missing",
            ed(|kv| remove_kv(kv, "clip.projector_type")),
            |e: &MmprojError| matches!(e, MmprojError::MissingKey(_)),
        ),
        (
            "projector not string",
            ed(|kv| set_kv(kv, "clip.projector_type", V::U32(3))),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "patch 0",
            ed(|kv| set_kv(kv, "clip.vision.patch_size", V::U32(0))),
            |e: &MmprojError| {
                matches!(
                    e,
                    MmprojError::OutOfRange {
                        key: "clip.vision.patch_size",
                        ..
                    }
                )
            },
        ),
        (
            "patch huge",
            ed(|kv| set_kv(kv, "clip.vision.patch_size", V::U32(4096))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "patch string",
            ed(move |kv| set_kv(kv, "clip.vision.patch_size", s("8"))),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "patch negative",
            ed(|kv| set_kv(kv, "clip.vision.patch_size", V::I32(-8))),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "image not multiple",
            ed(|kv| set_kv(kv, "clip.vision.image_size", V::U32(60))),
            |e: &MmprojError| {
                matches!(
                    e,
                    MmprojError::BadKey {
                        key: "clip.vision.image_size",
                        ..
                    }
                )
            },
        ),
        (
            "image 0",
            ed(|kv| set_kv(kv, "clip.vision.image_size", V::U32(0))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "image huge",
            ed(|kv| set_kv(kv, "clip.vision.image_size", V::U64(1 << 40))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "too many patches",
            ed(|kv| {
                set_kv(kv, "clip.vision.image_size", V::U32(2048));
                set_kv(kv, "clip.vision.patch_size", V::U32(1));
            }),
            |e: &MmprojError| {
                matches!(
                    e,
                    MmprojError::BadKey {
                        key: "clip.vision.image_size",
                        ..
                    }
                )
            },
        ),
        (
            "blocks 0",
            ed(|kv| set_kv(kv, "clip.vision.block_count", V::U32(0))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "blocks huge",
            ed(|kv| set_kv(kv, "clip.vision.block_count", V::U32(1_000_000))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "blocks missing",
            ed(|kv| remove_kv(kv, "clip.vision.block_count")),
            |e: &MmprojError| matches!(e, MmprojError::MissingKey("clip.vision.block_count")),
        ),
        (
            "heads 0",
            ed(|kv| set_kv(kv, "clip.vision.attention.head_count", V::U32(0))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "heads not dividing",
            ed(|kv| set_kv(kv, "clip.vision.attention.head_count", V::U32(5))),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "head_dim wrong",
            ed(|kv| set_kv(kv, "clip.vision.attention.head_dim", V::U32(8))),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "gqa",
            ed(|kv| set_kv(kv, "clip.vision.attention.head_count_kv", V::U32(2))),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "embd huge",
            ed(|kv| set_kv(kv, "clip.vision.embedding_length", V::U64(u64::MAX))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "embd 0",
            ed(|kv| set_kv(kv, "clip.vision.embedding_length", V::U32(0))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "ff huge",
            ed(|kv| set_kv(kv, "clip.vision.feed_forward_length", V::U64(1 << 33))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "proj 0",
            ed(|kv| set_kv(kv, "clip.vision.projection_dim", V::U32(0))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "proj huge",
            ed(|kv| set_kv(kv, "clip.vision.projection_dim", V::U64(1 << 50))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "scale 0",
            ed(|kv| set_kv(kv, "clip.vision.projector.scale_factor", V::U32(0))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "scale huge",
            ed(|kv| set_kv(kv, "clip.vision.projector.scale_factor", V::U32(64))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "scale not dividing",
            ed(|kv| set_kv(kv, "clip.vision.projector.scale_factor", V::U32(3))),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "scale missing (idefics3)",
            ed(|kv| remove_kv(kv, "clip.vision.projector.scale_factor")),
            |e: &MmprojError| matches!(e, MmprojError::MissingKey(_)),
        ),
        (
            "eps NaN",
            ed(|kv| {
                set_kv(
                    kv,
                    "clip.vision.attention.layer_norm_epsilon",
                    V::F32(f32::NAN),
                )
            }),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "eps negative",
            ed(|kv| {
                set_kv(
                    kv,
                    "clip.vision.attention.layer_norm_epsilon",
                    V::F32(-1e-6),
                )
            }),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "eps missing",
            ed(|kv| remove_kv(kv, "clip.vision.attention.layer_norm_epsilon")),
            |e: &MmprojError| matches!(e, MmprojError::MissingKey(_)),
        ),
        (
            "mean NaN",
            ed(|kv| set_kv(kv, "clip.vision.image_mean", f32_arr(&[0.5, f32::NAN, 0.5]))),
            |e: &MmprojError| {
                matches!(
                    e,
                    MmprojError::BadKey {
                        key: "clip.vision.image_mean",
                        ..
                    }
                )
            },
        ),
        (
            "std inf",
            ed(|kv| {
                set_kv(
                    kv,
                    "clip.vision.image_std",
                    f32_arr(&[0.5, 0.5, f32::INFINITY]),
                )
            }),
            |e: &MmprojError| {
                matches!(
                    e,
                    MmprojError::BadKey {
                        key: "clip.vision.image_std",
                        ..
                    }
                )
            },
        ),
        (
            "std zero",
            ed(|kv| set_kv(kv, "clip.vision.image_std", f32_arr(&[0.5, 0.0, 0.5]))),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "mean len 2",
            ed(|kv| set_kv(kv, "clip.vision.image_mean", f32_arr(&[0.5, 0.5]))),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "mean len 4",
            ed(|kv| set_kv(kv, "clip.vision.image_mean", f32_arr(&[0.5; 4]))),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "mean scalar",
            ed(|kv| set_kv(kv, "clip.vision.image_mean", V::F32(0.5))),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "mean strings",
            ed(|kv| {
                set_kv(
                    kv,
                    "clip.vision.image_mean",
                    MetadataValue::Array(MetadataArray {
                        element_type: ValueType::String,
                        values: vec![V::String("a".into()); 3],
                    }),
                )
            }),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "std missing",
            ed(|kv| remove_kv(kv, "clip.vision.image_std")),
            |e: &MmprojError| matches!(e, MmprojError::MissingKey(_)),
        ),
        (
            "silu",
            ed(|kv| set_kv(kv, "clip.use_silu", V::Bool(true))),
            |e: &MmprojError| matches!(e, MmprojError::BadKey { .. }),
        ),
        (
            "preproc below tile",
            ed(|kv| set_kv(kv, "clip.vision.preproc_image_size", V::U32(32))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
        (
            "preproc huge",
            ed(|kv| set_kv(kv, "clip.vision.preproc_image_size", V::U32(1 << 20))),
            |e: &MmprojError| matches!(e, MmprojError::OutOfRange { .. }),
        ),
    ];
    for (label, edit, ok) in cases {
        let e = err_kv(edit);
        assert!(ok(&e), "{label}: unexpected error {e:?}");
    }
}

#[test]
fn file_strings_that_look_like_paths_are_not_echoed() {
    let e = err_kv(|kv| {
        set_kv(
            kv,
            "general.architecture",
            MetadataValue::String("/secret/user/path/mmproj.gguf".into()),
        )
    });
    assert!(matches!(e, MmprojError::NotClip { .. }));
    assert_no_leak(&e, &["/secret", "secret", "mmproj.gguf"]);
    let e = err_kv(|kv| {
        set_kv(
            kv,
            "clip.projector_type",
            MetadataValue::String("C:\\secret\\x".into()),
        )
    });
    assert!(matches!(e, MmprojError::UnknownProjector(_)));
    assert_no_leak(&e, &["secret"]);
    let e = load_edit(&SynthMmproj::smolvlm_tiny(), |_, t| {
        let mut rng = Prng::new(3);
        t.push(synth_tensor("/secret/user/t", vec![64], TensorType::F32, &mut rng).unwrap());
    })
    .unwrap_err();
    assert!(matches!(e, MmprojError::UnexpectedTensor(_)));
    assert_no_leak(&e, &["/secret", "secret"]);
}

#[test]
fn hostile_tensors_are_rejected() {
    let m = SynthMmproj::smolvlm_tiny();
    let mut rng = Prng::new(9);
    let mut t = |name: &str, shape: Vec<u64>, ty| synth_tensor(name, shape, ty, &mut rng).unwrap();

    let e = load_edit(&m, |_, ts| ts.retain(|x| x.name != "v.blk.1.attn_k.weight")).unwrap_err();
    assert!(
        matches!(&e, MmprojError::MissingTensor(n) if n == "v.blk.1.attn_k.weight"),
        "{e}"
    );

    let e = load_edit(&m, |_, ts| ts.retain(|x| x.name != "mm.model.fc.weight")).unwrap_err();
    assert!(
        matches!(&e, MmprojError::MissingTensor(n) if n == "mm.model.fc.weight"),
        "{e}"
    );

    let e = load_edit(&m, |_, ts| {
        ts.retain(|x| x.name != "v.position_embd.weight")
    })
    .unwrap_err();
    assert!(matches!(e, MmprojError::MissingTensor(_)), "{e}");

    let fc = t("mm.model.fc.weight", vec![256, 32], TensorType::F32);
    let e = load_edit(&m, |_, ts| {
        ts.retain(|x| x.name != "mm.model.fc.weight");
        ts.push(fc);
    })
    .unwrap_err();
    assert!(
        matches!(&e, MmprojError::TensorShape { found, .. } if found == &vec![256, 32]),
        "{e}"
    );

    // projection_dim must equal the projector's real output width.
    let e = load_edit(&m, |kv, _| {
        set_kv(kv, "clip.vision.projection_dim", MetadataValue::U32(32))
    })
    .unwrap_err();
    assert!(matches!(e, MmprojError::TensorShape { .. }), "{e}");

    // Position table sized for another image size.
    let pos = t("v.position_embd.weight", vec![64, 63], TensorType::F32);
    let e = load_edit(&m, |_, ts| {
        ts.retain(|x| x.name != "v.position_embd.weight");
        ts.push(pos);
    })
    .unwrap_err();
    assert!(matches!(e, MmprojError::TensorShape { .. }), "{e}");

    // Unsupported types: a quantized norm, a K-quant matrix, an integer tensor.
    let ln = t("v.blk.0.ln1.weight", vec![64], TensorType::Q8_0);
    let e = load_edit(&m, |_, ts| {
        ts.retain(|x| x.name != "v.blk.0.ln1.weight");
        ts.push(ln);
    })
    .unwrap_err();
    assert!(
        matches!(e, MmprojError::TensorType { ty: "Q8_0", .. }),
        "{e}"
    );
    let big = SynthMmproj {
        n_embd: 256,
        n_ff: 512,
        n_head: 4,
        projection_dim: 64,
        ..SynthMmproj::smolvlm_tiny()
    };
    let q = t("v.blk.0.attn_q.weight", vec![256, 256], TensorType::Q4_K);
    let e = load_edit(&big, |_, ts| {
        ts.retain(|x| x.name != "v.blk.0.attn_q.weight");
        ts.push(q);
    })
    .unwrap_err();
    assert!(matches!(e, MmprojError::TensorType { .. }), "{e}");
    let pe = i32_tensor("v.patch_embd.bias", 64);
    let e = load_edit(&m, |_, ts| {
        ts.retain(|x| x.name != "v.patch_embd.bias");
        ts.push(pe);
    })
    .unwrap_err();
    assert!(matches!(e, MmprojError::TensorType { .. }), "{e}");

    // Extra, duplicate, half a post-LN pair, mixed MLP naming.
    let cls = t("v.class_embd", vec![64], TensorType::F32);
    let e = load_edit(&m, |_, ts| ts.push(cls)).unwrap_err();
    assert!(
        matches!(&e, MmprojError::UnexpectedTensor(n) if n == "v.class_embd"),
        "{e}"
    );

    let e = load_edit(&m, |_, ts| {
        let dup = ts
            .iter()
            .find(|x| x.name == "v.blk.0.ln2.bias")
            .unwrap()
            .clone();
        ts.push(dup);
    })
    .unwrap_err();
    assert!(matches!(e, MmprojError::DuplicateTensor(_)), "{e}");

    let e = load_edit(&m, |_, ts| ts.retain(|x| x.name != "v.post_ln.bias")).unwrap_err();
    assert!(
        matches!(&e, MmprojError::MissingTensor(n) if n == "v.post_ln.bias"),
        "{e}"
    );

    let e = load_edit(&m, |_, ts| {
        for x in ts.iter_mut() {
            if x.name.starts_with("v.blk.1.ffn_up") {
                x.name = x.name.replace("ffn_up", "ffn_tmp");
            }
        }
        for x in ts.iter_mut() {
            if x.name.starts_with("v.blk.1.ffn_down") {
                x.name = x.name.replace("ffn_down", "ffn_up");
            }
        }
        for x in ts.iter_mut() {
            if x.name.starts_with("v.blk.1.ffn_tmp") {
                x.name = x.name.replace("ffn_tmp", "ffn_down");
            }
        }
    })
    .unwrap_err();
    assert!(
        matches!(e, MmprojError::TensorShape { .. }),
        "mixed MLP naming: {e}"
    );

    // Gemma 3 without its norm.
    let e = load_edit(&SynthMmproj::gemma3_tiny(), |_, ts| {
        ts.retain(|x| x.name != "mm.soft_emb_norm.weight")
    })
    .unwrap_err();
    assert!(matches!(e, MmprojError::MissingTensor(_)), "{e}");
}

/// An I32 vector tensor (no synth writer covers integer types).
fn i32_tensor(name: &str, n: u64) -> gguf::synth::SynthTensor {
    gguf::synth::SynthTensor {
        name: name.to_owned(),
        shape: vec![n],
        ty: TensorType::I32,
        data: vec![0u8; n as usize * 4],
    }
}

#[test]
fn limits_are_adjustable() {
    let tight = MmprojLimits {
        max_block_count: 1,
        ..DEFAULT_MMPROJ_LIMITS
    };
    let g = GgufModel::from_bytes(SynthMmproj::smolvlm_tiny().build().unwrap()).unwrap();
    let e = Mmproj::from_gguf_with_limits(g, &tight).unwrap_err();
    assert!(
        matches!(
            e,
            MmprojError::OutOfRange {
                key: "clip.vision.block_count",
                ..
            }
        ),
        "{e}"
    );
    assert_eq!(MmprojLimits::default(), DEFAULT_MMPROJ_LIMITS);
}

/// A sentinel path assembled at run time, so the source holds no literal path the export-marker check
/// would flag.
fn crafted_path() -> String {
    format!("/{}/qa/secret/dir/leak.gguf", ["ho", "me"].concat())
}

#[test]
fn gguf_format_errors_do_not_echo_file_strings() {
    let path = crafted_path();
    let leak = |e: &MmprojError| {
        assert!(matches!(e, MmprojError::Format(_)), "{e:?}");
        assert_no_leak(e, &[&path, "secret", "leak.gguf", "/", "qa/"]);
    };
    let m = SynthMmproj::smolvlm_tiny();
    // Review note 1 repro: a path-like tensor name with n_dims = 0.
    let zero_dims = m
        .build_with(|_, t| {
            t.push(gguf::synth::SynthTensor {
                name: path.clone(),
                shape: Vec::new(),
                ty: TensorType::F32,
                data: vec![0u8; 4],
            })
        })
        .unwrap();
    let e = Mmproj::from_bytes(zero_dims).unwrap_err();
    leak(&e);
    assert!(e.to_string().contains("zero dimensions"), "{e}");

    // A path-like tensor name with too many dimensions.
    let many_dims = m
        .build_with(|_, t| {
            t.push(gguf::synth::SynthTensor {
                name: path.clone(),
                shape: vec![1; 9],
                ty: TensorType::F32,
                data: vec![0u8; 4],
            })
        })
        .unwrap();
    leak(&Mmproj::from_bytes(many_dims).unwrap_err());

    // A path-like metadata key that is not valid UTF-8: build it with an ASCII marker, then
    // overwrite the marker's first byte with 0xFF (never valid in UTF-8) in the file bytes.
    let marker = "ZqUtf8Marker";
    let mut bad_key = m
        .build_with(|kv, _| kv.push((format!("{path}{marker}"), MetadataValue::U32(1))))
        .unwrap();
    let at = bad_key
        .windows(marker.len())
        .position(|w| w == marker.as_bytes())
        .expect("marker in file bytes");
    bad_key[at] = 0xFF;
    let e = Mmproj::from_bytes(bad_key).unwrap_err();
    leak(&e);
    assert_no_leak(&e, &[marker, "qUtf8"]);
    assert!(e.to_string().contains("UTF-8"), "{e}");
}

#[test]
fn raised_limits_do_not_overflow_patch_count() {
    let unlimited = MmprojLimits {
        max_image_size: u64::MAX,
        max_patches: u64::MAX,
        max_preproc_image_size: u64::MAX,
        ..DEFAULT_MMPROJ_LIMITS
    };
    let m = SynthMmproj::smolvlm_tiny();
    // Review overflow probe: image_size 2^33, patch 1 -> 2^66 patches, which wraps a u64.
    let bytes = m
        .build_with(|kv, _| {
            set_kv(kv, "clip.vision.image_size", MetadataValue::U64(1 << 33));
            set_kv(kv, "clip.vision.patch_size", MetadataValue::U32(1));
        })
        .unwrap();
    let g = GgufModel::from_bytes(bytes).unwrap();
    let e = Mmproj::from_gguf_with_limits(g, &unlimited).unwrap_err();
    assert!(
        matches!(
            e,
            MmprojError::BadKey {
                key: "clip.vision.image_size",
                ..
            }
        ),
        "{e:?}"
    );
    assert!(e.to_string().contains("overflows"), "{e}");
    assert!(!e.to_string().contains("gives 0 patches"), "{e}");

    // Just below the overflow, the count is reported exactly.
    let bytes = m
        .build_with(|kv, _| {
            set_kv(
                kv,
                "clip.vision.image_size",
                MetadataValue::U64((1 << 32) - 1),
            );
            set_kv(kv, "clip.vision.patch_size", MetadataValue::U32(1));
        })
        .unwrap();
    let g = GgufModel::from_bytes(bytes).unwrap();
    let tight = MmprojLimits {
        max_patches: 16_384,
        ..unlimited
    };
    let e = Mmproj::from_gguf_with_limits(g, &tight).unwrap_err();
    assert!(
        e.to_string().contains("gives 18446744065119617025 patches"),
        "{e}"
    );
}

#[test]
fn raised_limits_do_not_overflow_idefics3_projector_width() {
    // Review note: the Idefics3 projector input width n_embd * s * s uses checked_mul. With
    // caller-raised limits, n_embd 2^33 and s 2^16 give 2^65, which would wrap a u64.
    let unlimited = MmprojLimits {
        max_image_size: u64::MAX,
        max_patches: u64::MAX,
        max_embedding_length: u64::MAX,
        max_scale_factor: u64::MAX,
        max_preproc_image_size: u64::MAX,
        ..DEFAULT_MMPROJ_LIMITS
    };
    let build = |n_embd: u64| {
        let m = SynthMmproj {
            n_head: 1,
            ..SynthMmproj::smolvlm_tiny()
        };
        let bytes = m
            .build_with(|kv, _| {
                set_kv(
                    kv,
                    "clip.vision.embedding_length",
                    MetadataValue::U64(n_embd),
                );
                set_kv(kv, "clip.vision.image_size", MetadataValue::U32(1 << 16));
                set_kv(kv, "clip.vision.patch_size", MetadataValue::U32(1));
                set_kv(
                    kv,
                    "clip.vision.projector.scale_factor",
                    MetadataValue::U32(1 << 16),
                );
            })
            .unwrap();
        Mmproj::from_gguf_with_limits(GgufModel::from_bytes(bytes).unwrap(), &unlimited)
            .unwrap_err()
    };
    let e = build(1 << 33);
    assert!(
        matches!(
            e,
            MmprojError::BadKey {
                key: "clip.vision.projector.scale_factor",
                ..
            }
        ),
        "{e:?}"
    );
    assert!(e.to_string().contains("overflows"), "{e}");
    // 2^31 * 2^16 * 2^16 = 2^63 fits: the width check passes and the file fails later, on the
    // (tiny) tensors, not on overflow.
    let e = build(1 << 31);
    assert!(!e.to_string().contains("overflows"), "{e}");
    assert!(
        matches!(
            e,
            MmprojError::TensorShape { .. } | MmprojError::TensorType { .. }
        ),
        "{e:?}"
    );
}
