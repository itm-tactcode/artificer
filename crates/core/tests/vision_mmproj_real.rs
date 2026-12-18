//! The mmproj loader against the published SmolVLM-256M-Instruct files (ggml-org GGUF repo).
//! Skips cleanly unless `$ARTIFICER_TEST_MODELS` holds `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`
//! (and, for the text match, `SmolVLM-256M-Instruct-Q8_0.gguf`).

mod common;

use artificer_core::vision::{FfnLayout, Mmproj, MmprojError, ProjectorType};
use artificer_core::ModelConfig;

#[test]
fn smolvlm_256m_mmproj_loads_and_matches_its_text_model() {
    let Some(path) = common::test_model("mmproj-SmolVLM-256M-Instruct-Q8_0.gguf") else {
        return;
    };
    let mp = Mmproj::load(&path).unwrap();
    let h = mp.hparams();
    assert_eq!(h.projector, ProjectorType::Idefics3);
    assert_eq!((h.n_embd, h.n_ff, h.n_layer, h.n_head), (768, 3072, 12, 12));
    assert_eq!(h.projection_dim, 576);
    assert_eq!((h.image_size, h.patch_size, h.scale_factor), (512, 16, 4));
    assert_eq!(h.image_mean, [0.5; 3]);
    assert_eq!(h.image_std, [0.5; 3]);
    assert!(h.use_gelu);
    assert_eq!(mp.ffn_layout(), FfnLayout::LegacySwapped);
    let g = mp.geometry();
    assert_eq!((g.patches_per_tile, g.tokens_per_tile), (1024, 64));
    assert_eq!(mp.gguf().tensor_count(), 198);
    eprintln!("smolvlm mmproj: {mp:?}");

    if let Some(text_path) = common::test_model("SmolVLM-256M-Instruct-Q8_0.gguf") {
        let text = ModelConfig::from_gguf(&gguf::GgufModel::load(&text_path).unwrap()).unwrap();
        mp.validate_against_text_model(&text).unwrap();
    }
    let e = mp.validate_against_text(960, "llama").unwrap_err();
    assert!(matches!(
        e,
        MmprojError::EmbeddingWidthMismatch {
            mmproj: 576,
            text: 960
        }
    ));
    let shown = format!("{e} {e:?} {mp:?}");
    let dir = path.parent().unwrap().to_string_lossy().into_owned();
    assert!(
        !shown.contains(&dir) && !shown.contains("mmproj-SmolVLM"),
        "{shown}"
    );
}
