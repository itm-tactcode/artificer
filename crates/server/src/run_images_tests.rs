//! 0.2.0 Vision V6: `run --image`'s one-shot path on synthetic GGUFs (a tiny llama with
//! the SmolVLM image tokens and a tiny Idefics3 projector, as in `vision_tests.rs`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use artificer_core::ModelHandle;
use artificer_runtime::{BackendKind, Engine, EngineLoadOptions, GenerateConfig};
use gguf::synth::{SynthMmproj, SynthModel};
use gguf::GgufModel;

use super::*;

const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

fn synth_text_model(ctx: u64) -> SynthModel {
    let mut specials: Vec<String> = vec![
        "<|im_start|>".into(),
        "<|im_end|>".into(),
        "<fake_token_around_image>".into(),
        "<global-img>".into(),
        "<image>".into(),
        "\n\n".into(),
    ];
    for y in 1..=4 {
        for x in 1..=4 {
            specials.push(format!("<row_{y}_col_{x}>"));
        }
    }
    SynthModel {
        context_length: ctx,
        chat_template: Some(CHATML.into()),
        special_tokens: specials,
        byte_fallback: true,
        vocab_size: 400,
        ..SynthModel::tiny()
    }
}

fn engine(ctx: u64) -> Engine {
    let handle = ModelHandle::from_gguf(
        GgufModel::from_bytes(synth_text_model(ctx).build().unwrap()).unwrap(),
    )
    .unwrap();
    let opts = EngineLoadOptions {
        auto_context: false,
        max_context: ctx as u32,
        backend: BackendKind::Cpu,
        ..EngineLoadOptions::default()
    };
    Engine::from_handle_with(handle, opts).unwrap()
}

/// A file under the system temp dir, removed on drop.
struct TempFile(PathBuf);

impl TempFile {
    fn new(tag: &str, bytes: &[u8]) -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "oneshot-v6-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(tag);
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        if let Some(dir) = self.0.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

fn smolvlm_mmproj() -> TempFile {
    TempFile::new("proj.gguf", &SynthMmproj::smolvlm_tiny().build().unwrap())
}

fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend((data.len() as u32).to_be_bytes());
    let mut body = kind.to_vec();
    body.extend_from_slice(data);
    out.extend_from_slice(&body);
    out.extend(crc32(&body).to_be_bytes());
}

/// A valid RGB PNG (stored deflate blocks); `idat` replaces the zlib stream.
fn png_with(w: u32, h: u32, idat: Option<Vec<u8>>) -> Vec<u8> {
    let mut raw = Vec::new();
    for y in 0..h {
        raw.push(0u8);
        for x in 0..w {
            raw.extend([(x * 7) as u8, (y * 5) as u8, ((x ^ y) * 3) as u8]);
        }
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (i, b) in blocks.iter().enumerate() {
        z.push(u8::from(i + 1 == blocks.len()));
        let n = b.len() as u16;
        z.extend(n.to_le_bytes());
        z.extend((!n).to_le_bytes());
        z.extend_from_slice(b);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + u32::from(x)) % 65_521;
        b = (b + a) % 65_521;
    }
    z.extend(((b << 16) | a).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend(w.to_be_bytes());
    ihdr.extend(h.to_be_bytes());
    ihdr.extend([8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &idat.unwrap_or(z));
    chunk(&mut out, b"IEND", &[]);
    out
}

fn png(w: u32, h: u32) -> Vec<u8> {
    png_with(w, h, None)
}

fn cfg() -> GenerateConfig {
    GenerateConfig {
        max_tokens: 2,
        ..Default::default()
    }
}

fn run(
    e: &mut Engine,
    mmproj: &std::path::Path,
    limits: VisionLimits,
    images: Vec<Vec<u8>>,
) -> Result<GenerateOutput> {
    generate_once_with_images(
        e,
        mmproj,
        limits,
        "what is this?",
        images,
        &cfg(),
        |_| {},
        || false,
    )
}

fn err_text(r: Result<GenerateOutput>) -> String {
    match r {
        Ok(o) => panic!("expected an error, got {:?}", o.finish_reason),
        Err(e) => e.to_string(),
    }
}

#[test]
fn one_image_generates_and_counts_its_positions_in_the_prompt() {
    let mut e = engine(1024);
    let mm = smolvlm_mmproj();
    let text_only = artificer_core::render_chat_prompt(
        &e.model().tokenizer,
        &[crate::prompt::user_message("what is this?")],
        true,
    )
    .unwrap()
    .encode(&e.model().tokenizer, true)
    .unwrap()
    .len();
    let out = run(&mut e, &mm.0, VisionLimits::default(), vec![png(64, 48)]).unwrap();
    assert!(
        out.prompt_tokens.len() > text_only,
        "image positions are part of the prompt: {} vs {text_only}",
        out.prompt_tokens.len()
    );
    assert!(out.completion_tokens.len() <= 2);
}

#[test]
fn too_many_images_are_refused_before_the_projector_is_read() {
    let mut e = engine(1024);
    let missing = std::path::Path::new("/no/such/dir/proj.gguf");
    let err = err_text(run(
        &mut e,
        missing,
        VisionLimits::default(),
        vec![png(8, 8); 5],
    ));
    assert!(err.contains("5 images given; the limit is 4"), "{err}");
    let limits = VisionLimits {
        max_images: 2,
        ..VisionLimits::default()
    };
    let err = err_text(run(&mut e, missing, limits, vec![png(8, 8); 3]));
    assert!(err.contains("the limit is 2 (--image-max-count)"), "{err}");
}

#[test]
fn an_oversize_or_empty_image_is_refused_before_the_projector_is_read() {
    let mut e = engine(1024);
    let missing = std::path::Path::new("/no/such/dir/proj.gguf");
    let limits = VisionLimits {
        max_image_bytes: 100,
        ..VisionLimits::default()
    };
    let big = png(32, 32);
    let err = err_text(run(&mut e, missing, limits, vec![png(1, 1), big.clone()]));
    assert!(err.starts_with("image 2: "), "{err}");
    assert!(err.contains("over the limit of 100 bytes"), "{err}");
    let err = err_text(run(
        &mut e,
        missing,
        VisionLimits::default(),
        vec![Vec::new()],
    ));
    assert_eq!(err, "image 1: the file is empty");
}

#[test]
fn a_missing_or_bad_projector_names_no_path() {
    let mut e = engine(1024);
    let missing = std::path::Path::new("/no/such/dir/secret-proj.gguf");
    let err = err_text(run(
        &mut e,
        missing,
        VisionLimits::default(),
        vec![png(8, 8)],
    ));
    assert!(err.contains("--mmproj"), "{err}");
    assert!(
        !err.contains("/no/such") && !err.contains("secret-proj"),
        "{err}"
    );
    // A text model is not a projector.
    let not_proj = TempFile::new("text.gguf", &synth_text_model(256).build().unwrap());
    let err = err_text(run(
        &mut e,
        &not_proj.0,
        VisionLimits::default(),
        vec![png(8, 8)],
    ));
    assert!(err.contains("--mmproj"), "{err}");
    assert!(!err.contains(&*not_proj.0.to_string_lossy()), "{err}");
}

#[test]
fn a_projector_that_does_not_fit_the_model_is_refused() {
    let mut e = engine(1024);
    let gemma = TempFile::new("g.gguf", &SynthMmproj::gemma3_tiny().build().unwrap());
    let err = err_text(run(
        &mut e,
        &gemma.0,
        VisionLimits::default(),
        vec![png(8, 8)],
    ));
    assert!(err.starts_with("--mmproj: "), "{err}");
    assert!(!err.contains(&*gemma.0.to_string_lossy()), "{err}");
}

#[test]
fn non_images_and_undecodable_images_name_their_position_only() {
    let mut e = engine(1024);
    let mm = smolvlm_mmproj();
    let err = err_text(run(
        &mut e,
        &mm.0,
        VisionLimits::default(),
        vec![png(8, 8), b"just some text, not an image".to_vec()],
    ));
    assert!(err.starts_with("image 2: "), "{err}");
    assert!(!err.contains("just some text"), "no input echo: {err}");
    let broken = png_with(64, 64, Some(vec![0xFF; 64]));
    let err = err_text(run(&mut e, &mm.0, VisionLimits::default(), vec![broken]));
    assert!(err.starts_with("image 1: "), "{err}");
    assert!(!err.contains("iVBOR"), "no base64 in errors: {err}");
}

#[test]
fn image_limits_from_flags_apply_header_first() {
    let mut e = engine(1024);
    let mm = smolvlm_mmproj();
    let limits = VisionLimits {
        max_side: 32,
        ..VisionLimits::default()
    };
    let err = err_text(run(&mut e, &mm.0, limits, vec![png(64, 8)]));
    assert!(err.starts_with("image 1: "), "{err}");
}

#[test]
fn stop_while_reading_the_image_ends_with_no_reply() {
    let mut e = engine(1024);
    let mm = smolvlm_mmproj();
    let calls = AtomicUsize::new(0);
    let out = generate_once_with_images(
        &mut e,
        &mm.0,
        VisionLimits::default(),
        "hi",
        vec![png(128, 128)],
        &cfg(),
        |_| {},
        || calls.fetch_add(1, Ordering::SeqCst) >= 1,
    );
    match out {
        Ok(o) => {
            assert!(o.completion_tokens.is_empty());
            assert!(
                format!("{:?}", o.finish_reason).contains("ancel"),
                "{:?}",
                o.finish_reason
            );
        }
        Err(e) => panic!("Stop is not an error: {e}"),
    }
}

#[test]
fn error_numbers_are_one_based() {
    assert_eq!(
        image_error("messages[0].content[2]: image data is not valid base64"),
        "image 3: image data is not valid base64"
    );
    assert_eq!(
        image_error("image 0: is truncated"),
        "image 1: is truncated"
    );
    assert_eq!(image_error("request has 5 images"), "request has 5 images");
    assert_eq!(image_error("image x: y"), "image x: y");
}

#[test]
fn data_urls_are_strict_base64_and_label_jpeg_by_magic() {
    assert_eq!(data_url(b"Man"), "data:image/png;base64,TWFu");
    assert_eq!(data_url(b"Ma"), "data:image/png;base64,TWE=");
    assert_eq!(data_url(b"M"), "data:image/png;base64,TQ==");
    assert!(data_url(&[0xFF, 0xD8, 0xFF, 0xE0]).starts_with("data:image/jpeg;base64,"));
    let bytes: Vec<u8> = (0..=255u8).collect();
    let url = data_url(&bytes);
    let payload = url.split_once(',').unwrap().1;
    assert_eq!(vision::decode_base64(payload.as_bytes()).unwrap(), bytes);
}
