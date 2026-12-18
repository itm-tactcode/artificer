//! 0.2.0 Vision V6: `artificer run --mmproj PATH --image PATH` against the real binary,
//! on synthetic GGUFs (a tiny llama with the SmolVLM image tokens and a tiny Idefics3
//! projector, `gguf::synth`). Checks the flags, the refusals (missing, oversize, too
//! many, bad image, no or wrong projector) and that stderr never shows the projector or image
//! paths, image bytes or base64.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use gguf::synth::{SynthMmproj, SynthModel};

const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// A fresh directory under the system temp dir, removed on drop.
struct Dir(PathBuf);

impl Dir {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "run-image-v6-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn text_model() -> Vec<u8> {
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
        context_length: 1024,
        chat_template: Some(CHATML.into()),
        special_tokens: specials,
        byte_fallback: true,
        vocab_size: 400,
        ..SynthModel::tiny()
    }
    .build()
    .unwrap()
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

/// A valid RGB PNG with stored deflate blocks.
fn png(w: u32, h: u32) -> Vec<u8> {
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
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

struct Fixture {
    dir: Dir,
    model: PathBuf,
    mmproj: PathBuf,
}

impl Fixture {
    /// An image file in a directory of its own (the model's path is printed on load).
    fn img(&self, name: &str, bytes: &[u8]) -> PathBuf {
        std::fs::create_dir_all(self.dir.0.join("img-dir")).unwrap();
        self.dir.file(&format!("img-dir/{name}"), bytes)
    }
}

fn fixture() -> Fixture {
    let dir = Dir::new();
    let model = dir.file("tiny-text.gguf", &text_model());
    // A projector in a directory of its own, so its path is easy to look for in the output.
    std::fs::create_dir_all(dir.0.join("projector-dir")).unwrap();
    let mmproj = dir.file(
        "projector-dir/secret-proj.gguf",
        &SynthMmproj::smolvlm_tiny().build().unwrap(),
    );
    Fixture { dir, model, mmproj }
}

/// Runs `artificer run` (CPU, small context, two tokens); (success, stdout, stderr).
fn run(model: &Path, args: &[&str]) -> (bool, String, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_artificer"));
    cmd.arg("run")
        .arg(model)
        .args([
            "-p",
            "what is this?",
            "--max-tokens",
            "2",
            "--ctx",
            "1024",
            "--seed",
            "1",
        ])
        .args(args)
        .env_remove("ARTIFICER_BACKEND")
        .env("RUST_LOG", "info");
    let out = cmd.output().expect("run artificer");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// No projector/image path (or their directory), no PNG bytes or base64 in the output.
fn assert_no_leak(out: &str, paths: &[&Path]) {
    for p in paths {
        assert!(!out.contains(s(p)), "path leaked: {out}");
        if let Some(parent) = p.parent().and_then(|d| d.file_name()) {
            let parent = parent.to_string_lossy();
            assert!(!out.contains(&*parent), "directory leaked: {out}");
        }
    }
    assert!(
        !out.contains("secret-proj"),
        "projector file name leaked: {out}"
    );
    assert!(!out.contains("iVBORw0KGgo"), "base64 leaked: {out}");
    assert!(!out.contains("data:image"), "data URL leaked: {out}");
    assert!(!out.contains("IHDR"), "image bytes leaked: {out}");
}

#[test]
fn an_image_run_answers_and_shows_no_paths_or_image_data() {
    let f = fixture();
    let img = f.img("cat.png", &png(64, 48));
    let (ok, stdout, stderr) = run(&f.model, &["--mmproj", s(&f.mmproj), "--image", s(&img)]);
    assert!(ok, "{stderr}");
    assert!(stderr.contains("with 1 image"), "{stderr}");
    assert!(stderr.contains("vision projector ready"), "{stderr}");
    assert!(stderr.contains("generated "), "{stderr}");
    assert_no_leak(&stderr, &[&f.mmproj, &img]);
    assert_no_leak(&stdout, &[&f.mmproj, &img]);
}

#[test]
fn up_to_four_images_are_accepted_and_a_fifth_is_refused_before_loading() {
    let f = fixture();
    let imgs: Vec<PathBuf> = (0..5)
        .map(|k| f.img(&format!("i{k}.png"), &png(16, 16)))
        .collect();
    let mut four: Vec<&str> = vec!["--mmproj", s(&f.mmproj)];
    for p in &imgs[..4] {
        four.extend(["--image", s(p)]);
    }
    let (ok, _, stderr) = run(&f.model, &four);
    assert!(ok, "{stderr}");
    assert!(stderr.contains("with 4 images"), "{stderr}");

    let mut five = four.clone();
    five.extend(["--image", s(&imgs[4])]);
    // A model that does not exist: the count is refused before any load.
    let (ok, _, stderr) = run(Path::new("no-such-model.gguf"), &five);
    assert!(!ok);
    assert!(
        stderr.contains("5 --image files given; the limit is 4 (--image-max-count)"),
        "{stderr}"
    );
    assert!(!stderr.contains("loading"), "{stderr}");
    assert_no_leak(&stderr, &[&f.mmproj, &imgs[0]]);
}

#[test]
fn image_needs_mmproj_and_mmproj_needs_image() {
    let f = fixture();
    let img = f.img("cat.png", &png(8, 8));
    let (ok, _, stderr) = run(Path::new("no-such-model.gguf"), &["--image", s(&img)]);
    assert!(!ok);
    assert!(stderr.contains("--image needs --mmproj PATH"), "{stderr}");
    assert!(!stderr.contains("loading"), "{stderr}");

    let (ok, _, stderr) = run(Path::new("no-such-model.gguf"), &["--mmproj", s(&f.mmproj)]);
    assert!(!ok);
    assert!(
        stderr.contains("--mmproj on run is only used with --image"),
        "{stderr}"
    );
    assert_no_leak(&stderr, &[&f.mmproj]);

    let (ok, _, stderr) = run(
        Path::new("no-such-model.gguf"),
        &["--image-max-count", "2", "--image", s(&img)],
    );
    assert!(!ok);
    assert!(stderr.contains("--mmproj"), "{stderr}");

    let (ok, _, stderr) = run(
        Path::new("no-such-model.gguf"),
        &["--mmproj", s(&f.mmproj), "--image", s(&img), "--raw"],
    );
    assert!(!ok);
    assert!(
        stderr.contains("--raw cannot be combined with --image"),
        "{stderr}"
    );
}

#[test]
fn a_missing_or_oversize_image_names_its_position_and_file_name_only() {
    let f = fixture();
    let ok_img = f.img("fine.png", &png(8, 8));
    let missing = f.dir.0.join("photos").join("gone.png");
    let (ok, _, stderr) = run(
        Path::new("no-such-model.gguf"),
        &[
            "--mmproj",
            s(&f.mmproj),
            "--image",
            s(&ok_img),
            "--image",
            s(&missing),
        ],
    );
    assert!(!ok);
    assert!(
        stderr.contains("--image 2 (gone.png): file not found"),
        "{stderr}"
    );
    assert!(!stderr.contains("photos"), "{stderr}");
    assert_no_leak(&stderr, &[&f.mmproj, &missing]);

    let big = f.img("big.png", &png(64, 64));
    let (ok, _, stderr) = run(
        Path::new("no-such-model.gguf"),
        &[
            "--mmproj",
            s(&f.mmproj),
            "--image-max-bytes",
            "1024",
            "--image",
            s(&big),
        ],
    );
    assert!(!ok);
    assert!(stderr.contains("--image 1 (big.png): "), "{stderr}");
    assert!(
        stderr.contains("is over the limit of 1024 bytes (--image-max-bytes)"),
        "{stderr}"
    );

    let empty = f.img("empty.png", b"");
    let (ok, _, stderr) = run(
        Path::new("no-such-model.gguf"),
        &["--mmproj", s(&f.mmproj), "--image", s(&empty)],
    );
    assert!(!ok);
    assert!(
        stderr.contains("--image 1 (empty.png): the file is empty"),
        "{stderr}"
    );

    let (ok, _, stderr) = run(
        Path::new("no-such-model.gguf"),
        &["--mmproj", s(&f.mmproj), "--image", s(&f.dir.0)],
    );
    assert!(!ok);
    assert!(stderr.contains("not a file"), "{stderr}");
}

#[test]
fn a_file_that_is_not_an_image_is_refused_without_echo() {
    let f = fixture();
    let txt = f.img("notes.png", b"TOP-SECRET-NOTES not an image at all");
    let (ok, _, stderr) = run(&f.model, &["--mmproj", s(&f.mmproj), "--image", s(&txt)]);
    assert!(!ok);
    assert!(stderr.contains("image 1: "), "{stderr}");
    assert!(!stderr.contains("TOP-SECRET"), "{stderr}");
    assert_no_leak(&stderr, &[&f.mmproj, &txt]);
}

#[test]
fn an_image_over_the_side_limit_is_refused_from_its_header() {
    let f = fixture();
    let wide = f.img("wide.png", &png(80, 8));
    let (ok, _, stderr) = run(
        &f.model,
        &[
            "--mmproj",
            s(&f.mmproj),
            "--image-max-side",
            "64",
            "--image",
            s(&wide),
        ],
    );
    assert!(!ok);
    assert!(stderr.contains("image 1: "), "{stderr}");
    assert_no_leak(&stderr, &[&f.mmproj, &wide]);
}

#[test]
fn a_missing_wrong_or_mismatched_projector_names_no_path() {
    let f = fixture();
    let img = f.img("cat.png", &png(8, 8));
    let gone = f
        .dir
        .0
        .join("projector-dir")
        .join("secret-proj-missing.gguf");
    let (ok, _, stderr) = run(&f.model, &["--mmproj", s(&gone), "--image", s(&img)]);
    assert!(!ok);
    assert!(
        stderr.contains("cannot load the vision projector (--mmproj)"),
        "{stderr}"
    );
    assert_no_leak(&stderr, &[&gone, &img]);

    // The text model is not a projector (a model without vision for this run).
    let (ok, _, stderr) = run(&f.model, &["--mmproj", s(&f.model), "--image", s(&img)]);
    assert!(!ok);
    assert!(stderr.contains("--mmproj"), "{stderr}");
    let last = stderr.lines().last().unwrap_or_default();
    assert!(
        last.starts_with("error: ") && last.contains("--mmproj"),
        "{stderr}"
    );
    assert!(
        !last.contains(s(&f.model)),
        "the error line names no path: {stderr}"
    );

    // A projector this model cannot use (Gemma 3 here; only Idefics3/SmolVLM is wired).
    let gemma = f.dir.file(
        "projector-dir/secret-proj-gemma.gguf",
        &SynthMmproj::gemma3_tiny().build().unwrap(),
    );
    let (ok, _, stderr) = run(&f.model, &["--mmproj", s(&gemma), "--image", s(&img)]);
    assert!(!ok);
    assert!(stderr.contains("--mmproj: "), "{stderr}");
    assert_no_leak(&stderr, &[&gemma, &img]);
}

#[test]
fn run_help_lists_the_image_flags() {
    let out = Command::new(env!("CARGO_BIN_EXE_artificer"))
        .args(["run", "--help"])
        .output()
        .unwrap();
    let help = String::from_utf8_lossy(&out.stdout);
    for flag in [
        "--image <PATH>",
        "--mmproj <PATH>",
        "--image-max-count <N>",
        "--image-max-bytes <BYTES>",
    ] {
        assert!(help.contains(flag), "{flag}: {help}");
    }
    assert!(help.contains("never picked up"), "{help}");
}
