//! 0.2.0 vision (V6): the image projector the user chose for the built-in runtime, and the
//! checks for the images the window sends.
//!
//! - The projector (an mmproj `.gguf`) is only ever the file the user picked with Projector:
//!   no file next to the model is looked for. Its path stays in this process (memory only, not
//!   saved); the window gets the file name. The built-in server reads it when it starts
//!   (`ServerConfig::mmproj_path`), and the server's own errors and logs name no path.
//! - Images reach the bridge as base64 `data:image/` URLs: from the picker (read here, file name
//!   only back to the window) or from a paste or drop (read by the window from the browser's File
//!   objects). They are checked for count, type and size before any request; the server then
//!   checks the pixels. Nothing here writes an image anywhere.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::Serialize;

/// Images per message: the server's default limit (scope Q4).
pub(crate) fn max_images() -> usize {
    artificer_server::VisionLimits::default().max_images
}

/// Bytes per image (before base64): the server's default limit (scope Q4).
pub(crate) fn max_image_bytes() -> usize {
    artificer_server::VisionLimits::default().max_image_bytes
}

static MMPROJ: Mutex<Option<PathBuf>> = Mutex::new(None);

#[cfg(test)]
pub(crate) static MMPROJ_TEST_LOCK: Mutex<()> = Mutex::new(());

/// The projector for the next built-in server start, if the user chose one.
pub(crate) fn mmproj_path() -> Option<PathBuf> {
    MMPROJ.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Keep `path` (already checked: absolute, an existing `.gguf`) as the projector; returns the
/// file name for the window.
pub(crate) fn set_mmproj(path: &str) -> Result<String, String> {
    let checked = crate::client_bridge::checked_weights_path(path.trim())?;
    let name = file_name(Path::new(&checked));
    *MMPROJ.lock().unwrap_or_else(|e| e.into_inner()) = Some(PathBuf::from(checked));
    Ok(name)
}

pub(crate) fn clear_mmproj() {
    *MMPROJ.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// One picked image for the window: its file name and either a data URL or a one-line error.
/// Never the path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PickedImage {
    pub name: String,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

pub(crate) const TYPE_ERROR: &str = "Only PNG or JPEG images can be attached.";
pub(crate) const READ_ERROR: &str = "This image could not be read.";

pub(crate) fn size_error() -> String {
    format!(
        "This image is over {} MiB.",
        max_image_bytes() / (1024 * 1024)
    )
}

pub(crate) fn count_error() -> String {
    format!("Only {} images can go with one message.", max_images())
}

/// The media type of an image by its magic bytes (PNG or JPEG only).
pub(crate) fn sniff(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else {
        None
    }
}

/// Read the picked files (in order): the first [`max_images`] are read, the rest get the
/// count error. Sizes are checked from metadata and again while reading.
pub(crate) fn read_picked(paths: impl IntoIterator<Item = PathBuf>) -> Vec<PickedImage> {
    paths
        .into_iter()
        .enumerate()
        .map(|(k, p)| {
            if k >= max_images() {
                PickedImage {
                    name: file_name(&p),
                    bytes: 0,
                    data_url: None,
                    error: Some(count_error()),
                }
            } else {
                read_image(&p, max_image_bytes())
            }
        })
        .collect()
}

pub(crate) fn read_image(path: &Path, max_bytes: usize) -> PickedImage {
    use std::io::Read;
    let name = file_name(path);
    let fail = |bytes: u64, error: String| PickedImage {
        name: name.clone(),
        bytes,
        data_url: None,
        error: Some(error),
    };
    let Ok(meta) = std::fs::metadata(path) else {
        return fail(0, READ_ERROR.into());
    };
    if !meta.is_file() {
        return fail(0, READ_ERROR.into());
    }
    if meta.len() > max_bytes as u64 {
        return fail(meta.len(), size_error());
    }
    let Ok(file) = std::fs::File::open(path) else {
        return fail(meta.len(), READ_ERROR.into());
    };
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    if file
        .take(max_bytes as u64 + 1)
        .read_to_end(&mut bytes)
        .is_err()
    {
        return fail(meta.len(), READ_ERROR.into());
    }
    if bytes.len() > max_bytes {
        return fail(bytes.len() as u64, size_error());
    }
    let Some(media) = sniff(&bytes) else {
        return fail(bytes.len() as u64, TYPE_ERROR.into());
    };
    PickedImage {
        name,
        bytes: bytes.len() as u64,
        data_url: Some(data_url(media, &bytes)),
        error: None,
    }
}

/// `data:<media>;base64,<standard base64>`.
pub(crate) fn data_url(media: &str, bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(bytes.len().div_ceil(3) * 4 + media.len() + 13);
    s.push_str("data:");
    s.push_str(media);
    s.push_str(";base64,");
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(c.get(1).copied().unwrap_or(0)) << 8)
            | u32::from(c.get(2).copied().unwrap_or(0));
        s.push(T[(n >> 18) as usize & 63] as char);
        s.push(T[(n >> 12) as usize & 63] as char);
        s.push(if c.len() > 1 {
            T[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        s.push(if c.len() > 2 {
            T[n as usize & 63] as char
        } else {
            '='
        });
    }
    s
}

/// Maximum length of the `data:...;base64` header before the comma.
const MAX_DATA_URL_HEADER: usize = 64;

/// The images of one send: 1 to [`max_images`] base64 `data:image/png`, `image/jpeg` or
/// `image/jpg` URLs with PNG/JPEG magic bytes, each at most [`max_image_bytes`] once decoded.
/// Errors are fixed text with the image's 0-based position (matching the server's `image k:`
/// errors); they never quote the data.
pub(crate) fn check_images(urls: &[String]) -> Result<(), String> {
    if urls.is_empty() {
        return Err("no image to send".into());
    }
    if urls.len() > max_images() {
        return Err(format!("{} images; {}", urls.len(), count_error()));
    }
    let max_url_len = max_image_bytes().div_ceil(3) * 4 + MAX_DATA_URL_HEADER;
    for (k, url) in urls.iter().enumerate() {
        artificer_client::check_image_data_url(url).map_err(|e| format!("image {k}: {e}"))?;
        let Some((header, payload)) = url.split_once(',') else {
            return Err(format!("image {k}: {READ_ERROR}"));
        };
        if header.len() > MAX_DATA_URL_HEADER {
            return Err(format!("image {k}: {READ_ERROR}"));
        }
        let lower = header.to_ascii_lowercase();
        if !(lower.starts_with("data:image/png;")
            || lower.starts_with("data:image/jpeg;")
            || lower.starts_with("data:image/jpg;"))
        {
            return Err(format!("image {k}: {TYPE_ERROR}"));
        }
        let decoded = payload.len() / 4 * 3;
        if url.len() > max_url_len || decoded > max_image_bytes() + 2 {
            return Err(format!("image {k}: {}", size_error()));
        }
        if !(payload.starts_with("iVBORw0KGgo") || payload.starts_with("/9j/")) {
            return Err(format!("image {k}: {TYPE_ERROR}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str, bytes: &[u8]) -> (PathBuf, PathBuf) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "desktop-v6-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        (dir, p)
    }

    const PNG_HEAD: &[u8] = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR";

    #[test]
    fn a_picked_png_comes_back_as_a_data_url_and_its_name_only() {
        let (dir, p) = temp("cat.png", PNG_HEAD);
        let got = read_image(&p, 1024);
        assert_eq!(got.name, "cat.png");
        assert_eq!(got.error, None);
        let url = got.data_url.unwrap();
        assert!(
            url.starts_with("data:image/png;base64,iVBORw0KGgo"),
            "{url}"
        );
        let json = serde_json::to_string(&read_picked(vec![p.clone()])).unwrap();
        assert!(
            !json.contains(&*dir.to_string_lossy()),
            "no path to the window: {json}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn non_images_oversize_and_missing_files_get_a_one_line_error() {
        let (dir, txt) = temp("notes.png", b"SECRET text, not an image");
        let got = read_image(&txt, 1024);
        assert_eq!(got.error.as_deref(), Some(TYPE_ERROR));
        assert!(got.data_url.is_none());
        let (dir2, big) = temp("big.jpg", &[0xFF, 0xD8, 0xFF, 0xE0, 0, 0, 0, 0]);
        let got = read_image(&big, 4);
        assert_eq!(got.error, Some(size_error()));
        let got = read_image(&dir.join("gone.png"), 1024);
        assert_eq!(got.error.as_deref(), Some(READ_ERROR));
        assert_eq!(got.name, "gone.png");
        let got = read_image(&dir, 1024);
        assert_eq!(got.error.as_deref(), Some(READ_ERROR));
        std::fs::remove_dir_all(dir).unwrap();
        std::fs::remove_dir_all(dir2).unwrap();
    }

    #[test]
    fn picks_past_the_limit_are_refused_by_count() {
        let (dir, p) = temp("a.png", PNG_HEAD);
        let got = read_picked(vec![p.clone(); max_images() + 1]);
        assert_eq!(got.len(), max_images() + 1);
        assert!(got[..max_images()].iter().all(|g| g.error.is_none()));
        assert_eq!(got[max_images()].error, Some(count_error()));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sends_are_checked_for_count_type_and_size_without_echo() {
        let png = data_url("image/png", PNG_HEAD);
        assert!(check_images(std::slice::from_ref(&png)).is_ok());
        assert!(check_images(&[]).is_err());
        let err = check_images(&vec![png.clone(); max_images() + 1]).unwrap_err();
        assert!(err.contains(&count_error()), "{err}");
        for bad in [
            "https://example.com/a.png",
            "file:///tmp/a.png",
            "data:image/gif;base64,R0lGOD",
            "data:image/png,raw",
        ] {
            let err = check_images(&[png.clone(), bad.to_owned()]).unwrap_err();
            assert!(err.starts_with("image 1: "), "{bad}: {err}");
            assert!(!err.contains(bad), "{err}");
        }
        let huge = format!(
            "data:image/png;base64,{}",
            "A".repeat((max_image_bytes() / 3 + 8) * 4)
        );
        let err = check_images(&[huge]).unwrap_err();
        assert!(err.contains("MiB"), "{err}");
    }

    #[test]
    fn the_projector_is_only_the_chosen_file_and_the_window_gets_its_name() {
        let _guard = MMPROJ_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (dir, p) = temp("vision-proj.gguf", b"GGUF");
        clear_mmproj();
        assert!(mmproj_path().is_none());
        assert_eq!(set_mmproj(p.to_str().unwrap()).unwrap(), "vision-proj.gguf");
        assert_eq!(mmproj_path().as_deref(), Some(p.as_path()));
        assert!(set_mmproj("relative.gguf").is_err());
        assert!(set_mmproj(dir.join("x.txt").to_str().unwrap()).is_err());
        // A refused choice keeps the earlier one.
        assert_eq!(mmproj_path().as_deref(), Some(p.as_path()));
        clear_mmproj();
        assert!(mmproj_path().is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn base64_matches_the_standard_alphabet() {
        assert_eq!(data_url("image/png", b"Man"), "data:image/png;base64,TWFu");
        assert_eq!(data_url("image/png", b"Ma"), "data:image/png;base64,TWE=");
        assert_eq!(data_url("image/png", b"M"), "data:image/png;base64,TQ==");
    }
    #[test]
    fn check_images_accepts_image_jpg_and_rejects_bad_magic_or_oversize_header() {
        let jpg = "data:image/jpg;base64,/9j/4AAQSkZJRg==".to_string();
        assert!(check_images(&[jpg]).is_ok());

        let fake_png = "data:image/png;base64,SGVsbG8=".to_string();
        let err = check_images(&[fake_png]).unwrap_err();
        assert_eq!(err, format!("image 0: {TYPE_ERROR}"));

        let long_header = format!(
            "data:image/png;{};base64,iVBORw0KGgoAAAANSUhEUg==",
            "x=1;".repeat(32)
        );
        let err = check_images(std::slice::from_ref(&long_header)).unwrap_err();
        assert_eq!(err, format!("image 0: {READ_ERROR}"));
        assert!(!err.contains("x=1"));
    }
}
