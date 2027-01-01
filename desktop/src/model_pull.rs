//! Desktop model pulling: pull a GGUF (and an optional vision projector) from Hugging
//! Face into the same local model store `artificer pull` uses, list pulled models, and
//! remove them. The download, verification and store rules are those of the shared
//! `artificer-models` crate; nothing here talks to the network except [`Pulls::pull`],
//! which runs only when the window asks for a pull.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use artificer_models::model_store::{self, ManifestEntry};
use serde::Serialize;

/// One pulled model, as the window lists it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PulledModel {
    /// `<org>/<repo>:<file.gguf>`.
    pub reference: String,
    pub size_bytes: u64,
    pub size: String,
    /// First 12 hex digits of the SHA-256, as `artificer ls` shows.
    pub sha256: String,
    pub mmproj_ref: Option<String>,
    /// Absolute path of the model file, for loading it.
    pub path: String,
    /// Absolute path of the companion projector, when the entry has one and it exists.
    pub mmproj_path: Option<String>,
    /// True when the model file is present in the store.
    pub present: bool,
}

/// Progress of a running pull, sent to the window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PullProgress {
    /// `<org>/<repo>:<file>` of the file being downloaded.
    pub file: String,
    pub done: u64,
    pub total: Option<u64>,
}

/// Result of a finished pull.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PullDone {
    pub reference: String,
    pub cancelled: bool,
}

fn utf8(path: &Path) -> Option<String> {
    path.to_str().map(str::to_string)
}

fn view(store: &Path, m: &ManifestEntry) -> PulledModel {
    let path = model_store::safe_join(store, Path::new(&m.relative_path)).ok();
    let present = path.as_ref().is_some_and(|p| p.is_file());
    let mmproj_path = m
        .mmproj_relative_path
        .as_deref()
        .and_then(|rel| model_store::safe_join(store, Path::new(rel)).ok())
        .filter(|p| p.is_file())
        .and_then(|p| utf8(&p));
    PulledModel {
        reference: m.reference.clone(),
        size_bytes: m.size_bytes,
        size: model_store::human_size(m.size_bytes),
        sha256: m.sha256.chars().take(12).collect(),
        mmproj_ref: m.mmproj_ref.clone(),
        path: path.and_then(|p| utf8(&p)).unwrap_or_default(),
        mmproj_path,
        present,
    }
}

/// Lists the pulled models in `store`. Reads the local manifest only.
pub fn list_in(store: &Path) -> Result<Vec<PulledModel>, String> {
    if !store.is_dir() {
        return Ok(Vec::new());
    }
    let manifest = model_store::read_manifest(store).map_err(|e| format!("{e:#}"))?;
    Ok(manifest.models.iter().map(|m| view(store, m)).collect())
}

/// Removes the pulled model named by `reference` from `store`.
pub fn remove_in(store: &Path, reference: &str) -> Result<Vec<PulledModel>, String> {
    let reference = reference.trim();
    if reference.is_empty() {
        return Err("choose a pulled model to remove".into());
    }
    model_store::remove(store, reference, &mut Vec::new()).map_err(|e| format!("{e:#}"))?;
    list_in(store)
}

/// Builds the pull request from the window's fields. `model` is
/// `<org>/<repo>:<file.gguf>` or `<org>/<repo>` with `file` given separately.
pub fn request_from_fields(
    model: &str,
    file: Option<&str>,
    mmproj: Option<&str>,
    revision: Option<&str>,
) -> Result<model_store::PullRequest, String> {
    let model = model.trim();
    let file = file.map(str::trim).filter(|f| !f.is_empty());
    let positional: Vec<String> = match file {
        Some(f) => vec![model.to_string(), f.to_string()],
        None => vec![model.to_string()],
    };
    if model.is_empty() {
        return Err("enter a model, for example <org>/<repo>:<file.gguf>".into());
    }
    let mmproj = mmproj.map(str::trim).filter(|m| !m.is_empty());
    let revision = revision.map(str::trim).filter(|r| !r.is_empty());
    model_store::parse_pull_args(&positional, mmproj, revision, None).map_err(|e| format!("{e:#}"))
}

/// The pulls of one app: at most one runs at a time, and it can be cancelled.
#[derive(Default)]
pub struct Pulls {
    running: Mutex<Option<Arc<AtomicBool>>>,
}

impl Pulls {
    /// Starts a pull unless one is already running, and returns its cancel flag.
    fn begin(&self) -> Result<Arc<AtomicBool>, String> {
        let mut slot = self.running.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some() {
            return Err("a pull is already running".into());
        }
        let flag = Arc::new(AtomicBool::new(false));
        *slot = Some(flag.clone());
        Ok(flag)
    }

    fn end(&self) {
        *self.running.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Asks the running pull to stop. Returns false when none is running.
    pub fn cancel(&self) -> bool {
        let slot = self.running.lock().unwrap_or_else(|e| e.into_inner());
        match slot.as_ref() {
            Some(flag) => {
                flag.store(true, Ordering::Relaxed);
                true
            }
            None => false,
        }
    }

    /// Pulls into `store` with `opts`. Blocks until the pull finishes, fails or is cancelled.
    pub fn pull(
        &self,
        store: &Path,
        req: &model_store::PullRequest,
        mut opts: artificer_models::pull::PullOptions,
        progress: impl Fn(PullProgress) + Send + Sync + 'static,
    ) -> Result<PullDone, String> {
        let flag = self.begin()?;
        opts.progress = false;
        opts.cancel = Some(flag);
        opts.on_progress = Some(artificer_models::pull::ProgressCallback::new(
            move |file, done, total| {
                progress(PullProgress {
                    file: file.to_string(),
                    done,
                    total,
                })
            },
        ));
        let result = artificer_models::pull::pull(store, req, &opts, &mut Vec::new());
        self.end();
        match result {
            Ok(()) => Ok(PullDone {
                reference: req.model.canonical(),
                cancelled: false,
            }),
            Err(e) if artificer_models::pull::is_cancelled(&e) => Ok(PullDone {
                reference: req.model.canonical(),
                cancelled: true,
            }),
            Err(e) => Err(format!("{e:#}")),
        }
    }
}

/// The store directory, honouring `ARTIFICER_MODELS_DIR`.
pub fn store_dir() -> Result<PathBuf, String> {
    model_store::store_dir().map_err(|e| format!("{e:#}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Write};
    use std::net::{TcpListener, TcpStream};
    use std::time::Duration;

    use sha2::{Digest, Sha256};

    fn sha_hex(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    fn temp_dir(name: &str) -> PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!(
            "artificer-desktop-pull-{name}-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn data(n: usize, seed: u8) -> Vec<u8> {
        (0..n)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect()
    }

    #[derive(Clone)]
    struct Route {
        body: Vec<u8>,
        /// Send the body in small pieces with a pause between them.
        slow: bool,
    }

    struct Mock {
        base: String,
        stop: Arc<AtomicBool>,
    }

    impl Drop for Mock {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            let _ = TcpStream::connect(self.base.trim_start_matches("http://"));
        }
    }

    fn start_mock(routes: HashMap<String, Route>) -> Mock {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let (s2, routes) = (stop.clone(), Arc::new(routes));
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if s2.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(stream) = stream else { continue };
                let routes = routes.clone();
                std::thread::spawn(move || serve(stream, &routes));
            }
        });
        Mock {
            base: format!("http://{addr}"),
            stop,
        }
    }

    fn serve(mut stream: TcpStream, routes: &HashMap<String, Route>) {
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || line.is_empty() {
            return;
        }
        let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
        let mut range_start = None;
        loop {
            let mut h = String::new();
            if reader.read_line(&mut h).is_err() || h == "\r\n" || h.is_empty() {
                break;
            }
            if let Some((k, v)) = h.split_once(':') {
                if k.eq_ignore_ascii_case("range") {
                    range_start = v
                        .trim()
                        .strip_prefix("bytes=")
                        .and_then(|r| r.strip_suffix('-'))
                        .and_then(|s| s.parse::<usize>().ok());
                }
            }
        }
        let key = path.split('?').next().unwrap_or("").to_string();
        let Some(route) = routes.get(&key) else {
            let _ = stream.write_all(
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            return;
        };
        let total = route.body.len();
        let (status, extra, body) = match range_start {
            Some(start) if start < total => (
                "206 Partial Content",
                format!("Content-Range: bytes {start}-{}/{total}\r\n", total - 1),
                route.body[start..].to_vec(),
            ),
            _ => ("200 OK", String::new(), route.body.clone()),
        };
        let head = format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n",
            body.len()
        );
        if stream.write_all(head.as_bytes()).is_err() {
            return;
        }
        if route.slow {
            for piece in body.chunks(16 * 1024) {
                if stream.write_all(piece).is_err() || stream.flush().is_err() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(40));
            }
        } else {
            let _ = stream.write_all(&body);
        }
    }

    fn route(body: Vec<u8>) -> Route {
        Route { body, slow: false }
    }

    /// Tree metadata with the LFS digest, plus the download, for files in `org/repo`.
    fn repo(files: &[(&str, Vec<u8>, bool)]) -> HashMap<String, Route> {
        let mut m = HashMap::new();
        let entries: Vec<String> = files
            .iter()
            .map(|(f, b, _)| {
                format!(
                    "{{\"type\":\"file\",\"path\":\"{f}\",\"size\":{},\"lfs\":{{\"oid\":\"{}\",\"size\":{}}}}}",
                    b.len(),
                    sha_hex(b),
                    b.len()
                )
            })
            .collect();
        m.insert(
            "/api/models/org/repo/tree/main".into(),
            route(format!("[{}]", entries.join(",")).into_bytes()),
        );
        for (f, b, slow) in files {
            m.insert(
                format!("/org/repo/resolve/main/{f}"),
                Route {
                    body: b.clone(),
                    slow: *slow,
                },
            );
        }
        m
    }

    fn local_opts(base: &str) -> artificer_models::pull::PullOptions {
        let mut o = artificer_models::pull::PullOptions::production();
        o.endpoint = base.to_string();
        o.allow_local_http = true;
        o.token = None;
        o
    }

    #[test]
    fn fields_accept_both_reference_forms_and_an_optional_projector() {
        let a = request_from_fields("org/repo:m.gguf", None, None, None).unwrap();
        assert_eq!(a.model.canonical(), "org/repo:m.gguf");
        assert_eq!(a.revision, "main");
        let b = request_from_fields(" org/repo ", Some("m.gguf"), Some("mmproj.gguf"), Some(""))
            .unwrap();
        assert_eq!(b.model.canonical(), "org/repo:m.gguf");
        assert_eq!(b.mmproj.unwrap().canonical(), "org/repo:mmproj.gguf");
        assert_eq!(b.revision, "main");
    }

    #[test]
    fn fields_refuse_traversal_reserved_names_and_other_repositories() {
        for (model, file, mmproj) in [
            ("../repo:m.gguf", None, None),
            ("org/..:m.gguf", None, None),
            ("org/repo:../../m.gguf", None, None),
            ("org/repo", Some("../m.gguf"), None),
            ("org/repo:m.gguf", None, Some("../../x.gguf")),
            ("CON/repo:m.gguf", None, None),
            ("org/repo:nul.gguf", None, None),
            ("org/repo:m.gguf", None, Some("other/repo:mmproj.gguf")),
            ("", None, None),
        ] {
            assert!(
                request_from_fields(model, file, mmproj, None).is_err(),
                "{model:?} {file:?} {mmproj:?} should be refused"
            );
        }
        assert!(request_from_fields("org/repo:m.gguf", None, None, Some("../x")).is_err());
    }

    #[test]
    fn pull_reports_progress_lists_and_removes_the_model_and_its_projector() {
        let model = data(300_000, 7);
        let proj = data(20_000, 9);
        let mock = start_mock(repo(&[
            ("m.gguf", model.clone(), false),
            ("mmproj.gguf", proj.clone(), false),
        ]));
        let store = temp_dir("list");
        let req = request_from_fields("org/repo:m.gguf", None, Some("mmproj.gguf"), None).unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s2 = seen.clone();
        let pulls = Pulls::default();
        let done = pulls
            .pull(&store, &req, local_opts(&mock.base), move |p| {
                s2.lock().unwrap().push(p)
            })
            .unwrap();
        assert_eq!(
            done,
            PullDone {
                reference: "org/repo:m.gguf".into(),
                cancelled: false
            }
        );
        let seen = seen.lock().unwrap().clone();
        assert!(!seen.is_empty(), "progress was reported");
        assert!(seen.iter().any(|p| p.file == "org/repo:m.gguf"
            && p.done == model.len() as u64
            && p.total == Some(model.len() as u64)));

        let listed = list_in(&store).unwrap();
        assert_eq!(listed.len(), 1);
        let m = &listed[0];
        assert_eq!(m.reference, "org/repo:m.gguf");
        assert_eq!(m.size_bytes, model.len() as u64);
        assert_eq!(m.sha256, sha_hex(&model)[..12]);
        assert_eq!(m.mmproj_ref.as_deref(), Some("org/repo:mmproj.gguf"));
        let model_path = store.join("org").join("repo").join("m.gguf");
        let proj_path = store.join("org").join("repo").join("mmproj.gguf");
        assert_eq!(Path::new(&m.path), model_path);
        assert_eq!(
            m.mmproj_path.as_deref().map(Path::new),
            Some(proj_path.as_path())
        );
        assert!(m.present);
        assert_eq!(std::fs::read(&model_path).unwrap(), model);
        assert_eq!(std::fs::read(&proj_path).unwrap(), proj);

        let after = remove_in(&store, "org/repo:m.gguf").unwrap();
        assert!(after.is_empty());
        assert!(!model_path.exists());
        assert!(!proj_path.exists());
        let _ = std::fs::remove_dir_all(&store);
    }

    #[test]
    fn a_bad_digest_is_refused_and_nothing_is_listed() {
        let model = data(50_000, 3);
        let mut routes = repo(&[("m.gguf", model.clone(), false)]);
        routes.insert(
            "/org/repo/resolve/main/m.gguf".into(),
            route(data(50_000, 4)),
        );
        let mock = start_mock(routes);
        let store = temp_dir("digest");
        let req = request_from_fields("org/repo:m.gguf", None, None, None).unwrap();
        let err = Pulls::default()
            .pull(&store, &req, local_opts(&mock.base), |_| {})
            .unwrap_err();
        assert!(err.contains("SHA-256 mismatch"), "{err}");
        assert!(list_in(&store).unwrap().is_empty());
        assert!(!store.join("org").join("repo").join("m.gguf").exists());
        let _ = std::fs::remove_dir_all(&store);
    }

    #[test]
    fn cancel_stops_the_transfer_keeps_a_resumable_part_and_a_second_pull_is_refused_meanwhile() {
        let model = data(2 * 1024 * 1024, 5);
        let mock = start_mock(repo(&[("m.gguf", model.clone(), true)]));
        let store = temp_dir("cancel");
        let req = request_from_fields("org/repo:m.gguf", None, None, None).unwrap();
        let pulls = Arc::new(Pulls::default());
        let p2 = pulls.clone();
        let refused = Arc::new(Mutex::new(None));
        let r2 = refused.clone();
        let store2 = store.clone();
        let req2 = req.clone();
        let opts2 = local_opts(&mock.base);
        let done = pulls
            .pull(&store, &req, local_opts(&mock.base), move |p| {
                if p.done > 0 && !p2_cancelled(&p2) {
                    // A second pull while this one runs is refused.
                    let second = p2.pull(&store2, &req2, opts2.clone(), |_| {});
                    *r2.lock().unwrap() = Some(second);
                    p2.cancel();
                }
            })
            .unwrap();
        assert!(done.cancelled, "{done:?}");
        let second = refused
            .lock()
            .unwrap()
            .clone()
            .expect("second pull attempted");
        assert_eq!(second.unwrap_err(), "a pull is already running");
        assert!(!pulls.cancel(), "nothing is running after the pull ends");

        let part = store.join("org").join("repo").join("m.gguf.part");
        assert!(part.is_file(), "partial download kept");
        let kept = std::fs::metadata(&part).unwrap().len();
        assert!(kept > 0 && kept < model.len() as u64, "kept {kept}");
        assert!(list_in(&store).unwrap().is_empty());

        // Pulling again resumes from the partial file and finishes.
        let done = pulls
            .pull(&store, &req, local_opts(&mock.base), |_| {})
            .unwrap();
        assert!(!done.cancelled);
        assert_eq!(
            std::fs::read(store.join("org").join("repo").join("m.gguf")).unwrap(),
            model
        );
        assert!(!part.exists());
        let _ = std::fs::remove_dir_all(&store);
    }

    fn p2_cancelled(p: &Pulls) -> bool {
        p.running
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }

    #[test]
    fn listing_a_missing_store_is_empty_and_makes_no_directory() {
        let store = temp_dir("missing").join("absent");
        assert!(list_in(&store).unwrap().is_empty());
        assert!(!store.exists());
    }
}
