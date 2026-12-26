//! Offline tests for `artificer pull`, `ls`, `rm` and pulled-reference resolution.
//! Downloads run against a local HTTP server on 127.0.0.1 through the test-only
//! `allow_local_http` option; nothing here reaches the network.

#[allow(unused_imports)]
use std::collections::HashMap;
#[cfg_attr(not(feature = "pull"), allow(unused_imports))]
use std::io::{BufRead, BufReader, Write};
#[cfg_attr(not(feature = "pull"), allow(unused_imports))]
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
#[cfg_attr(not(feature = "pull"), allow(unused_imports))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg_attr(not(feature = "pull"), allow(unused_imports))]
use std::sync::{Arc, Mutex};

use artificer_cli::model_store::{self, parse_pull_args};
use sha2::{Digest, Sha256};

fn sha_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn temp_dir(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    p.push(format!(
        "artificer-model-store-{name}-{}-{nonce}",
        std::process::id()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

#[cfg(feature = "pull")]
#[derive(Clone, Debug)]
struct Seen {
    path: String,
    range: Option<String>,
    authorization: Option<String>,
}

#[cfg(feature = "pull")]
#[derive(Clone)]
struct Route {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    /// Honor Range requests with 206.
    ranges: bool,
}

#[cfg(feature = "pull")]
struct Mock {
    base: String,
    seen: Arc<Mutex<Vec<Seen>>>,
    stop: Arc<AtomicBool>,
}

#[cfg(feature = "pull")]
impl Drop for Mock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.base.trim_start_matches("http://"));
    }
}

#[cfg(feature = "pull")]
impl Mock {
    fn requests(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

#[cfg(feature = "pull")]
fn start_mock(routes: HashMap<String, Route>) -> Mock {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let stop = Arc::new(AtomicBool::new(false));
    let seen2 = seen.clone();
    let stop2 = stop.clone();
    let routes = Arc::new(routes);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            if stop2.load(Ordering::SeqCst) {
                break;
            }
            let Ok(stream) = stream else { continue };
            let routes = routes.clone();
            let seen = seen2.clone();
            std::thread::spawn(move || handle(stream, &routes, &seen));
        }
    });
    Mock {
        base: format!("http://{addr}"),
        seen,
        stop,
    }
}

#[cfg(feature = "pull")]
fn handle(mut stream: TcpStream, routes: &HashMap<String, Route>, seen: &Mutex<Vec<Seen>>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    if reader.read_line(&mut line).is_err() || line.is_empty() {
        return;
    }
    let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
    let mut range = None;
    let mut authorization = None;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).is_err() || h == "\r\n" || h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.eq_ignore_ascii_case("range") {
                range = Some(v.trim().to_string());
            }
            if k.eq_ignore_ascii_case("authorization") {
                authorization = Some(v.trim().to_string());
            }
        }
    }
    seen.lock().unwrap().push(Seen {
        path: path.clone(),
        range: range.clone(),
        authorization,
    });
    let key = path.split('?').next().unwrap_or("").to_string();
    let Some(route) = routes.get(&key) else {
        let _ = stream
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    };
    let mut status = route.status;
    let mut body = route.body.clone();
    let mut headers = route.headers.clone();
    if route.ranges && status == 200 {
        if let Some(r) = range.as_deref().and_then(|r| r.strip_prefix("bytes=")) {
            if let Some(start) = r.strip_suffix('-').and_then(|s| s.parse::<usize>().ok()) {
                if start < body.len() {
                    let total = body.len();
                    headers.push((
                        "Content-Range".into(),
                        format!("bytes {start}-{}/{total}", total - 1),
                    ));
                    body = body[start..].to_vec();
                    status = 206;
                } else {
                    status = 416;
                    body.clear();
                }
            }
        }
    }
    let reason = match status {
        200 => "OK",
        206 => "Partial Content",
        302 => "Found",
        416 => "Range Not Satisfiable",
        _ => "Error",
    };
    let mut head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&body);
}

#[cfg(feature = "pull")]
fn route(status: u16, body: Vec<u8>) -> Route {
    Route {
        status,
        headers: Vec::new(),
        body,
        ranges: false,
    }
}

#[cfg(feature = "pull")]
fn redirect(location: &str) -> Route {
    Route {
        status: 302,
        headers: vec![("Location".into(), location.into())],
        body: Vec::new(),
        ranges: false,
    }
}

#[cfg(feature = "pull")]
fn data(n: usize, seed: u8) -> Vec<u8> {
    (0..n)
        .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
        .collect()
}

/// Routes for one repo file with tree metadata carrying the LFS digest.
#[cfg(feature = "pull")]
fn repo_routes(file: &str, body: &[u8], digest: &str, ranges: bool) -> HashMap<String, Route> {
    let mut m = HashMap::new();
    let tree = format!(
        "[{{\"type\":\"file\",\"path\":\"{file}\",\"size\":{},\"lfs\":{{\"oid\":\"{digest}\",\"size\":{}}}}}]",
        body.len(),
        body.len()
    );
    m.insert(
        "/api/models/org/repo/tree/main".into(),
        route(200, tree.into_bytes()),
    );
    let mut dl = route(200, body.to_vec());
    dl.ranges = ranges;
    m.insert(format!("/org/repo/resolve/main/{file}"), dl);
    m
}

#[cfg(feature = "pull")]
fn opts(base: &str) -> artificer_cli::pull::PullOptions {
    let mut o = artificer_cli::pull::PullOptions::production();
    o.endpoint = base.to_string();
    o.allow_local_http = true;
    o.progress = false;
    o.token = None;
    o
}

fn request(args: &[&str]) -> model_store::PullRequest {
    let v: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    parse_pull_args(&v, None, None, None).unwrap()
}

#[cfg(feature = "pull")]
fn run_pull(store: &Path, base: &str, args: &[&str]) -> anyhow::Result<String> {
    let req = request(args);
    let mut out = Vec::new();
    artificer_cli::pull::pull(store, &req, &opts(base), &mut out)?;
    Ok(String::from_utf8(out).unwrap())
}

// ----- reference parsing and validation -----

#[test]
fn pull_arguments_accept_both_forms_and_options() {
    let a = request(&["org/repo", "model-q4.gguf"]);
    let b = request(&["org/repo:model-q4.gguf"]);
    assert_eq!(a, b);
    assert_eq!(a.model.canonical(), "org/repo:model-q4.gguf");
    assert_eq!(a.revision, "main");
    let v = vec!["org/repo".to_string(), "sub/dir/model.GGUF".to_string()];
    let c = parse_pull_args(
        &v,
        Some("mmproj-f16.gguf"),
        Some("v2"),
        Some(&"AB".repeat(32)),
    )
    .unwrap();
    assert_eq!(c.model.file, "sub/dir/model.GGUF");
    assert_eq!(c.mmproj.unwrap().canonical(), "org/repo:mmproj-f16.gguf");
    assert_eq!(c.revision, "v2");
    assert_eq!(c.sha256.unwrap(), "ab".repeat(32));
    let d = parse_pull_args(&v, Some("org/repo:proj.gguf"), None, None).unwrap();
    assert_eq!(d.mmproj.unwrap().file, "proj.gguf");
}

#[test]
fn pull_arguments_reject_traversal_and_bad_names() {
    let bad: Vec<Vec<&str>> = vec![
        vec!["../repo", "m.gguf"],
        vec!["org/..", "m.gguf"],
        vec!["org/repo", "../m.gguf"],
        vec!["org/repo", "..\\m.gguf"],
        vec!["org/repo", "/etc/passwd"],
        vec!["org/repo", "a/../../b.gguf"],
        vec!["org/repo", "m.bin"],
        vec!["org/repo", "m.gguf\u{7}"],
        vec!["org/repo", "C:m.gguf"],
        vec!["org/repo", "a//b.gguf"],
        vec!["org repo", "m.gguf"],
        vec!["org", "m.gguf"],
        vec!["org/repo/extra", "m.gguf"],
        vec!["org/repo:m.gguf", "x.gguf"],
        vec!["org/repo:../m.gguf"],
        vec![],
    ];
    for b in bad {
        let v: Vec<String> = b.iter().map(|s| s.to_string()).collect();
        assert!(
            parse_pull_args(&v, None, None, None).is_err(),
            "{b:?} should be rejected"
        );
    }
    let ok = vec!["org/repo".to_string(), "m.gguf".to_string()];
    for rev in [
        "../x", "/main", "main/", "a//b", "a b", "a?b", "a#b", "a%2e", "a\\b", "",
    ] {
        assert!(
            parse_pull_args(&ok, None, Some(rev), None).is_err(),
            "revision {rev:?}"
        );
    }
    assert!(parse_pull_args(&ok, Some("../p.gguf"), None, None).is_err());
    assert!(parse_pull_args(&ok, Some("other/repo:p.gguf"), None, None).is_err());
    assert!(parse_pull_args(&ok, Some("p.txt"), None, None).is_err());
    assert!(parse_pull_args(&ok, None, None, Some("xyz")).is_err());
    assert!(parse_pull_args(&ok, None, None, Some(&"a".repeat(63))).is_err());
}

// ----- downloads -----

#[cfg(feature = "pull")]
#[test]
fn fresh_pull_verifies_digest_and_promotes_atomically() {
    let body = data(300_000, 1);
    let digest = sha_hex(&body);
    let mock = start_mock(repo_routes("m.gguf", &body, &digest, true));
    let store = temp_dir("fresh");
    let out = run_pull(&store, &mock.base, &["org/repo", "m.gguf"]).unwrap();
    assert!(out.contains("pulled org/repo:m.gguf"), "{out}");
    let dest = store.join("org").join("repo").join("m.gguf");
    assert_eq!(std::fs::read(&dest).unwrap(), body);
    assert!(!store.join("org").join("repo").join("m.gguf.part").exists());
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(store.join("manifest.json")).unwrap()).unwrap();
    let e = &manifest["models"][0];
    assert_eq!(e["ref"], "org/repo:m.gguf");
    assert_eq!(e["sha256"], digest.as_str());
    assert_eq!(e["size_bytes"], body.len() as u64);
    assert_eq!(e["relative_path"], "org/repo/m.gguf");
    assert!(!store.join("manifest.json.tmp").exists());
}

#[cfg(feature = "pull")]
#[test]
fn pull_with_mmproj_companion_records_both() {
    let body = data(50_000, 2);
    let proj = data(9_000, 3);
    let mut routes = repo_routes("m.gguf", &body, &sha_hex(&body), true);
    routes.extend(repo_routes("mmproj.gguf", &proj, &sha_hex(&proj), true));
    // tree listing must contain both files
    let tree = format!(
        "[{{\"type\":\"file\",\"path\":\"m.gguf\",\"lfs\":{{\"oid\":\"{}\",\"size\":{}}}}},{{\"type\":\"file\",\"path\":\"mmproj.gguf\",\"lfs\":{{\"oid\":\"{}\",\"size\":{}}}}}]",
        sha_hex(&body), body.len(), sha_hex(&proj), proj.len()
    );
    routes.insert(
        "/api/models/org/repo/tree/main".into(),
        route(200, tree.into_bytes()),
    );
    let mock = start_mock(routes);
    let store = temp_dir("mmproj");
    let v = vec!["org/repo:m.gguf".to_string()];
    let req = parse_pull_args(&v, Some("mmproj.gguf"), None, None).unwrap();
    artificer_cli::pull::pull(&store, &req, &opts(&mock.base), &mut Vec::new()).unwrap();
    assert_eq!(
        std::fs::read(store.join("org").join("repo").join("m.gguf")).unwrap(),
        body
    );
    assert_eq!(
        std::fs::read(store.join("org").join("repo").join("mmproj.gguf")).unwrap(),
        proj
    );
    let m = model_store::read_manifest(&store).unwrap();
    assert_eq!(
        m.models[0].mmproj_ref.as_deref(),
        Some("org/repo:mmproj.gguf")
    );
    assert_eq!(
        m.models[0].mmproj_sha256.as_deref(),
        Some(sha_hex(&proj).as_str())
    );
    let p = model_store::entry_path(&store, &m, "org/repo:mmproj.gguf").unwrap();
    assert_eq!(p, store.join("org").join("repo").join("mmproj.gguf"));
}

#[cfg(feature = "pull")]
#[test]
fn resume_appends_after_206_and_verifies_full_digest() {
    let body = data(200_000, 4);
    let digest = sha_hex(&body);
    let mock = start_mock(repo_routes("m.gguf", &body, &digest, true));
    let store = temp_dir("resume");
    std::fs::create_dir_all(store.join("org").join("repo")).unwrap();
    std::fs::write(
        store.join("org").join("repo").join("m.gguf.part"),
        &body[..70_000],
    )
    .unwrap();
    run_pull(&store, &mock.base, &["org/repo:m.gguf"]).unwrap();
    assert_eq!(
        std::fs::read(store.join("org").join("repo").join("m.gguf")).unwrap(),
        body
    );
    assert!(!store.join("org").join("repo").join("m.gguf.part").exists());
    let dl: Vec<_> = mock
        .requests()
        .into_iter()
        .filter(|r| r.path.starts_with("/org/repo/resolve/"))
        .collect();
    assert_eq!(dl.len(), 1);
    assert_eq!(dl[0].range.as_deref(), Some("bytes=70000-"));
}

#[cfg(feature = "pull")]
#[test]
fn resume_restarts_when_server_ignores_range() {
    let body = data(120_000, 5);
    let mock = start_mock(repo_routes("m.gguf", &body, &sha_hex(&body), false));
    let store = temp_dir("resume200");
    std::fs::create_dir_all(store.join("org").join("repo")).unwrap();
    // A stale prefix that is not even the right bytes: it must be discarded.
    std::fs::write(
        store.join("org").join("repo").join("m.gguf.part"),
        vec![0u8; 40_000],
    )
    .unwrap();
    run_pull(&store, &mock.base, &["org/repo:m.gguf"]).unwrap();
    assert_eq!(
        std::fs::read(store.join("org").join("repo").join("m.gguf")).unwrap(),
        body
    );
}

#[cfg(feature = "pull")]
#[test]
fn corrupt_digest_is_rejected_and_partial_deleted() {
    let body = data(80_000, 6);
    let wrong = sha_hex(b"something else");
    let mock = start_mock(repo_routes("m.gguf", &body, &wrong, true));
    let store = temp_dir("corrupt");
    let err = run_pull(&store, &mock.base, &["org/repo:m.gguf"]).unwrap_err();
    assert!(format!("{err:#}").contains("SHA-256 mismatch"), "{err:#}");
    assert!(!store.join("org").join("repo").join("m.gguf").exists());
    assert!(!store.join("org").join("repo").join("m.gguf.part").exists());
    assert!(model_store::read_manifest(&store)
        .unwrap()
        .models
        .is_empty());
}

#[cfg(feature = "pull")]
#[test]
fn explicit_sha256_pin_must_match_repository_digest() {
    let body = data(10_000, 7);
    let mock = start_mock(repo_routes("m.gguf", &body, &sha_hex(&body), true));
    let store = temp_dir("pin");
    let v = vec!["org/repo:m.gguf".to_string()];
    let req = parse_pull_args(&v, None, None, Some(&sha_hex(b"other"))).unwrap();
    let err =
        artificer_cli::pull::pull(&store, &req, &opts(&mock.base), &mut Vec::new()).unwrap_err();
    assert!(format!("{err:#}").contains("does not match"), "{err:#}");
    assert!(!store.join("org").join("repo").join("m.gguf").exists());
    let req = parse_pull_args(&v, None, None, Some(&sha_hex(&body))).unwrap();
    artificer_cli::pull::pull(&store, &req, &opts(&mock.base), &mut Vec::new()).unwrap();
}

#[cfg(feature = "pull")]
#[test]
fn missing_digest_in_metadata_is_refused() {
    let body = data(1_000, 8);
    let mut routes = HashMap::new();
    routes.insert(
        "/api/models/org/repo/tree/main".into(),
        route(
            200,
            b"[{\"type\":\"file\",\"path\":\"m.gguf\",\"size\":1000}]".to_vec(),
        ),
    );
    routes.insert("/org/repo/resolve/main/m.gguf".into(), route(200, body));
    let mock = start_mock(routes);
    let store = temp_dir("nodigest");
    let err = run_pull(&store, &mock.base, &["org/repo:m.gguf"]).unwrap_err();
    assert!(format!("{err:#}").contains("no SHA-256"), "{err:#}");
    assert!(!store.join("org").join("repo").join("m.gguf").exists());
}

#[cfg(feature = "pull")]
#[test]
fn production_options_refuse_plain_http_and_local_hosts() {
    let body = data(1_000, 9);
    let mock = start_mock(repo_routes("m.gguf", &body, &sha_hex(&body), true));
    let store = temp_dir("http");
    let req = request(&["org/repo:m.gguf"]);
    let mut o = artificer_cli::pull::PullOptions::production();
    o.endpoint = mock.base.clone();
    o.progress = false;
    let err = artificer_cli::pull::pull(&store, &req, &o, &mut Vec::new()).unwrap_err();
    assert!(
        format!("{err:#}").contains("only https:// is allowed"),
        "{err:#}"
    );
    assert!(mock.requests().is_empty());

    let url = reqwest::Url::parse("http://example.com/x").unwrap();
    let prod = artificer_cli::pull::PullOptions::production();
    assert!(artificer_cli::pull::check_url(&url, &prod).is_err());
    for u in [
        "https://127.0.0.1/x",
        "https://localhost/x",
        "https://10.0.0.1/x",
        "https://192.168.1.1/x",
        "https://169.254.1.1/x",
        "https://[::1]/x",
        "file:///etc/passwd",
        "ftp://example.com/x",
    ] {
        let url = reqwest::Url::parse(u).unwrap();
        assert!(artificer_cli::pull::check_url(&url, &prod).is_err(), "{u}");
    }
}

#[cfg(feature = "pull")]
#[test]
fn https_to_http_redirect_downgrade_is_refused() {
    let prod = artificer_cli::pull::PullOptions::production();
    let from = reqwest::Url::parse("https://huggingface.co/org/repo/resolve/main/m.gguf").unwrap();
    for target in [
        "http://cdn.example.com/m.gguf",
        "file:///etc/passwd",
        "ftp://example.com/m",
    ] {
        let to = reqwest::Url::parse(target).unwrap();
        let err = artificer_cli::pull::check_redirect(&from, &to, &prod).unwrap_err();
        assert!(
            format!("{err:#}").contains("refusing redirect from https"),
            "{target}: {err:#}"
        );
    }
    let ok = reqwest::Url::parse("https://cdn-lfs.huggingface.co/m.gguf").unwrap();
    // Public CDN host: resolution may fail offline, so only check the scheme rule is not the error.
    if let Err(e) = artificer_cli::pull::check_redirect(&from, &ok, &prod) {
        assert!(!format!("{e:#}").contains("refusing redirect from https"));
    }

    // The mock is plain HTTP, so check the downgrade rule directly on redirect targets
    // and through an HTTP redirect to a non-local plain HTTP host, which is refused.
    let mut routes = repo_routes("m.gguf", &data(100, 10), &sha_hex(&data(100, 10)), true);
    routes.insert(
        "/api/models/org/repo/tree/main".into(),
        redirect("http://example.com/metadata"),
    );
    let mock = start_mock(routes);
    let store = temp_dir("downgrade");
    let err = run_pull(&store, &mock.base, &["org/repo:m.gguf"]).unwrap_err();
    let text = format!("{err:#}");
    assert!(
        text.contains("only https:// is allowed") || text.contains("refusing"),
        "{text}"
    );
    assert!(!store.join("org").join("repo").join("m.gguf").exists());
}

#[cfg(feature = "pull")]
#[test]
fn too_many_redirects_are_refused() {
    let mut routes = HashMap::new();
    for i in 0..8 {
        routes.insert(format!("/r{i}"), redirect(&format!("/r{}", i + 1)));
    }
    routes.insert("/api/models/org/repo/tree/main".into(), redirect("/r0"));
    let mock = start_mock(routes);
    let store = temp_dir("redirects");
    let err = run_pull(&store, &mock.base, &["org/repo:m.gguf"]).unwrap_err();
    assert!(format!("{err:#}").contains("too many redirects"), "{err:#}");
}

#[cfg(feature = "pull")]
#[test]
fn authorization_is_dropped_on_cross_origin_redirect() {
    let body = data(20_000, 11);
    let digest = sha_hex(&body);
    // Second server plays the cross-origin download host.
    let mut cdn = HashMap::new();
    cdn.insert("/cdn/m.gguf".into(), route(200, body.clone()));
    let cdn_mock = start_mock(cdn);

    let mut routes = repo_routes("m.gguf", &body, &digest, true);
    routes.insert(
        "/org/repo/resolve/main/m.gguf".into(),
        redirect(&format!("{}/cdn/m.gguf", cdn_mock.base)),
    );
    let mock = start_mock(routes);
    let store = temp_dir("auth");
    let req = request(&["org/repo:m.gguf"]);
    let mut o = opts(&mock.base);
    o.token = Some("secret-token".into());
    artificer_cli::pull::pull(&store, &req, &o, &mut Vec::new()).unwrap();
    let first = mock.requests();
    assert!(
        first
            .iter()
            .all(|r| r.authorization.as_deref() == Some("Bearer secret-token")),
        "{first:?}"
    );
    let second = cdn_mock.requests();
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].authorization, None, "{second:?}");
}

#[cfg(feature = "pull")]
#[test]
fn same_origin_redirect_keeps_authorization() {
    let body = data(5_000, 12);
    let digest = sha_hex(&body);
    let mut routes = repo_routes("m.gguf", &body, &digest, true);
    routes.insert(
        "/org/repo/resolve/main/m.gguf".into(),
        redirect("/real/m.gguf"),
    );
    routes.insert("/real/m.gguf".into(), route(200, body.clone()));
    let mock = start_mock(routes);
    let store = temp_dir("sameorigin");
    let mut o = opts(&mock.base);
    o.token = Some("tok".into());
    artificer_cli::pull::pull(&store, &request(&["org/repo:m.gguf"]), &o, &mut Vec::new()).unwrap();
    let real = mock
        .requests()
        .into_iter()
        .find(|r| r.path == "/real/m.gguf")
        .unwrap();
    assert_eq!(real.authorization.as_deref(), Some("Bearer tok"));
}

#[cfg(feature = "pull")]
#[test]
fn metadata_and_download_size_caps_are_enforced() {
    let body = data(40_000, 13);
    let mock = start_mock(repo_routes("m.gguf", &body, &sha_hex(&body), true));
    let store = temp_dir("caps");
    let req = request(&["org/repo:m.gguf"]);
    let mut o = opts(&mock.base);
    o.max_metadata_bytes = 16;
    let err = artificer_cli::pull::pull(&store, &req, &o, &mut Vec::new()).unwrap_err();
    assert!(format!("{err:#}").contains("limit"), "{err:#}");

    let mut o = opts(&mock.base);
    o.max_download_bytes = 1_000;
    let err = artificer_cli::pull::pull(&store, &req, &o, &mut Vec::new()).unwrap_err();
    assert!(format!("{err:#}").contains("limit"), "{err:#}");
    assert!(!store.join("org").join("repo").join("m.gguf").exists());
}

#[cfg(feature = "pull")]
#[test]
fn empty_file_is_refused() {
    let mock = start_mock(repo_routes("m.gguf", &[], &sha_hex(&[]), true));
    let store = temp_dir("empty");
    let err = run_pull(&store, &mock.base, &["org/repo:m.gguf"]).unwrap_err();
    assert!(format!("{err:#}").contains("empty"), "{err:#}");
    assert!(!store.join("org").join("repo").join("m.gguf").exists());
}

#[cfg(feature = "pull")]
#[test]
fn subfolder_file_is_stored_under_clean_subpath() {
    let body = data(3_000, 14);
    let digest = sha_hex(&body);
    let mut routes = HashMap::new();
    let tree = format!(
        "[{{\"type\":\"file\",\"path\":\"Q4_K_M/m.gguf\",\"lfs\":{{\"oid\":\"{digest}\",\"size\":{}}}}}]",
        body.len()
    );
    routes.insert(
        "/api/models/org/repo/tree/main/Q4_K_M".into(),
        route(200, tree.into_bytes()),
    );
    routes.insert(
        "/org/repo/resolve/main/Q4_K_M/m.gguf".into(),
        route(200, body.clone()),
    );
    let mock = start_mock(routes);
    let store = temp_dir("sub");
    run_pull(&store, &mock.base, &["org/repo:Q4_K_M/m.gguf"]).unwrap();
    assert_eq!(
        std::fs::read(store.join("org").join("repo").join("Q4_K_M").join("m.gguf")).unwrap(),
        body
    );
}

// ----- store, ls, rm, resolution through the binary -----

fn artificer(store: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_artificer"))
        .env("ARTIFICER_MODELS_DIR", store)
        .args(args)
        .output()
        .unwrap()
}

/// Store-relative path with forward slashes, as the manifest records it on every platform.
fn slash_path(p: &Path) -> String {
    p.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn seed_store(store: &Path, entries: &[(&str, &[u8], Option<&str>)]) {
    let mut models = Vec::new();
    for (reference, body, mmproj) in entries {
        let r = model_store::parse_canonical_ref(reference).unwrap();
        let rel = r.relative_path();
        let path = store.join(&rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, body).unwrap();
        let mut e = serde_json::json!({
            "ref": reference,
            "org_repo": r.org_repo(),
            "file": r.file,
            "revision": "main",
            "sha256": sha_hex(body),
            "size_bytes": body.len(),
            "relative_path": slash_path(&rel),
            "pulled_at_unix": 1
        });
        if let Some(mp) = mmproj {
            let m = model_store::parse_canonical_ref(mp).unwrap();
            let mrel = m.relative_path();
            let mpath = store.join(&mrel);
            std::fs::write(&mpath, b"projector").unwrap();
            e["mmproj_ref"] = serde_json::json!(mp);
            e["mmproj_file"] = serde_json::json!(m.file);
            e["mmproj_sha256"] = serde_json::json!(sha_hex(b"projector"));
            e["mmproj_relative_path"] = serde_json::json!(slash_path(&mrel));
        }
        models.push(e);
    }
    std::fs::write(
        store.join("manifest.json"),
        serde_json::to_vec(&serde_json::json!({"version": 1, "models": models})).unwrap(),
    )
    .unwrap();
}

#[test]
fn ls_lists_pulled_models_or_says_none() {
    let store = temp_dir("ls");
    let out = artificer(&store, &["ls"]);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("No models pulled yet"));
    seed_store(
        &store,
        &[(
            "org/repo:m.gguf",
            &vec![1u8; 2 * 1024 * 1024],
            Some("org/repo:p.gguf"),
        )],
    );
    let out = artificer(&store, &["ls"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}");
    assert!(text.contains("org/repo:m.gguf"), "{text}");
    assert!(text.contains("2.0 MiB"), "{text}");
    assert!(
        text.contains(&sha_hex(&vec![1u8; 2 * 1024 * 1024])[..12]),
        "{text}"
    );
    assert!(text.contains("org/repo:p.gguf"), "{text}");
}

#[test]
fn rm_removes_file_and_manifest_entry_and_unknown_ref_fails() {
    let store = temp_dir("rm");
    seed_store(
        &store,
        &[
            ("org/repo:m.gguf", b"model-bytes", Some("org/repo:p.gguf")),
            ("org/other:n.gguf", b"other", None),
        ],
    );
    let out = artificer(&store, &["rm", "org/repo:m.gguf"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!store.join("org").join("repo").join("m.gguf").exists());
    assert!(!store.join("org").join("repo").join("p.gguf").exists());
    assert!(store.join("org").join("other").join("n.gguf").exists());
    let m = model_store::read_manifest(&store).unwrap();
    assert_eq!(m.models.len(), 1);
    assert_eq!(m.models[0].reference, "org/other:n.gguf");

    for bad in [
        "org/missing:x.gguf",
        "../../etc/passwd",
        "..\\x",
        "org/repo:../../x.gguf",
    ] {
        let out = artificer(&store, &["rm", bad]);
        assert!(!out.status.success(), "{bad} should fail");
    }
    assert!(store.join("org").join("other").join("n.gguf").exists());
}

#[test]
fn run_and_serve_resolve_pulled_refs_but_prefer_existing_paths() {
    let store = temp_dir("resolve");
    seed_store(
        &store,
        &[(
            "org/repo:m.gguf",
            b"not a real gguf",
            Some("org/repo:p.gguf"),
        )],
    );
    let stored = store.join("org").join("repo").join("m.gguf");

    // Unknown reference written as <org>/<repo>:<file> fails cleanly.
    let out = artificer(&store, &["run", "org/none:x.gguf", "-p", "hi"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("no pulled model matches"), "{err}");

    // A pulled reference resolves to the stored file: the loader then fails on the
    // fake GGUF contents, and the message names the stored path, not the reference.
    let out = artificer(&store, &["run", "org/repo:m.gguf", "-p", "hi"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains(&stored.display().to_string()), "{err}");

    // An existing filesystem path wins even if a pulled entry has the same name.
    let cwd = temp_dir("cwd");
    std::fs::write(cwd.join("m.gguf"), b"local").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_artificer"))
        .env("ARTIFICER_MODELS_DIR", &store)
        .current_dir(&cwd)
        .args(["run", "m.gguf", "-p", "hi"])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!err.contains(&stored.display().to_string()), "{err}");
    assert!(err.contains("m.gguf"), "{err}");

    // serve resolves the model reference and the --mmproj reference.
    let out = artificer(
        &store,
        &["serve", "org/repo:m.gguf", "--mmproj", "org/repo:p.gguf"],
    );
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains(&stored.display().to_string()), "{err}");

    // A missing plain path keeps the usual error.
    let out = artificer(&store, &["run", "missing-file.gguf", "-p", "hi"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!err.contains("no pulled model matches"), "{err}");
}

#[test]
fn manifest_with_unsafe_relative_path_is_refused() {
    let store = temp_dir("unsafe");
    std::fs::write(
        store.join("manifest.json"),
        br#"{"version":1,"models":[{"ref":"org/repo:m.gguf","org_repo":"org/repo","file":"m.gguf","revision":"main","sha256":"00","size_bytes":1,"relative_path":"../../etc/passwd","pulled_at_unix":1}]}"#,
    )
    .unwrap();
    assert!(model_store::read_manifest(&store).is_err());
    let out = artificer(&store, &["ls"]);
    assert!(!out.status.success());
}

#[cfg(unix)]
#[test]
fn symlinked_store_entry_is_refused() {
    let store = temp_dir("symlink");
    let outside = temp_dir("outside");
    std::fs::write(outside.join("m.gguf"), b"x").unwrap();
    // The repository directory itself is a symlink.
    std::fs::create_dir_all(store.join("org")).unwrap();
    std::os::unix::fs::symlink(&outside, store.join("org").join("repo")).unwrap();
    let err =
        model_store::safe_join(&store, &Path::new("org").join("repo").join("m.gguf")).unwrap_err();
    assert!(format!("{err:#}").contains("symlink"), "{err:#}");

    // The organization directory is a symlink.
    let store2 = temp_dir("symlink-org");
    std::os::unix::fs::symlink(&outside, store2.join("org")).unwrap();
    let err =
        model_store::safe_join(&store2, &Path::new("org").join("repo").join("m.gguf")).unwrap_err();
    assert!(format!("{err:#}").contains("symlink"), "{err:#}");
}

/// Routes for one repository file with tree metadata carrying the LFS digest.
#[cfg(feature = "pull")]
fn routes_for(org: &str, repo: &str, file: &str, body: &[u8]) -> HashMap<String, Route> {
    let digest = sha_hex(body);
    let tree = format!(
        "[{{\"type\":\"file\",\"path\":\"{file}\",\"size\":{},\"lfs\":{{\"oid\":\"{digest}\",\"size\":{}}}}}]",
        body.len(),
        body.len()
    );
    let mut m = HashMap::new();
    m.insert(
        format!("/api/models/{org}/{repo}/tree/main"),
        route(200, tree.into_bytes()),
    );
    m.insert(
        format!("/{org}/{repo}/resolve/main/{file}"),
        route(200, body.to_vec()),
    );
    m
}

#[test]
fn repositories_that_differ_only_by_hyphens_keep_separate_files() {
    let store = temp_dir("hyphen-collision");
    let first = store.join("a--b").join("c").join("m.gguf");
    let second = store.join("a").join("b--c").join("m.gguf");

    #[cfg(feature = "pull")]
    {
        let body_a = data(4_000, 21);
        let body_b = data(6_000, 22);
        let mut routes = routes_for("a--b", "c", "m.gguf", &body_a);
        routes.extend(routes_for("a", "b--c", "m.gguf", &body_b));
        let mock = start_mock(routes);
        run_pull(&store, &mock.base, &["a--b/c:m.gguf"]).unwrap();
        run_pull(&store, &mock.base, &["a/b--c:m.gguf"]).unwrap();
        assert_eq!(std::fs::read(&first).unwrap(), body_a);
        assert_eq!(std::fs::read(&second).unwrap(), body_b);
    }
    #[cfg(not(feature = "pull"))]
    {
        seed_store(
            &store,
            &[
                ("a--b/c:m.gguf", b"first-repository", None),
                ("a/b--c:m.gguf", b"second-repository", None),
            ],
        );
    }
    let body_a = std::fs::read(&first).unwrap();
    let body_b = std::fs::read(&second).unwrap();
    assert_ne!(body_a, body_b);

    let m = model_store::read_manifest(&store).unwrap();
    assert_eq!(m.models.len(), 2);
    let rel: Vec<&str> = m.models.iter().map(|e| e.relative_path.as_str()).collect();
    assert!(rel.contains(&"a--b/c/m.gguf"), "{rel:?}");
    assert!(rel.contains(&"a/b--c/m.gguf"), "{rel:?}");
    assert_eq!(
        model_store::entry_path(&store, &m, "a--b/c:m.gguf").unwrap(),
        first
    );
    assert_eq!(
        model_store::entry_path(&store, &m, "a/b--c:m.gguf").unwrap(),
        second
    );

    let out = artificer(&store, &["ls"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}");
    assert!(text.contains("a--b/c:m.gguf"), "{text}");
    assert!(text.contains("a/b--c:m.gguf"), "{text}");

    // Removing one reference leaves the other file and manifest entry intact.
    let out = artificer(&store, &["rm", "a/b--c:m.gguf"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!second.exists());
    // Its emptied directories are cleaned up, including the organization directory.
    assert!(!store.join("a").join("b--c").exists());
    assert!(!store.join("a").exists());
    assert_eq!(std::fs::read(&first).unwrap(), body_a);
    let m = model_store::read_manifest(&store).unwrap();
    assert_eq!(m.models.len(), 1);
    assert_eq!(m.models[0].reference, "a--b/c:m.gguf");
    assert_eq!(
        model_store::entry_path(&store, &m, "a--b/c:m.gguf").unwrap(),
        first
    );

    // Removing the last reference clears its now-empty directories but keeps the store.
    let out = artificer(&store, &["rm", "a--b/c:m.gguf"]);
    assert!(out.status.success());
    assert!(!first.exists());
    assert!(!store.join("a--b").exists());
    assert!(store.join("manifest.json").is_file());
    assert!(model_store::read_manifest(&store)
        .unwrap()
        .models
        .is_empty());
}

#[test]
fn rm_keeps_directories_that_still_hold_other_files() {
    let store = temp_dir("rm-shared-dir");
    seed_store(
        &store,
        &[
            ("org/repo:m.gguf", b"model", None),
            ("org/repo:sub/n.gguf", b"nested", None),
            ("org/other:o.gguf", b"other", None),
        ],
    );
    let out = artificer(&store, &["rm", "org/repo:m.gguf"]);
    assert!(out.status.success());
    assert!(!store.join("org").join("repo").join("m.gguf").exists());
    assert!(store
        .join("org")
        .join("repo")
        .join("sub")
        .join("n.gguf")
        .is_file());

    let out = artificer(&store, &["rm", "org/repo:sub/n.gguf"]);
    assert!(out.status.success());
    assert!(!store.join("org").join("repo").exists());
    assert!(store.join("org").join("other").join("o.gguf").is_file());

    let out = artificer(&store, &["rm", "org/other:o.gguf"]);
    assert!(out.status.success());
    assert!(!store.join("org").exists());
    assert!(store.join("manifest.json").is_file());
}

#[cfg(not(feature = "pull"))]
#[test]
fn pull_without_feature_prints_clear_message() {
    let store = temp_dir("nofeature");
    let out = artificer(&store, &["pull", "org/repo", "m.gguf"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("without download support"), "{err}");
}
