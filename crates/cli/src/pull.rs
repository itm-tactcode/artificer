//! `artificer pull`: downloads a GGUF file (and optionally a companion `--mmproj`
//! projector) from Hugging Face into the local model store.
//!
//! Built only with the `pull` feature, which is on by default. The rules enforced here:
//!
//! - HTTPS only. Plain HTTP is accepted only for `127.0.0.1`/`localhost` when the caller
//!   sets `allow_local_http`, which only tests do.
//! - Redirects are followed by hand, at most 5, and every hop is checked the same way.
//!   A redirect from HTTPS to HTTP is refused. In production, hosts that are or resolve to
//!   loopback, private, link-local or otherwise non-public addresses are refused, and the
//!   address actually connected to is checked again.
//! - `Authorization` (from `HF_TOKEN`) is sent only to the original host and dropped on a
//!   cross-origin redirect.
//! - The file's SHA-256 comes from the repository metadata (`lfs.oid`) or from
//!   `x-linked-etag` on the download response, and must be 64 hex digits. `--sha256` pins
//!   it and must agree with the metadata.
//! - Bytes go to `<dest>.part`. An existing partial file is resumed with a Range request
//!   when the server answers 206 with a matching Content-Range; a 200 answer restarts.
//! - The finished `.part` is hashed, compared with the pinned digest, synced and renamed
//!   into place. On a mismatch the `.part` is deleted and nothing is promoted.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::{IpAddr, ToSocketAddrs};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use reqwest::blocking::{Client, Response};
use reqwest::header::{
    HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_LENGTH, CONTENT_RANGE, ETAG, LOCATION, RANGE,
};
use reqwest::{StatusCode, Url};
use sha2::{Digest, Sha256};

use crate::model_store::{
    read_manifest, replace_file, safe_join, with_suffix, write_manifest, ManifestEntry, ModelRef,
    PullRequest,
};

pub const DEFAULT_ENDPOINT: &str = "https://huggingface.co";
pub const MAX_REDIRECTS: usize = 5;
pub const MAX_METADATA_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_DOWNLOAD_BYTES: u64 = 256 * 1024 * 1024 * 1024;

/// Download settings. The command line uses `PullOptions::production()`.
#[derive(Clone, Debug)]
pub struct PullOptions {
    /// Base URL of the Hugging Face compatible server.
    pub endpoint: String,
    /// Allow plain HTTP to 127.0.0.1 or localhost, and allow those hosts. Tests only.
    pub allow_local_http: bool,
    pub max_redirects: usize,
    pub max_metadata_bytes: u64,
    pub max_download_bytes: u64,
    /// Bearer token sent to the endpoint host only.
    pub token: Option<String>,
    /// Print progress to stderr.
    pub progress: bool,
}

impl PullOptions {
    pub fn production() -> Self {
        let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
        Self {
            endpoint: DEFAULT_ENDPOINT.to_string(),
            allow_local_http: false,
            max_redirects: MAX_REDIRECTS,
            max_metadata_bytes: MAX_METADATA_BYTES,
            max_download_bytes: MAX_DOWNLOAD_BYTES,
            token,
            progress: true,
        }
    }
}

fn is_local_host(host: &str) -> bool {
    let h = host.trim_start_matches('[').trim_end_matches(']');
    h.eq_ignore_ascii_case("localhost") || h == "127.0.0.1" || h == "::1"
}

fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let o = v.octets();
            !(v.is_private()
                || v.is_loopback()
                || v.is_link_local()
                || v.is_broadcast()
                || v.is_documentation()
                || v.is_unspecified()
                || v.is_multicast()
                || o[0] == 0
                || (o[0] == 100 && (o[1] & 0xc0) == 64) // shared address space 100.64/10
                || (o[0] == 192 && o[1] == 0 && o[2] == 0)
                || (o[0] == 198 && (o[1] & 0xfe) == 18)
                || o[0] >= 240)
        }
        IpAddr::V6(v) => {
            if let Some(m) = v.to_ipv4_mapped() {
                return is_public_ip(IpAddr::V4(m));
            }
            let s = v.segments();
            if v.is_loopback()
                || v.is_unspecified()
                || v.is_multicast()
                || (s[0] & 0xfe00) == 0xfc00 // unique local fc00::/7
                || (s[0] & 0xffc0) == 0xfe80 // link local fe80::/10
                || (s[0] == 0x2001 && s[1] == 0x0db8) // documentation 2001:db8::/32
                // Teredo 2001::/32, which tunnels IPv4.
                || (s[0] == 0x2001 && s[1] == 0)
            {
                return false;
            }
            // Forms that carry an embedded IPv4 address are public only when that IPv4
            // address is public.
            let embedded = |hi: u16, lo: u16| {
                IpAddr::V4(std::net::Ipv4Addr::new(
                    (hi >> 8) as u8,
                    hi as u8,
                    (lo >> 8) as u8,
                    lo as u8,
                ))
            };
            let top_zero = s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0;
            if top_zero && s[5] == 0 {
                // Deprecated IPv4-compatible ::/96.
                return is_public_ip(embedded(s[6], s[7]));
            }
            if s[0] == 0x64 && s[1] == 0xff9b && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0 {
                // NAT64 well-known prefix 64:ff9b::/96.
                return is_public_ip(embedded(s[6], s[7]));
            }
            if s[0] == 0x64 && s[1] == 0xff9b && s[2] == 1 {
                // NAT64 local-use prefix 64:ff9b:1::/48. The IPv4 address is split around
                // the reserved byte in s[4], so refuse the whole prefix.
                return false;
            }
            if s[0] == 0x2002 {
                // 6to4 2002::/16.
                return is_public_ip(embedded(s[1], s[2]));
            }
            true
        }
    }
}

/// Checks a redirect from `from` to `to`: the target must pass `check_url`, and an
/// https URL must not redirect to any other scheme.
pub fn check_redirect(from: &Url, to: &Url, opts: &PullOptions) -> Result<()> {
    if from.scheme() == "https" && to.scheme() != "https" {
        bail!(
            "refusing redirect from https to {}://{}",
            to.scheme(),
            to.host_str().unwrap_or("")
        );
    }
    check_url(to, opts)
}

/// Checks one URL before it is requested.
pub fn check_url(url: &Url, opts: &PullOptions) -> Result<()> {
    if !url.username().is_empty() || url.password().is_some() {
        bail!("refusing URL with embedded credentials");
    }
    let host = url
        .host_str()
        .ok_or_else(|| anyhow!("URL {} has no host", redact(url)))?;
    match url.scheme() {
        "https" => {}
        "http" if opts.allow_local_http && is_local_host(host) => return Ok(()),
        other => bail!(
            "refusing {other}:// URL {}: only https:// is allowed",
            redact(url)
        ),
    }
    if opts.allow_local_http {
        return Ok(());
    }
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    if bare.eq_ignore_ascii_case("localhost") || bare.to_ascii_lowercase().ends_with(".localhost") {
        bail!("refusing URL {} that points at localhost", redact(url));
    }
    if let Ok(ip) = bare.parse::<IpAddr>() {
        if !is_public_ip(ip) {
            bail!(
                "refusing URL {} that points at a non-public address",
                redact(url)
            );
        }
        return Ok(());
    }
    let port = url.port_or_known_default().unwrap_or(443);
    let addrs = (bare, port)
        .to_socket_addrs()
        .with_context(|| format!("resolving {bare}"))?;
    let mut any = false;
    for a in addrs {
        any = true;
        if !is_public_ip(a.ip()) {
            bail!("refusing host {bare} because it resolves to a non-public address");
        }
    }
    if !any {
        bail!("host {bare} did not resolve");
    }
    Ok(())
}

fn redact(url: &Url) -> String {
    let mut u = url.clone();
    u.set_query(None);
    u.set_fragment(None);
    u.to_string()
}

fn origin(url: &Url) -> (String, String, u16) {
    (
        url.scheme().to_string(),
        url.host_str().unwrap_or("").to_ascii_lowercase(),
        url.port_or_known_default().unwrap_or(0),
    )
}

struct Http {
    client: Client,
    opts: PullOptions,
    endpoint_origin: (String, String, u16),
}

impl Http {
    fn new(opts: &PullOptions) -> Result<Self> {
        let endpoint = Url::parse(&opts.endpoint).context("invalid download endpoint")?;
        check_url(&endpoint, opts)?;
        let client = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(30))
            .user_agent(concat!("artificer/", env!("CARGO_PKG_VERSION")))
            .https_only(!opts.allow_local_http)
            .build()
            .context("building the HTTP client")?;
        Ok(Self {
            client,
            opts: opts.clone(),
            endpoint_origin: origin(&endpoint),
        })
    }

    /// GET `start`, following redirects by hand. `range` is sent on every hop.
    fn get(
        &self,
        start: Url,
        range: Option<u64>,
        extra: &[(&str, &str)],
    ) -> Result<(Response, Url)> {
        let mut url = start;
        let mut redirects = 0usize;
        loop {
            check_url(&url, &self.opts)?;
            let mut req = self.client.get(url.clone());
            for (k, v) in extra {
                req = req.header(*k, *v);
            }
            if let Some(off) = range {
                req = req.header(RANGE, format!("bytes={off}-"));
            }
            if let Some(token) = &self.opts.token {
                if origin(&url) == self.endpoint_origin {
                    let mut value = HeaderValue::from_str(&format!("Bearer {token}"))
                        .map_err(|_| anyhow!("HF_TOKEN contains characters that cannot be sent"))?;
                    value.set_sensitive(true);
                    req = req.header(AUTHORIZATION, value);
                }
            }
            let resp = req
                .send()
                .with_context(|| format!("requesting {}", redact(&url)))?;
            if !self.opts.allow_local_http {
                if let Some(addr) = resp.remote_addr() {
                    if !is_public_ip(addr.ip()) {
                        bail!("refusing connection to non-public address {}", addr.ip());
                    }
                }
            }
            let status = resp.status();
            if status.is_redirection() && status != StatusCode::NOT_MODIFIED {
                let location = resp
                    .headers()
                    .get(LOCATION)
                    .ok_or_else(|| anyhow!("redirect ({status}) without a Location header"))?
                    .to_str()
                    .map_err(|_| anyhow!("redirect Location is not valid text"))?;
                redirects += 1;
                if redirects > self.opts.max_redirects {
                    bail!("too many redirects (more than {})", self.opts.max_redirects);
                }
                let next = url
                    .join(location)
                    .map_err(|_| anyhow!("redirect Location is not a valid URL"))?;
                check_redirect(&url, &next, &self.opts)?;
                url = next;
                continue;
            }
            return Ok((resp, url));
        }
    }
}

fn encode_segment(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn encode_path(file: &str) -> String {
    file.split('/')
        .map(encode_segment)
        .collect::<Vec<_>>()
        .join("/")
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Reads a response body with a byte cap.
fn read_capped(mut resp: Response, cap: u64) -> Result<Vec<u8>> {
    if let Some(len) = resp.content_length() {
        if len > cap {
            bail!("response is {len} bytes, over the {cap} byte limit");
        }
    }
    let mut buf = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = resp.read(&mut chunk).context("reading response body")?;
        if n == 0 {
            break;
        }
        if buf.len() as u64 + n as u64 > cap {
            bail!("response is over the {cap} byte limit");
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    Ok(buf)
}

#[derive(Debug, Default, Clone)]
struct FileMeta {
    sha256: Option<String>,
    size: Option<u64>,
}

/// Looks up `file` in the repository tree metadata.
fn metadata(http: &Http, r: &ModelRef, revision: &str) -> Result<FileMeta> {
    let dir = match r.file.rsplit_once('/') {
        Some((d, _)) => format!("/{}", encode_path(d)),
        None => String::new(),
    };
    let url = Url::parse(&format!(
        "{}/api/models/{}/{}/tree/{}{}?recursive=true",
        http.opts.endpoint.trim_end_matches('/'),
        encode_segment(&r.org),
        encode_segment(&r.repo),
        encode_segment_keep_slash(revision),
        dir
    ))
    .context("building the metadata URL")?;
    let (resp, _) = http.get(url, None, &[])?;
    let status = resp.status();
    if !status.is_success() {
        bail!(
            "metadata for {} at revision {revision} failed: HTTP {status}",
            r.canonical()
        );
    }
    let body = read_capped(resp, http.opts.max_metadata_bytes)?;
    let value: serde_json::Value =
        serde_json::from_slice(&body).context("repository metadata is not valid JSON")?;
    let list = value
        .as_array()
        .ok_or_else(|| anyhow!("repository metadata is not a list"))?;
    for item in list {
        if item.get("path").and_then(|p| p.as_str()) != Some(r.file.as_str()) {
            continue;
        }
        if item.get("type").and_then(|t| t.as_str()) == Some("directory") {
            bail!("{} is a directory, not a file", r.canonical());
        }
        let mut meta = FileMeta::default();
        if let Some(lfs) = item.get("lfs") {
            if let Some(oid) = lfs.get("oid").and_then(|o| o.as_str()) {
                let oid = oid.strip_prefix("sha256:").unwrap_or(oid);
                if is_sha256_hex(oid) {
                    meta.sha256 = Some(oid.to_ascii_lowercase());
                }
            }
            meta.size = lfs.get("size").and_then(|s| s.as_u64());
        }
        if meta.size.is_none() {
            meta.size = item.get("size").and_then(|s| s.as_u64());
        }
        return Ok(meta);
    }
    bail!("{} was not found at revision {revision}", r.canonical())
}

fn encode_segment_keep_slash(s: &str) -> String {
    s.split('/')
        .map(encode_segment)
        .collect::<Vec<_>>()
        .join("/")
}

fn header_sha256(headers: &HeaderMap) -> Option<String> {
    for name in ["x-linked-etag", "x-sha256"] {
        if let Some(v) = headers.get(name).and_then(|v| v.to_str().ok()) {
            let v = v.trim().trim_start_matches("W/").trim_matches('"');
            let v = v.strip_prefix("sha256:").unwrap_or(v);
            if is_sha256_hex(v) {
                return Some(v.to_ascii_lowercase());
            }
        }
    }
    if let Some(v) = headers.get(ETAG).and_then(|v| v.to_str().ok()) {
        let v = v.trim().trim_start_matches("W/").trim_matches('"');
        if is_sha256_hex(v) {
            return Some(v.to_ascii_lowercase());
        }
    }
    None
}

fn header_linked_size(headers: &HeaderMap) -> Option<u64> {
    headers
        .get("x-linked-size")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok())
}

/// Parses `Content-Range: bytes start-end/total`.
fn parse_content_range(v: &str) -> Option<(u64, u64, Option<u64>)> {
    let rest = v.trim().strip_prefix("bytes ")?;
    let (range, total) = rest.split_once('/')?;
    let (start, end) = range.split_once('-')?;
    let total = if total.trim() == "*" {
        None
    } else {
        Some(total.trim().parse().ok()?)
    };
    Some((start.trim().parse().ok()?, end.trim().parse().ok()?, total))
}

fn hash_file(path: &Path) -> Result<(Sha256, u64)> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((hasher, total))
}

struct Progress {
    label: String,
    enabled: bool,
    last: Instant,
}

impl Progress {
    fn report(&mut self, done: u64, total: Option<u64>, force: bool) {
        if !self.enabled {
            return;
        }
        if !force && self.last.elapsed() < Duration::from_millis(250) {
            return;
        }
        self.last = Instant::now();
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        match total {
            Some(t) if t > 0 => eprint!(
                "\r{}: {:.1} / {:.1} MiB ({:.0}%)   ",
                self.label,
                mib(done),
                mib(t),
                done as f64 * 100.0 / t as f64
            ),
            _ => eprint!("\r{}: {:.1} MiB   ", self.label, mib(done)),
        }
        let _ = std::io::stderr().flush();
    }

    fn finish(&self) {
        if self.enabled {
            eprintln!();
        }
    }
}

/// Result of storing one file.
#[derive(Debug, Clone)]
pub struct StoredFile {
    pub sha256: String,
    pub size_bytes: u64,
    pub relative_path: String,
}

/// Downloads one repository file into the store and verifies it.
pub fn fetch_file(
    store: &Path,
    r: &ModelRef,
    revision: &str,
    pin: Option<&str>,
    opts: &PullOptions,
) -> Result<StoredFile> {
    let http = Http::new(opts)?;
    let meta = metadata(&http, r, revision)?;

    let rel = r.relative_path();
    let dest = safe_join(store, &rel)?;
    let part = with_suffix(&dest, ".part");
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).context("creating the model store directory")?;
        // Re-check after creation so a symlink cannot have been slipped in.
        safe_join(store, &rel)?;
    }
    if let Ok(m) = fs::symlink_metadata(&part) {
        if !m.is_file() {
            bail!(
                "partial download path for {} is not a regular file",
                r.canonical()
            );
        }
    }

    let url = Url::parse(&format!(
        "{}/{}/{}/resolve/{}/{}",
        opts.endpoint.trim_end_matches('/'),
        encode_segment(&r.org),
        encode_segment(&r.repo),
        encode_segment_keep_slash(revision),
        encode_path(&r.file)
    ))
    .context("building the download URL")?;

    let result = download(&http, url, &part, &meta, pin, &r.canonical());
    let (sha256, size) = match result {
        Ok(v) => v,
        Err(e) => {
            // Keep a partial file for resuming, except when it failed verification or a cap.
            return Err(e);
        }
    };
    {
        let f = OpenOptions::new().write(true).open(&part)?;
        f.sync_all()?;
    }
    if let Ok(m) = fs::symlink_metadata(&dest) {
        if m.is_dir() {
            bail!("destination for {} is a directory", r.canonical());
        }
    }
    replace_file(&part, &dest).context("moving the verified download into place")?;
    Ok(StoredFile {
        sha256,
        size_bytes: size,
        relative_path: rel.to_string_lossy().replace('\\', "/"),
    })
}

fn download(
    http: &Http,
    url: Url,
    part: &Path,
    meta: &FileMeta,
    pin: Option<&str>,
    label: &str,
) -> Result<(String, u64)> {
    let cap = http.opts.max_download_bytes;
    if let Some(s) = meta.size {
        if s > cap {
            bail!("{label} is {s} bytes, over the {cap} byte download limit");
        }
    }

    // Existing partial bytes.
    let mut offset = match fs::metadata(part) {
        Ok(m) => m.len(),
        Err(_) => 0,
    };
    if let (Some(expected), true) = (meta.size, offset > 0) {
        if offset >= expected {
            offset = 0;
        }
    }
    if offset > cap {
        offset = 0;
    }

    let (mut resp, _) = http.get(
        url.clone(),
        if offset > 0 { Some(offset) } else { None },
        &[],
    )?;
    let mut status = resp.status();

    // The digest: metadata first, then response headers.
    let header_digest = header_sha256(resp.headers());
    let expected_digest = match (&meta.sha256, &header_digest) {
        (Some(a), Some(b)) if a != b => {
            bail!("{label}: repository metadata and download headers disagree on the SHA-256")
        }
        (Some(a), _) => a.clone(),
        (None, Some(b)) => b.clone(),
        (None, None) => match pin {
            Some(_) => String::new(),
            None => bail!("{label}: no SHA-256 digest in the repository metadata; refusing an unverified download"),
        },
    };
    let pinned = match (pin, expected_digest.is_empty()) {
        (Some(p), false) if p != expected_digest => {
            bail!("{label}: --sha256 {p} does not match the repository digest {expected_digest}")
        }
        (Some(p), _) => p.to_string(),
        (None, _) => expected_digest,
    };

    if status == StatusCode::RANGE_NOT_SATISFIABLE && offset > 0 {
        offset = 0;
        let again = http.get(url, None, &[])?;
        resp = again.0;
        status = resp.status();
    }
    if !(status == StatusCode::OK || status == StatusCode::PARTIAL_CONTENT) {
        bail!("downloading {label} failed: HTTP {status}");
    }

    let mut append = false;
    if offset > 0 && status == StatusCode::PARTIAL_CONTENT {
        let cr = resp
            .headers()
            .get(CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
            .and_then(parse_content_range);
        match cr {
            Some((start, end, total)) if start == offset && end >= start => {
                if let (Some(t), Some(m)) = (total, meta.size) {
                    if t != m {
                        bail!(
                            "{label}: Content-Range total {t} does not match the metadata size {m}"
                        );
                    }
                }
                append = true;
            }
            _ => bail!("{label}: server returned 206 with a missing or mismatched Content-Range"),
        }
    } else if offset > 0 {
        // 200 OK: the server ignored the Range request. Start over.
        offset = 0;
    }

    let body_len = resp
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    let linked = header_linked_size(resp.headers());
    let total = match (meta.size, linked) {
        (Some(a), Some(b)) if a != b => {
            bail!("{label}: repository metadata and download headers disagree on the size")
        }
        (Some(a), _) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => body_len.map(|b| b + offset),
    };
    if let Some(t) = total {
        if t == 0 {
            bail!("{label} is empty (0 bytes)");
        }
        if t > cap {
            bail!("{label} is {t} bytes, over the {cap} byte download limit");
        }
    }
    if let Some(b) = body_len {
        if b > cap || offset.checked_add(b).is_none_or(|s| s > cap) {
            bail!("{label}: download is over the {cap} byte limit");
        }
    }

    let (mut hasher, mut written) = if append {
        let (h, n) = hash_file(part)?;
        if n != offset {
            bail!("{label}: partial download changed while resuming");
        }
        (h, n)
    } else {
        (Sha256::new(), 0)
    };
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(part)
        .with_context(|| format!("opening the partial download for {label}"))?;

    let mut progress = Progress {
        label: label.to_string(),
        enabled: http.opts.progress,
        last: Instant::now() - Duration::from_secs(1),
    };
    progress.report(written, total, true);
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = resp
            .read(&mut buf)
            .with_context(|| format!("reading {label}"))?;
        if n == 0 {
            break;
        }
        written += n as u64;
        if written > cap {
            drop(out);
            let _ = fs::remove_file(part);
            bail!("{label}: download exceeded the {cap} byte limit");
        }
        if let Some(t) = total {
            if written > t {
                drop(out);
                let _ = fs::remove_file(part);
                bail!("{label}: server sent more than the expected {t} bytes");
            }
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])?;
        progress.report(written, total, false);
    }
    progress.report(written, total, true);
    progress.finish();
    out.flush()?;
    drop(out);

    if written == 0 {
        let _ = fs::remove_file(part);
        bail!("{label} is empty (0 bytes)");
    }
    if let Some(t) = total {
        if written < t {
            // Incomplete: keep the partial file so the next pull can resume.
            bail!(
                "{label}: download ended early at {written} of {t} bytes; run pull again to resume"
            );
        }
    }
    let got = hex(&hasher.finalize());
    if got != pinned {
        let _ = fs::remove_file(part);
        bail!("{label}: SHA-256 mismatch: expected {pinned}, got {got}; the partial download was deleted");
    }
    Ok((got, written))
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Runs `artificer pull`.
pub fn pull(
    store: &Path,
    req: &PullRequest,
    opts: &PullOptions,
    out: &mut dyn Write,
) -> Result<()> {
    fs::create_dir_all(store).context("creating the model store directory")?;
    let model = fetch_file(
        store,
        &req.model,
        &req.revision,
        req.sha256.as_deref(),
        opts,
    )?;
    let mmproj = match &req.mmproj {
        Some(m) => Some((m.clone(), fetch_file(store, m, &req.revision, None, opts)?)),
        None => None,
    };
    let mut manifest = read_manifest(store)?;
    let reference = req.model.canonical();
    manifest.models.retain(|m| m.reference != reference);
    let entry = ManifestEntry {
        reference: reference.clone(),
        org_repo: req.model.org_repo(),
        file: req.model.file.clone(),
        revision: req.revision.clone(),
        sha256: model.sha256.clone(),
        size_bytes: model.size_bytes,
        relative_path: model.relative_path.clone(),
        mmproj_ref: mmproj.as_ref().map(|(m, _)| m.canonical()),
        mmproj_file: mmproj.as_ref().map(|(m, _)| m.file.clone()),
        mmproj_sha256: mmproj.as_ref().map(|(_, s)| s.sha256.clone()),
        mmproj_relative_path: mmproj.as_ref().map(|(_, s)| s.relative_path.clone()),
        pulled_at_unix: now_unix(),
    };
    manifest.models.push(entry);
    manifest
        .models
        .sort_by(|a, b| a.reference.cmp(&b.reference));
    manifest.version = 1;
    write_manifest(store, &manifest)?;
    writeln!(
        out,
        "pulled {reference} ({}, sha256 {})",
        crate::model_store::human_size(model.size_bytes),
        model.sha256
    )?;
    if let Some((m, s)) = &mmproj {
        writeln!(
            out,
            "pulled {} ({}, sha256 {})",
            m.canonical(),
            crate::model_store::human_size(s.size_bytes),
            s.sha256
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn public(s: &str) -> bool {
        is_public_ip(s.parse::<IpAddr>().unwrap())
    }

    #[test]
    fn ipv6_forms_embedding_private_ipv4_are_not_public() {
        for s in [
            "::127.0.0.1",
            "::10.0.0.1",
            "::192.168.1.1",
            "::169.254.169.254",
            "64:ff9b::7f00:1",
            "64:ff9b::a00:1",
            "64:ff9b:1::1",
            "64:ff9b:1:7f00:0:100::",
            "2002:7f00:1::",
            "2002:c0a8:101::",
            "2001:0:4136:e378:8000:63bf:3fff:fdd2",
            "2001:db8::1",
            "::ffff:127.0.0.1",
            "::1",
            "::",
        ] {
            assert!(!public(s), "{s} should not be public");
        }
    }

    #[test]
    fn ordinary_public_addresses_stay_public() {
        for s in [
            "8.8.8.8",
            "2606:4700::1111",
            "::8.8.8.8",
            "64:ff9b::808:808",
            "2002:808:808::",
            "::ffff:8.8.8.8",
        ] {
            assert!(public(s), "{s} should be public");
        }
    }
}
