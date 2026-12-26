//! Local model store: where `artificer pull` keeps downloaded GGUF files, the
//! `manifest.json` that lists them, and the lookup that lets `run` and `serve` take a
//! pulled model reference in place of a file path.
//!
//! This module only touches the local filesystem. It has no network code and is built
//! whether or not the `pull` feature is enabled.
//!
//! Store directory: `ARTIFICER_MODELS_DIR` when set and not empty, otherwise
//! `$XDG_CACHE_HOME/artificer/models` (or `$HOME/.cache/artificer/models`), and on
//! Windows `%LOCALAPPDATA%\\artificer\\models`.
//!
//! Layout: `<store>/<org>/<repo>/<file>`, where `<file>` may keep clean subfolders from
//! the repository. Each repository gets its own nested directory, so two different
//! `org/repo` pairs never share a directory or a file. Every path segment is validated
//! before it is joined, and the joined path is checked again to make sure it stays
//! inside the store and crosses no symlink.

use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

/// Longest accepted `org` or `repo` name.
pub const MAX_NAME_LEN: usize = 128;
/// Longest accepted repository file path.
pub const MAX_FILE_LEN: usize = 512;
/// Longest accepted revision.
pub const MAX_REVISION_LEN: usize = 128;
/// Largest manifest read into memory.
const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;

pub const MANIFEST_FILE: &str = "manifest.json";

/// A Hugging Face repository file: `org/repo` plus the file path inside the repository.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelRef {
    pub org: String,
    pub repo: String,
    pub file: String,
}

impl ModelRef {
    /// `<org>/<repo>:<file>`, the canonical reference written to the manifest.
    pub fn canonical(&self) -> String {
        format!("{}/{}:{}", self.org, self.repo, self.file)
    }

    pub fn org_repo(&self) -> String {
        format!("{}/{}", self.org, self.repo)
    }

    /// Path of this file inside the store, relative to the store directory:
    /// `<org>/<repo>/<file>`, one directory per name. Because `org` and `repo` are each
    /// one validated segment, this mapping is one-to-one.
    pub fn relative_path(&self) -> PathBuf {
        let mut p = PathBuf::new();
        p.push(&self.org);
        p.push(&self.repo);
        for seg in self.file.split('/') {
            p.push(seg);
        }
        p
    }
}

fn is_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-'
}

/// True when a path segment names a Windows reserved device (`CON`, `PRN`, `AUX`, `NUL`,
/// `COM1`-`COM9`, `LPT1`-`LPT9`), compared case-insensitively against the whole segment
/// and against the part before the first `.`, ignoring trailing spaces and dots, which
/// Windows drops.
fn is_windows_reserved(seg: &str) -> bool {
    let trimmed = seg.trim_end_matches([' ', '.']);
    let stem = trimmed
        .split('.')
        .next()
        .unwrap_or(trimmed)
        .trim_end_matches(' ');
    let upper = stem.to_ascii_uppercase();
    if matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL") {
        return true;
    }
    let bytes = upper.as_bytes();
    bytes.len() == 4
        && (upper.starts_with("COM") || upper.starts_with("LPT"))
        && (b'1'..=b'9').contains(&bytes[3])
}

/// Checks an `org` or `repo` name.
pub fn validate_name(kind: &str, name: &str) -> Result<()> {
    if name.is_empty() {
        bail!("{kind} name is empty");
    }
    if name.len() > MAX_NAME_LEN {
        bail!("{kind} name is longer than {MAX_NAME_LEN} characters");
    }
    if name == "." || name == ".." {
        bail!("{kind} name must not be '.' or '..'");
    }
    if !name.chars().all(is_name_char) {
        bail!("{kind} name {name:?} may only contain ASCII letters, digits, '.', '_' and '-'");
    }
    if is_windows_reserved(name) {
        bail!("{kind} name {name:?} is a reserved device name on Windows");
    }
    Ok(())
}

/// Checks a repository file path: clean relative segments separated by '/', ending in
/// `.gguf` (any case), with no `..`, backslash, colon, NUL or control characters.
pub fn validate_file(file: &str) -> Result<()> {
    if file.is_empty() {
        bail!("file name is empty");
    }
    if file.len() > MAX_FILE_LEN {
        bail!("file path is longer than {MAX_FILE_LEN} characters");
    }
    if file.starts_with('/') {
        bail!("file path {file:?} must be relative (no leading '/')");
    }
    if file.contains('\\') {
        bail!("file path {file:?} must not contain '\\\\'");
    }
    if file.contains(':') {
        bail!("file path {file:?} must not contain ':'");
    }
    if file.chars().any(|c| c.is_control() || c == '\0') {
        bail!("file path must not contain NUL or control characters");
    }
    for seg in file.split('/') {
        if seg.is_empty() {
            bail!("file path {file:?} has an empty path segment");
        }
        if seg == "." || seg == ".." {
            bail!("file path {file:?} must not contain '.' or '..' segments");
        }
        if seg.chars().any(char::is_whitespace) {
            bail!("file path {file:?} must not contain whitespace");
        }
        if is_windows_reserved(seg) {
            bail!("file path {file:?} uses the reserved device name {seg:?}");
        }
    }
    if !file.to_ascii_lowercase().ends_with(".gguf") {
        bail!("file {file:?} is not a .gguf file");
    }
    Ok(())
}

/// Checks a revision: `[A-Za-z0-9._/-]`, no `..`, no leading or trailing '/', no '//'.
pub fn validate_revision(rev: &str) -> Result<()> {
    if rev.is_empty() {
        bail!("revision is empty");
    }
    if rev.len() > MAX_REVISION_LEN {
        bail!("revision is longer than {MAX_REVISION_LEN} characters");
    }
    if !rev
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '/' | '-'))
    {
        bail!("revision {rev:?} may only contain ASCII letters, digits, '.', '_', '-' and '/'");
    }
    if rev.starts_with('/') || rev.ends_with('/') {
        bail!("revision {rev:?} must not start or end with '/'");
    }
    if rev.contains("//") {
        bail!("revision {rev:?} must not contain '//'");
    }
    if rev.split('/').any(|s| s == "." || s == "..") || rev.contains("..") {
        bail!("revision {rev:?} must not contain '..'");
    }
    if rev.ends_with(".lock") {
        bail!("revision {rev:?} must not end with '.lock'");
    }
    Ok(())
}

/// Parses `<org>/<repo>`.
pub fn parse_org_repo(s: &str) -> Result<(String, String)> {
    let mut parts = s.split('/');
    let (Some(org), Some(repo), None) = (parts.next(), parts.next(), parts.next()) else {
        bail!("repository {s:?} must look like <org>/<repo>");
    };
    validate_name("org", org)?;
    validate_name("repo", repo)?;
    Ok((org.to_string(), repo.to_string()))
}

/// Parses a canonical reference `<org>/<repo>:<file>`.
pub fn parse_canonical_ref(s: &str) -> Result<ModelRef> {
    let Some((org_repo, file)) = s.split_once(':') else {
        bail!("model reference {s:?} must look like <org>/<repo>:<file.gguf>");
    };
    let (org, repo) = parse_org_repo(org_repo)?;
    validate_file(file)?;
    Ok(ModelRef {
        org,
        repo,
        file: file.to_string(),
    })
}

/// What `artificer pull` was asked to fetch, after parsing its positional arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PullRequest {
    pub model: ModelRef,
    pub mmproj: Option<ModelRef>,
    pub revision: String,
    pub sha256: Option<String>,
}

/// Normalizes an optional `--sha256` pin to lowercase and checks it is 64 hex digits.
pub fn normalize_sha256(s: &str) -> Result<String> {
    let t = s.trim();
    let t = t.strip_prefix("sha256:").unwrap_or(t);
    if t.len() != 64 || !t.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("sha256 {s:?} must be 64 hexadecimal digits");
    }
    Ok(t.to_ascii_lowercase())
}

/// Parses the positional arguments of `pull` plus `--mmproj`, `--revision` and `--sha256`.
///
/// Accepted forms: `<org>/<repo> <file.gguf>` and `<org>/<repo>:<file.gguf>`.
/// `--mmproj` takes a file in the same repository, or `<org>/<repo>:<file.gguf>`.
pub fn parse_pull_args(
    positional: &[String],
    mmproj: Option<&str>,
    revision: Option<&str>,
    sha256: Option<&str>,
) -> Result<PullRequest> {
    let model = match positional {
        [one] => parse_canonical_ref(one).with_context(|| {
            format!("expected <org>/<repo>:<file.gguf> or <org>/<repo> <file.gguf>, got {one:?}")
        })?,
        [org_repo, file] => {
            if org_repo.contains(':') {
                bail!("give either <org>/<repo> <file.gguf> or <org>/<repo>:<file.gguf>, not both");
            }
            let (org, repo) = parse_org_repo(org_repo)?;
            validate_file(file)?;
            ModelRef {
                org,
                repo,
                file: file.clone(),
            }
        }
        [] => bail!("missing model: artificer pull <org>/<repo> <file.gguf>"),
        _ => bail!("too many arguments: artificer pull <org>/<repo> <file.gguf>"),
    };
    let mmproj = match mmproj {
        None => None,
        Some(m) if m.contains(':') => {
            let r = parse_canonical_ref(m).context("--mmproj")?;
            if r.org != model.org || r.repo != model.repo {
                bail!(
                    "--mmproj {m:?} names a different repository than {}",
                    model.org_repo()
                );
            }
            Some(r)
        }
        Some(m) => {
            validate_file(m).context("--mmproj")?;
            Some(ModelRef {
                org: model.org.clone(),
                repo: model.repo.clone(),
                file: m.to_string(),
            })
        }
    };
    if let Some(m) = &mmproj {
        if m.file == model.file {
            bail!("--mmproj names the same file as the model");
        }
    }
    let revision = revision.unwrap_or("main").to_string();
    validate_revision(&revision).context("--revision")?;
    let sha256 = sha256
        .map(normalize_sha256)
        .transpose()
        .context("--sha256")?;
    Ok(PullRequest {
        model,
        mmproj,
        revision,
        sha256,
    })
}

/// One pulled file recorded in the manifest.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ManifestEntry {
    #[serde(rename = "ref")]
    pub reference: String,
    pub org_repo: String,
    pub file: String,
    pub revision: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub relative_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_relative_path: Option<String>,
    pub pulled_at_unix: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Manifest {
    #[serde(default = "one")]
    pub version: u32,
    #[serde(default)]
    pub models: Vec<ManifestEntry>,
}

fn one() -> u32 {
    1
}

/// The store directory from the environment.
pub fn store_dir() -> Result<PathBuf> {
    if let Some(d) = std::env::var_os("ARTIFICER_MODELS_DIR") {
        if !d.is_empty() {
            return Ok(PathBuf::from(d));
        }
    }
    #[cfg(windows)]
    {
        if let Some(d) = std::env::var_os("LOCALAPPDATA") {
            if !d.is_empty() {
                return Ok(PathBuf::from(d).join("artificer").join("models"));
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(d) = std::env::var_os("XDG_CACHE_HOME") {
            let p = PathBuf::from(&d);
            if !d.is_empty() && p.is_absolute() {
                return Ok(p.join("artificer").join("models"));
            }
        }
    }
    if let Some(h) = std::env::var_os("HOME") {
        if !h.is_empty() {
            #[cfg(windows)]
            {
                return Ok(PathBuf::from(h)
                    .join("AppData")
                    .join("Local")
                    .join("artificer")
                    .join("models"));
            }
            #[cfg(not(windows))]
            {
                return Ok(PathBuf::from(h)
                    .join(".cache")
                    .join("artificer")
                    .join("models"));
            }
        }
    }
    #[cfg(windows)]
    if let Some(h) = std::env::var_os("USERPROFILE") {
        if !h.is_empty() {
            return Ok(PathBuf::from(h)
                .join("AppData")
                .join("Local")
                .join("artificer")
                .join("models"));
        }
    }
    bail!("cannot find the model store directory: set ARTIFICER_MODELS_DIR")
}

/// Checks that `rel` is a clean relative path and that no existing component of
/// `root/rel` is a symlink. Returns the joined path.
pub fn safe_join(root: &Path, rel: &Path) -> Result<PathBuf> {
    let mut out = root.to_path_buf();
    if let Ok(meta) = fs::symlink_metadata(root) {
        if meta.file_type().is_symlink() {
            bail!("model store directory is a symlink; refusing to use it");
        }
    }
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg.to_string_lossy();
                if s == "." || s == ".." || s.contains('\\') || s.contains(':') {
                    bail!("unsafe path segment {s:?} in model store path");
                }
                out.push(seg);
            }
            _ => bail!(
                "model store path {} is not a clean relative path",
                rel.display()
            ),
        }
    }
    // Walk the existing prefix and refuse symlinks.
    let mut probe = root.to_path_buf();
    for comp in rel.components() {
        if let Component::Normal(seg) = comp {
            probe.push(seg);
            if let Ok(meta) = fs::symlink_metadata(&probe) {
                if meta.file_type().is_symlink() {
                    bail!("model store path {} crosses a symlink", rel.display());
                }
            }
        }
    }
    if !out.starts_with(root) {
        bail!("model store path {} escapes the store", rel.display());
    }
    Ok(out)
}

/// Reads `manifest.json`. A missing manifest is an empty store.
pub fn read_manifest(store: &Path) -> Result<Manifest> {
    let path = safe_join(store, Path::new(MANIFEST_FILE))?;
    let meta = match fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Manifest::default()),
        Err(e) => return Err(e).context("reading the model store manifest"),
    };
    if meta.len() > MAX_MANIFEST_BYTES {
        bail!("model store manifest is larger than {MAX_MANIFEST_BYTES} bytes");
    }
    let bytes = fs::read(&path).context("reading the model store manifest")?;
    let manifest: Manifest =
        serde_json::from_slice(&bytes).context("model store manifest.json is not valid")?;
    // Every stored relative path must still be safe.
    for m in &manifest.models {
        check_relative(&m.relative_path)?;
        if let Some(p) = &m.mmproj_relative_path {
            check_relative(p)?;
        }
    }
    Ok(manifest)
}

fn check_relative(rel: &str) -> Result<()> {
    if rel.is_empty() || rel.starts_with('/') || rel.contains('\\') || rel.contains(':') {
        bail!("model store manifest has an unsafe path {rel:?}");
    }
    for seg in rel.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." || seg.chars().any(char::is_control) {
            bail!("model store manifest has an unsafe path {rel:?}");
        }
    }
    Ok(())
}

/// Writes `manifest.json` atomically: temporary file, `sync_all`, rename.
pub fn write_manifest(store: &Path, manifest: &Manifest) -> Result<()> {
    fs::create_dir_all(store).context("creating the model store directory")?;
    let path = safe_join(store, Path::new(MANIFEST_FILE))?;
    let tmp = safe_join(store, Path::new("manifest.json.tmp"))?;
    let mut bytes = serde_json::to_vec_pretty(manifest)?;
    bytes.push(b'\n');
    {
        let mut f = fs::File::create(&tmp).context("writing the model store manifest")?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    replace_file(&tmp, &path).context("updating the model store manifest")?;
    Ok(())
}

/// Renames `from` over `to`, replacing `to` if it exists (Windows rename does not replace).
pub fn replace_file(from: &Path, to: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        if to.exists() {
            fs::remove_file(to)?;
        }
    }
    fs::rename(from, to)
}

/// Formats a byte count as MiB or GiB.
pub fn human_size(bytes: u64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else {
        format!("{:.1} MiB", b / MIB)
    }
}

/// `artificer ls`.
pub fn list(store: &Path, out: &mut dyn Write) -> Result<()> {
    let manifest = read_manifest(store)?;
    if manifest.models.is_empty() {
        writeln!(
            out,
            "No models pulled yet. Use `artificer pull <org>/<repo> <file.gguf>` to download one."
        )?;
        return Ok(());
    }
    let mut rows: Vec<[String; 4]> = Vec::new();
    for m in &manifest.models {
        let short: String = m.sha256.chars().take(12).collect();
        rows.push([
            m.reference.clone(),
            human_size(m.size_bytes),
            short,
            m.mmproj_ref.clone().unwrap_or_else(|| "-".to_string()),
        ]);
    }
    let header = ["REF", "SIZE", "SHA256", "MMPROJ"];
    let mut widths = header.map(str::len);
    for r in &rows {
        for i in 0..4 {
            widths[i] = widths[i].max(r[i].len());
        }
    }
    let print_row = |out: &mut dyn Write, r: &[String; 4]| -> std::io::Result<()> {
        writeln!(
            out,
            "{:<w0$}  {:<w1$}  {:<w2$}  {}",
            r[0],
            r[1],
            r[2],
            r[3],
            w0 = widths[0],
            w1 = widths[1],
            w2 = widths[2]
        )
    };
    print_row(out, &header.map(str::to_string))?;
    for r in &rows {
        print_row(out, r)?;
    }
    Ok(())
}

/// Finds the entry a user reference names. Accepts the canonical `<org>/<repo>:<file>`,
/// `<org>/<repo>/<file>`, a bare file name, or a bare `<org>/<repo>` when exactly one
/// entry matches.
pub fn find_entry<'a>(manifest: &'a Manifest, query: &str) -> Result<&'a ManifestEntry> {
    if query.is_empty() {
        bail!("empty model reference");
    }
    if query.contains('\\') || query.contains("..") || query.chars().any(char::is_control) {
        bail!("invalid model reference {query:?}");
    }
    if let Some(e) = manifest.models.iter().find(|m| m.reference == query) {
        return Ok(e);
    }
    let matches: Vec<&ManifestEntry> = manifest
        .models
        .iter()
        .filter(|m| {
            m.file == query
                || format!("{}/{}", m.org_repo, m.file) == query
                || m.org_repo == query
                || m.mmproj_ref.as_deref() == Some(query)
        })
        .collect();
    match matches.len() {
        1 => Ok(matches[0]),
        0 => bail!("no pulled model matches {query:?} (see `artificer ls`)"),
        n => bail!(
            "{query:?} matches {n} pulled models; use the full <org>/<repo>:<file.gguf> reference"
        ),
    }
}

/// Stored path of the file a query names. A query that names a companion projector
/// resolves to the projector file.
pub fn entry_path(store: &Path, manifest: &Manifest, query: &str) -> Result<PathBuf> {
    let e = find_entry(manifest, query)?;
    let rel = if e.reference != query && e.mmproj_ref.as_deref() == Some(query) {
        e.mmproj_relative_path
            .clone()
            .ok_or_else(|| anyhow!("pulled model {} has no stored projector path", e.reference))?
    } else {
        e.relative_path.clone()
    };
    let path = safe_join(store, Path::new(&rel))?;
    if !path.is_file() {
        bail!(
            "pulled model {} is listed but its file is missing; pull it again",
            e.reference
        );
    }
    Ok(path)
}

/// Resolves a `run`/`serve` model or `--mmproj` argument. An existing filesystem path is
/// returned unchanged. Otherwise the store is searched; if nothing matches, the original
/// argument is returned so the usual "file not found" error is reported, unless the
/// argument is written as a reference (`<org>/<repo>:<file>`) that does not exist.
pub fn resolve_arg(arg: PathBuf) -> Result<PathBuf> {
    if arg.exists() {
        return Ok(arg);
    }
    let Some(text) = arg.to_str() else {
        return Ok(arg);
    };
    let store = match store_dir() {
        Ok(s) => s,
        Err(_) => return Ok(arg),
    };
    if !store.is_dir() {
        if text.contains(':') && parse_canonical_ref(text).is_ok() {
            bail!(
                "no pulled model matches {text:?}; the model store is empty (see `artificer pull`)"
            );
        }
        return Ok(arg);
    }
    let manifest = read_manifest(&store)?;
    match entry_path(&store, &manifest, text) {
        Ok(p) => Ok(p),
        Err(e) => {
            if text.contains(':') {
                // Looks like a reference: report why it did not resolve.
                if parse_canonical_ref(text).is_err() && !text.contains("..") {
                    return Ok(arg);
                }
                return Err(e);
            }
            if manifest
                .models
                .iter()
                .any(|m| m.file == text || m.org_repo == text)
            {
                return Err(e);
            }
            Ok(arg)
        }
    }
}

/// `artificer rm <ref>`. Removes the model file, its partial download if any, its
/// companion projector when no other entry uses it, and the manifest entry.
pub fn remove(store: &Path, query: &str, out: &mut dyn Write) -> Result<()> {
    if query.contains('\\') || query.contains("..") || query.chars().any(char::is_control) {
        bail!("invalid model reference {query:?}");
    }
    let mut manifest = read_manifest(store)?;
    let entry = find_entry(&manifest, query)?.clone();
    let idx = manifest
        .models
        .iter()
        .position(|m| m.reference == entry.reference)
        .ok_or_else(|| anyhow!("no pulled model matches {query:?}"))?;
    manifest.models.remove(idx);

    let mut victims = vec![entry.relative_path.clone()];
    if let Some(mp) = &entry.mmproj_relative_path {
        let still_used = manifest.models.iter().any(|m| {
            &m.relative_path == mp || m.mmproj_relative_path.as_deref() == Some(mp.as_str())
        });
        if !still_used {
            victims.push(mp.clone());
        }
    }
    for rel in &victims {
        let path = safe_join(store, Path::new(rel))?;
        for p in [path.clone(), with_suffix(&path, ".part")] {
            match fs::symlink_metadata(&p) {
                Ok(meta) if meta.is_file() || meta.file_type().is_symlink() => {
                    if meta.file_type().is_symlink() {
                        bail!("refusing to remove symlink {}", rel);
                    }
                    fs::remove_file(&p).with_context(|| format!("removing {rel}"))?;
                }
                _ => {}
            }
        }
        remove_empty_parents(store, &path);
    }
    write_manifest(store, &manifest)?;
    writeln!(out, "removed {}", entry.reference)?;
    Ok(())
}

/// Removes the directories that held `file`, from its parent upward, while they are empty
/// and strictly inside `store`. Stops at the first directory that is not empty, is a
/// symlink, or cannot be removed, and never removes the store directory itself.
fn remove_empty_parents(store: &Path, file: &Path) {
    let mut dir = file.parent();
    while let Some(d) = dir {
        if d == store || d.parent().is_none() || !d.starts_with(store) {
            break;
        }
        match fs::symlink_metadata(d) {
            Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {}
            _ => break,
        }
        // `remove_dir` only succeeds on an empty directory.
        if fs::remove_dir(d).is_err() {
            break;
        }
        dir = d.parent();
    }
}

/// Appends a suffix to a path's file name.
pub fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_path_nests_org_and_repo_without_collisions() {
        let a = parse_canonical_ref("a--b/c:m.gguf").unwrap();
        let b = parse_canonical_ref("a/b--c:m.gguf").unwrap();
        assert_eq!(
            a.relative_path(),
            Path::new("a--b").join("c").join("m.gguf")
        );
        assert_eq!(
            b.relative_path(),
            Path::new("a").join("b--c").join("m.gguf")
        );
        assert_ne!(a.relative_path(), b.relative_path());
        let c = parse_canonical_ref("a-/b:m.gguf").unwrap();
        let d = parse_canonical_ref("a/-b:m.gguf").unwrap();
        assert_ne!(c.relative_path(), d.relative_path());
        let e = parse_canonical_ref("org/repo:Q4_K_M/m.gguf").unwrap();
        assert_eq!(
            e.relative_path(),
            Path::new("org").join("repo").join("Q4_K_M").join("m.gguf")
        );
    }

    #[test]
    fn windows_reserved_device_names_are_rejected() {
        for name in [
            "CON",
            "prn",
            "Aux",
            "nul",
            "COM1",
            "com9",
            "LPT1",
            "lpt9",
            "NUL.gguf",
            "con.txt",
            "COM1.part",
            "nul.",
            "NUL..",
        ] {
            assert!(validate_name("org", name).is_err(), "org {name:?}");
            assert!(validate_name("repo", name).is_err(), "repo {name:?}");
            assert!(
                parse_org_repo(&format!("{name}/repo")).is_err(),
                "org {name:?}"
            );
            assert!(
                parse_org_repo(&format!("org/{name}")).is_err(),
                "repo {name:?}"
            );
        }
        for file in [
            "NUL.gguf",
            "con.gguf",
            "COM1.gguf",
            "lpt9.gguf",
            "aux.Q4.gguf",
            "PRN/m.gguf",
            "sub/nul.gguf",
        ] {
            assert!(validate_file(file).is_err(), "file {file:?}");
        }
        for name in [
            "CONSOLE",
            "COM0",
            "COM10",
            "LPT0",
            "NULL",
            "AUXILIARY",
            "org",
        ] {
            assert!(validate_name("org", name).is_ok(), "org {name:?}");
        }
        for file in ["console.gguf", "com10.gguf", "null.gguf", "m.gguf"] {
            assert!(validate_file(file).is_ok(), "file {file:?}");
        }
    }
}
