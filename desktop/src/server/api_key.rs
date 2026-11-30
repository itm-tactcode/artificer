//! Desktop key option L2 (0.1.2): the app reads `ARTIFICER_API_KEY` from its own
//! environment once and, when the server on the reuse address (`127.0.0.1:8080`) asks for a
//! key (`401` without it, after an Artificer-shaped `/health`), sends it as
//! `Authorization: Bearer` on the reuse check and on every client call to that server. The
//! built-in server never gets it (it has no key). The check is a shape check, not proof of who
//! answers: whatever program answers on that port in that shape would get the key.
//!
//! - Never saved, logged or shown: no `Display`, a redacted `Debug`, no `Serialize`, and no
//!   error text built from it. Its bytes are zeroed on drop (best effort).
//! - No comparison happens here; the server compares in constant time (`security.rs` `ct_eq`).
//! - There is no Options key field (that needs OS keychain storage; deferred).

use std::ffi::OsString;
use std::sync::OnceLock;

/// The variable the app reads (the same one `artificer serve` reads).
pub const ENV: &str = "ARTIFICER_API_KEY";

/// The key from the environment. `usable` is false for a value the client would refuse to put
/// in a header (not UTF-8, or anything outside visible ASCII); such a key is never sent. A
/// keyed server is then reported as `key-unusable` (a distinct line from C9, in the same
/// P5/P6 HEALTH hint slot and style; nothing new is drawn).
pub struct ApiKey {
    value: String,
    usable: bool,
}

impl ApiKey {
    /// `None` when the variable is unset or empty.
    pub fn from_value(raw: Option<OsString>) -> Option<Self> {
        let raw = raw?;
        if raw.is_empty() {
            return None;
        }
        Some(match raw.into_string() {
            Ok(value) => {
                let usable = value.bytes().all(|b| (0x21..=0x7e).contains(&b));
                Self { value, usable }
            }
            Err(_) => Self {
                value: String::new(),
                usable: false,
            },
        })
    }

    /// Put the key on `client` as its bearer token. False when the key isn't usable (nothing
    /// is set, nothing is printed).
    pub fn apply(&self, client: &mut artificer_client::Client) -> bool {
        self.usable && client.set_bearer_token(&self.value).is_ok()
    }
}

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey(<redacted>)")
    }
}

impl Drop for ApiKey {
    fn drop(&mut self) {
        let mut bytes = std::mem::take(&mut self.value).into_bytes();
        bytes.iter_mut().for_each(|b| *b = 0);
        std::hint::black_box(&mut bytes);
    }
}

static FROM_ENV: OnceLock<Option<ApiKey>> = OnceLock::new();

/// `ARTIFICER_API_KEY`, read once per app run.
pub fn from_env() -> Option<&'static ApiKey> {
    FROM_ENV
        .get_or_init(|| ApiKey::from_value(std::env::var_os(ENV)))
        .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_or_empty_is_no_key() {
        assert!(ApiKey::from_value(None).is_none());
        assert!(ApiKey::from_value(Some(OsString::new())).is_none());
    }

    #[test]
    fn a_key_is_applied_only_when_it_is_visible_ascii() {
        let mut c = artificer_client::Client::new();
        let k = ApiKey::from_value(Some("s3cret-key".into())).unwrap();
        assert!(k.apply(&mut c) && c.has_bearer_token());
        for bad in ["a b", "x\r\ny", "é"] {
            let mut c = artificer_client::Client::new();
            let k = ApiKey::from_value(Some(bad.into())).unwrap();
            assert!(!k.apply(&mut c), "{bad:?}");
            assert!(!c.has_bearer_token());
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_non_utf8_key_is_present_but_never_sent() {
        use std::os::unix::ffi::OsStringExt;
        let k = ApiKey::from_value(Some(OsString::from_vec(vec![0x66, 0xff]))).unwrap();
        let mut c = artificer_client::Client::new();
        assert!(!k.apply(&mut c));
    }

    #[test]
    fn debug_is_redacted() {
        let k = ApiKey::from_value(Some("s3cret-key".into())).unwrap();
        let shown = format!("{k:?} {:?}", Some(&k));
        assert!(!shown.contains("s3cret"), "{shown}");
    }
}
