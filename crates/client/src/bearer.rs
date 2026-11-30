//! Optional `Authorization: Bearer` for a server started with `--api-key` / `ARTIFICER_API_KEY`
//! (0.1.2, desktop key option L2). The token is never printed: `Debug` is redacted, there is no
//! `Display`, and the setter's error never echoes it. Only visible ASCII is accepted, so the
//! value can never break the request head (no CR/LF header injection).

/// A bearer token held by a [`crate::Client`]. Its bytes are overwritten when it is dropped
/// (best effort; copies the OS or allocator made earlier are out of reach).
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Bearer(String);

impl Bearer {
    /// `None` for an empty value or one with any byte outside visible ASCII (`0x21..=0x7E`).
    pub(crate) fn new(token: &str) -> Option<Self> {
        if token.is_empty() || !token.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
            return None;
        }
        Some(Self(token.to_string()))
    }

    /// The header line, CRLF included.
    fn header_line(&self) -> String {
        format!("Authorization: Bearer {}\r\n", self.0)
    }
}

impl std::fmt::Debug for Bearer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Bearer(<redacted>)")
    }
}

impl Drop for Bearer {
    fn drop(&mut self) {
        let mut bytes = std::mem::take(&mut self.0).into_bytes();
        bytes.iter_mut().for_each(|b| *b = 0);
        // Keep the zeroing from being optimised away as a dead store (best effort, no unsafe).
        std::hint::black_box(&mut bytes);
    }
}

/// `request` (a full head + body from [`crate::build_http_request`]) with the bearer header
/// added at the end of the head. Without a bearer the bytes are returned unchanged.
pub(crate) fn with_bearer(mut request: Vec<u8>, bearer: Option<&Bearer>) -> Vec<u8> {
    let Some(bearer) = bearer else {
        return request;
    };
    if let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n") {
        let at = end + 2; // after the last header's CRLF, before the blank line
        let line = bearer.header_line();
        request.splice(at..at, line.into_bytes());
    }
    request
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_visible_ascii_tokens_are_accepted() {
        assert!(Bearer::new("s3cret-key").is_some());
        assert!(Bearer::new("-s3cr3t").is_some());
        for bad in [
            "",
            "a b",
            "a\r\nX-Evil: 1",
            "tab\there",
            "é",
            "trail ",
            "\u{7f}",
        ] {
            assert!(Bearer::new(bad).is_none(), "{bad:?}");
        }
    }

    #[test]
    fn debug_never_shows_the_token() {
        let b = Bearer::new("s3cret-key").unwrap();
        let shown = format!("{b:?} {:?}", Some(b.clone()));
        assert!(!shown.contains("s3cret"), "{shown}");
        assert!(shown.contains("redacted"));
    }

    #[test]
    fn the_header_goes_at_the_end_of_the_head_and_the_body_is_untouched() {
        let req = crate::build_http_request("127.0.0.1:8080", "POST", "/mcp", Some(b"{}"));
        assert_eq!(with_bearer(req.clone(), None), req);
        let b = Bearer::new("tok").unwrap();
        let out = String::from_utf8(with_bearer(req, Some(&b))).unwrap();
        assert_eq!(
            out,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nAccept: application/json\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: 2\r\nAuthorization: Bearer tok\r\n\r\n{}"
        );
        let get = crate::build_http_request("h:1", "GET", "/v1/models", None);
        let out = String::from_utf8(with_bearer(get, Some(&b))).unwrap();
        assert!(out.ends_with("Connection: close\r\nAuthorization: Bearer tok\r\n\r\n"));
    }

    /// Every request of a client with a token carries it (plain and SSE paths share the head).
    #[test]
    fn a_client_with_a_token_sends_it_and_its_errors_never_show_it() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 1024];
            while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = s.read(&mut chunk).unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            let body = r#"{"error":"missing or invalid API key"}"#;
            let _ = write!(
                s,
                "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            String::from_utf8_lossy(&buf).into_owned()
        });
        let mut c = crate::Client::with_base_url(format!("http://127.0.0.1:{port}")).unwrap();
        assert!(!c.has_bearer_token());
        let bad = c.set_bearer_token("bad\r\nX: y").unwrap_err().to_string();
        assert!(!bad.contains("bad") && !bad.contains("X: y"), "{bad}");
        assert!(!c.has_bearer_token());
        c.set_bearer_token("s3cret-key").unwrap();
        assert!(c.has_bearer_token());
        assert!(!format!("{c:?}").contains("s3cret"));
        let err = c.loaded_model().unwrap_err();
        assert!(
            matches!(err, crate::ClientError::Status { status: 401, .. }),
            "{err}"
        );
        assert!(!err.to_string().contains("s3cret"));
        let req = server.join().unwrap();
        assert!(req.starts_with("GET /v1/models HTTP/1.1\r\n"), "{req}");
        assert!(
            req.contains("\r\nAuthorization: Bearer s3cret-key\r\n"),
            "{req}"
        );
    }
}
