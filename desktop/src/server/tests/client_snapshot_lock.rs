//! 0.1.2: [`Runtime::client`] must snapshot the active server, serial
//! and `reuse_key` under one lock. If those are read in three lock steps, a
//! swap of the active server in between can attach the API key to a built-in
//! server's client. New test only; it reuses the helpers of `server::tests`.

use super::*;
use crate::server::api_key::ApiKey;

const KEY: &str = "snapshot-s3cret-key";

fn leak_key(value: &str) -> &'static ApiKey {
    Box::leak(Box::new(ApiKey::from_value(Some(value.into())).unwrap()))
}

fn dummy_builtin(endpoint: &str) -> Thread {
    Thread {
        endpoint: endpoint.to_string(),
        shutdown: Shutdown::default(),
        ready: Arc::new(AtomicBool::new(true)),
        done: Arc::new((Mutex::new(None), Condvar::new())),
        handle: None,
        dead: false,
    }
}

struct ClearGap;
impl Drop for ClearGap {
    fn drop(&mut self) {
        crate::server::set_client_gap(None);
    }
}

#[test]
fn client_does_not_attach_the_key_to_a_builtin_server_if_active_swaps_mid_call() {
    let _clear = ClearGap;
    // A reused keyed server has the key armed. Mid-call, the test hook swaps
    // `active` to a built-in server at a different address (same interleaving
    // as three separate lock acquisitions). The returned client must not carry
    // the key to that built-in address.
    let reused = "127.0.0.1:18080";
    let builtin = "127.0.0.1:19090";
    let (_events, emit) = recorder();
    let rt = Runtime::new(
        reused,
        real_bind(),
        fake_serve(Arc::default(), Arc::default()),
        emit,
    )
    .with_key(leak_key(KEY));
    {
        let mut st = lock(&rt.state);
        st.active = Active::Reused(reused.to_string());
        st.reuse_key = true;
        st.serial = 1;
    }
    assert!(rt.client().has_bearer_token());
    assert_eq!(rt.client().base_url(), format!("http://{reused}"));

    let state = Arc::clone(&rt.state);
    let builtin_addr = builtin.to_string();
    crate::server::set_client_gap(Some(Arc::new(move || {
        let mut st = lock(&state);
        st.active = Active::Builtin(dummy_builtin(&builtin_addr));
        st.serial = st.serial.wrapping_add(1);
    })));

    let c = rt.client();
    let builtin_url = format!("http://{builtin}");
    assert!(
        !(c.has_bearer_token() && c.base_url() == builtin_url),
        "the key was attached to the built-in server at {}; reused was {reused}",
        c.base_url()
    );
    assert_eq!(
        c.base_url(),
        format!("http://{reused}"),
        "the client must keep the snapshotted reused server"
    );
    assert!(
        c.has_bearer_token(),
        "the snapshotted reused server still had the key"
    );
}
