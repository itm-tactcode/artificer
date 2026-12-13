//! KV-prefix reuse: server wiring that needs no model (the engine-side behavior is covered
//! by `crates/runtime/tests/kv_prefix_reuse.rs` on synthetic models).

use artificer_runtime::{parse_prefix_reuse_env, GenerateTimings, PREFIX_REUSE_ENV};

use crate::routes::{timings_json, timings_json_with_reuse};

#[test]
fn timings_report_reused_prompt_tokens_additively() {
    let t = GenerateTimings {
        prefill_tokens: 12,
        prefill_ms: 40.0,
        decode_tokens: 3,
        decode_ms: 30.0,
    };
    let base = timings_json(&t);
    let j = timings_json_with_reuse(&t, 88);
    assert_eq!(j["reused_prompt_tokens"], 88);
    // Every existing key is unchanged.
    for (k, v) in base.as_object().unwrap() {
        assert_eq!(&j[k.as_str()], v, "{k}");
    }
    assert_eq!(
        j.as_object().unwrap().len(),
        base.as_object().unwrap().len() + 1
    );
    assert_eq!(timings_json_with_reuse(&t, 0)["reused_prompt_tokens"], 0);
}

#[test]
fn off_switch_name_and_values() {
    assert_eq!(PREFIX_REUSE_ENV, "ARTIFICER_KV_PREFIX_REUSE");
    assert!(parse_prefix_reuse_env(None), "on by default for the server");
    assert!(!parse_prefix_reuse_env(Some("0")));
    assert!(!parse_prefix_reuse_env(Some("off")));
}
