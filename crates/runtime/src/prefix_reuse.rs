//! KV-prefix reuse across generations: the pure planning rules and the off switch.
//!
//! The engine keeps a token log of exactly the ids whose K/V rows (and, for a hybrid model,
//! SSM state) are in its caches. On the next generation [`plan_prefix_reuse`] decides how many
//! leading positions of the new prompt can be kept; only the rest is prefilled.
//!
//! - Pure attention models: keep the longest common prefix of the log and the new prompt,
//!   capped at `prompt.len() - 1` so the last prompt token is always evaluated and produces the
//!   logits the first sample is drawn from. The KV cache is truncated to that length.
//! - Hybrid models (Mamba-2 SSM layers): the recurrent SSM state is a running state, not
//!   per-position rows, so it cannot be rolled back. Reuse only when the new prompt strictly
//!   extends the whole log; any divergence, truncation or identical re-send starts cold.
//! - CPU only. On CUDA the engine always starts cold (see [`prefix_reuse_allowed`]).
//! - Off switch: `ARTIFICER_KV_PREFIX_REUSE=0` (or `false` / `off` / `no`) for the server;
//!   the engine itself starts with reuse off until [`crate::Engine::set_prefix_reuse`] turns it on.

use crate::BackendKind;

/// Server off switch for KV-prefix reuse. Only `0` / `false` / `off` / `no` (trimmed,
/// case-insensitive) turn it off; unset or anything else leaves it on.
pub const PREFIX_REUSE_ENV: &str = "ARTIFICER_KV_PREFIX_REUSE";

/// Parse a [`PREFIX_REUSE_ENV`] value (`None` = unset): `true` means reuse is on.
pub fn parse_prefix_reuse_env(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) => !matches!(v.as_str(), "0" | "false" | "off" | "no"),
        None => true,
    }
}

/// [`parse_prefix_reuse_env`] applied to the process environment.
pub fn prefix_reuse_from_env() -> bool {
    parse_prefix_reuse_env(std::env::var(PREFIX_REUSE_ENV).ok().as_deref())
}

/// Backends that may reuse a cached prefix. CUDA is excluded: its device KV length and
/// device SSM state are not rolled back by this code path, so it always starts cold.
pub fn prefix_reuse_allowed(kind: BackendKind) -> bool {
    kind == BackendKind::Cpu
}

/// How many leading positions of `prompt` can be kept from a cache holding `cached`
/// (0 = start cold). `hybrid` is set for models with SSM layers (strict extension only).
pub fn plan_prefix_reuse(cached: &[u32], prompt: &[u32], hybrid: bool) -> usize {
    if cached.is_empty() || prompt.len() < 2 {
        return 0;
    }
    let common = cached
        .iter()
        .zip(prompt.iter())
        .take_while(|(a, b)| a == b)
        .count();
    if hybrid {
        // Whole log matched and at least one new token follows; never a partial rollback.
        if common == cached.len() && cached.len() < prompt.len() {
            cached.len()
        } else {
            0
        }
    } else {
        common.min(prompt.len() - 1)
    }
}

/// Reuse counters of one engine (they go with the engine on a model swap).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixReuseStats {
    /// Generations that kept a cached prefix.
    pub hits: u64,
    /// Generations with reuse active that started cold (no usable prefix).
    pub misses: u64,
    /// Prompt positions kept from the cache, summed over all hits.
    pub reused_tokens_total: u64,
    /// Positions kept by the most recent generation (0 on a miss or with reuse off).
    pub last_reused: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_parsing_only_explicit_off_values_disable() {
        assert!(parse_prefix_reuse_env(None));
        assert!(parse_prefix_reuse_env(Some("1")));
        assert!(parse_prefix_reuse_env(Some("")));
        assert!(parse_prefix_reuse_env(Some("yes")));
        for off in ["0", "false", "off", "no", " OFF ", "False"] {
            assert!(!parse_prefix_reuse_env(Some(off)), "{off}");
        }
    }

    #[test]
    fn cuda_never_reuses() {
        assert!(prefix_reuse_allowed(BackendKind::Cpu));
        assert!(!prefix_reuse_allowed(BackendKind::Cuda));
    }

    #[test]
    fn attention_keeps_common_prefix_capped_below_prompt_len() {
        let cached = [5, 6, 7, 8, 9];
        // Extension: whole log kept.
        assert_eq!(
            plan_prefix_reuse(&cached, &[5, 6, 7, 8, 9, 10, 11], false),
            5
        );
        // Edited earlier turn: common prefix only.
        assert_eq!(plan_prefix_reuse(&cached, &[5, 6, 1, 8, 9, 10], false), 2);
        // Miss.
        assert_eq!(plan_prefix_reuse(&cached, &[1, 2, 3], false), 0);
        // Identical re-send: the last token is re-evaluated.
        assert_eq!(plan_prefix_reuse(&cached, &cached, false), 4);
        // Shorter prompt that is a prefix of the log (truncation / regenerate).
        assert_eq!(plan_prefix_reuse(&cached, &[5, 6, 7], false), 2);
        // Empty log, empty or one-token prompt.
        assert_eq!(plan_prefix_reuse(&[], &[5, 6], false), 0);
        assert_eq!(plan_prefix_reuse(&cached, &[5], false), 0);
        assert_eq!(plan_prefix_reuse(&cached, &[], false), 0);
    }

    #[test]
    fn hybrid_reuses_only_strict_extensions() {
        let cached = [5, 6, 7, 8, 9];
        assert_eq!(plan_prefix_reuse(&cached, &[5, 6, 7, 8, 9, 10], true), 5);
        // Identical re-send, truncation and divergence: cold, never a partial rollback.
        assert_eq!(plan_prefix_reuse(&cached, &cached, true), 0);
        assert_eq!(plan_prefix_reuse(&cached, &[5, 6, 7], true), 0);
        assert_eq!(plan_prefix_reuse(&cached, &[5, 6, 7, 8, 1, 10], true), 0);
        assert_eq!(plan_prefix_reuse(&cached, &[1, 6, 7, 8, 9, 10], true), 0);
    }
}
