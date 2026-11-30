//! The window's Options (0.1.2), kept after restart in `settings.json` in the app's config
//! folder (`ARTIFICER_SETTINGS_DIR` overrides it; tests use a temp dir). No chat content is
//! stored. A missing or unreadable file, or one that isn't a JSON object, loads the
//! defaults. Otherwise each field falls back on its own: a field that is missing, has the
//! wrong type or an unknown value gets its default and the other fields are kept.
//!
//! `overflow` is stored as `auto | compress | drop`: `auto` (the default, and what a first
//! run saves) means Compress when the loaded model runs on CUDA and Drop on CPU, resolved by
//! the window each time a model loads, so a CPU-only first run still gets Compress on a
//! CUDA model later. Prefix-cache and kill-switch settings are not part of this file.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const FILE_NAME: &str = "settings.json";
pub const DIR_ENV: &str = "ARTIFICER_SETTINGS_DIR";

/// Lowest manual `max_tokens` the box takes (the top is half the loaded model's context).
pub const MIN_MAX_TOKENS: u32 = 16;

/// Lowest summary-budget override the box takes (the top is 20% of the loaded model's
/// context). Empty (`None`) keeps the default `min(15% of n_ctx, 2048, room left)`.
pub const MIN_SUMMARY_BUDGET: u32 = 128;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Enter sends (Shift+Enter adds a line). Off: Ctrl+Enter (Cmd+Enter on macOS) sends.
    pub enter_to_send: bool,
    /// `short | medium | long`.
    pub reply_length: String,
    /// The manual max-tokens box; `None` uses the preset. Clamped per model by the window,
    /// never overwritten here.
    pub max_tokens: Option<u32>,
    /// `auto | compress | drop`.
    pub overflow: String,
    /// Advanced (Options, "More"): the summary-budget override; `None` is the default
    /// formula. Clamped per model by the window, never overwritten here.
    pub summary_budget: Option<u32>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            enter_to_send: true,
            reply_length: "medium".into(),
            max_tokens: None,
            overflow: "auto".into(),
            summary_budget: None,
        }
    }
}

impl Settings {
    /// Unknown values back to their defaults.
    pub fn sanitized(mut self) -> Self {
        let d = Settings::default();
        if !matches!(self.reply_length.as_str(), "short" | "medium" | "long") {
            self.reply_length = d.reply_length;
        }
        if !matches!(self.overflow.as_str(), "auto" | "compress" | "drop") {
            self.overflow = d.overflow;
        }
        if self.max_tokens.is_some_and(|n| n < MIN_MAX_TOKENS) {
            self.max_tokens = None;
        }
        if self.summary_budget.is_some_and(|n| n < MIN_SUMMARY_BUDGET) {
            self.summary_budget = None;
        }
        self
    }
}

/// Where the file lives: `$ARTIFICER_SETTINGS_DIR`, else the app config folder.
pub fn dir(app_config_dir: Option<PathBuf>) -> Option<PathBuf> {
    match std::env::var_os(DIR_ENV) {
        Some(d) if !d.is_empty() => Some(PathBuf::from(d)),
        _ => app_config_dir,
    }
}

/// The saved settings, or the defaults when the file is missing or corrupt. Field by
/// field: a field that is missing or has the wrong type (or an unknown value) falls back to
/// its own default and the others are kept.
pub fn load_from(dir: &Path) -> Settings {
    let Ok(text) = std::fs::read_to_string(dir.join(FILE_NAME)) else {
        return Settings::default();
    };
    let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(&text)
    else {
        return Settings::default();
    };
    fn field<T: serde::de::DeserializeOwned>(
        map: &serde_json::Map<String, serde_json::Value>,
        key: &str,
    ) -> Option<T> {
        map.get(key)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
    }
    let d = Settings::default();
    Settings {
        enter_to_send: field(&map, "enter_to_send").unwrap_or(d.enter_to_send),
        reply_length: field(&map, "reply_length").unwrap_or(d.reply_length),
        max_tokens: field::<Option<u32>>(&map, "max_tokens").flatten(),
        overflow: field(&map, "overflow").unwrap_or(d.overflow),
        summary_budget: field::<Option<u32>>(&map, "summary_budget").flatten(),
    }
    .sanitized()
}

/// Put `tmp` in place of `dest`. On Windows a rename can fail for a moment while another
/// process (an indexer, an antivirus scan) holds the file: retry once after a short pause.
fn replace(tmp: &Path, dest: &Path) -> std::io::Result<()> {
    match std::fs::rename(tmp, dest) {
        Err(e) if cfg!(windows) && locked(&e) => {
            std::thread::sleep(std::time::Duration::from_millis(50));
            std::fs::rename(tmp, dest)
        }
        other => other,
    }
}

/// Permission denied, or Windows ERROR_SHARING_VIOLATION (32) / ERROR_LOCK_VIOLATION (33).
fn locked(e: &std::io::Error) -> bool {
    e.kind() == std::io::ErrorKind::PermissionDenied || matches!(e.raw_os_error(), Some(32 | 33))
}

/// Write the settings (sanitized) atomically: a temp file in the same folder, synced to
/// disk, then renamed over `settings.json`.
pub fn save_to(dir: &Path, settings: &Settings) -> Result<Settings, String> {
    let s = settings.clone().sanitized();
    std::fs::create_dir_all(dir).map_err(|e| format!("settings folder: {e}"))?;
    let json = serde_json::to_string_pretty(&s).map_err(|e| e.to_string())?;
    let tmp = dir.join(format!("{FILE_NAME}.tmp"));
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp).map_err(|e| format!("settings: {e}"))?;
        f.write_all(json.as_bytes())
            .map_err(|e| format!("settings: {e}"))?;
        // On disk before the rename, so a crash can't leave an empty settings.json.
        f.sync_all().map_err(|e| format!("settings: {e}"))?;
    }
    if let Err(e) = replace(&tmp, &dir.join(FILE_NAME)) {
        // Don't leave the temp file behind.
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("settings: {e}"));
    }
    Ok(s)
}

/// The Options trigger and summary size (0.1.2), in their own file next to
/// `settings.json` so [`Settings`] keeps its fields. Whole percentages of the loaded model's
/// context; `None` follows the server (`/v1/models` `compress_at` / `summary_target`, 80% and
/// 20% by default). Out-of-range values (hand-edited files) fall back to `None`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OverflowSettings {
    /// "Compress at" / "Drop at": 50 to 90.
    pub compress_at: Option<u32>,
    /// "Summary size": 5 to 30.
    pub summary_size: Option<u32>,
    /// A 0.1.1 `summary_budget` in settings.json has been moved into `summary_size` (once, at
    /// the first model load with a known context). The old key stays in settings.json, so a
    /// downgrade is safe; this flag keeps it from moving again. Not written while false.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub budget_migrated: bool,
}

pub const OVERFLOW_FILE_NAME: &str = "overflow-settings.json";
/// Allowed "Compress at" percentages (inclusive).
pub const COMPRESS_AT_PCT: (u32, u32) = (50, 90);
/// Allowed "Summary size" percentages (inclusive).
pub const SUMMARY_SIZE_PCT: (u32, u32) = (5, 30);

impl OverflowSettings {
    /// Out-of-range values back to unset.
    pub fn sanitized(mut self) -> Self {
        let within = |v: Option<u32>, (lo, hi): (u32, u32)| v.filter(|n| (lo..=hi).contains(n));
        self.compress_at = within(self.compress_at, COMPRESS_AT_PCT);
        self.summary_size = within(self.summary_size, SUMMARY_SIZE_PCT);
        self
    }
}

/// The saved trigger and summary size, or unset (missing or corrupt file), field by field.
pub fn load_overflow_from(dir: &Path) -> OverflowSettings {
    let Ok(text) = std::fs::read_to_string(dir.join(OVERFLOW_FILE_NAME)) else {
        return OverflowSettings::default();
    };
    let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(&text)
    else {
        return OverflowSettings::default();
    };
    let pct = |key: &str| {
        map.get(key)
            .and_then(|v| serde_json::from_value::<Option<u32>>(v.clone()).ok())
            .flatten()
    };
    OverflowSettings {
        compress_at: pct("compress_at"),
        summary_size: pct("summary_size"),
        budget_migrated: map.get("budget_migrated").and_then(|v| v.as_bool()) == Some(true),
    }
    .sanitized()
}

/// Write the trigger and summary size (sanitized) atomically, as [`save_to`] does.
pub fn save_overflow_to(
    dir: &Path,
    settings: &OverflowSettings,
) -> Result<OverflowSettings, String> {
    let s = settings.clone().sanitized();
    std::fs::create_dir_all(dir).map_err(|e| format!("settings folder: {e}"))?;
    let json = serde_json::to_string_pretty(&s).map_err(|e| e.to_string())?;
    let tmp = dir.join(format!("{OVERFLOW_FILE_NAME}.tmp"));
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp).map_err(|e| format!("settings: {e}"))?;
        f.write_all(json.as_bytes())
            .map_err(|e| format!("settings: {e}"))?;
        f.sync_all().map_err(|e| format!("settings: {e}"))?;
    }
    if let Err(e) = replace(&tmp, &dir.join(OVERFLOW_FILE_NAME)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("settings: {e}"));
    }
    Ok(s)
}

#[cfg(test)]
mod overflow_settings_tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "artificer-overflow-settings-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn overflow_settings_default_to_unset_and_round_trip() {
        let d = temp_dir("round-trip");
        assert_eq!(load_overflow_from(&d), OverflowSettings::default());
        let s = OverflowSettings {
            compress_at: Some(70),
            summary_size: Some(10),
            budget_migrated: true,
        };
        assert_eq!(save_overflow_to(&d, &s).unwrap(), s);
        assert_eq!(load_overflow_from(&d), s);
        assert!(!d.join(format!("{OVERFLOW_FILE_NAME}.tmp")).exists());
        // Reset to defaults clears both.
        save_overflow_to(&d, &OverflowSettings::default()).unwrap();
        assert_eq!(load_overflow_from(&d), OverflowSettings::default());
        // The 0.1.1 settings file is untouched by these saves.
        assert!(!d.join(FILE_NAME).exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn overflow_settings_ranges_are_50_to_90_and_5_to_30() {
        let d = temp_dir("ranges");
        for (at, size, want) in [
            (50, 5, (Some(50), Some(5))),
            (90, 30, (Some(90), Some(30))),
            (49, 4, (None, None)),
            (91, 31, (None, None)),
            (80, 0, (Some(80), None)),
        ] {
            let saved = save_overflow_to(
                &d,
                &OverflowSettings {
                    compress_at: Some(at),
                    summary_size: Some(size),
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!((saved.compress_at, saved.summary_size), want, "{at}/{size}");
            let loaded = load_overflow_from(&d);
            assert_eq!(
                (loaded.compress_at, loaded.summary_size),
                want,
                "{at}/{size}"
            );
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn corrupt_or_wrong_typed_overflow_settings_fall_back_per_field() {
        let d = temp_dir("corrupt");
        for junk in ["{not json", "", "[]", "7"] {
            std::fs::write(d.join(OVERFLOW_FILE_NAME), junk).unwrap();
            assert_eq!(
                load_overflow_from(&d),
                OverflowSettings::default(),
                "{junk:?}"
            );
        }
        std::fs::write(
            d.join(OVERFLOW_FILE_NAME),
            r#"{"compress_at": "high", "summary_size": 25, "extra": 1}"#,
        )
        .unwrap();
        let s = load_overflow_from(&d);
        assert_eq!(s.compress_at, None);
        assert_eq!(s.summary_size, Some(25));
        assert!(!s.budget_migrated);
        std::fs::write(d.join(OVERFLOW_FILE_NAME), r#"{"budget_migrated": "yes"}"#).unwrap();
        assert!(!load_overflow_from(&d).budget_migrated);
        std::fs::write(d.join(OVERFLOW_FILE_NAME), r#"{"compress_at": 70.5}"#).unwrap();
        assert_eq!(load_overflow_from(&d).compress_at, None);
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh folder under the test temp dir (`TMPDIR`), never the real user config.
    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "artificer-settings-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn missing_file_loads_the_defaults() {
        let d = temp_dir("missing");
        let s = load_from(&d);
        assert_eq!(s, Settings::default());
        assert!(s.enter_to_send);
        assert_eq!(s.reply_length, "medium");
        assert_eq!(s.max_tokens, None);
        assert_eq!(s.overflow, "auto");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn corrupt_file_loads_the_defaults_without_crashing() {
        let d = temp_dir("corrupt");
        for junk in [
            "{not json",
            "",
            "[]",
            "\u{0}\u{1}",
            "{\"enter_to_send\": \"yes\"}",
        ] {
            std::fs::write(d.join(FILE_NAME), junk).unwrap();
            assert_eq!(load_from(&d), Settings::default(), "{junk:?}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn unknown_values_fall_back_per_field() {
        let d = temp_dir("fields");
        std::fs::write(
            d.join(FILE_NAME),
            r#"{"enter_to_send": false, "reply_length": "huge", "max_tokens": 3, "overflow": "trim", "extra": 1}"#,
        )
        .unwrap();
        let s = load_from(&d);
        assert!(!s.enter_to_send);
        assert_eq!(s.reply_length, "medium");
        assert_eq!(s.max_tokens, None);
        assert_eq!(s.overflow, "auto");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn settings_persist_across_a_restart_and_auto_stays_auto() {
        let d = temp_dir("persist");
        // A first run on a CPU-only machine saves auto, not drop.
        let first = save_to(&d, &Settings::default()).unwrap();
        assert_eq!(first.overflow, "auto");
        assert_eq!(load_from(&d).overflow, "auto");
        let picked = Settings {
            enter_to_send: false,
            reply_length: "long".into(),
            max_tokens: Some(3000),
            overflow: "compress".into(),
            summary_budget: None,
        };
        save_to(&d, &picked).unwrap();
        // "Restart": a fresh read of the same folder.
        assert_eq!(load_from(&d), picked);
        assert!(!d.join(format!("{FILE_NAME}.tmp")).exists());
        // Reset to defaults clears the explicit overflow choice.
        save_to(&d, &Settings::default()).unwrap();
        assert_eq!(load_from(&d), Settings::default());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn summary_budget_override_round_trips_and_reset_clears_it() {
        let d = temp_dir("summary-budget");
        assert_eq!(load_from(&d).summary_budget, None);
        let s = Settings {
            summary_budget: Some(6000),
            ..Settings::default()
        };
        save_to(&d, &s).unwrap();
        // A value over this machine's 20% is kept as saved; the window limits it per model.
        assert_eq!(load_from(&d).summary_budget, Some(6000));
        // Under 128 (hand-edited file) falls back to empty.
        std::fs::write(d.join(FILE_NAME), r#"{"summary_budget": 64}"#).unwrap();
        assert_eq!(load_from(&d).summary_budget, None);
        std::fs::write(d.join(FILE_NAME), r#"{"summary_budget": "big"}"#).unwrap();
        assert_eq!(load_from(&d), Settings::default());
        // Reset to defaults clears it.
        save_to(&d, &s).unwrap();
        save_to(&d, &Settings::default()).unwrap();
        assert_eq!(load_from(&d).summary_budget, None);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_wrong_typed_field_resets_only_that_field() {
        let d = temp_dir("per-field");
        std::fs::write(
            d.join(FILE_NAME),
            r#"{"enter_to_send": false, "reply_length": "long", "max_tokens": 900, "overflow": "compress", "summary_budget": "big"}"#,
        )
        .unwrap();
        let s = load_from(&d);
        assert!(!s.enter_to_send);
        assert_eq!(s.reply_length, "long");
        assert_eq!(s.max_tokens, Some(900));
        assert_eq!(s.overflow, "compress");
        assert_eq!(s.summary_budget, None);
        // Other wrong types, one at a time.
        std::fs::write(
            d.join(FILE_NAME),
            r#"{"enter_to_send": "yes", "max_tokens": "x", "summary_budget": 1500, "reply_length": 3}"#,
        )
        .unwrap();
        let s = load_from(&d);
        assert!(s.enter_to_send);
        assert_eq!(s.max_tokens, None);
        assert_eq!(s.reply_length, "medium");
        assert_eq!(s.summary_budget, Some(1500));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_failed_rename_leaves_no_temp_file() {
        let d = temp_dir("rename-fail");
        // settings.json is a non-empty folder here, so the rename can't replace it.
        std::fs::create_dir_all(d.join(FILE_NAME).join("x")).unwrap();
        assert!(save_to(&d, &Settings::default()).is_err());
        assert!(!d.join(format!("{FILE_NAME}.tmp")).exists());
        assert!(locked(&std::io::Error::from(
            std::io::ErrorKind::PermissionDenied
        )));
        assert!(locked(&std::io::Error::from_raw_os_error(32)) || !cfg!(windows));
        assert!(!locked(&std::io::Error::from(std::io::ErrorKind::NotFound)));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_env_override_wins_over_the_app_config_folder() {
        let app = PathBuf::from("/nonexistent/app-config");
        // Only read here, never set: the test process must not depend on the user's env.
        match std::env::var_os(DIR_ENV) {
            Some(v) if !v.is_empty() => assert_eq!(dir(Some(app)), Some(PathBuf::from(v))),
            _ => assert_eq!(dir(Some(app.clone())), Some(app)),
        }
    }
}
