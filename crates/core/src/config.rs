use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub trait Setting: Default + Clone + PartialEq + Serialize + serde::de::DeserializeOwned {}
impl<T: Default + Clone + PartialEq + Serialize + serde::de::DeserializeOwned> Setting for T {}

/// How the playlist advances. The variant spellings are the ones the shared
/// config file uses, so they stay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayMode {
    #[default]
    InOrder,
    Recursive,
    Random,
}

/// The field the library is sorted by, likewise spelled as in the config file.
#[allow(clippy::enum_variant_names)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SortKey {
    #[default]
    BySongName,
    BySinger,
    ByDuration,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Settings<M, S> {
    pub song_dir: PathBuf,
    pub current_song_path: Option<PathBuf>,
    pub progress: f32,
    pub play_mode: M,
    pub sort_key: S,
    pub sort_ascending: bool,
    pub lang: String,
    pub light_ui: bool,
    #[serde(default)]
    pub follow_system_theme: bool,
    pub volume: f32,
    #[serde(default)]
    pub show_spectrum: bool,
    #[serde(default)]
    pub current_page: i32,
    #[serde(default)]
    pub sidebar_expanded: bool,
    #[serde(default)]
    pub gallery_viewport_y: f32,
    #[serde(default)]
    pub close_to_tray: bool,
    /// Whether the app may check GitHub for a newer release on its own.
    /// Defaults to on for configs written before updates existed.
    #[serde(default = "default_true")]
    pub check_for_updates: bool,
    /// Unix seconds of the last update check (auto or manual); 0 = never.
    #[serde(default)]
    pub last_update_check: u64,
    /// Release version the user chose to skip; empty = nothing skipped.
    #[serde(default)]
    pub skipped_update_version: String,
}

fn default_true() -> bool {
    true
}

impl<M: Default, S: Default> Default for Settings<M, S> {
    fn default() -> Self {
        Self {
            song_dir: home::home_dir().unwrap_or_default().join("Music"),
            current_song_path: None,
            progress: 0.0,
            play_mode: M::default(),
            sort_key: S::default(),
            sort_ascending: true,
            lang: String::new(),
            light_ui: false,
            follow_system_theme: true,
            volume: 1.0,
            show_spectrum: true,
            current_page: 0,
            sidebar_expanded: false,
            gallery_viewport_y: 0.0,
            close_to_tray: false,
            check_for_updates: true,
            last_update_check: 0,
            skipped_update_version: String::new(),
        }
    }
}

impl<M: Setting, S: Setting> Settings<M, S> {
    #[must_use]
    pub fn path_for_home(home: &Path) -> PathBuf {
        home.join(".config").join("zeedle").join("config.toml")
    }

    pub fn path() -> PathBuf {
        std::env::var_os("ZEEDLE_CONFIG_PATH").map_or_else(
            || Self::path_for_home(&home::home_dir().unwrap_or_default()),
            PathBuf::from,
        )
    }

    #[must_use]
    pub fn load() -> Self {
        let path = Self::path();
        match Self::load_at(&path) {
            Ok(config) => {
                log::info!("loaded config state from {}", path.display());
                config
            }
            Err(error) => {
                log::error!("failed to load config {}: {error}", path.display());
                Self::default()
            }
        }
    }

    pub fn save(&self) -> std::io::Result<()> {
        let path = Self::path();
        self.save_at(&path)?;
        log::info!("saved config to {}", path.display());
        Ok(())
    }

    pub fn from_toml(text: &str) -> Result<Self, toml::de::Error> {
        let mut config: Self = toml::from_str(text)?;
        // Older players persisted a regional locale instead of the shared language code.
        if matches!(config.lang.as_str(), "zh_CN" | "zh-CN") {
            config.lang.truncate(2);
        }
        Ok(config)
    }

    pub fn to_toml(&self) -> Result<String, toml::ser::Error> {
        toml::to_string_pretty(self)
    }

    pub fn load_at(path: &Path) -> std::io::Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(path)?;
        match Self::from_toml(&text) {
            Ok(config) => Ok(config),
            Err(error) => {
                log::warn!("invalid config TOML at {}: {error}", path.display());
                Ok(Self::default())
            }
        }
    }

    pub fn save_at(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = self.to_toml().map_err(|error| std::io::Error::other(error.to_string()))?;
        std::fs::write(path, text)
    }

    /// Merge this process's configuration onto a file that the reference app
    /// may have updated while this process was running.
    ///
    /// Each field is merged independently: an untouched local field adopts the
    /// latest file value, while a field changed locally wins over the base it
    /// started from.
    #[must_use]
    pub fn merge_shared(&self, base: &Self, latest: &Self) -> Self {
        macro_rules! pick {
            ($field:ident) => {
                if latest.$field != base.$field && self.$field == base.$field {
                    Clone::clone(&latest.$field)
                } else {
                    Clone::clone(&self.$field)
                }
            };
        }
        Self {
            song_dir: pick!(song_dir),
            current_song_path: pick!(current_song_path),
            progress: pick!(progress),
            play_mode: pick!(play_mode),
            sort_key: pick!(sort_key),
            sort_ascending: pick!(sort_ascending),
            lang: pick!(lang),
            light_ui: pick!(light_ui),
            follow_system_theme: pick!(follow_system_theme),
            volume: pick!(volume),
            show_spectrum: pick!(show_spectrum),
            current_page: pick!(current_page),
            sidebar_expanded: pick!(sidebar_expanded),
            gallery_viewport_y: pick!(gallery_viewport_y),
            close_to_tray: pick!(close_to_tray),
            check_for_updates: pick!(check_for_updates),
            last_update_check: pick!(last_update_check),
            skipped_update_version: pick!(skipped_update_version),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::{Path, PathBuf},
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::{PlayMode, Settings, SortKey};

    type Config = Settings<String, String>;
    type CanonicalConfig = Settings<PlayMode, SortKey>;

    #[test]
    fn playback_and_sort_enums_match_shared_config() {
        let defaults = CanonicalConfig::default();
        assert_eq!(defaults.play_mode, PlayMode::InOrder);
        assert_eq!(defaults.sort_key, SortKey::BySongName);

        for (play_mode, mode_name, sort_key, sort_name) in [
            (PlayMode::InOrder, "InOrder", SortKey::BySongName, "BySongName"),
            (PlayMode::Recursive, "Recursive", SortKey::BySinger, "BySinger"),
            (PlayMode::Random, "Random", SortKey::ByDuration, "ByDuration"),
        ] {
            let config = CanonicalConfig {
                play_mode,
                sort_key,
                ..CanonicalConfig::default()
            };
            let text = config.to_toml().unwrap();
            assert!(text.contains(&format!(r#"play_mode = "{mode_name}""#)));
            assert!(text.contains(&format!(r#"sort_key = "{sort_name}""#)));
            assert_eq!(CanonicalConfig::from_toml(&text).unwrap(), config);
        }
    }

    #[test]
    fn default_settings_and_location() {
        let config = Config::default();
        assert!(config.song_dir.ends_with("Music"));
        assert_eq!(config.current_song_path, None);
        assert_eq!(config.progress, 0.0);
        assert_eq!(config.play_mode, "");
        assert_eq!(config.sort_key, "");
        assert!(config.sort_ascending);
        assert_eq!(config.lang, "");
        assert!(!config.light_ui);
        assert!(config.follow_system_theme);
        assert_eq!(config.volume, 1.0);
        assert!(config.show_spectrum);
        assert_eq!(config.current_page, 0);
        assert!(!config.sidebar_expanded);
        assert_eq!(config.gallery_viewport_y, 0.0);
        assert!(!config.close_to_tray);
        assert!(config.check_for_updates);
        assert_eq!(config.last_update_check, 0);
        assert_eq!(config.skipped_update_version, "");

        assert_eq!(
            Config::path_for_home(Path::new("/home/tester")),
            PathBuf::from("/home/tester/.config/zeedle/config.toml")
        );
    }

    #[test]
    fn older_slint_config_uses_defaults_for_later_fields() {
        let text = r#"
song_dir = "/music"
current_song_path = "/music/song.mp3"
progress = 12.5
play_mode = "InOrder"
sort_key = "BySongName"
sort_ascending = true
lang = ""
light_ui = false
volume = 1.0
"#;

        let config = Config::from_toml(text).unwrap();

        assert!(!config.follow_system_theme);
        assert!(!config.show_spectrum);
        assert_eq!(config.current_page, 0);
        assert!(!config.sidebar_expanded);
        assert_eq!(config.gallery_viewport_y, 0.0);
        assert!(!config.close_to_tray);
        assert!(config.check_for_updates);
        assert_eq!(config.last_update_check, 0);
        assert_eq!(config.skipped_update_version, "");

        for locale in ["zh", "zh_CN", "zh-CN"] {
            let translated = text.replace("lang = \"\"", &format!("lang = \"{locale}\""));
            let loaded = Config::from_toml(&translated).unwrap();
            assert_eq!(loaded.lang, "zh");
            assert_eq!(loaded.progress, config.progress);
        }
    }

    #[test]
    fn config_file_handles_missing_invalid_and_saved_settings() {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("zeedle-{}-{nonce}.toml", std::process::id()));
        assert_eq!(Config::load_at(&path).unwrap(), Config::default());

        let invalid_toml = "volume = [not-valid-toml";
        fs::write(&path, invalid_toml).unwrap();
        assert_eq!(Config::load_at(&path).unwrap(), Config::default());
        assert_eq!(fs::read_to_string(&path).unwrap(), invalid_toml);

        let config = Config {
            play_mode: "Recursive".into(),
            sort_key: "BySinger".into(),
            close_to_tray: true,
            volume: 0.62,
            current_page: 3,
            ..Config::default()
        };

        config.save_at(&path).unwrap();

        assert_eq!(Config::load_at(&path).unwrap(), config);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn shared_merge_keeps_remote_untouched_fields_and_local_edits() {
        let base = Config::default();
        let mut local = base.clone();
        local.volume = 0.4;
        let mut remote = base.clone();
        remote.current_page = 2;
        remote.gallery_viewport_y = 120.0;

        let merged = local.merge_shared(&base, &remote);

        assert_eq!(merged.volume, 0.4);
        assert_eq!(merged.current_page, 2);
        assert_eq!(merged.gallery_viewport_y, 120.0);

        // A concurrent edit to the same field must not overwrite our local edit.
        remote.volume = 0.9;

        assert_eq!(local.merge_shared(&base, &remote).volume, 0.4);
    }
}
