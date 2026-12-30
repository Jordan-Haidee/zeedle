use std::path::PathBuf;

use nsh_core::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, PropEnum)]
pub enum PlayMode {
    #[default]
    InOrder,
    Recursive,
    Random,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, PropEnum)]
pub enum SortKey {
    #[default]
    BySongName,
    BySinger,
    ByDuration,
}

pub type Config = zeedle_core::config::Settings<PlayMode, SortKey>;

/// The settings as TSX reads and writes them: the paths are strings, so the
/// whole struct crosses the boundary as one object instead of JSON text, and
/// the enums are string unions (`"inOrder"`, `"bySongName"`). The TOML file
/// keeps `Config`, whose paths are `PathBuf`s and whose enums are spelled as
/// the released app wrote them.
#[derive(Clone, Debug, PartialEq, JsObject)]
pub struct AppSettings {
    pub song_dir: String,
    pub current_song_path: Option<String>,
    pub progress: f32,
    pub play_mode: PlayMode,
    pub sort_key: SortKey,
    pub sort_ascending: bool,
    pub lang: String,
    pub light_ui: bool,
    pub follow_system_theme: bool,
    pub volume: f32,
    pub show_spectrum: bool,
    pub current_page: i32,
    pub sidebar_expanded: bool,
    pub gallery_viewport_y: f32,
    pub close_to_tray: bool,
}

impl From<Config> for AppSettings {
    fn from(config: Config) -> Self {
        Self {
            song_dir: config.song_dir.to_string_lossy().into_owned(),
            current_song_path: config
                .current_song_path
                .map(|path| path.to_string_lossy().into_owned()),
            progress: config.progress,
            play_mode: config.play_mode,
            sort_key: config.sort_key,
            sort_ascending: config.sort_ascending,
            lang: config.lang,
            light_ui: config.light_ui,
            follow_system_theme: config.follow_system_theme,
            volume: config.volume,
            show_spectrum: config.show_spectrum,
            current_page: config.current_page,
            sidebar_expanded: config.sidebar_expanded,
            gallery_viewport_y: config.gallery_viewport_y,
            close_to_tray: config.close_to_tray,
        }
    }
}

impl From<AppSettings> for Config {
    fn from(settings: AppSettings) -> Self {
        let fallback = Config::default();
        Self {
            song_dir: if settings.song_dir.is_empty() {
                fallback.song_dir
            } else {
                PathBuf::from(settings.song_dir)
            },
            current_song_path: settings
                .current_song_path
                .filter(|path| !path.is_empty())
                .map(PathBuf::from),
            progress: settings.progress.max(0.0),
            play_mode: settings.play_mode,
            sort_key: settings.sort_key,
            sort_ascending: settings.sort_ascending,
            lang: settings.lang,
            light_ui: settings.light_ui,
            follow_system_theme: settings.follow_system_theme,
            volume: settings.volume.clamp(0.0, 1.0),
            show_spectrum: settings.show_spectrum,
            current_page: settings.current_page.clamp(0, 4),
            sidebar_expanded: settings.sidebar_expanded,
            gallery_viewport_y: settings.gallery_viewport_y.max(0.0),
            close_to_tray: settings.close_to_tray,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
    };

    use super::{Config, PlayMode, SortKey};

    static NEXT_PATH: AtomicU64 = AtomicU64::new(0);

    fn temporary_config_path() -> PathBuf {
        std::env::temp_dir().join(format!(
            "zeedle-config-test-{}-{}.toml",
            std::process::id(),
            NEXT_PATH.fetch_add(1, Ordering::Relaxed)
        ))
    }

    #[test]
    fn defaults_match_slint() {
        let config = Config::default();
        assert!(config.song_dir.ends_with("Music"));
        assert_eq!(config.current_song_path, None);
        assert_eq!(config.progress, 0.0);
        assert_eq!(config.play_mode, PlayMode::InOrder);
        assert_eq!(config.sort_key, SortKey::BySongName);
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
    }

    #[test]
    fn toml_round_trip_keeps_slint_field_and_enum_names() {
        let config = Config::default();
        let text = config.to_toml().unwrap();
        assert!(text.contains("play_mode = \"InOrder\""));
        assert!(text.contains("sort_key = \"BySongName\""));
        assert_eq!(Config::from_toml(&text).unwrap(), config);

        let tray_config = Config {
            close_to_tray: true,
            ..config
        };
        assert_eq!(Config::from_toml(&tray_config.to_toml().unwrap()).unwrap(), tray_config);
    }

    #[test]
    fn path_matches_slint_config_location() {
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
    }

    #[test]
    fn missing_and_invalid_files_use_slint_defaults() {
        let missing = temporary_config_path();
        assert_eq!(Config::load_at(&missing).unwrap(), Config::default());

        let invalid = temporary_config_path();
        let invalid_toml = "volume = [not-valid-toml";
        std::fs::write(&invalid, invalid_toml).unwrap();
        assert_eq!(Config::load_at(&invalid).unwrap(), Config::default());
        assert_eq!(std::fs::read_to_string(&invalid).unwrap(), invalid_toml);
        let _ = std::fs::remove_file(invalid);
    }

    #[test]
    fn load_and_save_use_the_given_path() {
        let path = temporary_config_path();
        let config = Config {
            volume: 0.62,
            current_page: 3,
            ..Config::default()
        };

        config.save_at(&path).unwrap();

        assert_eq!(Config::load_at(&path).unwrap(), config);
        let _ = std::fs::remove_file(path);
    }
}
