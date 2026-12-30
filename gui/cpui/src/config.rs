//! Persisted app configuration, ported from the nsh reference app.
//!
//! The TOML schema, file path and enum spellings are unchanged, so an existing
//! Zeedle NSH installation keeps its settings.

use crate::types::{PlayMode, SortKey};

pub type Config = zeedle_core::config::Settings<PlayMode, SortKey>;

#[cfg(test)]
mod tests {
    use std::{
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
    };

    use super::Config;
    use crate::types::{PlayMode, SortKey};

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
    fn existing_nsh_config_loads_unchanged() {
        // Written by the reference app: every field, its spelling and defaults.
        let text = r#"
song_dir = "C:\\Users\\tester\\Music"
current_song_path = "C:\\Users\\tester\\Music\\song.mp3"
progress = 42.5
play_mode = "Recursive"
sort_key = "BySinger"
sort_ascending = false
lang = "zh"
light_ui = true
follow_system_theme = false
volume = 0.75
show_spectrum = false
current_page = 2
sidebar_expanded = true
gallery_viewport_y = 120.0
close_to_tray = true
"#;
        let config = Config::from_toml(text).unwrap();
        assert_eq!(config.progress, 42.5);
        assert_eq!(config.play_mode, PlayMode::Recursive);
        assert_eq!(config.sort_key, SortKey::BySinger);
        assert!(!config.sort_ascending);
        assert_eq!(config.lang, "zh");
        assert!(config.light_ui);
        assert!(!config.follow_system_theme);
        assert_eq!(config.volume, 0.75);
        assert!(!config.show_spectrum);
        assert_eq!(config.current_page, 2);
        assert!(config.sidebar_expanded);
        assert_eq!(config.gallery_viewport_y, 120.0);
        assert!(config.close_to_tray);
        // Writing it again keeps every value, in the reference app's spelling.
        let written = config.to_toml().unwrap();
        assert!(written.contains("play_mode = \"Recursive\""));
        assert!(written.contains("sort_key = \"BySinger\""));
        assert_eq!(Config::from_toml(&written).unwrap(), config);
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
