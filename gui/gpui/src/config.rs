use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayMode {
    #[default]
    InOrder,
    Recursive,
    Random,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[allow(clippy::enum_variant_names)]
pub enum SortKey {
    #[default]
    BySongName,
    BySinger,
    ByDuration,
}

pub type Config = zeedle_core::config::Settings<PlayMode, SortKey>;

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
    }

    #[test]
    fn shared_merge_prefers_local_value_when_both_sides_changed() {
        let base = Config::default();
        let mut local = base.clone();
        local.volume = 0.4;
        let mut remote = base.clone();
        remote.volume = 0.9;

        assert_eq!(local.merge_shared(&base, &remote).volume, 0.4);
    }
}
