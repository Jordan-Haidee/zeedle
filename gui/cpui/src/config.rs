//! Persisted app configuration, ported from the nsh reference app.
//!
//! The TOML schema, file path and enum spellings are unchanged, so an existing
//! Zeedle NSH installation keeps its settings.

use crate::types::{PlayMode, SortKey};

pub type Config = zeedle_core::config::Settings<PlayMode, SortKey>;

#[cfg(test)]
#[path = "../../config_tests.rs"]
mod config_tests;

#[cfg(test)]
mod tests {
    use super::{Config, PlayMode, SortKey};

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
}
