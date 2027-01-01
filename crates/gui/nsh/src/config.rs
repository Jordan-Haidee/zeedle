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
#[allow(clippy::enum_variant_names)] // Variant names match the shared config schema.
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
    pub check_for_updates: bool,
    pub last_update_check: u64,
    pub skipped_update_version: String,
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
            check_for_updates: config.check_for_updates,
            last_update_check: config.last_update_check,
            skipped_update_version: config.skipped_update_version,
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
            check_for_updates: settings.check_for_updates,
            last_update_check: settings.last_update_check,
            skipped_update_version: settings.skipped_update_version,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Config, PlayMode, SortKey};

    // NSH keeps its own PropEnum spellings for the TSX boundary, so the
    // shared-config check runs here against them directly; the canonical
    // core enums carry the same test in zeedle-core.
    #[test]
    fn playback_and_sort_enums_match_shared_config() {
        let defaults = Config::default();
        assert_eq!(defaults.play_mode, PlayMode::InOrder);
        assert_eq!(defaults.sort_key, SortKey::BySongName);

        for (play_mode, mode_name, sort_key, sort_name) in [
            (PlayMode::InOrder, "InOrder", SortKey::BySongName, "BySongName"),
            (PlayMode::Recursive, "Recursive", SortKey::BySinger, "BySinger"),
            (PlayMode::Random, "Random", SortKey::ByDuration, "ByDuration"),
        ] {
            let config = Config {
                play_mode,
                sort_key,
                ..Config::default()
            };
            let text = config.to_toml().unwrap();
            assert!(text.contains(&format!(r#"play_mode = "{mode_name}""#)));
            assert!(text.contains(&format!(r#"sort_key = "{sort_name}""#)));
            assert_eq!(Config::from_toml(&text).unwrap(), config);
        }
    }
}
