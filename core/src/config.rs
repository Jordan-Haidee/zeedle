use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub trait Setting: Default + Clone + PartialEq + Serialize + serde::de::DeserializeOwned {}
impl<T: Default + Clone + PartialEq + Serialize + serde::de::DeserializeOwned> Setting for T {}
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
        }
    }
}

impl<M: Setting, S: Setting> Settings<M, S> {
    pub fn path_for_home(home: &Path) -> PathBuf {
        home.join(".config").join("zeedle").join("config.toml")
    }

    pub fn path() -> PathBuf {
        std::env::var_os("ZEEDLE_CONFIG_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| Self::path_for_home(&home::home_dir().unwrap_or_default()))
    }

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
        toml::from_str(text)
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
        }
    }
}
