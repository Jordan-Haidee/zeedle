use std::{
    cell::{Cell, RefCell},
    path::Path,
    sync::Arc,
};

use qtbridge::{QmlObject, qobject};
use serde_json::{Value, json};
use zeedle_core::{audio, library as shared};

use crate::{config, icons, library, tray};

/// Single bridge between the reused Rust audio/library modules and QML.
#[derive(Default)]
pub struct Backend {
    tray: RefCell<Option<tray::Tray>>,
    tray_failed: Cell<bool>,
    songs: RefCell<Vec<shared::SongInfo>>,
    scan_id: Cell<u64>,
    selection: RefCell<zeedle_core::playback::PlaybackSelection<String>>,
}

#[qobject(Singleton, ConvertToCamelCase)]
impl Backend {
    // -- configuration -----------------------------------------------------
    #[qslot]
    fn load_config(&self) -> Value {
        serde_json::to_value(config::Config::load()).unwrap_or_else(|_| json!({}))
    }

    #[qslot]
    fn save_config(&self, value: String) -> String {
        let Ok(config) = serde_json::from_str::<config::Config>(&value) else {
            return "Invalid configuration".into();
        };
        log::info!(
            "saving config state: song={:?}, progress={:.2}s",
            config.current_song_path,
            config.progress
        );
        config.save().map_or_else(|error| error.to_string(), |()| String::new())
    }

    #[qslot]
    fn default_directory(&self) -> String {
        library::default_music_dir()
    }

    #[qslot]
    fn choose_directory(&self) -> String {
        rfd::FileDialog::new()
            .set_title("Choose music directory")
            .pick_folder()
            .map_or_default(|path| path.to_string_lossy().into_owned())
    }

    // -- library -----------------------------------------------------------
    #[qslot]
    fn scan(&self, directory: String) {
        let handle = self.get_thread_handle();
        let id = self.scan_id.get().wrapping_add(1);
        self.scan_id.set(id);
        std::thread::spawn(move || {
            let songs = library::scan(Path::new(&directory));
            let value = serde_json::to_value(&songs).unwrap_or_else(|_| json!([]));
            handle.invoke_mut(move |backend| {
                if backend.scan_id.get() == id {
                    backend.songs.replace(songs);
                    backend.songs_ready(value, directory);
                }
            });
        });
    }

    /// One step of the shared core selection over `queue` (track paths
    /// in displayed order). The core state applies the history side
    /// effect itself; returns the queue index to play, or -1.
    #[qslot]
    fn step_track(&self, queue: Value, current_path: String, mode: String, forward: bool) -> i32 {
        let queue: Vec<String> = queue.as_array().map_or_else(Vec::new, |items| {
            items.iter().filter_map(|item| item.as_str().map(ToString::to_string)).collect()
        });
        let current = (!current_path.is_empty()).then_some(&current_path);
        self.selection
            .borrow_mut()
            .step(&queue, current, zeedle_core::playback::mode(&mode), forward)
            .map_or(-1, |index| index as i32)
    }

    /// Record a directly chosen track in the shared core selection.
    #[qslot]
    fn record_track(&self, path: String) {
        self.selection.borrow_mut().record(path);
    }

    /// Drop the selection history (the current song was replaced by an
    /// unrecorded preview, so the old cursor no longer describes it).
    #[qslot]
    fn reset_history(&self) {
        self.selection.borrow_mut().reset();
    }

    // Offscreen fixtures use the same ordering and search as a real scan.
    #[qslot]
    fn preview_songs(&self, data: String) -> Value {
        let songs: Vec<shared::SongInfo> = serde_json::from_str(&data).unwrap_or_default();
        let value = json!(&songs);
        self.songs.replace(songs);
        value
    }

    #[qslot]
    fn song_order(&self, field: String, ascending: bool) -> Value {
        let column = match field.as_str() {
            "singer" => shared::SortField::Artist,
            "duration_secs" => shared::SortField::Duration,
            _ => shared::SortField::Title,
        };
        json!(shared::sorted_indices(&self.songs.borrow(), column, ascending))
    }

    #[qslot]
    fn matching_songs(&self, query: String) -> Value {
        json!(shared::search_indices(&self.songs.borrow(), &query))
    }

    #[qslot]
    fn song_details(&self, path: String) {
        let handle = self.get_thread_handle();
        std::thread::spawn(move || {
            let lyrics = serde_json::to_value(library::read_lyrics(Path::new(&path)))
                .unwrap_or_else(|_| json!([]));
            let cover = library::cover_data_url(Path::new(&path));
            handle.invoke_mut(move |backend| backend.details_ready(path, lyrics, cover));
        });
    }

    #[qslot]
    fn metadata(&self, path: String) -> Value {
        serde_json::from_str(&library::editor_metadata(Path::new(&path)))
            .unwrap_or_else(|_| json!({}))
    }

    /// The shared fallback cover (zeedle-assets), as a PNG data URL.
    #[qslot]
    fn default_cover(&self) -> String {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        format!("data:image/png;base64,{}", STANDARD.encode(zeedle_assets::COVER_PNG))
    }

    #[qslot]
    fn cover(&self, path: String) -> String {
        library::cover_data_url(Path::new(&path))
    }

    #[qslot]
    fn update_metadata(
        &self,
        path: String,
        title: String,
        artist: String,
        album: String,
        cover_path: String,
        lyrics_path: String,
    ) -> String {
        library::update_metadata(
            Path::new(&path),
            &title,
            &artist,
            &album,
            Path::new(&cover_path),
            Path::new(&lyrics_path),
        )
    }

    #[qslot]
    fn choose_cover(&self) -> String {
        rfd::FileDialog::new()
            .set_title("Choose cover image")
            .add_filter("Cover images", &["png", "jpg", "jpeg"])
            .pick_file()
            .map_or_default(|path| path.to_string_lossy().into_owned())
    }

    #[qslot]
    fn choose_lyrics(&self) -> String {
        rfd::FileDialog::new()
            .set_title("Choose lyrics file")
            .add_filter("LRC lyrics", &["lrc"])
            .pick_file()
            .map_or_default(|path| path.to_string_lossy().into_owned())
    }

    #[qslot]
    fn cover_file(&self, path: String) -> String {
        let Ok(bytes) = std::fs::read(path) else {
            return String::new();
        };
        library::image_data_url(&bytes).unwrap_or_default()
    }

    #[qslot]
    fn lyrics_file(&self, path: String) -> String {
        library::read_external_lyrics(Path::new(&path)).unwrap_or_default()
    }

    #[qslot]
    fn delete_song(&self, path: String) -> String {
        log::info!("deleting song file: {path}");
        std::fs::remove_file(&path).map_or_else(
            |error| {
                log::error!("failed to delete {path}: {error}");
                error.to_string()
            },
            |()| String::new(),
        )
    }

    // -- playback ----------------------------------------------------------
    #[qslot]
    fn play(&self, path: String) {
        log::info!("play: {path}");
        audio::play(path, true);
    }

    #[qslot]
    fn load(&self, path: String) {
        log::info!("load: {path}");
        audio::play(path, false);
    }

    #[qslot]
    fn toggle(&self) {
        audio::toggle();
    }

    #[qslot]
    fn stop(&self) {
        audio::stop();
    }

    #[qslot]
    fn seek(&self, seconds: f32) {
        audio::seek(seconds);
    }

    #[qslot]
    fn set_volume(&self, volume: f32) {
        audio::set_volume(volume);
    }

    #[qslot]
    fn set_paused(&self, paused: bool) -> bool {
        audio::set_paused(paused)
    }

    #[qslot]
    fn set_spectrum_enabled(&self, enabled: bool) {
        audio::set_spectrum_enabled(enabled);
    }

    #[qslot]
    fn state(&self) -> Value {
        serde_json::to_value(audio::snapshot()).unwrap_or_else(|_| json!({}))
    }

    // -- system tray -------------------------------------------------------
    /// Creates the tray icon once; returns whether it is available.
    ///
    /// Must run on the Qt thread. Labels arrive already translated from QML.
    #[qslot]
    fn start_tray(&self, show: String, rescan: String, exit: String) -> bool {
        if self.tray.borrow().is_some() {
            return true;
        }
        if self.tray_failed.get() {
            return false;
        }
        let handle = Arc::new(self.get_thread_handle());
        let dispatch: Arc<dyn Fn(tray::TrayCommand) + Send + Sync> = Arc::new(move |command| {
            let handle = Arc::clone(&handle);
            handle.invoke_mut(move |backend| backend.on_tray_command(command));
        });
        if let Some(tray) = tray::Tray::new(&show, &rescan, &exit, dispatch) {
            *self.tray.borrow_mut() = Some(tray);
            log::info!("system tray created");
            true
        } else {
            self.tray_failed.set(true);
            log::warn!("system tray unavailable on this platform");
            false
        }
    }

    /// Relabels the tray menu after the interface language changed.
    #[qslot]
    fn update_tray_labels(&self, show: String, rescan: String, exit: String) {
        if let Some(tray) = self.tray.borrow().as_ref() {
            tray.set_labels(&show, &rescan, &exit);
        }
    }

    // -- helpers -----------------------------------------------------------
    #[qslot]
    fn icon(&self, name: String, color: String) -> String {
        icons::tinted(&name, &color)
    }

    /// Apply native rounded window corners on Windows.
    #[qslot]
    fn apply_window_corners(&self, width: i32, height: i32, radius: i32, rounded: bool) {
        crate::native::round_window("Zeedle Qt", width, height, radius, rounded);
        crate::native::set_window_icon("Zeedle Qt");
    }

    /// Append a line to the offscreen interaction-test report.
    #[qslot]
    fn report(&self, message: String) {
        use std::io::Write;
        log::info!("{message}");
        if let Ok(path) = std::env::var("ZEEDLE_TEST_LOG")
            && let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path)
        {
            let _ = writeln!(file, "{message}");
        }
    }

    #[qslot]
    fn open_url(&self, url: String) -> String {
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            return "Only HTTP and HTTPS links can be opened".into();
        }
        open::that(url).map_or_else(|error| error.to_string(), |()| String::new())
    }

    // -- notifications -----------------------------------------------------
    #[qsignal]
    fn songs_ready(&mut self, songs: Value, directory: String);

    #[qsignal]
    fn details_ready(&mut self, path: String, lyrics: Value, cover: String);

    #[qsignal]
    fn tray_command(&mut self, command: String);

    #[qsignal]
    fn error(&mut self, message: String);
}

impl Backend {
    /// Runs on the Qt thread with the tray's menu or icon command.
    fn on_tray_command(&mut self, command: tray::TrayCommand) {
        self.tray_command(command.as_str().to_owned());
    }
}
