use std::{
    cell::{Cell, RefCell},
    path::{Path, PathBuf},
    sync::Arc,
};
// Only the Windows download/check threads use these.
#[cfg(windows)]
use std::{
    sync::atomic::{AtomicI32, Ordering},
    time::Duration,
};

use qtbridge::{QmlObject, qobject};
use serde_json::{Value, json};
use zeedle_core::{audio, library as shared};

use crate::{config, icons, library, tray};

/// Frontend id used to pick this GUI's release asset on GitHub. Only the
/// Windows check path reads it.
#[cfg(windows)]
const UPDATE_GUI_ID: &str = "qt";

// Mirror of the update-state legend in the QML About page:
// 0 idle, 1 checking, 2 up-to-date, 3 available, 4 downloading,
// 5 downloaded, 6 failed. States only the Windows check/download paths
// set are gated with them; idle/failed also occur in always-compiled slots.
const UPDATE_IDLE: i32 = 0;
#[cfg(windows)]
const UPDATE_CHECKING: i32 = 1;
#[cfg(windows)]
const UPDATE_UP_TO_DATE: i32 = 2;
#[cfg(windows)]
const UPDATE_AVAILABLE: i32 = 3;
#[cfg(windows)]
const UPDATE_DOWNLOADING: i32 = 4;
#[cfg(windows)]
const UPDATE_DOWNLOADED: i32 = 5;
const UPDATE_FAILED: i32 = 6;

#[cfg(windows)]
fn format_mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
}

/// Single bridge between the reused Rust audio/library modules and QML.
pub struct Backend {
    tray: RefCell<Option<tray::Tray>>,
    tray_failed: Cell<bool>,
    songs: RefCell<Vec<shared::SongInfo>>,
    scan_id: Cell<u64>,
    selection: RefCell<zeedle_core::playback::PlaybackSelection<String>>,
    // Self-update state (Windows only in the UI). The plain fields are
    // exposed to QML through the `qproperty!`s below; every mutation
    // happens on the Qt thread (slots or `invoke_mut` callbacks) and
    // emits the matching notify signal.
    update_state: i32,
    update_version: String,
    update_url: String,
    update_progress: f32,
    update_progress_text: String,
    update_error: String,
    check_for_updates_auto: bool,
    last_update_check: i64,
    skipped_update_version: String,
    /// Whether the in-memory update fields above were synced from the
    /// persisted config; while false, `save_config` adopts the values
    /// QML sent instead of overwriting them with defaults.
    update_config_loaded: bool,
    available: Option<zeedle_core::update::ReleaseInfo>,
    installer: Option<PathBuf>,
    // Stale-check guard, only advanced/read by the Windows check path.
    #[cfg_attr(not(windows), allow(dead_code))]
    update_check_id: u64,
}

impl Default for Backend {
    fn default() -> Self {
        Self {
            tray: RefCell::new(None),
            tray_failed: Cell::new(false),
            songs: RefCell::new(Vec::new()),
            scan_id: Cell::new(0),
            selection: RefCell::new(zeedle_core::playback::PlaybackSelection::default()),
            update_state: UPDATE_IDLE,
            update_version: String::new(),
            update_url: String::new(),
            update_progress: 0.0,
            update_progress_text: String::new(),
            update_error: String::new(),
            check_for_updates_auto: true,
            last_update_check: 0,
            skipped_update_version: String::new(),
            update_config_loaded: false,
            available: None,
            installer: None,
            update_check_id: 0,
        }
    }
}

#[qobject(Singleton, ConvertToCamelCase)]
impl Backend {
    // -- update state (member properties; notify signals emitted by the
    //    plain setters in the free `impl` below) ---------------------------
    qproperty!("updateState", Member = update_state, Notify = update_state_changed);
    qproperty!("updateVersion", Member = update_version, Notify = update_version_changed);
    qproperty!("updateUrl", Member = update_url, Notify = update_url_changed);
    qproperty!("updateProgress", Member = update_progress, Notify = update_progress_changed);
    qproperty!(
        "updateProgressText",
        Member = update_progress_text,
        Notify = update_progress_text_changed
    );
    qproperty!("updateError", Member = update_error, Notify = update_error_changed);
    qproperty!(
        "checkForUpdates",
        Member = check_for_updates_auto,
        Notify = check_for_updates_changed
    );
    qproperty!("lastUpdateCheck", Member = last_update_check, Notify = last_update_check_changed);
    qproperty!(
        "skippedUpdateVersion",
        Member = skipped_update_version,
        Notify = skipped_update_version_changed
    );

    // -- configuration -----------------------------------------------------
    #[qslot]
    fn load_config(&mut self) -> Value {
        let config = config::Config::load();
        self.sync_update_config(&config);
        serde_json::to_value(&config).unwrap_or_else(|_| json!({}))
    }

    #[qslot]
    fn save_config(&mut self, value: String) -> String {
        let Ok(mut config) = serde_json::from_str::<config::Config>(&value) else {
            return "Invalid configuration".into();
        };
        // The update fields are owned by the backend (check/skip mutate the
        // in-memory copies and persist them immediately), so a QML save of
        // the rest of the settings must not clobber them with stale values.
        if self.update_config_loaded {
            config.check_for_updates = self.check_for_updates_auto;
            config.last_update_check = u64::try_from(self.last_update_check).unwrap_or(0);
            config.skipped_update_version.clone_from(&self.skipped_update_version);
        } else {
            self.sync_update_config(&config);
        }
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

    // -- self-update (Windows only; the card is hidden elsewhere) ----------
    /// Throttled automatic check at startup, once QML has loaded the config.
    #[qslot]
    fn maybe_auto_check(&mut self) {
        #[cfg(windows)]
        if self.check_for_updates_auto
            && zeedle_core::update::should_auto_check(
                zeedle_core::update::now_unix(),
                u64::try_from(self.last_update_check).unwrap_or(0),
            )
        {
            self.set_update_state(UPDATE_CHECKING);
            self.spawn_update_check(false);
        }
        #[cfg(not(windows))]
        let _ = self;
    }

    /// Manual check from the About page's "Check for updates" button.
    #[qslot]
    fn check_for_updates(&mut self) {
        #[cfg(windows)]
        {
            self.set_update_state(UPDATE_CHECKING);
            self.set_update_error(String::new());
            self.spawn_update_check(true);
        }
        #[cfg(not(windows))]
        let _ = self;
    }

    #[qslot]
    fn download_update(&mut self) {
        let Some(info) = self.available.clone() else {
            return;
        };
        #[cfg(windows)]
        {
            let dest = zeedle_core::update::download_path_for(&info);
            self.set_update_state(UPDATE_DOWNLOADING);
            self.set_update_progress(0.0);
            self.set_update_progress_text(format!("0.0 MB / {}", format_mb(info.asset_size)));
            self.set_update_error(String::new());
            let handle = Arc::new(self.get_thread_handle());
            let last_percent = Arc::new(AtomicI32::new(-1));
            std::thread::spawn(move || {
                let progress_handle = Arc::clone(&handle);
                let last_percent = Arc::clone(&last_percent);
                let result = zeedle_core::update::download_update(
                    &info,
                    &dest,
                    move |downloaded: u64, total: u64| {
                        let percent = downloaded
                            .saturating_mul(100)
                            .checked_div(total)
                            .and_then(|value| i32::try_from(value).ok())
                            .unwrap_or(0);
                        if last_percent.swap(percent, Ordering::SeqCst) == percent {
                            return;
                        }
                        let text = format!(
                            "{} / {} ({}%)",
                            format_mb(downloaded),
                            format_mb(total),
                            percent.max(0)
                        );
                        let progress_handle = Arc::clone(&progress_handle);
                        progress_handle.invoke_mut(move |backend| {
                            backend.set_update_progress(percent.max(0) as f32);
                            backend.set_update_progress_text(text);
                        });
                    },
                );
                handle.invoke_mut(move |backend| match result {
                    Ok(path) => {
                        backend.installer = Some(path);
                        backend.set_update_progress(100.0);
                        backend.set_update_state(UPDATE_DOWNLOADED);
                    }
                    Err(error) => {
                        backend.set_update_state(UPDATE_FAILED);
                        backend.set_update_error(error.to_string());
                    }
                });
            });
        }
        #[cfg(not(windows))]
        let _ = info;
    }

    /// Save, stop audio, launch the installer, then ask QML to quit for real
    /// (through the `install_launched` signal, like the tray's Exit) so the
    /// close-to-tray interception in `onClosing` is bypassed.
    #[qslot]
    fn install_update(&mut self) {
        let Some(path) = self.installer.clone() else {
            return;
        };
        self.persist_update_fields();
        audio::stop();
        #[cfg(not(windows))]
        let _ = &path;
        #[cfg(windows)]
        let result = zeedle_core::update::launch_installer(&path);
        #[cfg(not(windows))]
        let result = Err(zeedle_core::update::UpdateError::UnsupportedPlatform);
        match result {
            Ok(()) => {
                log::info!("installer launched, quitting so it can replace the app");
                self.install_launched();
            }
            Err(error) => {
                self.set_update_state(UPDATE_FAILED);
                self.set_update_error(error.to_string());
            }
        }
    }

    #[qslot]
    fn skip_update(&mut self) {
        let version = self.update_version.clone();
        self.set_skipped_update_version(version);
        self.set_update_state(UPDATE_IDLE);
        self.persist_update_fields();
    }

    #[qslot]
    fn set_check_for_updates(&mut self, enabled: bool) {
        let changed = self.check_for_updates_auto != enabled;
        self.check_for_updates_auto = enabled;
        self.check_for_updates_changed();
        if !changed {
            return;
        }
        self.update_config_loaded = true;
        self.persist_update_fields();
        log::info!("automatic update checks {enabled}");
        // Turning the switch on is an explicit request: check now.
        #[cfg(windows)]
        if enabled {
            self.set_update_state(UPDATE_CHECKING);
            self.set_update_error(String::new());
            self.spawn_update_check(true);
        }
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

    #[qsignal]
    fn update_state_changed(&mut self);

    #[qsignal]
    fn update_version_changed(&mut self);

    #[qsignal]
    fn update_url_changed(&mut self);

    #[qsignal]
    fn update_progress_changed(&mut self);

    #[qsignal]
    fn update_progress_text_changed(&mut self);

    #[qsignal]
    fn update_error_changed(&mut self);

    #[qsignal]
    fn check_for_updates_changed(&mut self);

    #[qsignal]
    fn last_update_check_changed(&mut self);

    #[qsignal]
    fn skipped_update_version_changed(&mut self);

    /// Installer launched; QML mirrors the tray Exit (`quitting = true`,
    /// save, `Qt.quit()`) so close-to-tray cannot intercept the quit.
    #[qsignal]
    fn install_launched(&mut self);
}

impl Backend {
    /// Runs on the Qt thread with the tray's menu or icon command.
    fn on_tray_command(&mut self, command: tray::TrayCommand) {
        self.tray_command(command.as_str().to_owned());
    }

    // -- self-update helpers (Qt thread only) ------------------------------
    fn set_update_state(&mut self, state: i32) {
        self.update_state = state;
        self.update_state_changed();
    }

    #[cfg(windows)]
    fn set_update_version(&mut self, version: String) {
        self.update_version = version;
        self.update_version_changed();
    }

    #[cfg(windows)]
    fn set_update_url(&mut self, url: String) {
        self.update_url = url;
        self.update_url_changed();
    }

    #[cfg(windows)]
    fn set_update_progress(&mut self, progress: f32) {
        self.update_progress = progress;
        self.update_progress_changed();
    }

    #[cfg(windows)]
    fn set_update_progress_text(&mut self, text: String) {
        self.update_progress_text = text;
        self.update_progress_text_changed();
    }

    fn set_update_error(&mut self, error: String) {
        self.update_error = error;
        self.update_error_changed();
    }

    fn set_last_update_check(&mut self, checked: i64) {
        self.last_update_check = checked;
        self.last_update_check_changed();
    }

    fn set_skipped_update_version(&mut self, version: String) {
        self.skipped_update_version = version;
        self.skipped_update_version_changed();
    }

    /// Adopt the update fields from a loaded/saved config as the in-memory
    /// source of truth.
    fn sync_update_config(&mut self, config: &config::Config) {
        self.check_for_updates_auto = config.check_for_updates;
        self.check_for_updates_changed();
        self.set_last_update_check(i64::try_from(config.last_update_check).unwrap_or(i64::MAX));
        self.set_skipped_update_version(config.skipped_update_version.clone());
        self.update_config_loaded = true;
    }

    /// Persist just the update fields, leaving every other field at its
    /// latest value (the QML-owned settings may be newer than any snapshot
    /// this backend could hold).
    fn persist_update_fields(&self) {
        let mut config = config::Config::load();
        config.check_for_updates = self.check_for_updates_auto;
        config.last_update_check = u64::try_from(self.last_update_check).unwrap_or(0);
        config.skipped_update_version.clone_from(&self.skipped_update_version);
        if let Err(error) = config.save() {
            log::error!("failed to save update settings: {error}");
        }
    }

    /// Blocking check on a worker thread; the result returns through
    /// `invoke_mut` like the library scan, never touching QObjects off the
    /// Qt thread. Automatic checks sleep ~3s first so startup is settled.
    #[cfg(windows)]
    fn spawn_update_check(&mut self, manual: bool) {
        {
            self.update_check_id = self.update_check_id.wrapping_add(1);
            let id = self.update_check_id;
            let handle = self.get_thread_handle();
            std::thread::spawn(move || {
                if !manual {
                    std::thread::sleep(Duration::from_millis(3000));
                }
                let result =
                    zeedle_core::update::check_for_update(UPDATE_GUI_ID, env!("CARGO_PKG_VERSION"));
                handle.invoke_mut(move |backend| backend.finish_update_check(result, manual, id));
            });
        }
    }

    #[cfg(windows)]
    fn finish_update_check(
        &mut self,
        result: Result<zeedle_core::update::UpdateOutcome, zeedle_core::update::UpdateError>,
        manual: bool,
        id: u64,
    ) {
        use zeedle_core::update::UpdateOutcome;

        if self.update_check_id != id {
            return;
        }
        let now = zeedle_core::update::now_unix();
        self.set_last_update_check(i64::try_from(now).unwrap_or(i64::MAX));
        self.persist_update_fields();
        self.set_update_error(String::new());
        match result {
            Ok(UpdateOutcome::UpToDate) => {
                self.set_update_state(if manual {
                    UPDATE_UP_TO_DATE
                } else {
                    UPDATE_IDLE
                });
            }
            Ok(UpdateOutcome::Available(info)) => {
                // Automatic checks respect a skipped version; a manual check
                // is an explicit request and always surfaces the update.
                let skipped = !manual
                    && !self.skipped_update_version.is_empty()
                    && self.skipped_update_version == info.version;
                self.set_update_version(info.version.clone());
                self.set_update_url(info.html_url.clone());
                self.available = Some(info.clone());
                self.set_update_state(if skipped {
                    UPDATE_IDLE
                } else {
                    UPDATE_AVAILABLE
                });
                if skipped {
                    log::info!("update {} available but skipped by the user", info.version);
                }
            }
            Err(error) => {
                if manual {
                    self.set_update_state(UPDATE_FAILED);
                    self.set_update_error(error.to_string());
                } else {
                    self.set_update_state(UPDATE_IDLE);
                    log::warn!("automatic update check failed: {error}");
                }
            }
        }
    }
}
