//! Application state and the CPUI `App` implementation.

use std::{
    path::PathBuf,
    sync::mpsc::{Receiver, TryRecvError},
    time::{Duration, Instant},
};

use cpui::{AppControl, Appearance, Bitmap, Ui, Waker, Window};
use zeedle_core::{
    audio::{self, PlaybackState},
    playback::PlaybackSelection,
};

use crate::{
    config::Config,
    i18n::{Language, tr},
    library,
    theme::Palette,
    types::{EditorMetadata, LyricItem, Page, PlayMode, SongInfo, SortField},
};
/// The shared cover art shown when a song has none.
pub const COVER_PNG: &[u8] = zeedle_assets::COVER_PNG;

/// The metadata editor's transient state.
#[derive(Default)]
pub struct EditState {
    pub song: Option<SongInfo>,
    pub title: String,
    pub artist: String,
    pub album: String,
    pub cover_path: String,
    pub cover_name: String,
    pub cover_preview: Option<Bitmap>,
    pub lyrics_path: String,
    pub lyrics_name: String,
    pub lyrics_preview: String,
    pub error: String,
    pub saving: bool,
}

/// The update check/download state, mirroring the Slint frontend's legend:
/// 0 idle, 1 checking, 2 up-to-date, 3 available, 4 downloading, 5 downloaded,
/// 6 failed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UpdateStatus {
    #[default]
    Idle,
    Checking,
    UpToDate,
    Available,
    Downloading,
    Downloaded,
    Failed,
}

/// A result reported by an update check or download thread.
pub(crate) enum UpdateMessage {
    Check {
        manual: bool,
        respect_skipped: bool,
        result: Result<zeedle_core::update::UpdateOutcome, zeedle_core::update::UpdateError>,
    },
    Progress(u64, u64),
    DownloadFinished(Result<PathBuf, zeedle_core::update::UpdateError>),
}

pub struct App {
    pub config: Config,
    pub page: Page,
    pub sidebar_expanded: bool,
    pub language: Language,
    pub songs: Vec<SongInfo>,
    /// Bumped whenever `songs` is replaced; keys the order/search caches.
    pub songs_version: u32,
    /// Indices into `songs` in gallery display order, recomputed only when
    /// the library or the sort changes instead of cloning every song and
    /// re-sorting on every frame.
    order_cache: Vec<u32>,
    order_version: u32,
    order_field: SortField,
    order_ascending: bool,
    /// The query the cached search indices belong to.
    search_cache_query: String,
    search_cache_version: u32,
    search_cache: Vec<u32>,
    pub current: Option<SongInfo>,
    pub lyrics: Vec<LyricItem>,
    pub art: Option<Bitmap>,
    pub cover: Option<Bitmap>,
    pub query: String,
    pub loading: bool,
    pub sort_field: SortField,
    pub ascending: bool,
    pub mode: PlayMode,
    pub seek_preview: Option<f32>,
    pub seek_preview_at: Option<Instant>,
    pub volume: f32,
    pub show_spectrum: bool,
    pub follow_system_theme: bool,
    pub light_ui: bool,
    pub close_to_tray: bool,
    pub directory: PathBuf,
    pub gallery_offset: f32,
    pub gallery_offset_restored: bool,
    pub page_error: String,
    pub history: PlaybackSelection<String>,
    pub edit: EditState,
    pub delete_target: Option<SongInfo>,
    /// The worker's count of finished tracks as last seen; a change advances the playlist.
    pub completed_tracks: Option<u32>,
    pub playback: PlaybackState,
    /// Set by a change that should be written at the next close.
    pub config_dirty: bool,
    pub manual_lyrics_until: Option<Instant>,
    pub last_auto_lyric: Option<usize>,
    pub lyric_scroll_ignore_until: Option<Instant>,
    pub last_lyric_top: Option<usize>,
    /// Set while a page change asks the search input to lose focus.
    pub blur_requested: bool,
    /// The background scan in flight, and the folder it reads.
    pub scan_rx: Option<Receiver<Vec<SongInfo>>>,
    pub scan_path: Option<PathBuf>,
    /// A scan asked for while another was running.
    pub pending_scan: Option<PathBuf>,
    /// Time origin for the library loading animation.
    pub startup: Instant,
    /// Whether the rodio backend runs; off in offscreen tests, which must not open an
    /// audio device.
    pub audio_enabled: bool,
    /// Whether settings are written to the config file on exit; off in tests.
    pub persist_config: bool,
    /// Where the config is written on exit; [`Config::path`] in production.
    pub config_path: PathBuf,
    /// Set once the config has been written on exit, so no exit path writes twice.
    pub config_saved: bool,
    /// A text input has keyboard focus this frame, which suppresses app shortcuts.
    pub text_focused: bool,
    /// The sidebar's animated width this frame.
    pub sidebar_width: f32,
    /// A playback change happened outside `ui`, so the next frame must be drawn
    /// even if the player was paused when it did.
    pub needs_repaint: bool,
    /// The first scan is started from `update`, where a waker can wake the
    /// app when it finishes.
    pub scan_started: bool,
    /// A close asked to keep the window in the tray.
    pub hide_after_close: bool,
    /// The tray's Exit was chosen.
    pub quit_requested: bool,
    pub tray: Option<crate::tray::Tray>,
    pub tray_language: Option<Language>,
    /// The platform refused a tray icon; do not try again.
    pub tray_failed: bool,
    /// The update check/download state shown on the About page.
    pub update_status: UpdateStatus,
    /// The newer release found by the last check, if any.
    pub update_available: Option<zeedle_core::update::ReleaseInfo>,
    /// The downloaded installer, ready to launch.
    pub update_installer: Option<PathBuf>,
    /// Download progress, as a percentage (0-100).
    pub update_progress: f32,
    /// Download progress as `x.x MB / y.y MB (n%)`.
    pub update_progress_text: String,
    /// The last manual check/download/install error, shown on failure.
    pub update_error: String,
    /// The background check in flight.
    pub update_check_rx: Option<Receiver<UpdateMessage>>,
    /// The background download in flight.
    pub update_download_rx: Option<Receiver<UpdateMessage>>,
    /// The throttled automatic check runs once, from `update`.
    pub update_auto_check_started: bool,
}

impl App {
    pub fn new(config: Config) -> App {
        let directory = if config.song_dir.as_os_str().is_empty() {
            PathBuf::from(library::default_music_dir())
        } else {
            config.song_dir.clone()
        };
        let cover = Bitmap::from_png(COVER_PNG).ok();
        let sidebar_width = if config.sidebar_expanded {
            crate::theme::SIDEBAR_EXPANDED
        } else {
            crate::theme::SIDEBAR_COLLAPSED
        };
        let mut app = App {
            page: Page::from_index(config.current_page),
            sidebar_expanded: config.sidebar_expanded,
            language: Language::parse(&config.lang),
            sort_field: SortField::from_key(config.sort_key),
            ascending: config.sort_ascending,
            mode: config.play_mode,
            volume: config.volume,
            show_spectrum: config.show_spectrum,
            follow_system_theme: config.follow_system_theme,
            light_ui: config.light_ui,
            close_to_tray: config.close_to_tray,
            gallery_offset: config.gallery_viewport_y,
            gallery_offset_restored: false,
            directory,
            config,
            songs: Vec::new(),
            songs_version: 0,
            order_cache: Vec::new(),
            order_version: u32::MAX,
            order_field: SortField::SongName,
            order_ascending: true,
            search_cache_query: String::new(),
            search_cache_version: u32::MAX,
            search_cache: Vec::new(),
            current: None,
            lyrics: Vec::new(),
            art: cover.clone(),
            cover,
            query: String::new(),
            loading: false,
            seek_preview: None,
            seek_preview_at: None,
            page_error: String::new(),
            history: PlaybackSelection::default(),
            edit: EditState::default(),
            delete_target: None,
            completed_tracks: None,
            playback: {
                let mut playback = PlaybackState::default();
                audio::snapshot_into(&mut playback);
                playback
            },
            config_dirty: false,
            manual_lyrics_until: None,
            last_auto_lyric: None,
            lyric_scroll_ignore_until: None,
            last_lyric_top: None,
            blur_requested: false,
            scan_rx: None,
            scan_path: None,
            pending_scan: None,
            startup: Instant::now(),
            audio_enabled: true,
            persist_config: true,
            config_path: Config::path(),
            config_saved: false,
            text_focused: false,
            sidebar_width,
            needs_repaint: false,
            scan_started: false,
            hide_after_close: false,
            quit_requested: false,
            tray: None,
            tray_language: None,
            tray_failed: false,
            update_status: UpdateStatus::Idle,
            update_available: None,
            update_installer: None,
            update_progress: 0.0,
            update_progress_text: String::new(),
            update_error: String::new(),
            update_check_rx: None,
            update_download_rx: None,
            update_auto_check_started: false,
        };
        audio::set_volume(app.volume);
        audio::set_spectrum_enabled(app.show_spectrum);
        // The scan itself starts in `update`, so its thread can wake the app
        // when the list is ready.
        app.loading = true;
        app
    }

    /// The translated text of `key`.
    pub fn t(&self, key: &str) -> &'static str {
        tr(self.language, key)
    }

    /// The colors of the current appearance.
    pub fn palette(ui: &Ui<'_>) -> Palette {
        Palette::for_dark(ui.theme().is_dark())
    }

    pub fn touch_config(&mut self) {
        self.config_dirty = true;
    }

    /// Writes the config to disk. Only ever called from `update`'s exit
    /// paths, so the file changes only when the app itself exits — never per
    /// change, and never when a close merely hides the window in the tray.
    /// Written at most once.
    pub fn save_config_on_exit(&mut self) {
        if !self.persist_config || self.config_saved {
            return;
        }
        self.config_dirty = false;
        let pending = self.loading && self.current.is_none();
        self.config = Config {
            song_dir: self.directory.clone(),
            current_song_path: if pending {
                self.config.current_song_path.clone()
            } else {
                self.current.as_ref().map(|song| PathBuf::from(&song.song_path))
            },
            progress: if pending {
                self.config.progress
            } else {
                self.position()
            },
            play_mode: self.mode,
            sort_key: self.sort_field.to_key(),
            sort_ascending: self.ascending,
            lang: self.language.config_value(),
            light_ui: self.light_ui,
            follow_system_theme: self.follow_system_theme,
            volume: self.volume,
            show_spectrum: self.show_spectrum,
            current_page: self.page.index() as i32,
            sidebar_expanded: self.sidebar_expanded,
            gallery_viewport_y: self.gallery_offset,
            close_to_tray: self.close_to_tray,
            check_for_updates: self.config.check_for_updates,
            last_update_check: self.config.last_update_check,
            skipped_update_version: self.config.skipped_update_version.clone(),
        };
        match self.config.save_at(&self.config_path) {
            Ok(()) => {
                self.config_saved = true;
                log::info!("saved config to {}", self.config_path.display());
            }
            Err(error) => log::error!("failed to save config: {error}"),
        }
    }

    /// The appearance the config asks for.
    pub fn appearance(&self) -> Appearance {
        if self.follow_system_theme {
            Appearance::System
        } else if self.light_ui {
            Appearance::Light
        } else {
            Appearance::Dark
        }
    }

    /// The position shown: the finger's or a just-requested seek until the worker confirms it.
    pub fn position(&self) -> f32 {
        self.seek_preview.unwrap_or(self.playback.position)
    }

    pub fn duration(&self) -> f32 {
        self.playback.duration
    }

    pub fn paused(&self) -> bool {
        self.playback.paused
    }

    /// The indices into `songs` in the order the gallery shows them,
    /// recomputed only when the library or the sort has changed.
    pub fn displayed_order(&mut self) -> Vec<u32> {
        if self.order_version != self.songs_version
            || self.order_field != self.sort_field
            || self.order_ascending != self.ascending
        {
            let field = self.sort_field;
            let ascending = self.ascending;
            let column = match field {
                SortField::SongName => zeedle_core::library::SortField::Title,
                SortField::Singer => zeedle_core::library::SortField::Artist,
                SortField::DurationSecs => zeedle_core::library::SortField::Duration,
            };
            self.order_cache = zeedle_core::library::sorted_indices(&self.songs, column, ascending)
                .into_iter()
                .map(|i| i as u32)
                .collect();
            self.order_version = self.songs_version;
            self.order_field = field;
            self.order_ascending = ascending;
        }
        self.order_cache.clone()
    }

    /// The indices of the scored search results for the current query,
    /// recomputed only when the library or the query has changed.
    pub fn search_order(&mut self) -> Vec<u32> {
        if self.search_cache_version != self.songs_version || self.search_cache_query != self.query
        {
            self.search_cache = search_indices(&self.songs, &self.query);
            self.search_cache_version = self.songs_version;
            self.search_cache_query = self.query.clone();
        }
        self.search_cache.clone()
    }

    /// Starts reading `path` in the background; [`App::poll_scan`] applies it.
    pub fn refresh_songs(&mut self, path: PathBuf) {
        self.start_scan(path, None);
    }

    /// Starts a scan, waking the app with `waker` when it finishes.
    pub fn start_scan(&mut self, path: PathBuf, waker: Option<Waker>) {
        if self.scan_rx.is_some() {
            self.pending_scan = Some(path);
            return;
        }
        self.loading = true;
        self.page_error.clear();
        let (sender, receiver) = std::sync::mpsc::channel();
        self.scan_rx = Some(receiver);
        self.scan_path = Some(path.clone());
        std::thread::Builder::new()
            .name("zeedle-scan".into())
            .spawn(move || {
                let songs = library::scan(&path);
                let _ = sender.send(songs);
                if let Some(waker) = waker {
                    waker.wake();
                }
            })
            .expect("could not start the library scan");
    }

    /// Applies a finished scan, if one is ready.
    pub fn poll_scan(&mut self) {
        let Some(receiver) = &self.scan_rx else {
            return;
        };
        match receiver.try_recv() {
            Ok(songs) => {
                let path = self.scan_path.take().unwrap_or_default();
                self.scan_rx = None;
                self.apply_scan(songs, path);
                self.start_pending_scan();
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                self.scan_rx = None;
                self.loading = false;
                self.start_pending_scan();
            }
        }
    }

    fn start_pending_scan(&mut self) {
        if let Some(path) = self.pending_scan.take() {
            self.refresh_songs(path);
        }
    }

    /// Starts a background update check for this frontend; [`App::poll_update`]
    /// applies its result. Automatic checks sleep first so startup stays quiet;
    /// manual checks (and those from turning the automatic check on) run now.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn start_update_check(
        &mut self,
        manual: bool,
        respect_skipped: bool,
        waker: Option<Waker>,
    ) {
        if self.update_check_rx.is_some() {
            return;
        }
        self.update_status = UpdateStatus::Checking;
        self.update_error.clear();
        self.needs_repaint = true;
        let (sender, receiver) = std::sync::mpsc::channel();
        self.update_check_rx = Some(receiver);
        let spawned =
            std::thread::Builder::new().name("zeedle-update-check".into()).spawn(move || {
                if !manual {
                    std::thread::sleep(Duration::from_millis(3000));
                }
                let result =
                    zeedle_core::update::check_for_update("cpui", env!("CARGO_PKG_VERSION"));
                let _ = sender.send(UpdateMessage::Check {
                    manual,
                    respect_skipped,
                    result,
                });
                if let Some(waker) = waker {
                    waker.wake();
                }
            });
        if let Err(error) = spawned {
            self.update_check_rx = None;
            self.update_status = UpdateStatus::Failed;
            self.update_error = error.to_string();
            log::error!("could not start the update check: {error}");
        }
    }

    /// Downloads the available release in the background, reporting progress
    /// through [`App::poll_update`].
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn start_update_download(&mut self) {
        if self.update_download_rx.is_some() {
            return;
        }
        let Some(info) = self.update_available.clone() else {
            return;
        };
        self.update_status = UpdateStatus::Downloading;
        self.update_error.clear();
        self.update_progress = 0.0;
        self.update_progress_text = format!("0.0 MB / {}", format_mb(info.asset_size));
        self.needs_repaint = true;
        let dest = zeedle_core::update::download_path_for(&info);
        let (sender, receiver) = std::sync::mpsc::channel();
        self.update_download_rx = Some(receiver);
        let progress_sender = sender.clone();
        let spawned =
            std::thread::Builder::new().name("zeedle-update-download".into()).spawn(move || {
                let result =
                    zeedle_core::update::download_update(&info, &dest, move |done, total| {
                        let _ = progress_sender.send(UpdateMessage::Progress(done, total));
                    });
                let _ = sender.send(UpdateMessage::DownloadFinished(result));
            });
        if let Err(error) = spawned {
            self.update_download_rx = None;
            self.update_status = UpdateStatus::Failed;
            self.update_error = error.to_string();
            log::error!("could not start the update download: {error}");
        }
    }

    /// Applies finished update checks and downloads, if any are ready.
    pub fn poll_update(&mut self) {
        let mut messages = Vec::new();
        let mut check_disconnected = false;
        let mut download_disconnected = false;
        if let Some(receiver) = &self.update_check_rx {
            loop {
                match receiver.try_recv() {
                    Ok(message) => messages.push(message),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        check_disconnected = true;
                        break;
                    }
                }
            }
        }
        if let Some(receiver) = &self.update_download_rx {
            loop {
                match receiver.try_recv() {
                    Ok(message) => messages.push(message),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        download_disconnected = true;
                        break;
                    }
                }
            }
        }
        for message in messages {
            self.apply_update_message(message);
        }
        if check_disconnected && self.update_check_rx.is_some() {
            self.update_check_rx = None;
            if self.update_status == UpdateStatus::Checking {
                self.update_status = UpdateStatus::Idle;
            }
        }
        if download_disconnected && self.update_download_rx.is_some() {
            self.update_download_rx = None;
            if self.update_status == UpdateStatus::Downloading {
                self.update_status = UpdateStatus::Idle;
            }
        }
    }

    fn apply_update_message(&mut self, message: UpdateMessage) {
        use zeedle_core::update::UpdateOutcome;

        match message {
            UpdateMessage::Check {
                manual,
                respect_skipped,
                result,
            } => {
                self.update_check_rx = None;
                // Every finished check, automatic or manual, re-arms the
                // throttle; the exit save persists the new timestamp.
                self.config.last_update_check = zeedle_core::update::now_unix();
                self.touch_config();
                self.update_error.clear();
                match result {
                    Ok(UpdateOutcome::UpToDate) => {
                        self.update_status = if manual {
                            UpdateStatus::UpToDate
                        } else {
                            UpdateStatus::Idle
                        };
                    }
                    Ok(UpdateOutcome::Available(info)) => {
                        let skipped = respect_skipped
                            && !self.config.skipped_update_version.is_empty()
                            && self.config.skipped_update_version == info.version;
                        self.update_available = Some(info.clone());
                        self.update_status = if skipped {
                            UpdateStatus::Idle
                        } else {
                            UpdateStatus::Available
                        };
                        if skipped {
                            log::info!("update {} available but skipped by the user", info.version);
                        }
                    }
                    Err(error) => {
                        if manual {
                            self.update_status = UpdateStatus::Failed;
                            self.update_error = error.to_string();
                        } else {
                            self.update_status = UpdateStatus::Idle;
                            log::warn!("automatic update check failed: {error}");
                        }
                    }
                }
            }
            UpdateMessage::Progress(downloaded, total) => {
                let percent =
                    downloaded.saturating_mul(100).checked_div(total).unwrap_or(0).min(100);
                if (self.update_progress as u64) == percent {
                    return;
                }
                self.update_progress = percent as f32;
                self.update_progress_text =
                    format!("{} / {} ({}%)", format_mb(downloaded), format_mb(total), percent);
            }
            UpdateMessage::DownloadFinished(result) => {
                self.update_download_rx = None;
                match result {
                    Ok(path) => {
                        self.update_installer = Some(path);
                        self.update_progress = 100.0;
                        self.update_status = UpdateStatus::Downloaded;
                        self.update_error.clear();
                    }
                    Err(error) => {
                        self.update_status = UpdateStatus::Failed;
                        self.update_error = error.to_string();
                    }
                }
            }
        }
        self.needs_repaint = true;
    }

    /// Records the available version as skipped; automatic checks stay quiet
    /// about it from then on (manual checks ignore the skip).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn skip_available_update(&mut self) {
        let Some(info) = self.update_available.clone() else {
            return;
        };
        self.config.skipped_update_version = info.version;
        self.touch_config();
        self.update_status = UpdateStatus::Idle;
        self.update_error.clear();
        self.needs_repaint = true;
    }

    /// Saves the config, stops playback and launches the downloaded installer.
    /// Returns whether the caller should quit for real (not hide to the tray)
    /// so the installer can replace the app files.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn install_downloaded_update(&mut self) -> bool {
        let Some(path) = self.update_installer.clone() else {
            return false;
        };
        self.save_config_on_exit();
        if self.audio_enabled {
            audio::stop();
        }
        match zeedle_core::update::launch_installer(&path) {
            Ok(()) => {
                log::info!("installer launched, quitting so it can replace the app");
                true
            }
            Err(error) => {
                self.update_status = UpdateStatus::Failed;
                self.update_error = error.to_string();
                self.needs_repaint = true;
                false
            }
        }
    }

    fn apply_scan(&mut self, songs: Vec<SongInfo>, path: PathBuf) {
        log::info!("applying library scan: {} songs", songs.len());
        self.songs_version = self.songs_version.wrapping_add(1);
        self.songs = songs;
        // The shared scanner already returned title order.
        self.order_cache = (0..self.songs.len() as u32).collect();
        self.order_field = SortField::SongName;
        self.order_ascending = true;
        self.order_version = self.songs_version;
        self.directory = path;
        let current_path = self.current.as_ref().map(|song| song.song_path.clone());
        let updated_current = current_path
            .as_ref()
            .and_then(|path| self.songs.iter().find(|song| same_song_path(&song.song_path, path)))
            .cloned();
        if let Some(current) = updated_current {
            self.current = Some(current);
        }
        if self.songs.is_empty() {
            if self.audio_enabled {
                audio::stop();
            }
            self.history.reset();
            self.current = None;
            self.lyrics.clear();
            self.art = self.cover.clone();
            self.seek_preview = Some(0.0);
            self.loading = false;
            return;
        }
        let requested =
            self.config.current_song_path.as_ref().map(|path| path.to_string_lossy().into_owned());
        let active = self
            .songs
            .iter()
            .find(|song| {
                same_song_path(
                    &song.song_path,
                    current_path.as_deref().or(requested.as_deref()).unwrap_or(""),
                )
            })
            .or_else(|| self.songs.first())
            .cloned();
        let current_exists = self
            .current
            .as_ref()
            .is_some_and(|current| self.songs.iter().any(|s| s.song_path == current.song_path));
        if !current_exists && let Some(active) = active {
            // An unrecorded preview replaces the current song, so the
            // selection cursor no longer describes it: start it over.
            self.history.reset();
            if self.audio_enabled {
                audio::stop();
            }
            let restore_progress =
                if same_song_path(&active.song_path, requested.as_deref().unwrap_or("")) {
                    self.config.progress.clamp(0.0, active.duration_secs)
                } else {
                    0.0
                };
            self.current = Some(active.clone());
            self.last_auto_lyric = None;
            if self.audio_enabled {
                audio::play(active.song_path.clone(), false);
            }
            if restore_progress > 0.0 {
                self.seek_to(restore_progress);
            }
            self.lyrics = library::read_lyrics(std::path::Path::new(&active.song_path));
            self.art = cover_bitmap(&active.song_path).or_else(|| self.cover.clone());
        }
        self.loading = false;
        self.needs_repaint = true;
    }

    /// Plays `song`, adding it to the history unless `add_history` is false.
    pub fn play_song(&mut self, song: &SongInfo, add_history: bool) {
        self.current = Some(song.clone());
        self.last_auto_lyric = None;
        self.seek_preview = Some(0.0);
        // The preview must be able to clear itself: without a timestamp the
        // worker's position below would never replace it, freezing the bar at 0.
        self.seek_preview_at = Some(Instant::now());
        self.page_error.clear();
        if add_history {
            self.history.record(song.song_path.clone());
        }
        if self.audio_enabled {
            audio::play(song.song_path.clone(), true);
        }
        self.lyrics = library::read_lyrics(std::path::Path::new(&song.song_path));
        self.art = cover_bitmap(&song.song_path).or_else(|| self.cover.clone());
        self.needs_repaint = true;
        self.touch_config();
    }

    pub fn play_next(&mut self) {
        self.step(true);
    }

    pub fn play_previous(&mut self) {
        self.step(false);
    }

    fn step(&mut self, forward: bool) {
        // The shared core state selects from the displayed (sorted) queue
        // and applies the history side effect itself.
        let order = self.displayed_order();
        let queue: Vec<String> =
            order.iter().map(|&i| self.songs[i as usize].song_path.clone()).collect();
        let current = self.current.as_ref().map(|song| song.song_path.clone());
        if let Some(position) = self.history.step(&queue, current.as_ref(), self.mode, forward) {
            let song = self.songs[order[position] as usize].clone();
            self.play_song(&song, false);
        }
    }

    pub fn toggle_play(&mut self) {
        if self.current.is_none() {
            let order = self.displayed_order();
            if let Some(&first) = order.first() {
                let song = self.songs[first as usize].clone();
                self.play_song(&song, true);
            }
            return;
        }
        let target = !self.paused();
        if self.audio_enabled {
            let actual = audio::set_paused(target);
            self.playback.paused = actual;
        } else {
            self.playback.paused = target;
        }
        self.needs_repaint = true;
    }

    /// Seeks to `seconds`, showing the target until the worker reports it back.
    pub fn seek_to(&mut self, seconds: f32) {
        let limit = self.duration();
        let next = if limit > 0.0 {
            seconds.clamp(0.0, limit)
        } else {
            seconds
        };
        self.seek_preview = Some(next);
        self.seek_preview_at = Some(Instant::now());
        self.needs_repaint = true;
        if self.audio_enabled {
            audio::seek(next);
        }
    }

    /// Seeks by `seconds`, snapping to lyric lines on the lyrics page.
    pub fn seek_by(&mut self, seconds: f32) {
        if self.page == Page::Lyrics && !self.lyrics.is_empty() {
            let position = self.position();
            let target = if seconds < 0.0 {
                self.lyrics
                    .iter()
                    .rev()
                    .find(|line| line.time < position - 0.5)
                    .map_or(0.0, |line| line.time)
            } else {
                self.lyrics
                    .iter()
                    .find(|line| line.time > position + 0.5)
                    .map_or(position, |line| line.time)
            };
            self.seek_to(target);
        } else {
            self.seek_to(self.position() + seconds);
        }
    }

    /// The index of the lyric line playing at `seconds`.
    pub fn lyric_index_at(&self, seconds: f32) -> Option<usize> {
        let mut active = None;
        for (index, line) in self.lyrics.iter().enumerate() {
            if line.time > seconds {
                break;
            }
            active = Some(index);
        }
        active
    }

    pub fn navigate_to_page(&mut self, page: Page) {
        self.blur_requested = true;
        if page == Page::Lyrics {
            self.last_auto_lyric = None;
            self.last_lyric_top = None;
            self.lyric_scroll_ignore_until = Some(Instant::now() + Duration::from_millis(500));
        }
        self.page = page;
        self.touch_config();
    }

    /// Reads the worker once per frame and carries out what changed.
    pub fn poll_playback(&mut self) {
        if self.audio_enabled {
            audio::snapshot_into(&mut self.playback);
        }
        if let Some(target) = self.seek_preview
            && ((self.playback.position - target).abs() <= 0.5
                || self
                    .seek_preview_at
                    .is_some_and(|at| at.elapsed() > Duration::from_millis(1500)))
        {
            self.seek_preview = None;
            self.seek_preview_at = None;
        }
        if !self.audio_enabled {
            return;
        }
        match self.completed_tracks {
            None => self.completed_tracks = Some(self.playback.completed),
            Some(seen) if seen != self.playback.completed => {
                self.completed_tracks = Some(self.playback.completed);
                self.play_next();
            }
            _ => {}
        }
    }

    /// Handles the app-wide keyboard shortcuts, suppressed while editing text.
    pub fn shortcuts(&mut self, ui: &mut Ui<'_>) {
        use cpui::Key;
        // The reference disables every shortcut while text is edited.
        if self.text_focused {
            return;
        }
        if ui.key_pressed(Key::Space) {
            self.toggle_play();
        }
        if ui.key_pressed(Key::Left) {
            self.seek_by(-15.0);
        }
        if ui.key_pressed(Key::Right) {
            self.seek_by(15.0);
        }
        if ui.key_pressed(Key::Up) {
            self.play_previous();
        }
        if ui.key_pressed(Key::Down) {
            self.play_next();
        }
        let pages = [
            (Key::F1, Page::Gallery),
            (Key::F2, Page::Search),
            (Key::F3, Page::Lyrics),
            (Key::F4, Page::Settings),
            (Key::F5, Page::About),
        ];
        for (key, page) in pages {
            if ui.key_pressed(key) {
                self.navigate_to_page(page);
            }
        }
    }

    /// Creates the tray icon once, on the thread running the app's event loop.
    fn ensure_tray(&mut self, waker: Waker) {
        if self.tray.is_some() || self.tray_failed {
            return;
        }
        if let Some(tray) = crate::tray::Tray::new(self.language, waker) {
            self.tray = Some(tray);
            self.tray_language = Some(self.language);
        } else {
            self.tray_failed = true;
            log::warn!("system tray unavailable on this platform");
        }
    }

    /// Carries out the tray clicks and menu choices since the last frame.
    fn poll_tray(&mut self, app: &mut AppControl<'_>) {
        use crate::tray::TrayCommand;

        if let Some(tray) = &self.tray
            && self.tray_language != Some(self.language)
        {
            tray.set_language(self.language);
            self.tray_language = Some(self.language);
        }

        let commands: Vec<TrayCommand> = match &self.tray {
            Some(tray) => tray.events.try_iter().collect(),
            None => Vec::new(),
        };
        for command in commands {
            match command {
                TrayCommand::ShowWindow => app.focus_window(Window::MAIN),
                TrayCommand::Rescan => {
                    self.start_scan(self.directory.clone(), Some(app.waker()));
                }
                TrayCommand::Exit => self.quit_requested = true,
            }
        }
    }
}

impl cpui::App for App {
    fn ui(&mut self, ui: &mut Ui<'_>) {
        // A close kept in the tray redraws once; hide the window in that frame.
        if self.hide_after_close {
            self.hide_after_close = false;
            ui.hide_window();
        }
        self.text_focused = false;
        ui.set_appearance(self.appearance());
        if self.follow_system_theme {
            self.light_ui = !ui.theme().is_dark();
        }
        self.poll_scan();
        self.poll_playback();
        self.poll_update();
        let palette = Self::palette(ui);
        ui.container(cpui::Style::column().fill().bg(palette.page).border(1.0, palette.border))
            .children(|ui| {
                self.title_bar(ui);
                ui.row().fill().children(|ui| {
                    self.sidebar(ui);
                    self.content(ui);
                });
                self.error_toast(ui);
                self.dialogs(ui);
            });
        self.shortcuts(ui);
        if self.loading {
            ui.request_repaint_after(Duration::from_millis(50));
        } else if !self.paused() {
            ui.request_repaint_after(Duration::from_millis(80));
        }
        // A seek preview clears itself a little later; keep drawing until then.
        if self.seek_preview.is_some() {
            ui.request_repaint_after(Duration::from_millis(80));
        }
        // Update checks and downloads report through channels with no waker
        // when started from the About page; keep drawing while they run so
        // their progress and results are drained promptly.
        if matches!(self.update_status, UpdateStatus::Checking | UpdateStatus::Downloading) {
            ui.request_repaint_after(Duration::from_millis(80));
        }
        // Playback changed outside `ui` (a new song, a seek, a scan result):
        // draw once even if the worker was paused at the time.
        if self.needs_repaint {
            self.needs_repaint = false;
            ui.request_repaint();
        }
    }

    fn update(&mut self, app: &mut AppControl<'_>) {
        if self.audio_enabled {
            let waker = app.waker();
            audio::set_waker(std::sync::Arc::new(move || waker.wake()));
        }
        // The first scan runs here, where its thread can be handed a waker.
        if !self.scan_started {
            self.scan_started = true;
            self.start_scan(self.directory.clone(), Some(app.waker()));
        }
        // The throttled automatic update check likewise runs once from here,
        // so its thread can wake the app when it finishes. Windows only.
        if !self.update_auto_check_started {
            self.update_auto_check_started = true;
            #[cfg(windows)]
            if self.config.check_for_updates
                && zeedle_core::update::should_auto_check(
                    zeedle_core::update::now_unix(),
                    self.config.last_update_check,
                )
            {
                self.start_update_check(false, true, Some(app.waker()));
            }
        }
        self.poll_scan();
        self.poll_update();
        self.ensure_tray(app.waker());
        self.poll_tray(app);

        if self.hide_after_close {
            self.hide_after_close = false;
            app.hide_window(Window::MAIN);
        }
        if self.quit_requested {
            self.quit_requested = false;
            self.save_config_on_exit();
            app.quit();
            return;
        }
        // The last window closed for good: write the config and exit.
        if app.windows().is_empty() {
            self.save_config_on_exit();
            app.quit();
        }
    }

    fn close_requested(&mut self, _window: cpui::Window) -> bool {
        // No config write here: a close may only hide the window in the
        // tray, which is not an exit. When the close is accepted, `update`
        // runs with no window left and writes the config there; the tray's
        // Exit writes it the same way.
        if self.close_to_tray && self.tray.is_some() {
            self.hide_after_close = true;
            false
        } else {
            true
        }
    }
}

/// Formats a byte count as `x.x MB`, as the update progress text does.
fn format_mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
}

/// The cover art of `path` as a bitmap.
pub fn cover_bitmap(path: &str) -> Option<Bitmap> {
    library::cover_bytes(std::path::Path::new(path)).and_then(|bytes| bitmap_from_bytes(&bytes))
}

/// The largest edge of a cover bitmap. Covers are shown at most ~190 logical
/// pixels across, so a multi-megapixel embedded image is downscaled once at
/// load instead of keeping its full decoded size (several MB) for the whole
/// session.
const MAX_COVER_EDGE: u32 = 512;

/// Decodes an encoded image (PNG, JPEG or WebP, chosen by its magic bytes)
/// into a bitmap capped at [`MAX_COVER_EDGE`].
pub fn bitmap_from_bytes(bytes: &[u8]) -> Option<Bitmap> {
    let bitmap = if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        Bitmap::from_png(bytes).ok()
    } else if bytes.starts_with(&[0xff, 0xd8]) {
        Bitmap::from_jpeg(bytes).ok()
    } else if bytes.starts_with(b"RIFF") {
        Bitmap::from_webp(bytes).ok()
    } else {
        Bitmap::from_png(bytes).ok().or_else(|| Bitmap::from_jpeg(bytes).ok())
    }?;
    Some(cap_bitmap(bitmap))
}

fn cap_bitmap(bitmap: Bitmap) -> Bitmap {
    let (width, height) = bitmap.size();
    let longest = width.max(height);
    if longest <= MAX_COVER_EDGE || longest == 0 {
        return bitmap;
    }
    let scale = f64::from(MAX_COVER_EDGE) / f64::from(longest);
    let scaled_width = ((f64::from(width) * scale).round() as u32).max(1);
    let scaled_height = ((f64::from(height) * scale).round() as u32).max(1);
    let rgba = cpui_render::scale_rgba(
        bitmap.rgba(),
        width,
        (0, 0, width, height),
        (scaled_width, scaled_height),
    );
    Bitmap::from_rgba(scaled_width, scaled_height, rgba).unwrap_or(bitmap)
}

/// Paths compare after normalizing their separators, as on Windows.
pub fn same_song_path(left: &str, right: &str) -> bool {
    // Byte-wise: `\\` and `/` are ASCII and cannot appear inside a UTF-8
    // multibyte sequence, so this matches the old replace-based compare
    // without allocating two strings per call.
    left.len() == right.len()
        && left
            .bytes()
            .zip(right.bytes())
            .all(|(a, b)| a == b || ((a == b'\\' || a == b'/') && (b == b'\\' || b == b'/')))
}

/// The indices of the search scoring of the reference app, in result order.
pub fn search_indices(songs: &[SongInfo], raw_query: &str) -> Vec<u32> {
    zeedle_core::library::search_indices(songs, raw_query).into_iter().map(|i| i as u32).collect()
}

/// The metadata editor's fields, filled from a song.
pub fn load_editor(song: &SongInfo) -> EditState {
    let metadata: EditorMetadata = library::editor_metadata(std::path::Path::new(&song.song_path));
    EditState {
        song: Some(song.clone()),
        title: if metadata.title.is_empty() {
            song.song_name.clone()
        } else {
            metadata.title.clone()
        },
        artist: if metadata.artist.is_empty() {
            song.singer.clone()
        } else {
            metadata.artist.clone()
        },
        album: metadata.album.clone(),
        cover_path: String::new(),
        cover_name: String::new(),
        cover_preview: metadata
            .cover
            .as_deref()
            .and_then(bitmap_from_bytes)
            .or_else(|| cover_bitmap(&song.song_path)),
        lyrics_path: String::new(),
        lyrics_name: String::new(),
        lyrics_preview: metadata.lyrics.clone(),
        error: String::new(),
        saving: false,
    }
}

#[cfg(test)]
impl App {
    /// An app with sample data and no audio backend, for offscreen rendering.
    pub fn fixture() -> App {
        use crate::types::LyricItem;

        let names = [
            ("Aurora", "Nova Ensemble", 214.0),
            ("Blue Hour", "The Long Way Home", 187.0),
            ("Crimson Sky", "Ada Lovelace", 245.0),
            ("Driftwood", "Kōji Tanaka", 163.0),
            ("Echoes", "Nova Ensemble", 301.0),
            (
                "A Very Long Song Title That Keeps Going And Going",
                "An Artist With An Equally Long Name",
                278.0,
            ),
        ];
        let songs: Vec<SongInfo> = names
            .iter()
            .enumerate()
            .map(|(index, (name, artist, seconds))| SongInfo {
                id: index as i32,
                song_name: (*name).to_owned(),
                singer: (*artist).to_owned(),
                duration: format!("{:02}:{:02}", *seconds as u32 / 60, *seconds as u32 % 60),
                duration_secs: *seconds,
                song_path: format!("C:\\Users\\tester\\Music\\{name}.mp3"),
            })
            .collect();
        let lyrics: Vec<LyricItem> = [
            (4.0, "The first light on the water"),
            (12.0, "A quiet room, a slow refrain"),
            (20.5, "Every note a little longer"),
            (29.0, "And the night begins again"),
            (38.0, "Hold the moment, let it stay"),
            (46.5, "Nothing here is in a hurry"),
            (55.0, "Time is just another color"),
            (63.0, "Painted softly on the day"),
        ]
        .into_iter()
        .map(|(time, text)| LyricItem {
            time,
            duration: 8.0,
            text: text.to_owned(),
        })
        .collect();
        let cover = Bitmap::from_png(COVER_PNG).ok();
        let spectrum =
            (0..48).map(|index| ((index as f32 * 0.7).sin().abs() * 0.8 + 0.05).min(1.0)).collect();
        let config = Config {
            song_dir: PathBuf::from("C:\\Users\\tester\\Music"),
            light_ui: true,
            follow_system_theme: false,
            show_spectrum: true,
            volume: 0.7,
            ..Config::default()
        };
        App {
            page: Page::Gallery,
            sidebar_expanded: true,
            language: Language::En,
            songs: songs.clone(),
            songs_version: 0,
            order_cache: Vec::new(),
            order_version: u32::MAX,
            order_field: SortField::SongName,
            order_ascending: true,
            search_cache_query: String::new(),
            search_cache_version: u32::MAX,
            search_cache: Vec::new(),
            current: songs.first().cloned(),
            lyrics,
            art: cover.clone(),
            cover,
            query: String::new(),
            loading: false,
            sort_field: SortField::SongName,
            ascending: true,
            mode: PlayMode::InOrder,
            seek_preview: None,
            seek_preview_at: None,
            volume: 0.7,
            show_spectrum: true,
            follow_system_theme: false,
            light_ui: true,
            close_to_tray: false,
            directory: PathBuf::from("C:\\Users\\tester\\Music"),
            gallery_offset: 0.0,
            gallery_offset_restored: true,
            page_error: String::new(),
            history: songs[0].song_path.clone().into(),
            edit: EditState::default(),
            delete_target: None,
            completed_tracks: Some(0),
            playback: PlaybackState {
                position: 42.0,
                duration: 214.0,
                paused: false,
                volume: 0.7,
                error: String::new(),
                spectrum,
                completed: 0,
            },
            config_dirty: false,
            manual_lyrics_until: None,
            last_auto_lyric: None,
            lyric_scroll_ignore_until: None,
            last_lyric_top: None,
            blur_requested: false,
            scan_rx: None,
            scan_path: None,
            pending_scan: None,
            startup: std::time::Instant::now(),
            audio_enabled: false,
            persist_config: false,
            config_path: Config::path(),
            config_saved: false,
            text_focused: false,
            sidebar_width: crate::theme::SIDEBAR_EXPANDED,
            needs_repaint: false,
            scan_started: true,
            hide_after_close: false,
            quit_requested: false,
            tray: None,
            tray_language: None,
            tray_failed: true,
            update_status: UpdateStatus::Idle,
            update_available: None,
            update_installer: None,
            update_progress: 0.0,
            update_progress_text: String::new(),
            update_error: String::new(),
            update_check_rx: None,
            update_download_rx: None,
            // The fixture has no live event loop for the automatic check.
            update_auto_check_started: true,
            config,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

    use cpui::Window;

    use super::{App, MAX_COVER_EDGE, bitmap_from_bytes, same_song_path, search_indices};
    use crate::{config::Config, types::SongInfo};

    static NEXT_PATH: AtomicU64 = AtomicU64::new(0);

    fn temporary_config_path() -> PathBuf {
        std::env::temp_dir().join(format!(
            "zeedle-app-config-test-{}-{}.toml",
            std::process::id(),
            NEXT_PATH.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn persistable_app(path: PathBuf) -> App {
        let mut app = App::fixture();
        app.persist_config = true;
        app.config_path = path;
        app
    }

    fn song(name: &str, singer: &str) -> SongInfo {
        SongInfo {
            song_name: name.to_owned(),
            singer: singer.to_owned(),
            ..SongInfo::default()
        }
    }

    #[test]
    fn closing_the_window_does_not_write_the_config() {
        use cpui::App as _;

        let path = temporary_config_path();
        let mut app = persistable_app(path.clone());
        // Closing the window is an exit only once the framework has taken
        // the last window away, and a close kept in the tray is not an exit
        // at all; neither may write the file here.
        assert!(app.close_requested(Window::MAIN));
        assert!(!path.exists(), "config must only be written when the app exits");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn exit_during_initial_scan_retains_resume_point() {
        let path = temporary_config_path();
        let mut app = persistable_app(path.clone());
        app.loading = true;
        app.current = None;
        app.config.current_song_path = Some(PathBuf::from("saved.mp3"));
        app.config.progress = 42.;
        app.save_config_on_exit();
        let saved = Config::load_at(&path).unwrap();
        assert_eq!(saved.current_song_path, Some(PathBuf::from("saved.mp3")));
        assert_eq!(saved.progress, 42.);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn config_is_written_once_on_exit() {
        let path = temporary_config_path();
        let mut app = persistable_app(path.clone());
        app.volume = 0.33;
        app.touch_config();
        app.save_config_on_exit();
        assert_eq!(Config::load_at(&path).unwrap().volume, 0.33);
        // A later exit path must not rewrite the file.
        app.volume = 0.44;
        app.save_config_on_exit();
        assert_eq!(
            Config::load_at(&path).unwrap().volume,
            0.33,
            "the config is written exactly once, on exit"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn navigation_records_plays_and_retraces_after_a_mode_switch() {
        use crate::types::PlayMode;

        let mut app = App::fixture();
        // The queue is the displayed title order, where the fixture's
        // starting song Aurora is second ("A Very Long …" sorts first),
        // regardless of raw scan positions.
        let very_long = "A Very Long Song Title That Keeps Going And Going";
        app.play_previous();
        assert_eq!(app.current.as_ref().unwrap().song_name, very_long);
        app.play_next();
        assert_eq!(app.current.as_ref().unwrap().song_name, "Aurora");
        app.mode = PlayMode::Recursive;
        app.play_next();
        assert_eq!(app.current.as_ref().unwrap().song_name, "Aurora");
        app.mode = PlayMode::Random;
        app.play_previous();
        assert_eq!(app.current.as_ref().unwrap().song_name, very_long);
        app.play_next();
        assert_eq!(app.current.as_ref().unwrap().song_name, "Aurora");
    }

    #[test]
    fn paths_compare_across_separators() {
        assert!(same_song_path(r"C:\Music\A.mp3", "C:/Music/A.mp3"));
        assert!(same_song_path(r"C:\Music\A.mp3", r"C:\Music\A.mp3"));
        assert!(!same_song_path(r"C:\Music\A.mp3", "C:/Music/B.mp3"));
        assert!(!same_song_path(r"C:\Music\A.mp3", "C:/Music/A.mp3x"));
        assert!(same_song_path("C:\\歌词\\曲.mp3", "C:/歌词/曲.mp3"));
    }

    #[test]
    fn search_indices_keep_the_reference_scoring() {
        let songs = vec![
            song("Nova", "Someone"),
            song("Nova Scotia", "Someone"),
            song("Another Nova", "Someone"),
            song("Quiet", "Nova Ensemble"),
            song("Silent", "Someone"),
        ];
        assert_eq!(search_indices(&songs, "nova"), vec![0, 1, 2, 3]);
        assert_eq!(search_indices(&songs, "  "), Vec::<u32>::new());
        assert_eq!(search_indices(&songs, "missing"), Vec::<u32>::new());
    }

    #[test]
    fn oversized_covers_are_capped_at_decode() {
        let width = 1200u32;
        let height = 600u32;
        let rgba = vec![200u8, 100, 50, 255];
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for _ in 0..width * height {
            pixels.extend_from_slice(&rgba);
        }
        let png = cpui_render::png::encode(width, height, &pixels);
        let bitmap = bitmap_from_bytes(&png).expect("a decodable PNG");
        assert_eq!(bitmap.size(), (MAX_COVER_EDGE, MAX_COVER_EDGE / 2));
        // The shared bundled cover (1024x1024 in zeedle-assets) exceeds the
        // cap and is downscaled to it on decode.
        let cover = bitmap_from_bytes(crate::app::COVER_PNG).expect("the bundled cover");
        assert_eq!(cover.size(), (MAX_COVER_EDGE, MAX_COVER_EDGE));
    }
}
