mod editor;
mod icons;
mod media;
mod playback;
mod theme;
mod tray;
mod ui;

use std::{
    path::PathBuf,
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use zeedle_core::{
    audio,
    config::{Settings, SortKey as CoreSortKey},
    library::{self, SongInfo, SortField},
    playback::PlaybackSelection,
};

type Config = Settings<String, String>;

/// Frontend id used to pick this GUI's release asset on GitHub (see
/// `zeedle_core::update`). Only the Windows check path reads it.
#[cfg(windows)]
const UPDATE_GUI_ID: &str = "egui";

// Mirror of the update-state legend in the Slint frontend (DisplayGlobal):
// 0 idle, 1 checking, 2 up-to-date, 3 available, 4 downloading,
// 5 downloaded, 6 failed.
pub const UPDATE_IDLE: i32 = 0;
pub const UPDATE_CHECKING: i32 = 1;
pub const UPDATE_UP_TO_DATE: i32 = 2;
pub const UPDATE_AVAILABLE: i32 = 3;
pub const UPDATE_DOWNLOADING: i32 = 4;
pub const UPDATE_DOWNLOADED: i32 = 5;
pub const UPDATE_FAILED: i32 = 6;

/// Fixed width of every update button on the About page (height 32),
/// matching the other frontends.
pub const UPDATE_BUTTON_W: f32 = 190.0;

/// Events sent from the update worker threads to the UI thread, which
/// polls the channel each frame (egui is immediate-mode).
pub enum UpdateEvent {
    Check {
        manual: bool,
        result: Result<zeedle_core::update::UpdateOutcome, zeedle_core::update::UpdateError>,
    },
    Progress {
        downloaded: u64,
        total: u64,
    },
    Download {
        result: Result<PathBuf, zeedle_core::update::UpdateError>,
    },
}

#[cfg(windows)]
fn format_mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
}

const WINDOW_W: f32 = 900.0;
const WINDOW_H: f32 = 510.0;

#[derive(Clone, Copy)]
pub struct SidebarAnim {
    from_width: f32,
    to_width: f32,
    from_labels: f32,
    to_labels: f32,
    start: f64,
}

#[derive(Default)]
pub struct Player {
    pub persist: bool,
    /// Headless tests: drive playback state directly instead of the audio
    /// worker, so no output device is opened and nothing is written.
    pub headless: bool,
    pub dialog: Option<editor::Dialog>,
    pub edit_info_rx: Option<mpsc::Receiver<media::EditorInfo>>,
    pub edit_info_path: PathBuf,
    pub tray: Option<tray::Tray>,
    pub tray_initialized: bool,
    pub hidden: bool,
    pub details: Arc<media::Details>,
    pub details_path: Option<String>,
    pub details_rx: Option<mpsc::Receiver<(String, Arc<media::Details>)>>,
    pub cover_key: usize,
    pub icons: icons::IconCache,
    pub cover_tex: Option<(String, egui::TextureHandle, egui::Vec2)>,
    pub fallback_tex: Option<(egui::TextureHandle, egui::Vec2)>,
    pub edit_cover_tex: Option<(usize, egui::TextureHandle, egui::Vec2)>,
    pub search_edit_id: Option<egui::Id>,
    pub menu_request: Option<usize>,
    pub menu_pos: Option<egui::Pos2>,
    pub volume_open: bool,
    pub volume_left: bool,
    pub volume_preview: Option<f32>,
    pub history: PlaybackSelection<String>,
    pub preview: Option<f32>,
    pub progress_dragging: bool,
    pub volume_dragging: bool,
    pub gallery_offset: f32,
    pub search_offset: f32,
    pub lyrics_offset: f32,
    pub settings_offset: f32,
    pub viewport_height: f32,
    pub last_auto_lyric: i32,
    pub lyrics_last_offset: Option<f32>,
    pub lyrics_manual_until: f64,
    pub lyrics_ignore_until: f64,
    pub sidebar_width: f32,
    pub sidebar_labels: f32,
    pub sidebar_anim: Option<SidebarAnim>,
    pub editing_focused: bool,
    pub applied_light: Option<bool>,
    pub last_system_poll: Option<Instant>,
    pub last_saved: Option<Config>,
    pub prev_snapshot: Option<Config>,
    pub last_change: Option<Instant>,
    pub last_completed: Option<u32>,

    pub config: Config,
    pub tracks: Vec<SongInfo>,
    pub displayed: Vec<usize>,
    pub search_results: Vec<usize>,
    pub current: Option<usize>,
    pub selected_path: Option<String>,
    pub requested_path: Option<String>,
    pub requested_progress: f32,
    pub query: String,
    pub state: audio::PlaybackState,
    pub loading: bool,
    pub player_loaded: bool,
    pub page_error: String,
    pub drag_position: Option<f32>,
    pub pending_seek: Option<(f32, f64)>,
    pub scan_rx: Option<mpsc::Receiver<(PathBuf, Vec<SongInfo>)>>,
    pub now_t: f64,
    pub update_state: i32,
    pub update_info: Option<zeedle_core::update::ReleaseInfo>,
    pub update_installer: Option<PathBuf>,
    pub update_progress: f32,
    pub update_progress_text: String,
    pub update_error: String,
    pub update_rx: Option<mpsc::Receiver<UpdateEvent>>,
    /// Set when quitting for an update install: bypasses close-to-tray so
    /// the installer can replace the application files.
    pub force_close: bool,
}

#[must_use]
pub fn system_light() -> bool {
    matches!(dark_light::detect(), Ok(dark_light::Mode::Light))
}

fn sort_field(key: &str) -> SortField {
    match key {
        "BySinger" => SortField::Artist,
        "ByDuration" => SortField::Duration,
        _ => SortField::Title,
    }
}

impl Player {
    #[must_use]
    pub fn boot(ctx: egui::Context) -> Self {
        let mut config = Config::load();
        config.play_mode = match zeedle_core::playback::mode(&config.play_mode) {
            zeedle_core::config::PlayMode::Recursive => "Recursive",
            zeedle_core::config::PlayMode::Random => "Random",
            zeedle_core::config::PlayMode::InOrder => "InOrder",
        }
        .into();
        if config.sort_key.is_empty() {
            config.sort_key = "BySongName".into();
        }
        if config.follow_system_theme {
            config.light_ui = system_light();
        }
        audio::set_spectrum_enabled(config.show_spectrum);
        audio::set_volume(config.volume);
        audio::set_waker(Arc::new(move || ctx.request_repaint()));
        let mut player = Self {
            persist: true,
            last_auto_lyric: -1,
            sidebar_width: if config.sidebar_expanded {
                200.0
            } else {
                54.0
            },
            sidebar_labels: if config.sidebar_expanded {
                1.0
            } else {
                0.0
            },
            gallery_offset: config.gallery_viewport_y,
            requested_path: config
                .current_song_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            requested_progress: config.progress,
            last_system_poll: Some(Instant::now()),
            config,
            ..Self::default()
        };
        player.state = audio::snapshot();
        let initial = player.snapshot_no_progress();
        player.last_saved = Some(initial.clone());
        player.prev_snapshot = Some(initial);
        let dir = player.config.song_dir.clone();
        player.refresh_songs(dir);
        #[cfg(windows)]
        player.maybe_auto_check_update();
        player
    }

    /// NSH's translation catalog (`locales/app.yml`), keyed by the English
    /// source string, exactly as the Iced frontend reads it.
    #[must_use]
    pub fn tr(&self, key: &'static str) -> &'static str {
        static CATALOG: std::sync::LazyLock<
            std::collections::HashMap<(&'static str, &'static str), &'static str>,
        > = std::sync::LazyLock::new(|| {
            let mut map = std::collections::HashMap::new();
            let mut current = "";
            for line in include_str!("../../nsh/locales/app.yml").lines() {
                if let Some(name) = line.strip_suffix(':') {
                    current = name.trim_matches('"');
                } else if let Some((lang, value)) = line.trim().split_once(": ") {
                    map.insert((current, lang), value.trim_matches('"'));
                }
            }
            map
        });
        let locale = match self.config.lang.as_str() {
            "zh" | "zh-CN" => "zh-CN",
            "" => "en",
            other => other,
        };
        let _ = CoreSortKey::BySongName;
        CATALOG.get(&(key, locale)).copied().unwrap_or(key)
    }

    #[must_use]
    pub fn language(&self) -> &'static str {
        match self.config.lang.as_str() {
            "zh" | "zh-CN" => "zh",
            "es" => "es",
            "fr" => "fr",
            "de" => "de",
            "ru" => "ru",
            _ => "en",
        }
    }

    fn save_lang(&self) -> String {
        match self.language() {
            "en" => String::new(),
            other => other.to_owned(),
        }
    }

    /// The config to persist now: NSH samples progress only at save time.
    #[must_use]
    pub fn settings_snapshot(&self) -> Config {
        Config {
            song_dir: self.config.song_dir.clone(),
            current_song_path: self.selected_path.as_ref().map(PathBuf::from),
            progress: if self.loading && self.current.is_none() {
                self.config.progress
            } else {
                self.position().max(0.0)
            },
            play_mode: self.config.play_mode.clone(),
            sort_key: self.config.sort_key.clone(),
            sort_ascending: self.config.sort_ascending,
            lang: self.save_lang(),
            light_ui: self.config.light_ui,
            follow_system_theme: self.config.follow_system_theme,
            volume: self.config.volume.clamp(0.0, 1.0),
            show_spectrum: self.config.show_spectrum,
            current_page: self.config.current_page.clamp(0, 4),
            sidebar_expanded: self.config.sidebar_expanded,
            gallery_viewport_y: self.gallery_offset.max(0.0),
            close_to_tray: self.config.close_to_tray,
            check_for_updates: self.config.check_for_updates,
            last_update_check: self.config.last_update_check,
            skipped_update_version: self.config.skipped_update_version.clone(),
        }
    }

    fn snapshot_no_progress(&self) -> Config {
        let mut snapshot = self.settings_snapshot();
        snapshot.progress = 0.0;
        snapshot
    }

    pub fn save_config(&mut self) {
        if !self.persist {
            return;
        }
        let snapshot = self.settings_snapshot();
        if let Err(error) = snapshot.save() {
            log::error!("failed to save config: {error}");
        }
        self.last_saved = Some(self.snapshot_no_progress());
    }

    #[must_use]
    pub fn current_path(&self) -> Option<&str> {
        self.current.map(|i| self.tracks[i].song_path.as_str())
    }

    #[must_use]
    pub fn position(&self) -> f32 {
        self.drag_position
            .or_else(|| self.pending_seek.map(|(target, _)| target))
            .unwrap_or(self.state.position)
    }

    #[must_use]
    pub fn duration(&self) -> f32 {
        self.state.duration
    }

    #[must_use]
    pub fn active_lyric(&self) -> i32 {
        playback::lyric_index_at(&self.details.lines, self.position())
    }

    pub fn recompute_displayed(&mut self) {
        if self.config.sort_key == "BySongName" && self.config.sort_ascending {
            self.displayed = (0..self.tracks.len()).collect();
        } else {
            self.displayed = library::sorted_indices(
                &self.tracks,
                sort_field(&self.config.sort_key),
                self.config.sort_ascending,
            );
        }
        self.recompute_search();
    }

    pub fn recompute_search(&mut self) {
        self.search_results = if self.query.trim().is_empty() {
            Vec::new()
        } else {
            library::search_indices(&self.tracks, &self.query)
        };
    }

    pub fn refresh_songs(&mut self, dir: PathBuf) {
        self.loading = true;
        self.page_error.clear();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let songs = library::scan(&dir);
            let _ = tx.send((dir, songs));
        });
        self.scan_rx = Some(rx);
    }

    fn poll_scan(&mut self) {
        let Some(rx) = &self.scan_rx else {
            return;
        };
        let Ok((dir, songs)) = rx.try_recv() else {
            return;
        };
        self.scan_rx = None;
        self.loading = false;
        if self.config.song_dir != dir {
            self.gallery_offset = 0.0;
            self.search_offset = 0.0;
        }
        self.config.song_dir = dir;
        let playing_path = self.current_path().map(str::to_owned);
        self.tracks = songs;
        self.recompute_displayed();
        if let Some(path) = playing_path
            && let Some(i) = self.tracks.iter().position(|s| s.song_path == path)
        {
            self.current = Some(i);
            return;
        }
        // The current song is replaced by an unrecorded preview, so the
        // selection cursor no longer describes it: start it over.
        self.history.reset();
        self.stop_playback();
        let restored = self.requested_path.as_ref().and_then(|requested| {
            self.tracks
                .iter()
                .position(|s| playback::same_song_path(Some(&s.song_path), Some(requested)))
        });
        let active = restored.or((!self.tracks.is_empty()).then_some(0));
        self.current = active;
        self.selected_path = match (active, restored) {
            (Some(i), Some(_)) => Some(self.tracks[i].song_path.clone()),
            _ => None,
        };
        if let Some(i) = active {
            self.player_loaded = true;
            let path = self.tracks[i].song_path.clone();
            if !self.headless {
                audio::play(path.clone(), false);
            }
            self.load_details(path);
            if restored.is_some() && self.requested_progress > 0.0 {
                let target = self.requested_progress.min(self.tracks[i].duration_secs);
                if !self.headless {
                    audio::seek(target);
                }
                self.pending_seek = Some((target, self.now_t));
            }
        }
    }

    pub fn load_details(&mut self, path: String) {
        self.details = Arc::default();
        self.details_path = Some(path.clone());
        self.cover_key = 0;
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let data = media::read(&path);
            let _ = tx.send((path, Arc::new(data)));
        });
        self.details_rx = Some(rx);
    }

    fn poll_details(&mut self) {
        let Some(rx) = &self.details_rx else {
            return;
        };
        let Ok((path, data)) = rx.try_recv() else {
            return;
        };
        self.details_rx = None;
        if self.details_path.as_deref() == Some(path.as_str()) {
            self.details = data;
            if self.config.current_page == 2 {
                // NSH's lyrics List mounts now, at initialScrollIndex active-5.
                let active = self.active_lyric();
                self.lyrics_offset = (active - 5).max(0) as f32 * 40.0;
                self.last_auto_lyric = -1;
                self.lyrics_last_offset = None;
            }
        }
    }

    pub fn play_index(&mut self, index: usize, add_history: bool) {
        let path = self.tracks[index].song_path.clone();
        self.current = Some(index);
        self.selected_path = Some(path.clone());
        self.last_auto_lyric = -1;
        self.player_loaded = true;
        self.drag_position = None;
        self.pending_seek = Some((0.0, self.now_t));
        if add_history {
            self.history.record(path.clone());
        }
        if !self.headless {
            audio::play(path.clone(), true);
        }
        self.load_details(path);
    }

    pub fn play_row(&mut self, index: usize) {
        self.play_index(index, true);
    }

    pub fn stop_playback(&mut self) {
        if !self.headless {
            audio::stop();
        }
        self.player_loaded = false;
        self.last_auto_lyric = -1;
        self.drag_position = None;
        self.pending_seek = Some((0.0, self.now_t));
    }

    pub fn set_paused(&mut self, target: bool) {
        if self.headless {
            if self.player_loaded {
                if !target {
                    self.selected_path = self.current_path().map(str::to_owned);
                }
                self.state.paused = target;
            } else if !target && let Some(i) = self.first_track() {
                let add = self.current.is_none();
                self.play_index(i, add);
                self.state.paused = false;
            }
            return;
        }
        if self.player_loaded {
            if !target {
                self.selected_path = self.current_path().map(str::to_owned);
            }
            let _ = audio::set_paused(target);
        } else if !target && let Some(i) = self.first_track() {
            let add = self.current.is_none();
            self.play_index(i, add);
        }
    }

    /// The track NSH's play-from-nothing falls back to: current, then the
    /// first displayed row, then the first queued track.
    #[must_use]
    pub fn first_track(&self) -> Option<usize> {
        self.current
            .or_else(|| self.displayed.first().copied())
            .or((!self.tracks.is_empty()).then_some(0))
    }

    pub fn toggle_play(&mut self) {
        self.set_paused(self.player_loaded && !self.state.paused);
    }

    pub fn step(&mut self, next: bool) {
        if self.displayed.len() != self.tracks.len() {
            self.recompute_displayed();
        }
        let mode = zeedle_core::playback::mode(&self.config.play_mode);
        // The shared core selection steps through the displayed (sorted)
        // queue and applies the history side effect itself.
        let queue: Vec<String> =
            self.displayed.iter().map(|&i| self.tracks[i].song_path.clone()).collect();
        let current = self
            .current
            .and_then(|index| self.tracks.get(index))
            .map(|song| song.song_path.clone());
        if let Some(position) = self.history.step(&queue, current.as_ref(), mode, next) {
            self.play_index(self.displayed[position], false);
        }
    }

    pub fn seek_to(&mut self, seconds: f32) {
        let limit = self.duration();
        let target = if limit > 0.0 {
            seconds.clamp(0.0, limit)
        } else {
            seconds.max(0.0)
        };
        self.pending_seek = Some((target, self.now_t));
        self.drag_position = None;
        self.selected_path = self.current_path().map(str::to_owned);
        if !self.headless {
            audio::seek(target);
        }
    }

    pub fn seek_by(&mut self, delta: f32) {
        let target = playback::seek_target(
            self.position(),
            delta,
            self.config.current_page == 2,
            &self.details.lines,
        );
        self.seek_to(target);
    }

    pub fn navigate(&mut self, page: i32) {
        self.config.current_page = page.clamp(0, 4);
        self.volume_open = false;
        self.volume_left = false;
        if page == 2 {
            self.last_auto_lyric = -1;
            self.lyrics_last_offset = None;
            self.lyrics_ignore_until = self.now_t + 0.5;
            // NSH's List mounts with initialScrollIndex = active - 5.
            let active = self.active_lyric();
            self.lyrics_offset = (active - 5).max(0) as f32 * 40.0;
        }
    }

    pub fn toggle_expand(&mut self) {
        let (from_width, from_labels) = self.sidebar_state();
        self.config.sidebar_expanded = !self.config.sidebar_expanded;
        self.sidebar_anim = Some(SidebarAnim {
            from_width,
            to_width: if self.config.sidebar_expanded {
                200.0
            } else {
                54.0
            },
            from_labels,
            to_labels: if self.config.sidebar_expanded {
                1.0
            } else {
                0.0
            },
            start: self.now_t,
        });
    }

    #[must_use]
    pub fn sidebar_state(&self) -> (f32, f32) {
        if self.sidebar_anim.is_some() || self.sidebar_width > 0.0 {
            (self.sidebar_width, self.sidebar_labels)
        } else if self.config.sidebar_expanded {
            (200.0, 1.0)
        } else {
            (54.0, 0.0)
        }
    }

    pub fn advance_sidebar(&mut self) {
        let Some(anim) = self.sidebar_anim else {
            return;
        };
        let elapsed = (self.now_t - anim.start) as f32;
        self.sidebar_width =
            anim.from_width + (anim.to_width - anim.from_width) * playback::ease_out(elapsed / 0.2);
        self.sidebar_labels = anim.from_labels
            + (anim.to_labels - anim.from_labels) * playback::ease_out(elapsed / 0.12);
        if elapsed >= 0.2 {
            self.sidebar_width = anim.to_width;
            self.sidebar_labels = anim.to_labels;
            self.sidebar_anim = None;
        }
    }

    pub fn autoscroll_lyrics(&mut self) {
        if self.config.current_page != 2
            || self.state.paused
            || self.now_t < self.lyrics_manual_until
        {
            return;
        }
        // NSH auto-scrolls from the worker's reported position, not the
        // pending/drag position the highlight uses.
        let active = playback::lyric_index_at(&self.details.lines, self.state.position);
        if active < 0 || active == self.last_auto_lyric {
            return;
        }
        self.last_auto_lyric = active;
        self.lyrics_ignore_until = self.now_t + 0.35;
        let index = (active - 5).max(0) as usize;
        self.lyrics_offset = index as f32 * 40.0;
    }

    pub fn observe_lyrics_scroll(&mut self, offset: f32) {
        let changed = self.lyrics_last_offset.is_some_and(|last| (offset - last).abs() > 2.0);
        self.lyrics_last_offset = Some(offset);
        if changed && self.now_t >= self.lyrics_ignore_until {
            self.lyrics_manual_until = self.now_t + 5.0;
            self.last_auto_lyric = -1;
        }
    }

    /// Kick off the throttled automatic check at startup (Windows only,
    /// mirroring the Slint frontend). The manual flag travels with the
    /// result so failures stay silent and a skipped version stays hidden.
    #[cfg(windows)]
    fn maybe_auto_check_update(&mut self) {
        if self.config.check_for_updates
            && zeedle_core::update::should_auto_check(
                zeedle_core::update::now_unix(),
                self.config.last_update_check,
            )
        {
            self.start_update_check(false);
        }
    }

    #[cfg(windows)]
    pub fn start_update_check(&mut self, manual: bool) {
        if self.update_state == UPDATE_CHECKING || self.update_state == UPDATE_DOWNLOADING {
            return;
        }
        self.update_state = UPDATE_CHECKING;
        self.update_error.clear();
        let (tx, rx) = mpsc::channel();
        self.update_rx = Some(rx);
        thread::spawn(move || {
            if !manual {
                thread::sleep(Duration::from_secs(3));
            }
            let result =
                zeedle_core::update::check_for_update(UPDATE_GUI_ID, env!("CARGO_PKG_VERSION"));
            let _ = tx.send(UpdateEvent::Check {
                manual,
                result,
            });
        });
    }

    #[cfg(windows)]
    fn finish_update_check(
        &mut self,
        manual: bool,
        result: Result<zeedle_core::update::UpdateOutcome, zeedle_core::update::UpdateError>,
    ) {
        use zeedle_core::update::UpdateOutcome;

        // Record the attempt immediately; the snapshot debounce in
        // `logic` persists it (and any later toggle/skip) via save_config.
        self.config.last_update_check = zeedle_core::update::now_unix();
        self.update_error.clear();
        match result {
            Ok(UpdateOutcome::UpToDate) => {
                self.update_state = if manual {
                    UPDATE_UP_TO_DATE
                } else {
                    UPDATE_IDLE
                };
            }
            Ok(UpdateOutcome::Available(info)) => {
                let skipped = !manual
                    && !self.config.skipped_update_version.is_empty()
                    && self.config.skipped_update_version == info.version;
                if skipped {
                    log::info!("update {} available but skipped by the user", info.version);
                }
                self.update_state = if skipped {
                    UPDATE_IDLE
                } else {
                    UPDATE_AVAILABLE
                };
                self.update_info = Some(info);
            }
            Err(error) => {
                if manual {
                    self.update_state = UPDATE_FAILED;
                    self.update_error = error.to_string();
                } else {
                    self.update_state = UPDATE_IDLE;
                    log::warn!("automatic update check failed: {error}");
                }
            }
        }
    }

    #[cfg(windows)]
    pub fn start_download(&mut self) {
        let Some(info) = self.update_info.clone() else {
            return;
        };
        if self.update_state == UPDATE_CHECKING || self.update_state == UPDATE_DOWNLOADING {
            return;
        }
        self.update_state = UPDATE_DOWNLOADING;
        self.update_progress = 0.0;
        self.update_progress_text = format!("0.0 MB / {}", format_mb(info.asset_size));
        self.update_error.clear();
        let dest = zeedle_core::update::download_path_for(&info);
        let (tx, rx) = mpsc::channel();
        self.update_rx = Some(rx);
        thread::spawn(move || {
            let tx_progress = tx.clone();
            let mut last_percent: i32 = -1;
            let progress = move |downloaded: u64, total: u64| {
                let percent = downloaded
                    .saturating_mul(100)
                    .checked_div(total)
                    .and_then(|value| i32::try_from(value).ok())
                    .unwrap_or(0);
                if percent == last_percent {
                    return;
                }
                last_percent = percent;
                let _ = tx_progress.send(UpdateEvent::Progress {
                    downloaded,
                    total,
                });
            };
            let result = zeedle_core::update::download_update(&info, &dest, progress);
            let _ = tx.send(UpdateEvent::Download {
                result,
            });
        });
    }

    #[cfg(windows)]
    pub fn skip_update(&mut self) {
        if let Some(info) = &self.update_info {
            self.config.skipped_update_version.clone_from(&info.version);
        }
        self.update_state = UPDATE_IDLE;
    }

    /// Save settings, stop playback, launch the downloaded installer and
    /// quit for real (not hide-to-tray) so it can replace the app files.
    #[cfg(windows)]
    pub fn install_update(&mut self, ctx: &egui::Context) {
        let Some(path) = self.update_installer.clone() else {
            return;
        };
        self.save_config();
        self.stop_playback();
        match zeedle_core::update::launch_installer(&path) {
            Ok(()) => {
                log::info!("installer launched, quitting so it can replace the app");
                self.force_close = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            Err(error) => {
                self.update_state = UPDATE_FAILED;
                self.update_error = error.to_string();
            }
        }
    }

    #[cfg(windows)]
    fn poll_update(&mut self) {
        {
            let Some(rx) = self.update_rx.take() else {
                return;
            };
            let mut disconnected = false;
            loop {
                match rx.try_recv() {
                    Ok(UpdateEvent::Check {
                        manual,
                        result,
                    }) => {
                        self.finish_update_check(manual, result);
                    }
                    Ok(UpdateEvent::Progress {
                        downloaded,
                        total,
                    }) => {
                        let percent = downloaded
                            .saturating_mul(100)
                            .checked_div(total)
                            .and_then(|value| i32::try_from(value).ok())
                            .unwrap_or(0);
                        self.update_progress = percent.max(0) as f32;
                        self.update_progress_text = format!(
                            "{} / {} ({}%)",
                            format_mb(downloaded),
                            format_mb(total),
                            percent.max(0)
                        );
                    }
                    Ok(UpdateEvent::Download {
                        result,
                    }) => match result {
                        Ok(path) => {
                            self.update_installer = Some(path);
                            self.update_progress = 100.0;
                            self.update_state = UPDATE_DOWNLOADED;
                        }
                        Err(error) => {
                            self.update_state = UPDATE_FAILED;
                            self.update_error = error.to_string();
                        }
                    },
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            if !disconnected {
                self.update_rx = Some(rx);
            }
        }
    }

    fn poll_tray(&mut self, ctx: &egui::Context) {
        if !self.tray_initialized && self.persist && !self.hidden {
            self.tray =
                tray::Tray::new(self.tr("Show window"), self.tr("Rescan songs"), self.tr("Exit"));
            self.tray_initialized = true;
        }
        let Some(tray) = &self.tray else {
            return;
        };
        match tray.poll() {
            Some(tray::Action::Show) => self.show_window(ctx),
            Some(tray::Action::Rescan) => {
                let dir = self.config.song_dir.clone();
                self.refresh_songs(dir);
            }
            Some(tray::Action::Quit) => {
                self.save_config();
                self.force_close = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            None => {}
        }
    }

    pub fn show_window(&mut self, ctx: &egui::Context) {
        self.hidden = false;
        audio::set_spectrum_enabled(self.config.show_spectrum);
        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
        ctx.request_repaint();
    }

    fn hide_window(&mut self, ctx: &egui::Context) {
        self.hidden = true;
        audio::set_spectrum_enabled(false);
        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
    }

    pub fn logic(&mut self, ctx: &egui::Context) {
        self.now_t = ctx.input(|i| i.time);
        self.poll_scan();
        self.poll_details();
        self.poll_editor();
        #[cfg(windows)]
        self.poll_update();
        self.poll_tray(ctx);

        if !self.headless {
            audio::snapshot_into(&mut self.state);
            match self.last_completed {
                None => self.last_completed = Some(self.state.completed),
                Some(prev) if prev != self.state.completed => {
                    self.last_completed = Some(self.state.completed);
                    if self.current.is_some() && self.player_loaded {
                        self.step(true);
                    }
                }
                Some(_) => {}
            }
        }

        if let Some((target, since)) = self.pending_seek {
            let confirmed = (self.state.position - target).abs() <= 0.5;
            if confirmed || self.now_t - since > 1.5 {
                self.pending_seek = None;
            }
        }

        self.advance_sidebar();
        if self.config.current_page == 2 {
            self.autoscroll_lyrics();
        }

        if self.config.follow_system_theme
            && self.last_system_poll.is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
        {
            self.last_system_poll = Some(Instant::now());
            let light = system_light();
            if light != self.config.light_ui {
                self.config.light_ui = light;
            }
        }
        if self.applied_light != Some(self.config.light_ui) {
            self.applied_light = Some(self.config.light_ui);
            theme::apply_style(ctx, theme::colors(self.config.light_ui));
        }

        // NSH debounce: save 250 ms after the settings last changed.
        let snapshot = self.snapshot_no_progress();
        if self.prev_snapshot.as_ref().is_none_or(|prev| prev != &snapshot) {
            self.prev_snapshot = Some(snapshot.clone());
            self.last_change = Some(Instant::now());
        }
        if self.persist
            && self.last_saved.as_ref().is_none_or(|saved| saved != &snapshot)
            && self.last_change.is_none_or(|t| t.elapsed() >= Duration::from_millis(250))
        {
            self.save_config();
        }

        let close_requested = ctx.input(|i| i.viewport().close_requested());
        if close_requested {
            if self.force_close {
                self.save_config();
            } else if self.config.close_to_tray && self.tray.is_some() {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                self.hide_window(ctx);
            } else {
                self.save_config();
            }
        }

        if self.hidden {
            ctx.request_repaint_after(Duration::from_millis(200));
        } else if self.sidebar_anim.is_some() || self.progress_dragging || self.volume_dragging {
            ctx.request_repaint_after(Duration::from_millis(16));
        } else if self.loading {
            ctx.request_repaint_after(Duration::from_millis(40));
        } else if self.scan_rx.is_some()
            || self.details_rx.is_some()
            || self.edit_info_rx.is_some()
            || self.update_rx.is_some()
            || self.dialog.as_ref().is_some_and(|d| d.busy)
        {
            // Worker results arrive on channels; poll them at 20 Hz while
            // any are outstanding instead of busy-waiting.
            ctx.request_repaint_after(Duration::from_millis(50));
        } else if !self.state.paused {
            let interval = if self.config.show_spectrum {
                80
            } else {
                160
            };
            ctx.request_repaint_after(Duration::from_millis(interval));
        } else if self.config.follow_system_theme {
            // One lightweight pass per second to notice an OS theme flip;
            // everything else stays asleep while paused (NSH polls alike).
            ctx.request_repaint_after(Duration::from_secs(1));
        }
    }
}

/// The native window: NSH's 900x510 default (850x500 minimum), frameless
/// and transparent for the rounded custom chrome, starting centered.
#[must_use]
pub fn native_options() -> eframe::NativeOptions {
    let icon = image::load_from_memory(zeedle_assets::COVER_PNG).ok().map(|img| {
        let rgba = img.to_rgba8();
        let (width, height) = rgba.dimensions();
        std::sync::Arc::new(egui::IconData {
            rgba: rgba.into_raw(),
            width,
            height,
        })
    });
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Zeedle egui")
        .with_app_id("dev.zeedle.egui")
        .with_inner_size([WINDOW_W, WINDOW_H])
        .with_min_inner_size([850.0, 500.0])
        .with_decorations(false)
        .with_transparent(true);
    if let Some(icon) = icon {
        viewport = viewport.with_icon(icon);
    }
    eframe::NativeOptions {
        viewport,
        centered: true,
        persist_window: false,
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    }
}

// The `Result` is the signature eframe's app-creator hook requires.
#[allow(clippy::unnecessary_wraps)]
fn create_player(
    cc: &eframe::CreationContext<'_>,
) -> Result<Box<dyn eframe::App>, Box<dyn std::error::Error + Send + Sync>> {
    theme::install_fonts(&cc.egui_ctx);
    let player = Player::boot(cc.egui_ctx.clone());
    theme::apply_style(&cc.egui_ctx, theme::colors(player.config.light_ui));
    // The window is created undecorated; restate it so a renderer fallback
    // that recreates the window can never leave the OS caption bar visible
    // above the custom title bar (the doubled title-bar artifact).
    cc.egui_ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(false));
    Ok(Box::new(player))
}

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    zeedle_core::logger::init_default_logger(None);
    zeedle_core::set_app_identity("dev.zeedle.egui");
    let instance = single_instance::SingleInstance::new("Zeedle egui")?;
    if instance.is_single() {
        // The transparent Glow window needs an alpha-capable OpenGL 2+
        // context, which software-rendered CI runners (and some VMs)
        // cannot create; fall back through opaque Glow to the Wgpu
        // renderer instead of failing to start.
        for (renderer, transparent) in [
            (eframe::Renderer::Glow, true),
            (eframe::Renderer::Glow, false),
            (eframe::Renderer::Wgpu, true),
            (eframe::Renderer::Wgpu, false),
        ] {
            let mut options = native_options();
            options.renderer = renderer;
            options.viewport = options.viewport.with_transparent(transparent);
            match eframe::run_native("Zeedle egui", options, Box::new(create_player)) {
                Ok(()) => return Ok(()),
                Err(error) => {
                    let what = format!("{renderer:?} transparent={transparent}");
                    log::error!("{what} unavailable ({error}); trying next");
                    eprintln!("{what} unavailable ({error}); trying next");
                }
            }
        }
        return Err("no usable renderer (glow/wgpu, transparent/opaque)".into());
    }
    Ok(())
}

/// Windows 11 rounds top-level window corners in the compositor. For this
/// undecorated window that clipping arc sits at a different radius than
/// anything the app paints, showing a second edge at every corner.
/// `DWMWCP_DONOTROUND` (attribute 33, value 1) turns the compositor
/// rounding off so the painted square edge is the only one. No-op before
/// Windows 11 (the attribute is rejected and ignored).
#[cfg(windows)]
fn disable_dwm_corner_rounding(frame: &eframe::Frame) {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};

    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Ok(handle) = frame.window_handle() else {
            return;
        };
        let RawWindowHandle::Win32(win32) = handle.as_raw() else {
            return;
        };
        let hwnd = win32.hwnd.get() as *mut std::ffi::c_void;
        let preference: u32 = 1; // DWMWCP_DONOTROUND
        // SAFETY: hwnd is the live root window from the frame handle; the
        // attribute pointer/size describe the u32 value on the stack.
        unsafe {
            DwmSetWindowAttribute(
                hwnd,
                33,
                std::ptr::from_ref(&preference).cast::<std::ffi::c_void>(),
                std::mem::size_of::<u32>() as u32,
            );
        }
    });
}

#[cfg(windows)]
#[link(name = "dwmapi")]
unsafe extern "system" {
    fn DwmSetWindowAttribute(
        hwnd: *mut std::ffi::c_void,
        attribute: u32,
        value: *const std::ffi::c_void,
        size: u32,
    ) -> i32;
}

impl eframe::App for Player {
    #[allow(unused_variables)]
    fn logic(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        #[cfg(windows)]
        disable_dwm_corner_rounding(frame);
        Player::logic(self, ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        Player::ui(self, ui);
    }

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 0.0]
    }
}

#[cfg(test)]
mod headless;
