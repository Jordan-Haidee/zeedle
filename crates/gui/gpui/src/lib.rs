mod assets;
mod config;
mod i18n;
mod library;
mod lyrics;
mod navigation;
mod sort;
#[cfg(feature = "offscreen")]
mod spectrum;
mod theme;
mod tray;

use std::{
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use assets::SharedIcon;
#[cfg(feature = "offscreen")]
use gpui_kit::test::{TestEventExt, TestWindowExt};
#[allow(clippy::wildcard_imports)] // gpui-kit prelude glob is the intended API surface.
use gpui_kit::{
    base::{
        Link,
        motion::{Easing, Transition, transition},
    },
    component::{
        ActiveTheme, Disableable, Sizable, TitleBar,
        button::{Button, ButtonVariants},
        checkbox::Checkbox,
        input::{Input, InputState},
        menu::{ContextMenuExt, PopupMenuItem},
        scroll::{Scrollbar, ScrollbarAxis},
        slider::{Slider, SliderEvent, SliderState},
    },
    prelude::*,
    *,
};
use library::Song;
use lyrics::LyricLine;
use navigation::Page;
use sort::{Sort, SortField};
#[cfg(feature = "offscreen")]
use zeedle_core::spectrum::{FFT_SIZE, default_spectrum};
use zeedle_core::{audio, playback::PlaybackSelection};

struct AppView {
    page: Page,
    expanded: bool,
    follow_system: bool,
    language: i18n::Language,
    _appearance_observer: Subscription,
    sort: Sort,
    songs: Vec<Song>,
    rows: library::Rows,
    lyrics: Vec<LyricLine>,
    current_path: Option<PathBuf>,
    duration_seconds: f32,
    position_seconds: f32,
    paused: bool,
    volume: f32,
    play_mode: config::PlayMode,
    show_spectrum: bool,
    loading: bool,
    scan_started: Instant,
    playback_started: bool,
    audio_loaded: bool,
    playback_poll_running: bool,
    handled_end: bool,
    cover: Option<Arc<gpui_kit::Image>>,
    spectrum: Vec<f32>,
    history: PlaybackSelection<PathBuf>,
    volume_hovered: bool,
    volume_dragging: bool,
    seeking: bool,
    progress_slider: Entity<SliderState>,
    volume_slider: Entity<SliderState>,
    playback_message: Option<String>,
    search: Entity<InputState>,
    focus: FocusHandle,
    language_focus: [FocusHandle; 6],
    lyrics_scroll: ScrollHandle,
    lyrics_scroll_anchor: Option<usize>,
    lyrics_last_scroll_offset: Option<f32>,
    lyrics_manual_scroll_until: Option<Instant>,
    lyrics_ignore_programmatic_until: Option<Instant>,
    gallery_scroll: UniformListScrollHandle,
    gallery_scroll_restored: bool,
    search_scroll: UniformListScrollHandle,
    settings_scroll: ScrollHandle,
    about_scroll: ScrollHandle,
    editor: Option<MetadataEditor>,
    delete_target: Option<Song>,
    close_to_tray: bool,
    close_to_tray_flag: Arc<AtomicBool>,
    tray: Option<tray::TrayController>,
    native_window: Option<tray::NativeWindow>,
    config: config::Config,
    config_base: config::Config,
    persist_config: bool,
    #[cfg(windows)]
    check_for_updates: bool,
    #[cfg(windows)]
    update_state: UpdateState,
    #[cfg(windows)]
    update_available: Option<zeedle_core::update::ReleaseInfo>,
    #[cfg(windows)]
    update_installer: Option<PathBuf>,
    #[cfg(windows)]
    update_progress: f32,
    #[cfg(windows)]
    update_progress_text: String,
    #[cfg(windows)]
    update_error: String,
    _search_observer: Subscription,
    _progress_subscription: Subscription,
    _volume_subscription: Subscription,
    _quit_subscription: Subscription,
}

struct MetadataEditor {
    song: Song,
    title: Entity<InputState>,
    artist: Entity<InputState>,
    album: Entity<InputState>,
    cover: Option<Arc<gpui_kit::Image>>,
    cover_name: String,
    cover_path: Option<PathBuf>,
    lyrics_text: String,
    lyrics_name: String,
    lyrics_path: Option<PathBuf>,
    error: Option<String>,
    saving: bool,
}

struct TransportStyle {
    color: gpui_kit::Hsla,
    hover: gpui_kit::Hsla,
    icon_size: f32,
    radius: f32,
}

/// Frontend id used to pick this GUI's release asset on GitHub.
#[cfg(windows)]
const UPDATE_GUI_ID: &str = "gpui";

/// GitHub self-update state; mirrors the Slint `update-state` legend
/// (0 idle, 1 checking, 2 up to date, 3 available, 4 downloading,
/// 5 downloaded, 6 failed).
#[cfg(windows)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum UpdateState {
    #[default]
    Idle,
    Checking,
    UpToDate,
    Available,
    Downloading,
    Downloaded,
    Failed,
}

#[cfg(windows)]
enum UpdateDownloadEvent {
    Progress(u64, u64),
    Done(Result<PathBuf, zeedle_core::update::UpdateError>),
}

#[cfg(windows)]
fn format_update_mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
}

#[cfg(windows)]
fn update_percent(downloaded: u64, total: u64) -> i32 {
    downloaded
        .saturating_mul(100)
        .checked_div(total)
        .and_then(|value| i32::try_from(value).ok())
        .unwrap_or(0)
}

impl AppView {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let search =
            cx.new(|cx| InputState::new(window, cx).placeholder("Search songs or artists..."));
        let observer = cx.observe(&search, |_, _, cx| cx.notify());
        let progress_slider =
            cx.new(|_| SliderState::new().min(0.0).max(1.0).step(0.001).default_value(0.0));
        let progress_subscription =
            cx.subscribe(&progress_slider, |this, _, event: &SliderEvent, cx| match event {
                SliderEvent::Change(value) => {
                    this.seeking = true;
                    this.position_seconds = value.start() * this.duration_seconds;
                    cx.notify();
                }
                SliderEvent::Release(value) => {
                    this.seeking = false;
                    let target = value.start() * this.duration_seconds;
                    this.position_seconds = target;
                    if this.persist_config {
                        audio::seek(target);
                    }
                    this.persist_config();
                    cx.notify();
                }
            });
        let volume_slider =
            cx.new(|_| SliderState::new().min(0.0).max(1.0).step(0.001).default_value(1.0));
        let volume_subscription =
            cx.subscribe(&volume_slider, |this, _, event: &SliderEvent, cx| {
                match event {
                    SliderEvent::Change(value) => {
                        this.volume_dragging = true;
                        this.volume = value.start();
                    }
                    SliderEvent::Release(value) => {
                        this.volume_dragging = false;
                        this.volume = value.start();
                        audio::set_volume(this.volume);
                        this.persist_config();
                    }
                }
                cx.notify();
            });
        let appearance_observer = cx.observe_window_appearance(window, |this, window, cx| {
            if this.follow_system {
                let dark = gpui_kit::component::ThemeMode::from(window.appearance()).is_dark();
                theme::apply(dark, cx);
            }
        });
        let quit_subscription = cx.on_app_quit(|this, _cx| {
            this.save_config_on_exit();
            async {}
        });
        Self {
            page: Page::Gallery,
            expanded: true,
            follow_system: true,
            language: i18n::Language::En,
            _appearance_observer: appearance_observer,
            sort: Sort::default(),
            songs: Vec::new(),
            rows: library::Rows::default(),
            lyrics: Vec::new(),
            current_path: None,
            duration_seconds: 0.0,
            position_seconds: 0.0,
            paused: true,
            volume: 1.0,
            play_mode: config::PlayMode::InOrder,
            show_spectrum: true,
            loading: false,
            scan_started: Instant::now(),
            playback_started: false,
            audio_loaded: false,
            playback_poll_running: false,
            handled_end: false,
            cover: None,
            spectrum: Vec::new(),
            history: PlaybackSelection::default(),
            volume_hovered: false,
            volume_dragging: false,
            seeking: false,
            progress_slider,
            volume_slider,
            playback_message: None,
            search,
            focus,
            language_focus: std::array::from_fn(|_| cx.focus_handle()),
            lyrics_scroll: ScrollHandle::new(),
            lyrics_scroll_anchor: None,
            lyrics_last_scroll_offset: None,
            lyrics_manual_scroll_until: None,
            lyrics_ignore_programmatic_until: None,
            gallery_scroll: UniformListScrollHandle::new(),
            gallery_scroll_restored: false,
            search_scroll: UniformListScrollHandle::new(),
            settings_scroll: ScrollHandle::new(),
            about_scroll: ScrollHandle::new(),
            editor: None,
            delete_target: None,
            close_to_tray: false,
            close_to_tray_flag: Arc::new(AtomicBool::new(false)),
            tray: None,
            native_window: None,
            config: config::Config::default(),
            config_base: config::Config::default(),
            persist_config: false,
            #[cfg(windows)]
            check_for_updates: true,
            #[cfg(windows)]
            update_state: UpdateState::Idle,
            #[cfg(windows)]
            update_available: None,
            #[cfg(windows)]
            update_installer: None,
            #[cfg(windows)]
            update_progress: 0.0,
            #[cfg(windows)]
            update_progress_text: String::new(),
            #[cfg(windows)]
            update_error: String::new(),
            _search_observer: observer,
            _progress_subscription: progress_subscription,
            _volume_subscription: volume_subscription,
            _quit_subscription: quit_subscription,
        }
    }
    fn from_config(
        window: &mut Window,
        cx: &mut Context<Self>,
        config: config::Config,
        preloaded_songs: Option<Vec<Song>>,
    ) -> Self {
        let mut view = Self::new(window, cx);
        view.page = Page::from_index(config.current_page);
        view.expanded = config.sidebar_expanded;
        view.follow_system = config.follow_system_theme;
        view.close_to_tray = config.close_to_tray;
        view.language = i18n::Language::from_config(&config.lang);
        let search_placeholder = view.t("Search songs or artists...");
        view.search.update(cx, |input, cx| input.set_placeholder(search_placeholder, window, cx));
        view.volume = config.volume.clamp(0.0, 1.0);
        view.play_mode = config.play_mode;
        view.show_spectrum = config.show_spectrum;
        #[cfg(windows)]
        {
            view.check_for_updates = config.check_for_updates;
        }
        view.current_path = config.current_song_path.clone();
        view.sort = Sort {
            field: match config.sort_key {
                config::SortKey::BySinger => SortField::Artist,
                config::SortKey::ByDuration => SortField::Duration,
                config::SortKey::BySongName => SortField::Title,
            },
            ascending: config.sort_ascending,
        };
        let volume = view.volume;
        view.volume_slider.update(cx, |state, cx| state.set_value(volume, window, cx));
        view.config = config.clone();
        view.config_base = config;
        view.persist_config = !cfg!(feature = "offscreen");
        if view.persist_config {
            view.native_window = tray::native_window_handle(window);
            match tray::TrayController::spawn(view.tray_labels()) {
                Ok(tray) => view.tray = Some(tray),
                Err(error) => log::error!("failed to initialize system tray: {error}"),
            }
            if view.tray.is_none() {
                view.close_to_tray = false;
            }
            let intercept_close = view.close_to_tray && view.tray.is_some();
            view.close_to_tray_flag.store(intercept_close, Ordering::Release);
            let native_window = view.native_window;
            let close_to_tray = Arc::clone(&view.close_to_tray_flag);
            window.on_window_should_close(cx, move |window, cx| {
                if close_to_tray.load(Ordering::Acquire) {
                    log::info!("hiding Zeedle window in the system tray");
                    tray::hide_window(native_window, window);
                } else {
                    log::info!("closing Zeedle from the window close button");
                    cx.quit();
                }
                false
            });
            audio::set_volume(view.volume);
            audio::set_spectrum_enabled(view.show_spectrum);
            view.start_tray_command_listener(window, cx);
        }
        if let Some(songs) = preloaded_songs {
            view.songs = songs;
            view.loading = false;
            let restore_path = view.config.current_song_path.clone();
            let restore_progress = view.config.progress;
            view.restore_selection(restore_path, restore_progress, window, cx);
        } else if view.persist_config {
            view.start_library(window, cx);
        }
        #[cfg(windows)]
        view.maybe_auto_check(window, cx);
        view
    }
    fn persist_config(&mut self) {
        if !self.persist_config {
            return;
        }
        self.config.current_page = self.page.index();
        self.config.sidebar_expanded = self.expanded;
        self.config.follow_system_theme = self.follow_system;
        self.config.sort_key = match self.sort.field {
            SortField::Title => config::SortKey::BySongName,
            SortField::Artist => config::SortKey::BySinger,
            SortField::Duration => config::SortKey::ByDuration,
        };
        self.config.sort_ascending = self.sort.ascending;
        self.language.config_value().clone_into(&mut self.config.lang);
        self.config.current_song_path = self.current_path.clone();
        if !self.loading || self.audio_loaded {
            self.config.progress = self.position_seconds;
        }
        self.config.play_mode = self.play_mode;
        self.config.volume = self.volume;
        self.config.show_spectrum = self.show_spectrum;
        self.config.close_to_tray = self.close_to_tray;
        #[cfg(windows)]
        {
            self.config.check_for_updates = self.check_for_updates;
        }
    }
    /// Persist the current config right away (the same merge-and-save the
    /// exit path uses), so update fields survive even if the app is then
    /// replaced by its installer.
    fn save_config_now(&mut self) {
        if !self.persist_config {
            return;
        }
        self.persist_config();
        let latest = config::Config::load_at(&config::Config::path())
            .unwrap_or_else(|_| self.config_base.clone());
        let merged = self.config.merge_shared(&self.config_base, &latest);
        match merged.save() {
            Ok(()) => {
                self.config = merged.clone();
                self.config_base = merged;
            }
            Err(error) => {
                log::error!("failed to save shared Zeedle config: {error}");
            }
        }
    }
    fn save_config_on_exit(&mut self) {
        self.save_config_now();
    }
    fn same_song_path(left: &std::path::Path, right: &std::path::Path) -> bool {
        let left = left.to_string_lossy().replace('\\', "/");
        let right = right.to_string_lossy().replace('\\', "/");
        if cfg!(windows) {
            left.eq_ignore_ascii_case(&right)
        } else {
            left == right
        }
    }
    fn t(&self, key: &str) -> String {
        i18n::translate(self.language, key)
    }
    fn set_language(
        &mut self,
        language: i18n::Language,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.language == language {
            return;
        }
        self.language = language;
        language.config_value().clone_into(&mut self.config.lang);
        let labels = self.tray_labels();
        if self.tray.is_some() {
            tray::TrayController::set_labels(labels);
        }
        let placeholder = self.t("Search songs or artists...");
        self.search.update(cx, |input, cx| input.set_placeholder(placeholder, window, cx));
        cx.notify();
    }
    fn navigate_to_page(&mut self, page: Page, window: &mut Window, cx: &mut Context<Self>) {
        if page == Page::Lyrics {
            self.reset_lyrics_scroll();
            self.lyrics_ignore_programmatic_until =
                Some(Instant::now() + Duration::from_millis(500));
        }
        self.page = page;
        window.focus(&self.focus, cx);
        self.persist_config();
        cx.notify();
    }
    fn reset_lyrics_scroll(&mut self) {
        self.lyrics_scroll_anchor = None;
        self.lyrics_last_scroll_offset = None;
        self.lyrics_manual_scroll_until = None;
    }
    fn note_manual_lyrics_scroll(&mut self) {
        self.lyrics_manual_scroll_until = Some(Instant::now() + Duration::from_secs(5));
        self.lyrics_scroll_anchor = None;
    }
    fn observe_lyrics_scroll(&mut self, offset: f32) {
        let changed =
            self.lyrics_last_scroll_offset.is_some_and(|last| (offset - last).abs() > 2.0);
        self.lyrics_last_scroll_offset = Some(offset);
        if changed
            && self.lyrics_ignore_programmatic_until.is_none_or(|until| Instant::now() >= until)
        {
            self.note_manual_lyrics_scroll();
        }
    }
    fn auto_scroll_lyrics(&mut self, active: Option<usize>) {
        if self.paused
            || self.lyrics_manual_scroll_until.is_some_and(|until| Instant::now() < until)
        {
            return;
        }
        let anchor = active.map(|index| index.saturating_sub(5));
        if self.lyrics_scroll_anchor == anchor {
            return;
        }
        let offset = anchor.unwrap_or(0) as f32 * 40.0;
        self.lyrics_ignore_programmatic_until = Some(Instant::now() + Duration::from_millis(350));
        self.lyrics_scroll.set_offset(point(px(0.), px(-offset)));
        self.lyrics_scroll_anchor = anchor;
    }
    fn restore_gallery_scroll(&mut self) {
        self.gallery_scroll_restored = true;
        let index = (self.config.gallery_viewport_y.max(0.0) / 30.0).floor() as usize;
        if index > 0 {
            self.gallery_scroll.scroll_to_item(index, ScrollStrategy::Top);
        }
    }
    fn current_song(&self) -> Option<&Song> {
        let current = self.current_path.as_ref()?;
        self.songs.iter().find(|song| Self::same_song_path(&song.path, current))
    }
    fn sync_progress_slider(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let value = if self.duration_seconds > 0.0 {
            (self.position_seconds / self.duration_seconds).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if self.progress_slider.read(cx).value().start() == value {
            return;
        }
        self.progress_slider.update(cx, |state, cx| state.set_value(value, window, cx));
    }
    fn start_library(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let directory = self.config.song_dir.clone();
        let restore_path = self.config.current_song_path.clone();
        let restore_progress = self.config.progress;
        self.loading = true;
        self.scan_started = Instant::now();
        let started = self.scan_started;
        cx.spawn_in(window, async move |this, cx| {
            let songs =
                cx.background_executor().spawn(async move { library::scan(&directory) }).await;
            if this
                .update_in(cx, |view, window, cx| {
                    if view.scan_started != started {
                        return;
                    }
                    log::info!("applying library scan: {} songs", songs.len());
                    view.rows = library::Rows::for_scan(songs.len());
                    view.songs = songs;
                    view.loading = false;
                    view.restore_selection(restore_path, restore_progress, window, cx);
                    cx.notify();
                })
                .is_err()
            {
                log::warn!("library scan finished after the view was closed");
            }
        })
        .detach();
    }
    /// Kick off the throttled automatic check at startup (Windows only,
    /// and never in offscreen tests where `persist_config` is off).
    #[cfg(windows)]
    fn maybe_auto_check(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.persist_config
            && self.check_for_updates
            && zeedle_core::update::should_auto_check(
                zeedle_core::update::now_unix(),
                self.config.last_update_check,
            )
        {
            self.start_update_check(window, cx, false);
        }
    }
    #[cfg(windows)]
    fn start_update_check(&mut self, window: &mut Window, cx: &mut Context<Self>, manual: bool) {
        if matches!(self.update_state, UpdateState::Checking | UpdateState::Downloading) {
            return;
        }
        self.update_state = UpdateState::Checking;
        self.update_error.clear();
        cx.notify();
        cx.spawn_in(window, async move |this, cx| {
            if !manual {
                cx.background_executor().timer(Duration::from_millis(3000)).await;
            }
            let result = cx
                .background_executor()
                .spawn(async move {
                    zeedle_core::update::check_for_update(UPDATE_GUI_ID, env!("CARGO_PKG_VERSION"))
                })
                .await;
            if this
                .update_in(cx, |view, _window, cx| {
                    view.finish_update_check(result, manual);
                    cx.notify();
                })
                .is_err()
            {
                log::warn!("update check finished after the view was closed");
            }
        })
        .detach();
    }
    #[cfg(windows)]
    fn finish_update_check(
        &mut self,
        result: Result<zeedle_core::update::UpdateOutcome, zeedle_core::update::UpdateError>,
        manual: bool,
    ) {
        use zeedle_core::update::UpdateOutcome;

        self.config.last_update_check = zeedle_core::update::now_unix();
        self.update_error.clear();
        match result {
            Ok(UpdateOutcome::UpToDate) => {
                self.update_state = if manual {
                    UpdateState::UpToDate
                } else {
                    UpdateState::Idle
                };
            }
            Ok(UpdateOutcome::Available(info)) => {
                let skipped = !manual
                    && !self.config.skipped_update_version.is_empty()
                    && self.config.skipped_update_version == info.version;
                if skipped {
                    log::info!("update {} available but skipped by the user", info.version);
                }
                self.update_available = Some(info);
                self.update_state = if skipped {
                    UpdateState::Idle
                } else {
                    UpdateState::Available
                };
            }
            Err(error) => {
                if manual {
                    self.update_state = UpdateState::Failed;
                    self.update_error = error.to_string();
                } else {
                    self.update_state = UpdateState::Idle;
                    log::warn!("automatic update check failed: {error}");
                }
            }
        }
        self.save_config_now();
    }
    #[cfg(windows)]
    fn set_check_for_updates(
        &mut self,
        enabled: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.check_for_updates = enabled;
        self.config.check_for_updates = enabled;
        self.save_config_now();
        log::info!("automatic update checks {enabled}");
        cx.notify();
        // Turning the switch on is an explicit request: check now.
        if enabled {
            self.start_update_check(window, cx, true);
        }
    }
    #[cfg(windows)]
    fn skip_available_update(&mut self) {
        let Some(info) = self.update_available.clone() else {
            return;
        };
        self.config.skipped_update_version = info.version;
        self.update_state = UpdateState::Idle;
        self.save_config_now();
    }
    #[cfg(windows)]
    fn start_update_download(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(info) = self.update_available.clone() else {
            return;
        };
        if self.update_state != UpdateState::Available {
            return;
        }
        self.update_state = UpdateState::Downloading;
        self.update_progress = 0.0;
        self.update_progress_text = format!("0.0 MB / {}", format_update_mb(info.asset_size));
        self.update_error.clear();
        cx.notify();
        let dest = zeedle_core::update::download_path_for(&info);
        let (tx, rx) = async_channel::unbounded::<UpdateDownloadEvent>();
        cx.spawn_in(window, async move |this, cx| {
            let _download_task = cx.background_executor().spawn(async move {
                let progress_tx = tx.clone();
                let result =
                    zeedle_core::update::download_update(&info, &dest, move |done, total| {
                        let _ = progress_tx.try_send(UpdateDownloadEvent::Progress(done, total));
                    });
                let _ = tx.try_send(UpdateDownloadEvent::Done(result));
            });
            let mut last_percent: i32 = -1;
            while let Ok(event) = rx.recv().await {
                match event {
                    UpdateDownloadEvent::Progress(downloaded, total) => {
                        let percent = update_percent(downloaded, total);
                        if percent == last_percent {
                            continue;
                        }
                        last_percent = percent;
                        let text = format!(
                            "{} / {} ({}%)",
                            format_update_mb(downloaded),
                            format_update_mb(total),
                            percent.max(0)
                        );
                        if this
                            .update_in(cx, |view, _window, cx| {
                                view.update_progress = percent.max(0) as f32;
                                view.update_progress_text = text;
                                cx.notify();
                            })
                            .is_err()
                        {
                            break;
                        }
                    }
                    UpdateDownloadEvent::Done(result) => {
                        if this
                            .update_in(cx, |view, _window, cx| {
                                view.finish_update_download(result);
                                cx.notify();
                            })
                            .is_err()
                        {
                            log::warn!("update download finished after the view was closed");
                        }
                        break;
                    }
                }
            }
        })
        .detach();
    }
    #[cfg(windows)]
    fn finish_update_download(
        &mut self,
        result: Result<PathBuf, zeedle_core::update::UpdateError>,
    ) {
        match result {
            Ok(path) => {
                self.update_installer = Some(path);
                self.update_progress = 100.0;
                self.update_state = UpdateState::Downloaded;
            }
            Err(error) => {
                self.update_state = UpdateState::Failed;
                self.update_error = error.to_string();
            }
        }
    }
    #[cfg(windows)]
    fn install_available_update(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.update_installer.clone() else {
            return;
        };
        self.save_config_now();
        if self.persist_config {
            audio::stop();
        }
        match zeedle_core::update::launch_installer(&path) {
            Ok(()) => {
                log::info!("installer launched, quitting so it can replace the app");
                // `quit` is the real exit path: it bypasses the
                // close-to-tray interception (window-close only) and runs
                // the on-app-quit config save.
                cx.quit();
            }
            Err(error) => {
                self.update_state = UpdateState::Failed;
                self.update_error = error.to_string();
                cx.notify();
            }
        }
    }
    fn ensure_playback_poll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.persist_config || self.playback_poll_running {
            return;
        }
        self.playback_poll_running = true;
        cx.spawn_in(window, async move |this, cx| {
            loop {
                cx.background_executor().timer(Duration::from_millis(120)).await;
                let keep_running = this.update_in(cx, |view, window, cx| {
                    if !view.playback_started || !view.audio_loaded || view.paused {
                        view.playback_poll_running = false;
                        return false;
                    }
                    let state = audio::snapshot();
                    view.apply_playback(state, window, cx);
                    if view.paused || !view.playback_started || !view.audio_loaded {
                        view.playback_poll_running = false;
                        return false;
                    }
                    true
                });
                if !matches!(keep_running, Ok(true)) {
                    break;
                }
            }
        })
        .detach();
    }
    fn tray_labels(&self) -> tray::TrayLabels {
        tray::TrayLabels {
            show_window: self.t("Show window"),
            rescan_songs: self.t("Rescan songs"),
            exit: self.t("Exit"),
        }
    }
    fn start_tray_command_listener(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(tray) = &self.tray else {
            return;
        };
        let commands = tray.receiver();
        cx.spawn_in(window, async move |this, cx| {
            while let Ok(command) = commands.recv().await {
                let result = this.update_in(cx, |view, window, cx| {
                    let mut exit = false;
                    match command {
                        tray::TrayCommand::ShowWindow => {
                            tray::show_window(view.native_window, window);
                            window.activate_window();
                            window.focus(&view.focus, cx);
                        }
                        tray::TrayCommand::RescanSongs => {
                            log::info!("rescanning songs from the system tray");
                            view.start_library(window, cx);
                        }
                        tray::TrayCommand::Exit => {
                            log::info!("exiting from the system tray");
                            exit = true;
                        }
                    }
                    if exit {
                        cx.quit();
                    }
                    exit
                });
                match result {
                    Ok(true) | Err(_) => break,
                    Ok(false) => {}
                }
            }
        })
        .detach();
    }
    fn restore_selection(
        &mut self,
        restore_path: Option<PathBuf>,
        restore_progress: f32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.songs.is_empty() {
            self.history.reset();
            self.stop_playback(window, cx);
            return;
        }
        let restored = restore_path
            .as_ref()
            .and_then(|path| self.songs.iter().find(|song| Self::same_song_path(&song.path, path)));
        if restored.is_none() {
            // The first row replaces the vanished current song as an
            // unrecorded preview: start the selection history over.
            self.history.reset();
        }
        let song = restored.unwrap_or(&self.songs[0]).clone();
        let restore_progress =
            if restore_path.as_ref().is_some_and(|path| Self::same_song_path(&song.path, path)) {
                restore_progress.clamp(0.0, song.duration_secs)
            } else {
                0.0
            };
        self.current_path = Some(song.path.clone());
        self.duration_seconds = song.duration_secs;
        self.position_seconds = restore_progress;
        self.paused = true;
        self.handled_end = false;
        self.playback_started = true;
        self.lyrics = lyrics::read_lyrics(&song.path);
        self.cover = library::cover(&song.path);
        self.reset_lyrics_scroll();
        self.audio_loaded = false;
        self.sync_progress_slider(window, cx);
    }
    fn stop_playback(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.current_path = None;
        self.duration_seconds = 0.0;
        self.position_seconds = 0.0;
        self.paused = true;
        self.playback_started = false;
        self.audio_loaded = false;
        self.handled_end = false;
        self.lyrics.clear();
        self.cover = None;
        self.reset_lyrics_scroll();
        if self.persist_config {
            audio::stop();
        }
        self.sync_progress_slider(window, cx);
    }
    fn play_song(
        &mut self,
        song: Song,
        add_history: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.current_path = Some(song.path.clone());
        self.duration_seconds = song.duration_secs;
        self.position_seconds = 0.0;
        self.paused = false;
        self.handled_end = false;
        self.playback_started = true;
        self.lyrics = lyrics::read_lyrics(&song.path);
        self.cover = library::cover(&song.path);
        self.reset_lyrics_scroll();
        self.playback_message = None;
        if add_history {
            self.history.record(song.path.clone());
        }
        if self.persist_config {
            audio::play(song.path.to_string_lossy().into_owned(), true);
            audio::set_volume(self.volume);
            audio::set_spectrum_enabled(self.show_spectrum);
            self.audio_loaded = true;
            self.ensure_playback_poll(window, cx);
        }
        self.sync_progress_slider(window, cx);
        self.persist_config();
        cx.notify();
    }
    fn play_first_visible(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let order = self.rows.gallery(&self.songs, &self.sort);
        if let Some(&first) = order.first() {
            self.play_song(self.songs[first].clone(), true, window, cx);
        }
    }
    fn play_next(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.step(true, window, cx);
    }

    fn play_previous(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.step(false, window, cx);
    }

    fn step(&mut self, forward: bool, window: &mut Window, cx: &mut Context<Self>) {
        // The shared core selection steps through the displayed (sorted)
        // queue and applies the history side effect itself.
        let order = self.rows.gallery(&self.songs, &self.sort);
        let queue: Vec<PathBuf> = order.iter().map(|&i| self.songs[i].path.clone()).collect();
        let current = self.current_path.clone();
        if let Some(position) = self.history.step(&queue, current.as_ref(), self.play_mode, forward)
        {
            let song = self.songs[order[position]].clone();
            self.play_song(song, false, window, cx);
        }
    }

    fn toggle_play(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.songs.is_empty() {
            return;
        }
        if self.current_path.is_none() {
            self.play_first_visible(window, cx);
            return;
        }
        if !self.playback_started {
            if let Some(song) = self.current_song().cloned() {
                self.play_song(song, true, window, cx);
            }
            return;
        }
        let starting = self.paused;
        if self.persist_config {
            if self.audio_loaded {
                audio::toggle();
            } else if starting && let Some(path) = self.current_path.clone() {
                audio::play(path.to_string_lossy().into_owned(), true);
                audio::seek(self.position_seconds);
                audio::set_volume(self.volume);
                audio::set_spectrum_enabled(self.show_spectrum);
                self.audio_loaded = true;
            }
        }
        self.paused = !self.paused;
        if !self.paused {
            self.ensure_playback_poll(window, cx);
        }
        if self.paused {
            self.persist_config();
        }
        cx.notify();
    }
    fn seek_to(&mut self, seconds: f32, window: &mut Window, cx: &mut Context<Self>) {
        let target = seconds.clamp(0.0, self.duration_seconds.max(0.0));
        self.position_seconds = target;
        if self.persist_config {
            audio::seek(target);
        }
        self.sync_progress_slider(window, cx);
        cx.notify();
    }
    fn seek_by(&mut self, delta: f32, window: &mut Window, cx: &mut Context<Self>) {
        let target = if self.page == Page::Lyrics && !self.lyrics.is_empty() {
            if delta < 0.0 {
                self.lyrics
                    .iter()
                    .rev()
                    .find(|line| line.time < self.position_seconds - 0.5)
                    .map_or(0.0, |line| line.time)
            } else {
                self.lyrics
                    .iter()
                    .find(|line| line.time > self.position_seconds + 0.5)
                    .map_or(self.position_seconds, |line| line.time)
            }
        } else {
            self.position_seconds + delta
        };
        self.seek_to(target, window, cx);
        self.persist_config();
    }
    fn apply_playback(
        &mut self,
        state: audio::PlaybackState,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        let mut changed = false;
        if !state.error.is_empty() && self.playback_message.as_deref() != Some(state.error.as_str())
        {
            self.playback_message = Some(state.error);
            changed = true;
        }
        if state.duration > 0.0 && self.duration_seconds != state.duration {
            self.duration_seconds = state.duration;
            changed = true;
        }
        if !self.seeking && self.position_seconds != state.position {
            self.position_seconds = state.position;
            changed = true;
        }
        if self.paused != state.paused {
            self.paused = state.paused;
            changed = true;
        }
        if !self.volume_hovered && !self.volume_dragging && self.volume != state.volume {
            self.volume = state.volume;
            changed = true;
        }
        if self.spectrum != state.spectrum {
            self.spectrum = state.spectrum;
            changed = true;
        }
        if !self.paused
            && self.duration_seconds > 0.0
            && self.position_seconds >= self.duration_seconds - 0.12
            && !self.handled_end
        {
            self.handled_end = true;
            self.play_next(window, cx);
            changed = true;
        }
        // A 120ms poll on an idle or paused player reports the same snapshot every
        // time; only wake the renderer when something visible actually changed.
        if changed {
            self.sync_progress_slider(window, cx);
            cx.notify();
        }
        changed
    }
    fn choose_directory(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(directory) =
            rfd::FileDialog::new().set_directory(&self.config.song_dir).pick_folder()
        else {
            return;
        };
        self.config.song_dir = directory;
        self.persist_config();
        self.start_library(window, cx);
        cx.notify();
    }
    fn is_editing_text(&self, window: &Window, cx: &mut Context<Self>) -> bool {
        if self.search.read(cx).focus_handle(cx).is_focused(window) {
            return true;
        }
        self.editor.as_ref().is_some_and(|editor| {
            [&editor.title, &editor.artist, &editor.album]
                .into_iter()
                .any(|input| input.read(cx).focus_handle(cx).is_focused(window))
        })
    }
    fn begin_edit(&mut self, song: Song, window: &mut Window, cx: &mut Context<Self>) {
        let metadata = library::metadata(&song.path).unwrap_or_default();
        let title_value = if metadata.title.is_empty() {
            song.title.clone()
        } else {
            metadata.title.clone()
        };
        let artist_value = if metadata.artist.is_empty() {
            song.artist.clone()
        } else {
            metadata.artist.clone()
        };
        let title = cx.new(|cx| InputState::new(window, cx).default_value(title_value));
        let artist = cx.new(|cx| InputState::new(window, cx).default_value(artist_value));
        let album = cx.new(|cx| InputState::new(window, cx).default_value(metadata.album));
        let cover = library::cover(&song.path);
        let embedded_artwork = self.t("Embedded artwork");
        let no_cover_image = self.t("No cover image");
        let no_embedded_lyrics = self.t("No embedded lyrics");
        let embedded_lyrics = self.t("Embedded lyrics");
        self.editor = Some(MetadataEditor {
            cover_name: if metadata.has_cover {
                embedded_artwork
            } else {
                no_cover_image
            },
            lyrics_name: if metadata.lyrics.is_empty() {
                no_embedded_lyrics
            } else {
                embedded_lyrics
            },
            lyrics_text: metadata.lyrics,
            song,
            title,
            artist,
            album,
            cover,
            cover_path: None,
            lyrics_path: None,
            error: None,
            saving: false,
        });
        let title_focus = self.editor.as_ref().map(|editor| editor.title.focus_handle(cx));
        if let Some(focus) = title_focus {
            window.focus(&focus, cx);
        }
        cx.notify();
    }
    fn choose_edit_cover(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(path) =
            rfd::FileDialog::new().add_filter("Images", &["png", "jpg", "jpeg"]).pick_file()
        else {
            return;
        };
        let read_error = self.t("Could not read that image file.");
        let Ok(cover) = library::read_cover(&path) else {
            if let Some(editor) = self.editor.as_mut() {
                editor.error = Some(read_error);
            }
            cx.notify();
            return;
        };
        if let Some(editor) = self.editor.as_mut() {
            path.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default()
                .clone_into(&mut editor.cover_name);
            editor.cover_path = Some(path);
            editor.cover = Some(cover);
            editor.error = None;
        }
        self.focus_editor_title(window, cx);
        cx.notify();
    }
    fn choose_edit_lyrics(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(path) = rfd::FileDialog::new().add_filter("Lyrics", &["lrc"]).pick_file() else {
            return;
        };
        let read_error = self.t("Could not read that LRC file.");
        let Ok(lyrics) = library::read_external_lyrics(&path) else {
            if let Some(editor) = self.editor.as_mut() {
                editor.error = Some(read_error);
            }
            cx.notify();
            return;
        };
        if let Some(editor) = self.editor.as_mut() {
            path.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default()
                .clone_into(&mut editor.lyrics_name);
            editor.lyrics_path = Some(path);
            editor.lyrics_text = lyrics;
            editor.error = None;
        }
        self.focus_editor_title(window, cx);
        cx.notify();
    }
    fn focus_editor_title(&self, window: &mut Window, cx: &mut Context<Self>) {
        let focus = self.editor.as_ref().map(|editor| editor.title.focus_handle(cx));
        if let Some(focus) = focus {
            window.focus(&focus, cx);
        }
    }
    fn save_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(editor) = self.editor.as_ref() else {
            return;
        };
        if editor.saving {
            return;
        }
        let title = editor.title.read(cx).value().to_string();
        let artist = editor.artist.read(cx).value().to_string();
        let album = editor.album.read(cx).value().to_string();
        if title.trim().is_empty() || artist.trim().is_empty() {
            let message = self.t("Title and artist are required.");
            if let Some(editor) = self.editor.as_mut() {
                editor.error = Some(message);
            }
            cx.notify();
            return;
        }
        let song = editor.song.clone();
        let cover_path = editor.cover_path.clone();
        let lyrics_path = editor.lyrics_path.clone();
        if let Some(editor) = self.editor.as_mut() {
            editor.saving = true;
            editor.error = None;
        }
        match library::update_metadata(
            &song.path,
            &title,
            &artist,
            &album,
            cover_path.as_deref(),
            lyrics_path.as_deref(),
        ) {
            Ok(()) => {
                if let Some(row) =
                    self.songs.iter_mut().find(|row| Self::same_song_path(&row.path, &song.path))
                {
                    title.trim().clone_into(&mut row.title);
                    artist.trim().clone_into(&mut row.artist);
                    self.rows = library::Rows::default();
                }
                if self
                    .current_path
                    .as_ref()
                    .is_some_and(|path| Self::same_song_path(path, &song.path))
                {
                    self.lyrics = lyrics::read_lyrics(&song.path);
                    self.cover = library::cover(&song.path);
                    self.reset_lyrics_scroll();
                }
                self.editor = None;
                window.focus(&self.focus, cx);
                self.persist_config();
            }
            Err(error) => {
                if let Some(editor) = self.editor.as_mut() {
                    editor.saving = false;
                    editor.error = Some(error);
                }
            }
        }
        cx.notify();
    }
    fn confirm_delete(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(song) = self.delete_target.clone() else {
            return;
        };
        if let Err(error) = std::fs::remove_file(&song.path) {
            self.playback_message = Some(error.to_string());
            self.delete_target = None;
            cx.notify();
            return;
        }
        self.rows = library::Rows::default();
        self.songs.retain(|row| !Self::same_song_path(&row.path, &song.path));
        if self.current_path.as_ref().is_some_and(|path| Self::same_song_path(path, &song.path)) {
            self.stop_playback(window, cx);
        }
        if self
            .editor
            .as_ref()
            .is_some_and(|editor| Self::same_song_path(&editor.song.path, &song.path))
        {
            self.editor = None;
        }
        self.delete_target = None;
        self.persist_config();
        cx.notify();
    }
    fn song_cell(id: String, text: String) -> Div {
        div()
            .w(relative(1.0 / 3.0))
            .flex()
            .overflow_hidden()
            .child(div().w(relative(0.4)).flex_shrink_0())
            .child(
                div()
                    .id(SharedString::from(id))
                    .test_support()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .child(text),
            )
    }
    fn sidebar_item(
        &self,
        id: &'static str,
        label: String,
        icon: SharedIcon,
        page: Page,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let selected = self.page == page;
        let expanded = self.expanded;
        let accent = cx.theme().accent;
        let primary = cx.theme().primary;
        let foreground = cx.theme().foreground;
        let muted = cx.theme().muted_foreground;
        let pressed = cx.theme().list_active;
        div()
            .id(id)
            .test_support()
            .role(Role::Button)
            .aria_label(label.clone())
            .relative()
            .h(rems(38.0 / 16.0))
            .mb(rems(5.0 / 16.0))
            .flex()
            .items_center()
            .justify_start()
            .rounded_lg()
            .pl_3p5()
            .pr_2p5()
            .when(expanded, gpui_kit::Styled::gap_2p5)
            .when(selected, move |row| row.bg(accent))
            .hover(move |style| style.bg(accent))
            .active(move |style| style.bg(pressed))
            .on_click(cx.listener(move |this, _, window, cx| {
                this.navigate_to_page(page, window, cx);
            }))
            .when(selected, |row| {
                row.child(
                    div()
                        .absolute()
                        .left(px(3.))
                        .top(rems(11.0 / 16.0))
                        .h_4()
                        .w(px(3.))
                        .rounded(px(2.))
                        .bg(primary),
                )
            })
            .child(
                div()
                    .id(SharedString::from(format!("nav-{id}-icon")))
                    .test_support()
                    .w_5()
                    .flex_shrink_0()
                    .h(rems(18.0 / 16.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(icon.icon().size(rems(18.0 / 16.0)).text_color(if selected {
                        primary
                    } else {
                        muted
                    })),
            )
            .when(expanded, |row| {
                row.child(
                    div()
                        .id(SharedString::from(format!("nav-{id}-label")))
                        .test_support()
                        .text_size(rems(14.0 / 16.0))
                        .line_height(rems(18.0 / 16.0))
                        .text_color(if selected {
                            foreground
                        } else {
                            muted
                        })
                        .font_weight(if selected {
                            FontWeight::SEMIBOLD
                        } else {
                            FontWeight::NORMAL
                        })
                        .child(label),
                )
            })
    }
    fn transport_button(
        id: &'static str,
        icon: SharedIcon,
        label: String,
        style: TransportStyle,
        cx: &mut Context<Self>,
        on_click: impl Fn(&mut Self, &ClickEvent, &mut Window, &mut Context<Self>) + 'static,
    ) -> impl IntoElement {
        let pressed = cx.theme().list_active;
        let radius = style.radius;
        let icon_size = style.icon_size;
        let color = style.color;
        let hover = style.hover;
        div()
            .id(id)
            .role(Role::Button)
            .aria_label(label)
            .test_support()
            .h_9()
            .w_9()
            .flex()
            .items_center()
            .justify_center()
            .rounded(px(radius))
            .hover(move |div| div.bg(hover))
            .active(move |style| style.bg(pressed))
            .on_click(cx.listener(on_click))
            .child(icon.icon().size(rems(icon_size / 16.0)).text_color(color))
    }

    fn mode_button(
        id: &'static str,
        icon: SharedIcon,
        label: String,
        color: gpui_kit::Hsla,
        cx: &mut Context<Self>,
        on_click: impl Fn(&mut Self, &ClickEvent, &mut Window, &mut Context<Self>) + 'static,
    ) -> impl IntoElement {
        div()
            .id(id)
            .role(Role::Button)
            .aria_label(label)
            .test_support()
            .h(rems(20.0 / 16.0))
            .w(rems(20.0 / 16.0))
            .flex()
            .items_center()
            .justify_center()
            .rounded(px(9.))
            .on_click(cx.listener(on_click))
            .child(icon.icon().size(rems(18.0 / 16.0)).text_color(color))
    }
    fn render_rows(
        &self,
        rows: Rc<Vec<usize>>,
        gallery: bool,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let edit_label = SharedString::from(self.t("Edit metadata…"));
        let delete_label = SharedString::from(self.t("Delete song…"));
        let scroll = if gallery {
            self.gallery_scroll.clone()
        } else {
            self.search_scroll.clone()
        };
        let item_count = rows.len();
        let list_id = if gallery {
            "gallery-song-list"
        } else {
            "search-song-list"
        };
        let render = {
            let edit_label = edit_label.clone();
            let delete_label = delete_label.clone();
            cx.processor(move |this: &mut AppView, range: std::ops::Range<usize>, window, cx| {
                range
                    .map(|index| {
                        let song = &this.songs[rows[index]];
                        let duration = format!("{:02}:{:02}", song.seconds / 60, song.seconds % 60);
                        let playing = this
                            .current_path
                            .as_ref()
                            .is_some_and(|path| AppView::same_song_path(path, &song.path));
                        let primary = cx.theme().primary;
                        let foreground = cx.theme().foreground;
                        let text_color = if playing {
                            primary
                        } else {
                            foreground
                        };
                        let background = cx.theme().accent;
                        let focus = window.use_keyed_state(
                            SharedString::from(format!("song-focus:{}", song.id)),
                            cx,
                            |_, cx| cx.focus_handle().tab_stop(true),
                        );
                        let ring = cx.theme().ring;
                        let details = format!("{} — {}", song.title, song.artist);
                        let row_song = song.clone();
                        let edit_song = song.clone();
                        let delete_song = song.clone();
                        let row_edit_label = edit_label.clone();
                        let row_delete_label = delete_label.clone();
                        let edit_handler =
                            Rc::new(cx.listener(move |this, _: &ClickEvent, window, cx| {
                                this.begin_edit(edit_song.clone(), window, cx);
                            }));
                        let delete_handler =
                            Rc::new(cx.listener(move |this, _: &ClickEvent, window, cx| {
                                this.delete_target = Some(delete_song.clone());
                                window.focus(&this.focus, cx);
                                cx.notify();
                            }));
                        div()
                            .id(SharedString::from(format!("song:{}", song.id)))
                            .test_support()
                            .track_focus(focus.read(cx))
                            .role(Role::ListItem)
                            .aria_label(details.clone())
                            .focus_visible(|style| style.border_1().border_color(ring))
                            .on_click(cx.listener(move |this, event: &ClickEvent, window, cx| {
                                if event.click_count() == 2 {
                                    this.play_song(row_song.clone(), true, window, cx);
                                }
                            }))
                            .w_full()
                            .h(rems(30.0 / 16.0))
                            .flex()
                            .items_center()
                            .when(playing, |row| row.bg(background))
                            .hover(|style| style.bg(cx.theme().list_hover))
                            .child(
                                AppView::song_cell(
                                    format!("title:{}", song.id),
                                    song.title.clone(),
                                )
                                .text_color(text_color)
                                .when(playing, |cell| cell.font_weight(FontWeight::SEMIBOLD)),
                            )
                            .child(
                                AppView::song_cell(
                                    format!("artist:{}", song.id),
                                    song.artist.clone(),
                                )
                                .text_color(text_color),
                            )
                            .child(
                                AppView::song_cell(format!("duration:{}", song.id), duration)
                                    .text_color(text_color),
                            )
                            .context_menu(move |menu, _, _| {
                                let edit = edit_handler.clone();
                                let delete = delete_handler.clone();
                                let edit_label = row_edit_label.clone();
                                let delete_label = row_delete_label.clone();
                                menu.item(
                                    PopupMenuItem::new(edit_label)
                                        .on_click(move |event, window, cx| edit(event, window, cx)),
                                )
                                .separator()
                                .item(
                                    PopupMenuItem::new(delete_label).danger().on_click(
                                        move |event, window, cx| delete(event, window, cx),
                                    ),
                                )
                            })
                    })
                    .collect::<Vec<_>>()
            })
        };
        let mut list = uniform_list(list_id, item_count, render)
            .track_scroll(&scroll)
            .test_support()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, window, cx| window.focus(&this.focus, cx)),
            );
        if gallery {
            let gallery_scroll = scroll.clone();
            list = list.on_scroll(cx.listener(move |this, _, _, _| {
                this.config.gallery_viewport_y =
                    (-gallery_scroll.0.borrow().base_handle.offset().y.as_f32()).max(0.0);
            }));
        }
        // Keep the scrollbar outside the scroll area. GPUI Fast's scroll layers
        // repaint a container's children at the scroll offset, so a scrollbar
        // painted inside the container scrolls away with the content; a sibling
        // overlay stays pinned to the viewport while the thumb tracks the offset.
        let scrollbar = Scrollbar::new(&scroll)
            .id(if gallery {
                "gallery-scrollbar-track"
            } else {
                "search-scrollbar-track"
            })
            .axis(ScrollbarAxis::Vertical)
            .viewport_from_layout();
        div()
            .relative()
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .child(list.flex_1().w_full().min_h_0())
            .child(
                div()
                    .id(if gallery {
                        "gallery-scrollbar"
                    } else {
                        "search-scrollbar"
                    })
                    .test_support()
                    .absolute()
                    .inset_0()
                    .child(scrollbar),
            )
    }
    fn render_settings(&self, cx: &mut Context<Self>) -> Div {
        let muted = cx.theme().muted_foreground;
        let panel = cx.theme().sidebar;
        let border = cx.theme().border;
        let raised = cx.theme().secondary;
        let primary = cx.theme().primary;
        let primary_foreground = cx.theme().primary_foreground;
        let foreground = cx.theme().foreground;
        let ring = cx.theme().ring;
        let button = cx.theme().button;
        let button_hover = cx.theme().button_hover;
        let button_active = cx.theme().button_active;
        let input_border = cx.theme().input;
        let directory = self.config.song_dir.to_string_lossy().into_owned();
        let playback = self.t("Playback");
        let window = self.t("Window");
        let appearance = self.t("Appearance");
        let music_directory = self.t("Music directory");
        let browse = self.t("Browse…");
        let spectrum = self.t("Spectrum display");
        let close_to_tray = self.t("Keep in system tray when closing");
        let follow_system = self.t("Follow system theme");
        let language_label = self.t("Language");
        let language_focus = self.language_focus.clone();
        let card = || {
            div()
                .flex()
                .flex_col()
                .gap_2p5()
                .p_4()
                .rounded_lg()
                .border_1()
                .border_color(border)
                .bg(panel)
        };
        let heading = |title: String| {
            div()
                .text_size(rems(12.0 / 16.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(muted)
                .child(title)
        };
        let divider = || div().h(px(1.)).bg(border);
        div().flex().flex_col().flex_1().min_h_0().child(
            div()
                .id("settings-scroll")
                .test_support()
                .track_scroll(&self.settings_scroll)
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .p_6()
                .gap_5()
                .child(
                    card()
                        .child(heading(playback))
                        .child(divider())
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap_1p5()
                                .child(
                                    div()
                                        .text_size(rems(13.0 / 16.0))
                                        .text_color(muted)
                                        .child(music_directory.clone()),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap_2()
                                        .child(
                                            div()
                                                .h_8()
                                                .flex_1()
                                                .min_w_0()
                                                .flex()
                                                .items_center()
                                                .rounded(px(4.))
                                                .border_1()
                                                .border_color(input_border)
                                                .bg(raised)
                                                .px_3()
                                                .child(
                                                    div()
                                                        .truncate()
                                                        .text_size(rems(13.0 / 16.0))
                                                        .text_color(muted)
                                                        .child(directory.clone()),
                                                ),
                                        )
                                        .child(
                                            Button::new("browse")
                                                .accessibility_id("browse")
                                                .label(browse.clone())
                                                .h_8()
                                                .px_3()
                                                .on_click(cx.listener(|this, _, window, cx| {
                                                    this.choose_directory(window, cx);
                                                })),
                                        ),
                                ),
                        )
                        .child(
                            Checkbox::new("spectrum")
                                .label(spectrum.clone())
                                .checked(self.show_spectrum)
                                .on_change(cx.listener(|this, checked, _, cx| {
                                    this.show_spectrum = *checked;
                                    if this.persist_config {
                                        audio::set_spectrum_enabled(*checked);
                                    }
                                    this.persist_config();
                                    cx.notify();
                                })),
                        ),
                )
                .child(card().child(heading(window)).child(divider()).child(
                    if self.tray.is_some() {
                        Checkbox::new("close-to-tray")
                            .label(close_to_tray.clone())
                            .checked(self.close_to_tray)
                            .on_change(cx.listener(|this, checked, _, cx| {
                                this.close_to_tray = *checked;
                                this.close_to_tray_flag.store(
                                    *checked && this.tray.is_some() && this.native_window.is_some(),
                                    Ordering::Release,
                                );
                                this.persist_config();
                                cx.notify();
                            }))
                    } else {
                        Checkbox::new("close-to-tray")
                            .label(close_to_tray.clone())
                            .checked(self.close_to_tray)
                            .disabled(true)
                            .tooltip(self.t("System tray integration is not available"))
                    },
                ))
                .child(
                    card()
                        .child(heading(appearance))
                        .child(divider())
                        .child(
                            Checkbox::new("follow-system")
                                .label(follow_system.clone())
                                .checked(self.follow_system)
                                .on_change(cx.listener(|this, checked, window, cx| {
                                    this.follow_system = *checked;
                                    if *checked {
                                        theme::apply(
                                            gpui_kit::component::ThemeMode::from(
                                                window.appearance(),
                                            )
                                            .is_dark(),
                                            cx,
                                        );
                                    } else {
                                        this.config.light_ui = !cx.theme().mode.is_dark();
                                    }
                                    this.persist_config();
                                    cx.notify();
                                })),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap_1p5()
                                .child(
                                    div()
                                        .text_size(rems(13.0 / 16.0))
                                        .text_color(muted)
                                        .child(language_label.clone()),
                                )
                                .child(div().flex().gap_2().children(
                                    i18n::Language::ALL.into_iter().map(|language| {
                                        let code = language.code();
                                        let label = language.label();
                                        let selected = self.language == language;
                                        let index = i18n::Language::ALL
                                            .iter()
                                            .position(|item| *item == language)
                                            .unwrap_or_default();
                                        let focus = language_focus[index].clone();
                                        let focus_color = if selected {
                                            foreground
                                        } else {
                                            ring
                                        };
                                        div()
                                            .id(SharedString::from(format!("language-{code}")))
                                            .test_support()
                                            .role(Role::Button)
                                            .aria_label(label)
                                            .h(rems(26.0 / 16.0))
                                            .flex_1()
                                            .min_w_0()
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .rounded(px(4.))
                                            .border_1()
                                            .border_color(if selected {
                                                primary
                                            } else {
                                                input_border
                                            })
                                            .bg(if selected {
                                                primary
                                            } else {
                                                button
                                            })
                                            .track_focus(&focus)
                                            .focus_visible(move |style| {
                                                style.border_2().border_color(focus_color)
                                            })
                                            .hover(move |style| {
                                                if selected {
                                                    style.bg(primary)
                                                } else {
                                                    style.bg(button_hover)
                                                }
                                            })
                                            .active(move |style| {
                                                if selected {
                                                    style.bg(primary)
                                                } else {
                                                    style.bg(button_active)
                                                }
                                            })
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(move |this, _, window, cx| {
                                                    window.focus(&this.language_focus[index], cx);
                                                }),
                                            )
                                            .on_key_down(cx.listener(
                                                move |this, event: &KeyDownEvent, window, cx| {
                                                    let next = match event.keystroke.key.as_str() {
                                                        "left" => Some((index + 5) % 6),
                                                        "right" => Some((index + 1) % 6),
                                                        _ => None,
                                                    };
                                                    if let Some(next) = next {
                                                        this.set_language(
                                                            i18n::Language::ALL[next],
                                                            window,
                                                            cx,
                                                        );
                                                        window
                                                            .focus(&this.language_focus[next], cx);
                                                        cx.stop_propagation();
                                                    } else if matches!(
                                                        event.keystroke.key.as_str(),
                                                        "enter" | "space"
                                                    ) {
                                                        this.set_language(language, window, cx);
                                                        cx.stop_propagation();
                                                    }
                                                },
                                            ))
                                            .on_click(cx.listener(move |this, _, window, cx| {
                                                this.set_language(language, window, cx);
                                            }))
                                            .child(
                                                div()
                                                    .truncate()
                                                    .text_size(rems(14.0 / 16.0))
                                                    .text_color(if selected {
                                                        primary_foreground
                                                    } else {
                                                        foreground
                                                    })
                                                    .child(label),
                                            )
                                    }),
                                )),
                        ),
                ),
        )
    }
    fn render_metadata_editor(&self, cx: &mut Context<Self>) -> Div {
        let Some(editor) = self.editor.as_ref() else {
            return div();
        };
        let border = cx.theme().border;
        let muted = cx.theme().muted_foreground;
        let foreground = cx.theme().foreground;
        let raised = cx.theme().secondary;
        let danger = cx.theme().danger;
        let cover = match editor.cover.clone() {
            Some(cover) => img(cover),
            None => img("cover.png"),
        };
        let field = |label: String, input: &Entity<InputState>, id: &'static str| {
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(div().text_size(rems(14.0 / 16.0)).text_color(muted).child(label))
                .child(
                    Input::new(input)
                        .id(id)
                        .accessibility_id(SharedString::from(format!("editor.{id}")))
                        .w_full()
                        .bg(raised),
                )
        };
        let mut lyrics = div()
            .id("edit-lyrics-preview")
            .h(rems(100.0 / 16.0))
            .min_h(rems(100.0 / 16.0))
            .flex_shrink_0()
            .overflow_y_scroll()
            .rounded(px(4.))
            .bg(raised)
            .p_2()
            .text_size(rems(11.0 / 16.0))
            .text_color(foreground);
        if editor.lyrics_text.is_empty() {
            lyrics = lyrics.child(self.t("No embedded lyrics"));
        } else {
            for line in editor.lyrics_text.lines().take(60) {
                lyrics = lyrics.child(div().truncate().child(line.to_owned()));
            }
        }
        div()
            .absolute()
            .inset_0()
            .occlude()
            .flex()
            .items_center()
            .justify_center()
            .p_2p5()
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                if event.keystroke.key == "escape" {
                    this.editor = None;
                    window.focus(&this.focus, cx);
                    cx.notify();
                    cx.stop_propagation();
                }
            }))
            .child(
                div()
                    .id("metadata-editor-panel")
                    .test_support()
                    .w(rems(32.5))
                    .h(rems(450.0 / 16.0))
                    .max_w(relative(0.96))
                    .max_h(relative(0.96))
                    .flex()
                    .flex_col()
                    .gap(rems(7.5 / 16.0))
                    .rounded_lg()
                    .border_1()
                    .border_color(border)
                    .bg(cx.theme().background)
                    .px_4()
                    .pt_3p5()
                    .pb_4()
                    .child(
                        div()
                            .text_size(rems(18.0 / 16.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(self.t("Edit song metadata")),
                    )
                    .child(field(self.t("Song title"), &editor.title, "edit-title"))
                    .child(
                        div()
                            .flex()
                            .gap_3()
                            .child(div().flex_1().child(field(
                                self.t("Artist"),
                                &editor.artist,
                                "edit-artist",
                            )))
                            .child(div().flex_1().child(field(
                                self.t("Album"),
                                &editor.album,
                                "edit-album",
                            ))),
                    )
                    .child(
                        div()
                            .h(rems(200.0 / 16.0))
                            .flex()
                            .gap_2p5()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .rounded_lg()
                                    .border_1()
                                    .border_color(border)
                                    .bg(cx.theme().sidebar)
                                    .pt_2()
                                    .pb_2p5()
                                    .pl_2()
                                    .pr_2p5()
                                    .child(
                                        div()
                                            .text_size(rems(14.0 / 16.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child(self.t("Album cover")),
                                    )
                                    .child(
                                        div()
                                            .h(rems(100.0 / 16.0))
                                            .child(cover.size(rems(100.0 / 16.0))),
                                    )
                                    .child(
                                        Button::new("edit-cover")
                                            .accessibility_id("edit-cover")
                                            .label(self.t("Select cover image"))
                                            .small()
                                            .h_8()
                                            .w_full()
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.choose_edit_cover(window, cx);
                                            })),
                                    )
                                    .child(
                                        div()
                                            .truncate()
                                            .text_size(rems(11.0 / 16.0))
                                            .text_color(muted)
                                            .child(if editor.cover_path.is_some() {
                                                editor.cover_name.clone()
                                            } else {
                                                self.t("Existing cover will be kept")
                                            }),
                                    ),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .rounded_lg()
                                    .border_1()
                                    .border_color(border)
                                    .bg(cx.theme().sidebar)
                                    .px_2p5()
                                    .pt_2()
                                    .pb_2p5()
                                    .child(
                                        div()
                                            .text_size(rems(14.0 / 16.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child(self.t("Lyrics")),
                                    )
                                    .child(lyrics)
                                    .child(
                                        Button::new("edit-lyrics")
                                            .accessibility_id("edit-lyrics")
                                            .label(self.t("Select LRC file"))
                                            .small()
                                            .h_8()
                                            .w_full()
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.choose_edit_lyrics(window, cx);
                                            })),
                                    )
                                    .child(
                                        div()
                                            .truncate()
                                            .text_size(rems(11.0 / 16.0))
                                            .text_color(muted)
                                            .child(if editor.lyrics_path.is_some() {
                                                editor.lyrics_name.clone()
                                            } else {
                                                self.t("Existing lyrics will be kept")
                                            }),
                                    ),
                            ),
                    )
                    .when_some(editor.error.clone(), |panel, error| {
                        panel.child(
                            div().text_size(rems(11.0 / 16.0)).text_color(danger).child(error),
                        )
                    })
                    .child(div().flex_1())
                    .child(div().h(px(1.)).bg(border))
                    .child(
                        div()
                            .flex()
                            .justify_end()
                            .gap_2()
                            .child(
                                Button::new("edit-cancel")
                                    .accessibility_id("edit-cancel")
                                    .label(self.t("Cancel"))
                                    .small()
                                    .h_8()
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.editor = None;
                                        window.focus(&this.focus, cx);
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("edit-save")
                                    .accessibility_id("edit-save")
                                    .label(if editor.saving {
                                        self.t("Saving…")
                                    } else {
                                        self.t("Save")
                                    })
                                    .primary()
                                    .small()
                                    .h_8()
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.save_edit(window, cx);
                                    })),
                            ),
                    ),
            )
    }
    fn render_delete_dialog(&self, cx: &mut Context<Self>) -> Div {
        let Some(song) = self.delete_target.as_ref() else {
            return div();
        };
        let border = cx.theme().border;
        let muted = cx.theme().muted_foreground;
        let foreground = cx.theme().foreground;
        div()
            .absolute()
            .inset_0()
            .occlude()
            .flex()
            .items_center()
            .justify_center()
            .p_5()
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                if event.keystroke.key == "escape" {
                    this.delete_target = None;
                    window.focus(&this.focus, cx);
                    cx.notify();
                    cx.stop_propagation();
                }
            }))
            .child(
                div()
                    .id("delete-song-dialog")
                    .test_support()
                    .w(rems(23.125))
                    .max_w(relative(1.0))
                    .flex()
                    .flex_col()
                    .gap(rems(11.0 / 16.0))
                    .rounded_lg()
                    .border_1()
                    .border_color(border)
                    .bg(cx.theme().background)
                    .p_5()
                    .child(
                        div()
                            .text_size(rems(17.0 / 16.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(self.t("Delete this song?")),
                    )
                    .child(
                        div()
                            .text_size(rems(13.0 / 16.0))
                            .text_color(foreground)
                            .child(song.title.clone()),
                    )
                    .child(
                        div()
                            .text_size(rems(11.0 / 16.0))
                            .text_color(muted)
                            .child(self.t("The audio file will be removed from your device.")),
                    )
                    .child(
                        div()
                            .flex()
                            .justify_end()
                            .gap_2()
                            .child(
                                Button::new("delete-cancel")
                                    .accessibility_id("delete-cancel")
                                    .label(self.t("Cancel"))
                                    .small()
                                    .h_7()
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.delete_target = None;
                                        window.focus(&this.focus, cx);
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("delete-confirm")
                                    .accessibility_id("delete-confirm")
                                    .label(self.t("Delete song"))
                                    .danger()
                                    .small()
                                    .h_7()
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.confirm_delete(window, cx);
                                    })),
                            ),
                    ),
            )
    }
    #[cfg(windows)]
    fn render_updates_card(&self, cx: &mut Context<Self>) -> Div {
        let muted = cx.theme().muted_foreground;
        let border = cx.theme().border;
        let panel = cx.theme().sidebar;
        let available_version = self.update_available.as_ref().map(|info| info.version.clone());
        let status = match self.update_state {
            UpdateState::Checking => self.t("Checking for updates..."),
            UpdateState::UpToDate => self.t("You're up to date."),
            UpdateState::Available => self
                .t("Version {} is available for download.")
                .replace("{}", available_version.as_deref().unwrap_or_default()),
            UpdateState::Downloading => self.t("Downloading update..."),
            UpdateState::Downloaded => self.t("Update downloaded and ready to install."),
            UpdateState::Failed => self.t("Update check failed."),
            UpdateState::Idle => self.t("Check for the latest version of Zeedle."),
        };
        let mut card = div()
            .flex()
            .flex_col()
            .gap_2p5()
            .w_full()
            .p_4()
            .rounded_lg()
            .border_1()
            .border_color(border)
            .bg(panel)
            .child(
                div()
                    .text_size(rems(12.0 / 16.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(muted)
                    .child(self.t("Updates")),
            )
            .child(div().h(px(1.)).bg(border))
            .child(
                div().text_size(rems(13.0 / 16.0)).text_color(muted).text_center().child(status),
            );
        if self.update_state == UpdateState::Failed && !self.update_error.is_empty() {
            card = card.child(
                div()
                    .text_size(rems(12.0 / 16.0))
                    .text_color(muted)
                    .text_center()
                    .child(self.update_error.clone()),
            );
        }
        if self.update_state == UpdateState::Downloading {
            card = card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1p5()
                    .child(
                        gpui_kit::component::progress::Progress::new("update-progress")
                            .value(self.update_progress)
                            .w_full(),
                    )
                    .child(
                        div()
                            .text_size(rems(12.0 / 16.0))
                            .text_color(muted)
                            .text_center()
                            .child(self.update_progress_text.clone()),
                    ),
            );
        }
        let mut primary_row = div().flex().justify_center().gap_2();
        let mut has_primary = false;
        if self.update_state == UpdateState::Available {
            has_primary = true;
            primary_row = primary_row.child(
                Button::new("update-download")
                    .label(self.t("Download update"))
                    .w(px(190.))
                    .h_8()
                    .primary()
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.start_update_download(window, cx);
                    })),
            );
            if let Some(info) = &self.update_available {
                let url = info.html_url.clone();
                primary_row = primary_row.child(
                    Button::new("update-release-notes")
                        .label(self.t("Release notes"))
                        .w(px(190.))
                        .h_8()
                        .on_click(cx.listener(move |_this, _, _window, cx| {
                            cx.open_url(&url);
                        })),
                );
            }
        }
        if self.update_state == UpdateState::Downloaded {
            has_primary = true;
            primary_row = primary_row.child(
                Button::new("update-install")
                    .label(self.t("Install update"))
                    .w(px(190.))
                    .h_8()
                    .primary()
                    .on_click(cx.listener(|this, _, _window, cx| {
                        this.install_available_update(cx);
                    })),
            );
        }
        if has_primary {
            card = card.child(primary_row);
        }
        let mut secondary_row = div().flex().justify_center().gap_2();
        let mut has_secondary = false;
        if !matches!(self.update_state, UpdateState::Checking | UpdateState::Downloading) {
            has_secondary = true;
            secondary_row = secondary_row.child(
                Button::new("update-check")
                    .label(self.t("Check for updates"))
                    .w(px(190.))
                    .h_8()
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.start_update_check(window, cx, true);
                    })),
            );
        }
        if self.update_state == UpdateState::Available {
            has_secondary = true;
            secondary_row = secondary_row.child(
                Button::new("update-skip")
                    .label(self.t("Skip this version"))
                    .w(px(190.))
                    .h_8()
                    .on_click(cx.listener(|this, _, _window, cx| {
                        this.skip_available_update();
                        cx.notify();
                    })),
            );
        }
        if has_secondary {
            card = card.child(secondary_row);
        }
        card.child(
            div().flex().justify_center().child(
                Checkbox::new("update-auto-check")
                    .label(self.t("Automatically check for updates"))
                    .checked(self.check_for_updates)
                    .on_change(cx.listener(|this, checked, window, cx| {
                        this.set_check_for_updates(*checked, window, cx);
                    })),
            ),
        )
    }
    fn render_about(&self, cx: &mut Context<Self>) -> Div {
        let primary = cx.theme().primary;
        let ring = cx.theme().ring;
        let muted = cx.theme().muted_foreground;
        let link = |id: &'static str, label: &'static str, href: &'static str, text: String| {
            Link::new(id)
                .href(href)
                .accessibility_label(label)
                .open_with(|url, _, _, cx| cx.open_url(url))
                .text_color(primary)
                .text_decoration_1()
                .focus_visible(move |style| style.border_1().border_color(ring))
                .child(text)
        };
        let tagline = self.t("Music at the speed of a blink, designed for pure simplicity");
        let built_by = self.t("Built by");
        let and = self.t("and");
        let author = self.t("Author:");
        let version = self.t("Version {}").replace("{}", env!("CARGO_PKG_VERSION"));
        let github = self.t("Github");
        let border = cx.theme().border;
        let panel = cx.theme().sidebar;
        let project_author = env!("CARGO_PKG_AUTHORS");
        let project_repository = env!("CARGO_PKG_REPOSITORY");
        let identity = div()
            .flex()
            .flex_col()
            .w_full()
            .items_center()
            .gap_2()
            .p_4()
            .rounded_lg()
            .border_1()
            .border_color(border)
            .bg(panel)
            .child(img("cover.png").size(rems(64.0 / 16.0)))
            .child(
                div()
                    .text_size(rems(20.0 / 16.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_center()
                    .child("Zeedle GPUI"),
            )
            .child(
                div().text_size(rems(13.0 / 16.0)).text_color(muted).text_center().child(version),
            )
            .child(
                div().text_size(rems(13.0 / 16.0)).text_color(muted).text_center().child(tagline),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_center()
                    .gap_1()
                    .child(div().text_size(rems(14.0 / 16.0)).child(built_by))
                    .child(link(
                        "about-rodio-link",
                        "Rodio",
                        "https://github.com/RustAudio/rodio",
                        "Rodio".into(),
                    ))
                    .child(div().text_size(rems(14.0 / 16.0)).child(and))
                    .child(div().id("about-gpui-kit-link").test_support().child(link(
                        "about-gpui-kit",
                        "GPUI Kit",
                        "https://gpui-kit.com",
                        "GPUI Kit".into(),
                    ))),
            )
            .child(
                div()
                    .text_size(rems(14.0 / 16.0))
                    .text_center()
                    .child(format!("{author} {project_author}")),
            )
            .child(div().id("about-project").test_support().child(link(
                "about-project-link",
                "Github",
                project_repository,
                github,
            )));
        let column = div()
            .flex()
            .flex_col()
            .w_full()
            .max_w(rems(440.0 / 16.0))
            .items_center()
            .gap_2p5()
            .child(identity);
        #[cfg(windows)]
        let column = column.child(self.render_updates_card(cx));
        #[cfg(not(windows))]
        let column = column;
        div().flex().flex_col().flex_1().min_h_0().child(
            div()
                .id("about-scroll")
                .test_support()
                .track_scroll(&self.about_scroll)
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .items_center()
                .overflow_y_scroll()
                .px_6()
                .py_6()
                .child(column),
        )
    }
    fn render_lyrics(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let foreground = cx.theme().foreground;
        let primary = cx.theme().primary;
        let song_hover = cx.theme().list_hover;
        let active = lyrics::active_index(&self.lyrics, self.position_seconds);
        let has_lyrics = !self.lyrics.is_empty();
        let artwork_column_fraction = if has_lyrics {
            0.30
        } else {
            1.0
        };
        // Fixed-size artwork in all GUIs (no scaling with the window).
        let artwork_size = 188.0;
        let (artist, title) = self.current_song().map_or_else(
            || (self.t("Unknown"), self.t("No song")),
            |song| (song.artist.clone(), song.title.clone()),
        );
        let artist_label = self.t("Artist:");
        let title_label = self.t("Title:");
        let artwork_source = match self.cover.clone() {
            Some(cover) => img(cover),
            None => img("cover.png"),
        };
        let label = |text: String| {
            div()
                .w_full()
                .truncate()
                .text_center()
                .text_size(rems(14.0 / 16.0))
                .child(text.replace(['\r', '\n'], " "))
        };
        let artwork = div()
            .id("lyrics-artwork")
            .test_support()
            .w(relative(artwork_column_fraction))
            .h_full()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap_1()
            .px_4()
            .child(
                div()
                    .id("lyrics-album-art")
                    .test_support()
                    .w(px(artwork_size))
                    .h(px(artwork_size))
                    .rounded_lg()
                    .overflow_hidden()
                    .shadow_sm()
                    .child(artwork_source.size_full()),
            )
            .child(
                div()
                    .id("lyrics-track-meta")
                    .test_support()
                    .w_full()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .w_full()
                            .h(rems(25.0 / 16.0))
                            .flex()
                            .flex_col()
                            .items_center()
                            .justify_end()
                            .child(label(format!("{artist_label} {artist}"))),
                    )
                    .child(
                        div()
                            .w_full()
                            .h(rems(25.0 / 16.0))
                            .flex()
                            .flex_col()
                            .items_center()
                            .justify_end()
                            .child(label(format!("{title_label} {title}"))),
                    ),
            );
        let mut content = div().flex().flex_1().min_h_0().child(artwork);
        if !has_lyrics {
            self.reset_lyrics_scroll();
            return content;
        }
        self.auto_scroll_lyrics(active);
        let lyrics_scroll = self.lyrics_scroll.clone();
        let mut list = div()
            .id("lyrics-list")
            .test_support()
            .w_full()
            .h_full()
            .overflow_y_scroll()
            .track_scroll(&self.lyrics_scroll)
            .on_scroll(cx.listener(move |this, _, _, cx| {
                this.observe_lyrics_scroll(lyrics_scroll.offset().y.as_f32());
                cx.notify();
            }))
            .px_3()
            .pt_1()
            .pb_3();
        for (index, line) in self.lyrics.iter().enumerate() {
            let is_active = active == Some(index);
            let seek_time = line.time;
            let mut text = div()
                .w_full()
                .truncate()
                .text_center()
                .text_size(rems(
                    (if is_active {
                        20.0
                    } else {
                        17.0
                    }) / 16.0,
                ))
                .text_color(if is_active {
                    primary
                } else {
                    foreground
                })
                .child(line.text.clone());
            if is_active {
                text = text.font_weight(FontWeight::SEMIBOLD);
            }
            list = list.child(
                div()
                    .id(SharedString::from(format!("lyric:{}", line.id)))
                    .test_support()
                    .h(rems(40.0 / 16.0))
                    .flex_shrink_0()
                    .w_full()
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded(px(5.))
                    .hover(move |style| style.bg(song_hover))
                    .on_click(cx.listener(move |this, event: &ClickEvent, window, cx| {
                        if event.click_count() == 1 {
                            this.seeking = false;
                            this.seek_to(seek_time, window, cx);
                        }
                    }))
                    .child(text),
            );
        }
        let scrollbar = Scrollbar::new(&self.lyrics_scroll)
            .id("lyrics-scrollbar-track")
            .axis(ScrollbarAxis::Vertical)
            .viewport_from_layout();
        content = content.child(div().relative().w(relative(0.70)).h_full().child(list).child(
            div().id("lyrics-scrollbar").test_support().absolute().inset_0().child(scrollbar),
        ));
        content
    }
    fn render_player(&self, cx: &mut Context<Self>) -> Div {
        let muted = cx.theme().muted_foreground;
        let primary = cx.theme().primary;
        let hover = cx.theme().accent;
        let track = cx.theme().progress_bar;
        let foreground = cx.theme().foreground;
        let page = cx.theme().background;
        let thumb_border = theme::track_thumb_border(cx.theme().mode.is_dark());
        let transparent = cx.theme().transparent;
        let progress = if self.duration_seconds > 0.0 {
            (self.position_seconds / self.duration_seconds).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let volume = self.volume.clamp(0.0, 1.0);
        let elapsed_label = format!(
            "{:02}:{:02}",
            (self.position_seconds.max(0.0) as u32) / 60,
            (self.position_seconds.max(0.0) as u32) % 60
        );
        let time_label = format!(
            "{elapsed_label} / {:02}:{:02}",
            (self.duration_seconds.max(0.0) as u32) / 60,
            (self.duration_seconds.max(0.0) as u32) % 60
        );
        let metadata = self.current_song().map_or_else(
            || self.t("No song selected"),
            |song| format!("{} - {}", song.title, song.artist),
        );
        let artwork = match self.cover.clone() {
            Some(cover) => img(cover),
            None => img("cover.png"),
        };
        let repeat_active = self.play_mode != config::PlayMode::Random;
        let repeat_icon = if self.play_mode == config::PlayMode::Recursive {
            SharedIcon::Repeat2
        } else {
            SharedIcon::Repeat
        };
        let shuffle_active = self.play_mode == config::PlayMode::Random;
        let play_icon = if self.paused {
            SharedIcon::Play
        } else {
            SharedIcon::Pause
        };
        let play_label = if self.paused {
            self.t("Play")
        } else {
            self.t("Pause")
        };
        let volume_icon = if self.volume_hovered || self.volume_dragging {
            primary
        } else {
            muted
        };

        div()
            .h(rems(72.0 / 16.0))
            .min_h(rems(72.0 / 16.0))
            .flex_shrink_0()
            .flex()
            .flex_col()
            .relative()
            .bg(cx.theme().background)
            .when(self.show_spectrum, |player| player.child(self.render_spectrum(cx)))
            .child(
                div()
                    .id("progress-seek")
                    .test_support()
                    .role(Role::Button)
                    .aria_label(self.t("Playback progress"))
                    .relative()
                    .mx_2p5()
                    .h_1()
                    .rounded_full()
                    .bg(track)
                    .child(
                        div()
                            .id("progress-fill")
                            .test_support()
                            .absolute()
                            .left_0()
                            .top(px(0.5))
                            .w(relative(progress))
                            .h(px(3.))
                            .rounded_full()
                            .bg(primary),
                    )
                    .child(
                        div()
                            .id("progress-thumb")
                            .test_support()
                            .absolute()
                            .top(px(-8.))
                            .left(relative(progress))
                            .ml(px(-8.))
                            .size_5()
                            .rounded_full()
                            .bg(thumb_border)
                            .child(
                                div()
                                    .id("progress-thumb-indicator")
                                    .test_support()
                                    .absolute()
                                    .inset_0()
                                    .rounded_full()
                                    .bg(primary)
                                    .border_3()
                                    .border_color(thumb_border),
                            )
                            .child(
                                div()
                                    .id("progress-thumb-time")
                                    .test_support()
                                    .absolute()
                                    .left(px(-14.))
                                    .top(px(-28.))
                                    .w(px(48.))
                                    .py(px(2.))
                                    .rounded_md()
                                    .bg(cx.theme().popover)
                                    .text_size(rems(12.0 / 16.0))
                                    .text_color(cx.theme().popover_foreground)
                                    .text_center()
                                    .shadow_sm()
                                    .opacity(if self.seeking {
                                        1.0
                                    } else {
                                        0.0
                                    })
                                    .child(elapsed_label.clone()),
                            ),
                    )
                    .when(self.editor.is_none() && self.delete_target.is_none(), |track| {
                        track.child(
                            div()
                                .id("progress-seek-slider")
                                .test_support()
                                .absolute()
                                .left_0()
                                .top(px(-10.))
                                .w_full()
                                .h_6()
                                .child(
                                    Slider::new(&self.progress_slider)
                                        .horizontal()
                                        .tab_stop(false)
                                        .accessibility_id("player.progress")
                                        .accessibility_label(self.t("Playback progress"))
                                        .w_full()
                                        .h_full()
                                        .opacity(0.0)
                                        .bg(transparent)
                                        .text_color(transparent),
                                ),
                        )
                    }),
            )
            .child(
                div()
                    .h(rems(68.0 / 16.0))
                    .flex()
                    .items_center()
                    .child(
                        div()
                            .id("player-metadata")
                            .test_support()
                            .w(relative(0.35))
                            .flex()
                            .items_center()
                            .gap(rems(3.0 / 16.0))
                            .on_click(cx.listener(|this, event: &ClickEvent, window, cx| {
                                if event.click_count() == 2 {
                                    this.navigate_to_page(Page::Lyrics, window, cx);
                                }
                            }))
                            .child(
                                div().w(relative(0.20)).flex().items_center().child(
                                    // Left edge aligned with the progress
                                    // track's mx_2p5 (10px) inset.
                                    div()
                                        .ml(px(10.))
                                        .size_10()
                                        .rounded(px(4.))
                                        .overflow_hidden()
                                        .child(artwork.size_10()),
                                ),
                            )
                            .child(
                                div().w(relative(0.80)).min_w_0().child(
                                    div()
                                        .w_full()
                                        .truncate()
                                        .text_center()
                                        .text_size(rems(14.0 / 16.0))
                                        .text_color(foreground)
                                        .child(metadata),
                                ),
                            ),
                    )
                    .child(div().w(relative(0.06)).flex().items_center().justify_center().child(
                        Self::mode_button(
                            "control-repeat",
                            repeat_icon,
                            self.t("Repeat current track"),
                            if repeat_active {
                                primary
                            } else {
                                muted
                            },
                            cx,
                            |this, _, _, cx| {
                                this.play_mode = if this.play_mode == config::PlayMode::InOrder {
                                    config::PlayMode::Recursive
                                } else {
                                    config::PlayMode::InOrder
                                };
                                this.persist_config();
                                cx.notify();
                            },
                        ),
                    ))
                    .child(div().w(relative(0.06)).flex().items_center().justify_center().child(
                        Self::transport_button(
                            "control-previous",
                            SharedIcon::SkipBack,
                            self.t("Previous track"),
                            TransportStyle {
                                color: muted,
                                hover,
                                icon_size: 26.0,
                                radius: 8.0,
                            },
                            cx,
                            |this, _, window, cx| this.play_previous(window, cx),
                        ),
                    ))
                    .child(div().w(relative(0.06)).flex().items_center().justify_center().child(
                        Self::transport_button(
                            "control-play-pause",
                            play_icon,
                            play_label,
                            TransportStyle {
                                color: primary,
                                hover,
                                icon_size: 26.0,
                                radius: 9.0,
                            },
                            cx,
                            |this, _, window, cx| this.toggle_play(window, cx),
                        ),
                    ))
                    .child(div().w(relative(0.06)).flex().items_center().justify_center().child(
                        Self::transport_button(
                            "control-next",
                            SharedIcon::SkipForward,
                            self.t("Next track"),
                            TransportStyle {
                                color: muted,
                                hover,
                                icon_size: 26.0,
                                radius: 8.0,
                            },
                            cx,
                            |this, _, window, cx| this.play_next(window, cx),
                        ),
                    ))
                    .child(div().w(relative(0.06)).flex().items_center().justify_center().child(
                        Self::mode_button(
                            "control-shuffle",
                            SharedIcon::Shuffle,
                            self.t("Shuffle"),
                            if shuffle_active {
                                primary
                            } else {
                                muted
                            },
                            cx,
                            |this, _, _, cx| {
                                this.play_mode = config::PlayMode::Random;
                                this.persist_config();
                                cx.notify();
                            },
                        ),
                    ))
                    .child(
                        div()
                            .id("player-time")
                            .test_support()
                            .w(relative(0.25))
                            .flex()
                            .items_center()
                            .justify_center()
                            .on_click(cx.listener(|this, event: &ClickEvent, window, cx| {
                                if event.click_count() == 2 {
                                    this.navigate_to_page(Page::Lyrics, window, cx);
                                }
                            }))
                            .child(
                                div()
                                    .text_size(rems(14.0 / 16.0))
                                    .text_color(foreground)
                                    .child(time_label),
                            ),
                    )
                    .child(
                        div()
                            .id("volume-control")
                            .test_support()
                            .w(relative(0.10))
                            .h_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.volume_dragging = true;
                                    cx.notify();
                                }),
                            )
                            .on_mouse_up(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    if this.volume_dragging {
                                        this.volume_dragging = false;
                                        cx.notify();
                                    }
                                }),
                            )
                            .on_hover(cx.listener(|this, hovered, _, cx| {
                                if this.volume_hovered != *hovered {
                                    this.volume_hovered = *hovered;
                                    cx.notify();
                                }
                            }))
                            .child(
                                div()
                                    .relative()
                                    .w(rems(90.0 / 16.0))
                                    .h_full()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .when(self.volume_hovered || self.volume_dragging, |cluster| {
                                        cluster.child(
                                            div()
                                                .id("volume-track")
                                                .test_support()
                                                .absolute()
                                                .right(px(2.))
                                                .top(px(14.))
                                                .h_10()
                                                .w_5()
                                                .child(
                                                    div()
                                                        .absolute()
                                                        .left(px(8.))
                                                        .top_0()
                                                        .bottom_0()
                                                        .w_1()
                                                        .rounded_full()
                                                        .bg(track),
                                                )
                                                .child(
                                                    div()
                                                        .id("volume-fill")
                                                        .test_support()
                                                        .absolute()
                                                        .left(px(8.))
                                                        .bottom_0()
                                                        .w_1()
                                                        .h(relative(volume))
                                                        .rounded_full()
                                                        .bg(primary),
                                                )
                                                .child(
                                                    div()
                                                        .id("volume-thumb")
                                                        .test_support()
                                                        .absolute()
                                                        .left(px(5.))
                                                        .bottom(relative(volume))
                                                        .mb(px(-5.))
                                                        .size_2p5()
                                                        .rounded_full()
                                                        .bg(page)
                                                        .child(
                                                            div()
                                                                .id("volume-thumb-indicator")
                                                                .test_support()
                                                                .absolute()
                                                                .inset_0()
                                                                .rounded_full()
                                                                .bg(primary)
                                                                .border_1()
                                                                .border_color(page),
                                                        ),
                                                )
                                                .child(
                                                    div()
                                                        .id("volume-seek-slider")
                                                        .test_support()
                                                        .absolute()
                                                        .right_0()
                                                        .top_0()
                                                        .h_10()
                                                        .w_5()
                                                        .child(
                                                            Slider::new(&self.volume_slider)
                                                                .vertical()
                                                                .accessibility_id("player.volume")
                                                                .accessibility_label(
                                                                    self.t("Volume"),
                                                                )
                                                                .h_full()
                                                                .w_full()
                                                                .opacity(0.0)
                                                                .bg(transparent)
                                                                .text_color(transparent),
                                                        ),
                                                ),
                                        )
                                    })
                                    .child(
                                        div()
                                            .id("volume-icon")
                                            .test_support()
                                            .h(rems(30.0 / 16.0))
                                            .w_7()
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .child(
                                                SharedIcon::Volume2
                                                    .icon()
                                                    .size(rems(20.0 / 16.0))
                                                    .text_color(volume_icon),
                                            ),
                                    ),
                            ),
                    ),
            )
    }
    fn render_headers(&self, cx: &mut Context<Self>) -> Div {
        let mut headers = div().flex().h(rems(30.0 / 16.0));
        for (id, label_key, field) in [
            ("sort-title", "Title", SortField::Title),
            ("sort-artist", "Artist", SortField::Artist),
            ("sort-duration", "Duration", SortField::Duration),
        ] {
            let label = self.t(label_key);
            let selected = self.sort.field == field;
            let muted = cx.theme().muted_foreground;
            let hover = cx.theme().accent;
            let cell = div()
                .id(id)
                .test_support()
                .role(Role::Button)
                .aria_label(format!("Sort by {label}"))
                .w(relative(1.0 / 3.0))
                .h_full()
                .flex()
                .items_center()
                .when(!self.loading, |cell| cell.hover(move |style| style.bg(hover)))
                .when(self.loading, |cell| cell.opacity(0.55))
                .on_click(cx.listener(move |this, _, _, cx| {
                    if this.loading {
                        return;
                    }
                    this.sort.select(field);
                    this.persist_config();
                    cx.notify();
                }))
                .child(div().w(relative(0.4)).flex_shrink_0())
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(rems(5.0 / 16.0))
                        .child(
                            div()
                                .id(SharedString::from(format!("{id}-label")))
                                .test_support()
                                .text_size(rems(14.0 / 16.0))
                                .text_color(muted)
                                .child(label),
                        )
                        .when(selected, |row| {
                            row.child(
                                (if self.sort.ascending {
                                    SharedIcon::ArrowUp
                                } else {
                                    SharedIcon::ArrowDown
                                })
                                .icon()
                                .size(rems(12.0 / 16.0))
                                .text_color(muted),
                            )
                        }),
                );
            headers = headers.child(cell);
        }
        headers
    }
    fn render_spectrum(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let color = cx.theme().primary.opacity(0.30);
        let mut bars =
            div().id("spectrum-bars").test_support().h_full().w(relative(0.5)).flex().items_end();
        for (index, bar) in self.spectrum.iter().copied().take(48).enumerate() {
            let height = bar.clamp(0.0, 1.0) * 60.0;
            bars = bars.child(
                div()
                    .id(SharedString::from(format!("spectrum-bar:{index}")))
                    .flex_1()
                    .h(rems(height / 16.0))
                    // Square corners: per-bar rounding notches every step
                    // into a separate column (NSH's 1px radius is
                    // sub-visible at its rendering scale).
                    .bg(color),
            );
        }
        div()
            .id("spectrum-view")
            .test_support()
            .absolute()
            .left_0()
            .right_0()
            .bottom_0()
            .h(rems(60.0 / 16.0))
            .flex()
            .items_end()
            .justify_center()
            .child(bars)
    }
}

impl Render for AppView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let width = transition(
            "sidebar-width",
            if self.expanded {
                12.5_f32
            } else {
                3.375
            },
            Transition::new(Duration::from_millis(200)).easing(Easing::EaseOut),
            window,
            cx,
        );
        let muted = cx.theme().muted_foreground;
        let panel = cx.theme().sidebar;
        let background = cx.theme().background;
        let foreground = cx.theme().foreground;
        let sidebar_accent = cx.theme().accent;
        let sidebar_pressed = cx.theme().list_active;
        let sidebar_icon = cx.theme().muted_foreground;
        let sidebar = div()
            .flex()
            .flex_col()
            .h_full()
            .px_1p5()
            .pt(rems(9.0 / 16.0))
            .pb_2p5()
            .bg(panel)
            .w(rems(width))
            .child(
                div()
                    .id("sidebar-toggle")
                    .test_support()
                    .role(Role::Button)
                    .aria_label(if self.expanded {
                        "Collapse sidebar"
                    } else {
                        "Expand sidebar"
                    })
                    .h_9()
                    .mb_2p5()
                    .pl_3p5()
                    .pr_2p5()
                    .flex()
                    .items_center()
                    .justify_start()
                    .rounded_lg()
                    .hover(move |style| style.bg(sidebar_accent))
                    .active(move |style| style.bg(sidebar_pressed))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.expanded = !this.expanded;
                        this.persist_config();
                        cx.notify();
                    }))
                    .child(
                        div()
                            .id("sidebar-toggle-icon")
                            .test_support()
                            .w_5()
                            .flex_shrink_0()
                            .h(rems(18.0 / 16.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(
                                (if self.expanded {
                                    SharedIcon::PanelLeftClose
                                } else {
                                    SharedIcon::PanelLeftOpen
                                })
                                .icon()
                                .size(rems(18.0 / 16.0))
                                .text_color(sidebar_icon),
                            ),
                    ),
            )
            .child(div().h(rems(5.0 / 16.0)))
            .child(self.sidebar_item(
                "Gallery",
                self.t("Gallery"),
                SharedIcon::ListMusic,
                Page::Gallery,
                cx,
            ))
            .child(self.sidebar_item(
                "Search",
                self.t("Search"),
                SharedIcon::Search,
                Page::Search,
                cx,
            ))
            .child(self.sidebar_item(
                "Lyrics",
                self.t("Lyrics"),
                SharedIcon::Captions,
                Page::Lyrics,
                cx,
            ))
            .child(div().flex_1())
            .child(div().mx(px(1.)).mb_2().h(px(1.)).bg(cx.theme().border))
            .child(self.sidebar_item(
                "Settings",
                self.t("Settings"),
                SharedIcon::Settings,
                Page::Settings,
                cx,
            ))
            .child(self.sidebar_item(
                "About",
                self.t("About"),
                SharedIcon::CircleHelp,
                Page::About,
                cx,
            ));
        let headers = self.render_headers(cx);
        if !self.gallery_scroll_restored {
            self.restore_gallery_scroll();
        }
        if self.loading && self.page == Page::Gallery {
            window.request_animation_frame();
        }
        let order = self.rows.gallery(&self.songs, &self.sort);
        let gallery_rows = self.render_rows(order, true, window, cx);
        let matches = self.rows.search(&self.songs, self.search.read(cx).value().as_ref());
        let no_results = matches.is_empty();
        let result_count =
            self.t("{count} results found").replace("{count}", &matches.len().to_string());
        let search_rows = self.render_rows(matches, false, window, cx);
        let content = match self.page {
            Page::Gallery => div()
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .child(headers)
                .when(!self.loading && !self.songs.is_empty(), |d| d.child(gallery_rows))
                .when(self.loading || self.songs.is_empty(), |d| {
                    d.child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .items_center()
                            .justify_center()
                            .gap_2()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, window, cx| {
                                    window.focus(&this.focus, cx);
                                }),
                            )
                            .child(div().flex().items_center().justify_center().h(px(36.)).child(
                                if self.loading {
                                    let phase = self.scan_started.elapsed().as_secs_f32()
                                        * std::f32::consts::TAU
                                        / 1.2;
                                    SharedIcon::ListMusic
                                        .icon()
                                        .size(px(30.0 + 4.0 * phase.sin()))
                                        .text_color(muted)
                                } else {
                                    SharedIcon::Search
                                        .icon()
                                        .size(rems(24.0 / 16.0))
                                        .text_color(muted)
                                },
                            ))
                            .child(div().text_size(rems(13.0 / 16.0)).text_color(muted).child(
                                if self.loading {
                                    self.t("Reading your music library…")
                                } else {
                                    self.t("No songs found in this folder")
                                },
                            ))
                            .when(!self.loading, |d| {
                                d.child(div().text_size(rems(12.0 / 16.0)).text_color(muted).child(
                                    self.t("Choose a folder with MP3, FLAC, WAV or OGG files"),
                                ))
                            }),
                    )
                }),
            Page::Search => div()
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .child(
                    div().h_10().flex().items_center().px_3().child(
                        div()
                            .ml(rems(3.0 / 16.0))
                            .mr(rems(2.0 / 16.0))
                            .h_6()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .items_center()
                            .rounded(px(3.))
                            .border_b_2()
                            .border_color(cx.theme().primary)
                            .child(
                                Input::new(&self.search)
                                    .id("song-search")
                                    .accessibility_id("search.input")
                                    .small()
                                    .appearance(false)
                                    .cleanable(true),
                            ),
                    ),
                )
                .when(!self.search.read(cx).value().trim().is_empty(), |d| {
                    d.child(
                        div()
                            .id("result-count")
                            .role(Role::Status)
                            .test_support()
                            .aria_label(result_count.clone())
                            .h(rems(26.0 / 16.0))
                            .flex()
                            .items_center()
                            .px_3()
                            .text_size(rems(12.0 / 16.0))
                            .text_color(muted)
                            .child(result_count),
                    )
                    .when(!no_results, |d| d.child(search_rows))
                    .when(no_results, |d| {
                        d.child(
                            div()
                                .id("no-search-results")
                                .test_support()
                                .flex()
                                .flex_1()
                                .flex_col()
                                .items_center()
                                .justify_center()
                                .gap_2()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, _, window, cx| {
                                        window.focus(&this.focus, cx);
                                    }),
                                )
                                .child(
                                    SharedIcon::Search
                                        .icon()
                                        .size(rems(24.0 / 16.0))
                                        .text_color(muted),
                                )
                                .child(div().text_size(rems(13.0 / 16.0)).text_color(muted).child(
                                    if self.loading {
                                        self.t("Reading your music library…")
                                    } else {
                                        self.t("No songs found in this folder")
                                    },
                                ))
                                .child(div().text_size(rems(12.0 / 16.0)).text_color(muted).child(
                                    self.t("Choose a folder with MP3, FLAC, WAV or OGG files"),
                                )),
                        )
                    })
                })
                .when(self.search.read(cx).value().trim().is_empty(), |d| {
                    d.child(
                        div()
                            .id("search-blank")
                            .test_support()
                            .flex()
                            .flex_1()
                            .items_center()
                            .justify_center()
                            .flex_col()
                            .gap_2()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, window, cx| window.focus(&this.focus, cx)),
                            )
                            .child(
                                SharedIcon::Search.icon().size(rems(44.0 / 16.0)).text_color(muted),
                            )
                            .child(
                                div()
                                    .text_size(rems(14.0 / 16.0))
                                    .text_color(muted)
                                    .child(self.t("Type to search your music")),
                            ),
                    )
                }),
            Page::Lyrics => div().flex_1().min_h_0().child(
                div()
                    .id("lyrics-content")
                    .test_support()
                    .h_full()
                    .w_full()
                    .flex()
                    .flex_col()
                    .min_h_0()
                    .on_click(cx.listener(|this, event: &ClickEvent, window, cx| {
                        if event.click_count() == 2
                            && let Some(page) = this.page.on_content_double_click()
                        {
                            this.navigate_to_page(page, window, cx);
                        }
                    }))
                    .child(self.render_lyrics(window, cx)),
            ),
            Page::Settings => self.render_settings(cx),
            Page::About => self.render_about(cx),
        };
        let on_gallery = self.page == Page::Gallery;
        let playback_notice = self.playback_message.clone();
        let metadata_overlay = self.editor.as_ref().map(|_| self.render_metadata_editor(cx));
        let delete_overlay = self.delete_target.as_ref().map(|_| self.render_delete_dialog(cx));
        div()
            .track_focus(&self.focus)
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                if event.keystroke.key == "escape" {
                    if this.editor.is_some() {
                        this.editor = None;
                        window.focus(&this.focus, cx);
                        cx.notify();
                        cx.stop_propagation();
                        return;
                    }
                    if this.delete_target.is_some() {
                        this.delete_target = None;
                        window.focus(&this.focus, cx);
                        cx.notify();
                        cx.stop_propagation();
                        return;
                    }
                }
                let editing = this.is_editing_text(window, cx);
                if let Some(page) = Page::shortcut(&event.keystroke.key, editing) {
                    this.navigate_to_page(page, window, cx);
                    cx.stop_propagation();
                } else if !editing
                    && this.focus.is_focused(window)
                    && matches!(
                        event.keystroke.key.as_str(),
                        "space" | "left" | "right" | "up" | "down"
                    )
                {
                    match event.keystroke.key.as_str() {
                        "space" => this.toggle_play(window, cx),
                        "left" => this.seek_by(-15.0, window, cx),
                        "right" => this.seek_by(15.0, window, cx),
                        "up" => this.play_previous(window, cx),
                        "down" => this.play_next(window, cx),
                        _ => {}
                    }
                    cx.stop_propagation();
                }
            }))
            .relative()
            .size_full()
            .flex()
            .flex_col()
            .bg(panel)
            .text_color(foreground)
            .text_sm()
            .child(
                TitleBar::new()
                    .h_10()
                    .bg(panel)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1p5()
                            .pl_2p5()
                            .child(img("cover.png").size(rems(18.0 / 16.0)).rounded(px(4.)))
                            .child(
                                div()
                                    .text_size(rems(13.0 / 16.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child("Zeedle GPUI"),
                            ),
                    )
                    .child(
                        div()
                            .id("theme-toggle")
                            .test_support()
                            .role(Role::Button)
                            .aria_label(self.t("Toggle theme"))
                            .h_full()
                            .w(gpui_kit::component::TITLE_BAR_HEIGHT)
                            .flex()
                            .cursor_default()
                            .items_center()
                            .justify_center()
                            .text_color(cx.theme().foreground)
                            // `TitleBar` marks its content row as a native drag
                            // area. Consume the press before the title bar can
                            // start a window move, otherwise Windows handles the
                            // caption hit as HTCAPTION and never delivers on_click.
                            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                            .hover(|style| {
                                style
                                    .bg(cx.theme().secondary_hover)
                                    .text_color(cx.theme().secondary_foreground)
                            })
                            .active(|style| {
                                style
                                    .bg(cx.theme().secondary_active)
                                    .text_color(cx.theme().secondary_foreground)
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.follow_system = false;
                                let dark = !cx.theme().mode.is_dark();
                                theme::apply(dark, cx);
                                this.config.light_ui = !dark;
                                this.persist_config();
                                cx.notify();
                            }))
                            .child(
                                (if cx.theme().mode.is_dark() {
                                    SharedIcon::Moon
                                } else {
                                    SharedIcon::Sun
                                })
                                .icon()
                                .size(rems(18.0 / 16.0))
                                .text_color(cx.theme().secondary_foreground),
                            ),
                    ),
            )
            .child(
                div().flex().flex_1().min_h_0().child(sidebar).child(
                    div()
                        .id("content-pane")
                        .test_support()
                        .relative()
                        .flex()
                        .flex_col()
                        .flex_1()
                        .min_w_0()
                        .min_h_0()
                        .bg(panel)
                        .child(
                            div()
                                .relative()
                                .flex()
                                .flex_col()
                                .flex_1()
                                .min_h_0()
                                .bg(background)
                                .rounded_tl(rems(10.0 / 16.0))
                                .overflow_hidden()
                                .child(content)
                                .when(!on_gallery && self.show_spectrum, |surface| {
                                    surface.child(self.render_spectrum(cx))
                                }),
                        )
                        .when(on_gallery, |pane| pane.child(self.render_player(cx)))
                        .when_some(playback_notice, |pane, message| {
                            pane.child(
                                div()
                                    .id("playback-notice")
                                    .absolute()
                                    .right(rems(15.0 / 16.0))
                                    .bottom(if on_gallery {
                                        rems(82.0 / 16.0)
                                    } else {
                                        rems(12.0 / 16.0)
                                    })
                                    .w(relative(0.8))
                                    .max_w(rems(334.0 / 16.0))
                                    .rounded_md()
                                    .border_1()
                                    .border_color(cx.theme().border)
                                    .bg(cx.theme().popover)
                                    .px_3()
                                    .py_2()
                                    .text_size(rems(12.0 / 16.0))
                                    .text_color(cx.theme().popover_foreground)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.playback_message = None;
                                        cx.notify();
                                    }))
                                    .child(message),
                            )
                        }),
                ),
            )
            .when_some(metadata_overlay, gpui_kit::ParentElement::child)
            .when_some(delete_overlay, gpui_kit::ParentElement::child)
    }
}

#[cfg(feature = "offscreen")]
/// Decode the real audio around `position` and run the same FFT analysis as
/// live playback, so captured screenshots show the song's actual spectrum.
fn capture_spectrum(path: &std::path::Path, position: f32) -> Vec<f32> {
    use rodio::Source;

    let Ok(file) = std::fs::File::open(path) else {
        return default_spectrum();
    };
    let Ok(source) = rodio::Decoder::try_from(file) else {
        return default_spectrum();
    };
    let channels = source.channels().get() as usize;
    let sample_rate = source.sample_rate().get() as usize;
    // Analyse the two seconds ending at `position`, so the bars are the
    // spectrum at the shown progress, not two seconds past it.
    let start = (position - 2.0).max(0.0);
    let mut source = source.skip_duration(Duration::from_secs_f32(start));
    let mut analyzer = spectrum::SpectrumAnalyzer::new();
    let mut bars = default_spectrum();
    let mut left = Vec::with_capacity(FFT_SIZE);
    let mut right = Vec::with_capacity(FFT_SIZE);
    let mut frame_index = 0;
    let mut frames = 0;
    let target_frames = ((position - start) * sample_rate as f32) as usize;
    for sample in source.by_ref() {
        if frames >= target_frames {
            break;
        }
        if channels <= 1 {
            left.push(sample);
            right.push(sample);
        } else if frame_index == 0 {
            left.push(sample);
        } else if frame_index == 1 {
            right.push(sample);
        }
        frame_index += 1;
        if frame_index >= channels {
            frame_index = 0;
            frames += 1;
        }
        if left.len() >= FFT_SIZE && right.len() >= FFT_SIZE {
            bars = analyzer.analyze(&left, &right);
            left.clear();
            right.clear();
        }
    }
    bars
}

pub fn run() {
    zeedle_core::logger::init_default_logger(None);
    zeedle_core::set_app_identity("dev.zeedle.gpui");

    // Keep one running window per user session; a second launch exits at once.
    // The guard lives for the whole of main, so it is released on exit.
    let instance =
        single_instance::SingleInstance::new("Zeedle GPUI").expect("create single-instance guard");
    if !instance.is_single() {
        log::warn!("Zeedle GPUI is already running; exiting this instance");
        return;
    }

    application().with_assets(assets::AppAssets).run(|cx| {
        cx.set_app_identity("dev.zeedle.gpui", "Zeedle GPUI");
        init(cx);
        let startup_config = config::Config::load();
        #[cfg(feature = "offscreen")]
        let dark = std::env::var("ZEEDLE_THEME")
            .map_or(cx.theme().mode.is_dark(), |value| value == "dark");
        #[cfg(not(feature = "offscreen"))]
        let dark = if startup_config.follow_system_theme {
            gpui_kit::component::ThemeMode::from(cx.window_appearance()).is_dark()
        } else {
            !startup_config.light_ui
        };
        theme::apply(dark, cx);
        #[cfg(feature = "offscreen")]
        if std::env::var("ZEEDLE_SCROLLBAR").as_deref() == Ok("always") {
            gpui_kit::component::Theme::set_scrollbar_mode(
                gpui_kit::component::scroll::ScrollbarMode::Always,
                cx,
            );
        }
        #[cfg(feature = "offscreen")]
        let capture = Some(std::env::var_os("ZEEDLE_CAPTURE").unwrap_or_else(|| {
            std::env::temp_dir()
                .join("zeedle-offscreen.png")
                .into_os_string()
        }));
        #[cfg(not(feature = "offscreen"))]
        let capture: Option<std::ffi::OsString> = None;
        #[cfg(feature = "offscreen")]
        let capture_page = std::env::var("ZEEDLE_PAGE")
            .ok()
            .and_then(|s| s.parse::<u8>().ok())
            .and_then(Page::from_function_key)
            .unwrap_or(Page::Gallery);
        #[cfg(feature = "offscreen")]
        let capture_fixture = std::env::var("ZEEDLE_FIXTURE").as_deref() == Ok("1");
        #[cfg(feature = "offscreen")]
        let capture_library = std::env::var("ZEEDLE_LIBRARY").as_deref() == Ok("1");
        #[cfg(not(feature = "offscreen"))]
        let capture_library = false;
        #[cfg(feature = "offscreen")]
        let capture_size = match std::env::var("ZEEDLE_SIZE").as_deref() {
            Ok("minimum") => size(px(850.), px(500.)),
            Ok("fullscreen") => size(px(1920.), px(1080.)),
            _ => size(px(900.), px(510.)),
        };
        #[cfg(not(feature = "offscreen"))]
        let capture_size = size(px(900.), px(510.));
        let hidden = std::env::var("ZEEDLE_HIDDEN").as_deref() == Ok("1");
        let preloaded_songs = if capture.is_some() && capture_library {
            let started_at = Instant::now();
            let directory = startup_config.song_dir.clone();
            log::info!(
                "scanning music directory before showing window: {}",
                directory.display()
            );
            let songs = library::scan(&directory);
            log::info!(
                "initial music scan completed in {} ms: {} songs",
                started_at.elapsed().as_millis(),
                songs.len()
            );
            Some(songs)
        } else {
            None
        };
        let opening = open_window(
            WindowOptions {
                app_id: Some("dev.zeedle.gpui".into()),
                icon: image::load_from_memory(zeedle_assets::COVER_PNG).ok().map(|image| image.into_rgba8().into()),
                show: capture.is_none() && !hidden,
                focus: capture.is_none() && !hidden,
                window_min_size: Some(size(px(850.), px(500.))),
                window_bounds: Some(WindowBounds::Windowed(Bounds::centered(
                    None,
                    capture_size,
                    cx,
                ))),
                ..TitleBar::window_options()
            },
            cx,
            move |window, cx| {
                cx.new(|cx| {
                    let view = AppView::from_config(window, cx, startup_config, preloaded_songs);
                    #[cfg(feature = "offscreen")]
                    if let Ok(query) = std::env::var("ZEEDLE_QUERY") {
                        view.search
                            .update(cx, |input, cx| input.set_value(query, window, cx));
                    }
                    #[cfg(feature = "offscreen")]
                    #[allow(unused_mut)]
                    let capture_seek = std::env::var("ZEEDLE_SEEK").as_deref() == Ok("1");
                    #[cfg(feature = "offscreen")]
                    let capture_long = std::env::var("ZEEDLE_LONG").as_deref() == Ok("1");
                    #[cfg(feature = "offscreen")]
                    let mut view = {
                        let mut view = view;
                        view.page = capture_page;
                        view.expanded = std::env::var("ZEEDLE_EXPANDED").as_deref() == Ok("1");
                        view.follow_system =
                            std::env::var("ZEEDLE_FOLLOW_SYSTEM").as_deref() == Ok("1");
                        view.play_mode = config::PlayMode::InOrder;
                        view.volume = 1.0;
                        view.show_spectrum = std::env::var("ZEEDLE_SPECTRUM")
                            .map_or(true, |value| value != "0");
                        view.sort = Sort::default();
                        if capture_fixture {
                            view.songs = vec![
                                Song {
                                    id: "preview-1".into(),
                                    title: "[Preview] Moonlight".into(),
                                    artist: "Example Artist".into(),
                                    seconds: 205,
                                    duration_secs: 205.0,
                                    path: PathBuf::from("preview-1"),
                                },
                                Song {
                                    id: "preview-2".into(),
                                    title: "[Preview] Morning".into(),
                                    artist: "Example Artist".into(),
                                    seconds: 182,
                                    duration_secs: 182.0,
                                    path: PathBuf::from("preview-2"),
                                },
                                Song {
                                    id: "preview-3".into(),
                                    title: "[Preview] Ocean".into(),
                                    artist: "Example Band".into(),
                                    seconds: 240,
                                    duration_secs: 240.0,
                                    path: PathBuf::from("preview-3"),
                                },
                            ];
                            let lines = [
                                (0.0, "When the night is falling"),
                                (2.0, "And the city lights are calling"),
                                (4.0, "We follow the sound"),
                                (7.0, "Across the sleeping town"),
                                (10.0, "Into the morning blue"),
                                (13.0, "Every shadow fades away"),
                                (16.0, "We are dancing in the rain"),
                                (19.0, "Hold the moment, let it stay"),
                                (22.0, "Nothing here will be the same"),
                                (25.0, "When the night is falling"),
                            ];
                            view.lyrics = (0..36)
                                .map(|index| LyricLine {
                                    id: format!("preview-{}", index + 1),
                                    time: index as f32 * 2.0,
                                    text: lines[index % lines.len()].1.into(),
                                })
                                .collect();
                            view.current_path = Some(PathBuf::from("preview-1"));
                            view.duration_seconds = 205.0;
                            view.position_seconds = if capture_seek { 76.0 } else { 16.0 };
                            view.paused = false;
                            view.seeking = capture_seek;
                            view.spectrum = (0..48)
                                .map(|index| {
                                    let phase = index as f32 * 0.47;
                                    (0.16
                                        + phase.sin().abs() * 0.44
                                        + (phase * 2.7).cos().abs() * 0.16)
                                        .clamp(0.05, 1.0)
                                })
                                .collect();
                        } else if capture_library {
                            if let Ok(position) = std::env::var("ZEEDLE_POSITION")
                                && let Ok(position) = position.parse::<f32>()
                            {
                                view.position_seconds =
                                    position.clamp(0.0, view.duration_seconds);
                            }
                            view.paused = false;
                            view.seeking = false;
                            let position = view.position_seconds;
                            view.spectrum = view
                                .current_path
                                .as_deref().map_or_else(default_spectrum, |path| capture_spectrum(path, position));
                            if view.page == Page::Settings {
                                // Match the reference capture: the settings
                                // screen is shown without an active spectrum.
                                view.spectrum = vec![0.0; 48];
                            }
                            view.sync_progress_slider(window, cx);
                        } else {
                            view.songs.clear();
                            view.lyrics.clear();
                            view.current_path = None;
                            view.duration_seconds = 0.0;
                            view.position_seconds = 0.0;
                            view.paused = true;
                            view.seeking = false;
                        }
                        view
                    };
                    #[cfg(feature = "offscreen")]
                    if capture_fixture
                        && capture_long
                        && let Some(song) = view.songs.first_mut()
                    {
                        song.title = "A Very Long Song Title That Should Truncate Across Every Compact Desktop Surface 超长歌曲标题".into();
                        song.artist = "The Extraordinarily Long Artist Name Featuring Several Collaborators 与多位合作艺术家".into();
                    }
                    #[cfg(feature = "offscreen")]
                    if capture_fixture
                        && let Ok(rows) = std::env::var("ZEEDLE_ROWS")
                        && let Ok(rows) = rows.parse::<usize>()
                    {
                        view.songs = (1..=rows)
                            .map(|index| Song {
                                id: format!("preview-{index}"),
                                title: format!("[Preview] Song {index:02}"),
                                artist: format!("Artist {}", (index - 1) % 4 + 1),
                                seconds: 150 + index as u32 * 3,
                                duration_secs: 150.0 + index as f32 * 3.0,
                                path: PathBuf::from(format!("preview-{index}")),
                            })
                            .collect();
                    }
                    #[cfg(feature = "offscreen")]
                    if capture_fixture
                        && capture_long
                        && let Some(line) = view.lyrics.first_mut()
                    {
                        line.text = "This is an exceptionally long lyric line that must remain on one 40px row and truncate instead of wrapping".into();
                    }
                    #[cfg(feature = "offscreen")]
                    if (capture_fixture || capture_library)
                        && let Ok(language) = std::env::var("ZEEDLE_LANG")
                    {
                        view.set_language(i18n::Language::from_config(&language), window, cx);
                    }
                    #[cfg(feature = "offscreen")]
                    if (capture_fixture || capture_library)
                        && std::env::var("ZEEDLE_EDITOR").as_deref() == Ok("1")
                        && let Some(song) = view
                            .current_song()
                            .cloned()
                            .or_else(|| view.songs.first().cloned())
                    {
                        view.begin_edit(song, window, cx);
                    }
                    #[cfg(feature = "offscreen")]
                    if (capture_fixture || capture_library)
                        && std::env::var("ZEEDLE_DELETE").as_deref() == Ok("1")
                    {
                        view.delete_target = view
                            .current_song()
                            .cloned()
                            .or_else(|| view.songs.first().cloned());
                    }
                    view
                })
            },
        );
        let opening_task: Task<gpui_kit::Result<()>> = cx.spawn(async move |cx| {
            let (handle, app_view) = opening.await?;
            cx.update(|cx| {
                #[cfg(feature = "offscreen")]
                if let Some(path) = capture {
                    cx.update_window(handle, |_, window, cx| {
                        window.refresh();
                        window.draw(cx).clear(cx);
                    })
                    .expect("prepare offscreen frame");
                    cx.spawn(async move |cx| {
                        cx.background_executor()
                            .timer(Duration::from_millis(500))
                            .await;
                        cx.update(|cx| {
                            if std::env::var("ZEEDLE_SETTINGS_BOTTOM").as_deref() == Ok("1") {
                                app_view.update(cx, |view, cx| {
                                    view.settings_scroll
                                        .set_offset(point(px(0.), px(-1000.)));
                                    cx.notify();
                                });
                            }
                            if std::env::var("ZEEDLE_GALLERY_SCROLL").as_deref() == Ok("1") {
                                let offset = std::env::var("ZEEDLE_GALLERY_OFFSET")
                                    .ok()
                                    .and_then(|value| value.parse::<f32>().ok())
                                    .unwrap_or(140.0);
                                app_view.update(cx, |view, cx| {
                                    view.gallery_scroll
                                        .0
                                        .borrow_mut()
                                        .base_handle
                                        .set_offset(point(px(0.), px(-offset)));
                                    cx.notify();
                                });
                            }
                            if std::env::var("ZEEDLE_LYRICS_SCROLL").as_deref() == Ok("1") {
                                let offset = std::env::var("ZEEDLE_LYRICS_OFFSET")
                                    .ok()
                                    .and_then(|value| value.parse::<f32>().ok())
                                    .unwrap_or(140.0);
                                app_view.update(cx, |view, cx| {
                                    view.lyrics_scroll_anchor = None;
                                    view.lyrics_scroll
                                        .set_offset(point(px(0.), px(-offset)));
                                    cx.notify();
                                });
                            }
                            cx.update_window(handle, |_, window, cx| {
                                #[cfg(feature = "offscreen")]
                                if let Ok(id) = std::env::var("ZEEDLE_HOVER") {
                                    window.hover(SharedString::from(id), cx);
                                }
                                #[cfg(feature = "offscreen")]
                                if let Ok(id) = std::env::var("ZEEDLE_PRESS") {
                                    let id = SharedString::from(id);
                                    let center = window.find(id.clone()).bounds().center();
                                    window.hover(id, cx);
                                    window.pointer_down(center, MouseButton::Left, cx);
                                }
                                #[cfg(feature = "offscreen")]
                                if let Ok(id) = std::env::var("ZEEDLE_DRAG") {
                                    let id = SharedString::from(id);
                                    let bounds = window.find(id.clone()).bounds();
                                    let from = point(
                                        bounds.origin.x + bounds.size.width - px(6.),
                                        bounds.origin.y + px(24.),
                                    );
                                    window.hover(id, cx);
                                    window.pointer_down(from, MouseButton::Left, cx);
                                    let distance = std::env::var("ZEEDLE_DRAG_DISTANCE")
                                        .ok()
                                        .and_then(|value| value.parse::<f32>().ok())
                                        .unwrap_or(144.0);
                                    for step in 1..=6 {
                                        let offset = px(distance * step as f32 / 6.0);
                                        window.pointer_move(
                                            from + point(px(0.), offset),
                                            Some(MouseButton::Left),
                                            cx,
                                        );
                                    }
                                    if std::env::var("ZEEDLE_DRAG_RELEASE").as_deref() == Ok("1") {
                                        window.pointer_up(
                                            from + point(px(0.), px(distance)),
                                            MouseButton::Left,
                                            cx,
                                        );
                                    }
                                    std::thread::sleep(Duration::from_millis(250));
                                }
                                #[cfg(feature = "offscreen")]
                                if let Ok(id) = std::env::var("ZEEDLE_HOVER_EDGE") {
                                    let id = SharedString::from(id);
                                    let bounds = window.find(id).bounds();
                                    window.pointer_move(
                                        point(
                                            bounds.origin.x + bounds.size.width - px(6.),
                                            bounds.origin.y + px(24.),
                                        ),
                                        None,
                                        cx,
                                    );
                                }
                                #[cfg(feature = "offscreen")]
                                if ["ZEEDLE_HOVER", "ZEEDLE_PRESS", "ZEEDLE_DRAG", "ZEEDLE_HOVER_EDGE"]
                                    .iter()
                                    .all(|name| std::env::var_os(name).is_none())
                                {
                                    window.pointer_move(point(px(-100.), px(-100.)), None, cx);
                                }
                                window.refresh();
                                window.draw(cx).clear(cx);
                                window
                                    .render_to_image()
                                    .expect("offscreen render")
                                    .save(path)
                                    .expect("save screenshot");
                            })
                            .expect("capture window");
                            cx.quit();
                        });
                    })
                    .detach();
                    return;
                }
                #[cfg(not(feature = "offscreen"))]
                let _ = (handle, app_view);
                cx.activate(true);
            });
            gpui_kit::Result::Ok(())
        });
        opening_task.detach_and_log_err(cx);
    });
}

#[cfg(test)]
mod ui_tests {
    use gpui_kit::{
        AppContext, Bounds, ElementId, InputEvent, LongPressEvent, Modifiers, MouseButton,
        MouseDownEvent, MouseMoveEvent, MouseUpEvent, ScrollDelta, TestAppContext, TouchPhase,
        WindowBounds, WindowOptions,
        component::ActiveTheme,
        point, px, size,
        test::{TestEventExt, TestQueryExt, TestWindowExt},
    };

    use super::{AppView, Page, i18n::Language};

    fn test_window(width: f32, height: f32) -> WindowOptions {
        WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(Bounds::new(
                gpui_kit::Point::default(),
                size(px(width), px(height)),
            ))),
            ..Default::default()
        }
    }

    #[gpui_kit::test]
    async fn search_shows_ranked_matches_and_zero_results(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, view) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| {
                        let mut view = AppView::new(window, cx);
                        view.songs = vec![
                            super::Song {
                                id: "moon".into(),
                                title: "Moon".into(),
                                artist: "Artist".into(),
                                seconds: 90,
                                duration_secs: 90.0,
                                path: std::path::PathBuf::from("moon"),
                            },
                            super::Song {
                                id: "sun".into(),
                                title: "Sun".into(),
                                artist: "Artist".into(),
                                seconds: 60,
                                duration_secs: 60.0,
                                path: std::path::PathBuf::from("sun"),
                            },
                        ];
                        view
                    })
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            view.update(cx, |view, cx| {
                view.page = Page::Settings;
                cx.notify();
            });
            window.render_frame(cx);
            window.click("Search", cx);
            window.click("song-search", cx);
            window.input("moon", cx);
            assert_eq!(window.find("result-count").label(), Some("1 results found"));
            assert!(window.find("song:moon").visible());
            window.double_click("song:moon", cx);
            window.right_click("song:moon", cx);
        })
        .unwrap();
        cx.run_until_parked();
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            assert_ne!(window.find_by_label("Edit metadata…").disabled(), Some(true));
            assert_ne!(window.find_by_label("Delete song…").disabled(), Some(true));
            window.press("escape", cx);
            window.click("song:moon", cx);
            window.press("shift-f10", cx);
        })
        .unwrap();
        cx.run_until_parked();
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            assert_ne!(window.find_by_label("Edit metadata…").disabled(), Some(true));
            window.press("escape", cx);
            window.hover("song:moon", cx);
            let position = window.find("song:moon").bounds().center();
            window.dispatch_event(
                LongPressEvent {
                    phase: TouchPhase::Started,
                    start_position: position,
                    position,
                }
                .to_platform_input(),
                cx,
            );
        })
        .unwrap();
        cx.run_until_parked();
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            assert_ne!(window.find_by_label("Delete song…").disabled(), Some(true));
            window.press("escape", cx);
            assert!(window.try_find("song:sun").is_none());
            window.click("song-search", cx);
            window.input("zzz", cx);
            assert_eq!(window.find("result-count").label(), Some("0 results found"));
            assert!(window.find("no-search-results").visible());
            assert!(window.try_find("song:moon").is_none());
        })
        .unwrap();
        cx.update(|cx| {
            assert_eq!(view.read(cx).current_path.as_deref(), Some(std::path::Path::new("moon")));
            assert!(view.read(cx).playback_message.is_none());
        });
    }

    #[gpui_kit::test]
    async fn headers_align_with_rows_and_sidebar_icons_center_with_labels(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, _) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| {
                        let mut view = AppView::new(window, cx);
                        view.songs = vec![super::Song {
                            id: "moon".into(),
                            title: "Moon".into(),
                            artist: "Artist".into(),
                            seconds: 90,
                            duration_secs: 90.0,
                            path: std::path::PathBuf::from("moon"),
                        }];
                        view
                    })
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            for (header, row) in [
                ("sort-title-label", "title:moon"),
                ("sort-artist-label", "artist:moon"),
                ("sort-duration-label", "duration:moon"),
            ] {
                let header_x = window.find(header).bounds().origin.x.as_f32();
                let row_x = window.find(row).bounds().origin.x.as_f32();
                assert!(
                    (header_x - row_x).abs() < 0.5,
                    "{header} at {header_x} should align with {row} at {row_x}"
                );
            }
            for nav in ["Gallery", "Search", "Lyrics", "Settings", "About"] {
                let icon_id = format!("nav-{nav}-icon");
                let label_id = format!("nav-{nav}-label");
                let icon = window.find(icon_id).bounds();
                let label = window.find(label_id).bounds();
                assert!(
                    (icon.center().y.as_f32() - label.center().y.as_f32()).abs() < 1.0,
                    "{nav} icon and label should share a vertical center"
                );
                assert!(
                    icon.origin.x.as_f32() < label.origin.x.as_f32(),
                    "{nav} icon should precede its label"
                );
            }
        })
        .unwrap();
    }

    #[gpui_kit::test]
    async fn sidebar_icons_stay_horizontally_centered_while_toggling(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, _) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| {
                        let mut view = AppView::new(window, cx);
                        view.expanded = true;
                        view
                    })
                })
            })
            .await
            .expect("open test window");
        let icon_ids = [
            "sidebar-toggle-icon",
            "nav-Gallery-icon",
            "nav-Search-icon",
            "nav-Lyrics-icon",
            "nav-Settings-icon",
            "nav-About-icon",
        ];
        let mut expanded_centers = Vec::new();
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            for id in icon_ids {
                let bounds = window.find(id).bounds();
                assert!(
                    (bounds.size.width.as_f32() - 20.0).abs() < 0.05,
                    "{id} should keep its 20px icon lane"
                );
                expanded_centers.push(bounds.center().x.as_f32());
            }
            window.click("sidebar-toggle", cx);
            window.render_frame(cx);
        })
        .unwrap();
        for _ in 0..=12 {
            cx.executor().advance_clock(std::time::Duration::from_millis(20));
            cx.update_window(handle, |_, window, cx| {
                window.render_frame(cx);
                for (id, expected) in icon_ids.iter().zip(&expanded_centers) {
                    let bounds = window.find(*id).bounds();
                    assert!(
                        (bounds.size.width.as_f32() - 20.0).abs() < 0.05,
                        "{id} should not shrink while collapsing, got {}",
                        bounds.size.width.as_f32()
                    );
                    let center = bounds.center().x.as_f32();
                    assert!(
                        (center - expected).abs() < 0.05,
                        "{id} drifted from {expected} to {center} while collapsing"
                    );
                }
            })
            .unwrap();
        }
        cx.update_window(handle, |_, window, cx| {
            window.click("sidebar-toggle", cx);
            window.render_frame(cx);
        })
        .unwrap();
        for _ in 0..=12 {
            cx.executor().advance_clock(std::time::Duration::from_millis(20));
            cx.update_window(handle, |_, window, cx| {
                window.render_frame(cx);
                for (id, expected) in icon_ids.iter().zip(&expanded_centers) {
                    let bounds = window.find(*id).bounds();
                    let center = bounds.center().x.as_f32();
                    assert!(
                        (center - expected).abs() < 0.05,
                        "{id} drifted from {expected} to {center} while expanding"
                    );
                }
            })
            .unwrap();
        }
    }

    #[gpui_kit::test]
    async fn switching_language_updates_navigation_and_search_prompt(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, view) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| AppView::new(window, cx))
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            view.update(cx, |view, cx| {
                view.set_language(Language::De, window, cx);
            });
            window.render_frame(cx);
            assert_eq!(window.find("Search").label(), Some("Suche"));
            window.click("Search", cx);
            assert_eq!(
                window.find("song-search").placeholder(),
                Some("Titel oder Künstler suchen…")
            );
        })
        .unwrap();
        cx.update(|cx| {
            let view = view.read(cx);
            assert_eq!(view.language, Language::De);
            assert_eq!(view.config.lang, "de");
        });
    }

    #[gpui_kit::test]
    async fn language_segments_respond_to_keyboard_arrows(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, view) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| AppView::new(window, cx))
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            window.click("Settings", cx);
            window.render_frame(cx);
            view.update(cx, |view, cx| {
                view.settings_scroll.set_offset(point(px(0.), px(-1000.)));
                cx.notify();
            });
            window.render_frame(cx);
            view.update(cx, |view, cx| {
                window.focus(&view.language_focus[0], cx);
            });
            window.render_frame(cx);
            assert!(view.read(cx).language_focus[0].is_focused(window));
            window.press("right", cx);
            window.press("right", cx);
            let view = view.read(cx);
            assert_eq!(view.language, Language::Es);
            assert!(view.language_focus[2].is_focused(window));
        })
        .unwrap();
    }

    fn tracked_view(window: &mut gpui_kit::Window, cx: &mut gpui_kit::Context<AppView>) -> AppView {
        let mut view = AppView::new(window, cx);
        view.page = Page::Lyrics;
        view.expanded = true;
        view.songs = vec![super::Song {
            id: "moon".into(),
            title: "Moon".into(),
            artist: "Artist".into(),
            seconds: 100,
            duration_secs: 100.0,
            path: std::path::PathBuf::from("moon"),
        }];
        view.current_path = Some(std::path::PathBuf::from("moon"));
        view.lyrics = vec![super::LyricLine {
            id: "line-1".into(),
            time: 0.0,
            text: "First line".into(),
        }];
        view
    }

    #[gpui_kit::test]
    async fn spectrum_sits_on_content_bottom_and_centers_at_half_width(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, _) = cx
            .update(|cx| {
                gpui_kit::open_window(test_window(900., 510.), cx, |window, cx| {
                    cx.new(|cx| {
                        let mut view = tracked_view(window, cx);
                        view.page = Page::Gallery;
                        view
                    })
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            let pane = window.find("content-pane").bounds();
            let spectrum = window.find("spectrum-view").bounds();
            let bars = window.find("spectrum-bars").bounds();
            assert!((spectrum.bottom().as_f32() - pane.bottom().as_f32()).abs() < 0.5);
            assert!(
                (spectrum.size.width.as_f32() - pane.size.width.as_f32()).abs() < 0.5,
                "spectrum should span the content pane"
            );
            assert!(
                (bars.size.width.as_f32() - pane.size.width.as_f32() * 0.5).abs() < 1.0,
                "bars should occupy half of the content pane"
            );
            assert!(
                (bars.center().x.as_f32() - pane.center().x.as_f32()).abs() < 1.0,
                "bars should be horizontally centered in the content pane"
            );
            assert!((bars.bottom().as_f32() - pane.bottom().as_f32()).abs() < 0.5);
        })
        .unwrap();
    }

    #[gpui_kit::test]
    async fn player_controls_use_reference_icon_and_thumb_scale(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, _) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| {
                        let mut view = AppView::new(window, cx);
                        view.page = Page::Gallery;
                        view.duration_seconds = 100.0;
                        view.position_seconds = 50.0;
                        view.paused = true;
                        view
                    })
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            let repeat = window.find("control-repeat").bounds().size;
            let previous = window.find("control-previous").bounds().size;
            let play = window.find("control-play-pause").bounds().size;
            let next = window.find("control-next").bounds().size;
            let shuffle = window.find("control-shuffle").bounds().size;
            assert_eq!(repeat.width.as_f32(), 20.0);
            assert_eq!(repeat.height.as_f32(), 20.0);
            assert_eq!(shuffle.width.as_f32(), 20.0);
            assert_eq!(shuffle.height.as_f32(), 20.0);
            for control in [previous, play, next] {
                assert_eq!(control.width.as_f32(), 36.0);
                assert_eq!(control.height.as_f32(), 36.0);
            }
            let track = window.find("progress-seek").bounds().size;
            let fill = window.find("progress-fill").bounds().size;
            let thumb = window.find("progress-thumb").bounds();
            let indicator = window.find("progress-thumb-indicator").bounds();
            assert_eq!(track.height.as_f32(), 4.0);
            assert_eq!(fill.height.as_f32(), 3.0);
            assert_eq!(thumb.size.width.as_f32(), 20.0);
            assert_eq!(thumb.size.height.as_f32(), 20.0);
            assert_eq!(indicator, thumb);
        })
        .unwrap();
    }

    #[gpui_kit::test]
    async fn lyrics_artwork_uses_fixed_size_and_centers_the_track_block(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, _) = cx
            .update(|cx| {
                gpui_kit::open_window(test_window(900., 510.), cx, |window, cx| {
                    cx.new(|cx| tracked_view(window, cx))
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            let artwork = window.find("lyrics-artwork").bounds();
            let album = window.find("lyrics-album-art").bounds();
            let metadata = window.find("lyrics-track-meta").bounds();
            assert!((artwork.size.width.as_f32() - 210.0).abs() < 1.0);
            assert!((album.size.width.as_f32() - 188.0).abs() < 1.0);
            assert!((album.size.height.as_f32() - 188.0).abs() < 1.0);
            assert!((album.center().x.as_f32() - artwork.center().x.as_f32()).abs() < 1.0);
            let group_center = f32::midpoint(album.origin.y.as_f32(), metadata.bottom().as_f32());
            assert!(
                (group_center - artwork.center().y.as_f32()).abs() < 1.0,
                "artwork and metadata should be vertically centered as a block"
            );
            let lyric_row = window.find("lyric:line-1").bounds();
            assert!(
                (lyric_row.size.height.as_f32() - 40.0).abs() < 0.5,
                "lyric rows should keep the reference 40px height, got {}",
                lyric_row.size.height.as_f32()
            );
        })
        .unwrap();
    }

    #[gpui_kit::test]
    async fn metadata_editor_is_centered_and_hides_the_seek_slider(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, view) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| tracked_view(window, cx))
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            view.update(cx, |view, cx| {
                let song = view.songs.first().cloned().expect("song");
                view.begin_edit(song, window, cx);
            });
            window.render_frame(cx);
            let panel = window.find("metadata-editor-panel").bounds();
            assert!((panel.size.width.as_f32() - 520.0).abs() < 1.0);
            assert!((panel.size.height.as_f32() - 450.0).abs() < 1.0);
            assert_eq!(window.find("edit-title").focused(), Some(true));
            assert!(window.try_find("progress-seek-slider").is_none());
        })
        .unwrap();
    }

    #[gpui_kit::test]
    async fn delete_confirmation_hides_the_seek_slider(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, view) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| tracked_view(window, cx))
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            view.update(cx, |view, _| {
                view.delete_target = view.songs.first().cloned();
            });
            window.render_frame(cx);
            assert!(window.try_find("delete-song-dialog").is_some());
            assert!(window.try_find("progress-seek-slider").is_none());
        })
        .unwrap();
    }

    #[gpui_kit::test]
    async fn dragging_the_progress_track_updates_position(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, view) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| {
                        let mut view = tracked_view(window, cx);
                        view.page = Page::Gallery;
                        view.duration_seconds = 100.0;
                        view.position_seconds = 0.0;
                        view
                    })
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            let track = window.find("progress-seek").bounds();
            let start = point(track.origin.x + px(2.), track.center().y);
            let end =
                point(track.origin.x + px(track.size.width.as_f32() * 0.75), track.center().y);
            window.drag(start, end, cx);
        })
        .unwrap();
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            let track = window.find("progress-seek").bounds();
            let thumb = window.find("progress-thumb").bounds();
            let expected = track.origin.x.as_f32() + track.size.width.as_f32() * 0.75;
            assert!(
                (thumb.center().x.as_f32() - expected).abs() < 3.0,
                "thumb should follow the dragged position, expected {expected}, got {}",
                thumb.center().x.as_f32()
            );
            assert!(
                (thumb.size.width.as_f32() - 20.0).abs() < 0.5,
                "thumb should keep the reference 20px size, got {}",
                thumb.size.width.as_f32()
            );
        })
        .unwrap();
        cx.update(|cx| {
            let position = view.read(cx).position_seconds;
            assert!(position > 50.0, "drag should move the playback position, got {position}");
        });
    }

    #[gpui_kit::test]
    async fn seek_time_bubble_centers_above_the_thumb(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, _) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| {
                        let mut view = tracked_view(window, cx);
                        view.page = Page::Gallery;
                        view.duration_seconds = 205.0;
                        view.position_seconds = 76.0;
                        view.seeking = true;
                        view
                    })
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            let thumb = window.find("progress-thumb").bounds();
            let bubble = window.find("progress-thumb-time").bounds();
            assert!(
                (bubble.center().x.as_f32() - thumb.center().x.as_f32()).abs() < 1.0,
                "seek time bubble should stay centered above the thumb"
            );
            assert!(
                bubble.bottom().as_f32() <= thumb.origin.y.as_f32() + 0.5,
                "seek time bubble should sit above the thumb"
            );
            assert!((bubble.size.width.as_f32() - 48.0).abs() < 0.5);
        })
        .unwrap();
    }

    #[gpui_kit::test]
    async fn volume_control_previews_a_drag_on_the_hover_slider(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, view) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| {
                        let mut view = tracked_view(window, cx);
                        view.page = Page::Gallery;
                        view.volume = 0.2;
                        view
                    })
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            window.hover("volume-control", cx);
            window.render_frame(cx);
            let area = window.find("volume-control").bounds();
            let slider = window.find("volume-seek-slider").bounds();
            assert!(
                slider.size.height.as_f32() >= 39.0,
                "volume slider should be 40px tall, got {slider:?} in {area:?}"
            );
            let x = slider.center().x;
            let start = point(x, slider.bottom() - px(4.));
            let end = point(x, slider.origin.y + px(4.));
            let modifiers = Modifiers::default();
            let _ = (&area, modifiers);
            window.dispatch_event(
                MouseMoveEvent {
                    position: start,
                    pressed_button: None,
                    modifiers: Modifiers::default(),
                }
                .to_platform_input(),
                cx,
            );
            window.render_frame(cx);
            window.dispatch_event(
                MouseDownEvent {
                    button: MouseButton::Left,
                    position: start,
                    modifiers: Modifiers::default(),
                    click_count: 1,
                    first_mouse: false,
                }
                .to_platform_input(),
                cx,
            );
            window.render_frame(cx);
            for step in 1..=4 {
                let position = point(area.center().x, area.origin.y + px(10. + step as f32 * 4.));
                window.dispatch_event(
                    MouseMoveEvent {
                        position,
                        pressed_button: None,
                        modifiers: Modifiers::default(),
                    }
                    .to_platform_input(),
                    cx,
                );
                window.render_frame(cx);
            }
            for step in 1..=8 {
                let fraction = step as f32 / 8.0;
                let position = point(
                    start.x + (end.x - start.x) * fraction,
                    start.y + (end.y - start.y) * fraction,
                );
                window.dispatch_event(
                    MouseMoveEvent {
                        position,
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Modifiers::default(),
                    }
                    .to_platform_input(),
                    cx,
                );
                window.render_frame(cx);
                if step == 1 {
                    assert!(view.read(cx).volume_dragging);
                    assert!(
                        window.try_find("volume-seek-slider").is_some(),
                        "volume slider must remain mounted during a drag"
                    );
                }
            }
            window.dispatch_event(
                MouseUpEvent {
                    button: MouseButton::Left,
                    position: end,
                    modifiers: Modifiers::default(),
                    click_count: 1,
                }
                .to_platform_input(),
                cx,
            );
            window.render_frame(cx);
            assert!(!view.read(cx).volume_dragging);
        })
        .unwrap();
        cx.update(|cx| {
            let volume = view.read(cx).volume;
            assert!(
                volume > 0.5,
                "dragging the hover slider upward should raise the preview volume, got {volume}"
            );
        });
    }

    #[gpui_kit::test]
    async fn volume_slider_layout_at_minimum_and_fullscreen_sizes(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        for (width, height) in [(850., 500.), (1920., 1080.)] {
            let (handle, _) = cx
                .update(|cx| {
                    gpui_kit::open_window(test_window(width, height), cx, |window, cx| {
                        cx.new(|cx| {
                            let mut view = tracked_view(window, cx);
                            view.page = Page::Gallery;
                            view.volume = 0.35;
                            view
                        })
                    })
                })
                .await
                .expect("open test window");
            cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            window.hover("volume-control", cx);
            window.render_frame(cx);
            let icon = window.find("volume-icon").bounds();
            let slider = window.find("volume-seek-slider").bounds();
            let distance = slider.center().x - icon.center().x;
            assert!(
                distance.as_f32() <= 40.0,
                "volume slider should stay beside the icon at {width}x{height}, got {distance:?}"
            );
            let control = window.find("volume-control").bounds();
            let track = window.find("volume-track").bounds();
            let fill = window.find("volume-fill").bounds();
            let thumb = window.find("volume-thumb").bounds();
            assert!(
                (track.size.height.as_f32() - 40.0).abs() < 0.6,
                "volume track should stay 40px tall, got {track:?}"
            );
            assert!(
                track.origin.y.as_f32() >= control.origin.y.as_f32() - 0.5
                    && track.bottom().as_f32() <= control.bottom().as_f32() + 0.5,
                "volume track must stay inside the player control, got {track:?} in {control:?}"
            );
            assert!(
                thumb.origin.y.as_f32() >= control.origin.y.as_f32() - 0.5
                    && thumb.bottom().as_f32() <= control.bottom().as_f32() + 0.5,
                "volume thumb must stay inside the player control, got {thumb:?} in {control:?}"
            );
            assert!(
                thumb.center().x >= track.origin.x && thumb.center().x <= track.right(),
                "volume thumb must stay centered on its track, got {thumb:?} for {track:?}"
            );
            let expected_center_y = track.bottom().as_f32() - 0.35 * track.size.height.as_f32();
            assert!(
                (thumb.center().y.as_f32() - expected_center_y).abs() < 1.0,
                "volume thumb should track the 0.35 value, got {thumb:?} for {track:?}"
            );
            assert!(
                (fill.size.height.as_f32() - 0.35 * track.size.height.as_f32()).abs() < 0.6,
                "volume fill should follow the 0.35 value, got {fill:?} for {track:?}"
            );
        })
        .unwrap();
        }
    }

    #[gpui_kit::test]
    async fn playback_updates_keep_the_volume_drag_preview(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, view) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| tracked_view(window, cx))
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            view.update(cx, |view, cx| {
                let state = super::audio::PlaybackState {
                    volume: 0.9,
                    ..Default::default()
                };
                view.volume = 0.2;
                view.volume_dragging = true;
                view.apply_playback(state.clone(), window, cx);
                assert!(
                    (view.volume - 0.2).abs() < 0.001,
                    "playback updates must not overwrite a live volume drag"
                );
                view.volume_dragging = false;
                view.apply_playback(state, window, cx);
                assert!(
                    (view.volume - 0.9).abs() < 0.001,
                    "playback volume should resume once the drag ends"
                );
            });
        })
        .unwrap();
    }

    #[gpui_kit::test]
    async fn identical_playback_polls_do_not_request_ui_updates(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, view) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| tracked_view(window, cx))
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            view.update(cx, |view, cx| {
                let state = super::audio::PlaybackState {
                    position: 25.0,
                    duration: 100.0,
                    paused: true,
                    volume: 0.7,
                    ..Default::default()
                };
                assert!(
                    view.apply_playback(state.clone(), window, cx),
                    "the first snapshot should update the view"
                );
                assert!(
                    !view.apply_playback(state.clone(), window, cx),
                    "an unchanged playback poll must not request a redraw"
                );
                let progress = view.progress_slider.read(cx).value().start();
                assert!(
                    (progress - 0.25).abs() < 0.001,
                    "progress should track the reported position"
                );
                let playing = super::audio::PlaybackState {
                    paused: false,
                    ..state
                };
                assert!(
                    view.apply_playback(playing, window, cx),
                    "a pause state change must request a redraw"
                );
            });
        })
        .unwrap();
    }

    fn scroll_test_songs() -> Vec<super::Song> {
        (1..=40)
            .map(|index| super::Song {
                id: format!("song-{index}"),
                title: format!("Song {index:02}"),
                artist: "Artist".into(),
                seconds: 120 + index as u32,
                duration_secs: 120.0 + index as f32,
                path: std::path::PathBuf::from(format!("song-{index}")),
            })
            .collect()
    }

    #[gpui_kit::test]
    async fn overflowing_lists_scroll_under_fixed_scrollbars(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        for (page, list_id, bar_id, delta) in [
            (Page::Gallery, "gallery-song-list", "gallery-scrollbar", -120.),
            (Page::Search, "search-song-list", "search-scrollbar", -120.),
            (Page::Lyrics, "lyrics-list", "lyrics-scrollbar", -160.),
        ] {
            let (handle, view) = cx
                .update(|cx| {
                    gpui_kit::open_window(test_window(900., 510.), cx, move |window, cx| {
                        cx.new(|cx| {
                            let mut view = AppView::new(window, cx);
                            view.page = page;
                            if page == Page::Lyrics {
                                view.expanded = true;
                                view.songs = vec![super::Song {
                                    id: "moon".into(),
                                    title: "Moon".into(),
                                    artist: "Artist".into(),
                                    seconds: 205,
                                    duration_secs: 205.0,
                                    path: std::path::PathBuf::from("moon"),
                                }];
                                view.current_path = Some(std::path::PathBuf::from("moon"));
                                view.lyrics = (0..40)
                                    .map(|index| super::LyricLine {
                                        id: format!("line-{index}"),
                                        time: index as f32,
                                        text: format!("Lyric line {index:02}"),
                                    })
                                    .collect();
                            } else {
                                view.songs = scroll_test_songs();
                                if page == Page::Search {
                                    view.search.update(cx, |input, cx| {
                                        input.set_value("Song".to_owned(), window, cx);
                                    });
                                }
                            }
                            view
                        })
                    })
                })
                .await
                .expect("open test window");
            cx.update_window(handle, |_, window, cx| {
                window.render_frame(cx);
                let scroll = match page {
                    Page::Gallery => view.read(cx).gallery_scroll.0.borrow().base_handle.clone(),
                    Page::Search => view.read(cx).search_scroll.0.borrow().base_handle.clone(),
                    Page::Lyrics => view.read(cx).lyrics_scroll.clone(),
                    _ => unreachable!(),
                };
                assert!(scroll.max_offset().y > px(0.), "{list_id} must overflow");
                let list = window.find(list_id).bounds();
                let bar = window.find(bar_id);
                assert_eq!(bar.bounds(), list, "{bar_id} must overlay the viewport");
                assert!(
                    !bar.path().iter().any(|segment| matches!(
                        segment, ElementId::Name(name) if name.as_ref() == list_id
                    )),
                    "{bar_id} must be a sibling of the scroll area"
                );
                if page == Page::Gallery {
                    assert!(
                        window.try_find("song:song-1").is_some(),
                        "the first visible row should be realized"
                    );
                    assert!(
                        window.try_find("song:song-40").is_none(),
                        "off-screen rows must stay virtualized"
                    );
                    let from = point(list.right() - px(6.), list.top() + px(20.));
                    window.pointer_move(from, None, cx);
                    window.pointer_down(from, MouseButton::Left, cx);
                    window.pointer_move(from + point(px(0.), px(80.)), Some(MouseButton::Left), cx);
                    window.render_frame(cx);
                    assert!(
                        scroll.offset().y < px(-40.),
                        "dragging the thumb must keep seeking the list"
                    );
                    window.pointer_up(from + point(px(0.), px(80.)), MouseButton::Left, cx);
                }
                window.scroll(list_id, ScrollDelta::Pixels(point(px(0.), px(delta))), cx);
                window.render_frame(cx);
                assert!(scroll.offset().y < px(0.), "{list_id} must scroll");
                assert_eq!(window.find(bar_id).bounds(), list, "{bar_id} must stay anchored");
            })
            .unwrap();
        }
    }

    #[gpui_kit::test]
    async fn title_bar_theme_toggle_switches_manual_appearance(cx: &mut TestAppContext) {
        cx.update(|cx| {
            gpui_kit::init(cx);
            super::theme::apply(false, cx);
        });
        let (handle, view) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| {
                        let mut view = AppView::new(window, cx);
                        view.follow_system = true;
                        view
                    })
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            assert_ne!(window.find("theme-toggle").disabled(), Some(true));
            window.click("theme-toggle", cx);
        })
        .unwrap();
        cx.run_until_parked();
        cx.update(|cx| {
            assert!(cx.theme().mode.is_dark());
            let view = view.read(cx);
            assert!(!view.follow_system);
            assert!(!view.config.light_ui);
        });
    }

    #[gpui_kit::test]
    async fn title_bar_controls_fill_the_window_edge(cx: &mut TestAppContext) {
        cx.update(|cx| {
            gpui_kit::init(cx);
            super::theme::apply(false, cx);
        });
        let (handle, _) = cx
            .update(|cx| {
                gpui_kit::open_window(test_window(900., 510.), cx, |window, cx| {
                    cx.new(|cx| {
                        let mut view = AppView::new(window, cx);
                        view.page = Page::Gallery;
                        view
                    })
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            let viewport = window.viewport_size();
            let bar = window.find("title-bar").bounds();
            assert_eq!(bar.origin, point(px(0.), px(0.)));
            assert!((bar.size.width.as_f32() - viewport.width.as_f32()).abs() < 0.5);
            if let Some(close) = window.try_find("close") {
                let close = close.bounds();
                assert!(
                    (close.origin.y.as_f32()).abs() < 0.5,
                    "close hover must reach the top window edge, got {close:?}"
                );
                assert!(
                    (close.right().as_f32() - viewport.width.as_f32()).abs() < 0.5,
                    "close hover must reach the right window edge, got {close:?} in {viewport:?}"
                );
            }
        })
        .unwrap();
    }

    #[gpui_kit::test]
    async fn settings_scroll_matches_content_pane_bounds(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, _) = cx
            .update(|cx| {
                gpui_kit::open_window(test_window(900., 510.), cx, |window, cx| {
                    cx.new(|cx| {
                        let mut view = tracked_view(window, cx);
                        view.page = Page::Settings;
                        view
                    })
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            let pane = window.find("content-pane").bounds();
            let scroll = window.find("settings-scroll").bounds();
            let spectrum = window.find("spectrum-view").bounds();
            assert!(
                (scroll.bottom().as_f32() - pane.bottom().as_f32()).abs() < 0.5,
                "settings scroll should fill the content pane like the reference"
            );
            assert!((spectrum.bottom().as_f32() - pane.bottom().as_f32()).abs() < 0.5);
            for language in ["en", "zh", "es", "fr", "de", "ru"] {
                let bounds = window.find(format!("language-{language}")).bounds();
                assert!(
                    bounds.bottom().as_f32() <= pane.bottom().as_f32() + 0.5,
                    "language-{language} should be visible at the default size"
                );
            }
        })
        .unwrap();
    }

    #[gpui_kit::test]
    async fn blank_press_in_search_results_returns_focus_to_the_content_pane(
        cx: &mut TestAppContext,
    ) {
        cx.update(gpui_kit::init);
        let (handle, view) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| {
                        let mut view = AppView::new(window, cx);
                        view.page = Page::Search;
                        view.songs = vec![super::Song {
                            id: "moon".into(),
                            title: "Moon".into(),
                            artist: "Artist".into(),
                            seconds: 90,
                            duration_secs: 90.0,
                            path: std::path::PathBuf::from("moon"),
                        }];
                        view.search
                            .update(cx, |input, cx| input.set_value("Moon".to_owned(), window, cx));
                        view
                    })
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            window.click("song-search", cx);
            assert_eq!(window.find("song-search").focused(), Some(true));
            window.render_frame(cx);
            let list = window.find("search-song-list").bounds();
            window.click_at(
                "search-song-list",
                point(px(24.), px(list.size.height.as_f32() - 10.0)),
                cx,
            );
            assert!(
                view.read(cx).focus.is_focused(window),
                "blank list press should return focus to the content pane"
            );
        })
        .unwrap();
    }

    #[gpui_kit::test]
    async fn about_page_links_to_this_project_and_gpui_kit(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, _) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| AppView::new(window, cx))
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            window.click("About", cx);
            assert!(window.try_find("about-nsh-link").is_none());
            window.click("about-gpui-kit-link", cx);
        })
        .unwrap();
        assert_eq!(cx.opened_url().as_deref(), Some("https://gpui-kit.com"));
        cx.update_window(handle, |_, window, cx| {
            window.click("about-project", cx);
        })
        .unwrap();
        assert_eq!(
            cx.opened_url().as_deref(),
            Some("https://github.com/Jordan-Haidee/zeedle-gpui")
        );
    }

    #[gpui_kit::test]
    async fn preloaded_library_restores_current_song_in_offscreen_capture(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, view) = cx
            .update(|cx| {
                gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                    cx.new(|cx| {
                        let config = super::config::Config {
                            current_song_path: Some(std::path::PathBuf::from("moon")),
                            progress: 30.0,
                            ..Default::default()
                        };
                        AppView::from_config(
                            window,
                            cx,
                            config,
                            Some(vec![super::Song {
                                id: "moon".into(),
                                title: "Moon".into(),
                                artist: "Artist".into(),
                                seconds: 90,
                                duration_secs: 90.0,
                                path: std::path::PathBuf::from("moon"),
                            }]),
                        )
                    })
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            let view = view.read(cx);
            assert_eq!(view.songs.len(), 1);
            assert_eq!(view.current_path.as_deref(), Some(std::path::Path::new("moon")));
            assert_eq!(view.duration_seconds, 90.0);
            assert_eq!(view.position_seconds, 30.0);
        })
        .unwrap();
    }

    #[gpui_kit::test]
    async fn appearance_remains_reachable_at_minimum_window_size(cx: &mut TestAppContext) {
        cx.update(|cx| {
            gpui_kit::init(cx);
            super::theme::apply(false, cx);
        });
        let (handle, _) = cx
            .update(|cx| {
                gpui_kit::open_window(test_window(850., 500.), cx, |window, cx| {
                    cx.new(|cx| AppView::new(window, cx))
                })
            })
            .await
            .expect("open test window");
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            window.click("Settings", cx);
            window.scroll(
                "settings-scroll",
                gpui_kit::ScrollDelta::Pixels(gpui_kit::point(px(0.), px(-500.))),
                cx,
            );
            assert_eq!(window.find("follow-system").checked(), Some(true));
            // The title-bar toggle remains available so a manual appearance can
            // be chosen without first hunting for the Settings checkbox; using
            // it opts out of follow-system mode.
            assert_ne!(window.find("theme-toggle").disabled(), Some(true));
            window.click("follow-system", cx);
            window.render_frame(cx);
            assert_eq!(window.find("follow-system").checked(), Some(false));
            assert_ne!(window.find("theme-toggle").disabled(), Some(true));
            window.click("theme-toggle", cx);
        })
        .unwrap();
        cx.update(|cx| {
            use gpui_kit::component::ActiveTheme;
            assert!(cx.theme().mode.is_dark());
        });
        cx.update_window(handle, |_, window, cx| {
            window.click("follow-system", cx);
            window.render_frame(cx);
            assert_eq!(window.find("follow-system").checked(), Some(true));
            assert_ne!(window.find("theme-toggle").disabled(), Some(true));
        })
        .unwrap();
        cx.update(|cx| {
            use gpui_kit::component::ActiveTheme;
            assert!(!cx.theme().mode.is_dark());
        });
    }

    #[gpui_kit::test]
    async fn navigation_responds_to_pointer_and_function_keys(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (handle, view) = cx
            .update(|cx| {
                gpui_kit::open_window(test_window(900., 510.), cx, |window, cx| {
                    cx.new(|cx| AppView::new(window, cx))
                })
            })
            .await
            .expect("open test window");
        cx.update(|cx| {
            view.update(cx, |view, cx| {
                view.loading = true;
                cx.notify();
            });
        });
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            window.click("sort-artist", cx);
        })
        .unwrap();
        cx.update(|cx| {
            view.update(cx, |view, cx| {
                assert_eq!(view.sort.field, super::SortField::Title);
                view.loading = false;
                cx.notify();
            });
        });
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            window.click("sort-artist", cx);
        })
        .unwrap();
        cx.update(|cx| assert_eq!(view.read(cx).sort.field, super::SortField::Artist));
        cx.update_window(handle, |_, window, cx| {
            window.click("sort-artist", cx);
        })
        .unwrap();
        cx.update(|cx| assert!(!view.read(cx).sort.ascending));
        cx.update_window(handle, |_, window, cx| {
            window.click("Settings", cx);
        })
        .unwrap();
        cx.update(|cx| assert_eq!(view.read(cx).page, Page::Settings));
        cx.update_window(handle, |_, window, cx| window.press("f2", cx)).unwrap();
        cx.update(|cx| assert_eq!(view.read(cx).page, Page::Search));
        cx.update_window(handle, |_, window, cx| {
            window.click("song-search", cx);
            window.input("song", cx);
            window.press("space", cx);
            window.press("f1", cx);
        })
        .unwrap();
        cx.update(|cx| {
            assert_eq!(view.read(cx).page, Page::Search);
            assert!(view.read(cx).playback_message.is_none());
        });
        cx.update_window(handle, |_, window, cx| {
            window.click("clean", cx);
            window.render_frame(cx);
            window.click("search-blank", cx);
            window.press("space", cx);
        })
        .unwrap();
        cx.update(|cx| {
            assert_eq!(view.read(cx).page, Page::Search);
            assert!(view.read(cx).playback_message.is_none());
        });
        cx.update_window(handle, |_, window, cx| {
            window.press("f1", cx);
        })
        .unwrap();
        cx.update(|cx| assert_eq!(view.read(cx).page, Page::Gallery));
        cx.update_window(handle, |_, window, cx| window.double_click("player-metadata", cx))
            .unwrap();
        cx.update(|cx| assert_eq!(view.read(cx).page, Page::Lyrics));
        cx.update_window(handle, |_, window, cx| window.double_click("lyrics-content", cx))
            .unwrap();
        cx.update(|cx| assert_eq!(view.read(cx).page, Page::Gallery));
    }
}
