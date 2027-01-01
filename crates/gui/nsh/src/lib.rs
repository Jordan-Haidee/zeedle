use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use nsh_core::prelude::*;
use zeedle_core::{audio, library as shared};

mod config;
mod library;

fn first_screen_ready_message(elapsed_ms: u64) -> String {
    format!("first screen appeared in {elapsed_ms} ms")
}

#[cfg(test)]
mod timing_tests {
    use super::first_screen_ready_message;

    #[test]
    fn first_screen_timing_log_includes_elapsed_milliseconds() {
        assert_eq!(first_screen_ready_message(123), "first screen appeared in 123 ms");
    }

    #[test]
    fn native_module_uses_the_specifier_imported_by_tsx() {
        let description = nsh_core::element::description::Description::of(&[crate::registry()]);
        let set = description
            .sets
            .iter()
            .find(|set| set.specifier == "zeedle-nsh/native")
            .expect("the TSX native module must be described");
        assert!(set.exports.iter().any(|export| export.name == "Music"));
        assert!(set.exports.iter().any(|export| export.name == "AppConfig"));
    }

    #[test]
    fn manifest_version_matches_cargo_toml_package_version() {
        // The About page reads the version from `nsh.json` via `appInfo()`;
        // keep the crate version in step so the two never drift apart.
        let manifest = include_str!("../nsh.json");
        let app_version = manifest
            .lines()
            .find_map(|line| line.trim().strip_prefix("\"version\": \""))
            .map(|rest| rest.split('"').next().unwrap())
            .expect("nsh.json must declare a version");
        let cargo_toml = include_str!("../Cargo.toml");
        let package_version = cargo_toml
            .lines()
            .find_map(|line| line.trim().strip_prefix("version = \""))
            .and_then(|rest| rest.strip_suffix('"'))
            .expect("Cargo.toml must declare a package version");
        assert_eq!(app_version, package_version);
    }
}

/// Keeps one copy of the app running: a second launch exits, as the sibling
/// Slint app's `single-instance` check does.
#[cfg(any(target_os = "windows", target_os = "linux", target_os = "macos"))]
mod single_instance_guard {
    use std::sync::OnceLock;

    static INSTANCE: OnceLock<single_instance::SingleInstance> = OnceLock::new();

    /// Share one guard across engines in both the desktop host and packaged app.
    /// Test executables must remain independent.
    pub fn enforce() {
        if !is_desktop_app() {
            return;
        }
        let instance = INSTANCE.get_or_init(|| {
            single_instance::SingleInstance::new("Zeedle NSH")
                .expect("create the single-instance lock")
        });
        if !instance.is_single() {
            log::warn!("Zeedle NSH can only run one instance");
            std::process::exit(0);
        }
    }

    fn is_desktop_app() -> bool {
        std::env::current_exe()
            .ok()
            .and_then(|path| path.file_stem().map(|stem| stem.to_string_lossy().into_owned()))
            .is_some_and(|stem| is_app_executable(&stem))
    }

    fn is_app_executable(stem: &str) -> bool {
        ["zeedle-nsh", "Zeedle NSH", "nsh-windows-host", "nsh-linux-host", "nsh-macos-host"]
            .iter()
            .any(|name| stem.eq_ignore_ascii_case(name))
    }

    #[cfg(test)]
    mod tests {
        use super::is_app_executable;

        #[test]
        fn desktop_hosts_and_packaged_apps_are_recognized() {
            assert!(is_app_executable("zeedle-nsh"));
            assert!(is_app_executable("Zeedle NSH"));
            assert!(is_app_executable("nsh-windows-host"));
            assert!(!is_app_executable("nsh_app_nsh_app_zeedle_nsh_test"));
        }
    }
}

#[native_module("zeedle-nsh/native")]
fn native(registry: &mut Registry) {
    zeedle_core::logger::init_default_logger(None);
    zeedle_core::set_app_identity("dev.zeedle.nsh");
    #[cfg(any(target_os = "windows", target_os = "linux", target_os = "macos"))]
    single_instance_guard::enforce();
    registry.module::<Music>();
    registry.module::<AppConfig>();
}

/// Persisted app configuration exposed to the TSX interface.
#[module]
pub struct AppConfig;

#[module]
impl AppConfig {
    /// The settings the last session saved, or the defaults on a first run.
    #[must_use]
    pub fn load() -> config::AppSettings {
        config::Config::load().into()
    }

    /// Match the original app's CJK-capable UI font on each desktop platform.
    #[must_use]
    pub fn default_font_family() -> String {
        #[cfg(target_os = "windows")]
        {
            "Microsoft YaHei UI".into()
        }
        #[cfg(target_os = "linux")]
        {
            "Noto Sans CJK SC".into()
        }
        #[cfg(target_os = "macos")]
        {
            "PingFang SC".into()
        }
        #[cfg(target_os = "android")]
        {
            "Noto Sans CJK SC".into()
        }
        #[cfg(target_os = "ios")]
        {
            "PingFang SC".into()
        }
        #[cfg(not(any(
            target_os = "windows",
            target_os = "linux",
            target_os = "macos",
            target_os = "android",
            target_os = "ios"
        )))]
        {
            "sans-serif".into()
        }
    }

    /// Save a complete settings snapshot. An empty result means it was saved.
    #[must_use]
    pub fn save(settings: config::AppSettings) -> String {
        let config: config::Config = settings.into();
        config.save().map_or_else(|error| error.to_string(), |()| String::new())
    }

    /// The update checker's status. TSX gets a tracked accessor: reading it in
    /// JSX re-renders when the state, the available version or the download
    /// progress changes, and Rust writes it — there is no poll. The first
    /// call on an engine also starts the throttled automatic check.
    pub fn update_status(_cx: &mut ModuleCx) -> Signal<UpdateStatus> {
        start_update_pump();
        global::<UpdateStatus>()
    }

    /// Check for a newer release now, on a background thread: manual checks
    /// ignore the automatic-check throttle and any skipped version.
    pub fn check_for_updates_now() {
        spawn_update_check(true);
    }

    /// Download the available release on a background thread. Progress
    /// travels on the `update_status` signal.
    pub fn download_update() {
        start_update_download();
    }

    /// Skip the available version: persist it as skipped and go idle.
    pub fn skip_update() {
        skip_current_update();
    }

    /// Stop audio and launch the downloaded installer. An empty result means
    /// it launched, and the caller then quits for real so the installer can
    /// replace the app files.
    #[must_use]
    pub fn install_update() -> String {
        install_downloaded_update()
    }
}

#[derive(Debug, Clone, PartialEq, JsObject)]
pub struct SongInfo {
    pub id: i32,
    pub song_name: String,
    pub singer: String,
    pub duration: String,
    pub duration_secs: f32,
    pub song_path: String,
}

#[derive(Debug, Clone, PartialEq, JsObject)]
pub struct LyricItem {
    pub time: f32,
    pub duration: f32,
    pub text: String,
}

/// One read of the current file for playback and system media controls.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct TrackDetails {
    pub lyrics: Vec<LyricItem>,
    pub cover: String,
    pub album: String,
}

/// The editable tags of one file, as the metadata editor reads them.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct EditorMetadata {
    pub title: String,
    pub artist: String,
    pub album: String,
    pub cover: String,
    pub lyrics: String,
}

/// Playback as the audio worker reports it, for the transport and the error
/// bar. `position` and `spectrum` travel on signals of their own: they change
/// ten times a second and nothing else does.
#[derive(Clone, Debug, Default, PartialEq, JsObject)]
pub struct PlaybackStatus {
    pub paused: bool,
    pub duration: f32,
    pub error: String,
    /// How many tracks have played to their end since the app started. The
    /// page advances to the next track when this changes, instead of guessing
    /// from the position: a seek that is still settling can leave the position
    /// beyond a new track's duration for a moment.
    pub completed: u32,
}

/// Frontend id used to pick this GUI's release asset on GitHub. Only the
/// Windows check path reads it (and the states only it sets).
#[cfg(windows)]
const UPDATE_GUI_ID: &str = "nsh";

// Mirror of the state legend the About page renders: 0 idle, 1 checking,
// 2 up to date, 3 available, 4 downloading, 5 downloaded, 6 failed.
const UPDATE_IDLE: i32 = 0;
#[cfg(windows)]
const UPDATE_CHECKING: i32 = 1;
#[cfg(windows)]
const UPDATE_UP_TO_DATE: i32 = 2;
#[cfg(windows)]
const UPDATE_AVAILABLE: i32 = 3;
const UPDATE_DOWNLOADING: i32 = 4;
const UPDATE_DOWNLOADED: i32 = 5;
const UPDATE_FAILED: i32 = 6;

/// GitHub self-update state, as the check/download threads report it for the
/// About page. `progress_text` is pre-formatted (`"x.x MB / y.y MB (n%)"`)
/// because only Rust knows the byte counts.
#[derive(Clone, Debug, Default, PartialEq, JsObject)]
pub struct UpdateStatus {
    /// 0 idle, 1 checking, 2 up to date, 3 available, 4 downloading,
    /// 5 downloaded, 6 failed.
    pub state: i32,
    /// The available release version, once a check found one.
    pub version: String,
    /// The available release's notes URL.
    pub url: String,
    /// Why the last manual check, download or install failed.
    pub error: String,
    /// Download progress from 0 to 100.
    pub progress: f32,
    /// Download progress as `"x.x MB / y.y MB (n%)"`.
    pub progress_text: String,
    /// Unix seconds of the last completed check (0 = never).
    pub last_checked: u64,
}

/// One snapshot of the audio worker: the UI's signals, plus the position and
/// the spectrum, for tests and diagnostics that need the values at once.
#[derive(Debug, Clone, PartialEq, JsObject)]
pub struct PlaybackState {
    pub position: f32,
    pub duration: f32,
    pub paused: bool,
    pub volume: f32,
    pub error: String,
    pub spectrum: Vec<f32>,
    /// See [`PlaybackStatus::completed`].
    pub completed: u32,
}

// The accepted scan, shared by the asynchronous `scan` that fills it and
// the synchronous `song_order` / `matching_songs` that read it. A signal
// would need a reactive runtime, which a synchronous module call from a
// TSX listener does not have in NSH 0.12 (it panics), so the state lives
// behind a mutex instead: every caller, on any thread, can read it.
#[derive(Default)]
struct LibraryState {
    generation: u64,
    songs: std::sync::Arc<Vec<shared::SongInfo>>,
}

static LIBRARY: std::sync::OnceLock<std::sync::Mutex<LibraryState>> = std::sync::OnceLock::new();

fn library() -> &'static std::sync::Mutex<LibraryState> {
    LIBRARY.get_or_init(|| std::sync::Mutex::new(LibraryState::default()))
}

fn library_songs() -> std::sync::Arc<Vec<shared::SongInfo>> {
    library().lock().unwrap_or_else(std::sync::PoisonError::into_inner).songs.clone()
}

impl From<&shared::SongInfo> for SongInfo {
    fn from(song: &shared::SongInfo) -> Self {
        Self {
            id: song.id,
            song_name: song.song_name.clone(),
            singer: song.singer.clone(),
            duration: song.duration.clone(),
            duration_secs: song.duration_secs,
            song_path: song.song_path.clone(),
        }
    }
}

thread_local! {
    /// The shared core playback selection for this engine thread (one
    /// window), so the view only supplies the displayed queue and the
    /// current track. A signal would need a reactive runtime, which
    /// native calls from tests do not have.
    static SELECTION: std::cell::RefCell<zeedle_core::playback::PlaybackSelection<String>> =
        std::cell::RefCell::new(zeedle_core::playback::PlaybackSelection::default());
}

/// Rust-backed music library, tag reader and rodio audio engine.
#[module]
pub struct Music;

#[module]
impl Music {
    /// One step of the shared core selection over `queue` (track paths
    /// in displayed order, supplied by the view). The core state applies
    /// the history side effect itself; a negative result means no track.
    #[must_use]
    #[expect(clippy::needless_pass_by_value, reason = "NSH module arguments are owned")]
    pub fn step_track(
        queue: Vec<String>,
        current_path: String,
        mode: config::PlayMode,
        forward: bool,
    ) -> i32 {
        use zeedle_core::config::PlayMode;
        let mode = match mode {
            config::PlayMode::InOrder => PlayMode::InOrder,
            config::PlayMode::Random => PlayMode::Random,
            config::PlayMode::Recursive => PlayMode::Recursive,
        };
        let current = (!current_path.is_empty()).then_some(&current_path);
        SELECTION
            .with(|selection| selection.borrow_mut().step(&queue, current, mode, forward))
            .map_or(-1, |index| index as i32)
    }

    /// Record a directly chosen track in the shared core selection.
    pub fn record_track(path: String) {
        SELECTION.with(|selection| selection.borrow_mut().record(path));
    }

    /// Drop the selection history (the current song was replaced by an
    /// unrecorded preview, so the old cursor no longer describes it).
    pub fn reset_history() {
        SELECTION.with(|selection| selection.borrow_mut().reset());
    }

    /// NSH bundles only imports inside its app directory. Embed shared SVGs via Rust.
    #[must_use]
    #[expect(clippy::needless_pass_by_value, reason = "NSH module arguments are owned")]
    pub fn shared_svg(file: String) -> String {
        use base64::{Engine as _, engine::general_purpose::STANDARD};

        let bytes = if file == "cover.svg" {
            zeedle_assets::COVER_SVG
        } else {
            zeedle_assets::icon_svg(&file).unwrap_or_default().as_bytes()
        };
        format!("data:image/svg+xml;base64,{}", STANDARD.encode(bytes))
    }

    /// Queue a transport command. The status signal reports the worker's actual state.
    pub fn set_paused(paused: bool) {
        let _ = audio::set_paused(paused);
    }
    /// Scan one directory for supported music files and read their Lofty tags.
    pub async fn scan(directory: String) -> Vec<SongInfo> {
        let generation = {
            let mut state = library().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            state.generation = state.generation.wrapping_add(1);
            state.generation
        };
        // Native async functions are polled on the NSH engine thread.
        let songs =
            blocking(move || shared::scan(Path::new(&directory))).await.unwrap_or_else(|error| {
                log::error!("library scan worker failed: {error}");
                Vec::new()
            });
        let rows = songs.iter().map(SongInfo::from).collect();
        let mut state = library().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.generation != generation {
            return Vec::new();
        }
        state.songs = std::sync::Arc::new(songs);
        rows
    }

    /// Row indices into the latest scan, ordered without changing the playback queue.
    #[must_use]
    pub fn song_order(key: config::SortKey, ascending: bool) -> Vec<i32> {
        let field = match key {
            config::SortKey::BySongName => shared::SortField::Title,
            config::SortKey::BySinger => shared::SortField::Artist,
            config::SortKey::ByDuration => shared::SortField::Duration,
        };
        let songs = library_songs();
        shared::sorted_indices(&songs, field, ascending).into_iter().map(|i| i as i32).collect()
    }

    /// Matching row indices in descending relevance order.
    #[must_use]
    #[expect(clippy::needless_pass_by_value, reason = "NSH module arguments are owned")]
    pub fn matching_songs(query: String) -> Vec<i32> {
        let songs = library_songs();
        shared::search_indices(&songs, &query).into_iter().map(|i| i as i32).collect()
    }

    /// Record how long it took the initial window to become visible.
    pub fn log_first_screen_ready(elapsed_ms: u64) {
        log::info!("{}", first_screen_ready_message(elapsed_ms));
    }

    // The file reads and writes below block for as long as a tag parse or an
    // image decode takes, so they run through `blocking()` like `scan` does
    // instead of freezing the engine thread that an `async` member runs on.

    /// Load artwork, album and timed lyrics together.
    pub async fn track_details(path: String) -> TrackDetails {
        blocking(move || library::track_details(Path::new(&path))).await.unwrap_or_default()
    }

    /// Read the editable text tags from an audio file.
    pub async fn editor_metadata(path: String) -> EditorMetadata {
        blocking(move || library::editor_metadata(Path::new(&path))).await.unwrap_or_default()
    }

    /// Update the title, artist and album tags with Lofty.
    pub async fn update_metadata(
        path: String,
        title: String,
        artist: String,
        album: String,
        cover_path: String,
        lyrics_path: String,
    ) -> String {
        log::info!("updating metadata for {path}");
        blocking(move || {
            library::update_metadata(
                Path::new(&path),
                &title,
                &artist,
                &album,
                Path::new(&cover_path),
                Path::new(&lyrics_path),
            )
        })
        .await
        .unwrap_or_else(|error| error.to_string())
    }

    /// Preview a local PNG or JPEG file as an image data URL.
    pub async fn cover_file(path: String) -> String {
        blocking(move || {
            let Ok(bytes) = std::fs::read(path) else {
                return String::new();
            };
            library::image_data_url(&bytes).unwrap_or_default()
        })
        .await
        .unwrap_or_default()
    }

    /// Read and validate an external LRC file for the metadata editor.
    pub async fn lyrics_file(path: String) -> String {
        blocking(move || library::read_external_lyrics(Path::new(&path)).unwrap_or_default())
            .await
            .unwrap_or_default()
    }

    /// Delete a selected audio file. An empty result means it was deleted.
    pub async fn delete_song(path: String) -> String {
        log::info!("deleting song file: {path}");
        blocking(move || {
            std::fs::remove_file(&path).map_or_else(
                |error| {
                    log::error!("failed to delete {path}: {error}");
                    error.to_string()
                },
                |()| String::new(),
            )
        })
        .await
        .unwrap_or_else(|error| error.to_string())
    }

    /// The default Music directory for this user.
    #[must_use]
    pub fn default_directory() -> String {
        library::default_music_dir()
    }

    /// Start or replace the current track with rodio.
    pub fn play(path: String) {
        log::info!("request to play: {path}");
        audio::play(path, true);
    }

    /// Load the selected track without starting playback.
    pub fn load(path: String) {
        log::info!("request to load: {path}");
        audio::play(path, false);
    }

    /// Stop playback and clear the active source.
    pub fn stop() {
        audio::stop();
    }

    /// Seek to a position in seconds.
    pub fn seek(seconds: f32) {
        log::debug!("request to seek to {seconds}s");
        audio::seek(seconds);
    }

    /// Change playback volume between zero and one.
    pub fn set_volume(volume: f32) {
        let volume = volume.clamp(0.0, 1.0);
        log::info!("volume changed to {volume}");
        audio::set_volume(volume);
    }

    /// Enable or disable the FFT spectrum view.
    pub fn set_spectrum_enabled(enabled: bool) {
        log::info!("spectrum display set to {enabled}");
        audio::set_spectrum_enabled(enabled);
    }

    /// One snapshot of the audio worker: position, duration, pause state,
    /// volume, last error and the spectrum bars. The page reads the signals
    /// below; this is for tests and diagnostics that want values at once.
    #[must_use]
    pub fn state() -> PlaybackState {
        let s = audio::snapshot();
        PlaybackState {
            position: s.position,
            duration: s.duration,
            paused: s.paused,
            volume: s.volume,
            error: s.error,
            spectrum: s.spectrum,
            completed: s.completed,
        }
    }

    /// The transport the audio worker reports. TSX gets a tracked accessor:
    /// reading it in JSX re-renders when the pause state, the duration or the
    /// error changes, and Rust writes it — there is no poll.
    pub fn status(_cx: &mut ModuleCx) -> Signal<PlaybackStatus> {
        start_playback_pump();
        global::<PlaybackStatus>()
    }

    /// The playback position in seconds, ten times a second, as its own
    /// signal so a change of it re-renders the progress bar alone.
    pub fn position(_cx: &mut ModuleCx) -> Signal<f32> {
        start_playback_pump();
        global::<f32>()
    }

    /// The 48 spectrum bars, each between zero and one.
    pub fn spectrum(_cx: &mut ModuleCx) -> Signal<Vec<f32>> {
        start_playback_pump();
        let signal = global::<Vec<f32>>();
        // The bars are drawn before the pump's first turn: give the page the
        // flat spectrum of that instant, not an empty row of no height.
        if signal.with_untracked(Vec::is_empty) {
            signal.set(audio::spectrum_now());
        }
        signal
    }

    /// Dismiss the audio worker's last error (the error bar was pressed).
    pub fn clear_error(_cx: &mut ModuleCx) {
        audio::clear_error();
        publish_playback();
    }
}

/// The playback signals are copied from the audio worker's state while the
/// engine runs: the worker is not on the engine thread, so it cannot write
/// them itself, and nothing in JS polls it.
fn start_playback_pump() {
    let pump = global::<PlaybackPump>();
    if pump.get_untracked().running {
        return;
    }
    pump.update(|pump| pump.running = true);
    spawn(async {
        loop {
            timer(PLAYBACK_POLL).await;
            publish_playback();
        }
    });
}

/// How often the worker's state is copied into the signals: shorter than the
/// 80 ms at which the worker itself moves, so no move is missed, and a tenth
/// of the progress bar's motion the display shows.
const PLAYBACK_POLL: Duration = Duration::from_millis(100);

/// Whether the pump task of this engine started (`global` is one per engine,
/// so an app opened twice in a test process pumps twice).
#[derive(Default, Clone, PartialEq)]
struct PlaybackPump {
    running: bool,
}

fn publish_playback() {
    let state = audio::snapshot();
    set_if_changed(
        global::<PlaybackStatus>(),
        PlaybackStatus {
            paused: state.paused,
            duration: state.duration,
            error: state.error,
            completed: state.completed,
        },
    );
    set_if_changed(global::<f32>(), state.position);
    set_if_changed(global::<Vec<f32>>(), state.spectrum);
}

/// A `global` signal notifies on every write; this one writes only a change,
/// so a paused player wakes no JS at all.
fn set_if_changed<T: PartialEq + 'static>(signal: Signal<T>, value: T) {
    if signal.with_untracked(|current| current != &value) {
        signal.set(value);
    }
}

/// Check/download state that outlives a single call. A mutex (not a signal)
/// because the check and download threads are plain OS threads, like the
/// library state above: the pump below copies the status into the signal
/// while the engine runs.
#[derive(Default)]
struct UpdateRuntimeState {
    status: UpdateStatus,
    available: Option<zeedle_core::update::ReleaseInfo>,
    installer: Option<PathBuf>,
}

static UPDATE_RUNTIME: std::sync::OnceLock<std::sync::Mutex<UpdateRuntimeState>> =
    std::sync::OnceLock::new();

fn lock_update_runtime() -> std::sync::MutexGuard<'static, UpdateRuntimeState> {
    UPDATE_RUNTIME
        .get_or_init(|| std::sync::Mutex::new(UpdateRuntimeState::default()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn format_mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
}

/// Persist just the update fields into the shared config file, leaving every
/// other field at its latest on-disk value — the same load-mutate-save the
/// Slint frontend does, so a check finishing while TSX saves other settings
/// cannot revert them.
fn persist_update_fields(last_checked: Option<u64>, skipped_version: Option<&str>) {
    let mut cfg = config::Config::load();
    if let Some(value) = last_checked {
        cfg.last_update_check = value;
    }
    if let Some(value) = skipped_version {
        cfg.skipped_update_version = value.to_string();
    }
    if let Err(error) = cfg.save() {
        log::error!("failed to save update settings: {error}");
    }
}

#[cfg(windows)]
fn finish_update_check(
    result: Result<zeedle_core::update::UpdateOutcome, zeedle_core::update::UpdateError>,
    manual: bool,
    respect_skipped: bool,
) {
    use zeedle_core::update::UpdateOutcome;

    let now = zeedle_core::update::now_unix();
    persist_update_fields(Some(now), None);
    let skipped_version = config::Config::load().skipped_update_version;
    let mut runtime = lock_update_runtime();
    runtime.status.last_checked = now;
    runtime.status.error.clear();
    match result {
        Ok(UpdateOutcome::UpToDate) => {
            runtime.status.state = if manual {
                UPDATE_UP_TO_DATE
            } else {
                UPDATE_IDLE
            };
        }
        Ok(UpdateOutcome::Available(info)) => {
            let skipped =
                respect_skipped && !skipped_version.is_empty() && skipped_version == info.version;
            runtime.status.version.clone_from(&info.version);
            runtime.status.url.clone_from(&info.html_url);
            runtime.available = Some(info);
            runtime.status.state = if skipped {
                UPDATE_IDLE
            } else {
                UPDATE_AVAILABLE
            };
            if skipped {
                log::info!("update {} available but skipped by the user", runtime.status.version);
            }
        }
        Err(error) => {
            if manual {
                runtime.status.state = UPDATE_FAILED;
                runtime.status.error = error.to_string();
            } else {
                runtime.status.state = UPDATE_IDLE;
                log::warn!("automatic update check failed: {error}");
            }
        }
    }
}

/// Run one blocking check on a plain thread (Windows only, as in every
/// frontend for now). Automatic checks wait about three seconds first so
/// startup never waits on the network, and respect a skipped version;
/// manual checks do neither.
fn spawn_update_check(manual: bool) {
    #[cfg(windows)]
    {
        {
            let mut runtime = lock_update_runtime();
            runtime.status.state = UPDATE_CHECKING;
            runtime.status.error.clear();
        }
        let respect_skipped = !manual;
        std::thread::spawn(move || {
            if !manual {
                std::thread::sleep(Duration::from_millis(3000));
            }
            let result =
                zeedle_core::update::check_for_update(UPDATE_GUI_ID, env!("CARGO_PKG_VERSION"));
            finish_update_check(result, manual, respect_skipped);
        });
    }
    #[cfg(not(windows))]
    {
        let _ = manual;
    }
}

/// Kick off the throttled automatic check (Windows only, via
/// `spawn_update_check`'s gate).
fn maybe_auto_check() {
    let cfg = config::Config::load();
    if cfg.check_for_updates
        && zeedle_core::update::should_auto_check(
            zeedle_core::update::now_unix(),
            cfg.last_update_check,
        )
    {
        spawn_update_check(false);
    }
}

/// Download the available release on a plain thread, reporting progress
/// (throttled to whole percents, as the Slint frontend does) through the
/// shared runtime; the pump carries it to TSX.
fn start_update_download() {
    let (info, dest) = {
        let mut runtime = lock_update_runtime();
        if runtime.status.state == UPDATE_DOWNLOADING {
            return;
        }
        let Some(info) = runtime.available.clone() else {
            return;
        };
        runtime.status.state = UPDATE_DOWNLOADING;
        runtime.status.progress = 0.0;
        runtime.status.progress_text = format!("0.0 MB / {}", format_mb(info.asset_size));
        runtime.status.error.clear();
        let dest = zeedle_core::update::download_path_for(&info);
        (info, dest)
    };
    std::thread::spawn(move || {
        let mut last_percent: i32 = -1;
        let result = zeedle_core::update::download_update(&info, &dest, |downloaded, total| {
            let percent = downloaded
                .saturating_mul(100)
                .checked_div(total)
                .and_then(|value| i32::try_from(value).ok())
                .unwrap_or(0);
            if percent == last_percent {
                return;
            }
            last_percent = percent;
            let text =
                format!("{} / {} ({}%)", format_mb(downloaded), format_mb(total), percent.max(0));
            let mut runtime = lock_update_runtime();
            runtime.status.progress = percent.max(0) as f32;
            runtime.status.progress_text = text;
        });
        let mut runtime = lock_update_runtime();
        match result {
            Ok(path) => {
                runtime.installer = Some(path);
                runtime.status.progress = 100.0;
                runtime.status.state = UPDATE_DOWNLOADED;
            }
            Err(error) => {
                runtime.status.state = UPDATE_FAILED;
                runtime.status.error = error.to_string();
            }
        }
    });
}

fn skip_current_update() {
    let version = lock_update_runtime().status.version.clone();
    if version.is_empty() {
        return;
    }
    persist_update_fields(None, Some(&version));
    lock_update_runtime().status.state = UPDATE_IDLE;
    log::info!("update {version} skipped by the user");
}

/// Stop playback and launch the downloaded installer. An empty result means
/// it launched; the TSX caller then quits for real (bypassing close-to-tray)
/// so the installer can replace the application files. On failure the
/// shared status goes failed, as the Slint frontend's install callback does.
fn install_downloaded_update() -> String {
    let Some(path) = lock_update_runtime().installer.clone() else {
        return "The update has not been downloaded.".to_string();
    };
    audio::stop();
    match zeedle_core::update::launch_installer(&path) {
        Ok(()) => {
            log::info!("installer launched, quitting so it can replace the app");
            String::new()
        }
        Err(error) => {
            let message = error.to_string();
            let mut runtime = lock_update_runtime();
            runtime.status.state = UPDATE_FAILED;
            runtime.status.error.clone_from(&message);
            message
        }
    }
}

/// Whether the update pump task of this engine started (one per engine, as
/// with `PlaybackPump`).
#[derive(Default, Clone, PartialEq)]
struct UpdatePump {
    running: bool,
}

/// The update status is copied from the shared runtime while the engine
/// runs: the check/download threads are not on the engine thread, so they
/// cannot write the signal themselves, and nothing in JS polls it. Starting
/// the pump kicks off the automatic check, once per engine.
fn start_update_pump() {
    let pump = global::<UpdatePump>();
    if pump.get_untracked().running {
        return;
    }
    pump.update(|pump| pump.running = true);
    spawn(async {
        loop {
            timer(UPDATE_POLL).await;
            publish_update();
        }
    });
    maybe_auto_check();
}

/// How often the shared runtime is copied into the signal: the status only
/// moves on a check finishing or a whole download percent, so a tenth of a
/// second loses nothing.
const UPDATE_POLL: Duration = Duration::from_millis(100);

fn publish_update() {
    let snapshot = lock_update_runtime().status.clone();
    set_if_changed(global::<UpdateStatus>(), snapshot);
}
