mod config;
mod editor;
#[allow(dead_code)]
mod library;
#[cfg(windows)]
mod media;
mod persistence;
mod player;
mod scenes;
mod types;
mod ui;
#[cfg(windows)]
mod update;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use config::{Config, PlayMode, SortKey};
use editor::Dialog;
use rune::{
    AppHandle, AppSpec, Key, KeyEvent, MediaKey, Pixels, TextEdit, Tray, TrayEvent, TrayIcon,
    TrayItem, TraySpec, Tx,
};
use types::*;
use zeedle_core::{audio, playback::PlaybackSelection, spectrum};

const COVER: &[u8] = zeedle_assets::COVER_PNG;
fn pixels(bytes: &[u8]) -> Option<Pixels> {
    let img = image::load_from_memory(bytes).ok()?.thumbnail(480, 480).into_rgba8();
    Some(Pixels::from_rgba(img.width(), img.height(), img.into_raw()))
}
fn artwork(url: &str) -> Option<Pixels> {
    use base64::Engine;
    pixels(&base64::engine::general_purpose::STANDARD.decode(url.split_once(',')?.1).ok()?)
}

#[derive(Default)]
enum Seek {
    #[default]
    Idle,
    Drag(f32),
    Pending(f32, f64),
}
#[derive(Default)]
enum Volume {
    #[default]
    Hidden,
    Hover,
    Drag(f32),
}

// Update flow (Windows only), mirroring the Slint frontend's legend.
#[cfg(windows)]
const UPDATE_GUI_ID: &str = "rune";
#[cfg(windows)]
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
#[cfg(windows)]
const UPDATE_FAILED: i32 = 6;

struct State {
    #[cfg(windows)]
    media: Option<media::Session>,
    album: String,
    writer: Option<persistence::Writer>,
    app: Option<AppHandle<State>>,
    cfg: Config,
    logo: Pixels,
    art: Option<Pixels>,
    words: HashMap<&'static str, &'static str>,
    songs: Vec<SongInfo>,
    order: Vec<usize>,
    results: Vec<usize>,
    current: Option<usize>,
    attempts: rune::machine::Seq,
    scan_id: rune::machine::Attempt,
    loading: bool,
    pulse: f32,
    query: TextEdit,
    history: PlaybackSelection<String>,
    lyrics: Vec<LyricItem>,
    last_line: Option<usize>,
    manual_until: f64,
    ignore_until: f64,
    playing: bool,
    loaded: bool,
    completed: u32,
    bars: Vec<f32>,
    seek: Seek,
    volume: Volume,
    poll_until: f64,
    next_sample: f64,
    dialog: Dialog,
    error: String,
    tray: bool,
    #[cfg(windows)]
    update_status: i32,
    #[cfg(windows)]
    update_available: Option<zeedle_core::update::ReleaseInfo>,
    #[cfg(windows)]
    update_installer: Option<PathBuf>,
    #[cfg(windows)]
    update_progress: i32,
    #[cfg(windows)]
    update_progress_text: String,
    #[cfg(windows)]
    update_error: String,
}
impl State {
    fn new(mut cfg: Config) -> Self {
        cfg.volume = cfg.volume.clamp(0., 1.);
        cfg.current_page = cfg.current_page.clamp(0, 4);
        if cfg.lang == "zh-CN" {
            cfg.lang = "zh".into()
        }
        if !matches!(cfg.lang.as_str(), "zh" | "en" | "es" | "fr" | "de" | "ru") {
            cfg.lang = "en".into()
        }
        let mut s = Self {
            #[cfg(windows)]
            media: None,
            album: String::new(),
            writer: None,
            app: None,
            cfg,
            logo: pixels(COVER).unwrap(),
            art: None,
            words: HashMap::new(),
            songs: vec![],
            order: vec![],
            results: vec![],
            current: None,
            attempts: rune::machine::Seq::default(),
            scan_id: rune::machine::Attempt::default(),
            loading: false,
            pulse: 0.,
            query: TextEdit::new(""),
            history: PlaybackSelection::default(),
            lyrics: vec![],
            last_line: None,
            manual_until: 0.,
            ignore_until: 0.,
            playing: false,
            loaded: false,
            completed: 0,
            bars: vec![],
            seek: Seek::Idle,
            volume: Volume::Hidden,
            poll_until: 0.,
            next_sample: f64::INFINITY,
            dialog: Dialog::None,
            error: String::new(),
            tray: false,
            #[cfg(windows)]
            update_status: UPDATE_IDLE,
            #[cfg(windows)]
            update_available: None,
            #[cfg(windows)]
            update_installer: None,
            #[cfg(windows)]
            update_progress: 0,
            #[cfg(windows)]
            update_progress_text: String::new(),
            #[cfg(windows)]
            update_error: String::new(),
        };
        s.translate();
        s
    }
    fn translate(&mut self) {
        let lang = if self.cfg.lang == "zh" {
            "zh-CN"
        } else {
            &self.cfg.lang
        };
        self.words.clear();
        let mut key = "";
        for line in include_str!("../locales/app.yml").lines() {
            if line.starts_with('"') {
                key = line.trim_end_matches(':').trim_matches('"')
            } else if let Some((code, value)) = line.trim().split_once(": ")
                && code == lang
            {
                self.words.insert(key, value.trim_matches('"'));
            }
        }
    }
    fn t(&self, k: &'static str) -> &'static str {
        self.words.get(k).copied().unwrap_or(k)
    }
    fn navigate(&mut self, page: i32, tx: &mut Tx) {
        tx.blur();
        self.cfg.current_page = page;
        self.volume = Volume::Hidden;
        if page == 0 {
            tx.scroll_to_instant("gallery", 0., self.cfg.gallery_viewport_y)
        }
        if page == 2 {
            self.ignore_until = tx.clock() + 0.5;
            self.manual_until = 0.;
            self.last_line = None;
            self.follow(tx)
        }
    }
    fn background<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> T + Send + 'static,
        done: impl FnOnce(&mut State, T, &mut Tx) + Send + 'static,
    ) {
        if let Some(handle) = self.app.clone()
            && let Err(e) = rune::task::spawn("zeedle-io", move || {
                let value = job();
                handle.update(move |s, tx| done(s, value, tx));
            })
        {
            log::error!("worker unavailable: {e}");
        }
    }
    fn scan(&mut self) {
        self.scan_id = self.attempts.next();
        let id = self.scan_id;
        let path = self.cfg.song_dir.clone();
        self.loading = true;
        self.next_sample = 0.;
        self.error.clear();
        self.background(
            move || library::scan(&path),
            move |s, songs, tx| {
                if s.scan_id != id {
                    return;
                }
                tx.instant();
                log::info!("applying library scan: {} songs", songs.len());
                s.loading = false;
                let path = s
                    .cfg
                    .current_song_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().replace('\\', "/"));
                let found =
                    songs.iter().position(|song| Some(song.song_path.replace('\\', "/")) == path);
                let keep = s.loaded && found.is_some();
                if !keep && s.loaded {
                    // Replaced by an unrecorded preview: start over.
                    s.history.reset();
                    s.stop()
                }
                s.songs = songs;
                if s.cfg.sort_key == SortKey::BySongName && s.cfg.sort_ascending {
                    s.order = (0..s.songs.len()).collect();
                    s.search();
                } else {
                    s.sort();
                }
                s.current = found.or_else(|| s.songs.first().map(|_| 0));
                if let Some(i) = s.current {
                    if keep {
                        s.details(i)
                    } else {
                        let resume = if found.is_some() {
                            s.cfg.progress
                        } else {
                            0.
                        };
                        s.load(i, false, false, tx);
                        if resume > 0. {
                            s.seek_to(resume, tx)
                        }
                    }
                } else {
                    s.stop();
                    s.cfg.current_song_path = None;
                    s.lyrics.clear();
                    s.art = None
                }
                if s.cfg.current_page == 0 {
                    tx.scroll_to_instant("gallery", 0., s.cfg.gallery_viewport_y)
                }
            },
        );
    }
    fn close(&self, tx: &mut Tx) {
        if self.cfg.close_to_tray
            && self.tray
            && let Some(h) = &self.app
        {
            self.save();
            h.hide()
        } else {
            tx.close_window()
        }
    }
    fn save(&self) {
        if self.app.is_none() {
            return;
        }
        let mut cfg = self.cfg.clone();
        cfg.progress = self.position();
        if let Some(writer) = &self.writer {
            writer.flush(cfg)
        }
    }
}

fn set_icon() {
    if let Err(e) = rune::set_app_icon(COVER) {
        log::warn!("window icon: {e}")
    }
}

pub fn run() {
    let headless = std::env::args().any(|a| {
        matches!(
            a.as_str(),
            "--snap"
                | "--script"
                | "--scene"
                | "--tree"
                | "--strip"
                | "--video"
                | "--list-scenes"
                | "--trace"
                | "--html"
                | "--list-windows"
                | "--help"
        )
    });
    let _guard = if headless {
        None
    } else {
        let guard = single_instance::SingleInstance::new("Zeedle Rune")
            .expect("create single-instance guard");
        if !guard.is_single() {
            return;
        }
        zeedle_core::logger::init_default_logger(None);
        zeedle_core::set_app_identity("dev.zeedle.rune");
        #[cfg(not(target_os = "macos"))]
        set_icon();
        rune::set_app_id("dev.zeedle.rune");
        Some(guard)
    };
    let mut state = State::new(if headless {
        Config::default()
    } else {
        Config::load()
    });
    let menu = vec![
        TrayItem::action("open", state.t("Show window")),
        TrayItem::action("scan", state.t("Rescan songs")),
        TrayItem::Separator,
        TrayItem::action("quit", state.t("Exit")),
    ];
    state.loading = !headless;
    let tray_pixels = state
        .logo
        .with_rgba(|w, h, rgba| image::RgbaImage::from_raw(w, h, rgba.to_vec()).unwrap())
        .unwrap();
    let spec = AppSpec {
        min_size: Some((850., 500.)),
        families: ("Microsoft YaHei UI", "Consolas"),
        poll: Some(State::poll),
        on_key: Some(State::key),
        scenes: scenes::SCENES,
        ..AppSpec::new("Zeedle Rune", (900., 510.), || State::new(Config::default()), ui::view)
    };
    let app = spec
        .with_state(state)
        .titlebar(rune::Titlebar::new(40.).controls(false))
        .media_keys()
        .centered();
    // Use native glyph hinting for small YaHei UI text at Windows display scales.
    #[cfg(windows)]
    let app = app.font_smoothing(rune::FontSmoothing::DirectWrite);
    if headless {
        app.run();
        return;
    }
    let handle = app.handle();
    let tray_handle = handle.clone();
    let img = image::imageops::thumbnail(&tray_pixels, 32, 32);
    drop(tray_pixels);
    let create_tray = move || {
        Tray::new(
            TraySpec::new(
                "dev.zeedle.rune",
                "Zeedle Rune",
                TrayIcon::rgba(img.width(), img.height(), img.into_raw()),
            )
            .menu(menu),
            move |event| match event {
                TrayEvent::Activate {
                    ..
                } => tray_handle.open(),
                TrayEvent::Menu(id) => match id.as_str() {
                    "open" => tray_handle.open(),
                    "scan" => tray_handle.update(|s, _| s.scan()),
                    "quit" => tray_handle.update(|s, tx| {
                        s.save();
                        tx.quit()
                    }),
                    _ => {}
                },
                _ => {}
            },
        )
    };
    #[cfg(not(target_os = "macos"))]
    let tray = create_tray();
    #[cfg(not(target_os = "macos"))]
    let mut install_tray = Some({
        let available = tray.is_ok();
        move || available
    });
    #[cfg(target_os = "macos")]
    let tray = std::sync::Arc::new(std::sync::Mutex::new(None));
    #[cfg(target_os = "macos")]
    let mut install_tray = {
        let slot = tray.clone();
        Some(move || {
            // AppKit must be ready before decoding the icon or creating a status item.
            set_icon();
            let result = create_tray();
            let available = result.is_ok();
            *slot.lock().unwrap() = result.ok();
            available
        })
    };
    #[cfg(windows)]
    let session_handle = handle.clone();
    app.keep_running()
        .on_window(move |window| {
            #[cfg(not(windows))]
            let _ = &window;
            #[cfg(windows)]
            {
                let m = media::Session::new(window, session_handle.clone());
                session_handle.update(move |s, _| {
                    s.media = m;
                    s.sync_media()
                });
            }
        })
        .on_ready(move |_| {
            let Some(install) = install_tray.take() else {
                return;
            };
            let available = install();
            let h = handle.clone();
            handle.update(move |s, tx| {
                s.writer = Some(persistence::Writer::start(s.cfg.clone()));
                s.tray = available;
                s.app = Some(h);
                tx.instant();
                s.scan();
                #[cfg(windows)]
                s.maybe_auto_check(tx);
            });
        })
        .on_close_request(|s, _| {
            if s.cfg.close_to_tray
                && s.tray
                && let Some(h) = &s.app
            {
                s.save();
                h.hide();
                rune::CloseResponse::Defer
            } else {
                rune::CloseResponse::Close
            }
        })
        .on_close(|s, tx| {
            s.save();
            tx.quit()
        })
        .run();
    drop(tray)
}

#[cfg(test)]
mod tests;
