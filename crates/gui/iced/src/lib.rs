use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

mod editor;
mod media;
mod tray;
mod ui;
use iced::{Subscription, Task, keyboard, window};
use media::Details;
use zeedle_core::{
    audio,
    config::Settings,
    library::{self, SongInfo, SortField},
};

type Config = Settings<String, String>;

// Coalesce worker updates between UI polls. A paused player normally has no work.
static AUDIO_CHANGED: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Refresh {
    Animation,
    Spectrum,
    Progress,
    Idle,
    Tray(u32),
}

impl Refresh {
    fn interval(self) -> Duration {
        Duration::from_millis(match self {
            Self::Animation => 16,
            Self::Spectrum => 80,
            Self::Progress => 160,
            Self::Idle | Self::Tray(_) => 250,
        })
    }

    fn needs_tick(self) -> bool {
        match self {
            Self::Idle => AUDIO_CHANGED.swap(false, Ordering::Relaxed),
            Self::Tray(completed) => audio::completion_count() != completed,
            _ => true,
        }
    }
}

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    zeedle_core::logger::init_default_logger(None);
    zeedle_core::set_app_identity("dev.zeedle.iced");
    let instance = single_instance::SingleInstance::new("Zeedle Iced")?;
    if instance.is_single() {
        let logo = image::load_from_memory(zeedle_assets::COVER_PNG)?.into_rgba8();
        let (width, height) = logo.dimensions();
        iced::application(Player::boot, Player::update, Player::view)
            .title("Zeedle Iced")
            .settings(iced::Settings {
                id: Some("dev.zeedle.iced".into()),
                antialiasing: false,
                vsync: true,
                ..Default::default()
            })
            .window(window::Settings {
                position: window::Position::Centered,
                icon: Some(window::icon::from_rgba(logo.into_raw(), width, height)?),
                size: (900., 510.).into(),
                min_size: Some((850., 500.).into()),
                decorations: false,
                transparent: true,
                exit_on_close_request: false,
                ..Default::default()
            })
            .default_font(ui::FONT)
            .theme(|p: &Player| app_theme(p.config.light_ui))
            .subscription(Player::subscription)
            .run()?;
    }
    Ok(())
}

/// NSH animates the sidebar with LayoutAnimation on toggle: the width
/// layout update eases out over 200ms while appearing/disappearing labels
/// fade over 120ms. Iced has no layout animation, so we interpolate here
/// and drive it from Tick while `sidebar_anim` is active.
#[derive(Clone, Copy)]
struct SidebarAnim {
    from_width: f32,
    to_width: f32,
    from_labels: f32,
    to_labels: f32,
    start: Instant,
}

fn ease_out(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    1. - (1. - t).powi(3)
}

#[derive(Default)]
struct Player {
    persist: bool,
    dialog: Option<editor::Dialog>,
    tray: Option<tray::Tray>,
    details: Arc<Details>,
    volume_open: bool,
    volume_preview: Option<f32>,
    history: Vec<usize>,
    future: Vec<usize>,
    hover: Option<usize>,
    preview: Option<f32>,
    search_y: f32,
    viewport_height: f32,
    last_auto_lyric: usize,
    lyrics_last_offset: Option<f32>,
    lyrics_manual_until: Option<Instant>,
    lyrics_ignore_until: Option<Instant>,
    volume_left: bool,
    sidebar_width: f32,
    sidebar_labels: f32,
    sidebar_anim: Option<SidebarAnim>,
    maximized: bool,
    title_hover: Option<u8>,
    tray_initialized: bool,
    hidden: bool,

    config: Config,
    tracks: Arc<Vec<SongInfo>>,
    visible: Vec<usize>,
    current: Option<usize>,
    query: String,
    state: audio::PlaybackState,
    loading: bool,
}

#[derive(Clone, Debug)]
enum Message {
    Dialog(editor::Action),
    Shortcut(Box<Message>),
    Ignored,
    Page(i32),
    Scrolled(bool, f32),
    LyricsScrolled(f32),
    Resized(f32),
    Expand,
    Theme,
    SystemTheme(bool),
    Follow,
    Spectrum,
    Language(&'static str),
    Show,
    Quit,
    KeepTray,
    VolumePanel(bool),
    VolumeCommit,
    Sort(&'static str, SortField),
    Mode(bool),
    Hover(Option<usize>),
    TitleHover(Option<u8>),
    Drag,
    Maximize,
    Minimize,
    Close,
    Link(&'static str),
    Details(String, Arc<Details>),
    Jump(bool),
    Preview(f32),
    Commit,

    Choose,
    Folder(Option<PathBuf>),
    Loaded(PathBuf, Arc<Vec<SongInfo>>),
    Search(String),
    Play(usize),
    Toggle,
    Step(bool),
    Seek(f32),
    Volume(f32),
    Tick,
}

fn adjacent(current: Option<usize>, len: usize, next: bool) -> Option<usize> {
    if len == 0 {
        return None;
    }
    Some(match (current, next) {
        (None, true) => 0,
        (None | Some(0), false) => len - 1,
        (Some(i), true) => (i + 1) % len,
        (Some(i), false) => i - 1,
    })
}

fn matches(tracks: &[SongInfo], query: &str) -> Vec<usize> {
    if query.trim().is_empty() {
        (0..tracks.len()).collect()
    } else {
        library::search_indices(tracks, query)
    }
}

/// Scroll offset that puts line (active - 5) at the top, as NSH's
/// scrollToIndex does: content has 4px top padding, rows are 40px, and
/// `active_count` is a partition count (active index + 1).
fn lyric_scroll_y(active_count: usize) -> f32 {
    4. + active_count.saturating_sub(1).saturating_sub(5) as f32 * 40.
}

fn timestamp(seconds: f32) -> String {
    let s = seconds as u32;
    format!("{:02}:{:02}", s / 60, s % 60)
}

/// The app theme: stock Light/Dark palettes with a transparent background,
/// so the compositor's clear color is transparent and the rounded window
/// frame drawn in view() really cuts the corners out of the (transparent)
/// OS window. Widgets that rely on theme-derived colors are restyled
/// explicitly (scrollbar thumb, text inputs).
fn app_theme(light: bool) -> iced::Theme {
    let (name, base) = if light {
        ("light", iced::Theme::Light)
    } else {
        ("dark", iced::Theme::Dark)
    };
    let mut palette = base.palette();
    palette.background = iced::Color::TRANSPARENT;
    iced::Theme::custom(name, palette)
}

fn system_light() -> bool {
    matches!(dark_light::detect(), Ok(dark_light::Mode::Light))
}
impl Player {
    fn active_line(&self) -> usize {
        self.details
            .lines
            .partition_point(|(t, _)| *t <= self.preview.unwrap_or(self.state.position))
    }
    /// Current (possibly animating) sidebar width and label opacity. Before
    /// boot initializes them, fall back to the persisted expanded state.
    fn sidebar_state(&self) -> (f32, f32) {
        if self.sidebar_anim.is_some() || self.sidebar_width > 0. {
            (self.sidebar_width, self.sidebar_labels)
        } else if self.config.sidebar_expanded {
            (200., 1.)
        } else {
            (54., 0.)
        }
    }
    fn advance_sidebar(&mut self) {
        let Some(anim) = self.sidebar_anim else {
            return;
        };
        let elapsed = anim.start.elapsed().as_secs_f32();
        self.sidebar_width =
            anim.from_width + (anim.to_width - anim.from_width) * ease_out(elapsed / 0.2);
        self.sidebar_labels =
            anim.from_labels + (anim.to_labels - anim.from_labels) * ease_out(elapsed / 0.12);
        if elapsed >= 0.2 {
            self.sidebar_width = anim.to_width;
            self.sidebar_labels = anim.to_labels;
            self.sidebar_anim = None;
        }
    }
    /// NSH's autoScrollLyrics: only while playing, never within 5s of a
    /// manual scroll, and only when the active line actually changed. The
    /// 350ms ignore window keeps the resulting on_scroll events from being
    /// mistaken for manual scrolling.
    fn autoscroll_lyrics(&mut self) -> Task<Message> {
        if self.config.current_page != 2 || self.state.paused {
            return Task::none();
        }
        let now = Instant::now();
        if self.lyrics_manual_until.is_some_and(|until| now < until) {
            return Task::none();
        }
        let active = self.active_line();
        if active == 0 || active == self.last_auto_lyric {
            return Task::none();
        }
        self.last_auto_lyric = active;
        self.lyrics_ignore_until = Some(now + Duration::from_millis(350));
        iced::widget::operation::scroll_to(
            "lyrics",
            iced::widget::scrollable::AbsoluteOffset {
                x: 0.,
                y: lyric_scroll_y(active),
            },
        )
    }
    fn refresh(&self) -> Refresh {
        if self.hidden {
            Refresh::Tray(self.state.completed)
        } else if self.sidebar_anim.is_some() {
            Refresh::Animation
        } else if self.state.paused && self.tray_initialized {
            Refresh::Idle
        } else if self.config.show_spectrum {
            Refresh::Spectrum
        } else {
            Refresh::Progress
        }
    }

    fn subscription(&self) -> Subscription<Message> {
        use keyboard::key::Named;
        let refresh = self.refresh();
        Subscription::batch([
            window::resize_events().map(|(_, size)| Message::Resized(size.height)),
            window::close_requests().map(|_| Message::Close),
            // Filter before dispatch: even a no-op message causes Iced to rebuild the view.
            iced::time::every(refresh.interval()).with(refresh).filter_map(|(refresh, _)| {
                (refresh.needs_tick() || tray::has_events()).then_some(Message::Tick)
            }),
            if self.config.follow_system_theme && !self.hidden {
                iced::time::every(Duration::from_secs(1)).with(self.config.light_ui).filter_map(
                    |(current, _)| {
                        let light = system_light();
                        (current != light).then_some(Message::SystemTheme(light))
                    },
                )
            } else {
                Subscription::none()
            },
            iced::event::listen_with(|event, status, _| {
                if status == iced::event::Status::Captured {
                    return None;
                }
                if let iced::Event::Keyboard(keyboard::Event::KeyPressed {
                    key: keyboard::Key::Named(k),
                    ..
                }) = event
                {
                    Some(Message::Shortcut(Box::new(match k {
                        Named::F1 => Message::Page(0),
                        Named::F2 => Message::Page(1),
                        Named::F3 => Message::Page(2),
                        Named::F4 => Message::Page(3),
                        Named::F5 => Message::Page(4),
                        Named::ArrowLeft => Message::Jump(false),
                        Named::ArrowRight => Message::Jump(true),
                        Named::ArrowUp => Message::Step(false),
                        Named::ArrowDown => Message::Step(true),
                        Named::Space => Message::Toggle,
                        _ => return None,
                    })))
                } else {
                    None
                }
            }),
        ])
    }
    fn boot() -> (Self, Task<Message>) {
        let mut config = Config::load();
        if config.play_mode.is_empty() {
            config.play_mode = "InOrder".into();
        }
        if config.sort_key.is_empty() {
            config.sort_key = "BySongName".into();
        }
        if config.follow_system_theme {
            config.light_ui = system_light();
        }
        audio::set_spectrum_enabled(config.show_spectrum);
        audio::set_volume(config.volume);
        let folder = config.song_dir.clone();
        let mut player = Self::default();
        player.config = config;
        player.sidebar_width = if player.config.sidebar_expanded {
            200.
        } else {
            54.
        };
        player.sidebar_labels = if player.config.sidebar_expanded {
            1.
        } else {
            0.
        };
        player.persist = true;
        audio::set_waker(Arc::new(|| AUDIO_CHANGED.store(true, Ordering::Relaxed)));
        player.state = audio::snapshot();
        let task = player.update(Message::Folder(Some(folder)));
        (player, task)
    }

    fn play(&mut self, i: usize, autoplay: bool) -> Task<Message> {
        self.preview = None;
        self.details = Arc::default();
        self.last_auto_lyric = 0;
        self.lyrics_last_offset = None;
        self.current = Some(i);
        let path = self.tracks[i].song_path.clone();
        audio::play(path.clone(), autoplay);
        Self::load_details(path)
    }
    fn load_details(path: String) -> Task<Message> {
        Task::perform(
            async move {
                let source = path.clone();
                let data = tokio::task::spawn_blocking(move || media::read(&source))
                    .await
                    .unwrap_or_default();
                (path, Arc::new(data))
            },
            |(path, data)| Message::Details(path, data),
        )
    }

    fn step(&mut self, next: bool) -> Task<Message> {
        if let Some(mut i) = adjacent(self.current, self.tracks.len(), next) {
            if let Some(old) = self.current {
                if self.config.play_mode == "Random" {
                    if next {
                        self.history.push(old);
                        i = self
                            .future
                            .pop()
                            .unwrap_or_else(|| rand::random_range(0..self.tracks.len()));
                    } else {
                        self.future.push(old);
                        i = self.history.pop().unwrap_or(i);
                    }
                } else if next && self.config.play_mode == "Recursive" {
                    i = old;
                }
            }
            return self.play(i, true);
        }
        Task::none()
    }
    fn restore_gallery(&self) -> Task<Message> {
        if self.config.current_page != 0 {
            return Task::none();
        }
        iced::widget::operation::scroll_to(
            "gallery",
            iced::widget::scrollable::AbsoluteOffset {
                x: 0.,
                y: self.config.gallery_viewport_y,
            },
        )
    }
    fn update(&mut self, message: Message) -> Task<Message> {
        if self.dialog.is_some()
            && matches!(
                message,
                Message::Page(_) | Message::Step(_) | Message::Toggle | Message::Jump(_)
            )
        {
            return Task::none();
        }
        match message {
            Message::Ignored | Message::Folder(None) => {}
            Message::Shortcut(action) => {
                if self.dialog.is_some() {
                    return Task::none();
                }
                if self.config.current_page == 1 {
                    return iced::widget::operation::is_focused("query").map(move |focused| {
                        if focused {
                            Message::Ignored
                        } else {
                            *action.clone()
                        }
                    });
                }
                return self.update(*action);
            }
            Message::Dialog(action) => return self.edit(action),
            Message::Drag => return window::latest().and_then(window::drag),
            Message::Close if self.config.close_to_tray && self.tray.is_some() => {
                self.hidden = true;
                audio::set_spectrum_enabled(false);
                return window::latest().and_then(|id| window::set_mode(id, window::Mode::Hidden));
            }
            Message::Close | Message::Quit => return iced::exit(),
            Message::KeepTray => self.config.close_to_tray ^= true,
            Message::Show => {
                self.hidden = false;
                audio::set_spectrum_enabled(self.config.show_spectrum);
                AUDIO_CHANGED.store(true, Ordering::Relaxed);
                return window::latest().and_then(|id| {
                    Task::batch([
                        window::set_mode(id, window::Mode::Windowed),
                        window::minimize(id, false),
                        window::gain_focus(id),
                    ])
                });
            }
            Message::Minimize => return window::latest().and_then(|id| window::minimize(id, true)),
            Message::Maximize => {
                self.maximized = !self.maximized;
                return window::latest().and_then(window::toggle_maximize);
            }
            Message::Link(url) => {
                let _ = open::that_detached(url);
            }
            Message::Scrolled(search, y) => {
                self.hover = None;
                if search {
                    self.search_y = y;
                } else {
                    self.config.gallery_viewport_y = y;
                }
            }
            // NSH's observeLyricsScroll: a real offset change outside the
            // programmatic-ignore window counts as manual scrolling.
            Message::LyricsScrolled(y) => {
                let now = Instant::now();
                let changed = self.lyrics_last_offset.is_some_and(|last| (y - last).abs() > 2.);
                self.lyrics_last_offset = Some(y);
                let ignored = self.lyrics_ignore_until.is_some_and(|until| now < until);
                if changed && !ignored {
                    self.lyrics_manual_until = Some(now + Duration::from_secs(5));
                    self.last_auto_lyric = 0;
                }
            }
            Message::Resized(height) => self.viewport_height = height,
            Message::Page(page) => {
                self.config.current_page = page;
                self.hover = None;
                self.volume_open = false;
                if page == 0 {
                    return self.restore_gallery();
                }
                self.search_y = 0.;
                if page == 2 {
                    self.last_auto_lyric = 0;
                    self.lyrics_last_offset = None;
                    self.lyrics_ignore_until = Some(Instant::now() + Duration::from_millis(500));
                    return self.autoscroll_lyrics();
                }
                if page == 1 {
                    return iced::widget::operation::focus("query");
                }
            }
            Message::Expand => {
                let (from_width, from_labels) = self.sidebar_state();
                self.config.sidebar_expanded ^= true;
                self.sidebar_anim = Some(SidebarAnim {
                    from_width,
                    from_labels,
                    to_width: if self.config.sidebar_expanded {
                        200.
                    } else {
                        54.
                    },
                    to_labels: if self.config.sidebar_expanded {
                        1.
                    } else {
                        0.
                    },
                    start: Instant::now(),
                });
            }
            Message::VolumePanel(open) => {
                if open {
                    self.volume_open = true;
                    self.volume_left = false;
                } else if self.volume_preview.is_some() {
                    // Dragging: NSH keeps the slider up even if the pointer
                    // leaves; it hides once the drag commits outside.
                    self.volume_left = true;
                } else {
                    self.volume_open = false;
                }
            }
            Message::Language(lang) => {
                self.config.lang = lang.into();
                if self.tray.is_some() {
                    self.tray = tray::Tray::new(self);
                }
            }
            Message::Follow => {
                self.config.follow_system_theme ^= true;
                if self.config.follow_system_theme {
                    self.config.light_ui = system_light();
                }
            }
            Message::SystemTheme(light) => {
                if self.config.follow_system_theme {
                    self.config.light_ui = light;
                }
            }
            Message::Theme => {
                self.config.follow_system_theme = false;
                self.config.light_ui ^= true;
            }
            Message::Spectrum => {
                self.config.show_spectrum ^= true;
                audio::set_spectrum_enabled(self.config.show_spectrum && !self.hidden);
            }
            Message::Mode(random) => {
                self.config.play_mode = if random {
                    "Random"
                } else if self.config.play_mode == "InOrder" {
                    "Recursive"
                } else {
                    "InOrder"
                }
                .into();
            }
            Message::Hover(i) => self.hover = i,
            Message::TitleHover(i) => self.title_hover = i,
            Message::Sort(key, field) => {
                self.config.sort_ascending =
                    self.config.sort_key != key || !self.config.sort_ascending;
                self.config.sort_key = key.into();
                let active = self.current.map(|i| self.tracks[i].song_path.clone());
                library::sort(
                    Arc::make_mut(&mut self.tracks).as_mut_slice(),
                    field,
                    self.config.sort_ascending,
                );
                self.current =
                    active.and_then(|path| self.tracks.iter().position(|s| s.song_path == path));
                self.visible = matches(&self.tracks, &self.query);
                self.history.clear();
                self.future.clear();
            }
            Message::Details(path, data) => {
                if self.current.is_some_and(|i| self.tracks[i].song_path == path) {
                    self.details = data;
                    if self.config.current_page == 2 {
                        return self.autoscroll_lyrics();
                    }
                }
            }
            Message::Jump(next) => {
                let pos = self.state.position;
                let to = if self.config.current_page == 2 && !self.details.lines.is_empty() {
                    // NSH's seekBy on the lyrics page: snap with a 0.5s grace
                    // so tapping again near a line boundary moves one line.
                    if next {
                        self.details
                            .lines
                            .iter()
                            .find(|(t, _)| *t > pos + 0.5)
                            .map_or(pos, |(t, _)| *t)
                    } else {
                        self.details
                            .lines
                            .iter()
                            .rev()
                            .find(|(t, _)| *t < pos - 0.5)
                            .map_or(0., |(t, _)| *t)
                    }
                } else {
                    pos + if next {
                        15.
                    } else {
                        -15.
                    }
                };
                return self.update(Message::Seek(to.clamp(0., self.state.duration.max(0.))));
            }
            Message::Preview(t) => self.preview = Some(t),
            Message::Commit => {
                if let Some(t) = self.preview.take() {
                    return self.update(Message::Seek(t));
                }
            }

            Message::Choose => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new().pick_folder().await.map(|f| f.path().to_owned())
                    },
                    Message::Folder,
                );
            }

            Message::Folder(Some(_)) if self.loading || self.dialog.is_some() => {}
            Message::Folder(Some(path)) => {
                self.loading = true;
                let field = match self.config.sort_key.as_str() {
                    "BySinger" => SortField::Artist,
                    "ByDuration" => SortField::Duration,
                    _ => SortField::Title,
                };
                let ascending = self.config.sort_ascending;
                return Task::perform(
                    async move {
                        let dir = path.clone();
                        let songs = tokio::task::spawn_blocking(move || {
                            library::scan_sorted(&dir, field, ascending)
                        })
                        .await
                        .unwrap_or_default();
                        (path, Arc::new(songs))
                    },
                    |(path, songs)| Message::Loaded(path, songs),
                );
            }
            Message::Loaded(path, songs) => {
                self.loading = false;
                if self.config.song_dir != path {
                    self.config.gallery_viewport_y = 0.;
                }
                self.config.song_dir = path;
                let playing = self.current.map(|i| self.tracks[i].song_path.clone());
                self.history.clear();
                self.future.clear();
                self.hover = None;
                self.tracks = songs;
                self.config.gallery_viewport_y = self.config.gallery_viewport_y.clamp(
                    0.,
                    (self.tracks.len() as f32 * 30. - (self.viewport_height.max(510.) - 150.))
                        .max(0.),
                );
                let restore = self.restore_gallery();
                self.visible = matches(&self.tracks, &self.query);
                if let Some(active) = playing {
                    self.current = self.tracks.iter().position(|s| s.song_path == active);
                    if self.current.is_some() {
                        return Task::batch([restore, Self::load_details(active)]);
                    }
                    self.details = Arc::default();
                    audio::stop();
                } else if let Some(i) = self.tracks.iter().position(|s| {
                    self.config.current_song_path.as_deref()
                        == Some(std::path::Path::new(&s.song_path))
                }) {
                    let task = self.play(i, false);
                    audio::seek(self.config.progress);
                    return Task::batch([restore, task]);
                }
                return restore;
            }
            Message::Search(q) => {
                self.visible = matches(&self.tracks, &q);
                self.query = q;
                self.search_y = 0.;
                return iced::widget::operation::scroll_to(
                    "results",
                    iced::widget::scrollable::AbsoluteOffset {
                        x: 0.,
                        y: 0.,
                    },
                );
            }
            Message::Play(i) => {
                if let Some(old) = self.current {
                    self.history.push(old);
                }
                self.future.clear();
                return self.play(i, true);
            }
            Message::Toggle => {
                if self.current.is_some() {
                    audio::toggle();
                } else if !self.tracks.is_empty() {
                    let i = 0;
                    return self.play(i, true);
                }
            }
            Message::Step(next) => return self.step(next),
            Message::Seek(s) => {
                self.state.position = s;
                audio::seek(s);
            }
            Message::Volume(v) => self.volume_preview = Some(v),
            Message::VolumeCommit => {
                if let Some(v) = self.volume_preview.take() {
                    self.config.volume = v;
                    audio::set_volume(v);
                }
                if self.volume_left {
                    self.volume_left = false;
                    self.volume_open = false;
                }
            }
            Message::Tick => {
                self.advance_sidebar();
                if !self.tray_initialized && self.persist {
                    self.tray = tray::Tray::new(self);
                }
                self.tray_initialized = true;
                if let Some(msg) = self.tray.as_ref().and_then(|t| t.poll(self)) {
                    return self.update(msg);
                }
                let completed = self.state.completed;
                audio::snapshot_into(&mut self.state);
                if self.current.is_some() && self.state.completed != completed {
                    return self.step(true);
                }
                if !self.hidden && self.config.current_page == 2 {
                    return self.autoscroll_lyrics();
                }
            }
        }
        Task::none()
    }
}
impl Drop for Player {
    fn drop(&mut self) {
        if !self.persist || self.loading {
            return;
        }
        self.config.current_song_path =
            self.current.map(|i| PathBuf::from(&self.tracks[i].song_path));
        self.config.progress = audio::snapshot().position;
        if let Err(e) = self.config.save() {
            eprintln!("Cannot save settings: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refresh_tracks_visible_work() {
        let mut p = Player::default();
        p.tray_initialized = true;
        assert_eq!(p.refresh(), Refresh::Idle);
        p.state.paused = false;
        p.config.show_spectrum = false;
        assert_eq!(p.refresh(), Refresh::Progress);
        p.config.show_spectrum = true;
        assert_eq!(p.refresh(), Refresh::Spectrum);
        let _ = p.update(Message::Expand);
        assert_eq!(p.refresh(), Refresh::Animation);
        p.hidden = true;
        assert_eq!(p.refresh(), Refresh::Tray(p.state.completed));
    }

    #[test]
    fn queue_wraps() {
        assert_eq!(adjacent(None, 0, true), None);
        assert_eq!(adjacent(None, 3, true), Some(0));
        assert_eq!(adjacent(Some(0), 3, false), Some(2));
        assert_eq!(adjacent(Some(2), 3, true), Some(0));
    }
    #[test]
    fn search_keeps_library_indices() {
        let songs = [
            SongInfo::default(),
            SongInfo {
                singer: "Artist".into(),
                ..SongInfo::default()
            },
        ];
        assert_eq!(matches(&songs, "artist"), [1]);
        assert_eq!(matches(&songs, " "), [0, 1]);
    }
    #[test]
    fn lyric_scroll_targets_active_minus_five() {
        assert_eq!(lyric_scroll_y(0), 4.);
        assert_eq!(lyric_scroll_y(3), 4.);
        assert_eq!(lyric_scroll_y(6), 4.); // active index 5 -> first row on top
        assert_eq!(lyric_scroll_y(7), 44.); // active index 6 -> second row on top
        assert_eq!(lyric_scroll_y(12), 244.);
    }
    #[test]
    fn lyrics_autoscroll_skips_when_paused_or_manual() {
        let mut p = Player::default();
        p.config.current_page = 2;
        p.details = Arc::new(media::Details {
            lines: (0..20).map(|i| (i as f32 * 10., format!("L{i}"))).collect(),
            ..Default::default()
        });
        p.state.paused = false;
        p.state.position = 115.; // active count 12
        let _ = p.autoscroll_lyrics();
        assert_eq!(p.last_auto_lyric, 12);
        // Same line again: no re-scroll.
        let _ = p.autoscroll_lyrics();
        assert_eq!(p.last_auto_lyric, 12);
        // Paused follows NSH: never auto-scrolls, even onto a new line.
        p.state.paused = true;
        p.state.position = 165.;
        let _ = p.autoscroll_lyrics();
        assert_eq!(p.last_auto_lyric, 12);
        // A manual scroll (past the programmatic-ignore window) suppresses
        // auto-scroll and resets the target, like NSH.
        p.state.paused = false;
        p.lyrics_ignore_until = None;
        let _ = p.update(Message::LyricsScrolled(100.));
        let _ = p.update(Message::LyricsScrolled(160.));
        assert_eq!(p.last_auto_lyric, 0);
        let _ = p.autoscroll_lyrics();
        assert_eq!(p.last_auto_lyric, 0);
    }
    #[test]
    fn volume_slider_stays_open_while_dragging_outside() {
        let mut p = Player::default();
        p.volume_open = true;
        p.volume_preview = Some(0.4);
        let _ = p.update(Message::VolumePanel(false));
        assert!(p.volume_open);
        let _ = p.update(Message::VolumeCommit);
        assert_eq!(p.config.volume, 0.4);
        assert!(!p.volume_open);
    }
    #[test]
    fn sidebar_animation_eases_out_and_completes() {
        assert_eq!(ease_out(0.), 0.);
        assert_eq!(ease_out(1.), 1.);
        assert!((ease_out(0.5) - 0.875).abs() < 0.001);
        let mut p = Player::default();
        p.sidebar_width = 54.;
        p.sidebar_labels = 0.;
        p.sidebar_anim = Some(SidebarAnim {
            from_width: 54.,
            to_width: 200.,
            from_labels: 0.,
            to_labels: 1.,
            start: Instant::now().checked_sub(Duration::from_millis(100)).unwrap(),
        });
        p.advance_sidebar();
        // 100ms into the 200ms ease-out: 1-(1/2)^3 = 0.875 of the way.
        assert!((p.sidebar_width - 181.75).abs() < 0.01, "{}", p.sidebar_width);
        // Labels run on the shorter 120ms clock: 1-(1/6)^3 at 100ms.
        assert!((p.sidebar_labels - 0.99537).abs() < 0.01, "{}", p.sidebar_labels);
        assert!(p.sidebar_anim.is_some());
        p.sidebar_anim.as_mut().unwrap().start =
            Instant::now().checked_sub(Duration::from_millis(210)).unwrap();
        p.advance_sidebar();
        assert_eq!(p.sidebar_width, 200.);
        assert_eq!(p.sidebar_labels, 1.);
        assert!(p.sidebar_anim.is_none());
    }
}

#[cfg(test)]
mod headless;
