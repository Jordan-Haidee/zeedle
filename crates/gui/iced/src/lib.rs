use std::{path::PathBuf, sync::Arc, time::Duration};

mod editor;
mod media;
#[path = "../../metadata.rs"]
mod metadata;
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

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    zeedle_core::logger::init_default_logger(None);
    let instance = single_instance::SingleInstance::new("Zeedle Iced")?;
    if instance.is_single() {
        iced::application(Player::boot, Player::update, Player::view)
            .title("Zeedle")
            .window(window::Settings {
                size: (900., 510.).into(),
                min_size: Some((850., 500.).into()),
                decorations: false,
                exit_on_close_request: false,
                ..Default::default()
            })
            .default_font(ui::FONT)
            .theme(|p: &Player| {
                if p.config.light_ui {
                    iced::Theme::Light
                } else {
                    iced::Theme::Dark
                }
            })
            .subscription(Player::subscription)
            .run()?;
    }
    Ok(())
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
    system_ticks: u32,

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
    Resized(f32),
    Expand,
    Theme,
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

fn timestamp(seconds: f32) -> String {
    let s = seconds as u32;
    format!("{:02}:{:02}", s / 60, s % 60)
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
    fn scroll_lyrics(&self) -> Task<Message> {
        iced::widget::operation::scroll_to(
            "lyrics",
            iced::widget::scrollable::AbsoluteOffset {
                x: 0.,
                y: self.active_line().saturating_sub(5) as f32 * 40.,
            },
        )
    }
    fn subscription(&self) -> Subscription<Message> {
        use keyboard::key::Named;
        Subscription::batch([
            window::resize_events().map(|(_, size)| Message::Resized(size.height)),
            window::close_requests().map(|_| Message::Close),
            iced::time::every(Duration::from_millis(
                if self.config.show_spectrum && !self.state.paused {
                    33
                } else {
                    160
                },
            ))
            .map(|_| Message::Tick),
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
        player.persist = true;
        player.state = audio::snapshot();
        let task = player.update(Message::Folder(Some(folder)));
        (player, task)
    }

    fn play(&mut self, i: usize, autoplay: bool) -> Task<Message> {
        self.preview = None;
        self.details = Arc::default();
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
                return window::latest().and_then(|id| window::set_mode(id, window::Mode::Hidden));
            }
            Message::Close | Message::Quit => return iced::exit(),
            Message::KeepTray => self.config.close_to_tray ^= true,
            Message::Show => {
                return window::latest().and_then(|id| {
                    Task::batch([
                        window::set_mode(id, window::Mode::Windowed),
                        window::minimize(id, false),
                        window::gain_focus(id),
                    ])
                });
            }
            Message::Minimize => return window::latest().and_then(|id| window::minimize(id, true)),
            Message::Maximize => return window::latest().and_then(window::toggle_maximize),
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
                    return self.scroll_lyrics();
                }
                if page == 1 {
                    return iced::widget::operation::focus("query");
                }
            }
            Message::Expand => self.config.sidebar_expanded ^= true,
            Message::VolumePanel(open) => self.volume_open = open,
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
            Message::Theme => {
                self.config.follow_system_theme = false;
                self.config.light_ui ^= true;
            }
            Message::Spectrum => {
                self.config.show_spectrum ^= true;
                audio::set_spectrum_enabled(self.config.show_spectrum);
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
                        return self.scroll_lyrics();
                    }
                }
            }
            Message::Jump(next) => {
                let pos = self.state.position;
                let to = if self.config.current_page == 2 && !self.details.lines.is_empty() {
                    let index = self.details.lines.partition_point(|(t, _)| *t <= pos);
                    self.details.lines[if next {
                        index.min(self.details.lines.len() - 1)
                    } else {
                        index.saturating_sub(2)
                    }]
                    .0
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
            }
            Message::Tick => {
                if self.system_ticks == 0 && self.persist {
                    self.tray = tray::Tray::new(self);
                }
                self.system_ticks = self.system_ticks.wrapping_add(1);
                if let Some(msg) = self.tray.as_ref().and_then(|t| t.poll(self)) {
                    return self.update(msg);
                }
                if self.config.follow_system_theme
                    && self.system_ticks.is_multiple_of(
                        if self.state.paused || !self.config.show_spectrum {
                            6
                        } else {
                            30
                        },
                    )
                {
                    self.config.light_ui = system_light();
                }
                let before = self.active_line();
                let completed = self.state.completed;
                audio::snapshot_into(&mut self.state);
                if self.current.is_some() && self.state.completed != completed {
                    return self.step(true);
                }
                if self.config.current_page == 2 && before != self.active_line() {
                    return self.scroll_lyrics();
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
}

#[cfg(test)]
mod headless;
