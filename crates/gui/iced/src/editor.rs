use std::{path::PathBuf, sync::Arc};

use iced::{Task, widget::image::Handle};

use super::{Message, Player, media};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Menu,
    Edit,
    Delete,
}
#[derive(Default)]
pub struct Dialog {
    pub kind: Kind,
    pub title: String,
    pub artist: String,
    pub album: String,
    pub path: PathBuf,
    pub cover: PathBuf,
    pub lyrics: PathBuf,
    pub cover_preview: Option<Handle>,
    pub lyrics_preview: String,
    pub busy: bool,
    pub error: String,
}
#[derive(Debug, Clone)]
pub enum Action {
    Menu(usize),
    Edit,
    Delete,
    Cancel,
    Confirm,
    Field(usize, String),
    Pick(bool),
    Ready(PathBuf, Arc<media::Details>),
    Picked(bool, Option<PathBuf>),
    Done(String),
}
impl Player {
    pub(super) fn edit(&mut self, action: Action) -> Task<Message> {
        if let Action::Menu(i) = action {
            if !self.loading && self.dialog.is_none() {
                let s = &self.tracks[i];
                self.dialog = Some(Dialog {
                    path: s.song_path.clone().into(),
                    title: s.song_name.clone(),
                    artist: s.singer.clone(),
                    ..Default::default()
                });
            }
            return Task::none();
        }
        let Some(d) = self.dialog.as_mut() else {
            return Task::none();
        };
        if d.busy && !matches!(action, Action::Done(_) | Action::Picked(..)) {
            return Task::none();
        }
        match action {
            Action::Cancel => self.dialog = None,
            Action::Delete => d.kind = Kind::Delete,
            Action::Edit => {
                d.kind = Kind::Edit;
                let path = d.path.clone();
                return Task::perform(
                    async move {
                        let src = path.clone();
                        let info = tokio::task::spawn_blocking(move || {
                            media::read(&src.to_string_lossy())
                        })
                        .await
                        .unwrap_or_default();
                        Action::Ready(path, Arc::new(info))
                    },
                    Message::Dialog,
                );
            }
            Action::Ready(path, info) => {
                if d.path == path {
                    if d.album.is_empty() {
                        d.album.clone_from(&info.album);
                    }
                    if d.cover.as_os_str().is_empty() {
                        d.cover_preview.clone_from(&info.cover);
                    }
                    if d.lyrics_preview.is_empty() {
                        d.lyrics_preview.clone_from(&info.lyrics_preview);
                    }
                }
            }
            Action::Field(i, value) => match i {
                0 => d.title = value,
                1 => d.artist = value,
                _ => d.album = value,
            },
            Action::Pick(art) => {
                d.busy = true;
                return Task::perform(
                    async move {
                        let file = rfd::AsyncFileDialog::new()
                            .add_filter(
                                if art {
                                    "Image"
                                } else {
                                    "LRC"
                                },
                                if art {
                                    &["png", "jpg", "jpeg"][..]
                                } else {
                                    &["lrc"][..]
                                },
                            )
                            .pick_file()
                            .await;
                        Action::Picked(art, file.map(|f| f.path().to_owned()))
                    },
                    Message::Dialog,
                );
            }
            Action::Picked(art, path) => {
                d.busy = false;
                if let Some(path) = path {
                    if art {
                        d.cover_preview = Some(Handle::from_path(&path));
                        d.cover = path;
                    } else {
                        d.lyrics_preview = std::fs::read_to_string(&path).unwrap_or_default();
                        d.lyrics = path;
                    }
                }
            }
            Action::Confirm if d.kind != Kind::Menu => {
                if d.kind == Kind::Edit && (d.title.trim().is_empty() || d.artist.trim().is_empty())
                {
                    let error = self.tr("Title and artist are required.");
                    self.dialog.as_mut().unwrap().error = error.into();
                    return Task::none();
                }
                d.busy = true;
                let path = d.path.clone();
                let delete = d.kind == Kind::Delete;
                let (title, artist, album, cover, lyrics) = (
                    d.title.clone(),
                    d.artist.clone(),
                    d.album.clone(),
                    d.cover.clone(),
                    d.lyrics.clone(),
                );
                return Task::perform(
                    async move {
                        tokio::task::spawn_blocking(move || {
                            if delete {
                                std::fs::remove_file(path)
                                    .map_or_else(|e| e.to_string(), |()| String::new())
                            } else {
                                zeedle_core::metadata::update_metadata(
                                    &path, &title, &artist, &album, &cover, &lyrics,
                                )
                            }
                        })
                        .await
                        .unwrap_or_else(|e| e.to_string())
                    },
                    |error| Message::Dialog(Action::Done(error)),
                );
            }
            Action::Menu(_) | Action::Confirm => {}
            Action::Done(error) => {
                if error.is_empty() {
                    self.dialog = None;
                    return self.update(Message::Folder(Some(self.config.song_dir.clone())));
                }
                d.error = error;
                d.busy = false;
            }
        }
        Task::none()
    }
}
