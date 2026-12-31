use std::{
    path::PathBuf,
    sync::{Arc, mpsc},
    thread,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Menu,
    Edit,
    Delete,
}

#[derive(Default)]
pub struct Dialog {
    pub kind: Kind,
    pub path: PathBuf,
    pub title: String,
    pub artist: String,
    pub album: String,
    pub cover: PathBuf,
    pub lyrics: PathBuf,
    /// Artwork bytes to preview (embedded cover, or the picked file's).
    pub cover_preview: Option<Arc<Vec<u8>>>,
    pub lyrics_preview: String,
    pub lyrics_preview_scroll: f32,
    pub busy: bool,
    pub error: String,
    pub result_rx: Option<mpsc::Receiver<String>>,
}

impl Dialog {
    pub fn new_menu(index: usize, song: &zeedle_core::library::SongInfo) -> Self {
        let _ = index;
        Self {
            path: PathBuf::from(&song.song_path),
            title: song.song_name.clone(),
            artist: song.singer.clone(),
            ..Self::default()
        }
    }
}

/// Metadata editor operations, run on worker threads like NSH's async
/// native calls; results are polled from the app logic each frame.
impl super::Player {
    pub(super) fn open_edit(&mut self) {
        let Some(dialog) = self.dialog.as_mut() else {
            return;
        };
        dialog.kind = Kind::Edit;
        let path = dialog.path.clone();
        self.edit_info_path.clone_from(&path);
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let info = crate::media::editor_info(&path);
            let _ = tx.send(info);
        });
        self.edit_info_rx = Some(rx);
    }

    pub(super) fn poll_editor(&mut self) {
        if let Some(rx) = &self.edit_info_rx
            && let Ok(info) = rx.try_recv()
        {
            self.edit_info_rx = None;
            if let Some(dialog) = self.dialog.as_mut()
                && dialog.path == self.edit_info_path
            {
                if dialog.title.is_empty() {
                    dialog.title.clone_from(&info.title);
                }
                if dialog.artist.is_empty() {
                    dialog.artist.clone_from(&info.artist);
                }
                if dialog.album.is_empty() {
                    dialog.album.clone_from(&info.album);
                }
                if dialog.cover_preview.is_none() {
                    dialog.cover_preview = info.cover;
                }
                if dialog.lyrics_preview.is_empty() {
                    dialog.lyrics_preview = info.lyrics;
                }
            }
        }
        let done = self
            .dialog
            .as_ref()
            .and_then(|d| d.result_rx.as_ref().map(std::sync::mpsc::Receiver::try_recv));
        if let Some(Ok(error)) = done {
            let dialog = self.dialog.as_mut().unwrap();
            dialog.result_rx = None;
            dialog.busy = false;
            if dialog.kind == Kind::Delete && !error.is_empty() {
                // NSH: the confirm dialog closes and the error rides the toast.
                self.page_error = error;
                self.dialog = None;
            } else if error.is_empty() {
                let edited_path = dialog.path.clone();
                let was_edit = dialog.kind == Kind::Edit;
                self.dialog = None;
                let edited_str = edited_path.to_string_lossy().into_owned();
                if was_edit && self.current_path() == Some(edited_str.as_str()) {
                    // NSH refetches the current track's details after an edit.
                    self.load_details(edited_str);
                }
                self.refresh_songs(self.config.song_dir.clone());
            } else {
                dialog.error = error;
            }
        }
    }

    pub(super) fn pick_attachment(&mut self, art: bool) {
        let image_error = self.tr("Could not read that image file.").to_owned();
        let lyrics_error = self.tr("Could not read that LRC file.").to_owned();
        let Some(dialog) = self.dialog.as_mut() else {
            return;
        };
        if dialog.busy {
            return;
        }
        let file = if art {
            rfd::FileDialog::new().add_filter("Image", &["png", "jpg", "jpeg"]).pick_file()
        } else {
            rfd::FileDialog::new().add_filter("Lyrics", &["lrc"]).pick_file()
        };
        let Some(path) = file else {
            return;
        };
        let Some(dialog) = self.dialog.as_mut() else {
            return;
        };
        if art {
            match std::fs::read(&path).ok().filter(|b| crate::media::decode_image(b).is_some()) {
                Some(bytes) => {
                    dialog.cover_preview = Some(Arc::new(bytes));
                    dialog.cover = path;
                    dialog.error.clear();
                }
                None => dialog.error = image_error,
            }
        } else {
            match zeedle_core::metadata::read_external_lyrics(&path) {
                Ok(text) => {
                    dialog.lyrics_preview = text;
                    dialog.lyrics = path;
                    dialog.error.clear();
                }
                Err(_) => {
                    dialog.error = lyrics_error;
                }
            }
        }
    }

    pub(super) fn confirm_dialog(&mut self) {
        let required_error = self.tr("Title and artist are required.").to_owned();
        let Some(dialog) = self.dialog.as_mut() else {
            return;
        };
        if dialog.busy || dialog.kind == Kind::Menu {
            return;
        }
        if dialog.kind == Kind::Edit
            && (dialog.title.trim().is_empty() || dialog.artist.trim().is_empty())
        {
            dialog.error = required_error;
            return;
        }
        dialog.busy = true;
        dialog.error.clear();
        let (path, title, artist, album, cover, lyrics, delete) = (
            dialog.path.clone(),
            dialog.title.clone(),
            dialog.artist.clone(),
            dialog.album.clone(),
            dialog.cover.clone(),
            dialog.lyrics.clone(),
            dialog.kind == Kind::Delete,
        );
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let error = if delete {
                std::fs::remove_file(&path).map_or_else(|e| e.to_string(), |()| String::new())
            } else {
                zeedle_core::metadata::update_metadata(
                    &path, &title, &artist, &album, &cover, &lyrics,
                )
            };
            let _ = tx.send(error);
        });
        self.dialog.as_mut().unwrap().result_rx = Some(rx);
    }
}
