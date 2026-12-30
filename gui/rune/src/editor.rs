use rune::{El, col, el, row, text_input, tok::TextStyle};

use super::*;
use crate::ui::{Theme, button, label, picture, scroll, strong};

pub enum Dialog {
    None,
    Menu(SongInfo, f32, f32),
    Delete(SongInfo),
    Edit(Box<Form>),
    Busy,
}
pub struct Form {
    path: String,
    fields: [TextEdit; 3],
    art: Option<Pixels>,
    lyrics: String,
    files: [PathBuf; 2],
    error: String,
    saving: bool,
}
impl Form {
    pub fn new(song: &SongInfo) -> Self {
        Self {
            path: song.song_path.clone(),
            fields: [
                TextEdit::new(&song.song_name),
                TextEdit::new(&song.singer),
                TextEdit::new(""),
            ],
            art: None,
            lyrics: String::new(),
            files: Default::default(),
            error: String::new(),
            saving: false,
        }
    }
}
impl State {
    pub fn dismiss(&mut self) {
        if matches!(&self.dialog,Dialog::Edit(f) if f.saving) || matches!(self.dialog, Dialog::Busy)
        {
            return;
        }
        self.dialog = Dialog::None
    }
    fn edit(&mut self, song: &SongInfo) {
        self.dialog = Dialog::Edit(Box::new(Form::new(song)));
        let path = song.song_path.clone();
        self.background(
            move || {
                let m = library::editor_metadata(Path::new(&path));
                (path, m.album, m.lyrics, artwork(&m.cover))
            },
            |s, (path, album, lyrics, art), _| {
                if let Dialog::Edit(f) = &mut s.dialog
                    && f.path == path
                {
                    if f.fields[2].text.is_empty() {
                        f.fields[2] = TextEdit::new(&album)
                    }
                    if f.files[0].as_os_str().is_empty() {
                        f.art = art
                    }
                    if f.files[1].as_os_str().is_empty() {
                        f.lyrics = lyrics
                    }
                }
            },
        )
    }
    fn attach(&mut self, n: usize) {
        let Dialog::Edit(f) = &self.dialog else {
            return;
        };
        if f.saving {
            return;
        }
        let path = f.path.clone();
        let title = self.t(if n == 0 {
            "Select cover image"
        } else {
            "Select LRC file"
        });
        self.background(
            move || {
                let picker = rfd::FileDialog::new().set_title(title);
                if n == 0 {
                    let p = picker.add_filter("Image", &["png", "jpg", "jpeg"]).pick_file()?;
                    Some(
                        library::load_cover_picture(&p)
                            .map(|pic| (p, pixels(pic.data()), String::new())),
                    )
                } else {
                    let p = picker.add_filter("LRC", &["lrc"]).pick_file()?;
                    Some(library::read_external_lyrics(&p).map(|l| (p, None, l)))
                }
            },
            move |s, value, _| {
                if let Dialog::Edit(f) = &mut s.dialog
                    && f.path == path
                    && let Some(value) = value
                {
                    match value {
                        Ok((p, art, l)) => {
                            f.files[n] = p;
                            f.error.clear();
                            if n == 0 {
                                f.art = art
                            } else {
                                f.lyrics = l
                            }
                        }
                        Err(e) => f.error = e,
                    }
                }
            },
        )
    }
    fn save_edit(&mut self) {
        let required = self.t("Title and artist are required.");
        let Dialog::Edit(f) = &mut self.dialog else {
            return;
        };
        if f.saving {
            return;
        }
        let [title, artist, album] = f.fields.each_ref().map(|field| field.text.trim().to_string());
        if title.is_empty() || artist.is_empty() {
            f.error = required.into();
            return;
        }
        f.saving = true;
        let path = f.path.clone();
        let files = f.files.clone();
        self.background(
            move || {
                library::update_metadata(
                    Path::new(&path),
                    &title,
                    &artist,
                    &album,
                    &files[0],
                    &files[1],
                )
            },
            |s, e, tx| {
                if e.is_empty() {
                    s.dialog = Dialog::None;
                    tx.blur();
                    s.scan()
                } else if let Dialog::Edit(f) = &mut s.dialog {
                    f.saving = false;
                    f.error = e
                }
            },
        )
    }
    fn delete(&mut self) {
        let Dialog::Delete(song) = &self.dialog else {
            return;
        };
        let path = song.song_path.clone();
        self.dialog = Dialog::Busy;
        self.background(
            move || {
                log::info!("deleting song file: {path}");
                std::fs::remove_file(path)
            },
            |s, result, _| {
                s.dialog = Dialog::None;
                match result {
                    Ok(()) => s.scan(),
                    Err(e) => s.error = e.to_string(),
                }
            },
        )
    }
}

fn form(s: &State, t: Theme, f: &Form) -> El {
    let field = |i: usize, name, key| {
        col().grow(1.).w(0.).min_w(0.).gap(4.).child(label(s.t(name), 14., t.secondary)).child(
            text_input(&f.fields[i], TextStyle::new(14., 400.))
                .key(key)
                .label(s.t(name))
                .h(32.)
                .w_full()
                .align_y(rune::Align::Center)
                .px(10.)
                .radius(4.)
                .border(1., t.border)
                .color(t.fg)
                .fill(t.raised)
                .on_edit_opt(move |s: &mut State| {
                    if let Dialog::Edit(f) = &mut s.dialog {
                        Some(&mut f.fields[i])
                    } else {
                        None
                    }
                }),
        )
    };
    let mut form = col()
        .key("editor")
        .size(520., 450.)
        .px(17.)
        .pt(15.)
        .pb(17.)
        .gap(7.5)
        .fill(t.bg)
        .radius(8.)
        .border(1., t.border)
        .child(strong(s.t("Edit song metadata"), 18., t.fg))
        .child(row().w_full().child(field(0, "Song title", "edit-title")))
        .child(row().w_full().gap(12.).child(field(1, "Artist", "edit-artist")).child(field(
            2,
            "Album",
            "edit-album",
        )));
    let mut attachments = row().w_full().h(200.).gap(10.);
    for (n, (name, action, hint)) in [
        ("Album cover", "Select cover image", "Existing cover will be kept"),
        ("Lyrics", "Select LRC file", "Existing lyrics will be kept"),
    ]
    .into_iter()
    .enumerate()
    {
        let preview = if n == 0 {
            picture(f.art.as_ref().unwrap_or(&s.logo), 100., 0.)
        } else {
            let lines = if f.lyrics.is_empty() {
                s.t("No embedded lyrics")
            } else {
                &f.lyrics
            };
            col().h(100.).w_full().fill(t.raised).radius(4.).child(
                scroll("lyrics-preview").padding(8.).clip_fade(0., 12., 0., 12.).children(
                    lines.lines().map(|l| label(l, 11., t.fg).w_full().truncate().h(13.)),
                ),
            )
        };
        let path = f.files[n].file_name().and_then(|p| p.to_str()).unwrap_or(s.t(hint));
        attachments = attachments.child(
            col()
                .w(0.)
                .grow(1.)
                .min_w(0.)
                .h(200.)
                .fill(t.panel)
                .radius(8.)
                .border(1., t.border)
                .padding(9.)
                .gap(6.)
                .child(strong(s.t(name), 14., t.fg))
                .child(preview)
                .child(
                    button(t)
                        .key(action)
                        .w_full()
                        .h(32.)
                        .fill(t.raised)
                        .child(label(s.t(action), 13., t.fg))
                        .on_press(move |s: &mut State| s.attach(n)),
                )
                .child(label(path, 11., t.muted).truncate().w_full()),
        )
    }
    form = form.child(attachments);
    if !f.error.is_empty() {
        form = form.child(label(&f.error, 11., t.danger).key("edit-error").w_full().truncate())
    }
    form.child(el().grow(1.)).child(el().h(1.).w_full().fill(t.divider)).child(
        row().w_full().justify_end().gap(8.).child(cancel(s, t)).child(
            button(t)
                .key("edit-save")
                .size(55., 32.)
                .fill(t.button)
                .on_press(State::save_edit)
                .child(label(
                    s.t(if f.saving {
                        "Saving…"
                    } else {
                        "Save"
                    }),
                    13.,
                    t.fg,
                )),
        ),
    )
}
fn cancel(s: &State, t: Theme) -> El {
    button(t).key("cancel").size(68., 32.).fill(t.raised).on_press(State::dismiss).child(label(
        s.t("Cancel"),
        13.,
        t.fg,
    ))
}
pub fn overlay(root: El, s: &State, t: Theme, w: f32, h: f32) -> El {
    let modal = match &s.dialog {
        Dialog::None => return root,
        Dialog::Busy => el(),
        Dialog::Edit(f) => form(s, t, f),
        Dialog::Menu(song, x, y) => {
            let a = song.clone();
            let b = song.clone();
            col()
                .absolute(x.min(w - 202.), y.min(h - 80.))
                .w(200.)
                .padding(5.)
                .radius(6.)
                .fill(t.panel)
                .border(1., t.border)
                .child(
                    button(t)
                        .key("edit")
                        .w_full()
                        .h(32.)
                        .child(label(s.t("Edit metadata…"), 13., t.fg))
                        .on_press(move |s: &mut State| s.edit(&a)),
                )
                .child(el().w_full().h(1.).fill(t.divider))
                .child(
                    button(t)
                        .key("delete")
                        .w_full()
                        .h(32.)
                        .child(label(s.t("Delete song…"), 13., t.fg))
                        .on_press(move |s: &mut State| s.dialog = Dialog::Delete(b.clone())),
                )
        }
        Dialog::Delete(song) => col()
            .w(370.)
            .padding(21.)
            .gap(11.)
            .radius(8.)
            .fill(t.bg)
            .border(1., t.border)
            .child(strong(s.t("Delete this song?"), 17., t.fg))
            .child(label(&song.song_name, 13., t.fg).w_full().truncate())
            .child(label(s.t("The audio file will be removed from your device."), 11., t.secondary))
            .child(
                row().w_full().gap(8.).justify_end().child(cancel(s, t)).child(
                    button(t)
                        .key("confirm-delete")
                        .px(14.)
                        .h(32.)
                        .fill(t.danger)
                        .on_press(State::delete)
                        .child(strong(s.t("Delete song"), 12., t.bg)),
                ),
            ),
    };
    let menu = matches!(s.dialog, Dialog::Menu(..));
    let backdrop = el()
        .absolute(0., 0.)
        .size(w, h)
        .on_press(move |s: &mut State| {
            if menu {
                s.dismiss()
            }
        })
        .on_secondary_press(|s: &mut State, _, _| s.dismiss());
    root.child(
        col()
            .absolute(0., 0.)
            .size(w, h)
            .center()
            .child(backdrop)
            .child(modal.on_press(|_: &mut State| {})),
    )
}

#[cfg(test)]
impl Form {
    pub fn clear_artist(&mut self) {
        self.fields[1] = TextEdit::new("  ")
    }
    pub fn invalid(&self) -> bool {
        !self.error.is_empty() && !self.saving
    }
}
