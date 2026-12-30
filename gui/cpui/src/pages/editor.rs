//! The metadata editor and the delete confirmation.

use std::path::Path;

use cpui::{FontWeight, Key, Style, Ui};

use crate::{
    app::{App, bitmap_from_bytes},
    library,
    theme::Palette,
};

impl App {
    pub fn editor_dialog(&mut self, ui: &mut Ui<'_>) {
        if ui.take_key(Key::Escape) {
            self.edit.song = None;
            return;
        }
        let p = self.palette(ui);
        let (window_width, window_height) = ui.window_size();
        let width = 520.0_f32.min(window_width * 0.96);
        let height = 450.0_f32.min(window_height * 0.96);
        let cover_preview = self.edit.cover_preview.clone().or_else(|| self.cover.clone());

        ui.container(Style::column().absolute().inset(0).items_center().justify_center().p(10))
            .children_with_response(|ui| {
                ui.column()
                    .w(width)
                    .h(height)
                    .gap(7.5)
                    .rounded(8)
                    .border(1, p.border)
                    .bg(p.page)
                    .px(16)
                    .pt(14)
                    .pb(16)
                    .children(|ui| {
                        ui.text(self.t("Edit song metadata"))
                            .text_size(18.0)
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.foreground);

                        edit_field(
                            ui,
                            self.t("Song title"),
                            &mut self.edit.title,
                            &mut self.text_focused,
                            p,
                        );

                        ui.row().gap(12).w_fill().children(|ui| {
                            ui.column().w(cpui::Sizing::Grow(1.0)).gap(4).children(|ui| {
                                edit_field(
                                    ui,
                                    self.t("Artist"),
                                    &mut self.edit.artist,
                                    &mut self.text_focused,
                                    p,
                                );
                            });
                            ui.column().w(cpui::Sizing::Grow(1.0)).gap(4).children(|ui| {
                                edit_field(
                                    ui,
                                    self.t("Album"),
                                    &mut self.edit.album,
                                    &mut self.text_focused,
                                    p,
                                );
                            });
                        });

                        ui.row().h(200).min_h(200).mt(-1).gap(10).w_fill().children(|ui| {
                            // Cover card.
                            ui.column()
                                .w(cpui::Sizing::Grow(1.0))
                                .min_w(0)
                                .gap(6)
                                .rounded(8)
                                .border(1, p.border)
                                .bg(p.panel)
                                .pt(8)
                                .pb(10)
                                .pl(8)
                                .pr(10)
                                .children(|ui| {
                                    ui.text(self.t("Album cover"))
                                        .text_size(14.0)
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(p.foreground);
                                    ui.row().mt(-1).min_h(0).items_start().children(|ui| {
                                        if let Some(preview) = &cover_preview {
                                            ui.image(preview).size(100, 100);
                                        }
                                    });
                                    let choose = ui
                                        .row()
                                        .h(32)
                                        .w_fill()
                                        .rounded(4)
                                        .bg(p.raised)
                                        .justify_center()
                                        .items_center()
                                        .hover(|s| s.bg(p.hover))
                                        .children_with_response(|ui| {
                                            ui.text(self.t("Select cover image"))
                                                .text_size(13.0)
                                                .text_color(p.foreground);
                                        })
                                        .1;
                                    if choose.clicked()
                                        && let Some(path) = rfd::FileDialog::new()
                                            .set_title(self.t("Select cover image"))
                                            .add_filter("Cover images", &["png", "jpg", "jpeg"])
                                            .pick_file()
                                    {
                                        if let Ok(bytes) = std::fs::read(&path)
                                            && let Some(bitmap) = bitmap_from_bytes(&bytes)
                                        {
                                            self.edit.cover_path =
                                                path.to_string_lossy().into_owned();
                                            self.edit.cover_name =
                                                path.file_name().map_or_else(String::new, |name| {
                                                    name.to_string_lossy().into_owned()
                                                });
                                            self.edit.cover_preview = Some(bitmap);
                                            self.edit.error.clear();
                                        } else {
                                            self.edit.error = self
                                                .t("Could not read that image file.")
                                                .to_owned();
                                        }
                                    }
                                    ui.text(if self.edit.cover_path.is_empty() {
                                        self.t("Existing cover will be kept")
                                    } else {
                                        &self.edit.cover_name
                                    })
                                    .text_size(11.0)
                                    .text_color(p.text_tertiary)
                                    .truncate()
                                    .w_fill();
                                });

                            // Lyrics card.
                            ui.column()
                                .w(cpui::Sizing::Grow(1.0))
                                .min_w(0)
                                .gap(6)
                                .rounded(8)
                                .border(1, p.border)
                                .bg(p.panel)
                                .px(10)
                                .pt(8)
                                .pb(10)
                                .children(|ui| {
                                    ui.text(self.t("Lyrics"))
                                        .text_size(14.0)
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(p.foreground);
                                    let lyrics_text = self.edit.lyrics_preview.clone();
                                    ui.scroll()
                                        .mt(-1)
                                        .h(100)
                                        .min_h(100)
                                        .w_fill()
                                        .rounded(4)
                                        .bg(p.raised)
                                        .p(8)
                                        .children(|ui| {
                                            let text = if lyrics_text.is_empty() {
                                                self.t("No embedded lyrics").to_owned()
                                            } else {
                                                lyrics_text
                                            };
                                            for line in text.split('\n') {
                                                ui.text(line)
                                                    .text_size(11.0)
                                                    .line_height(13.0)
                                                    .text_color(p.foreground)
                                                    .truncate()
                                                    .w_fill();
                                            }
                                        });
                                    let choose = ui
                                        .row()
                                        .h(32)
                                        .w_fill()
                                        .rounded(4)
                                        .bg(p.raised)
                                        .justify_center()
                                        .items_center()
                                        .hover(|s| s.bg(p.hover))
                                        .children_with_response(|ui| {
                                            ui.text(self.t("Select LRC file"))
                                                .text_size(13.0)
                                                .text_color(p.foreground);
                                        })
                                        .1;
                                    if choose.clicked()
                                        && let Some(path) = rfd::FileDialog::new()
                                            .set_title(self.t("Select LRC file"))
                                            .add_filter("LRC lyrics", &["lrc"])
                                            .pick_file()
                                    {
                                        match library::read_external_lyrics(&path) {
                                            Ok(text) => {
                                                self.edit.lyrics_path =
                                                    path.to_string_lossy().into_owned();
                                                self.edit.lyrics_name = path
                                                    .file_name()
                                                    .map_or_else(String::new, |name| {
                                                        name.to_string_lossy().into_owned()
                                                    });
                                                self.edit.lyrics_preview = text;
                                                self.edit.error.clear();
                                            }
                                            Err(_) => {
                                                self.edit.error = self
                                                    .t("Could not read that LRC file.")
                                                    .to_owned();
                                            }
                                        }
                                    }
                                    ui.text(if self.edit.lyrics_path.is_empty() {
                                        self.t("Existing lyrics will be kept")
                                    } else {
                                        &self.edit.lyrics_name
                                    })
                                    .text_size(11.0)
                                    .text_color(p.text_tertiary)
                                    .truncate()
                                    .w_fill();
                                });
                        });

                        if !self.edit.error.is_empty() {
                            ui.text(&self.edit.error).text_size(11.0).text_color(p.danger);
                        }
                        ui.spacer();
                        ui.container(Style::default().h(1).w_fill().bg(p.divider));
                        // w_fill so justify_end reaches the dialog's right edge:
                        // a shrink-wrapped row hugs its buttons at the left.
                        ui.row().w_fill().justify_end().gap(8).children(|ui| {
                            let cancel = ui
                                .row()
                                .h(32)
                                .w(68)
                                .rounded(4)
                                .bg(p.raised)
                                .justify_center()
                                .items_center()
                                .hover(|s| s.bg(p.hover))
                                .children_with_response(|ui| {
                                    ui.text(self.t("Cancel"))
                                        .text_size(13.0)
                                        .text_color(p.foreground);
                                })
                                .1;
                            if cancel.clicked() {
                                self.edit.song = None;
                            }
                            let saving = self.edit.saving;
                            let save = ui
                                .row()
                                .h(32)
                                // NSH `w-13.75` = 55 px (Cancel is `w-17` = 68).
                                .w(55)
                                .rounded(4)
                                .bg(p.button)
                                .justify_center()
                                .items_center()
                                .opacity(if saving {
                                    0.65
                                } else {
                                    1.0
                                })
                                .hover(|s| s.bg(p.hover))
                                .children_with_response(|ui| {
                                    ui.text(if saving {
                                        self.t("Saving…")
                                    } else {
                                        self.t("Save")
                                    })
                                    .text_size(13.0)
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(p.foreground);
                                })
                                .1;
                            if save.clicked() && !saving {
                                self.save_edit();
                            }
                        });
                    });
            });
    }

    fn save_edit(&mut self) {
        if self.edit.title.trim().is_empty() || self.edit.artist.trim().is_empty() {
            self.edit.error = self.t("Title and artist are required.").to_owned();
            return;
        }
        let Some(song) = self.edit.song.clone() else {
            return;
        };
        self.edit.saving = true;
        let error = library::update_metadata(
            Path::new(&song.song_path),
            &self.edit.title,
            &self.edit.artist,
            &self.edit.album,
            Path::new(&self.edit.cover_path),
            Path::new(&self.edit.lyrics_path),
        );
        self.edit.saving = false;
        if error.is_empty() {
            self.edit.song = None;
            let directory = self.directory.clone();
            self.refresh_songs(directory);
        } else {
            self.edit.error = error;
        }
    }

    pub fn delete_dialog(&mut self, ui: &mut Ui<'_>) {
        if ui.take_key(Key::Escape) {
            self.delete_target = None;
            return;
        }
        let p = self.palette(ui);
        let Some(target) = self.delete_target.clone() else {
            return;
        };
        let (window_width, _) = ui.window_size();
        let width = 370.0_f32.min(window_width * 0.96);
        ui.container(Style::column().absolute().inset(0).items_center().justify_center().p(20))
            .children_with_response(|ui| {
                ui.column()
                    .w(width)
                    .gap(11)
                    .rounded(8)
                    .border(1, p.border)
                    .bg(p.page)
                    .p(20)
                    .children(|ui| {
                        ui.text(self.t("Delete this song?"))
                            .text_size(17.0)
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.foreground);
                        ui.text(&target.song_name)
                            .text_size(13.0)
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(p.foreground);
                        ui.text(self.t("The audio file will be removed from your device."))
                            .text_size(11.0)
                            .text_color(p.text_secondary)
                            .line_clamp(2)
                            .w_fill();
                        ui.row().w_fill().justify_end().gap(8).mt(5).children(|ui| {
                            let cancel = ui
                                .row()
                                .px(13)
                                .py(8)
                                .rounded(4)
                                .bg(p.raised)
                                .justify_center()
                                .items_center()
                                .hover(|s| s.bg(p.hover))
                                .children_with_response(|ui| {
                                    ui.text(self.t("Cancel"))
                                        .text_size(12.0)
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(p.text_secondary);
                                })
                                .1;
                            if cancel.clicked() {
                                self.delete_target = None;
                            }
                            let delete = ui
                                .row()
                                .px(14)
                                .py(8)
                                .rounded(4)
                                .bg(p.danger)
                                .justify_center()
                                .items_center()
                                .hover(|s| s.bg(p.danger))
                                .children_with_response(|ui| {
                                    ui.text(self.t("Delete song"))
                                        .text_size(12.0)
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(p.destructive_foreground);
                                })
                                .1;
                            if delete.clicked() {
                                self.confirm_delete();
                            }
                        });
                    });
            });
    }

    fn confirm_delete(&mut self) {
        let Some(song) = self.delete_target.clone() else {
            return;
        };
        self.delete_target = None;
        match std::fs::remove_file(&song.song_path) {
            Ok(()) => {
                let directory = self.directory.clone();
                self.refresh_songs(directory);
            }
            Err(error) => {
                log::error!("failed to delete {}: {error}", song.song_path);
                self.page_error = error.to_string();
            }
        }
    }
}

/// A labelled 32 px text field.
fn edit_field(
    ui: &mut Ui<'_>,
    label: &str,
    value: &mut String,
    text_focused: &mut bool,
    p: Palette,
) {
    ui.column().w_fill().gap(4).children(|ui| {
        ui.text(label).text_size(14.0).text_color(p.text_secondary);
        ui.row()
            .h(32)
            .w_fill()
            .rounded(4)
            .border(1, p.border)
            .bg(p.raised)
            .px(10)
            .items_center()
            .children(|ui| {
                let field = ui.text_input(value).unframed().w_fill().h(28).response();
                *text_focused |= field.focused();
            });
    });
}
