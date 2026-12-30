//! Song rows and the gallery's sortable header.

use cpui::{Sizing, Style, Ui};

use crate::{
    app::{App, load_editor, same_song_path},
    components::{Lucide, lucide},
    theme::SONG_ROW_HEIGHT,
    types::SortField,
};

impl App {
    /// The three sortable column headers: title, artist and duration.
    pub fn song_table_header(&mut self, ui: &mut Ui<'_>) {
        let p = Self::palette(ui);
        ui.row().w_fill().h(SONG_ROW_HEIGHT).items_center().children(|ui| {
            let columns = [
                ("Title", SortField::SongName),
                ("Artist", SortField::Singer),
                ("Duration", SortField::DurationSecs),
            ];
            for (label, field) in columns {
                let selected = self.sort_field == field;
                let ascending = self.ascending;
                let response = ui
                    .row()
                    .w(Sizing::Percent(1.0 / 3.0))
                    .h_fill()
                    .items_center()
                    .when(!self.loading, |row| row.hover(|s| s.bg(p.hover)))
                    .children_with_response(|ui| {
                        ui.container(Style::default().w(Sizing::Percent(0.4)));
                        ui.text(self.t(label))
                            .text_size(14.0)
                            .text_color(p.text_tertiary)
                            .truncate();
                        if selected {
                            ui.container(Style::default().ml(5)).children(|ui| {
                                lucide(
                                    ui,
                                    if ascending {
                                        Lucide::ArrowUp
                                    } else {
                                        Lucide::ArrowDown
                                    },
                                    12.0,
                                    p.text_tertiary,
                                );
                            });
                        }
                    })
                    .1;
                if !self.loading && response.clicked() {
                    if self.sort_field == field {
                        self.ascending = !self.ascending;
                    } else {
                        self.sort_field = field;
                        self.ascending = true;
                    }
                    self.touch_config();
                }
            }
        });
    }

    /// The virtual list of songs given as indices into `self.songs` (the
    /// gallery order or the search results). `gallery` restores and keeps
    /// the saved scroll position.
    pub fn song_rows(&mut self, ui: &mut Ui<'_>, order: &[u32], gallery: bool) {
        let p = Self::palette(ui);
        if self.loading || order.is_empty() {
            self.empty_library(ui);
            return;
        }
        let songs = &self.songs;
        let response = ui
            .list(order.len())
            .row_height(SONG_ROW_HEIGHT)
            .fill()
            // Key by the scan-assigned id (stable for a song within one
            // scan, unique across the library): a Copy key, unlike the path
            // string CPUI may also read for rows it does not build.
            .row_key(|index| songs[order[index] as usize].id)
            .show(|ui, index| {
                let song_index = order[index] as usize;
                let song = &self.songs[song_index];
                let playing = self
                    .current
                    .as_ref()
                    .is_some_and(|current| same_song_path(&current.song_path, &song.song_path));
                let row = ui
                    .row()
                    .w_fill()
                    .h(SONG_ROW_HEIGHT)
                    .items_center()
                    .justify_between()
                    .bg(if playing {
                        p.hover
                    } else {
                        p.page
                    })
                    .hover(|s| {
                        s.bg(if playing {
                            p.hover
                        } else {
                            p.song_hover
                        })
                    })
                    .children_with_response(|ui| {
                        Self::song_cell(ui, &song.song_name, playing, true);
                        Self::song_cell(ui, &song.singer, playing, true);
                        Self::song_cell(ui, &song.duration, playing, false);
                    })
                    .1;
                if row.double_clicked() {
                    let song = self.songs[song_index].clone();
                    self.play_song(&song, true);
                }
                ui.context_menu(&row).children(|ui| {
                    if ui.menu_item(self.t("Edit metadata…")).clicked() {
                        let song = self.songs[song_index].clone();
                        self.edit = load_editor(&song);
                    }
                    ui.menu_separator();
                    if ui.menu_item(self.t("Delete song…")).danger().clicked() {
                        self.delete_target = Some(self.songs[song_index].clone());
                    }
                });
            });
        if gallery {
            let (row, offset) = ui.top_row(&response);
            let top = row as f32 * SONG_ROW_HEIGHT + offset;
            if (top - self.gallery_offset).abs() > 0.5 {
                self.gallery_offset = top;
                self.touch_config();
            }
            if !self.gallery_offset_restored {
                let saved = self.config.gallery_viewport_y;
                if saved > 0.0 {
                    let row = (saved / SONG_ROW_HEIGHT).floor() as usize;
                    let offset = saved - row as f32 * SONG_ROW_HEIGHT;
                    ui.set_top_row(&response, row, offset);
                }
                self.gallery_offset_restored = true;
            }
        }
    }

    /// One 33% column, its text indented 40% as in the reference.
    fn song_cell(ui: &mut Ui<'_>, text: &str, playing: bool, truncate: bool) {
        let p = Self::palette(ui);
        ui.row().w(Sizing::Percent(1.0 / 3.0)).h_fill().children(|ui| {
            ui.container(Style::default().w(Sizing::Percent(0.4)));
            ui.text(text)
                .text_size(14.0)
                .text_color(if playing {
                    p.primary
                } else {
                    p.foreground
                })
                .w(Sizing::Percent(0.6))
                .when(playing, cpui::Element::font_semibold)
                .when(truncate, <cpui::Element<'_, '_, cpui::Text>>::truncate);
        });
    }

    /// What the list shows when the folder has no songs.
    fn empty_library(&mut self, ui: &mut Ui<'_>) {
        let p = Self::palette(ui);
        let loading = self.loading;
        ui.container(Style::column().fill().items_center().justify_center().gap(8)).children(
            |ui| {
                if loading {
                    let phase = self.startup.elapsed().as_secs_f32() * std::f32::consts::TAU / 1.2;
                    ui.container(Style::row().w(36).h(36).justify_center().items_center())
                        .children(|ui| {
                            lucide(
                                ui,
                                Lucide::ListMusic,
                                30.0 + 4.0 * phase.sin(),
                                p.text_tertiary,
                            );
                        });
                } else {
                    lucide(ui, Lucide::Search, 24.0, p.text_tertiary);
                }
                ui.text(if loading {
                    self.t("Reading your music library…")
                } else {
                    self.t("No songs found in this folder")
                })
                .text_size(13.0)
                .text_color(p.text_tertiary);
                if loading {
                    return;
                }
                ui.text(self.t("Choose a folder with MP3, FLAC, WAV or OGG files"))
                    .text_size(12.0)
                    .text_color(p.text_tertiary);
            },
        );
    }
}
