//! Lyrics: artwork and metadata on the left, the timed lines on the right.

use std::time::{Duration, Instant};

use cpui::{Align, FontWeight, Sizing, Style, Ui};

use crate::{app::App, theme::LYRIC_ROW_HEIGHT, types::Page};

impl App {
    pub fn lyrics_page(&mut self, ui: &mut Ui<'_>) {
        let p = Self::palette(ui);
        let panel_height = ui.local("lyrics-panel-height", || 470.0_f32);
        let artwork_width = ui.local("lyrics-artwork-width", || 0.0_f32);
        let album_size = (panel_height * 0.4).min((artwork_width - 32.0).max(0.0));
        let has_lyrics = !self.lyrics.is_empty();
        let active = self.lyric_index_at(self.position());
        let art = self.art.clone();
        let artist = self
            .current
            .as_ref()
            .map_or_else(|| self.t("Unknown").to_owned(), |song| song.singer.clone());
        let title = self
            .current
            .as_ref()
            .map_or_else(|| self.t("No song").to_owned(), |song| song.song_name.clone());
        let artist_label = format!("{} {}", self.t("Artist:"), artist);
        let title_label = format!("{} {}", self.t("Title:"), title);

        let mut measured_artwork = artwork_width;
        let response = ui
            .row()
            .fill()
            .children_with_response(|ui| {
                let artwork = ui
                    .column()
                    .w(Sizing::Percent(if has_lyrics {
                        0.3
                    } else {
                        1.0
                    }))
                    .h_fill()
                    .px(16)
                    .gap(4)
                    .items_center()
                    .justify_center()
                    .children_with_response(|ui| {
                        ui.container(
                            Style::default()
                                .size(album_size, album_size)
                                .rounded(8)
                                .overflow_hidden()
                                .shadow(8.0, 0.0, p.shadow),
                        )
                        .children(|ui| {
                            if let Some(art) = &art {
                                ui.image(art).size(album_size, album_size);
                            }
                        });
                        ui.column().w_fill().children(|ui| {
                            for label in [artist_label, title_label] {
                                ui.row().h(25).w_fill().justify_center().items_center().children(
                                    |ui| {
                                        ui.text(label)
                                            .text_size(14.0)
                                            .text_color(p.foreground)
                                            .w_fill()
                                            .text_align(Align::Center)
                                            .truncate();
                                    },
                                );
                            }
                        });
                    })
                    .1;
                measured_artwork = artwork.rect().w;

                if has_lyrics {
                    // The list is virtual: `show` builds only the rows near
                    // the view. Index into `self.lyrics` instead of cloning
                    // every line (and its text) on every frame; the key
                    // closure keeps its own reference for the same reason the
                    // song list does.
                    let lyrics = &self.lyrics;
                    let list = ui
                        .list(lyrics.len())
                        .row_height(LYRIC_ROW_HEIGHT)
                        .style(cpui::Style::column().w_fill().px(12).pt(4).pb(12))
                        .w(Sizing::Percent(0.7))
                        .fill()
                        .row_key(|index| (lyrics[index].time.to_bits(), index))
                        .show(|ui, index| {
                            let line = &self.lyrics[index];
                            let time = line.time;
                            let is_active = active == Some(index);
                            let row = ui
                                .row()
                                .h(LYRIC_ROW_HEIGHT)
                                .w_fill()
                                .rounded(5)
                                .items_center()
                                .justify_center()
                                .hover(|s| s.bg(p.song_hover))
                                .children_with_response(|ui| {
                                    ui.text(&line.text)
                                        .text_size(if is_active {
                                            20.0
                                        } else {
                                            17.0
                                        })
                                        .text_color(if is_active {
                                            p.primary
                                        } else {
                                            p.foreground
                                        })
                                        .font_weight(if is_active {
                                            FontWeight::SEMIBOLD
                                        } else {
                                            FontWeight::NORMAL
                                        })
                                        .w_fill()
                                        .text_align(Align::Center)
                                        .truncate();
                                })
                                .1;
                            if row.clicked() {
                                self.seek_to(time);
                            }
                        });
                    self.follow_lyrics(ui, &list, active);
                }
            })
            .1;

        ui.local_mut("lyrics-artwork-width", || 0.0_f32, |value| *value = measured_artwork);
        ui.local_mut("lyrics-panel-height", || 470.0_f32, |value| *value = response.rect().h);
        if response.double_clicked() {
            self.navigate_to_page(Page::Gallery);
        }
    }

    /// Scrolls the lyric list to the active line, pausing after a manual scroll.
    fn follow_lyrics(&mut self, ui: &mut Ui<'_>, list: &cpui::Response, active: Option<usize>) {
        let now = Instant::now();
        let manual = self.manual_lyrics_until.is_some_and(|until| now < until);
        let ignoring = self.lyric_scroll_ignore_until.is_some_and(|until| now < until);

        if list.hovered() && ui.input().scroll != 0.0 {
            self.manual_lyrics_until = Some(now + Duration::from_secs(5));
            self.last_auto_lyric = None;
        }

        if !manual
            && !self.paused()
            && let Some(active) = active
            && self.last_auto_lyric != Some(active)
        {
            self.last_auto_lyric = Some(active);
            self.lyric_scroll_ignore_until = Some(now + Duration::from_millis(350));
            ui.set_top_row(list, active.saturating_sub(5), 0.0);
        }

        let (top, _) = ui.top_row(list);
        if !ignoring && self.last_lyric_top.is_some_and(|last| last != top) {
            self.manual_lyrics_until = Some(now + Duration::from_secs(5));
            self.last_auto_lyric = None;
        }
        self.last_lyric_top = Some(top);
    }
}
