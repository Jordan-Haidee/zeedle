//! Pages and the content pane.

pub mod about;
pub mod editor;
pub mod gallery;
pub mod lyrics;
pub mod search;
pub mod settings;

use cpui::{Rect, Sizing, Style, Ui};
use zeedle_core::spectrum::SPECTRUM_BINS;

use crate::{
    app::App,
    components::{Lucide, lucide},
    theme::CONTENT_CORNER_RADIUS,
    types::Page,
};

impl App {
    /// The content pane right of the sidebar: the current page, the player on
    /// the gallery, and the spectrum behind it.
    pub fn content(&mut self, ui: &mut Ui<'_>) {
        if self.blur_requested {
            ui.clear_focus();
            self.blur_requested = false;
        }
        let p = Self::palette(ui);
        ui.container(Style::column().fill().bg(p.panel)).children(|ui| {
            ui.container(
                Style::column()
                    .fill()
                    .bg(p.page)
                    .rounded_tl(CONTENT_CORNER_RADIUS)
                    .overflow_hidden(),
            )
            .children(|ui| {
                match self.page {
                    Page::Gallery => self.gallery_page(ui),
                    Page::Search => self.search_page(ui),
                    Page::Lyrics => self.lyrics_page(ui),
                    Page::Settings => self.settings_page(ui),
                    Page::About => self.about_page(ui),
                }
                if self.page == Page::Gallery {
                    self.player_panel(ui);
                }
            });
            if self.show_spectrum {
                self.spectrum_overlay(ui);
            }
        });
    }

    /// The 48 spectrum bars, half the pane wide, at 30% opacity. One canvas
    /// draws them all: 48 laid-out widgets for 48 plain rectangles cost more
    /// per frame than the bars are worth.
    fn spectrum_overlay(&self, ui: &mut Ui<'_>) {
        let p = Self::palette(ui);
        let bars = &self.playback.spectrum;
        let color = p.primary.alpha(0.3);
        ui.container(Style::default().absolute().bottom(0).left(0).right(0).h(60)).children(|ui| {
            ui.canvas(Sizing::FILL, 60).pointer_events_none().paint(|painter| {
                let (width, height) = painter.size();
                let area = width * 0.5;
                let left = (width - area) / 2.0;
                let bar_width = area / SPECTRUM_BINS as f32;
                for (index, value) in bars.iter().take(SPECTRUM_BINS).enumerate() {
                    let bar_height = value.clamp(0.0, 1.0) * height;
                    // Snap bar edges to whole pixels (shared between
                    // neighbors) and skip corner rounding: fractional
                    // edges and per-bar radii leave dark seams between
                    // bars, where NSH draws one continuous mound.
                    let x0 = (left + index as f32 * bar_width).round();
                    let x1 = (left + (index + 1) as f32 * bar_width).round();
                    painter.rect(
                        Rect::new(x0, height - bar_height, (x1 - x0).max(1.0), bar_height),
                        color,
                    );
                }
            });
        });
    }

    /// The dismissible error bar at the bottom right of the window.
    pub fn error_toast(&mut self, ui: &mut Ui<'_>) {
        let message = if self.page_error.is_empty() {
            self.playback.error.clone()
        } else {
            self.page_error.clone()
        };
        if message.is_empty() {
            return;
        }
        let p = Self::palette(ui);
        let bottom = if self.page == Page::Gallery {
            82.0
        } else {
            12.0
        };
        let response = ui
            .row()
            .absolute()
            .right(15)
            .bottom(bottom)
            .w(cpui::Sizing::Percent(0.8))
            .max_w(334)
            .px(12)
            .py(9)
            .gap(8)
            .items_center()
            .bg(p.danger_surface)
            .rounded(7)
            .border(1, p.danger)
            .active(|s| s.opacity(0.8))
            .children_with_response(|ui| {
                lucide(ui, Lucide::CircleAlert, 16.0, p.danger);
                ui.text(message).text_size(11.0).text_color(p.danger_text).line_clamp(2).w_fill();
            })
            .1;
        if response.clicked() {
            self.page_error.clear();
            if self.audio_enabled {
                zeedle_core::audio::clear_error();
            }
        }
    }

    /// The metadata editor and the delete confirmation, over everything.
    pub fn dialogs(&mut self, ui: &mut Ui<'_>) {
        if self.edit.song.is_some() {
            self.editor_dialog(ui);
        }
        if self.delete_target.is_some() {
            self.delete_dialog(ui);
        }
    }
}
