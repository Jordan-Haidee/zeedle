//! Settings: playback, window and appearance cards.

use cpui::{FontWeight, Sizing, Style, Ui};

use crate::{
    app::App,
    components::{Lucide, lucide},
    i18n::Language,
};

impl App {
    pub fn settings_page(&mut self, ui: &mut Ui<'_>) {
        let p = Self::palette(ui);
        // The scroll content is as wide as the pane: a vertical scroll sizes
        // its content to fit, so a filling column would shrink to its cards.
        let content_width = ui.window_size().0 - 2.0 - self.sidebar_width.max(1.0);

        ui.container(Style::column().fill()).children(|ui| {
            ui.scroll().fill().children(|ui| {
                ui.column().w(content_width).items_stretch().p(24).gap(20).children(|ui| {
                    // Playback.
                    ui.column().gap(10).rounded(8).border(1, p.border).bg(p.panel).p(16).children(
                        |ui| {
                            ui.text(self.t("Playback"))
                                .text_size(12.0)
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(p.text_tertiary);
                            ui.container(Style::default().h(1).w_fill().bg(p.divider));
                            ui.column().w_fill().gap(6).children(|ui| {
                                ui.text(self.t("Music directory"))
                                    .text_size(13.0)
                                    .text_color(p.text_secondary);
                                ui.row().w_fill().gap(8).items_center().children(|ui| {
                                    ui.row()
                                        .h(32)
                                        .w_fill()
                                        .justify_center()
                                        .items_center()
                                        .rounded(4)
                                        .border(1, p.input_border)
                                        .bg(p.raised)
                                        .px(12)
                                        .children(|ui| {
                                            ui.text(self.directory.to_string_lossy())
                                                .text_size(13.0)
                                                .text_color(p.text_secondary)
                                                .truncate()
                                                .w_fill();
                                        });
                                    // `button` sits within a couple of shades of
                                    // the `panel` card in both themes, so give
                                    // Browse a 1 px `input-border` edge to set
                                    // it apart without changing its fill.
                                    let browse = ui
                                        .row()
                                        .h(32)
                                        .px(12)
                                        .rounded(4)
                                        .border(1, p.input_border)
                                        .bg(p.button)
                                        .justify_center()
                                        .items_center()
                                        .hover(|s| s.bg(p.hover))
                                        .children_with_response(|ui| {
                                            ui.text(self.t("Browse…"))
                                                .text_size(14.0)
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(p.foreground);
                                        })
                                        .1;
                                    if browse.clicked()
                                        && let Some(path) = rfd::FileDialog::new()
                                            .set_title(self.t("Music directory"))
                                            .pick_folder()
                                    {
                                        self.refresh_songs(path);
                                        self.touch_config();
                                    }
                                });
                            });
                            let spectrum_checked = self.show_spectrum;
                            if Self::check_row(ui, spectrum_checked, self.t("Spectrum display")) {
                                self.show_spectrum = !spectrum_checked;
                                if self.audio_enabled {
                                    zeedle_core::audio::set_spectrum_enabled(self.show_spectrum);
                                }
                                self.touch_config();
                            }
                        },
                    );

                    // Window.
                    ui.column().gap(10).rounded(8).border(1, p.border).bg(p.panel).p(16).children(
                        |ui| {
                            ui.text(self.t("Window"))
                                .text_size(12.0)
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(p.text_tertiary);
                            ui.container(Style::default().h(1).w_fill().bg(p.divider));
                            let tray_checked = self.close_to_tray;
                            if Self::check_row(
                                ui,
                                tray_checked,
                                self.t("Keep in system tray when closing"),
                            ) {
                                self.close_to_tray = !tray_checked;
                                self.touch_config();
                            }
                        },
                    );

                    // Appearance.
                    ui.column().gap(10).rounded(8).border(1, p.border).bg(p.panel).p(16).children(
                        |ui| {
                            ui.text(self.t("Appearance"))
                                .text_size(12.0)
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(p.text_tertiary);
                            ui.container(Style::default().h(1).w_fill().bg(p.divider));
                            let follow_checked = self.follow_system_theme;
                            if Self::check_row(ui, follow_checked, self.t("Follow system theme")) {
                                if follow_checked {
                                    let dark = ui.theme().is_dark();
                                    self.follow_system_theme = false;
                                    self.light_ui = !dark;
                                    ui.set_appearance(if dark {
                                        cpui::Appearance::Dark
                                    } else {
                                        cpui::Appearance::Light
                                    });
                                } else {
                                    self.follow_system_theme = true;
                                    ui.set_appearance(cpui::Appearance::System);
                                }
                                self.touch_config();
                            }
                            ui.column().w_fill().gap(6).children(|ui| {
                                ui.text(self.t("Language"))
                                    .text_size(13.0)
                                    .text_color(p.text_secondary);
                                ui.row().gap(8).w_fill().children(|ui| {
                                    let selected = self.language;
                                    for language in Language::ALL {
                                        let is_selected = selected == language;
                                        let button = ui
                                            .row()
                                            .h(26)
                                            .w(Sizing::Grow(1.0))
                                            .rounded(4)
                                            .justify_center()
                                            .items_center()
                                            .border(
                                                1,
                                                if is_selected {
                                                    p.primary
                                                } else {
                                                    p.input_border
                                                },
                                            )
                                            .bg(if is_selected {
                                                p.primary
                                            } else {
                                                p.hover
                                            })
                                            .children_with_response(|ui| {
                                                ui.text(language.name())
                                                    .text_size(14.0)
                                                    .text_color(if is_selected {
                                                        p.primary_foreground
                                                    } else {
                                                        p.foreground
                                                    })
                                                    .truncate();
                                            })
                                            .1;
                                        if button.clicked() {
                                            self.language = language;
                                            self.touch_config();
                                        }
                                    }
                                });
                            });
                        },
                    );
                });
            });
        });
    }

    /// A checkbox and its label, both toggling; returns whether it was pressed.
    pub(crate) fn check_row(ui: &mut Ui<'_>, checked: bool, label: &str) -> bool {
        let p = Self::palette(ui);
        ui.row()
            .gap(10)
            .items_center()
            .children_with_response(|ui| {
                let mut style =
                    Style::row().size(18, 18).rounded(4).justify_center().items_center().border(
                        1,
                        if checked {
                            p.primary
                        } else {
                            p.checkbox_border
                        },
                    );
                if checked {
                    style = style.bg(p.primary);
                }
                ui.container(style).children(|ui| {
                    if checked {
                        lucide(ui, Lucide::Check, 15.0, p.primary_foreground);
                    }
                });
                ui.text(label).text_size(14.0).text_color(p.foreground);
            })
            .1
            .clicked()
    }
}
