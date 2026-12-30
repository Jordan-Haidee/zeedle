//! The app's own title bar.

use cpui::{Style, Ui};

use crate::{
    app::App,
    components::{Lucide, lucide},
    theme::TITLE_BAR_HEIGHT,
};

impl App {
    pub fn title_bar(&mut self, ui: &mut Ui<'_>) {
        let p = Self::palette(ui);
        let dark = ui.theme().is_dark();
        let follow_system = self.follow_system_theme;
        let title = "Zeedle CPUI";

        ui.row()
            .w_fill()
            .h(TITLE_BAR_HEIGHT)
            .min_h(TITLE_BAR_HEIGHT)
            .bg(p.panel)
            .drag_window()
            .children(|ui| {
                ui.row().h_fill().w_fill().pl(10).items_center().children(|ui| {
                    ui.container(
                        Style::row()
                            .size(18, 18)
                            .rounded(4)
                            .overflow_hidden()
                            .justify_center()
                            .items_center(),
                    )
                    .children(|ui| match &self.cover {
                        Some(cover) => {
                            ui.image(cover).size(18, 18);
                        }
                        None => {
                            ui.container(Style::default().fill().bg(p.primary));
                        }
                    });
                    ui.container(Style::default().w(6));
                    ui.text(title).text_size(13.0).font_semibold().text_color(p.foreground);
                    ui.spacer();

                    let theme_button = ui
                        .container(
                            Style::row().size(42, 40).justify_center().items_center().opacity(
                                if follow_system {
                                    0.4
                                } else {
                                    1.0
                                },
                            ),
                        )
                        .when(!follow_system, |button| button.hover(|s| s.bg(p.hover)))
                        .children_with_response(|ui| {
                            let icon = if dark {
                                Lucide::Moon
                            } else {
                                Lucide::Sun
                            };
                            lucide(ui, icon, 18.0, p.text_secondary);
                        })
                        .1;
                    if theme_button.clicked() && !follow_system {
                        self.light_ui = !self.light_ui;
                        self.touch_config();
                        ui.set_appearance(if self.light_ui {
                            cpui::Appearance::Light
                        } else {
                            cpui::Appearance::Dark
                        });
                    }

                    ui.container(Style::default().w(1).h(16).bg(p.divider));

                    let minimize = ui
                        .container(Style::row().size(42, 40).justify_center().items_center())
                        .hover(|s| s.bg(p.hover))
                        .children_with_response(|ui| {
                            lucide(ui, Lucide::Minus, 18.0, p.text_secondary);
                        })
                        .1;
                    if minimize.clicked() {
                        ui.minimize_window();
                    }

                    let maximized = ui.window_maximized();
                    let maximize = ui
                        .container(Style::row().size(42, 40).justify_center().items_center())
                        .hover(|s| s.bg(p.hover))
                        .children_with_response(|ui| {
                            lucide(ui, Lucide::Square, 12.0, p.text_secondary);
                        })
                        .1;
                    if maximize.clicked() {
                        ui.set_window_maximized(!maximized);
                    }

                    let close = ui
                        .container(Style::row().size(42, 40).justify_center().items_center())
                        .hover(|s| s.bg(cpui::Color::hex(0xe81123)))
                        .children_with_response(|ui| {
                            lucide(ui, Lucide::X, 14.0, p.text_secondary);
                        })
                        .1;
                    if close.clicked() {
                        ui.request_close();
                    }
                });
            });
    }
}
