//! The collapsible navigation sidebar.

use cpui::{Motion, MotionEffect, Style, Ui};

use crate::{
    app::App,
    components::{Lucide, icon_in_box},
    theme::{MOTION_FAST, MOTION_SIDEBAR, NAV_ITEM_HEIGHT, SIDEBAR_COLLAPSED, SIDEBAR_EXPANDED},
    types::Page,
};

impl App {
    pub fn sidebar(&mut self, ui: &mut Ui<'_>) {
        let p = Self::palette(ui);
        let motion = if ui.theme().motion_enabled(MotionEffect::Feedback) {
            MOTION_SIDEBAR
        } else {
            0.0
        };
        let progress = ui.animate_with(
            "sidebar-width",
            if self.sidebar_expanded {
                1.0
            } else {
                0.0
            },
            Motion::new(motion).ease_out(),
        );
        // `animate_with` times a change across the whole 0..1 range; animating
        // the pixels themselves would take `MOTION_SIDEBAR` seconds per pixel.
        let width = SIDEBAR_COLLAPSED + (SIDEBAR_EXPANDED - SIDEBAR_COLLAPSED) * progress;
        self.sidebar_width = width;
        let label_motion = if ui.theme().motion_enabled(MotionEffect::Feedback) {
            MOTION_FAST
        } else {
            0.0
        };
        let label_alpha = ui.animate_with(
            "sidebar-label",
            if self.sidebar_expanded {
                1.0
            } else {
                0.0
            },
            Motion::new(label_motion).ease_out(),
        );
        let expanded = self.sidebar_expanded;

        ui.container(
            Style::column().w(width).h_fill().bg(p.panel).px(6).pt(9).pb(10).overflow_hidden(),
        )
        .children(|ui| {
            // The expand/collapse control, 36 px high with a 10 px bottom margin.
            let toggle = ui
                .row()
                .h(36)
                .w_fill()
                .mb(10)
                .gap(10)
                .pl(14)
                .pr(10)
                .rounded(8)
                .hover(|s| s.bg(p.hover))
                .children_with_response(|ui| {
                    let icon = if expanded {
                        Lucide::PanelLeftClose
                    } else {
                        Lucide::PanelLeftOpen
                    };
                    icon_in_box(ui, 20.0, 18.0, icon, 18.0, p.text_secondary);
                })
                .1;
            if toggle.clicked() {
                self.sidebar_expanded = !expanded;
                self.touch_config();
            }
            ui.container(Style::default().h(5));

            self.nav_item(ui, Lucide::ListMusic, "Gallery", Page::Gallery, label_alpha);
            self.nav_item(ui, Lucide::Search, "Search", Page::Search, label_alpha);
            self.nav_item(ui, Lucide::Captions, "Lyrics", Page::Lyrics, label_alpha);
            ui.spacer();
            ui.container(Style::default().mx(1).mb(8).h(1).w_fill().bg(p.border));
            self.nav_item(ui, Lucide::Settings, "Settings", Page::Settings, label_alpha);
            self.nav_item(ui, Lucide::CircleHelp, "About", Page::About, label_alpha);
        });
    }

    fn nav_item(
        &mut self,
        ui: &mut Ui<'_>,
        icon: Lucide,
        label: &str,
        page: Page,
        label_alpha: f32,
    ) {
        let p = Self::palette(ui);
        let selected = self.page == page;
        let expanded = self.sidebar_expanded;
        let translated = self.t(label);
        let response = ui
            .row()
            .h(NAV_ITEM_HEIGHT)
            .w_fill()
            .mb(5)
            .gap(if expanded {
                10
            } else {
                0
            })
            .pl(14)
            .pr(10)
            .rounded(8)
            .bg(if selected {
                p.hover
            } else {
                p.panel
            })
            .hover(|s| s.bg(p.hover))
            .active(|s| s.opacity(0.7))
            .overflow_hidden()
            .children_with_response(|ui| {
                if selected {
                    ui.container(
                        Style::default()
                            .absolute()
                            .left(3)
                            .top(11)
                            .w(3)
                            .h(16)
                            .rounded(2)
                            .bg(p.primary),
                    );
                }
                icon_in_box(
                    ui,
                    20.0,
                    18.0,
                    icon,
                    18.0,
                    if selected {
                        p.primary
                    } else {
                        p.text_secondary
                    },
                );
                let label_color = if selected {
                    p.foreground
                } else {
                    p.text_secondary
                };
                ui.text(translated)
                    .text_size(14.0)
                    // Fading the ink, not the layer: an opacity layer clips a
                    // filling child to nothing in a row.
                    .text_color(label_color.alpha(label_alpha))
                    .font_weight(if selected {
                        cpui::FontWeight::SEMIBOLD
                    } else {
                        cpui::FontWeight::NORMAL
                    })
                    .when(expanded, |text| text.w_fill().truncate());
            })
            .1;
        if response.clicked() {
            self.navigate_to_page(page);
        }
    }
}
