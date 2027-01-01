//! About: the app cover, name, version, description, credits, and — on
//! Windows — the update check/download/install card.

use cpui::{Align, FontWeight, Sizing, Style, Ui};

use crate::app::{App, UpdateStatus};

/// Where a link in the about page goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AboutLink {
    Rodio,
    Cpui,
    Github,
}

const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

impl App {
    pub fn about_page(&mut self, ui: &mut Ui<'_>) {
        let p = Self::palette(ui);
        let cover = self.cover.clone();
        // The scroll content is as wide as the pane, as on the Settings page:
        // a shrink-wrapped scroll column would hug the centered cards.
        let content_width = ui.window_size().0 - 2.0 - self.sidebar_width.max(1.0);
        ui.container(Style::column().fill()).children(|ui| {
            ui.scroll().fill().children(|ui| {
                ui.row().w(content_width).justify_center().p(20).children(|ui| {
                    ui.column().w(440).gap(16).children(|ui| {
                        // Identity card: cover, name, version, description
                        // and credits, centered.
                        ui.column()
                            .w_fill()
                            .gap(8)
                            .items_center()
                            .rounded(8)
                            .border(1, p.border)
                            .bg(p.panel)
                            .p(18)
                            .children(|ui| {
                                if let Some(cover) = &cover {
                                    ui.image(cover).size(64, 64);
                                }
                                ui.text("Zeedle CPUI")
                                    .text_size(20.0)
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.foreground)
                                    .text_align(Align::Center);
                                ui.text(self.t("Version {}").replace("{}", APP_VERSION))
                                    .text_size(13.0)
                                    .text_color(p.text_tertiary)
                                    .text_align(Align::Center);
                                ui.text(self.t(
                                    "Music at the speed of a blink, designed for pure simplicity",
                                ))
                                .text_size(13.0)
                                .text_color(p.text_secondary)
                                .text_align(Align::Center)
                                .line_clamp(2)
                                .w_fill();

                                let clicked = ui
                                    .rich_text(|t| {
                                        t.text(format!("{} ", self.t("Built by")));
                                        t.link("Rodio", AboutLink::Rodio);
                                        t.text(format!(" {} ", self.t("and")));
                                        t.link("CPUI", AboutLink::Cpui);
                                    })
                                    .text_size(14.0)
                                    .text_align(Align::Center)
                                    .w_fill()
                                    .clicked_key();
                                if let Some(link) = clicked {
                                    let url = match link {
                                        AboutLink::Rodio => "https://github.com/RustAudio/rodio",
                                        AboutLink::Cpui => "https://cpui.io",
                                        AboutLink::Github => "https://github.com/DEEIX-AI/cpui",
                                    };
                                    open_link(url);
                                }

                                ui.text(format!("{} Jordan Haidee", self.t("Author:")))
                                    .text_size(14.0)
                                    .text_color(p.foreground)
                                    .text_align(Align::Center)
                                    .w_fill();

                                let clicked = ui
                                    .rich_text(|t| {
                                        t.link("Github", AboutLink::Github);
                                    })
                                    .text_size(14.0)
                                    .text_align(Align::Center)
                                    .clicked_key();
                                if clicked == Some(AboutLink::Github) {
                                    open_link("https://github.com/DEEIX-AI/cpui");
                                }
                            });

                        // The updates card is Windows-only, like the
                        // automatic check that feeds it.
                        #[cfg(windows)]
                        self.updates_card(ui);
                    });
                });
            });
        });
    }

    /// The Updates card: status, actions, download progress and the
    /// automatic-check checkbox.
    #[cfg_attr(not(windows), allow(dead_code))]
    fn updates_card(&mut self, ui: &mut Ui<'_>) {
        let p = Self::palette(ui);
        let status = self.update_status;
        let available_version =
            self.update_available.as_ref().map_or_else(String::new, |info| info.version.clone());
        let html_url =
            self.update_available.as_ref().map_or_else(String::new, |info| info.html_url.clone());
        let status_text = match status {
            UpdateStatus::Checking => self.t("Checking for updates...").to_owned(),
            UpdateStatus::UpToDate => self.t("You're up to date.").to_owned(),
            UpdateStatus::Available => {
                self.t("Version {} is available for download.").replace("{}", &available_version)
            }
            UpdateStatus::Downloading => self.t("Downloading update...").to_owned(),
            UpdateStatus::Downloaded => {
                self.t("Update downloaded and ready to install.").to_owned()
            }
            UpdateStatus::Failed => self.t("Update check failed.").to_owned(),
            UpdateStatus::Idle => self.t("Check for the latest version of Zeedle.").to_owned(),
        };
        let error = self.update_error.clone();
        let progress = self.update_progress;
        let progress_text = self.update_progress_text.clone();

        ui.column().w_fill().gap(10).rounded(8).border(1, p.border).bg(p.panel).p(14).children(
            |ui| {
                ui.text(self.t("Updates"))
                    .text_size(12.0)
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(p.text_tertiary);
                ui.container(Style::default().h(1).w_fill().bg(p.divider));
                ui.text(status_text)
                    .text_size(13.0)
                    .text_color(p.text_secondary)
                    .text_align(Align::Center)
                    .line_clamp(2)
                    .w_fill();
                if status == UpdateStatus::Failed && !error.is_empty() {
                    ui.text(error)
                        .text_size(12.0)
                        .text_color(p.danger_text)
                        .text_align(Align::Center)
                        .line_clamp(3)
                        .w_fill();
                }
                if status == UpdateStatus::Downloading {
                    ui.column().w_fill().gap(6).children(|ui| {
                        ui.container(
                            Style::default().h(6).w_fill().rounded(3).bg(p.hover).overflow_hidden(),
                        )
                        .children(|ui| {
                            ui.container(
                                Style::default()
                                    .h_fill()
                                    .w(Sizing::Percent((progress / 100.0).clamp(0.0, 1.0)))
                                    .rounded(3)
                                    .bg(p.primary),
                            );
                        });
                        ui.text(progress_text)
                            .text_size(12.0)
                            .text_color(p.text_tertiary)
                            .text_align(Align::Center)
                            .w_fill();
                    });
                }

                ui.column().w_fill().gap(8).children(|ui| {
                    if status == UpdateStatus::Available || status == UpdateStatus::Downloaded {
                        ui.row().w_fill().justify_center().gap(8).children(|ui| {
                            if status == UpdateStatus::Available {
                                if update_button(ui, self.t("Download update"), true) {
                                    self.start_update_download();
                                }
                                if update_button(ui, self.t("Release notes"), false)
                                    && !html_url.is_empty()
                                {
                                    open_link(&html_url);
                                }
                            }
                            if status == UpdateStatus::Downloaded
                                && update_button(ui, self.t("Install update"), true)
                                && self.install_downloaded_update()
                            {
                                // Quit for real, never hide to the tray: the
                                // config was already saved before launching,
                                // and the installer must replace the app files.
                                ui.quit();
                            }
                        });
                    }
                    if status != UpdateStatus::Checking && status != UpdateStatus::Downloading {
                        ui.row().w_fill().justify_center().gap(8).children(|ui| {
                            if update_button(ui, self.t("Check for updates"), false) {
                                self.start_update_check(true, false, None);
                            }
                            if status == UpdateStatus::Available
                                && update_button(ui, self.t("Skip this version"), false)
                            {
                                self.skip_available_update();
                            }
                        });
                    }
                });

                ui.row().w_fill().justify_center().children(|ui| {
                    let enabled = self.config.check_for_updates;
                    if Self::check_row(ui, enabled, self.t("Automatically check for updates")) {
                        self.config.check_for_updates = !enabled;
                        self.touch_config();
                        log::info!("automatic update checks {}", self.config.check_for_updates);
                        // Turning the switch on is an explicit request: check now.
                        if self.config.check_for_updates {
                            self.start_update_check(true, false, None);
                        }
                    }
                });
            },
        );
    }
}

/// A fixed-size 190×32 button in the app's style, matching the update
/// buttons of the other frontends; primary buttons use the accent fill.
/// Returns whether it was clicked.
fn update_button(ui: &mut Ui<'_>, label: &str, primary: bool) -> bool {
    let p = App::palette(ui);
    ui.row()
        .w(190)
        .h(32)
        .px(14)
        .rounded(4)
        .justify_center()
        .items_center()
        .bg(if primary {
            p.primary
        } else {
            p.button
        })
        .border(
            1,
            if primary {
                p.primary
            } else {
                p.input_border
            },
        )
        .hover(|s| {
            s.bg(if primary {
                p.primary
            } else {
                p.hover
            })
        })
        .children_with_response(|ui| {
            ui.text(label).text_size(13.0).font_weight(FontWeight::MEDIUM).text_color(if primary {
                p.primary_foreground
            } else {
                p.foreground
            });
        })
        .1
        .clicked()
}

fn open_link(url: &str) {
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        log::error!("only HTTP and HTTPS links can be opened: {url}");
        return;
    }
    if let Err(error) = open::that(url) {
        log::error!("failed to open {url}: {error}");
    }
}
