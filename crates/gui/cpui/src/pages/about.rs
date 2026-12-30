//! About: the app cover, a one-line description, credits and version.

use cpui::{Align, Style, Ui};

use crate::app::App;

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
        ui.container(Style::column().fill().items_center().justify_center().gap(10)).children(
            |ui| {
                if let Some(cover) = &cover {
                    ui.image(cover).size(120, 120);
                }
                ui.text(format!(
                    "Zeedle CPUI\n{}",
                    self.t("Music at the speed of a blink, designed for pure simplicity")
                ))
                .text_size(14.0)
                .text_color(p.foreground)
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

                ui.text(format!(
                    "{} Jordan Haidee\n{} {APP_VERSION}",
                    self.t("Author:"),
                    self.t("Version:")
                ))
                .text_size(14.0)
                .text_color(p.foreground)
                .text_align(Align::Center)
                .line_clamp(2)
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
            },
        );
    }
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
