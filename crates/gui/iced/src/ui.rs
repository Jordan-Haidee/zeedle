use iced::{
    Center, Color, Element, Fill, FillPortion, Font, Theme, border, color, font,
    widget::{
        Space, button, checkbox, column, container, image, mouse_area, row, scrollable, slider,
        stack, svg, text, text_input,
    },
};

use super::{Message as M, Player, SortField, timestamp};

type View<'a> = Element<'a, M>;
pub(super) const FONT: Font = Font::with_name(if cfg!(windows) {
    "Microsoft YaHei UI"
} else if cfg!(target_os = "macos") {
    "PingFang SC"
} else {
    "Noto Sans CJK SC"
});
const BOLD: Font = Font {
    weight: font::Weight::Bold,
    ..FONT
};
const MEDIUM: Font = Font {
    weight: font::Weight::Medium,
    ..FONT
};
#[derive(Clone, Copy)]
struct Colors {
    bg: Color,
    panel: Color,
    fg: Color,
    muted: Color,
    accent: Color,
    raised: Color,
    hover: Color,
    track: Color,
}
fn colors(light: bool) -> Colors {
    if light {
        Colors {
            bg: Color::WHITE,
            panel: color!(0xf5f5f6),
            fg: color!(0x1a1a1a),
            muted: color!(0x666666),
            accent: color!(0x005fb8),
            raised: color!(0xe8e9ec),
            hover: color!(0xfafafa),
            track: color!(0xd6d6d6),
        }
    } else {
        Colors {
            bg: color!(0x141414),
            panel: color!(0x272727),
            fg: Color::WHITE,
            muted: color!(0xc4c4c4),
            accent: color!(0x6cc4ff),
            raised: color!(0x323232),
            hover: color!(0x2a2a2c),
            track: color!(0x2a2a2a),
        }
    }
}
fn icon(name: &str, size: f32, tint: Color) -> View<'static> {
    let raw = zeedle_assets::icon_svg(&format!("{name}.svg")).expect("shared icon");
    svg(svg::Handle::from_memory(raw.as_bytes()))
        .width(size)
        .height(size)
        .style(move |_, _| svg::Style {
            color: Some(tint),
        })
        .into()
}
fn flat(c: Colors, selected: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, status| button::Style {
        background: (selected
            || matches!(status, button::Status::Hovered | button::Status::Pressed))
        .then_some(c.raised.into()),
        text_color: c.fg,
        border: border::rounded(8),
        ..Default::default()
    }
}

fn clip(value: &str, tint: Color, bold: bool) -> View<'_> {
    container(
        text(value)
            .size(14)
            .font(if bold {
                BOLD
            } else {
                FONT
            })
            .color(tint)
            .wrapping(text::Wrapping::None),
    )
    .clip(true)
    .width(Fill)
    .into()
}
fn rail(c: Colors) -> impl Fn(&Theme, slider::Status) -> slider::Style {
    move |theme, status| {
        let mut style = slider::default(theme, status).with_circular_handle(9);
        style.rail.backgrounds = (c.accent.into(), c.track.into());
        style.rail.width = 4.;
        style.handle.background = c.accent.into();
        style.handle.border_color = c.raised;
        style.handle.border_width = 2.5;
        style
    }
}
impl Player {
    pub(super) fn tr(&self, key: &'static str) -> &'static str {
        // NSH's catalog uses one quoted string per locale and key.
        static CATALOG: std::sync::LazyLock<std::collections::HashMap<(&str, &str), &str>> =
            std::sync::LazyLock::new(|| {
                let mut map = std::collections::HashMap::new();
                let mut key = "";
                for line in include_str!("../../nsh/locales/app.yml").lines() {
                    if let Some(name) = line.strip_suffix(':') {
                        key = name.trim_matches('"');
                    } else if let Some((lang, value)) = line.trim().split_once(": ") {
                        map.insert((key, lang), value.trim_matches('"'));
                    }
                }
                map
            });
        let locale = match self.config.lang.as_str() {
            "zh" => "zh-CN",
            other => other,
        };
        CATALOG.get(&(key, locale)).copied().unwrap_or(key)
    }
    fn logo(&self, size: f32) -> View<'_> {
        if let Some(handle) = &self.details.cover {
            image(handle.clone()).width(size).height(size).into()
        } else {
            cover(size)
        }
    }
    fn title(&self, c: Colors) -> View<'_> {
        let control = |name: &str, size, msg| {
            button(container(icon(name, size, c.muted)).center_x(45).center_y(38))
                .style(flat(c, false))
                .padding(0)
                .on_press(msg)
        };
        row![
            mouse_area(
                row![Space::new().width(5), cover(18.), text("Zeedle Iced").size(14).font(BOLD)]
                    .spacing(6)
                    .align_y(Center)
                    .height(40)
                    .width(Fill)
            )
            .on_press(M::Drag)
            .on_double_click(M::Maximize),
            control(
                if self.config.light_ui {
                    "sun"
                } else {
                    "moon"
                },
                18.,
                M::Theme
            ),
            control("minus", 14., M::Minimize),
            control("square", 12., M::Maximize),
            control("x", 14., M::Close)
        ]
        .height(40)
        .into()
    }
    fn sidebar(&self, c: Colors) -> View<'_> {
        let expanded = self.config.sidebar_expanded;
        let item = |name: &str, label: &'static str, page: i32| {
            let active = self.config.current_page == page;
            let tint = if active {
                c.accent
            } else {
                c.muted
            };
            let mut content = row![
                container(Space::new()).width(3).height(16).style(move |_| container::Style {
                    background: active.then_some(c.accent.into()),
                    border: border::rounded(2),
                    ..Default::default()
                }),
                Space::new().width(8),
                icon(name, 18., tint)
            ]
            .align_y(Center)
            .height(38);
            if expanded {
                content =
                    content.push(Space::new().width(14)).push(text(label).size(14).color(tint));
            }
            button(content).width(Fill).padding([0, 4]).style(flat(c, active)).on_press(
                if page < 0 {
                    M::Expand
                } else {
                    M::Page(page)
                },
            )
        };
        column![
            item(
                if expanded {
                    "panel-left-close"
                } else {
                    "panel-left-open"
                },
                "",
                -1
            ),
            Space::new().height(4),
            item("list-music", self.tr("Gallery"), 0),
            item("search", self.tr("Search"), 1),
            item("captions", self.tr("Lyrics"), 2),
            Space::new().height(Fill),
            container(Space::new())
                .width(Fill)
                .height(1)
                .style(move |_| container::background(c.raised)),
            item("settings", self.tr("Settings"), 3),
            item("circle-help", self.tr("About"), 4)
        ]
        .width(if expanded {
            200
        } else {
            54
        })
        .padding(iced::Padding {
            top: 9.,
            bottom: 16.,
            left: 6.,
            right: 6.,
        })
        .spacing(5)
        .into()
    }
    fn library_view(&self, c: Colors, search: bool) -> View<'_> {
        let mut page = column![];
        if search {
            page = page.push(
                row![
                    text_input(self.tr("Search songs or artists..."), &self.query)
                        .id("query")
                        .size(14)
                        .on_input(M::Search),
                    button(icon("x", 14., c.muted))
                        .style(flat(c, false))
                        .on_press(M::Search(String::new()))
                ]
                .align_y(Center)
                .padding([6, 12]),
            );
            if self.query.trim().is_empty() {
                return page
                    .push(
                        container(
                            column![
                                icon("search", 44., c.muted),
                                text(self.tr("Type to search your music")).size(14).color(c.muted)
                            ]
                            .spacing(10)
                            .align_x(Center),
                        )
                        .center(Fill),
                    )
                    .into();
            }
            page = page.push(
                text(
                    self.tr("{count} results found")
                        .replace("{count}", &self.visible.len().to_string()),
                )
                .size(14)
                .color(c.muted),
            );
        } else {
            let mut header = row![];
            for (label, key, field) in [
                (self.tr("Title"), "BySongName", SortField::Title),
                (self.tr("Artist"), "BySinger", SortField::Artist),
                (self.tr("Duration"), "ByDuration", SortField::Duration),
            ] {
                let mut content =
                    row![text(label).size(14).color(c.muted)].align_y(Center).spacing(5);
                if self.config.sort_key == key {
                    content = content.push(icon(
                        if self.config.sort_ascending {
                            "arrow-up"
                        } else {
                            "arrow-down"
                        },
                        12.,
                        c.muted,
                    ));
                }
                header = header.push(
                    button(
                        row![
                            Space::new().width(FillPortion(2)),
                            container(content).width(FillPortion(3))
                        ]
                        .height(30)
                        .align_y(Center),
                    )
                    .padding(0)
                    .width(Fill)
                    .style(flat(c, false))
                    .on_press(M::Sort(key, field)),
                );
            }
            page = page.push(header);
        }
        if self.tracks.is_empty() {
            return page
                .push(
                    container(
                        button(if self.loading {
                            self.tr("Reading your music library…")
                        } else {
                            self.tr("Choose a folder with MP3, FLAC, WAV or OGG files")
                        })
                        .on_press_maybe((!self.loading).then_some(M::Choose))
                        .style(flat(c, false)),
                    )
                    .center(Fill),
                )
                .into();
        }
        // Keep rows just outside the viewport alive while scrolling large libraries.
        let count = if search {
            self.visible.len()
        } else {
            self.tracks.len()
        };
        let y = if search {
            self.search_y
        } else {
            self.config.gallery_viewport_y
        };
        let start = ((y / 30.) as usize).saturating_sub(8).min(count);
        let end = (start + (self.viewport_height.max(510.) / 30.).ceil() as usize + 16).min(count);
        let mut list = column![Space::new().height(start as f32 * 30.)].width(Fill);
        for idx in start..end {
            let i = if search {
                self.visible[idx]
            } else {
                idx
            };
            let s = &self.tracks[i];
            let active = self.current == Some(i);
            let fg = if active {
                c.accent
            } else {
                c.fg
            };
            let bg = if active {
                c.raised
            } else if self.hover == Some(i) {
                c.hover
            } else {
                Color::TRANSPARENT
            };
            let mut cells = row![Space::new().width(FillPortion(40))];
            for (j, value) in [&s.song_name, &s.singer, &s.duration].into_iter().enumerate() {
                cells = cells.push(
                    container(clip(value, fg, active && j == 0))
                        .width(FillPortion(if j == 2 {
                            60
                        } else {
                            100
                        }))
                        .center_y(30),
                );
            }
            list = list.push(
                mouse_area(container(cells).style(move |_| container::background(bg)))
                    .on_enter(M::Hover(Some(i)))
                    .on_exit(M::Hover(None))
                    .on_right_press(M::Dialog(super::editor::Action::Menu(i)))
                    .on_double_click(M::Play(i)),
            );
        }
        list = list.push(Space::new().height((count - end) as f32 * 30.));
        page.push(
            scrollable(list)
                .id(if search {
                    "results"
                } else {
                    "gallery"
                })
                .on_scroll(move |v| M::Scrolled(search, v.absolute_offset().y))
                .height(Fill)
                .direction(scrollable::Direction::Vertical(
                    scrollable::Scrollbar::new().width(4).scroller_width(4),
                )),
        )
        .into()
    }
    fn lyrics(&self, c: Colors) -> View<'_> {
        let mut info = column![self.logo(194.)].spacing(6).align_x(Center);
        if let Some(i) = self.current {
            let s = &self.tracks[i];
            for value in [&s.song_name, &s.singer, &self.details.album] {
                info = info.push(text(value).size(14));
            }
        }
        let mut body = row![container(info).center_x(FillPortion(3)).center_y(Fill)];
        if !self.details.lines.is_empty() {
            let mut lyrics = column![];
            for (i, (time, line)) in self.details.lines.iter().enumerate() {
                let active = self.active_line() == i + 1;
                lyrics = lyrics.push(
                    button(
                        container(
                            text(line)
                                .size(if active {
                                    18
                                } else {
                                    15
                                })
                                .color(if active {
                                    c.accent
                                } else {
                                    c.fg
                                }),
                        )
                        .center_x(Fill)
                        .center_y(40),
                    )
                    .padding(0)
                    .style(flat(c, false))
                    .on_press(M::Seek(*time)),
                );
            }
            body = body.push(scrollable(lyrics).id("lyrics").width(FillPortion(7)).height(Fill));
        }
        mouse_area(body).on_double_click(M::Page(0)).into()
    }
    fn settings(&self, c: Colors) -> View<'_> {
        let card = move |content: View<'static>| {
            container(content).padding(16).width(Fill).style(move |_| container::Style {
                background: Some(c.panel.into()),
                border: border::rounded(8).width(1).color(c.raised),
                ..Default::default()
            })
        };
        // NSH's checkRow: an 18px checkbox and a label that also toggles, 10px apart.
        let check_row = |checked: bool, label: &'static str, msg: M| -> View<'static> {
            let label_button = button(text(label).size(14).color(c.fg))
                .style(button::text)
                .padding(0)
                .on_press(msg.clone());
            let toggle_msg = msg.clone();
            let box_ = checkbox(checked)
                .size(18)
                .style(move |_, _| checkbox::Style {
                    background: if checked {
                        c.accent
                    } else {
                        Color::TRANSPARENT
                    }
                    .into(),
                    icon_color: c.bg,
                    border: border::rounded(3).width(1).color(if checked {
                        c.accent
                    } else {
                        c.muted
                    }),
                    text_color: Some(c.fg),
                })
                .on_toggle(move |_| toggle_msg.clone());
            row![box_, label_button].spacing(10).align_y(Center).into()
        };
        let browse = button(
            container(text(self.tr("Browse…")).size(14).font(MEDIUM).color(c.fg)).center_y(32),
        )
        .padding([0, 12])
        .style(move |_, status| button::Style {
            background: Some(
                if matches!(status, button::Status::Hovered | button::Status::Pressed) {
                    c.hover
                } else {
                    c.raised
                }
                .into(),
            ),
            text_color: c.fg,
            border: border::rounded(4).width(1).color(c.raised),
            ..Default::default()
        })
        .on_press(M::Choose);
        let mut languages = row![].spacing(6);
        for (code, label) in [
            ("en", "English"),
            ("zh", "中文"),
            ("es", "Español"),
            ("fr", "Français"),
            ("de", "Deutsch"),
            ("ru", "Русский"),
        ] {
            // NSH saves "zh"; accept the legacy "zh-CN" already written to shared configs.
            let selected = self.config.lang == code
                || (code == "en" && self.config.lang.is_empty())
                || (code == "zh" && self.config.lang == "zh-CN");
            languages = languages.push(
                button(
                    container(text(label).size(14).color(if selected {
                        c.bg
                    } else {
                        c.fg
                    }))
                    .center_x(Fill)
                    .center_y(26),
                )
                .width(Fill)
                .padding(0)
                .style(move |_, _| button::Style {
                    background: Some(
                        if selected {
                            c.accent
                        } else {
                            c.hover
                        }
                        .into(),
                    ),
                    text_color: if selected {
                        c.bg
                    } else {
                        c.fg
                    },
                    border: border::rounded(4).width(1).color(if selected {
                        c.accent
                    } else {
                        c.raised
                    }),
                    ..Default::default()
                })
                .on_press(M::Language(code)),
            );
        }
        let title = |key| text(self.tr(key)).size(12).color(c.muted).font(BOLD);
        let line = || {
            container(Space::new())
                .width(Fill)
                .height(1)
                .style(move |_| container::background(c.raised))
        };
        scrollable(
            column![
                card(
                    column![
                        title("Playback"),
                        line(),
                        column![
                            text(self.tr("Music directory")).size(13).color(c.muted),
                            row![
                                container(
                                    text(self.config.song_dir.display().to_string())
                                        .size(13)
                                        .color(c.muted)
                                        .wrapping(text::Wrapping::None)
                                )
                                .clip(true)
                                .width(Fill)
                                .height(32)
                                .padding([0, 12])
                                .center_y(32)
                                .style(move |_| container::Style {
                                    background: Some(c.raised.into()),
                                    border: border::rounded(4).width(1).color(c.raised),
                                    ..Default::default()
                                }),
                                browse
                            ]
                            .spacing(8)
                            .align_y(Center)
                        ]
                        .spacing(6),
                        check_row(
                            self.config.show_spectrum,
                            self.tr("Spectrum display"),
                            M::Spectrum
                        )
                    ]
                    .spacing(10)
                    .into()
                ),
                card(
                    column![
                        title("Window"),
                        line(),
                        check_row(
                            self.config.close_to_tray,
                            self.tr("Keep in system tray when closing"),
                            M::KeepTray
                        )
                    ]
                    .spacing(10)
                    .into()
                ),
                card(
                    column![
                        title("Appearance"),
                        line(),
                        check_row(
                            self.config.follow_system_theme,
                            self.tr("Follow system theme"),
                            M::Follow
                        ),
                        column![text(self.tr("Language")).size(13).color(c.muted), languages]
                            .spacing(6)
                    ]
                    .spacing(10)
                    .into()
                )
            ]
            .spacing(20)
            .padding(24),
        )
        .height(Fill)
        .into()
    }
    fn controls(&self, c: Colors) -> View<'_> {
        let pos = self.preview.unwrap_or(self.state.position);
        let name = self.current.map_or_else(
            || self.tr("No song selected").to_owned(),
            |i| format!("{} - {}", self.tracks[i].song_name, self.tracks[i].singer),
        );
        let random = self.config.play_mode == "Random";
        let control = |icon_name: &str, size, active, msg| {
            container(
                button(
                    container(icon(
                        icon_name,
                        size,
                        if active {
                            c.accent
                        } else {
                            c.muted
                        },
                    ))
                    .center(38),
                )
                .padding(0)
                .style(flat(c, false))
                .on_press(msg),
            )
            .center_x(FillPortion(6))
        };
        let bar = row![
            mouse_area(
                row![
                    container(self.logo(40.)).center_x(FillPortion(1)),
                    container(text(name).size(14).wrapping(text::Wrapping::None))
                        .center_x(FillPortion(4))
                        .clip(true)
                ]
                .width(FillPortion(35))
                .align_y(Center)
            )
            .on_double_click(M::Page(2)),
            control(
                if self.config.play_mode == "Recursive" {
                    "repeat-2"
                } else {
                    "repeat"
                },
                18.,
                !random,
                M::Mode(false)
            ),
            control("skip-back", 24., false, M::Step(false)),
            control(
                if self.state.paused {
                    "play"
                } else {
                    "pause"
                },
                24.,
                true,
                M::Toggle
            ),
            control("skip-forward", 24., false, M::Step(true)),
            control("shuffle", 18., random, M::Mode(true)),
            mouse_area(
                container(
                    text(format!("{} / {}", timestamp(pos), timestamp(self.state.duration)))
                        .size(14)
                )
                .center_x(FillPortion(25))
                .center_y(64)
            )
            .on_double_click(M::Page(2)),
            mouse_area(
                container(stack![
                    container(icon("volume-2", 20., c.muted)).center(Fill),
                    if self.volume_open || self.volume_preview.is_some() {
                        View::from(
                            container(
                                iced::widget::vertical_slider(
                                    0.0..=1.0,
                                    self.volume_preview.unwrap_or(self.config.volume),
                                    M::Volume,
                                )
                                .step(0.01)
                                .width(20)
                                .height(40)
                                .on_release(M::VolumeCommit)
                                .style(move |theme, status| {
                                    rail(c)(theme, status).with_circular_handle(5)
                                }),
                            )
                            .align_right(Fill)
                            .center_y(Fill),
                        )
                    } else {
                        View::from(Space::new())
                    }
                ])
                .width(FillPortion(10))
                .height(64)
            )
            .on_enter(M::VolumePanel(true))
            .on_exit(M::VolumePanel(false))
        ]
        .align_y(Center)
        .height(64);
        column![
            container(
                slider(0.0..=self.state.duration.max(1.), pos, M::Preview)
                    .step(0.1_f32)
                    .on_release(M::Commit)
                    .height(16)
                    .style(rail(c))
            )
            .padding([0, 10]),
            bar
        ]
        .height(80)
        .into()
    }
    // NSH overlays the spectrum on the bottom of the content pane (half width,
    // centered, bars up to 60px) whatever page is showing.
    fn spectrum(&self, c: Colors) -> View<'_> {
        let mut bars = row![].align_y(iced::Bottom).height(60).width(Fill);
        for &bar in &self.state.spectrum {
            bars = bars.push(
                container(Space::new())
                    .width(Fill)
                    .height(bar.clamp(0., 1.) * 60.)
                    .style(move |_| container::background(c.accent.scale_alpha(0.3))),
            );
        }
        container(column![
            Space::new().height(Fill),
            row![
                Space::new().width(FillPortion(1)),
                bars.width(FillPortion(2)),
                Space::new().width(FillPortion(1))
            ]
            .height(60)
            .width(Fill)
        ])
        .width(Fill)
        .height(Fill)
        .into()
    }
    pub(super) fn view(&self) -> View<'_> {
        let c = colors(self.config.light_ui);
        let link = |label: &'static str, url| {
            button(text(label).size(14).color(c.accent))
                .style(button::text)
                .padding(0)
                .on_press(M::Link(url))
        };
        let page = match self.config.current_page {
            1 => self.library_view(c, true),
            2 => self.lyrics(c),
            3 => self.settings(c),
            4 => container(
                column![
                    cover(120.),
                    text(format!(
                        "Zeedle Iced\n{}",
                        self.tr("Music at the speed of a blink, designed for pure simplicity")
                    ))
                    .size(14)
                    .align_x(Center),
                    row![
                        text(self.tr("Built by")).size(14),
                        link("Rodio", "https://github.com/RustAudio/rodio"),
                        text(self.tr("and")).size(14),
                        link("Iced", "https://iced.rs")
                    ]
                    .spacing(4)
                    .align_y(Center),
                    text(format!(
                        "{} Jordan Haidee\n{} {}",
                        self.tr("Author:"),
                        self.tr("Version:"),
                        env!("CARGO_PKG_VERSION")
                    ))
                    .size(14)
                    .align_x(Center),
                    link("Github", "https://github.com/Jordan-Haidee/Zeedle")
                ]
                .align_x(Center)
                .spacing(10),
            )
            .center(Fill)
            .into(),
            _ => self.library_view(c, false),
        };
        let mut body = column![container(page).height(Fill).width(Fill)];
        if !self.state.error.is_empty() {
            body = body.push(text(&self.state.error).color(color!(0xef7378)));
        }
        // Like NSH, the player panel shows only on the gallery page.
        if self.config.current_page == 0 {
            body = body.push(self.controls(c));
        }
        let mut content =
            stack![container(body).width(Fill).height(Fill).style(move |_| container::Style {
                background: Some(c.bg.into()),
                border: border::rounded(border::top_left(10)),
                ..Default::default()
            })];
        if self.config.show_spectrum {
            content = content.push(self.spectrum(c));
        }
        let content = content.width(Fill).height(Fill);
        let mut screen = stack![
            container(column![self.title(c), row![self.sidebar(c), content].height(Fill)]).style(
                move |_| container::Style {
                    background: Some(c.panel.into()),
                    text_color: Some(c.fg),
                    ..Default::default()
                }
            )
        ];
        if let Some(dialog) = &self.dialog {
            use iced::widget::opaque;

            use super::editor::{Action, Kind};
            let action = |label, msg| {
                button(text(self.tr(label)).size(14))
                    .style(flat(c, true))
                    .on_press_maybe((!dialog.busy).then_some(M::Dialog(msg)))
            };
            let mut panel = column![text(&dialog.title).font(BOLD)].spacing(12);
            match dialog.kind {
                Kind::Menu => {
                    panel = panel
                        .push(action("Edit metadata…", Action::Edit))
                        .push(action("Delete song…", Action::Delete));
                }
                Kind::Delete => {
                    panel = panel.push(text(self.tr("Delete this song?"))).push(
                        text(self.tr("The audio file will be removed from your device.")).size(14),
                    );
                }
                Kind::Edit => {
                    panel = column![text(self.tr("Edit song metadata")).font(BOLD)].spacing(8);
                    for (i, (label, value)) in [
                        ("Song title", &dialog.title),
                        ("Artist", &dialog.artist),
                        ("Album", &dialog.album),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        panel = panel.push(
                            row![
                                text(self.tr(label)).size(14).width(112),
                                text_input("", value)
                                    .on_input(move |v| M::Dialog(Action::Field(i, v)))
                            ]
                            .align_y(Center),
                        );
                    }
                    let mut attachments = column![
                        action("Select cover image", Action::Pick(true)),
                        action("Select LRC file", Action::Pick(false))
                    ]
                    .spacing(8);
                    if let Some(path) = dialog.lyrics.file_name() {
                        attachments =
                            attachments.push(text(path.to_string_lossy().into_owned()).size(13));
                    }
                    let art: View<'_> = dialog
                        .cover_preview
                        .clone()
                        .map_or_else(|| cover(100.), |h| image(h).width(100).height(100).into());
                    panel = panel.push(row![art, attachments].spacing(16));
                }
            }
            if !dialog.error.is_empty() {
                panel = panel.push(text(&dialog.error).size(13).color(color!(0xef7378)));
            }
            let mut buttons =
                row![Space::new().width(Fill), action("Cancel", Action::Cancel)].spacing(10);
            if dialog.kind != Kind::Menu {
                buttons = buttons.push(action(
                    if dialog.kind == Kind::Delete {
                        "Delete song"
                    } else {
                        "Save"
                    },
                    Action::Confirm,
                ));
            }
            let card = container(panel.push(buttons))
                .padding(20)
                .width(if dialog.kind == Kind::Edit {
                    620
                } else {
                    360
                })
                .style(move |_| container::Style {
                    background: Some(c.panel.into()),
                    text_color: Some(c.fg),
                    border: border::rounded(10),
                    ..Default::default()
                });
            screen = screen.push(opaque(
                mouse_area(
                    container(opaque(card))
                        .center(Fill)
                        .style(|_| container::background(Color::BLACK.scale_alpha(0.5))),
                )
                .on_press(M::Dialog(Action::Cancel)),
            ));
        }
        screen.into()
    }
}
fn cover(size: f32) -> View<'static> {
    svg(svg::Handle::from_memory(zeedle_assets::COVER_SVG)).width(size).height(size).into()
}
