use iced::{
    Center, Color, ContentFit, Element, Fill, FillPortion, Font, Theme, border, color, font,
    widget::{
        Space, button, checkbox, column, container, image, mouse_area, row, scrollable, slider,
        stack, svg, text, text_input,
    },
};

#[cfg(windows)]
use super::UpdateStatus;
use super::{Message as M, Player, SortField, timestamp};

type View<'a> = Element<'a, M>;
pub(super) const FONT: Font = Font::with_name(if cfg!(windows) {
    "Microsoft YaHei UI"
} else if cfg!(target_os = "macos") {
    "PingFang SC"
} else {
    "Noto Sans CJK SC"
});
fn caption_text(value: &str, width: f32) -> String {
    use iced::advanced::text::{self, Paragraph};
    use unicode_segmentation::UnicodeSegmentation;

    type Layout = <iced::Renderer as text::Renderer>::Paragraph;
    let fits = |content: &str| {
        Layout::with_text(text::Text {
            content,
            bounds: iced::Size::INFINITE,
            size: 14.into(),
            line_height: text::LineHeight::default(),
            font: FONT,
            align_x: text::Alignment::Left,
            align_y: iced::alignment::Vertical::Top,
            shaping: text::Shaping::Advanced,
            wrapping: text::Wrapping::None,
        })
        .min_width()
            <= width
    };
    let value = value.replace(['\n', '\r'], " ");
    if fits(&value) {
        return value;
    }
    let ends: Vec<_> = value.grapheme_indices(true).map(|(index, _)| index).collect();
    let count = ends.partition_point(|&end| fits(&format!("{}…", &value[..end])));
    count.checked_sub(1).map_or_else(String::new, |i| format!("{}…", &value[..ends[i]]))
}

/// Flatten Markdown links to their link text (the About description
/// renders as plain text here, unlike Slint's styled text).
fn strip_markdown_links(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let Some(close) = after.find("](") else {
            out.push('[');
            rest = after;
            continue;
        };
        out.push_str(&after[..close]);
        let after_link = &after[close + 2..];
        match after_link.find(')') {
            Some(end) => rest = &after_link[end + 1..],
            None => rest = after_link,
        }
    }
    out.push_str(rest);
    out
}

const BOLD: Font = Font {
    weight: font::Weight::Bold,
    ..FONT
};
const MEDIUM: Font = Font {
    weight: font::Weight::Medium,
    ..FONT
};
const SEMIBOLD: Font = Font {
    weight: font::Weight::Semibold,
    ..FONT
};
/// Values mirror NSH's theme.json tokens (page, panel, primary, song-hover,
/// divider, input-border, ...) so the same surfaces land in the same colors.
#[derive(Clone, Copy)]
struct Colors {
    bg: Color,
    panel: Color,
    fg: Color,
    muted: Color,
    faint: Color,
    accent: Color,
    raised: Color,
    song_hover: Color,
    track: Color,
    border: Color,
    divider: Color,
    input_border: Color,
    checkbox_border: Color,
    thumb_border: Color,
    press: Color,
    button_bg: Color,
    shadow: Color,
}
fn colors(light: bool) -> Colors {
    if light {
        Colors {
            bg: Color::WHITE,
            panel: color!(0xf5f5f6),
            fg: color!(0x1a1a1a),
            muted: color!(0x666666),
            faint: color!(0x999999),
            accent: color!(0x005fb8),
            raised: color!(0xe8e9ec),
            song_hover: color!(0xfafafa),
            track: color!(0xdddddd),
            border: color!(0xdedfe2),
            divider: color!(0xebebeb),
            input_border: color!(0xd0d0d0),
            checkbox_border: color!(0x888888),
            thumb_border: color!(0xe8e9ec),
            press: color!(0xd6d6d6),
            button_bg: color!(0xe9e9e9),
            shadow: Color::BLACK.scale_alpha(0.094),
        }
    } else {
        Colors {
            bg: color!(0x141414),
            panel: color!(0x272727),
            fg: Color::WHITE,
            muted: color!(0xc4c4c4),
            faint: color!(0xc4c4c4),
            accent: color!(0x6cc4ff),
            raised: color!(0x323232),
            song_hover: color!(0x2a2a2c),
            track: color!(0x2a2a2a),
            border: color!(0x3b3b3b),
            divider: color!(0x464646),
            input_border: color!(0x454545),
            checkbox_border: color!(0x9b9b9b),
            thumb_border: color!(0x3b3b3b),
            press: color!(0x4a4a4d),
            button_bg: color!(0x2b2b2b),
            shadow: Color::BLACK.scale_alpha(0.33),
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

/// Thin scrollbar with no track background — just the thumb floats over
/// the content, like NSH's overlay scrollbar. The default theme paints a
/// full-height track strip, which reads as a stray bar along the edge.
fn trackless(theme: &Theme, status: scrollable::Status) -> scrollable::Style {
    let mut style = scrollable::default(theme, status);
    style.vertical_rail.background = None;
    style.horizontal_rail.background = None;
    // The runtime theme's background is transparent (rounded window), which
    // would fade the default thumb derivation; pin it to the text color.
    if matches!(status, scrollable::Status::Active { .. }) {
        let thumb = theme.palette().text.scale_alpha(0.38);
        style.vertical_rail.scroller.background = thumb.into();
        style.horizontal_rail.scroller.background = thumb.into();
    }
    style
}

/// Explicit text-input colors: the runtime theme's derived input colors
/// would go translucent with a transparent palette background.
fn input_style(c: Colors) -> impl Fn(&Theme, text_input::Status) -> text_input::Style {
    move |_, _| text_input::Style {
        background: c.raised.into(),
        border: border::rounded(4).width(1).color(c.input_border),
        icon: c.muted,
        placeholder: c.muted,
        value: c.fg,
        selection: c.accent,
    }
}

/// Transparent input for the search field; NSH underlines it with a 2px
/// primary rule drawn by the container below the input.
fn underline_input_style(c: Colors) -> impl Fn(&Theme, text_input::Status) -> text_input::Style {
    move |_, _| text_input::Style {
        background: Color::TRANSPARENT.into(),
        border: border::rounded(0).width(0),
        icon: c.faint,
        placeholder: c.faint,
        value: c.fg,
        selection: c.accent,
    }
}

fn thin_scrollbar() -> scrollable::Direction {
    scrollable::Direction::Vertical(scrollable::Scrollbar::new().width(4).scroller_width(4))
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
        // NSH's progress thumb: 20px circle, 3px track-thumb-border ring.
        let mut style = slider::default(theme, status).with_circular_handle(10);
        style.rail.backgrounds = (c.accent.into(), c.track.into());
        style.rail.width = 4.;
        style.handle.background = c.accent.into();
        style.handle.border_color = c.thumb_border;
        style.handle.border_width = 3.;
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
    /// Track artwork in a clipped, rounded square (NSH clips its panel and
    /// lyrics images the same way). Falls back to the shared cover SVG.
    fn artwork(&self, size: f32, radius: f32, fit: ContentFit) -> View<'_> {
        let inner: View<'_> = if let Some(handle) = &self.details.cover {
            image(handle.clone()).width(size).height(size).content_fit(fit).into()
        } else {
            cover(size)
        };
        container(inner)
            .width(size)
            .height(size)
            .clip(true)
            .style(move |_| container::Style {
                border: border::rounded(radius),
                ..Default::default()
            })
            .into()
    }
    fn title(&self, c: Colors) -> View<'_> {
        // Full-height square title buttons (like Slint): square hover washes
        // with no rounding; close hovers Windows-red with a white icon.
        // IDs: 0 theme, 1 minimize, 2 maximize, 3 close.
        let corner_radius = if self.maximized {
            0.
        } else {
            10.
        };
        let control = |name: &str, size, id: u8, msg| {
            let hovered = self.title_hover == Some(id);
            let close = id == 3;
            let tint = if close && hovered {
                Color::WHITE
            } else if hovered {
                c.fg
            } else {
                c.muted
            };
            mouse_area(
                button(container(icon(name, size, tint)).center_x(42).center_y(40))
                    .style(move |_, status| button::Style {
                        background: match status {
                            button::Status::Hovered | button::Status::Pressed => Some(
                                if close {
                                    Color::from_rgb8(0xe8, 0x11, 0x23)
                                } else {
                                    c.raised
                                }
                                .into(),
                            ),
                            _ => None,
                        },
                        // Square everywhere, except the close button's hover
                        // follows the window's top-right corner radius.
                        border: if close {
                            border::rounded(border::Radius {
                                top_right: corner_radius,
                                ..Default::default()
                            })
                        } else {
                            border::rounded(0)
                        },
                        ..Default::default()
                    })
                    .padding(0)
                    .on_press(msg),
            )
            .on_enter(M::TitleHover(Some(id)))
            .on_exit(M::TitleHover(None))
        };
        row![
            mouse_area(
                row![
                    Space::new().width(5),
                    container(cover(18.)).width(18.).height(18.).clip(true).style(|_| {
                        container::Style {
                            border: border::rounded(4),
                            ..Default::default()
                        }
                    }),
                    text("Zeedle Iced").size(13).font(SEMIBOLD)
                ]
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
                0,
                M::Theme
            ),
            container(Space::new())
                .width(1)
                .height(16)
                .style(move |_| container::background(c.divider)),
            control("minus", 14., 1, M::Minimize),
            control("square", 12., 2, M::Maximize),
            control("x", 14., 3, M::Close)
        ]
        .align_y(Center)
        .height(40)
        .into()
    }
    fn sidebar(&self, c: Colors) -> View<'_> {
        let expanded = self.config.sidebar_expanded;
        let (width, label_alpha) = self.sidebar_state();
        let show_labels = label_alpha > 0.001;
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
            if show_labels {
                content = content.push(Space::new().width(14)).push(
                    text(label)
                        .size(14)
                        .font(if active {
                            SEMIBOLD
                        } else {
                            FONT
                        })
                        .color(
                            (if active {
                                c.fg
                            } else {
                                tint
                            })
                            .scale_alpha(label_alpha),
                        ),
                );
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
                .style(move |_| container::background(c.border)),
            item("settings", self.tr("Settings"), 3),
            item("circle-help", self.tr("About"), 4)
        ]
        .width(width)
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
            // NSH: 40px row, underline-only input with a 2px primary rule,
            // clear button only while the query is non-empty.
            let mut input_row = row![
                text_input(self.tr("Search songs or artists..."), &self.query)
                    .id("query")
                    .size(13)
                    .padding(iced::Padding {
                        top: 2.,
                        right: 4.,
                        bottom: 2.,
                        left: 4.
                    })
                    .style(underline_input_style(c))
                    .on_input(M::Search)
                    .width(Fill),
            ]
            .align_y(Center);
            if !self.query.is_empty() {
                input_row = input_row.push(
                    button(icon("x", 14., c.faint))
                        .style(button::text)
                        .padding(3)
                        .on_press(M::Search(String::new())),
                );
            }
            page = page.push(
                container(column![
                    input_row,
                    container(Space::new())
                        .height(2)
                        .width(Fill)
                        .style(move |_| container::background(c.accent))
                ])
                .height(40)
                .padding(iced::Padding {
                    top: 7.,
                    right: 12.,
                    bottom: 7.,
                    left: 12.,
                })
                .width(Fill),
            );
            // NSH empty states: centered icon + message whenever there is
            // nothing to list (no query, still loading, or zero matches).
            // Note visible holds every song for an empty query, unlike
            // NSH's searchResults which is empty then.
            if self.query.trim().is_empty() || self.visible.is_empty() {
                let label: String = if self.query.trim().is_empty() {
                    self.tr("Type to search your music").to_owned()
                } else if self.loading {
                    self.tr("Reading your music library…").to_owned()
                } else {
                    self.tr("{count} results found").replace("{count}", "0")
                };
                return page
                    .push(
                        container(
                            column![
                                icon("search", 44., c.faint),
                                text(label).size(14).color(c.faint)
                            ]
                            .spacing(8)
                            .align_x(Center),
                        )
                        .center(Fill),
                    )
                    .into();
            }
            page = page.push(
                container(
                    text(if self.visible.len() == 1 {
                        self.tr("1 result found").to_owned()
                    } else {
                        self.tr("{count} results found")
                            .replace("{count}", &self.visible.len().to_string())
                    })
                    .size(12)
                    .color(c.faint),
                )
                .height(26)
                .width(Fill)
                .padding(iced::Padding {
                    top: 0.,
                    right: 12.,
                    bottom: 0.,
                    left: 12.,
                })
                .align_y(Center),
            );
        } else {
            let mut header = row![];
            let corner = if self.maximized {
                0.
            } else {
                10.
            };
            for (idx, (label, key, field)) in [
                (self.tr("Title"), "BySongName", SortField::Title),
                (self.tr("Artist"), "BySinger", SortField::Artist),
                (self.tr("Duration"), "ByDuration", SortField::Duration),
            ]
            .into_iter()
            .enumerate()
            {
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
                    // Square header cells: no rounded hover wash — except
                    // the first cell's top-left follows the pane corner so
                    // the wash is clipped by the frame instead of spilling past it.
                    .style(move |_, status| button::Style {
                        background: matches!(
                            status,
                            button::Status::Hovered | button::Status::Pressed
                        )
                        .then_some(c.raised.into()),
                        border: if idx == 0 {
                            border::rounded(border::Radius {
                                top_left: corner,
                                ..Default::default()
                            })
                        } else {
                            border::rounded(0)
                        },
                        ..Default::default()
                    })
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
                c.song_hover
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
                .direction(thin_scrollbar())
                .style(trackless),
        )
        .into()
    }
    fn lyrics(&self, c: Colors) -> View<'_> {
        let has_lines = !self.details.lines.is_empty();
        // Fixed 188px artwork in all GUIs (no scaling with the window), in a
        // column padded 16px on both sides.
        let art = container(self.artwork(188., 8., ContentFit::Contain)).style(move |_| {
            container::Style {
                border: border::rounded(8),
                shadow: iced::Shadow {
                    color: c.shadow,
                    offset: iced::Vector::new(0., 0.),
                    blur_radius: 8.,
                },
                ..Default::default()
            }
        });
        let (title, artist) = match self.current {
            Some(i) => (self.tracks[i].song_name.clone(), self.tracks[i].singer.clone()),
            None => (self.tr("No song").to_owned(), self.tr("Unknown").to_owned()),
        };
        let caption = |label: &'static str, value: String| {
            let caption = format!("{} {}", self.tr(label), value);
            container(iced::widget::responsive(move |size| {
                text(caption_text(&caption, size.width))
                    .size(14)
                    .color(c.fg)
                    .width(Fill)
                    .height(Fill)
                    .align_x(Center)
                    .align_y(iced::Alignment::End)
                    .wrapping(text::Wrapping::None)
                    .into()
            }))
            .width(Fill)
            .height(25)
            .align_x(Center)
            .align_y(iced::Alignment::End)
        };
        let info =
            column![art, column![caption("Artist:", artist), caption("Title:", title)].spacing(0)]
                .spacing(4)
                .align_x(Center);
        let info_box: View<'_> = if has_lines {
            container(info)
                .padding(iced::Padding {
                    top: 0.,
                    right: 16.,
                    bottom: 0.,
                    left: 16.,
                })
                .center_x(FillPortion(3))
                .center_y(Fill)
                .into()
        } else {
            container(info)
                .padding(iced::Padding {
                    top: 0.,
                    right: 16.,
                    bottom: 0.,
                    left: 16.,
                })
                .center(Fill)
                .into()
        };
        let mut body = row![info_box];
        if has_lines {
            let mut lyrics = column![];
            for (i, (time, line)) in self.details.lines.iter().enumerate() {
                let active = self.active_line() == i + 1;
                lyrics = lyrics.push(
                    button(
                        container(
                            text(line)
                                .size(if active {
                                    20
                                } else {
                                    17
                                })
                                .font(if active {
                                    BOLD
                                } else {
                                    FONT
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
                    .style(move |_, status| button::Style {
                        background: matches!(
                            status,
                            button::Status::Hovered | button::Status::Pressed
                        )
                        .then_some(c.song_hover.into()),
                        border: border::rounded(5),
                        ..Default::default()
                    })
                    .on_press(M::Seek(*time)),
                );
            }
            body = body.push(
                scrollable(container(lyrics).padding(iced::Padding {
                    top: 4.,
                    right: 12.,
                    bottom: 12.,
                    left: 12.,
                }))
                .id("lyrics")
                .on_scroll(|v| M::LyricsScrolled(v.absolute_offset().y))
                .width(FillPortion(7))
                .height(Fill),
            );
        }
        mouse_area(body).on_double_click(M::Page(0)).into()
    }
    fn settings(&self, c: Colors) -> View<'_> {
        let card = move |content: View<'static>| {
            container(content).padding(16).width(Fill).style(move |_| container::Style {
                background: Some(c.panel.into()),
                border: border::rounded(8).width(1).color(c.border),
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
                        c.checkbox_border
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
                    c.raised
                } else {
                    c.button_bg
                }
                .into(),
            ),
            text_color: c.fg,
            border: border::rounded(4).width(1).color(c.input_border),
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
                            c.raised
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
                        c.input_border
                    }),
                    ..Default::default()
                })
                .on_press(M::Language(code)),
            );
        }
        let title = |key| text(self.tr(key)).size(12).color(c.faint).font(SEMIBOLD);
        let line = || {
            container(Space::new())
                .width(Fill)
                .height(1)
                .style(move |_| container::background(c.divider))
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
                                    border: border::rounded(4).width(1).color(c.input_border),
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
        .direction(thin_scrollbar())
        .style(trackless)
        .into()
    }
    fn about(&self, c: Colors) -> View<'_> {
        let link = |label: &'static str, url| {
            button(text(label).size(14).color(c.accent))
                .style(button::text)
                .padding(0)
                .on_press(M::Link(url))
        };
        // Identity card: cover, name, version, description and credits,
        // centered (the unified About layout shared with the Slint GUI).
        let identity = container(
            column![
                cover(64.),
                text("Zeedle Iced").size(20).font(BOLD).color(c.fg).align_x(Center),
                text(self.tr("Version {}").replace("{}", env!("CARGO_PKG_VERSION")))
                    .size(13)
                    .color(c.faint)
                    .align_x(Center),
                text(strip_markdown_links(
                    self.tr("Music at the speed of a blink, designed for pure simplicity")
                ))
                .size(13)
                .color(c.muted)
                .align_x(Center),
                row![
                    text(self.tr("Built by")).size(14),
                    link("Rodio", "https://github.com/RustAudio/rodio"),
                    text(self.tr("and")).size(14),
                    link("Iced", "https://iced.rs")
                ]
                .spacing(4)
                .align_y(Center),
                text(format!("{} Jordan Haidee", self.tr("Author:")))
                    .size(14)
                    .color(c.fg)
                    .align_x(Center),
                link("Github", "https://github.com/Jordan-Haidee/Zeedle")
            ]
            .align_x(Center)
            .spacing(8),
        )
        .padding(18)
        .width(Fill)
        .style(move |_| container::Style {
            background: Some(c.panel.into()),
            text_color: Some(c.fg),
            border: border::rounded(8).width(1).color(c.border),
            ..Default::default()
        });
        let column = column![identity].width(440).spacing(16).align_x(Center);
        #[cfg(windows)]
        let column = column.push(self.updates_card(c));
        scrollable(container(column).center_x(Fill).padding(iced::Padding {
            top: 24.,
            right: 24.,
            bottom: 24.,
            left: 24.,
        }))
        .height(Fill)
        .direction(thin_scrollbar())
        .style(trackless)
        .into()
    }
    /// Update card (Windows only): status, actions, download progress and
    /// the automatic-check switch.
    #[cfg(windows)]
    fn updates_card(&self, c: Colors) -> View<'_> {
        let status_text: String = match self.update_status {
            UpdateStatus::Checking => self.tr("Checking for updates...").into(),
            UpdateStatus::UpToDate => self.tr("You're up to date.").into(),
            UpdateStatus::Available => self.update_available.as_ref().map_or_else(
                || self.tr("Check for the latest version of Zeedle.").into(),
                |info| {
                    self.tr("Version {} is available for download.").replace("{}", &info.version)
                },
            ),
            UpdateStatus::Downloading => self.tr("Downloading update...").into(),
            UpdateStatus::Downloaded => self.tr("Update downloaded and ready to install.").into(),
            UpdateStatus::Failed => self.tr("Update check failed.").into(),
            UpdateStatus::Idle => self.tr("Check for the latest version of Zeedle.").into(),
        };
        let action = |label: &'static str, msg: M, primary: bool| {
            // Fixed 190x32 for every update button, matching the other
            // frontends; the Fill container centers the label inside.
            button(
                container(text(self.tr(label)).size(14).color(if primary {
                    c.bg
                } else {
                    c.fg
                }))
                .width(Fill)
                .height(Fill)
                .align_x(Center)
                .align_y(Center),
            )
            .width(iced::Length::Fixed(190.0))
            .height(iced::Length::Fixed(32.0))
            .padding([0, 12])
            .style(move |_, status| button::Style {
                background: Some(
                    if primary {
                        c.accent
                    } else if matches!(status, button::Status::Hovered | button::Status::Pressed) {
                        c.raised
                    } else {
                        c.button_bg
                    }
                    .into(),
                ),
                text_color: if primary {
                    c.bg
                } else {
                    c.fg
                },
                border: border::rounded(4).width(1).color(if primary {
                    c.accent
                } else {
                    c.input_border
                }),
                ..Default::default()
            })
            .on_press(msg)
        };
        let mut card = column![
            text(self.tr("Updates")).size(12).font(SEMIBOLD).color(c.faint),
            container(Space::new())
                .width(Fill)
                .height(1)
                .style(move |_| container::background(c.divider)),
            text(status_text).size(13).color(c.muted).width(Fill).align_x(Center),
        ]
        .spacing(10);
        if self.update_status == UpdateStatus::Failed && !self.update_error.is_empty() {
            card = card.push(
                text(self.update_error.clone()).size(12).color(c.faint).width(Fill).align_x(Center),
            );
        }
        if self.update_status == UpdateStatus::Downloading {
            card = card
                .push(iced::widget::progress_bar(0.0..=100.0, self.update_progress).girth(6).style(
                    move |_| iced::widget::progress_bar::Style {
                        background: c.track.into(),
                        bar: c.accent.into(),
                        border: border::rounded(3),
                    },
                ))
                .push(
                    text(self.update_progress_text.clone())
                        .size(12)
                        .color(c.faint)
                        .width(Fill)
                        .align_x(Center),
                );
        }
        if self.update_status == UpdateStatus::Available {
            card = card.push(
                container(
                    row![
                        action("Download update", M::UpdateDownload, true),
                        action("Release notes", M::UpdateReleaseNotes, false)
                    ]
                    .spacing(8)
                    .align_y(Center),
                )
                .width(Fill)
                .align_x(Center),
            );
        }
        if self.update_status == UpdateStatus::Downloaded {
            card = card.push(
                container(
                    row![action("Install update", M::UpdateInstall, true)]
                        .spacing(8)
                        .align_y(Center),
                )
                .width(Fill)
                .align_x(Center),
            );
        }
        let mut second_row = row![].spacing(8).align_y(Center);
        let mut has_second_row = false;
        if !matches!(self.update_status, UpdateStatus::Checking | UpdateStatus::Downloading) {
            second_row = second_row.push(action("Check for updates", M::UpdateCheck, false));
            has_second_row = true;
        }
        if self.update_status == UpdateStatus::Available {
            second_row = second_row.push(action("Skip this version", M::UpdateSkip, false));
            has_second_row = true;
        }
        if has_second_row {
            card = card.push(container(second_row).width(Fill).align_x(Center));
        }
        let checked = self.config.check_for_updates;
        let auto_check = checkbox(checked)
            .label(self.tr("Automatically check for updates"))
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
                    c.checkbox_border
                }),
                text_color: Some(c.fg),
            })
            .on_toggle(M::UpdateAuto);
        card = card.push(container(row![auto_check].align_y(Center)).width(Fill).align_x(Center));
        container(card)
            .padding(16)
            .width(Fill)
            .style(move |_| container::Style {
                background: Some(c.panel.into()),
                text_color: Some(c.fg),
                border: border::rounded(8).width(1).color(c.border),
                ..Default::default()
            })
            .into()
    }
    fn controls(&self, c: Colors) -> View<'_> {
        let pos = self.preview.unwrap_or(self.state.position);
        let name = self.current.map_or_else(
            || self.tr("No song selected").to_owned(),
            |i| format!("{} - {}", self.tracks[i].song_name, self.tracks[i].singer),
        );
        let random = self.config.play_mode == "Random";
        // NSH mode buttons are bare 20px icon boxes; transport buttons are
        // 36px with a 26px icon and a hover/pressed wash (radius 9 for
        // play/pause, 8 for skip).
        let mode_control = |icon_name: &str, active: bool, msg: M| {
            container(
                button(
                    container(icon(
                        icon_name,
                        18.,
                        if active {
                            c.accent
                        } else {
                            c.muted
                        },
                    ))
                    .center(20),
                )
                .padding(0)
                .style(button::text)
                .on_press(msg),
            )
            .center_x(FillPortion(6))
        };
        let transport = |icon_name: &str, radius: f32, tint: Color, msg: M| {
            container(
                button(container(icon(icon_name, 26., tint)).center(36))
                    .padding(0)
                    .style(move |_, status| button::Style {
                        background: match status {
                            button::Status::Hovered => Some(c.raised.into()),
                            button::Status::Pressed => Some(c.press.into()),
                            _ => None,
                        },
                        border: border::rounded(radius),
                        ..Default::default()
                    })
                    .on_press(msg),
            )
            .center_x(FillPortion(6))
        };
        let bar = row![
            mouse_area(
                row![
                    // Left-aligned at the progress track's 10px inset.
                    container(self.artwork(40., 4., ContentFit::Fill))
                        .width(FillPortion(1))
                        .padding(iced::Padding {
                            top: 0.,
                            right: 0.,
                            bottom: 0.,
                            left: 10.
                        }),
                    container(text(name).size(14).wrapping(text::Wrapping::None))
                        .center_x(FillPortion(4))
                        .clip(true)
                ]
                .width(FillPortion(35))
                .align_y(Center)
            )
            .on_double_click(M::Page(2)),
            mode_control(
                if self.config.play_mode == "Recursive" {
                    "repeat-2"
                } else {
                    "repeat"
                },
                !random,
                M::Mode(false),
            ),
            transport("skip-back", 8., c.muted, M::Step(false)),
            transport(
                if self.state.paused {
                    "play"
                } else {
                    "pause"
                },
                9.,
                c.accent,
                M::Toggle,
            ),
            transport("skip-forward", 8., c.muted, M::Step(true)),
            mode_control("shuffle", random, M::Mode(true)),
            mouse_area(
                container(
                    text(format!("{} / {}", timestamp(pos), timestamp(self.state.duration)))
                        .size(14)
                )
                .center_x(FillPortion(25))
                .center_y(68)
            )
            .on_double_click(M::Page(2)),
            mouse_area(
                container(stack![
                    container(icon(
                        "volume-2",
                        20.,
                        if self.volume_open || self.volume_preview.is_some() {
                            c.accent
                        } else {
                            c.muted
                        },
                    ))
                    .center(Fill),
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
                                    let mut style = rail(c)(theme, status).with_circular_handle(5);
                                    style.handle.border_width = 1.;
                                    style.handle.border_color = c.bg;
                                    style
                                }),
                            )
                            .padding(iced::Padding {
                                top: 0.,
                                right: 2.,
                                bottom: 0.,
                                left: 0.,
                            })
                            .align_right(Fill)
                            .center_y(Fill),
                        )
                    } else {
                        View::from(Space::new())
                    }
                ])
                .width(FillPortion(10))
                .height(68)
            )
            .on_enter(M::VolumePanel(true))
            .on_exit(M::VolumePanel(false))
        ]
        .align_y(Center)
        .height(68);
        // NSH's panel is 72px total: a 4px progress track at the very top
        // (the 20px thumb overflows above and below it) over a 68px row.
        column![
            container(
                slider(0.0..=self.state.duration.max(1.), pos, M::Preview)
                    .step(0.1_f32)
                    .on_release(M::Commit)
                    .height(4)
                    .style(rail(c))
            )
            .padding([0, 10]),
            bar
        ]
        .height(72)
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
        // The clip gives the bars their own layer with fixed bounds. Without
        // it they share the base layer, whose union bounds jitter as the
        // tallest bar changes every tick — and a bounds change damages the
        // whole layer, forcing a full-window re-raster every frame.
        container(column![
            Space::new().height(Fill),
            container(row![
                Space::new().width(FillPortion(1)),
                bars.width(FillPortion(2)),
                Space::new().width(FillPortion(1))
            ])
            .height(60)
            .width(Fill)
            .clip(true)
        ])
        .width(Fill)
        .height(Fill)
        .into()
    }
    pub(super) fn view(&self) -> View<'_> {
        let c = colors(self.config.light_ui);
        // Window corner radius (the OS window is transparent, so the frame
        // is drawn by the outer container below); square when maximized.
        let radius = if self.maximized {
            0.
        } else {
            10.
        };
        let page = match self.config.current_page {
            1 => self.library_view(c, true),
            2 => self.lyrics(c),
            3 => self.settings(c),
            4 => self.about(c),
            _ => self.library_view(c, false),
        };
        let mut body = column![container(page).height(Fill).width(Fill)];
        if !self.state.error.is_empty() {
            body = body.push(text(&self.state.error).color(color!(0xef7378)));
        }
        // Like NSH, the player panel shows only on the gallery page. It sits
        // in its own stack layer above the list's scrollable layer so the
        // slider thumb (which overflows upward onto the last row) paints
        // over the hovered row's wash instead of being covered by it.
        if self.config.current_page == 0 {
            body = body.push(stack![Space::new().width(Fill).height(72), self.controls(c)]);
        }
        let mut content =
            stack![container(body).width(Fill).height(Fill).style(move |_| container::Style {
                background: Some(c.bg.into()),
                // Only the top-left (sidebar junction) and bottom-right
                // (window corner) are rounded; the interior corners where
                // the pane meets the title bar and sidebar stay square.
                border: border::rounded(border::Radius {
                    top_left: radius,
                    bottom_right: radius,
                    ..Default::default()
                }),
                ..Default::default()
            })];
        if self.config.show_spectrum {
            content = content.push(self.spectrum(c));
        }
        let content = content.width(Fill).height(Fill);
        let mut screen = stack![
            container(column![self.title(c), row![self.sidebar(c), content].height(Fill)])
                .clip(true)
                .style(move |_| container::Style {
                    background: Some(c.panel.into()),
                    text_color: Some(c.fg),
                    border: border::rounded(radius)
                        .width(if radius == 0. {
                            0.
                        } else {
                            1.
                        })
                        .color(c.border),
                    ..Default::default()
                })
        ];
        if let Some(dialog) = &self.dialog {
            use iced::widget::opaque;

            use super::editor::{Action, Kind};
            if dialog.kind == Kind::Edit {
                let art: View<'_> = dialog.cover_preview.as_ref().map_or_else(
                    || cover(100.),
                    |h| {
                        image(h.clone())
                            .width(100)
                            .height(100)
                            .content_fit(ContentFit::Cover)
                            .into()
                    },
                );
                let cover_preview: View<'_> = container(art).width(100).height(100).into();
                let preview_text = if dialog.lyrics_preview.is_empty() {
                    self.tr("No embedded lyrics").to_owned()
                } else {
                    dialog.lyrics_preview.clone()
                };
                let mut lyric_lines = column![].spacing(2).width(Fill);
                for line in preview_text.split('\n') {
                    lyric_lines = lyric_lines.push(
                        text(line.to_owned()).size(11).color(c.fg).wrapping(text::Wrapping::None),
                    );
                }
                let lyrics_preview: View<'_> =
                    container(scrollable(lyric_lines).height(Fill).width(Fill))
                        .width(Fill)
                        .height(100)
                        .padding(8)
                        .clip(true)
                        .style(move |_| container::Style {
                            background: Some(c.raised.into()),
                            border: border::rounded(4),
                            ..Default::default()
                        })
                        .into();
                let cover_hint = if dialog.cover.as_os_str().is_empty() {
                    self.tr("Existing cover will be kept").to_owned()
                } else {
                    dialog
                        .cover
                        .file_name()
                        .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
                };
                let lyrics_hint = if dialog.lyrics.as_os_str().is_empty() {
                    self.tr("Existing lyrics will be kept").to_owned()
                } else {
                    dialog
                        .lyrics
                        .file_name()
                        .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
                };
                let cover_panel = edit_attachment(
                    self.tr("Album cover"),
                    cover_preview,
                    self.tr("Select cover image"),
                    cover_hint,
                    true,
                    !dialog.busy,
                    c,
                );
                let lyrics_panel = edit_attachment(
                    self.tr("Lyrics"),
                    lyrics_preview,
                    self.tr("Select LRC file"),
                    lyrics_hint,
                    false,
                    !dialog.busy,
                    c,
                );
                let mut edit = column![
                    text(self.tr("Edit song metadata")).size(18).font(SEMIBOLD).color(c.fg),
                    edit_field(self.tr("Song title"), &dialog.title, 0, c),
                    row![
                        edit_field(self.tr("Artist"), &dialog.artist, 1, c),
                        edit_field(self.tr("Album"), &dialog.album, 2, c)
                    ]
                    .spacing(12)
                    .width(Fill),
                    row![cover_panel, lyrics_panel].spacing(10).width(Fill)
                ]
                .spacing(7.5)
                .width(Fill)
                .height(Fill);
                if !dialog.error.is_empty() {
                    edit = edit.push(text(&dialog.error).size(11).color(color!(0xef7378)));
                }
                edit = edit.push(Space::new().height(Fill));
                edit = edit.push(container(Space::new()).width(Fill).height(1).style(move |_| {
                    container::Style {
                        background: Some(c.divider.into()),
                        ..Default::default()
                    }
                }));
                edit = edit.push(
                    row![
                        Space::new().width(Fill),
                        edit_dialog_button(
                            self.tr("Cancel"),
                            M::Dialog(Action::Cancel),
                            false,
                            !dialog.busy,
                            c
                        ),
                        edit_dialog_button(
                            if dialog.busy {
                                self.tr("Saving…")
                            } else {
                                self.tr("Save")
                            },
                            M::Dialog(Action::Confirm),
                            true,
                            !dialog.busy,
                            c
                        )
                    ]
                    .spacing(8)
                    .width(Fill)
                    .align_y(Center),
                );
                let card = container(edit)
                    .width(520)
                    .height(450)
                    .padding(iced::Padding {
                        top: 14.,
                        right: 16.,
                        bottom: 16.,
                        left: 16.,
                    })
                    .style(move |_| container::Style {
                        background: Some(c.bg.into()),
                        text_color: Some(c.fg),
                        border: border::rounded(8).width(1).color(c.border),
                        ..Default::default()
                    });
                screen = screen.push(opaque(
                    mouse_area(container(opaque(card)).center(Fill).style(move |_| {
                        container::Style {
                            background: Some(Color::BLACK.scale_alpha(0.5).into()),
                            border: border::rounded(radius),
                            ..Default::default()
                        }
                    }))
                    .on_press(M::Dialog(Action::Cancel)),
                ));
            } else {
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
                            text(self.tr("The audio file will be removed from your device."))
                                .size(14),
                        );
                    }
                    Kind::Edit => {}
                }
                if !dialog.error.is_empty() {
                    panel = panel.push(text(&dialog.error).size(13).color(color!(0xef7378)));
                }
                let mut buttons =
                    row![Space::new().width(Fill), action("Cancel", Action::Cancel)].spacing(10);
                if dialog.kind != Kind::Menu {
                    buttons = buttons.push(action("Delete song", Action::Confirm));
                }
                let card = container(panel.push(buttons)).padding(20).width(360).style(move |_| {
                    container::Style {
                        background: Some(c.panel.into()),
                        text_color: Some(c.fg),
                        border: border::rounded(10),
                        ..Default::default()
                    }
                });
                screen = screen.push(opaque(
                    mouse_area(container(opaque(card)).center(Fill).style(move |_| {
                        container::Style {
                            background: Some(Color::BLACK.scale_alpha(0.5).into()),
                            border: border::rounded(radius),
                            ..Default::default()
                        }
                    }))
                    .on_press(M::Dialog(Action::Cancel)),
                ));
            }
        }
        screen.into()
    }
}
fn edit_field<'a>(label: &'a str, value: &'a str, index: usize, c: Colors) -> View<'a> {
    column![
        text(label).size(14).color(c.muted),
        text_input("", value)
            .size(14)
            .padding(iced::Padding {
                top: 6.,
                right: 10.,
                bottom: 6.,
                left: 10.
            })
            .style(input_style(c))
            .on_input(move |v| M::Dialog(super::editor::Action::Field(index, v)))
    ]
    .spacing(4)
    .width(Fill)
    .into()
}

fn edit_attachment<'a>(
    title: &'a str,
    preview: View<'a>,
    action_label: &'a str,
    hint: String,
    pick_cover: bool,
    enabled: bool,
    c: Colors,
) -> View<'a> {
    let button =
        button(container(text(action_label).size(13).color(c.fg)).center_x(Fill).center_y(32))
            .padding(0)
            .width(Fill)
            .style(move |_, status| button::Style {
                background: Some(
                    match status {
                        button::Status::Hovered | button::Status::Pressed => c.press,
                        _ => c.raised,
                    }
                    .into(),
                ),
                text_color: c.fg,
                border: border::rounded(4),
                ..Default::default()
            })
            .on_press_maybe(enabled.then_some(M::Dialog(super::editor::Action::Pick(pick_cover))));
    let padding = if pick_cover {
        iced::Padding {
            top: 8.,
            right: 10.,
            bottom: 10.,
            left: 8.,
        }
    } else {
        iced::Padding {
            top: 8.,
            right: 10.,
            bottom: 10.,
            left: 10.,
        }
    };
    container(
        column![
            text(title).size(14).font(SEMIBOLD).color(c.fg),
            preview,
            button,
            text(hint).size(11).color(c.faint).wrapping(text::Wrapping::None)
        ]
        .spacing(6)
        .width(Fill)
        .align_x(iced::alignment::Horizontal::Left),
    )
    .width(Fill)
    .height(200)
    .padding(padding)
    .clip(true)
    .style(move |_| container::Style {
        background: Some(c.panel.into()),
        text_color: Some(c.fg),
        border: border::rounded(8).width(1).color(c.border),
        ..Default::default()
    })
    .into()
}

fn edit_dialog_button(label: &str, msg: M, primary: bool, enabled: bool, c: Colors) -> View<'_> {
    let (width, size, font, background) = if primary {
        (55., 14., MEDIUM, c.button_bg)
    } else {
        (68., 13., FONT, c.raised)
    };
    let fill = if enabled {
        background
    } else {
        background.scale_alpha(0.65)
    };
    button(container(text(label).size(size).font(font).color(c.fg)).center_x(width).center_y(32))
        .padding(0)
        .style(move |_, status| button::Style {
            background: Some(
                match status {
                    button::Status::Hovered | button::Status::Pressed => c.press,
                    _ => fill,
                }
                .into(),
            ),
            text_color: c.fg,
            border: border::rounded(4),
            ..Default::default()
        })
        .on_press_maybe(enabled.then_some(msg))
        .into()
}

fn cover(size: f32) -> View<'static> {
    svg(svg::Handle::from_memory(zeedle_assets::COVER_SVG)).width(size).height(size).into()
}

#[cfg(test)]
mod caption_tests {
    use super::{caption_text, strip_markdown_links};

    #[test]
    fn single_line_and_width_sensitive() {
        assert_eq!(
            caption_text(
                "Artist: A
B",
                400.
            ),
            "Artist: A B"
        );
        let label = "Title: 音乐👩‍💻".repeat(12);
        let short = caption_text(&label, 120.);
        assert!(short.ends_with('…'));
        assert_eq!(caption_text(&short, 120.), short);
        assert_eq!(caption_text(&label, 0.), "");
        assert_eq!(caption_text(&label, 4000.), label);
    }

    #[test]
    fn markdown_links_flatten_to_link_text() {
        assert_eq!(
            strip_markdown_links(
                "Built by [Rodio](https://example.invalid) and [Iced](https://iced.rs)"
            ),
            "Built by Rodio and Iced"
        );
        assert_eq!(strip_markdown_links("plain [text"), "plain [text");
        assert_eq!(strip_markdown_links("plain text"), "plain text");
    }
}
