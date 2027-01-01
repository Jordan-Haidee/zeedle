use super::*;
fn list(s: &State, t: Theme, search: bool) -> El {
    let ids = move |s: &State, n: usize| {
        if search {
            s.results[n]
        } else {
            s.order[n]
        }
    };
    let count = if search {
        s.results.len()
    } else {
        s.order.len()
    };
    let mut list = scroll(if search {
        "results"
    } else {
        "gallery"
    });
    if !search {
        list = list.on_scroll_offset_state(|s: &mut State, p, _| {
            s.cfg.gallery_viewport_y = p.offset[1].max(0.)
        })
    }
    list.child(col().key("tracks").w_full().virtual_rows(
        count,
        30.,
        move |s: &State, n| format!("song-row-{}", ids(s, n)).into(),
        move |s: &State, n| {
            let i = ids(s, n);
            let v = &s.songs[i];
            let current = s.current == Some(i);
            rune::memo(v.song_path.as_str(), (s.scan_id, i, current, t.dark), || {
                let mut r = row()
                    .w_full()
                    .h(30.)
                    .label(v.song_name.clone())
                    .items_center()
                    .on_double_press(move |s: &mut State, tx: &mut Tx| s.load(i, true, true, tx))
                    .on_secondary_press(move |s: &mut State, p, _| {
                        s.dialog = Dialog::Menu(s.songs[i].clone(), p.x, p.y)
                    })
                    .on_long_press(move |s: &mut State, p, _| {
                        s.dialog = Dialog::Menu(s.songs[i].clone(), p.window_x, p.window_y)
                    });
                r = if current {
                    r.fill(t.raised)
                } else {
                    r.hover_fill(t.song)
                };
                r.child(el().w_frac(0.132))
                    .child(
                        row().w_frac(0.335).pr(10.).child(
                            label(
                                &v.song_name,
                                14.,
                                if current {
                                    t.accent
                                } else {
                                    t.fg
                                },
                            )
                            .font(TextStyle::new(
                                14.,
                                if current {
                                    600.
                                } else {
                                    400.
                                },
                            ))
                            .w_full()
                            .truncate(),
                        ),
                    )
                    .child(
                        row().w_frac(0.335).pr(10.).child(
                            label(
                                &v.singer,
                                14.,
                                if current {
                                    t.accent
                                } else {
                                    t.fg
                                },
                            )
                            .w_full()
                            .truncate(),
                        ),
                    )
                    .child(label(
                        &v.duration,
                        14.,
                        if current {
                            t.accent
                        } else {
                            t.fg
                        },
                    ))
            })
        },
    ))
}
pub fn gallery(s: &State, t: Theme) -> El {
    let mut header = row().w_full().h(30.).justify_between();
    for (k, name) in [
        (SortKey::BySongName, "Title"),
        (SortKey::BySinger, "Artist"),
        (SortKey::ByDuration, "Duration"),
    ] {
        let mut item = row()
            .w_frac(0.33)
            .h_full()
            .key(format!("sort-{name}"))
            .items_center()
            .child(el().w_frac(0.4))
            .child(label(s.t(name), 14., t.muted));
        if !s.loading {
            item = item.hover_fill(t.raised).on_press(move |s: &mut State| {
                s.cfg.sort_ascending = s.cfg.sort_key != k || !s.cfg.sort_ascending;
                s.cfg.sort_key = k;
                s.sort()
            });
        }
        if k == s.cfg.sort_key {
            item = item.child(el().w(5.)).child(
                icon(
                    if s.cfg.sort_ascending {
                        glyph!("arrow-up")
                    } else {
                        glyph!("arrow-down")
                    },
                    12.,
                )
                .color(t.muted),
            )
        }
        header = header.child(item)
    }
    let mut empty = col()
        .grow(1.)
        .w_full()
        .center()
        .gap(8.)
        .child(if s.loading {
            el().w(36.)
                .h(36.)
                .center()
                .child(icon(glyph!("list-music"), 30. + 4. * s.pulse).color(t.accent))
        } else {
            icon(glyph!("search"), 24.).color(t.muted)
        })
        .child(label(
            s.t(if s.loading {
                "Reading your music library…"
            } else {
                "No songs found in this folder"
            }),
            13.,
            t.muted,
        ));
    if !s.loading {
        empty = empty.child(label(
            s.t("Choose a folder with MP3, FLAC, WAV or OGG files"),
            12.,
            t.muted,
        ))
    }
    col().w_full().grow(1.).min_h(0.).child(header).child(if s.loading || s.songs.is_empty() {
        empty
    } else {
        list(s, t, false)
    })
}
pub fn search(s: &State, t: Theme) -> El {
    let mut field = row().w_full().h(22.).items_center().child(
        text_input(&s.query, TextStyle::new(13., 400.))
            .key("song-search")
            .label(s.t("Search"))
            .h(22.)
            .grow(1.)
            .min_w(0.)
            .px(4.)
            .color(t.fg)
            .placeholder(s.t("Search songs or artists..."), t.muted)
            .on_edit(|s: &mut State| &mut s.query)
            .on_input_change(|s: &mut State, tx| {
                s.search();
                tx.scroll_to_instant("results", 0., 0.)
            }),
    );
    if !s.query.text.is_empty() {
        field = field.child(
            row()
                .key("clear-query")
                .size(24., 22.)
                .center()
                .on_press(|s: &mut State| {
                    s.query = TextEdit::new("");
                    s.search()
                })
                .child(icon(glyph!("x"), 14.).color(t.muted)),
        )
    }
    let page = col().w_full().grow(1.).min_h(0.).child(
        col()
            .h(40.)
            .w_full()
            .pl(15.)
            .pr(14.)
            .justify_center()
            .child(field)
            .child(el().h(2.).w_full().radius(1.).fill(t.accent)),
    );
    let n = s.results.len();
    let count = if n == 1 {
        s.t("1 result found").into()
    } else {
        s.t("{count} results found").replace("{count}", &n.to_string())
    };
    if n == 0 {
        page.child(
            col()
                .w_full()
                .grow(1.)
                .center()
                .gap(8.)
                .on_press(|_: &mut State, tx: &mut Tx| tx.blur())
                .child(icon(glyph!("search"), 44.).color(t.muted))
                .child(label(
                    if s.query.text.trim().is_empty() {
                        s.t("Type to search your music").into()
                    } else if s.loading {
                        s.t("Reading your music library…").into()
                    } else {
                        count
                    },
                    14.,
                    t.muted,
                )),
        )
    } else {
        page.child(row().h(26.).items_center().px(12.).child(label(count, 12., t.muted)))
            .child(list(s, t, true))
    }
}
pub fn lyrics(s: &State, t: Theme, w: f32, _h: f32) -> El {
    let width = if s.lyrics.is_empty() {
        w
    } else {
        w * 0.3
    };
    // Fixed-size artwork in all GUIs (no scaling with the window).
    let size = 188.;
    let mut art = col()
        .key("lyrics-artwork")
        .w(width)
        .h_full()
        .center()
        .px(16.)
        .child(
            el().size(size, size)
                .radius(8.)
                .pixels_fit(s.art.as_ref().unwrap_or(&s.logo), rune::SurfaceFit::Fit)
                .shadow(
                    0.,
                    8.,
                    Color::srgba(if t.dark {
                        0x00000055
                    } else {
                        0x00000018
                    }),
                ),
        )
        .child(el().h(4.));
    for (k, v) in [
        ("Artist:", s.song().map_or(s.t("Unknown"), |v| v.singer.as_str())),
        ("Title:", s.song().map_or(s.t("No song"), |v| v.song_name.as_str())),
    ] {
        art = art.child(
            col().w_full().h(25.).items_center().justify_end().child(
                label(format!("{} {}", s.t(k), v.replace(['\r', '\n'], " ")), 14., t.fg)
                    .truncate()
                    .shrink(),
            ),
        )
    }
    let page = row()
        .h_full()
        .w_full()
        .on_double_press(|s: &mut State, tx: &mut Tx| s.navigate(0, tx))
        .child(art);
    if s.lyrics.is_empty() {
        return page;
    }
    page.child(
        col()
            .key("lyrics-list")
            .h_full()
            .grow(1.)
            .min_w(0.)
            .px(12.)
            .pt(4.)
            .pb(12.)
            .scroll(ScrollSpec {
                stick_bottom: false,
            })
            .clip_fade(0., 12., 0., 12.)
            .on_scroll_offset_state(|s: &mut State, _, tx| {
                if tx.clock() > s.ignore_until {
                    s.manual_until = tx.clock() + 5.;
                    s.last_line = None
                }
            })
            .child(col().key("lines").w_full().virtual_rows(
                s.lyrics.len(),
                40.,
                |s: &State, n| {
                    if s.active() == Some(n) {
                        "lyric-active".into()
                    } else {
                        format!("lyric-{n}").into()
                    }
                },
                move |s: &State, n| {
                    let l = &s.lyrics[n];
                    let time = l.time;
                    row()
                        .h(40.)
                        .w_full()
                        .center()
                        .radius(5.)
                        .hover_fill(t.song)
                        .on_press(move |s: &mut State, tx: &mut Tx| s.seek_to(time, tx))
                        .child(
                            if s.active() == Some(n) {
                                strong(&l.text, 20., t.accent)
                            } else {
                                label(&l.text, 17., t.fg)
                            }
                            .shrink()
                            .truncate(),
                        )
                },
            )),
    )
}
pub fn settings(s: &State, t: Theme) -> El {
    let card = |name| {
        col()
            .w_full()
            .radius(8.)
            .border(1., t.border)
            .fill(t.panel)
            .padding(17.)
            .gap(10.)
            .child(strong(s.t(name), 12., t.muted))
            .child(el().h(1.).w_full().fill(t.divider))
    };
    let check = |name, on: bool, kind| {
        let mut c = row().size(18., 18.).center().radius(3.).border(
            1.,
            Color::srgb(if t.dark {
                0x9b9b9b
            } else {
                0x888888
            }),
        );
        if on {
            c = c.fill(t.accent).border(1., t.accent).child(icon(glyph!("check"), 14.).color(t.bg))
        }
        row()
            .key(name)
            .label(s.t(name))
            .role("checkbox")
            .checked(on)
            .items_center()
            .gap(10.)
            .h(18.)
            .child(c)
            .child(label(s.t(name), 14., t.fg))
            .on_press(move |s: &mut State| match kind {
                0 => {
                    s.cfg.show_spectrum = !on;
                    if s.loaded && s.app.is_some() {
                        audio::set_spectrum_enabled(!on)
                    }
                    if on {
                        s.bars.clear()
                    }
                }
                1 => s.cfg.close_to_tray = !on,
                _ => {
                    s.cfg.light_ui = !t.dark;
                    s.cfg.follow_system_theme = !on
                }
            })
    };
    let mut langs = row().w_full().gap(8.);
    for (code, name) in [
        ("en", "English"),
        ("zh", "中文"),
        ("es", "Español"),
        ("fr", "Français"),
        ("de", "Deutsch"),
        ("ru", "Русский"),
    ] {
        let active = s.cfg.lang == code;
        langs = langs.child(
            row()
                .key(format!("language-{code}"))
                .w(0.)
                .grow(1.)
                .min_w(0.)
                .h(26.)
                .center()
                .radius(4.)
                .border(
                    1.,
                    if active {
                        t.accent
                    } else {
                        t.input
                    },
                )
                .fill(if active {
                    t.accent
                } else {
                    t.raised
                })
                .on_press(move |s: &mut State| {
                    s.cfg.lang = code.into();
                    s.translate()
                })
                .child(
                    label(
                        name,
                        14.,
                        if active {
                            t.bg
                        } else {
                            t.fg
                        },
                    )
                    .truncate()
                    .shrink(),
                ),
        )
    }
    col().grow(1.).min_h(0.).w_full().child(
        scroll("settings-scroll")
            .padding(24.)
            .gap(20.)
            .child(
                card("Playback")
                    .child(
                        col()
                            .gap(6.)
                            .w_full()
                            .child(label(s.t("Music directory"), 13., t.secondary))
                            .child(
                                row()
                                    .w_full()
                                    .gap(8.)
                                    .child(
                                        row()
                                            .grow(1.)
                                            .min_w(0.)
                                            .h(32.)
                                            .items_center()
                                            .radius(4.)
                                            .border(1., t.input)
                                            .px(12.)
                                            .fill(t.raised)
                                            .child(
                                                label(
                                                    s.cfg.song_dir.to_string_lossy(),
                                                    13.,
                                                    t.secondary,
                                                )
                                                .truncate()
                                                .shrink(),
                                            ),
                                    )
                                    .child(
                                        button(t)
                                            .key("browse")
                                            .h(32.)
                                            .px(13.)
                                            .fill(t.button)
                                            .border(1., t.input)
                                            .child(label(s.t("Browse…"), 14., t.fg))
                                            .on_press(|s: &mut State| {
                                                let path = s.cfg.song_dir.clone();
                                                s.background(
                                                    move || {
                                                        rfd::FileDialog::new()
                                                            .set_directory(path)
                                                            .pick_folder()
                                                    },
                                                    |s, path, _| {
                                                        if let Some(path) = path {
                                                            s.cfg.song_dir = path;
                                                            s.cfg.gallery_viewport_y = 0.;
                                                            s.scan()
                                                        }
                                                    },
                                                )
                                            }),
                                    ),
                            ),
                    )
                    .child(check("Spectrum display", s.cfg.show_spectrum, 0)),
            )
            .child(card("Window").child(check(
                "Keep in system tray when closing",
                s.cfg.close_to_tray,
                1,
            )))
            .child(
                card("Appearance")
                    .child(check("Follow system theme", s.cfg.follow_system_theme, 2))
                    .child(
                        col()
                            .w_full()
                            .gap(6.)
                            .child(label(s.t("Language"), 13., t.secondary))
                            .child(langs),
                    ),
            ),
    )
}
fn strip_markdown_links(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        if let Some(close) = after.find("](")
            && let Some(end) = after[close + 2..].find(')')
        {
            out.push_str(&after[..close]);
            rest = &after[close + 2 + end + 1..];
        } else {
            out.push('[');
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

#[cfg(windows)]
fn update_button(t: Theme, key: &'static str, text: &'static str, primary: bool) -> El {
    button(t)
        .key(key)
        .label(text)
        .h(28.)
        .px(12.)
        .fill(if primary {
            t.accent
        } else {
            t.button
        })
        .border(
            1.,
            if primary {
                t.accent
            } else {
                t.input
            },
        )
        .child(label(
            text,
            14.,
            if primary {
                t.bg
            } else {
                t.fg
            },
        ))
}

#[cfg(windows)]
fn updates_card(s: &State, t: Theme) -> El {
    let status = match s.update_status {
        UPDATE_CHECKING => s.t("Checking for updates...").into(),
        UPDATE_UP_TO_DATE => s.t("You're up to date.").into(),
        UPDATE_AVAILABLE => {
            let version =
                s.update_available.as_ref().map_or_else(String::new, |info| info.version.clone());
            s.t("Version {} is available for download.").replace("{}", &version)
        }
        UPDATE_DOWNLOADING => s.t("Downloading update...").into(),
        UPDATE_DOWNLOADED => s.t("Update downloaded and ready to install.").into(),
        UPDATE_FAILED => s.t("Update check failed.").into(),
        _ => s.t("Check for the latest version of Zeedle.").into(),
    };
    let mut card = col()
        .key("updates-card")
        .w_full()
        .radius(8.)
        .border(1., t.border)
        .fill(t.panel)
        .padding(17.)
        .gap(10.)
        .child(strong(s.t("Updates"), 12., t.muted))
        .child(el().h(1.).w_full().fill(t.divider))
        .child(row().w_full().center().child(label(status, 13., t.secondary)));
    if s.update_status == UPDATE_FAILED && !s.update_error.is_empty() {
        card =
            card.child(row().w_full().center().child(label(s.update_error.clone(), 12., t.muted)));
    }
    if s.update_status == UPDATE_DOWNLOADING {
        card = card.child(
            col()
                .w_full()
                .gap(6.)
                .child(
                    el().w_full().h(6.).radius(3.).fill(t.track).child(
                        el().w_frac((s.update_progress as f32 / 100.).clamp(0., 1.))
                            .h(6.)
                            .radius(3.)
                            .fill(t.accent),
                    ),
                )
                .child(row().w_full().center().child(label(
                    s.update_progress_text.clone(),
                    12.,
                    t.muted,
                ))),
        );
    }
    let mut actions = col().w_full().gap(8.);
    let mut has_actions = false;
    let mut first_row = row().gap(8.).center();
    let mut has_first = false;
    if s.update_status == UPDATE_AVAILABLE {
        first_row = first_row.child(
            update_button(t, "Download update", s.t("Download update"), true)
                .on_press(|s: &mut State, tx: &mut Tx| s.start_update_download(tx)),
        );
        let url =
            s.update_available.as_ref().map_or_else(String::new, |info| info.html_url.clone());
        first_row = first_row.child(
            update_button(t, "Release notes", s.t("Release notes"), false).on_press(
                move |s: &mut State, tx: &mut Tx| {
                    if tx.open_url(&url).is_err() {
                        s.error = s.t("No app could open that link.").into()
                    }
                },
            ),
        );
        has_first = true;
    }
    if s.update_status == UPDATE_DOWNLOADED {
        first_row = first_row.child(
            update_button(t, "Install update", s.t("Install update"), true)
                .on_press(|s: &mut State, tx: &mut Tx| s.install_update(tx)),
        );
        has_first = true;
    }
    if has_first {
        actions = actions.child(first_row);
        has_actions = true;
    }
    let mut second_row = row().gap(8.).center();
    let mut has_second = false;
    if s.update_status != UPDATE_CHECKING && s.update_status != UPDATE_DOWNLOADING {
        second_row = second_row.child(
            update_button(t, "Check for updates", s.t("Check for updates"), false)
                .on_press(|s: &mut State, tx: &mut Tx| s.start_update_check(true, false, tx)),
        );
        has_second = true;
    }
    if s.update_status == UPDATE_AVAILABLE {
        second_row = second_row.child(
            update_button(t, "Skip this version", s.t("Skip this version"), false)
                .on_press(|s: &mut State| s.skip_update()),
        );
        has_second = true;
    }
    if has_second {
        actions = actions.child(second_row);
        has_actions = true;
    }
    if has_actions {
        card = card.child(actions);
    }
    let on = s.cfg.check_for_updates;
    let mut checkbox = row().size(18., 18.).center().radius(3.).border(
        1.,
        Color::srgb(if t.dark {
            0x9b9b9b
        } else {
            0x888888
        }),
    );
    if on {
        checkbox = checkbox
            .fill(t.accent)
            .border(1., t.accent)
            .child(icon(glyph!("check"), 14.).color(t.bg));
    }
    let toggle = row()
        .key("Automatically check for updates")
        .label(s.t("Automatically check for updates"))
        .role("checkbox")
        .checked(on)
        .items_center()
        .gap(10.)
        .h(18.)
        .child(checkbox)
        .child(label(s.t("Automatically check for updates"), 14., t.fg))
        .on_press(|s: &mut State, tx: &mut Tx| {
            let enabled = !s.cfg.check_for_updates;
            s.set_update_auto_check(enabled, tx)
        });
    card.child(row().w_full().center().child(toggle))
}

pub fn about(s: &State, t: Theme) -> El {
    let link = |name: &'static str, url: &'static str| {
        label(name, 14., t.accent).role("link").on_press(move |s: &mut State, tx: &mut Tx| {
            if tx.open_url(url).is_err() {
                s.error = s.t("No app could open that link.").into()
            }
        })
    };
    let identity = col()
        .w_full()
        .items_center()
        .radius(8.)
        .border(1., t.border)
        .fill(t.panel)
        .padding(18.)
        .gap(8.)
        .child(picture(&s.logo, 64., 8.))
        .child(strong("Zeedle Rune", 20., t.fg))
        .child(label(s.t("Version {}").replace("{}", env!("CARGO_PKG_VERSION")), 13., t.muted))
        .child(label(
            strip_markdown_links(
                s.t("Music at the speed of a blink, designed for pure simplicity"),
            ),
            13.,
            t.secondary,
        ))
        .child(
            row()
                .gap(4.)
                .items_center()
                .child(label(s.t("Built by"), 14., t.fg))
                .child(link("Rodio", "https://github.com/RustAudio/rodio"))
                .child(label(s.t("and"), 14., t.fg))
                .child(link("Rune", "https://github.com/anomalyco/rune")),
        )
        .child(
            row()
                .gap(4.)
                .items_center()
                .child(label(format!("{} Jordan Haidee", s.t("Author:")), 14., t.fg))
                .child(link(s.t("Github"), "https://github.com/Jordan-Haidee/Zeedle")),
        );
    let mut column = col().w_full().max_w(440.).gap(16.).child(identity);
    #[cfg(windows)]
    {
        column = column.child(updates_card(s, t));
    }
    scroll("about-scroll").padding(16.).child(col().w_full().items_center().child(column))
}
