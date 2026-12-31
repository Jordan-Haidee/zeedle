use super::*;
fn time(p: f32) -> String {
    format!("{:02}:{:02}", p as u32 / 60, p as u32 % 60)
}
pub fn player(s: &State, t: Theme, w: f32) -> El {
    let position = s.position();
    let duration = s.duration();
    let fraction = if duration > 0. {
        (position / duration).clamp(0., 1.)
    } else {
        0.
    };
    let x = (w - 20.) * fraction;
    let mut slider = el()
        .key("progress-seek")
        .label(s.t("Playback progress"))
        .role("slider")
        .w_full()
        .h(4.)
        .hit_slop_xy(9., 10.)
        .fill(t.track)
        .on_drag(|s: &mut State, d, tx| {
            let p = (d.x / d.w.max(1.)).clamp(0., 1.) * s.duration();
            if d.phase == Phase::Up {
                s.seek_to(p, tx)
            } else {
                s.seek = Seek::Drag(p)
            }
        })
        .child(el().w_frac(fraction).h(4.).fill(t.accent))
        .child(
            el().absolute_frac(fraction, 0.)
                .offset(-10., -8.)
                .size(20., 20.)
                .radius(10.)
                .border(3., t.thumb)
                .fill(t.accent),
        );
    if matches!(s.seek, Seek::Drag(_)) {
        slider = slider.child(
            row()
                .key("progress-thumb-time")
                .absolute((x - 24.).clamp(0., w - 68.), -36.)
                .size(48., 20.)
                .radius(6.)
                .center()
                .fill(t.panel)
                .child(label(time(position), 12., t.fg)),
        )
    }
    let to_lyrics = |s: &mut State, tx: &mut Tx| s.navigate(2, tx);
    let mut body = row().w_full().h(68.).items_center().child(
        row()
            .key("player-song-info")
            .w_frac(0.35)
            .items_center()
            .on_double_press(to_lyrics)
            // Left-aligned at the progress track's 10px inset (px(10) on the
            // slider wrapper below), not centered in its column.
            .child(row().w_frac(0.2).px(10.).child(picture(
                s.art.as_ref().unwrap_or(&s.logo),
                40.,
                4.,
            )))
            .child(
                row().grow(1.).min_w(0.).center().child(
                    label(
                        s.song().map_or_else(
                            || s.t("No song selected").into(),
                            |v| format!("{} - {}", v.song_name, v.singer),
                        ),
                        14.,
                        t.fg,
                    )
                    .truncate()
                    .shrink(),
                ),
            ),
    );
    let random = s.cfg.play_mode == PlayMode::Random;
    let repeat = if s.cfg.play_mode == PlayMode::Recursive {
        glyph!("repeat-2")
    } else {
        glyph!("repeat")
    };
    for (i, (key, name, symbol, active)) in [
        ("control-repeat", "Repeat current track", repeat, !random),
        ("control-previous", "Previous track", glyph!("skip-back"), false),
        (
            "control-play-pause",
            if s.playing {
                "Pause"
            } else {
                "Play"
            },
            if s.playing {
                glyph!("pause")
            } else {
                glyph!("play")
            },
            true,
        ),
        ("control-next", "Next track", glyph!("skip-forward"), false),
        ("control-shuffle", "Shuffle", glyph!("shuffle"), random),
    ]
    .into_iter()
    .enumerate()
    {
        let small = i == 0 || i == 4;
        let size = if small {
            20.
        } else {
            36.
        };
        // Reference geometry: mode buttons are bare 20px boxes with no
        // hover/pressed wash; transport buttons are 36px with radius 9 for
        // play/pause and 8 for skip, washed on hover/pressed via `button`.
        let control = if small {
            row().role("button").center()
        } else {
            button(t)
        };
        body = body.child(
            row().w_frac(0.06).center().child(
                control
                    .key(key)
                    .label(s.t(name))
                    .size(size, size)
                    .radius(if i == 2 {
                        9.
                    } else {
                        8.
                    })
                    .on_press(move |s: &mut State, tx: &mut Tx| match i {
                        0 => {
                            s.cfg.play_mode = if s.cfg.play_mode == PlayMode::InOrder {
                                PlayMode::Recursive
                            } else {
                                PlayMode::InOrder
                            }
                        }
                        1 => s.step(false, tx),
                        2 => s.toggle(tx),
                        3 => s.step(true, tx),
                        _ => s.cfg.play_mode = PlayMode::Random,
                    })
                    .child(
                        icon(
                            symbol,
                            if small {
                                18.
                            } else {
                                26.
                            },
                        )
                        .color(if active {
                            t.accent
                        } else {
                            t.secondary
                        }),
                    ),
            ),
        )
    }
    let hover = !matches!(s.volume, Volume::Hidden);
    let mut volume = row()
        .key("volume-control")
        .w_frac(0.1)
        .h_full()
        .center()
        .on_hover_change(|s: &mut State, on, _| {
            if !matches!(s.volume, Volume::Drag(_)) {
                s.volume = if on {
                    Volume::Hover
                } else {
                    Volume::Hidden
                }
            }
        })
        .child(icon(glyph!("volume-2"), 20.).color(if hover {
            t.accent
        } else {
            t.secondary
        }));
    if hover {
        let v = match s.volume {
            Volume::Drag(v) => v,
            _ => s.cfg.volume,
        };
        volume = volume.child(
            el().key("volume-slider")
                .label(s.t("Volume"))
                .role("slider")
                .absolute_frac(1., 0.)
                .offset(-22., 14.)
                .size(20., 40.)
                .on_drag(|s: &mut State, d, _| {
                    let v = (1. - d.y / d.h).clamp(0., 1.);
                    if d.phase == Phase::Up {
                        s.cfg.volume = v;
                        if s.loaded && s.app.is_some() {
                            audio::set_volume(v)
                        }
                        s.volume = if d.y < -14. || d.y > 54. || d.x > 22. {
                            Volume::Hidden
                        } else {
                            Volume::Hover
                        }
                    } else {
                        s.volume = Volume::Drag(v)
                    }
                })
                .child(el().absolute(8., 0.).size(4., 40.).fill(t.track).radius(2.))
                .child(
                    el().absolute(8., 40. * (1. - v)).size(4., 40. * v).fill(t.accent).radius(2.),
                )
                .child(
                    el().absolute(5., 40. * (1. - v) - 5.)
                        .size(10., 10.)
                        .radius(5.)
                        .fill(t.accent)
                        .border(1., t.bg),
                ),
        )
    }
    col().w_full().h(72.).min_h(72.).child(el().w_full().h(4.).px(10.).child(slider)).child(
        body.child(
            row().key("player-time").w_frac(0.25).center().on_double_press(to_lyrics).child(label(
                format!("{} / {}", time(position), time(duration)),
                14.,
                t.fg,
            )),
        )
        .child(volume),
    )
}
