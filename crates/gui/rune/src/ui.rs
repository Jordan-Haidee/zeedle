use rune::{
    Color, Curve, Cx, Easing, El, Icon, Phase, ScrollSpec, col, el, icon, row, text, text_input,
    tok::TextStyle,
};

use super::*;
mod controls;
mod pages;

macro_rules! glyph {
    ($name:literal) => {{
        static ICON: Icon =
            Icon::svg($name, zeedle_assets::icon_svg(concat!($name, ".svg")).expect("shared icon"));
        &ICON
    }};
}
use glyph;
#[derive(Clone, Copy)]
pub struct Theme {
    pub bg: Color,
    pub panel: Color,
    pub fg: Color,
    pub secondary: Color,
    pub muted: Color,
    pub accent: Color,
    pub raised: Color,
    pub border: Color,
    pub divider: Color,
    pub song: Color,
    pub input: Color,
    pub button: Color,
    pub danger: Color,
    pub track: Color,
    pub thumb: Color,
    pub pressed: Color,
    pub dark: bool,
}
impl Theme {
    fn new(dark: bool) -> Self {
        let c = |l, d| {
            Color::srgb(if dark {
                d
            } else {
                l
            })
        };
        Self {
            dark,
            bg: c(0xffffff, 0x141414),
            panel: c(0xf5f5f6, 0x272727),
            fg: c(0x1a1a1a, 0xffffff),
            secondary: c(0x666666, 0xc4c4c4),
            muted: c(0x999999, 0xc4c4c4),
            accent: c(0x005fb8, 0x6cc4ff),
            raised: c(0xe8e9ec, 0x323232),
            border: c(0xdedfe2, 0x3b3b3b),
            divider: c(0xebebeb, 0x464646),
            song: c(0xfafafa, 0x2a2a2c),
            input: c(0xd0d0d0, 0x454545),
            button: c(0xe9e9e9, 0x2b2b2b),
            danger: c(0xb4232a, 0xef7378),
            track: c(0xdddddd, 0x2a2a2a),
            thumb: c(0xe8e8e8, 0x3b3b3b),
            pressed: c(0xd6d6d6, 0x4a4a4d),
        }
    }
}
const FAST: Curve = Curve::tween(0.12, Easing::EASE_OUT);
pub fn label(t: impl Into<String>, size: f32, c: Color) -> El {
    text(t.into()).font(TextStyle::new(size, 400.)).color(c)
}
pub fn strong(t: impl Into<String>, size: f32, c: Color) -> El {
    text(t.into()).font(TextStyle::new(size, 600.)).color(c)
}
pub fn picture(img: &Pixels, size: f32, r: f32) -> El {
    el().size(size, size).pixels(img).radius(r).clip_rounded(r)
}
pub fn button(t: Theme) -> El {
    row()
        .role("button")
        .center()
        .radius(4.)
        .hover_fill(t.raised)
        .press_fill(t.pressed)
        .hover_motion(FAST, FAST)
        .press_motion(FAST, FAST)
}
pub fn scroll(key: &str) -> El {
    col().key(key.to_owned()).w_full().grow(1.).min_h(0.).scroll(ScrollSpec {
        stick_bottom: false,
    })
}
fn title(s: &State, t: Theme) -> El {
    let mut bar = row()
        .h(40.)
        .w_full()
        .items_center()
        .pl(10.)
        .fill(t.panel)
        .child(
            row()
                .h_full()
                .grow(1.)
                .items_center()
                .gap(6.)
                .window_drag()
                .child(picture(&s.logo, 18., 4.))
                .child(strong("Zeedle Rune", 13., t.fg)),
        )
        .child(
            button(t)
                .radius(0.)
                .key("theme-toggle")
                .label(s.t("Toggle theme"))
                .size(42., 40.)
                .opacity(if s.cfg.follow_system_theme {
                    0.4
                } else {
                    1.
                })
                .on_press(|s: &mut State| {
                    if !s.cfg.follow_system_theme {
                        s.cfg.light_ui = !s.cfg.light_ui
                    }
                })
                .child(
                    icon(
                        if t.dark {
                            glyph!("moon")
                        } else {
                            glyph!("sun")
                        },
                        18.,
                    )
                    .color(t.secondary),
                ),
        )
        .child(el().size(1., 16.).fill(t.divider));
    for (i, (key, symbol, size)) in [
        ("window-minimize", glyph!("minus"), 14.),
        ("window-maximize", glyph!("square"), 12.),
        ("window-close", glyph!("x"), 14.),
    ]
    .into_iter()
    .enumerate()
    {
        bar = bar.child(
            row()
                .key(key)
                .role("button")
                .label(s.t(["Minimize", "Maximize", "Hide window"][i]))
                .size(42., 40.)
                .center()
                .hover_fill(if i == 2 {
                    Color::srgb(0xe81123)
                } else {
                    t.raised
                })
                .on_press(move |s: &mut State, tx: &mut Tx| match i {
                    0 => tx.minimize(),
                    1 => tx.toggle_maximized(),
                    _ => s.close(tx),
                })
                .child(icon(symbol, size).color(t.secondary)),
        )
    }
    bar
}
fn sidebar(s: &State, t: Theme) -> El {
    let open = s.cfg.sidebar_expanded;
    let mut side = col()
        .key("sidebar")
        .animated_width(
            if open {
                200.
            } else {
                54.
            },
            Curve::tween(0.2, Easing::EASE_OUT),
        )
        .h_full()
        .px(6.)
        .pt(9.)
        .pb(10.)
        .fill(t.panel)
        .clip_x()
        .child(
            row()
                .key("sidebar-toggle")
                .role("button")
                .label(s.t("Toggle sidebar"))
                .w_full()
                .h(36.)
                .radius(8.)
                .pl(14.)
                .items_center()
                .hover_fill(t.raised)
                .on_press(|s: &mut State| s.cfg.sidebar_expanded = !s.cfg.sidebar_expanded)
                .child(
                    row().w(20.).center().child(
                        icon(
                            if open {
                                glyph!("panel-left-close")
                            } else {
                                glyph!("panel-left-open")
                            },
                            18.,
                        )
                        .color(t.secondary),
                    ),
                ),
        )
        .child(el().h(15.));
    for (i, (name, symbol)) in [
        ("Gallery", glyph!("list-music")),
        ("Search", glyph!("search")),
        ("Lyrics", glyph!("captions")),
        ("Settings", glyph!("settings")),
        ("About", glyph!("circle-help")),
    ]
    .into_iter()
    .enumerate()
    {
        if i == 3 {
            side = side
                .child(el().grow(1.))
                .child(el().h(1.).w_full().fill(t.border))
                .child(el().h(8.))
        }
        let selected = s.cfg.current_page == i as i32;
        let mut item = row()
            .key(format!("nav-{i}"))
            .label(s.t(name))
            .w_full()
            .h(38.)
            .pl(14.)
            .items_center()
            .gap(10.)
            .radius(8.)
            .hover_fill(t.raised)
            .press_fill(t.pressed)
            .on_press(move |s: &mut State, tx: &mut Tx| s.navigate(i as i32, tx))
            .child(row().w(20.).center().child(icon(symbol, 18.).color(if selected {
                t.accent
            } else {
                t.secondary
            })))
            .child(
                label(
                    s.t(name),
                    14.,
                    if selected {
                        t.fg
                    } else {
                        t.secondary
                    },
                )
                .font(TextStyle::new(
                    14.,
                    if selected {
                        600.
                    } else {
                        400.
                    },
                ))
                .key(format!("nav-text-{i}"))
                .opacity(if open {
                    1.
                } else {
                    0.
                })
                .opacity_motion(FAST),
            );
        if selected {
            item = item
                .fill(t.raised)
                .child(el().absolute(3., 11.).size(3., 16.).radius(2.).fill(t.accent))
        }
        side = side.child(item).child(el().h(5.))
    }
    side
}
pub fn view(s: &State, cx: &mut Cx<State>) -> El {
    let (w, h) = cx.window_size();
    let dark = if s.cfg.follow_system_theme {
        cx.env().system_dark
    } else {
        !s.cfg.light_ui
    };
    let t = Theme::new(dark);
    let width = w
        - 2.
        - if s.cfg.sidebar_expanded {
            200.
        } else {
            54.
        };
    let height = h - 42.;
    let page = match s.cfg.current_page {
        1 => pages::search(s, t),
        2 => pages::lyrics(s, t, width, height),
        3 => pages::settings(s, t),
        4 => pages::about(s, t),
        _ => pages::gallery(s, t),
    };
    let mut content = col()
        .instant_changes()
        .grow(1.)
        .min_w(0.)
        .h_full()
        .fill(t.bg)
        .corners([10., 0., 0., 0.])
        .clip_corners([10., 0., 0., 0.])
        .child(page.key(format!("screen-{}", s.cfg.current_page)));
    if s.cfg.current_page == 0 {
        content = content.child(controls::player(s, t, width))
    }
    if s.cfg.show_spectrum && !s.bars.is_empty() {
        content = content.child(
            row()
                .key("spectrum")
                .inert()
                .absolute_frac(0.25, 1.)
                .offset(0., -60.)
                .w_frac(0.5)
                .h(60.)
                .items_end()
                .opacity(0.3)
                .children(
                    s.bars
                        .iter()
                        // Square corners (no radius): per-bar rounding
                        // notches every step into a separate column.
                        .map(|v| el().grow(1.).h(v.clamp(0., 1.) * 60.).fill(t.accent)),
                ),
        )
    }
    let mut root = col()
        .w_full()
        .h_full()
        .border(1., t.border)
        .padding(1.)
        .fill(t.panel)
        .child(title(s, t))
        .child(row().w_full().grow(1.).min_h(0.).child(sidebar(s, t)).child(content));
    root = editor::overlay(root, s, t, w, h);
    if !s.error.is_empty() {
        root = root.child(
            row()
                .absolute((w - 334.) / 2., 45.)
                .w(334.)
                .padding(9.)
                .radius(5.)
                .fill(t.panel)
                .border(1., t.danger)
                .on_press(|s: &mut State| {
                    s.error.clear();
                    if s.app.is_some() && (s.loaded || s.current.is_some()) {
                        audio::clear_error()
                    }
                })
                .child(label(&s.error, 11., t.danger).grow(1.).truncate())
                .child(icon(glyph!("x"), 14.).color(t.danger)),
        )
    }
    root
}
