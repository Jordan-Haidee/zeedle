use gpui_kit::{
    App,
    component::{Theme, ThemeMode},
    rgb,
};

struct Palette {
    background: u32,
    foreground: u32,
    panel: u32,
    raised: u32,
    button: u32,
    button_hover: u32,
    button_active: u32,
    muted_text: u32,
    border: u32,
    input_border: u32,
    primary: u32,
    primary_hover: u32,
    primary_active: u32,
    primary_foreground: u32,
    danger: u32,
    danger_hover: u32,
    danger_active: u32,
    danger_foreground: u32,
    danger_text: u32,
    song_hover: u32,
    pressed: u32,
    track: u32,
    track_thumb_border: u32,
}

fn palette(dark: bool) -> Palette {
    if dark {
        Palette {
            background: 0x141414,
            foreground: 0xffffff,
            panel: 0x272727,
            raised: 0x323232,
            button: 0x2b2b2b,
            button_hover: 0x323232,
            button_active: 0x4a4a4d,
            muted_text: 0xc4c4c4,
            border: 0x3b3b3b,
            input_border: 0x454545,
            primary: 0x6cc4ff,
            primary_hover: 0x7cccff,
            primary_active: 0x59b6ef,
            primary_foreground: 0x141414,
            danger: 0xef7378,
            danger_hover: 0xf58a8e,
            danger_active: 0xd75c62,
            danger_foreground: 0x141414,
            danger_text: 0xffb6ba,
            song_hover: 0x2a2a2c,
            pressed: 0x4a4a4d,
            track: 0x2a2a2a,
            track_thumb_border: 0x3b3b3b,
        }
    } else {
        Palette {
            background: 0xffffff,
            foreground: 0x1a1a1a,
            panel: 0xf5f5f6,
            raised: 0xe8e9ec,
            button: 0xe9e9e9,
            button_hover: 0xe8e9ec,
            button_active: 0xd6d6d6,
            muted_text: 0x666666,
            border: 0xdedfe2,
            input_border: 0xd0d0d0,
            primary: 0x005fb8,
            primary_hover: 0x0a6cc8,
            primary_active: 0x00529f,
            primary_foreground: 0xffffff,
            danger: 0xb4232a,
            danger_hover: 0xc53038,
            danger_active: 0x961b22,
            danger_foreground: 0xffffff,
            danger_text: 0x9c3438,
            song_hover: 0xfafafa,
            pressed: 0xd6d6d6,
            track: 0xdddddd,
            track_thumb_border: 0xe8e8e8,
        }
    }
}

pub(crate) fn apply(dark: bool, cx: &mut App) {
    Theme::change(
        if dark {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        },
        None,
        cx,
    );
    let p = palette(dark);
    // Lists sit on the page surface, so the default accent-colored thumb is
    // nearly invisible. Match nsh's quiet gray handle while keeping the track
    // transparent so only the overflowing pane shows a rail.
    let mut scrollbar_thumb: gpui_kit::Hsla = rgb(p.muted_text).into();
    scrollbar_thumb.a = if dark {
        0.55
    } else {
        0.5
    };
    let mut scrollbar_thumb_hover = scrollbar_thumb;
    scrollbar_thumb_hover.a = if dark {
        0.75
    } else {
        0.68
    };
    Theme::update(cx, |theme| {
        theme.font_family = "Microsoft YaHei UI".into();
        let c = &mut theme.colors;
        c.background = rgb(p.background).into();
        c.foreground = rgb(p.foreground).into();
        c.sidebar = rgb(p.panel).into();
        c.sidebar_foreground = rgb(p.foreground).into();
        c.sidebar_accent = rgb(p.raised).into();
        c.sidebar_accent_foreground = rgb(p.foreground).into();
        c.sidebar_primary = rgb(p.primary).into();
        c.sidebar_primary_foreground = rgb(p.primary_foreground).into();
        c.sidebar_border = rgb(p.border).into();
        c.muted = rgb(p.panel).into();
        c.muted_foreground = rgb(p.muted_text).into();
        c.popover = rgb(p.panel).into();
        c.popover_foreground = rgb(p.foreground).into();
        c.accent = rgb(p.raised).into();
        c.accent_foreground = rgb(p.foreground).into();
        c.secondary = rgb(p.raised).into();
        c.secondary_hover = rgb(p.button_hover).into();
        c.secondary_active = rgb(p.button_active).into();
        c.secondary_foreground = rgb(p.foreground).into();
        // The default button outline and bordered inputs both read this token.
        // Keep it distinct from the raised input fill so controls have a real edge.
        c.input = rgb(p.input_border).into();
        c.button = rgb(p.button).into();
        c.button_hover = rgb(p.button_hover).into();
        c.button_active = rgb(p.button_active).into();
        c.button_foreground = rgb(p.foreground).into();
        // Secondary buttons are ordinary, visible actions. Keeping them on the
        // raised card fill made them disappear into white panels, so they share
        // the solid control fill while primary/danger keep their own emphasis.
        c.button_secondary = rgb(p.button).into();
        c.button_secondary_hover = rgb(p.button_hover).into();
        c.button_secondary_active = rgb(p.button_active).into();
        c.button_secondary_foreground = rgb(p.foreground).into();
        c.border = rgb(p.border).into();
        c.primary = rgb(p.primary).into();
        c.primary_hover = rgb(p.primary_hover).into();
        c.primary_active = rgb(p.primary_active).into();
        c.primary_foreground = rgb(p.primary_foreground).into();
        c.button_primary = rgb(p.primary).into();
        c.button_primary_hover = rgb(p.primary_hover).into();
        c.button_primary_active = rgb(p.primary_active).into();
        c.button_primary_foreground = rgb(p.primary_foreground).into();
        c.danger = rgb(p.danger_text).into();
        c.danger_foreground = rgb(p.danger_foreground).into();
        c.danger_hover = rgb(p.danger_hover).into();
        c.danger_active = rgb(p.danger_active).into();
        c.button_danger = rgb(p.danger).into();
        c.button_danger_foreground = rgb(p.danger_foreground).into();
        c.button_danger_hover = rgb(p.danger_hover).into();
        c.button_danger_active = rgb(p.danger_active).into();
        c.caret = rgb(p.primary).into();
        c.list_hover = rgb(p.song_hover).into();
        c.list_active = rgb(p.pressed).into();
        c.progress_bar = rgb(p.track).into();
        c.slider_bar = rgb(p.track).into();
        c.slider_thumb = rgb(p.primary).into();
        c.scrollbar = gpui_kit::Hsla::transparent_black();
        c.scrollbar_thumb = scrollbar_thumb;
        c.scrollbar_thumb_hover = scrollbar_thumb_hover;
        c.title_bar = rgb(p.panel).into();
        c.title_bar_border = rgb(p.panel).into();
        c.ring = rgb(p.primary).into();
    });
    // nsh keeps the thin bar visible whenever a list overflows, rather than
    // revealing it only while the content scrolls.
    Theme::set_scrollbar_mode(gpui_kit::component::scroll::ScrollbarMode::Always, cx);
}

/// The thumb ring is intentionally lighter than the general border so it
/// separates the accent disc from the filled progress range, matching nsh.
pub(crate) fn track_thumb_border(dark: bool) -> gpui_kit::Hsla {
    rgb(palette(dark).track_thumb_border).into()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_palettes_keep_page_panel_and_accent_roles_distinct() {
        assert_eq!(palette(false).background, 0xffffff);
        assert_eq!(palette(false).panel, 0xf5f5f6);
        assert_eq!(palette(false).primary, 0x005fb8);
        assert_eq!(palette(true).background, 0x141414);
        assert_eq!(palette(true).panel, 0x272727);
        assert_eq!(palette(true).primary, 0x6cc4ff);
    }

    #[test]
    fn controls_have_a_visible_surface_and_outline_in_both_appearances() {
        for palette in [palette(false), palette(true)] {
            assert!(channel_distance(palette.button, palette.panel) >= 4);
            assert!(channel_distance(palette.button, palette.input_border) >= 20);
            assert!(channel_distance(palette.button_active, palette.button) >= 18);
            assert!(channel_distance(palette.pressed, palette.raised) >= 12);
            // Reference buttons are quiet raised surfaces, not dark blocks.
            assert!(contrast_ratio(palette.button, palette.background) <= 1.6);
            assert!(contrast_ratio(palette.button, palette.panel) <= 1.6);
            assert!(contrast_ratio(palette.input_border, palette.panel) <= 1.6);
        }
    }

    #[test]
    fn filled_action_foregrounds_meet_text_contrast() {
        for palette in [palette(false), palette(true)] {
            assert!(contrast_ratio(palette.button, palette.foreground) >= 4.5);
            assert!(contrast_ratio(palette.primary, palette.primary_foreground) >= 4.5);
            assert!(contrast_ratio(palette.danger, palette.danger_foreground) >= 4.5);
        }
    }

    fn channel_distance(left: u32, right: u32) -> u32 {
        let left = [left >> 16, (left >> 8) & 0xff, left & 0xff];
        let right = [right >> 16, (right >> 8) & 0xff, right & 0xff];
        left.into_iter().zip(right).map(|(a, b)| a.abs_diff(b)).max().unwrap_or_default()
    }

    fn contrast_ratio(left: u32, right: u32) -> f64 {
        fn luminance(color: u32) -> f64 {
            fn channel(value: u32) -> f64 {
                let value = value as f64 / 255.0;
                if value <= 0.04045 {
                    value / 12.92
                } else {
                    ((value + 0.055) / 1.055).powf(2.4)
                }
            }

            let red = channel((color >> 16) & 0xff);
            let green = channel((color >> 8) & 0xff);
            let blue = channel(color & 0xff);
            0.2126 * red + 0.7152 * green + 0.0722 * blue
        }

        let left = luminance(left);
        let right = luminance(right);
        (left.max(right) + 0.05) / (left.min(right) + 0.05)
    }
}

#[cfg(test)]
mod contrast_tests {
    use super::palette;
    #[test]
    fn reference_primary_foreground_depends_on_appearance() {
        assert_eq!(palette(false).primary_foreground, 0xffffff);
        assert_eq!(palette(true).primary_foreground, 0x141414);
    }
}

#[cfg(test)]
mod resolved_theme_tests {
    use gpui_kit::{TestAppContext, component::Theme, rgb};

    use super::{apply, palette};

    #[gpui_kit::test]
    async fn control_tokens_resolve_to_the_application_palette(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        for dark in [false, true] {
            cx.update(|cx| {
                apply(dark, cx);
                let theme = Theme::global(cx);
                let palette = palette(dark);
                let primary: gpui_kit::Hsla = rgb(palette.primary).into();
                let primary_foreground: gpui_kit::Hsla = rgb(palette.primary_foreground).into();
                let button: gpui_kit::Hsla = rgb(palette.button).into();
                let input: gpui_kit::Hsla = rgb(palette.input_border).into();
                let button_hover: gpui_kit::Hsla = rgb(palette.button_hover).into();

                assert_eq!(theme.tokens.button_primary.color, primary);
                assert_eq!(theme.tokens.button_primary_foreground.color, primary_foreground);
                assert_eq!(theme.tokens.button.color, button);
                assert_eq!(theme.tokens.button_secondary.color, button);
                assert_eq!(theme.tokens.button_secondary_hover.color, button_hover);
                assert_eq!(theme.tokens.input.color, input);
            });
        }
    }
}
