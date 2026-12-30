//! Theme and colors, mapped from the reference app's `theme.json`.
//!
//! CPUI's [`Theme`] covers the tokens its built-in widgets read; [`Palette`]
//! carries every nsh token, including the ones CPUI has no field for, so the
//! app's own components never hard-code a color.

use cpui::{Color, Theme};

/// Every color token of the reference theme.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Palette {
    pub page: Color,
    pub panel: Color,
    pub raised: Color,
    pub hover: Color,
    pub song_hover: Color,
    pub pressed: Color,
    pub secondary: Color,
    pub muted: Color,
    pub text_secondary: Color,
    pub text_tertiary: Color,
    pub primary: Color,
    pub primary_foreground: Color,
    pub accent_soft: Color,
    pub border: Color,
    pub input_border: Color,
    pub divider: Color,
    pub button: Color,
    pub checkbox_border: Color,
    pub danger: Color,
    pub danger_surface: Color,
    pub danger_text: Color,
    pub destructive_foreground: Color,
    pub shadow: Color,
    pub track: Color,
    pub track_thumb_border: Color,
    pub foreground: Color,
    pub ring: Color,
    pub popover: Color,
    pub popover_foreground: Color,
}

const fn alpha(hex: u32, a: f32) -> Color {
    Color::hex(hex).alpha(a)
}

impl Palette {
    /// The light tokens, copied exactly from `theme.json`.
    pub const fn light() -> Palette {
        Palette {
            page: Color::hex(0xffffff),
            panel: Color::hex(0xf5f5f6),
            raised: Color::hex(0xe8e9ec),
            hover: Color::hex(0xe8e9ec),
            song_hover: Color::hex(0xfafafa),
            pressed: Color::hex(0xd6d6d6),
            secondary: Color::hex(0xe8e9ec),
            muted: Color::hex(0xf5f5f6),
            text_secondary: Color::hex(0x666666),
            text_tertiary: Color::hex(0x999999),
            primary: Color::hex(0x005fb8),
            primary_foreground: Color::hex(0xffffff),
            accent_soft: Color::hex(0xe7f2fb),
            border: Color::hex(0xdedfe2),
            input_border: Color::hex(0xd0d0d0),
            divider: Color::hex(0xebebeb),
            button: Color::hex(0xe9e9e9),
            checkbox_border: Color::hex(0x888888),
            danger: Color::hex(0xb4232a),
            danger_surface: Color::hex(0xfff0f0),
            danger_text: Color::hex(0x9c3438),
            destructive_foreground: Color::hex(0xffffff),
            shadow: alpha(0x000000, 0x18 as f32 / 255.0),
            track: Color::hex(0xdddddd),
            track_thumb_border: Color::hex(0xe8e8e8),
            foreground: Color::hex(0x1a1a1a),
            ring: Color::hex(0x005fb8),
            popover: Color::hex(0xf5f5f6),
            popover_foreground: Color::hex(0x1a1a1a),
        }
    }

    /// The dark tokens, copied exactly from `theme.json`.
    pub const fn dark() -> Palette {
        Palette {
            page: Color::hex(0x141414),
            panel: Color::hex(0x272727),
            raised: Color::hex(0x323232),
            hover: Color::hex(0x323232),
            song_hover: Color::hex(0x2a2a2c),
            pressed: Color::hex(0x4a4a4d),
            secondary: Color::hex(0x323232),
            muted: Color::hex(0x272727),
            text_secondary: Color::hex(0xc4c4c4),
            text_tertiary: Color::hex(0xc4c4c4),
            primary: Color::hex(0x6cc4ff),
            primary_foreground: Color::hex(0x141414),
            accent_soft: Color::hex(0x20354e),
            border: Color::hex(0x3b3b3b),
            input_border: Color::hex(0x454545),
            divider: Color::hex(0x464646),
            button: Color::hex(0x2b2b2b),
            checkbox_border: Color::hex(0x9b9b9b),
            danger: Color::hex(0xef7378),
            danger_surface: Color::hex(0x422a2d),
            danger_text: Color::hex(0xffb6ba),
            destructive_foreground: Color::hex(0xffffff),
            shadow: alpha(0x000000, 0x55 as f32 / 255.0),
            track: Color::hex(0x2a2a2a),
            track_thumb_border: Color::hex(0x3b3b3b),
            foreground: Color::hex(0xffffff),
            ring: Color::hex(0x6cc4ff),
            popover: Color::hex(0x272727),
            popover_foreground: Color::hex(0xffffff),
        }
    }

    pub fn for_dark(is_dark: bool) -> Palette {
        if is_dark {
            Palette::dark()
        } else {
            Palette::light()
        }
    }
}

impl Default for Palette {
    fn default() -> Palette {
        Palette::light()
    }
}

/// CPUI's theme, filled from the reference tokens.
pub fn cpui_theme(palette: Palette, dark: bool) -> Theme {
    let base = if dark {
        Theme::dark()
    } else {
        Theme::light()
    };
    Theme {
        background: palette.page,
        foreground: palette.foreground,
        surface: palette.panel,
        // CPUI uses `muted` for hover washes of its own controls.
        muted: palette.hover,
        muted_foreground: palette.text_secondary,
        border: palette.border,
        border_strong: palette.input_border,
        accent: palette.primary,
        accent_hover: palette.hover,
        accent_active: palette.pressed,
        accent_foreground: palette.primary_foreground,
        switch_thumb_off: palette.page,
        secondary: palette.secondary,
        secondary_foreground: palette.foreground,
        danger: palette.danger,
        danger_hover: palette.danger,
        danger_active: palette.pressed,
        danger_foreground: palette.destructive_foreground,
        ring: palette.ring,
        shadow: palette.shadow,
        // The reference dialogs have no dimming backdrop.
        scrim: Color::hex(0x000000).alpha(0.0),
        tooltip: palette.popover,
        tooltip_foreground: palette.popover_foreground,
        selection: palette.accent_soft,
        ..base
    }
    .with_radius(RADIUS_CONTROL)
}

/// The light and dark CPUI themes of the app, with motion off when the system
/// asks for reduced motion.
pub fn cpui_themes() -> (Theme, Theme) {
    let reduced = prefers_reduced_motion();
    let settle = |theme: Theme| {
        if reduced {
            Theme {
                motion: 0.0,
                ..theme
            }
        } else {
            theme
        }
    };
    (settle(cpui_theme(Palette::light(), false)), settle(cpui_theme(Palette::dark(), true)))
}

/// Whether the system asks for reduced motion.
///
/// Reads Windows' "Show animations in Windows" setting directly; other
/// platforms report false, as CPUI 0.4.1 has no cross-platform accessor.
pub fn prefers_reduced_motion() -> bool {
    #[cfg(windows)]
    {
        const SPI_GETCLIENTAREAANIMATION: u32 = 0x1042;
        #[link(name = "user32")]
        unsafe extern "system" {
            fn SystemParametersInfoW(action: u32, param: u32, value: *mut i32, update: u32) -> i32;
        }
        let mut animations = 1i32;
        // SAFETY: the action reads a BOOL into `animations`, which outlives the
        // call, and asks for no system change (`update` is 0).
        let ok = unsafe {
            SystemParametersInfoW(
                SPI_GETCLIENTAREAANIMATION,
                0,
                std::ptr::from_mut(&mut animations),
                0,
            )
        };
        ok != 0 && animations == 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

// Geometry and motion, in logical pixels and seconds, from the nsh layout.
pub const TITLE_BAR_HEIGHT: f32 = 40.0;
pub const SIDEBAR_EXPANDED: f32 = 200.0;
pub const SIDEBAR_COLLAPSED: f32 = 54.0;
pub const NAV_ITEM_HEIGHT: f32 = 38.0;
pub const PLAYER_HEIGHT: f32 = 72.0;
pub const PLAYER_CONTROLS_HEIGHT: f32 = 68.0;
pub const SONG_ROW_HEIGHT: f32 = 30.0;
pub const LYRIC_ROW_HEIGHT: f32 = 40.0;
pub const CONTENT_CORNER_RADIUS: f32 = 10.0;
/// Diameter of the seek bar's thumb: the radius is how far its centre can sit
/// past either end of the rail.
pub const SEEK_THUMB_SIZE: f32 = 20.0;
pub const RADIUS_CONTROL: f32 = 4.0;

/// Color transitions of controls: 120 ms, as the reference's `duration-120`.
pub const MOTION_FAST: f32 = 0.12;
/// The sidebar's expand/collapse: 200 ms ease-out.
pub const MOTION_SIDEBAR: f32 = 0.2;

/// The font family the reference app uses on each desktop platform.
pub fn default_font_family() -> &'static str {
    if cfg!(target_os = "windows") {
        "Microsoft YaHei UI"
    } else if cfg!(target_os = "macos") {
        "PingFang SC"
    } else {
        "Noto Sans CJK SC"
    }
}

#[cfg(test)]
mod tests {
    use super::{Palette, cpui_theme};

    #[test]
    fn palette_matches_theme_json() {
        let light = Palette::light();
        assert_eq!(light.page, cpui::Color::hex(0xffffff));
        assert_eq!(light.primary, cpui::Color::hex(0x005fb8));
        assert_eq!(light.track, cpui::Color::hex(0xdddddd));
        let dark = Palette::dark();
        assert_eq!(dark.page, cpui::Color::hex(0x141414));
        assert_eq!(dark.panel, cpui::Color::hex(0x272727));
        assert_eq!(dark.primary, cpui::Color::hex(0x6cc4ff));
    }

    #[test]
    fn cpui_theme_carries_the_page_and_primary() {
        let light = cpui_theme(Palette::light(), false);
        assert_eq!(light.background, Palette::light().page);
        assert_eq!(light.accent, Palette::light().primary);
        assert!(!light.is_dark());
        let dark = cpui_theme(Palette::dark(), true);
        assert!(dark.is_dark());
        assert_eq!(dark.background, Palette::dark().page);
    }
}
