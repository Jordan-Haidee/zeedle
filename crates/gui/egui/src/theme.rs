use egui::{Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Stroke};

/// Values mirror NSH's `theme.json` tokens (`page`, `panel`, `primary`,
/// `song-hover`, `divider`, `input-border`, ...) so the same surfaces land in
/// the same colors as the NSH (and Iced) frontends.
#[derive(Clone, Copy, PartialEq)]
pub struct Colors {
    pub bg: Color32,
    pub panel: Color32,
    pub fg: Color32,
    pub muted: Color32,
    pub faint: Color32,
    pub accent: Color32,
    pub accent_fg: Color32,
    pub raised: Color32,
    pub song_hover: Color32,
    pub track: Color32,
    pub border: Color32,
    pub divider: Color32,
    pub input_border: Color32,
    pub checkbox_border: Color32,
    pub thumb_border: Color32,
    pub press: Color32,
    pub button_bg: Color32,
    pub shadow: Color32,
    pub danger: Color32,
    pub danger_surface: Color32,
    pub danger_text: Color32,
    pub popover: Color32,
}

const fn rgb(r: u8, g: u8, b: u8) -> Color32 {
    Color32::from_rgb(r, g, b)
}

pub fn colors(light: bool) -> Colors {
    if light {
        Colors {
            bg: rgb(0xff, 0xff, 0xff),
            panel: rgb(0xf5, 0xf5, 0xf6),
            fg: rgb(0x1a, 0x1a, 0x1a),
            muted: rgb(0x66, 0x66, 0x66),
            faint: rgb(0x99, 0x99, 0x99),
            accent: rgb(0x00, 0x5f, 0xb8),
            accent_fg: Color32::WHITE,
            raised: rgb(0xe8, 0xe9, 0xec),
            song_hover: rgb(0xfa, 0xfa, 0xfa),
            track: rgb(0xdd, 0xdd, 0xdd),
            border: rgb(0xde, 0xdf, 0xe2),
            divider: rgb(0xeb, 0xeb, 0xeb),
            input_border: rgb(0xd0, 0xd0, 0xd0),
            checkbox_border: rgb(0x88, 0x88, 0x88),
            thumb_border: rgb(0xe8, 0xe8, 0xe8),
            press: rgb(0xd6, 0xd6, 0xd6),
            button_bg: rgb(0xe9, 0xe9, 0xe9),
            shadow: Color32::from_rgba_unmultiplied(0, 0, 0, 0x18),
            danger: rgb(0xb4, 0x23, 0x2a),
            danger_surface: rgb(0xff, 0xf0, 0xf0),
            danger_text: rgb(0x9c, 0x34, 0x38),
            popover: rgb(0xf5, 0xf5, 0xf6),
        }
    } else {
        Colors {
            bg: rgb(0x14, 0x14, 0x14),
            panel: rgb(0x27, 0x27, 0x27),
            fg: Color32::WHITE,
            muted: rgb(0xc4, 0xc4, 0xc4),
            faint: rgb(0xc4, 0xc4, 0xc4),
            accent: rgb(0x6c, 0xc4, 0xff),
            accent_fg: rgb(0x14, 0x14, 0x14),
            raised: rgb(0x32, 0x32, 0x32),
            song_hover: rgb(0x2a, 0x2a, 0x2c),
            track: rgb(0x2a, 0x2a, 0x2a),
            border: rgb(0x3b, 0x3b, 0x3b),
            divider: rgb(0x46, 0x46, 0x46),
            input_border: rgb(0x45, 0x45, 0x45),
            checkbox_border: rgb(0x9b, 0x9b, 0x9b),
            thumb_border: rgb(0x3b, 0x3b, 0x3b),
            press: rgb(0x4a, 0x4a, 0x4d),
            button_bg: rgb(0x2b, 0x2b, 0x2b),
            shadow: Color32::from_rgba_unmultiplied(0, 0, 0, 0x55),
            danger: rgb(0xef, 0x73, 0x78),
            danger_surface: rgb(0x42, 0x2a, 0x2d),
            danger_text: rgb(0xff, 0xb6, 0xba),
            popover: rgb(0x27, 0x27, 0x27),
        }
    }
}

/// NSH's platform UI font (Microsoft YaHei UI / Noto Sans CJK SC / PingFang SC).
#[must_use]
pub fn platform_font_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "Microsoft YaHei UI"
    } else if cfg!(target_os = "macos") {
        "PingFang SC"
    } else {
        "Noto Sans CJK SC"
    }
}

/// Load the platform UI font face from its usual system location so the
/// headless test context (which has no eframe system-font provider) renders
/// CJK text with the same family as the running app. In the running app the
/// eframe system-font provider additionally resolves the named family.
fn system_font_file() -> Option<(&'static [u8], u32)> {
    #[cfg(target_os = "windows")]
    {
        for (path, index) in [
            (r"C:\Windows\Fonts\msyh.ttc", 0),
            (r"C:\Windows\Fonts\msyhbd.ttc", 0),
            (r"C:\Windows\Fonts\simsun.ttc", 0),
        ] {
            if std::path::Path::new(path).exists() {
                let bytes = std::fs::read(path).ok()?;
                let boxed: &'static [u8] = Box::leak(bytes.into_boxed_slice());
                return Some((boxed, index));
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        for path in [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
        ] {
            if std::path::Path::new(path).exists() {
                let bytes = std::fs::read(path).ok()?;
                let boxed: &'static [u8] = Box::leak(bytes.into_boxed_slice());
                return Some((boxed, 0));
            }
        }
        None
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        for path in [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ] {
            if std::path::Path::new(path).exists() {
                let bytes = std::fs::read(path).ok()?;
                let boxed: &'static [u8] = Box::leak(bytes.into_boxed_slice());
                return Some((boxed, 0));
            }
        }
        None
    }
}

pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    if let Some((bytes, index)) = system_font_file() {
        fonts.font_data.insert(
            "zeedle-ui".to_owned(),
            std::sync::Arc::new(FontData::from_blob(std::sync::Arc::new(bytes), index)),
        );
        fonts
            .families
            .get_mut(&FontFamily::Proportional)
            .unwrap()
            .insert(0, "zeedle-ui".to_owned());
        // The named platform family NSH requests, so headless rendering and
        // the running app resolve the same face.
        fonts
            .families
            .insert(FontFamily::Name(platform_font_name().into()), vec!["zeedle-ui".to_owned()]);
    }
    ctx.set_fonts(fonts);
}

pub fn font_id(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(platform_font_name().into()))
}

/// Style for the few egui-owned widgets (text edits, context menus, combo
/// popups): NSH surface tokens, thin floating scrollbars, accent selection.
pub fn apply_style(ctx: &egui::Context, c: Colors) {
    let mut style = egui::Style::default();
    style.visuals.dark_mode = c.bg == rgb(0x14, 0x14, 0x14);
    style.visuals.panel_fill = c.panel;
    style.visuals.window_fill = c.popover;
    style.visuals.window_stroke = Stroke::new(1.0, c.border);
    style.visuals.extreme_bg_color = c.raised;
    style.visuals.selection.bg_fill = c.accent;
    style.visuals.selection.stroke.color = c.accent_fg;
    style.visuals.hyperlink_color = c.accent;
    style.visuals.widgets.noninteractive.bg_fill = c.popover;
    style.visuals.widgets.noninteractive.weak_bg_fill = c.popover;
    style.visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, c.fg);
    style.visuals.widgets.inactive.bg_fill = c.button_bg;
    style.visuals.widgets.inactive.weak_bg_fill = c.button_bg;
    style.visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, c.fg);
    style.visuals.widgets.hovered.bg_fill = c.raised;
    style.visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, c.fg);
    style.visuals.widgets.active.bg_fill = c.press;
    style.visuals.widgets.active.fg_stroke = Stroke::new(1.0, c.fg);
    style.visuals.widgets.open.bg_fill = c.raised;
    style.visuals.menu_corner_radius = CornerRadius::same(7);
    style.visuals.window_corner_radius = CornerRadius::same(8);
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    let family = FontFamily::Name(platform_font_name().into());
    style.text_styles.insert(egui::TextStyle::Body, FontId::new(14.0, family.clone()));
    style.text_styles.insert(egui::TextStyle::Button, FontId::new(14.0, family.clone()));
    style.text_styles.insert(egui::TextStyle::Small, FontId::new(12.0, family.clone()));
    style.text_styles.insert(egui::TextStyle::Monospace, FontId::new(13.0, FontFamily::Monospace));
    ctx.set_global_style(std::sync::Arc::new(style));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_tokens_match_nsh_theme() {
        let d = colors(false);
        assert_eq!(d.bg, rgb(0x14, 0x14, 0x14));
        assert_eq!(d.panel, rgb(0x27, 0x27, 0x27));
        assert_eq!(d.accent, rgb(0x6c, 0xc4, 0xff));
        let l = colors(true);
        assert_eq!(l.bg, Color32::WHITE);
        assert_eq!(l.accent, rgb(0x00, 0x5f, 0xb8));
    }
}
