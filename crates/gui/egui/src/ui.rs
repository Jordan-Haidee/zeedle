use egui::{
    Align2, Color32, CornerRadius, FontId, Id, Painter, Pos2, Rect, Sense, Stroke, StrokeKind,
    Vec2, pos2, vec2,
};
use zeedle_core::library::SortField;

use crate::{
    editor::{Dialog, Kind},
    playback, theme,
};

/// How artwork fits its box, mirroring NSH's `objectFit` values.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CoverFit {
    /// Fill the box, keep aspect, crop overflow (NSH's default).
    Cover,
    /// Fit inside the box, keep aspect, empty bands allowed.
    Contain,
}

/// Center-crop UVs that make `tex_size` cover `rect` without stretching.
fn cover_uv(rect: Rect, tex_size: Vec2) -> Rect {
    if tex_size.x <= 0.0 || tex_size.y <= 0.0 || rect.height() <= 0.0 {
        return Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    }
    let tex_aspect = tex_size.x / tex_size.y;
    let box_aspect = rect.width() / rect.height();
    if tex_aspect > box_aspect {
        let keep = box_aspect / tex_aspect;
        Rect::from_min_max(
            pos2(f32::midpoint(0.0, 1.0 - keep), 0.0),
            pos2(f32::midpoint(1.0, keep), 1.0),
        )
    } else {
        let keep = tex_aspect / box_aspect;
        Rect::from_min_max(
            pos2(0.0, f32::midpoint(0.0, 1.0 - keep)),
            pos2(1.0, f32::midpoint(1.0, keep)),
        )
    }
}

const TITLE_H: f32 = 40.0;
const ROW_H: f32 = 30.0;
const PLAYER_H: f32 = 72.0;

fn corner(nw: u8, ne: u8, sw: u8, se: u8) -> CornerRadius {
    CornerRadius {
        nw,
        ne,
        sw,
        se,
    }
}

fn font(size: f32) -> FontId {
    theme::font_id(size)
}

/// Paint text with a faux-bold second pass at >=600, since egui text has no
/// weight axis and the platform faces NSH matches by weight are static.
fn txt(
    painter: &Painter,
    pos: Pos2,
    align: Align2,
    s: &str,
    size: f32,
    color: Color32,
    weight: u16,
) {
    painter.text(pos, align, s, font(size), color);
    if weight >= 600 {
        painter.text(pos + vec2(0.4, 0.0), align, s, font(size), color);
    }
}

fn text_width(painter: &Painter, s: &str, size: f32) -> f32 {
    painter.layout_no_wrap(s.to_owned(), font(size), Color32::WHITE).size().x
}

fn ellipsize(painter: &Painter, s: &str, size: f32, max_w: f32) -> String {
    use unicode_segmentation::UnicodeSegmentation;

    let clean: String = s
        .chars()
        .map(|c| {
            if c == '\n' || c == '\r' {
                ' '
            } else {
                c
            }
        })
        .collect();
    if max_w <= 0.0 || text_width(painter, &clean, size) <= max_w {
        return clean;
    }
    let ends: Vec<usize> = clean.grapheme_indices(true).map(|(i, _)| i).collect();
    let count = ends
        .partition_point(|&end| text_width(painter, &format!("{}…", &clean[..end]), size) <= max_w);
    count.checked_sub(1).map_or_else(String::new, |i| format!("{}…", &clean[..ends[i]]))
}

fn wrap_lines(painter: &Painter, s: &str, size: f32, max_w: f32, max_lines: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut current = String::new();
    for word in s.split_whitespace() {
        let candidate = if current.is_empty() {
            word.to_owned()
        } else {
            format!("{current} {word}")
        };
        if !current.is_empty() && text_width(painter, &candidate, size) > max_w {
            lines.push(std::mem::take(&mut current));
            if lines.len() >= max_lines {
                break;
            }
            word.clone_into(&mut current);
        } else {
            current = candidate;
        }
    }
    if lines.len() < max_lines && !current.is_empty() {
        lines.push(current);
    }
    if lines.len() == max_lines && max_lines > 0 {
        let last = lines.len() - 1;
        lines[last] = ellipsize(painter, &lines[last], size, max_w);
    }
    lines
}

/// Flatten Markdown links (`[text](url)`) to their link text, since the
/// About description renders as plain painter text here.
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
        if let Some(end) = after_link.find(')') {
            rest = &after_link[end + 1..];
        } else {
            out.push_str(&after[..close]);
            rest = after_link;
        }
    }
    out.push_str(rest);
    out
}

fn alpha(color: Color32, f: f32) -> Color32 {
    let a = (f32::from(color.a()) * f.clamp(0.0, 1.0)).round() as u8;
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), a)
}

fn wheel_delta(ctx: &egui::Context) -> f32 {
    ctx.input(|input| {
        let mut total = 0.0f32;
        for event in &input.events {
            if let egui::Event::MouseWheel {
                unit,
                delta,
                ..
            } = event
            {
                total += delta.y
                    * match unit {
                        egui::MouseWheelUnit::Line => 40.0,
                        egui::MouseWheelUnit::Point => 1.0,
                        egui::MouseWheelUnit::Page => 400.0,
                    };
            }
        }
        total
    })
}

fn hover_pos(ctx: &egui::Context) -> Option<Pos2> {
    ctx.input(|i| i.pointer.hover_pos())
}

fn fit_rect(rect: Rect, tex_size: Vec2) -> Rect {
    if tex_size.x <= 0.0 || tex_size.y <= 0.0 {
        return rect;
    }
    let scale = (rect.width() / tex_size.x).min(rect.height() / tex_size.y);
    let size = vec2(tex_size.x * scale, tex_size.y * scale);
    Rect::from_center_size(rect.center(), size)
}

impl super::Player {
    fn icon_texture(&mut self, ctx: &egui::Context, name: &'static str) -> Option<egui::TextureId> {
        self.icons.texture(ctx, name)
    }

    fn paint_icon(
        &mut self,
        ui: &egui::Ui,
        center: Pos2,
        size: f32,
        name: &'static str,
        tint: Color32,
    ) {
        let ctx = ui.ctx().clone();
        if let Some(id) = self.icon_texture(&ctx, name) {
            let rect = Rect::from_center_size(center, vec2(size, size));
            ui.painter().image(id, rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), tint);
        }
    }

    // Textures are single-entry caches: replacing the handle drops the old
    // GPU texture, so a long session browsing many covers stays flat.
    fn cached_texture(
        ctx: &egui::Context,
        key: &str,
        bytes: &[u8],
    ) -> Option<(egui::TextureHandle, Vec2)> {
        let image = crate::media::decode_image(bytes)?;
        let size = vec2(image.width() as f32, image.height() as f32);
        let handle = ctx.load_texture(key.to_owned(), image, egui::TextureOptions::LINEAR);
        Some((handle, size))
    }

    fn fallback_texture(&mut self, ctx: &egui::Context) -> Option<(egui::TextureId, Vec2)> {
        if self.fallback_tex.is_none() {
            self.fallback_tex = Self::cached_texture(ctx, "zeedle-cover", zeedle_assets::COVER_PNG);
        }
        self.fallback_tex.as_ref().map(|(handle, size)| (handle.id(), *size))
    }

    fn cover_texture(&mut self, ctx: &egui::Context) -> Option<(egui::TextureId, Vec2)> {
        if let Some(bytes) = self.details.cover.clone() {
            let key = format!("cover-{}-{}", std::sync::Arc::as_ptr(&bytes) as usize, bytes.len());
            // The Arc lives in `details` while its texture is used; a new
            // cover replaces it (and frees the old GPU texture).
            if self.cover_tex.as_ref().is_none_or(|(k, _, _)| k != &key) {
                self.cover_tex = Self::cached_texture(ctx, &key, &bytes).map(|(h, s)| (key, h, s));
            }
            return self.cover_tex.as_ref().map(|(_, handle, size)| (handle.id(), *size));
        }
        self.fallback_texture(ctx)
    }

    fn edit_cover_texture(
        &mut self,
        ctx: &egui::Context,
        bytes: &[u8],
    ) -> Option<(egui::TextureId, Vec2)> {
        let key = bytes.as_ptr() as usize + bytes.len() * 1_000_003;
        if self.edit_cover_tex.as_ref().is_none_or(|(k, _, _)| *k != key) {
            self.edit_cover_tex =
                Self::cached_texture(ctx, "edit-cover", bytes).map(|(h, s)| (key, h, s));
        }
        self.edit_cover_tex.as_ref().map(|(_, handle, size)| (handle.id(), *size))
    }

    fn paint_cover_at(
        ui: &egui::Ui,
        rect: Rect,
        tex: Option<(egui::TextureId, Vec2)>,
        fit: CoverFit,
        radius: u8,
    ) {
        let Some((id, size)) = tex else {
            return;
        };
        // NSH's Image defaults to objectFit "cover" (crop, never stretch);
        // only the lyrics artwork asks for "contain" explicitly.
        let (target, uv) = match fit {
            CoverFit::Contain => {
                (fit_rect(rect, size), Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)))
            }
            CoverFit::Cover => (rect, cover_uv(rect, size)),
        };
        egui::Image::new((id, size))
            .uv(uv)
            .corner_radius(CornerRadius::same(radius))
            .paint_at(ui, target);
    }

    fn blur_search(&mut self, ctx: &egui::Context) {
        if let Some(id) = self.search_edit_id {
            ctx.memory_mut(|memory| memory.surrender_focus(id));
        }
    }

    pub fn navigate_ctx(&mut self, ctx: &egui::Context, page: i32) {
        self.blur_search(ctx);
        self.navigate(page);
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        // Escape dismisses the row context menu (like the native popupmenu).
        if self.menu_request.is_some() && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.menu_request = None;
            return;
        }
        if self.dialog.is_some() || self.editing_focused {
            return;
        }
        let (page_key, action) = ctx.input(|input| {
            let page = if input.key_pressed(egui::Key::F1) {
                Some(0)
            } else if input.key_pressed(egui::Key::F2) {
                Some(1)
            } else if input.key_pressed(egui::Key::F3) {
                Some(2)
            } else if input.key_pressed(egui::Key::F4) {
                Some(3)
            } else if input.key_pressed(egui::Key::F5) {
                Some(4)
            } else {
                None
            };
            let action = (
                input.key_pressed(egui::Key::Space),
                input.key_pressed(egui::Key::ArrowLeft),
                input.key_pressed(egui::Key::ArrowRight),
                input.key_pressed(egui::Key::ArrowUp),
                input.key_pressed(egui::Key::ArrowDown),
            );
            (page, action)
        });
        let (space, left, right, up, down) = action;
        if space {
            self.toggle_play();
        }
        if left {
            self.seek_by(-15.0);
        }
        if right {
            self.seek_by(15.0);
        }
        if up {
            self.step(false);
        }
        if down {
            self.step(true);
        }
        if let Some(page) = page_key {
            self.navigate_ctx(ctx, page);
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.now_t = ctx.input(|i| i.time);
        let screen = ui.max_rect();
        self.viewport_height = screen.height();
        let maximized = ctx.input(|i| i.viewport().maximized == Some(true));
        let radius: u8 = if maximized {
            0
        } else {
            10
        };
        let c = theme::colors(self.config.light_ui);

        self.handle_shortcuts(&ctx);
        self.editing_focused = false;

        let painter = ui.painter().clone();
        painter.rect_filled(screen, CornerRadius::same(radius), c.panel);
        // The 1px root border sits under the chrome (NSH's root view border):
        // hover washes such as the red close button paint over it. Square
        // (maximized) windows have no border, like the other frontends.
        if radius > 0 {
            painter.rect_stroke(
                screen.shrink(0.5),
                CornerRadius::same(radius),
                Stroke::new(1.0, c.border),
                StrokeKind::Inside,
            );
        }

        self.title_bar(ui, screen, c, radius, maximized);

        let (sidebar_w, label_alpha) = self.sidebar_state();
        let sidebar_rect = Rect::from_min_max(
            pos2(screen.left(), TITLE_H),
            pos2(screen.left() + sidebar_w, screen.bottom()),
        );
        self.sidebar(ui, sidebar_rect, c, label_alpha);

        let content =
            Rect::from_min_max(pos2(screen.left() + sidebar_w, TITLE_H), screen.right_bottom());
        painter.rect_filled(content, corner(radius, 0, 0, radius), c.bg);
        self.page(ui, content, c, radius);
        if self.config.show_spectrum {
            self.spectrum(ui, content, c);
        }

        self.error_toast(ui, screen, c);
        self.dialogs(ui, screen, c);
        let _ = painter;
    }

    fn request_close(&mut self, ctx: &egui::Context) {
        if self.config.close_to_tray && self.tray.is_some() {
            self.hidden = true;
            zeedle_core::audio::set_spectrum_enabled(false);
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
        } else {
            self.save_config();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn title_bar(
        &mut self,
        ui: &mut egui::Ui,
        screen: Rect,
        c: theme::Colors,
        radius: u8,
        maximized: bool,
    ) {
        let ctx = ui.ctx().clone();
        let painter = ui.painter().clone();
        let bar = Rect::from_min_max(screen.left_top(), pos2(screen.right(), TITLE_H));
        let close_w = 42.0;
        let close_rect =
            Rect::from_min_max(pos2(screen.right() - close_w, 0.0), pos2(screen.right(), TITLE_H));
        let max_rect = Rect::from_min_max(
            pos2(close_rect.left() - close_w, 0.0),
            pos2(close_rect.left(), TITLE_H),
        );
        let min_rect = Rect::from_min_max(
            pos2(max_rect.left() - close_w, 0.0),
            pos2(max_rect.left(), TITLE_H),
        );
        let divider_x = min_rect.left() - 1.0;
        let theme_rect =
            Rect::from_min_max(pos2(divider_x - close_w, 0.0), pos2(divider_x, TITLE_H));
        let drag_rect = Rect::from_min_max(bar.left_top(), pos2(theme_rect.left(), TITLE_H));

        let drag = ui.interact(drag_rect, Id::unique("title-drag"), Sense::CLICK | Sense::DRAG);
        if drag.drag_started() {
            ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
        }
        if drag.double_clicked() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
        }

        // Brand: shared cover at 18px, then the semibold product name.
        let cover = self.fallback_texture(&ctx);
        Self::paint_cover_at(
            ui,
            Rect::from_center_size(pos2(screen.left() + 19.0, TITLE_H / 2.0), vec2(18.0, 18.0)),
            cover,
            CoverFit::Cover,
            4,
        );
        txt(
            &painter,
            pos2(screen.left() + 34.0, TITLE_H / 2.0),
            Align2::LEFT_CENTER,
            "Zeedle egui",
            13.0,
            c.fg,
            600,
        );

        // Theme toggle (disabled while following the system appearance).
        let follow = self.config.follow_system_theme;
        let resp = ui.interact(theme_rect, Id::unique("title-theme"), Sense::CLICK);
        if resp.hovered() && !follow {
            painter.rect_filled(theme_rect, CornerRadius::ZERO, c.raised);
        }
        let icon_tint = if follow {
            alpha(c.muted, 0.4)
        } else {
            c.muted
        };
        self.paint_icon(
            ui,
            theme_rect.center(),
            18.0,
            if self.config.light_ui {
                "sun"
            } else {
                "moon"
            },
            icon_tint,
        );
        if resp.clicked() && !follow {
            self.config.follow_system_theme = false;
            self.config.light_ui = !self.config.light_ui;
        }

        // Divider, then the window controls (Windows/Linux custom chrome).
        painter.rect_filled(
            Rect::from_center_size(pos2(divider_x + 0.0, TITLE_H / 2.0), vec2(1.0, 16.0)),
            CornerRadius::ZERO,
            alpha(c.divider, 1.0),
        );
        let min_resp = ui.interact(min_rect, Id::unique("title-min"), Sense::CLICK);
        let max_resp = ui.interact(max_rect, Id::unique("title-max"), Sense::CLICK);
        let close_resp = ui.interact(close_rect, Id::unique("title-close"), Sense::CLICK);
        if min_resp.hovered() {
            painter.rect_filled(min_rect, CornerRadius::ZERO, c.raised);
        }
        if max_resp.hovered() {
            painter.rect_filled(max_rect, CornerRadius::ZERO, c.raised);
        }
        if close_resp.hovered() {
            painter.rect_filled(
                close_rect,
                corner(0, radius, 0, 0),
                Color32::from_rgb(0xe8, 0x11, 0x23),
            );
        }
        let fg_or = |hovered: bool| {
            if hovered {
                c.fg
            } else {
                c.muted
            }
        };
        self.paint_icon(ui, min_rect.center(), 18.0, "minus", fg_or(min_resp.hovered()));
        self.paint_icon(ui, max_rect.center(), 12.0, "square", fg_or(max_resp.hovered()));
        let close_tint = if close_resp.hovered() {
            Color32::WHITE
        } else {
            c.muted
        };
        self.paint_icon(ui, close_rect.center(), 14.0, "x", close_tint);
        if min_resp.clicked() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
        }
        if max_resp.clicked() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
        }
        if close_resp.clicked() {
            self.request_close(&ctx);
        }
    }

    fn sidebar(&mut self, ui: &mut egui::Ui, rect: Rect, c: theme::Colors, label_alpha: f32) {
        let ctx = ui.ctx().clone();
        let inner_x = rect.left() + 6.0;
        let inner_w = (rect.width() - 12.0).max(0.0);
        let expanded = self.config.sidebar_expanded;

        let item = |player: &mut Self,
                    ui: &mut egui::Ui,
                    y: f32,
                    icon: &'static str,
                    label: &'static str,
                    page: i32,
                    is_toggle: bool| {
            let painter = ui.painter().clone();
            let row = Rect::from_min_size(
                pos2(inner_x, y),
                vec2(
                    inner_w,
                    if is_toggle {
                        36.0
                    } else {
                        38.0
                    },
                ),
            );
            let resp = ui.interact(row, Id::unique(("side", page, is_toggle)), Sense::CLICK);
            let selected = page >= 0 && player.config.current_page == page;
            if selected || resp.hovered() {
                painter.rect_filled(row, CornerRadius::same(8), c.raised);
            }
            if selected {
                painter.rect_filled(
                    Rect::from_min_size(pos2(inner_x + 3.0, y + 11.0), vec2(3.0, 16.0)),
                    CornerRadius::same(2),
                    c.accent,
                );
            }
            let tint = if selected {
                c.accent
            } else {
                c.muted
            };
            player.paint_icon(
                ui,
                pos2(inner_x + 14.0 + 10.0, y + row.height() / 2.0),
                18.0,
                icon,
                tint,
            );
            if label_alpha > 0.001 && !label.is_empty() {
                let color = alpha(
                    if selected {
                        c.fg
                    } else {
                        c.muted
                    },
                    label_alpha,
                );
                txt(
                    &painter,
                    pos2(inner_x + 14.0 + 20.0 + 10.0, y + row.height() / 2.0),
                    Align2::LEFT_CENTER,
                    label,
                    14.0,
                    color,
                    if selected {
                        600
                    } else {
                        400
                    },
                );
            }
            if resp.clicked() {
                if is_toggle {
                    player.toggle_expand();
                } else {
                    player.navigate_ctx(&ctx, page);
                }
            }
        };

        // Toggle row (36px), 10px margin, 5px spacer, then nav rows (38px, 5px apart).
        item(
            self,
            ui,
            rect.top() + 9.0,
            if expanded {
                "panel-left-close"
            } else {
                "panel-left-open"
            },
            "",
            -1,
            true,
        );
        let nav_y = rect.top() + 9.0 + 36.0 + 10.0 + 5.0;
        item(self, ui, nav_y, "list-music", self.tr("Gallery"), 0, false);
        item(self, ui, nav_y + 43.0, "search", self.tr("Search"), 1, false);
        item(self, ui, nav_y + 86.0, "captions", self.tr("Lyrics"), 2, false);
        let about_y = rect.bottom() - 10.0 - 38.0;
        let settings_y = about_y - 5.0 - 38.0;
        let divider_y = settings_y - 8.0 - 1.0;
        ui.painter().rect_filled(
            Rect::from_min_size(
                pos2(inner_x + 1.0, divider_y),
                vec2((inner_w - 2.0).max(0.0), 1.0),
            ),
            CornerRadius::ZERO,
            c.border,
        );
        item(self, ui, settings_y, "settings", self.tr("Settings"), 3, false);
        item(self, ui, about_y, "circle-help", self.tr("About"), 4, false);
    }

    fn page(&mut self, ui: &mut egui::Ui, rect: Rect, c: theme::Colors, radius: u8) {
        match self.config.current_page {
            1 => self.search_page(ui, rect, c),
            2 => self.lyrics_page(ui, rect, c),
            3 => self.settings_page(ui, rect, c),
            4 => self.about_page(ui, rect, c),
            _ => self.gallery_page(ui, rect, c, radius),
        }
    }

    fn empty_state(
        &mut self,
        ui: &egui::Ui,
        rect: Rect,
        c: theme::Colors,
        loading: bool,
        search: bool,
        message: Option<String>,
    ) {
        let painter = ui.painter();
        let now_seconds = ui.ctx().input(|i| i.time);
        let (icon, size, main, sub): (&'static str, f32, String, Option<String>) = if loading {
            let pulse = 30.0 + 4.0 * ((now_seconds as f32) * std::f32::consts::PI / 0.6).sin();
            ("list-music", pulse, self.tr("Reading your music library…").to_owned(), None)
        } else if search {
            (
                "search",
                44.0,
                message.unwrap_or_else(|| self.tr("Type to search your music").to_owned()),
                None,
            )
        } else {
            (
                "search",
                24.0,
                self.tr("No songs found in this folder").to_owned(),
                Some(self.tr("Choose a folder with MP3, FLAC, WAV or OGG files").to_owned()),
            )
        };
        let main_h = 19.0;
        let sub_h = 18.0;
        let total = size
            + 8.0
            + main_h
            + if sub.is_some() {
                8.0 + sub_h
            } else {
                0.0
            };
        let mut y = rect.center().y - total / 2.0;
        self.paint_icon(ui, pos2(rect.center().x, y + size / 2.0), size, icon, c.faint);
        y += size + 8.0;
        txt(
            painter,
            pos2(rect.center().x, y + main_h / 2.0),
            Align2::CENTER_CENTER,
            &main,
            if search {
                14.0
            } else {
                13.0
            },
            c.faint,
            400,
        );
        if let Some(sub) = sub {
            y += main_h + 8.0;
            txt(
                painter,
                pos2(rect.center().x, y + sub_h / 2.0),
                Align2::CENTER_CENTER,
                &sub,
                12.0,
                c.faint,
                400,
            );
        }
    }

    fn song_rows(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        indices: &[usize],
        c: theme::Colors,
        search: bool,
        offset: &mut f32,
    ) {
        let ctx = ui.ctx().clone();
        let painter = ui.painter().clone();
        let content_h = indices.len() as f32 * ROW_H;
        let max_offset = (content_h - rect.height()).max(0.0);
        if hover_pos(&ctx).is_some_and(|p| rect.contains(p)) {
            *offset = (*offset - wheel_delta(&ctx)).clamp(0.0, max_offset);
        } else {
            *offset = offset.clamp(0.0, max_offset);
        }
        let first = (*offset / ROW_H).floor() as usize;
        let last = (((*offset + rect.height()) / ROW_H).ceil() as usize).min(indices.len());
        let clipped = painter.with_clip_rect(rect);
        let col_w = rect.width() * 0.33;
        for (pos, &queue_i) in indices.iter().enumerate().take(last).skip(first) {
            let song = &self.tracks[queue_i];
            let y = rect.top() + pos as f32 * ROW_H - *offset;
            let row = Rect::from_min_size(pos2(rect.left(), y), vec2(rect.width(), ROW_H));
            let resp = ui.interact(row, Id::unique(("song", search, queue_i)), Sense::CLICK);
            let playing = self.current == Some(queue_i);
            let bg = if playing {
                Some(c.raised)
            } else if resp.hovered() {
                Some(c.song_hover)
            } else {
                None
            };
            if let Some(fill) = bg {
                clipped.rect_filled(row, CornerRadius::ZERO, fill);
            }
            let fg = if playing {
                c.accent
            } else {
                c.fg
            };
            let values = [&song.song_name, &song.singer, &song.duration];
            for (col, value) in values.iter().enumerate() {
                let tx = rect.left() + col as f32 * col_w + 0.40 * col_w;
                let avail = col_w * 0.60 - 12.0;
                let shown = ellipsize(&painter, value, 14.0, avail.max(0.0));
                txt(
                    &clipped,
                    pos2(tx, y + ROW_H / 2.0),
                    Align2::LEFT_CENTER,
                    &shown,
                    14.0,
                    fg,
                    if playing && col == 0 {
                        600
                    } else {
                        400
                    },
                );
            }
            if resp.double_clicked() {
                self.play_row(queue_i);
            }
            if resp.secondary_clicked() {
                self.menu_request = Some(queue_i);
                self.menu_pos = resp.interact_pointer_pos().or_else(|| hover_pos(&ctx));
            }
        }
        // Thin overlay scrollbar thumb (4px, no track), like NSH's List.
        if content_h > rect.height() && rect.height() > 0.0 {
            let thumb_h = (rect.height() * rect.height() / content_h).max(20.0);
            let thumb_y = rect.top() + (*offset / content_h) * rect.height();
            let thumb = Rect::from_min_size(pos2(rect.right() - 4.0, thumb_y), vec2(4.0, thumb_h));
            let drag = ui.interact(
                thumb.expand(2.0),
                Id::unique(("scrollthumb", search, rect.left() as i32)),
                Sense::DRAG,
            );
            if drag.dragged() {
                let dy = drag.drag_delta().y;
                *offset = (*offset + dy * content_h / rect.height()).clamp(0.0, max_offset);
            }
            clipped.rect_filled(thumb, CornerRadius::same(2), alpha(c.fg, 0.38));
        }
    }

    fn gallery_page(&mut self, ui: &mut egui::Ui, rect: Rect, c: theme::Colors, radius: u8) {
        let ctx = ui.ctx().clone();
        let painter = ui.painter().clone();
        let header = Rect::from_min_size(rect.left_top(), vec2(rect.width(), ROW_H));
        let col_w = rect.width() * 0.33;
        let columns: [(&'static str, &'static str, SortField); 3] = [
            ("Title", "BySongName", SortField::Title),
            ("Artist", "BySinger", SortField::Artist),
            ("Duration", "ByDuration", SortField::Duration),
        ];
        for (col, (label_key, key, _field)) in columns.iter().enumerate() {
            let cell = Rect::from_min_size(
                pos2(rect.left() + col as f32 * col_w, rect.top()),
                vec2(col_w, ROW_H),
            );
            let resp = ui.interact(cell, Id::unique(("sort", col)), Sense::CLICK);
            if resp.hovered() && !self.loading {
                let mut fill_radius = CornerRadius::ZERO;
                if col == 0 {
                    fill_radius.nw = radius;
                }
                painter.rect_filled(cell, fill_radius, c.raised);
            }
            let label = self.tr(label_key);
            let tx = cell.left() + 0.40 * col_w;
            txt(
                &painter,
                pos2(tx, rect.top() + ROW_H / 2.0),
                Align2::LEFT_CENTER,
                label,
                14.0,
                c.faint,
                400,
            );
            if self.config.sort_key == *key {
                let w = text_width(&painter, label, 14.0);
                let icon = if self.config.sort_ascending {
                    "arrow-up"
                } else {
                    "arrow-down"
                };
                self.paint_icon(
                    ui,
                    pos2(tx + w + 5.0 + 6.0, rect.top() + ROW_H / 2.0),
                    12.0,
                    icon,
                    c.faint,
                );
            }
            if resp.clicked() && !self.loading {
                if self.config.sort_key == *key {
                    self.config.sort_ascending = !self.config.sort_ascending;
                } else {
                    (*key).clone_into(&mut self.config.sort_key);
                    self.config.sort_ascending = true;
                }
                self.recompute_displayed();
            }
        }
        let _ = header;
        let list_rect = Rect::from_min_max(
            pos2(rect.left(), rect.top() + ROW_H),
            pos2(rect.right(), rect.bottom() - PLAYER_H),
        );
        if self.tracks.is_empty() {
            self.empty_state(ui, list_rect, c, self.loading, false, None);
        } else {
            let indices = self.displayed.clone();
            let mut offset = self.gallery_offset;
            self.song_rows(ui, list_rect, &indices, c, false, &mut offset);
            self.gallery_offset = offset;
        }
        self.player_panel(
            ui,
            Rect::from_min_max(pos2(rect.left(), rect.bottom() - PLAYER_H), rect.right_bottom()),
            c,
        );
        let _ = ctx;
    }

    fn search_page(&mut self, ui: &mut egui::Ui, rect: Rect, c: theme::Colors) {
        let ctx = ui.ctx().clone();
        let painter = ui.painter().clone();
        // Blank-area press (below the 40px header) surrenders search focus.
        let blank = Rect::from_min_max(pos2(rect.left(), rect.top() + 40.0), rect.right_bottom());
        let blank_resp = ui.interact(blank, Id::unique("search-blank"), Sense::CLICK);
        if blank_resp.clicked() && self.editing_focused {
            self.blur_search(&ctx);
        }
        let wrap_x = rect.left() + 12.0 + 3.0;
        let wrap_right = rect.right() - 12.0 - 2.0;
        let input_rect =
            Rect::from_min_size(pos2(wrap_x, rect.top() + 8.0), vec2(wrap_right - wrap_x, 24.0));
        let mut query = self.query.clone();
        let resp = ui.put(
            input_rect,
            egui::TextEdit::singleline(&mut query)
                .hint_text(
                    egui::RichText::new(self.tr("Search songs or artists..."))
                        .color(c.faint)
                        .font(font(13.0)),
                )
                .font(font(13.0))
                .text_color(c.fg)
                .frame(egui::Frame::NONE)
                .clip_text(false),
        );
        self.search_edit_id = Some(resp.id);
        if resp.has_focus() {
            self.editing_focused = true;
        }
        if query != self.query {
            self.query = query;
            self.search_offset = 0.0;
            self.recompute_search();
        }
        // 2px primary underline under the input row.
        painter.rect_filled(
            Rect::from_min_size(pos2(wrap_x, rect.top() + 38.0), vec2(wrap_right - wrap_x, 2.0)),
            CornerRadius::ZERO,
            c.accent,
        );
        if !self.query.is_empty() {
            let clear_rect = Rect::from_center_size(
                pos2(wrap_right - 10.0, rect.top() + 20.0),
                vec2(20.0, 20.0),
            );
            if ui.interact(clear_rect, Id::unique("search-clear"), Sense::CLICK).clicked() {
                self.query.clear();
                self.recompute_search();
            }
            self.paint_icon(ui, clear_rect.center(), 14.0, "x", c.faint);
        }
        let body = Rect::from_min_max(pos2(rect.left(), rect.top() + 40.0), rect.right_bottom());
        if self.query.trim().is_empty() {
            self.empty_state(ui, body, c, false, true, None);
        } else if self.search_results.is_empty() {
            if self.loading {
                self.empty_state(ui, body, c, true, true, None);
            } else {
                let label = self.tr("{count} results found").replace("{count}", "0");
                self.empty_state(ui, body, c, false, true, Some(label));
            }
        } else {
            let count_text = if self.search_results.len() == 1 {
                self.tr("1 result found").to_owned()
            } else {
                self.tr("{count} results found")
                    .replace("{count}", &self.search_results.len().to_string())
            };
            txt(
                &painter,
                pos2(rect.left() + 12.0, rect.top() + 40.0 + 13.0),
                Align2::LEFT_CENTER,
                &count_text,
                12.0,
                c.faint,
                400,
            );
            let list_rect = Rect::from_min_max(
                pos2(rect.left(), rect.top() + 40.0 + 26.0),
                rect.right_bottom(),
            );
            let indices = self.search_results.clone();
            let mut offset = self.search_offset;
            self.song_rows(ui, list_rect, &indices, c, true, &mut offset);
            self.search_offset = offset;
        }
    }

    fn lyrics_page(&mut self, ui: &mut egui::Ui, rect: Rect, c: theme::Colors) {
        let ctx = ui.ctx().clone();
        let painter = ui.painter().clone();
        let has_lines = !self.details.lines.is_empty();
        let art_w = if has_lines {
            rect.width() * 0.30
        } else {
            rect.width()
        };
        let art_col = Rect::from_min_size(rect.left_top(), vec2(art_w, rect.height()));
        // Double-clicking the artwork background returns to the gallery.
        let bg_resp = ui.interact(art_col, Id::unique("lyrics-bg"), Sense::CLICK);
        if bg_resp.double_clicked() {
            self.navigate_ctx(&ctx, 0);
        }
        let group_h = 188.0 + 4.0 + 25.0 + 25.0;
        let group_top = rect.top() + ((rect.height() - group_h) / 2.0).max(0.0);
        let art_rect = Rect::from_min_size(
            pos2(rect.left() + (art_w - 188.0) / 2.0, group_top),
            vec2(188.0, 188.0),
        );
        // Soft shadow: translucent expanded rounded rects under the art.
        for i in (1..=4u8).rev() {
            let expanded = art_rect.expand(f32::from(i) * 2.0);
            painter.rect_filled(expanded, CornerRadius::same(8 + i * 2), alpha(c.shadow, 0.25));
        }
        let tex = self.cover_texture(&ctx);
        Self::paint_cover_at(ui, art_rect, tex, CoverFit::Contain, 8);
        let (title, artist) = match self.current {
            Some(i) => (self.tracks[i].song_name.clone(), self.tracks[i].singer.clone()),
            None => (self.tr("No song").to_owned(), self.tr("Unknown").to_owned()),
        };
        let inner_w = (art_w - 32.0).max(0.0);
        let cap_x = rect.left() + 16.0;
        let artist_text =
            ellipsize(&painter, &format!("{} {}", self.tr("Artist:"), artist), 14.0, inner_w);
        txt(
            &painter,
            pos2(cap_x + inner_w / 2.0, group_top + 188.0 + 4.0 + 12.5),
            Align2::CENTER_CENTER,
            &artist_text,
            14.0,
            c.fg,
            400,
        );
        let title_text =
            ellipsize(&painter, &format!("{} {}", self.tr("Title:"), title), 14.0, inner_w);
        txt(
            &painter,
            pos2(cap_x + inner_w / 2.0, group_top + 188.0 + 4.0 + 25.0 + 12.5),
            Align2::CENTER_CENTER,
            &title_text,
            14.0,
            c.fg,
            400,
        );

        if has_lines {
            let list_rect =
                Rect::from_min_max(pos2(rect.left() + art_w, rect.top()), rect.right_bottom());
            let content_h = 4.0 + self.details.lines.len() as f32 * 40.0 + 12.0;
            let max_offset = (content_h - list_rect.height()).max(0.0);
            if hover_pos(&ctx).is_some_and(|p| list_rect.contains(p)) {
                self.lyrics_offset =
                    (self.lyrics_offset - wheel_delta(&ctx)).clamp(0.0, max_offset);
                self.observe_lyrics_scroll(self.lyrics_offset);
            }
            let active = self.active_lyric();
            let first = ((self.lyrics_offset - 4.0) / 40.0).floor().max(0.0) as usize;
            let last = (((self.lyrics_offset + list_rect.height() - 4.0) / 40.0).ceil() as usize)
                .min(self.details.lines.len());
            let clipped = painter.with_clip_rect(list_rect);
            for i in first..last {
                let (time, line) = &self.details.lines[i];
                let y = list_rect.top() + 4.0 + i as f32 * 40.0 - self.lyrics_offset;
                let row = Rect::from_min_size(
                    pos2(list_rect.left() + 12.0, y),
                    vec2((list_rect.width() - 24.0).max(0.0), 40.0),
                );
                let resp = ui.interact(row, Id::unique(("lyric", i)), Sense::CLICK);
                if resp.hovered() {
                    clipped.rect_filled(row, CornerRadius::same(5), c.song_hover);
                }
                let is_active = active == i as i32;
                let shown = ellipsize(
                    &painter,
                    line,
                    if is_active {
                        20.0
                    } else {
                        17.0
                    },
                    row.width() - 16.0,
                );
                txt(
                    &clipped,
                    pos2(row.center().x, y + 20.0),
                    Align2::CENTER_CENTER,
                    &shown,
                    if is_active {
                        20.0
                    } else {
                        17.0
                    },
                    if is_active {
                        c.accent
                    } else {
                        c.fg
                    },
                    if is_active {
                        600
                    } else {
                        400
                    },
                );
                if resp.clicked() {
                    self.seek_to(*time);
                }
            }
            // Scrollbar thumb (4px overlay, right edge of the list), draggable
            // like NSH's List scrollbar; a drag counts as manual scrolling.
            if content_h > list_rect.height() && list_rect.height() > 0.0 {
                let thumb_h = (list_rect.height() * list_rect.height() / content_h).max(20.0);
                let thumb_y =
                    list_rect.top() + (self.lyrics_offset / content_h) * list_rect.height();
                let thumb =
                    Rect::from_min_size(pos2(list_rect.right() - 4.0, thumb_y), vec2(4.0, thumb_h));
                let drag = ui.interact(thumb.expand(2.0), Id::unique("lyrics-thumb"), Sense::DRAG);
                if drag.dragged() {
                    self.lyrics_manual_until = self.now_t + 5.0;
                    self.last_auto_lyric = -1;
                    self.lyrics_offset = (self.lyrics_offset
                        + drag.drag_delta().y * content_h / list_rect.height())
                    .clamp(0.0, max_offset);
                    self.observe_lyrics_scroll(self.lyrics_offset);
                }
                clipped.rect_filled(thumb, CornerRadius::same(2), alpha(c.fg, 0.38));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn checkbox_row(
        &mut self,
        ui: &egui::Ui,
        x: f32,
        y: f32,
        label: &str,
        checked: bool,
        c: theme::Colors,
        id: &str,
    ) -> bool {
        let painter = ui.painter();
        let row = Rect::from_min_size(
            pos2(x, y),
            vec2(18.0 + 10.0 + text_width(painter, label, 14.0) + 8.0, 18.0),
        );
        let resp = ui.interact(row, Id::unique(id), Sense::CLICK);
        let box_rect = Rect::from_min_size(pos2(x, y), vec2(18.0, 18.0));
        if checked {
            painter.rect_filled(box_rect, CornerRadius::same(3), c.accent);
        } else {
            painter.rect_stroke(
                box_rect.shrink(0.5),
                CornerRadius::same(3),
                Stroke::new(1.0, c.checkbox_border),
                StrokeKind::Inside,
            );
        }
        if checked {
            self.paint_icon(ui, box_rect.center(), 15.0, "check", c.accent_fg);
        }
        txt(painter, pos2(x + 18.0 + 10.0, y + 9.0), Align2::LEFT_CENTER, label, 14.0, c.fg, 400);
        resp.clicked()
    }

    fn settings_page(&mut self, ui: &mut egui::Ui, rect: Rect, c: theme::Colors) {
        let ctx = ui.ctx().clone();
        let painter = ui.painter().clone();
        // Card heights from NSH's class gaps (10px steps, 16px padding).
        let card_wrap =
            |painter: &Painter, x: f32, y: f32, w: f32, h: f32, c: theme::Colors, title: &str| {
                let card = Rect::from_min_size(pos2(x, y), vec2(w, h));
                painter.rect_filled(card, CornerRadius::same(8), c.panel);
                painter.rect_stroke(
                    card.shrink(0.5),
                    CornerRadius::same(8),
                    Stroke::new(1.0, c.border),
                    StrokeKind::Inside,
                );
                txt(
                    painter,
                    pos2(x + 16.0, y + 16.0 + 8.0),
                    Align2::LEFT_CENTER,
                    title,
                    12.0,
                    c.faint,
                    600,
                );
                painter.rect_filled(
                    Rect::from_min_size(
                        pos2(x + 16.0, y + 16.0 + 16.0 + 10.0),
                        vec2(w - 32.0, 1.0),
                    ),
                    CornerRadius::ZERO,
                    c.divider,
                );
            };
        let content_w = (rect.width() - 48.0).max(0.0);
        let card_h = [153.0f32, 87.0, 147.0];
        let total_h = 24.0 + card_h.iter().sum::<f32>() + 40.0 + 24.0;
        let max_offset = (total_h - rect.height()).max(0.0);
        if hover_pos(&ctx).is_some_and(|p| rect.contains(p)) {
            self.settings_offset =
                (self.settings_offset - wheel_delta(&ctx)).clamp(0.0, max_offset);
        } else {
            self.settings_offset = self.settings_offset.clamp(0.0, max_offset);
        }
        let clipped = painter.with_clip_rect(rect);
        let mut y = rect.top() + 24.0 - self.settings_offset;
        let x = rect.left() + 24.0;

        // Playback card.
        card_wrap(&clipped, x, y, content_w, card_h[0], c, self.tr("Playback"));
        let inner_w = content_w - 32.0;
        let mut cy = y + 16.0 + 16.0 + 10.0 + 1.0 + 10.0;
        txt(
            &clipped,
            pos2(x + 16.0, cy + 9.0),
            Align2::LEFT_CENTER,
            self.tr("Music directory"),
            13.0,
            c.muted,
            400,
        );
        cy += 18.0 + 6.0;
        let browse_label = self.tr("Browse…");
        let browse_w = text_width(&painter, browse_label, 14.0) + 24.0;
        let path_rect =
            Rect::from_min_size(pos2(x + 16.0, cy), vec2(inner_w - browse_w - 8.0, 32.0));
        painter.rect_filled(path_rect, CornerRadius::same(4), c.raised);
        clipped.rect_stroke(
            path_rect.shrink(0.5),
            CornerRadius::same(4),
            Stroke::new(1.0, c.input_border),
            StrokeKind::Inside,
        );
        let dir_text = ellipsize(
            &painter,
            &self.config.song_dir.to_string_lossy(),
            13.0,
            (path_rect.width() - 24.0).max(0.0),
        );
        txt(
            &clipped,
            pos2(path_rect.left() + 12.0, cy + 16.0),
            Align2::LEFT_CENTER,
            &dir_text,
            13.0,
            c.muted,
            400,
        );
        let browse_rect =
            Rect::from_min_size(pos2(path_rect.right() + 8.0, cy), vec2(browse_w, 32.0));
        let browse_resp = ui.interact(browse_rect, Id::unique("browse"), Sense::CLICK);
        let browse_fill = if browse_resp.hovered() && ctx.input(|i| i.pointer.primary_down()) {
            c.press
        } else if browse_resp.hovered() {
            c.raised
        } else {
            c.button_bg
        };
        clipped.rect_filled(browse_rect, CornerRadius::same(4), browse_fill);
        clipped.rect_stroke(
            browse_rect.shrink(0.5),
            CornerRadius::same(4),
            Stroke::new(1.0, c.input_border),
            StrokeKind::Inside,
        );
        txt(&clipped, browse_rect.center(), Align2::CENTER_CENTER, browse_label, 14.0, c.fg, 500);
        if browse_resp.clicked()
            && let Some(path) =
                rfd::FileDialog::new().set_title(self.tr("Music directory")).pick_folder()
        {
            self.refresh_songs(path);
        }
        cy += 32.0 + 10.0;
        if self.checkbox_row(
            ui,
            x + 16.0,
            cy,
            self.tr("Spectrum display"),
            self.config.show_spectrum,
            c,
            "check-spectrum",
        ) {
            self.config.show_spectrum = !self.config.show_spectrum;
            zeedle_core::audio::set_spectrum_enabled(self.config.show_spectrum && !self.hidden);
        }
        y += card_h[0] + 20.0;

        // Window card.
        card_wrap(&clipped, x, y, content_w, card_h[1], c, self.tr("Window"));
        cy = y + 16.0 + 16.0 + 10.0 + 1.0 + 10.0;
        if self.checkbox_row(
            ui,
            x + 16.0,
            cy,
            self.tr("Keep in system tray when closing"),
            self.config.close_to_tray,
            c,
            "check-tray",
        ) {
            self.config.close_to_tray = !self.config.close_to_tray;
        }
        y += card_h[1] + 20.0;

        // Appearance card.
        card_wrap(&clipped, x, y, content_w, card_h[2], c, self.tr("Appearance"));
        cy = y + 16.0 + 16.0 + 10.0 + 1.0 + 10.0;
        if self.checkbox_row(
            ui,
            x + 16.0,
            cy,
            self.tr("Follow system theme"),
            self.config.follow_system_theme,
            c,
            "check-follow",
        ) {
            self.config.follow_system_theme = !self.config.follow_system_theme;
            if self.config.follow_system_theme {
                self.config.light_ui = super::system_light();
            }
        }
        cy += 18.0 + 10.0;
        txt(
            &clipped,
            pos2(x + 16.0, cy + 9.0),
            Align2::LEFT_CENTER,
            self.tr("Language"),
            13.0,
            c.muted,
            400,
        );
        cy += 18.0 + 6.0;
        let languages: [(&'static str, &'static str); 6] = [
            ("en", "English"),
            ("zh", "中文"),
            ("es", "Español"),
            ("fr", "Français"),
            ("de", "Deutsch"),
            ("ru", "Русский"),
        ];
        let gap = 8.0;
        let btn_w = (inner_w - gap * 5.0) / 6.0;
        for (i, (code, label)) in languages.iter().enumerate() {
            let bx = x + 16.0 + i as f32 * (btn_w + gap);
            let btn = Rect::from_min_size(pos2(bx, cy), vec2(btn_w, 26.0));
            let resp = ui.interact(btn, Id::unique(("lang", code)), Sense::CLICK);
            let selected = self.language() == *code;
            let fill = if selected {
                c.accent
            } else {
                c.raised
            };
            clipped.rect_filled(btn, CornerRadius::same(4), fill);
            clipped.rect_stroke(
                btn.shrink(0.5),
                CornerRadius::same(4),
                Stroke::new(
                    1.0,
                    if selected {
                        c.accent
                    } else {
                        c.input_border
                    },
                ),
                StrokeKind::Inside,
            );
            let shown = ellipsize(&painter, label, 14.0, (btn_w - 8.0).max(0.0));
            txt(
                &clipped,
                btn.center(),
                Align2::CENTER_CENTER,
                &shown,
                14.0,
                if selected {
                    c.accent_fg
                } else {
                    c.fg
                },
                400,
            );
            if resp.clicked() {
                (*code).clone_into(&mut self.config.lang);
                if self.tray.is_some() {
                    self.tray = None;
                    self.tray_initialized = false;
                }
            }
        }
        // Thin scrollbar thumb on the settings pane (draggable).
        if total_h > rect.height() && rect.height() > 0.0 {
            let thumb_h = (rect.height() * rect.height() / total_h).max(20.0);
            let thumb_y = rect.top() + (self.settings_offset / total_h) * rect.height();
            let thumb = Rect::from_min_size(pos2(rect.right() - 4.0, thumb_y), vec2(4.0, thumb_h));
            let drag = ui.interact(thumb.expand(2.0), Id::unique("settings-thumb"), Sense::DRAG);
            if drag.dragged() {
                self.settings_offset = (self.settings_offset
                    + drag.drag_delta().y * total_h / rect.height())
                .clamp(0.0, max_offset);
            }
            clipped.rect_filled(thumb, CornerRadius::same(2), alpha(c.fg, 0.38));
        }
        let _ = y;
    }

    fn link(
        &mut self,
        ui: &mut egui::Ui,
        center: Pos2,
        label: &str,
        url: &'static str,
        c: theme::Colors,
    ) {
        let painter = ui.painter();
        let w = text_width(painter, label, 14.0);
        let rect = Rect::from_center_size(center, vec2(w + 4.0, 20.0));
        let resp = ui.interact(rect, Id::unique(("link", url)), Sense::CLICK);
        txt(painter, center, Align2::CENTER_CENTER, label, 14.0, c.accent, 400);
        painter.rect_filled(
            Rect::from_min_size(pos2(center.x - w / 2.0, center.y + 8.0), vec2(w, 1.0)),
            CornerRadius::ZERO,
            c.accent,
        );
        if resp.clicked() && open::that_detached(url).is_err() {
            self.page_error = self.tr("No app could open that link.").to_owned();
        }
    }

    /// A painted push-button like the Settings browse/lang buttons: accent
    /// fill for the primary action, the raised button surface otherwise.
    /// Returns whether it was clicked; `label_w` is its text width at 14px.
    #[cfg(windows)]
    fn about_button(
        ui: &egui::Ui,
        x: f32,
        y: f32,
        label: &str,
        primary: bool,
        id: &str,
        c: theme::Colors,
    ) -> bool {
        let painter = ui.painter();
        let w = text_width(painter, label, 14.0) + 24.0;
        let rect = Rect::from_min_size(pos2(x, y), vec2(w, 32.0));
        let resp = ui.interact(rect, Id::unique(id), Sense::CLICK);
        let pressed = resp.hovered() && ui.ctx().input(|i| i.pointer.primary_down());
        let fill = if primary {
            c.accent
        } else if pressed {
            c.press
        } else if resp.hovered() {
            c.raised
        } else {
            c.button_bg
        };
        painter.rect_filled(rect, CornerRadius::same(4), fill);
        painter.rect_stroke(
            rect.shrink(0.5),
            CornerRadius::same(4),
            Stroke::new(
                1.0,
                if primary {
                    c.accent
                } else {
                    c.input_border
                },
            ),
            StrokeKind::Inside,
        );
        txt(
            painter,
            rect.center(),
            Align2::CENTER_CENTER,
            label,
            14.0,
            if primary {
                c.accent_fg
            } else {
                c.fg
            },
            500,
        );
        resp.clicked()
    }

    fn about_card(painter: &Painter, x: f32, y: f32, w: f32, h: f32, c: theme::Colors) -> Rect {
        let card = Rect::from_min_size(pos2(x, y), vec2(w, h));
        painter.rect_filled(card, CornerRadius::same(12), c.panel);
        painter.rect_stroke(
            card.shrink(0.5),
            CornerRadius::same(12),
            Stroke::new(1.0, c.border),
            StrokeKind::Inside,
        );
        card
    }

    #[cfg(windows)]
    fn update_status_text(&self) -> String {
        match self.update_state {
            super::UPDATE_CHECKING => self.tr("Checking for updates...").to_owned(),
            super::UPDATE_UP_TO_DATE => self.tr("You're up to date.").to_owned(),
            super::UPDATE_AVAILABLE => {
                let version =
                    self.update_info.as_ref().map_or_else(String::new, |info| info.version.clone());
                self.tr("Version {} is available for download.").replace("{}", &version)
            }
            super::UPDATE_DOWNLOADING => self.tr("Downloading update...").to_owned(),
            super::UPDATE_DOWNLOADED => {
                self.tr("Update downloaded and ready to install.").to_owned()
            }
            super::UPDATE_FAILED => self.tr("Update check failed.").to_owned(),
            _ => self.tr("Check for the latest version of Zeedle.").to_owned(),
        }
    }

    /// Height of the Updates card for the current state, mirroring the
    /// layout in `updates_card` so the centered column can be positioned.
    #[cfg(windows)]
    fn updates_card_height(&self, painter: &Painter, col_w: f32) -> f32 {
        let inner_w = (col_w - 28.0).max(0.0);
        let mut h = 14.0 + 16.0 + 10.0 + 1.0 + 10.0;
        h += wrap_lines(painter, &self.update_status_text(), 13.0, inner_w, 2).len() as f32 * 18.0;
        if self.update_state == super::UPDATE_FAILED && !self.update_error.is_empty() {
            h +=
                6.0 + wrap_lines(painter, &self.update_error, 12.0, inner_w, 3).len() as f32 * 16.0;
        }
        if self.update_state == super::UPDATE_DOWNLOADING {
            h += 10.0 + 6.0 + 6.0 + 16.0;
        }
        let row1 = self.update_state == super::UPDATE_AVAILABLE
            || self.update_state == super::UPDATE_DOWNLOADED;
        let row2 = self.update_state != super::UPDATE_CHECKING
            && self.update_state != super::UPDATE_DOWNLOADING;
        if row1 {
            h += 10.0 + 32.0;
        }
        if row2 {
            h += if row1 {
                8.0
            } else {
                10.0
            } + 32.0;
        }
        h += 10.0 + 18.0 + 14.0;
        h
    }

    #[cfg(windows)]
    #[allow(clippy::too_many_lines)]
    fn updates_card(&mut self, ui: &mut egui::Ui, x: f32, y: f32, w: f32, c: theme::Colors) {
        let ctx = ui.ctx().clone();
        let painter = ui.painter().clone();
        let cx = x + w / 2.0;
        let inner_w = (w - 28.0).max(0.0);
        let h = self.updates_card_height(&painter, w);
        Self::about_card(&painter, x, y, w, h, c);
        txt(
            &painter,
            pos2(x + 14.0, y + 14.0 + 8.0),
            Align2::LEFT_CENTER,
            self.tr("Updates"),
            12.0,
            c.faint,
            600,
        );
        let mut cy = y + 14.0 + 16.0 + 10.0;
        painter.rect_filled(
            Rect::from_min_size(pos2(x + 14.0, cy), vec2(inner_w, 1.0)),
            CornerRadius::ZERO,
            c.divider,
        );
        cy += 1.0 + 10.0;
        for line in wrap_lines(&painter, &self.update_status_text(), 13.0, inner_w, 2) {
            txt(&painter, pos2(cx, cy + 9.0), Align2::CENTER_CENTER, &line, 13.0, c.muted, 400);
            cy += 18.0;
        }
        if self.update_state == super::UPDATE_FAILED && !self.update_error.is_empty() {
            cy += 6.0;
            for line in wrap_lines(&painter, &self.update_error.clone(), 12.0, inner_w, 3) {
                txt(&painter, pos2(cx, cy + 8.0), Align2::CENTER_CENTER, &line, 12.0, c.faint, 400);
                cy += 16.0;
            }
        }
        if self.update_state == super::UPDATE_DOWNLOADING {
            cy += 10.0;
            let bar = Rect::from_min_size(pos2(x + 14.0, cy), vec2(inner_w, 6.0));
            painter.rect_filled(bar, CornerRadius::same(3), c.track);
            let frac = (self.update_progress / 100.0).clamp(0.0, 1.0);
            if frac > 0.0 {
                painter.rect_filled(
                    Rect::from_min_size(bar.left_top(), vec2(bar.width() * frac, 6.0)),
                    CornerRadius::same(3),
                    c.accent,
                );
            }
            cy += 6.0 + 6.0;
            txt(
                &painter,
                pos2(cx, cy + 8.0),
                Align2::CENTER_CENTER,
                &self.update_progress_text,
                12.0,
                c.faint,
                400,
            );
            cy += 16.0;
        }

        // Snapshot the action targets before painting (clicks mutate self).
        let state = self.update_state;
        let release_url =
            self.update_info.as_ref().map_or_else(String::new, |info| info.html_url.clone());
        let available = state == super::UPDATE_AVAILABLE;
        let downloaded = state == super::UPDATE_DOWNLOADED;

        let (mut download_clicked, mut release_clicked, mut install_clicked) =
            (false, false, false);
        if available || downloaded {
            cy += 10.0;
            if available {
                let download_label = self.tr("Download update");
                let release_label = self.tr("Release notes");
                let w1 = text_width(&painter, download_label, 14.0) + 24.0;
                let w2 = text_width(&painter, release_label, 14.0) + 24.0;
                let mut bx = cx - (w1 + 8.0 + w2) / 2.0;
                download_clicked =
                    Self::about_button(ui, bx, cy, download_label, true, "update-download", c);
                bx += w1 + 8.0;
                release_clicked =
                    Self::about_button(ui, bx, cy, release_label, false, "update-release", c);
            } else {
                let install_label = self.tr("Install update");
                let w1 = text_width(&painter, install_label, 14.0) + 24.0;
                install_clicked = Self::about_button(
                    ui,
                    cx - w1 / 2.0,
                    cy,
                    install_label,
                    true,
                    "update-install",
                    c,
                );
            }
            cy += 32.0;
        }

        let (mut check_clicked, mut skip_clicked) = (false, false);
        let show_check = state != super::UPDATE_CHECKING && state != super::UPDATE_DOWNLOADING;
        if show_check || available {
            cy += if available || downloaded {
                8.0
            } else {
                10.0
            };
            let check_label = self.tr("Check for updates");
            let skip_label = self.tr("Skip this version");
            let w1 = if show_check {
                text_width(&painter, check_label, 14.0) + 24.0
            } else {
                0.0
            };
            let w2 = if available {
                text_width(&painter, skip_label, 14.0) + 24.0
            } else {
                0.0
            };
            let total =
                w1 + if show_check && available {
                    8.0
                } else {
                    0.0
                } + w2;
            let mut bx = cx - total / 2.0;
            if show_check {
                check_clicked =
                    Self::about_button(ui, bx, cy, check_label, false, "update-check", c);
                bx += w1 + 8.0;
            }
            if available {
                skip_clicked = Self::about_button(ui, bx, cy, skip_label, false, "update-skip", c);
            }
            cy += 32.0;
        }

        cy += 10.0;
        let auto_label = self.tr("Automatically check for updates");
        let auto_w = 18.0 + 10.0 + text_width(&painter, auto_label, 14.0) + 8.0;
        let auto_clicked = self.checkbox_row(
            ui,
            cx - auto_w / 2.0,
            cy,
            auto_label,
            self.config.check_for_updates,
            c,
            "update-auto-check",
        );
        let _ = cy;

        if download_clicked {
            self.start_download();
        } else if release_clicked {
            if open::that_detached(&release_url).is_err() {
                self.page_error = self.tr("No app could open that link.").to_owned();
            }
        } else if install_clicked {
            self.install_update(&ctx);
        } else if check_clicked {
            self.start_update_check(true);
        } else if skip_clicked {
            self.skip_update();
        } else if auto_clicked {
            self.config.check_for_updates = !self.config.check_for_updates;
            if self.config.check_for_updates {
                self.start_update_check(true);
            }
        }
    }

    fn about_page(&mut self, ui: &mut egui::Ui, rect: Rect, c: theme::Colors) {
        let ctx = ui.ctx().clone();
        let painter = ui.painter().clone();
        let cx = rect.center().x;
        let col_w = (rect.width() - 32.0).clamp(0.0, 440.0);
        let col_x = cx - col_w / 2.0;
        let description = strip_markdown_links(
            self.tr("Music at the speed of a blink, designed for pure simplicity"),
        );
        let desc_lines = wrap_lines(&painter, &description, 13.0, (col_w - 36.0).max(0.0), 2);
        let identity_h = 18.0
            + 64.0
            + 8.0
            + 26.0
            + 6.0
            + 18.0
            + 8.0
            + desc_lines.len() as f32 * 18.0
            + 8.0
            + 18.0
            + 6.0
            + 20.0
            + 18.0;
        #[cfg(windows)]
        let updates_h = self.updates_card_height(&painter, col_w);
        #[cfg(not(windows))]
        let updates_h = 0.0f32;
        let gap = if updates_h > 0.0 {
            14.0
        } else {
            0.0
        };
        let total_h = identity_h + gap + updates_h;
        let top = rect.top() + ((rect.height() - total_h) / 2.0).max(12.0);
        let mut y = top;
        Self::about_card(&painter, col_x, y, col_w, identity_h, c);
        let tex = self.fallback_texture(&ctx);
        Self::paint_cover_at(
            ui,
            Rect::from_min_size(pos2(cx - 32.0, y + 18.0), vec2(64.0, 64.0)),
            tex,
            CoverFit::Cover,
            8,
        );
        y += 18.0 + 64.0 + 8.0;
        txt(&painter, pos2(cx, y + 13.0), Align2::CENTER_CENTER, "Zeedle egui", 20.0, c.fg, 700);
        y += 26.0 + 6.0;
        txt(
            &painter,
            pos2(cx, y + 9.0),
            Align2::CENTER_CENTER,
            &format!("{} {}", self.tr("Version:"), env!("CARGO_PKG_VERSION")),
            13.0,
            c.faint,
            400,
        );
        y += 18.0 + 8.0;
        for line in &desc_lines {
            txt(&painter, pos2(cx, y + 9.0), Align2::CENTER_CENTER, line, 13.0, c.muted, 400);
            y += 18.0;
        }
        y += 8.0;
        txt(
            &painter,
            pos2(cx, y + 9.0),
            Align2::CENTER_CENTER,
            &format!("{} Jordan Haidee", self.tr("Author:")),
            13.0,
            c.muted,
            400,
        );
        y += 18.0 + 6.0;
        self.link(ui, pos2(cx, y + 10.0), "Github", "https://github.com/Jordan-Haidee/Zeedle", c);
        #[cfg(windows)]
        self.updates_card(ui, col_x, top + identity_h + gap, col_w, c);
    }

    #[allow(clippy::too_many_arguments)]
    fn transport_button(
        &mut self,
        ui: &egui::Ui,
        center: Pos2,
        icon: &'static str,
        tint: Color32,
        radius: u8,
        id: &str,
        c: theme::Colors,
    ) -> bool {
        let painter = ui.painter();
        let rect = Rect::from_center_size(center, vec2(36.0, 36.0));
        let resp = ui.interact(rect, Id::unique(id), Sense::CLICK);
        if resp.hovered() {
            let press = ui.ctx().input(|i| i.pointer.primary_down());
            painter.rect_filled(
                rect,
                CornerRadius::same(radius),
                if press {
                    c.press
                } else {
                    c.raised
                },
            );
        }
        self.paint_icon(ui, center, 26.0, icon, tint);
        resp.clicked()
    }

    fn mode_button(
        &mut self,
        ui: &egui::Ui,
        center: Pos2,
        icon: &'static str,
        active: bool,
        id: &str,
        c: theme::Colors,
    ) -> bool {
        let rect = Rect::from_center_size(center, vec2(20.0, 20.0));
        let resp = ui.interact(rect, Id::unique(id), Sense::CLICK);
        self.paint_icon(
            ui,
            center,
            18.0,
            icon,
            if active {
                c.accent
            } else {
                c.muted
            },
        );
        resp.clicked()
    }

    fn player_panel(&mut self, ui: &mut egui::Ui, rect: Rect, c: theme::Colors) {
        let ctx = ui.ctx().clone();
        let painter = ui.painter().clone();
        let track_y = rect.top() + 2.0;
        let track_x = rect.left() + 10.0;
        let track_w = rect.width() - 20.0;
        let duration = self.duration().max(0.0);
        let frac = if duration > 0.0 {
            (self.position() / duration).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let slider_rect = Rect::from_min_size(pos2(track_x, track_y - 12.0), vec2(track_w, 24.0));
        let resp = ui.interact(slider_rect, Id::unique("progress"), Sense::CLICK | Sense::DRAG);
        let pos_at = |x: f32| {
            if duration > 0.0 {
                ((x - track_x) / track_w).clamp(0.0, 1.0) * duration
            } else {
                0.0
            }
        };
        if resp.dragged() {
            if let Some(pointer) = resp.interact_pointer_pos() {
                self.drag_position = Some(pos_at(pointer.x));
            }
            self.progress_dragging = true;
        } else if !ctx.input(|i| i.pointer.primary_down()) {
            self.progress_dragging = false;
        }
        if resp.drag_stopped() {
            if let Some(pointer) = resp.interact_pointer_pos() {
                let target = self.drag_position.unwrap_or_else(|| pos_at(pointer.x));
                self.seek_to(target);
            }
            self.progress_dragging = false;
        } else if resp.clicked()
            && let Some(pointer) = resp.interact_pointer_pos()
        {
            self.seek_to(pos_at(pointer.x));
        }
        let shown_frac = if duration > 0.0 {
            (self.position() / duration).clamp(0.0, 1.0)
        } else {
            frac
        };
        painter.rect_filled(
            Rect::from_min_size(pos2(track_x, track_y - 2.0), vec2(track_w, 4.0)),
            CornerRadius::ZERO,
            c.track,
        );
        if shown_frac > 0.0 {
            painter.rect_filled(
                Rect::from_min_size(pos2(track_x, track_y - 2.0), vec2(track_w * shown_frac, 4.0)),
                CornerRadius::ZERO,
                c.accent,
            );
        }
        let thumb = pos2(track_x + track_w * shown_frac, track_y);
        painter.circle_filled(thumb, 10.0, c.accent);
        painter.circle_stroke(thumb, 8.5, Stroke::new(3.0, c.thumb_border));
        if self.progress_dragging {
            let label = playback::time_label(self.position());
            let bubble =
                Rect::from_min_size(pos2(thumb.x - 24.0, track_y - 38.0), vec2(48.0, 22.0));
            painter.rect_filled(bubble, CornerRadius::same(6), c.popover);
            txt(&painter, bubble.center(), Align2::CENTER_CENTER, &label, 12.0, c.fg, 400);
        }

        let row_y = rect.top() + 4.0;
        let row_h = rect.height() - 4.0;
        let mid_y = row_y + row_h / 2.0;
        let seg =
            |from: f32, to: f32| (rect.left() + rect.width() * from, rect.width() * (to - from));

        // Song info (35%): 40px cover at the 10px inset, centered title text.
        let (info_x, info_w) = seg(0.0, 0.35);
        let info_rect = Rect::from_min_size(pos2(info_x, row_y), vec2(info_w, row_h));
        let info_resp = ui.interact(info_rect, Id::unique("player-info"), Sense::CLICK);
        if info_resp.double_clicked() {
            self.navigate_ctx(&ctx, 2);
        }
        let tex = self.cover_texture(&ctx);
        Self::paint_cover_at(
            ui,
            Rect::from_min_size(pos2(info_x + 10.0, mid_y - 20.0), vec2(40.0, 40.0)),
            tex,
            CoverFit::Cover,
            4,
        );
        let name = match self.current {
            Some(i) => format!("{} - {}", self.tracks[i].song_name, self.tracks[i].singer),
            None => self.tr("No song selected").to_owned(),
        };
        let text_x = info_x + info_w * 0.20;
        let text_w = info_w * 0.80;
        let shown = ellipsize(&painter, &name, 14.0, (text_w - 16.0).max(0.0));
        txt(
            &painter,
            pos2(text_x + text_w / 2.0, mid_y),
            Align2::CENTER_CENTER,
            &shown,
            14.0,
            c.fg,
            400,
        );

        let random_mode = self.config.play_mode == "Random";
        let (rx0, rw) = seg(0.35, 0.41);
        if self.mode_button(
            ui,
            pos2(rx0 + rw / 2.0, mid_y),
            if self.config.play_mode == "Recursive" {
                "repeat-2"
            } else {
                "repeat"
            },
            !random_mode,
            "control-repeat",
            c,
        ) {
            self.config.play_mode = if self.config.play_mode == "InOrder" {
                "Recursive".to_owned()
            } else {
                "InOrder".to_owned()
            };
        }
        let (px0, pw) = seg(0.41, 0.47);
        if self.transport_button(
            ui,
            pos2(px0 + pw / 2.0, mid_y),
            "skip-back",
            c.muted,
            8,
            "control-previous",
            c,
        ) {
            self.step(false);
        }
        let (play_seg_x, play_seg_w) = seg(0.47, 0.53);
        let play_icon = if self.state.paused {
            "play"
        } else {
            "pause"
        };
        if self.transport_button(
            ui,
            pos2(play_seg_x + play_seg_w / 2.0, mid_y),
            play_icon,
            c.accent,
            9,
            "control-play-pause",
            c,
        ) {
            self.toggle_play();
        }
        let (nx0, nw2) = seg(0.53, 0.59);
        if self.transport_button(
            ui,
            pos2(nx0 + nw2 / 2.0, mid_y),
            "skip-forward",
            c.muted,
            8,
            "control-next",
            c,
        ) {
            self.step(true);
        }
        let (sx0, sw2) = seg(0.59, 0.65);
        if self.mode_button(
            ui,
            pos2(sx0 + sw2 / 2.0, mid_y),
            "shuffle",
            random_mode,
            "control-shuffle",
            c,
        ) {
            "Random".clone_into(&mut self.config.play_mode);
        }

        let (time_x, time_w) = seg(0.65, 0.90);
        let time_rect = Rect::from_min_size(pos2(time_x, row_y), vec2(time_w, row_h));
        let time_resp = ui.interact(time_rect, Id::unique("player-time"), Sense::CLICK);
        if time_resp.double_clicked() {
            self.navigate_ctx(&ctx, 2);
        }
        let time_text = format!(
            "{} / {}",
            playback::time_label(self.position()),
            playback::time_label(duration)
        );
        txt(
            &painter,
            pos2(time_x + time_w / 2.0, mid_y),
            Align2::CENTER_CENTER,
            &time_text,
            14.0,
            c.fg,
            400,
        );

        self.volume_control(ui, rect, c);
        let _ = frac;
    }

    fn volume_control(&mut self, ui: &egui::Ui, panel: Rect, c: theme::Colors) {
        let ctx = ui.ctx().clone();
        let painter = ui.painter().clone();
        let cell_x = panel.left() + panel.width() * 0.90;
        let cell_w = panel.width() * 0.10;
        let cell = Rect::from_min_size(
            pos2(cell_x, panel.top() + 4.0),
            vec2(cell_w, panel.height() - 4.0),
        );
        let pointer_in = hover_pos(&ctx).is_some_and(|p| cell.contains(p));
        if pointer_in && !self.volume_dragging {
            if !self.volume_open {
                self.volume_preview = Some(self.config.volume);
            }
            self.volume_open = true;
            self.volume_left = false;
        }
        // Closing is decided after the slider interact below: closing before
        // creating it would drop an in-flight drag that left the cell.
        let open = self.volume_open || self.volume_dragging;
        let value = self.volume_preview.unwrap_or(self.config.volume);
        if open {
            let slider =
                Rect::from_min_size(pos2(cell.right() - 22.0, cell.top() + 14.0), vec2(20.0, 40.0));
            let resp = ui.interact(slider, Id::unique("volume-slider"), Sense::CLICK | Sense::DRAG);
            let value_at = |y: f32| (1.0 - (y - slider.top()) / slider.height()).clamp(0.0, 1.0);
            if resp.dragged() {
                self.volume_dragging = true;
                if let Some(pointer) = resp.interact_pointer_pos() {
                    self.volume_preview = Some(value_at(pointer.y));
                }
            }
            if resp.drag_stopped() {
                if let Some(pointer) = resp.interact_pointer_pos() {
                    self.volume_preview = Some(value_at(pointer.y));
                }
                if let Some(v) = self.volume_preview.take() {
                    self.config.volume = v;
                    zeedle_core::audio::set_volume(v);
                }
                self.volume_dragging = false;
                if self.volume_left {
                    self.volume_left = false;
                    self.volume_open = false;
                }
            }
            let track_cx = slider.center().x;
            painter.rect_filled(
                Rect::from_min_size(pos2(track_cx - 2.0, slider.top()), vec2(4.0, slider.height())),
                CornerRadius::same(2),
                c.track,
            );
            let played_h = slider.height() * value.clamp(0.0, 1.0);
            if played_h > 0.0 {
                painter.rect_filled(
                    Rect::from_min_size(
                        pos2(track_cx - 2.0, slider.bottom() - played_h),
                        vec2(4.0, played_h),
                    ),
                    CornerRadius::same(2),
                    c.accent,
                );
            }
            let thumb = pos2(track_cx, slider.bottom() - played_h);
            painter.circle_filled(thumb, 5.0, c.accent);
            painter.circle_stroke(thumb, 4.5, Stroke::new(1.0, c.bg));
        }
        if !pointer_in && !self.volume_dragging {
            self.volume_open = false;
        } else if !pointer_in && self.volume_dragging {
            self.volume_left = true;
        }
        let tint = if open {
            c.accent
        } else {
            c.muted
        };
        self.paint_icon(ui, cell.center(), 20.0, "volume-2", tint);
    }

    fn spectrum(&mut self, ui: &egui::Ui, content: Rect, c: theme::Colors) {
        let painter = ui.painter();
        let bars_area = Rect::from_min_size(
            pos2(content.left() + content.width() * 0.25, content.bottom() - 60.0),
            vec2(content.width() * 0.5, 60.0),
        );
        let n = self.state.spectrum.len().max(1);
        let bw = bars_area.width() / n as f32;
        for (i, bar) in self.state.spectrum.iter().enumerate() {
            let h = bar.clamp(0.0, 1.0) * 60.0;
            if h <= 0.0 {
                continue;
            }
            // Snap bar edges to whole points (shared between neighbors), the
            // way NSH's layout rounds flex widths: fractional edges would
            // leave a dark anti-aliasing seam between adjacent bars.
            let x0 = (bars_area.left() + i as f32 * bw).round();
            let x1 = (bars_area.left() + (i + 1) as f32 * bw).round();
            // Square corners: NSH's 1px bar rounding is sub-visible at these
            // heights, and per-bar rounding notches every step into a
            // separate column. Square steps tile into one continuous mound.
            painter.rect_filled(
                Rect::from_min_size(pos2(x0, bars_area.bottom() - h), vec2((x1 - x0).max(1.0), h)),
                CornerRadius::ZERO,
                alpha(c.accent, 0.3),
            );
        }
    }

    fn error_toast(&mut self, ui: &mut egui::Ui, screen: Rect, c: theme::Colors) {
        let worker_error = self.state.error.clone();
        let text = if self.page_error.is_empty() {
            worker_error
        } else {
            self.page_error.clone()
        };
        if text.is_empty() {
            return;
        }
        let ctx = ui.ctx().clone();
        let painter = ui.painter().clone();
        let w = (screen.width() * 0.8).min(334.0);
        let lines = wrap_lines(&painter, &text, 11.0, (w - 48.0).max(0.0), 2);
        let h = 18.0 + lines.len() as f32 * 15.0;
        let bottom_off = if self.config.current_page == 0 {
            82.0
        } else {
            12.0
        };
        let rect = Rect::from_min_size(
            pos2(screen.right() - 15.0 - w, screen.bottom() - bottom_off - h),
            vec2(w, h),
        );
        if ui.interact(rect, Id::unique("error-toast"), Sense::CLICK).clicked() {
            self.page_error.clear();
            zeedle_core::audio::clear_error();
            if self.headless {
                self.state.error.clear();
            }
        }
        painter.rect_filled(rect, CornerRadius::same(7), c.danger_surface);
        painter.rect_stroke(
            rect.shrink(0.5),
            CornerRadius::same(7),
            Stroke::new(1.0, c.danger),
            StrokeKind::Inside,
        );
        self.paint_icon(
            ui,
            pos2(rect.left() + 12.0 + 8.0, rect.center().y),
            16.0,
            "circle-alert",
            c.danger,
        );
        for (i, line) in lines.iter().enumerate() {
            txt(
                &painter,
                pos2(rect.left() + 36.0, rect.top() + 9.0 + i as f32 * 15.0 + 7.5),
                Align2::LEFT_CENTER,
                line,
                11.0,
                c.danger_text,
                400,
            );
        }
        let _ = ctx;
    }

    fn dialogs(&mut self, ui: &mut egui::Ui, screen: Rect, c: theme::Colors) {
        // Context-menu popup (NSH Menu.popup equivalent) from a row's
        // secondary click: painted at the pointer position.
        if let Some(index) = self.menu_request {
            let ctx = ui.ctx().clone();
            if self.dialog.is_some() {
                self.menu_request = None;
            } else if let Some(pointer) = self.menu_pos.or_else(|| hover_pos(&ctx)) {
                let painter = ui.painter().clone();
                let items = [self.tr("Edit metadata…"), self.tr("Delete song…")];
                let w = items
                    .iter()
                    .map(|label| text_width(&painter, label, 14.0))
                    .fold(0.0f32, f32::max)
                    + 24.0;
                let h = 36.0 * 2.0 + 9.0;
                let mut menu_rect = Rect::from_min_size(pos2(pointer.x, pointer.y), vec2(w, h));
                if menu_rect.right() > screen.right() - 4.0 {
                    menu_rect =
                        menu_rect.translate(vec2(screen.right() - 4.0 - menu_rect.right(), 0.0));
                }
                if menu_rect.bottom() > screen.bottom() - 4.0 {
                    menu_rect =
                        menu_rect.translate(vec2(0.0, screen.bottom() - 4.0 - menu_rect.bottom()));
                }
                painter.rect_filled(menu_rect, CornerRadius::same(7), c.popover);
                painter.rect_stroke(
                    menu_rect.shrink(0.5),
                    CornerRadius::same(7),
                    Stroke::new(1.0, c.border),
                    StrokeKind::Inside,
                );
                for (i, label) in items.iter().enumerate() {
                    let item_rect = Rect::from_min_size(
                        pos2(menu_rect.left() + 4.0, menu_rect.top() + 4.0 + i as f32 * 36.0),
                        vec2(menu_rect.width() - 8.0, 36.0),
                    );
                    let resp = ui.interact(item_rect, Id::unique(("ctx-menu", i)), Sense::CLICK);
                    if resp.hovered() {
                        painter.rect_filled(item_rect, CornerRadius::same(5), c.raised);
                    }
                    txt(
                        &painter,
                        pos2(item_rect.left() + 8.0, item_rect.center().y),
                        Align2::LEFT_CENTER,
                        label,
                        14.0,
                        c.fg,
                        400,
                    );
                    if resp.clicked() {
                        self.open_row_menu(index, i == 1);
                        self.menu_request = None;
                    }
                }
                if i_is_outside_click(ui, menu_rect) {
                    self.menu_request = None;
                }
            }
        }
        let Some(dialog) = self.dialog.as_ref() else {
            return;
        };
        if dialog.kind == Kind::Menu {
            return;
        }
        let ctx = ui.ctx().clone();
        let painter = ui.painter().clone();
        // Modal blocker (transparent): later widgets still win inside the panel.
        ui.interact(screen, Id::unique("dialog-blocker"), Sense::CLICK);
        if dialog.kind == Kind::Delete {
            self.delete_dialog(ui, screen, c, &painter);
        } else {
            self.edit_dialog(ui, screen, c, &painter);
        }
        let _ = ctx;
    }

    fn open_row_menu(&mut self, index: usize, delete: bool) {
        if self.loading || self.dialog.is_some() || index >= self.tracks.len() {
            return;
        }
        let song = self.tracks[index].clone();
        let mut dialog = Dialog::new_menu(index, &song);
        if delete {
            dialog.kind = Kind::Delete;
            self.dialog = Some(dialog);
        } else {
            self.dialog = Some(dialog);
            self.open_edit();
        }
    }

    fn delete_dialog(
        &mut self,
        ui: &mut egui::Ui,
        screen: Rect,
        c: theme::Colors,
        painter: &Painter,
    ) {
        let dialog = self.dialog.as_ref().unwrap();
        let name = dialog.title.clone();
        let desc = self.tr("The audio file will be removed from your device.").to_owned();
        let w = (370.0f32).min(screen.width() - 40.0);
        let lines = wrap_lines(painter, &desc, 11.0, (w - 40.0).max(0.0), 2);
        let desc_h = lines.len() as f32 * 16.0;
        let h = 20.0 + 24.0 + 11.0 + 18.0 + 11.0 + desc_h + 16.0 + 32.0 + 20.0;
        let panel = Rect::from_min_size(
            pos2(screen.center().x - w / 2.0, screen.center().y - h / 2.0),
            vec2(w, h),
        );
        painter.rect_filled(panel, CornerRadius::same(8), c.bg);
        painter.rect_stroke(
            panel.shrink(0.5),
            CornerRadius::same(8),
            Stroke::new(1.0, c.border),
            StrokeKind::Inside,
        );
        let x = panel.left() + 20.0;
        let mut y = panel.top() + 20.0;
        txt(
            painter,
            pos2(x, y + 12.0),
            Align2::LEFT_CENTER,
            self.tr("Delete this song?"),
            17.0,
            c.fg,
            600,
        );
        y += 24.0 + 11.0;
        let shown = ellipsize(painter, &name, 13.0, w - 40.0);
        txt(painter, pos2(x, y + 9.0), Align2::LEFT_CENTER, &shown, 13.0, c.fg, 500);
        y += 18.0 + 11.0;
        for (i, line) in lines.iter().enumerate() {
            txt(
                painter,
                pos2(x, y + i as f32 * 16.0 + 8.0),
                Align2::LEFT_CENTER,
                line,
                11.0,
                c.muted,
                400,
            );
        }
        y += desc_h + 16.0;
        let cancel_label = self.tr("Cancel");
        let delete_label = self.tr("Delete song");
        let cancel_w = text_width(painter, cancel_label, 12.0) + 26.0;
        let delete_w = text_width(painter, delete_label, 12.0) + 28.0;
        let mut bx = panel.right() - 20.0 - delete_w - 8.0 - cancel_w;
        let row = Rect::from_min_size(pos2(bx, y), vec2(cancel_w, 32.0));
        if ui.interact(row, Id::unique("delete-cancel"), Sense::CLICK).clicked() {
            self.dialog = None;
            return;
        }
        painter.rect_filled(row, CornerRadius::same(4), c.raised);
        txt(painter, row.center(), Align2::CENTER_CENTER, cancel_label, 12.0, c.muted, 500);
        bx += cancel_w + 8.0;
        let row = Rect::from_min_size(pos2(bx, y), vec2(delete_w, 32.0));
        let confirm_clicked =
            ui.interact(row, Id::unique("delete-confirm"), Sense::CLICK).clicked();
        painter.rect_filled(row, CornerRadius::same(4), c.danger);
        txt(painter, row.center(), Align2::CENTER_CENTER, delete_label, 12.0, Color32::WHITE, 600);
        if confirm_clicked {
            self.confirm_dialog();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn edit_field(
        &mut self,
        ui: &mut egui::Ui,
        x: f32,
        y: f32,
        w: f32,
        label: &str,
        value: &mut String,
        c: theme::Colors,
        id: &str,
    ) {
        let painter = ui.painter();
        txt(painter, pos2(x, y + 10.0), Align2::LEFT_CENTER, label, 14.0, c.muted, 400);
        let box_rect = Rect::from_min_size(pos2(x, y + 24.0), vec2(w, 32.0));
        painter.rect_filled(box_rect, CornerRadius::same(4), c.raised);
        painter.rect_stroke(
            box_rect.shrink(0.5),
            CornerRadius::same(4),
            Stroke::new(1.0, c.border),
            StrokeKind::Inside,
        );
        let resp = ui.put(
            box_rect.shrink(10.0),
            egui::TextEdit::singleline(value)
                .font(font(14.0))
                .text_color(c.fg)
                .frame(egui::Frame::NONE),
        );
        let _ = id;
        if resp.has_focus() {
            self.editing_focused = true;
        }
    }

    fn edit_dialog(
        &mut self,
        ui: &mut egui::Ui,
        screen: Rect,
        c: theme::Colors,
        painter: &Painter,
    ) {
        let ctx = ui.ctx().clone();
        let max_w = (screen.width() * 0.96).min(520.0);
        let max_h = (screen.height() * 0.96).min(450.0);
        let panel = Rect::from_min_size(
            pos2(screen.center().x - max_w / 2.0, screen.center().y - max_h / 2.0),
            vec2(max_w, max_h),
        );
        painter.rect_filled(panel, CornerRadius::same(8), c.bg);
        painter.rect_stroke(
            panel.shrink(0.5),
            CornerRadius::same(8),
            Stroke::new(1.0, c.border),
            StrokeKind::Inside,
        );
        let x = panel.left() + 16.0;
        let inner_w = panel.width() - 32.0;
        let mut y = panel.top() + 14.0;
        txt(
            painter,
            pos2(x, y + 12.0),
            Align2::LEFT_CENTER,
            self.tr("Edit song metadata"),
            18.0,
            c.fg,
            600,
        );
        y += 24.0 + 7.5;

        // Field values are edited in place on the dialog.
        let (mut title, mut artist, mut album) = {
            let d = self.dialog.as_ref().unwrap();
            (d.title.clone(), d.artist.clone(), d.album.clone())
        };
        self.edit_field(ui, x, y, inner_w, self.tr("Song title"), &mut title, c, "edit-title");
        y += 20.0 + 4.0 + 32.0 + 7.5;
        let half_w = (inner_w - 12.0) / 2.0;
        self.edit_field(ui, x, y, half_w, self.tr("Artist"), &mut artist, c, "edit-artist");
        self.edit_field(
            ui,
            x + half_w + 12.0,
            y,
            half_w,
            self.tr("Album"),
            &mut album,
            c,
            "edit-album",
        );
        if let Some(d) = self.dialog.as_mut() {
            d.title = title;
            d.artist = artist;
            d.album = album;
        }
        y += 56.0 + 7.5 - 1.0;

        // Attachment panels (cover + lyrics), 200px tall.
        let attach_h = 200.0f32;
        let panel_w = (inner_w - 10.0) / 2.0;
        let busy = self.dialog.as_ref().unwrap().busy;
        for (side, _is_cover) in [(x, true), (x + panel_w + 10.0, false)] {
            let cell = Rect::from_min_size(pos2(side, y), vec2(panel_w, attach_h));
            painter.rect_filled(cell, CornerRadius::same(8), c.panel);
            painter.rect_stroke(
                cell.shrink(0.5),
                CornerRadius::same(8),
                Stroke::new(1.0, c.border),
                StrokeKind::Inside,
            );
        }
        let mut py = y + 8.0;
        txt(
            painter,
            pos2(x + 8.0, py + 10.0),
            Align2::LEFT_CENTER,
            self.tr("Album cover"),
            14.0,
            c.fg,
            600,
        );
        txt(
            painter,
            pos2(x + panel_w + 10.0 + 10.0, py + 10.0),
            Align2::LEFT_CENTER,
            self.tr("Lyrics"),
            14.0,
            c.fg,
            600,
        );
        py += 20.0 + 6.0;
        // Cover preview (100x100).
        let cover_bytes = self.dialog.as_ref().unwrap().cover_preview.clone();
        let cover_tex = cover_bytes.as_ref().and_then(|bytes| self.edit_cover_texture(&ctx, bytes));
        let fallback = self.fallback_texture(&ctx);
        Self::paint_cover_at(
            ui,
            Rect::from_min_size(pos2(x + 8.0, py), vec2(100.0, 100.0)),
            cover_tex.or(fallback),
            CoverFit::Cover,
            0,
        );
        // Lyrics preview box (100px, internally scrollable).
        let (preview_text, preview_scroll) = {
            let d = self.dialog.as_ref().unwrap();
            (d.lyrics_preview.clone(), d.lyrics_preview_scroll)
        };
        let preview_box =
            Rect::from_min_size(pos2(x + panel_w + 10.0 + 10.0, py), vec2(panel_w - 20.0, 100.0));
        painter.rect_filled(preview_box, CornerRadius::same(4), c.raised);
        let text_source = if preview_text.is_empty() {
            self.tr("No embedded lyrics").to_owned()
        } else {
            preview_text
        };
        let clipped = painter.with_clip_rect(preview_box);
        let scroll = preview_scroll;
        for (i, line) in text_source.split('\n').enumerate() {
            let ly = preview_box.top() + 8.0 + i as f32 * 13.0 - scroll;
            if ly < preview_box.top() - 13.0 || ly > preview_box.bottom() {
                continue;
            }
            let shown = ellipsize(painter, line, 11.0, (preview_box.width() - 16.0).max(0.0));
            txt(
                &clipped,
                pos2(preview_box.left() + 8.0, ly + 6.5),
                Align2::LEFT_CENTER,
                &shown,
                11.0,
                c.fg,
                400,
            );
        }
        if hover_pos(&ctx).is_some_and(|p| preview_box.contains(p)) {
            let delta = wheel_delta(&ctx);
            if delta != 0.0
                && let Some(dlg) = self.dialog.as_mut()
            {
                let max_scroll = (text_source.lines().count() as f32 * 13.0 - 84.0).max(0.0);
                dlg.lyrics_preview_scroll =
                    (dlg.lyrics_preview_scroll - delta).clamp(0.0, max_scroll);
            }
        }
        py += 100.0 + 6.0;
        for (side, is_cover) in [(x + 8.0, true), (x + panel_w + 10.0 + 10.0, false)] {
            let btn_w = panel_w - 18.0;
            let btn = Rect::from_min_size(pos2(side, py), vec2(btn_w, 32.0));
            let resp = ui.interact(btn, Id::unique(("attach-pick", is_cover)), Sense::CLICK);
            painter.rect_filled(btn, CornerRadius::same(4), c.raised);
            let label = if is_cover {
                self.tr("Select cover image")
            } else {
                self.tr("Select LRC file")
            };
            txt(painter, btn.center(), Align2::CENTER_CENTER, label, 13.0, c.fg, 400);
            if resp.clicked() {
                self.pick_attachment(is_cover);
            }
        }
        py += 32.0 + 6.0;
        let (cover_hint, lyrics_hint) = {
            let d = self.dialog.as_ref().unwrap();
            let cover_hint = if d.cover.as_os_str().is_empty() {
                self.tr("Existing cover will be kept").to_owned()
            } else {
                d.cover.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
            };
            let lyrics_hint = if d.lyrics.as_os_str().is_empty() {
                self.tr("Existing lyrics will be kept").to_owned()
            } else {
                d.lyrics.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
            };
            (cover_hint, lyrics_hint)
        };
        txt(
            painter,
            pos2(x + 8.0, py + 7.0),
            Align2::LEFT_CENTER,
            &ellipsize(painter, &cover_hint, 11.0, panel_w - 18.0),
            11.0,
            c.faint,
            400,
        );
        txt(
            painter,
            pos2(x + panel_w + 10.0 + 10.0, py + 7.0),
            Align2::LEFT_CENTER,
            &ellipsize(painter, &lyrics_hint, 11.0, panel_w - 18.0),
            11.0,
            c.faint,
            400,
        );
        y += attach_h + 7.5;

        let error_text = self.dialog.as_ref().unwrap().error.clone();
        if !error_text.is_empty() {
            txt(
                painter,
                pos2(x, y + 7.0),
                Align2::LEFT_CENTER,
                &ellipsize(painter, &error_text, 11.0, inner_w),
                11.0,
                c.danger,
                400,
            );
        }
        let buttons_y = panel.bottom() - 16.0 - 32.0;
        painter.rect_filled(
            Rect::from_min_size(pos2(x, buttons_y - 7.5 - 1.0), vec2(inner_w, 1.0)),
            CornerRadius::ZERO,
            c.divider,
        );
        let cancel_rect = Rect::from_min_size(
            pos2(panel.right() - 16.0 - 55.0 - 8.0 - 68.0, buttons_y),
            vec2(68.0, 32.0),
        );
        if ui.interact(cancel_rect, Id::unique("edit-cancel"), Sense::CLICK).clicked() && !busy {
            self.dialog = None;
            return;
        }
        painter.rect_filled(cancel_rect, CornerRadius::same(4), c.raised);
        txt(
            painter,
            cancel_rect.center(),
            Align2::CENTER_CENTER,
            self.tr("Cancel"),
            13.0,
            c.fg,
            400,
        );
        let save_rect =
            Rect::from_min_size(pos2(panel.right() - 16.0 - 55.0, buttons_y), vec2(55.0, 32.0));
        let save_clicked = ui.interact(save_rect, Id::unique("edit-save"), Sense::CLICK).clicked();
        let save_fill = if busy {
            alpha(c.button_bg, 0.65)
        } else {
            c.button_bg
        };
        painter.rect_filled(save_rect, CornerRadius::same(4), save_fill);
        txt(
            painter,
            save_rect.center(),
            Align2::CENTER_CENTER,
            if busy {
                self.tr("Saving…")
            } else {
                self.tr("Save")
            },
            14.0,
            c.fg,
            500,
        );
        if save_clicked {
            self.confirm_dialog();
        }
    }
}

#[allow(clippy::needless_pass_by_value)]
fn i_is_outside_click(ui: &egui::Ui, rect: Rect) -> bool {
    // A primary press outside the open row menu dismisses it.
    let pressed_outside = ui.ctx().input(|i| {
        i.pointer.primary_down() && i.pointer.press_origin().is_some_and(|p| !rect.contains(p))
    });
    pressed_outside && ui.ctx().input(|i| i.pointer.primary_pressed())
}
