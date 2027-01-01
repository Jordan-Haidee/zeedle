use std::collections::HashMap;

/// Rasterize a shared Lucide SVG (24x24, `currentColor` strokes) at 96px
/// with white strokes on transparency, so egui's image tint produces the
/// exact NSH icon color at any size. Results are cached as textures. The
/// 2x raster keeps small icons (window controls especially) crisp when
/// the display scaling pushes them past 48 physical pixels.
#[derive(Default)]
pub struct IconCache {
    textures: HashMap<&'static str, egui::TextureHandle>,
    images: HashMap<&'static str, egui::ColorImage>,
}

impl IconCache {
    pub fn texture(&mut self, ctx: &egui::Context, name: &'static str) -> Option<egui::TextureId> {
        if !self.textures.contains_key(name) {
            let svg = zeedle_assets::icon_svg(&format!("{name}.svg"))?;
            let image = rasterize(svg, 96)?;
            let handle = ctx.load_texture(
                format!("icon-{name}"),
                image.clone(),
                egui::TextureOptions::LINEAR,
            );
            self.textures.insert(name, handle);
            self.images.insert(name, image);
        }
        self.textures.get(name).map(egui::TextureHandle::id)
    }

    /// The CPU image behind an icon (headless tests rasterize it like the
    /// font atlas; the running app paints the GPU texture instead).
    pub fn image(&self, name: &str) -> Option<&egui::ColorImage> {
        self.images.get(name)
    }
}

pub fn rasterize(svg: &str, size: u32) -> Option<egui::ColorImage> {
    use resvg::{tiny_skia, usvg};

    let tree =
        usvg::Tree::from_str(svg, &usvg::Options::default(), &usvg::Resolvers::default()).ok()?;
    let mut pixmap = tiny_skia::Pixmap::new(size, size)?;
    let transform = tiny_skia::Transform::from_scale(
        size as f32 / tree.size().width(),
        size as f32 / tree.size().height(),
    );
    resvg::render(&tree, transform, &mut pixmap.as_mut());
    let mut pixels = Vec::with_capacity((size * size) as usize);
    for px in pixmap.data().as_chunks::<4>().0 {
        // tiny-skia stores premultiplied RGBA and `currentColor` strokes
        // rasterize black; repaint them white (unmultiplied) and let the
        // egui tint carry the real color. Alpha is preserved.
        pixels.push(egui::Color32::from_rgba_unmultiplied(255, 255, 255, px[3]));
    }
    Some(egui::ColorImage::new([size as usize, size as usize], pixels))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lucide_icons_rasterize_with_visible_strokes() {
        for name in ["play", "list-music", "search", "volume-2", "x"] {
            let svg = zeedle_assets::icon_svg(&format!("{name}.svg")).unwrap();
            let image = rasterize(svg, 48).unwrap_or_else(|| panic!("{name} rasterizes"));
            let visible = image.pixels().iter().filter(|p| p.a() > 32).count();
            assert!(visible > 40, "{name} drew only {visible} pixels");
            // Strokes are white so tinting works (Color32 stores premultiplied
            // channels, so look at a fully opaque core pixel).
            let sample = image.pixels().iter().find(|p| p.a() == 255).unwrap();
            assert_eq!((sample.r(), sample.g(), sample.b()), (255, 255, 255));
        }
        assert!(rasterize("<svg></svg>", 48).is_none_or(|i| i.pixels().iter().all(|p| p.a() == 0)));
    }
}
