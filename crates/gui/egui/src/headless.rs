//! Headless verification with egui's official test mode: `Context::run_pass`
//! with synthetic `RawInput` events. No OS window is created, the system
//! mouse is never touched, and no audio device is opened (`Player::headless`
//! drives playback state directly). Painted shapes are rasterized on the
//! CPU (the same tessellation the GPU backends consume) for pixel checks.
//!
//! Coordinates below are NSH's geometry at the default 900x510 window with
//! the sidebar collapsed (54px): content starts at x=54, the title bar is
//! 40px, gallery rows are 30px from y=70, the player panel is the bottom
//! 72px, and the play/pause button centers at (477, 476).

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, mpsc},
};

use egui::{Color32, Event, Key, PointerButton, Pos2, RawInput, Rect, Shape, pos2, vec2};
use zeedle_core::library::SongInfo;

use super::{Player, media, theme};

const W: f32 = 900.0;
const H: f32 = 510.0;

fn fixture() -> Player {
    let mut p = Player {
        headless: true,
        last_auto_lyric: -1,
        config: super::Config {
            song_dir: PathBuf::from("Music"),
            light_ui: false,
            follow_system_theme: false,
            show_spectrum: true,
            sidebar_expanded: false,
            sort_key: "BySongName".into(),
            play_mode: "InOrder".into(),
            volume: 0.5,
            ..Default::default()
        },
        viewport_height: H,
        state: zeedle_core::audio::PlaybackState {
            duration: 236.0,
            position: 13.0,
            paused: false,
            spectrum: (0..48).map(|i| 0.44 * (-((i as f32 - 24.0) / 4.0).powi(2)).exp()).collect(),
            ..Default::default()
        },
        tracks: [
            ("Deadman", "蔡徐坤", "03:55"),
            ("Dream It Possible", "Delacey", "03:24"),
            ("Faded", "Alan Walker", "03:32"),
            ("God Is A Girl", "Groove Coverage", "03:04"),
            ("Jasmine", "蔡徐坤", "03:57"),
            ("Legends Never Die", "英雄联盟; Against the Current", "03:55"),
            ("Lemon", "米津玄師", "04:16"),
            ("Let It Go", "Idina Menzel", "03:44"),
            ("Love Story", "Taylor Swift", "03:56"),
            ("My Heart Will Go On", "Céline Dion", "04:40"),
            ("Papillon", "王嘉尔", "03:15"),
            ("See You Again", "Wiz Khalifa;Charlie Puth", "03:49"),
        ]
        .into_iter()
        .map(|(title, artist, duration)| SongInfo {
            song_name: title.into(),
            singer: artist.into(),
            duration: duration.into(),
            song_path: title.into(),
            duration_secs: 236.0,
            ..SongInfo::default()
        })
        .collect(),
        current: Some(8),
        player_loaded: true,
        selected_path: Some("Love Story".into()),
        details: Arc::new(media::Details {
            lines: vec![
                (1.0, "First line".into()),
                (10.0, "Current line".into()),
                (20.0, "Next line".into()),
                (30.0, "Last line".into()),
            ],
            ..Default::default()
        }),
        details_path: Some("Love Story".into()),
        // Keep the 1s system-theme poll out of the fixtures (deterministic light).
        last_system_poll: Some(std::time::Instant::now()),
        ..Default::default()
    };
    p.recompute_displayed();
    p
}

struct Sim {
    ctx: egui::Context,
    player: Player,
    textures: HashMap<egui::TextureId, egui::ColorImage>,
    t: f64,
    maximized: bool,
}

impl Sim {
    fn new() -> Self {
        Self::with_player(fixture())
    }

    fn with_player(player: Player) -> Self {
        let ctx = egui::Context::default();
        theme::install_fonts(&ctx);
        theme::apply_style(&ctx, theme::colors(player.config.light_ui));
        Self {
            ctx,
            player,
            textures: HashMap::new(),
            t: 0.0,
            maximized: false,
        }
    }

    fn pass(&mut self, events: Vec<Event>) -> egui::FullOutput {
        self.t += 1.0 / 60.0;
        self.pass_inner(events)
    }

    fn pass_inner(&mut self, events: Vec<Event>) -> egui::FullOutput {
        let viewports = if self.maximized {
            let info = egui::ViewportInfo {
                maximized: Some(true),
                ..Default::default()
            };
            [(egui::ViewportId::ROOT, info)].into_iter().collect()
        } else {
            RawInput::default().viewports
        };
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(W, H))),
            time: Some(self.t),
            events,
            viewports,
            ..Default::default()
        };
        let ctx = self.ctx.clone();
        let player = &mut self.player;
        let output = ctx.run_pass(raw, |ctx| {
            player.logic(ctx);
            ctx.root_ui(|ui| player.ui(ui));
        });
        // Like a real backend, apply every frame's texture delta: dropping
        // one loses the font atlas base image later partial updates assume.
        self.apply_delta(&output);
        output
    }

    fn apply_delta(&mut self, output: &egui::FullOutput) {
        for (id, deltas) in &output.textures_delta.set {
            for delta in deltas {
                let egui::ImageData::Color(image) = &delta.image;
                let image = (**image).clone();
                match delta.pos {
                    None => {
                        self.textures.insert(*id, image);
                    }
                    Some([px, py]) => {
                        let entry = self.textures.entry(*id).or_default();
                        let cur_w = entry.width();
                        let cur_h = entry.height();
                        let new_w = (px + image.width()).max(cur_w);
                        let new_h = (py + image.height()).max(cur_h);
                        if new_w != cur_w || new_h != cur_h {
                            let mut pixels = vec![Color32::TRANSPARENT; new_w * new_h];
                            for y in 0..cur_h {
                                for x in 0..cur_w {
                                    pixels[y * new_w + x] = entry.pixels()[y * cur_w + x];
                                }
                            }
                            *entry = egui::ColorImage::new([new_w, new_h], pixels);
                        }
                        let mut pixels = entry.pixels().to_vec();
                        for y in 0..image.height() {
                            for x in 0..image.width() {
                                pixels[(py + y) * new_w + px + x] =
                                    image.pixels()[y * image.width() + x];
                            }
                        }
                        *entry = egui::ColorImage::new([new_w, new_h], pixels);
                    }
                }
            }
        }
    }

    fn advance(&mut self, dt: f64) -> egui::FullOutput {
        self.t += dt;
        self.pass_inner(vec![])
    }

    fn settle(&mut self) -> egui::FullOutput {
        self.pass_inner(vec![])
    }

    fn move_to(&mut self, x: f32, y: f32) -> egui::FullOutput {
        self.pass(vec![Event::PointerMoved(pos2(x, y))])
    }

    fn click(&mut self, x: f32, y: f32) -> egui::FullOutput {
        // egui hit-tests against the pointer position from the previous
        // pass, so hover must be established before the press.
        self.move_to(x, y);
        self.pass(vec![
            Event::PointerMoved(pos2(x, y)),
            Event::PointerButton {
                pos: pos2(x, y),
                button: PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::default(),
            },
        ]);
        self.pass(vec![
            Event::PointerMoved(pos2(x, y)),
            Event::PointerButton {
                pos: pos2(x, y),
                button: PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::default(),
            },
        ])
    }

    fn double_click(&mut self, x: f32, y: f32) -> egui::FullOutput {
        self.click(x, y);
        self.click(x, y)
    }

    fn right_click(&mut self, x: f32, y: f32) -> egui::FullOutput {
        self.move_to(x, y);
        self.pass(vec![
            Event::PointerMoved(pos2(x, y)),
            Event::PointerButton {
                pos: pos2(x, y),
                button: PointerButton::Secondary,
                pressed: true,
                modifiers: egui::Modifiers::default(),
            },
        ]);
        self.pass(vec![
            Event::PointerMoved(pos2(x, y)),
            Event::PointerButton {
                pos: pos2(x, y),
                button: PointerButton::Secondary,
                pressed: false,
                modifiers: egui::Modifiers::default(),
            },
        ])
    }

    fn key(&mut self, key: Key) -> egui::FullOutput {
        self.pass(vec![Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::default(),
        }]);
        self.pass(vec![Event::Key {
            key,
            physical_key: None,
            pressed: false,
            repeat: false,
            modifiers: egui::Modifiers::default(),
        }])
    }

    fn type_text(&mut self, text: &str) -> egui::FullOutput {
        self.pass(vec![Event::Text(text.to_owned())])
    }

    /// Rasterize one frame's shapes to pixels (CPU, premultiplied canvas).
    fn snapshot(&mut self, output: &egui::FullOutput) -> image::RgbaImage {
        self.apply_delta(output);
        let ppp = output.pixels_per_point;
        assert!((ppp - 1.0).abs() < 0.01, "headless passes run at 1 pixel per point");
        let prims = self.ctx.tessellate(output.shapes.clone(), ppp);
        let (w, h) = (W as usize, H as usize);
        let mut canvas = vec![[0.0f32; 4]; w * h];
        for prim in &prims {
            let egui::epaint::Primitive::Mesh(mesh) = &prim.primitive else {
                continue;
            };
            let tex = self.textures.get(&mesh.texture_id);
            let clip = prim.clip_rect.intersect(Rect::from_min_size(Pos2::ZERO, vec2(W, H)));
            for tri in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                let (va, vb, vc) = (&mesh.vertices[a], &mesh.vertices[b], &mesh.vertices[c]);
                let min_x = va.pos.x.min(vb.pos.x).min(vc.pos.x).floor() as i32;
                let max_x = va.pos.x.max(vb.pos.x).max(vc.pos.x).ceil() as i32;
                let min_y = va.pos.y.min(vb.pos.y).min(vc.pos.y).floor() as i32;
                let max_y = va.pos.y.max(vb.pos.y).max(vc.pos.y).ceil() as i32;
                let denom = (vb.pos.y - vc.pos.y) * (va.pos.x - vc.pos.x)
                    + (vc.pos.x - vb.pos.x) * (va.pos.y - vc.pos.y);
                if denom.abs() < 1e-9 {
                    continue;
                }
                let x0 = min_x.max(clip.left() as i32).max(0);
                let x1 = max_x.min(clip.right() as i32).min(w as i32);
                let y0 = min_y.max(clip.top() as i32).max(0);
                let y1 = max_y.min(clip.bottom() as i32).min(h as i32);
                for y in y0..y1 {
                    for x in x0..x1 {
                        let p = pos2(x as f32 + 0.5, y as f32 + 0.5);
                        let wa = ((vb.pos.y - vc.pos.y) * (p.x - vc.pos.x)
                            + (vc.pos.x - vb.pos.x) * (p.y - vc.pos.y))
                            / denom;
                        let wb = ((vc.pos.y - va.pos.y) * (p.x - vc.pos.x)
                            + (va.pos.x - vc.pos.x) * (p.y - vc.pos.y))
                            / denom;
                        let wc = 1.0 - wa - wb;
                        if wa < -1e-6 || wb < -1e-6 || wc < -1e-6 {
                            continue;
                        }
                        let uv = va.uv.to_vec2() * wa + vb.uv.to_vec2() * wb + vc.uv.to_vec2() * wc;
                        let vc_color = |get: fn(&egui::epaint::Vertex) -> f32| {
                            get(va) * wa + get(vb) * wb + get(vc) * wc
                        };
                        let vr = vc_color(|v| f32::from(v.color.r()) / 255.0);
                        let vg = vc_color(|v| f32::from(v.color.g()) / 255.0);
                        let vbl = vc_color(|v| f32::from(v.color.b()) / 255.0);
                        let va_a = vc_color(|v| f32::from(v.color.a()) / 255.0);
                        let (tr, tg, tb, ta) = match tex {
                            Some(image) if image.width() > 0 && image.height() > 0 => {
                                let tx = ((uv.x * image.width() as f32) as i32)
                                    .clamp(0, image.width() as i32 - 1)
                                    as usize;
                                let ty = ((uv.y * image.height() as f32) as i32)
                                    .clamp(0, image.height() as i32 - 1)
                                    as usize;
                                let px = image.pixels()[ty * image.width() + tx];
                                (
                                    f32::from(px.r()) / 255.0,
                                    f32::from(px.g()) / 255.0,
                                    f32::from(px.b()) / 255.0,
                                    f32::from(px.a()) / 255.0,
                                )
                            }
                            _ => (1.0, 1.0, 1.0, 1.0),
                        };
                        let sa = va_a * ta;
                        if sa <= 0.0 {
                            continue;
                        }
                        let dst = &mut canvas[y as usize * w + x as usize];
                        dst[0] = tr * vr * ta + dst[0] * (1.0 - sa);
                        dst[1] = tg * vg * ta + dst[1] * (1.0 - sa);
                        dst[2] = tb * vbl * ta + dst[2] * (1.0 - sa);
                        dst[3] = sa + dst[3] * (1.0 - sa);
                    }
                }
            }
        }
        for id in &output.textures_delta.free {
            self.textures.remove(id);
        }
        let mut bytes = Vec::with_capacity(w * h * 4);
        for [r, g, b, a] in &canvas {
            let a = a.clamp(0.0, 1.0);
            let un = |v: f32| {
                if a > 0.001 {
                    (v / a).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            };
            bytes.extend_from_slice(&[
                (un(*r) * 255.0).round() as u8,
                (un(*g) * 255.0).round() as u8,
                (un(*b) * 255.0).round() as u8,
                (a * 255.0).round() as u8,
            ]);
        }
        image::RgbaImage::from_raw(w as u32, h as u32, bytes).expect("900x510 raster")
    }

    fn save_snapshot(&mut self, name: &str) -> image::RgbaImage {
        let output = self.settle();
        let image = self.snapshot(&output);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/headless").join(format!(
            "{}",
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        image.save(dir.join(format!("{name}.png"))).unwrap();
        image
    }
}

fn find_text(shapes: &[egui::epaint::ClippedShape], needle: &str) -> Option<Pos2> {
    shapes.iter().find_map(|s| match &s.shape {
        Shape::Text(text) if text.galley.text().contains(needle) => {
            Some(text.pos + text.galley.size() / 2.0)
        }
        _ => None,
    })
}

fn px(img: &image::RgbaImage, x: u32, y: u32) -> [u8; 4] {
    img.get_pixel(x, y).0
}

#[test]
fn window_starts_centered_at_nsh_size() {
    let options = super::native_options();
    assert!(options.centered, "window must start centered");
    assert_eq!(options.viewport.inner_size, Some(vec2(900.0, 510.0)));
    assert_eq!(options.viewport.min_inner_size, Some(vec2(850.0, 500.0)));
    assert_eq!(options.viewport.decorations, Some(false));
    assert_eq!(options.viewport.transparent, Some(true));
    assert!(!options.persist_window);
}

#[test]
fn pages_render_like_nsh() {
    let mut sim = Sim::new();
    let expected_texts: [&str; 5] =
        ["Title", "Search songs or artists...", "Current line", "Playback", "Version:"];
    for page in 0..=4 {
        sim.player.config.current_page = page;
        // Search needs focus for the hint to be the only text; it paints regardless.
        let output = sim.settle();
        let image = sim.snapshot(&output);
        match page {
            0 => {
                assert_eq!(px(&image, 50, 90), [39, 39, 39, 255], "sidebar panel");
                assert_eq!(px(&image, 60, 90), [20, 20, 20, 255], "page background");
                // Playing row (Love Story, index 8): y=70+8*30+15=325, raised bg.
                assert_eq!(px(&image, 60, 325), [50, 50, 50, 255], "playing row wash");
                // Progress track (unplayed part) at the panel top.
                assert_eq!(px(&image, 400, 440), [42, 42, 42, 255], "progress track");
                // Accent pause bars near the centered play/pause button.
                let accent = (455..500)
                    .flat_map(|x| (455..495).map(move |y| (x, y)))
                    .filter(|&(x, y)| px(&image, x, y) == [108, 196, 255, 255])
                    .count();
                assert!(accent > 10, "pause icon accent pixels: {accent}");
                // Rounded window corners are transparent; content corners are square.
                assert_eq!(px(&image, 1, 1)[3], 0, "top-left corner transparent");
                assert_eq!(px(&image, 898, 508)[3], 0, "bottom-right corner transparent");
                assert_eq!(px(&image, 5, 5), [39, 39, 39, 255], "inside top-left radius");
                assert_eq!(px(&image, 898, 45), [20, 20, 20, 255], "content top-right square");
                // Window-control icons sit centered in their 42x40 buttons:
                // the minus dash at (795,20) and the square outline sides.
                assert_eq!(px(&image, 795, 20), [196, 196, 196, 255], "minimize dash");
                assert!(
                    px(&image, 832, 20)[0] > 150,
                    "maximize outline at left edge: {:?}",
                    px(&image, 832, 20)
                );
            }
            1 => {
                // 2px primary underline under the search input (y=78).
                assert_eq!(px(&image, 200, 78), [108, 196, 255, 255], "search underline");
            }
            2 => {
                // Active lyric is accent-colored: scan the list for accent text pixels.
                let accent = (320..880)
                    .step_by(3)
                    .flat_map(|x| (90..130).step_by(2).map(move |y| (x, y)))
                    .filter(|&(x, y)| px(&image, x, y) == [108, 196, 255, 255])
                    .count();
                assert!(accent > 20, "active lyric accent pixels: {accent}");
            }
            _ => {}
        }
        let found = find_text(&output.shapes, expected_texts[page as usize]);
        assert!(found.is_some(), "page {page} should show {:?}", expected_texts[page as usize]);
        sim.save_snapshot(&format!("page-{page}"));
    }
}

#[test]
fn navigation_search_and_editing_guard() {
    let mut sim = Sim::new();
    sim.click(27.0, 162.0);
    assert_eq!(sim.player.config.current_page, 1);
    sim.click(200.0, 60.0);
    let output = sim.type_text("Taylor");
    assert_eq!(sim.player.query, "Taylor");
    assert_eq!(sim.player.search_results, [8]);
    assert!(find_text(&output.shapes, "1 result found").is_some());
    // Space and F3 are text input while editing, not shortcuts (NSH rule).
    sim.key(Key::Space);
    assert!(!sim.player.state.paused, "space in search must not toggle playback");
    sim.key(Key::F3);
    assert_eq!(sim.player.config.current_page, 1, "F3 while editing must not navigate");
    sim.type_text("zzzz");
    let output = sim.settle();
    assert!(find_text(&output.shapes, "0 results found").is_some());
}

#[test]
fn transport_double_click_and_steps() {
    let mut sim = Sim::new();
    sim.click(200.0, 85.0);
    assert_eq!(sim.player.current, Some(8), "single click must not play (NSH)");
    sim.double_click(200.0, 85.0);
    assert_eq!(sim.player.current, Some(0));
    assert_eq!(sim.player.selected_path.as_deref(), Some("Deadman"));
    sim.click(477.0, 476.0);
    assert!(sim.player.state.paused);
    sim.click(477.0, 476.0);
    assert!(!sim.player.state.paused);
    sim.click(528.0, 476.0);
    assert_eq!(sim.player.current, Some(1), "next follows queue order");
    sim.click(426.0, 476.0);
    assert_eq!(sim.player.current, Some(0), "previous follows queue order");
    // Mode buttons: repeat toggles InOrder<->Recursive, shuffle replaces it.
    sim.click(373.0, 476.0);
    assert_eq!(sim.player.config.play_mode, "Recursive");
    sim.click(373.0, 476.0);
    assert_eq!(sim.player.config.play_mode, "InOrder");
    sim.click(575.0, 476.0);
    assert_eq!(sim.player.config.play_mode, "Random");
    sim.click(373.0, 476.0);
    assert_eq!(sim.player.config.play_mode, "InOrder");
}

#[test]
fn keyboard_shortcuts_match_nsh() {
    let mut sim = Sim::new();
    sim.key(Key::Space);
    assert!(sim.player.state.paused);
    sim.key(Key::ArrowRight);
    assert_eq!(sim.player.position(), 28.0);
    sim.key(Key::ArrowLeft);
    assert_eq!(sim.player.position(), 13.0);
    sim.key(Key::F3);
    assert_eq!(sim.player.config.current_page, 2);
    sim.key(Key::ArrowRight);
    // On the lyrics page Right snaps to the next line past the 0.5s grace:
    // position 13 -> line at 20.
    assert_eq!(sim.player.position(), 20.0);
    sim.key(Key::F1);
    assert_eq!(sim.player.config.current_page, 0);
    sim.key(Key::ArrowDown);
    assert_eq!(sim.player.current, Some(9));
    sim.key(Key::ArrowUp);
    assert_eq!(sim.player.current, Some(8));
}

#[test]
fn sort_header_reorders_display_and_the_queue_follows_it() {
    let mut sim = Sim::new();
    sim.click(472.0, 55.0);
    assert_eq!(sim.player.config.sort_key, "BySinger");
    assert!(sim.player.config.sort_ascending);
    assert_eq!(sim.player.displayed[0], 2, "Alan Walker sorts first");
    assert_eq!(sim.player.current, Some(8), "queue index of Love Story is unchanged");
    // Next follows the displayed order, not the raw scan order.
    let position = sim.player.displayed.iter().position(|&i| i == 8).unwrap();
    let expected = sim.player.displayed[(position + 1) % sim.player.displayed.len()];
    sim.player.step(true);
    assert_eq!(sim.player.current, Some(expected));
    sim.click(472.0, 55.0);
    assert!(!sim.player.config.sort_ascending);
    assert_ne!(sim.player.displayed[0], 2);
}

#[test]
fn progress_drag_previews_then_seeks() {
    let mut sim = Sim::new();
    // Press on the track, then move to x=550 (seek target of 64..890, 236s):
    // egui reports a drag only once the pointer actually moves.
    sim.move_to(540.0, 440.0);
    sim.pass(vec![
        Event::PointerMoved(pos2(540.0, 440.0)),
        Event::PointerButton {
            pos: pos2(540.0, 440.0),
            button: PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    sim.pass(vec![Event::PointerMoved(pos2(550.0, 440.0))]);
    let preview = sim.player.drag_position.expect("drag previews a position");
    assert!((preview - 138.9).abs() < 0.6, "preview {preview}");
    assert_eq!(sim.player.state.position, 13.0, "no seek while dragging (NSH)");
    assert!(sim.player.pending_seek.is_none());
    sim.pass(vec![
        Event::PointerMoved(pos2(550.0, 440.0)),
        Event::PointerButton {
            pos: pos2(550.0, 440.0),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    let (target, _) = sim.player.pending_seek.expect("release seeks");
    assert!((target - 138.9).abs() < 0.6, "seek target {target}");
    // A plain click on the track seeks immediately.
    sim.click(800.0, 440.0);
    let (target, _) = sim.player.pending_seek.unwrap();
    assert!((target - 210.2).abs() < 0.6, "click seek {target}");
}

#[test]
fn volume_hover_drag_commits_on_release() {
    let mut sim = Sim::new();
    sim.move_to(857.0, 476.0);
    assert!(sim.player.volume_open, "hovering the speaker opens the slider");
    sim.move_to(888.0, 486.0);
    sim.pass(vec![
        Event::PointerMoved(pos2(888.0, 486.0)),
        Event::PointerButton {
            pos: pos2(888.0, 486.0),
            button: PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    sim.pass(vec![Event::PointerMoved(pos2(888.0, 466.0))]);
    let preview = sim.player.volume_preview.expect("drag previews volume");
    assert!((preview - 0.75).abs() < 0.05, "preview {preview}");
    assert_eq!(sim.player.config.volume, 0.5, "not committed while dragging");
    sim.pass(vec![
        Event::PointerMoved(pos2(888.0, 466.0)),
        Event::PointerButton {
            pos: pos2(888.0, 466.0),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    assert!((sim.player.config.volume - 0.75).abs() < 0.05);
}

#[test]
fn lyrics_click_seeks_and_double_clicks_navigate() {
    let mut sim = Sim::new();
    // Double-click the clock on the gallery -> lyrics page.
    sim.double_click(710.0, 476.0);
    assert_eq!(sim.player.config.current_page, 2);
    // Click the second lyric row (line at 10s): list starts x~320, rows at y=84+.
    sim.click(610.0, 104.0);
    let (target, _) = sim.player.pending_seek.expect("lyric click seeks");
    assert_eq!(target, 10.0);
    assert_eq!(sim.player.config.current_page, 2, "single lyric click stays");
    // Pause like a human between actions: three clicks inside egui's
    // double-click window would count as a triple-click, not a double.
    sim.advance(0.4);
    // Double-click the artwork background -> back to gallery.
    sim.double_click(180.0, 200.0);
    assert_eq!(sim.player.config.current_page, 0);
}

#[test]
fn settings_toggles_theme_and_language() {
    let mut sim = Sim::new();
    sim.player.config.follow_system_theme = true;
    sim.click(27.0, 438.0);
    assert_eq!(sim.player.config.current_page, 3);
    // Spectrum checkbox row (Playback card: title/divider/label/path, then the row at y=183).
    sim.click(150.0, 192.0);
    assert!(!sim.player.config.show_spectrum);
    sim.click(150.0, 192.0);
    assert!(sim.player.config.show_spectrum);
    // Uncheck follow-system, then the title-bar toggle flips the theme.
    sim.click(150.0, 406.0);
    assert!(!sim.player.config.follow_system_theme);
    assert!(!sim.player.config.light_ui, "unfollowing pins the current (dark) scheme");
    sim.click(752.0, 20.0);
    assert!(sim.player.config.light_ui);
    // Language: the zh segment of the Appearance card.
    sim.click(283.0, 462.0);
    assert_eq!(sim.player.config.lang, "zh");
    let output = sim.settle();
    assert!(find_text(&output.shapes, "语言").is_some(), "settings relabel in Chinese");
    // Expand the sidebar (labels fade in over 120ms) and check its labels too.
    sim.click(27.0, 67.0);
    sim.advance(0.15);
    let output = sim.settle();
    assert!(find_text(&output.shapes, "曲库").is_some(), "sidebar relabels in Chinese");
}

#[test]
fn context_menu_opens_edit_and_delete_then_cancels() {
    let mut sim = Sim::new();
    sim.right_click(200.0, 145.0);
    let output = sim.settle();
    let edit_at = find_text(&output.shapes, "Edit metadata…").expect("context menu paints");
    sim.click(edit_at.x, edit_at.y);
    assert_eq!(sim.player.dialog.as_ref().map(|d| d.kind), Some(super::editor::Kind::Edit));
    assert_eq!(sim.player.dialog.as_ref().unwrap().title, "Faded");
    let output = sim.settle();
    let cancel_at = find_text(&output.shapes, "Cancel").expect("edit dialog paints");
    sim.click(cancel_at.x, cancel_at.y);
    assert!(sim.player.dialog.is_none());
    // Delete path.
    sim.right_click(200.0, 145.0);
    let output = sim.settle();
    let delete_at = find_text(&output.shapes, "Delete song…").expect("context menu paints again");
    sim.click(delete_at.x, delete_at.y);
    assert_eq!(sim.player.dialog.as_ref().map(|d| d.kind), Some(super::editor::Kind::Delete));
    let output = sim.settle();
    assert!(find_text(&output.shapes, "Delete this song?").is_some());
    let cancel_at = find_text(&output.shapes, "Cancel").expect("delete dialog paints");
    sim.click(cancel_at.x, cancel_at.y);
    assert!(sim.player.dialog.is_none());
    assert_eq!(sim.player.tracks.len(), 12);
}

#[test]
fn close_hover_is_square_red_and_close_exits() {
    let mut sim = Sim::new();
    sim.move_to(879.0, 20.0);
    let output = sim.settle();
    let image = sim.snapshot(&output);
    assert_eq!(px(&image, 890, 1), [232, 17, 35, 255], "Windows-red close hover");
    let output = sim.click(879.0, 20.0);
    let commands = &output.viewport_output[&egui::ViewportId::ROOT].commands;
    assert!(
        commands.iter().any(|c| matches!(c, egui::ViewportCommand::Close)),
        "close without tray exits: {commands:?}"
    );
}

#[test]
fn sidebar_animation_eases_like_nsh() {
    let mut sim = Sim::new();
    sim.click(27.0, 67.0);
    assert!(sim.player.config.sidebar_expanded);
    assert!(sim.player.sidebar_anim.is_some());
    sim.advance(0.1);
    sim.settle();
    assert!(
        (sim.player.sidebar_width - 181.75).abs() < 0.6,
        "100ms ease-out width {}",
        sim.player.sidebar_width
    );
    assert!(sim.player.sidebar_labels > 0.99);
    sim.advance(0.15);
    sim.settle();
    assert_eq!(sim.player.sidebar_width, 200.0);
    assert!(sim.player.sidebar_anim.is_none());
}

#[test]
fn light_theme_and_maximized_corners() {
    let mut sim = Sim::new();
    sim.player.config.light_ui = true;
    let output = sim.settle();
    let image = sim.snapshot(&output);
    assert_eq!(px(&image, 50, 90), [245, 245, 246, 255], "light sidebar panel");
    assert_eq!(px(&image, 60, 90), [255, 255, 255, 255], "light page background");
    sim.save_snapshot("light");
    // Maximized: window corners go square (panel reaches the corner).
    let mut sim = Sim::new();
    sim.maximized = true;
    let output = sim.settle();
    let image = sim.snapshot(&output);
    assert_eq!(px(&image, 1, 1), [39, 39, 39, 255], "maximized corner is square");
    sim.save_snapshot("maximized");
}

impl Sim {
    fn wheel(&mut self, x: f32, y: f32, dy: f32) -> egui::FullOutput {
        self.move_to(x, y);
        self.pass(vec![Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(0.0, dy),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: egui::Modifiers::default(),
        }])
    }

    fn commands(output: &egui::FullOutput) -> Vec<egui::ViewportCommand> {
        output.viewport_output[&egui::ViewportId::ROOT].commands.clone()
    }
}

#[test]
fn titlebar_drag_maximize_minimize() {
    let mut sim = Sim::new();
    // Dragging the title area moves the window (StartDrag command).
    sim.move_to(300.0, 20.0);
    sim.pass(vec![
        Event::PointerMoved(pos2(300.0, 20.0)),
        Event::PointerButton {
            pos: pos2(300.0, 20.0),
            button: PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    let output = sim.pass(vec![Event::PointerMoved(pos2(350.0, 34.0))]);
    assert!(
        Sim::commands(&output).iter().any(|c| matches!(c, egui::ViewportCommand::StartDrag)),
        "title drag should start a window drag"
    );
    sim.pass(vec![
        Event::PointerMoved(pos2(350.0, 34.0)),
        Event::PointerButton {
            pos: pos2(350.0, 34.0),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    // Double-click toggles maximize; minimize button minimizes.
    sim.advance(0.4);
    let output = sim.double_click(300.0, 20.0);
    assert!(
        Sim::commands(&output).iter().any(|c| matches!(c, egui::ViewportCommand::Maximized(true))),
        "double-click title bar maximizes"
    );
    // The OS reports the maximized state back through the viewport info.
    sim.maximized = true;
    sim.advance(0.4);
    let output = sim.double_click(300.0, 20.0);
    assert!(
        Sim::commands(&output).iter().any(|c| matches!(c, egui::ViewportCommand::Maximized(false))),
        "second double-click unmaximizes"
    );
    sim.maximized = false;
    let output = sim.click(795.0, 20.0);
    assert!(
        Sim::commands(&output).iter().any(|c| matches!(c, egui::ViewportCommand::Minimized(true))),
        "minimize button minimizes"
    );
    let output = sim.click(837.0, 20.0);
    assert!(
        Sim::commands(&output).iter().any(|c| matches!(c, egui::ViewportCommand::Maximized(true))),
        "maximize button maximizes"
    );
}

#[test]
fn sidebar_all_destinations_and_toggle() {
    let mut sim = Sim::new();
    for (y, page) in [(119.0, 0), (162.0, 1), (205.0, 2), (438.0, 3), (481.0, 4)] {
        sim.click(27.0, y);
        assert_eq!(sim.player.config.current_page, page, "nav at y={y}");
    }
    sim.click(27.0, 119.0);
    assert_eq!(sim.player.config.current_page, 0);
    sim.click(27.0, 67.0);
    assert!(sim.player.config.sidebar_expanded);
    sim.advance(0.25);
    sim.settle();
    assert_eq!(sim.player.sidebar_width, 200.0);
    sim.click(27.0, 67.0);
    assert!(!sim.player.config.sidebar_expanded);
    sim.advance(0.25);
    sim.settle();
    assert_eq!(sim.player.sidebar_width, 54.0);
}

#[test]
fn gallery_wheel_hover_and_scrollbar_drag() {
    let mut player = fixture();
    player.tracks = (0..100)
        .map(|i| SongInfo {
            song_name: format!("Song {i}"),
            singer: "Artist".into(),
            duration: "03:00".into(),
            song_path: format!("song{i}"),
            duration_secs: 180.0,
            ..SongInfo::default()
        })
        .collect();
    player.current = Some(8);
    player.recompute_displayed();
    let mut sim = Sim::with_player(player);
    sim.wheel(400.0, 200.0, -300.0);
    assert_eq!(sim.player.gallery_offset, 300.0);
    sim.wheel(400.0, 200.0, -100_000.0);
    assert_eq!(sim.player.gallery_offset, 2632.0, "offset clamps to content minus viewport");
    sim.wheel(400.0, 200.0, 100_000.0);
    assert_eq!(sim.player.gallery_offset, 0.0);
    // Hovering a non-playing row paints the song-hover wash (#2A2A2C).
    sim.move_to(200.0, 85.0);
    let output = sim.settle();
    let image = sim.snapshot(&output);
    assert_eq!(px(&image, 60, 85), [42, 42, 44, 255], "hovered row wash");
    // The overflow scrollbar thumb is visible at the top when offset is 0
    // (4px wide at the list's right edge, fg at 38% over the page color).
    assert!(px(&image, 898, 75)[0] > 80, "gallery thumb at top: {:?}", px(&image, 898, 75));
    // At maximum offset the thumb sits at the bottom of the list.
    sim.player.gallery_offset = 2632.0;
    let output = sim.settle();
    let image = sim.snapshot(&output);
    assert!(px(&image, 898, 435)[0] > 80, "thumb reaches the bottom at max offset");
    assert_eq!(px(&image, 898, 75), [20, 20, 20, 255], "thumb leaves the top at max offset");
    sim.player.gallery_offset = 0.0;
    sim.settle();
    // Dragging the 4px scrollbar thumb scrolls proportionally.
    sim.move_to(898.0, 80.0);
    sim.pass(vec![
        Event::PointerMoved(pos2(898.0, 80.0)),
        Event::PointerButton {
            pos: pos2(898.0, 80.0),
            button: PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    sim.pass(vec![Event::PointerMoved(pos2(898.0, 180.0))]);
    assert!(sim.player.gallery_offset > 600.0, "thumb drag scrolls: {}", sim.player.gallery_offset);
    sim.pass(vec![
        Event::PointerMoved(pos2(898.0, 180.0)),
        Event::PointerButton {
            pos: pos2(898.0, 180.0),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    assert_eq!(sim.player.current, Some(8), "scrollbar drag must not play a row");
    // The search results list shows the same thumb when it overflows.
    sim.click(27.0, 162.0);
    sim.click(200.0, 60.0);
    sim.type_text("Song");
    let output = sim.settle();
    let image = sim.snapshot(&output);
    assert!(px(&image, 898, 110)[0] > 80, "search thumb at top: {:?}", px(&image, 898, 110));
    sim.save_snapshot("gallery-overflow");
}

#[test]
fn scrollbar_barely_overflowing_list() {
    // 13 rows x 30px = 390px of content in a 368px viewport: the thumb is
    // proportionally large (368*368/390 ≈ 347px) and stops above the bottom.
    let mut player = fixture();
    player.tracks = (0..13)
        .map(|i| SongInfo {
            song_name: format!("Song {i}"),
            singer: "Artist".into(),
            duration: "03:00".into(),
            song_path: format!("song{i}"),
            duration_secs: 180.0,
            ..SongInfo::default()
        })
        .collect();
    player.current = Some(8);
    player.recompute_displayed();
    let mut sim = Sim::with_player(player);
    let output = sim.settle();
    let image = sim.snapshot(&output);
    assert!(px(&image, 898, 100)[0] > 80, "thumb covers the top: {:?}", px(&image, 898, 100));
    assert_eq!(px(&image, 898, 430), [20, 20, 20, 255], "thumb ends above the list bottom");
}

#[test]
fn search_clear_button_and_blank_blur() {
    let mut sim = Sim::new();
    sim.click(27.0, 162.0);
    sim.click(200.0, 60.0);
    sim.type_text("Taylor");
    assert_eq!(sim.player.search_results, [8]);
    sim.click(876.0, 60.0);
    assert_eq!(sim.player.query, "");
    let output = sim.settle();
    assert!(find_text(&output.shapes, "Search songs or artists...").is_some());
    // Re-focus, type, then click the blank area below the header: focus is
    // handed back (NSH), so Space becomes a shortcut again.
    sim.click(200.0, 60.0);
    sim.type_text("ab");
    sim.click(400.0, 300.0);
    sim.settle();
    sim.key(Key::Space);
    assert!(sim.player.state.paused, "space toggles after blank-area blur");
    assert_eq!(sim.player.query, "ab");
}

#[test]
fn lyrics_autoscroll_manual_wheel_and_row_hover() {
    let mut player = fixture();
    player.details = Arc::new(media::Details {
        lines: (0..100).map(|i| (i as f32 * 10.0, format!("Line {i}"))).collect(),
        ..Default::default()
    });
    player.config.current_page = 2;
    player.state.position = 555.0;
    player.state.paused = false;
    let mut sim = Sim::with_player(player);
    sim.settle();
    assert_eq!(sim.player.lyrics_offset, 2000.0, "auto-scroll puts active-5 on top");
    // Leave the 350ms programmatic-scroll ignore window NSH sets on auto-scroll.
    sim.advance(0.4);
    sim.wheel(600.0, 200.0, -120.0);
    assert_eq!(sim.player.lyrics_offset, 2120.0);
    // NSH's observeLyricsScroll needs a second changed offset to call it manual.
    sim.wheel(600.0, 200.0, -10.0);
    assert_eq!(sim.player.lyrics_offset, 2130.0);
    assert!(sim.player.lyrics_manual_until > sim.t + 4.0, "manual scroll suppresses auto-scroll");
    sim.player.state.position = 605.0;
    sim.settle();
    assert_eq!(sim.player.lyrics_offset, 2130.0, "no auto-scroll during manual window");
    // Hovering a lyric row paints the quiet song-hover wash.
    sim.move_to(600.0, 64.0);
    let output = sim.settle();
    let image = sim.snapshot(&output);
    assert_eq!(px(&image, 330, 64), [42, 42, 44, 255], "hovered lyric wash");
    assert!(
        px(&image, 898, 300)[0] > 80,
        "lyrics thumb tracks the offset: {:?}",
        px(&image, 898, 300)
    );
    // Double-clicking a lyric row keeps the lyrics page (NSH); the seek
    // itself may re-autoscroll between the clicks, so only the page is pinned.
    sim.advance(6.0);
    sim.double_click(600.0, 64.0);
    assert_eq!(sim.player.config.current_page, 2);
}

#[test]
fn progress_bubble_and_song_info_double_click() {
    let mut sim = Sim::new();
    sim.move_to(540.0, 440.0);
    sim.pass(vec![
        Event::PointerMoved(pos2(540.0, 440.0)),
        Event::PointerButton {
            pos: pos2(540.0, 440.0),
            button: PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    let output = sim.pass(vec![Event::PointerMoved(pos2(550.0, 440.0))]);
    let image = sim.snapshot(&output);
    assert_eq!(px(&image, 550, 410), [39, 39, 39, 255], "thumb time bubble while dragging");
    sim.pass(vec![
        Event::PointerMoved(pos2(550.0, 440.0)),
        Event::PointerButton {
            pos: pos2(550.0, 440.0),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    let output = sim.settle();
    let image = sim.snapshot(&output);
    assert_eq!(px(&image, 550, 410), [20, 20, 20, 255], "bubble hides after release");
    sim.advance(0.4);
    sim.double_click(200.0, 476.0);
    assert_eq!(sim.player.config.current_page, 2, "song-info double-click opens lyrics");
}

#[test]
fn volume_leave_and_drag_outside() {
    let mut sim = Sim::new();
    sim.move_to(857.0, 476.0);
    assert!(sim.player.volume_open);
    sim.move_to(400.0, 476.0);
    assert!(!sim.player.volume_open, "leaving the corner hides the slider");
    sim.move_to(857.0, 476.0);
    assert!(sim.player.volume_open);
    sim.move_to(888.0, 486.0);
    sim.pass(vec![
        Event::PointerMoved(pos2(888.0, 486.0)),
        Event::PointerButton {
            pos: pos2(888.0, 486.0),
            button: PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    sim.pass(vec![Event::PointerMoved(pos2(700.0, 300.0))]);
    assert!(sim.player.volume_open, "slider stays up while dragging outside");
    assert_eq!(sim.player.config.volume, 0.5, "not committed yet");
    sim.pass(vec![
        Event::PointerMoved(pos2(700.0, 300.0)),
        Event::PointerButton {
            pos: pos2(700.0, 300.0),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    assert_eq!(sim.player.config.volume, 1.0, "release above the slider clamps to full");
    assert!(!sim.player.volume_open, "slider hides after an outside release");
}

#[test]
fn settings_browse_hover_tray_and_languages() {
    let mut player = fixture();
    player.config.follow_system_theme = true;
    let mut sim = Sim::with_player(player);
    sim.click(27.0, 438.0);
    assert_eq!(sim.player.config.current_page, 3);
    // Browse button hover wash (button face #2B2B2B -> raised #323232).
    let raised = |sim: &mut Sim| {
        let output = sim.settle();
        let image = sim.snapshot(&output);
        let mut count = 0;
        for x in 790..860 {
            for y in 145..170 {
                if px(&image, x, y) == [50, 50, 50, 255] {
                    count += 1;
                }
            }
        }
        count
    };
    assert!(raised(&mut sim) <= 2, "no hover wash before hovering Browse");
    sim.move_to(825.0, 157.0);
    assert!(raised(&mut sim) > 200, "hover wash paints the Browse button");
    // Close-to-tray checkbox toggles both ways.
    sim.click(150.0, 299.0);
    assert!(sim.player.config.close_to_tray);
    sim.click(150.0, 299.0);
    assert!(!sim.player.config.close_to_tray);
    // Follow-system pins the current scheme when turned off.
    sim.click(150.0, 406.0);
    assert!(!sim.player.config.follow_system_theme);
    // Every language segment selects its language.
    for (code, x) in
        [("en", 154.0), ("zh", 283.0), ("es", 412.0), ("fr", 541.0), ("de", 670.0), ("ru", 799.0)]
    {
        sim.click(x, 462.0);
        assert_eq!(sim.player.language(), code, "language segment {code}");
    }
    // Settings content (475px) barely overflows the 470px pane: thumb shows.
    let output = sim.settle();
    let image = sim.snapshot(&output);
    assert!(px(&image, 898, 100)[0] > 80, "settings thumb: {:?}", px(&image, 898, 100));
}

#[test]
fn dialogs_keyboard_validation_and_delete_error() {
    let mut sim = Sim::new();
    sim.right_click(200.0, 145.0);
    let output = sim.settle();
    let edit_at = find_text(&output.shapes, "Edit metadata…").expect("menu");
    sim.click(edit_at.x, edit_at.y);
    assert_eq!(sim.player.dialog.as_ref().map(|d| d.kind), Some(super::editor::Kind::Edit));
    // Focus the title field and type; shortcuts stay suppressed while editing.
    sim.click(300.0, 115.0);
    sim.type_text("X");
    let title = sim.player.dialog.as_ref().unwrap().title.clone();
    assert!(title.starts_with("Faded") && title.len() == 6, "typed into title: {title}");
    sim.key(Key::Space);
    assert!(!sim.player.state.paused, "space edits text, never toggles in a dialog");
    sim.key(Key::F1);
    assert_eq!(sim.player.config.current_page, 0);
    // Empty title -> validation error, dialog stays open.
    sim.player.dialog.as_mut().unwrap().title.clear();
    let output = sim.settle();
    let save_at = find_text(&output.shapes, "Save").expect("save button");
    sim.click(save_at.x, save_at.y);
    let output = sim.settle();
    assert!(find_text(&output.shapes, "Title and artist are required.").is_some());
    assert_eq!(sim.player.dialog.as_ref().map(|d| d.kind), Some(super::editor::Kind::Edit));
    let cancel_at = find_text(&output.shapes, "Cancel").expect("cancel button");
    sim.click(cancel_at.x, cancel_at.y);
    assert!(sim.player.dialog.is_none());
    // Delete confirm on a missing file surfaces the worker error, no crash.
    sim.right_click(200.0, 145.0);
    let output = sim.settle();
    let delete_at = find_text(&output.shapes, "Delete song…").expect("menu again");
    sim.click(delete_at.x, delete_at.y);
    let output = sim.settle();
    let confirm_at = find_text(&output.shapes, "Delete song").expect("confirm button");
    sim.click(confirm_at.x, confirm_at.y);
    // The delete runs on a real worker thread while `advance` only moves
    // virtual time, so wait on the wall clock: on slow CI runners the
    // worker needs more real time than 40 instant virtual frames give it.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while sim.player.dialog.is_some() && std::time::Instant::now() < deadline {
        sim.advance(0.05);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    // NSH: a failed delete closes the dialog and reports via the error toast.
    assert!(sim.player.dialog.is_none(), "delete dialog closes on error");
    assert!(
        sim.player.page_error.contains("os error"),
        "remove failure rides the page error: {:?}",
        sim.player.page_error
    );
    let output = sim.settle();
    assert!(find_text(&output.shapes, "os error").is_some(), "error toast paints the failure");
}

#[test]
fn error_toast_click_dismisses() {
    let mut sim = Sim::new();
    sim.player.state.error = "boom happened".into();
    let output = sim.settle();
    let at = find_text(&output.shapes, "boom happened").expect("error toast paints");
    sim.click(at.x, at.y);
    assert_eq!(sim.player.state.error, "");
    let output = sim.settle();
    assert!(find_text(&output.shapes, "boom happened").is_none());
}

#[test]
fn tab_focus_never_steals_space_or_enter() {
    let mut sim = Sim::new();
    for _ in 0..6 {
        sim.key(Key::Tab);
    }
    sim.key(Key::Enter);
    assert_eq!(
        sim.player.config.current_page, 0,
        "Enter activates nothing (NSH pointers-only chrome)"
    );
    assert_eq!(sim.player.current, Some(8));
    sim.key(Key::Space);
    assert!(sim.player.state.paused, "Space is always the play/pause shortcut outside text fields");
}

#[test]
fn escape_closes_context_menu() {
    let mut sim = Sim::new();
    sim.right_click(200.0, 145.0);
    let output = sim.settle();
    assert!(find_text(&output.shapes, "Edit metadata…").is_some());
    sim.key(Key::Escape);
    let output = sim.settle();
    assert!(sim.player.menu_request.is_none());
    assert!(find_text(&output.shapes, "Edit metadata…").is_none());
}

#[test]
fn about_page_hover_is_harmless() {
    let mut sim = Sim::new();
    sim.click(27.0, 481.0);
    assert_eq!(sim.player.config.current_page, 4);
    let output = sim.settle();
    let link_at = find_text(&output.shapes, "egui").expect("about link paints");
    // Hover only: actually clicking would launch the system browser, which
    // is outside what a headless pass may do.
    sim.move_to(link_at.x, link_at.y);
    sim.settle();
    assert_eq!(sim.player.config.current_page, 4);
}

#[test]
fn spectrum_and_volume_match_nsh() {
    let mut sim = Sim::new();
    // Flat spectrum: every bar 0.5 -> 30px tall from the pane bottom, the
    // middle 50% of the pane width, accent at 30% over the page color.
    sim.player.state.spectrum = vec![0.5; 48];
    let output = sim.settle();
    let image = sim.snapshot(&output);
    let blended = px(&image, 481, 500);
    assert!(
        (i32::from(blended[0]) - 46).abs() <= 3
            && (i32::from(blended[1]) - 73).abs() <= 3
            && (i32::from(blended[2]) - 90).abs() <= 3,
        "bar pixel is accent at 30% over page: {blended:?}"
    );
    assert_eq!(px(&image, 481, 475), [20, 20, 20, 255], "above the 30px bars is page");
    assert!(px(&image, 270, 485)[0] > 40, "first bars reach into the band");
    assert_eq!(px(&image, 695, 485), [20, 20, 20, 255], "right of the 50% band is page");
    assert_eq!(px(&image, 260, 485), [20, 20, 20, 255], "left of the 50% band is page");
    // Adjacent bars tile seamlessly (whole-point edges): no dark AA seams
    // anywhere across the band at bar-body height.
    for x in 270..685 {
        assert!(px(&image, x, 500)[0] > 35, "seam at x={x}: {:?}", px(&image, x, 500));
    }
    // The overlay sits at the pane bottom on every page (here: lyrics).
    sim.player.config.current_page = 2;
    let output = sim.settle();
    let image = sim.snapshot(&output);
    assert!(px(&image, 481, 500)[0] > 40, "spectrum overlays the lyrics page too");
    sim.player.config.current_page = 0;
    // Hidden when the setting is off.
    sim.player.config.show_spectrum = false;
    let output = sim.settle();
    let image = sim.snapshot(&output);
    assert_eq!(px(&image, 481, 500), [20, 20, 20, 255], "no bars when spectrum is off");
    sim.player.config.show_spectrum = true;

    // Volume slider: hidden until the corner is hovered.
    let output = sim.settle();
    let image = sim.snapshot(&output);
    assert_eq!(px(&image, 888, 458), [20, 20, 20, 255], "no slider track before hover");
    let icon_accent = |image: &image::RgbaImage| {
        (848..868)
            .flat_map(|x| (466..486).map(move |y| (x, y)))
            .filter(|&(x, y)| px(image, x, y) == [108, 196, 255, 255])
            .count()
    };
    assert_eq!(icon_accent(&image), 0, "icon is muted (#C4C4C4) when not hovered");
    sim.move_to(857.0, 476.0);
    let output = sim.settle();
    let image = sim.snapshot(&output);
    // NSH geometry: slider 20x40 at cell right-2px, top+14px; track 4px wide
    // full height in track color, played part from the bottom in accent.
    assert_eq!(px(&image, 888, 458), [42, 42, 42, 255], "track top is track color");
    assert_eq!(px(&image, 888, 494), [108, 196, 255, 255], "played part reaches the bottom");
    assert_eq!(px(&image, 888, 476), [108, 196, 255, 255], "thumb center at value 0.5");
    assert_eq!(px(&image, 888, 468), [42, 42, 42, 255], "track continues above the thumb");
    assert_eq!(px(&image, 880, 470), [20, 20, 20, 255], "left of the track is page");
    assert!(icon_accent(&image) > 0, "icon turns accent while hovered");
    sim.save_snapshot("volume-open");
    assert!(sim.player.volume_open);
}

fn hundred_line_player() -> Player {
    let mut player = fixture();
    player.state.duration = 990.0;
    player.details = Arc::new(media::Details {
        lines: (0..100).map(|i| (i as f32 * 10.0, format!("Line {i}"))).collect(),
        ..Default::default()
    });
    player
}

#[test]
fn lyrics_navigate_resets_scroll_when_paused() {
    let mut player = hundred_line_player();
    player.state.position = 555.0;
    player.state.paused = true;
    let mut sim = Sim::with_player(player);
    sim.player.lyrics_offset = 999.0;
    sim.click(27.0, 205.0);
    assert_eq!(sim.player.config.current_page, 2);
    assert_eq!(sim.player.lyrics_offset, 2000.0, "mount scrolls to active-5 even paused");
    assert_eq!(sim.player.last_auto_lyric, -1);
}

#[test]
fn autoscroll_uses_reported_position() {
    let mut player = hundred_line_player();
    player.config.current_page = 2;
    player.state.position = 100.0;
    player.state.paused = false;
    let mut sim = Sim::with_player(player);
    sim.settle();
    assert_eq!(sim.player.lyrics_offset, 200.0, "active 10 -> offset 200");
    sim.player.seek_to(500.0);
    sim.settle();
    assert_eq!(sim.player.position(), 500.0, "highlight follows the pending seek");
    assert_eq!(sim.player.lyrics_offset, 200.0, "scroll still follows the reported position");
    sim.player.state.position = 505.0;
    sim.settle();
    assert_eq!(sim.player.lyrics_offset, 1800.0, "scroll catches up as playback reports");
}

#[test]
fn autoscroll_to_first_line() {
    let mut player = hundred_line_player();
    player.config.current_page = 2;
    player.state.position = 5.0;
    player.state.paused = false;
    let mut sim = Sim::with_player(player);
    sim.player.lyrics_offset = 500.0;
    sim.settle();
    assert_eq!(sim.player.lyrics_offset, 0.0, "active line 0 scrolls back to the top");
}

#[test]
fn lyrics_thumb_drag_marks_manual_scroll() {
    let mut player = hundred_line_player();
    player.config.current_page = 2;
    player.state.paused = true;
    let mut sim = Sim::with_player(player);
    sim.move_to(898.0, 60.0);
    sim.pass(vec![
        Event::PointerMoved(pos2(898.0, 60.0)),
        Event::PointerButton {
            pos: pos2(898.0, 60.0),
            button: PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    sim.pass(vec![Event::PointerMoved(pos2(898.0, 160.0))]);
    assert!(sim.player.lyrics_offset > 0.0, "thumb drag scrolls: {}", sim.player.lyrics_offset);
    assert!(
        sim.player.lyrics_manual_until > sim.t + 4.0,
        "a scrollbar drag counts as manual scrolling (5s suppression)"
    );
    sim.pass(vec![
        Event::PointerMoved(pos2(898.0, 160.0)),
        Event::PointerButton {
            pos: pos2(898.0, 160.0),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::default(),
        },
    ]);
}

#[test]
fn details_arrival_on_lyrics_page_initial_scroll() {
    let mut player = fixture();
    player.details = Arc::new(media::Details::default());
    player.config.current_page = 2;
    player.state.position = 555.0;
    player.state.paused = true;
    let mut sim = Sim::with_player(player);
    let (tx, rx) = mpsc::channel();
    tx.send((
        "Love Story".to_owned(),
        Arc::new(media::Details {
            lines: (0..100).map(|i| (i as f32 * 10.0, format!("Line {i}"))).collect(),
            ..Default::default()
        }),
    ))
    .unwrap();
    sim.player.details_rx = Some(rx);
    sim.settle();
    assert_eq!(sim.player.lyrics_offset, 2000.0, "fresh lyrics mount at active-5");
}

#[test]
fn edit_success_reloads_current_details() {
    let nonce =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("zeedle-egui-edit-{nonce}"));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("song.wav");
    let mut wav = b"RIFF".to_vec();
    wav.extend(8036u32.to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend([1, 0, 1, 0]);
    wav.extend(8000u32.to_le_bytes().repeat(2));
    wav.extend([1, 0, 8, 0]);
    wav.extend(b"data");
    wav.extend(8000u32.to_le_bytes());
    wav.extend([128; 8000]);
    std::fs::write(&path, &wav).unwrap();
    let path_str = path.to_string_lossy().into_owned();

    let mut player = fixture();
    player.tracks = vec![zeedle_core::library::read_song(&path).unwrap()];
    player.recompute_displayed();
    player.current = Some(0);
    player.selected_path = Some(path_str.clone());
    player.details_path = Some(path_str.clone());
    player.config.song_dir = dir.clone();
    let mut sim = Sim::with_player(player);

    let (tx, rx) = mpsc::channel();
    tx.send(String::new()).unwrap();
    sim.player.dialog = Some(super::editor::Dialog {
        kind: super::editor::Kind::Edit,
        path: path.clone(),
        title: "New title".into(),
        busy: true,
        result_rx: Some(rx),
        ..Default::default()
    });
    sim.settle();
    sim.settle();
    assert!(sim.player.dialog.is_none(), "successful edit closes the dialog");
    assert_eq!(
        sim.player.details_path.as_deref(),
        Some(path_str.as_str()),
        "current track details are refetched after editing it"
    );
    for _ in 0..40 {
        sim.advance(0.05);
        if sim.player.details_rx.is_none() && sim.player.scan_rx.is_none() {
            break;
        }
    }
    assert_eq!(sim.player.current, Some(0), "refresh keeps the edited track current");
    assert_eq!(sim.player.details_path.as_deref(), Some(path_str.as_str()));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Regenerates `assets/gui-egui.png` (the README screenshot) at the same
/// moment as the NSH screenshot: Love Story highlighted, 00:15 / 03:56,
/// quiet spectrum mound, same song artwork.
#[test]
fn readme_screenshot_shows_playing_progress_and_spectrum() {
    let mut player = fixture();
    player.state.position = 15.0;
    player.state.duration = 236.0;
    player.state.paused = false;
    // Spectrum bars measured from the NSH screenshot itself (contiguous
    // bar height from the pane bottom at each bar's center), so the two
    // README screenshots show the same waveform at the same moment. The
    // running app draws the identical values from the shared core FFT.
    let nsh_shot_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../assets/gui-nsh.png");
    let nsh_spectrum = {
        let shot = image::open(&nsh_shot_path).unwrap().to_rgba8();
        let sx = shot.width() as f32 / 900.0;
        let sy = shot.height() as f32 / 510.0;
        let is_bar = |px: &image::Rgba<u8>| {
            (30..=80).contains(&px[0]) && px[2] > px[0] + 25 && px[1] > px[0] + 10
        };
        (0..48)
            .map(|i| {
                let cx = 265.5 + (i as f32 + 0.5) * (423.0 / 48.0);
                // Max over nearby columns: the pause icon occludes the
                // center bars, but its gap column reveals the true peak.
                let mut best_top = 510.0f32;
                for probe in [
                    cx - 4.0,
                    cx - 3.0,
                    cx - 2.0,
                    cx - 1.0,
                    cx,
                    cx + 1.0,
                    cx + 2.0,
                    cx + 3.0,
                    cx + 4.0,
                ] {
                    let fx = (probe * sx) as u32;
                    let mut top = 510.0f32;
                    // Start just above the window's bottom edge row.
                    let fy0 = ((509.0 * sy) as i32).min(shot.height() as i32 - 1);
                    for fy in (0..=fy0).rev() {
                        if fy < (440.0 * sy) as i32 {
                            break;
                        }
                        if is_bar(shot.get_pixel(fx, fy as u32)) {
                            top = fy as f32 / sy;
                        } else {
                            break;
                        }
                    }
                    best_top = best_top.min(top);
                }
                ((510.0 - best_top) / 60.0).clamp(0.0, 1.0)
            })
            .collect::<Vec<f32>>()
    };
    let peak_v = nsh_spectrum.iter().copied().fold(0.0f32, f32::max);
    assert!(peak_v > 0.5, "measured NSH spectrum has a real peak: {peak_v}");
    let spectrum = nsh_spectrum;
    player.state.spectrum = spectrum.clone();
    // The same embedded cover the NSH screenshot shows, cropped from it at
    // runtime (the player-panel artwork region), so both screenshots carry
    // the same song artwork through the same decode path as a real file.
    let nsh_shot = image::open(&nsh_shot_path).unwrap();
    let sx = nsh_shot.width() as f32 / 900.0;
    let sy = nsh_shot.height() as f32 / 510.0;
    let crop = nsh_shot.crop_imm(
        (64.0 * sx) as u32,
        (456.0 * sy) as u32,
        (40.0 * sx).round() as u32,
        (40.0 * sy).round() as u32,
    );
    let mut cover_bytes = Vec::new();
    crop.write_to(&mut std::io::Cursor::new(&mut cover_bytes), image::ImageFormat::Png).unwrap();
    player.details = Arc::new(media::Details {
        cover: Some(Arc::new(cover_bytes)),
        lines: player.details.lines.clone(),
        ..Default::default()
    });
    let mut sim = Sim::with_player(player);
    let output = sim.settle();
    let image = sim.snapshot(&output);
    // Playing row: Love Story (index 8) raised wash + accent text.
    assert_eq!(px(&image, 60, 325), [50, 50, 50, 255], "playing row wash");
    let mut accent_text = 0;
    for x in (54..900).step_by(2) {
        for y in (310..340).step_by(2) {
            if px(&image, x, y) == [108, 196, 255, 255] {
                accent_text += 1;
            }
        }
    }
    assert!(accent_text > 20, "playing row accent text pixels: {accent_text}");
    assert!(find_text(&output.shapes, "Love Story - Taylor Swift").is_some());
    assert!(find_text(&output.shapes, "00:15 / 03:56").is_some());
    // Progress at 15s of 236s: thumb center x = 64 + 826*15/236 ~= 116,
    // the same geometry the NSH screenshot measures.
    assert_eq!(px(&image, 90, 440), [108, 196, 255, 255], "played progress");
    assert_eq!(px(&image, 116, 440), [108, 196, 255, 255], "thumb at 15s of 236s");
    assert_eq!(px(&image, 200, 440), [42, 42, 42, 255], "unplayed track");
    // Spectrum: the tallest real-FFT bar reaches up from the pane bottom,
    // and above the edge bar's top is plain page.
    let peak_i = spectrum
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map_or(0, |(i, _)| i);
    let peak_x = (265.5 + (peak_i as f32 + 0.5) * (423.0 / 48.0)) as i32;
    assert!(
        px(&image, peak_x as u32, 507)[0] > 35,
        "peak bar pixel: {:?}",
        px(&image, peak_x as u32, 507)
    );
    let edge_top = 510.0 - spectrum[0] * 60.0;
    let above_y = ((edge_top - 4.0) as i32).clamp(460, 509) as u32;
    assert_eq!(px(&image, 270, above_y), [20, 20, 20, 255], "above the edge bar is page");
    // Broadband content keeps the outermost bars present across the full
    // band, as in the NSH shot (its band spans 266..687 at the bottom row).
    assert!(px(&image, 270, 509)[0] > 35, "edge bars are present across the band");
    // Player-panel artwork is the song's embedded cover (same crop the
    // NSH screenshot shows; skin/hair tones at its center, sampled there).
    let cover_px = px(&image, 84, 476);
    assert!(
        cover_px[0] > 190 && cover_px[1] > 160 && cover_px[2] > 150,
        "embedded cover in player panel: {cover_px:?}"
    );
    let assets = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../assets/gui-egui.png");
    image.save(&assets).unwrap();
    sim.save_snapshot("readme");
}

#[test]
fn empty_library_shows_nsh_empty_state() {
    let mut player = fixture();
    player.tracks = Vec::new();
    player.current = None;
    player.recompute_displayed();
    let mut sim = Sim::with_player(player);
    let output = sim.settle();
    assert!(find_text(&output.shapes, "No songs found in this folder").is_some());
    assert!(
        find_text(&output.shapes, "Choose a folder with MP3, FLAC, WAV or OGG files").is_some()
    );
}

#[test]
fn shuffle_retraces_a_manual_selection_and_repeat_does_not_duplicate_it() {
    let mut player = fixture();
    player.play_row(2);
    player.play_row(5);
    player.config.play_mode = "Recursive".into();
    player.step(true);
    assert_eq!(player.current, Some(5));
    player.config.play_mode = "Random".into();
    player.step(false);
    assert_eq!(player.current, Some(2));
    player.step(true);
    assert_eq!(player.current, Some(5));
    player.step(true);
    assert_ne!(player.current, Some(5));
}
