//! Official headless verification: Slint's software renderer on a
//! `MinimalSoftwareWindow` with synthetic window events. No display server,
//! OS window, audio device or real input is used.
//!
//! The test renders every page plus the metadata editor to
//! `target/headless/` and drives navigation, the sidebar, shortcuts and
//! callbacks through `Window::dispatch_event`.

use std::{
    cell::Cell,
    path::{Path, PathBuf},
    rc::Rc,
};

use i_slint_renderer_software::{MinimalSoftwareWindow, RepaintBufferType};
use slint::{
    ComponentHandle, LogicalPosition, PhysicalSize, Rgb8Pixel, SharedString,
    platform::{Key, Platform, PlatformError, PointerEventButton, WindowAdapter, WindowEvent},
};

use crate::{Config, MainWindow, PlayMode, SongInfo, SortKey, apply_config_to_ui};

const WIDTH: u32 = 900;
const HEIGHT: u32 = 510;

thread_local! {
    static WINDOW: Rc<MinimalSoftwareWindow> =
        MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
}

struct TestPlatform;

impl Platform for TestPlatform {
    fn create_window_adapter(&self) -> Result<Rc<dyn WindowAdapter>, PlatformError> {
        Ok(WINDOW.with(Rc::clone))
    }
}

fn init_window() -> Rc<MinimalSoftwareWindow> {
    slint::platform::set_platform(Box::new(TestPlatform)).ok();
    let window = WINDOW.with(Rc::clone);
    window.set_size(PhysicalSize::new(WIDTH, HEIGHT));
    window
}

fn render(window: &MinimalSoftwareWindow) -> Vec<Rgb8Pixel> {
    slint::platform::update_timers_and_animations();
    window.request_redraw();
    let mut buffer = vec![Rgb8Pixel::default(); (WIDTH * HEIGHT) as usize];
    window.draw_if_needed(|renderer| {
        renderer.render(&mut buffer, WIDTH as usize);
    });
    buffer
}

fn pixel(buffer: &[Rgb8Pixel], x: u32, y: u32) -> [u8; 3] {
    let p = buffer[(y * WIDTH + x) as usize];
    [p.r, p.g, p.b]
}

fn save_png(buffer: &[Rgb8Pixel], name: &str) -> PathBuf {
    let directory = Path::new("target/headless");
    std::fs::create_dir_all(directory).expect("create target/headless");
    let path = directory.join(format!("{name}.png"));
    let mut image = image::RgbImage::new(WIDTH, HEIGHT);
    for (i, p) in buffer.iter().enumerate() {
        image.put_pixel((i as u32) % WIDTH, (i as u32) / WIDTH, image::Rgb([p.r, p.g, p.b]));
    }
    image.save(&path).expect("write headless snapshot");
    path
}

fn click(ui: &MainWindow, x: f32, y: f32, button: PointerEventButton) {
    let position = LogicalPosition::new(x, y);
    ui.window().dispatch_event(WindowEvent::PointerMoved {
        position,
    });
    ui.window().dispatch_event(WindowEvent::PointerPressed {
        position,
        button,
    });
    ui.window().dispatch_event(WindowEvent::PointerReleased {
        position,
        button,
    });
}

fn key(ui: &MainWindow, key: Key) {
    let text: SharedString = key.into();
    ui.window().dispatch_event(WindowEvent::KeyPressed {
        text: text.clone(),
    });
    ui.window().dispatch_event(WindowEvent::KeyReleased {
        text,
    });
}

fn library() -> Vec<SongInfo> {
    let rows = [
        ("Deadman", "蔡徐坤", "03:55", 235.0),
        ("Dream It Possible", "Delacey", "03:24", 204.0),
        ("Faded", "Alan Walker", "03:32", 212.0),
        ("God Is A Girl", "Groove Coverage", "03:04", 184.0),
        ("Jasmine", "蔡徐坤", "03:57", 237.0),
        ("Legends Never Die", "英雄联盟; Against the Current", "03:55", 235.0),
        ("Lemon", "米津玄師", "04:16", 256.0),
        ("Let It Go", "Idina Menzel", "03:44", 224.0),
        ("Love Story", "Taylor Swift", "03:56", 236.0),
        ("My Heart Will Go On", "Céline Dion", "04:40", 280.0),
    ];
    rows.into_iter()
        .enumerate()
        .map(|(id, (song_name, singer, duration, duration_secs))| SongInfo {
            id: id as i32,
            song_name: song_name.into(),
            singer: singer.into(),
            duration: duration.into(),
            duration_secs,
            song_path: format!("C:\\Music\\ZeedleDemo\\{song_name}.mp3").into(),
        })
        .collect()
}

fn fixture_ui() -> MainWindow {
    let config = Config {
        song_dir: PathBuf::from("C:\\Users\\dell\\Music\\ZeedleDemo"),
        lang: "en".into(),
        light_ui: false,
        follow_system_theme: false,
        show_spectrum: true,
        volume: 0.2,
        play_mode: PlayMode::InOrder,
        sort_key: SortKey::BySongName,
        sort_ascending: true,
        check_for_updates: false,
        ..Config::default()
    };

    let ui = MainWindow::new().expect("create MainWindow");
    ui.global::<crate::DisplayGlobal>()
        .set_app_font_family(crate::utils::get_default_font_family().into());
    apply_config_to_ui(&ui, &config);

    let songs = library();
    let love_story = songs[8].clone();
    let display = ui.global::<crate::DisplayGlobal>();
    display.set_loading(false);
    display.set_song_list(songs.as_slice().into());
    display.set_current_song(love_story.clone());
    display.set_search_results(Vec::new().as_slice().into());

    let cover =
        image::load_from_memory(include_bytes!("../../cpui/src/assets/love-story-cover.jpg"))
            .expect("decode Love Story cover")
            .to_rgba8();
    display.set_album_image(crate::rgba_to_slint_image(
        cover.as_raw(),
        cover.width(),
        cover.height(),
    ));

    let lyrics: Vec<crate::LyricItem> = [
        (0.0, 4.05, "Love Story - Taylor Swift"),
        (4.05, 4.05, "Lyrics by: Taylor Swift"),
        (8.1, 4.05, "Composed by: Taylor Swift"),
        (12.15, 4.056, "Produced by: Nathan Chapman/Taylor Swift"),
        (16.206, 3.733, "We were both young when I first saw you"),
        (19.939, 3.586, "I close my eyes and the flashback starts"),
        (23.525, 8.837, "I'm standing there on a balcony in summer air"),
        (32.362, 4.018, "See the lights see the party the ball gowns"),
        (36.38, 3.181, "See you make your way through the crowd"),
        (39.561, 3.958, "And say hello"),
        (43.519, 4.744, "Little did I know"),
        (48.263, 3.745, "That you were Romeo you were throwing pebbles"),
    ]
    .into_iter()
    .map(|(time, duration, text)| crate::LyricItem {
        time,
        duration,
        text: text.into(),
    })
    .collect();
    display.set_lyrics(lyrics.as_slice().into());
    display.set_lyric_viewport_y(0.0);

    let playback = ui.global::<crate::PlaybackGlobal>();
    playback.set_progress(15.0);
    playback.set_duration(236.0);
    playback.set_paused(false);
    playback.set_play_mode(PlayMode::InOrder);
    playback.set_show_spectrum(true);
    playback.set_volume(0.2);
    let spectrum: [f32; 48] = [
        0.00904, 0.01606, 0.01985, 0.01763, 0.01991, 0.02543, 0.02772, 0.05581, 0.03601, 0.04076,
        0.04606, 0.07984, 0.09175, 0.09801, 0.06323, 0.07362, 0.09024, 0.05863, 0.08555, 0.06492,
        0.07821, 0.1829, 0.2404, 0.3619, 0.6714, 0.3197, 0.2258, 0.112, 0.07635, 0.09703, 0.063,
        0.09813, 0.07969, 0.06416, 0.103, 0.09371, 0.08288, 0.0464, 0.04581, 0.03728, 0.06001,
        0.02711, 0.03144, 0.02333, 0.02089, 0.01899, 0.01654, 0.008997,
    ];
    playback.set_spectrum(spectrum.as_slice().into());
    ui.on_format_duration(|duration| {
        format!("{:02}:{:02}", (duration as u32) / 60, (duration as u32) % 60).into()
    });
    ui
}

#[test]
fn headless_renders_every_page_and_drives_interactions() {
    let window = init_window();
    let ui = fixture_ui();
    ui.show().expect("show headless window");

    // The gallery plays Love Story at 00:15: the playing row is washed and
    // the spectrum strip is drawn above the player panel.
    let gallery = render(&window);
    let gallery_png = save_png(&gallery, "gallery");
    assert!(gallery_png.exists());
    assert_ne!(pixel(&gallery, 200, 325), pixel(&gallery, 200, 300), "playing row highlight");
    assert_ne!(pixel(&gallery, 0, 0), pixel(&gallery, 200, 300), "rounded window corner");

    // Sidebar click switches page and the sidebar toggle expands the rail.
    click(&ui, 25.0, 163.0, PointerEventButton::Left);
    assert_eq!(ui.get_current_page(), 1, "sidebar click opens search");
    click(&ui, 25.0, 68.0, PointerEventButton::Left);
    assert!(ui.get_sidebar_expanded(), "sidebar toggle expands");
    click(&ui, 25.0, 68.0, PointerEventButton::Left);
    assert!(!ui.get_sidebar_expanded(), "sidebar toggle collapses");

    // Function keys navigate directly while the content pane has focus.
    for (shortcut, page) in [(Key::F1, 0), (Key::F2, 1), (Key::F3, 2), (Key::F4, 3), (Key::F5, 4)] {
        key(&ui, shortcut);
        assert_eq!(ui.get_current_page(), page, "F-key navigation");
    }

    // Space invokes the play/pause callback.
    let toggles = Rc::new(Cell::new(0));
    let counter = toggles.clone();
    ui.on_toggle_play(move || counter.set(counter.get() + 1));
    key(&ui, Key::F1);
    key(&ui, Key::Space);
    assert_eq!(toggles.get(), 1, "Space toggles playback");

    // The public theme helper flips the palette.
    ui.invoke_set_light_theme(true);
    assert!(ui.global::<crate::DisplayGlobal>().get_light_ui());
    let light = render(&window);
    assert!(pixel(&light, 200, 300)[0] > pixel(&gallery, 200, 300)[0], "light surface is brighter");
    ui.invoke_set_light_theme(false);

    // Search results: query and model binding.
    ui.global::<crate::DisplayGlobal>().set_search_query("Love Story".into());
    let love_story = library().into_iter().nth(8).expect("Love Story");
    ui.global::<crate::DisplayGlobal>()
        .set_search_results(vec![love_story.clone()].as_slice().into());
    ui.set_current_page(1);
    let search = render(&window);
    save_png(&search, "search");
    assert_ne!(search, gallery);

    ui.set_current_page(2);
    let lyrics = render(&window);
    save_png(&lyrics, "lyrics");
    assert_ne!(lyrics, gallery);

    ui.set_current_page(3);
    let settings = render(&window);
    save_png(&settings, "settings");
    assert_ne!(settings, gallery);

    ui.set_current_page(4);
    let about = render(&window);
    save_png(&about, "about");
    assert_ne!(about, gallery);

    // Metadata editor overlay for the current song.
    ui.set_current_page(0);
    ui.set_editing_song(love_story);
    ui.set_edit_album("Fearless (Platinum Edition)".into());
    let cover_image = ui.global::<crate::DisplayGlobal>().get_album_image();
    ui.set_edit_cover_preview(cover_image);
    ui.set_edit_has_cover(true);
    ui.set_edit_has_lyrics(true);
    ui.set_edit_lyrics_preview(
        "[offset:0]\n[00:00.000]Love Story - Taylor Swift\n[00:04.050]Lyrics by: Taylor Swift\n[00:12.150]Produced by: Nathan Chapman/Taylor Swift\n[00:16.206]We were both young when I first saw you".into(),
    );
    ui.invoke_show_song_edit_popup();
    let editor = render(&window);
    save_png(&editor, "metadata-editor");
    assert_ne!(editor, gallery);
}
