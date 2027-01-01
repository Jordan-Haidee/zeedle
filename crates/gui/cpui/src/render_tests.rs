//! Offscreen rendering checks: every page, both themes and sizes. The PNGs go
//! to `target/screenshots/`, which is never committed — except the README
//! set `renders_readme_screenshots` writes to `docs/screenshots/`.

use std::path::Path;

use cpui::{Context, Key, Offscreen, Snapshot, Ui};
use image::RgbaImage;

use crate::{
    app::{App, EditState, load_editor},
    theme::{PLAYER_HEIGHT, Palette, cpui_theme},
    types::Page,
};

fn save_png(snapshot: &Snapshot, name: &str) {
    save_png_in(snapshot, name, Path::new("target/screenshots"));
}

fn save_png_in(snapshot: &Snapshot, name: &str, directory: &Path) {
    std::fs::create_dir_all(directory).unwrap();
    let mut rgba = Vec::with_capacity(snapshot.pixels.len() * 4);
    for &pixel in &snapshot.pixels {
        rgba.extend_from_slice(&[
            (pixel >> 16) as u8,
            (pixel >> 8) as u8,
            pixel as u8,
            (pixel >> 24) as u8,
        ]);
    }
    let image = RgbaImage::from_raw(snapshot.width, snapshot.height, rgba).unwrap();
    image.save(directory.join(name)).unwrap();
}

/// Renders `app` at `width` × `height` for a few frames so that layout settles,
/// then writes the last frame as `name`.png under `target/screenshots/`.
fn render_named(app: &mut App, name: &str, width: f32, height: f32, light: bool) {
    render_named_in(app, name, width, height, light, Path::new("target/screenshots"));
}

fn render_named_in(
    app: &mut App,
    name: &str,
    width: f32,
    height: f32,
    light: bool,
    directory: &Path,
) {
    app.light_ui = light;
    app.follow_system_theme = false;
    let theme = cpui_theme(
        if light {
            Palette::light()
        } else {
            Palette::dark()
        },
        !light,
    );
    let mut fonts = cpui::FontSet::default();
    fonts.ui = vec![cpui::FontSpec::Name(crate::theme::default_font_family().into())];
    let mut target = Offscreen::with_fonts(width, height, 1.0, &fonts).unwrap();
    let mut context = Context::new(theme);
    // Let the 120 ms label fade and 200 ms sidebar slide settle.
    for _ in 0..8 {
        std::thread::sleep(std::time::Duration::from_millis(30));
        context.frame(&mut target, app);
    }
    save_png_in(target.snapshot(), name, directory);
}

fn render(app: &mut App, name: &str, light: bool) {
    render_named(app, name, 900.0, 510.0, light);
}

#[test]
fn renders_every_page_in_both_themes_and_sizes() {
    for light in [true, false] {
        for (page, page_name) in [
            (Page::Gallery, "gallery"),
            (Page::Search, "search"),
            (Page::Lyrics, "lyrics"),
            (Page::Settings, "settings"),
            (Page::About, "about"),
        ] {
            let mut app = App::fixture();
            app.page = page;
            if page == Page::Search {
                app.query = "nova".into();
            }
            let mode = if light {
                "light"
            } else {
                "dark"
            };
            render(&mut app, &format!("{page_name}-{mode}.png"), light);
            render_named(&mut app, &format!("{page_name}-{mode}-min.png"), 850.0, 500.0, light);
        }
    }
}

/// The committed README screenshots under `docs/screenshots/`: the dark
/// theme at the default 900×510 with the sidebar collapsed, mirroring the
/// reference README's captures — including the playing song: "Love Story"
/// by Taylor Swift with the same library list there. Everything song-
/// specific is taken from the real recording: the cover is the picture
/// embedded in its tags (`src/assets/love-story-cover.jpg`, extracted
/// from the MP3), the lyric lines and timestamps are the excerpt around
/// the chorus from its LRC, and the spectrum bars are computed from the
/// decoded audio at the shown playback position with `spectrum.rs`'
/// Hann window, 256-point FFT and 24-bins-per-channel averaging (peak-
/// normalised per window). Gallery/Search/Editor sit at 00:15 — the shared
/// README moment (Love Story at 15s, as in the NSH capture) — and Lyrics
/// and About at 02:06 where the prince-and-princess line is active.
/// Regenerate with `cargo test renders_readme_screenshots`.
#[test]
fn renders_readme_screenshots() {
    use crate::{
        app::bitmap_from_bytes,
        types::{LyricItem, SongInfo},
    };

    // 48 bars (left channel mirrored first, then right) from the decoded
    // audio windows at 15 s and 126 s, computed offline from the MP3.
    const SPECTRUM_AT_15: [f32; 48] = [
        0.00904, 0.01606, 0.01985, 0.01763, 0.01991, 0.02543, 0.02772, 0.05581, 0.03601, 0.04076,
        0.04606, 0.07984, 0.09175, 0.09801, 0.06323, 0.07362, 0.09024, 0.05863, 0.08555, 0.06492,
        0.07821, 0.1829, 0.2404, 0.3619, 0.6714, 0.3197, 0.2258, 0.112, 0.07635, 0.09703, 0.063,
        0.09813, 0.07969, 0.06416, 0.103, 0.09371, 0.08288, 0.0464, 0.04581, 0.03728, 0.06001,
        0.02711, 0.03144, 0.02333, 0.02089, 0.01899, 0.01654, 0.008997,
    ];
    const SPECTRUM_AT_126: [f32; 48] = [
        0.00338, 0.0362, 0.059, 0.118, 0.0851, 0.0943, 0.102, 0.0942, 0.0888, 0.121, 0.142, 0.227,
        0.153, 0.163, 0.172, 0.153, 0.221, 0.288, 0.197, 0.274, 0.281, 0.391, 0.328, 0.702, 0.698,
        0.427, 0.256, 0.199, 0.225, 0.206, 0.23, 0.165, 0.205, 0.14, 0.126, 0.13, 0.18, 0.13,
        0.145, 0.0825, 0.0635, 0.0692, 0.0651, 0.0708, 0.0998, 0.0614, 0.0319, 0.00363,
    ];
    let cover = bitmap_from_bytes(include_bytes!("assets/love-story-cover.jpg"))
        .expect("the embedded Love Story cover decodes");

    // The library visible in the reference gallery capture, in title order.
    let library: [(&str, &str, f32); 12] = [
        ("Deadman", "蔡徐坤", 235.0),
        ("Dream It Possible", "Delacey", 204.0),
        ("Faded", "Alan Walker", 212.0),
        ("God Is A Girl", "Groove Coverage", 184.0),
        ("GODS", "League Of Legends/NewJeans (뉴진스)", 220.0),
        ("Jasmine", "蔡徐坤", 237.0),
        ("Know My Name", "True Damage/英雄联盟/Sofia Reyes/Vic Mensa/Becky G", 212.0),
        ("Legends Never Die", "英雄联盟/Against the Current", 235.0),
        ("Lemon", "米津玄師", 256.0),
        ("Let It Go", "Idina Menzel", 224.0),
        ("Love Story", "Taylor Swift", 236.0),
        ("My Heart Will Go On", "Céline Dion", 280.0),
    ];
    let songs: Vec<SongInfo> = library
        .iter()
        .enumerate()
        .map(|(index, (name, artist, seconds))| SongInfo {
            id: index as i32,
            song_name: (*name).to_owned(),
            singer: (*artist).to_owned(),
            duration: format!("{:02}:{:02}", *seconds as u32 / 60, *seconds as u32 % 60),
            duration_secs: *seconds,
            song_path: format!("C:\\Users\\dell\\Music\\{name}.mp3"),
        })
        .collect();
    let love_story = songs[10].clone();
    // The chorus excerpt from the recording's LRC file, with its real
    // timestamps (each line's duration is the gap to the next); at the
    // 02:06 position the prince-and-princess line is the active one.
    // (time, duration, text)
    let lyrics: Vec<LyricItem> = [
        (105.961, 2.195, "Stay away from Juliet"),
        (108.156, 2.319, "But you were everything to me"),
        (110.475, 4.978, "I was begging you please don't go"),
        (115.453, 5.648, "And I said Romeo take me somewhere we can be alone"),
        (121.101, 4.022, "I'll be waiting all there's left to do is run"),
        (125.123, 4.071, "You'll be the prince and I'll be the princess"),
        (129.194, 4.055, "It's a love story baby just say yes"),
        (133.249, 4.237, "Romeo save me they're trying to tell me how to feel"),
        (137.486, 3.788, "This love is difficult but it's real"),
        (141.274, 3.975, "Don't be afraid we'll make it out of this mess"),
        (145.249, 7.419, "It's a love story baby just say yes"),
        (152.668, 4.0, "Oh oh"),
    ]
    .into_iter()
    .map(|(time, duration, text)| LyricItem {
        time,
        duration,
        text: text.to_owned(),
    })
    .collect();

    let readme_app = |page: Page, position: f32, spectrum: [f32; 48]| {
        let mut app = App::fixture();
        app.page = page;
        app.sidebar_expanded = false;
        // The fixture's order/search caches are versioned against its own
        // song list, so replacing `songs` would keep serving stale indices
        // into it; bump the version to force a recompute.
        app.songs = songs.clone();
        app.songs_version += 1;
        app.current = Some(love_story.clone());
        app.lyrics = lyrics.clone();
        // `art` is the playing song's cover; `cover` stays the bundled
        // Zeedle image the title bar shows as the app icon.
        app.art = Some(cover.clone());
        app.playback.position = position;
        app.playback.duration = love_story.duration_secs;
        app.playback.spectrum = spectrum.to_vec();
        app.history = love_story.song_path.clone().into();
        app
    };

    let directory = Path::new("docs/screenshots");
    for (page, page_name) in [
        (Page::Gallery, "gallery"),
        (Page::Search, "search"),
        (Page::Lyrics, "lyrics"),
        (Page::Settings, "settings"),
        (Page::About, "about"),
    ] {
        // Gallery/Search sit at 00:15, the shared README moment; Lyrics and
        // About sit at 02:06, where the prince-and-princess line is active.
        // Spectrum is on everywhere (checked in Settings, as in the
        // reference), but with flat bars on Settings so they do not cover
        // its controls.
        let (position, spectrum) = match page {
            Page::Lyrics | Page::About => (126.0, SPECTRUM_AT_126),
            Page::Settings => (15.0, [0.0; 48]),
            _ => (15.0, SPECTRUM_AT_15),
        };
        let mut app = readme_app(page, position, spectrum);
        app.show_spectrum = true;
        if page == Page::Search {
            app.query = "Love Story".into();
        }
        render_named_in(&mut app, &format!("{page_name}.png"), 900.0, 510.0, false, directory);
    }
    let mut editor = readme_app(Page::Gallery, 15.0, SPECTRUM_AT_15);
    editor.edit = EditState {
        song: Some(love_story.clone()),
        title: love_story.song_name.clone(),
        artist: love_story.singer.clone(),
        album: "Fearless (Platinum Edition)".into(),
        cover_preview: editor.art.clone(),
        lyrics_preview: "[offset:0]\n[00:00.000]Love Story - Taylor Swift\n[00:04.050]Lyrics by：Taylor Swift\n[00:08.100]Composed by：Taylor Swift\n[00:12.150]Produced by：Nathan Chapman/Taylor Swift\n[00:16.206]We were both young when I first saw you\n[00:19.939]I close my eyes and the flashback starts\n[00:23.525]I'm standing there on a balcony in summer air".into(),
        ..EditState::default()
    };
    render_named_in(&mut editor, "metadata-editor.png", 900.0, 510.0, false, directory);
}

#[test]
fn renders_more_states() {
    let mut search = App::fixture();
    search.page = Page::Search;
    render(&mut search, "search-empty-light.png", true);

    let mut no_lyrics = App::fixture();
    no_lyrics.page = Page::Lyrics;
    no_lyrics.lyrics.clear();
    render(&mut no_lyrics, "lyrics-empty-dark.png", false);

    let mut narrow = App::fixture();
    narrow.sidebar_expanded = false;
    render_named(&mut narrow, "gallery-min-collapsed.png", 850.0, 500.0, false);

    let mut editor = App::fixture();
    let song = editor.songs[0].clone();
    editor.edit = EditState {
        song: Some(song.clone()),
        title: song.song_name.clone(),
        artist: song.singer.clone(),
        cover_preview: editor.cover.clone(),
        ..EditState::default()
    };
    render_named(&mut editor, "editor-dialog-min.png", 850.0, 500.0, true);
}

#[test]
fn renders_volume_slider_hovered() {
    let mut app = App::fixture();
    app.volume = 1.0;
    app.light_ui = true;
    app.follow_system_theme = false;
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::light(), false));
    for _ in 0..3 {
        context.frame(&mut target, &mut app);
    }
    context.input.pointer = Some((860.0, 470.0));
    context.frame(&mut target, &mut app);
    context.frame(&mut target, &mut app);
    save_png(target.snapshot(), "gallery-volume-hover.png");
}

#[test]
fn a_new_song_clears_its_seek_preview() {
    let mut app = App::fixture();
    app.play_song(&app.songs[1].clone(), true);
    assert!(app.seek_preview.is_some());
    assert!(app.seek_preview_at.is_some(), "a preview without a timestamp never clears");
    // A seek the worker never confirms clears after 1.5 s.
    app.seek_preview_at = std::time::Instant::now().checked_sub(std::time::Duration::from_secs(2));
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::light(), false));
    context.frame(&mut target, &mut app);
    assert_eq!(app.seek_preview, None);
}

#[test]
fn volume_slider_shows_and_drags() {
    let mut app = App::fixture();
    assert_eq!(app.volume, 0.7);
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::light(), false));
    for _ in 0..3 {
        context.frame(&mut target, &mut app);
    }
    // Hover the volume column, then the slider beside the icon. The slider is
    // only drawn while the column is hovered, so the pointer must not leave it.
    context.input.pointer = Some((860.0, 470.0));
    context.frame(&mut target, &mut app);
    context.frame(&mut target, &mut app);
    context.input.pointer = Some((888.0, 470.0));
    context.frame(&mut target, &mut app);
    // Press and drag up: the top of the 30 px slider is volume 1.
    context.input.pressed = true;
    context.input.down = true;
    context.frame(&mut target, &mut app);
    context.input.pointer = Some((888.0, 460.0));
    context.frame(&mut target, &mut app);
    context.frame(&mut target, &mut app);
    context.input.pressed = false;
    context.input.released = true;
    context.input.down = false;
    context.frame(&mut target, &mut app);
    assert!(app.volume > 0.95, "volume {} after dragging to the top", app.volume);
}

#[test]
fn sidebar_animation_settles_within_its_200ms() {
    let mut app = App::fixture();
    app.sidebar_expanded = false;
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::light(), false));
    // Eight frames of 30 ms cover the 200 ms slide with room to spare.
    for _ in 0..8 {
        std::thread::sleep(std::time::Duration::from_millis(30));
        context.frame(&mut target, &mut app);
    }
    let collapsed = crate::theme::SIDEBAR_COLLAPSED;
    assert!(
        (app.sidebar_width - collapsed).abs() < 0.5,
        "sidebar width {} did not settle at {collapsed}",
        app.sidebar_width
    );
}

#[test]
fn renders_sidebar_states() {
    let mut expanded = App::fixture();
    expanded.sidebar_expanded = true;
    render(&mut expanded, "gallery-sidebar-expanded.png", true);
    let mut collapsed = App::fixture();
    collapsed.sidebar_expanded = false;
    render(&mut collapsed, "gallery-sidebar-collapsed.png", true);
}

#[test]
fn renders_empty_and_error_states() {
    let mut empty = App::fixture();
    empty.songs.clear();
    empty.current = None;
    empty.lyrics.clear();
    render(&mut empty, "gallery-empty.png", true);

    let mut error = App::fixture();
    error.page_error = "Audio output unavailable: no output device".into();
    render(&mut error, "gallery-error.png", true);
}

#[test]
fn renders_dialogs() {
    let mut editor = App::fixture();
    let song = editor.songs[0].clone();
    editor.edit = EditState {
        song: Some(song.clone()),
        title: song.song_name.clone(),
        artist: song.singer.clone(),
        album: "Afterglow".into(),
        cover_preview: editor.cover.clone(),
        lyrics_preview: "[00:04.00] The first light on the water\n[00:12.00] A quiet room, a slow refrain\n[00:20.50] Every note a little longer\n[00:29.00] And the night begins again".into(),
        ..EditState::default()
    };
    render(&mut editor, "editor-dialog.png", true);

    let mut deleting = App::fixture();
    deleting.delete_target = Some(deleting.songs[1].clone());
    render(&mut deleting, "delete-dialog.png", false);
}

#[test]
fn keyboard_shortcut_switches_pages() {
    let mut app = App::fixture();
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::light(), false));
    context.frame(&mut target, &mut app);
    context.frame(&mut target, &mut app);
    context.input.keys.push(Key::F2);
    context.frame(&mut target, &mut app);
    assert_eq!(app.page, Page::Search);
}

#[test]
fn clicks_navigate_and_typing_edits_search() {
    let mut app = App::fixture();
    app.page = Page::Search;
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::light(), false));
    // Settle the layout, then click the search field.
    for _ in 0..3 {
        context.frame(&mut target, &mut app);
    }
    let field = (400.0, 52.0);
    context.input.pointer = Some(field);
    context.input.pressed = true;
    context.input.down = true;
    context.frame(&mut target, &mut app);
    context.input.pressed = false;
    context.input.released = true;
    context.input.down = false;
    context.frame(&mut target, &mut app);
    context.input.released = false;

    context.input.text = "nova".into();
    context.frame(&mut target, &mut app);
    assert_eq!(app.query, "nova");

    // Space is text while the field is focused, not the play/pause shortcut.
    let paused = app.playback.paused;
    context.input.keys.push(Key::Space);
    context.input.text = " ".into();
    context.frame(&mut target, &mut app);
    assert_eq!(app.playback.paused, paused);

    assert!(app.text_focused, "the search field should hold the focus");
    // Nor does F2 reach the page shortcuts while text is edited.
    context.input.keys.clear();
    context.input.keys.push(Key::F4);
    context.frame(&mut target, &mut app);
    assert_eq!(app.page, Page::Search);
}

#[test]
fn editor_reads_a_song() {
    let app = App::fixture();
    let state = load_editor(&app.songs[0]);
    assert_eq!(state.song.as_ref().unwrap().song_path, app.songs[0].song_path);
    assert_eq!(state.title, app.songs[0].song_name);
}

#[test]
fn offscreen_snapshot_has_the_expected_size() {
    let mut app = App::fixture();
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::light(), false));
    context.frame(&mut target, &mut app);
    let snapshot = target.snapshot();
    assert_eq!((snapshot.width, snapshot.height), (900, 510));
    assert!(snapshot.pixels.iter().any(|&pixel| pixel != 0xffffffff));
}

#[test]
fn ui_keeps_the_same_root_across_pages() {
    let mut app = App::fixture();
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::dark(), true));
    for page in [Page::Gallery, Page::Search, Page::Lyrics, Page::Settings, Page::About] {
        app.page = page;
        context.frame(&mut target, &mut app);
    }
}

/// Keeps the `Ui` import used in every configuration of this module.
fn _root(_ui: &Ui<'_>) {}

/// Presses and releases the pointer at `at`, rendering the frames in between.
fn click<A: cpui::App>(context: &mut Context, target: &mut Offscreen, app: &mut A, at: (f32, f32)) {
    context.input.pointer = Some(at);
    context.input.pressed = true;
    context.input.down = true;
    context.frame(target, app);
    context.input.pressed = false;
    context.input.released = true;
    context.input.down = false;
    context.frame(target, app);
    context.input.released = false;
}

#[test]
fn clicking_the_sidebar_navigates() {
    let mut app = App::fixture();
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::light(), false));
    for _ in 0..3 {
        context.frame(&mut target, &mut app);
    }
    // The Search item is the second nav row.
    click(&mut context, &mut target, &mut app, (100.0, 163.0));
    assert_eq!(app.page, Page::Search);
}

#[test]
fn clicking_the_title_bar_toggles_the_theme() {
    let mut app = App::fixture();
    assert!(app.light_ui);
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::light(), false));
    for _ in 0..3 {
        context.frame(&mut target, &mut app);
    }
    context.input.pointer = Some((752.0, 21.0));
    context.frame(&mut target, &mut app);
    let snapshot = target.snapshot();
    let runs: Vec<(usize, u32)> = {
        let mut runs = Vec::new();
        let mut previous = 0;
        for x in 700..900 {
            let pixel = snapshot.pixels[21 * snapshot.width as usize + x];
            if pixel != previous {
                runs.push((x, pixel));
                previous = pixel;
            }
        }
        runs
    };
    eprintln!("runs: {runs:?}");
    click(&mut context, &mut target, &mut app, (752.0, 21.0));
    eprintln!("light_ui: {}", app.light_ui);
    assert!(!app.light_ui);
}

#[test]
fn clicking_the_sidebar_toggle_collapses_it() {
    let mut app = App::fixture();
    assert!(app.sidebar_expanded);
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::light(), false));
    for _ in 0..3 {
        context.frame(&mut target, &mut app);
    }
    click(&mut context, &mut target, &mut app, (100.0, 68.0));
    assert!(!app.sidebar_expanded);
}

#[test]
fn dragging_the_seek_bar_previews_and_seeks() {
    let mut app = App::fixture();
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::light(), false));
    for _ in 0..3 {
        context.frame(&mut target, &mut app);
    }
    click(&mut context, &mut target, &mut app, (550.0, 439.0));
    let preview = app.seek_preview.expect("a seek target");
    // 550 is 339 of the 678 px track: half of 214 s, give or take a pixel.
    assert!((preview - 107.0).abs() < 3.0, "{preview}");
}

#[test]
fn sorting_waits_for_library() {
    use crate::types::SortField;

    let mut app = App::fixture();
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::light(), false));
    for (loading, expected) in [(true, SortField::SongName), (false, SortField::Singer)] {
        app.loading = loading;
        for _ in 0..3 {
            context.frame(&mut target, &mut app);
        }
        click(&mut context, &mut target, &mut app, (480.0, 55.0));
        assert_eq!(app.sort_field, expected);
    }
}

#[test]
fn single_clicking_a_song_does_not_play_it() {
    // A double click plays the row, but the click count comes from the window
    // layer, which an offscreen target has not: only the single click is
    // checked here.
    let mut app = App::fixture();
    let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
    let mut context = Context::new(cpui_theme(Palette::light(), false));
    for _ in 0..3 {
        context.frame(&mut target, &mut app);
    }
    click(&mut context, &mut target, &mut app, (400.0, 116.0));
    assert_eq!(app.current.as_ref().map(|song| song.song_name.as_str()), Some("Aurora"));
}

#[test]
fn the_seek_thumb_ring_and_core_share_one_centre() {
    let palette = Palette::light();
    let near = |pixel: u32, color: cpui::Color| {
        let channel = |shift: u32| ((pixel >> shift) & 0xff) as f32 / 255.0;
        let (r, g, b) = (channel(16), channel(8), channel(0));
        (r - color.r).abs() + (g - color.g).abs() + (b - color.b).abs() < 0.05
    };
    for fraction in [0.123f32, 0.456, 0.789] {
        let mut app = App::fixture();
        app.playback.position = fraction * app.playback.duration;
        let mut target = Offscreen::new(900.0, 510.0, 1.0).unwrap();
        let mut context = Context::new(cpui_theme(Palette::light(), false));
        for _ in 0..3 {
            context.frame(&mut target, &mut app);
        }
        let snapshot = target.snapshot();
        // Six pixels above the seek row's centre only the 20 px thumb is
        // drawn: the range line is 3 px tall. The row is the top 4 px of the
        // player panel, which ends the 510 px window.
        let y = (510.0 - PLAYER_HEIGHT + 2.0 - 6.0) as usize;
        let mut core = Vec::new();
        let mut ring = Vec::new();
        // Right of the sidebar: the seek canvas can reach the pane edge.
        for x in 200..snapshot.width as usize {
            let pixel = snapshot.pixels[y * snapshot.width as usize + x];
            if near(pixel, palette.primary) {
                core.push(x);
            } else if near(pixel, palette.track_thumb_border) {
                ring.push(x);
            }
        }
        let middle = |xs: &[usize]| (xs[0] + xs[xs.len() - 1]) as f32 / 2.0;
        assert!(core.len() > 4 && ring.len() > 4, "at {fraction}: {core:?} {ring:?}");
        assert!(
            (middle(&core) - middle(&ring)).abs() <= 0.5,
            "at {fraction}: core {}, ring {}",
            middle(&core),
            middle(&ring)
        );
    }
}
