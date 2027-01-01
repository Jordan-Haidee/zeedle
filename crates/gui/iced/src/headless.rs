use iced::{Settings as Display, Theme};
use iced_test::{Simulator, simulator::click};

use super::*;

fn fixture() -> Player {
    let mut p = Player::default();
    p.config.song_dir = PathBuf::from("Music");
    p.config.light_ui = false;
    p.config.show_spectrum = true;
    p.config.sidebar_expanded = false;
    p.config.sort_key = "BySongName".into();
    p.viewport_height = 510.;
    p.state.duration = 236.;
    p.state.position = 13.;
    p.state.paused = false;
    p.state.spectrum = (0..96).map(|i| 0.44 * (-((i as f32 - 48.) / 4.).powi(2)).exp()).collect();
    p.tracks = Arc::new(
        [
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
            ..SongInfo::default()
        })
        .collect(),
    );
    p.current = Some(8);
    p.visible = matches(&p.tracks, "");
    p
}
fn sim(p: &Player) -> Simulator<'_, Message> {
    Simulator::with_size(
        Display {
            default_font: ui::FONT,
            ..Default::default()
        },
        (900., 510.),
        p.view(),
    )
}
fn tap(p: &Player, x: f32, y: f32) -> Vec<Message> {
    let mut ui = sim(p);
    ui.point_at((x, y));
    ui.simulate(click());
    ui.into_messages().collect()
}
#[test]
fn sidebar_and_search() {
    let mut p = fixture();
    for msg in tap(&p, 30., 162.) {
        let _ = p.update(msg);
    }
    assert_eq!(p.config.current_page, 1);
    let mut ui = sim(&p);
    ui.point_at((162., 59.));
    ui.simulate(click());
    ui.typewrite("Taylor");
    for msg in ui.into_messages() {
        let _ = p.update(msg);
    }
    assert_eq!(p.visible, [8]);
}
#[test]
fn transport_and_rows() {
    let p = fixture();
    assert!(tap(&p, 477., 480.).iter().any(|m| matches!(m, Message::Toggle)));
    let mut ui = sim(&p);
    ui.point_at((200., 84.));
    ui.simulate(click());
    ui.simulate(click());
    assert_eq!(ui.into_messages().filter(|m| matches!(m, Message::Play(0))).count(), 1);
}
#[test]
fn pages() {
    let mut p = fixture();
    // The page-0 capture is the README screenshot: the shared moment of
    // Love Story at 00:15, playing, with the spectrum measured from the
    // recording at 15 s (the core FFT parameters, per-window peak).
    p.state.position = 15.;
    p.state.spectrum = vec![
        0.00904, 0.01606, 0.01985, 0.01763, 0.01991, 0.02543, 0.02772, 0.05581, 0.03601, 0.04076,
        0.04606, 0.07984, 0.09175, 0.09801, 0.06323, 0.07362, 0.09024, 0.05863, 0.08555, 0.06492,
        0.07821, 0.1829, 0.2404, 0.3619, 0.6714, 0.3197, 0.2258, 0.112, 0.07635, 0.09703, 0.063,
        0.09813, 0.07969, 0.06416, 0.103, 0.09371, 0.08288, 0.0464, 0.04581, 0.03728, 0.06001,
        0.02711, 0.03144, 0.02333, 0.02089, 0.01899, 0.01654, 0.008997,
    ];
    let dir = PathBuf::from("target/headless").join(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
            .to_string(),
    );
    std::fs::create_dir_all(&dir).unwrap();
    p.details = Arc::new(media::Details {
        lines: vec![
            (0., "First line".into()),
            (10., "Current line".into()),
            (20., "Next line".into()),
        ],
        ..Default::default()
    });
    for page in 0..=4 {
        p.config.current_page = page;
        let shot = sim(&p).snapshot(&Theme::Dark).unwrap();
        assert!(shot.matches_image(dir.join(format!("page-{page}"))).unwrap());
    }
    // Check geometry independently of font rasterization and simulator scale.
    let gallery = image::open(dir.join("page-0-tiny-skia.png")).unwrap().to_rgb8();
    let pixel =
        |x: u32, y: u32| gallery.get_pixel(x * gallery.width() / 900, y * gallery.height() / 510).0;
    assert_eq!(pixel(50, 90), [39; 3]);
    assert_eq!(pixel(56, 90), [20; 3]);
    assert_eq!(pixel(115, 309), [20; 3]);
    assert_eq!(pixel(115, 310), [50; 3]);
    assert_eq!(pixel(115, 339), [50; 3]);
    assert_eq!(pixel(115, 340), [20; 3]);
    assert_eq!(pixel(80, 438), [108, 196, 255]);
    // The 72px panel starts at y=438: page background above it, the 4px
    // progress track (NSH track token #2A2A2A) at its very top.
    assert_eq!(pixel(400, 437), [20; 3]);
    assert_eq!(pixel(400, 439), [42; 3]);
    // Cover art starts exactly at the progress track's 10px inset
    // (content starts at x=54, so the cover's left edge is x=64).
    assert_eq!(pixel(63, 476), [20; 3]);
    assert_ne!(pixel(66, 476), [20; 3]);
    // Play/pause is strictly centered in the panel (content 54..900 -> 477):
    // an accent pause bar must land just left or right of center.
    assert!(
        pixel(470, 476) == [108, 196, 255] || pixel(484, 476) == [108, 196, 255],
        "pause icon off-center: {:?} {:?}",
        pixel(470, 476),
        pixel(484, 476)
    );
    // Window corners are rounded (10px): outside the arc the clear color
    // shows, inside it is the panel color, at every corner.
    assert_ne!(pixel(1, 1), [39; 3]);
    assert_eq!(pixel(898, 1), pixel(1, 1));
    assert_eq!(pixel(1, 508), pixel(1, 1));
    assert_eq!(pixel(5, 5), [39; 3]);
    // Content pane: bottom-right follows the window corner, but the
    // interior corners (top-right below the title bar, bottom-left by the
    // sidebar) stay square with the content background.
    assert_eq!(pixel(898, 508), pixel(1, 1));
    assert_eq!(pixel(898, 45), [20; 3]);
    assert_eq!(pixel(55, 508), [20; 3]);
    p.config.sidebar_expanded = true;
    p.config.light_ui = true;
    p.config.current_page = 0;
    p.config.lang = "zh-CN".into();
    assert!(sim(&p).snapshot(&Theme::Light).unwrap().matches_image(dir.join("light")).unwrap());
    // Maximized: corners go square (panel color reaches the corner).
    p.maximized = true;
    p.config.light_ui = false;
    assert!(sim(&p).snapshot(&Theme::Dark).unwrap().matches_image(dir.join("max")).unwrap());
    let maxed = image::open(dir.join("max-tiny-skia.png")).unwrap().to_rgb8();
    let mpx = |x: u32, y: u32| maxed.get_pixel(x * maxed.width() / 900, y * maxed.height() / 510).0;
    assert_eq!(mpx(1, 1), [39; 3]);
}
#[test]
fn window_corners_are_transparent() {
    // With the app's real (transparent-background) theme, snapshot corners
    // outside the frame radius stay fully transparent, inside is opaque.
    let p = fixture();
    let dir = PathBuf::from("target/headless-corners").join(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
            .to_string(),
    );
    std::fs::create_dir_all(&dir).unwrap();
    assert!(
        sim(&p).snapshot(&app_theme(false)).unwrap().matches_image(dir.join("corners")).unwrap()
    );
    let img = image::open(dir.join("corners-tiny-skia.png")).unwrap().to_rgba8();
    let px = |x: u32, y: u32| img.get_pixel(x * img.width() / 900, y * img.height() / 510).0;
    for (x, y) in [(1, 1), (898, 1), (1, 508), (898, 508)] {
        assert_eq!(px(x, y)[3], 0, "corner ({x},{y}) should be transparent");
    }
    assert_eq!(px(5, 5)[3], 255);
    assert_eq!(px(450, 255)[3], 255);
}
#[test]
fn hovered_last_row_does_not_cover_progress_thumb() {
    let mut p = fixture();
    p.tracks = Arc::new(
        (0..100)
            .map(|i| SongInfo {
                song_name: format!("Song {i}"),
                singer: "Artist".into(),
                duration: "03:00".into(),
                song_path: format!("song{i}"),
                ..SongInfo::default()
            })
            .collect(),
    );
    p.visible = matches(&p.tracks, "");
    p.current = None;
    // Row 12 straddles the list fold (its top sliver is the last thing
    // visible above the player panel); hovering it must not paint over
    // the progress thumb, which overflows upward into the same pixels.
    let mut ui = sim(&p);
    ui.point_at((110., 434.));
    ui.simulate([iced::Event::Mouse(iced::mouse::Event::CursorMoved {
        position: iced::Point::new(110., 434.),
    })]);
    for msg in ui.into_messages() {
        let _ = p.update(msg);
    }
    assert_eq!(p.hover, Some(12));
    let dir = PathBuf::from("target/headless-progress").join(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
            .to_string(),
    );
    std::fs::create_dir_all(&dir).unwrap();
    let mut ui = sim(&p);
    ui.point_at((110., 434.));
    ui.simulate([iced::Event::Mouse(iced::mouse::Event::CursorMoved {
        position: iced::Point::new(110., 434.),
    })]);
    assert!(ui.snapshot(&Theme::Dark).unwrap().matches_image(dir.join("fold")).unwrap());
    let img = image::open(dir.join("fold-tiny-skia.png")).unwrap().to_rgb8();
    let px = |x: u32, y: u32| img.get_pixel(x * img.width() / 900, y * img.height() / 510).0;
    // Thumb core (center ~118,440 after the radius inset) above the track
    // line stays accent-colored, not washed over by the hovered row.
    assert_eq!(px(118, 434), [108, 196, 255]);
    assert_eq!(px(80, 440), [108, 196, 255]);
}
#[test]
fn gallery_header_hover_clipped_at_pane_corner() {
    use iced::mouse;

    let p = fixture();
    let dir = PathBuf::from("target/headless-header").join(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
            .to_string(),
    );
    std::fs::create_dir_all(&dir).unwrap();
    let mut ui = sim(&p);
    ui.point_at((195., 55.));
    ui.simulate([iced::Event::Mouse(mouse::Event::CursorMoved {
        position: iced::Point::new(195., 55.),
    })]);
    assert!(ui.snapshot(&Theme::Dark).unwrap().matches_image(dir.join("hover")).unwrap());
    let img = image::open(dir.join("hover-tiny-skia.png")).unwrap().to_rgb8();
    let px = |x: u32, y: u32| img.get_pixel(x * img.width() / 900, y * img.height() / 510).0;
    // The first header cell's hover wash is square — except its top-left,
    // which follows the pane corner so the wash is clipped by the frame
    // instead of spilling square past the radius.
    assert_eq!(px(56, 41), [39, 39, 39]);
    assert_eq!(px(80, 41), [50, 50, 50]);
    assert_eq!(px(56, 69), [50, 50, 50]);
}
#[test]
fn search_page_matches_nsh() {
    let mut p = fixture();
    p.config.current_page = 1;
    // Underline rule under the empty input (2px primary, y≈68..70).
    let dir = PathBuf::from("target/headless-search").join(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
            .to_string(),
    );
    std::fs::create_dir_all(&dir).unwrap();
    assert!(sim(&p).snapshot(&Theme::Dark).unwrap().matches_image(dir.join("empty")).unwrap());
    let img = image::open(dir.join("empty-tiny-skia.png")).unwrap().to_rgb8();
    let px = |x: u32, y: u32| img.get_pixel(x * img.width() / 900, y * img.height() / 510).0;
    assert_eq!(px(200, 69), [108, 196, 255]);
    // Empty query: type-to-search hint, no count row.
    {
        let mut ui = sim(&p);
        assert!(ui.find("Type to search your music").is_ok());
    }
    // One match: singular count text.
    let _ = p.update(Message::Search("Taylor".into()));
    {
        let mut ui = sim(&p);
        assert!(ui.find("1 result found").is_ok());
    }
    // Zero matches: centered "0 results found" empty state.
    let _ = p.update(Message::Search("zzzz".into()));
    {
        let mut ui = sim(&p);
        assert!(ui.find("0 results found").is_ok());
        assert!(ui.find("Type to search your music").is_err());
    }
}
#[test]
fn scrollbar_has_no_track_strip() {
    let mut p = fixture();
    p.tracks = Arc::new(
        (0..100)
            .map(|i| SongInfo {
                song_name: format!("Song {i}"),
                singer: "Artist".into(),
                duration: "03:00".into(),
                song_path: format!("song{i}"),
                ..SongInfo::default()
            })
            .collect(),
    );
    p.visible = matches(&p.tracks, "");
    p.current = None;
    let dir = PathBuf::from("target/headless-scrollbar").join(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
            .to_string(),
    );
    std::fs::create_dir_all(&dir).unwrap();
    assert!(sim(&p).snapshot(&Theme::Dark).unwrap().matches_image(dir.join("tall")).unwrap());
    let img = image::open(dir.join("tall-tiny-skia.png")).unwrap().to_rgb8();
    let px = |x: u32, y: u32| img.get_pixel(x * img.width() / 900, y * img.height() / 510).0;
    // Below the thumb the track strip is invisible (content bg shows).
    assert_eq!(px(898, 300), [20; 3]);
    // The thumb itself is still drawn near the top.
    assert_ne!(px(898, 80), [20; 3]);
}
#[test]
fn title_close_hover_is_square_red() {
    use iced::mouse;

    let mut p = fixture();
    let mut ui = sim(&p);
    ui.point_at((879., 20.));
    ui.simulate([iced::Event::Mouse(mouse::Event::CursorMoved {
        position: iced::Point::new(879., 20.),
    })]);
    for msg in ui.into_messages() {
        let _ = p.update(msg);
    }
    assert_eq!(p.title_hover, Some(3));
    let dir = PathBuf::from("target/headless-title").join(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
            .to_string(),
    );
    std::fs::create_dir_all(&dir).unwrap();
    let mut ui = sim(&p);
    ui.point_at((879., 20.));
    assert!(ui.snapshot(&Theme::Dark).unwrap().matches_image(dir.join("close-hover")).unwrap());
    let img = image::open(dir.join("close-hover-tiny-skia.png")).unwrap().to_rgb8();
    let px = |x: u32, y: u32| img.get_pixel(x * img.width() / 900, y * img.height() / 510).0;
    // Square hover: the red wash reaches the top edge of the button...
    assert_eq!(px(890, 1), [232, 17, 35]);
    // ...but the extreme corner is clipped by the window radius.
    assert_ne!(px(899, 1), [232, 17, 35]);
}
#[test]
fn theme_sidebar_sort_and_scrub() {
    let mut p = fixture();
    for (x, y) in [(741., 20.), (27., 67.)] {
        for msg in tap(&p, x, y) {
            let _ = p.update(msg);
        }
    }
    assert!(p.config.light_ui);
    assert!(p.config.sidebar_expanded);
    // The simulator runs no Tick subscription, so settle the 200ms expand
    // animation explicitly to its expanded end state.
    p.sidebar_anim = None;
    p.sidebar_width = 200.;
    p.sidebar_labels = 1.;
    for msg in tap(&p, 330., 55.) {
        let _ = p.update(msg);
    }
    assert!(!p.config.sort_ascending);
    assert_eq!(p.tracks[p.current.unwrap()].song_name, "Love Story");
    let messages = tap(&p, 550., 440.);
    assert!(messages.iter().any(|m| matches!(m,Message::Preview(t) if (t-118.).abs()<1.)));
    assert!(messages.iter().any(|m| matches!(m, Message::Commit)));
}
#[test]
fn sidebar_animation_midpoint() {
    let mut p = fixture();
    for msg in tap(&p, 27., 67.) {
        let _ = p.update(msg);
    }
    assert!(p.config.sidebar_expanded);
    assert!(p.sidebar_anim.is_some());
    // Pretend 100ms of the 200ms ease-out already elapsed, then snapshot
    // the mid-animation frame (partial width, labels near full opacity).
    p.sidebar_anim.as_mut().unwrap().start =
        Instant::now().checked_sub(Duration::from_millis(100)).unwrap();
    p.advance_sidebar();
    assert!((p.sidebar_width - 181.75).abs() < 0.01, "{}", p.sidebar_width);
    assert!(p.sidebar_labels > 0.99 && p.sidebar_labels <= 1.);
    let dir = PathBuf::from("target/headless-sidebar").join(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
            .to_string(),
    );
    std::fs::create_dir_all(&dir).unwrap();
    assert!(sim(&p).snapshot(&Theme::Dark).unwrap().matches_image(dir.join("mid")).unwrap());
    // Toggling back mid-flight reverses from the current animated width.
    let _ = p.update(Message::Expand);
    assert!(!p.config.sidebar_expanded);
    let anim = p.sidebar_anim.unwrap();
    assert!((anim.from_width - 181.75).abs() < 0.01, "{}", anim.from_width);
    assert_eq!(anim.to_width, 54.);
}
#[test]
fn embedded_cover_loads() {
    use std::io::Cursor;

    let mut p = fixture();
    p.config.current_page = 2;
    p.details = Arc::new(media::Details {
        lines: vec![(0., "Line".into())],
        ..Default::default()
    });
    let dir = PathBuf::from("target/headless-cover").join(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
            .to_string(),
    );
    std::fs::create_dir_all(&dir).unwrap();
    for format in [
        image::ImageFormat::Png,
        image::ImageFormat::Jpeg,
        image::ImageFormat::WebP,
        image::ImageFormat::Bmp,
        image::ImageFormat::Gif,
    ] {
        let solid = image::RgbaImage::from_pixel(16, 16, image::Rgba([255, 0, 0, 255]));
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgba8(solid)
            .write_to(&mut Cursor::new(&mut bytes), format)
            .unwrap();
        p.details = Arc::new(media::Details {
            cover: Some(iced::widget::image::Handle::from_bytes(bytes)),
            lines: vec![(0., "Line".into())],
            ..Default::default()
        });
        let shot = sim(&p).snapshot(&Theme::Dark).unwrap();
        assert!(shot.matches_image(dir.join(format!("cover-{format:?}"))).unwrap());
        let img =
            image::open(dir.join(format!("cover-{format:?}-tiny-skia.png"))).unwrap().to_rgb8();
        let (w, h) = img.dimensions();
        let mut red = 0u32;
        for y in 60..340 {
            for x in 60..300 {
                let px = img.get_pixel(x * w / 900, y * h / 510).0;
                if px[0] > 200 && px[1] < 80 && px[2] < 80 {
                    red += 1;
                }
            }
        }
        assert!(red > 500, "{format:?} embedded cover was not rendered ({red} red pixels)");
    }
}
#[test]
fn controls_only_on_gallery() {
    // NSH renders the player panel only on page 0, so the transport button
    // exists (and toggles) there and nowhere else.
    let mut p = fixture();
    for page in 0..=4 {
        p.config.current_page = page;
        let toggles = tap(&p, 477., 480.).iter().any(|m| matches!(m, Message::Toggle));
        assert_eq!(toggles, page == 0, "page {page}");
    }
}
#[test]
fn settings_label_toggles_spectrum() {
    let mut p = fixture();
    p.config.current_page = 3;
    p.config.show_spectrum = false;
    let mut ui = sim(&p);
    ui.click("Spectrum display").unwrap();
    for msg in ui.into_messages() {
        let _ = p.update(msg);
    }
    assert!(p.config.show_spectrum);
    // The checkbox itself toggles back.
    let mut ui = sim(&p);
    ui.click("Keep in system tray when closing").unwrap();
    for msg in ui.into_messages() {
        let _ = p.update(msg);
    }
    assert!(p.config.close_to_tray);
}
#[test]
fn lyrics_line_seeks() {
    let mut p = fixture();
    p.config.current_page = 2;
    p.details = Arc::new(media::Details {
        lines: vec![
            (0., "First line".into()),
            (10., "Current line".into()),
            (20., "Next line".into()),
        ],
        ..Default::default()
    });
    let mut ui = sim(&p);
    ui.click("Next line").unwrap();
    assert!(
        ui.into_messages().any(|m| matches!(m, Message::Seek(t) if t == 20.)),
        "clicking a lyric line must seek to its timestamp"
    );
}
#[test]
fn volume_slider_preview_then_commit() {
    use iced::mouse;

    let mut p = fixture();
    // Hovering the volume corner opens the slider (NSH hover behavior).
    let mut ui = sim(&p);
    ui.point_at((857., 476.));
    ui.simulate([iced::Event::Mouse(mouse::Event::CursorMoved {
        position: iced::Point::new(857., 476.),
    })]);
    let msgs: Vec<Message> = ui.into_messages().collect();
    assert!(
        msgs.iter().any(|m| matches!(m, Message::VolumePanel(true))),
        "hover must open the volume slider: {msgs:?}"
    );
    for m in msgs {
        let _ = p.update(m);
    }
    assert!(p.volume_open);
    // Snapshot the opened slider (right edge, vertically centered in the bar).
    let dir = PathBuf::from("target/headless-volume").join(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
            .to_string(),
    );
    std::fs::create_dir_all(&dir).unwrap();
    assert!(sim(&p).snapshot(&Theme::Dark).unwrap().matches_image(dir.join("open")).unwrap());
    // Dragging the vertical slider up previews rising values; releasing commits.
    let mut ui = sim(&p);
    ui.point_at((888., 486.));
    ui.simulate([iced::Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left))]);
    ui.simulate([iced::Event::Mouse(mouse::Event::CursorMoved {
        position: iced::Point::new(888., 466.),
    })]);
    ui.simulate([iced::Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left))]);
    let msgs: Vec<Message> = ui.into_messages().collect();
    let values: Vec<f32> = msgs
        .iter()
        .filter_map(|m| {
            if let Message::Volume(v) = m {
                Some(*v)
            } else {
                None
            }
        })
        .collect();
    assert!(!values.is_empty(), "drag must preview volume: {msgs:?}");
    assert!(
        values.windows(2).all(|w| w[1] >= w[0]),
        "dragging up must not decrease volume: {values:?}"
    );
    assert!(
        msgs.iter().any(|m| matches!(m, Message::VolumeCommit)),
        "releasing the slider must commit: {msgs:?}"
    );
}
#[test]
fn context_menu_cancel() {
    use iced::mouse;
    let mut p = fixture();
    let mut ui = sim(&p);
    ui.point_at((200., 84.));
    ui.simulate([iced::Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Right))]);
    for msg in ui.into_messages() {
        let _ = p.update(msg);
    }
    assert_eq!(p.dialog.as_ref().unwrap().title, "Deadman");
    let mut ui = sim(&p);
    ui.click("Delete song…").unwrap();
    for msg in ui.into_messages() {
        let _ = p.update(msg);
    }
    assert!(matches!(p.dialog.as_ref().unwrap().kind, editor::Kind::Delete));
    let mut ui = sim(&p);
    ui.click("Cancel").unwrap();
    for msg in ui.into_messages() {
        let _ = p.update(msg);
    }
    assert!(p.dialog.is_none());
    assert_eq!(p.tracks.len(), 12);
}
