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
    p.config.sidebar_expanded = true;
    p.config.light_ui = true;
    p.config.current_page = 0;
    p.config.lang = "zh-CN".into();
    assert!(sim(&p).snapshot(&Theme::Light).unwrap().matches_image(dir.join("light")).unwrap());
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
    for msg in tap(&p, 330., 55.) {
        let _ = p.update(msg);
    }
    assert!(!p.config.sort_ascending);
    assert_eq!(p.tracks[p.current.unwrap()].song_name, "Love Story");
    let messages = tap(&p, 550., 438.);
    assert!(messages.iter().any(|m| matches!(m,Message::Preview(t) if (t-118.).abs()<1.)));
    assert!(messages.iter().any(|m| matches!(m, Message::Commit)));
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
