//! Deterministic headless fixtures. They have no audio device or filesystem dependency.
use super::*;

pub(crate) type Scene = (&'static str, fn(&mut State));

pub const SCENES: &[Scene] = &[
    ("expanded", |s| s.cfg.sidebar_expanded = true),
    ("settings", |s| s.cfg.current_page = 3),
    ("about", |s| s.cfg.current_page = 4),
    ("lyrics", |s| s.cfg.current_page = 2),
    ("zh", |s| {
        s.cfg.lang = "zh".into();
        s.translate()
    }),
    ("gallery", gallery),
    ("playing", |s| {
        gallery(s);
        s.playing = true;
        s.cfg.play_mode = PlayMode::Random;
        s.bars = (0..spectrum::SPECTRUM_BINS)
            .map(|i| {
                let d = (i as f32 - 23.5).abs();
                0.04 + 0.69 / (1. + d * d * 0.16)
            })
            .collect();
    }),
    ("search", |s| {
        gallery(s);
        s.cfg.current_page = 1;
        s.query = TextEdit::new("12");
        s.search()
    }),
    ("lines", |s| {
        gallery(s);
        s.cfg.current_page = 2
    }),
    ("editor", |s| {
        gallery(s);
        s.dialog = Dialog::Edit(Box::new(editor::Form::new(&s.songs[0])))
    }),
];
pub fn gallery(s: &mut State) {
    s.songs = (0..100)
        .map(|i| SongInfo {
            id: i,
            song_name: format!("Track {}", i + 1),
            singer: if i == 2 {
                "长标题测试 · A very long artist name that needs an ellipsis".into()
            } else {
                "Studio".into()
            },
            duration: "03:20".into(),
            duration_secs: 200.,
            song_path: format!("fixture-{i}"),
        })
        .collect();
    s.sort();
    s.current = Some(2);
    s.loaded = true;
    s.cfg.progress = 25.;
    s.lyrics = (0..30)
        .map(|i| LyricItem {
            time: i as f32 * 5.,
            duration: 5.,
            text: format!("Line {}", i + 1),
        })
        .collect();
}
