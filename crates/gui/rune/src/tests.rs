use rune::{Env, Runtime};

use super::*;
fn runtime() -> Runtime<State> {
    let mut s = State::new(Config::default());
    scenes::gallery(&mut s);
    let mut rt = AppSpec {
        on_key: Some(State::key),
        poll: Some(State::poll),
        ..AppSpec::new("test", (900., 510.), || State::new(Config::default()), ui::view)
    }
    .with_state(s)
    .headless_runtime(
        (900., 510.),
        Env {
            system_dark: true,
            scale: 1.,
        },
    );
    rt.frame(0.);
    rt
}
fn tap(rt: &mut Runtime<State>, k: &str) {
    let (x, y) = rt.find(k).unwrap_or_else(|| panic!("missing {k}"));
    rt.pointer_down(x, y);
    rt.pointer_up(x, y);
    rt.frame(1. / 60.);
}
fn key(rt: &mut Runtime<State>, key: Key) {
    rt.key(key.into());
    rt.frame(1. / 60.);
}
#[test]
fn sorting_waits_for_library() {
    let mut rt = runtime();
    rt.state.loading = true;
    rt.state.loaded = false;
    rt.state.next_sample = 0.;
    rt.state.cfg.progress = 42.;
    rt.frame(0.05);
    let ascending = rt.state.cfg.sort_ascending;
    tap(&mut rt, "sort-Title");
    assert_eq!(rt.state.cfg.sort_ascending, ascending);
    assert_eq!(rt.state.cfg.progress, 42.);
    rt.state.loading = false;
    rt.frame(0.05);
    tap(&mut rt, "sort-Title");
    assert_ne!(rt.state.cfg.sort_ascending, ascending);
}

#[test]
fn sidebar_moves_and_settles() {
    let mut rt = runtime();
    let start = rt.presented("sidebar").unwrap().0[2];
    tap(&mut rt, "sidebar-toggle");
    for _ in 0..5 {
        rt.frame(1. / 60.);
    }
    let middle = rt.presented("sidebar").unwrap().0[2];
    for _ in 0..40 {
        rt.frame(1. / 60.);
    }
    let end = rt.presented("sidebar").unwrap().0[2];
    assert!(start < middle && middle < end, "{start} {middle} {end}");
    assert_eq!((start, end), (54., 200.));
}
#[test]
fn transport_seek_sort_and_random_history() {
    let mut rt = runtime();
    tap(&mut rt, "control-play-pause");
    assert!(rt.state.playing);
    tap(&mut rt, "progress-seek");
    assert!((rt.state.position() - 100.).abs() < 1., "{}", rt.state.position());
    tap(&mut rt, "control-next");
    assert_eq!(rt.state.current, Some(3));
    tap(&mut rt, "control-repeat");
    tap(&mut rt, "control-next");
    assert_eq!(rt.state.current, Some(3));
    tap(&mut rt, "control-previous");
    assert_eq!(rt.state.current, Some(2));
    tap(&mut rt, "control-shuffle");
    tap(&mut rt, "control-next");
    let pick = rt.state.current;
    assert_ne!(pick, Some(2));
    tap(&mut rt, "control-previous");
    assert_eq!(rt.state.current, Some(2));
    tap(&mut rt, "control-next");
    assert_eq!(rt.state.current, pick);
    tap(&mut rt, "sort-Title");
    assert_eq!(rt.state.order[0], 99);
}
#[test]
fn search_typing_focus_and_shortcuts() {
    let mut rt = runtime();
    tap(&mut rt, "nav-1");
    tap(&mut rt, "song-search");
    key(&mut rt, Key::Text("12".into()));
    assert_eq!(rt.state.results, vec![11]);
    key(&mut rt, Key::Text(" ".into()));
    assert!(!rt.state.playing);
    tap(&mut rt, "nav-0");
    key(&mut rt, Key::Text(" ".into()));
    assert!(rt.state.playing);
    key(&mut rt, Key::Function(3));
    assert_eq!(rt.state.cfg.current_page, 2);
    assert_eq!(rt.state.active(), Some(5));
    key(&mut rt, Key::Right);
    assert_eq!(rt.state.position(), 30.);
    tap(&mut rt, "lyric-2");
    assert_eq!(rt.state.position(), 10.);
}
#[test]
fn settings_and_translation() {
    let mut rt = runtime();
    tap(&mut rt, "nav-3");
    tap(&mut rt, "language-zh");
    assert_eq!(rt.state.t("Gallery"), "曲库");
    tap(&mut rt, "Follow system theme");
    tap(&mut rt, "theme-toggle");
    assert!(rt.state.cfg.light_ui);
    tap(&mut rt, "Spectrum display");
    assert!(!rt.state.cfg.show_spectrum);
    tap(&mut rt, "nav-4");
    assert!(rt.find("screen-4").is_some());
}
#[test]
fn row_double_click_menu_and_cancel() {
    let mut rt = runtime();
    tap(&mut rt, "song-row-1");
    assert!(!rt.state.playing);
    tap(&mut rt, "song-row-1");
    assert_eq!(rt.state.current, Some(1));
    let (x, y) = rt.find("song-row-0").unwrap();
    rt.secondary_down(x, y);
    rt.secondary_up(x, y);
    rt.frame(0.02);
    tap(&mut rt, "edit");
    assert!(rt.find("edit-title").is_some());
    tap(&mut rt, "cancel");
    assert!(matches!(rt.state.dialog, Dialog::None));
    rt.secondary_down(x, y);
    rt.secondary_up(x, y);
    rt.frame(0.02);
    tap(&mut rt, "delete");
    assert!(rt.find("confirm-delete").is_some());
    tap(&mut rt, "cancel");
    assert!(matches!(rt.state.dialog, Dialog::None));
}
#[test]
fn volume_drag_commits_on_release() {
    let mut rt = runtime();
    let (x, y) = rt.find("volume-control").unwrap();
    rt.pointer_move(x, y);
    rt.frame(0.02);
    let (x, y) = rt.find("volume-slider").unwrap();
    rt.pointer_down(x, y);
    rt.pointer_move(x, y + 10.);
    rt.frame(0.02);
    assert_eq!(rt.state.cfg.volume, 1.);
    rt.pointer_up(x, y + 10.);
    rt.frame(0.02);
    assert!((rt.state.cfg.volume - 0.25).abs() < 0.03);
}
#[test]
fn search_rank_and_tied_lyrics() {
    let mut s = State::new(Config::default());
    scenes::gallery(&mut s);
    s.songs[4].singer = "Track 1".into();
    s.query = TextEdit::new(" track 1 ");
    s.search();
    assert_eq!(s.results[0], 0);
    assert_eq!(s.results.last(), Some(&4));
    s.lyrics[6].time = 25.;
    assert_eq!(s.active(), Some(6));
}

fn wav(directory: &Path) -> PathBuf {
    let path = directory.join("silence.wav");
    let mut bytes = b"RIFF".to_vec();
    let size = 44100_u32 * 2 * 3;
    bytes.extend((36 + size).to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16_u32.to_le_bytes());
    bytes.extend(1_u16.to_le_bytes());
    bytes.extend(1_u16.to_le_bytes());
    bytes.extend(44100_u32.to_le_bytes());
    bytes.extend(88200_u32.to_le_bytes());
    bytes.extend(2_u16.to_le_bytes());
    bytes.extend(16_u16.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend(size.to_le_bytes());
    bytes.resize(44 + size as usize, 0);
    std::fs::write(&path, bytes).unwrap();
    path
}
struct Temp(PathBuf);
impl Temp {
    fn new(name: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "zeedle-rune-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
#[test]
fn scan_tag_and_read_back() {
    let dir = Temp::new("tags");
    let path = wav(&dir.0);
    let songs = library::scan(&dir.0);
    assert_eq!(songs.len(), 1);
    assert_eq!(songs[0].duration, "00:03");
    let error =
        library::update_metadata(&path, " Title ", "Artist", "Test", Path::new(""), Path::new(""));
    assert_eq!(error, "");
    let m = library::editor_metadata(&path);
    assert_eq!(
        (m.title.as_str(), m.artist.as_str(), m.album.as_str()),
        ("Title", "Artist", "Test")
    );
    let bad =
        library::update_metadata(&path, "bad", "Artist", "", Path::new("bad.txt"), Path::new(""));
    assert_ne!(bad, "");
    assert_eq!(library::editor_metadata(&path), m);
}
#[test]
#[ignore = "requires an audio output device"]
fn silent_playback() {
    use std::time::{Duration, Instant};
    fn wait(f: impl Fn(&audio::PlaybackState) -> bool) {
        let start = Instant::now();
        loop {
            let p = audio::snapshot();
            assert!(p.error.is_empty(), "{:?}", p.error);
            if f(&p) {
                return;
            }
            assert!(start.elapsed() < Duration::from_secs(6), "timeout {p:?}");
            std::thread::sleep(Duration::from_millis(50))
        }
    }
    let dir = Temp::new("audio");
    let path = wav(&dir.0);
    audio::play(path.to_string_lossy().into_owned(), false);
    wait(|p| p.paused && p.duration > 2.9);
    audio::set_volume(0.25);
    let _ = audio::set_paused(false);
    wait(|p| !p.paused && p.position > 0.1 && p.volume == 0.25);
    let _ = audio::set_paused(true);
    wait(|p| p.paused);
    audio::seek(2.);
    wait(|p| (p.position - 2.).abs() < 0.2);
    let _ = audio::set_paused(false);
    wait(|p| p.completed == 1 && p.paused);
    audio::stop();
    wait(|p| p.duration == 0.);
}

#[test]
fn virtualized_rows_scroll_and_restore() {
    let mut rt = runtime();
    assert!(rt.find("song-row-99").is_none());
    rt.wheel(420., 150., -480.);
    for _ in 0..20 {
        rt.frame(1. / 30.);
    }
    let offset = rt.state.cfg.gallery_viewport_y;
    assert!(offset > 100., "scroll offset {offset}");
    tap(&mut rt, "nav-1");
    tap(&mut rt, "nav-0");
    rt.frame(0.02);
    assert!((rt.scroll_offset_f64("gallery").unwrap().1 - f64::from(offset)).abs() < 2.);
}
#[test]
fn progress_drag_preview_and_double_click_navigation() {
    let mut rt = runtime();
    let (x, y) = rt.find("progress-seek").unwrap();
    rt.pointer_down(x, y);
    rt.pointer_move(x + 206., y);
    rt.frame(0.02);
    assert!(rt.find("progress-thumb-time").is_some());
    assert!((rt.state.position() - 150.).abs() < 0.5);
    rt.pointer_up(x + 206., y);
    rt.frame(0.02);
    assert!(rt.find("progress-thumb-time").is_none());
    tap(&mut rt, "player-time");
    tap(&mut rt, "player-time");
    assert_eq!(rt.state.cfg.current_page, 2);
    tap(&mut rt, "lyrics-artwork");
    tap(&mut rt, "lyrics-artwork");
    assert_eq!(rt.state.cfg.current_page, 0);
}
#[test]
fn rendered_layout_and_idle() {
    let mut rt = runtime();
    let rect = |k: &str| rt.presented(k).unwrap().0;
    assert_eq!(rect("sidebar"), [1., 41., 54., 468.]);
    assert_eq!(rect("progress-seek"), [65., 437., 824., 4.]);
    assert_eq!(rect("control-play-pause"), [459., 457., 36., 36.]);
    assert_eq!(rect("song-row-0")[3], 30.);
    assert!(rt.state.next_sample.is_infinite());
    for _ in 0..60 {
        if !rt.animating() {
            break;
        }
        rt.frame(1. / 60.);
    }
    assert!(!rt.animating(), "idle runtime kept requesting frames after one second");
}
#[test]
fn required_fields_prevent_metadata_write() {
    let mut rt = runtime();
    let (x, y) = rt.find("song-row-0").unwrap();
    rt.secondary_down(x, y);
    rt.secondary_up(x, y);
    rt.frame(0.02);
    tap(&mut rt, "edit");
    if let Dialog::Edit(f) = &mut rt.state.dialog {
        f.clear_artist()
    }
    tap(&mut rt, "edit-save");
    assert!(matches!(&rt.state.dialog,Dialog::Edit(f) if f.invalid()));
    key(&mut rt, Key::Escape);
    assert!(matches!(rt.state.dialog, Dialog::None));
}

#[test]
fn spectrum_worker_separates_channels_and_bounds_bars() {
    use std::{
        sync::{Arc, Mutex, atomic::AtomicBool, mpsc},
        time::{Duration, Instant},
    };

    use spectrum::{FFT_SIZE, SPECTRUM_BINS_PER_CH, SpectrumChunk};
    let (send, recv) = mpsc::sync_channel(1);
    let bars = Arc::new(Mutex::new(spectrum::default_spectrum()));
    spectrum::try_start_spectrum_worker(recv, bars.clone(), Arc::new(AtomicBool::new(true)));
    let mut left = [0.; FFT_SIZE];
    left[FFT_SIZE / 2] = 1.;
    send.send(SpectrumChunk {
        left,
        right: [0.; FFT_SIZE],
    })
    .unwrap();
    let start = Instant::now();
    loop {
        let result = bars.lock().unwrap().clone();
        if result[0] > 0. {
            assert_eq!(result.len(), SPECTRUM_BINS_PER_CH * 2);
            assert!(result.iter().all(|x| (0.0..=1.0).contains(x)));
            assert!(result[SPECTRUM_BINS_PER_CH..].iter().all(|&x| x == 0.));
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(3));
        std::thread::sleep(Duration::from_millis(10));
    }
}
