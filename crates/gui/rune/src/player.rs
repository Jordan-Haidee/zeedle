use std::fmt::Write as _;

use super::*;

fn score(field: &str, q: &str, weights: [i32; 3]) -> i32 {
    let value = field.to_lowercase();
    if value == q {
        weights[0]
    } else if value.starts_with(q) {
        weights[1]
    } else if value.contains(q) {
        weights[2]
    } else {
        0
    }
}

fn sort_text(value: &str) -> String {
    let mut key = String::new();
    let mut chars = value.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_digit() {
            let mut digits = String::from(c);
            while let Some(d) = chars.next_if(char::is_ascii_digit) {
                digits.push(d)
            }
            let n = digits.trim_start_matches('0');
            let _ = write!(key, "0{:08}{n}", n.len());
        } else {
            key.extend(c.to_lowercase())
        }
    }
    key
}
impl State {
    pub fn sort(&mut self) {
        self.order = (0..self.songs.len()).collect();
        let songs = &self.songs;
        // Reverse twice for descending order so equal keys keep their scan order.
        if !self.cfg.sort_ascending {
            self.order.reverse()
        }
        match self.cfg.sort_key {
            SortKey::ByDuration => self
                .order
                .sort_by(|&a, &b| songs[a].duration_secs.total_cmp(&songs[b].duration_secs)),
            key => self.order.sort_by_cached_key(|&i| {
                sort_text(if key == SortKey::BySinger {
                    &songs[i].singer
                } else {
                    &songs[i].song_name
                })
            }),
        }
        if !self.cfg.sort_ascending {
            self.order.reverse()
        }
        self.search()
    }
    pub fn search(&mut self) {
        let q = self.query.text.trim().to_lowercase();
        self.results.clear();
        if q.is_empty() {
            return;
        }
        let mut scores: Vec<_> = self
            .songs
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                let rank =
                    score(&s.song_name, &q, [100, 80, 60]) + score(&s.singer, &q, [50, 40, 20]);
                (rank > 0).then_some((-rank, i))
            })
            .collect();
        scores.sort_unstable();
        self.results.extend(scores.into_iter().map(|(_, i)| i))
    }
    pub fn song(&self) -> Option<&SongInfo> {
        self.current.and_then(|i| self.songs.get(i))
    }
    pub fn duration(&self) -> f32 {
        self.song().map_or(0., |v| v.duration_secs)
    }
    pub fn position(&self) -> f32 {
        match self.seek {
            Seek::Idle => self.cfg.progress,
            Seek::Drag(p) | Seek::Pending(p, _) => p,
        }
    }
    pub fn active(&self) -> Option<usize> {
        self.lyrics.partition_point(|l| l.time <= self.position()).checked_sub(1)
    }
    pub fn follow(&mut self, tx: &mut Tx) {
        if self.cfg.current_page == 2
            && tx.clock() >= self.manual_until
            && let Some(i) = self.active()
            && Some(i) != self.last_line
        {
            self.last_line = Some(i);
            self.ignore_until = tx.clock() + 0.35;
            tx.scroll_to_instant("lyrics-list", 0., i.saturating_sub(5) as f32 * 40.);
        }
    }
    pub fn details(&mut self, i: usize) {
        let path = self.songs[i].song_path.clone();
        let id = self.scan_id;
        self.background(
            move || {
                let d = library::track_details(Path::new(&path));
                (d.album, d.lyrics, artwork(&d.cover))
            },
            move |s, (album, lyrics, art), tx| {
                if s.current == Some(i) && id == s.scan_id {
                    s.album = album;
                    #[cfg(windows)]
                    s.album_changed();
                    s.lyrics = lyrics;
                    s.art = art;
                    s.last_line = None;
                    s.follow(tx)
                }
            },
        )
    }
    fn request_sample(&mut self, tx: &mut Tx) {
        self.poll_until = tx.clock() + 1.6;
        self.next_sample = tx.clock() + 0.1;
        tx.wake_at(self.next_sample)
    }
    pub fn load(&mut self, i: usize, play: bool, record: bool, tx: &mut Tx) {
        let path = self.songs[i].song_path.clone();
        if record {
            self.history.truncate(self.cursor);
            self.history.push(path.clone());
            self.cursor = self.history.len()
        }
        self.cfg.current_song_path = Some(path.clone().into());
        self.current = Some(i);
        self.cfg.progress = 0.;
        self.seek = Seek::Idle;
        self.playing = play;
        self.loaded = true;
        self.error.clear();
        self.album.clear();
        self.lyrics.clear();
        self.art = None;
        self.manual_until = 0.;
        self.details(i);
        if self.app.is_some() {
            audio::set_volume(self.cfg.volume);
            audio::set_spectrum_enabled(self.cfg.show_spectrum);
            audio::play(path, play);
            self.request_sample(tx)
        }
    }
    pub fn stop(&mut self) {
        let loaded = self.loaded;
        self.loaded = false;
        self.playing = false;
        self.cfg.progress = 0.;
        self.seek = Seek::Idle;
        self.bars.clear();
        self.next_sample = f64::INFINITY;
        if self.app.is_some() && loaded {
            audio::stop()
        }
    }
    pub fn toggle(&mut self, tx: &mut Tx) {
        if self.loaded {
            self.playing = !self.playing;
            if self.app.is_some() {
                let _ = audio::set_paused(!self.playing);
                self.request_sample(tx)
            }
        } else if let Some(i) = self.current.or_else(|| self.order.first().copied()) {
            self.load(i, true, self.current.is_none(), tx)
        }
    }
    fn next(&self, forward: bool) -> Option<(usize, Option<usize>)> {
        let count = self.order.len();
        if count == 0 {
            return None;
        }
        if self.cfg.play_mode == PlayMode::Random {
            let cursor = if forward {
                Some(self.cursor + 1)
            } else {
                self.cursor.checked_sub(1)
            };
            if let Some(c) = cursor
                && c > 0
                && let Some(path) = self.history.get(c - 1)
                && let Some(i) = self.songs.iter().position(|s| s.song_path == *path)
            {
                return Some((i, Some(c)));
            }
            if forward {
                let mut n = rand::random_range(
                    0..(count - usize::from(count > 1 && self.current.is_some())),
                );
                if count > 1 && self.current.is_some_and(|i| n >= i) {
                    n += 1
                }
                return Some((n, None));
            }
        }
        if forward
            && self.cfg.play_mode == PlayMode::Recursive
            && let Some(i) = self.current
        {
            return Some((i, None));
        }
        let index = self.order.iter().position(|&v| Some(v) == self.current);
        let next = if forward {
            index.map_or(0, |i| (i + 1) % count)
        } else {
            (index.unwrap_or(0) + count - 1) % count
        };
        Some((self.order[next], None))
    }
    pub fn step(&mut self, forward: bool, tx: &mut Tx) {
        if let Some((i, cursor)) = self.next(forward) {
            if let Some(c) = cursor {
                self.cursor = c
            }
            self.load(
                i,
                true,
                cursor.is_none() && (!forward || self.cfg.play_mode != PlayMode::Recursive),
                tx,
            )
        }
    }
    pub fn seek_to(&mut self, p: f32, tx: &mut Tx) {
        let p = p.clamp(0., self.duration());
        self.cfg.progress = p;
        self.seek = Seek::Idle;
        if self.loaded && self.app.is_some() {
            self.seek = Seek::Pending(p, tx.clock() + 1.5);
            audio::seek(p);
            self.request_sample(tx)
        }
    }
    fn skip(&mut self, forward: bool, tx: &mut Tx) {
        let p = self.position();
        let next = if self.cfg.current_page == 2 && !self.lyrics.is_empty() {
            if forward {
                self.lyrics.iter().find(|l| l.time > p + 0.5).map_or(p, |l| l.time)
            } else {
                self.lyrics.iter().rev().find(|l| l.time < p - 0.5).map_or(0., |l| l.time)
            }
        } else if forward {
            p + 15.
        } else {
            p - 15.
        };
        self.seek_to(next, tx)
    }
    pub fn poll(&mut self, now: f64, tx: &mut Tx) -> bool {
        #[cfg(windows)]
        self.sync_media();
        if let Some(w) = &mut self.writer {
            w.changed(&self.cfg)
        }
        if now < self.next_sample {
            return false;
        }
        let p = audio::snapshot();
        let before = (self.playing, self.position(), self.loaded);
        if p.completed != self.completed {
            self.completed = p.completed;
            if self.loaded {
                self.step(true, tx);
                return true;
            }
        }
        self.playing = !p.paused;
        if !p.error.is_empty() {
            self.error = p.error;
            self.loaded = false;
            self.playing = false
        }
        self.cfg.progress = p.position;
        if let Seek::Pending(target, end) = self.seek
            && ((target - p.position).abs() <= 0.5 || now >= end)
        {
            self.seek = Seek::Idle
        }
        if self.playing && self.cfg.show_spectrum {
            self.bars = p.spectrum
        } else {
            self.bars.clear()
        }
        if self.playing {
            self.follow(tx)
        }
        if self.playing || now < self.poll_until {
            self.next_sample = now + 0.1;
            tx.wake_at(self.next_sample)
        } else {
            self.next_sample = f64::INFINITY
        }
        self.playing
            || before != (self.playing, self.position(), self.loaded)
            || !self.error.is_empty()
    }
    pub fn key(&mut self, ev: &KeyEvent, tx: &mut Tx) -> bool {
        if !matches!(self.dialog, Dialog::None) {
            if ev.key == Key::Escape {
                self.dismiss();
                return true;
            }
            return false;
        }
        if self.query.focused {
            return false;
        }
        match &ev.key {
            Key::Text(c) if c == " " => self.toggle(tx),
            Key::Function(n @ 1..=5) => self.navigate(i32::from(*n) - 1, tx),
            Key::Left => self.skip(false, tx),
            Key::Right => self.skip(true, tx),
            Key::Up | Key::Media(MediaKey::Previous) => self.step(false, tx),
            Key::Down | Key::Media(MediaKey::Next) => self.step(true, tx),
            Key::Media(MediaKey::PlayPause) => self.toggle(tx),
            Key::Media(MediaKey::Pause) if self.playing => self.toggle(tx),
            Key::Media(MediaKey::Play) if !self.playing => self.toggle(tx),
            Key::Media(MediaKey::Stop) => self.stop(),
            _ => return false,
        }
        true
    }
}
