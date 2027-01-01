use zeedle_core::library::{self as shared, SortField};

use super::*;

impl State {
    pub fn sort(&mut self) {
        let field = match self.cfg.sort_key {
            SortKey::BySongName => SortField::Title,
            SortKey::BySinger => SortField::Artist,
            SortKey::ByDuration => SortField::Duration,
        };
        self.order = shared::sorted_indices(&self.songs, field, self.cfg.sort_ascending);
        self.search()
    }
    pub fn search(&mut self) {
        self.results = shared::search_indices(&self.songs, &self.query.text);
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
            self.history.record(path.clone());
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
    pub fn step(&mut self, forward: bool, tx: &mut Tx) {
        // The shared core selection steps through the displayed (sorted)
        // queue and applies the history side effect itself.
        let queue: Vec<String> =
            self.order.iter().map(|&i| self.songs[i].song_path.clone()).collect();
        let current =
            self.current.and_then(|i| self.songs.get(i)).map(|song| song.song_path.clone());
        if let Some(position) =
            self.history.step(&queue, current.as_ref(), self.cfg.play_mode, forward)
        {
            self.load(self.order[position], true, false, tx);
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
        #[cfg(windows)]
        let update_busy = self.update_busy();
        #[cfg(not(windows))]
        let update_busy = false;
        if update_busy {
            tx.wake_at(now + 0.1);
        }
        if now < self.next_sample {
            return update_busy;
        }
        if self.loading {
            self.next_sample = now + 0.04;
            self.pulse = (now * std::f64::consts::TAU / 1.2).sin() as f32;
            tx.wake_at(self.next_sample);
            if !self.loaded {
                return true;
            }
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
        if self.loading {
            return true;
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
            || update_busy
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
