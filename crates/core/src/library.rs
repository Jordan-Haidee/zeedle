//! Shared music library. Scan on a worker; UI row orders never mutate the playback queue.
use std::{cmp::Reverse, fmt::Write as _, path::Path, time::Instant};

use lofty::{
    error::LoftyError,
    file::{AudioFile, TaggedFileExt},
    tag::Accessor,
};
use pinyin::ToPinyin;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SongInfo {
    pub id: i32,
    pub song_name: String,
    pub singer: String,
    pub duration: String,
    pub duration_secs: f32,
    pub song_path: String,
}

/// Borrow just the sortable fields, including from generated UI models.
pub trait Track: Sync {
    fn title(&self) -> &str;
    fn artist(&self) -> &str;
    fn seconds(&self) -> f32;
}

impl Track for SongInfo {
    fn title(&self) -> &str {
        &self.song_name
    }
    fn artist(&self) -> &str {
        &self.singer
    }
    fn seconds(&self) -> f32 {
        self.duration_secs
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortField {
    Title,
    Artist,
    Duration,
}

pub fn read_song(path: &Path) -> Result<SongInfo, LoftyError> {
    let file = lofty::read_from_path(path)?;
    let tag = file.primary_tag().or_else(|| file.first_tag());
    let duration_secs = file.properties().duration().as_secs_f32();
    let seconds = duration_secs as u64;
    Ok(SongInfo {
        id: 0,
        song_name: tag.and_then(Accessor::title).map_or_else(
            || path.file_stem().unwrap_or_default().to_string_lossy().into_owned(),
            std::borrow::Cow::into_owned,
        ),
        singer: tag
            .and_then(Accessor::artist)
            .map_or_else(|| "Unknown artist".to_owned(), std::borrow::Cow::into_owned),
        duration: format!("{:02}:{:02}", seconds / 60, seconds % 60),
        duration_secs,
        song_path: path.to_string_lossy().into_owned(),
    })
}

/// The default playback queue is in title order.
#[must_use]
pub fn scan(directory: &Path) -> Vec<SongInfo> {
    scan_sorted(directory, SortField::Title, true)
}

#[must_use]
pub fn scan_sorted(directory: &Path, field: SortField, ascending: bool) -> Vec<SongInfo> {
    let start = Instant::now();
    let entries = match std::fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) => {
            log::warn!("Cannot read {}: {error}", directory.display());
            return Vec::new();
        }
    };
    let mut paths: Vec<_> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|path| {
            path.extension().and_then(|s| s.to_str()).is_some_and(|ext| {
                ["mp3", "flac", "wav", "ogg"].iter().any(|fmt| ext.eq_ignore_ascii_case(fmt))
            })
        })
        .collect();
    // read_dir has no defined order. Equal keys must survive rescans in the same order.
    paths.par_sort_unstable();
    let mut songs: Vec<_> = paths
        .into_par_iter()
        .filter_map(|path| {
            read_song(&path).inspect_err(|e| log::warn!("Skipping {}: {e}", path.display())).ok()
        })
        .collect();
    let read = start.elapsed();
    sort(&mut songs, field, ascending);
    for (i, song) in songs.iter_mut().enumerate() {
        song.id = i as i32;
    }
    let total = start.elapsed();
    log::info!(
        "Library scan: {} songs, read {} ms, sort {} ms, total {} ms",
        songs.len(),
        read.as_millis(),
        total.saturating_sub(read).as_millis(),
        total.as_millis()
    );
    songs
}

// Latin titles first, then Chinese by pinyin, then other scripts and symbols.
// Prefix each digit run with its significant length to compare arbitrary-sized numbers.
fn text_key(text: &str) -> (u8, String) {
    let group = match text.chars().next() {
        Some(c) if c.is_ascii_alphabetic() => 0,
        Some(c) if c.to_pinyin().is_some() => 1,
        _ => 2,
    };
    let mut key = String::with_capacity(text.len());
    let mut chars = text.char_indices().peekable();
    while let Some((start, c)) = chars.next() {
        if c.is_ascii_digit() {
            while chars.next_if(|(_, ch)| ch.is_ascii_digit()).is_some() {}
            let end = chars.peek().map_or(text.len(), |(i, _)| *i);
            let digits = text[start..end].trim_start_matches('0');
            let _ = write!(key, "0{:020}{digits}", digits.len());
        } else if let Some(py) = c.to_pinyin() {
            key.push_str(py.plain());
        } else {
            key.extend(c.to_lowercase());
        }
    }
    (group, key)
}

fn name_key(song: &impl Track, field: SortField) -> (u8, String) {
    text_key(if field == SortField::Artist {
        song.artist()
    } else {
        song.title()
    })
}

fn sort_rows<T: Send>(
    rows: &mut [T],
    field: SortField,
    ascending: bool,
    key: impl Fn(&T) -> (u8, String) + Sync,
    seconds: impl Fn(&T) -> f32 + Sync,
) {
    if field == SortField::Duration {
        rows.par_sort_by(|a, b| {
            let order = seconds(a).total_cmp(&seconds(b));
            if ascending {
                order
            } else {
                order.reverse()
            }
        });
    } else if ascending {
        rows.par_sort_by_cached_key(key);
    } else {
        rows.par_sort_by_cached_key(|row| Reverse(key(row)));
    }
}

/// Stable parallel sort. Only positional UI models should refresh row IDs.
pub fn sort<T: Track + Send>(songs: &mut [T], field: SortField, ascending: bool) {
    sort_rows(songs, field, ascending, |song| name_key(song, field), Track::seconds);
}

#[must_use]
pub fn sorted_indices<T: Track>(songs: &[T], field: SortField, ascending: bool) -> Vec<usize> {
    let mut order: Vec<_> = (0..songs.len()).collect();
    sort_rows(
        &mut order,
        field,
        ascending,
        |&i| name_key(&songs[i], field),
        |&i| songs[i].seconds(),
    );
    order
}

fn score(value: &str, query: &str, weights: [u8; 3]) -> u8 {
    let value = value.to_lowercase();
    if value == query {
        weights[0]
    } else if value.starts_with(query) {
        weights[1]
    } else if value.contains(query) {
        weights[2]
    } else {
        0
    }
}

#[must_use]
pub fn search_indices<T: Track>(songs: &[T], query: &str) -> Vec<usize> {
    let query = query.trim().to_lowercase();
    if query.is_empty() {
        return Vec::new();
    }
    let mut hits: Vec<_> = songs
        .par_iter()
        .enumerate()
        .filter_map(|(i, s)| {
            let rank =
                score(s.title(), &query, [100, 80, 60]) + score(s.artist(), &query, [50, 40, 20]);
            (rank > 0).then_some((Reverse(rank), i))
        })
        .collect();
    hits.par_sort_unstable();
    hits.into_iter().map(|(_, i)| i).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn song(title: &str, artist: &str, seconds: f32) -> SongInfo {
        SongInfo {
            song_name: title.to_owned(),
            singer: artist.to_owned(),
            duration_secs: seconds,
            ..SongInfo::default()
        }
    }

    #[test]
    fn ordering_is_natural_stable_and_shared_by_rows_and_indices() {
        let songs = [
            song("中国", "li", 0.7),
            song("track 10", "Ada", 6000.0),
            song("阿明", "LI", 0.1),
            song("Track 2", "B", 0.7),
            song("TRACK 02", "b", 0.2),
        ];
        assert_eq!(sorted_indices(&songs, SortField::Title, true), [3, 4, 1, 2, 0]);
        assert_eq!(sorted_indices(&songs, SortField::Artist, false), [0, 2, 3, 4, 1]);
        assert_eq!(sorted_indices(&songs, SortField::Duration, true), [2, 4, 0, 3, 1]);
        for field in [SortField::Title, SortField::Artist, SortField::Duration] {
            for ascending in [true, false] {
                let order = sorted_indices(&songs, field, ascending);
                let mut rows = songs.clone();
                sort(&mut rows, field, ascending);
                for (row, index) in rows.iter().zip(order) {
                    assert_eq!(*row, songs[index]);
                }
            }
        }
    }

    #[test]
    fn search_ranks_both_fields_and_keeps_ties_in_queue_order() {
        let songs = [
            song("Moonlight", "A", 1.),
            song("Moon", "B", 1.),
            song("Another", "Moon", 1.),
            song("Moonlight", "C", 1.),
            song("Moon", "Moon", 1.),
        ];
        assert_eq!(search_indices(&songs, "  MoOn "), [4, 1, 0, 3, 2]);
        assert_eq!(search_indices(&songs, " \t "), Vec::<usize>::new());
        assert_eq!(search_indices(&songs, "unknown"), Vec::<usize>::new());
    }

    #[test]
    fn scan_skips_invalid_files_and_assigns_ids_after_sorting() {
        let dir = std::env::temp_dir().join(format!(
            "zeedle-core-scan-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_micros()
        ));
        std::fs::create_dir(&dir).unwrap();
        let mut bytes = b"RIFF".to_vec();
        bytes.extend(16_036_u32.to_le_bytes());
        bytes.extend(b"WAVEfmt ");
        bytes.extend(16_u32.to_le_bytes());
        bytes.extend(1_u16.to_le_bytes());
        bytes.extend(1_u16.to_le_bytes());
        bytes.extend(8000_u32.to_le_bytes());
        bytes.extend(16_000_u32.to_le_bytes());
        bytes.extend(2_u16.to_le_bytes());
        bytes.extend(16_u16.to_le_bytes());
        bytes.extend(b"data");
        bytes.extend(16_000_u32.to_le_bytes());
        bytes.resize(16_044, 0);
        for file in ["Track 2.WAV", "Track 10.wav", "ignored.txt"] {
            std::fs::write(dir.join(file), &bytes).unwrap();
        }
        std::fs::write(dir.join("bad.flac"), b"broken").unwrap();
        let songs = scan_sorted(&dir, SortField::Title, false);
        for file in ["Track 2.WAV", "Track 10.wav", "ignored.txt", "bad.flac"] {
            std::fs::remove_file(dir.join(file)).unwrap();
        }
        std::fs::remove_dir(&dir).unwrap();
        assert_eq!(songs.len(), 2);
        assert_eq!((songs[0].song_name.as_str(), songs[0].id), ("Track 10", 0));
        assert_eq!((songs[1].song_name.as_str(), songs[1].id), ("Track 2", 1));
        assert_eq!(songs[1].duration, "00:01");
        assert_eq!(scan(&dir), Vec::<SongInfo>::new());
    }
}
