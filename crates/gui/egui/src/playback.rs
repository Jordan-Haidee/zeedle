use zeedle_core::library::SongInfo;

/// Port of NSH's `selectNextSong`: mode-aware stepping over the scan-order
/// queue with a random-mode history stack.
#[must_use]
pub fn select_next(
    songs: &[SongInfo],
    current_path: Option<&str>,
    mode: &str,
    history: &[String],
    history_index: usize,
    random_value: f32,
) -> Option<usize> {
    if songs.is_empty() {
        return None;
    }
    let current = songs.iter().position(|s| Some(s.song_path.as_str()) == current_path);
    if mode == "Recursive"
        && let Some(i) = current
    {
        return Some(i);
    }
    if mode == "Random" {
        if let Some(next_path) = history.get(history_index + 1)
            && let Some(i) = songs.iter().position(|s| &s.song_path == next_path)
        {
            return Some(i);
        }
        let candidates: Vec<usize> = songs
            .iter()
            .enumerate()
            .filter(|(_, s)| Some(s.song_path.as_str()) != current_path)
            .map(|(i, _)| i)
            .collect();
        let choices = if candidates.is_empty() {
            (0..songs.len()).collect::<Vec<_>>()
        } else {
            candidates
        };
        let pick = (random_value * choices.len() as f32).floor() as usize;
        return Some(choices[pick.min(choices.len() - 1)]);
    }
    let index = current.map_or(-1isize, |i| i as isize);
    Some(((index + 1) % songs.len() as isize) as usize)
}

/// Port of NSH's `selectPreviousSong`.
#[must_use]
pub fn select_previous(
    songs: &[SongInfo],
    current_path: Option<&str>,
    mode: &str,
    history: &[String],
    history_index: usize,
) -> Option<usize> {
    if songs.is_empty() {
        return None;
    }
    if mode == "Random"
        && history_index > 0
        && let Some(prev_path) = history.get(history_index - 1)
        && let Some(i) = songs.iter().position(|s| &s.song_path == prev_path)
    {
        return Some(i);
    }
    let index = songs
        .iter()
        .position(|s| Some(s.song_path.as_str()) == current_path)
        .map_or(-1isize, |i| i as isize);
    if index < 0 {
        return Some(songs.len() - 1);
    }
    Some(((index - 1 + songs.len() as isize) % songs.len() as isize) as usize)
}

/// The active lyric: the last line at or before the playhead.
#[must_use]
pub fn lyric_index_at(lines: &[(f32, String)], seconds: f32) -> i32 {
    let count = lines.partition_point(|(time, _)| *time <= seconds);
    count as i32 - 1
}

/// NSH `seekBy`: +/-15 s, snapping to lyric lines (with the 0.5 s grace)
/// while on the lyrics page with lines to show.
#[must_use]
pub fn seek_target(
    position: f32,
    delta: f32,
    on_lyrics_page: bool,
    lines: &[(f32, String)],
) -> f32 {
    if on_lyrics_page && !lines.is_empty() {
        if delta < 0.0 {
            lines
                .iter()
                .rev()
                .find(|(time, _)| *time < position - 0.5)
                .map_or(0.0, |(time, _)| *time)
        } else {
            lines
                .iter()
                .find(|(time, _)| *time > position + 0.5)
                .map_or(position, |(time, _)| *time)
        }
    } else {
        position + delta
    }
}

#[must_use]
pub fn time_label(seconds: f32) -> String {
    let value = if seconds.is_finite() {
        seconds.max(0.0).floor() as u64
    } else {
        0
    };
    format!("{:02}:{:02}", value / 60, value % 60)
}

#[must_use]
pub fn same_song_path(left: Option<&str>, right: Option<&str>) -> bool {
    left.map(|p| p.replace('\\', "/")) == right.map(|p| p.replace('\\', "/"))
}

pub fn ease_out(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    1.0 - (1.0 - t).powi(3)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn song(name: &str) -> SongInfo {
        SongInfo {
            song_name: name.into(),
            song_path: name.into(),
            ..SongInfo::default()
        }
    }

    #[test]
    fn next_and_previous_match_nsh_modes() {
        let songs: Vec<_> = ["a", "b", "c"].into_iter().map(song).collect();
        assert_eq!(select_next(&songs, Some("a"), "InOrder", &[], 0, 0.5), Some(1));
        assert_eq!(select_next(&songs, Some("c"), "InOrder", &[], 0, 0.5), Some(0));
        assert_eq!(select_next(&songs, None, "InOrder", &[], 0, 0.5), Some(0));
        assert_eq!(select_next(&songs, Some("b"), "Recursive", &[], 0, 0.5), Some(1));
        // Random retraces the forward history first.
        let history = vec!["a".to_string(), "c".to_string()];
        assert_eq!(select_next(&songs, Some("a"), "Random", &history, 0, 0.0), Some(2));
        // Random otherwise picks among the others.
        assert_eq!(select_next(&songs, Some("a"), "Random", &[], 0, 0.99), Some(2));
        assert_eq!(select_previous(&songs, Some("a"), "InOrder", &[], 0), Some(2));
        assert_eq!(select_previous(&songs, Some("b"), "InOrder", &[], 0), Some(0));
        assert_eq!(select_previous(&songs, None, "InOrder", &[], 0), Some(2));
        assert_eq!(select_previous(&songs, Some("c"), "Random", &history, 1), Some(0));
        assert_eq!(select_next(&[], None, "InOrder", &[], 0, 0.5), None);
    }

    #[test]
    fn lyric_index_and_seek_match_nsh() {
        let lines = vec![(1.0, "one".into()), (10.0, "ten".into()), (10.0, "tie".into())];
        assert_eq!(lyric_index_at(&lines, 0.5), -1);
        assert_eq!(lyric_index_at(&lines, 10.0), 2);
        assert_eq!(seek_target(10.4, 15.0, true, &lines), 10.4);
        assert_eq!(seek_target(10.4, -15.0, true, &lines), 1.0);
        assert_eq!(seek_target(5.0, 15.0, false, &lines), 20.0);
        assert_eq!(time_label(269.9), "04:29");
        assert!(same_song_path(Some("C:\\a.mp3"), Some("C:/a.mp3")));
    }
}
