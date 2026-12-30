//! Playlist selection, ported from the reference app's `ui/playback.ts`.

use crate::types::{PlayMode, SongInfo};

pub fn select_next_song(
    songs: &[SongInfo],
    current_path: Option<&str>,
    mode: PlayMode,
    history: &[String],
    history_index: i32,
    random_value: f32,
) -> Option<SongInfo> {
    if songs.is_empty() {
        return None;
    }
    let current = current_path.and_then(|path| songs.iter().find(|song| song.song_path == path));
    if mode == PlayMode::Recursive
        && let Some(current) = current
    {
        return Some(current.clone());
    }

    if mode == PlayMode::Random {
        let next_history_song = history
            .get((history_index + 1).max(0) as usize)
            .and_then(|path| songs.iter().find(|song| &song.song_path == path));
        if let Some(song) = next_history_song {
            return Some(song.clone());
        }
        let candidates: Vec<_> =
            songs.iter().filter(|song| Some(song.song_path.as_str()) != current_path).collect();
        let choices = if candidates.is_empty() {
            songs.iter().collect::<Vec<_>>()
        } else {
            candidates
        };
        let index = ((random_value * choices.len() as f32) as usize).min(choices.len() - 1);
        return Some(choices[index].clone());
    }

    let index = current
        .and_then(|current| songs.iter().position(|song| song.song_path == current.song_path))
        .map_or(-1, |index| index as i32);
    songs.get(((index + 1).rem_euclid(songs.len() as i32)) as usize).cloned()
}

pub fn select_previous_song(
    songs: &[SongInfo],
    current_path: Option<&str>,
    mode: PlayMode,
    history: &[String],
    history_index: i32,
) -> Option<SongInfo> {
    if songs.is_empty() {
        return None;
    }
    if mode == PlayMode::Random
        && history_index > 0
        && let Some(path) = history.get((history_index - 1) as usize)
        && let Some(song) = songs.iter().find(|song| &song.song_path == path)
    {
        return Some(song.clone());
    }

    let index = current_path
        .and_then(|path| songs.iter().position(|song| song.song_path == path))
        .map(|index| index as i32);
    match index {
        Some(index) => songs.get(((index - 1).rem_euclid(songs.len() as i32)) as usize).cloned(),
        None => songs.last().cloned(),
    }
}

#[cfg(test)]
mod tests {
    use super::{select_next_song, select_previous_song};
    use crate::types::{PlayMode, SongInfo};

    fn song(name: &str) -> SongInfo {
        SongInfo {
            song_name: name.into(),
            song_path: format!("/music/{name}.mp3"),
            ..SongInfo::default()
        }
    }

    #[test]
    fn in_order_wraps_both_ways() {
        let songs = [song("a"), song("b"), song("c")];
        assert_eq!(
            select_next_song(&songs, Some("/music/a.mp3"), PlayMode::InOrder, &[], -1, 0.5)
                .unwrap()
                .song_name,
            "b"
        );
        assert_eq!(
            select_next_song(&songs, Some("/music/c.mp3"), PlayMode::InOrder, &[], -1, 0.5)
                .unwrap()
                .song_name,
            "a"
        );
        assert_eq!(
            select_previous_song(&songs, Some("/music/a.mp3"), PlayMode::InOrder, &[], -1)
                .unwrap()
                .song_name,
            "c"
        );
    }

    #[test]
    fn recursive_repeats_the_current_song() {
        let songs = [song("a"), song("b")];
        let next =
            select_next_song(&songs, Some("/music/b.mp3"), PlayMode::Recursive, &[], -1, 0.9)
                .unwrap();
        assert_eq!(next.song_name, "b");
    }

    #[test]
    fn random_prefers_the_history_then_random_choices() {
        let songs = [song("a"), song("b")];
        let history = vec!["/music/a.mp3".to_owned(), "/music/b.mp3".to_owned()];
        let next =
            select_next_song(&songs, Some("/music/a.mp3"), PlayMode::Random, &history, 0, 0.0)
                .unwrap();
        assert_eq!(next.song_name, "b");
        let other =
            select_next_song(&songs, Some("/music/a.mp3"), PlayMode::Random, &[], -1, 0.0).unwrap();
        assert_eq!(other.song_name, "b");
    }
}
