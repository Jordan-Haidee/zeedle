use std::path::{Path, PathBuf};

use crate::{config::PlayMode, library::Song};

fn same_song_path(left: &Path, right: &Path) -> bool {
    let left = left.to_string_lossy().replace('\\', "/");
    let right = right.to_string_lossy().replace('\\', "/");
    if cfg!(windows) {
        left.eq_ignore_ascii_case(&right)
    } else {
        left == right
    }
}

pub(crate) fn select_next<'a>(
    rows: &[&'a Song],
    current_path: Option<&Path>,
    mode: PlayMode,
    history: &[PathBuf],
    history_index: usize,
    random_value: f32,
) -> Option<&'a Song> {
    if rows.is_empty() {
        return None;
    }
    let current = current_path
        .and_then(|path| rows.iter().copied().find(|song| same_song_path(&song.path, path)));
    if mode == PlayMode::Recursive
        && let Some(current) = current
    {
        return Some(current);
    }
    if mode == PlayMode::Random {
        if let Some(next) = history
            .get(history_index + 1)
            .and_then(|path| rows.iter().copied().find(|song| same_song_path(&song.path, path)))
        {
            return Some(next);
        }
        let candidates: Vec<_> = rows
            .iter()
            .copied()
            .filter(|song| current_path.is_none_or(|path| !same_song_path(&song.path, path)))
            .collect();
        let choices = if candidates.is_empty() {
            rows
        } else {
            &candidates
        };
        let index = ((random_value.clamp(0.0, 1.0) * choices.len() as f32).floor() as usize)
            .min(choices.len() - 1);
        return Some(choices[index]);
    }
    let index = current
        .and_then(|current| rows.iter().position(|song| std::ptr::eq(*song, current)))
        .map_or(0, |index| (index + 1) % rows.len());
    Some(rows[index])
}

pub(crate) fn select_previous<'a>(
    rows: &[&'a Song],
    current_path: Option<&Path>,
    mode: PlayMode,
    history: &[PathBuf],
    history_index: usize,
) -> Option<&'a Song> {
    if rows.is_empty() {
        return None;
    }
    if mode == PlayMode::Random
        && let Some(index) = history_index.checked_sub(1)
        && let Some(previous) = history
            .get(index)
            .and_then(|path| rows.iter().copied().find(|song| same_song_path(&song.path, path)))
    {
        return Some(previous);
    }
    let index =
        current_path.and_then(|path| rows.iter().position(|song| same_song_path(&song.path, path)));
    Some(match index {
        Some(index) => rows[(index + rows.len() - 1) % rows.len()],
        None => rows[rows.len() - 1],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn song(path: &str) -> Song {
        Song {
            id: path.into(),
            title: path.into(),
            artist: "artist".into(),
            seconds: 60,
            duration_secs: 60.0,
            path: PathBuf::from(path),
        }
    }

    fn rows(songs: &[Song]) -> Vec<&Song> {
        songs.iter().collect()
    }

    #[test]
    fn ordered_navigation_wraps_at_both_ends() {
        let songs = [song("a"), song("b"), song("c")];
        let rows = rows(&songs);
        assert_eq!(
            select_next(&rows, Some(Path::new("c")), PlayMode::InOrder, &[], 0, 0.0).unwrap().path,
            PathBuf::from("a")
        );
        assert_eq!(
            select_previous(&rows, Some(Path::new("a")), PlayMode::InOrder, &[], 0).unwrap().path,
            PathBuf::from("c")
        );
        assert_eq!(
            select_previous(&rows, None, PlayMode::InOrder, &[], 0).unwrap().path,
            PathBuf::from("c")
        );
        assert_eq!(
            select_next(&rows, None, PlayMode::InOrder, &[], 0, 0.0).unwrap().path,
            PathBuf::from("a")
        );
    }

    #[test]
    fn repeat_next_keeps_current_while_previous_stays_navigable() {
        let songs = [song("a"), song("b"), song("c")];
        let rows = rows(&songs);
        let history = [PathBuf::from("a"), PathBuf::from("b"), PathBuf::from("c")];
        assert_eq!(
            select_next(&rows, Some(Path::new("b")), PlayMode::Recursive, &history, 0, 0.6)
                .unwrap()
                .path,
            PathBuf::from("b")
        );
        assert_eq!(
            select_next(&rows, None, PlayMode::Recursive, &[], 0, 0.6).unwrap().path,
            PathBuf::from("a")
        );
        assert_eq!(
            select_previous(&rows, Some(Path::new("b")), PlayMode::Recursive, &[], 0).unwrap().path,
            PathBuf::from("a")
        );
    }

    #[test]
    fn random_navigation_avoids_current_and_follows_history() {
        let songs = [song("a"), song("b"), song("c")];
        let rows = rows(&songs);
        let history = [PathBuf::from("a"), PathBuf::from("b"), PathBuf::from("c")];
        assert_eq!(
            select_next(&rows, Some(Path::new("b")), PlayMode::Random, &[], 0, 0.0).unwrap().path,
            PathBuf::from("a")
        );
        assert_eq!(
            select_next(&rows, Some(Path::new("b")), PlayMode::Random, &history, 1, 0.6)
                .unwrap()
                .path,
            PathBuf::from("c")
        );
        assert_eq!(
            select_previous(&rows, Some(Path::new("c")), PlayMode::Random, &history, 2)
                .unwrap()
                .path,
            PathBuf::from("b")
        );
        assert_eq!(
            select_previous(&rows, Some(Path::new("c")), PlayMode::Random, &[], 0).unwrap().path,
            PathBuf::from("b")
        );
    }

    #[test]
    fn navigation_handles_empty_and_single_song_libraries() {
        let empty: Vec<&Song> = Vec::new();
        assert!(select_next(&empty, None, PlayMode::InOrder, &[], 0, 0.0).is_none());
        assert!(select_previous(&empty, None, PlayMode::Random, &[], 0).is_none());
        let songs = [song("a")];
        let rows = rows(&songs);
        assert_eq!(
            select_next(&rows, Some(Path::new("a")), PlayMode::Random, &[], 0, 0.0).unwrap().path,
            PathBuf::from("a")
        );
    }
}
