use std::path::Path;

use lofty::{file::TaggedFileExt, tag::ItemKey};

#[derive(Clone)]
pub(crate) struct LyricLine {
    pub(crate) id: String,
    pub(crate) time: f32,
    pub(crate) text: String,
}

pub(crate) fn active_index(lines: &[LyricLine], position: f32) -> Option<usize> {
    let mut active = None;
    for (index, line) in lines.iter().enumerate() {
        if line.time > position {
            break;
        }
        active = Some(index);
    }
    active
}

pub(crate) fn read_lyrics(path: &Path) -> Vec<LyricLine> {
    let embedded = lofty::read_from_path(path)
        .ok()
        .and_then(|tagged| {
            tagged
                .primary_tag()
                .and_then(|tag| tag.get(ItemKey::UnsyncLyrics).or_else(|| tag.get(ItemKey::Lyrics)))
                .and_then(|item| item.value().text())
                .map(str::to_owned)
        })
        .map(|text| parse_lyrics(&text))
        .filter(|lyrics| !lyrics.is_empty())
        .unwrap_or_default();
    if !embedded.is_empty() {
        return embedded;
    }

    let Some(sidecar_path) = sidecar_path(path) else {
        return Vec::new();
    };
    let Ok(text) = std::fs::read_to_string(&sidecar_path) else {
        return Vec::new();
    };
    parse_lyrics(&text)
}

fn sidecar_path(path: &Path) -> Option<std::path::PathBuf> {
    let direct = path.with_extension("lrc");
    if direct.exists() {
        return Some(direct);
    }
    let stem = path.file_stem()?.to_str()?;
    let parent = path.parent()?;
    std::fs::read_dir(parent).ok()?.flatten().map(|entry| entry.path()).find(|candidate| {
        candidate
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("lrc"))
            && candidate
                .file_stem()
                .and_then(|candidate| candidate.to_str())
                .is_some_and(|candidate| candidate.eq_ignore_ascii_case(stem))
    })
}

fn parse_lyrics(text: &str) -> Vec<LyricLine> {
    let mut lines: Vec<_> = text
        .trim_start_matches('\u{feff}')
        .lines()
        .take_while(|line| line.split_once(']').is_none_or(|(_, lyric)| lyric.trim() != "//"))
        .filter_map(|line| {
            let (stamp, text) = line.split_once(']')?;
            let stamp = stamp.trim_start_matches('[');
            let time = stamp
                .split(':')
                .map(|part| part.parse::<f32>().ok())
                .collect::<Option<Vec<_>>>()?
                .into_iter()
                .rev()
                .reduce(|acc, part| acc + part * 60.0)?;
            (time > 0.0 && !text.trim().is_empty()).then(|| (time, text.trim_end().to_owned()))
        })
        .collect();
    lines.sort_by(|left, right| left.0.total_cmp(&right.0));
    lines
        .into_iter()
        .enumerate()
        .map(|(index, (time, text))| LyricLine {
            id: format!("{index}:{time}"),
            time,
            text,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::{
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

    use super::*;

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    fn temporary_directory() -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "zeedle-lyrics-test-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn active_line_is_latest_timestamp_not_after_position() {
        let lines = vec![line("a", 2.0), line("b", 4.0), line("c", 4.0), line("d", 8.0)];
        assert_eq!(active_index(&lines, 1.0), None);
        assert_eq!(active_index(&lines, 2.0), Some(0));
        assert_eq!(active_index(&lines, 4.0), Some(2));
        assert_eq!(active_index(&lines, 100.0), Some(3));
    }

    #[test]
    fn parses_sorted_lrc_timestamps_and_skips_invalid_lines() {
        let lines = parse_lyrics(
            "[00:04.00]second\n[00:02.00]first\nnot a lyric\n[00:00.00]\n[00:06.50]third",
        );
        assert_eq!(
            lines.iter().map(|line| (line.time, line.text.as_str())).collect::<Vec<_>>(),
            vec![(2.0, "first"), (4.0, "second"), (6.5, "third")]
        );
        assert_eq!(lines[0].id, "0:2");
    }

    #[test]
    fn finds_a_case_insensitive_sidecar_lyrics_file() {
        let directory = temporary_directory();
        let audio = directory.join("Track.mp3");
        std::fs::write(&audio, b"not real audio").unwrap();
        std::fs::write(directory.join("track.LRC"), "[00:01.00]Sidecar").unwrap();

        let lines = read_lyrics(&audio);

        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].text, "Sidecar");
        std::fs::remove_dir_all(directory).unwrap();
    }

    fn line(id: &str, time: f32) -> LyricLine {
        LyricLine {
            id: id.into(),
            time,
            text: id.into(),
        }
    }
}
