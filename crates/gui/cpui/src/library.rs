//! Music library scanning, tag reading and editing, ported from the nsh
//! reference app. Covers are returned as the encoded bytes stored in the
//! file, which the interface decodes (and downscales) itself.

use std::path::{Path, PathBuf};

use lofty::{
    file::TaggedFileExt,
    picture::{Picture, PictureType},
    tag::{ItemKey, Tag},
};
pub(crate) use zeedle_core::library::scan;
pub use zeedle_core::metadata::{read_external_lyrics, update_metadata};

use crate::types::{EditorMetadata, LyricItem};

pub fn read_lyrics(path: &Path) -> Vec<LyricItem> {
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

    let sidecar_path = path.with_extension("lrc");
    let Ok(text) = read_external_lyrics(&sidecar_path) else {
        return Vec::new();
    };
    parse_lyrics(&text)
}

fn parse_lyrics(text: &str) -> Vec<LyricItem> {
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
            (time > 0.0 && !text.is_empty()).then(|| LyricItem {
                time,
                duration: 0.0,
                text: text.trim_end().to_owned(),
            })
        })
        .collect();
    lines.sort_by(|left, right| left.time.total_cmp(&right.time));
    for index in 0..lines.len().saturating_sub(1) {
        lines[index].duration = lines[index + 1].time - lines[index].time;
    }
    if let Some(last) = lines.last_mut() {
        last.duration = 100.0;
    }
    lines
}

fn cover_picture(tag: &Tag) -> Option<&Picture> {
    tag.pictures()
        .iter()
        .find(|picture| picture.pic_type() == PictureType::CoverFront)
        .or_else(|| {
            tag.pictures().iter().find(|picture| picture.pic_type() == PictureType::CoverBack)
        })
        .or_else(|| tag.pictures().first())
}

/// The embedded album art as stored in the file, or `None`.
pub fn cover_bytes(path: &Path) -> Option<Vec<u8>> {
    let tagged = lofty::read_from_path(path).ok()?;
    cover_bytes_from(&tagged)
}

fn cover_bytes_from(tagged: &lofty::file::TaggedFile) -> Option<Vec<u8>> {
    let picture = tagged
        .primary_tag()
        .and_then(cover_picture)
        .or_else(|| tagged.tags().iter().find_map(cover_picture))?;
    Some(picture.data().to_vec())
}

pub fn editor_metadata(path: &Path) -> EditorMetadata {
    let Ok(tagged) = lofty::read_from_path(path) else {
        return EditorMetadata::default();
    };
    let tag = tagged.primary_tag();
    let title = tag
        .and_then(lofty::tag::Accessor::title)
        .map_or_else(String::new, std::borrow::Cow::into_owned);
    let artist = tag
        .and_then(lofty::tag::Accessor::artist)
        .map_or_else(String::new, std::borrow::Cow::into_owned);
    let album = tag
        .and_then(lofty::tag::Accessor::album)
        .map_or_else(String::new, std::borrow::Cow::into_owned);
    let lyrics = tag
        .and_then(|tag| tag.get(ItemKey::UnsyncLyrics).or_else(|| tag.get(ItemKey::Lyrics)))
        .and_then(|item| item.value().text())
        .unwrap_or_default()
        .to_owned();
    EditorMetadata {
        title,
        artist,
        album,
        lyrics,
        cover: cover_bytes_from(&tagged),
    }
}

pub fn default_music_dir() -> String {
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map_or_default(PathBuf::from);
    home.join("Music").to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use std::{fs, time::SystemTime};

    use super::read_lyrics;

    #[test]
    fn reads_adjacent_lrc_when_audio_has_no_embedded_lyrics() {
        let unique = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos();
        let directory = std::env::temp_dir().join(format!("zeedle-lyrics-{unique}"));
        fs::create_dir(&directory).unwrap();
        let audio = directory.join("song.wav");
        let lyrics = audio.with_extension("lrc");
        let mut wav = Vec::from(*b"RIFF");
        wav.extend(36_u32.to_le_bytes());
        wav.extend(*b"WAVEfmt ");
        wav.extend(16_u32.to_le_bytes());
        wav.extend(1_u16.to_le_bytes());
        wav.extend(1_u16.to_le_bytes());
        wav.extend(44_100_u32.to_le_bytes());
        wav.extend(88_200_u32.to_le_bytes());
        wav.extend(2_u16.to_le_bytes());
        wav.extend(16_u16.to_le_bytes());
        wav.extend(*b"data");
        wav.extend(0_u32.to_le_bytes());
        fs::write(&audio, wav).unwrap();
        fs::write(&lyrics, "[00:01.25]Sidecar lyric\n").unwrap();

        let result = read_lyrics(&audio);

        assert_eq!(result.len(), 1);
        assert_eq!(result[0].time, 1.25);
        assert_eq!(result[0].text, "Sidecar lyric");
        fs::remove_dir_all(directory).unwrap();
    }
}
