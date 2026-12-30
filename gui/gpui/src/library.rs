use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use gpui_kit::{Image, ImageFormat};
use lofty::{
    config::WriteOptions,
    file::{AudioFile, TaggedFileExt},
    picture::{MimeType, Picture, PictureType},
    tag::{Accessor, ItemKey, Tag, TagExt},
};

use crate::sort::{Sort, SortField};

#[derive(Clone, Debug)]
pub(crate) struct Song {
    pub(crate) id: String,
    pub(crate) title: String,
    pub(crate) artist: String,
    pub(crate) seconds: u32,
    pub(crate) duration_secs: f32,
    pub(crate) path: PathBuf,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Metadata {
    pub(crate) title: String,
    pub(crate) artist: String,
    pub(crate) album: String,
    pub(crate) lyrics: String,
    pub(crate) has_cover: bool,
}

fn meta(path: &Path) -> Option<Song> {
    let tagged = lofty::read_from_path(path).ok()?;
    let file_stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Unknown");
    let tag = tagged.primary_tag();
    let title = tag
        .and_then(|tag| tag.title())
        .map_or_else(|| file_stem.to_owned(), |value| value.into_owned());
    let artist = tag
        .and_then(|tag| tag.artist())
        .map_or_else(|| "Unknown artist".to_owned(), |value| value.into_owned());
    let duration_secs = tagged.properties().duration().as_secs_f32();
    let path = path.to_path_buf();
    Some(Song {
        id: path.to_string_lossy().into_owned(),
        title,
        artist,
        seconds: duration_secs as u32,
        duration_secs,
        path,
    })
}

pub(crate) fn scan(path: &Path) -> Vec<Song> {
    let Ok(entries) = std::fs::read_dir(path) else {
        log::warn!("music directory is unavailable: {}", path.display());
        return Vec::new();
    };
    let mut songs: Vec<_> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension().and_then(|ext| ext.to_str()).is_some_and(|ext| {
                matches!(ext.to_ascii_lowercase().as_str(), "mp3" | "flac" | "wav" | "ogg")
            })
        })
        .filter_map(|path| meta(&path))
        .collect();
    songs.sort_by_cached_key(|song| song.title.to_lowercase());
    songs
}

pub(crate) fn metadata(path: &Path) -> Option<Metadata> {
    let tagged = lofty::read_from_path(path).ok()?;
    let tag = tagged.primary_tag().or_else(|| tagged.tags().iter().next())?;
    Some(Metadata {
        title: tag.title().map_or_else(String::new, |value| value.into_owned()),
        artist: tag.artist().map_or_else(String::new, |value| value.into_owned()),
        album: tag.album().map_or_else(String::new, |value| value.into_owned()),
        lyrics: lyrics_text(tag).unwrap_or_default(),
        has_cover: cover_picture(tag).is_some(),
    })
}

fn lyrics_text(tag: &Tag) -> Option<String> {
    tag.get(ItemKey::UnsyncLyrics)
        .or_else(|| tag.get(ItemKey::Lyrics))
        .and_then(|item| item.value().text())
        .map(str::to_owned)
}

pub(crate) fn cover(path: &Path) -> Option<Arc<Image>> {
    let tagged = lofty::read_from_path(path).ok()?;
    let picture = tagged
        .primary_tag()
        .and_then(cover_picture)
        .or_else(|| tagged.tags().iter().find_map(cover_picture))?;
    let format = match picture.mime_type() {
        Some(MimeType::Png) => ImageFormat::Png,
        Some(MimeType::Jpeg) => ImageFormat::Jpeg,
        Some(MimeType::Gif) => ImageFormat::Gif,
        Some(MimeType::Tiff) => ImageFormat::Tiff,
        Some(MimeType::Bmp) => ImageFormat::Bmp,
        _ => return None,
    };
    Some(Arc::new(Image::from_bytes(format, picture.data().to_vec())))
}

fn cover_picture(tag: &Tag) -> Option<&lofty::picture::Picture> {
    tag.pictures()
        .iter()
        .find(|picture| picture.pic_type() == PictureType::CoverFront)
        .or_else(|| {
            tag.pictures().iter().find(|picture| picture.pic_type() == PictureType::CoverBack)
        })
        .or_else(|| tag.pictures().first())
}

pub(crate) fn read_cover(path: &Path) -> Result<Arc<Image>, String> {
    let (format, _mime, bytes) = cover_file_parts(path)?;
    Ok(Arc::new(Image::from_bytes(format, bytes)))
}

fn cover_file_parts(path: &Path) -> Result<(ImageFormat, MimeType, Vec<u8>), String> {
    let extension =
        path.extension().and_then(|value| value.to_str()).unwrap_or_default().to_ascii_lowercase();
    let (format, mime, signature): (ImageFormat, MimeType, &[u8]) = match extension.as_str() {
        "png" => (ImageFormat::Png, MimeType::Png, &[0x89, b'P', b'N', b'G']),
        "jpg" | "jpeg" => (ImageFormat::Jpeg, MimeType::Jpeg, &[0xFF, 0xD8, 0xFF]),
        _ => return Err("Choose a PNG or JPEG cover image".into()),
    };
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    if !bytes.starts_with(signature) {
        return Err("The selected file is not a valid PNG or JPEG image".into());
    }
    Ok((format, mime, bytes))
}

pub(crate) fn update_metadata(
    path: &Path,
    title: &str,
    artist: &str,
    album: &str,
    cover_path: Option<&Path>,
    lyrics_path: Option<&Path>,
) -> Result<(), String> {
    let cover = cover_path
        .map(|cover| {
            let (_, mime, bytes) = cover_file_parts(cover)?;
            Ok::<_, String>(
                Picture::unchecked(bytes).pic_type(PictureType::CoverFront).mime_type(mime).build(),
            )
        })
        .transpose()?;
    let lyrics = lyrics_path.map(read_external_lyrics).transpose()?;
    let mut tagged = lofty::read_from_path(path).map_err(|error| error.to_string())?;
    let tag_type = tagged.primary_tag_type();
    if tagged.primary_tag_mut().is_none() {
        tagged.insert_tag(Tag::new(tag_type));
    }
    let Some(tag) = tagged.primary_tag_mut() else {
        return Err("This audio format has no editable tag".into());
    };
    tag.set_title(title.trim().to_owned());
    tag.set_artist(artist.trim().to_owned());
    if album.trim().is_empty() {
        tag.remove_album();
    } else {
        tag.set_album(album.trim().to_owned());
    }
    if let Some(cover) = cover {
        tag.remove_picture_type(PictureType::CoverFront);
        tag.push_picture(cover);
    }
    if let Some(lyrics) = lyrics
        && !tag.insert_text(ItemKey::UnsyncLyrics, lyrics)
    {
        return Err("This audio format does not support embedded lyrics".into());
    }
    tag.save_to_path(path, WriteOptions::default()).map_err(|error| error.to_string())
}

pub(crate) fn read_external_lyrics(path: &Path) -> Result<String, String> {
    if !path
        .extension()
        .and_then(|value| value.to_str())
        .is_some_and(|value| value.eq_ignore_ascii_case("lrc"))
    {
        return Err("Choose an LRC lyrics file".into());
    }
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    let text = String::from_utf8(bytes).map_err(|error| error.to_string())?;
    let lyrics = text.strip_prefix('\u{feff}').unwrap_or(&text).trim();
    if lyrics.is_empty() {
        return Err("The selected lyrics file is empty".into());
    }
    Ok(lyrics.to_owned())
}

pub(crate) fn sorted<'a>(songs: &'a [Song], sort: &Sort) -> Vec<&'a Song> {
    let mut rows: Vec<_> = songs.iter().collect();
    rows.sort_by(|a, b| {
        let order = match sort.field {
            SortField::Title => a.title.to_lowercase().cmp(&b.title.to_lowercase()),
            SortField::Artist => a.artist.to_lowercase().cmp(&b.artist.to_lowercase()),
            SortField::Duration => a.seconds.cmp(&b.seconds),
        };
        if sort.ascending {
            order
        } else {
            order.reverse()
        }
    });
    rows
}

pub(crate) fn search<'a>(songs: &'a [Song], query: &str) -> Vec<&'a Song> {
    let term = query.trim().to_lowercase();
    if term.is_empty() {
        return Vec::new();
    }
    fn score(value: &str, term: &str, exact: u32, prefix: u32, contains: u32) -> u32 {
        let value = value.to_lowercase();
        if value == term {
            exact
        } else if value.starts_with(term) {
            prefix
        } else if value.contains(term) {
            contains
        } else {
            0
        }
    }
    let mut rows: Vec<_> = songs
        .iter()
        .map(|s| (s, score(&s.title, &term, 100, 80, 60) + score(&s.artist, &term, 50, 40, 20)))
        .filter(|(_, score)| *score > 0)
        .collect();
    rows.sort_by_key(|a| std::cmp::Reverse(a.1));
    rows.into_iter().map(|(song, _)| song).collect()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    fn temporary_directory() -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "zeedle-library-test-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn song(id: &str, title: &str, artist: &str, seconds: u32) -> Song {
        Song {
            id: id.into(),
            title: title.into(),
            artist: artist.into(),
            seconds,
            duration_secs: seconds as f32,
            path: PathBuf::from(id),
        }
    }
    #[test]
    fn search_ranks_title_and_artist_matches_and_ignores_blank() {
        let songs = vec![
            song("1", "Moonlight", "A", 180),
            song("2", "Moon", "B", 120),
            song("3", "Other", "Moon", 60),
        ];
        assert!(search(&songs, "  ").is_empty());
        assert_eq!(
            search(&songs, " moon ").iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
            vec!["2", "1", "3"]
        );
    }
    #[test]
    fn sorting_duration_respects_direction() {
        let songs = vec![song("1", "A", "X", 180), song("2", "B", "Y", 60)];
        let sort = Sort {
            field: SortField::Duration,
            ascending: false,
        };
        assert_eq!(
            sorted(&songs, &sort).iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
            vec!["1", "2"]
        );
    }

    #[test]
    fn external_lyrics_validate_extension_and_strip_bom() {
        let directory = temporary_directory();
        let path = directory.join("lyrics.lrc");
        std::fs::write(&path, "\u{feff}[00:01.00]Hello").unwrap();
        assert_eq!(read_external_lyrics(&path).unwrap(), "[00:01.00]Hello");

        let wrong = directory.join("lyrics.txt");
        std::fs::write(&wrong, "Hello").unwrap();
        assert!(read_external_lyrics(&wrong).is_err());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn cover_validation_requires_a_matching_signature() {
        let directory = temporary_directory();
        let invalid = directory.join("cover.png");
        std::fs::write(&invalid, b"not a png").unwrap();
        assert!(read_cover(&invalid).is_err());

        let valid = directory.join("cover.jpg");
        std::fs::write(&valid, [0xFF, 0xD8, 0xFF, 0x00]).unwrap();
        assert!(read_cover(&valid).is_ok());
        std::fs::remove_dir_all(directory).unwrap();
    }
}
