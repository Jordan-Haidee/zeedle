use std::{
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

use gpui_kit::{Image, ImageFormat};
use lofty::{
    config::WriteOptions,
    file::TaggedFileExt,
    picture::{MimeType, Picture, PictureType},
    tag::{Accessor, ItemKey, Tag, TagExt},
};
use zeedle_core::library as shared;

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

impl shared::Track for Song {
    fn title(&self) -> &str {
        &self.title
    }
    fn artist(&self) -> &str {
        &self.artist
    }
    fn seconds(&self) -> f32 {
        self.duration_secs
    }
}

pub(crate) fn scan(path: &Path) -> Vec<Song> {
    shared::scan(path)
        .into_iter()
        .map(|song| Song {
            path: PathBuf::from(&song.song_path),
            id: song.song_path,
            title: song.song_name,
            artist: song.singer,
            seconds: song.duration_secs as u32,
            duration_secs: song.duration_secs,
        })
        .collect()
}

pub(crate) fn metadata(path: &Path) -> Option<Metadata> {
    let tagged = lofty::read_from_path(path).ok()?;
    let tag = tagged.primary_tag().or_else(|| tagged.tags().iter().next())?;
    Some(Metadata {
        title: tag.title().map_or_else(String::new, std::borrow::Cow::into_owned),
        artist: tag.artist().map_or_else(String::new, std::borrow::Cow::into_owned),
        album: tag.album().map_or_else(String::new, std::borrow::Cow::into_owned),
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

/// Keep virtual lists cheap during playback and animation. The owner resets
/// both orders when it replaces the library, edits a tag or removes a song.
#[derive(Default)]
pub(crate) struct Rows {
    gallery: Option<(SortField, bool, Rc<Vec<usize>>)>,
    query: String,
    matches: Rc<Vec<usize>>,
}
impl Rows {
    pub fn for_scan(count: usize) -> Self {
        Self {
            gallery: Some((SortField::Title, true, Rc::new((0..count).collect()))),
            ..Self::default()
        }
    }

    pub fn gallery(&mut self, songs: &[Song], sort: &Sort) -> Rc<Vec<usize>> {
        if let Some((field, ascending, rows)) = &self.gallery
            && (*field, *ascending) == (sort.field, sort.ascending)
            && rows.len() == songs.len()
        {
            return Rc::clone(rows);
        }
        let rows = Rc::new(shared::sorted_indices(songs, sort.field, sort.ascending));
        self.gallery = Some((sort.field, sort.ascending, Rc::clone(&rows)));
        rows
    }
    pub fn search(&mut self, songs: &[Song], query: &str) -> Rc<Vec<usize>> {
        if self.query != query {
            query.clone_into(&mut self.query);
            self.matches = Rc::new(shared::search_indices(songs, query));
        }
        Rc::clone(&self.matches)
    }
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
        let mut rows = Rows::default();
        assert!(rows.search(&songs, "  ").is_empty());
        assert_eq!(
            rows.search(&songs, " moon ").iter().map(|&i| songs[i].id.as_str()).collect::<Vec<_>>(),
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
            Rows::default()
                .gallery(&songs, &sort)
                .iter()
                .map(|&i| songs[i].id.as_str())
                .collect::<Vec<_>>(),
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
