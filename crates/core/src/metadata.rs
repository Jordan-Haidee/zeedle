//! Shared tag writes and attachment validation for the metadata editors.
//!
//! Updates title, artist and album, embeds a PNG/JPEG cover and external
//! LRC lyrics. The empty string means success; anything else is the error
//! message to show. An empty cover or lyrics path means "leave unchanged".
use std::path::Path;

use lofty::{
    config::WriteOptions,
    file::TaggedFileExt,
    picture::{MimeType, Picture, PictureType},
    tag::{Accessor, ItemKey, Tag, TagExt},
};

#[must_use]
pub fn update_metadata(
    path: &Path,
    title: &str,
    artist: &str,
    album: &str,
    cover_path: &Path,
    lyrics_path: &Path,
) -> String {
    let cover = if cover_path.as_os_str().is_empty() {
        None
    } else {
        match load_cover_picture(cover_path) {
            Ok(picture) => Some(picture),
            Err(error) => return error,
        }
    };
    let lyrics = if lyrics_path.as_os_str().is_empty() {
        None
    } else {
        match read_external_lyrics(lyrics_path) {
            Ok(lyrics) => Some(lyrics),
            Err(error) => return error,
        }
    };
    let Ok(mut tagged) = lofty::read_from_path(path) else {
        return "Could not read this audio file".into();
    };
    let tag_type = tagged.primary_tag_type();
    if tagged.primary_tag_mut().is_none() {
        tagged.insert_tag(Tag::new(tag_type));
    }
    let Some(tag) = tagged.primary_tag_mut() else {
        return "This audio format has no editable tag".into();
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
        return "This audio format does not support embedded lyrics".into();
    }
    tag.save_to_path(path, WriteOptions::default())
        .map_or_else(|error| error.to_string(), |()| String::new())
}

pub fn load_cover_picture(path: &Path) -> Result<Picture, String> {
    let extension = path.extension().and_then(|value| value.to_str()).unwrap_or_default();
    let (expected, mime) = match extension.to_ascii_lowercase().as_str() {
        "png" => (image::ImageFormat::Png, MimeType::Png),
        "jpg" | "jpeg" => (image::ImageFormat::Jpeg, MimeType::Jpeg),
        _ => return Err("Choose a PNG or JPEG cover image".into()),
    };
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    if image::guess_format(&bytes).ok() != Some(expected) {
        return Err("The selected file is not a valid PNG or JPEG image".into());
    }
    image::load_from_memory(&bytes).map_err(|error| error.to_string())?;
    Ok(Picture::unchecked(bytes).pic_type(PictureType::CoverFront).mime_type(mime).build())
}

pub fn read_external_lyrics(path: &Path) -> Result<String, String> {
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
