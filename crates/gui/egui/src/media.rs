use std::{path::Path, sync::Arc};

use lofty::{
    file::TaggedFileExt,
    picture::{Picture, PictureType},
    tag::{Accessor, ItemKey, Tag},
};

/// One track's artwork, album and timed lyrics, as NSH's `trackDetails`
/// loads them.
#[derive(Debug, Default)]
pub struct Details {
    pub album: String,
    pub cover: Option<Arc<Vec<u8>>>,
    pub lines: Vec<(f32, String)>,
}

/// The editable tags of one file.
#[derive(Debug, Default, Clone)]
pub struct EditorInfo {
    pub title: String,
    pub artist: String,
    pub album: String,
    pub cover: Option<Arc<Vec<u8>>>,
    pub lyrics: String,
}

pub fn read(path: &str) -> Details {
    let info = editor_info(Path::new(path));
    let mut lines = parse_lyrics(&info.lyrics);
    if lines.is_empty()
        && let Ok(text) =
            zeedle_core::metadata::read_external_lyrics(&Path::new(path).with_extension("lrc"))
    {
        lines = parse_lyrics(&text);
    }
    Details {
        album: info.album,
        cover: info.cover,
        lines,
    }
}

pub fn editor_info(path: &Path) -> EditorInfo {
    let Ok(tagged) = lofty::read_from_path(path) else {
        return EditorInfo::default();
    };
    let tag = tagged.primary_tag();
    let text = |f: fn(&Tag) -> Option<std::borrow::Cow<'_, str>>| {
        tag.and_then(f).map_or_else(String::new, std::borrow::Cow::into_owned)
    };
    let cover = tagged
        .primary_tag()
        .and_then(cover_picture)
        .or_else(|| tagged.tags().iter().find_map(cover_picture))
        .map(|pic| Arc::new(pic.data().to_vec()));
    EditorInfo {
        title: text(Accessor::title),
        artist: text(Accessor::artist),
        album: text(Accessor::album),
        cover,
        lyrics: tag
            .and_then(|tag| tag.get(ItemKey::UnsyncLyrics).or_else(|| tag.get(ItemKey::Lyrics)))
            .and_then(|item| item.value().text())
            .unwrap_or_default()
            .to_owned(),
    }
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

/// NSH's LRC parser (see `crates/gui/nsh/src/library.rs`): stamps at line
/// starts, lines end at a `//` sentinel line, empty texts and zero
/// timestamps dropped, sorted by time.
pub fn parse_lyrics(text: &str) -> Vec<(f32, String)> {
    let mut lines: Vec<(f32, String)> = text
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
            (time > 0.0 && !text.is_empty()).then(|| (time, text.trim_end().to_owned()))
        })
        .collect();
    lines.sort_by(|left, right| left.0.total_cmp(&right.0));
    lines
}

/// Decode embedded/picked image bytes to an egui image, downscaled to at
/// most 512px on either side: the largest display is the 188px lyrics art,
/// so full-resolution covers would only waste GPU memory.
#[must_use]
pub fn decode_image(bytes: &[u8]) -> Option<egui::ColorImage> {
    let image = image::load_from_memory(bytes).ok()?;
    let image = if image.width().max(image.height()) > 512 {
        image.thumbnail(512, 512)
    } else {
        image
    };
    let rgba = image.to_rgba8();
    let (width, height) = rgba.dimensions();
    Some(egui::ColorImage::from_rgba_unmultiplied([width as usize, height as usize], rgba.as_raw()))
}

#[cfg(test)]
mod tests {
    use super::parse_lyrics;

    #[test]
    fn lrc_matches_nsh_parser() {
        let lines = parse_lyrics(
            "[ti:Title]\n[00:32.00]verse\n[00:01.25]first\n[01:03.50]chorus\n[01:05]//\n[01:06]ignored",
        );
        assert_eq!(
            lines,
            [
                (1.25, "first".to_string()),
                (32.0, "verse".to_string()),
                (63.5, "chorus".to_string())
            ]
        );
        assert_eq!(parse_lyrics("[00:00]zero\n[00:01.00]\n"), Vec::<(f32, String)>::new());
    }
}
