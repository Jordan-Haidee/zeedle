use iced::widget::image::Handle;
use lofty::{
    file::TaggedFileExt,
    tag::{Accessor, ItemKey},
};

#[derive(Debug, Default)]
pub(super) struct Details {
    pub album: String,
    pub cover: Option<Handle>,
    pub lines: Vec<(f32, String)>,
    pub lyrics_preview: String,
}

pub(super) fn read(path: &str) -> Details {
    let mut data = Details::default();
    if let Ok(file) = lofty::read_from_path(path) {
        for tag in file.tags() {
            if let Some(album) = tag.album() {
                data.album = album.into_owned();
            }
            if data.cover.is_none()
                && let Some(pic) = tag.pictures().first()
            {
                data.cover = Some(Handle::from_bytes(pic.data().to_vec()));
            }
            if data.lines.is_empty()
                && let Some(raw) = tag
                    .get_string(ItemKey::UnsyncLyrics)
                    .or_else(|| tag.get_string(ItemKey::Lyrics))
            {
                raw.clone_into(&mut data.lyrics_preview);
                data.lines = parse(raw);
            }
        }
    }
    if data.lines.is_empty()
        && let Ok(raw) = std::fs::read_to_string(std::path::Path::new(path).with_extension("lrc"))
    {
        data.lines = parse(&raw);
        data.lyrics_preview = raw;
    }
    data
}

fn parse(raw: &str) -> Vec<(f32, String)> {
    let mut lines = vec![];
    for line in raw.trim_start_matches('\u{feff}').lines() {
        let mut pieces = line.split(']');
        let label = pieces.next_back().unwrap_or_default().trim();
        if label == "//" {
            break;
        }
        for stamp in pieces {
            if let Some((minutes, seconds)) = stamp.trim_start_matches('[').split_once(':')
                && let (Ok(m), Ok(s)) = (minutes.parse::<u32>(), seconds.parse::<f32>())
                && (0.0..60.).contains(&s)
            {
                lines.push((m as f32 * 60. + s, label.to_owned()));
            }
        }
    }
    lines.sort_by(|a, b| a.0.total_cmp(&b.0));
    lines
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn lrc_orders_multiple_timestamps_and_skips_metadata() {
        let lines = parse(
            "[ar:artist]\n[01:03.50][00:01]chorus\n[00:32]verse\n[01:05]//\n[01:06]translation",
        );
        assert_eq!(lines, [(1., "chorus".into()), (32., "verse".into()), (63.5, "chorus".into())]);
    }
}
