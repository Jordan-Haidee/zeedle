use std::{fs::File, io::BufReader, path::Path};

use lofty::{
    config::WriteOptions,
    error::{ErrorKind as LoftyErrorKind, LoftyError},
    file::TaggedFileExt,
    picture::{MimeType, Picture, PictureType},
    probe::Probe,
    tag::{Accessor, ItemKey, Tag, TagExt},
};
use slint::{StyledText, ToSharedString};
use zeedle_core::library::{self, SortField};

use crate::slint_types::{LyricItem, SongInfo, SortKey};

#[derive(Debug)]
pub struct CoverPreview {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

pub struct UploadedCover {
    pub picture: Picture,
    pub preview: CoverPreview,
}

pub struct SongEditMetadata {
    pub album: String,
    pub lyrics: String,
    pub cover: Option<CoverPreview>,
}

/// Open an audio file and detect its type, returning a configured [`Probe`] ready to read.
fn open_audio_probe(path: &Path) -> Result<Probe<BufReader<File>>, LoftyError> {
    Probe::open(path)?.guess_file_type().map_err(std::convert::Into::into)
}

impl From<library::SongInfo> for SongInfo {
    fn from(song: library::SongInfo) -> Self {
        Self {
            id: song.id,
            song_name: song.song_name.into(),
            singer: song.singer.into(),
            song_path: song.song_path.into(),
            duration: song.duration.into(),
            duration_secs: song.duration_secs,
        }
    }
}
impl library::Track for SongInfo {
    fn title(&self) -> &str {
        self.song_name.as_str()
    }
    fn artist(&self) -> &str {
        self.singer.as_str()
    }
    fn seconds(&self) -> f32 {
        self.duration_secs
    }
}
impl From<SortKey> for SortField {
    fn from(key: SortKey) -> Self {
        match key {
            SortKey::BySongName => Self::Title,
            SortKey::BySinger => Self::Artist,
            SortKey::ByDuration => Self::Duration,
        }
    }
}

pub fn read_meta_info(path: impl AsRef<Path>) -> Result<SongInfo, LoftyError> {
    library::read_song(path.as_ref()).map(Into::into)
}

/// Read the fields shown by the song editor, including the existing embedded cover and lyrics.
pub fn read_song_edit_metadata(path: impl AsRef<Path>) -> Result<SongEditMetadata, LoftyError> {
    let tagged_file = lofty::read_from_path(path.as_ref())?;
    let tag = tagged_file.primary_tag();
    let album = tag.and_then(Accessor::album).map_or_default(std::borrow::Cow::into_owned);
    let lyrics = tag
        .and_then(|tag| tag.get(ItemKey::UnsyncLyrics).or_else(|| tag.get(ItemKey::Lyrics)))
        .and_then(|item| item.value().text())
        .unwrap_or_default()
        .to_owned();
    let cover = tag
        .and_then(|tag| {
            tag.get_picture_type(PictureType::CoverFront)
                .or_else(|| tag.get_picture_type(PictureType::CoverBack))
        })
        .and_then(|picture| image::load_from_memory(picture.data()).ok())
        .map(|image| {
            let rgba = image.into_rgba8();
            let (width, height) = rgba.dimensions();
            CoverPreview {
                rgba: rgba.into_vec(),
                width,
                height,
            }
        });

    Ok(SongEditMetadata {
        album,
        lyrics,
        cover,
    })
}

/// Validate a PNG or JPEG upload and prepare both its embedded tag and UI preview.
pub fn load_uploaded_cover(path: impl AsRef<Path>) -> Result<UploadedCover, LoftyError> {
    let path = path.as_ref();
    let extension = path.extension().and_then(|ext| ext.to_str()).unwrap_or_default();
    let (expected_format, mime_type) = match extension.to_ascii_lowercase().as_str() {
        "png" => (image::ImageFormat::Png, MimeType::Png),
        "jpg" | "jpeg" => (image::ImageFormat::Jpeg, MimeType::Jpeg),
        _ => return Err(LoftyError::new(LoftyErrorKind::NotAPicture)),
    };

    let bytes = std::fs::read(path)?;
    if image::guess_format(&bytes).ok() != Some(expected_format) {
        return Err(LoftyError::new(LoftyErrorKind::NotAPicture));
    }
    let decoded = image::load_from_memory(&bytes)
        .map_err(|_| LoftyError::new(LoftyErrorKind::NotAPicture))?;
    let rgba = decoded.into_rgba8();
    let (width, height) = rgba.dimensions();
    let picture =
        Picture::unchecked(bytes).pic_type(PictureType::CoverFront).mime_type(mime_type).build();

    Ok(UploadedCover {
        picture,
        preview: CoverPreview {
            rgba: rgba.into_vec(),
            width,
            height,
        },
    })
}

/// Read UTF-8 LRC contents and reject empty or wrongly suffixed uploads.
pub fn read_uploaded_lyrics(path: impl AsRef<Path>) -> Result<String, LoftyError> {
    let path = path.as_ref();
    if !path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("lrc"))
    {
        return Err(LoftyError::new(LoftyErrorKind::TextDecode(
            "lyrics file must use the .lrc extension",
        )));
    }

    let bytes = std::fs::read(path)?;
    let text = String::from_utf8(bytes)?;
    let lyrics = text.strip_prefix('\u{feff}').unwrap_or(&text);
    if lyrics.trim().is_empty() {
        return Err(LoftyError::new(LoftyErrorKind::TextDecode("LRC file is empty")));
    }
    Ok(lyrics.to_owned())
}

/// Write the title, artist, album, and any selected cover or lyrics uploads to the audio tag.
pub fn write_song_metadata(
    path: impl AsRef<Path>,
    title: &str,
    artist: &str,
    album: &str,
    cover_path: Option<&Path>,
    lyrics_path: Option<&Path>,
) -> Result<(), LoftyError> {
    let path = path.as_ref();
    // Validate selected files before changing any tag fields.
    let cover = cover_path.map(load_uploaded_cover).transpose()?;
    let lyrics = lyrics_path.map(read_uploaded_lyrics).transpose()?;
    let mut tagged_file = lofty::read_from_path(path)?;
    let tag_type = tagged_file.primary_tag_type();
    if tagged_file.primary_tag_mut().is_none() {
        tagged_file.insert_tag(Tag::new(tag_type));
    }

    let tag = tagged_file.primary_tag_mut().expect("primary tag was inserted");
    tag.set_title(title.to_owned());
    tag.set_artist(artist.to_owned());
    if album.trim().is_empty() {
        tag.remove_album();
    } else {
        tag.set_album(album.trim().to_owned());
    }
    if let Some(cover) = cover {
        tag.remove_picture_type(PictureType::CoverFront);
        tag.push_picture(cover.picture);
    }
    if let Some(lyrics) = lyrics
        && !tag.insert_text(ItemKey::UnsyncLyrics, lyrics)
    {
        return Err(LoftyError::new(LoftyErrorKind::UnsupportedTag));
    }
    tag.save_to_path(path, WriteOptions::default())
}

/// Scan songs in Path `p` and return a list of SongInfo
pub fn read_song_list(
    audio_dir: impl AsRef<Path>,
    sort_key: SortKey,
    ascending: bool,
) -> Vec<SongInfo> {
    library::scan_sorted(audio_dir.as_ref(), sort_key.into(), ascending)
        .into_iter()
        .map(Into::into)
        .collect()
}

pub fn sort_song_infos(songs: &mut [SongInfo], sort_key: SortKey, ascending: bool) {
    library::sort(songs, sort_key.into(), ascending);
    for (id, song) in songs.iter_mut().enumerate() {
        song.id = id as i32;
    }
}

/// Read lyrics from audio file `p`, return a list of LyricItem
pub fn read_lyrics(path: impl AsRef<Path>) -> Vec<LyricItem> {
    let path = path.as_ref();

    match open_audio_probe(path) {
        Ok(probe) => {
            if let Ok(tagged) = probe.read()
                && let Some(tag) = tagged.primary_tag()
                && let Some(lyric_item) =
                    tag.get(ItemKey::UnsyncLyrics).or_else(|| tag.get(ItemKey::Lyrics))
                && let Some(lyrics) = lyric_item.value().text()
            {
                let parsed = parse_lyrics(lyrics);
                if !parsed.is_empty() {
                    return parsed;
                }
            }
        }
        Err(error) => {
            log::warn!("{}: failed to open or detect file type ({})", path.display(), error);
        }
    }

    let lrc_path = path.with_extension("lrc");
    match read_uploaded_lyrics(&lrc_path) {
        Ok(lyrics) => parse_lyrics(&lyrics),
        Err(error) => {
            if lrc_path.exists() {
                log::warn!("{}: failed to read sidecar lyrics ({})", lrc_path.display(), error);
            }
            Vec::new()
        }
    }
}

/// Parse time-coded LRC text into the timeline items used by the lyrics panel.
pub fn parse_lyrics(lyrics: &str) -> Vec<LyricItem> {
    let mut lyrics = lyrics
        .trim_start_matches('\u{feff}')
        .lines()
        .filter_map(|line| {
            let (time_str, text) = line.split_once(']')?;
            let time_str = time_str.trim_start_matches('[');
            let duration = time_str
                .split(':')
                .map(|part| part.parse::<f32>().ok())
                .collect::<Option<Vec<_>>>()?
                .into_iter()
                .rev()
                .reduce(|acc, value| acc + value * 60.0)?;
            if duration <= 0.0 || text.is_empty() {
                return None;
            }
            Some(LyricItem {
                time: duration,
                text: text.trim_end().to_shared_string(),
                duration: 0.0,
            })
        })
        .collect::<Vec<_>>();

    for index in 0..lyrics.len().saturating_sub(1) {
        lyrics[index].duration = lyrics[index + 1].time - lyrics[index].time;
    }
    if let Some(last) = lyrics.last_mut() {
        last.duration = 100.0;
    }
    lyrics
}

/// Read album cover from audio file `p`, return a slint::Image
pub fn read_album_cover(path: impl AsRef<Path>) -> Option<(Vec<u8>, u32, u32)> {
    let path = path.as_ref();
    if let Ok(probe) = open_audio_probe(path)
        && let Ok(tagged) = probe.read()
        && let Some(tag) = tagged.primary_tag()
        && let Some(picture) = tag.pictures().iter().find(|pic| {
            pic.pic_type() == PictureType::CoverFront || pic.pic_type() == PictureType::CoverBack
        })
        && let Ok(img) = image::load_from_memory(picture.data())
    {
        let rgba = img.into_rgba8();
        let (width, height) = rgba.dimensions();
        let buffer = rgba.into_vec();
        return Some((buffer, width, height));
    }
    None
}

pub fn get_default_album_cover() -> slint::Image {
    slint::Image::load_from_svg_data(zeedle_assets::COVER_SVG).unwrap()
}

/// Package description shown under the app name on the About page, with
/// Markdown links flattened to their link text (it renders as plain text).
pub fn get_about_description() -> String {
    strip_markdown_links(env!("CARGO_PKG_DESCRIPTION"))
}

fn strip_markdown_links(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let Some(close) = after.find("](") else {
            out.push('[');
            rest = after;
            continue;
        };
        let after_link = &after[close + 2..];
        if let Some(end) = after_link.find(')') {
            out.push_str(&after[..close]);
            rest = &after_link[end + 1..];
        } else {
            // Unterminated link: keep "[text](..." as literal text.
            out.push('[');
            out.push_str(&after[..close]);
            out.push_str("](");
            rest = after_link;
        }
    }
    out.push_str(rest);
    out
}

/// Credits/links line shown at the bottom of the About identity card.
/// (Name, version and description are separate About properties now.)
pub fn get_about_info() -> StyledText {
    let s = format!("Author: {}\n[Github]({})", "Jordan Haidee", env!("CARGO_PKG_REPOSITORY"));
    slint::StyledText::from_markdown(&s).unwrap()
}

pub fn search_songs(query: &str, songs: &[SongInfo]) -> Vec<SongInfo> {
    library::search_indices(songs, query).into_iter().map(|i| songs[i].clone()).collect()
}

/// Get default font family for different platforms to ensure proper rendering of Chinese characters.
pub fn get_default_font_family() -> &'static str {
    #[cfg(target_os = "windows")]
    return "Microsoft YaHei UI";

    #[cfg(target_os = "linux")]
    return "Noto Sans CJK SC";

    #[cfg(target_os = "macos")]
    return "PingFang SC";
}

#[cfg(test)]
mod metadata_upload_tests {
    use std::{
        io::Cursor,
        path::{Path, PathBuf},
        time::{SystemTime, UNIX_EPOCH},
    };

    use lofty::{
        file::TaggedFileExt,
        picture::{MimeType, PictureType},
        tag::{Accessor, ItemKey},
    };

    use super::{
        get_about_description, read_song_edit_metadata, strip_markdown_links, write_song_metadata,
    };

    #[test]
    fn about_description_flattens_markdown_links() {
        assert_eq!(
            strip_markdown_links(
                "Built by [Rodio](https://example.invalid) and [Slint UI](https://slint.dev)"
            ),
            "Built by Rodio and Slint UI"
        );
        assert_eq!(strip_markdown_links("plain [text"), "plain [text");
        assert_eq!(strip_markdown_links("a [text](url"), "a [text](url");
        assert!(!get_about_description().contains("http"));
    }

    struct TestDirectory(PathBuf);

    impl TestDirectory {
        fn new() -> Self {
            let unique = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let path = std::env::temp_dir()
                .join(format!("zeedle-metadata-{}-{unique}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for TestDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_minimal_wav(path: &Path) {
        let sample_count = 8_000u32;
        let data_size = sample_count * 2;
        let mut wav = Vec::with_capacity(44 + data_size as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_size).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&8_000u32.to_le_bytes());
        wav.extend_from_slice(&16_000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_size.to_le_bytes());
        wav.resize(44 + data_size as usize, 0);
        std::fs::write(path, wav).unwrap();
    }

    fn write_test_jpeg(path: &Path) -> Vec<u8> {
        let image = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            4,
            4,
            image::Rgb([20, 40, 60]),
        ));
        let mut encoded = Cursor::new(Vec::new());
        image.write_to(&mut encoded, image::ImageFormat::Jpeg).unwrap();
        let bytes = encoded.into_inner();
        std::fs::write(path, &bytes).unwrap();
        bytes
    }

    fn write_lrc(path: &Path, contents: &str) {
        std::fs::write(path, contents).unwrap();
    }

    #[test]
    fn metadata_uploads_roundtrip_album_png_jpg_and_lrc() {
        let temp = TestDirectory::new();
        let audio = temp.path("track.wav");
        let png = temp.path("cover.png");
        let jpg = temp.path("cover.jpg");
        let first_lrc = temp.path("first.lrc");
        let second_lrc = temp.path("second.lrc");
        write_minimal_wav(&audio);
        let png_bytes = zeedle_assets::COVER_PNG;
        std::fs::write(&png, png_bytes).unwrap();
        write_lrc(&first_lrc, "[00:01.00]First line\n[00:02.00]Second line\n");

        write_song_metadata(
            &audio,
            "First title",
            "First artist",
            "First album",
            Some(&png),
            Some(&first_lrc),
        )
        .unwrap();

        let first = lofty::read_from_path(&audio).unwrap();
        let first_tag = first.primary_tag().unwrap();
        assert_eq!(first_tag.title().as_deref(), Some("First title"));
        assert_eq!(first_tag.artist().as_deref(), Some("First artist"));
        assert_eq!(first_tag.album().as_deref(), Some("First album"));
        assert_eq!(
            first_tag.get(ItemKey::UnsyncLyrics).and_then(|item| item.value().text()),
            Some("[00:01.00]First line\n[00:02.00]Second line\n")
        );
        let first_cover = first_tag.get_picture_type(PictureType::CoverFront).unwrap();
        assert_eq!(first_cover.mime_type(), Some(&MimeType::Png));
        assert_eq!(first_cover.data(), png_bytes);

        let first_edit_info = read_song_edit_metadata(&audio).unwrap();
        assert_eq!(first_edit_info.album, "First album");
        assert!(first_edit_info.cover.is_some());
        assert_eq!(first_edit_info.lyrics.lines().count(), 2);

        let jpg_bytes = write_test_jpeg(&jpg);
        write_lrc(&second_lrc, "[00:03.00]Replacement line\n");
        write_song_metadata(
            &audio,
            "Updated title",
            "Updated artist",
            "Updated album",
            Some(&jpg),
            Some(&second_lrc),
        )
        .unwrap();

        let second = lofty::read_from_path(&audio).unwrap();
        let second_tag = second.primary_tag().unwrap();
        assert_eq!(second_tag.title().as_deref(), Some("Updated title"));
        assert_eq!(second_tag.artist().as_deref(), Some("Updated artist"));
        assert_eq!(second_tag.album().as_deref(), Some("Updated album"));
        assert_eq!(
            second_tag.get(ItemKey::UnsyncLyrics).and_then(|item| item.value().text()),
            Some("[00:03.00]Replacement line\n")
        );
        let second_cover = second_tag.get_picture_type(PictureType::CoverFront).unwrap();
        assert_eq!(second_cover.mime_type(), Some(&MimeType::Jpeg));
        assert_eq!(second_cover.data(), jpg_bytes);

        write_song_metadata(&audio, "Third title", "Third artist", "Third album", None, None)
            .unwrap();
        let unchanged_assets = lofty::read_from_path(&audio).unwrap();
        let tag = unchanged_assets.primary_tag().unwrap();
        assert_eq!(tag.title().as_deref(), Some("Third title"));
        assert_eq!(tag.album().as_deref(), Some("Third album"));
        assert_eq!(
            tag.get(ItemKey::UnsyncLyrics).and_then(|item| item.value().text()),
            Some("[00:03.00]Replacement line\n")
        );
        assert_eq!(tag.get_picture_type(PictureType::CoverFront).unwrap().data(), jpg_bytes);
    }

    #[test]
    fn invalid_uploads_do_not_partially_modify_audio_tags() {
        let temp = TestDirectory::new();
        let audio = temp.path("track.wav");
        let invalid_cover = temp.path("broken.png");
        let invalid_lrc = temp.path("broken.lrc");
        write_minimal_wav(&audio);
        write_song_metadata(&audio, "Original", "Artist", "Album", None, None).unwrap();
        std::fs::write(&invalid_cover, b"not an image").unwrap();
        std::fs::write(&invalid_lrc, [0xFF, 0xFE]).unwrap();

        assert!(
            write_song_metadata(
                &audio,
                "Must not be written",
                "Artist",
                "Album",
                Some(&invalid_cover),
                None,
            )
            .is_err()
        );
        assert!(
            write_song_metadata(
                &audio,
                "Must not be written",
                "Artist",
                "Album",
                None,
                Some(&invalid_lrc),
            )
            .is_err()
        );

        let tagged = lofty::read_from_path(&audio).unwrap();
        let tag = tagged.primary_tag().unwrap();
        assert_eq!(tag.title().as_deref(), Some("Original"));
        assert_eq!(tag.artist().as_deref(), Some("Artist"));
        assert_eq!(tag.album().as_deref(), Some("Album"));
    }
}
