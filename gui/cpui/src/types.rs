//! Shared application data types, ported from the nsh reference app.

use serde::{Deserialize, Serialize};

/// The five pages of the sidebar, in order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Page {
    #[default]
    Gallery,
    Search,
    Lyrics,
    Settings,
    About,
}

impl Page {
    pub fn index(self) -> usize {
        match self {
            Page::Gallery => 0,
            Page::Search => 1,
            Page::Lyrics => 2,
            Page::Settings => 3,
            Page::About => 4,
        }
    }

    pub fn from_index(index: i32) -> Page {
        match index.clamp(0, 4) {
            1 => Page::Search,
            2 => Page::Lyrics,
            3 => Page::Settings,
            4 => Page::About,
            _ => Page::Gallery,
        }
    }
}

/// How the playlist advances.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayMode {
    #[default]
    InOrder,
    Recursive,
    Random,
}

/// The field the library is sorted by. The `By…` spellings are the ones
/// the config file already uses, so they stay.
#[allow(clippy::enum_variant_names)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SortKey {
    #[default]
    BySongName,
    BySinger,
    ByDuration,
}

/// The `SongInfo` property a sort key sorts by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SortField {
    #[default]
    SongName,
    Singer,
    DurationSecs,
}

impl SortField {
    pub fn from_key(key: SortKey) -> SortField {
        match key {
            SortKey::BySongName => SortField::SongName,
            SortKey::BySinger => SortField::Singer,
            SortKey::ByDuration => SortField::DurationSecs,
        }
    }

    pub fn to_key(self) -> SortKey {
        match self {
            SortField::SongName => SortKey::BySongName,
            SortField::Singer => SortKey::BySinger,
            SortField::DurationSecs => SortKey::ByDuration,
        }
    }
}

/// One track of the library.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SongInfo {
    pub id: i32,
    pub song_name: String,
    pub singer: String,
    pub duration: String,
    pub duration_secs: f32,
    pub song_path: String,
}

impl SongInfo {
    /// The text of `field`, for sorting.
    pub fn sort_text(&self, field: SortField) -> &str {
        match field {
            SortField::SongName => &self.song_name,
            SortField::Singer => &self.singer,
            SortField::DurationSecs => &self.duration,
        }
    }

    pub fn sort_value(&self, field: SortField) -> f32 {
        match field {
            SortField::DurationSecs => self.duration_secs,
            _ => 0.0,
        }
    }
}

/// One timed line of lyrics.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LyricItem {
    pub time: f32,
    pub duration: f32,
    pub text: String,
}

/// The editable tags of one file, as the metadata editor reads them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EditorMetadata {
    pub title: String,
    pub artist: String,
    pub album: String,
    /// The embedded cover's encoded bytes, exactly as stored in the file.
    pub cover: Option<Vec<u8>>,
    pub lyrics: String,
}

pub use zeedle_core::audio::PlaybackState;
