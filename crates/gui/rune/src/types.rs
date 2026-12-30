pub use zeedle_core::library::SongInfo;

#[derive(Debug, Clone, PartialEq)]
pub struct LyricItem {
    pub time: f32,
    pub duration: f32,
    pub text: String,
}

/// One read of the current file for playback and system media controls.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackDetails {
    pub lyrics: Vec<LyricItem>,
    pub cover: String,
    pub album: String,
}

/// The editable tags of one file, as the metadata editor reads them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EditorMetadata {
    pub title: String,
    pub artist: String,
    pub album: String,
    pub cover: String,
    pub lyrics: String,
}
