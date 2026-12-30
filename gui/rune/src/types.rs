#[derive(Debug, Clone, PartialEq)]
pub struct SongInfo {
    pub id: i32,
    pub song_name: String,
    pub singer: String,
    pub duration: String,
    pub duration_secs: f32,
    pub song_path: String,
}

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

/// One snapshot of the audio worker: the UI's signals, plus the position and
/// the spectrum, for tests and diagnostics that need the values at once.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaybackState {
    pub position: f32,
    pub duration: f32,
    pub paused: bool,
    pub volume: f32,
    pub error: String,
    pub spectrum: Vec<f32>,
    /// Monotonic count of naturally completed tracks.
    pub completed: u32,
}
