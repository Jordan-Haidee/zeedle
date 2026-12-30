use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SongInfo {
    pub id: i32,
    pub song_name: String,
    pub singer: String,
    pub duration: String,
    pub duration_secs: f32,
    pub song_path: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LyricItem {
    pub time: f32,
    pub duration: f32,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaybackState {
    pub position: f32,
    pub duration: f32,
    pub paused: bool,
    pub volume: f32,
    pub error: String,
    pub spectrum: Vec<f32>,
}
