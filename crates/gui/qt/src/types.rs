use serde::{Deserialize, Serialize};
pub use zeedle_core::library::SongInfo;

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
