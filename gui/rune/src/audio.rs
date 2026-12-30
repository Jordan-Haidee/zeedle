pub use zeedle_core::audio::*;
pub fn snapshot() -> crate::PlaybackState {
    let s = zeedle_core::audio::snapshot();
    crate::PlaybackState {
        position: s.position,
        duration: s.duration,
        paused: s.paused,
        volume: s.volume,
        error: s.error,
        spectrum: s.spectrum,
        completed: s.completed,
    }
}
