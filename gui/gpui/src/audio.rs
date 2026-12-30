pub use zeedle_core::audio::*;

pub fn state() -> PlaybackState {
    snapshot()
}
pub fn play(path: &std::path::Path, autoplay: bool) {
    zeedle_core::audio::play(path.to_string_lossy().into_owned(), autoplay);
}
pub fn play_at(path: &std::path::Path, autoplay: bool, start: f32) {
    play(path, autoplay);
    seek(start);
}
