pub use zeedle_core::audio::*;
pub fn set_waker(w: cpui::Waker) {
    zeedle_core::audio::set_waker(std::sync::Arc::new(move || w.wake()));
}
