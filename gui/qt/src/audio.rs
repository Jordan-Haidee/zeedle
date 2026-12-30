pub use zeedle_core::audio::{set_paused as set_paused_blocking, *};
pub fn state() -> String {
    serde_json::to_string(&snapshot()).unwrap_or_default()
}
