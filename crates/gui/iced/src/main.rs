#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
fn main() {
    if std::env::var_os("WGPU_POWER_PREF").is_none() {
        // SAFETY: first operation in the standalone launcher, before starting any threads.
        unsafe { std::env::set_var("WGPU_POWER_PREF", "low") };
    }
    zeedle_iced::run().expect("Iced failed");
}
