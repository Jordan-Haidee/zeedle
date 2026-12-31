#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
fn main() {
    zeedle_iced::run().expect("Iced failed");
}
