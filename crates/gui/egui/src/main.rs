#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

fn main() {
    if let Err(error) = zeedle_egui::run() {
        // Report instead of panicking: the release profile aborts on
        // panic, which would swallow the reason (and, under the GUI
        // subsystem, leave install tests with no diagnostics at all).
        eprintln!("egui failed: {error}");
        std::process::exit(1);
    }
}
