mod backend;
mod config;
mod icons;
mod library;
mod native;

mod tray;
mod types;

use backend::Backend;
use cxx_qt_lib::QString;
use qtbridge::{QApp, include_bytes_qml};
#[cfg(debug_assertions)]
use serde_json::json;
pub use types::{LyricItem, PlaybackState, SongInfo};

#[cfg(debug_assertions)]
fn demo_songs() -> serde_json::Value {
    let fixtures = [
        ("Deadman", "蔡徐坤", 235),
        ("Dream It Possible", "Delacey", 204),
        ("Faded", "Alan Walker", 212),
        ("God Is A Girl", "Groove Coverage", 184),
        ("Jasmine", "蔡徐坤", 237),
        ("Legends Never Die", "英雄联盟;Against the Current", 235),
        ("Lemon", "米津玄師", 256),
        ("Let It Go", "Idina Menzel", 224),
        ("Love Story", "Taylor Swift", 236),
        ("My Heart Will Go On", "Céline Dion", 280),
        ("Papillon", "王嘉尔", 195),
        ("See You Again", "Wiz Khalifa;Charlie Puth", 229),
        ("Shape of You", "Ed Sheeran", 233),
    ];
    json!(
        fixtures
            .into_iter()
            .enumerate()
            .map(|(id, (name, artist, secs))| {
                // Love Story's file carries its artist suffix; pointing the
                // demo at the real file lets the capture harness play it and
                // draw the live spectrum instead of the synthetic fallback.
                let file = if name == "Love Story" {
                    format!("{name} - {artist}.mp3")
                } else {
                    format!("{name}.mp3")
                };
                json!({
                    "id": id,
                    "song_name": name,
                    "singer": artist,
                    "duration": format!("{:02}:{:02}", secs / 60, secs % 60),
                    "duration_secs": secs,
                    "song_path": format!("C:/Users/dell/Music/{file}"),
                })
            })
            .collect::<Vec<_>>()
    )
}

#[allow(clippy::large_stack_arrays)] // include_bytes_qml! embeds all QML resources here.
pub fn run() {
    zeedle_core::logger::init_default_logger(None);
    zeedle_core::set_app_identity("dev.zeedle.qt");

    // Prevent multiple instances. The handle must stay alive for the whole
    // process, otherwise the lock is released as soon as it is dropped.
    let instance = single_instance::SingleInstance::new("Zeedle Qt")
        .expect("failed to create the single-instance lock");
    if !instance.is_single() {
        log::warn!("Zeedle Qt is already running; exiting the new instance");
        return;
    }

    // Embed every QML/asset file so the UI is a single self-contained binary.
    include_bytes_qml!("qml", "zeedle");

    // Screenshot, interaction and playback harnesses stay in debug builds;
    // none of their fixtures or environment-variable plumbing ships in release.
    #[cfg(debug_assertions)]
    let (shot_dir, test_mode, smoke_mode, smoke_dir, demo, capture_position) = {
        let shot_dir = std::env::var("ZEEDLE_SHOT_DIR").unwrap_or_default();
        let test_mode = std::env::var("ZEEDLE_TEST").unwrap_or_default();
        let smoke_mode = std::env::var("ZEEDLE_SMOKE").unwrap_or_default();
        let smoke_dir = std::env::var("ZEEDLE_SMOKE_DIR").unwrap_or_default();
        let capture_position =
            std::env::var("ZEEDLE_POSITION").ok().and_then(|v| v.parse().ok()).unwrap_or(76.0);
        let demo = if shot_dir.is_empty() && test_mode.is_empty() && smoke_mode.is_empty() {
            String::new()
        } else {
            demo_songs().to_string()
        };
        (shot_dir, test_mode, smoke_mode, smoke_dir, demo, capture_position)
    };

    #[cfg(not(debug_assertions))]
    let (shot_dir, test_mode, smoke_mode, smoke_dir, demo, capture_position) =
        (String::new(), String::new(), String::new(), String::new(), String::new(), 76.0);

    #[cfg(not(debug_assertions))]
    // Make Qt Quick use its CPU software renderer in packaged releases.
    unsafe {
        std::env::set_var("QT_QUICK_BACKEND", "software")
    };

    let app_version = env!("CARGO_PKG_VERSION");

    let mut app = QApp::new();
    #[cfg(target_os = "linux")]
    cxx_qt_lib::QGuiApplication::set_desktop_file_name(&QString::from("dev.zeedle.qt"));
    app.application_name(if cfg!(target_os = "linux") {
        "dev.zeedle.qt"
    } else {
        "Zeedle Qt"
    })
    .register::<Backend>()
    .set_initial_property("shotDir", &QString::from(&shot_dir))
    .set_initial_property("demoSongs", &QString::from(&demo))
    .set_initial_property("testMode", &QString::from(&test_mode))
    .set_initial_property("smokeMode", &QString::from(&smoke_mode))
    .set_initial_property("smokeDir", &QString::from(&smoke_dir))
    .set_initial_property("appVersion", &QString::from(app_version))
    .set_initial_property("capturePosition", &capture_position)
    .load_qml_from_file("qrc:/zeedle/qml/Main.qml")
    .run();
}
