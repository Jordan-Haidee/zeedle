//! Shared static assets for every Zeedle GUI frontend (Slint, CPUI, GPUI,
//! Qt, Rune and NSH).
//!
//! - [`COVER_SVG`] is the single source of truth for the app logo. It is the
//!   artwork formerly kept in `crates/gui/slint/ui/cover.svg`; every other
//!   logo/window/tray icon is derived from it.
//! - [`COVER_PNG`], [`COVER_ICO`], [`ICON_ICNS`] and [`TRAY_ICON_PNG`] are
//!   rasterisations of that SVG (regenerate them from `cover.svg` with
//!   Inkscape at 1024x1024, then pack the ICO/ICNS size sets; see `README.md`).
//! - The [`icon_svg`] table holds the Lucide icons formerly duplicated under
//!   each frontend (`crates/gui/nsh/ui/icons/` and its copies). NSH and Slint
//!   reference the same `icons/*.svg` files by relative path instead.
//!
//! The `*_PATH` constants point at the files on disk for build scripts
//! (Windows icon embedding) and packagers that need a filesystem path.

/// Absolute path of `cover.svg` inside this crate.
pub const COVER_SVG_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/cover.svg");
/// Absolute path of `cover.png` inside this crate.
pub const COVER_PNG_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/cover.png");
/// Absolute path of `cover.ico` inside this crate.
pub const COVER_ICO_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/cover.ico");
/// Absolute path of `icon.icns` inside this crate.
pub const ICON_ICNS_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/icon.icns");
/// Absolute path of `tray-icon.png` inside this crate.
pub const TRAY_ICON_PNG_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tray-icon.png");
/// Absolute path of the shared `icons/` directory inside this crate.
pub const ICONS_DIR_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/icons");

/// The canonical Zeedle logo (SVG), used as logo/window/tray icon everywhere.
pub const COVER_SVG: &[u8] = include_bytes!("../cover.svg");
/// 1024x1024 rasterisation of [`COVER_SVG`] (in-app fallback cover/logo).
pub const COVER_PNG: &[u8] = include_bytes!("../cover.png");
/// Multi-size Windows icon derived from [`COVER_SVG`].
pub const COVER_ICO: &[u8] = include_bytes!("../cover.ico");
/// Multi-size macOS icon derived from [`COVER_SVG`].
pub const ICON_ICNS: &[u8] = include_bytes!("../icon.icns");
/// 64x64 tray icon derived from [`COVER_SVG`].
pub const TRAY_ICON_PNG: &[u8] = include_bytes!("../tray-icon.png");

macro_rules! icon_table {
    ($( $_name:literal => $file:literal),* $(,)?) => {
        /// All shared Lucide icon file names (without directory), sorted.
        pub const ICON_FILES: &[&str] = &[$($file),*];

        /// The SVG source of a shared Lucide icon by file name, e.g.
        /// `icon_svg("play.svg")`. Returns `None` for unknown names.
        pub const fn icon_svg(file: &str) -> Option<&'static str> {
            // Manual byte comparison keeps this usable in const contexts.
            const TABLE: &[(&str, &str)] =
                &[$(($file, include_str!(concat!("../icons/", $file)))),*];
            let mut i = 0;
            while i < TABLE.len() {
                if str_eq(TABLE[i].0, file) {
                    return Some(TABLE[i].1);
                }
                i += 1;
            }
            None
        }
    };
}

const fn str_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

icon_table! {
    "arrowDown" => "arrow-down.svg",
    "arrowUp" => "arrow-up.svg",
    "captions" => "captions.svg",
    "check" => "check.svg",
    "circleAlert" => "circle-alert.svg",
    "circleHelp" => "circle-help.svg",
    "listMusic" => "list-music.svg",
    "minus" => "minus.svg",
    "moon" => "moon.svg",
    "panelLeftClose" => "panel-left-close.svg",
    "panelLeftOpen" => "panel-left-open.svg",
    "pause" => "pause.svg",
    "play" => "play.svg",
    "repeat2" => "repeat-2.svg",
    "repeat" => "repeat.svg",
    "search" => "search.svg",
    "settings" => "settings.svg",
    "shuffle" => "shuffle.svg",
    "skipBack" => "skip-back.svg",
    "skipForward" => "skip-forward.svg",
    "square" => "square.svg",
    "sun" => "sun.svg",
    "volume2" => "volume-2.svg",
    "x" => "x.svg",
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cover_art_is_present() {
        assert!(COVER_SVG.starts_with(b"<?xml"));
        assert!(COVER_PNG.starts_with(b"\x89PNG"));
        assert!(COVER_ICO.len() > 8, "ICO must have a header and entries");
        assert!(ICON_ICNS.starts_with(b"icns"));
        assert!(TRAY_ICON_PNG.starts_with(b"\x89PNG"));
    }

    #[test]
    fn every_icon_file_resolves() {
        assert_eq!(ICON_FILES.len(), 24);
        for file in ICON_FILES {
            let svg = icon_svg(file).unwrap_or_else(|| panic!("missing icon {file}"));
            assert!(svg.contains("<svg"), "{file} is not SVG markup");
        }
        assert!(icon_svg("does-not-exist.svg").is_none());
    }

    #[test]
    fn icon_files_are_sorted_and_unique() {
        let mut sorted = ICON_FILES.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.as_slice(), ICON_FILES);
    }
}
