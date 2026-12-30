# zeedle-cpui changelog

## Unreleased

- Moved under \crates/\ in the workspace restructure; no behavior change.

- Licensed the original crate source under [MIT](LICENSE).

## 0.8.0 — 2026-12-30

- Added the immediate-mode Rust frontend with clickable lyrics, a tag editor and a tray menu.
- Kept rendering tests in this crate and shared playback and settings with the other frontends.
- Included the X11 cursor dependencies required to start on a clean Linux desktop. Verified installers on x64 and ARM64 across all three operating systems.
