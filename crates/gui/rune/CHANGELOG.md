# zeedle-rune changelog

## Unreleased

- Moved under \crates/\ in the workspace restructure; no behavior change.

- Licensed the original crate source under [MIT](LICENSE).

## 0.8.0 — 2026-12-30

- Added the Rune frontend with a virtualized library, keyboard navigation, a seek preview and a tray menu.
- Added Windows and Linux ARM64 packages alongside x64 builds.
- Fixed an Apple Silicon startup crash in the supplemental DMG by deferring macOS icon and tray setup until the first frame. Verified the installed app after ejecting the image.
