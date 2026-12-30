# zeedle-qt changelog

## Unreleased

- Moved under \crates/\ in the workspace restructure; no behavior change.

- Licensed the original crate source under [MIT](LICENSE).

## 0.8.0 — 2026-12-30

- Added a five-page QML interface with a QtBridge singleton connecting it to the Rust player.
- Bundled Qt libraries, QML imports, platform plugins and SVG support. Linux packages include ICU and declare transitive system dependencies.
- Added Windows and Linux ARM64 installers after the initial release. The Apple Silicon DMG passed a launch check with the build SDK moved aside.
