# zeedle-qt changelog

## Unreleased

- Moved under \crates/\ in the workspace restructure; no behavior change.

- Licensed the original crate source under [MIT](LICENSE).

## 0.8.5 — 2027-01-01

- Added Windows self-update on the About page, built on the shared core updater: automatic checks that can be switched off, manual checks, installer download with progress, and install-and-restart (plus release-notes and skip-version actions).
- Unified the About page layout across frontends (centered identity and Updates cards) with uniformly sized 190x32 update buttons.

## 0.8.0 — 2026-12-30

- Added a five-page QML interface with a QtBridge singleton connecting it to the Rust player.
- Bundled Qt libraries, QML imports, platform plugins and SVG support. Linux packages include ICU and declare transitive system dependencies.
- Added Windows and Linux ARM64 installers after the initial release. The Apple Silicon DMG passed a launch check with the build SDK moved aside.
