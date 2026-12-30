# zeedle-nsh changelog

## Unreleased

- Moved under \crates/\ in the workspace restructure; no behavior change.

- Licensed the original crate source under [MIT](LICENSE).

## 0.8.0 — 2026-12-30

- Added a TSX interface with synchronized lyrics, media controls and metadata editing backed by Rust.
- Packaged the native NSH host together with the UI bundle. Windows installation tests now target the player executable explicitly and check window sizing.
- Added ARM64 Windows and Linux installers and an Intel Mac DMG. Both Mac architectures passed installed-window checks.
