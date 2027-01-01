# zeedle-slint changelog

## Unreleased

- Moved under \crates/\ in the workspace restructure; no behavior change.

- Licensed the original crate source under [MIT](LICENSE).

## 0.8.5 — 2027-01-01

- Added Windows self-update on the About page, built on the shared core updater: automatic checks that can be switched off, manual checks, installer download with progress, and install-and-restart (plus release-notes and skip-version actions).
- Unified the About page layout across frontends (centered identity and Updates cards) with uniformly sized 190x32 update buttons.

## 0.8.0 — 2026-12-30

- Moved the original player into its own crate and kept it as the default frontend for `cargo run`.
- Connected the multilingual Slint interface to the shared playback worker, spectrum and configuration. The Slint manifest now supplies the version for all six frontends.
- Replaced the previous installer set with Inno Setup, DEB and DMG packages on x64 and ARM64.
