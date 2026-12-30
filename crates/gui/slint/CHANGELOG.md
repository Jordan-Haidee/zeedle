# zeedle-slint changelog

## Unreleased

- Moved under \crates/\ in the workspace restructure; no behavior change.

- Licensed the original crate source under [MIT](LICENSE).

## 0.8.0 — 2026-12-30

- Moved the original player into its own crate and kept it as the default frontend for `cargo run`.
- Connected the multilingual Slint interface to the shared playback worker, spectrum and configuration. The Slint manifest now supplies the version for all six frontends.
- Replaced the previous installer set with Inno Setup, DEB and DMG packages on x64 and ARM64.
