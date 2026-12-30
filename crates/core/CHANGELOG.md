# zeedle-core changelog

## Unreleased

- Moved under \crates/\ in the workspace restructure; no behavior change.

- Licensed the original crate source under [MIT](LICENSE).

## 0.1.0 — 2026-12-30

Included in Zeedle 0.8.0.

- Extracted the Rodio playback worker, FFT spectrum analysis, settings and logging from the desktop player into a shared Rust library.
- Added a common settings schema for the music folder, track position, volume, sorting and interface preferences. Frontends supply their own playback mode and sort types.
- Centralized settings compatibility tests. Window, keyboard and rendering tests stay in the frontends.
