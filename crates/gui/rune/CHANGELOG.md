# zeedle-rune changelog

## Unreleased

- Moved under \crates/\ in the workspace restructure; no behavior change.

- Licensed the original crate source under [MIT](LICENSE).

## 0.8.5 — 2027-01-01

- Added Windows self-update on the About page, built on the shared core updater: automatic checks that can be switched off, manual checks, installer download with progress, and install-and-restart (plus release-notes and skip-version actions).
- Unified the About page layout across frontends (centered identity and Updates cards) with uniformly sized 190x32 update buttons.

## 0.8.0 — 2026-12-30

- Added the Rune frontend with a virtualized library, keyboard navigation, a seek preview and a tray menu.
- Added Windows and Linux ARM64 packages alongside x64 builds.
- Fixed an Apple Silicon startup crash in the supplemental DMG by deferring macOS icon and tray setup until the first frame. Verified the installed app after ejecting the image.
