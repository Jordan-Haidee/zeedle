# zeedle-nsh changelog

## Unreleased

- Migrated the NSH frontend from NSH 0.11.1 to 0.12.0 (`nsh-core` 0.12.0,
  TypeScript 7.1.2 in `nsh check`). No visual change: themes, classes, and
  layout are untouched. The migration uses the 0.12 window-level `smoothWheel`
  for every scroll view, gives each metadata-editor field its own signal as
  0.12's controlled-Input rule requires, runs the Rust bridge's file reads
  and writes through `blocking()` like the library scan already did, and
  keeps the scanned library behind a mutex: in 0.12 a synchronous module
  call made from a TSX listener has no reactive runtime, so the signal it
  used to read panics.

- Moved under \crates/\ in the workspace restructure; no behavior change.

- Licensed the original crate source under [MIT](LICENSE).

## 0.8.5 — 2027-01-01

- Added Windows self-update on the About page, built on the shared core updater: automatic checks that can be switched off, manual checks, installer download with progress, and install-and-restart (plus release-notes and skip-version actions).
- Unified the About page layout across frontends (centered identity and Updates cards) with uniformly sized 190x32 update buttons.

## 0.8.0 — 2026-12-30

- Added a TSX interface with synchronized lyrics, media controls and metadata editing backed by Rust.
- Packaged the native NSH host together with the UI bundle. Windows installation tests now target the player executable explicitly and check window sizing.
- Added ARM64 Windows and Linux installers and an Intel Mac DMG. Both Mac architectures passed installed-window checks.
