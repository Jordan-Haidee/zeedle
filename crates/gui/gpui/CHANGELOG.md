# zeedle-gpui changelog

## Unreleased

- Moved under \crates/\ in the workspace restructure; no behavior change.

- Licensed the original crate source under [MIT](LICENSE).

## 0.8.5 — 2027-01-01

- Added Windows self-update on the About page, built on the shared core updater: automatic checks that can be switched off, manual checks, installer download with progress, and install-and-restart (plus release-notes and skip-version actions).
- Unified the About page layout across frontends (centered identity and Updates cards) with uniformly sized 190x32 update buttons.

## 0.8.0 — 2026-12-30

- Added the GPUI Kit frontend with a 48-bar spectrum, lyric seeking and artwork editing.
- Kept offscreen interaction tests behind the `offscreen` feature.
- Enabled the Linux X11 backend in the platform dependency. Verified installers on x64 and ARM64 across all three operating systems.
