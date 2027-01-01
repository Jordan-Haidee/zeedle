# Zeedle — QtBridge / QML port

A local music player rebuilt from `zeedle-nsh` with **Rust + QtBridge 0.4 + QML**.
The Rust logging system, library scanner, lyric parser, FFT spectrum and rodio
audio backend are reused directly from the original project.

[Zeedle](../../../README.md) · Run frontend commands in `crates/gui/qt/`. Playback, settings and logging live in [the shared core](../../core/src/).

<p align="center">
  <img src="../../../assets/gui-qt.png" alt="Zeedle Qt playing Love Story at 00:15 with the spectrum at that position" width="900">
</p>

## Layout

```
src/
  lib.rs         QApp bootstrap, embedded QML resource, demo fixtures
  backend.rs     single #[qobject(Singleton)] bridge exposed to QML
  types.rs       SongInfo / LyricItem / PlaybackState
  library.rs     Lofty tags, LRC, cover art (from zeedle-nsh)
  config.rs      shared settings with Qt enums
  tray.rs        system tray icon and menu (tray-icon + muda)
  icons.rs       tinted Lucide SVG data URLs
  qml/Main.qml   entire UI: title bar, sidebar, 5 pages, player, modals
  qml/i18n.js    6-language table generated from the original TS source
```

## Build & run

Set `QT_ROOT_DIR` to your Qt MSVC kit directory (for example `C:\Qt\6.12.1\msvc2022_64`). Verify that `qmake -query QT_VERSION` reports the intended version after updating PATH.

```powershell
$env:PATH = "$env:QT_ROOT_DIR\bin;$env:PATH"
cargo build
cargo run
```

Deploy the debug executable with its Qt runtime and QML modules:

```powershell
powershell -File scripts\package-debug.ps1
```

The package is written to `target\dist\debug`. Pass `-QtBin` if Qt is installed in a
different directory.

From the repository root, run `python packager/package.py qt` for the native installer. See the [shared packaging guide](../../packager/README.md).

The QML module URI is `zeedle_qt` (Cargo package name with `_`). The window
matches the original `nsh.json`: 900×510 default, 850×500 minimum. Rounded
corners follow the standard Windows approach: the window is frameless and
translucent, its panel has a 10px radius, and `src/native.rs` requests DWM's
native rounded-corner style (reapplied on resize). No `SetWindowRgn` is used:
region clipping misbehaves under DPI scaling and can cut off the content.
Maximize/restore is animated and restores the exact geometry. Note: offscreen
`grabToImage()` does not preserve window alpha, so its PNG corners render black
even though the live window is genuinely rounded.

## Verification (all offscreen — no window is shown)

```powershell
cargo test --locked
powershell -File scripts\capture.ps1           # 5 page screenshots -> target/shots
powershell -File scripts\interaction.ps1       # mouse click / double-click / shortcut checks
powershell -File scripts\smoke.ps1             # real scan + rodio playback check
```

`capture.ps1` uses `QT_QPA_PLATFORM=offscreen` and `Item.grabToImage()`, so it
never captures or takes over the desktop. The README screenshots are captures
of the installed 0.8.5 build playing the real Love Story file at 00:15, so the
spectrum shown is the live FFT at that position. `interaction.ps1` exercises the same
handler functions that the MouseArea / Keys bindings call and writes PASS/FAIL
lines to `target/interaction-report.txt`.

## Screenshots

All captures show Love Story playing at 00:15 in the dark theme.

| Gallery | Search |
| --- | --- |
| <img src="../../../assets/gui-qt.png" alt="Zeedle Qt gallery playing Love Story at 00:15" width="440"> | <img src="../../../assets/gui-qt-search.png" alt="Zeedle Qt search page for Love Story" width="440"> |
| **Lyrics** | **Settings** |
| <img src="../../../assets/gui-qt-lyrics.png" alt="Zeedle Qt lyrics page for Love Story" width="440"> | <img src="../../../assets/gui-qt-settings.png" alt="Zeedle Qt settings page" width="440"> |
| **About** | **Metadata editor** |
| <img src="../../../assets/gui-qt-about.png" alt="Zeedle Qt about page" width="440"> | <img src="../../../assets/gui-qt-metadata-editor.png" alt="Zeedle Qt metadata editor for Love Story" width="440"> |

## Reused vs. omitted

Reused: logger, config, library scanning/tag editing, LRC parsing, FFT
spectrum and rodio playback. Reimplemented in QML: the visual layer, keyboard
shortcuts and persistence glue. The system tray is a native Rust module
(`src/tray.rs`, `tray-icon` + `muda`): Windows and macOS use the platform tray,
Linux uses the pure-Rust StatusNotifierItem backend, and its menu choices are
forwarded to QML through a QtBridge signal. Closing the window keeps the app in
the tray when the corresponding setting is enabled.
