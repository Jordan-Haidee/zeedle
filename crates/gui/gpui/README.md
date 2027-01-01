<p align="center">
  <img src="../assets/cover.png" alt="Zeedle GPUI logo" width="96">
</p>

<h1 align="center">Zeedle GPUI</h1>

<p align="center">
  <strong>A <a href="https://gpui-kit.com">GPUI Kit</a> port of the Zeedle local music player.</strong><br>
  Music at the speed of a blink, designed for pure simplicity.
</p>

<p align="center">
  Built with <a href="https://gpui-kit.com">GPUI Kit</a>, Rust and <a href="https://github.com/RustAudio/rodio">Rodio</a>
</p>

---

<p align="center">
  <img src="../../../assets/gui-gpui.png" alt="Zeedle GPUI playing Love Story at 00:15, spectrum analysed from the recording at that position" width="900">
</p>

Zeedle GPUI is a compact desktop music player focused on your local library. It
recreates the Zeedle desktop experience with a Rust interface built on GPUI Kit
and a native audio, metadata and spectrum backend powered by Rodio and Rust.

[Zeedle](../../../README.md) · Run frontend commands in `crates/gui/gpui/`. Playback, settings and logging live in [the shared core](../../core/src/).

## Features

- Browse, sort and search local MP3, FLAC, WAV and OGG files.
- Play, pause, seek and adjust volume with immediate UI feedback and a
  playback-reactive 48-bar spectrum visualization.
- Follow embedded lyrics or adjacent LRC files, highlight the active line and
  click any lyric to seek.
- Choose order, repeat or shuffle playback modes, with shared navigation history
  for previous and next track.
- Edit song metadata, album art and lyrics from the library.
- Optionally keep Zeedle running in the system tray when closing the window, and
  show, rescan or exit from the tray menu, on Windows, macOS and Linux/BSD
  (StatusNotifierItem).
- Switch between English, Chinese, Spanish, French, German and Russian, and
  follow the system appearance or choose light or dark manually.
- Persist library, playback, language, appearance, sidebar and tray settings in
  `~/.config/zeedle/config.toml`.

## Controls

| Input | Action |
| --- | --- |
| `F1`–`F5` | Gallery, Search, Lyrics, Settings, About |
| `Space` | Play or pause |
| `Left` / `Right` | Seek 15 seconds; on Lyrics, move to the adjacent line |
| `Up` / `Down` | Previous / next song |
| Double-click song row | Play the song |
| Right-click / long press song row | Edit metadata or delete the song |
| Double-click player info or time | Open Lyrics |
| Double-click Lyrics | Return to Gallery |

Playback shortcuts are suppressed while a text field is being edited.


## Requirements

- Rust nightly, selected automatically by `rust-toolchain.toml`. The repository
  pins the toolchain and uses Cranelift for development builds as configured in
  `.cargo/config.toml`.
- Windows with the MSVC build tools and Windows SDK when building on Windows.
- On Linux/BSD, a StatusNotifierItem-capable panel is required for the tray
  icon, plus `libxcb` for hiding/showing X11 windows. The tray backend uses
  KSNI, so GTK and libappindicator packages are not required. On Wayland,
  closing to the tray minimizes the window while keeping the tray icon active.
- The pinned toolchain can be installed with:

  ```powershell
  rustup toolchain install nightly-2026-12-08
  ```

## Build and run

Run the application in its native desktop window:

```powershell
cargo run
```

Build the optimized release executable:

```powershell
cargo build --release
```

The release binary is written to `target\release\zeedle-gpui.exe`. Windows
resource embedding uses `assets/icon.ico` and `assets/windows.manifest.xml`
through `build.rs`.

## Development and validation

Useful commands from the repository root:

```powershell
cargo check
cargo test --features offscreen
cargo clippy --all-targets --features offscreen -- -D warnings
cargo fmt --check
```

The `offscreen` feature runs the UI against GPUI Kit's test support so pages and
interactions can be verified without touching the desktop. To capture a screenshot, run the following commands.

```powershell
$env:ZEEDLE_LIBRARY = "1"   # render the real configured song library
$env:ZEEDLE_THEME = "dark"
$env:ZEEDLE_PAGE = "1"      # 1 Gallery, 2 Search, 3 Lyrics, 4 Settings, 5 About
$env:ZEEDLE_CAPTURE = "target/gallery.png"
cargo run --features offscreen
```

Use `ZEEDLE_QUERY=<text>` to search, `ZEEDLE_POSITION=<seconds>` to override the
restored playback position, and `ZEEDLE_EDITOR=1` to open the metadata editor.
The capture uses the selected track at the requested position for spectrum analysis.

The screenshots in this README are captures of the installed 0.8.5 build
with `ZEEDLE_LIBRARY=1` and Love Story as the current track at 00:15 (its
spectrum is analysed from the recording at that position). The same
`ZEEDLE_CAPTURE` pipeline can regenerate any page with `ZEEDLE_POSITION=15`.

## Screenshots

All captures show Love Story playing at 00:15 in the dark theme.

| Gallery | Search |
| --- | --- |
| <img src="../../../assets/gui-gpui.png" alt="Zeedle GPUI gallery playing Love Story at 00:15" width="440"> | <img src="../../../assets/gui-gpui-search.png" alt="Zeedle GPUI search page for Love Story" width="440"> |
| **Lyrics** | **Settings** |
| <img src="../../../assets/gui-gpui-lyrics.png" alt="Zeedle GPUI lyrics page for Love Story" width="440"> | <img src="../../../assets/gui-gpui-settings.png" alt="Zeedle GPUI settings page" width="440"> |
| **About** | **Metadata editor** |
| <img src="../../../assets/gui-gpui-about.png" alt="Zeedle GPUI about page" width="440"> | <img src="../../../assets/gui-gpui-metadata-editor.png" alt="Zeedle GPUI metadata editor for Love Story" width="440"> |

## CI and release

- `../../.github/workflows/gpui-ci.yml` runs formatting, Clippy and
  `cargo test --locked --features offscreen` on Windows, Linux and macOS for
  every push, on both x64 and arm64 GitHub-hosted runners.
From the repository root, run `python packager/package.py gpui` for the native installer. See the [shared packaging guide](../../packager/README.md).

## Project structure

- `src/lib.rs` — application shell, theme, navigation, pages, player and UI
  tests.
- `src/library.rs` — local library scanning, metadata, cover art and LRC
  loading.
- `src/lyrics.rs` — lyric parsing and active-line lookup.
- `src/spectrum.rs` — offline spectrum analysis for captures.
- `src/config.rs` — shared TOML configuration and persistence.
- `src/i18n.rs` and `locales/app.yml` — localized interface strings for six
  languages.
- `src/tray.rs` — cross-platform system tray icon, localized menu and native
  window hide/show helpers built on `tray-icon`.
- `src/theme.rs`, `src/navigation.rs`, `src/sort.rs`, `src/playback.rs`,
  `src/assets.rs` — theme tokens, page model, sorting,
  playback state and embedded assets.
- `assets/` — application logo, generated cover artwork, tray icon, Windows
  icon and resources.

The automated test and screenshot pipeline is currently validated on Windows;
the tray integration uses the native `tray-icon` backends on Windows, macOS and
Linux/BSD.

## Credits

Zeedle GPUI follows the desktop interaction model of the original
[Zeedle](https://github.com/Jordan-Haidee/zeedle) music player.
