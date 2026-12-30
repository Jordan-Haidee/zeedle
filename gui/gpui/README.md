<p align="center">
  <img src="assets/cover.png" alt="Zeedle GPUI logo" width="96">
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

Zeedle GPUI is a compact desktop music player focused on your local library. It
recreates the Zeedle desktop experience with a Rust interface built on GPUI Kit
and a native audio, metadata and spectrum backend powered by Rodio and Rust.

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

## Screenshots

The captures below show the Windows application in English with the dark theme,
collapsed sidebar, spectrum enabled and the same track as the reference
project's screenshots: "Love Story" by Taylor Swift playing at 01:09 / 03:56.
They are rendered offscreen from the local music library at the default
900×510 window size (1078×611 exported pixels), matching the reference
project's README captures.

### Music library

![Zeedle GPUI music library](docs/screenshots/gallery.png)

### Search

![Search results in Zeedle GPUI](docs/screenshots/search.png)

### Synchronized lyrics

![Zeedle GPUI lyrics view](docs/screenshots/lyrics.png)

### Settings

![Zeedle GPUI settings](docs/screenshots/settings.png)

### About

![About Zeedle GPUI](docs/screenshots/about.png)

### Edit song metadata

![Edit song metadata dialog](docs/screenshots/metadata-editor.png)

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
interactions can be verified without touching the desktop. It also provides the
capture used for the screenshots above:

```powershell
$env:ZEEDLE_LIBRARY = "1"   # render the real configured song library
$env:ZEEDLE_THEME = "dark"
$env:ZEEDLE_PAGE = "1"      # 1 Gallery, 2 Search, 3 Lyrics, 4 Settings, 5 About
$env:ZEEDLE_CAPTURE = "target/gallery.png"
cargo run --features offscreen
```

Use `ZEEDLE_QUERY=<text>` to search, `ZEEDLE_POSITION=<seconds>` to override the
restored playback position, and `ZEEDLE_EDITOR=1` to open the metadata editor.
The README screenshots were captured with `ZEEDLE_LIBRARY=1` and a temporary
config pointing at "Love Story" by Taylor Swift, using `ZEEDLE_POSITION=25`
(73 for the lyrics page, so the highlighted line matches the reference). The
spectrum band is analyzed from the real audio at that position with the same
FFT pipeline as playback, not synthetic data. Additional
capture switches include `ZEEDLE_FIXTURE=1` for synthetic fixture data,
`ZEEDLE_ROWS=<n>`, `ZEEDLE_EXPANDED=1`, `ZEEDLE_LANG=de|ru|fr|es|zh`,
`ZEEDLE_SPECTRUM=0`, `ZEEDLE_FOLLOW_SYSTEM=1`, `ZEEDLE_HIDDEN=1` and
`ZEEDLE_SIZE=minimum|fullscreen`. To avoid loading an
existing user configuration during captures, set `ZEEDLE_CONFIG_PATH` to an
empty or temporary file.

## CI and release

- `.github/workflows/ci.yml` runs formatting, Clippy and
  `cargo test --locked --features offscreen` on Windows, Linux and macOS for
  every push, on both x64 and arm64 GitHub-hosted runners.
- `.github/workflows/release.yml` runs for a pushed version tag (for example
  `v0.1.3` or `0.1.3`). It validates the tag against `Cargo.toml`, produces the
  six cargo-packager formats on their native runners — macOS `.app` and `.dmg`,
  Windows NSIS `.exe` and WiX `.msi`, Linux `.deb` and `.AppImage` — for both
  x64 and arm64 (WiX `.msi` is x64 only because WiX 3.11 cannot target arm64),
  archives each `.app` bundle as `.app.zip`, and publishes all eleven assets to
  the GitHub Release. Every installer is renamed to a uniform
  `zeedle-gpui-<version>-<os>-<arch>` scheme (for example
  `zeedle-gpui-0.1.3-windows-x64-setup.exe` or
  `zeedle-gpui-0.1.3-macos-arm64.dmg`) before publishing. The artifacts are
  currently unsigned.

## Project structure

- `src/main.rs` — application shell, theme, navigation, pages, player and UI
  tests.
- `src/audio.rs` — Rodio playback worker, seeking, volume and spectrum sampling.
- `src/library.rs` — local library scanning, metadata, cover art and LRC
  loading.
- `src/lyrics.rs` — lyric parsing and active-line lookup.
- `src/spectrum.rs` — FFT spectrum analysis.
- `src/config.rs` — shared TOML configuration and persistence.
- `src/i18n.rs` and `locales/app.yml` — localized interface strings for six
  languages.
- `src/tray.rs` — cross-platform system tray icon, localized menu and native
  window hide/show helpers built on `tray-icon`.
- `src/theme.rs`, `src/navigation.rs`, `src/sort.rs`, `src/playback.rs`,
  `src/logger.rs`, `src/assets.rs` — theme tokens, page model, sorting,
  playback state, logging and embedded assets.
- `docs/screenshots/` — page screenshots used in this README.
- `assets/` — application logo, generated cover artwork, tray icon, Windows
  icon and resources.

The automated test and screenshot pipeline is currently validated on Windows;
the tray integration uses the native `tray-icon` backends on Windows, macOS and
Linux/BSD.

## Credits

Zeedle GPUI follows the desktop interaction model of the original
[Zeedle](https://github.com/Jordan-Haidee/zeedle) music player.
