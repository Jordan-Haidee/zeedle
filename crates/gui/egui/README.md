<p align="center">
  <img src="../assets/cover.svg" alt="Zeedle logo" width="88">
</p>

<h1 align="center">Zeedle</h1>

<p align="center">
  <strong>An <a href="https://github.com/emilk/egui">egui</a> port of the <a href="https://github.com/Jordan-Haidee/zeedle">original Zeedle music player</a>.</strong><br>
  Music at the speed of a blink, designed for pure simplicity.
</p>

<p align="center">
  Built with <a href="https://github.com/emilk/egui">egui</a>, Rust and Rodio
</p>

<p align="center"><a href="README.zh-CN.md">简体中文</a></p>

---

<p align="center">
  <img src="../../../assets/gui-egui.png" alt="Zeedle egui playing Love Story at 00:15, spectrum measured from the NSH capture at the same moment" width="900">
</p>

Zeedle is a lightweight desktop music player focused on your local library. This frontend brings the original Zeedle experience to [egui](https://github.com/emilk/egui) (eframe with the glow renderer), pixel-aligned with the [NSH frontend](../nsh/): the same 900×510 centered window, frameless title bar, sidebar, pages, player panel, theme tokens, Lucide icons and translations.

[Zeedle](../../../README.md) · Run frontend commands in `crates/gui/egui/`. Playback, settings and logging live in [the shared core](../../core/src/).

## Features

- Browse and search local MP3, FLAC, WAV and OGG files.
- Follow embedded lyrics or adjacent LRC files, and seek by clicking a lyric line; the list auto-scrolls while playing and pauses after you scroll it yourself.
- View a live audio spectrum while music plays.
- Edit song metadata, album art and lyrics from the library (right-click a row), and delete songs with confirmation.
- Choose playback order, repeat or shuffle, and use keyboard shortcuts for playback and navigation. Order follows the sorted library and wraps at either end; Repeat keeps the current track on Next; Shuffle avoids immediately picking the current track and lets Previous/Next retrace shuffle history.
- Close the window to keep Zeedle running in the system tray; show it again, rescan or exit from the tray menu.
- Switch between English, Chinese, Spanish, French, German and Russian, and follow the system theme.
- Stay idle at zero: no repaints while paused, 80/160 ms pacing while playing, single-entry cover textures — low CPU and memory by design.

## Development setup

Zeedle egui needs only Rust: install [rustup](https://www.rust-lang.org/tools/install) for your platform, then clone this repository. The repository's `rust-toolchain.toml` pins the nightly toolchain, which rustup installs on the first build:

```sh
git clone https://github.com/Jordan-Haidee/Zeedle.git
cd Zeedle
rustc --version
```

## Build and run

Run the app in its native desktop window (900×510, centered, 850×500 minimum):

```sh
cargo run --manifest-path crates/gui/egui/Cargo.toml
```

or from the repository root through the `egui` feature:

```sh
cargo run --no-default-features --features egui --bin zeedle-egui
```

Double-click a track to play it. Right-click to edit its tags or request deletion. Double-click the current track or clock for lyrics, and a lyric line to seek. Hover over the speaker to adjust volume.

| Key | Action |
| --- | --- |
| `Space` | Play/pause toggle |
| `←` / `→` | Seek ∓15 s (on the lyrics page: previous/next lyric line) |
| `↑` / `↓` | Previous / next song |
| `F1`–`F5` | Gallery, Search, Lyrics, Settings, About |

## Headless verification

All rendering and interaction tests run in egui's official headless mode (`Context::run_pass` with synthetic `RawInput` events): no window is created, the system mouse is never touched, and no audio device is opened. Frames are tessellated by egui itself and rasterized on the CPU for pixel assertions.

```sh
cargo check --locked --manifest-path crates/gui/egui/Cargo.toml
cargo test --locked --manifest-path crates/gui/egui/Cargo.toml
cargo clippy --locked --manifest-path crates/gui/egui/Cargo.toml --all-targets --all-features -- -D warnings
```

The README screenshots are captures of the installed 0.8.5 build with Love Story playing at 00:15 and the live spectrum. The headless suite still checks rendering and writes `target/headless/<timestamp>/readme.png` (playing track, progress and spectrum included):

```sh
cargo test --locked --manifest-path crates/gui/egui/Cargo.toml --lib headless::readme_screenshot_shows_playing_progress_and_spectrum
```

Snapshots land in `target/headless/<timestamp>/`. Native tray behavior and file pickers are outside the headless pass.

## Screenshots

All captures show Love Story playing at 00:15 in the dark theme.

| Gallery | Search |
| --- | --- |
| <img src="../../../assets/gui-egui.png" alt="Zeedle egui gallery playing Love Story at 00:15" width="440"> | <img src="../../../assets/gui-egui-search.png" alt="Zeedle egui search page for Love Story" width="440"> |
| **Lyrics** | **Settings** |
| <img src="../../../assets/gui-egui-lyrics.png" alt="Zeedle egui lyrics page for Love Story" width="440"> | <img src="../../../assets/gui-egui-settings.png" alt="Zeedle egui settings page" width="440"> |
| **About** | **Metadata editor** |
| <img src="../../../assets/gui-egui-about.png" alt="Zeedle egui about page" width="440"> | <img src="../../../assets/gui-egui-metadata-editor.png" alt="Zeedle egui metadata editor for Love Story" width="440"> |

## Supported platforms and portable builds

Run `python packager/package.py egui` from the repository root. The [shared workflow](../../../packager/README.md) builds the release binary and writes one package to `target/dist/`.

## Project structure

- `src/lib.rs` — app state, playback logic, config persistence and the eframe entry; the window starts centered via `NativeOptions` (`centered: true`).
- `src/ui.rs` — the painted NSH-aligned interface (title bar, sidebar, pages, player panel, dialogs).
- `src/theme.rs` — NSH `theme.json` tokens, platform font and egui style.
- `src/media.rs` — embedded artwork, tag reading and the NSH LRC parser.
- `src/playback.rs` — next/previous selection, lyric indexing and seek targets (ported from NSH).
- `src/editor.rs` — metadata edit/delete dialogs and their worker threads.
- `src/tray.rs` — system-tray icon and menu.
- `src/icons.rs` — Lucide SVGs rasterized once and tinted per state.
- `src/headless.rs` — headless interaction tests and the CPU rasterizer used for screenshots.

See [core](../../core/src/) for the shared playback backend.
