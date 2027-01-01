<p align="center">
  <img src="../assets/cover.png" alt="Zeedle logo" width="88">
</p>

<h1 align="center">Zeedle CPUI</h1>

<p align="center">
  <strong>The <a href="https://github.com/Jordan-Haidee/zeedle-nsh">Zeedle NSH</a> music player, rebuilt with <a href="https://cpui.io">CPUI</a>.</strong><br>
  Music at the speed of a blink, designed for pure simplicity.
</p>

<p align="center">
  Built with <a href="https://github.com/DEEIX-AI/cpui">CPUI</a>, Rust and Rodio
</p>

---

<p align="center">
  <img src="../../../assets/gui-cpui.png" alt="Zeedle CPUI playing Love Story at 00:15, spectrum computed from the recording at that position" width="900">
</p>

Zeedle CPUI is a lightweight desktop music player for your local library. It
recreates the interface of [Zeedle NSH](https://github.com/Jordan-Haidee/zeedle-nsh)
— itself a port of the [original Zeedle](https://github.com/Jordan-Haidee/zeedle) —
as a pure-Rust immediate-mode application: no JavaScript runtime, no webview.
The settings file (`~/.config/zeedle/config.toml`), log (`~/.zeedle.log`) and
playback behavior are compatible with the NSH build, so an existing Zeedle
installation carries over unchanged.

[Zeedle](../../../README.md) · Run frontend commands in `crates/gui/cpui/`. Playback, settings and logging live in [the shared core](../../core/src/).

## Features

- Browse and search local MP3, FLAC, WAV and OGG files.
- Follow embedded lyrics or adjacent LRC files, and seek by clicking a lyric line.
- View a live audio spectrum while music plays.
- Edit song metadata, album art and lyrics from the library (right-click a song).
- Choose playback order and repeat or shuffle, and use keyboard shortcuts for
  playback and navigation. Order follows the sorted library and wraps at either
  end; Repeat keeps the current track on Next; Shuffle avoids immediately
  picking the current track and lets Previous/Next retrace shuffle history.
- Close the window to keep Zeedle running in the system tray; show it again,
  rescan or exit from the tray menu.
- Switch between English, Chinese, Spanish, French, German and Russian, and
  follow the system theme.

## Keyboard shortcuts

While no text field is focused:

| Key | Action |
| --- | --- |
| `Space` | Play / pause |
| `←` / `→` | Seek −15s / +15s |
| `↑` / `↓` | Previous / next track |
| `F1`…`F5` | Gallery / Search / Lyrics / Settings / About |


## Development setup

You need Git and Rust through
[rustup](https://www.rust-lang.org/tools/install). The repository pins a
nightly toolchain in `rust-toolchain.toml`; rustup installs it on the first
build:

```sh
git clone https://github.com/Jordan-Haidee/Zeedle.git
cd Zeedle/crates/gui/cpui
rustc --version   # the pinned nightly, installed on first build
```

On Windows, the release build embeds the app icon and version info into the
executable with the `winresource` crate, which shells out to `rc.exe` from the
Windows SDK — install the Visual Studio C++ Build Tools with the Windows SDK
(the same prerequisites a normal MSVC Rust build needs). On Linux the build
links against the system ALSA and fontconfig libraries (and dlopens
libxkbcommon-x11 at runtime), so install your distribution's development
packages for them on Debian/Ubuntu:

```sh
sudo apt-get install libasound2-dev libfontconfig-dev libxkbcommon-x11-0 pkg-config
```

## Build and run

```sh
cargo run            # debug build; keeps a console for log output
cargo build --release
```

On Windows a release build is a GUI-subsystem application: double-clicking
`zeedle-cpui.exe` opens no console window (the log still goes to
`~/.zeedle.log`), and the executable carries the Zeedle icon.

Run the checks before contributing:

```sh
cargo test
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

The render tests under `src/render_tests.rs` draw every page offscreen in
both themes (`docs/screenshots/` is the README set written by
`cargo test renders_readme_screenshots`). The README screenshots are captures
of the installed 0.8.5 build playing Love Story at 00:15 with the live
spectrum at that position.

## Screenshots

All captures show Love Story playing at 00:15 in the dark theme.

| Gallery | Search |
| --- | --- |
| <img src="../../../assets/gui-cpui.png" alt="Zeedle CPUI gallery playing Love Story at 00:15" width="440"> | <img src="../../../assets/gui-cpui-search.png" alt="Zeedle CPUI search page for Love Story" width="440"> |
| **Lyrics** | **Settings** |
| <img src="../../../assets/gui-cpui-lyrics.png" alt="Zeedle CPUI lyrics page for Love Story" width="440"> | <img src="../../../assets/gui-cpui-settings.png" alt="Zeedle CPUI settings page" width="440"> |
| **About** | **Metadata editor** |
| <img src="../../../assets/gui-cpui-about.png" alt="Zeedle CPUI about page" width="440"> | <img src="../../../assets/gui-cpui-metadata-editor.png" alt="Zeedle CPUI metadata editor for Love Story" width="440"> |

## Releases and packaging

From the repository root, run `python packager/package.py cpui` for the native installer. See the [shared packaging guide](../../packager/README.md).

## Project structure

- `src/main.rs` starts the app. `src/lib.rs` configures the window, fonts and themes.
- `src/app.rs` — application state and the CPUI `App` implementation.
- `src/theme.rs` — the reference `theme.json` tokens as the `Palette` type
  plus the CPUI `Theme` mapping.
- `src/pages/` — Gallery, Search, Lyrics, Settings, About, and the metadata
  editor / delete dialogs.
- `src/components/` — title bar, sidebar, transport controls, seek bar, icons.
- `src/library.rs` reads metadata. The audio, spectrum, config and logger modules adapt the shared core.
- `build.rs` — embeds the Windows executable icon/version resources.


## Licensing

The original CPUI frontend source is available under [MIT](LICENSE).
