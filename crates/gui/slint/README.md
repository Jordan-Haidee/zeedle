<p align="center">
  <img src="../assets/cover.svg" alt="Zeedle logo" width="88">
</p>

<h1 align="center">Zeedle Slint</h1>

<p align="center">
  <strong>The original Zeedle music player, built with <a href="https://slint.dev">Slint</a>.</strong><br>
  Music at the speed of a blink, designed for pure simplicity.
</p>

<p align="center">
  Built with <a href="https://slint.dev">Slint</a>, Rust and <a href="https://github.com/RustAudio/rodio">Rodio</a>
</p>

---

<p align="center">
  <img src="../../../assets/gui-slint.png" alt="Zeedle Slint playing Love Story at 00:15 with the live spectrum" width="900">
</p>

Zeedle Slint is a lightweight desktop music player for your local library and
the original frontend of this project: the same player the IPC-free shared
core in [Core](../../core/src/) was built for. The interface is declarative
`.slint` UI ([`ui/app.slint`](ui/app.slint)) driven by a Rust backend
(`src/lib.rs`) that plays audio through the shared Rodio worker. Settings live
in `~/.config/zeedle/config.toml`, the log in `~/.zeedle.log`, and both are
shared with every other frontend, so an existing Zeedle installation carries
over unchanged.

[Zeedle](../../../README.md) · Slint is the default frontend: run it from the
repository root with `cargo run`. Playback, settings and logging live in
[the shared core](../../core/src/).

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
| `←` / `→` | Seek −15s / +15s; on the lyrics page, snap to the previous / next lyric line |
| `↑` / `↓` | Previous / next track |
| `F1`…`F5` | Gallery / Search / Lyrics / Settings / About |

## Development setup

You need Git and Rust through
[rustup](https://www.rust-lang.org/tools/install). The repository pins a
nightly toolchain in `rust-toolchain.toml`; rustup installs it on the first
build:

```sh
git clone https://github.com/Jordan-Haidee/Zeedle.git
cd Zeedle
rustc --version   # the pinned nightly, installed on first build
```

On Windows, the release build embeds the app icon into the executable with the
`winresource` crate, which shells out to `rc.exe` from the Windows SDK —
install the Visual Studio C++ Build Tools with the Windows SDK (the same
prerequisites a normal MSVC Rust build needs), plus LLVM for `libclang` as
described in the Slint binary-size notes. On Linux the build links against the
system ALSA and fontconfig libraries, so install your distribution's
development packages for them on Debian/Ubuntu:

```sh
sudo apt-get install libasound2-dev libfontconfig-dev pkg-config
```

## Build and run

Slint is the default frontend of the root package, so from the repository
root:

```sh
cargo run            # debug build; keeps a console for log output
cargo build --release
```

On Windows a release build is a GUI-subsystem application: double-clicking
`zeedle.exe` opens no console window (the log still goes to `~/.zeedle.log`),
and the executable carries the Zeedle icon.

Run the checks before contributing:

```sh
cargo test --workspace
cargo +nightly fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

Slint's UI tests run on the official headless software renderer
(`MinimalSoftwareWindow` with synthetic window events): they render every page
and the metadata editor to `target/headless/`, assert page geometry and drive
sidebar clicks, sidebar collapse/expand, F1–F5 navigation, Space play/pause
and the theme helper without opening a window or audio device:

```sh
cargo test -p zeedle-slint headless
```

## Screenshots

All captures show Love Story playing at 00:15 in the dark theme.

| Gallery | Search |
| --- | --- |
| <img src="../../../assets/gui-slint.png" alt="Zeedle Slint gallery playing Love Story at 00:15" width="440"> | <img src="../../../assets/gui-slint-search.png" alt="Zeedle Slint search page for Love Story" width="440"> |
| **Lyrics** | **Settings** |
| <img src="../../../assets/gui-slint-lyrics.png" alt="Zeedle Slint lyrics page for Love Story" width="440"> | <img src="../../../assets/gui-slint-settings.png" alt="Zeedle Slint settings page" width="440"> |
| **About** | **Metadata editor** |
| <img src="../../../assets/gui-slint-about.png" alt="Zeedle Slint about page" width="440"> | <img src="../../../assets/gui-slint-metadata-editor.png" alt="Zeedle Slint metadata editor for Love Story" width="440"> |

## Releases and packaging

From the repository root, run `python packager/package.py slint` for the
native installer. See the [shared packaging guide](../../../packager/README.md).

## Project structure

- `ui/app.slint` — the application window: five pages (Gallery, Search,
  Lyrics, Settings, About), the player panel and the app's hotkeys.
- `ui/theme.slint` — the custom `Theme` global: the 11 opaque color tokens
  shared with the other frontends' `theme.json`.
- `ui/types.slint`, `ui/song_list.slint`, `ui/search_panel.slint`,
  `ui/lyrics_panel.slint`, `ui/settings_panel.slint`, `ui/sidebar.slint`,
  `ui/control_panel.slint`, `ui/title_bar.slint`, `ui/spectrum.slint`,
  `ui/icons.slint` — the page and component files.
- `src/lib.rs` — the app entry: the `PlayerCommand` channel to the audio
  worker, the backend thread and the UI callbacks.
- `src/slint_types.rs` — the generated Slint bridge types.
- `src/utils.rs` — library scanning helpers and media utilities.
- `src/config.rs` — the frontend's serializable mode and sort enums over the
  shared TOML schema in Core.
- `build.rs` — compiles the `.slint` UI with bundled translations and embeds
  the Windows executable icon.

## Licensing

The original Slint frontend source is available under [MIT](LICENSE); the
combined Slint application is distributed under GPLv3. See
[LICENSING.md](../../../LICENSING.md) for the full terms.
