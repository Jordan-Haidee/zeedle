<p align="center">
  <img src="src/assets/icon.png" alt="Zeedle logo" width="88">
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

Zeedle CPUI is a lightweight desktop music player for your local library. It
recreates the interface of [Zeedle NSH](https://github.com/Jordan-Haidee/zeedle-nsh)
— itself a port of the [original Zeedle](https://github.com/Jordan-Haidee/zeedle) —
as a pure-Rust immediate-mode application: no JavaScript runtime, no webview.
The settings file (`~/.config/zeedle/config.toml`), log (`~/.zeedle.log`) and
playback behavior are compatible with the NSH build, so an existing Zeedle
installation carries over unchanged.

[Zeedle](../../README.md) · Run frontend commands in `gui/cpui/`. Playback, settings and logging live in [the shared core](../../core/src/).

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
cd Zeedle/gui/cpui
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
both themes.

## Releases and packaging

Packages are built with [cargo-packager](https://docs.crabnebula.dev/packager/)
(configuration in `Cargo.toml` under `[package.metadata.packager]`; the binary
name is `zeedle-cpui` on every platform). Pushing a tag that matches the
crate version (for example `cpui-vX.Y.Z`) runs `../../.github/workflows/cpui-release.yml` on
Windows, macOS and Linux (x64 and arm64) and publishes a GitHub Release with:

- Windows: NSIS setup `.exe` and WiX `.msi` — both installers carry the app
  icon, as does the installed executable itself.
- macOS: `.app` bundle (zipped) and `.dmg`.
- Linux: `.deb` and `.AppImage`.

To package locally (release binary first, then the installer):

```sh
cargo install cargo-packager --locked   # or cargo binstall cargo-packager
cargo build --release
cargo packager --release --formats nsis,wix   # Windows; `deb,appimage` on Linux, `app,dmg` on macOS
```

Starting the release workflow manually (`workflow_dispatch`) builds and
uploads the packages as workflow artifacts without publishing a release.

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
- `packager/wix/main.wxs` — vendored WiX template (upstream's rejects arm64).



## Licensing

No license file is bundled yet; treat the source as all rights reserved by
its author until one is added.
