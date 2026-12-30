<p align="center"><img alt="Zeedle" width="80" src="crates/gui/slint/ui/cover.svg"></p>

# Zeedle

[中文](README-zh.md)

Zeedle is a fast, native local music player for MP3, FLAC, WAV and Ogg files — and a hands-on, non-exhaustive benchmark of popular Rust GUI stacks, with the same player implemented in Slint, CPUI, GPUI, Qt, Rune and NSH. **Slint runs by default.** See the [measured startup, playback CPU/memory and rendering results](BENCHMARKS.md).

## Start playing

Download a package from [Releases](https://github.com/Jordan-Haidee/Zeedle/releases) or build from source. In Slint, press **F4** to choose your music folder, **F1** to browse tracks and **Space** to play or pause. **F2** opens search and **F3** shows lyrics. Left and Right seek 15 seconds or jump between timed lines on the lyrics page.

## Run from source

Install Rust with rustup. The [toolchain file](rust-toolchain.toml) selects the nightly compiler. See [Linux CI](.github/workflows/ci.yml) for system packages. Run one command from the repository root.

```sh
cargo run
cargo run --no-default-features --features cpui --bin zeedle-cpui
cargo run --no-default-features --features gpui --bin zeedle-gpui
cargo run --no-default-features --features qt --bin zeedle-qt
cargo run --no-default-features --features rune --bin zeedle-rune
cargo run --no-default-features --features nsh --bin zeedle-nsh
```

Cargo features are additive. Use `--no-default-features` to exclude Slint and `--bin` to select an executable.

| Frontend | Build notes | Packaging argument |
| --- | --- | --- |
| [Slint](crates/gui/slint/) | Bundled translations | `slint` |
| [CPUI](crates/gui/cpui/README.md) | Includes render tests | `cpui` |
| [GPUI](crates/gui/gpui/README.md) | Use `offscreen` for UI tests | `gpui` |
| [Qt](crates/gui/qt/README.md) | Requires Qt SDK and qmake | `qt` |
| [Rune](crates/gui/rune/README.md) | Pinned Git dependency | `rune` |
| [NSH](crates/gui/nsh/README.md) | Runs `nsh run` from source. Requires NSH CLI and Bun | `nsh` |

## Shared settings

[Core](crates/core/src/) owns Rodio playback, live FFT analysis, logging and TOML storage. Frontends share `~/.config/zeedle/config.toml` and `~/.zeedle.log`. The default library is `~/Music`. To isolate a test run, set `ZEEDLE_CONFIG_PATH` to a separate file before launching the player.

## Tests

The workspace covers the root package, core and Slint. The other five frontends have standalone manifests and lockfiles. The Rune command includes a test requiring an audio output device.

```sh
cargo test --locked --workspace
cargo test --locked --manifest-path crates/gui/cpui/Cargo.toml
cargo test --locked --manifest-path crates/gui/gpui/Cargo.toml --features offscreen
cargo test --locked --manifest-path crates/gui/qt/Cargo.toml
cargo test --locked --manifest-path crates/gui/rune/Cargo.toml -- --include-ignored
cargo test --locked --manifest-path crates/gui/nsh/Cargo.toml
```

For NSH UI tests, run `nsh check` in `crates/gui/nsh`, then follow the [Windows test guide](crates/gui/nsh/README.md#supported-platforms-and-portable-builds).

## Native packages

Run `python packager/package.py slint` from the repository root with Python 3.11 or later. Substitute any packaging argument from the table above. The installer appears in `target/dist/`. Windows uses Inno Setup, Linux uses DEB and macOS uses DMG.

All six GUIs share the [Slint version](crates/gui/slint/Cargo.toml). See the [packaging guide](packager/README.md) for dependencies, version updates and the [native build and installation workflow](.github/workflows/release.yml).

## Slint screenshots

### Library

![Library](assets/p1.png)

### Lyrics

![Lyrics](assets/p2.png)

### Settings

![Settings](assets/p3.png)

### Search

![Search](assets/p4.png)

### Metadata editor

![Metadata editor](assets/p5.png)

## Release notes and licensing

Read the [0.8.0 release notes](releases/0.8.0.md) and the [seven crate changelogs and license guide](LICENSING.md). Original code in core and all six frontend crates is available under MIT. The combined Slint application is distributed under GPLv3. Third-party components retain their own terms.
