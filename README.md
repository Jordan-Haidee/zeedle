<p align="center"><img alt="Zeedle" width="80" src="crates/gui/assets/cover.svg"></p>

# Zeedle

[中文](README-zh.md)

Zeedle is, first and foremost, a very fast native local music player for MP3, FLAC, WAV and Ogg files. It is also a hands-on, non-exhaustive benchmark of popular Rust GUI stacks: the same player implemented eight times — in Slint, CPUI, Iced, GPUI, egui, Qt, Rune and NSH. All eight frontends sit on completely identical shared backends in [Core](crates/core/src/) — the same audio parsing (parallel Lofty tag scanning) and Rodio playback with live FFT, the same logging, and the same TOML configuration — so every measured difference in [BENCHMARKS.md](BENCHMARKS.md) comes from the GUI layer alone. **Slint runs by default.**

## Start playing

Download a package from [Releases](https://github.com/Jordan-Haidee/Zeedle/releases) or build from source. In Slint, press **F4** to choose your music folder, **F1** to browse tracks and **Space** to play or pause. **F2** opens search and **F3** shows lyrics. Left and Right seek 15 seconds or jump between timed lines on the lyrics page.

## Run from source

Install Rust with rustup. The [toolchain file](rust-toolchain.toml) selects the nightly compiler. See [Linux CI](.github/workflows/ci.yml) for system packages. Run one command from the repository root.

```sh
cargo run
cargo run --no-default-features --features cpui --bin zeedle-cpui
cargo run --no-default-features --features iced --bin zeedle-iced
cargo run --no-default-features --features gpui --bin zeedle-gpui
cargo run --no-default-features --features qt --bin zeedle-qt
cargo run --no-default-features --features rune --bin zeedle-rune
cargo run --no-default-features --features nsh --bin zeedle-nsh
cargo run --no-default-features --features egui --bin zeedle-egui
```

Cargo features are additive. Use `--no-default-features` to exclude Slint and `--bin` to select an executable.

| Frontend | Build notes | Packaging argument |
| --- | --- | --- |
| [Slint](crates/gui/slint/README.md) | Bundled translations | `slint` |
| [CPUI](crates/gui/cpui/README.md) | Includes render tests | `cpui` |
| [Iced 0.14.0](crates/gui/iced/README.md) | Experimental, tiny-skia CPU rendering | `iced` |
| [GPUI](crates/gui/gpui/README.md) | Use `offscreen` for UI tests | `gpui` |
| [Qt](crates/gui/qt/README.md) | Requires Qt SDK and qmake | `qt` |
| [Rune](crates/gui/rune/README.md) | Pinned Git dependency | `rune` |
| [NSH](crates/gui/nsh/README.md) | Runs `nsh run` from source. Requires NSH CLI and Bun | `nsh` |
| [egui](crates/gui/egui/README.md) | Experimental, pixel-aligned with NSH | `egui` |

## Shared backends

Every frontend uses the same three backends from [Core](crates/core/src/), which is what makes the benchmark a fair comparison of GUI stacks:

- **Audio parsing and playback** — [`library.rs`](crates/core/src/library.rs) scans the folder and reads tags with Lofty in parallel, with the shared natural sort and ranked search; [`audio.rs`](crates/core/src/audio.rs) and [`spectrum.rs`](crates/core/src/spectrum.rs) own Rodio playback and the live FFT spectrum.
- **Logging** — one `env_logger` setup in [`logger.rs`](crates/core/src/logger.rs) writing to the console and `~/.zeedle.log`, identical for every frontend.
- **Configuration** — one TOML schema in [`config.rs`](crates/core/src/config.rs) at `~/.config/zeedle/config.toml`, shared by all eight frontends, so settings and playback state carry across them.

The default library is `~/Music`. To isolate a test run, set `ZEEDLE_CONFIG_PATH` to a separate file before launching the player.

## Tests

The workspace covers the root package, core and Slint. The other seven frontends have standalone manifests and lockfiles. The Rune command includes a test requiring an audio output device.

```sh
cargo test --locked --workspace
cargo test --locked --manifest-path crates/gui/cpui/Cargo.toml
cargo test --locked --manifest-path crates/gui/iced/Cargo.toml
cargo test --locked --manifest-path crates/gui/gpui/Cargo.toml --features offscreen
cargo test --locked --manifest-path crates/gui/qt/Cargo.toml
cargo test --locked --manifest-path crates/gui/rune/Cargo.toml -- --include-ignored
cargo test --locked --manifest-path crates/gui/nsh/Cargo.toml
cargo test --locked --manifest-path crates/gui/egui/Cargo.toml
```

For NSH UI tests, run `nsh check` in `crates/gui/nsh`, then follow the [Windows test guide](crates/gui/nsh/README.md#supported-platforms-and-portable-builds).

## Native packages

Run `python packager/package.py slint` from the repository root with Python 3.11 or later. Substitute any packaging argument from the table above. The installer appears in `target/dist/`. Windows uses Inno Setup, Linux uses DEB and macOS uses DMG.

All eight GUIs share the [Slint version](crates/gui/slint/Cargo.toml). See the [packaging guide](packager/README.md) for dependencies, version updates and the [native build and installation workflow](.github/workflows/release.yml).

## Screenshots

Every frontend README shows the same six pages — gallery, search, lyrics,
settings, about and the metadata editor — captured from the 0.8.5 builds
with the same library in the dark theme, playing the same track (Love
Story) at the same position (00:15), with the spectrum at that position — only
the GUI layer differs.

- [Slint](crates/gui/slint/README.md)
- [CPUI](crates/gui/cpui/README.md)
- [GPUI](crates/gui/gpui/README.md)
- [Iced](crates/gui/iced/README.md)
- [Qt](crates/gui/qt/README.md)
- [Rune](crates/gui/rune/README.md)
- [egui](crates/gui/egui/README.md)
- [NSH](crates/gui/nsh/README.md)

## Release notes and licensing

Read the [0.8.5 release notes](releases/0.8.5.md) and the [crate changelogs and license guide](LICENSING.md). Original code in core and all eight frontend crates is available under MIT. The combined Slint application is distributed under GPLv3. Third-party components retain their own terms.
