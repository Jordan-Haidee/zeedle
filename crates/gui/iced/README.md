<p align="center">
  <img src="../assets/cover.svg" alt="Zeedle logo" width="88">
</p>

<h1 align="center">Zeedle Iced</h1>

<p align="center">
  <strong>An <a href="https://iced.rs">Iced</a> port of the Zeedle local music player, rendered on tiny-skia.</strong><br>
  Music at the speed of a blink, designed for pure simplicity.
</p>

<p align="center">
  Built with <a href="https://iced.rs">Iced 0.14.0</a>, Rust and <a href="https://github.com/RustAudio/rodio">Rodio</a>
</p>

---

<p align="center">
  <img src="../../../assets/gui-iced.png" alt="Zeedle Iced playing Love Story at 00:15, spectrum computed from the recording at that position" width="900">
</p>

This frontend uses Iced 0.14.0 with tiny-skia for CPU rendering. It shares the audio worker, music library, settings and icons with the other players. The translations come from the NSH catalog. The NSH and Iced metadata editors share the tag writer in [metadata.rs](../../core/src/metadata.rs).

[Zeedle](../../../README.md) · Run frontend commands in `crates/gui/iced/` (or from the repository root with the manifest path). Playback, settings and logging live in [the shared core](../../core/src/).

## Features

- Browse and search local MP3, FLAC, WAV and OGG files.
- Follow embedded lyrics or adjacent LRC files, and seek by clicking a lyric line.
- View a live audio spectrum while music plays.
- Edit song metadata, album art and lyrics from the library (right-click a song), and delete songs with confirmation.
- Choose playback order and repeat or shuffle, and use keyboard shortcuts for playback and navigation.
- Close the window to keep Zeedle running in the system tray; show it again, rescan or exit from the tray menu.
- Switch between English, Chinese, Spanish, French, German and Russian, and follow the system theme.
- Persist library, playback, language, appearance, sidebar and tray settings in `~/.config/zeedle/config.toml`, shared with the other frontends.

## Keyboard shortcuts

While no text field is focused:

| Key | Action |
| --- | --- |
| `Space` | Play / pause |
| `←` / `→` | Seek −15s / +15s; on the lyrics page, snap to the previous / next lyric line |
| `↑` / `↓` | Previous / next track |
| `F1`…`F5` | Gallery / Search / Lyrics / Settings / About |

Double-click a track to play it. Right-click to edit its tags or request deletion. Confirming deletion removes the audio file from disk. Double-click the current track or clock for lyrics. Hover over the speaker to adjust volume.

## Build and run

From the repository root:

```sh
cargo run --no-default-features --features iced --bin zeedle-iced
```

Or through the standalone manifest:

```sh
cargo run --locked --manifest-path crates/gui/iced/Cargo.toml
```

The window opens at 900×510 (850×500 minimum), centered, on the configured
music folder (`~/Music` by default). Set `ZEEDLE_CONFIG_PATH` to a separate
file to isolate a test run from your own settings:

```sh
ZEEDLE_CONFIG_PATH=target/local/config.toml cargo run --locked --manifest-path crates/gui/iced/Cargo.toml
```

## Rendering

Both Cargo manifests pin [Ferroiced](https://github.com/FerroApps/ferroiced/commit/6e81dd64604bd052691a5fa5c58762e6c9d2773a)
for empty-glyph caching and partial redraws. Keep the five patch entries
at the same revision in both manifests. Mixing renderer and graphics
sources can produce incompatible traits. The public iced crate stays at 0.14.0.

The UI refreshes at the 80 ms audio analysis interval when showing the spectrum and at 160 ms for playback without it. Paused playback filters unchanged ticks before they reach the UI. Hiding the window in the tray suspends spectrum analysis while continuing to handle tray commands and track completion.

## Headless verification

```sh
cargo check --locked --manifest-path crates/gui/iced/Cargo.toml
cargo test --locked --manifest-path crates/gui/iced/Cargo.toml
cargo clippy --locked --manifest-path crates/gui/iced/Cargo.toml --all-targets --all-features -- -D warnings
```

The tests use `iced_test::Simulator` and `ICED_TEST_BACKEND=tiny-skia` from the repository Cargo configuration with synthetic input and a fixed library. They write PNG files to `crates/gui/iced/target/headless/<timestamp>/` and check gallery colors and positions. They do not open a desktop window, move the mouse, play audio or write player preferences. Native tray behavior and file pickers are outside the simulator.

The `pages` headless test captures the fixed-library gallery frame
(`page-0-tiny-skia.png` under `target/headless/<timestamp>/`): Love Story
selected at 00:15, playing, with the spectrum bars computed from the
recording at that position. The README screenshots are captures of the 0.8.5
builds at the same moment.

## Screenshots

All captures show Love Story playing at 00:15 in the dark theme.

| Gallery | Search |
| --- | --- |
| <img src="../../../assets/gui-iced.png" alt="Zeedle Iced gallery playing Love Story at 00:15" width="440"> | <img src="../../../assets/gui-iced-search.png" alt="Zeedle Iced search page for Love Story" width="440"> |
| **Lyrics** | **Settings** |
| <img src="../../../assets/gui-iced-lyrics.png" alt="Zeedle Iced lyrics page for Love Story" width="440"> | <img src="../../../assets/gui-iced-settings.png" alt="Zeedle Iced settings page" width="440"> |
| **About** | **Metadata editor** |
| <img src="../../../assets/gui-iced-about.png" alt="Zeedle Iced about page" width="440"> | <img src="../../../assets/gui-iced-metadata-editor.png" alt="Zeedle Iced metadata editor for Love Story" width="440"> |

## Releases and packaging

From the repository root, run `python packager/package.py iced` for the native
installer. See the [shared packaging guide](../../../packager/README.md).

## Project structure

- `src/lib.rs` — application state, playback logic, config persistence and the Iced entry; keyboard shortcuts live here.
- `src/ui.rs` — the painted interface (title bar, sidebar, pages, player panel, spectrum overlay, dialogs).
- `src/media.rs` — embedded artwork, tag reading and the LRC parser.
- `src/editor.rs` — metadata edit / delete dialogs and their worker threads.
- `src/tray.rs` — system-tray icon and menu.
- `src/headless.rs` — `iced_test::Simulator` interaction tests and the PNG snapshots used for the README screenshot.
- `src/main.rs` — the standalone binary entry.

## Licensing

The Iced frontend source is available under [MIT](LICENSE). See
[LICENSING.md](../../../LICENSING.md) for the full terms.
