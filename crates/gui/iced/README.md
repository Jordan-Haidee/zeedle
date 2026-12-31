# Zeedle Iced

This frontend uses Iced 0.14.0 with tiny-skia for CPU rendering. It shares the audio worker, music library, settings and icons with the other players. The translations come from the NSH catalog. The NSH and Iced metadata editors share the tag writer in [metadata.rs](../metadata.rs).

![Headless gallery with sample metadata and simulated spectrum](../../../assets/gui-iced.png)

Run from the repository root with `cargo run --no-default-features --features iced --bin zeedle-iced`.

Double-click a track to play it. Right-click to edit its tags or request deletion. Confirming deletion removes the audio file from disk. Double-click the current track or clock for lyrics. Hover over the speaker to adjust volume.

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
