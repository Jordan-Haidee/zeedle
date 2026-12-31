# Zeedle Iced

This frontend uses Iced 0.14.0 and tiny-skia. It shares the audio worker, music library, settings and icons with the other players. The translations come from the NSH catalog. The NSH and Iced metadata editors share the tag writer in [metadata.rs](../metadata.rs).

![Headless gallery with sample metadata and simulated spectrum](../../../assets/gui-iced.png)

Run from the repository root with `cargo run --no-default-features --features iced --bin zeedle-iced`.

Double-click a track to play it. Right-click to edit its tags or request deletion. Confirming deletion removes the audio file from disk. Double-click the current track or clock for lyrics. Hover over the speaker to adjust volume.

## Headless verification

```sh
cargo check --locked --manifest-path crates/gui/iced/Cargo.toml
cargo test --locked --manifest-path crates/gui/iced/Cargo.toml
cargo clippy --locked --manifest-path crates/gui/iced/Cargo.toml --all-targets --all-features -- -D warnings
```

The tests use `iced_test::Simulator` with synthetic input and a fixed library. They write PNG files to `crates/gui/iced/target/headless/<timestamp>/` and check gallery colors and positions. They do not open a desktop window, move the mouse, play audio or write player preferences. Native tray behavior and file pickers are outside the simulator.
