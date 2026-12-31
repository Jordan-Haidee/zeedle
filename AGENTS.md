# AGENTS

Instructions for AI coding agents working in this repository.

## Quick Start
- Dev run (with console): `cargo run`
- Release build (no console): `cargo build --release`
- Tests: `cargo test --workspace`
- fmt (requires nightly): `cargo +nightly fmt --all`
- clippy: `cargo clippy --workspace --all-targets --all-features -- -D warnings`. Every crate also denies `clippy::all` + `clippy::pedantic` via `[lints.clippy]` in its own `Cargo.toml` (workspace-inherited for root members, duplicated for the standalone frontends), so plain `cargo clippy` is strict too. Run `cargo clippy --locked --manifest-path crates/gui/<name>/Cargo.toml --all-targets --all-features -- -D warnings` (GPUI: `--features offscreen`) for standalone frontends.
- Pre-commit hooks: `cargo +nightly fmt --all && cargo clippy --workspace --all-targets --all-features -- -D warnings`

## Distribution
- From the root run `python packager/package.py <gui>` for Inno Setup, DEB or DMG. See `packager/README.md`.
- Set the release version in `crates/gui/slint/Cargo.toml`, then run `python packager/package.py --sync-version`.
- Manual runs of `.github/workflows/release.yml` test installers without publishing. A matching version tag publishes the verified packages.

## Project Map
- The root package selects GUI features. Only Slint is enabled by default. Each frontend lives under `crates/gui/<name>`.
- `crates/core/src/audio.rs` owns Rodio playback and the worker thread. `crates/core/src/spectrum.rs` implements the live FFT.
- `crates/core/src/config.rs` owns the shared TOML schema. Frontend type aliases provide serializable mode and sort enums.
- `crates/core/src/logger.rs` initializes console and file logging.
- The root workspace includes `crates/core`, `crates/gui/assets` and Slint. CPUI, Iced, GPUI, Qt, Rune and NSH retain standalone manifests and lockfiles for packaging. All crates live under `crates/` (`crates/gui/<name>` for frontends).
- `crates/gui/assets` (`zeedle-assets`) is the single source for shared static resources: `cover.svg` (canonical logo; `cover.png`/`cover.ico`/`icon.icns`/`tray-icon.png` are derived from it) and `icons/*.svg` (Lucide, formerly NSH's copies). Rust frontends use its `COVER_*`/`icon_svg()` constants and `*_PATH` build-script paths; Slint and NSH reference the same files by relative path. Do not add per-frontend copies.
- Run `cargo test --locked --manifest-path crates/gui/<name>/Cargo.toml` for standalone frontends. Add `--features offscreen` for GPUI. Run `nsh check` from `crates/gui/nsh` before TypeScript tests.
- Slint paths below are relative to `crates/gui/slint/`. The app entry is `src/lib.rs`. Its generated bridge is in `src/slint_types.rs`, media helpers in `src/utils.rs`, and UI entry in `ui/app.slint`.

## Slint Architecture Rules
- UI → backend communication: `mpsc::channel<PlayerCommand>` [src/lib.rs](crates/gui/slint/src/lib.rs). Variants: `Play`, `Pause`, `ChangeProgress`, `PlayNext`, `PlayPrev`, `SwitchMode`, `RefreshSongList`, `SortSongList`, `SetLang`, `ChangeVolume`, `SetShowSpectrum`.
- Backend → UI updates: must use `slint::invoke_from_event_loop` — never block the UI path.
- Audio playback lives in the worker thread via `rodio::Player`.
- Spectrum: `TapSource` taps audio samples in the playback thread, sends chunks to a separate FFT worker thread via `mpsc::sync_channel`, results polled by a Slint `Timer`.
- Window is `no-frame: true` — custom `TitleBar` with native OS drag via `winit::window().drag_window()`, with manual `set_position()` fallback.
- 5-page navigation: 0=Gallery (song list), 1=Search, 2=Lyrics, 3=Settings, 4=About.
- Two-phase init: (1) `set_start_ui_state` restores UI from config, (2) `audio::play` restores the paused track.

## Hotkeys (defined in `ui/app.slint` FocusScope)
| Key | Action |
|-----|--------|
| `Space` | Play/pause toggle |
| `←` | Seek backward 15s; on lyrics page (page 2), snap to previous lyric line |
| `→` | Seek forward 15s; on lyrics page (page 2), snap to next lyric line |
| `↑` | Previous song |
| `↓` | Next song |
| `F1` | Gallery (song list, page 0) |
| `F2` | Search (page 1) |
| `F3` | Lyrics (page 2) |
| `F4` | Settings (page 3) |
| `F5` | About (page 4) |

## Theme
- Custom `Theme` global in [ui/theme.slint](crates/gui/slint/ui/theme.slint) with 11 fully opaque color tokens (panel, surface, text, accent, etc.).
- Light/dark controlled by `Theme.is-dark`, set via `set_light_theme()` alongside `Palette.color-scheme` for std widgets.
- `dark-light` crate polls system theme every 1s (timer); `dark_light::Mode::Light` checks if light.

## Conventions
- Logging: `env_logger` with level `Info` by default, writes to stdout + `~/.zeedle.log` (auto-trim at 10MB).
- Config: `~/.config/zeedle/config.toml` (serde TOML).
- Supported audio extensions: `mp3`, `flac`, `wav`, `ogg`.
- Metadata: `lofty` for reading tags + cover art; `pinyin` for Chinese sorting.
- Album cover: falls back to the shared `zeedle-assets` cover (`COVER_SVG`).
- Font: auto-selects per platform (Windows: `Microsoft YaHei UI`, Linux: `Noto Sans CJK SC`, macOS: `PingFang SC`).

## Pitfalls
- Slint pinned to `=1.19.1` in both `[dependencies]` and `[build-dependencies]` — keep versions aligned.
- Build-time: `build.rs` uses `slint_build::CompilerConfiguration` with style `fluent` and `with_bundled_translations("lang")`. UI/i18n changes may fail if translations inconsistent.
- Windows icon embedding via `winresource` in `build.rs` (Windows-only build dep).
- Debug builds have a visible console window; release builds use `#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]` (Windows only).
- `single-instance` prevents multiple instances — do not remove.
- Release profile: `lto=true`, `codegen-units=1`, `strip=true`, `panic="abort"`.
- Rust edition is `2024` — `cargo +nightly fmt --all` is required for formatting (`use_small_heuristics = "Off"`, `imports_granularity = "Crate"`, `group_imports = "StdExternalCrate"`).
- Slint types are auto-generated via `slint::include_modules!()` in `src/slint_types.rs`. Add `#[allow(unused_imports)]` as needed.

## Change Playbooks
- **Add a player command:** 1) Add variant to `PlayerCommand` enum, 2) Handle in `start_player_backend_thread` match, 3) Wire UI callback sender in `register_ui_callbacks`.
- **Add audio format:** Update glob in `src/utils.rs` line 62.
- **Add/edit UI text:** Update Slint files, then run the i18n-update workflow (skill at `.agents/skills/i18n-update/SKILL.md`).
- **Add Slint component:** Create file in `ui/`, import in `ui/app.slint`, add slint_types export and Rust wiring.

## Existing Docs
- [README.md](README.md) — English overview
- [README-zh.md](README-zh.md) — Chinese overview
- Local skills live in the ignored `.agents/skills/` directory. Track external skill revisions in `skills-lock.json`.

# Iced Development Rules

- Target Iced 0.14.0 exclusively.
- Do not use APIs from Iced 0.15-dev.
- Use iced::application() for application initialization.
- Use Task instead of legacy Command.
- Follow Elm Architecture.
- Default to WGPU with a low-power adapter preference. Keep tiny-skia for CPU fallback and headless tests.
- Verify APIs against Iced 0.14.0 documentation.
- Run cargo check after every implementation.
- Never invent undocumented widget or renderer APIs.
- Run all Iced screenshot and interaction tests with the headless Iced simulator and tiny-skia. Never open a foreground window or drive the system mouse for these tests.
