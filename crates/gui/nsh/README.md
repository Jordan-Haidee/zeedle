<p align="center">
  <img src="../assets/cover.svg" alt="Zeedle logo" width="88">
</p>

<h1 align="center">Zeedle</h1>

<p align="center">
  <strong>A Native Shell (NSH) port of the <a href="https://github.com/Jordan-Haidee/zeedle">original Zeedle music player</a>.</strong><br>
  Music at the speed of a blink, designed for pure simplicity.
</p>

<p align="center">
  Built with <a href="https://nsh.dev">Native Shell</a>, Rust and Rodio
</p>

<p align="center"><a href="README.zh-CN.md">简体中文</a></p>

---

<p align="center">
  <img src="../../../assets/gui-nsh.png" alt="Zeedle NSH playing Love Story at 00:15 with the live spectrum" width="900">
</p>

Zeedle is a lightweight desktop music player focused on your local library. This project brings the original Zeedle experience to [Native Shell](https://nsh.dev), with a TSX interface and a Rust audio and metadata backend.

[Zeedle](../../../README.md) · Run frontend commands in `crates/gui/nsh/`. Playback, settings and logging live in [the shared core](../../core/src/).

## Features

- Browse and search local MP3, FLAC, WAV and OGG files.
- Follow embedded lyrics or adjacent LRC files, and seek by clicking a lyric line.
- View a live audio spectrum while music plays.
- Play, pause or stop from system media controls and see the current title, artist and album.
- Edit song metadata, album art and lyrics from the library.
- Choose playback order, repeat or shuffle, and use keyboard shortcuts for playback and navigation. Order follows the sorted library and wraps at either end; Repeat keeps the current track on Next; Shuffle avoids immediately picking the current track and lets Previous/Next retrace shuffle history.
- Close the window to keep Zeedle running in the system tray; show it again, rescan or exit from the tray menu.
- Switch between English, Chinese, Spanish, French, German and Russian, and follow the system theme.

## Development setup

Zeedle uses NSH 0.12.0 and Rust for its native audio backend. Bun runs the TypeScript formatter, linter and helper scripts. Install the tools below for your platform, then clone this repository.

### Windows

Use Windows 10 version 1809 or later. Install:

1. [Git for Windows](https://git-scm.com/download/win).
2. [Rust through rustup](https://www.rust-lang.org/tools/install). In the installer, choose the MSVC toolchain and install the Visual Studio C++ Build Tools with the Windows SDK when prompted. The repository's `rust-toolchain.toml` pins the nightly `.cargo/config.toml` builds with, and rustup installs it on the first build:

   ```powershell
   rustup toolchain install nightly-2026-12-08
   ```

3. The [NSH CLI](https://nsh.dev/docs/installation/), pinned to the version used by this repository's CI:

   ```powershell
   $env:NSH_VERSION = 'v0.12.0'
   irm https://nsh.dev/install.ps1 | iex
   ```

   Open a new terminal after installation so the updated `PATH` is picked up. Install LLVM for `libclang` as described in NSH's [Windows prerequisites](https://nsh.dev/docs/installation/); if LLVM is outside `C:\Program Files\LLVM`, set `LIBCLANG_PATH` to its `bin` directory.
4. [Bun](https://bun.com/docs/installation):

   ```powershell
   irm https://bun.sh/install.ps1 | iex
   ```

### macOS and Linux

Install Git, Rust via [rustup](https://www.rust-lang.org/tools/install) (the pinned nightly of `rust-toolchain.toml`), and [Bun](https://bun.com/docs/installation). Install the repository's NSH version with the official installer:

```sh
export NSH_VERSION=v0.12.0
curl -fsSL https://nsh.dev/install.sh | sh
```

For platform requirements, see the [NSH installation guide](https://nsh.dev/docs/installation/). macOS development requires Xcode Command Line Tools. On Ubuntu 24.04, this project's Linux build needs GTK 4, WebKitGTK 6, GStreamer and the development packages listed in [the CI workflow](../../.github/workflows/nsh-cross-platform.yml).

### Clone and configure

From PowerShell, or the terminal for your platform:

```sh
git clone https://github.com/Jordan-Haidee/Zeedle.git
cd Zeedle/crates/gui/nsh
git config core.hooksPath .githooks
```

The Git hook checks staged TS/TSX formatting and lint with Bun's built-in tools, then runs `nsh check` and the TypeScript type check before each commit. Configure the hook once for each clone. Bun 1.5's formatter, linter and type checker need no Node.js.

Check the installed tools and source:

```sh
nsh --version # expected: 0.12.0
rustc --version
bun --version
nsh check -v
bun run fmt:check
bun run lint
bun run typecheck
```

## Build and run

After setup, run the app in its native desktop window:

```sh
nsh run
```

The app directory starts the TSX interface in `App.tsx`. On Windows, use `nsh run --window-size 900x510` to set the initial window size. To run the UI tests, use `nsh test App.test.tsx`; playback tests need the local music fixtures listed below.

For an offscreen GUI screenshot on Windows, run the app entry through NSH's test host:

```powershell
@'
await app.waitFor("id:screen-0");
await app.screenshot("target/dev-check.png");
'@ | nsh test App.tsx --target windows --headless
```

This captures the app through the test host and saves the image under the ignored `target/` directory. The README screenshots are captures of the installed 0.8.5 build with Love Story playing at 00:15 and the live spectrum; `tests/readme-screenshots.test.tsx` still verifies the same pages through the headless host.

To run the Tailwind language-server check:

```sh
bun run scripts/check-tailwind-lsp.ts
```

Playback integration tests use songs from the default Music folder, including **一眼万年**, **万疆**, **Deadman** and **Love Story**. Keep those tracks and their lyric metadata available when running the full suite; no copyrighted audio is included in this repository.

## Screenshots

All captures show Love Story playing at 00:15 in the dark theme.

| Gallery | Search |
| --- | --- |
| <img src="../../../assets/gui-nsh.png" alt="Zeedle NSH gallery playing Love Story at 00:15" width="440"> | <img src="../../../assets/gui-nsh-search.png" alt="Zeedle NSH search page for Love Story" width="440"> |
| **Lyrics** | **Settings** |
| <img src="../../../assets/gui-nsh-lyrics.png" alt="Zeedle NSH lyrics page for Love Story" width="440"> | <img src="../../../assets/gui-nsh-settings.png" alt="Zeedle NSH settings page" width="440"> |
| **About** | **Metadata editor** |
| <img src="../../../assets/gui-nsh-about.png" alt="Zeedle NSH about page" width="440"> | <img src="../../../assets/gui-nsh-metadata-editor.png" alt="Zeedle NSH metadata editor for Love Story" width="440"> |

## Supported platforms and portable builds

Run `python packager/package.py nsh` from the repository root. The [shared workflow](../../packager/README.md) packages NSH’s native host and TSX bundle for Windows x64, Linux x64 and macOS arm64.

Run the Windows tests from `crates/gui/nsh` with the music fixtures above. Use a fresh config per test so screenshots start on the gallery with the default theme and leave your own settings untouched. The platform host writes screenshots under `target/`.

```powershell
$previous = $env:ZEEDLE_CONFIG_PATH
try {
    foreach ($file in "App.test.tsx", "tests/config-persistence.test.tsx", "ui/playback.test.ts", "tests/platform-render.test.tsx", "tests/windows-visual.test.tsx", "tests/readme-screenshots.test.tsx") {
        $env:ZEEDLE_CONFIG_PATH = Join-Path $PWD "target/test-$([guid]::NewGuid()).toml"
        if ($file -in "App.test.tsx", "tests/config-persistence.test.tsx", "ui/playback.test.ts") {
            nsh test $file
        } else {
            nsh test $file --target windows --headless
        }
        if ($LASTEXITCODE) { throw "Failed $file" }
    }
} finally {
    $env:ZEEDLE_CONFIG_PATH = $previous
}
```

Other native render checks and the packaged Windows startup probe:

```sh
nsh test tests/platform-render.test.tsx --target linux --headless
nsh test tests/platform-render.test.tsx --target macos --headless
pwsh -File scripts/check-windows-startup.ps1 -AppDirectory "<installed directory>"
```

The platform render test captures the library, settings and About screens from each native desktop host. CI runs the headless render test on all three platforms.

## Project structure

- `App.tsx` — TSX interface and the default entry for `nsh run`.
- `src/lib.rs` exposes Rust modules to TSX and adapts playback state from the shared core.
- `ui/icons/` — Lucide SVG interface icons.
- `theme.json` — light and dark theme tokens.

See [core](../../core/src/) for the shared playback backend.
