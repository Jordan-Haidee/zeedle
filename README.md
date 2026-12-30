<p align="center">
  <picture align="center">
    <img alt="logo" width="80px" src="gui/slint/ui/cover.svg">
  </picture>
</p>
<p align="center"> 
    <b>Zeedle</b></br>
    Music at the speed of a blink, designed for pure simplicity</br>
    Built by <a href="https://github.com/RustAudio/rodio">Rodio</a> and <a href="https://slint.dev">Slint UI</a></br>
</p>

Enjoy your music in less than 0.5s:
- ⚡ Instant startup — your music begins the moment you click.
- 💾 Low memory usage — measured at approximately 10 MB on Windows 11.
- 🎶 Local focus — lightweight and distraction-free.
- ✨ Minimal Dark UI — nothing but your music, beautifully clear.
- 🦜 Multiple language support — English/Chinese/Spanish/French/German/Russian.
- ⌨️ Hotkey support — total freedom, no mouse needed.
- 🎵 Spectrum visualization — real-time audio spectrum display.
- 📃 Lyric seek — snap to previous/next/any lyric line.
- 🖊️ Song metadata editing — right-click a song to edit its metadata.

<a href="README-zh.md">中文介绍</a> can be seen here.

## GUI features and shared core

Slint runs by default. All six frontends live in `gui/` and share playback, spectrum analysis, logging and TOML settings in `core/`. Each native frontend has its own executable.

```sh
cargo run
cargo run --no-default-features --features cpui --bin zeedle-cpui
cargo run --no-default-features --features gpui --bin zeedle-gpui
cargo run --no-default-features --features qt --bin zeedle-qt
cargo run --no-default-features --features rune --bin zeedle-rune
cargo run --no-default-features --features nsh --bin zeedle-nsh
```

The NSH launcher requires [the NSH CLI and Bun](gui/nsh/README.md) and runs its TypeScript host from the source tree. Qt requires the Qt SDK. Run `cargo test --workspace` for the default packages and e.g. `cargo test --manifest-path gui/cpui/Cargo.toml` for individual frontends.

Release tag patterns are `v*` (Slint), `cpui-v*`, `gpui-v*`, `nsh-v*`, `qt-v*`.


## Installation

### Windows, macOS, and Linux

Download prebuilt releases for your platform:
- Windows: NSIS installer, MSI installer (x64 & ARM64)
- macOS: DMG
- Linux: deb, AppImage (amd64 & arm64)

### Build from source

It's expected to work well on main platforms that Slint and Rodio support, such as Windows, Linux and MacOS.

Tested in Windows 10/11:

```shell
./packager/pack-nsis.ps1
./packager/pack-msi.ps1
```

On macOS, build the DMG package with:

```shell
./packager/pack-dmg.sh
```

Tested in Ubuntu 22.04 LTS:

```shell
# deb package
./packager/pack-deb.sh

# or appimage package
./packager/pack-appimage.sh
```

On x64 and ARM64 Linux hosts, these scripts build packages for the current architecture.

The built installer packages can be found in `target/release`.

## Config
Select your music directory:
![settings](assets/p3.png)

## Enjoy
![p1](assets/p1.png)

Lyrics Display:

![p1](assets/p2.png)

Local search:

![p4](assets/p4.png)

## Edit metadata

![p5](assets/p5.png)


## Note
Zeedle is also an ideal starter project for anyone new to Rust GUI development.
It’s lightweight, practical, and simple enough to help beginners gain real hands-on experience while building something useful. 🤗🤗🤗

After typing it, you can get: 
- how to use Rodio playback library to play audios
- how to communicate between UI and backend threads
- how to add hotkey bindings in Slint UI
- how to support multiple languages in Slint UI
