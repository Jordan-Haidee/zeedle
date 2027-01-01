<p align="center"><img alt="Zeedle" width="80" src="crates/gui/assets/cover.svg"></p>

# Zeedle

[English](README.md)

Zeedle 首先是一个极速的原生本地音乐播放器，支持 MP3、FLAC、WAV 和 Ogg 文件；其次，它也是对当前流行 Rust GUI 框架的一次不完全 benchmark：同一个播放器分别用 Slint、CPUI、Iced、GPUI、egui、Qt、Rune 和 NSH 实现。八个前端共享完全相同的核心后端——相同的音频解析（并行 Lofty 标签扫描）与 Rodio 播放（实时 FFT）、相同的日志后端和相同的 TOML 配置后端——因此 [BENCHMARKS.md](BENCHMARKS.md) 中测出的每一项差异都只来自 GUI 层。**默认启用 Slint。**

## 开始播放

从 [Releases](https://github.com/Jordan-Haidee/Zeedle/releases) 下载安装包，或从源码构建。在 Slint 中按 **F4** 选择音乐目录，按 **F1** 返回曲库，按**空格**播放或暂停。**F2** 打开搜索，**F3** 打开歌词。左右方向键可快退或快进 15 秒，在歌词页则跳转到上一行或下一行同步歌词。

## 从源码运行

通过 rustup 安装 Rust。[工具链文件](rust-toolchain.toml) 指定了 nightly 编译器。Linux 系统依赖见 [CI 配置](.github/workflows/ci.yml)。在仓库根目录执行下列任一命令。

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

Cargo 的 feature 可以叠加。使用 `--no-default-features` 关闭默认的 Slint，再用 `--bin` 选择可执行文件。

| 前端 | 构建说明 | 打包参数 |
| --- | --- | --- |
| [Slint](crates/gui/slint/README.md) | 内置多语言翻译 | `slint` |
| [CPUI](crates/gui/cpui/README.md) | 包含渲染测试 | `cpui` |
| [Iced 0.14.0](crates/gui/iced/README.md) | 实验性前端，tiny-skia CPU 渲染 | `iced` |
| [GPUI](crates/gui/gpui/README.md) | 界面测试需启用 `offscreen` | `gpui` |
| [Qt](crates/gui/qt/README.md) | 需要 Qt SDK 和 qmake | `qt` |
| [Rune](crates/gui/rune/README.md) | 使用固定版本的 Git 依赖 | `rune` |
| [NSH](crates/gui/nsh/README.zh-CN.md) | 从源码目录执行 `nsh run`，需要 NSH CLI 和 Bun | `nsh` |
| [egui](crates/gui/egui/README.zh-CN.md) | 实验性前端，与 NSH 像素对齐 | `egui` |

## 共享后端

八个前端使用 [核心模块](crates/core/src/) 中完全相同的三类后端，这正是 benchmark 公平的前提：

- **音频解析与播放**——[`library.rs`](crates/core/src/library.rs) 并行扫描目录并用 Lofty 读取标签，排序与搜索算法全前端共享；[`audio.rs`](crates/core/src/audio.rs) 与 [`spectrum.rs`](crates/core/src/spectrum.rs) 管理 Rodio 播放线程与实时 FFT 频谱。
- **日志后端**——[`logger.rs`](crates/core/src/logger.rs) 中同一套 `env_logger` 配置，所有前端都同时输出到控制台与 `~/.zeedle.log`。
- **配置后端**——[`config.rs`](crates/core/src/config.rs) 中同一套 TOML 结构，八个前端共用配置文件 `~/.config/zeedle/config.toml`，设置与播放进度可以互相延续。

默认音乐目录为 `~/Music`。测试时可将 `ZEEDLE_CONFIG_PATH` 指向单独的文件，避免改动日常配置。

## 测试

工作区覆盖根包、核心和 Slint。其余七个前端各自保留独立清单和锁文件。下列 Rune 命令包含需要音频输出设备的播放测试。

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

NSH 界面测试需要先在 `crates/gui/nsh` 内执行 `nsh check`，再按 [Windows 测试指南](crates/gui/nsh/README.md#supported-platforms-and-portable-builds) 运行。

## 统一打包

在仓库根目录使用 Python 3.11 或更高版本运行 `python packager/package.py slint`，将 `slint` 替换为上表中的打包参数，即可构建对应前端。安装包输出至 `target/dist/`。Windows 使用 Inno Setup，Linux 使用 DEB，macOS 使用 DMG。

八个前端共用 [Slint 版本号](crates/gui/slint/Cargo.toml)。更新该版本后，执行 `python packager/package.py --sync-version` 同步清单和锁文件。参见[打包指南](packager/README.md)和[安装验证工作流](.github/workflows/release.yml)。

## 截图

每个前端的 README 都展示相同的六个页面：曲库、搜索、歌词、设置、关于和元数据编辑页面。截图来自 0.8.5 构建，使用同一音乐库、深色主题，播放同一首歌曲（Love Story）并处于相同进度（00:15），频谱为该进度的真实频谱——只有 GUI 层不同。

- [Slint](crates/gui/slint/README.md)
- [CPUI](crates/gui/cpui/README.md)
- [GPUI](crates/gui/gpui/README.md)
- [Iced](crates/gui/iced/README.md)
- [Qt](crates/gui/qt/README.md)
- [Rune](crates/gui/rune/README.md)
- [egui](crates/gui/egui/README.md)
- [NSH](crates/gui/nsh/README.zh-CN.md)

## 发行说明与许可

查看 [0.8.5 发行说明](releases/0.8.5.md) 和[crate 的更新记录与许可说明](LICENSING.md)。Core 与八个前端的自有源码均采用 MIT 许可。包含 Slint 的完整应用按 GPLv3 分发。第三方组件保留各自的许可。
