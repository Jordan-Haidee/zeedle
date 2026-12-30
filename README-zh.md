<p align="center"><img alt="Zeedle" width="80" src="gui/slint/ui/cover.svg"></p>

# Zeedle

[English](README.md)

Zeedle 是用 Rust 编写的桌面音乐播放器，支持本地 MP3、FLAC、WAV 和 Ogg 文件。六种界面可选，**默认启用 Slint**。

## 开始播放

从 [Releases](https://github.com/Jordan-Haidee/Zeedle/releases) 下载安装包，或从源码构建。在 Slint 中按 **F4** 选择音乐目录，按 **F1** 返回曲库，按**空格**播放或暂停。**F2** 打开搜索，**F3** 打开歌词。左右方向键可快退或快进 15 秒，在歌词页则跳转到上一行或下一行同步歌词。

## 从源码运行

通过 rustup 安装 Rust。[工具链文件](rust-toolchain.toml) 指定了 nightly 编译器。Linux 系统依赖见 [CI 配置](.github/workflows/ci.yml)。在仓库根目录执行下列任一命令。

```sh
cargo run
cargo run --no-default-features --features cpui --bin zeedle-cpui
cargo run --no-default-features --features gpui --bin zeedle-gpui
cargo run --no-default-features --features qt --bin zeedle-qt
cargo run --no-default-features --features rune --bin zeedle-rune
cargo run --no-default-features --features nsh --bin zeedle-nsh
```

Cargo 的 feature 可以叠加。使用 `--no-default-features` 关闭默认的 Slint，再用 `--bin` 选择可执行文件。

| 前端 | 构建说明 | 发布标签 |
| --- | --- | --- |
| [Slint](gui/slint/) | 内置多语言翻译 | [vX.Y.Z](.github/workflows/release.yml) |
| [CPUI](gui/cpui/README.md) | 包含渲染测试 | [cpui-vX.Y.Z](.github/workflows/cpui-release.yml) |
| [GPUI](gui/gpui/README.md) | 界面测试需启用 `offscreen` | [gpui-vX.Y.Z](.github/workflows/gpui-release.yml) |
| [Qt](gui/qt/README.md) | 需要 Qt SDK 和 qmake | [qt-vX.Y.Z](.github/workflows/qt-release.yml) |
| [Rune](gui/rune/README.md) | 使用固定版本的 Git 依赖 | 本地构建 |
| [NSH](gui/nsh/README.zh-CN.md) | 从源码目录执行 `nsh run`，需要 NSH CLI 和 Bun | [nsh-vX.Y.Z](.github/workflows/nsh-release.yml) |

## 共享配置

[核心模块](core/src/) 管理 Rodio 播放线程、实时 FFT 分析、日志和 TOML 配置。六个前端共用配置文件 `~/.config/zeedle/config.toml` 和日志 `~/.zeedle.log`，默认音乐目录为 `~/Music`。测试时可将 `ZEEDLE_CONFIG_PATH` 指向单独的文件，避免改动日常配置。

## 测试

工作区覆盖根包、核心和 Slint。其余五个前端各自保留独立清单和锁文件。下列 Rune 命令包含需要音频输出设备的播放测试。

```sh
cargo test --locked --workspace
cargo test --locked --manifest-path gui/cpui/Cargo.toml
cargo test --locked --manifest-path gui/gpui/Cargo.toml --features offscreen
cargo test --locked --manifest-path gui/qt/Cargo.toml
cargo test --locked --manifest-path gui/rune/Cargo.toml -- --include-ignored
cargo test --locked --manifest-path gui/nsh/Cargo.toml
```

NSH 界面测试需要先在 `gui/nsh` 内执行 `nsh check`，再按 [Windows 测试指南](gui/nsh/README.md#supported-platforms-and-portable-builds) 运行。

## 打包 Slint

运行 `cargo build --release` 构建可执行文件。制作安装包时，请先安装 cargo-packager，再从仓库根目录执行对应平台的脚本。输出目录为 `target/release/`。

| 平台 | 脚本 |
| --- | --- |
| Windows | `./packager/pack-nsis.ps1` · `./packager/pack-msi.ps1` |
| macOS | `./packager/pack-dmg.sh` |
| Linux | `./packager/pack-deb.sh` · `./packager/pack-appimage.sh` |

## Slint 截图

### 曲库

![曲库](assets/p1-zh.png)

### 歌词

![歌词](assets/p2-zh.png)

### 设置

![设置](assets/p3-zh.png)

### 搜索

![搜索](assets/p4-zh.png)

### 元数据编辑

![元数据编辑](assets/p5-zh.png)
