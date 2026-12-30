<p align="center">
  <picture align="center">
    <img alt="logo" width="80px" src="gui/slint/ui/cover.svg">
  </picture>
</p>
<p align="center"> 
    <b>Zeedle</b></br>
    即刻的音乐体验，为纯粹的简约而设计</br>
    基于 <a href="https://github.com/RustAudio/rodio">Rodio</a> 和 <a href="https://slint.dev">Slint UI</a> 构建
</p>

在 0.5 秒内享受音乐：
- ⚡ 即刻启动 — 点开就能听。
- 💾 内存占用低 — Windows 11 实测约 10 MB。
- 🎶 本地专注 — 轻量、无干扰。
- ✨ 极简暗色界面 — 只留下音乐，清晰纯粹。
- 🦜 多语言 — 英语/汉语/西班牙语/法语/德语/俄语支持。
- ⌨️ 快捷键支持 — 随心所欲、无需鼠标。
- 🎵 频谱可视化 — 实时音频频谱显示。
- 📃 歌词跳转 — 一键跳转到上一句/下一句/任意一句歌词。
- 🖊️ 歌曲元信息编辑 — 右键歌曲条目即可编辑元数据。

## GUI 与共享核心

默认运行 Slint。六个前端都位于 `gui/`，共用 `core/` 中的播放线程、频谱分析、日志和 TOML 配置。可同时编译多个前端，每个原生前端有独立入口。

```sh
cargo run
cargo run --no-default-features --features cpui --bin zeedle-cpui
cargo run --no-default-features --features gpui --bin zeedle-gpui
cargo run --no-default-features --features qt --bin zeedle-qt
cargo run --no-default-features --features rune --bin zeedle-rune
cargo run --no-default-features --features nsh --bin zeedle-nsh
```

NSH 启动器需要 [NSH CLI 和 Bun](gui/nsh/README.md)，从源码目录运行 TypeScript 宿主。Qt 需要 Qt SDK。默认测试运行 `cargo test --workspace`，其他前端用各自的清单，例如 `cargo test --manifest-path gui/cpui/Cargo.toml`。

发布标签分别为 `v*` (Slint), `cpui-v*`, `gpui-v*`, `nsh-v*`, `qt-v*`.


## 安装

### Windows、macOS 和 Linux

下载对应平台的预编译发行版：
- Windows：NSIS 安装包、MSI 安装包（x64 与 ARM64）
- macOS：DMG
- Linux：deb、AppImage（amd64 与 arm64）

### 从源码构建

应当支持 Slint 和 Rodio 支持的主流平台，如 Windows、Linux 和 MacOS。

在 Windows 10/11 上测试通过：

```shell
./packager/pack-nsis.ps1
./packager/pack-msi.ps1
```

在 macOS 上构建 DMG 安装包：

```shell
./packager/pack-dmg.sh
```

在 Ubuntu 24.04 LTS 上测试通过：

```shell
# deb包
./packager/pack-deb.sh

# 或者appimage包
./packager/pack-appimage.sh
```

在 x64 或 ARM64 Linux 环境中运行时，会为当前架构生成对应安装包。

构建好的安装包可以在 `target/release` 目录中找到。

## 配置
选择你的音乐目录路径：
![p3](assets/p3-zh.png)

## 享受
![p1](assets/p1-zh.png)

歌词显示：

![p1](assets/p2-zh.png)

本地音乐库搜索：

![p4](assets/p4-zh.png)

## 元信息编辑

![p5](assets/p5-zh.png)


## 备注
Zeedle 也是 Rust GUI 初学者的理想入门项目。
它轻量、实用、足够简单，可以帮助初学者在做出有用东西的同时获得真实的上手体验。🤗🤗🤗

动手实践之后，可以学习到：
- 如何使用 Rodio 播放库来播放音频
- 如何在 UI 和后台线程之间通信
- 如何在 Slint UI 中添加快捷键绑定
- 如何在 Slint UI 中支持多语言
