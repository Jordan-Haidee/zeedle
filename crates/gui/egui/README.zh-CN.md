<p align="center">
  <img src="../assets/cover.svg" alt="Zeedle 标志" width="88">
</p>

<h1 align="center">Zeedle</h1>

<p align="center">
  <strong>使用 <a href="https://github.com/emilk/egui">egui</a> 移植的 <a href="https://github.com/Jordan-Haidee/zeedle">原版 Zeedle 音乐播放器</a>。</strong><br>
  音乐即刻播放，设计简洁纯粹。
</p>

<p align="center">
  使用 <a href="https://github.com/emilk/egui">egui</a>、Rust 和 Rodio 构建
</p>

<p align="center"><a href="README.md">English</a></p>

---

<p align="center">
  <img src="../../../assets/gui-egui.png" alt="Zeedle egui 正在播放 Love Story（00:15），频谱取自同进度 NSH 截图实测值" width="900">
</p>

Zeedle 是一款轻量级桌面音乐播放器，专注于本地音乐库。本前端使用 [egui](https://github.com/emilk/egui)（eframe + glow 渲染器）将原版 Zeedle 体验移植过来，并与 [NSH 前端](../nsh/)像素级对齐：相同的 900×510 居中窗口、无边框标题栏、侧栏、各页面、播放面板、主题令牌、Lucide 图标与翻译。

[返回项目首页](../../../README-zh.md) · 以下命令在 `crates/gui/egui/` 中运行。播放、配置和日志由[共享核心](../../core/src/)提供。

## 功能

- 浏览和搜索本地 MP3、FLAC、WAV 与 OGG 文件。
- 显示内嵌歌词或同目录的 LRC 歌词，并可点击歌词行跳转播放位置；播放时歌词自动滚动，手动滚动后暂停跟随。
- 播放音乐时查看实时频谱。
- 在曲库中右键编辑歌曲信息、专辑封面和歌词，并可确认后删除歌曲。
- 选择顺序、单曲循环或随机播放，并使用键盘快捷键控制播放和切歌。顺序播放会按当前曲库排序循环；单曲循环模式下按“下一首”会重播当前歌曲；随机播放会避免连续选中同一首，并可通过上一首/下一首沿随机播放历史前后切换。
- 关闭窗口后让 Zeedle 继续在系统托盘运行；可以从托盘重新显示窗口、重新扫描曲库或退出程序。
- 支持英语、中文、西班牙语、法语、德语和俄语，并可跟随系统主题。
- 空闲时零重绘，播放时 80/160ms 节流，封面纹理单槽替换——设计上低 CPU 与内存占用。

## 开发环境

Zeedle egui 只需要 Rust：为你的平台安装 [rustup](https://www.rust-lang.org/tools/install)，然后克隆本仓库。仓库的 `rust-toolchain.toml` 已固定 nightly 工具链，rustup 会在首次构建时安装：

```sh
git clone https://github.com/Jordan-Haidee/Zeedle.git
cd Zeedle
rustc --version
```

## 构建与运行

在原生桌面窗口中运行应用（900×510、居中启动，最小 850×500）：

```sh
cargo run --manifest-path crates/gui/egui/Cargo.toml
```

或在仓库根目录通过 `egui` feature 运行：

```sh
cargo run --no-default-features --features egui --bin zeedle-egui
```

双击歌曲即可播放。右键可编辑标签或请求删除。双击当前歌曲或时间进入歌词页，点击歌词行跳转。悬停在喇叭上可调节音量。

| 按键 | 操作 |
| --- | --- |
| `Space` | 播放/暂停 |
| `←` / `→` | 快退/快进 15 秒（歌词页为上一行/下一行歌词） |
| `↑` / `↓` | 上一首 / 下一首 |
| `F1`–`F5` | 曲库、搜索、歌词、设置、关于 |

## 无头验证

所有渲染与交互测试均在 egui 官方 headless 模式下运行（`Context::run_pass` + 合成 `RawInput` 事件）：不创建窗口、不占用系统鼠标、不打开音频设备。帧由 egui 自身三角化后在 CPU 上栅格化，用于像素断言。

```sh
cargo check --locked --manifest-path crates/gui/egui/Cargo.toml
cargo test --locked --manifest-path crates/gui/egui/Cargo.toml
cargo clippy --locked --manifest-path crates/gui/egui/Cargo.toml --all-targets --all-features -- -D warnings
```

上方截图来自 0.8.5 安装版。headless 测试套件（含正在播放的歌曲、进度与频谱）仍会生成快照：

```sh
cargo test --locked --manifest-path crates/gui/egui/Cargo.toml --lib headless::readme_screenshot_shows_playing_progress_and_spectrum
```

快照保存在 `target/headless/<时间戳>/`。原生托盘行为与文件选择器不在 headless 验证范围内。

## 截图

所有截图均为同一音乐库的深色界面，播放 Love Story 至 00:15。

| 曲库 | 搜索 |
| --- | --- |
| <img src="../../../assets/gui-egui.png" alt="Zeedle egui 曲库页面正在播放 Love Story（00:15）" width="440"> | <img src="../../../assets/gui-egui-search.png" alt="Zeedle egui 搜索页面：Love Story" width="440"> |
| **歌词** | **设置** |
| <img src="../../../assets/gui-egui-lyrics.png" alt="Zeedle egui 歌词页面：Love Story" width="440"> | <img src="../../../assets/gui-egui-settings.png" alt="Zeedle egui 设置页面" width="440"> |
| **关于** | **元数据编辑** |
| <img src="../../../assets/gui-egui-about.png" alt="Zeedle egui 关于页面" width="440"> | <img src="../../../assets/gui-egui-metadata-editor.png" alt="Zeedle egui 歌曲元数据编辑页面：Love Story" width="440"> |

## 支持的平台与便携构建

在仓库根目录运行 `python packager/package.py egui`。[共享工作流](../../../packager/README.md)会构建发行二进制并将安装包写入 `target/dist/`。

## 项目结构

- `src/lib.rs` — 应用状态、播放逻辑、配置持久化与 eframe 入口；窗口通过 `NativeOptions`（`centered: true`）居中启动。
- `src/ui.rs` — 按 NSH 对齐绘制的界面（标题栏、侧栏、各页面、播放面板、对话框）。
- `src/theme.rs` — NSH 的 `theme.json` 令牌、平台字体与 egui 样式。
- `src/media.rs` — 内嵌封面、标签读取与 NSH 的 LRC 解析器。
- `src/playback.rs` — 下一首/上一首选择、歌词索引与跳转目标（移植自 NSH）。
- `src/editor.rs` — 元数据编辑/删除对话框及其工作线程。
- `src/tray.rs` — 系统托盘图标与菜单。
- `src/icons.rs` — Lucide SVG 一次性光栅化并按状态着色。
- `src/headless.rs` — headless 交互测试与截图用的 CPU 光栅化器。

播放后端见[共享核心](../../core/src/)。
