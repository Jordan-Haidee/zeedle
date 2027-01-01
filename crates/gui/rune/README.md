# Zeedle Rune

基于 Rune 的桌面本地音乐播放器。使用 Rust 实现原 Zeedle NSH 的五个页面，通过共享核心处理音频、日志、频谱和配置。Rune 固定在 `9f5126a`。默认窗口为 900 × 510，最小为 850 × 500。

[返回项目首页](../../../README-zh.md) · 以下命令在 `crates/gui/rune/` 中运行。播放、配置和日志由[共享核心](../../core/src/)提供。

<p align="center">
  <img src="../../../assets/gui-rune.png" alt="Zeedle Rune 正在播放 Love Story（00:15），频谱为该进度真实频谱" width="900">
</p>

README 中的截图来自 0.8.5 安装版：同一音乐库的深色界面，播放 Love Story 至 00:15，频谱为该进度的真实频谱。

在仓库根目录执行 `python packager/package.py rune` 创建[安装包](../../packager/README.md)。

## 截图

所有截图均为同一音乐库的深色界面，播放 Love Story 至 00:15。

| 曲库 | 搜索 |
| --- | --- |
| <img src="../../../assets/gui-rune.png" alt="Zeedle Rune 曲库页面正在播放 Love Story（00:15）" width="440"> | <img src="../../../assets/gui-rune-search.png" alt="Zeedle Rune 搜索页面：Love Story" width="440"> |
| **歌词** | **设置** |
| <img src="../../../assets/gui-rune-lyrics.png" alt="Zeedle Rune 歌词页面：Love Story" width="440"> | <img src="../../../assets/gui-rune-settings.png" alt="Zeedle Rune 设置页面" width="440"> |
| **关于** | **元数据编辑** |
| <img src="../../../assets/gui-rune-about.png" alt="Zeedle Rune 关于页面" width="440"> | <img src="../../../assets/gui-rune-metadata-editor.png" alt="Zeedle Rune 歌曲元数据编辑页面：Love Story" width="440"> |

## 运行

项目使用原版 `rust-toolchain.toml` 和 `.cargo/config.toml`。在 Windows MSVC 环境下运行以下命令。

```powershell
cargo run --release --locked
```

默认读取用户音乐目录。点击左下方的设置图标可更换目录。**与 Zeedle NSH 共用** `~/.config/zeedle/config.toml` 和 `~/.zeedle.log`。两个版本同时运行时，后保存的配置会覆盖前一次保存。需要独立配置时，在启动前设置环境变量。

```powershell
$env:ZEEDLE_CONFIG_PATH = Join-Path $PWD "target/local/config.toml"
cargo run --locked
```

## 操作

- 双击歌曲播放，右键或长按打开标签编辑和删除菜单。确认删除会直接删除磁盘上的音频文件。
- 空格切换播放，↑ 和 ↓ 切换曲目，← 和 → 跳转 15 秒。在同步歌词页，左右键跳到相邻歌词。输入时停用这些快捷键。
- F1 至 F5 分别进入曲库、搜索、歌词、设置和关于。双击底栏曲目信息或时间进入歌词，再双击歌词页空白区域返回曲库。
- 拖动进度条预览时间，松开跳转。悬停音量图标显示纵向滑块。
- 随机播放支持沿历史前进和后退。开启单曲循环后，下一首重播当前歌曲。
- 关闭「跟随系统主题」后可用标题栏图标切换明暗主题。设置中可开启关闭到托盘。

## 验证

```powershell
cargo test --locked
cargo test --locked silent_playback -- --ignored
cargo build --locked
./scripts/offscreen.ps1
```

第二条命令需要可用的系统音频输出，测试用临时静音 WAV。界面测试使用 Rune Runtime，截图只走 Rune 离屏渲染。测试场景使用内存中的合成曲目信息，不扫描用户曲库。脚本会验证两种主题、最小窗口、双倍缩放、虚拟列表、对话框和输入回放，并将 PNG 和元素树写到 `target/offscreen`。

优化构建需要显式开启离屏工具才能运行截图脚本。

```powershell
cargo build --locked --release --features rune/tooling
./scripts/offscreen.ps1 -Profile release
```

图标许可见 [assets/icons/LICENSE](assets/icons/LICENSE)。
