<p align="center">
  <img src="../assets/cover.svg" alt="Zeedle 标志" width="88">
</p>

<h1 align="center">Zeedle</h1>

<p align="center">
  <strong>使用 <a href="https://nsh.dev">Native Shell（NSH）</a>移植的本地音乐播放器。</strong><br>
  音乐即刻播放，设计简洁纯粹。
</p>

<p align="center">
  使用 <a href="https://nsh.dev">Native Shell</a>、Rust 和 Rodio 构建
</p>

<p align="center"><a href="README.md">English</a></p>

---

<p align="center">
  <img src="../../../assets/gui-nsh.png" alt="Zeedle NSH 正在播放 Love Story（00:15），频谱为该进度真实频谱" width="900">
</p>

Zeedle 是一款轻量级桌面音乐播放器，专注于本地音乐库。本项目使用 TSX 界面和 Rust 音频、元数据后端，将 [原版 Zeedle](https://github.com/Jordan-Haidee/zeedle) 移植到 [Native Shell](https://nsh.dev)。

[返回项目首页](../../../README-zh.md) · 以下命令在 `crates/gui/nsh/` 中运行。播放、配置和日志由[共享核心](../../core/src/)提供。

## 功能

- 浏览和搜索本地 MP3、FLAC、WAV 与 OGG 文件。
- 显示内嵌歌词或同目录的 LRC 歌词，并可点击歌词行跳转播放位置。
- 播放音乐时查看实时频谱。
- 通过系统媒体控件查看歌名、艺人和专辑，控制播放、暂停和停止。
- 在曲库中编辑歌曲信息、专辑封面和歌词。
- 选择顺序、单曲循环或随机播放，并使用键盘快捷键控制播放和切歌。顺序播放会按当前曲库排序循环；单曲循环模式下按“下一首”会重播当前歌曲；随机播放会避免连续选中同一首，并可通过上一首/下一首沿随机播放历史前后切换。
- 关闭窗口后让 Zeedle 继续在系统托盘运行；可以从托盘重新显示窗口、重新扫描曲库或退出程序。
- 支持英语、中文、西班牙语、法语、德语和俄语，并可跟随系统主题。

## 开发环境

Zeedle 使用 NSH 0.12.0 和 Rust 构建原生音频后端。Bun 用于运行 TypeScript 格式化、静态检查和辅助脚本。请为你的平台安装以下工具，然后克隆仓库。

### Windows

使用 Windows 10 版本 1809 或更新版本，并安装：

1. [Git for Windows](https://git-scm.com/download/win)。
2. [通过 rustup 安装 Rust](https://www.rust-lang.org/tools/install)。安装时选择 MSVC 工具链，并按提示安装 Visual Studio C++ Build Tools 和 Windows SDK。本仓库的 `rust-toolchain.toml` 固定了 `.cargo/config.toml` 所需的 nightly 工具链，rustup 会在首次构建时安装它：

   ```powershell
   rustup toolchain install nightly-2026-12-08
   ```

3. [NSH CLI](https://nsh.dev/docs/installation/)，使用本仓库 CI 固定的版本：

   ```powershell
   $env:NSH_VERSION = 'v0.12.0'
   irm https://nsh.dev/install.ps1 | iex
   ```

   重新打开终端以载入更新后的 `PATH`。按照 NSH 的 [Windows 前置条件](https://nsh.dev/docs/installation/)安装 LLVM；如果 LLVM 不在 `C:\Program Files\LLVM`，请将 `LIBCLANG_PATH` 设置为其 `bin` 目录。
4. [Bun](https://bun.com/docs/installation)：

   ```powershell
   irm https://bun.sh/install.ps1 | iex
   ```

### macOS 和 Linux

安装 Git、通过 [rustup](https://www.rust-lang.org/tools/install) 安装 Rust（`rust-toolchain.toml` 固定的 nightly），以及 [Bun](https://bun.com/docs/installation)。然后通过官方安装脚本安装本仓库所用的 NSH 版本：

```sh
export NSH_VERSION=v0.12.0
curl -fsSL https://nsh.dev/install.sh | sh
```

平台依赖请参阅 [NSH 安装指南](https://nsh.dev/docs/installation/)。macOS 开发需要 Xcode Command Line Tools。在 Ubuntu 24.04 上构建本项目还需要 GTK 4、WebKitGTK 6、GStreamer，以及 [CI workflow](../../.github/workflows/nsh-cross-platform.yml) 中列出的开发包。

### 克隆和配置

在 PowerShell 或其他平台的终端中运行：

```sh
git clone https://github.com/Jordan-Haidee/Zeedle.git
cd Zeedle/crates/gui/nsh
git config core.hooksPath .githooks
```

Git hook 会在每次提交前用 Bun 内置工具检查暂存的 TS/TSX 文件格式和静态检查，然后运行 `nsh check` 和 TypeScript 类型检查。每个克隆仓库只需配置一次。Bun 1.5 的格式化、静态检查和类型检查工具都不需要 Node.js。

检查已安装的工具和源码：

```sh
nsh --version # 应为 0.12.0
rustc --version
bun --version
nsh check -v
bun run fmt:check
bun run lint
bun run typecheck
```

## 构建和运行

在原生桌面窗口中运行应用：

```sh
nsh run
```

应用目录以 `App.tsx` 作为 TSX 界面入口。在 Windows 上可使用 `nsh run --window-size 900x510` 设置初始窗口大小。运行 UI 测试请使用 `nsh test App.test.tsx`；播放集成测试需要下方列出的本地音乐样例。

在 Windows 上通过 NSH test host 离屏截取界面：

```powershell
@'
await app.waitFor("id:screen-0");
await app.screenshot("target/dev-check.png");
'@ | nsh test App.tsx --target windows --headless
```

截图由 test host 捕获并保存到被忽略的 `target/` 目录。README 中的截图来自 0.8.5 安装版：Love Story 播放中（00:15），频谱为实时频谱；`tests/readme-screenshots.test.tsx` 仍通过 headless host 验证相同的页面。

运行 Tailwind language server 检查：

```sh
bun run scripts/check-tailwind-lsp.ts
```

播放集成测试会使用默认 Music 目录中的歌曲，包括 **一眼万年**、**万疆**、**Deadman** 和 **Love Story**。运行完整测试套件时，请确保这些歌曲及其歌词元数据可用；仓库不包含受版权保护的音频。

## 截图

所有截图均为同一音乐库的深色界面，播放 Love Story 至 00:15。

| 曲库 | 搜索 |
| --- | --- |
| <img src="../../../assets/gui-nsh.png" alt="Zeedle NSH 曲库页面正在播放 Love Story（00:15）" width="440"> | <img src="../../../assets/gui-nsh-search.png" alt="Zeedle NSH 搜索页面：Love Story" width="440"> |
| **歌词** | **设置** |
| <img src="../../../assets/gui-nsh-lyrics.png" alt="Zeedle NSH 歌词页面：Love Story" width="440"> | <img src="../../../assets/gui-nsh-settings.png" alt="Zeedle NSH 设置页面" width="440"> |
| **关于** | **元数据编辑** |
| <img src="../../../assets/gui-nsh-about.png" alt="Zeedle NSH 关于页面" width="440"> | <img src="../../../assets/gui-nsh-metadata-editor.png" alt="Zeedle NSH 歌曲元数据编辑页面：Love Story" width="440"> |

## 支持的平台和便携构建

从仓库根目录执行 `python packager/package.py nsh`。[统一打包流程](../../packager/README.md)将 NSH 原生宿主和 TSX 资源一起打包，支持 Windows x64、Linux x64 和 macOS ARM64。

在 `crates/gui/nsh` 下执行 Windows 测试。每个测试使用独立的临时配置，以免改动日常设置。原生模块测试直接运行，截图测试指定 Windows 宿主，图片写入 `target/`。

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

其他平台的渲染测试和 Windows 安装包启动检查如下。

```sh
nsh test tests/platform-render.test.tsx --target linux --headless
nsh test tests/platform-render.test.tsx --target macos --headless
pwsh -File scripts/check-windows-startup.ps1 -AppDirectory "<installed directory>"
```

平台渲染测试会从各原生桌面 host 截取曲库、设置和关于页面。CI 在三个平台上运行无窗口渲染测试。

## 项目结构

- `App.tsx` — TSX 界面和 `nsh run` 的默认入口。
- `src/lib.rs` 向 TSX 暴露 Rust 模块，并转换共享核心的播放状态。
- `ui/icons/` — Lucide SVG 界面图标。
- `theme.json` — 亮色和暗色主题 token。

共享后端的实现见 [core](../../core/src/)。
