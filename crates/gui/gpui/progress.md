# Zeedle GPUI 复刻进度

更新日期：2026-12-11

## 当前状态

GPUI 版本的五个页面、播放器、歌词、设置、元数据编辑和本地媒体后端均已接通，不再使用“假成功”占位。音频、扫描、日志和配置以 `../zeedle-nsh` 为源，共享同一份配置。

## 已完成

### 窗口与导航

- Rust 2024 / GPUI Kit 1.x（1.0.0）应用骨架，Windows Common Controls v6 manifest 由 GPUI Fast 后端提供。
- 已迁移 1.x 异步窗口 API：生产启动通过 `open_window` 返回的 `Task` 等待窗口就绪并使用 `.detach_and_log_err(cx)`，离屏与 UI 测试同样对 `open_window` 结果 `.await`。
- 嵌入多尺寸应用/tray 图标；窗口关闭按钮在关闭到托盘开启时隐藏窗口，否则走优雅退出。
- 900×510 默认窗口、850×500 最小尺寸、40px 隐藏标题栏、200/54px 侧栏。
- 浅色/深色语义主题、系统外观跟随、侧栏 200ms ease-out 展开/折叠。
- F1–F5 页面切换；文本输入编辑时抑制播放快捷键；搜索焦点交接。
- 启动时先同步扫描歌曲目录，扫描完成后才创建并显示窗口，避免空列表闪现。

### Gallery / Search

- 三列歌曲列表、排序、搜索评分与结果计数、双击播放、hover wash、右键/长按菜单。
- 三个表头文字与下方单元格严格左对齐；时长使用两位分钟格式。
- 空白列表、零结果、错误提示均使用真实状态。
- Gallery/Search 列表空白处与空状态点击会把焦点交还内容区，Space/方向键播放快捷键不会被搜索框继续吞掉。

### Lyrics

- 封面列宽为内容区 30%，封面尺寸遵循 `min(内容高度 × 0.4, 列宽 - 32)`；封面与 Artist/Title 元数据作为一个整体垂直居中。
- 歌词行点击 seek；活动行 20px 主色半粗体，其他行 17px；活动行按参考策略滚动跟随，手动滚动后短暂暂停自动跟随。
- 无歌词时封面列使用 100% 宽度并居中。
- 专辑封面、元数据块和歌词列均增加可测布局 ID，回归测试覆盖尺寸、水平居中和整体垂直居中。

### Player / Seek / Spectrum

- 72px 播放器、35% / 6%×5 / 25% / 10% 分区、双击元数据/时间进入 Lyrics。
- 进度轨道、进度填充与 20px 圆形 thumb 按 nsh 绘制；内部 GPUI Slider 仅负责命中与拖动，透明到不可见，避免拖动时出现额外 focus ring 或双重指示器。
- 拖动 seek 时在 thumb 上方显示 nsh 的 48px 时间气泡，气泡随 thumb 水平居中；离屏模式支持 `ZEEDLE_SEEK=1` 固定该状态复核。
- 频谱以内容区为基准绝对定位到左下右底边：高 60px，bars 容器宽 50%、水平居中、底边贴内容区底边；48 根 bars 使用主色 30% 透明度。
- 频谱层级与 nsh 对齐：Gallery 中位于播放器背景之上、播放器内容之下；歌词/搜索/关于页按 nsh 源码绘制在页面内容之上。Settings 为滚动内容额外预留 60px 频谱带，频谱保持可见且不会盖住语言分段按钮与下方卡片。
- 离屏像素测量与 nsh 参考图一致：折叠侧栏时 bars 的左右边界、中心与底边均对齐。
- 编辑器或删除确认打开时隐藏进度拖动层，避免覆盖层下方残留焦点/命中区域。
- 播放器控件尺度对齐 nsh `PlayerControls`：循环/随机为 20×20 无 hover 背景、18px 图标；上一首/播放/下一首为 36×36 控件、26px 图标，上一首/下一首 8px 圆角、播放 9px 圆角。
- 进度填充改为 3px 高，thumb 描边使用独立的 `track_thumb_border` token（浅 `#E8E8E8` / 深 `#3B3B3B`）；当前播放歌曲行背景改用 `accent`，对齐 nsh 的 hover wash。
- 进度/音量 thumb 改为「外圈染色圆 + 内圈主色圆」的双圆绘制，不再依赖 GPUI 的 3px/1px border 内侧切线；20px 与 10px 外径不变，顶部和底部边缘恢复完整圆弧。seek 时间气泡同步回 nsh 的 `left:-14px / top:-28px`，在无 border 偏移下仍与 thumb 水平居中。
- 新增 `player_controls_use_reference_icon_and_thumb_scale` 断言控件尺寸、进度轨道/填充/thumb 尺度。

### Settings / About / Metadata / Delete

- Settings 分组卡片、窗口目录选择、外观、语言、频谱与关闭到托盘开关；未支持的语言项给出诚实提示。
- 元数据编辑器 520×450、封面/歌词行 200px、96% 最大尺寸；所有文案本地化；标题输入自动获得焦点；Esc 取消。
- 删除确认对话框约 370px 宽；所有文案本地化；Esc 取消。
- 元数据、外置封面、外置 LRC、删除文件均调用真实后端。
- About 页面作者、版本、Github 链接与参考一致。
- 按钮与控件使用独立的实底、描边及 hover/pressed 色阶，不再依赖近乎透明的 `ghost` 或与面板同色的表面；语言分段按钮、Browse、编辑器 Cancel/Save、封面/LRC 选择与删除确认均有清晰层级。
- 二次加强按钮对比：浅色默认实底由 `#D9DCE2` 提升到 `#C6CBD3`，描边提升到 `#8E96A3`；深色实底由 `#3C3E43` 提升到 `#454952`，描边提升到 `#737883`；hover/active 同步拉开。Secondary 按钮不再回退到与面板几乎同色的 `raised`，Cancel、语言分段与普通操作均使用可见实底。
- 第三轮按钮对比度收口：浅色实底 `#C6CBD3 → #AAB3BF`，hover `#9DA8B6`、active `#8E9AAA`，描边 `#8E96A3 → #6F7885`；深色实底 `#454952 → #4E545F`，hover `#59606C`、active `#6F7784`，描边 `#737883 → #8A93A1`。Cancel 不再走描边比实底更浅的 Secondary 路径，统一使用强描边中性实底；Browse、语言分段、编辑器选择按钮与删除确认均与卡片/页面背景明显分离。
- 新增主题对比度单测：控件底色与面板/描边有可辨差异，secondary 解析到可见实底，默认按钮、主操作与 danger 实底前景达到 4.5:1。
- 离屏取样复核按钮层级：Browse 默认/悬停/按下为 `#C6CBD3` / `#B9BFC9` / `#ACB3BF`，Save 为 `#005FB8` / `#0A6CC8` / `#00529F`，均与 `#F5F5F6` 面板有清晰区分；语言分段选中项保持 nsh 的主色实底。
- Settings 语言分段支持左右方向键切换并同步移动焦点，Enter/Space 应用当前项；新增 `language_segments_respond_to_keyboard_arrows` 键盘回归测试。
- 配置加载后切换语言会走完整 `set_language` 路径，搜索框占位文字与导航文案同步更新；新增 `switching_language_updates_navigation_and_search_prompt` 测试。
- 超长文本回归：离屏 fixture 支持 `ZEEDLE_LONG=1`，超长中英混合歌名、Artist 与单行歌词在列表、播放器元数据与歌词页均单行截断；默认 900×510 与最小 850×500 下无横向溢出，行高保持稳定。
- 本轮四项修复：Gallery/Search 歌曲列表接入 `vertical_scrollbar`，滚动时显示与 nsh 一致的细滚动条；播放进度轨道与填充改为 `rounded_full`，左右端为平滑圆弧；音量 popup 在 hover 或拖动期间保持可见，内部 Slider 隐藏原生 indicator，仅保留参考尺寸的 10px 自绘滑块；标题栏主题按钮始终可用，点击时自动退出“跟随系统”并切换手动浅/深色。
- 按钮对比度回到参考项目 `theme.json`：浅色实底 `#E9E9E9`、hover `#E8E9EC`、active `#D6D6D6`，深色实底 `#2B2B2B`、hover `#323232`、active `#4A4A4D`；输入描边恢复 `#D0D0D0` / `#454545`，不再使用上一轮偏重的深色按钮。

### 后端复用

- **音频**：rodio 音频线程、播放/暂停/seek/音量、播放结束推进、上一首/下一首/顺序/单曲/随机导航。
- **频谱**：真实音频采样经 FFT 生成 48 根随播放变化的 bars。
- **扫描/标签**：lofty 扫描目录、读取时长/标题/艺术家/专辑/内嵌封面与歌词；支持外置 LRC 与侧车歌词。
- **日志**：与 nsh 同风格的 console + 文件日志、10 MiB 轮转。
- **配置**：读取/写入 `~/.config/zeedle/config.toml`，支持 `ZEEDLE_CONFIG_PATH`；字段与 nsh 配置 schema 对齐。
- **配置写盘时机**：运行中只更新内存快照；关闭到托盘不退出也不写盘，只有窗口关闭/托盘 Exit 触发 `on_app_quit` 后才合并共享配置文件并写盘。离屏模式不写盘。
- **系统托盘**：独立 Win32 消息线程承载托盘图标与原生菜单，支持点击恢复窗口、Rescan songs 和 Exit；菜单文案随语言切换，Explorer 重启后自动重新注册图标。
- **i18n**：英、简中、西、法、德、俄文案；托盘菜单使用当前语言。

- gpui-kit 1.1.0 升级与 gpui-fast 后端（2026-12-22）：依赖从 1.0.0 升到 1.1.0，依赖特性由 `gpui-pre` 切换为 `gpui-fast`（GPUI Fast 0.1.24）。1.1.0 发布说明声明对 1.0 代码无破坏性变更，本项目无需改 API 即可编译。采纳的新特性：`gpui_kit::prelude::*`（1.1.0 新增，将 derive 宏解析回 Kit）；为搜索框、编辑器输入框、播放进度/音量 Slider 与 Browse/封面/LRC/Cancel/Save/删除按钮补充 1.1.0 新增的 `accessibility_id`。Table/List/Tree 多选、TabBar 拖拽排序、底部 dock、韩语与 Editor undo group 等新特性与本应用当前界面无关，未强行引入。旧的窗口冻结 bug（gpui-fast-windows 0.1.23 VSync 丢失唤醒）在 0.1.24 中已由上游 #268 修复（`DEFERRED` 帧状态 + `discard`/`resume_deferred`）；运行 gpui-fast-windows 0.1.24 自带的 hide/show、minimize/restore、DWM cloak/uncloak 三项真实窗口回归测试全部通过，不再需要本地 vendored 补丁。随后删除 `vendor/gpui-platform-windows` 与 `[patch.crates-io]`（该补丁仅服务于可选的 `gpui-pre` 后端，gpui-fast 构建下不在依赖图中）。验证：`cargo test --features offscreen` 68 项通过、`cargo clippy --all-targets --features offscreen -- -D warnings` 与 `cargo fmt --check` 通过。

## 验证

- `cargo test --features offscreen`：54 项通过，新增播放器控件/图标/进度尺度、拖动后 thumb 位置/尺寸、seek 时间气泡对齐、Settings 频谱带边界、搜索空状态焦点、语言切换与语言分段键盘导航回归断言。
- `cargo clippy --all-targets --features offscreen -- -D warnings`：通过。
- `cargo fmt --check`：通过。
- `cargo build --features offscreen`：通过。
- 使用 GPUI Fast 无头离屏截图验证五页、编辑器、浅/深主题、默认/最小尺寸与折叠/展开侧栏；没有使用共享桌面截图。
- 按钮对比度截图：`target/buttons3-settings-{light,dark}.png`、`buttons3-editor-{light,dark}.png`、`buttons3-delete-{light,dark}.png`、`buttons3-gallery-{light,dark}.png`；此前版本保留在 `verify-buttons2-*`。
- 第三轮按钮对比截图：`target/buttons4-settings-{light,dark}.png`、`buttons4-editor-{light,dark}.png`、`buttons4-delete-light.png`、`buttons4-gallery-light.png`。
- 按钮状态与最小尺寸复核：`target/buttons4-browse-hover.png`（实底 `#9DA8B6`）、`buttons4-browse-press.png`、`buttons4-save-hover.png`（`#0A6CC8`）、`buttons4-save-press.png`（`#00529F`）、`buttons4-settings-min.png`（850×500 下语言分段完整可见）。
- 本轮按钮/设置/歌词复核：`target/audit-settings-{light,dark}.png`、`audit-editor-{light,dark}.png`、`audit-delete-light.png`、`audit-gallery-light.png`、`audit-gallery-min-light.png`、`audit-lyrics-light.png`。
- 超长文本截图：`target/long-p1-light.png`、`long-p2-light.png`、`long-p3-light.png`、`long-p1-min-light.png`。
- 控件对比度与频谱层级复核截图：`target/ux2-settings-{light,dark}.png`、`ux3-editor-{light,dark}.png`、`ux3-delete-{light,dark}.png`、`ux4-gallery-{light,dark}.png`。
- 最终五页与浮层复核截图：`target/final2-p1..p5-{light,dark}.png`、`final2-editor-{light,dark}.png`、`final2-delete-{light,dark}.png`；Settings 另复核最小尺寸 `ux6-settings-min-light.png`。
- 拖动 seek 状态截图：`target/seek-bubble-{light,dark}.png`。
- 播放器保真截图：`target/player-fidelity-{light,dark}.png`、`player-volume-hover-light.png`、`player-repeat-hover-light.png`。
- 与 nsh showcase 截图逐像素对照：播放按钮中心 562 vs 561px、歌词封面左缘 104 vs 104px、频谱 bars 宽度 497px（内容区 50% 居中）；展开侧栏图标/文字基线、最小尺寸 850×500 与 seek 气泡状态均已复核。
- 本轮按钮与状态截图：`target/audit2-settings-{light,dark}.png`、`audit2-settings-bottom-{light,dark}.png`、`audit2-editor-light.png`、`audit2-delete-light.png`、`audit2-gallery-{light,dark}.png`、`audit2-search-{dark,empty-light,empty-dark}.png`、`audit2-lyrics-{light,dark}.png`、`audit2-about-dark.png`、`audit2-expanded-light.png`、`audit2-{browse-hover,browse-press,save-hover,save-press}.png`、`audit2-{prev-hover,play-press}.png`、`audit2-gallery-min-light.png`、`audit2-lyrics-min-light.png`、`audit2-settings-bottom-min-light.png`、`audit2-seek-{light,dark}.png`。
- 托盘菜单真实点选验证：中文配置下原生菜单显示“显示窗口 / 重新扫描歌曲 / 退出”；依次选择三项后窗口恢复、触发重扫、进程退出且配置写回；关闭到托盘开启时 `WM_CLOSE` 隐藏窗口并保持进程存活。
- 原生窗口行为真实窗口验证：默认尺寸下窗口可见；`SW_MINIMIZE`/`SW_MAXIMIZE`/`SW_RESTORE` 后 `IsIconic`/`IsZoomed` 状态正确；发送 `WM_CLOSE` 后进程退出且配置在退出时写回。
- 托盘接线后离屏回归截图：`target/verify-tray-final-settings-light.png`、`verify-tray-final-gallery-light.png`，另有浅/深设置页 `verify-tray-settings-{light,dark}.png`。
- 离屏截图支持 `ZEEDLE_EDITOR=1` 打开元数据编辑器、`ZEEDLE_DELETE=1` 打开删除确认；两者均不启动音频或写配置。
- 离屏截图另支持 `ZEEDLE_LANG=de|ru|fr|es|zh`、`ZEEDLE_SETTINGS_BOTTOM=1`、`ZEEDLE_HOVER=<element-id>`、`ZEEDLE_PRESS=<element-id>`；运行中的配置只改内存，只有应用真正退出时才写共享配置。
- 本轮回归：`cargo test --features offscreen` 59 项通过，新增 Gallery 滚动/滚动条、标题栏主题切换、拖动期间播放状态不覆盖音量预览、全屏音量滑块与图标距离、滚动条默认常显断言；`cargo clippy --all-targets --features offscreen -- -D warnings` 与 `cargo fmt --check` 通过。
- 滚动条可见性修复：`#lyrics-list` 补挂 `vertical_scrollbar`（此前歌词页只有 `track_scroll`，从不渲染滚动条）；`theme::apply` 显式映射 `scrollbar`（透明轨道）、`scrollbar_thumb`（浅色 `#666` 50%、深色 `#C4C4C4` 55%）与 `scrollbar_thumb_hover`（68%/75%），三处列表共用同一 token。新增 Search、Lyrics 溢出滚动回归测试，`cargo test --features offscreen` 61 项通过。离屏证据：`target/verify-scroll-{gallery,search,lyrics}-{light,dark}.png`；主题切换 hover 与最小化/最大化/关闭一致（`verify-hover-theme-toggle.png` 对 `verify-hover-minimize.png`）。
- 本轮离屏截图：`target/verify-gallery-scrollbar-{light,dark}.png`（24 行列表、hover 行与常显滚动条层级）、`verify-gallery-scrollbar-initial-light.png`（未滚动时滚动条已显示）、`verify-volume-fullscreen-{light,dark}.png`（1920×1080 下音量滑块贴近图标）、`verify-titlebar-hover-light.png`（主题按钮与窗口控制一致的 hover 底）。离屏模式可用 `ZEEDLE_ROWS=24`、`ZEEDLE_GALLERY_SCROLL=1`、`ZEEDLE_HOVER=<id>`、`ZEEDLE_SIZE=fullscreen` 复现；滚动条默认 `Always`，仅在内容溢出时出现。
- 标题栏主题切换修复：按钮位于 `TitleBar` 的 `WindowControlArea::Drag` 命中区内，单独 `on_click` 会被 Windows 的 `HTCAPTION` / `start_window_move` 路径吞掉；现在在 left mouse-down 阶段 `stop_propagation()`，与应用窗口拖拽互斥，真实点击可正常切换并退出跟随系统。按钮宽度改为与相邻最小化/最大化/关闭一致的 34px，hover/active 复用同一 `secondary_hover` / `secondary_active` 与前景色。离屏复核截图：`target/verify-theme-toggle-hover-{light,dark}.png`。真实窗口通过 `WM_NCLBUTTONDOWN` / `WM_NCLBUTTONUP` 的 `HTCAPTION` 路径点击按钮后正常退出，退出时共享配置由 `light_ui = true` 写回为 `light_ui = false`，证明原生标题栏点击不再被拖拽区吞掉。
- 滚动条拖动消失修复：根因不是拖动逻辑，而是 `gpui-component` 的 `vertical_scrollbar()` 把滚动条作为**滚动容器自己的子元素**挂载；GPUI Fast 的 scroll layer 会按滚动偏移重绘容器的全部子元素，于是滚动条和缩略块随内容一起上移，偏移越大越被视口裁掉。现在 Gallery/Search/Lyrics 三处均改为「`relative` 容器 + 滚动的列表 + 绝对定位的 `Scrollbar` 兄弟覆盖层」（`.viewport_from_layout()`），滚动条固定钉在视口上、缩略块按 offset 移动。回归测试断言滚动条与列表同 bounds、路径不包含滚动容器、拖动缩略块能改变 offset、滚轮后 bounds 不变；`cargo test --features offscreen` 61 项、`cargo clippy --all-targets --features offscreen -- -D warnings`、`cargo fmt --check` 全部通过。离屏证据：`target/fix-static-{144,max}.png`、`fix-drag.png`、`v-scroll-gallery-{144,max,dark}.png`、`v-scroll-lyrics-{200,dark}.png`、`v-scroll-search.png`、`v-hover-row.png`；新增 `ZEEDLE_LYRICS_SCROLL=1` / `ZEEDLE_LYRICS_OFFSET=<px>` 离屏复现入口。
- 窗口冻结修复（2026-12-17）：缺失悬浮/交互更新不是本应用事件处理逻辑，而是 gpui-fast-windows 0.1.23 的 VSync worker 缺陷：窗口在隐藏、最小化或 DWM cloak 时请求的帧会留下永久的 pending `FrameRequest`，恢复可见后 `notify()`/`refresh()` 都合并到该 stale pending 上且不再唤醒 worker，导致窗口不再重绘。应用每 120ms 的播放轮询 `cx.notify()` 会稳定触发该问题。已在 `vendor/gpui-fast-windows` 打入上游合并修复 #268（`windows: Avoid lost VSync wakeup when a window is not presentable`，commit `6b5c9c0`），并通过 `[patch.crates-io]` 指向本地副本；恢复可见、最小化还原、DWM 取消 cloak 以及输入都会重新唤醒 worker。验证：补丁版 `fast::frame_schedule` 的 8 项非真实窗口单测通过；`cargo build`、`cargo test --features offscreen`、`cargo clippy --all-targets --features offscreen -- -D warnings`、`cargo fmt --check` 均通过（按用户要求未进行任何真实桌面前台操作）。
- 空闲 CPU 占用修复（2026-12-17）：120ms 播放轮询此前无论状态是否变化都调用 `sync_progress_slider` + `cx.notify()`，即使暂停/空闲也以约 8 FPS 重绘整个界面（debug 构建下约 15% CPU）。现在 `apply_playback` 仅在错误、时长、位置、暂停、音量或频谱实际变化时返回 `true` 才同步进度并通知重绘（与 nsh 参考的 `set_if_changed` 一致），`sync_progress_slider` 在值相同时也不再触发 Slider 通知；切歌结束推进仍在轮询中处理。新增 `identical_playback_polls_do_not_request_ui_updates` 回归测试；`cargo test --features offscreen` 62 项通过。
- 后端切换（2026-12-18）：以稳定性为主，暂切回 GPUI Kit 默认的 `gpui-pre` 官方后端（`features = ["gpui-pre", "component", "assets"]`，dev-dependency 同步），移除 `[patch.crates-io]` 与 `vendor/gpui-fast-windows`。gpui-fast 的 VSync 补丁保留在 commit `9a6d3ad`，需重启 gpui-fast 时从该提交恢复。切回后 `cargo test --features offscreen` 62 项通过，无代码改动。
- 音量滑块溢出修复（2026-12-18）：音量滑块缩略块构建链在 `.absolute()` 之后又调用了 `.relative()`，覆盖了绝对定位，使缩略块进入普通流并随 `bottom(relative(volume))` 偏移到播放控制面板上方（与轨道脱节，视觉上像滑块溢出面板）。删除音量与进度缩略块末尾多余的 `.relative()`，恢复绝对定位；新增 `volume_slider_stays_inside_the_player_controls` 断言轨道/缩略块/填充均位于 `volume-control` 内且缩略块随音量值定位。离屏截图 `target/verify-volume-pre-fix.png` 复核通过；`cargo test --features offscreen` 63 项通过。

- 滑块指示圆点居中修复（2026-12-18）：播放进度与音量缩略块此前在 20px/10px 父圆内用绝对定位（top/left 3px 或 1px）叠加固定像素的内圆；在 120% 等非整数 DPI 缩放下父子矩形各自栅格化，内圆偏移取整后出现 1 物理像素偏心。改为在铺满父圆的单个圆上使用 `border_3()`/`border_1()` 绘制外环、`bg(primary)` 作为内圆（与参考 `size-5 border-[3px]` / `size-2.5 border` 结构一致），并新增 `progress-thumb-indicator` 铺满父圆的回归断言；离屏截图复核环宽对称居中，`cargo test --features offscreen` 63 项通过。

- 标题栏关闭按钮悬浮铺满窗口边缘修复（2026-12-18）：应用根容器额外添加的 `border_1()` 会在 GPUI Kit 自带窗口边框内侧再缩进 1px，导致关闭按钮的红色悬浮背景在顶部和右侧无法贴到窗口边缘、出现灰色细缝。移除重复的根边框，交由 GPUI Kit 窗口边框统一负责外轮廓；新增 `title_bar_controls_fill_the_window_edge` 断言标题栏与关闭按钮贴齐视口顶边/右边。离屏 hover 截图复核红色背景已铺满顶边与右边，`cargo test --features offscreen` 64 项通过。

- gpui-pre 按需渲染优化（2026-12-18）：保持 `gpui-pre` 后端，不使用 `gpui-fast`；对 `gpui_platform_windows` 0.3.0 打 vendored 补丁：新增共享 `FrameWake` 条件变量，空闲时让 `VSyncProvider` 线程休眠，实现 `frame_waker` / `schedule_frame`，仅在 GPUI 真正请求重绘时等待 vsync、检测设备丢失并按需 `RedrawWindow`；停止/释放时唤醒线程。Release 隐藏/离屏空闲 20s CPU 0ms，私有工作集 20.9MB（隐藏）/ 26.9MB（离屏可见）。

- 应用侧资源占用优化（2026-12-18）：音频设备与 FFT/输出线程改为首次真正播放时才初始化（`audio::set_volume` / `set_spectrum_enabled` 仅记录原子期望值），播放线程只在 playing 时按 80ms 采样、暂停/空闲阻塞在命令通道；播放 UI 轮询仅在播放时启动、暂停自动退出；托盘命令由 `async-channel` 事件监听替代 100ms 轮询；Gallery/Search 列表改用 `uniform_list` 虚拟化，仅构建可见行（回归断言离屏行不实现）；新增 `ZEEDLE_HIDDEN=1` 供后台性能/渲染验证，不抢占前台。离屏可见播放 15s CPU 140.6ms（约 0.94% 单核），私有工作集 27.6MB，`PrintWindow` 复核界面与播放进度正常更新；相比优化前 release 约 1.25–2.5% 单核、私有工作集 39.3MB 明显下降。`cargo test --features offscreen` 64 项通过，`cargo clippy --all-targets --features offscreen -- -D warnings` 与 `cargo fmt --check` 通过。

- 侧边栏展开/收起图标横向抖动修复（2026-12-19）：收起宽度为 54px，减去侧栏左右 `px_1p5`（各 6px）后内容区仅 42px；而每个导航行/切换按钮的 `pl_3p5`（14px）+ 图标槽 `w_5`（20px）+ `pr_2p5`（10px）共 44px，溢出 2px。GPUI 的 `flex_shrink` 默认为 1（参考项目 Yoga 默认为 0），因此宽度过渡到收起末端时 20px 图标槽被压缩为 18px，图标中心从 30px 跳到 29px，展开时反向再跳一次，造成几个图标同步骤移。现在为侧栏切换按钮与所有导航项的图标槽添加 `flex_shrink_0()`，固定与参考一致的 20px 图标槽/30px 中心线，不改变 54px 侧栏宽度。新增 `sidebar_icons_stay_horizontally_centered_while_toggling` 回归测试：在收起/展开全过程每 20ms 采样，断言所有图标槽宽度保持 20px、中心 x 不漂移。离屏截图 `target/sidebar-{expanded,collapsed}-{light,dark}.png` 复核浅/深主题下图标位置一致；`cargo test --features offscreen` 65 项通过，`cargo clippy --all-targets --features offscreen -- -D warnings` 与 `cargo fmt --check` 通过。

- About 页更新为本项目信息（2026-12-19）：项目名改为 `Zeedle GPUI`，构建信息由 `Rodio 和 NSH` 改为 `Rodio 和 GPUI Kit`（链接 `https://gpui-kit.com`），GitHub 链接改为本项目仓库 `https://github.com/Jordan-Haidee/zeedle-gpui`；作者、版本与仓库地址改由 `Cargo.toml` 的 package metadata（`authors`、`version`、`repository`）提供，新增项目描述 `A GPUI Kit port of the Zeedle music player`。新增/更新回归测试 `about_page_links_to_this_project_and_gpui_kit`，断言旧 NSH 链接消失、GPUI Kit 与本项目仓库链接正确；离屏截图 `docs/screenshots/about.png` 及浅色/最小尺寸临时截图已复核 About 页面内容与链接文案。

- README 与项目截图（2026-12-19）：新增英文 `README.md`，说明本项目定位、功能、快捷键、构建/测试、离屏截图入口与项目结构；新增 `docs/screenshots/{gallery,search,lyrics,settings,about,metadata-editor}.png` 六张深色主题离屏页面截图，使用真实曲库中的 `Love Story - Taylor Swift`（与原 nsh 项目截图同一首歌，封面、歌词、1:09 / 03:56 播放状态与折叠侧栏一致），并将 `assets/logo.svg` 纳入资源。离屏截图新增 `ZEEDLE_LIBRARY=1` 真实曲库入口与 `ZEEDLE_POSITION=<seconds>` 位置覆盖；修复离屏 `from_config` 将预加载曲库赋值放在 `persist_config` 分支内导致真实曲库截图空白的问题，新增 `preloaded_library_restores_current_song_in_offscreen_capture` 回归测试；无交互截图时将指针移出窗口避免残留 hover。README 明确这是 GPUI Kit 移植版而非 NSH 项目；`cargo test --features offscreen` 66 项通过。

- README 截图窗口尺寸对齐 nsh（2026-12-19）：修复 vendored `gpui_platform_windows` 隐藏窗口延迟应用 `initial_placement` 的问题——此前离屏捕获沿用 `CW_USEDEFAULT` 默认窗口尺寸（约 1187×622 逻辑像素、1422×745 输出像素），现于 `show=false` 时以 `SW_HIDE` 立即 `SetWindowPlacement`，窗口按请求的 900×510 逻辑尺寸渲染，六张 README 截图输出尺寸与 nsh 项目一致为 1078×611。同步移除 Settings 滚动区额外预留的 60px 频谱带，使默认尺寸下 Appearance 卡片与语言分段完整可见，与 nsh 参考布局一致；回归测试更新为 `settings_scroll_matches_content_pane_bounds`，断言滚动区贴合内容区底边且六个语言按钮均在窗口内。`cargo test --features offscreen` 66 项通过，Clippy 与格式检查通过。

- 系统托盘跨平台化（2026-12-19）：移除 Windows 专用的手写 `Shell_NotifyIconW` 托盘线程，改用 `tray-icon` 0.28（`with_id("zeedle")`、菜单快捷键、本地化 `show/rescan/exit`、左键点击显示窗口、右键菜单）；Linux/BSD 启用 `ksni`（StatusNotifierItem）后端，避免 GTK/libappindicator 系统依赖。托盘图标 Windows 复用嵌入的 `icon.ico` 资源，macOS/Linux 解码新增的 64×64 `assets/tray-icon.png`。窗口显示/隐藏改为跨平台 `NativeWindow` 句柄：Windows 保持 `ShowWindowAsync`，macOS 通过 `NSView -> NSWindow` 的 `orderOut:` / `makeKeyAndOrderFront:` 实现，X11 通过 `xcb` 的 `MapWindow` / `UnmapWindow` 实现，Wayland/未知后端回退到最小化/激活窗口；托盘事件线程改为 `crossbeam-channel::select!` 统一转发到现有 `async-channel` 命令通道。新增托盘菜单 ID 映射与 PNG 图标解码回归测试，`cargo test --features offscreen` 68 项通过；Windows 隐藏启动实测日志出现 `system tray ready`，Clippy 与格式检查通过。

- GitHub Actions CI/CD（2026-12-19）：新增 `.github/workflows/ci.yml`（每次 push 在 Windows、Ubuntu 24.04、macOS 15 三平台安装固定 nightly 与系统依赖，运行格式检查、Clippy 和 `cargo test --locked --features offscreen`）与 `.github/workflows/release.yml`（push 新 tag 时校验 tag 与 `Cargo.toml` 版本一致，使用 `cargo-packager` 0.11.8 在原生 runner 生成 macOS `.app`/`.dmg`、Windows NSIS `.exe`/WiX `.msi`、Linux `.deb`/`.AppImage` 六种格式，macOS `.app` 额外打包为 `.app.zip`，校验六个资产后用 `gh` 发布 GitHub Release）。在 `Cargo.toml` 增加 `[package.metadata.packager]` 配置（Zeedle 产品名、图标、格式、NSIS 安装器图标与 Deb 依赖），`.gitignore` 忽略 `/dist`，README 增加 CI 与发布说明。本地 Windows 实测 `cargo packager --release --formats nsis,wix` 成功生成 `zeedle-gpui_0.1.0_x64-setup.exe` 与 `zeedle-gpui_0.1.0_x64_en-US.msi`；首次 GitHub CI 运行中 Windows 与 Linux 测试/格式/Clippy 均通过，macOS arm64 因 `.cargo/config.toml` 的 Cranelift dev 后端不支持 `gpui_platform_macos` 的 `ctor` `global_asm! sym` 操作数失败，CI 在 macOS 测试步骤通过 `--config 'profile.dev.codegen-backend="llvm"'` 改用 LLVM（不改动仓库构建配置）；修正后重跑 GitHub CI，Windows、Linux、macOS 三平台测试全部通过（Linux 还通过格式与 Clippy）。`cargo test --features offscreen` 68 项通过，Clippy 与格式检查通过。

## 环境限制（无代码待办）

- **多显示器/DPI**：当前环境只有单显示器 1920×1080、系统 DPI 115（125% 缩放）；最小化/最大化/恢复/关闭与托盘行为已通过真实窗口验证，但多显示器、跨屏窗口恢复无法在当前环境复核。参考项目本身也不持久化窗口位置。
- **长时回归**：长时间播放、损坏文件与真实音乐库仍需在持续使用中观察；离屏 fixture 已覆盖超长歌名/歌词、空状态、编辑器与删除确认。
- **无头限制**：无头截图不能验证托盘图标外观、原生菜单、文件对话框与真实音频设备切换。
- **视觉状态**：按钮 rest/hover/press、语言分段与最小尺寸已用离屏截图复核；键盘焦点链路由单测覆盖。

## 后续顺序

1. 在真实窗口上逐项核对焦点环、hover/press、DPI/多显示器与侧栏折叠动画。
2. 用真实音乐库做长时间播放、seek、损坏文件、超长文本和语言切换回归。
3. 按 Design Guides 完成无障碍清单，并保持 `fmt`、`clippy`、`test`、`build` 全绿。
