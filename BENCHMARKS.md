# Zeedle GUI benchmark (Windows)

## Iced 0.8.3 software renderer comparison

Two Windows x64 Release builds used the same Zeedle source with the idle
and tray optimizations. The baseline used the local glyph-cache patch from
177ac91. The candidate used [Ferroiced 6e81dd64](https://github.com/FerroApps/ferroiced/commit/6e81dd64604bd052691a5fa5c58762e6c9d2773a).
Both kept the top-level iced crate at 0.14.0 and used tiny-skia only.

| Build | Startup median (ms) | Startup runs (ms) | CPU runs (% of machine) | Mean CPU | Mean working set (MiB) |
| --- | ---: | --- | --- | ---: | ---: |
| Local patch | 129.6 | 125.0, 129.6, 139.6 | 1.708, 1.337, 1.952 | 1.666% | 34.31 |
| Ferroiced | 121.4 | 120.2, 124.9, 121.4 | 0.586, 0.488, 0.595 | 0.556% | 34.82 |

The harness used `--guis iced-tiny-skia` with separate build directories
and the same FLAC and settings described below. After one warm-up per
build, the three pairs alternated order, starting with the local patch.
All 480 audio checks passed at 1078 × 611 pixels. Mean process CPU fell
by 66.6% during gallery playback with spectrum enabled. This run did
not measure scrolling, frame times or GPU use.

## Iced 0.8.3 backend comparison

Both backends used the same installed Windows x64 `zeedle-iced-wgpu` build
from commit `740ddba`. The log identified Intel UHD Graphics with Vulkan
for WGPU. The install path was `F:\zeedle-iced`.

| Backend | Startup median (ms) | Startup runs (ms) | Mean CPU (% of machine) | Mean working set (MiB) |
| --- | ---: | --- | ---: | ---: |
| WGPU | 933.1 | 975.7, 903.7, 933.1 | 0.455 | 175.35 |
| tiny-skia | 121.3 | 122.1, 121.3, 120.5 | 1.529 | 35.91 |

Run on the i5-10300H with the same FLAC, playback settings and sampling
method described below. Each pair ran WGPU first. Warm-up launches took
1382.1 and 118.2 ms respectively and were excluded. All six trials used
1078 × 611 physical pixels at 115 DPI and passed 80/80 audio checks with
the same track and no child processes. The harness avoids requesting focus
for Iced and skips desktop captures. GPU memory, power and frame times were
not measured. The six other frontends below were measured on an older release.

To reproduce both rows, install the dual-backend `zeedle-iced-wgpu` package
from release 0.8.3. With a tiny-skia-only build, use `--guis iced-tiny-skia`.

```sh
python -B benchmarks/windows.py audios/爱情转移.flac --guis iced-wgpu iced-tiny-skia
```

## Original comparison (0.8.0)

Zeedle is a fast, native local music player built on a shared Rust core. It is
also a hands-on, non-exhaustive benchmark of current Rust GUI stacks: the same
player implemented six times — Slint, CPUI, GPUI, Qt, Rune and NSH. This page
records one local run of that benchmark. It is **not** a comprehensive ranking
of the frameworks; it is one machine, one track and one workload.

## Results

Installed 0.8.0 builds, 3 measured runs each after one warm-up launch:

| Frontend | Startup, median (ms) | Startup, all runs (ms) | CPU while playing, mean (% of whole machine) | Working set, mean (MiB) | Rendering |
| --- | ---: | --- | ---: | ---: | --- |
| Rune | 80.5 | 79.8, 80.5, 87.1 | 0.46 | 126.5 | Good |
| Slint | 85.4 | 83.7, 89.0, 85.4 | 0.65 | 38.2 | Good |
| CPUI | 140.8 | 140.8, 145.7, 136.1 | 0.43 | 33.0 | Good |
| GPUI | 291.0 | 300.2, 279.3, 291.0 | 0.59 | 77.6 | Good |
| Qt | 320.2 | 358.3, 320.2, 318.7 | 1.27 | 84.7 | Good |
| NSH | 321.5 | 321.5, 326.9, 320.2 | 0.75 | 78.3 | Good |

Warm-up (run 0, excluded): Slint 86.3 ms, CPUI 148.6 ms, GPUI 281.8 ms,
Qt 315.1 ms, Rune 99.0 ms, NSH 329.2 ms.

Reading the numbers:

- Rune and Slint show the first window fastest (about 80–85 ms).
- CPUI uses the least CPU and memory while playing (0.43 %, 33.0 MiB);
  Slint is next on memory (38.2 MiB). Qt uses the most CPU (1.27 %).
- Rune is the fastest to start but by far the heaviest while playing
  (126.5 MiB working set). Startup speed and steady-state footprint do not
  correlate here.

Rendering quality — above all text sharpness — is the primary comparison
here; startup, CPU and memory are secondary context. The rendering section
below grades sharpness first and treats layout details as secondary notes.

## Method

Reproduce with [`benchmarks/windows.py`](benchmarks/windows.py) on an
unlocked Windows desktop with no player already running:

```sh
python -B benchmarks/windows.py audios/<track>.flac --screens <dir>
```

- Machine: Intel Core i5-10300H (4 cores / 8 threads), 31.8 GiB RAM,
  Windows build 26300. Installed 0.8.0 packages under `F:\zeedle-<gui>\`.
- Track: one local 44.1 kHz stereo FLAC (`audios/爱情转移.flac`, 4:15),
  same file for every run, volume 0.05, spectrum on, light theme.
- Each trial gets a temporary config (`ZEEDLE_CONFIG_PATH`): same music
  folder, same starting song at 0:00. The Slint trial used `lang = "zh_CN"`
  because that build rejects the shared `zh` code (fixed on `main` after
  0.8.0; all other frontends used `zh`).
- Window resized to 900 × 510 logical px (1078 × 611 px at 115 % DPI)
  before measuring, so captures are comparable.
- One warm-up launch per frontend, then 3 measured runs in rotating order.
  **Startup** = process launch to the first visible main window
  (≥ 600 × 350 px), reported as the median of the 3 runs.
- After a 3 s settle the harness presses Space and waits until the WASAPI
  peak meter of the process shows audio, then samples for 20 s at 4 Hz:
  **CPU** = process-tree user+system time ÷ elapsed ÷ 8 logical cores,
  **memory** = mean process-tree working set. Every measured run had an
  audible signal in all 80 samples, no child processes and the same file
  saved back to the config.
- Rendering was judged from a screenshot taken at the end of each measured
  run. Sharpness was measured objectively on the identical text band
  (header + first list rows) of all 18 captures with an edge-response
  filter (mean/stddev of `FIND_EDGES`; higher = crisper glyph edges), and
  checked visually on 3× nearest-neighbour enlargements of the same rows.
  Clipping/overlap, playing-row indication and spectrum visibility were
  recorded as secondary observations.

## Rendering quality (primary)

Text sharpness is essentially **tied**. All six frontends render the same
layout at the same size, and CJK glyphs are crisp in every capture — no
frontend is blurry, smeared or mis-hinted at 115 % DPI:

| Frontend | Edge-response mean | Edge-response stddev |
| --- | ---: | ---: |
| NSH | 14.5 | 55.5 |
| GPUI | 14.0 | 55.1 |
| CPUI | 13.7 | 53.1 |
| Rune | 13.4 | 53.9 |
| Slint | 13.1 | 54.1 |
| Qt | 12.8 | 53.8 |

The spread is ±6 % around the mean, and on 3× enlargement the glyph edges
look equally clean in all six. The only visible stylistic difference is
stroke weight: CPUI (and, to a lesser extent, GPUI) draws slightly heavier
stems, while Slint and Qt draw lighter ones — a font-weight/hinting choice,
not a sharpness defect. Icons and cover art are likewise clean everywhere.
On rendering quality alone, all six grade **Good**; there is no meaningful
winner.

### Secondary layout observations

These are not sharpness issues and did not affect the grades above:

- **CPUI:** in all 3 captures the last visible list row is cut in half by
  the seek bar — only the top halves of its glyphs show above the player
  bar. It is easy to miss: the clipped row is a thin sliver at the very
  bottom of the list, and it depends on the row aligning with the seek bar
  at this window height.
- **Slint:** no clipping, but in the captures the playing row has no
  highlight — plain black text on white, unlike the other five frontends,
  which grey-highlight the row and colour its text blue. (Its list is also
  scrolled differently, so the playing row sits mid-list rather than at
  the top.) In the harness closes Slint also wrote back `progress = 0.0`
  while the other five saved ≈ 20.1 s (same song path in all cases).
- The spectrum strip is partly covered by the bottom player bar in the
  stills of all six frontends.

## Caveats

- One machine, one track, one window size, light theme: treat differences
  under ~2× in CPU (all values are below 1.3 % of the machine) as noise.
- CPU is normalised to the whole machine; memory is working set, not
  private bytes. Startup is launch-to-first-window, not a fully settled UI.
- These are the installed 0.8.0 binaries. The Slint language-code fix
  landed afterwards and is not reflected in the Slint numbers above
  (the harness used the `zh_CN` workaround for that build).
