# zeedle-assets — shared GUI static assets

Single source of truth for artwork shared by every Zeedle frontend
(Slint, CPUI, GPUI, Qt, Rune, NSH). Do not keep per-frontend copies.

| File | Source / derivation |
|---|---|
| `cover.svg` | **Canonical logo** (formerly `crates/gui/slint/ui/cover.svg`). Edit this first. |
| `cover.png` | 1024×1024 rasterisation of `cover.svg` |
| `cover.ico` | ICO (16–256px) derived from `cover.svg` |
| `icon.icns` | ICNS (16–1024px) derived from `cover.svg` |
| `tray-icon.png` | 64×64 tray icon derived from `cover.svg` |
| `icons/*.svg` | Lucide icons (see `icons/LICENSE`), formerly `crates/gui/nsh/ui/icons/` |

Rust frontends use the constants in `src/lib.rs` (`COVER_SVG`, `COVER_PNG`,
`COVER_ICO`, `ICON_ICNS`, `TRAY_ICON_PNG`, `icon_svg(name)`, `*_PATH` for
build scripts). Slint (`@image-url("../../assets/…")`) and NSH
(`../../assets/…`) reference the files in place by relative path.

Regenerate the rasterisations after editing `cover.svg`:

```sh
inkscape cover.svg --export-type=png --export-filename=cover.png -w 1024 -h 1024
# then pack cover.ico / icon.icns / tray-icon.png from cover.png
# (multi-size ICO and ICNS, and a 64×64 tray PNG)
```

Packagers (`packager/pack-*.sh`, `pack-windows.ps1`) point every GUI at
`crates/gui/assets/` directly.
