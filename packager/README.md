# Native installers

Run from the repository root with Python 3.11+, the pinned Rust toolchain and the frontend's build dependencies.

```sh
python packager/package.py slint
```

Replace `slint` with `cpui`, `iced`, `gpui`, `qt`, `rune` or `nsh`. The command builds a release binary on the host and writes one package to `target/dist/`. Use a native compiler and Python for the intended architecture.

| Platform | Format | Build tools |
| --- | --- | --- |
| Windows | Inno Setup EXE | PowerShell 7, Inno Setup 6.3+, Visual Studio with the target's MSVC C++ runtime |
| Linux | DEB | Bash, dpkg-dev, native development packages and mold. CI uses Ubuntu 24.04. |
| macOS | DMG | Xcode tools, iconutil, codesign and hdiutil |

The [workflow](../.github/workflows/release.yml) installs platform dependencies. All GUIs target Windows and Linux on x64 and ARM64, plus macOS ARM64. Slint, CPUI, GPUI and NSH also target Intel macOS.

Qt needs the Qt 6.12.1 desktop SDK with qtbase, qtdeclarative and qtsvg. Export `QT_ROOT_DIR` and add its `bin` directory to PATH. The Linux build also needs `ICU73_LIBRARY_DIR` and `ICU73_LICENSE_PATH` for the ICU runtime and license. See [icu.sh](icu.sh) for the checked archive and paths.

NSH needs Bun and NSH 0.11.1. The CLI constructs the native host and TSX bundle in a temporary directory. The distribution scripts use the entire application tree. Do not ship the development launcher from Cargo.

## Version and release

Edit `crates/gui/slint/Cargo.toml` and run `python packager/package.py --sync-version`. Commit the updated manifests, NSH metadata and Cargo lockfiles together. Run `python packager/package.py --version` to check synchronization. The shared core crate keeps its own version.

Run **Native packages** manually in GitHub Actions to test a GUI or the full matrix. Each job uploads its installer only after testing the installed application. Windows tests check the native window and uninstall. Linux tests install with apt in an Ubuntu container and open the application in Xvfb. macOS tests copy the app from the DMG, eject it and check the window with Core Graphics.

Windows installers end in `-windows-x64-setup.exe` or `-windows-arm64-setup.exe`. Debian packages use `zeedle-<gui>_<version>_<amd64|arm64>.deb`. Mac images end in `-macos-x64.dmg` or `-macos-arm64.dmg`.

Leave `mac_worker` unchecked for normal dispatches. Each Mac build runs separately. The monitor cancels only builds still waiting for a Mac runner after 15 minutes. Once a runner starts, the usual build timeout applies. A macOS build or launch failure blocks normal publication.

A matching version tag such as `v0.8.0` publishes a release after the required jobs pass and filenames have been verified. Manual runs only upload workflow artifacts. Windows installers have no Authenticode signature. macOS apps use ad hoc signing without notarization.

## Maintaining release notes

Record crate-specific changes under **Unreleased** in the affected crate's [changelog](../LICENSING.md). At release time, move those entries under the crate version and release date. Core has its own version. Keep the published GitHub release description in `releases/<version>.md` and record the source commits of any supplemental builds.
