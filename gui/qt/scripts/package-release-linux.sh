#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

qt_bin="$QT_ROOT_DIR/bin"
export PATH="$qt_bin:$PATH"
export QMAKE="$qt_bin/qmake"
export LD_LIBRARY_PATH="$ICU73_LIBRARY_DIR:$QT_ROOT_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cargo build --release --target x86_64-unknown-linux-gnu

tag="${GITHUB_REF_NAME:-local}"
tag="$(printf '%s' "$tag" | sed 's/[^A-Za-z0-9._-]/-/g')"
dist="$repo_root/target/dist/linux"
appdir="$repo_root/target/dist/linux/AppDir"
rm -rf "$appdir"
mkdir -p "$appdir/usr/bin" "$appdir/usr/lib" "$appdir/usr/share/applications" "$appdir/usr/share/icons/hicolor/scalable/apps"
mkdir -p "$appdir/usr/share/licenses/icu73"
install -m 755 target/x86_64-unknown-linux-gnu/release/zeedle-qt "$appdir/usr/bin/zeedle-qt"
install -m 644 assets/logo.svg "$appdir/usr/share/icons/hicolor/scalable/apps/zeedle-qt.svg"
install -m 644 "$ICU73_LICENSE_PATH" "$appdir/usr/share/licenses/icu73/LICENSE"
cp -a "$ICU73_LIBRARY_DIR"/libicu*.so.73* "$appdir/usr/lib/"
# The app has its own i18n.js translations and uses no Qt .qm catalogs.
rm -rf "$appdir/usr/translations"
# The release forces Qt Quick's software backend, so XCB's GL integrations are unused.
rm -rf "$appdir/usr/plugins/xcbglintegrations"
cat > "$appdir/usr/share/applications/zeedle-qt.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Zeedle
Exec=zeedle-qt
Icon=zeedle-qt
Categories=AudioVideo;Audio;Player;
Terminal=false
EOF

tools="$repo_root/target/dist/linux-tools"
mkdir -p "$tools" "$dist"
curl --fail --location --retry 3 \
  https://github.com/linuxdeploy/linuxdeploy/releases/download/continuous/linuxdeploy-x86_64.AppImage \
  --output "$tools/linuxdeploy-x86_64.AppImage"
curl --fail --location --retry 3 \
  https://github.com/linuxdeploy/linuxdeploy-plugin-qt/releases/download/continuous/linuxdeploy-plugin-qt-x86_64.AppImage \
  --output "$tools/linuxdeploy-plugin-qt-x86_64.AppImage"
chmod +x "$tools"/*.AppImage

tagged_appimage="$dist/zeedle-qt-$tag-linux-x64.AppImage"
rm -f "$tagged_appimage"
(
  cd "$dist"
  QML_SOURCES_PATHS="$repo_root/src/qml" \
  QMAKE="$qt_bin/qmake" \
  APPIMAGE_EXTRACT_AND_RUN=1 \
  PATH="$tools:$PATH" \
    "$tools/linuxdeploy-x86_64.AppImage" \
      --appdir "$appdir" \
      --executable "$appdir/usr/bin/zeedle-qt" \
      --desktop-file "$appdir/usr/share/applications/zeedle-qt.desktop" \
      --icon-file "$appdir/usr/share/icons/hicolor/scalable/apps/zeedle-qt.svg" \
      --plugin qt \
      --output appimage
)
generated_appimage="$(find "$dist" -maxdepth 1 -type f -name '*.AppImage' ! -name "$(basename "$tagged_appimage")" -print -quit)"
test -n "$generated_appimage"
mv "$generated_appimage" "$tagged_appimage"
file "$tagged_appimage"
du -h "$tagged_appimage"
