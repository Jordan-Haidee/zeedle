#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

qt_bin="$QT_ROOT_DIR/bin"
export PATH="$qt_bin:$PATH"

cargo build --release --target aarch64-apple-darwin

tag="${GITHUB_REF_NAME:-local}"
tag="$(printf '%s' "$tag" | sed 's/[^A-Za-z0-9._-]/-/g')"
version="$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["package"]["version"])')"
dist="$repo_root/target/dist/macos"
app_bundle="$dist/Zeedle.app"
rm -rf "$app_bundle"
mkdir -p "$app_bundle/Contents/MacOS" "$app_bundle/Contents/Resources"
install -m 755 target/aarch64-apple-darwin/release/zeedle-qt "$app_bundle/Contents/MacOS/zeedle-qt"
install -m 644 src/qml/cover.png "$app_bundle/Contents/Resources/cover.png"
cat > "$app_bundle/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>zeedle-qt</string>
  <key>CFBundleIdentifier</key><string>org.zeedle.qt</string>
  <key>CFBundleName</key><string>Zeedle</string>
  <key>CFBundleDisplayName</key><string>Zeedle</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>LSMinimumSystemVersion</key><string>14.4</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF

"$qt_bin/macdeployqt" "$app_bundle" "-qmldir=$repo_root/src/qml"
# Rust's linker records Qt framework loads as @rpath references but does not
# add the bundle-relative framework search path that macdeployqt expects.
install_name_tool -add_rpath "@executable_path/../Frameworks" \
  "$app_bundle/Contents/MacOS/zeedle-qt"

dmg="$dist/zeedle-qt-$tag-macos-aarch64.dmg"
dmg_stage="$dist/dmg-stage"
rm -f "$dmg"
rm -rf "$dmg_stage"
mkdir -p "$dmg_stage"
ditto "$app_bundle" "$dmg_stage/Zeedle.app"
ln -s /Applications "$dmg_stage/Applications"
# hdiutil intermittently fails with "Resource busy" on CI runners; retry a few times.
dmg_attempts=3
for attempt in $(seq 1 "$dmg_attempts"); do
  if hdiutil create -volname "Zeedle $version" -srcfolder "$dmg_stage" -ov -format UDZO "$dmg"; then
    break
  fi
  if (( attempt == dmg_attempts )); then
    echo "hdiutil create failed after $dmg_attempts attempts" >&2
    exit 1
  fi
  hdiutil detach "/Volumes/Zeedle $version" -force 2>/dev/null || true
  sleep 5
done
rm -rf "$dmg_stage"
file "$dmg"
du -h "$dmg"
