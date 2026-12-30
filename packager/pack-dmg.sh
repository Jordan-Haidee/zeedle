#!/usr/bin/env bash
set -euo pipefail
: "${STAGE:?Run package.py}" "${OUTPUT:?}" "${GUI:?}" "${VERSION:?}"
work=$(dirname "$STAGE")
image=$work/image
app=$image/$TITLE.app
mkdir "$image"
if [[ "$GUI" == nsh ]]; then
    mv "$STAGE/$TITLE.app" "$app"
    # NSH already signed its bundle.
    cp "$NOTICES" "$image/LICENSE.txt"
else
    mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
    bin=$app/Contents/MacOS/$EXE
    install -m755 "$STAGE/$EXE" "$bin"
    icon=crates/gui/assets/icon.icns
    cp "$icon" "$app/Contents/Resources/Zeedle.icns"
    cp "$NOTICES" "$app/Contents/Resources/LICENSE"
    cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>$EXE</string>
<key>CFBundleIdentifier</key><string>dev.zeedle.$GUI</string>
<key>CFBundleName</key><string>$TITLE</string>
<key>CFBundleDisplayName</key><string>$TITLE</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>$VERSION</string>
<key>CFBundleShortVersionString</key><string>$VERSION</string>
<key>CFBundleIconFile</key><string>Zeedle.icns</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
EOF
    if [[ "$GUI" == qt ]]; then
        "$QT_ROOT_DIR/bin/macdeployqt" "$app" "-qmldir=$PWD/crates/gui/qt/src/qml"
        if ! otool -l "$bin" | grep -F 'path @executable_path/../Frameworks' >/dev/null; then
            install_name_tool -add_rpath '@executable_path/../Frameworks' "$bin"
        fi
    fi
    codesign --force --deep --sign - "$app"
fi
codesign --verify --deep --strict "$app"
executable=$(plutil -extract CFBundleExecutable raw "$app/Contents/Info.plist")
lipo "$app/Contents/MacOS/$executable" -verify_arch "$(uname -m)"
test "$(plutil -extract CFBundleShortVersionString raw "$app/Contents/Info.plist")" = "$VERSION"
ln -s /Applications "$image/Applications"
for attempt in 1 2 3; do
    if hdiutil create -volname "$TITLE" -srcfolder "$image" -ov -format UDZO "$OUTPUT"; then
        exit 0
    fi
    sleep 5
done
exit 1
