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
    case "$GUI" in
        cpui) icon=crates/gui/cpui/src/assets/icon.icns ;;
        gpui) icon=crates/gui/gpui/assets/icon.icns ;;
        *)
            case "$GUI" in
                slint) png=crates/gui/slint/ui/cover.png ;;
                qt) png=crates/gui/qt/src/qml/cover.png ;;
                rune) png=crates/gui/rune/assets/cover.png ;;
            esac
            setdir=$work/Zeedle.iconset
            mkdir "$setdir"
            for size in 16 32 128 256 512; do
                sips -z "$size" "$size" "$png" --out "$setdir/icon_${size}x${size}.png" >/dev/null
                sips -z "$((2*size))" "$((2*size))" "$png" --out "$setdir/icon_${size}x${size}@2x.png" >/dev/null
            done
            icon=$work/Zeedle.icns
            iconutil -c icns "$setdir" -o "$icon"
            ;;
    esac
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
