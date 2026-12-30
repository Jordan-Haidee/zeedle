#!/usr/bin/env bash
set -euo pipefail
: "${STAGE:?Run package.py}" "${OUTPUT:?}" "${GUI:?}" "${VERSION:?}"
id=zeedle-$GUI
work=$(dirname "$STAGE")
root=$work/deb
app=$root/opt/$id
arch=$(dpkg --print-architecture)
mkdir -p "$root/DEBIAN" "$root/opt" "$root/usr/bin" "$root/usr/share/applications" \
    "$root/usr/share/icons/hicolor/512x512/apps" "$root/usr/share/doc/$id" "$work/debian"
mv "$STAGE" "$app"
install -m644 "$NOTICES" "$root/usr/share/doc/$id/copyright"
case "$GUI" in
    slint) icon=crates/gui/slint/ui/cover.png ;;
    cpui) icon=crates/gui/cpui/src/assets/icon.png ;;
    qt) icon=crates/gui/qt/src/qml/cover.png ;;
    *) icon=crates/gui/$GUI/assets/cover.png ;;
esac
install -m644 "$icon" "$root/usr/share/icons/hicolor/512x512/apps/$id.png"
deps="libasound2t64 | libasound2, libfontconfig1, libxkbcommon-x11-0, libx11-6, libwayland-client0"
case "$GUI" in
    qt)
        : "${QT_ROOT_DIR:?}" "${ICU73_LIBRARY_DIR:?}" "${ICU73_LICENSE_PATH:?}"
        mkdir -p "$app/lib"
        cp -a "$QT_ROOT_DIR"/lib/libQt6*.so* "$ICU73_LIBRARY_DIR"/libicu*.so.73* "$app/lib/"
        cp -a "$QT_ROOT_DIR/qml" "$QT_ROOT_DIR/plugins" "$app/"
        cp "$ICU73_LICENSE_PATH" "$root/usr/share/doc/$id/icu-license"
        printf '[Paths]\nPrefix=.\nLibraries=lib\nPlugins=plugins\nQmlImports=qml\n' > "$app/qt.conf"
        test -f "$app/plugins/platforms/libqxcb.so"
        deps+=", libgl1, libegl1, libxcb-cursor0, libxcb-icccm4, libxcb-image0, libxcb-keysyms1"
        deps+=", libxcb-render-util0, libxcb-shape0, libxcb-xkb1, libxcb-randr0, libx11-xcb1, libsm6, libxcb-sync1, libxcb-xfixes0"
        ;;
    nsh) deps+=", libgtk-4-1, libwebkitgtk-6.0-4, libgstreamer-plugins-base1.0-0" ;;
    gpui|rune) deps+=", libgl1, libegl1, libvulkan1, libx11-xcb1, libxcb1, libxcb-xfixes0" ;;
    # winit opens these with dlopen, so dpkg-shlibdeps cannot discover them.
    slint|cpui) deps+=", libgl1, libx11-xcb1, libxcursor1, libxi6" ;;
esac
# Derive minimum system library versions from the actual ELF files. Qt and
# NSH ship private libraries alongside the executable.
printf 'Source: %s\nSection: sound\nPriority: optional\n\nPackage: %s\nArchitecture: any\n' \
    "$id" "$id" > "$work/debian/control"
elf=("-e$app/$EXE")
if [[ "$GUI" == qt ]]; then
    # Only the bundled libraries are private. Keep missing system metadata fatal.
    for so in "$app/lib/"*.so.[0-9]*; do
        name=$(basename "$so")
        major=${name#*.so.}
        printf '%s %s %s\n' "${name%%.so.*}" "${major%%.*}" "$id"
    done | sort -u > "$work/debian/shlibs.local"
    # dpkg-shlibdeps scans direct dependencies only. Include the Qt libraries
    # themselves so their system dependencies (including GLib) are recorded.
    elf+=("-e$app/plugins/platforms/libqxcb.so")
    for so in "$app"/lib/libQt6*.so.6; do
        elf+=("-e$so")
    done
fi
linked=$(cd "$work" && dpkg-shlibdeps -O -x"$id" -l"$app/lib" -l"$app" "${elf[@]}" | sed -n 's/^shlibs:Depends=//p')
test -n "$linked"
cat > "$root/DEBIAN/control" <<EOF
Package: $id
Version: $VERSION
Section: sound
Priority: optional
Architecture: $arch
Maintainer: Jordan Haidee <Jordan-Haidee@users.noreply.github.com>
Depends: $linked, $deps
Description: $TITLE desktop music player
EOF
cat > "$root/usr/bin/$EXE" <<EOF
#!/bin/sh
cd /opt/$id || exit 1
EOF
if [[ "$GUI" == qt ]]; then
    echo "export LD_LIBRARY_PATH=/opt/$id/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}" >> "$root/usr/bin/$EXE"
fi
printf 'exec /opt/%s/%s "$@"\n' "$id" "$EXE" >> "$root/usr/bin/$EXE"
chmod 755 "$root/usr/bin/$EXE" "$app/$EXE"
cat > "$root/usr/share/applications/$id.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=$TITLE
Exec=/usr/bin/$EXE
Icon=$id
Categories=AudioVideo;Audio;Player;
Terminal=false
EOF
dpkg-deb --root-owner-group --build "$root" "$OUTPUT"
