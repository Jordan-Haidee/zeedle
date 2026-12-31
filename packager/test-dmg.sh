#!/usr/bin/env bash
set -euo pipefail
gui=$1
image=(target/dist/zeedle-"$gui"-*.dmg)
test "${#image[@]}" -eq 1
mount=$(mktemp -d)
hdiutil attach -readonly -nobrowse -mountpoint "$mount" "${image[0]}"
trap 'hdiutil detach "$mount"' EXIT
bundle=("$mount"/*.app)
test "${#bundle[@]}" -eq 1
test "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$bundle/Contents/Info.plist")" = "dev.zeedle.$gui"
test -L "$mount/Applications"
installed="$HOME/Applications/$(basename "${bundle[0]}")"
mkdir -p "$HOME/Applications"
test ! -e "$installed"
ditto "${bundle[0]}" "$installed"
hdiutil detach "$mount"
trap - EXIT
codesign --verify --deep --strict "$installed"
bin=$(plutil -extract CFBundleExecutable raw "$installed/Contents/Info.plist")
exe="$installed/Contents/MacOS/$bin"
test -x "$exe"
if [[ "$gui" == qt ]]; then
    if otool -L "$exe" | grep -F "$QT_ROOT_DIR" >/dev/null; then exit 1; fi
    # Ensure the app cannot load frameworks or plugins from the build SDK.
    mv "$QT_ROOT_DIR" "$RUNNER_TEMP/qt-sdk"
fi
swiftc packager/window.swift -o "$RUNNER_TEMP/window"
unset DYLD_LIBRARY_PATH DYLD_FRAMEWORK_PATH QT_PLUGIN_PATH QML_IMPORT_PATH QML2_IMPORT_PATH
cd "$RUNNER_TEMP"
"$exe" > startup.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; cat startup.log' EXIT
./window "$pid"
sleep 3
kill -0 "$pid"
