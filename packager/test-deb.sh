#!/usr/bin/env bash
# Run in a fresh Ubuntu container. The build SDK is deliberately unavailable.
set -euo pipefail
gui=$1
id=zeedle-$gui
exe=$id
if [[ "$gui" == slint ]]; then exe=zeedle; fi
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y --no-install-recommends /dist/"${id}_${2}_$(dpkg --print-architecture).deb" \
    xvfb xauth xdotool x11-utils dbus-x11 fonts-dejavu-core mesa-vulkan-drivers libgl1-mesa-dri
test "$(dpkg-query -W -f='${Version}' "$id")" = "$2"
desktop=/usr/share/applications/dev.zeedle.$gui.desktop
grep -Fx "StartupWMClass=dev.zeedle.$gui" "$desktop"
grep -Fx "Icon=$id" "$desktop"
grep -Fx "Exec=/usr/bin/$exe" "$desktop"
test -f "/usr/share/icons/hicolor/512x512/apps/$id.png"
if [[ "$gui" == qt ]]; then
    app=/opt/$id
    LD_LIBRARY_PATH="$app/lib" ldd "$app/$exe" "$app/plugins/platforms/libqxcb.so" > /tmp/qt-linkage
    if grep 'not found' /tmp/qt-linkage; then exit 1; fi
fi
cd /tmp
useradd -m listener
runuser -u listener -- mkdir -m700 /home/listener/runtime
runuser -u listener -- env GDK_BACKEND=x11 GTK_A11Y=none GSK_RENDERER=cairo \
    XDG_RUNTIME_DIR=/home/listener/runtime dbus-run-session -- \
    xvfb-run -a -s '-screen 0 1440x900x24' bash -euo pipefail -c '
    "/usr/bin/$1" > startup.log 2>&1 &
    pid=$!
    trap "kill $pid 2>/dev/null || true; cat startup.log" EXIT
    for i in {1..120}; do
        kill -0 "$pid"
        for win in $(xdotool search --onlyvisible --pid "$pid" 2>/dev/null || xdotool search --onlyvisible --name "^Zeedle" || true); do
            geometry=$(xdotool getwindowgeometry --shell "$win" 2>/dev/null || true)
            w=$(sed -n "s/^WIDTH=//p" <<< "$geometry")
            h=$(sed -n "s/^HEIGHT=//p" <<< "$geometry")
            if (( w >= 800 && h >= 450 )); then
                echo "PASS $1 visible window $w x $h"
                sleep 3
                kill -0 "$pid"
                exit 0
            fi
        done
        sleep 0.5
    done
    xwininfo -root -tree
    exit 1
' bash "$exe"
if [[ "$gui" == nsh ]]; then
    cd /home/listener
    runuser -u listener -- mkdir -p target
    cp /tools-nsh.json nsh.json
    apt-get install -y --no-install-recommends jq
    runuser -u listener -- dbus-run-session -- xvfb-run -a bash /probes/check-linux-window-constraints.sh /usr/bin/zeedle-nsh
fi
