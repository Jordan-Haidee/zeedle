#!/usr/bin/env bash
set -euo pipefail

appimage="${1:?usage: smoke-release-linux.sh <AppImage>}"
test -f "$appimage"
test -x "$appimage"
log_file="$(mktemp)"
APPIMAGE_EXTRACT_AND_RUN=1 "$appimage" >"$log_file" 2>&1 &
app_pid=$!
cleanup() {
  if kill -0 "$app_pid" 2>/dev/null; then
    kill "$app_pid" 2>/dev/null || true
    wait "$app_pid" 2>/dev/null || true
  fi
  rm -f "$log_file"
}
trap cleanup EXIT

deadline=$((SECONDS + 30))
while (( SECONDS < deadline )); do
  if ! kill -0 "$app_pid" 2>/dev/null; then
    cat "$log_file"
    echo "Zeedle AppImage exited before showing a window" >&2
    exit 1
  fi
  window_id="$(xdotool search --onlyvisible --name '^Zeedle' 2>/dev/null | head -n 1 || true)"
  if [[ -n "$window_id" ]]; then
    geometry="$(xdotool getwindowgeometry --shell "$window_id")"
    width="$(awk -F= '$1 == "WIDTH" { print $2 }' <<<"$geometry")"
    height="$(awk -F= '$1 == "HEIGHT" { print $2 }' <<<"$geometry")"
    if (( width >= 850 && height >= 500 )); then
      echo "PASS visible Zeedle window: ${width}x${height}"
      exit 0
    fi
    echo "Zeedle window is too small: ${width}x${height}" >&2
    cat "$log_file"
    exit 1
  fi
  sleep 0.25
done

cat "$log_file"
echo "No visible Zeedle window appeared within 30 seconds" >&2
exit 1
