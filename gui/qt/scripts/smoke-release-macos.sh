#!/usr/bin/env bash
set -euo pipefail

app_bundle="${1:?usage: smoke-release-macos.sh <Zeedle.app>}"
executable="$app_bundle/Contents/MacOS/zeedle-qt"
test -x "$executable"
tmp_dir="$(mktemp -d)"
"$executable" >"$tmp_dir/stdout.log" 2>"$tmp_dir/stderr.log" &
app_pid=$!
cleanup() {
  if kill -0 "$app_pid" 2>/dev/null; then
    kill "$app_pid" 2>/dev/null || true
    wait "$app_pid" 2>/dev/null || true
  fi
  rm -rf "$tmp_dir"
}
trap cleanup EXIT

if ! swift "$(dirname "$0")/smoke-release-macos.swift" "$app_pid"; then
  cat "$tmp_dir/stdout.log" "$tmp_dir/stderr.log"
  exit 1
fi
