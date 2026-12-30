#!/usr/bin/env bash
set -euo pipefail
archive="$RUNNER_TEMP/icu4c-73_2-Ubuntu22.04-x64.tgz"
curl --fail --location --retry 3 \
  https://github.com/unicode-org/icu/releases/download/release-73-2/icu4c-73_2-Ubuntu22.04-x64.tgz \
  --output "$archive"
echo 'CE669C2A36D735DFC36375E8536E030B0B79C5F0BC67025A6413FC1404B07E8B  '"$archive" | sha256sum --check --status
tar -xzf "$archive" -C "$RUNNER_TEMP"
icu_library_dir="$RUNNER_TEMP/icu/usr/local/lib"
sudo cp -a "$icu_library_dir"/libicu*.so.73* /usr/local/lib/
sudo ldconfig
echo "ICU73_LIBRARY_DIR=$icu_library_dir" >> "$GITHUB_ENV"
echo "ICU73_LICENSE_PATH=$RUNNER_TEMP/icu/usr/local/share/icu/73.2/LICENSE" >> "$GITHUB_ENV"
