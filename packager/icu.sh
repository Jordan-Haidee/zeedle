#!/usr/bin/env bash
set -euo pipefail
if [[ $(uname -m) == aarch64 ]]; then
  archive="$RUNNER_TEMP/icu4c-73_2-src.tgz"
  curl --fail --location --retry 3 \
    https://github.com/unicode-org/icu/releases/download/release-73-2/icu4c-73_2-src.tgz \
    --output "$archive"
  echo '76dd782db6205833f289d7eb68b60860dddfa3f614f0ba03fe7ec13117077f82109f0dc1becabcdf4c8a9c628b94478ab0a46134bdb06f4302be55f74027ce62  '"$archive" | sha512sum --check --status
  tar -xzf "$archive" -C "$RUNNER_TEMP"
  cd "$RUNNER_TEMP/icu/source"
  ./configure --prefix="$RUNNER_TEMP/icu/usr/local" --disable-tests --disable-samples
  make -j"$(nproc)" && make install
else
archive="$RUNNER_TEMP/icu4c-73_2-Ubuntu22.04-x64.tgz"
curl --fail --location --retry 3 \
  https://github.com/unicode-org/icu/releases/download/release-73-2/icu4c-73_2-Ubuntu22.04-x64.tgz \
  --output "$archive"
echo 'CE669C2A36D735DFC36375E8536E030B0B79C5F0BC67025A6413FC1404B07E8B  '"$archive" | sha256sum --check --status
tar -xzf "$archive" -C "$RUNNER_TEMP"
fi
icu_library_dir="$RUNNER_TEMP/icu/usr/local/lib"
sudo cp -a "$icu_library_dir"/libicu*.so.73* /usr/local/lib/
sudo ldconfig
echo "ICU73_LIBRARY_DIR=$icu_library_dir" >> "$GITHUB_ENV"
echo "ICU73_LICENSE_PATH=$RUNNER_TEMP/icu/usr/local/share/icu/73.2/LICENSE" >> "$GITHUB_ENV"
