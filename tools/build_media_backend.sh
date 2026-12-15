#!/bin/bash
# Run from the Quench root. No chat or FLUX.2 target links this dependency.
set -euo pipefail
suffix=
case "$*" in
    "") ;;
    --m5) suffix=-m5 ;;
    *) echo "usage: $0 [--m5]" >&2; exit 2 ;;
esac
out=build/sd$suffix
rev=bb5af6a8ae0eb55b76586a1b0874e11dfdd701b3
ggml=5db9ef67837ac4595b7d1470ef8070bf6c69b0f3
src=build/ref/sd
prefix=$HOME/.local/share/quench/sd-bb5af6a8
if [ "$suffix" = -m5 ]; then
    prefix=${SD_M5_PREFIX:-"$prefix-m5"}
else
    prefix=${SD_PREFIX:-"$prefix"}
fi
if [ ! -d "$src/.git" ]; then
    git init "$src"
    git -C "$src" remote add origin https://github.com/leejet/stable-diffusion.cpp.git
    git -C "$src" fetch --depth 1 origin "$rev"
    git -C "$src" checkout --detach "$rev"
fi
test "$(git -C "$src" rev-parse HEAD)" = "$rev"
git -C "$src" submodule update --init --depth 1 ggml
test "$(git -C "$src/ggml" rev-parse HEAD)" = "$ggml"
test -z "$(git -C "$src" status --porcelain)"
if [ "$suffix" = -m5 ]; then
    # Only patch an exported copy. Keep the pinned checkout and reference
    # build available for side-by-side comparisons.
    patched=build/sd-m5-src
    mkdir -p "$patched/ggml"
    git -C "$src" archive "$rev" | tar -xf - -C "$patched"
    git -C "$src/ggml" archive "$ggml" | tar -xf - -C "$patched/ggml"
    patch -s -f -F 0 -d "$patched/ggml" -p1 < tools/ggml-m5.patch
    src=$patched
fi
cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release \
    -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_EXAMPLES=OFF \
    -DSD_WEBP=OFF -DSD_WEBM=OFF -DSD_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=OFF \
    -DCMAKE_INSTALL_PREFIX="$prefix"
if command -v build-local >/dev/null; then
    set -- build-local "Compile the pinned stable-diffusion Metal C API for Quench"
else
    set --
fi
"$@" cmake --build "$out" --target stable-diffusion --parallel 5
mkdir -p "$prefix/include" "$prefix/lib"
install -m 644 "$src/include/stable-diffusion.h" "$prefix/include/"
install -m 755 "$out"/bin/libstable-diffusion.dylib "$prefix/lib/"
