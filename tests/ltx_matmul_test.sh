#!/bin/sh
# Compare the same inputs in fresh processes. Run from the repository root.
set -eu
base=${SD_PREFIX:-"$HOME/.local/share/quench/sd-bb5af6a8"}
m5=${SD_M5_PREFIX:-"$HOME/.local/share/quench/sd-bb5af6a8-m5"}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/ltx-matrix.XXXXXXXX")
trap 'rm -f "$tmp/base" "$tmp/m5" "$tmp/base.log" "$tmp/m5.log"; rmdir "$tmp"' EXIT
run() {
    test -f "$1/lib/libstable-diffusion.dylib" || { echo "Missing provider under $1" >&2; return 1; }
    sh tests/qwen35_gpu_guard.sh env DYLD_LIBRARY_PATH="$1/lib" build/ltx_matmul_test
}
# Fail if the loader resolved both invocations to the same backend or if
# this device didn't exercise the specialized tensor kernels.
run "$base" >"$tmp/base" 2>"$tmp/base.log" || { cat "$tmp/base.log" >&2; exit 1; }
run "$m5" >"$tmp/m5" 2>"$tmp/m5.log" || { cat "$tmp/m5.log" >&2; exit 1; }
for type in q4_K q5_K q6_K; do
    symbol="loaded kernel_mul_mm_${type}_f32_short"
    if grep -Fq "$symbol" "$tmp/base.log" || ! grep -Fq "$symbol" "$tmp/m5.log"; then
        echo "Expected $symbol only in the M5 provider log" >&2
        exit 1
    fi
done
test -s "$tmp/base"
cmp "$tmp/base" "$tmp/m5"
echo "LTX matrix outputs match"
