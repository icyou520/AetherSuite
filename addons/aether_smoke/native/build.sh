#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="$(cd "$DIR/../blender_addon/aether_smoke/bin" && pwd)"

echo "[Aether] Compiling Metal GPU library -> $OUT_DIR/libaether_metal.dylib"
clang++ -std=c++17 -O3 -fobjc-arc -shared -fPIC \
    -framework Metal -framework Foundation \
    "$DIR/aether_metal.mm" \
    -o "$OUT_DIR/libaether_metal.dylib"

cp "$DIR/aether_smoke.metal" "$OUT_DIR/aether_smoke.metal"

# Also precompile .metallib if Metal toolchain is available (instant load!)
if xcrun -sdk macosx metal -v >/dev/null 2>&1; then
    xcrun -sdk macosx metal -O2 -ffast-math -c "$DIR/aether_smoke.metal" -o "$OUT_DIR/aether_smoke.air"
    xcrun -sdk macosx metallib "$OUT_DIR/aether_smoke.air" -o "$OUT_DIR/aether_smoke.metallib"
    rm -f "$OUT_DIR/aether_smoke.air"
    echo "[Aether] Precompiled Metal binary -> $OUT_DIR/aether_smoke.metallib"
else
    echo "[Aether] Runtime MSL compile mode (aether_smoke.metal copied)"
fi

echo "[Aether] Build complete!"
