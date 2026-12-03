#!/usr/bin/env bash
set -euo pipefail

# Reproducibly compiles ALL 7 Apple Silicon Metal/C native kernels & shaders
# from pure source in addons/ into prebuilt/macos-arm64/ (kept separate from git source).

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ADDONS="$ROOT/addons"
OUT="$ROOT/prebuilt/macos-arm64"
ARCH="$(uname -m)"

rm -rf "$OUT"
mkdir -p "$OUT"

echo "=== Building Aether Suite Native Kernels & Shaders ($ARCH) ==="

# 1. aether_smoke (Metal GPU Objective-C++ host + MSL shader)
mkdir -p "$OUT/aether_smoke/bin"
echo "[1/7] aether_smoke -> libaether_metal.dylib"
clang++ -std=c++17 -O3 -fobjc-arc -shared -fPIC \
  -framework Metal -framework Foundation \
  "$ADDONS/aether_smoke/native/aether_metal.mm" \
  -o "$OUT/aether_smoke/bin/libaether_metal.dylib"
cp "$ADDONS/aether_smoke/native/aether_smoke.metal" "$OUT/aether_smoke/bin/aether_smoke.metal"
if xcrun -sdk macosx metal -v >/dev/null 2>&1; then
  xcrun -sdk macosx metal -O2 -ffast-math -c "$ADDONS/aether_smoke/native/aether_smoke.metal" -o "$OUT/aether_smoke/bin/aether_smoke.air"
  xcrun -sdk macosx metallib "$OUT/aether_smoke/bin/aether_smoke.air" -o "$OUT/aether_smoke/bin/aether_smoke.metallib"
  rm -f "$OUT/aether_smoke/bin/aether_smoke.air"
  echo "      + precompiled aether_smoke.metallib"
fi

# 2. aether_mpm (Metal GPU Objective-C host + MLS-MPM shaders)
MPM_TAG="$(python3 -c "
import hashlib, os, platform
d = '$ADDONS/aether_mpm/native'
raw = ''.join(open(os.path.join(d, n)).read() for n in ('mpm_common.h','mpm_cpu.c','mpm_metal.m','mpm_kernels.metal'))
print(hashlib.sha1((raw + platform.machine()).encode()).hexdigest()[:12])
")"
mkdir -p "$OUT/aether_mpm/bin"
echo "[2/7] aether_mpm -> mpm_${MPM_TAG}.dylib"
MPM_CPU_FLAG=()
if [ "$ARCH" = "arm64" ]; then MPM_CPU_FLAG=(-mcpu=apple-m1); fi
clang -O3 -ffast-math -shared -fPIC -fobjc-arc \
  -framework Metal -framework Foundation "${MPM_CPU_FLAG[@]}" \
  "$ADDONS/aether_mpm/native/mpm_metal.m" \
  -I "$ADDONS/aether_mpm/native" \
  -o "$OUT/aether_mpm/bin/mpm_${MPM_TAG}.dylib"

build_c_kernel() {
  local idx="$1" addon="$2" src="$3" prefix="$4" extra_flag="$5"
  local tag
  tag="$(python3 -c "
import hashlib, platform
b = open('$ADDONS/$addon/$src', 'rb').read()
print(hashlib.sha1(b + platform.machine().encode()).hexdigest()[:10])
")"
  mkdir -p "$OUT/$addon/bin"
  echo "[$idx/7] $addon -> ${prefix}_${tag}.dylib"
  # shellcheck disable=SC2086
  clang -O3 $extra_flag -shared -fPIC "$ADDONS/$addon/$src" -o "$OUT/$addon/bin/${prefix}_${tag}.dylib"
}

# 3–7. C physics solvers
build_c_kernel 3 aether_fluids    flip.c   flip   "-ffast-math"
build_c_kernel 4 aether_cloth     cloth.c  cloth  "-ffast-math"
build_c_kernel 5 aether_weaver    weaver.c weaver "-ffast-math"
build_c_kernel 6 aether_softbody  xpbd.c   xpbd   "-ffp-contract=fast"
build_c_kernel 7 aether_particles particle_ops.c particle_ops "-ffast-math"

# Generate SHA256SUMS.txt for transparent security auditing
(
  cd "$OUT"
  find . -type f \( -name '*.dylib' -o -name '*.metallib' -o -name '*.metal' \) | sort | sed 's|^\./||' | xargs shasum -a 256 > SHA256SUMS.txt
)

echo ""
echo "=== Build Complete: $OUT ==="
cat "$OUT/SHA256SUMS.txt"
