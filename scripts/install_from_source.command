#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER_VER="${BLENDER_VER:-5.3}"
DEST="$HOME/Library/Application Support/Blender/$BLENDER_VER/scripts/addons"
PREBUILT="$ROOT/prebuilt/macos-arm64"
BLENDER_BIN="/Applications/Blender.app/Contents/MacOS/Blender"
BLENDER_PY="/Applications/Blender.app/Contents/Resources/$BLENDER_VER/python/bin/python3.13"

echo "============================================================"
echo "  Aether Suite — Install From Source (Blender $BLENDER_VER)"
echo "============================================================"

if [ ! -d "$PREBUILT/aether_smoke/bin" ]; then
  echo "Compiling native Metal/C kernels from source..."
  "$ROOT/scripts/build_native_macos.sh"
fi

mkdir -p "$DEST"
for dir in "$ROOT/addons"/*; do
  name="$(basename "$dir")"
  echo "  -> $name"
  rm -rf "$DEST/$name"
  cp -R "$dir" "$DEST/$name"
  if [ -d "$PREBUILT/$name/bin" ]; then
    mkdir -p "$DEST/$name/bin"
    cp -R "$PREBUILT/$name/bin/." "$DEST/$name/bin/"
  fi
done

if [ -x "$BLENDER_PY" ]; then
  echo ""
  echo "Installing optional Python dependencies into addon _deps/ (aether_track + remesher_blender)..."
  "$BLENDER_PY" -m pip install --quiet --upgrade --target "$DEST/aether_track/_deps" opencv-python-headless || true
  "$BLENDER_PY" -m pip install --quiet --upgrade --target "$DEST/remesher_blender/_deps" \
    scipy trimesh pymeshlab pynanoinstantmeshes xatlas pymeshfix manifold3d rtree pillow || true
fi

xattr -dr com.apple.quarantine "$DEST"/aether_* "$DEST/remesher_blender" 2>/dev/null || true

if [ -x "$BLENDER_BIN" ]; then
  "$BLENDER_BIN" -b --python-expr "
import bpy, addon_utils
mods = [
    'aether_suite', 'aether_smoke', 'aether_fluids', 'aether_fracture',
    'aether_cloth', 'aether_weaver', 'aether_mpm', 'aether_softbody',
    'aether_particles', 'aether_splash', 'aether_clouds', 'aether_motion',
    'aether_fields', 'aether_procedural', 'aether_track', 'remesher_blender',
]
for m in mods:
    try: addon_utils.enable(m, default_set=True, persistent=True)
    except Exception as e: print('WARN:', m, e)
import importlib.util
for old in ('aether_vellum', 'aether_mograph'):
    if importlib.util.find_spec(old) is None:
        while bpy.context.preferences.addons.get(old) is not None:
            bpy.context.preferences.addons.remove(bpy.context.preferences.addons[old])
bpy.ops.wm.save_userpref()
" >/dev/null 2>&1 || true
fi

echo "Done! Launch Blender $BLENDER_VER and press N in the 3D Viewport."
