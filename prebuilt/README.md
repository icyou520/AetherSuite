# Precompiled Shaders & Native Kernels (Cleanly Separated from Source)

This repository intentionally stores **zero compiled binaries** in Git. All Python, C, Objective-C++, and Metal Shading Language (`.metal`) sources live in [`../addons/`](../addons/) so every line of code is human-readable and directly auditable.

Compiled Apple Silicon (`macos-arm64`) binaries and precompiled Metal shaders are kept cleanly separated from source in two ways:

1. **Download prebuilt artifacts from GitHub Releases** (each release includes `SHA256SUMS.txt` so you can verify and scan every `.dylib` / `.metallib` independently):
   - `Aether_Suite_v1.0.0_Precompiled_Shaders_and_Kernels_macOS_arm64.zip` (~280 KB — **only** the 7 native Metal/C `.dylib`s and Metal shader files)
   - `Aether_Suite_v1.0.0_Blender5.3_macOS_arm64_Full.zip` (~144 MB — full self-contained bundle including bundled Python 3.13 arm64 wheels for `aether_track` and `remesher_blender`)
2. **Build every native binary yourself from source** on macOS (requires Xcode Command Line Tools):
   ```bash
   ./scripts/build_native_macos.sh
   ```
   This compiles all 7 native kernels directly from `addons/` into `prebuilt/macos-arm64/` and outputs `prebuilt/macos-arm64/SHA256SUMS.txt`:

| Add-on | Source File(s) | Output Artifact in `prebuilt/macos-arm64/` |
|---|---|---|
| `aether_smoke` | `addons/aether_smoke/native/aether_metal.mm`, `aether_smoke.metal` | `aether_smoke/bin/libaether_metal.dylib`, `aether_smoke.metal` (+ optional `aether_smoke.metallib`) |
| `aether_mpm` | `addons/aether_mpm/native/{mpm_common.h, mpm_cpu.c, mpm_metal.m, mpm_kernels.metal}` | `aether_mpm/bin/mpm_<sha1>.dylib` |
| `aether_fluids` | `addons/aether_fluids/flip.c` | `aether_fluids/bin/flip_<sha1>.dylib` |
| `aether_cloth` | `addons/aether_cloth/cloth.c` | `aether_cloth/bin/cloth_<sha1>.dylib` |
| `aether_weaver` | `addons/aether_weaver/weaver.c` | `aether_weaver/bin/weaver_<sha1>.dylib` |
| `aether_softbody` | `addons/aether_softbody/xpbd.c` | `aether_softbody/bin/xpbd_<sha1>.dylib` |
| `aether_particles` | `addons/aether_particles/particle_ops.c` | `aether_particles/bin/particle_ops_<sha1>.dylib` |
