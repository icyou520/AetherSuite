# Aether Suite + Tessera Remesher for Blender 5.3 (Apple Silicon)

A 16-tool native simulation, procedural node graph, 3D camera matchmove, and mathematical quad-retopology suite engineered for **Blender 5.3 on Apple Silicon (Metal GPU + C/XPBD)**.

![Aether Suite 15-Tool Showcase](docs/images/showcase_renders.jpg)

![Aether Suite Live Blender 5.3 UI](docs/images/showcase_ui.jpg)

> **Full User Manual:** Read [`docs/MANUAL.md`](docs/MANUAL.md) for step-by-step guides to every simulation tool, preset catalogs, multi-sim pipelines, and a complete deep dive into **Aether Procedural** (workspace, hotkeys, 150+ nodes, Aether Script wrangles, and procedural recipes).

---

## Clean Source / Binary Separation (Security & Auditability)

This repository is intentionally structured with **100% pure, readable source code in Git** and **zero compiled binaries committed**:

- **`addons/` (Git `main` branch)** — Pure plain-text Python (`.py`), C (`.c`/`.h`), Objective-C/C++ Metal hosts (`.m`/`.mm`), and Metal Shading Language (`.metal`) sources only. No `.dylib`, `.so`, `.metallib`, `.whl`, or `_deps/` folders exist in the repository.
- **GitHub Releases (`v1.0.1+`)** — Cleanly separated downloadable artifacts with full `SHA256SUMS.txt`:
  1. **`Aether_Suite_v1.0.1_Precompiled_Shaders_and_Kernels_macOS_arm64.zip`** (~110 KB) — *Only* the 7 compiled Apple Silicon Metal/C `.dylib` kernels and Metal shader files (`aether_smoke.metal` / `.metallib`), completely isolated from Python sources and third-party wheels for fast independent malware scanning (e.g., VirusTotal) or dropping into a source checkout.
  2. **`Aether_Suite_v1.0.1_Blender5.3_macOS_arm64_Full.zip`** (~144 MB) — Full self-contained one-click install bundle (all 16 add-ons + precompiled Metal/C kernels + bundled Python 3.13 arm64 wheels for `aether_track` and `remesher_blender`, zero Xcode or external Python required). Includes Tessera dense-mesh crash / OOM / UI-freeze fixes.
  3. **`SHA256SUMS.txt`** — Cryptographic SHA-256 checksums for every release archive and every individual compiled `.dylib` / shader binary.

You can also inspect and rebuild every single native kernel yourself from source in ~5 seconds using `./scripts/build_native_macos.sh`.

---

## Included Tools (16 Add-ons)

| # | Add-on | Domain | Native Engine / Backend |
|---|---|---|---|
| 1 | `aether_suite` | Unified Hub, Global Search, Cross-Tool Bridge & Bake Manager | Python / Blender 5.3 |
| 2 | `aether_smoke` | Sparse Smoke, Fire & Explosion Solver (OpenVDB) | **Apple Metal GPU** (`aether_metal.mm` + `aether_smoke.metal`) |
| 3 | `aether_fluids` | FLIP Liquid + Whitewater / Foam / Spray Solver | **C Kernel** (`flip.c`) |
| 4 | `aether_fracture` | Voronoi Shatter, MPa Glue Bonds & Secondary Debris | Python / Blender Rigid Body |
| 5 | `aether_cloth` | XPBD Cloth, Tearing, Wind & SDF Collisions | **C Kernel** (`cloth.c`) |
| 6 | `aether_weaver` | Unified XPBD Cloth + Softbody + Sand/Grains Coupling | **C Kernel** (`weaver.c`) |
| 7 | `aether_mpm` | MLS-MPM Continuum Solver (Lava, Snow, Mud, Melting Metal) | **Apple Metal GPU** (`mpm_metal.m` + `mpm_kernels.metal`) |
| 8 | `aether_softbody` | Tetrahedral XPBD Soft-Body Solver | **C Kernel** (`xpbd.c`) |
| 9 | `aether_particles` | High-Throughput POP Particle Solver | **C Kernel** (`pops.c`) |
| 10 | `aether_splash` | Procedural Liquid Crown & Splash Generator | Geometry Nodes |
| 11 | `aether_clouds` | Volumetric OpenVDB Cloudscape Generator | NumPy / OpenVDB |
| 12 | `aether_motion` | Procedural Cloners, Fields & Shockwave Effectors | Python / Instancing |
| 13 | `aether_fields` | Surface Growth Solver (Ivy, Crystals, Coral, Frost) | NumPy / Blender Mesh |
| 14 | `aether_procedural` | 150-Node Procedural SOP/VOP/DOP/OBJ/LOP/COP/TOP Graph + Aether Script | Python / NumPy |
| 15 | `aether_track` | 3D Camera Matchmove & KLT Feature Tracking | OpenCV (`cv2`, bundled in Release) |
| 16 | `remesher_blender` | **Tessera** — Mathematical Quad & Feature-Exact Retopology | `remesher/` + PyMeshLab / Instant Meshes / SciPy / Manifold3D / xatlas |

---

## Installation

### Option A — One-Click Self-Contained Install (Recommended, No Xcode Needed)
1. Download **`Aether_Suite_v1.0.1_Blender5.3_macOS_arm64_Full.zip`** from the [Releases](https://github.com/icyou520/AetherSuite/releases) page.
2. Unzip the archive and double-click **`Install_Aether_Suite.command`** (if macOS prompts, right-click → **Open**).
3. Launch **Blender 5.3** and press **`N`** in the 3D Viewport to access the **Aether** and **Tessera** sidebar tabs.

### Option B — Build & Install Everything From Source (macOS Apple Silicon)
Requires Xcode Command Line Tools (`xcode-select --install`) and Blender 5.3:
```bash
git clone https://github.com/icyou520/AetherSuite.git
cd AetherSuite

# 1. Compile all 7 native Metal/C kernels & shaders into prebuilt/macos-arm64/
./scripts/build_native_macos.sh

# 2. Install all 16 add-ons + compiled binaries + Python deps into Blender 5.3
./scripts/install_from_source.command
```

---

## Repository Layout

```text
AetherSuite/
├── addons/                     # 100% pure auditable source for all 16 add-ons (0 binaries)
│   ├── aether_smoke/native/    # Metal GPU Objective-C++ host + aether_smoke.metal shader source
│   ├── aether_mpm/native/      # Metal GPU Objective-C host + mpm_kernels.metal shader source
│   ├── aether_{cloth,fluids,particles,softbody,weaver}/  # C physics kernels
│   ├── aether_{clouds,fields,fracture,motion,procedural,splash,suite,track}/
│   └── remesher_blender/       # Tessera Blender UI + remesher/ core engine
├── prebuilt/                   # Gitignored local build output (precompiled artifacts on Releases)
├── scripts/
│   ├── build_native_macos.sh   # Reproducible compiler for all 7 Metal/C kernels & shaders
│   ├── install_from_source.command
│   └── package_release.py      # Builds the standalone precompiled kernels/shaders release zip
└── docs/images/                # Showcase preview grids
```

---

## License

MIT License — see [`LICENSE`](LICENSE).
