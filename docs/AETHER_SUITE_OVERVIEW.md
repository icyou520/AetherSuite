# Aether Suite + Tessera — Complete Overview

**16 native add-ons for Blender 5.3, engineered exclusively for Apple Silicon.**

Simulation, procedural networks, one-click camera matchmove and mathematical quad retopology — in one install, running on the Metal GPU and hand-compiled ARM64 kernels of M1, M2, M3 and M4 Macs.

---

## Table of Contents

1. [At a Glance](#1-at-a-glance)
2. [Built Exclusively for Apple Silicon](#2-built-exclusively-for-apple-silicon)
3. [Easy Install for Blender 5.3](#3-easy-install-for-blender-53)
4. [The Aether Hub — One Tab for Everything](#4-the-aether-hub--one-tab-for-everything)
5. [The Simulation Tools](#5-the-simulation-tools)
6. [Aether Track — One-Click Camera Match](#6-aether-track--one-click-camera-match)
7. [Tessera — The One-Click Remesher](#7-tessera--the-one-click-remesher)
8. [Aether Procedural — Node-Based Blender](#8-aether-procedural--node-based-blender)
9. [Showcases We Built](#9-showcases-we-built)
10. [Project History — Everything We've Done](#10-project-history--everything-weve-done)
11. [Codebase Stats](#11-codebase-stats)
12. [Known Limits and What's Next](#12-known-limits-and-whats-next)

---

## 1. At a Glance

| | |
|---|---|
| **Add-ons** | 16 (13 simulation/effects tools, a procedural node system, a camera tracker, a remesher) plus the unifying hub |
| **Target** | Blender 5.3 on macOS, Apple Silicon (M1 / M2 / M3 / M4, every tier) |
| **GPU solvers** | Smoke & Fire, MPM — native Metal compute, 22 GPU kernels |
| **Compiled CPU solvers** | Fluids (FLIP), Cloth, Weaver, Softbody, Particles — ARM64 C, `-O3` |
| **Presets** | 227+ curated presets across all tools, every one in real-world units |
| **Procedural nodes** | 151 (123 geometry, 24 dynamics, 4 scene) plus a scripting language (Aether Script) |
| **Code** | ~87,700 lines of Python, ~6,150 lines of C / Objective-C / Metal, plus the 10,300-line Tessera engine |
| **Native binaries** | 7 compiled libraries totalling ~365 KB; the kernels-only download is ~112 KB |
| **Install** | Unzip, double-click one file. No Xcode, no Python, no terminal |
| **License** | MIT — all names, nodes and code are original to this project |

Every tool lives in **one sidebar tab** (`N` → **Aether**), with **Tessera** in its own tab and **Aether Procedural** as a full workspace in Blender's top bar.

---

## 2. Built Exclusively for Apple Silicon

Aether isn't a cross-platform add-on that happens to run on a Mac. The heavy solvers were written around what M-series chips do well: one pool of unified memory shared by CPU and GPU, a wide GPU reachable through Metal, and fast ARM64 cores. There's no CUDA, no Rosetta, and no x86 code path.

### 2.1 Unified memory: zero-copy between Python, CPU and GPU

On a PC, a GPU simulation has to copy its data across the PCIe bus to the graphics card and back every frame. On Apple Silicon the CPU and GPU share the same physical memory, and Aether is built to exploit that:

- Both GPU solvers (Smoke and MPM) allocate every buffer with **`MTLResourceStorageModeShared`**.
- Blender's Python side reads those same buffers as **NumPy views**: no copy, no staging buffer, no upload and download.
- Particle positions, velocity grids and density fields go straight from a Metal kernel into Blender mesh and volume data.
- Simulation, the Blender viewport and **Cycles Metal** rendering all draw on the same memory pool: up to 64 GB on Max chips and 192 GB on Ultra chips, with 400–800 GB/s of bandwidth. That avoids the 8–24 GB limit of a typical discrete graphics card.

### 2.2 Metal GPU compute — the smoke and fire solver

`aether_smoke/native/aether_metal.mm` (Objective-C++ host) plus `aether_smoke.metal` (shader):

- **Sparse tiles:** the domain is divided into tiles, and GPU kernels mark which tiles contain smoke, temperature or fuel, then dilate that set by one ring. Every other kernel runs only on active tiles, so empty air costs almost nothing. A large domain with a small plume runs at the speed of the plume.
- **Real-world units in the solver itself:** the `SimParams` struct passed to the GPU is in meters, seconds, °C and m/s. 20 °C is ambient, −78 °C is dry ice, 850 °C is a wood fire.
- **Detail controls that run on the GPU:**
  - turbulence (big rolling billows),
  - disturbance (crisp folds where density changes fast),
  - shredding (flame tongues torn along temperature gradients),
  - speed-adaptive vorticity,
  - wisp sharpening (keeps thin filaments crisp instead of muddy).
- **OpenVDB output:** density, temperature and flame grids that Cycles and EEVEE render directly.
- **Built with** `clang++ -std=c++17 -O3 -fobjc-arc -framework Metal`; shader compiled with `xcrun metal -O2 -ffast-math`.

### 2.3 Metal GPU compute — the MPM solver

`aether_mpm/native/mpm_metal.m` plus `mpm_kernels.metal`:

- **MLS-MPM** (moving-least-squares material point method): the current standard for snow, sand, mud, lava, honey, jelly and metal in one solver.
- **Threadgroup-tiled particle-to-grid transfer:** particles first deposit into fast on-chip threadgroup memory, then flush to the grid once per tile, which sharply cuts traffic to main memory.
- **Fixed-point integer atomics:** GPU atomics accumulate mass and momentum as fixed-point integers, which are fast on every M-series GPU from the original M1 onward. Integer addition doesn't depend on order, so results are deterministic. Values are rounded to nearest (`rint`) rather than truncated. Truncation used to create a tiny systematic bias that acted like fake friction on stiff materials; we found and fixed it during the winter showcase.
- **Compiled at load time for your exact GPU:** the Metal source is compiled when the add-on starts, so an M3 or M4 gets code tuned for its own GPU family, not an M1 build.
- **ARM64 CPU fallback:** C kernels built with `clang -O3 -ffast-math -mcpu=apple-m1`, used automatically if Metal is unavailable.

### 2.4 Hand-compiled ARM64 C kernels

Five solvers run as compiled C libraries called from Python through `ctypes`, with NumPy arrays handed over directly:

| Kernel | Solver | Size |
|---|---|---|
| `flip.dylib` | Aether Fluids — FLIP/PIC liquid + whitewater | 68.7 KB |
| `cloth.dylib` | Aether Cloth — XPBD fabric, tearing, wind | 33.9 KB |
| `weaver.dylib` | Aether Weaver — unified multi-material XPBD | 51.5 KB |
| `xpbd.dylib` | Aether Softbody — tetrahedral XPBD | 34.0 KB |
| `particle_ops.dylib` | Aether Particles — high-throughput particles | 33.9 KB |
| `libaether_metal.dylib` | Aether Smoke — Metal GPU host | 71.8 KB |
| `mpm.dylib` | Aether MPM — Metal host + CPU fallback | 71.3 KB |

All seven libraries together are about 365 KB. All seven rebuild from source in **about 5 seconds** with `./scripts/build_native_macos.sh`.

### 2.5 Measured performance (Apple M1 Max, 32-core GPU, 64 GB)

These numbers were measured on an M1 Max, the oldest "Max" chip. M2, M3 and M4 machines are faster.

| Workload | Result |
|---|---|
| **Smoke & fire**, 160×160×200 = **5.12 million voxels**, 100 frames | **13.6 s** total (~7+ frames/s) |
| Smoke look-dev at Quality 64 | ~100 frames/s |
| **MPM** lava flow (showcase scene) | 3.96 s |
| **Cloth** (showcase scene) | 5.84 s |
| **Particles** (showcase scene) | 4.56 s |
| **Softbody** tetrahedral (showcase scene) | 8.75 s |
| **Weaver** multi-material (showcase scene) | 9.48 s |
| **Fluids** FLIP + whitewater (showcase scene) | 34.5 s |
| **Splash** liquid crown | 1.54 s |
| **Motion** 1,296-clone shockwave | 0.05 s |
| **Procedural** 220×220 eroded terrain + biome + 650 scattered trees (48,400 points) | 0.34 s per cook |
| **Aether Script** attribute expression | 4.2 ms |
| **Aether Track** solve accuracy | 0.312 px average reprojection error |
| **Tessera** 36,526 raw triangles → 12,120 quads | **100% quads**, mirror symmetry exact to 9.09×10⁻⁶ |
| **Winter showcase** MPM snowman, resolution 112, full bake | ~105 s |
| **Winter showcase** smoke/fire, quality 256, 3 substeps, 168 frames | ~28 s |

### 2.6 Rendering tips for Apple Silicon

- **Edit → Preferences → System → Cycles Render Devices → Metal**, with your GPU checked.
- **Render Properties → Color Management → AgX** (Punchy look) gives fire, lava and emission a filmic roll-off.
- EEVEE works with every tool. The smoke solver was specifically fixed so switching render engines never freezes the scene.

---

## 3. Easy Install for Blender 5.3

### Requirements

- A Mac with Apple Silicon (any M1, M2, M3 or M4 chip).
- **Blender 5.3** (the Apple Silicon build).
- Nothing else. Python, OpenCV, SciPy and the other dependencies ship inside the zip as Python 3.13 arm64 wheels.

### Option A — One-click install (recommended)

1. Get **`Aether_Suite_v1.0.4_Blender5.3_macOS_arm64_Full.zip`** (~151 MB). It's in `prebuilt/dist/` and was tested end to end; the [Releases page](https://github.com/icyou520/AetherSuite/releases) currently has v1.0.2.
2. Unzip it and double-click **`Install_Aether_Suite.command`**.
3. Open Blender 5.3 and press **`N`** in the 3D Viewport. The **Aether** and **Tessera** tabs are there, and **Aether Procedural** appears in the workspace tabs along the top.

The installer:
- copies all 16 add-ons, the compiled Metal/C kernels and bundled Python wheels into `~/Library/Application Support/Blender/5.3/scripts/addons`;
- enables everything and saves preferences;
- cleans up entries left by older versions (the former names of renamed tools), so upgrades are clean.

**If macOS blocks the installer** ("unidentified developer"), right-click it and choose **Open**, or run once in Terminal:

```bash
xattr -dr com.apple.quarantine ~/Downloads/Aether_Suite_v1.0.4_Blender5.3_macOS_arm64_Full
```

### Option B — Build from source (for the curious or cautious)

Requires the Xcode Command Line Tools (`xcode-select --install`):

```bash
git clone https://github.com/icyou520/AetherSuite.git
cd AetherSuite
./scripts/build_native_macos.sh        # compiles all 7 native kernels in ~5 s
./scripts/install_from_source.command  # installs all 16 add-ons into Blender 5.3
```

### Clean, auditable distribution

- **The Git repository contains only readable source:** Python, C, Objective-C/C++ and Metal shader code. No `.dylib`, `.metallib` or wheel files are committed.
- **Compiled binaries ship separately** as a tiny **kernels-only zip (~112 KB)**, so anyone can scan them (for example with VirusTotal) in isolation, or rebuild them and compare.
- **`SHA256SUMS.txt`** lists checksums for every release archive and every individual binary.

### Settings that stick

From the hub: **Enable All & Remember**, **Save as My Defaults**, **Load My Defaults**, **Forget My Defaults**, **Reset Settings**. Your preferences survive restarts and saving the startup file.

---

## 4. The Aether Hub — One Tab for Everything

`aether_suite` ties the tools together.

- **One sidebar tab** for every simulation tool, color-labeled and organized.
- **Global Search:** type a word ("glass", "honey", "tear") and jump straight to the preset, panel or button across all tools.
- **Two clear preset modes, color-coded:**
  - **Apply to selected object:** select your own mesh, click *Concrete*, *Balloon* or *Thick Oil Smoke*, and only the settings are applied. No demo props, no lights, no wrecking ball.
  - **Preset scene setup:** builds a complete demo scene to learn from.
- **Animation-aware:** animated objects keep their animation. An animated torus with a smoke preset trails smoke along its path; an animated collider pushes smoke, cloth and liquid as it moves.
- **Materials are respected:** if your object already has a material, every sim leaves it alone. A material is only added to objects that have none.
- **Sim Bridge:** freeze any sim on the current frame and hand it to another tool. For example: fluid → fracture, smoke volume → mesh, fracture pieces → Weaver, cloth → softbody collider.
- **Bake Manager:** see every cache in the file, its disk usage, and purge or reveal it in Finder.
- **Quality-of-life tools:**
  - **Remove Sim** cleanly reverts an object.
  - **Make Real Size** fixes scale so physics behaves.
  - **Make Lighter.**
  - **Check Scene** warns about scale, missing colliders and the like.
  - **Add Wind.**
  - **Export Alembic.**
  - **Bake to Keys.**
- **Hover help everywhere:** every parameter has a plain-language tooltip explaining what it does.
- **Robust on any mesh:** every preset was tested on imported OBJ files (ants, Suzanne, arbitrary scans). Dense meshes are automatically decimated or proxied, so a preset can't freeze the machine.

---

## 5. The Simulation Tools

### 5.1 Aether Smoke — Metal GPU smoke, fire and explosions

- **Engine:** sparse GPU fluid solver, OpenVDB output (see §2.2).
- **Real-world presets (10):**
  - Campfire, Cigarette, Explosion / Fireball Mushroom, Oil Fire, Dry Ice.
  - Steam Jet, Rocket Plume, Candle Snuff, Dust Impact, Sci-Fi Plasma.
- **Moving colliders and emitters:** animate a collider through the smoke and the smoke parts around it; animate the emitter and the smoke follows it.
- **Auto-wired Principled Volume shader** reading density, temperature and flame.
- **In Procedural:**
  - The Smoke Solver node has overrides for density, fuel, temperature, lifetime and wind.
  - It can import results either as live volumes or as points.
  - Deforming emitters are supported, so a burn front can carry the fire across a surface.

### 5.2 Aether Fluids — FLIP liquids and whitewater

- **Engine:** compiled C FLIP/PIC solver with adaptive surface meshing and secondary foam, spray and bubbles.
- **Presets (18+):**
  - **Liquids:** Dam Break, Drop Splash, Fountain, Wave Tank, River Rocks, City Wave.
  - **Viscous and melting:** Honey Drizzle, Oil Pour, Slime Drop, Chocolate Melt, Ice Cream Melt, Wax Monkey, Lava Flow.
  - **Ocean:** Ocean Swell, Beach Break, Rocky Coast, Storm Pier.
- **Melt sources:** tag any mesh as *Melt* and it liquefies over time onto colliders.

### 5.3 Aether MPM — state-of-the-art continuum physics (Metal GPU)

The newest and most advanced solver: one simulation where materials can flow, crack, crumble, melt and mix.

- **Engine:** GPU MLS-MPM (see §2.3).
- **Presets (14):**
  - Snowball, Sand Pile, Dam Break, Honey Coil, Jelly Drop, Metal Crush, Mud Slide.
  - Lava Flow, Chocolate Melt, Material Mix, Brittle Smash, Clay Splat, Toothpaste, Ultra.
- **Material models:** snow (compaction and hardening), sand (friction angle), viscous liquids, elastic jelly, ductile metal, brittle solids, clay and mud.
- **Temperature:**
  - Particles carry heat, and temperature drives viscosity: molten lava crusts over as it cools.
  - Colliders can heat what touches them.
  - In Procedural, the solver's *Air* group sets the ambient temperature and how quickly surfaces heat up or cool down.
- **Collider modes:** Slip, Sticky and Slide.
- **New in the latest build (commit `b3847c4`):**
  - **Heat Attribute:** paint or generate a per-point attribute (for example from a Fields burn front) that heats the material from a chosen direction. This is how the winter snowman melts from back to front.
  - **Breaks:** damage tracking that lets material crack into chunks. Strain threshold and damage rate are controllable, and damage is transferred onto the output surface for shading.
  - **Rigid Pieces:** objects such as coal eyes or a carrot nose ride along inside the sim but keep their shape. Each connected piece gets a best-fit rigid transform (Kabsch fit) every frame instead of being stretched.
  - **Speed Limit:** caps particle speed (for example 6 m/s) to tame rare instabilities at high resolution.
  - **Melting erases compaction:** melted snow forgets its packed state and slumps like real slush.
  - **Bounded sand volume correction** for more stable granular piles.
  - **Fixed-point rounding fix** that removed false friction on stiff materials.
  - **Procedural parameters** for all of the above on the MPM Material and MPM Solver nodes.

### 5.4 Aether Fracture — concrete, brick, glass, wood, marble

- **Engine:** Voronoi cell cutter + rigid bodies + glue bonds rated in **MPa** (real material strength).
- **Presets (11):**
  - Scenes: Concrete Wall, Brick Wall, Glass Pane, Wood Plank, Marble Column, Concrete Blast.
  - Material profiles: Concrete, Brick, Glass, Wood, Marble.
- **Behaves like masonry, not rubber:** low restitution, high friction and heavy densities, so chunks thud and stay put instead of bouncing.
- **Anchored bases** keep walls standing until an impact exceeds the glue strength.
- **Automatic secondary debris and dust** along broken seams.
- **Apply-to-object mode:** select a torus, click Glass, and it becomes a glass object that falls and shatters on collision. No demo impactor is added.

### 5.5 Aether Cloth — XPBD fabric with tearing

- **Engine:** compiled C XPBD. Includes aerodynamic lift/drag wind, collision with any mesh via signed distance fields, self-collision, a strain view, and stress-based tearing.
- **Presets (17):**
  - Scenes: Flag, Storm Shred, Tablecloth, Silk Drape, Cape, Curtain Rip, Cannonball, Blade Slash, Paper Tear, Rubber Burst.
  - Fabrics: Silk, Cotton, Denim, Leather, Rubber, Paper, Plastic.

### 5.6 Aether Weaver — every soft material in one solver

- **Engine:** compiled C unified XPBD. Cloth, pressurized balloons, softbodies, granular sand, hair, rigid pieces and fluid all interact in **one** solve.
- **Presets (18):**
  - Sand Dump, Sand Castle, Sand Hammock, Balloon Pop, Pillows, Jelly, Hair, Wax Melt.
  - Crumble Wall, Cloth Burn, Air Dancer, Shrink Wrap, Tablecloth, Goo Trampoline, Water Balloon.
  - Plus base Cloth, Balloon and Pillow.
- **Spreading fronts:** a growth solver from Aether Fields controls *where* melting, burning or cracking starts and how it spreads across the object.
- **In Procedural:**
  - The **Weaver Material** node gives each object its own material, so cloth, goo, sand and jelly share one simulation.
  - **Time Scale** gives slow motion.
  - Initial velocities pass through from Sim Objects.

### 5.7 Aether Softbody — tetrahedral, volume-preserving

- **Engine:** compiled C tetrahedral XPBD.
- **Presets (16):**
  - Scenes: Jello Drop, Rubber Bounce, Silicone Ramp, Foam Cushion, Gummy Stack, Hanging Jelly, Clay Squash, Flesh Drape, Balloon.
  - Materials: Jello, Gummy, Silicone, Rubber, Foam, Flesh, Clay.

### 5.8 Aether Particles — high-throughput particle system

- **Engine:** compiled C. Supports millions of particles, curl and vortex noise, orbital attractors, bounce and stick collisions on any surface, and trails driven by particle age.
- **Presets (18+):**
  - Sparks, Fireworks, Magic, Snow, Rain, Disintegrate, Swarm, Tornado, Confetti.
  - Galaxy, Sparkler, Crossette, Comet, Black Hole, Meteor Storm, Leaf Devil, Sprinkler, Fizz.

### 5.9 Aether Splash — instant art-directed liquid

- **Engine:** Geometry Nodes, with zero simulation time. Draw a curve and the liquid follows it, updating live as you edit.
- **Presets (17):**
  - Water Pour, Long Streak, Droplet Trail, Honey Drizzle, Chocolate Pour, Slime Strand.
  - Paint Stroke, Impasto, Paint Drips, Wet Streak, Blood Smear.
  - Milk Crown, Water Crown, Coffee Splash, Paint Splat, Ink Splatter, Lava Blob.

### 5.10 Aether Clouds — volumetric skies

- **Engine:** NumPy volume sculptor writing OpenVDB clouds for Cycles and EEVEE. It is crash-safe when converting clouds to mesh.
- **Presets (17):**
  - Fair Cumulus, Big Cumulus, Tower, Anvil, Overcast, Stratocumulus, Mackerel, Ripples, Cirrus.
  - Rain Layer, Lenticular, Mammatus, Ground Fog, Mist, Cartoon, Wispy Cumulus, Storm Wall.

### 5.11 Aether Motion — cloners, effectors and audio

- **Engine:** parametric cloners (grid, radial, linear, spline, surface) with falloff fields and effectors.
- **Presets (18+):**
  - Wave Grid, Falloff Reveal, Noise Field, Radial Bloom, Particle Fountain, Surface Aim, Magnet Ripple, Spline Helix, Tower Assembly.
  - Ember Storm, DNA Helix, Equalizer City, Shockwave, Spiral Galaxy, Domino Run, Kinetic Rain, Tornado, Fireworks.
- **Audio-reactive presets:** load a sound file and drive clones from its frequency bands.
- **Text effects:** 10 essential animated text effects.
- **More effectors:**
  - laser, fracture, color mapping onto instances, and an image effector;
  - a one-click **clear/reset** that returns the scene to clean geometry.

### 5.12 Aether Fields — growth solvers that drive every sim

Fields grows things *on surfaces*, and those growths can steer the other simulations.

- **Engine:** differential growth, geodesic front spreading, reaction-diffusion, heat diffusion, wetmaps and cracking, plus vine, root and crystal geometry generation.
- **Presets (32):**
  - **Fronts that drive simulations:** Fire Front, Burn Away, Growth, Melt Wave.
  - **Reaction-diffusion patterns:** Coral, Spots, Maze, Cells.
  - **Heat and wetness:** Melt, Hot Surface, Torch, Rain, Drips, Rivulets.
  - **Damage and weathering:** Impact, Crack Dust, Dry Earth, Mould, Rust, Dirt, Moss, Snow.
  - **Grown geometry:** Ivy, Creeper, Tendrils, Roots, Veins, Mycelium, Frost, Lichen, Lightning, Scales.
- **Five complex growth solvers** are visible live in the viewport.
- **Cross-sim masking:** every baked Field writes animated attributes that the simulations read as a mask. Smoke can emit along a fire front, cloth can tear along a crack, MPM and Weaver can melt where heat arrives, and particles can spawn on new growth.
- **Gradual activation:** a top-down field turns a mesh into cloth progressively as the front passes, instead of dropping the whole mesh at once.

---

## 6. Aether Track — One-Click Camera Match

> **Video in → solved camera, lens and point cloud out, to real-world scale.**

Drop in a video, click **Track Camera**, and get a Blender camera that moves exactly like the real one. A shadow-catcher floor is placed at the correct scale, ready for simulations.

### 6.1 What happens when you click the button

1. **Feature tracking:** the bundled OpenCV 4.10 finds hundreds to thousands of corner features and follows them frame to frame with KLT optical flow. Forward–backward checks discard tracks that slip.
2. **Initial reconstruction (structure from motion):** it picks the best pair of starting frames and checks whether the camera is truly moving or only rotating. It then recovers the first camera poses and 3D points.
3. **Per-frame solve:** every remaining frame is registered against the growing 3D point cloud.
4. **Whole-shot bundle adjustment:** a Levenberg–Marquardt optimizer refines every camera pose, every 3D point and the lens together.
   - The Schur complement keeps it fast even with thousands of points.
   - A Huber robust loss means stray bad tracks can't bend the solution.
   - Lens intrinsics are solved too: focal length, plus `k1` and `k2` radial distortion.
   - Zoom lenses get a per-frame focal length.
   - Rolling-shutter phone footage gets per-row pose correction.
5. **Scene build:** it creates an animated camera with the real lens, the 3D track points, a ground plane and a **shadow catcher**, then sets the video as the camera background.

The solve runs in a **separate worker process**, so Blender stays responsive with a live progress readout.

### 6.2 Smart defaults with expert overrides

| Setting | Options |
|---|---|
| **Quality** | Fast (960 px, 1,000 features) · Balanced (1280 px, 1,600) · Best (full HD, 2,600) |
| **Camera motion** | Auto · Free · Tripod (rotation-only pans) |
| **Lens** | Auto · Fixed · Zoom · Known (enter your focal length) |
| **Rolling shutter** | Auto · Off · Manual readout time |
| **Camera height** | Sets the world scale, so physics (9.81 m/s²) matches the footage |

### 6.3 Finishing tools

- **Floor from Selected Points:** pick three or more tracks on the ground to level the world.
- **Set Real Distance:** pick two tracks with a known distance (for example a 2.1 m doorway) to lock the scale.
- **Look Through Camera** · **Export Camera** · **Remove Track**.

**Measured accuracy:** 0.312 px average reprojection error on the showcase shot, with 280 3D landmarks.

---

## 7. Tessera — The One-Click Remesher

Tessera (v0.6.0) turns messy meshes into clean, animation-ready quad topology with one click. That includes sculpts, booleans, photogrammetry scans and AI-generated models (Meshy, Tripo, Rodin). It runs as a Blender add-on and also as a standalone app and CLI for Mac and Windows.

### 7.1 How it works

1. **Deep mesh analysis:** before remeshing, Tessera collects a full diagnosis:
   - holes, non-manifold edges and floating fragments;
   - curvature, sharp features and existing creases;
   - symmetry and separate parts.
   It then picks a strategy. An interactive labeling tool lets you paint *crease / smooth / detail* regions when you want control.
2. **Tiered repair:** fast hole filling first, then robust manifold repair, then volumetric rebuilding via alpha-wrap or narrow-band signed-distance-field dual contouring. Strategies race each other and the best result wins.
3. **Per-part hybrid remeshing:** each separate part (body, teeth, claws, bolts) gets the method that suits it.
4. **Multiple quad solvers compete:**
   - field-aligned quads (including a 6-dimensional position-plus-normal projection that keeps thin features apart);
   - a motorcycle-graph quad-patch solver, with quad-chain parity resolved by a HiGHS integer linear program;
   - intrinsic and adaptive variants.
   The lowest-error result is kept.
5. **Automatic bilateral symmetry:** it detects the mirror plane and makes the result exactly symmetric (to 9×10⁻⁶ on the showcase model).
6. **Hard-surface mode:**
   - feature-exact sharp edges, with hole collars and fillet seams;
   - SubD support loops;
   - native Blender sharp-edge marking.
7. **Polish:**
   - pole cleanup and fairing, plus a singularity audit based on the Poincaré–Hopf theorem;
   - bilateral normal denoising.
8. **Outputs:**
   - quad-preserving UVs (xatlas);
   - baked normal and albedo maps;
   - full PBR texture transfer from GLB files;
   - LODs, rig weight transfer, and a JSON quality report.
   Export formats are OBJ and GLB.

### 7.2 Presets (21) — from game-ready low poly to film SubD

| Group | Presets |
|---|---|
| General | Smart Auto (recommended), AI Mesh Fixer, Scan Cleanup, 3D Print, Kitbash Separate |
| Game | Ultra Low, Indie, Prop, Hero, Unreal (DirectX normals) |
| Hard surface | Draft, Game Exact, SubD Clean, AAA Hero |
| Characters / film | Char Low, Char Game, Creature, Char AAA, SubD Balanced, SubD AAA, AAA Max Fidelity |

Presets are the whole interface. Advanced settings stay folded away in a dropdown.

### 7.3 Respects your intent

- Marked sharp edges, creases, UV seams, material boundaries.
- Vertex-group density painting.
- Grease Pencil and curve flow guides.

### 7.4 Interface and robustness

- Color-coded sidebar with 22 custom icons.
- Diagnostic overlays appear only when you ask for them, never on unrelated objects.
- Runs asynchronously, so Blender doesn't freeze.
- Hardened against very dense meshes (crash, memory-leak and UI-freeze fixes).
- Creature teeth and claws are preserved, not shaved down.

**Showcase result:** 36,526 raw triangles → 12,120 quads, **100% quads**, auto-symmetric.

---

## 8. Aether Procedural — Node-Based Blender

Aether Procedural (v1.2.0) brings a fully procedural, node-network workflow to Blender. Build a scene once, then change any upstream value (terrain steepness, scatter density, bevel width, a sim's material) and everything downstream re-cooks.

### 8.1 The workspace

It installs automatically as an **Aether Procedural** tab in Blender's top bar:

- **3D Viewport** (left) shows whichever node has the blue Display flag.
- **Parameter Pane** (top right) has clean, professionally laid-out parameters, with the important ones on top, a built-in script editor and help.
- **Network Editor** (bottom right) has a **vertical, top-to-bottom** node graph.

### 8.2 Working in the network

- **`Tab` menu:** fuzzy search across all 151 nodes, with hover descriptions. The categories lay out vertically so nothing runs off-screen.
- **Navigation:** dive into networks with `I` / `Enter` / double-click, and go up with `U`.
- **Flags:** Display, Render, Template and Bypass.
- **Inspection:**
  - middle-mouse info popup (point counts, attributes, bounds, cook time);
  - Geometry Spreadsheet.
- **Editing:**
  - auto-layout and network boxes;
  - wire-cut tool and node colors;
  - **drag a node onto a wire to insert it automatically**;
  - delete with auto-reconnect.
- **Help:** a Node Help card (`F1`) on every node.
- Objects you add in the viewport appear in the network.

### 8.3 151 nodes

| Family | Examples |
|---|---|
| Generate | Box, Grid, Sphere, Tube, Torus, Circle, Line, Font, Curve, Platonic Solids |
| Core & instancing | Merge, Switch, Transform, Scatter, Copy to Points/Curves, Pack/Unpack, Object Import |
| Modeling & deform | Extrude, Bevel, Boolean, Bridge, Subdivide, Sweep, Lattice, Bend/Twist, Smooth, Point Relax, Ray, Mirror, Material Fracture … |
| Attributes & groups | Attribute Script, Create, Randomize, Noise, Ramp, Transfer, Blur, Promote; Group Create/Expression; Measure, Connectivity, Trail |
| Terrain | Terrain, Terrain Noise, **Terrain Erode**, Feature Mask, Terrain Scatter, Convert Terrain |
| Volumes (VDB) | VDB from Polygons, Smooth, Reshape, Combine, Convert VDB, Points from Volume, Volume Script |
| Flow & loops | File, Time Shift, Subnetwork, For-Each Loop, Previous Frame, Geometry Solver |
| Fields & shaders | Field Layer, Attribute from Field, Growth Geometry, Bake Field, Sim Mask Export, Auto-Wire Shader Attributes |
| Bridges | Blender Modifier, Geometry Nodes, bmesh Op, **Tessera Remesh** |
| Dynamics (24) | Dynamics Network, Sim Object, Static Object, File Cache, Bake Simulation; **solvers for Smoke, Fluids, MPM, Fracture, Cloth, Weaver, Softbody and Particles**; Weaver Material, MPM Material, Gravity, Wind |

### 8.4 Aether Script (AX)

A concise C-like expression language compiled to vectorized NumPy, so it runs across tens of thousands of points in milliseconds:

```c
@P.y += noise(@P * 2.0) * 0.5;
@Cd = set(@P.y, 0.2, 1.0 - @P.y);
```

### 8.5 Simulations inside the graph

Inside a **Dynamics Network**, wire any procedural geometry into any of the 8 Aether solvers:

- Each object can get its own material through the Weaver Material and MPM Material nodes.
- Results flow back out through **Dynamics Import** for further processing.
- A Geometry container whose output carries volumes **renders them directly as a Blender Volume**, with its own volume material.
- Caches are kept per network, and pre-roll is done with Time Shift.

---

## 9. Showcases We Built

Each showcase was built **entirely inside Aether Procedural**. Each one includes:
- step-by-step screenshots of the node network and a `BUILD_GUIDE.md`;
- a 5-second hero shot, a captioned build-steps video and a combined reel;
- scripts that rebuild, bake and render the whole thing.

### 9.1 AAA Apple Silicon showcase kit

- 15 renders at 1920×1080 in Cycles Metal, one per tool, plus 4 live UI captures.
- 4K contact sheets.
- Measured M1 Max benchmarks.
- Launch copy for social media.

Highlights:
- the FLIP + whitewater fluid;
- a liquid crown splash;
- a shockwave of 1,296 clones;
- a matchmove with 280 landmarks;
- Tessera's 100%-quad result.

### 9.2 MPM showcase — "AETHER" in honey

- **The shot:** thick honey (24 Pa·s viscosity, grid resolution 320) falls onto a chrome "AETHER" title in three staggered impacts, drapes down the letters and pools. Four sapphire jelly cubes bounce and wobble on black marble.
- **Camera and render:** slow dolly-in with depth of field, six area lights, 1080p at 192 samples.
- **Fixes along the way:** honey sinking into the stage (domain floor alignment) and beaded pours (replaced with a rope and dollops). The surface was smoothed through a volume pipeline.

### 9.3 Weaver showcase — "Cascade"

A black-marble staircase with brass nosings. Four materials interact in **one** Weaver simulation:
- cherry-red goo pours onto the landing;
- golden sand piles and spills down a step;
- teal jelly cubes push through the goo;
- a champagne silk runner gets dragged and wrinkled under all of it.

**New features this scene needed:** the Weaver Material node, Time Scale and velocity pass-through.

### 9.4 Winter showcase — "Meltdown"

A photorealistic winter scene: a house, snow-covered ground, trees and sky, a burning Christmas tree, and a snowman with a stick figure inside.

- **The snowman:** an MPM wet-snow simulation.
  - It **melts from back to front**, driven by a heat attribute.
  - It **breaks off in chunks**, then slumps into slush.
  - The coal eyes and carrot nose ride along as rigid pieces.
  - The stick figure inside is revealed, with snow on its branches.
- **The Christmas tree:**
  - tinsel, ornaments and **blinking lights**;
  - a real smoke/fire volume, with embers rising;
  - the tree burns away.
- **Look:**
  - glistening snow and a light snowfall;
  - depth-of-field blur and cinematic lighting.
- **Render:** 120 frames at 720p, 128 samples, about 50–110 s per frame on the M1 Max. The MPM bake takes ~105 s; the fire takes ~28 s.
- **Files:** in `~/Desktop/Aether_Winter_Showcase/`:
  - `AETHER_Winter_Meltdown_5s.mp4`;
  - `AETHER_Winter_Build_Steps.mp4` (39.5 s);
  - `AETHER_Winter_Reel.mp4` (44.5 s);
  - `BUILD_GUIDE.md`.
- **New add-on features this scene needed:**
  - volume rendering from Geometry containers;
  - smoke VDB output and overrides;
  - the MPM Material node and air temperature;
  - all of the MPM upgrades listed in §5.3.

---

## 10. Project History — Everything We've Done

### Phase 1 — Tessera, the remesher

1. **v0.1–0.2:** one-click remeshing engine, CLI, local app and Blender add-on. Added hybrid per-part remeshing, auto symmetry, the motorcycle quad-patch solver, SubD support loops, self-healing, and a PC/Mac release packager.
2. **v0.3:** feature-exact hard surface; creature teeth preserved and floating fragments pruned; native Blender bridge (sharp edges, creases, seams, materials, density painting, guides, rig transfer).
3. **v0.4:** hard-surface v3 (hole collars, fillet seams), organic retopology v2, live diagnostic overlay. Then **20+ presets from low to AAA**, a preset-first UI, tooth and claw preservation, and GLB PBR texture transfer.
4. **v0.5:** renamed to **Tessera**; color-coded panel with 22 custom icons; 2× engine speedup; hard-surface overhaul; signed-distance-field volumetric repair; integer-programmed quad parity; normal denoising.
5. **v0.6:** 6D projection, loop simplicity, Poincaré–Hopf audit, pole cleanup and layout fairing. Added the deep mesh analyzer with interactive labeling, fixed Blender 5.3 UI freezes, and made overlays appear only on demand.

### Phase 2 — The simulation suite

6. **Aether Smoke:** near-instant GPU smoke with presets. Fixed the Cycles/EEVEE freeze, made animated colliders push the smoke, then reached for film-quality detail controls with real-world units.
7. **Aether Fracture:** breaks, debris and glue bonds; later retuned so concrete and brick feel heavy rather than bouncy.
8. **Aether Motion:** cloners and effectors, 21 advanced presets, 5 audio-reactive presets, 10 text effects, laser/fracture/color/image effectors and a reset tool.
9. **Unified hub:** all tools in one Aether tab, settings that save and reset, then global search.
10. **Aether Softbody**, **Aether Fluids** (FLIP + whitewater, then honey, oil, melting and ocean presets), **Aether Particles** (with 10 more complex presets) and **Aether Cloth** (with tearing).
11. **Aether Weaver:** a unified multi-material solver covering everything from sand to inflation. We audited it for feature completeness and added a spreading solver that controls where melting and cracking begin.
12. **Optimization pass** across every solver for speed and efficiency.
13. **Aether Fields:** five growth solvers usable as masks or emitters by any sim; reworked so sims follow fields progressively; connected to every compatible sim.
14. **Aether Track:** the one-click matchmove, then refined for accuracy (lens distortion, zoom, rolling shutter, robust bundle adjustment).
15. **Workflow cleanup:**
    - color-coded *apply to object* versus *scene setup* presets;
    - sims follow animated objects;
    - the "glass torus got a wrecking ball" bug fixed;
    - every preset tested on imported OBJ files;
    - the freeze when an ant model met a melt preset fixed.
16. **Aether MPM:** the state-of-the-art GPU continuum solver, tuned for M-series chips.
17. **Stability and quality:** fixed the crash when converting clouds to mesh; highest-quality presets made genuinely high-detail.

### Phase 3 — Aether Procedural

18. Planned and built a node-based procedural system for Blender: workspace, vertical networks, Tab menu and flags.
19. Fixed the empty-geometry-on-Tab issue, made the layout top-to-bottom, auto-loaded the workspace, and added quality-of-life features.
20. Added seven major missing feature areas, many more popular nodes, hover help on every node and every sim parameter, vertical Tab menus, and drag-onto-wire insertion.
21. Professional parameter layouts across all nodes.

### Phase 4 — Release, legal and showcases

22. **First showcase**, then the **AAA Apple Silicon showcase kit**.
23. **IP cleanup:**
    - removed every reference to other companies' products and trademarks across all add-ons;
    - renamed third-party-derived tool and node names (the cloth/softbody/grain solver is now **Aether Weaver**; the cloner tool is now **Aether Motion**);
    - kept every feature and auto-upgraded old files.
24. **Hand-off package:** one file for an M3 MacBook Pro user. Fixed it so the zip includes every add-on, not just Tessera, and verified that the zip loads every sim and feature.
25. **GitHub:** published at [icyou520/AetherSuite](https://github.com/icyou520/AetherSuite), with source and binaries cleanly separated, checksums, and a 526-line user manual.
26. **Fixes:**
    - Tessera dense-mesh crashes and memory leak;
    - **sims now keep your existing materials.**
27. **MPM showcase**, **Weaver showcase** (with the Weaver Material node, Time Scale and velocities), **Winter showcase** (volume rendering, smoke VDBs, MPM Material and air temperature), and Procedural 1.2.0.
28. **Tested installer v1.0.3**, then the **winter reel upgrade**:
    - cinema-quality melt with chunks;
    - rigid coal and carrot;
    - snow on the branches;
    - blinking lights, embers, the burning tree, depth of field;
    - the GPU rounding fix and the new MPM features.

### Releases

| Version | Notes |
|---|---|
| v1.0.0 | Initial release: 16 add-ons, pure-source repository, binaries separated |
| v1.0.1 | Tessera dense-mesh crash / out-of-memory / freeze fixes; user manual |
| v1.0.2 | Naming cleanup (renamed nodes with auto-upgrade); existing materials preserved. Latest GitHub release |
| v1.0.3 | Weaver/MPM Material nodes, volume rendering, smoke VDB output, Procedural 1.2.0, installer cleans up stale entries. **Full zip: 151,445,119 bytes**, tested end to end, built locally and not yet published |
| next | MPM upgrades from commit `b3847c4` (Heat Attribute, Breaks, Rigid Pieces, Speed Limit, GPU rounding fix) |

---

## 11. Codebase Stats

| Add-on | Version | Python lines | Native lines (C / Obj-C / Metal) |
|---|---|---:|---:|
| Aether Procedural | 1.2.0 | 22,996 | — |
| Tessera (Blender add-on) | 0.6.0 | 14,461 | — |
| Aether Weaver | 1.1.0 | 5,442 | 738 |
| Aether Smoke | 1.0.0 | 4,962 | 1,761 |
| Aether Fluids | 1.0.0 | 4,518 | 1,271 |
| Aether Particles | 1.0.0 | 4,449 | 304 |
| Aether MPM | 1.0.0 | 4,356 | 1,421 |
| Aether Fracture | 1.0.0 | 4,116 | — |
| Aether Cloth | 1.0.0 | 3,867 | 259 |
| Aether Fields | 2.0.0 | 3,735 | — |
| Aether Softbody | 1.0.0 | 3,467 | 398 |
| Aether Motion | 1.0.0 | 3,210 | — |
| Aether Track | 1.0.0 | 2,859 | — |
| Aether Suite (hub) | 1.0.0 | 2,239 | — |
| Aether Splash | 1.0.0 | 1,533 | — |
| Aether Clouds | 1.0.0 | 1,504 | — |
| **Total** | | **87,714** | **6,152** |

Additional numbers:

- **Standalone Tessera engine:** 10,336 lines across 30 modules (analysis, repair, signed-distance-field dual contouring, quad patching, symmetry, UV, bake, LOD), plus a regression and benchmark test suite and a release packager. 12 versions committed.
- **GPU kernels:** 22 Metal compute functions across the smoke and MPM shaders.
- **Presets:** 227+ in total:
  - Smoke 10, Fluids 18, MPM 14, Fracture 11, Cloth 17, Weaver 18, Softbody 16;
  - Particles 18, Splash 17, Clouds 17, Motion 18, Fields 32, Tessera 21.
- **Downloads:** Full zip ~151 MB (mostly bundled Python wheels: OpenCV, SciPy and the mesh libraries); kernels-only zip ~112 KB.
- **Hardware used for every benchmark:** Apple M1 Max, 32-core GPU, 64 GB unified memory, Metal 4, Blender 5.3.

---

## 12. Known Limits and What's Next

- **Apple Silicon only.** The Aether simulation tools need an M-series Mac. Tessera's standalone app also runs on Windows.
- The MPM upgrades (Heat Attribute, Breaks, Rigid Pieces, Speed Limit, GPU rounding fix) are in commit `b3847c4`. They aren't in the v1.0.3 zip yet and haven't been pushed to GitHub.
- Very high MPM resolutions (160+) on wet-snow scenes can still go slightly unstable. The Speed Limit helps, and resolution 112 is the tested sweet spot for the winter scene.
- Procedural dynamics caches don't automatically notice changes to upstream source shapes. Rebake after editing a sim's input geometry.
- `docs/MANUAL.md` still says "15 tools / 150+ nodes" in places and predates Procedural 1.2 and the newest MPM features.
