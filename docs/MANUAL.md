# Aether Suite + Tessera Remesher — Complete User Manual

> **Target Platform:** Blender 5.3 on Apple Silicon (macOS `arm64`, Metal GPU + C/XPBD)
> **Scope:** All 15 Aether Suite add-ons, Tessera Remesher (`remesher_blender`), and the **Aether Procedural** node-graph workflow.

---

## Table of Contents

1. [Getting Started & Unified Hub (`aether_suite`)](#1-getting-started--unified-hub-aether_suite)
2. [Simulation Tools — Reference & Examples](#2-simulation-tools--reference--examples)
   - [2.1 Aether Smoke (Metal GPU Sparse Smoke & Fire)](#21-aether-smoke-metal-gpu-sparse-smoke--fire)
   - [2.2 Aether Fluids (FLIP Liquid + Whitewater)](#22-aether-fluids-flip-liquid--whitewater)
   - [2.3 Aether MPM (Metal GPU Continuum Physics)](#23-aether-mpm-metal-gpu-continuum-physics)
   - [2.4 Aether Fracture (Voronoi Shatter & MPa Glue)](#24-aether-fracture-voronoi-shatter--mpa-glue)
   - [2.5 Aether Cloth (XPBD Fabric & Tearing)](#25-aether-cloth-xpbd-fabric--tearing)
   - [2.6 Aether Weaver (Unified Cloth, Softbody, Sand & Balloons)](#26-aether-weaver-unified-cloth-softbody-sand--balloons)
   - [2.7 Aether Softbody (Tetrahedral XPBD)](#27-aether-softbody-tetrahedral-xpbd)
   - [2.8 Aether Particles (High-Throughput Particle Solver (Live))](#28-aether-particles-high-throughput-pop-solver)
   - [2.9 Aether Splash (Procedural Liquid Crowns & Trails)](#29-aether-splash-procedural-liquid-crowns--trails)
   - [2.10 Aether Clouds (Volumetric OpenVDB Cloudscapes)](#210-aether-clouds-volumetric-openvdb-cloudscapes)
   - [2.11 Aether Motion (Cloners, Fields & Effectors)](#211-aether-motion-cloners-fields--effectors)
   - [2.12 Aether Fields (Surface Growth & Sim-Driving Masks)](#212-aether-fields-surface-growth--sim-driving-masks)
   - [2.13 Aether Track (3D Camera Matchmove & KLT Tracking)](#213-aether-track-3d-camera-matchmove--klt-tracking)
   - [2.14 Tessera Remesher (Mathematical Quad & Feature-Exact Retopology)](#214-tessera-remesher-mathematical-quad--feature-exact-retopology)
3. [The New Procedural Way (`aether_procedural`)](#3-the-new-procedural-way-aether_procedural)
   - [3.1 Why Go Procedural?](#31-why-go-procedural)
   - [3.2 The Auto-Installed `Aether Procedural` Workspace](#32-the-auto-installed-aether-procedural-workspace)
   - [3.3 Network Editor Hotkeys & Flags](#33-network-editor-hotkeys--flags)
   - [3.4 Core Node Families (150+ Nodes)](#34-core-node-families-150-nodes)
   - [3.5 Aether Script (AX) Reference](#35-aether-script-ax-reference)
   - [3.6 Running Simulations Inside the Graph (`Dynamics Network` & Bridges)](#36-running-simulations-inside-the-graph-dop-network--bridges)
   - [3.7 Four Step-by-Step Procedural Recipes](#37-four-step-by-step-procedural-recipes)
4. [End-to-End Multi-Sim Production Pipelines](#4-end-to-end-multi-sim-production-pipelines)
5. [Performance Tuning & Troubleshooting](#5-performance-tuning--troubleshooting)

---

## 1. Getting Started & Unified Hub (`aether_suite`)

After installing (via the one-click `Install_Aether_Suite.command` from Releases or `./scripts/install_from_source.command`), open **Blender 5.3**:

- Press **`N`** in the **3D Viewport** to open the right-hand sidebar:
  - **`Aether` tab** — Unified hub (`aether_suite`) hosting all simulation tools, quick preset launchers, global search, cross-tool **Sim Bridge**, and the **Bake Manager**.
  - **`Tessera` tab** — Mathematical quad & feature-exact retopology panel (`remesher_blender`).
- Click the **`Aether Procedural`** workspace tab in Blender’s top bar to enter the full vertical procedural node-graph workspace.

### Core Features in the `Aether` Hub
1. **Tool Switcher & One-Click Presets:** Every simulation add-on includes curated real-world demo presets that build ready-to-simulate scenes (emitters, colliders, lighting, and shaders) in one click. Start from a preset to see how emitters/colliders are tagged, then swap in your own hero geometry.
2. **Global Search:** Search any preset, solver, or operator across all 15 Aether tools from one bar.
3. **Bake Manager (`aether_suite/bakes.py`):** Lists every active simulation cache in your `.blend` file (OpenVDB sequences, mesh caches, particle caches), shows disk usage, and lets you re-bake or purge stale caches in one place.
4. **Sim Bridge (`aether_suite/bridge.py`):** Freezes any Aether simulation output on the current frame into clean geometry and hands it directly to another Aether tool:
   - **Supported Sources:** `Fluids: Liquid`, `Smoke: Volume` (meshed at a density threshold), `Particles`, `Cloth`, `Weaver`, `Softbody`, `Fracture: Pieces`, `Motion: Clones`, `Splash: Painted Liquid`.
   - **Supported Targets:** `Fracture: Break It`, `Weaver` (`Cloth`, `Balloon`, `Softbody`, `Grains`, `Rigid Pieces`, `Fluid`, `Collider`), `Cloth` (`Cloth`, `Collider`), `Softbody` (`Soft`, `Collider`), `Fluids` (`Liquid Volume`, `Emitter`, `Melt`, `Collider`), and more.

> **Apple Silicon Tip:** Enable **Cycles → Metal** in *Edit → Preferences → System → Cycles Render Devices* and use **AgX (Punchy)** in *Render Properties → Color Management* for crisp fire/lava emissive roll-off and volumetric contrast.

---

## 2. Simulation Tools — Reference & Examples

### 2.1 Aether Smoke (Metal GPU Sparse Smoke & Fire)
**Engine:** Native Apple Metal GPU sparse fluid solver (`aether_metal.mm` + `aether_smoke.metal`) exporting `.vdb` OpenVDB sequences.

- **Physical Units:** All parameters use real-world units: domain size in meters, temperature in °C (`20 °C` ambient, `-78 °C` dry ice, `850 °C` wood fire), wind in `m/s`, and smoke lifetime in seconds.
- **Micro-Solvers:**
  - `turbulence` (`m/s²`) & `turb_size_m` — Large rolling billows modulated by cooling.
  - `disturbance` (`m/s²`) & `disturb_size_m` — Crisp cauliflower folds concentrated on density gradients `|∇density|`.
  - `shredding` (`m/s²`) — Tears hot flames along temperature gradients `∇T` into sharp licking tongues.
  - `vorticity` — Speed-adaptive vortex confinement swirl.
  - `wisp_sharpen` (`0..1`) — Keeps thin curling smoke filaments sharp while clearing muddy haze.
- **Built-in Presets (10):**
  `CAMPFIRE`, `CIGARETTE`, `EXPLOSION`, `OIL_FIRE`, `DRY_ICE`, `STEAM_JET`, `ROCKET_PLUME`, `CANDLE_SNUFF`, `DUST_IMPACT`, `SCIFI_PLASMA`.

#### Example: Fast Hero Explosion
1. Open **3D Viewport → Sidebar (`N`) → Aether → Smoke**.
2. Choose preset **`Explosion / Fireball Mushroom`** (`EXPLOSION`).
3. Set **Quality** to `64` (fast look-dev, ~100 FPS on M1 Max) and bake frames `1–60` to preview timing and camera framing.
4. Increase **Quality** to `128` or `192`, raise **Disturbance** slightly for finer mushroom-cap cauliflower detail, and re-bake.
5. Render in Cycles Metal — the auto-wired Principled Volume shader uses the `density`, `temperature`, and `flame` OpenVDB grids automatically.

---

### 2.2 Aether Fluids (FLIP Liquid + Whitewater)
**Engine:** Compiled C FLIP/PIC liquid kernel (`flip.c`) with adaptive surface meshing and secondary foam, spray, and bubble whitewater emitters.

- **Key Presets (18+):**
  - **Liquids & Splashes:** `DAM_BREAK`, `DROP_SPLASH`, `FOUNTAIN`, `WAVE_TANK`, `RIVER_ROCKS`, `CITY_WAVE`.
  - **Viscous & Melting:** `HONEY_DRIZZLE`, `OIL_POUR`, `SLIME_DROP`, `CHOCOLATE_MELT`, `ICE_CREAM_MELT`, `WAX_MONKEY`, `LAVA_FLOW`.
  - **Coastal & Ocean:** `OCEAN_SWELL`, `BEACH_BREAK`, `ROCKY_COAST`, `STORM_PIER`.
- **Workflow Tips:**
  - Start on **`PREVIEW`** quality to verify domain bounds, emitter flow rate, and collider leaks; switch to **`HIGH`** or **`ULTRA`** for final meshing.
  - Give colliders clean thickness (avoid single-sided zero-thickness planes for fast-moving water).

#### Example: Melting Chocolate Over a Prop
1. Place a hero mesh (e.g., a sphere or pastry) at the origin.
2. Open **Aether → Fluids**, select preset **`CHOCOLATE_MELT`** (or tag your custom mesh as a **Melt** source and the prop as a **Collider**).
3. Dial **Viscosity** higher for thicker ganache folds; set `Frame End = 120`.
4. Click **Simulate / Bake**. Scrub the timeline to verify thick ribbons folding over the collider, then switch to **High** quality and re-bake.

---

### 2.3 Aether MPM (Metal GPU Continuum Physics)
**Engine:** Native Apple Metal GPU MLS-MPM solver (`mpm_metal.m` + `mpm_kernels.metal`) with unified CPU/GPU shared memory buffers. Ideal for materials that deform plastically, fracture, melt, or mix in a single domain.

- **Key Presets (14):**
  `SNOWBALL`, `SAND_PILE`, `DAM_BREAK`, `HONEY_COIL`, `JELLY_DROP`, `METAL_CRUSH`, `MUD_SLIDE`, `LAVA_FLOW`, `CHOCOLATE_MELT`, `MATERIAL_MIX`, `BRITTLE_SMASH`, `CLAY_SPLAT`, `TOOTHPASTE`, `ULTRA`.
- **Why MPM vs. FLIP or Softbody?**
  - Use **MPM** when a material transitions state (cooling lava crusting over molten core, melting chocolate, wet mud, crushing ductile metal, smashing brittle snowballs, or **two different materials interacting** in `MATERIAL_MIX`).
  - Colliders support `SLIP`, `STICKY`, and `SLIDE` boundary modes plus optional **thermal heating** (`heats`, `temperature`, `heat_rate`) to melt solids on contact!

#### Example: Cooling Lava Flow Over Terrain
1. Open **Aether → MPM** and launch **`LAVA_FLOW`**.
2. Notice the emitter spawns hot particles whose **Temperature** drives both viscosity (molten fluid → stiff crust as it cools) and blackbody emission in the shader.
3. Adjust **Cooling** (`ambient_temp` / `cooling`) to control how quickly dark basalt crust forms over glowing orange veins.
4. Preview at `PREVIEW` resolution (`64`), then bump to `HIGH`/`ULTRA` for final bake.

---

### 2.4 Aether Fracture (Voronoi Shatter & MPa Glue)
**Engine:** Voronoi volumetric cell cutter with real-world **MPa glue bond strength** constraints, anchored foundation pieces, and automatic secondary debris/dust spawning on cracked seams.

- **Key Presets (11):**
  `CONCRETE_WALL`, `BRICK_WALL`, `GLASS_PANE`, `WOOD_PLANK`, `MARBLE_COLUMN`, `CONCRETE_BLAST`, plus material profiles (`CONCRETE`, `BRICK`, `GLASS`, `WOOD`, `MARBLE`).
- **Workflow Tips:**
  - **Anchored Base:** Bottom pieces are automatically pinned so walls and columns remain standing until an impactor exceeds the MPa glue threshold.
  - **Glue Strength:** Higher MPa = large chunky slabs that stay fused; lower MPa = finer crumbling cascades.
  - **Secondary Debris:** Automatically emits micro-rubble particles along newly broken glue seams.

#### Example: Concrete Wall Impact
1. Open **Aether → Fracture** and select **`CONCRETE_WALL`**.
2. Adjust **Piece Count** (e.g., `150–300`) and **Debris** multiplier.
3. Position or animate the impactor object smashing into the center of the wall.
4. Click **Simulate** — Aether Fracture cuts Voronoi cells, builds inter-piece MPa glue constraints, bakes rigid-body physics, and populates cracked-seam debris.

---

### 2.5 Aether Cloth (XPBD Fabric & Tearing)
**Engine:** Compiled C XPBD cloth kernel (`cloth.c`) with aerodynamic wind lift/drag, signed-distance-field (SDF) collisions, self-collision, strain visualization, and stress-based tearing.

- **Key Presets (17):**
  - **Scenes:** `FLAG`, `STORM_SHRED`, `TABLECLOTH`, `SILK_DRAPE`, `CAPE`, `CURTAIN_RIP`, `CANNONBALL`, `BLADE_SLASH`, `PAPER_TEAR`, `RUBBER_BURST`.
  - **Material Profiles:** `SILK`, `COTTON`, `DENIM`, `LEATHER`, `RUBBER`, `PAPER`, `PLASTIC`.

#### Example: Blade Slash / Tearing Curtain
1. Open **Aether → Cloth** and run **`CURTAIN_RIP`** or **`BLADE_SLASH`**.
2. Adjust **Tear Strain** (lower = tears more easily under tension) and **Wind** turbulence.
3. For custom garments: assign a vertex group for **Pin** vertices, tag your character mesh as a **Collider**, choose a fabric profile (`SILK`, `DENIM`, `LEATHER`), and click **Simulate**.

---

### 2.6 Aether Weaver (Unified Cloth, Softbody, Sand & Balloons)
**Engine:** Compiled C unified XPBD multi-physics kernel (`weaver.c`) where **cloth, pressurized balloons, softbodies, granular sand, hair strands, rigid pieces, and fluids all interact in a single solver pass**.

- **Key Presets (18):**
  `SAND_DUMP`, `SAND_CASTLE`, `SAND_HAMMOCK`, `BALLOON_POP`, `PILLOWS`, `JELLY`, `HAIR`, `WAX_MELT`, `CRUMBLE_WALL`, `CLOTH_BURN`, `AIR_DANCER`, `SHRINK_WRAP`, `TABLECLOTH`, `GOO_TRAMPOLINE`, `WATER_BALLOON`, plus `CLOTH`, `BALLOON`, `PILLOW`.

#### Example: Sand Pouring Into a Cloth Hammock
1. Open **Aether → Weaver** and launch **`SAND_HAMMOCK`**.
2. The cloth hammock and thousands of granular sand particles solve together — the fabric sags realistically under the shifting weight of the sand pile.
3. Try enabling **Tearing** or lowering hammock stitch strength to make the hammock rip open mid-pour and spill the sand!

#### Mixed materials in Aether Procedural
Inside a `Dynamics Network`, route each `Sim Object` through a **`Weaver Material`** node before the `Aether Weaver Solver`. Each Weaver Material picks its own preset (Cloth, Jelly, Sand, Goo, ...) plus optional overrides (0 keeps the preset value), so different objects can be cloth, soft body, grains and fluid in one coupled solve. Objects without a Weaver Material use the solver's own Type/Preset. Sim Object velocities are applied as the initial motion, and the solver's **Time Scale** slows simulated time per frame (0.4 = 40% speed).

#### MPM Material, melting and air temperature
`Aether MPM Solver` works the same way with the **`MPM Material`** node: each object gets its own material (Wet Snow, Rubber, Honey, ...), output (Mesh / Surface / Points) and optional overrides: Stiffness (Young's modulus; Wet Snow needs ~1 MPa to stand under its own weight), Density, starting Temperature, Melting (on/off, point, width, liquid viscosity) and Heat Pickup. The solver's **Air** group sets the air temperature (0.5 is the melting point) and how fast the air heats or cools surfaces. Surface output carries a per-point `temperature` attribute for shading (e.g. dry snow to wet slush). Heat reaches the interior through the grid, so melt speed depends on resolution and on the densest material in the solve: tune with a low-res bake.

#### Smoke and fire volumes
`Aether Smoke Solver` exposes **Overrides** (emission density, fuel, temperature, smoke lifetime, wind; 0 keeps the preset) and an **Import** mode: *Volume* keeps the per-frame OpenVDB files (density + flame grids) in the dynamics cache and passes them downstream as a `vdb_file` detail; *Points* samples the grids into points. Use `Use Deforming Geometry` on the emitter Sim Object for moving emitters (burn fronts).

A **Geometry container renders volumes**: when its output carries a `vdb_file` detail (or in-memory VDBs from `VDB from Polygons` etc.), it creates a companion Volume object next to its mesh. Put a `Material` node after the import to set the volume shader (Principled Volume reading the `density` and `flame` attributes). `Time Shift` with `$F + N` in front of a Dynamics Import gives a sim pre-roll.

---

### 2.7 Aether Softbody (Tetrahedral XPBD)
**Engine:** Compiled C tetrahedral XPBD volume-preserving solver (`xpbd.c`) for squishy, bouncy, and plastic-deforming solids.

- **Key Presets (16):**
  - **Scenes:** `JELLO_DROP`, `RUBBER_BOUNCE`, `SILICONE_RAMP`, `FOAM_CUSHION`, `GUMMY_STACK`, `HANGING_JELLY`, `CLAY_SQUASH`, `FLESH_DRAPE`, `BALLOON`.
  - **Materials:** `JELLO`, `GUMMY`, `SILICONE`, `RUBBER`, `FOAM`, `FLESH`, `CLAY`.

#### Example: Bouncy Gummy Stack
1. Open **Aether → Softbody**, pick **`GUMMY_STACK`**, and bake frames `1–120`.
2. Tune **Stiffness** (higher = firmer rubber, lower = wobbly jello) and **Volume Preservation** (keeps the mesh from collapsing flat on impact).

---

### 2.8 Aether Particles (High-Throughput Particle Solver (Live))
**Engine:** Compiled C particle engine (`particle_ops.c`) supporting millions of particles with vortex/curl/turbulence fields, orbital attractors, SDF surface bounce/stick collisions, and age-driven trails.

- **Key Presets (18+):**
  `SPARKS`, `FIREWORKS`, `MAGIC`, `SNOW`, `RAIN`, `DISINTEGRATE`, `SWARM`, `TORNADO`, `CONFETTI`, `GALAXY`, `SPARKLER`, `CROSSETTE`, `COMET`, `BLACK_HOLE`, `METEOR_STORM`, `LEAF_DEVIL`, `SPRINKLER`, `FIZZ`.

#### Example: Gravitational Black Hole Swirl
1. Open **Aether → Particles** and select **`BLACK_HOLE`**.
2. Adjust **Birth Rate**, **Swirl / Orbital Pull**, and **Particle Lifetime**.
3. Bake and render with velocity-stretched glowing instances or motion blur for cinematic accretion-disk streaks.

---

### 2.9 Aether Splash (Procedural Liquid Crowns & Trails)
**Engine:** Non-destructive Blender Geometry Nodes liquid generator — zero simulation wait time, art-directable along any curve or impact point.

- **Key Presets (17):**
  `WATER_POUR`, `LONG_STREAK`, `DROPLET_TRAIL`, `HONEY_DRIZZLE`, `CHOCOLATE_POUR`, `SLIME_STRAND`, `PAINT_STROKE`, `IMPASTO`, `PAINT_DRIPS`, `WET_STREAK`, `BLOOD_SMEAR`, `MILK_CROWN`, `WATER_CROWN`, `COFFEE_SPLASH`, `PAINT_SPLAT`, `INK_SPLATTER`, `LAVA_BLOB`.

#### Example: Art-Directable Liquid Splash
1. Add or draw a 3D Bezier/Poly **Curve** in the viewport along the trajectory you want liquid to fly.
2. Select the curve, open **Aether → Splash**, pick **`WATER_CROWN`** or **`LONG_STREAK`**, and click **Create Splash**.
3. Edit curve control points live in Edit Mode — the mesh droplets, crown tendrils, and liquid ribbons update interactively.

---

### 2.10 Aether Clouds (Volumetric OpenVDB Cloudscapes)
**Engine:** Fast NumPy volumetric density & anvil/cumulus sculptor writing clean OpenVDB `.vdb` volumes ready for Cycles/EEVEE.

- **Key Presets (17):**
  `FAIR_CUMULUS`, `BIG_CUMULUS`, `TOWER`, `ANVIL`, `OVERCAST`, `STRATOCU`, `MACKEREL`, `RIPPLES`, `CIRRUS`, `RAIN_LAYER`, `LENTICULAR`, `MAMMATUS`, `GROUND_FOG`, `MIST`, `CARTOON`, `WISPY_CUMULUS`, `STORM_WALL`.

#### Example: Hero Cumulonimbus Sky
1. Open **Aether → Clouds**, choose **`BIG_CUMULUS`** or **`ANVIL`**.
2. Set **Resolution** to `64–96` for look-dev or `160+` for close-ups, adjust **Seed** for variations, and click **Add Cloud**.
3. Pair with a Cycles **Nishita Sky Texture** and `Volume Bounces = 4–8` for realistic silver-lining multiple scattering.

---

### 2.11 Aether Motion (Cloners, Fields & Effectors)
**Engine:** Parametric instancing cloners (Grid, Radial, Linear, Spline, Surface), falloff fields, audio-reactive drivers, and procedural fracture/effector rigs.

- **Key Presets (18+):**
  `WAVE_GRID`, `FALLOFF_REVEAL`, `NOISE_FIELD`, `RADIAL_BLOOM`, `PARTICLE_FOUNTAIN`, `SURFACE_AIM`, `MAGNET_RIPPLE`, `SPLINE_HELIX`, `TOWER_ASSEMBLY`, `EMBER_STORM`, `DNA_HELIX`, `EQUALIZER_CITY`, `SHOCKWAVE`, `SPIRAL_GALAXY`, `DOMINO_RUN`, `KINETIC_RAIN`, `TORNADO`, `FIREWORKS`.

#### Example: Radial Shockwave Title Rig
1. Open **Aether → Motion** and launch **`SHOCKWAVE`** or **`FALLOFF_REVEAL`**.
2. Scrub the timeline — clones scale, lift, and rotate dynamically as the spherical effector wave passes through the grid.
3. Swap the prototype object inside the cloner collection to drive your own custom logos, tiles, or sci-fi panels.

---

### 2.12 Aether Fields (Surface Growth & Sim-Driving Masks)
**Engine:** Mesh-surface differential growth, geodesic front propagation (`SPREAD`), Gray-Scott reaction-diffusion (`REACTION`), heat/melt diffusion, wetmaps, cracking, and procedural vine/root/crystal geometry synthesis.

- **Key Presets (32):**
  - **Sim-Driving Fronts:** `FIRE_FRONT`, `BURN_AWAY`, `GROWTH`, `MELT_WAVE`.
  - **Reaction-Diffusion:** `CORAL`, `SPOTS`, `MAZE`, `CELLS`.
  - **Thermal & Wetness:** `MELT`, `HOT_SURFACE`, `TORCH`, `RAIN`, `DRIPS`, `RIVULETS`.
  - **Fracture & Decay:** `IMPACT`, `CRACK_DUST`, `DRY_EARTH`, `MOULD`, `RUST`, `DIRT`, `MOSS`, `SNOW`.
  - **Organic Geometry:** `IVY`, `CREEPER`, `TENDRILS`, `ROOTS`, `VEINS`, `MYCELIUM`, `FROST`, `LICHEN`, `LIGHTNING`, `SCALES`.
- **Superpower — Cross-Sim Masking:** Every baked Field layer writes an animated vertex attribute (`COVERED`, `FRONT`, `PATTERN`) that **Aether Smoke, Particles, Cloth, Weaver, Fluids, and MPM** can read directly as an emission, tearing, or melting mask!

#### Example: Animated Ivy Growing Over a Statue
1. Select any mesh, open **Aether → Fields**, add a new layer with preset **`IVY`**.
2. Place a seed point near the base of the mesh (or use the default seed) and click **Bake Field** for frames `1–120`.
3. Click **Generate Geometry → Vines** to synthesize branching 3D ivy stems and leaves that grow smoothly along the mesh surface.

---

### 2.13 Aether Track (3D Camera Matchmove & KLT Tracking)
**Engine:** Bundled OpenCV 4.10 KLT optical-flow feature tracker + Structure-from-Motion (SfM) + Bundle Adjustment (BA) solver producing an animated Blender 3D Camera and sparse 3D point cloud.

#### Step-by-Step Camera Matchmove Workflow
1. Open **3D Viewport → Sidebar (`N`) → Aether → Track** (or the `Aether Track` panel).
2. Load your video footage (`.mp4`, `.mov`, or image sequence) and verify frame range & sensor/focal length estimate.
3. Click **`Track Camera`** — Aether Track detects salient corners, tracks features across frames with forward-backward consistency, estimates camera intrinsics/extrinsics via Essential Matrix / Homography degeneracy checks, and refines poses with Bundle Adjustment.
4. Select 3 or more reconstructed 3D track points lying on the ground plane and click **`Floor from Selected Points`** to orient the world floor to `Z = 0`.
5. Select 2 track points with a known real-world distance (e.g., doorway height = `2.1 m`) and click **`Set Real Distance`** so physics gravity (`9.81 m/s²`) matches your footage scale.
6. Click **`Look Through Camera`** to verify 3D lock against the background plate, then drop Aether sims directly onto the solved ground plane! Use **`Export Camera`** when handing off to other apps.

---

### 2.14 Tessera Remesher (`remesher_blender`)
**Engine:** Self-contained diagnosis-driven mathematical quad & feature-exact retopology engine (`remesher/` + bundled `PyMeshLab`, `Instant Meshes`, `SciPy`, `Manifold3D`, `PyMeshFix`, `xatlas`, `Trimesh`, `Pillow`).

- **Built-in Presets (21):**
  - **General:** `SMART_AUTO` (Recommended), `AI_MESH_FIXER` (for Meshy/Tripo/Rodin scans), `SCAN_CLEANUP`, `PRINT_3D`, `KITBASH_SEPARATE`.
  - **Game Assets:** `GAME_ULTRA_LOW`, `GAME_INDIE`, `GAME_PROP`, `GAME_HERO`, `GAME_UNREAL` (DirectX normal maps).
  - **Hard-Surface:** `HS_DRAFT`, `HS_GAME_EXACT`, `HS_SUBD_CLEAN`, `HS_AAA_HERO`.
  - **Characters & Film SubD:** `CHAR_LOW`, `CHAR_GAME`, `CHAR_CREATURE`, `CHAR_AAA`, `SUBD_BALANCED`, `SUBD_AAA`, `AAA_MAX_FIDELITY`.
- **Feature Preservation:** Automatically respects **Marked Sharp edges**, **Edge Creases**, **UV Seams**, **Material Boundaries**, **Vertex Group Density Painting**, **Grease Pencil/Curve Flow Guides**, and transfers **PBR Textures + Rig/Bone Weights**.

#### Example: One-Click Clean Quad Retopology
1. Select a messy high-poly sculpt, boolean kitbash, or AI-generated mesh.
2. Open **3D Viewport → Sidebar (`N`) → Tessera**.
3. Pick a preset (e.g., **`Smart Auto`** or **`Hard-Surface SubD Clean`**) and set **Target Faces** (e.g., `2500`–`8000`).
4. *(Optional)* Click **Paint Edge Labels** or mark sharp edges in Edit Mode to lock critical panel lines and silhouette creases.
5. Click **Remesh** — Tessera analyzes holes/non-manifold edges/symmetry, evaluates multiple candidate quad solvers (`quad_field`, `quad_patch`, `quad_field_intrinsic`, `quad_adaptive`), selects the lowest-error winner, heals poles, unwraps quad-preserving UVs, bakes maps, and generates LODs asynchronously without freezing Blender!

---

## 3. The New Procedural Way (`aether_procedural`)

### 3.1 Why Go Procedural?
Traditional destructive modeling & one-off simulation setups force you to redo work whenever a client asks to *"make the terrain 20% steeper, change the rock density, or adjust bevel width."*

**Aether Procedural** brings a true **vertical, top-to-bottom procedural node graph** inside Blender 5.3 with:
- **150+ native procedural nodes** across `Scene`, `Geometry`, `Terrain`, `VDB`, `Fields`, and `Dynamics`.
- **Vectorized NumPy Geometry & Aether Script (AX)** — write concise script expressions (`@P.y += noise(@P * 2.0) * 0.5;`) that execute across tens of thousands of points in milliseconds.
- **Direct Cross-Sim Integration** — wire procedural masks, terrain, and fractured meshes straight into all **8 native Aether physics solvers** inside a `Dynamics Network`, or call Blender’s own Modifiers, Geometry Nodes, and **Tessera Remesh** mid-graph!

---

### 3.2 The Auto-Installed `Aether Procedural` Workspace
On startup, `aether_procedural` automatically installs an **`Aether Procedural`** workspace tab right in Blender’s top tab bar:

```text
+-----------------------------------+---------------------------+
|                                   |      Parameter Pane       |
|                                   |  (Selected node sliders,  |
|            3D Viewport            |   Aether Script editor,   |
|         (Live cooked mesh)        |   About / Help tooltips)  |
|                                   +---------------------------+
|                                   |     Network Editor        |
|                                   |  (Top-to-bottom vertical  |
|                                   |   node graph)             |
+-----------------------------------+---------------------------+
|                         Timeline / Playbar                    |
+---------------------------------------------------------------+
```

- **Scene View (Left ~58%)** shows the live geometry produced by whichever node carries the **Display Flag** (blue).
- **Parameter Pane (Top-Right)** updates immediately when you click any node in the graph, displaying artist-friendly hover tooltips and a built-in node guide.
- **Network Editor (Bottom-Right)** displays your vertical node graph. Double-click a `Geometry`, `Subnetwork`, or `Dynamics Network` node (or press `I` / `Enter`) to **dive inside**; press `U` to step **up** one level.

---

### 3.3 Network Editor Hotkeys & Flags

| Shortcut | Action |
|---|---|
| **`Tab`** | Open fuzzy **Tab Menu** to search & insert any node (with live hover descriptions) |
| **`I`** / **`Enter`** / **Double-Click** | **Dive inside** a Geometry, Subnetwork, or `Dynamics Network` |
| **`U`** | Go **Up** one network level |
| **`R`** | Toggle **Display Flag** (blue — what you see in the 3D Viewport) |
| **`T`** | Toggle **Render Flag** (purple — what outputs at render time) |
| **`E`** | Toggle **Template Flag** (pink — reference wireframe overlay in viewport) |
| **`Q`** | Toggle **Bypass Flag** (yellow — temporarily skip a node without rewiring) |
| **`Middle-Mouse`** | **Node Info Popup** — inspect point/prim counts, attributes, bounds & cook time |
| **`P`** | Toggle Parameter Pane |
| **`L`** | Auto-layout network cleanly top-to-bottom |
| **`H`** | Home / Frame entire graph |
| **`Y`** | **Wire Cut** tool (drag across wires to sever) |
| **`Backspace`** / **`Ctrl+X`** | Delete selected node(s) and **auto-reconnect** upstream wire to downstream |
| **`Shift+M`** | Quick **Merge** selected nodes |
| **`Shift+N`** | Quick **Null** (`OUT_*` clean output marker) |
| **`Shift+R`** | **Swap** a node’s first two inputs |
| **`Shift+O`** | Wrap selected nodes in a **Network Box** |
| **`C`** | Open **Node Color** palette |
| **`Shift+U`** | Disconnect selected node from wires |
| **`Alt + Drag`** | Duplicate node |
| **`Ctrl+F`** | Find node in graph |
| **`F1`** | Open full **Node Help** card for the hovered/selected node |

> **Geometry Spreadsheet:** Inspect exact numeric values of `@P`, `@N`, `@Cd`, `@pscale`, groups, and custom point/prim/detail attributes at any node via the built-in Geometry Spreadsheet panel.

---

### 3.4 Core Node Families (150+ Nodes)

| Family | Key Nodes |
|---|---|
| **Scene** | `Geometry`, `Null`, `Camera`, `Light`, `Sticky Note` |
| **Generate** | `Box`, `Grid`, `Sphere`, `Tube`, `Torus`, `Circle`, `Line`, `Font`, `Curve`, `Platonic Solids` |
| **Core & Instancing** | `Null`, `Dot`, `Merge`, `Switch`, `Output`, `Transform`, `Scatter`, `Copy to Points`, `Copy to Curves`, `Copy and Transform`, `Pack`, `Unpack`, `Object Import` |
| **Modeling & Deform** | `Extrude`, `Bevel`, `Reduce`, `Fill Holes`, `Bridge`, `Divide`, `Convert Line`, `Convex Hull`, `Subdivide`, `Fuse`, `Clean`, `Normal`, `Facet`, `Reverse`, `Noise Displace`, `Inflate`, `Smooth`, `Bend`, `Twist`, `Lattice`, `Resample`, `Sweep`, `Wire`, `Boolean`, `Solidify`, `Mirror`, `Clip`, `Carve`, `Ray`, `Point Deform`, `Path Deform`, `Point Relax`, `Match Size`, `Shortest Path`, `Expand 2D`, `Ends`, `UV Project`, `UV Transform`, `Orient Along Curve`, `Material Fracture` |
| **Attributes & Groups** | `Attribute Script`, `Attribute Create`, `Attribute Randomize`, `Attribute Noise`, `Attribute Adjust`, `Attribute Ramp`, `Attribute Promote`, `Attribute Transfer`, `Attribute Blur`, `Attribute Copy`, `Attribute Delete`, `Color`, `Measure`, `Connectivity`, `Sort`, `Trail`, `Group Create`, `Group Expression`, `Remove Group`, `Delete`, `Material` |
| **Terrains** | `Terrain`, `Terrain Noise`, `Terrain Erode`, `Terrain Feature Mask`, `Terrain Scatter`, `Convert Terrain` |
| **VDB Volumes** | `VDB from Polygons`, `VDB Smooth`, `VDB Reshape`, `VDB Combine`, `Convert VDB`, `Points from Volume`, `Volume Script` |
| **Flow, Loops & Solvers** | `File`, `Time Shift`, `Subnetwork`, `Subnet Input`, `Block Begin`, `For-Each Loop`, `Prev Frame`, `Geometry Solver`, `Reset Geometry Solver` |
| **Aether Fields & Shaders** | `Field Layer`, `Attribute from Field`, `Growth Geometry`, `Bake Field`, `Sim Mask Export`, `Shader Attribute`, `Auto-Wire Shader Attributes` |
| **Blender & Tessera Bridges** | `Blender Modifier`, `Geometry Nodes`, `bmesh Op`, `Tessera Remesh`, `Remesh` |
| **Dynamics & Aether Solvers** | `Dynamics Network`, `Dynamics Import`, `Sim Object`, `Static Object`, `File Cache`, `Bake Simulation`, `Aether Smoke Solver`, `Aether Fluids Solver`, `Aether MPM Solver`, `Aether Fracture Solver`, `Aether Cloth Solver`, `Aether Weaver Solver`, `Weaver Material`, `MPM Material`, `Aether Softbody Solver`, `Aether Particles Solver`, `Gravity Force`, `Particle Wind` |

---

### 3.5 Aether Script (AX) Reference

Add an **`Attribute Script`** (`Tab → Attribute Script`) to manipulate geometry with concise C-like expressions compiled straight to vectorized NumPy!

#### Common Built-In Attributes & Variables
- **Vectors (`v@`):** `@P` (position), `@N` (normal), `@Cd` (color RGB), `@v` (velocity), `@up`, `@uv`, `@rest`, `@scale`
- **Quaternions (`p@`):** `@orient`, `@rot`
- **Floats (`f@`):** `@pscale` (uniform copy scale), `@Frame`, `@Time`, `@TimeInc`
- **Integers (`i@`):** `@ptnum` (point index), `@numpt` (total points), `@primnum`, `@numprim`, `@id`, `@class`, `@copynum`
- **Explicit Type Prefixes:** `f@my_float`, `i@my_int`, `v@my_vec`, `s@my_str`, `p@my_quat`

#### Spare Parameter Channels (Interactive Sliders!)
Use `chf("amp")`, `chi("count")`, `chv("offset")`, or `chs("label")` inside your snippet, then click **`Create Spare Parameters`** — sliders appear automatically right below the code box!

#### Useful Built-In Functions
- **Math & Remap:** `fit(v, omin, omax, nmin, nmax)`, `fit01(v, a, b)`, `fit11(v, a, b)`, `clamp(v, lo, hi)`, `lerp(a, b, t)`, `sin`, `cos`, `abs`, `pow`, `sqrt`, `length`, `normalize`, `dot`, `cross`, `distance`, `dihedral`
- **Noise:** `noise(pos)`, `anoise(pos)`, `curlnoise(pos)`
- **Vectors & Colors:** `set(x, y, z)`
- **Topology & Groups:** `addpoint(0, pos)`, `addprim(0, "poly", pts)`, `removepoint(0, @ptnum)`, `removeprim(0, @primnum)`, `setpointgroup(0, "hot", @ptnum, 1)`

#### Ready-to-Use Aether Script Snippets

**1. Animated Ripple + Color Ramp by Height:**
```c
float d = length(set(@P.x, @P.y, 0.0));
float amp = chf("amplitude");
float freq = chf("frequency");
@P.z += sin(d * freq - @Time * 4.0) * amp * exp(-d * 0.25);
float h = fit(@P.z, -amp, amp, 0.0, 1.0);
@Cd = lerp(set(0.05, 0.15, 0.35), set(0.95, 0.45, 0.10), h);
```

**2. Randomize Scale & Spin Before `Copy to Points`:**
```c
float r = fit01(noise(@P * 3.7 + 11.3), 0.4, 1.6);
@pscale = r * chf("global_scale");
@N = normalize(set(noise(@P + 1.0) - 0.5, noise(@P + 5.0) - 0.5, 0.0));
```

**3. Cull Points Below a Slope or Height Threshold:**
```c
if (@P.z < chf("min_height")) {
    removepoint(0, @ptnum);
}
```

---

### 3.6 Running Simulations Inside the Graph (`Dynamics Network` & Bridges)

You can drive **every Aether simulation** directly inside the procedural graph:

1. **Procedural Geometry → Aether Sim (`Dynamics Network`):**
   - Drop a `Dynamics Network`, dive inside (`I`), wire a `Sim Object` (pointing to your geometry output) and `Static Object` (for colliders) into any of the **8 native Aether Solvers** (`Aether Smoke Solver`, `Aether MPM Solver`, `Aether Fluids Solver`, `Aether Cloth Solver`, `Aether Weaver Solver`, `Aether Softbody Solver`, `Aether Particles Solver`, `Aether Fracture Solver`), add `Gravity Force` / `Particle Wind`, and attach a `File Cache` / `Bake Simulation` node.
   - Outside the Dynamics Network, bring results back into geometry with `Dynamics Import` so you can post-process, smooth, or transfer attributes procedurally!
2. **Procedural Masks → Standalone Sims (`Sim Mask Export`):**
   - Compute any procedural attribute (slope, curvature, noise, distance, or `Field Layer`), wire it into **`Sim Mask Export`**, and reference that attribute inside Aether Smoke/Particles/Cloth/MPM emission or tear masks.
3. **Shader Wiring (`Shader Attribute` + `Auto-Wire Shader Attributes`):**
   - Export `@Cd`, `@temperature`, `@age`, or custom `f@wear` attributes directly to Blender Mesh Attributes and auto-wire them into Principled BSDF nodes!
4. **Mid-Graph Blender & Tessera Nodes:**
   - Need a quick clean quad mesh halfway through a VDB boolean graph? Drop **`Tessera Remesh`** right between `Convert VDB` and `Attribute Script`!

---

### 3.7 Four Step-by-Step Procedural Recipes

#### Recipe A — Eroded Alpine Terrain + Scattered Boulders
1. Switch to the **`Aether Procedural`** workspace tab and dive into the default `Geometry` node (`I`).
2. Press `Tab` and build this vertical chain:
   - **`Terrain`** (`res_x = 128`, `res_y = 128`, `size = 20`)
   - → **`Terrain Noise`** (set amplitude & octaves for dramatic ridges)
   - → **`Terrain Erode`** (`iterations = 35` — carves hydraulic gullies & sediment fans)
   - → **`Terrain Feature Mask`** (mask gentle slopes `0°–28°` for boulder placement)
   - Branch 1: → **`Convert Terrain`** → **`Attribute Script`** (color snow peaks white, rock slopes grey, valleys moss using `@P.z` and `@N.z`) → **`Auto-Wire Shader Attributes`** → **`Null`** (`OUT_TERRAIN`, press **`R`** to display)
   - Branch 2: from `Terrain Feature Mask` → **`Terrain Scatter`** → **`Attribute Script`** (`@pscale = fit01(noise(@P * 4.0), 0.25, 1.1);`) → connect to Input 2 of **`Copy to Points`**.
3. Create a **`Sphere`** → **`Noise Displace`** → **`Reduce`** rock prototype and plug it into Input 1 of **`Copy to Points`**.
4. Select `OUT_TERRAIN` and `Copy to Points`, press **`Shift+M`** (`Merge`), and set the Display Flag (`R`) on the Merge node!

#### Recipe B — Procedural VDB Kitbash + Organic Curl Displacement
1. Create two primitives (e.g., `Torus` + `Box` + `Sphere`), position them overlapping with `Transform`, and **`Merge`** (`Shift+M`).
2. Wire into **`VDB from Polygons`** (voxel size `0.03`).
3. Add **`VDB Smooth`** (creates seamless organic fillets at all intersections) → **`Convert VDB`** (back to clean polygons).
4. Optional: drop **`Tessera Remesh`** right after `Convert VDB` for clean production quad flow!
5. Add **`Attribute Script`**:
   ```c
   @P += curlnoise(@P * 2.5) * chf("displace");
   ```
   Click **`Create Spare Parameters`** and scrub `displace` live.

#### Recipe C — Procedural Surface Growth Driving Smoke & Sparks
1. Start with a hero mesh via **`Object Import`** (or **`Sphere`** / **`Torus`**).
2. Wire into **`Field Layer`** (select preset `FIRE_FRONT` or `BURN_AWAY`) → **`Bake Field`**.
3. Wire into **`Attribute from Field`** (extracts animated `FRONT` and `COVERED` masks).
4. Add **`Sim Mask Export`** so the animated burning edge mask is written to the Blender mesh attribute, AND add **`Growth Geometry`** if you want crystalline/vine geometry erupting along the front.
5. Feed that masked mesh into **Aether Smoke (`CAMPFIRE`)** and **Aether Particles (`SPARKS`)** so fire and embers emit *exclusively* from the traveling front!

#### Recipe D — Procedural Multi-Story Building With For-Each Loops
1. Create a **`Grid`** (`rows = 4`, `cols = 4`) → **`Scatter`** (footprints) or keep grid polygons as building plots.
2. Wrap a **`For-Each Loop`** (`Tab → For-Each Loop`, iterating over primitives):
   - Inside the loop: **`Extrude`** with random height per iteration (`@iteration` / `Attribute Randomize`), followed by **`Bevel`** for clean window ledges and **`UV Project`**.
3. Outside the loop: wire into **`Normal`** → **`Material`** → **`Null`** (`OUT_CITY`, press **`R`**).
4. Tweak the Grid size or Seed at the top of the graph — the entire city block regenerates non-destructively!

---

## 4. End-to-End Multi-Sim Production Pipelines

### Pipeline 1: Hero Destruction Shot
1. **Clean Prep:** Run **Tessera Remesher (`HS_SUBD_CLEAN`)** on a raw CAD/kitbash wall so booleans and Voronoi cuts are watertight.
2. **Primary Shatter:** Run **Aether Fracture (`CONCRETE_WALL`)** with MPa glue bonds and anchored base.
3. **Secondary Dust & Sparks:** Use **`aether_suite` Sim Bridge** to send `Fracture: Pieces` as colliders/emitters into **Aether Smoke (`DUST_IMPACT`)** and **Aether Particles (`SPARKS`)**.

### Pipeline 2: Burning Cloth + Rising Embers
1. **Surface Mask:** Bake **Aether Fields (`BURN_AWAY`)** on a hanging banner mesh.
2. **Fabric Tear:** Run **Aether Weaver (`CLOTH_BURN`)** driven by the burn mask so charred regions weaken and shred away.
3. **Fire & Smoke:** Emit **Aether Smoke (`CAMPFIRE`)** from the active `FRONT` edge mask.

### Pipeline 3: Matchmoved Live-Action VFX
1. **Camera Solve:** Track handheld footage in **Aether Track** → `Floor from Selected Points` → `Set Real Distance`.
2. **Shadow Catcher:** Place a ground plane at `Z = 0` with *Object → Visibility → Shadow Catcher* enabled.
3. **Hero Simulation:** Drop an **Aether MPM (`LAVA_FLOW`)**, **Aether Fluids (`DAM_BREAK`)**, or **Aether Smoke (`EXPLOSION`)** directly onto the solved ground plane and render in Cycles Metal with transparent film (`Film → Transparent`).

### Pipeline 4: Full Volcanic Landscape
1. **Terrain:** Build eroded volcanic ridges in **Aether Procedural** (Recipe A above).
2. **Sky:** Add **Aether Clouds (`ANVIL` + `BIG_CUMULUS`)** on the horizon.
3. **Lava & Plume:** Pour **Aether MPM (`LAVA_FLOW`)** down the eroded canyon and trigger **Aether Smoke (`OIL_FIRE`)** from the crater rim.

---

## 5. Performance Tuning & Troubleshooting

### Fast Iteration Workflow (Look-Dev → Final)
- **Always iterate low first:**
  - `aether_smoke`: `Quality = 64` (~100+ FPS on Apple Silicon) → final at `128–192`.
  - `aether_fluids` / `aether_mpm`: `PREVIEW` quality first → final at `HIGH` / `ULTRA`.
  - `aether_clouds`: `Resolution = 48–64` → final at `128–192`.
  - `aether_procedural`: Use lower `Terrain` resolution (`64–128`) or larger `VDB` voxel sizes while building graphs, then bump right before final render.
- **Keep Caches Tidy:** Use **`Aether Hub → Bake Manager`** to inspect cache disk size and purge unused test bakes.

### macOS Gatekeeper / Native Library Notes
- If you installed from a downloaded Release `.zip` manually without running `Install_Aether_Suite.command`, macOS may quarantine `.dylib`/`.so` files. Clear quarantine flags in one command:
  ```bash
  xattr -dr com.apple.quarantine \
    ~/Library/Application\ Support/Blender/5.3/scripts/addons/aether_* \
    ~/Library/Application\ Support/Blender/5.3/scripts/addons/remesher_blender
  ```
- **Verifying Precompiled Kernels:** Every release includes `SHA256SUMS.txt`. You can also rebuild all 7 Metal/C `.dylib`s directly from source at any time:
  ```bash
  ./scripts/build_native_macos.sh
  ```
- **Tessera Remesher Backend Check:** In *Edit → Preferences → Add-ons → Tessera*, confirm the status shows **`Core found: .../python3.13`** (uses Blender 5.3’s embedded Python + bundled `_deps` with zero external virtual environment required).
