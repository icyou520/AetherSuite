"""Curated preset catalog spanning Low-Poly to AAA Film/Game quality.

Single source of truth for the CLI (`--preset`), Standalone Web GUI (`/api/presets`),
and Blender add-on preset picker.
"""

from __future__ import annotations

from dataclasses import dataclass, field

CATEGORIES = (
    ("ALL", "All Presets"),
    ("GAME", "Game & Real-Time"),
    ("HARD_SURFACE", "Hard-Surface & CAD"),
    ("CHARACTER", "Characters & Creatures"),
    ("FILM", "Film, SubD & Scans"),
    ("SPECIAL", "3D Print & Special"),
)


@dataclass(frozen=True)
class Preset:
    id: str
    category: str
    tier: str               # Low | Low-Med | Medium | High | AAA | Auto
    name: str
    tagline: str
    description: str
    best_for: str
    budget_label: str
    speed: str              # Fastest | Fast | Balanced | Thorough
    tags: tuple[str, ...]
    settings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "category": self.category,
            "tier": self.tier,
            "name": self.name,
            "tagline": self.tagline,
            "description": self.description,
            "best_for": self.best_for,
            "budget_label": self.budget_label,
            "speed": self.speed,
            "tags": list(self.tags),
            "settings": dict(self.settings),
        }


PRESETS: tuple[Preset, ...] = (
    # ------------------------------------------------------------ Smart Auto
    Preset(
        id="SMART_AUTO",
        category="GAME",
        tier="Auto",
        name="Smart Auto (Recommended)",
        tagline="Auto-diagnoses mesh and picks optimal topology, repair & budget",
        description="Analyzes your mesh automatically: uses feature-exact triangles on game CAD, clean quads on organic models, auto-fuses overlapping parts, and locks symmetry.",
        best_for="Any unknown, messy, or mixed asset when you just want 1-click results",
        budget_label="Auto",
        speed="Balanced",
        tags=("Auto Topology", "Auto Symmetry", "Auto Repair", "UVs + LODs"),
        settings=dict(
            mode="game", topology="auto", faces=0, quality="balanced", repair="auto",
            part_mode="auto", preserve_sharp=True, crease_angle=35.0, adaptive=True,
            subdiv_ready="auto", support_loops="auto", self_heal=True,
            uv="auto", bake_normal="auto", bake_albedo="auto", texture_size=0,
            normal_convention="opengl", lods=-1, symmetry="auto", per_part=True,
        ),
    ),

    # -------------------------------------------------------- Game & Real-Time
    Preset(
        id="GAME_ULTRA_LOW",
        category="GAME",
        tier="Low",
        name="Ultra-Low / Mobile & VR",
        tagline="Minimal polygon count for mobile, VR, Roblox & distant props",
        description="Aggressive silhouette-preserving reduction with crisp normals, automatic UVs, 1K baked normal map, and 3 LODs for maximum framerate.",
        best_for="Mobile games, Quest/VR, WebGL, Roblox, distant background props",
        budget_label="~1.5k faces",
        speed="Fastest",
        tags=("Ultra-Light", "1K Normal", "3 LODs", "Fastest"),
        settings=dict(
            mode="game", topology="tri", faces=1500, quality="fast", repair="auto",
            part_mode="auto", preserve_sharp=True, crease_angle=35.0, adaptive=True,
            subdiv_ready="off", support_loops="off", self_heal=False,
            uv="on", bake_normal="on", bake_albedo="auto", texture_size=1024,
            normal_convention="opengl", lods=3, symmetry="auto", per_part=True,
        ),
    ),
    Preset(
        id="GAME_INDIE",
        category="GAME",
        tier="Low-Med",
        name="Indie / Mid-Low Prop",
        tagline="Lean real-time prop balancing clean silhouette & low draw cost",
        description="Compact real-time topology with preserved sharp silhouettes, clean UVs, 2K normal bake, and 3 LODs.",
        best_for="Indie games, environment props, furniture, modular kit pieces",
        budget_label="~4k faces",
        speed="Fast",
        tags=("Lean Budget", "2K Normal", "3 LODs", "Clean UVs"),
        settings=dict(
            mode="game", topology="auto", faces=4000, quality="fast", repair="auto",
            part_mode="auto", preserve_sharp=True, crease_angle=35.0, adaptive=True,
            subdiv_ready="off", support_loops="off", self_heal=True,
            uv="on", bake_normal="on", bake_albedo="auto", texture_size=2048,
            normal_convention="opengl", lods=3, symmetry="auto", per_part=True,
        ),
    ),
    Preset(
        id="GAME_PROP",
        category="GAME",
        tier="Medium",
        name="Standard Game Prop",
        tagline="Production game asset with automatic budget, 2K maps & 3 LODs",
        description="Races strategies to hit tight geometric fidelity with minimal polygons. Generates clean UVs, 2K normal & albedo bakes, and 3 LODs.",
        best_for="Standard Unity / Godot / Unreal gameplay props and interactables",
        budget_label="~8k / Auto",
        speed="Balanced",
        tags=("Auto Budget", "2K Maps", "3 LODs", "Self-Healing"),
        settings=dict(
            mode="game", topology="auto", faces=0, quality="balanced", repair="auto",
            part_mode="auto", preserve_sharp=True, crease_angle=35.0, adaptive=True,
            subdiv_ready="off", support_loops="off", self_heal=True,
            uv="on", bake_normal="on", bake_albedo="auto", texture_size=2048,
            normal_convention="opengl", lods=3, symmetry="auto", per_part=True,
        ),
    ),
    Preset(
        id="GAME_HERO",
        category="GAME",
        tier="High",
        name="AAA Game Hero Asset",
        tagline="Close-up hero quality with 4K maps, self-healing & 3 LODs",
        description="Races every remeshing engine at maximum quality for first-person weapons, vehicles, and hero props. Includes 4K bakes and clean LOD chain.",
        best_for="FPS weapons, hero vehicles, showcase props, close-up camera assets",
        budget_label="~20k faces",
        speed="Thorough",
        tags=("AAA Real-Time", "4K Maps", "Best Solver", "3 LODs"),
        settings=dict(
            mode="game", topology="auto", faces=20000, quality="best", repair="auto",
            part_mode="auto", preserve_sharp=True, crease_angle=32.0, adaptive=True,
            subdiv_ready="off", support_loops="off", self_heal=True,
            uv="on", bake_normal="on", bake_albedo="auto", texture_size=4096,
            normal_convention="opengl", lods=3, symmetry="auto", per_part=True,
        ),
    ),
    Preset(
        id="GAME_UNREAL",
        category="GAME",
        tier="AAA",
        name="Unreal Engine 5 (DirectX)",
        tagline="UE5-ready hero asset with DirectX normals, 4K maps & 4 LODs",
        description="Tailored for Unreal Engine 5 pipelines: flips normal Y-channel to DirectX, packs clean UVs, bakes 4K maps, and builds a 4-tier LOD cascade.",
        best_for="Unreal Engine 5 hero assets, Marketplace packs, MetaHuman props",
        budget_label="~22k faces",
        speed="Thorough",
        tags=("DirectX Normals", "4K Maps", "4 LODs", "AAA Solver"),
        settings=dict(
            mode="game", topology="auto", faces=22000, quality="best", repair="auto",
            part_mode="auto", preserve_sharp=True, crease_angle=32.0, adaptive=True,
            subdiv_ready="off", support_loops="off", self_heal=True,
            uv="on", bake_normal="on", bake_albedo="auto", texture_size=4096,
            normal_convention="directx", lods=4, symmetry="auto", per_part=True,
        ),
    ),

    # ---------------------------------------------------- Hard-Surface & CAD
    Preset(
        id="HS_DRAFT",
        category="HARD_SURFACE",
        tier="Low",
        name="Hard-Surface Quick Blockout",
        tagline="Fast clean quad pass for concepting & mechanical blockouts",
        description="Quickly cleans boolean/kitbash concept meshes into crisp quads with preserved hard edges and automatic symmetry.",
        best_for="Concept art, rapid HardOps/Boxcutter cleanup, early lookdev",
        budget_label="~2.5k quads",
        speed="Fast",
        tags=("100% Quads", "Sharp Edges", "Fast"),
        settings=dict(
            mode="photoreal", topology="quad", faces=2500, quality="fast", repair="auto",
            part_mode="auto", preserve_sharp=True, crease_angle=32.0, adaptive=False,
            subdiv_ready="off", support_loops="off", self_heal=False,
            uv="off", bake_normal="off", bake_albedo="off", texture_size=0,
            normal_convention="opengl", lods=0, symmetry="auto", per_part=True,
        ),
    ),
    Preset(
        id="HS_GAME_EXACT",
        category="HARD_SURFACE",
        tier="Low-Med",
        name="Hard-Surface Game Exact",
        tagline="Feature-exact minimal triangles on flats + crisp bolt holes",
        description="Uses the Feature-Exact Hard-Surface engine to keep flat panels razor-lean while preserving exact circular holes, bevels, UVs & 2K Normal Map.",
        best_for="Low-poly game machinery, CAD props, sci-fi panels, architectural hardware",
        budget_label="~3k exact tris",
        speed="Balanced",
        tags=("Feature-Exact", "Minimal Flats", "2K Normal", "3 LODs"),
        settings=dict(
            mode="game", topology="tri", faces=3000, quality="balanced", repair="auto",
            part_mode="auto", preserve_sharp=True, crease_angle=30.0, adaptive=False,
            subdiv_ready="off", support_loops="off", self_heal=True,
            uv="on", bake_normal="on", bake_albedo="auto", texture_size=2048,
            normal_convention="opengl", lods=3, symmetry="auto", per_part=True,
        ),
    ),
    Preset(
        id="HS_SUBD_CLEAN",
        category="HARD_SURFACE",
        tier="High",
        name="Hard-Surface SubD Clean",
        tagline="Feature-exact quads + concentric hole rings + holding loops",
        description="Produces 100% pure quads with concentric quad collars around bolt holes, automatic Catmull-Clark holding loops, and exact Blender Sharp/Material borders.",
        best_for="Booleans, CAD exports, HardOps/Boxcutter models, clean SubD shading",
        budget_label="~8k quads",
        speed="Balanced",
        tags=("100% Quads", "Hole Collars", "Holding Loops", "SubD Cage"),
        settings=dict(
            mode="photoreal", topology="quad", faces=8000, quality="balanced", repair="auto",
            part_mode="auto", preserve_sharp=True, crease_angle=30.0, adaptive=False,
            subdiv_ready="on", support_loops="on", self_heal=True,
            uv="auto", bake_normal="auto", bake_albedo="auto", texture_size=4096,
            normal_convention="opengl", lods=0, symmetry="auto", per_part=True,
        ),
    ),
    Preset(
        id="HS_AAA_HERO",
        category="HARD_SURFACE",
        tier="AAA",
        name="AAA Mechanical / CAD Hero",
        tagline="Studio-grade feature-exact SubD cage + auto 4K PBR texture preservation",
        description="Races every quad & feature-exact engine at Best quality, inserts pure-quad support loops, fits the Catmull-Clark cage, self-heals micro-defects, and preserves 4K GLB textures when present.",
        best_for="Hero vehicles, robots, weapons, industrial design & product visualization",
        budget_label="~22k quads",
        speed="Thorough",
        tags=("AAA SubD", "Feature-Exact", "Holding Loops", "Auto 4K Tex"),
        settings=dict(
            mode="photoreal", topology="quad", faces=22000, quality="best", repair="auto",
            part_mode="auto", preserve_sharp=True, crease_angle=28.0, adaptive=False,
            subdiv_ready="on", support_loops="on", self_heal=True,
            uv="auto", bake_normal="auto", bake_albedo="auto", texture_size=4096,
            normal_convention="opengl", lods=0, symmetry="auto", per_part=True,
        ),
    ),

    # ----------------------------------------------- Characters & Creatures
    Preset(
        id="CHAR_LOW",
        category="CHARACTER",
        tier="Low",
        name="Low-Poly Character / NPC",
        tagline="Deformable low-poly quad character with symmetry & UVs",
        description="Clean all-quad mesh ready for lightweight rigging & animation. Auto-fuses overlapping teeth/claws, locks X-symmetry, and bakes 2K normal maps.",
        best_for="Mobile/indie characters, background NPCs, stylized avatars",
        budget_label="~4.5k quads",
        speed="Fast",
        tags=("100% Quads", "Auto-Fused", "Rig-Ready", "2K Normal"),
        settings=dict(
            mode="game", topology="quad", faces=4500, quality="fast", repair="auto",
            part_mode="fuse", preserve_sharp=False, crease_angle=45.0, adaptive=True,
            subdiv_ready="off", support_loops="off", self_heal=True,
            uv="on", bake_normal="on", bake_albedo="auto", texture_size=2048,
            normal_convention="opengl", lods=2, symmetry="auto", per_part=False,
        ),
    ),
    Preset(
        id="CHAR_GAME",
        category="CHARACTER",
        tier="Medium",
        name="Game Character (Rig-Ready)",
        tagline="Clean animation quads + auto face/hand density + 4K maps",
        description="Balanced 100% pure-quad character topology that automatically concentrates density on faces, hands, and fine anatomy. Transfers vertex groups & armatures.",
        best_for="Playable game characters, rigged creatures, Unreal/Unity avatars",
        budget_label="~12k quads",
        speed="Balanced",
        tags=("100% Quads", "Auto Detail", "4K Maps", "Rig Transfer"),
        settings=dict(
            mode="game", topology="quad", faces=12000, quality="balanced", repair="auto",
            part_mode="auto", preserve_sharp=False, crease_angle=45.0, adaptive=True,
            subdiv_ready="off", support_loops="off", self_heal=True,
            uv="on", bake_normal="on", bake_albedo="auto", texture_size=4096,
            normal_convention="opengl", lods=3, symmetry="auto", per_part=True,
        ),
    ),
    Preset(
        id="CHAR_CREATURE",
        category="CHARACTER",
        tier="High",
        name="Creature / Sculpt Fusion",
        tagline="Fuses teeth, claws & horns into 1 sharp watertight quad mesh + auto 4K textures",
        description="Auto-caps open-rooted teeth/claws, preserves razor-sharp tooth & horn tips via adaptive pure-quad refinement, and automatically transfers 4K PBR textures on GLB/textured models.",
        best_for="Dinosaurs, monsters, high-res Blender sculpts with sharp teeth, claws & horns",
        budget_label="~35k quads",
        speed="Balanced",
        tags=("Sharp Teeth", "Single Shell", "100% Quads", "Auto 4K Tex"),
        settings=dict(
            mode="photoreal", topology="quad", faces=35000, quality="balanced", repair="auto",
            part_mode="fuse", preserve_sharp=False, crease_angle=45.0, adaptive=True,
            subdiv_ready="on", support_loops="off", self_heal=True,
            uv="auto", bake_normal="auto", bake_albedo="auto", texture_size=4096,
            normal_convention="opengl", lods=0, symmetry="auto", per_part=False,
        ),
    ),
    Preset(
        id="CHAR_AAA",
        category="CHARACTER",
        tier="AAA",
        name="AAA Film / Cinematics Creature & Character",
        tagline="Hero VFX topology preserving teeth, claws & fine anatomy + 4K PBR textures",
        description="Races adaptive & field-aligned quad solvers at Best quality, pins sharp tooth/claw/horn tips, locally refines fine anatomy in 100% pure quads, and automatically preserves 4K GLB PBR textures.",
        best_for="Hero dinosaurs, monsters, film/VFX characters, close-up lookdev & textured GLBs",
        budget_label="~65k quads",
        speed="Thorough",
        tags=("AAA VFX", "Sharp Teeth", "100% Quads", "Auto 4K PBR"),
        settings=dict(
            mode="photoreal", topology="quad", faces=65000, quality="best", repair="auto",
            part_mode="auto", preserve_sharp=False, crease_angle=45.0, adaptive=True,
            subdiv_ready="on", support_loops="off", self_heal=True,
            uv="auto", bake_normal="auto", bake_albedo="auto", texture_size=4096,
            normal_convention="opengl", lods=0, symmetry="auto", per_part=True,
        ),
    ),
    Preset(
        id="AAA_MAX_FIDELITY",
        category="CHARACTER",
        tier="AAA+",
        name="AAA+ Max Fidelity (Zero Geometry Loss)",
        tagline="Fidelity-locked adaptive quads — uses as many polys as needed + 4K PBR maps",
        description="Never sacrifices geometry for a face limit: automatically allocates as many pure quads as required to match every tooth, claw, scale & micro-ridge, then transfers 4K albedo, roughness/metallic & normal maps.",
        best_for="High-detail dinosaurs, creatures & hero GLBs where you want zero loss of geometry or textures",
        budget_label="Fidelity-Locked",
        speed="Thorough",
        tags=("Zero Loss", "Sharp Tips", "Adaptive Quads", "4K PBR Maps"),
        settings=dict(
            mode="photoreal", topology="quad", faces=0, quality="best", repair="auto",
            part_mode="auto", preserve_sharp=True, crease_angle=35.0, adaptive=True,
            subdiv_ready="on", support_loops="off", self_heal=True,
            uv="auto", bake_normal="auto", bake_albedo="auto", texture_size=4096,
            normal_convention="opengl", lods=0, symmetry="auto", per_part=True,
        ),
    ),

    # ---------------------------------------------------- Film, SubD & Scans
    Preset(
        id="SUBD_BALANCED",
        category="FILM",
        tier="Medium",
        name="SubD Everyday Cage",
        tagline="Clean all-quad subdivision cage + automatic texture transfer",
        description="Reliable 100% pure-quad base cage with automatic support loops where hard edges exist, Catmull-Clark surface fitting, and auto texture transfer when textured.",
        best_for="General Blender assets, furniture, stylized props, sculpting base meshes",
        budget_label="~10k quads",
        speed="Balanced",
        tags=("100% Quads", "SubD Cage", "Auto Loops", "Auto Tex"),
        settings=dict(
            mode="photoreal", topology="quad", faces=10000, quality="balanced", repair="auto",
            part_mode="auto", preserve_sharp=True, crease_angle=35.0, adaptive=True,
            subdiv_ready="on", support_loops="auto", self_heal=True,
            uv="auto", bake_normal="auto", bake_albedo="auto", texture_size=2048,
            normal_convention="opengl", lods=0, symmetry="auto", per_part=True,
        ),
    ),
    Preset(
        id="SUBD_AAA",
        category="FILM",
        tier="AAA",
        name="AAA Production SubD (VFX)",
        tagline="Maximum-fidelity pure-quad production cage + auto 4K PBR textures",
        description="Races every quad strategy with maximum relaxation, two-sided protrusion healing, auto support loops, Catmull-Clark cage fitting, and 4K texture transfer when textured.",
        best_for="Feature film assets, photoreal commercials, close-up Cycles/Arnold renders",
        budget_label="~45k quads",
        speed="Thorough",
        tags=("AAA VFX", "Best Solver", "Fitted SubD", "Auto 4K PBR"),
        settings=dict(
            mode="photoreal", topology="quad", faces=45000, quality="best", repair="auto",
            part_mode="auto", preserve_sharp=True, crease_angle=32.0, adaptive=True,
            subdiv_ready="on", support_loops="auto", self_heal=True,
            uv="auto", bake_normal="auto", bake_albedo="auto", texture_size=4096,
            normal_convention="opengl", lods=0, symmetry="auto", per_part=True,
        ),
    ),
    Preset(
        id="SCAN_CLEANUP",
        category="FILM",
        tier="High",
        name="3D Scan / Photogrammetry Cleanup",
        tagline="Rebuilds noisy, shredded scans into clean watertight quads + 4K maps",
        description="Repairs holes, noise, and non-manifold tears from LiDAR or photogrammetry scans, outputs clean quads, and transfers 4K albedo + normal detail.",
        best_for="3D scans, RealityCapture/Polycam exports, statues, heritage & props",
        budget_label="~25k quads",
        speed="Balanced",
        tags=("Scan Repair", "100% Quads", "4K Albedo+Normal"),
        settings=dict(
            mode="photoreal", topology="quad", faces=25000, quality="balanced", repair="auto",
            part_mode="main_only", preserve_sharp=False, crease_angle=45.0, adaptive=True,
            subdiv_ready="on", support_loops="off", self_heal=True,
            uv="on", bake_normal="on", bake_albedo="on", texture_size=4096,
            normal_convention="opengl", lods=0, symmetry="off", per_part=False,
        ),
    ),
    Preset(
        id="AI_MESH_FIXER",
        category="FILM",
        tier="Medium",
        name="AI Mesh Fixer (Meshy / Tripo / Rodin)",
        tagline="Turns messy AI-generated triangle soups into clean textured quads",
        description="Cleans chaotic over-tessellated AI meshes into symmetric pure quads, eliminates micro-floaters, unwraps clean UVs, and bakes 2K normal & color maps.",
        best_for="Tripo3D, Meshy, Rodin, Hunyuan3D, and image-to-3D meshes",
        budget_label="~10k quads",
        speed="Balanced",
        tags=("AI Cleanup", "100% Quads", "Auto Sym", "2K Maps"),
        settings=dict(
            mode="game", topology="quad", faces=10000, quality="balanced", repair="auto",
            part_mode="fuse", preserve_sharp=True, crease_angle=38.0, adaptive=True,
            subdiv_ready="off", support_loops="off", self_heal=True,
            uv="on", bake_normal="on", bake_albedo="on", texture_size=2048,
            normal_convention="opengl", lods=2, symmetry="auto", per_part=False,
        ),
    ),

    # ---------------------------------------------------- 3D Print & Special
    Preset(
        id="PRINT_3D",
        category="SPECIAL",
        tier="High",
        name="3D Print Watertight Solid",
        tagline="Manifold, zero-hole solid mesh fused & ready for STL/3MF slicing",
        description="Forces full watertight volumetric/boolean fusion, caps open cavities, removes non-manifold edges & stray dust islands so slicers never complain.",
        best_for="Resin & FDM 3D printing, miniatures, figurines, STL/3MF export",
        budget_label="~30k manifold",
        speed="Balanced",
        tags=("Watertight", "Zero Holes", "Single Solid", "Slicer-Ready"),
        settings=dict(
            mode="photoreal", topology="quad", faces=30000, quality="balanced", repair="rebuild",
            part_mode="fuse", preserve_sharp=True, crease_angle=35.0, adaptive=True,
            subdiv_ready="off", support_loops="off", self_heal=True,
            uv="off", bake_normal="off", bake_albedo="off", texture_size=0,
            normal_convention="opengl", lods=0, symmetry="auto", per_part=False,
        ),
    ),
    Preset(
        id="KITBASH_SEPARATE",
        category="SPECIAL",
        tier="High",
        name="Multi-Part Kitbash (Keep Separate)",
        tagline="Remeshes armor, cloth & sub-parts cleanly without merging them",
        description="Classifies each disconnected piece independently (hard armor, organic body, thin cloth capes) and preserves every part & material slot separately.",
        best_for="Multi-piece armor sets, clothed characters, mechanical assemblies",
        budget_label="Auto per part",
        speed="Balanced",
        tags=("Keep Parts", "Cloth-Safe", "All Materials", "Hybrid"),
        settings=dict(
            mode="photoreal", topology="quad", faces=0, quality="balanced", repair="auto",
            part_mode="separate", preserve_sharp=True, crease_angle=35.0, adaptive=True,
            subdiv_ready="on", support_loops="auto", self_heal=True,
            uv="auto", bake_normal="auto", bake_albedo="auto", texture_size=4096,
            normal_convention="opengl", lods=0, symmetry="auto", per_part=True,
        ),
    ),
)

PRESET_BY_ID: dict[str, Preset] = {p.id: p for p in PRESETS}


def get_preset(preset_id: str) -> Preset:
    key = preset_id.strip().upper()
    if key not in PRESET_BY_ID:
        raise KeyError(f"Unknown preset '{preset_id}'. Available: {', '.join(PRESET_BY_ID)}")
    return PRESET_BY_ID[key]


def preset_settings(preset_id: str):
    """Build a remesher.config.Settings instance from a preset ID."""
    from .config import Settings
    p = get_preset(preset_id)
    d = p.settings

    def _tri(v):
        if v in ("auto", None):
            return None
        return v in ("on", True)

    return Settings(
        mode=d.get("mode", "game"),
        topology=d.get("topology", "auto"),
        target_faces=int(d.get("faces", 0)),
        quality=d.get("quality", "balanced"),
        repair=d.get("repair", "auto"),
        preserve_sharp=bool(d.get("preserve_sharp", True)),
        crease_angle=float(d.get("crease_angle", 35.0)),
        adaptive=bool(d.get("adaptive", True)),
        per_part=bool(d.get("per_part", True)),
        part_mode=d.get("part_mode", "auto"),
        symmetry=d.get("symmetry", "auto"),
        subdiv_ready=_tri(d.get("subdiv_ready", "auto")),
        support_loops=_tri(d.get("support_loops", "auto")),
        self_heal=bool(d.get("self_heal", True)),
        uv=_tri(d.get("uv", "auto")),
        bake_normal=_tri(d.get("bake_normal", "auto")),
        bake_albedo=_tri(d.get("bake_albedo", "auto")),
        texture_size=int(d.get("texture_size", 0)),
        normal_convention=d.get("normal_convention", "opengl"),
        lods=int(d.get("lods", -1)),
    )
