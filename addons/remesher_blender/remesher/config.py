"""User-facing settings and the 'auto' resolution logic behind one-click mode."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Optional

MODES = ("game", "photoreal")
TOPOLOGIES = ("auto", "quad", "tri")
QUALITIES = ("fast", "balanced", "best")
REPAIRS = ("auto", "off", "light", "rebuild", "sdf")
SYMMETRIES = ("auto", "x", "y", "z", "off")
PART_MODES = ("auto", "fuse", "separate", "main_only")

# Target two-sided mean surface deviation, as a fraction of the bounding-box diagonal,
# used when the face budget is picked automatically.
AUTO_TOLERANCE = {"game": 5e-4, "photoreal": 1e-4}
AUTO_FACE_LIMITS = {"game": (800, 60_000), "photoreal": (10_000, 400_000)}


@dataclass
class Settings:
    mode: str = "game"
    topology: str = "auto"
    target_faces: int = 0               # 0 = pick automatically from a fidelity tolerance
    quality: str = "balanced"
    repair: str = "auto"
    preserve_sharp: bool = True
    crease_angle: float = 35.0          # degrees; dihedral angle treated as a hard edge
    adaptive: bool = True               # curvature-adaptive density where the method supports it
    merge_parts: Optional[bool] = None  # None = auto (only when parts interpenetrate)
    per_part: bool = True               # classify & remesh each semantic part independently
    part_mode: str = "auto"             # auto | fuse | separate | main_only
    min_part_pct: float = 0.0           # drop disconnected islands smaller than this % of total area
    symmetry: str = "auto"              # auto | x | y | z | off
    subdiv_ready: Optional[bool] = None # None = auto (photoreal + quad)
    support_loops: Optional[bool] = None # None = auto (hard-surface subdiv cages)
    self_heal: bool = True              # closed-loop local quality healing & pocket refinement
    density_strength: float = 2.5       # local edge-length ratio for painted density weights
    uv: Optional[bool] = None
    bake_normal: Optional[bool] = None
    bake_albedo: Optional[bool] = None
    texture_size: int = 0               # 0 = auto
    normal_convention: str = "opengl"   # opengl (Blender/Unity/Godot) | directx (Unreal)
    lods: int = -1                      # -1 = auto
    seed: int = 0
    export_glb: bool = True

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.topology not in TOPOLOGIES:
            raise ValueError(f"topology must be one of {TOPOLOGIES}")
        if self.quality not in QUALITIES:
            raise ValueError(f"quality must be one of {QUALITIES}")
        if self.repair not in REPAIRS:
            raise ValueError(f"repair must be one of {REPAIRS}")
        if self.symmetry not in SYMMETRIES:
            raise ValueError(f"symmetry must be one of {SYMMETRIES}")
        if self.part_mode not in PART_MODES:
            raise ValueError(f"part_mode must be one of {PART_MODES}")
        if self.normal_convention not in ("opengl", "directx"):
            raise ValueError("normal_convention must be opengl or directx")

    def resolve(self, analysis: dict, has_texture: bool) -> "Settings":
        """Fill every 'auto' field from the mesh analysis."""
        s = replace(self)
        game = s.mode == "game"
        if s.topology == "auto":
            # Hard-surface game props get QEM triangles (best silhouette per polygon);
            # organic shapes and everything photoreal get clean quads.
            s.topology = "tri" if (game and analysis["hard_surface"]) else "quad"
        if s.subdiv_ready is None:
            s.subdiv_ready = (not game) and s.topology == "quad"
        if s.support_loops is None:
            s.support_loops = bool(s.subdiv_ready) and bool(analysis["hard_surface"])
        if s.uv is None:
            s.uv = game or has_texture
        if s.bake_normal is None:
            s.bake_normal = bool(s.uv) and (game or has_texture)
        if s.bake_albedo is None:
            s.bake_albedo = bool(s.uv) and has_texture
        if not s.uv:
            s.bake_normal = s.bake_albedo = False
        if s.texture_size <= 0:
            s.texture_size = 2048 if game else 4096
        if s.lods < 0:
            s.lods = 3 if game else 0
        return s

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Settings":
        names = {f.name for f in fields(Settings)}
        return Settings(**{k: v for k, v in d.items() if k in names})
