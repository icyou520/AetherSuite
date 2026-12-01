"""Direct binary Blender <-> Remesher data bridge (.rmsh.npz).

Replaces lossy GLB round-trips from Blender with a fast binary bundle carrying:
  - exact mesh vertices & triangulated faces
  - artist-marked constraints (Sharp edges, Edge Creases, UV Seams, Material Boundaries,
    and optional Grease Pencil / Curve flow guides) as exact 3D feature segments
  - per-face material slot indices (preserved along seams & transferred back to output faces)
  - optional Vertex Group density weights for artist-directed local polygon density
"""

from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np
import trimesh


@dataclass
class BlenderHints:
    feature_segments: np.ndarray | None = None          # (K, 2, 3) float64 (geometry/layout constraints)
    shading_sharp_segments: np.ndarray | None = None    # (M, 2, 3) float64 (visually sharp/split-normal/creased edges)
    smooth_override_segments: np.ndarray | None = None  # (S, 2, 3) float64 (artist-labeled FORCE SMOOTH edges)
    user_crease_count: int = 0                          # count of artist-labeled FORCE CREASE edges
    has_shading_info: bool = False                      # True when source shading normals were exported from Blender
    density_points: np.ndarray | None = None            # (V, 3) float64
    density_values: np.ndarray | None = None            # (V,) float64 in [0, 1]
    face_materials: np.ndarray | None = None            # (F,) int32
    material_names: list[str] | None = None
    orig_vertices: np.ndarray | None = None             # (V, 3) float64 for material transfer
    orig_faces: np.ndarray | None = None                # (F, 3) int64


def save_bridge(path: str, vertices: np.ndarray, faces: np.ndarray,
                feature_segments: np.ndarray | None = None,
                density_values: np.ndarray | None = None,
                face_materials: np.ndarray | None = None,
                material_names: list[str] | None = None,
                shading_sharp_segments: np.ndarray | None = None,
                smooth_override_segments: np.ndarray | None = None,
                user_crease_count: int = 0,
                has_shading_info: bool = False) -> None:
    payload = {
        "vertices": np.asarray(vertices, dtype=np.float64),
        "faces": np.asarray(faces, dtype=np.int64),
        "meta": np.array(json.dumps({
            "material_names": material_names or [],
            "has_shading_info": bool(has_shading_info),
            "user_crease_count": int(user_crease_count),
        })),
    }
    if feature_segments is not None and len(feature_segments):
        payload["feature_segments"] = np.asarray(feature_segments, dtype=np.float64).reshape(-1, 2, 3)
    if shading_sharp_segments is not None and len(shading_sharp_segments):
        payload["shading_sharp_segments"] = np.asarray(shading_sharp_segments, dtype=np.float64).reshape(-1, 2, 3)
    if smooth_override_segments is not None and len(smooth_override_segments):
        payload["smooth_override_segments"] = np.asarray(smooth_override_segments, dtype=np.float64).reshape(-1, 2, 3)
    if density_values is not None and len(density_values) == len(vertices):
        payload["density_values"] = np.asarray(density_values, dtype=np.float32)
    if face_materials is not None and len(face_materials) == len(faces):
        payload["face_materials"] = np.asarray(face_materials, dtype=np.int32)
    np.savez(path, **payload)


def load_bridge(path: str) -> tuple[trimesh.Trimesh, BlenderHints]:
    data = np.load(path, allow_pickle=False)
    v = np.asarray(data["vertices"], dtype=np.float64)
    f = np.asarray(data["faces"], dtype=np.int64)
    mesh = trimesh.Trimesh(v, f, process=False)

    meta = json.loads(str(data["meta"])) if "meta" in data else {}
    segs = np.asarray(data["feature_segments"], dtype=np.float64) if "feature_segments" in data else None
    sh_segs = np.asarray(data["shading_sharp_segments"], dtype=np.float64) if "shading_sharp_segments" in data else None
    sm_segs = np.asarray(data["smooth_override_segments"], dtype=np.float64) if "smooth_override_segments" in data else None
    has_sh = bool(meta.get("has_shading_info", False))
    u_cr = int(meta.get("user_crease_count", 0))
    dens = np.asarray(data["density_values"], dtype=np.float64) if "density_values" in data else None
    fmats = np.asarray(data["face_materials"], dtype=np.int32) if "face_materials" in data else None

    hints = BlenderHints(
        feature_segments=segs if (segs is not None and len(segs)) else None,
        shading_sharp_segments=sh_segs if (sh_segs is not None and len(sh_segs)) else None,
        smooth_override_segments=sm_segs if (sm_segs is not None and len(sm_segs)) else None,
        user_crease_count=u_cr,
        has_shading_info=has_sh,
        density_points=v if (dens is not None and len(dens) == len(v) and float(dens.max()) > 1e-4) else None,
        density_values=dens if (dens is not None and len(dens) == len(v) and float(dens.max()) > 1e-4) else None,
        face_materials=fmats if (fmats is not None and len(fmats) == len(f)) else None,
        material_names=meta.get("material_names") or None,
        orig_vertices=v,
        orig_faces=f,
    )
    return mesh, hints


def transfer_face_materials(pm, hints: BlenderHints) -> np.ndarray | None:
    """Assign each output polygon the material index of its nearest original triangle."""
    if hints is None or hints.face_materials is None or hints.orig_vertices is None or hints.orig_faces is None:
        return None
    if len(np.unique(hints.face_materials)) <= 1:
        return np.full(pm.n_faces, int(hints.face_materials[0]) if len(hints.face_materials) else 0, dtype=np.int32)
    from .surface import Surface
    orig_m = trimesh.Trimesh(hints.orig_vertices, hints.orig_faces, process=False)
    orig_s = Surface(orig_m, use_sharp=False, samples=max(2 * len(hints.orig_faces), 80_000))
    v = pm.vertices
    f = pm.faces
    quad = f[:, 3] >= 0
    sizes = np.where(quad, 4, 3)
    cent = np.where(quad[:, None], v[f].sum(1), v[f[:, :3]].sum(1)) / sizes[:, None]
    _, fid, _, _ = orig_s.closest(cent)
    return hints.face_materials[fid].astype(np.int32)
