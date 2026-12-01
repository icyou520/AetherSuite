"""Deep mesh diagnostics & automatic remeshing decision engine.

Inspects topology, defects, Euler characteristic/genus, dihedral angle spectrum, smooth
multi-segment bevel ladders vs true isolated sharp creases, surface noise/roughness,
thin-wall geometry, and optional Blender shading/artist edge labels — then synthesizes
actionable remeshing strategy recommendations with plain-English explanations.
"""

from __future__ import annotations

import numpy as np
import pymeshlab as ml
import trimesh


def _edge_face_counts(faces: np.ndarray):
    e = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    return uniq, counts


def self_intersection_fraction(mesh: trimesh.Trimesh, max_faces: int = 400_000) -> float:
    if len(mesh.faces) == 0:
        return 0.0
    m = mesh
    if len(m.faces) > max_faces:
        idx = np.random.default_rng(0).choice(len(m.faces), max_faces, replace=False)
        m = trimesh.Trimesh(m.vertices, m.faces[idx], process=False)
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(m.vertices, m.faces))
    try:
        ms.compute_selection_by_self_intersections_per_face()
        n = ms.current_mesh().selected_face_number()
    except Exception:
        return 0.0
    return float(n) / max(len(m.faces), 1)


def _classify_and_recommend(r: dict) -> tuple[str, dict]:
    """Synthesize deep diagnostics into a high-level mesh class and concrete strategy recommendation."""
    reasons: list[str] = []
    sev = r["severity"]
    nf = max(r["faces"], 1)
    bnd_frac = r["boundary_edges"] / nf
    is_thin_shell = bool(not r["watertight"] and r["boundary_edges"] >= 4 and bnd_frac > 0.008 and r["components"] <= 20 and r["nonmanifold_edges"] == 0)
    is_noisy = bool(r.get("is_noisy_scan", False))
    hard = bool(r["hard_surface"])
    has_bevels = bool(r.get("has_smooth_bevels", False))
    true_creases = int(r.get("true_crease_count", 0))
    bevel_ribs = int(r.get("bevel_rib_count", 0))
    has_sh = bool(r.get("has_shading_info", False))
    sh_splits = int(r.get("shading_splits", 0))
    u_creases = int(r.get("user_crease_labels", 0))
    u_smooth = int(r.get("user_smooth_labels", 0))

    # 1. Mesh class
    if sev == "broken" and not is_thin_shell:
        mesh_class = "BROKEN_SOUP"
    elif is_thin_shell and not hard:
        mesh_class = "THIN_SHELL"
    elif is_noisy:
        mesh_class = "NOISY_SCAN"
    elif hard and has_bevels:
        mesh_class = "BEVELED_HARD_SURFACE"
    elif hard:
        mesh_class = "HARD_SURFACE_CAD"
    elif true_creases >= 12 and r.get("sharp_deg2_frac", 0.0) >= 0.70:
        mesh_class = "CURVED_HARD_SURFACE"
    else:
        mesh_class = "ORGANIC_SCULPT"

    # 2. Repair tier
    if is_thin_shell:
        rec_repair = "light"
        reasons.append("Open thin shell detected -> preserve sheet (skip solid inflation)")
    elif sev == "broken" and hard:
        rec_repair = "sdf"
        reasons.append("Broken hard-surface solid -> SDF Hermite Dual Contouring")
    elif sev == "broken":
        rec_repair = "alpha_wrap"
        reasons.append(f"Broken soup (NM={r['nonmanifold_edges']}, IS={r['self_intersection_fraction']:.1%}) -> solid rebuild")
    elif is_noisy:
        rec_repair = "denoise"
        reasons.append(f"High scan noise ({r['surface_noise']:.3f}) -> bilateral normal denoise")
    elif sev == "messy":
        rec_repair = "auto"
        reasons.append("Minor topology defects -> light repair & hole healing")
    else:
        rec_repair = "light"
        reasons.append("Clean manifold geometry -> light cleanup only")

    # 3. Crease & smooth-bevel behavior
    if u_creases or u_smooth:
        reasons.append(f"Artist labels active: +{u_creases} Force Crease / -{u_smooth} Force Smooth")

    if has_sh:
        if sh_splits == 0 and u_creases == 0:
            rec_crease = 42.0 if has_bevels else 35.0
            reasons.append("Source is 100% Smooth-shaded (0 split normals) -> zero artificial creases")
        else:
            rec_crease = 30.0
            reasons.append(f"Blender shading detects {sh_splits} visual hard edges -> matched exactly")
    elif has_bevels:
        rec_crease = 42.0
        reasons.append(f"{bevel_ribs} smooth bevel ribs auto-filtered; {true_creases} true sharp creases kept")
    elif mesh_class in ("HARD_SURFACE_CAD", "CURVED_HARD_SURFACE"):
        rec_crease = 30.0
        reasons.append(f"{true_creases} coherent sharp crease edges -> feature-exact preservation")
    else:
        rec_crease = 45.0
        reasons.append("Smooth organic curvature -> curvature-aligned quad flow")

    # 4. Preset recommendation
    if mesh_class == "NOISY_SCAN":
        rec_preset = "SCAN_CLEANUP"
    elif mesh_class == "BROKEN_SOUP":
        rec_preset = "HS_SUBD_CLEAN" if hard else "AI_MESH_FIXER"
    elif mesh_class in ("BEVELED_HARD_SURFACE", "HARD_SURFACE_CAD", "CURVED_HARD_SURFACE"):
        rec_preset = "HS_SUBD_CLEAN"
    elif mesh_class == "THIN_SHELL":
        rec_preset = "SUBD_BALANCED"
    else:
        rec_preset = "SUBD_BALANCED" if nf >= 8000 else "GAME_PROP"

    # 5. Thin-wall & symmetry insight
    if r.get("is_thin_part", False):
        reasons.append(f"Thin profile (aspect {r['aspect_ratio']:.1f}:1) -> 6D normal-aware projection active")

    rec = {
        "preset_id": rec_preset,
        "repair": rec_repair,
        "preserve_sharp": bool(mesh_class in ("BEVELED_HARD_SURFACE", "HARD_SURFACE_CAD", "CURVED_HARD_SURFACE") or sh_splits > 0 or u_creases > 0),
        "crease_angle": rec_crease,
        "subdiv_ready": bool(mesh_class != "BROKEN_SOUP" or hard),
        "reasons": reasons[:6],
    }
    return mesh_class, rec


def analyze(mesh: trimesh.Trimesh, crease_angle: float = 35.0,
            check_intersections: bool = True, hints=None) -> dict:
    """Deep diagnosis of a raw triangle soup. Vertices are welded for topology queries only."""
    raw_faces = len(mesh.faces)
    if raw_faces:
        extents = np.asarray(mesh.bounds[1] - mesh.bounds[0], dtype=np.float64)
        diag = float(np.linalg.norm(extents))
    else:
        extents = np.zeros(3, dtype=np.float64)
        diag = 0.0

    welded = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    tol = 1e-7 * max(diag, 1e-12)
    v, f = welded.vertices, welded.faces

    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    dbl_area = np.linalg.norm(cross, axis=1)
    degenerate = int(np.sum(dbl_area <= tol * tol))

    e_len = np.linalg.norm(tri[:, [1, 2, 0]] - tri, axis=2)
    longest = e_len.max(axis=1)
    # Normalized triangle quality: 1 = equilateral, 0 = sliver.
    quality = np.where(longest > 0, 2.0 * dbl_area / (np.sqrt(3.0) * longest ** 2 + 1e-30), 0.0)
    slivers = float(np.mean(quality < 0.1)) if len(f) else 0.0

    uniq_edges, counts = _edge_face_counts(f) if len(f) else (np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64))
    n_edges = int(len(uniq_edges))
    boundary_edges = int(np.sum(counts == 1))
    nonmanifold_edges = int(np.sum(counts > 2))

    fsorted = np.sort(f, axis=1) if len(f) else np.zeros((0, 3), dtype=np.int64)
    duplicate_faces = len(f) - len(np.unique(fsorted, axis=0)) if len(f) else 0

    components = trimesh.graph.connected_components(welded.face_adjacency, nodes=np.arange(len(f)), min_len=1) if len(f) else []
    n_components = len(components)
    comp_areas = sorted((float(dbl_area[c].sum() * 0.5) for c in components), reverse=True)

    total_area = float(dbl_area.sum() * 0.5)
    angles = welded.face_adjacency_angles
    ang_deg = np.degrees(angles) if len(angles) else np.zeros(0, dtype=np.float64)
    edge_len = (
        np.linalg.norm(v[welded.face_adjacency_edges[:, 0]] - v[welded.face_adjacency_edges[:, 1]], axis=1)
        if len(angles) else np.zeros(0, dtype=np.float64)
    )
    sharp = angles > np.radians(crease_angle)
    flat = angles < np.radians(1.0)
    gentle = (ang_deg >= 1.0) & (ang_deg < 20.0)
    hard52 = ang_deg >= 52.0
    sharp_len_ratio = float(edge_len[sharp].sum() / max(edge_len.sum(), 1e-30)) if len(angles) else 0.0
    flat_ratio = float(flat.mean()) if len(angles) else 0.0
    gentle_ratio = float(gentle.mean()) if len(angles) else 0.0

    # Deep bevel-ladder vs isolated sharp crease analysis (fast, <10ms on typical meshes).
    true_crease_count = 0
    bevel_rib_count = 0
    sharp_deg2_frac = 0.0
    sharp_corner_count = 0
    if len(angles) and len(f) <= 250_000:
        try:
            from .surface import _filter_true_sharp_edges_geo
            raw_sharp_cnt = int(sharp.sum())
            true_edges = _filter_true_sharp_edges_geo(welded, crease_angle=crease_angle)
            true_crease_count = int(len(true_edges))
            bevel_rib_count = max(0, raw_sharp_cnt - true_crease_count)
            if true_crease_count > 0:
                vdeg = np.bincount(true_edges.ravel(), minlength=len(v))
                nz = vdeg[vdeg > 0]
                if len(nz):
                    sharp_deg2_frac = float(np.mean(nz == 2))
                    sharp_corner_count = int(np.sum((nz == 1) | (nz >= 3)))
        except Exception:
            true_crease_count = int(sharp.sum())
    else:
        true_crease_count = int(sharp.sum())

    # Hard-surface objects are dominated by flat panels separated by crisp creases or smooth bevel ladders.
    hard_surface = bool(flat_ratio > 0.45 or (sharp_len_ratio > 0.03 and flat_ratio > 0.20))

    # Surface noise / scan roughness estimate (capped for speed on giant sculpts).
    surf_noise = 0.0
    if len(f) >= 24 and len(f) <= 200_000:
        try:
            from .denoise import estimate_surface_noise
            surf_noise = float(estimate_surface_noise(welded, crease_angle=crease_angle))
        except Exception:
            surf_noise = 0.0

    try:
        winding_ok = bool(welded.is_winding_consistent)
    except Exception:
        winding_ok = False
    watertight = boundary_edges == 0 and nonmanifold_edges == 0

    euler_chi = int(len(v) - n_edges + len(f))
    genus = int((2 - euler_chi) // 2) if (watertight and n_components == 1 and (2 - euler_chi) % 2 == 0) else None

    min_ext = float(extents.min()) if diag > 0 else 0.0
    max_ext = float(extents.max()) if diag > 0 else 0.0
    aspect_ratio = float(max_ext / max(min_ext, 1e-12)) if diag > 0 else 1.0
    is_thin_part = bool(diag > 0 and (min_ext / diag) < 0.14)

    inter = self_intersection_fraction(welded) if check_intersections else 0.0

    # Blender shading & artist edge-label stats if provided via hints.
    has_sh = bool(getattr(hints, "has_shading_info", False)) if hints is not None else False
    sh_segs = getattr(hints, "shading_sharp_segments", None) if hints is not None else None
    sm_segs = getattr(hints, "smooth_override_segments", None) if hints is not None else None
    u_cr = int(getattr(hints, "user_crease_count", 0)) if hints is not None else 0
    u_sm = int(len(sm_segs)) if sm_segs is not None else 0

    report = {
        "faces": raw_faces,
        "vertices": int(len(mesh.vertices)),
        "welded_vertices": int(len(v)),
        "edges": n_edges,
        "euler_chi": euler_chi,
        "genus": genus,
        "bbox_diag": diag,
        "bbox_extents": [float(x) for x in extents],
        "aspect_ratio": aspect_ratio,
        "is_thin_part": is_thin_part,
        "surface_area": total_area,
        "components": n_components,
        "component_areas_top": comp_areas[:10],
        "boundary_edges": boundary_edges,
        "nonmanifold_edges": nonmanifold_edges,
        "degenerate_faces": degenerate,
        "duplicate_faces": int(duplicate_faces),
        "sliver_fraction": slivers,
        "mean_triangle_quality": float(quality.mean()) if len(f) else 0.0,
        "self_intersection_fraction": inter,
        "winding_consistent": winding_ok,
        "watertight": watertight,
        "sharp_edge_length_ratio": sharp_len_ratio,
        "flat_edge_ratio": flat_ratio,
        "gentle_curve_ratio": gentle_ratio,
        "hard_crease_edges": int(hard52.sum()) if len(angles) else 0,
        "true_crease_count": true_crease_count,
        "bevel_rib_count": bevel_rib_count,
        "has_smooth_bevels": bool(bevel_rib_count >= 4),
        "sharp_deg2_frac": sharp_deg2_frac,
        "sharp_corner_count": sharp_corner_count,
        "surface_noise": surf_noise,
        "is_noisy_scan": bool(surf_noise >= 0.065),
        "has_shading_info": has_sh,
        "shading_splits": int(len(sh_segs)) if sh_segs is not None else 0,
        "user_crease_labels": u_cr,
        "user_smooth_labels": u_sm,
        "hard_surface": hard_surface,
        "mean_edge_length": float(e_len.mean()) if len(f) else 0.0,
    }
    report["severity"] = severity(report)
    mesh_class, rec = _classify_and_recommend(report)
    report["mesh_class"] = mesh_class
    report["recommendation"] = rec
    return report


def severity(r: dict) -> str:
    """'clean' | 'messy' (local fixes suffice) | 'broken' (needs a full rebuild)."""
    nf = max(r["faces"], 1)
    nonman = r["nonmanifold_edges"] / nf
    inter = r["self_intersection_fraction"]
    if nonman > 0.01 or inter > 0.05:
        return "broken"
    if (r["boundary_edges"] / nf > 0.02 and r["components"] > 50):
        return "broken"  # triangle soup / shredded scan
    if (r["nonmanifold_edges"] or r["degenerate_faces"] or r["duplicate_faces"]
            or not r["winding_consistent"] or inter > 0 or r["boundary_edges"]):
        return "messy"
    return "clean"
