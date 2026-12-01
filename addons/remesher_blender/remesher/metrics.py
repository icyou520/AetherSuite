"""Objective quality metrics and the scoring function used to pick the winning candidate."""

from __future__ import annotations

import math

import numpy as np
import trimesh

from .polymesh import PolyMesh
from .surface import Surface


def element_quality(pm: PolyMesh) -> np.ndarray:
    """Per-face quality in [0,1]. Quads: corner-angle squareness x edge-ratio. Tris: shape ratio."""
    v = pm.vertices
    f = pm.faces
    q = np.zeros(len(f))
    quad = f[:, 3] >= 0
    if quad.any():
        P = v[f[quad]]                                     # (n,4,3)
        e_next = np.roll(P, -1, axis=1) - P
        e_prev = np.roll(P, 1, axis=1) - P
        ln = np.linalg.norm(e_next, axis=2)
        lp = np.linalg.norm(e_prev, axis=2)
        cos = np.einsum("nkc,nkc->nk", e_next, e_prev) / np.maximum(ln * lp, 1e-30)
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        square = np.clip(1.0 - np.abs(ang - 90.0).max(axis=1) / 90.0, 0, 1)
        ratio = ln.min(axis=1) / np.maximum(ln.max(axis=1), 1e-30)
        q[quad] = square * np.sqrt(ratio)
    if (~quad).any():
        T = v[f[~quad, :3]]
        a = np.linalg.norm(T[:, 1] - T[:, 0], axis=1)
        b = np.linalg.norm(T[:, 2] - T[:, 1], axis=1)
        c = np.linalg.norm(T[:, 0] - T[:, 2], axis=1)
        area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        q[~quad] = 4.0 * math.sqrt(3.0) * area / np.maximum(a * a + b * b + c * c, 1e-30)
    return q


def irregular_fraction(pm: PolyMesh) -> float:
    """Share of interior vertices whose valence deviates from the regular value (4 quads, 6 tris)."""
    e = pm.edges()
    n = len(pm.vertices)
    if n == 0:
        return 1.0
    val = np.bincount(e.ravel(), minlength=n)
    d = np.sort(pm.directed_edges(), axis=1)
    uniq, counts = np.unique(d, axis=0, return_counts=True)
    bnd = np.zeros(n, dtype=bool)
    bnd[uniq[counts == 1].ravel()] = True
    regular = 4 if pm.quad_ratio > 0.5 else 6
    inner = (~bnd) & (val > 0)
    if not inner.any():
        return 0.0
    return float(np.mean(val[inner] != regular))


def surface_distance(a: Surface, b_points: np.ndarray) -> np.ndarray:
    return a.closest(b_points)[3]


def sample_surface(m: trimesh.Trimesh, n: int, seed: int = 0):
    pts, fid = trimesh.sample.sample_surface(m, n, seed=seed)
    return np.asarray(pts), np.asarray(fid)


def evaluate(pm: PolyMesh, ref_surf: Surface, target_faces: int, tolerance: float,
             want_quads: bool, n_samples: int = 60_000) -> dict:
    diag = max(ref_surf.diag, 1e-30)
    tm = pm.to_trimesh()
    if len(tm.faces) == 0:
        return {"score": float("inf"), "faces": 0}
    max_f = max(len(tm.faces), len(ref_surf.f))
    n_s = min(n_samples, max(8_000, 10 * max_f))
    cand_surf = Surface(tm, samples=min(300_000, max(12_000, 6 * len(tm.faces))))

    p_c, fid_c = sample_surface(tm, n_s, seed=1)
    p_r, _ = sample_surface(ref_surf.mesh, n_s, seed=2)
    _, rf, rb, d_cr = ref_surf.closest(p_c)
    d_rc = surface_distance(cand_surf, p_r)
    d_all = np.concatenate([d_cr, d_rc])

    # Shading fidelity: candidate face normal vs. reference normal at the closest point.
    cn = tm.face_normals[fid_c]
    rn = ref_surf.face_normals[rf]
    cosang = np.clip(np.einsum("ij,ij->i", cn, rn), -1, 1)
    normal_dev = float(np.degrees(np.arccos(np.abs(cosang))).mean())
    flipped = float(np.mean(cosang < -0.5))

    q = element_quality(pm)
    irr = irregular_fraction(pm)
    mean_d = float(d_all.mean() / diag)
    p95 = float(np.percentile(d_all, 95) / diag)
    p99 = float(np.percentile(d_all, 99) / diag)
    max_d = float(d_all.max() / diag)

    # Topology integrity: penalize unexpected holes (pinholes) or non-manifold edges.
    de = np.sort(pm.directed_edges(), axis=1)
    _, ecnt = np.unique(de, axis=0, return_counts=True)
    cand_bnd = int((ecnt == 1).sum())
    cand_nm = int((ecnt > 2).sum())
    topo_pen = 0.0
    if cand_nm > 0:
        topo_pen += min(15.0, 0.5 * cand_nm + 1.0)
    if cand_bnd > 0 and ref_surf.mesh.is_watertight:
        topo_pen += min(15.0, 0.25 * cand_bnd + 2.5)

    # Protrusion-tip fidelity: directly check sharp anatomical tips (teeth, claws, horns, spines)
    # so uniform solvers that shave off fine protrusions never beat adaptive solvers that keep them.
    tip_pen = 0.0
    tips = ref_surf.protrusion_tips()
    if len(tips):
        tip_d = float(np.percentile(surface_distance(cand_surf, ref_surf.v[tips]), 90) / diag)
        tip_pen = 0.6 * max(0.0, tip_d / (2.0 * tolerance) - 1.5)

    # Sharp-edge & sharp-corner fidelity: when preserving sharp features (hard-surface / CAD /
    # marked creases), directly measure distance along sharp edge segments AND vertex presence at
    # sharp corners so feature-exact solvers beat solvers that melt or stair-step crisp edges.
    sharp_pen = 0.0
    sharp_edge_p95 = 0.0
    sharp_edge_max = 0.0
    sharp_corner_max = 0.0
    if ref_surf.use_sharp:
        s_tol = max(tolerance, 1e-3)
        sharp_seg, _, corners = ref_surf.features()
        if sharp_seg.n > 0:
            mids = 0.5 * (sharp_seg.a + sharp_seg.b)
            pts_e = np.vstack([sharp_seg.a, mids, sharp_seg.b])
            if len(pts_e) > 6000:
                pts_e = pts_e[::max(1, len(pts_e) // 6000)]
            ed = surface_distance(cand_surf, pts_e) / diag
            sharp_edge_p95 = float(np.percentile(ed, 95))
            sharp_edge_max = float(ed.max())
            sharp_pen += (1.5 * (sharp_edge_p95 / s_tol)
                          + 0.35 * (sharp_edge_max / (3.0 * s_tol)))
        if len(corners) and len(pm.vertices):
            from scipy.spatial import cKDTree
            vtree = cKDTree(pm.vertices)
            cd = vtree.query(ref_surf.v[corners], workers=-1)[0] / diag
            corner_p95 = float(np.percentile(cd, 95))
            sharp_corner_max = float(cd.max())
            sharp_pen += 1.2 * (corner_p95 / s_tol)
        sharp_pen = min(3.5, sharp_pen)

    # Global quad-layout simplicity & singularity spectrum (SQuadGen 2026 + Holonomy index check):
    # gently rewards clean closed loops and penalizes valence-2 doublets, high-order stars (>=6),
    # and runaway spiral strips when choosing between competing quad layouts.
    layout_pen = 0.0
    layout_info = {"loop_simplicity": 1.0, "spiral_frac": 0.0, "doublets": 0, "high_stars": 0, "holonomy_ok": True}
    if want_quads and pm.quad_ratio >= 0.9 and pm.n_faces >= 16:
        from .topology import analyze_quad_layout
        layout_info = analyze_quad_layout(pm)
        n_v = max(len(pm.vertices), 1)
        dbl_pen = 0.20 * min(layout_info["doublets"], 12) / max(1.0, math.sqrt(pm.n_faces) / 12.0)
        star_pen = 1.2 * (layout_info["high_stars"] / n_v)
        spiral_pen = 0.35 * layout_info["spiral_frac"]
        layout_pen = min(1.5, dbl_pen + star_pen + spiral_pen)

    nf = pm.n_faces
    budget_dev = abs(math.log(max(nf, 1) / max(target_faces, 1)))
    terms = {
        "fidelity": (mean_d / tolerance
                     + 0.30 * p95 / (3 * tolerance)
                     + 0.10 * p99 / (5 * tolerance)
                     + tip_pen),
        "sharp_edges": sharp_pen,
        "normals": normal_dev / 12.0,
        "quality": 2.0 * (1.0 - float(np.mean(q))) + 2.0 * float(np.mean(q < 0.2)),
        "regularity": 1.5 * irr,
        "layout": layout_pen,
        "budget": 2.0 * max(0.0, budget_dev - 0.1),
        "flips": 30.0 * flipped,
        "quads": 4.0 * (1.0 - pm.quad_ratio) if want_quads else 0.0,
        "topology": topo_pen,
    }
    return {
        "score": float(sum(terms.values())),
        "terms": terms,
        "faces": nf,
        "vertices": int(len(pm.vertices)),
        "quad_ratio": pm.quad_ratio,
        "mean_dist": mean_d,
        "p95_dist": p95,
        "p99_dist": p99,
        "max_dist": max_d,
        "sharp_edge_p95": sharp_edge_p95,
        "sharp_edge_max": sharp_edge_max,
        "sharp_corner_max": sharp_corner_max,
        "loop_simplicity": layout_info["loop_simplicity"],
        "spiral_frac": layout_info["spiral_frac"],
        "doublets": layout_info["doublets"],
        "high_stars": layout_info["high_stars"],
        "holonomy_ok": layout_info["holonomy_ok"],
        "normal_dev_deg": normal_dev,
        "flipped_fraction": flipped,
        "mean_quality": float(np.mean(q)),
        "bad_elements": float(np.mean(q < 0.2)),
        "irregular_vertices": irr,
    }
