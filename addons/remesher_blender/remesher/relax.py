"""Tangential relaxation + reprojection with feature-line snapping.

Raw field-aligned extraction leaves vertices slightly off the surface and unevenly spaced.
This pass evens out spacing within the tangent plane, puts every vertex back on the
reference, keeps creases crisp by letting vertices slide along sharp edges, and pins
corners in place.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .polymesh import PolyMesh
from .surface import Surface, mesh_vertex_normals


def adjacency(pm: PolyMesh) -> sp.csr_matrix:
    e = pm.edges()
    n = len(pm.vertices)
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.concatenate([e[:, 0], e[:, 1]]),
                                             np.concatenate([e[:, 1], e[:, 0]]))), shape=(n, n))
    A = A.tocsr()
    A.data[:] = 1.0
    return A


def boundary_vertices(pm: PolyMesh) -> np.ndarray:
    d = np.sort(pm.directed_edges(), axis=1)
    uniq, counts = np.unique(d, axis=0, return_counts=True)
    mask = np.zeros(len(pm.vertices), dtype=bool)
    mask[uniq[counts == 1].ravel()] = True
    return mask


def mean_incident_edge(pm: PolyMesh) -> np.ndarray:
    e = pm.edges()
    L = np.linalg.norm(pm.vertices[e[:, 0]] - pm.vertices[e[:, 1]], axis=1)
    n = len(pm.vertices)
    s = np.bincount(e.ravel(), weights=np.repeat(L, 2), minlength=n)
    c = np.bincount(e.ravel(), minlength=n)
    return s / np.maximum(c, 1)


def relax_project(pm: PolyMesh, surf: Surface, iterations: int = 4, step: float = 0.5,
                  preserve_sharp: bool = True, sym_plane=None,
                  adaptive_density: bool = True, density_strength: float = 2.5) -> PolyMesh:
    pm = pm.copy()
    if len(pm.faces) == 0:
        return pm
    v = pm.vertices
    A = adjacency(pm)
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1
    bnd = boundary_vertices(pm)
    mean_e = mean_incident_edge(pm)
    radius = 0.45 * mean_e

    sharp, border, corners = surf.features()
    extra_guides = surf.extra_segset
    vn = mesh_vertex_normals(pm)
    v = surf.closest_oriented(v, vn)[0]

    locked = np.zeros(len(v), dtype=bool)
    lock_pos = np.zeros_like(v)
    if preserve_sharp and len(corners):
        cpos = surf.v[corners]
        tree = cKDTree(v)
        d, idx = tree.query(cpos, workers=-1)
        for ci in np.argsort(d):
            vi = idx[ci]
            if not locked[vi] and d[ci] < 1.6 * radius[vi]:
                locked[vi] = True
                lock_pos[vi] = cpos[ci]
    tips = surf.protrusion_tips()
    if len(tips):
        tpos = surf.v[tips]
        tree = cKDTree(v)
        d, idx = tree.query(tpos, workers=-1)
        for ci in np.argsort(d):
            vi = idx[ci]
            if not locked[vi] and d[ci] < 2.2 * radius[vi]:
                locked[vi] = True
                lock_pos[vi] = tpos[ci]

    on_sharp = np.zeros(len(v), dtype=bool)
    if preserve_sharp and sharp.n:
        _, d = sharp.project(v)
        on_sharp = (d < radius) & ~locked & ~bnd

    # Hard Curve / Grease-Pencil Flow-Guide loop locking: capture the closest continuous strip
    # of vertices along artist-drawn guide curves and lock them onto the guide polyline!
    on_guide = np.zeros(len(v), dtype=bool)
    if extra_guides is not None and extra_guides.n:
        _, dg = extra_guides.project(v)
        on_guide = (dg < 0.62 * mean_e) & ~locked & ~bnd

    on_sym = np.zeros(len(v), dtype=bool)
    if sym_plane is not None:
        on_sym = bnd & (np.abs(sym_plane.signed_dist(v)) < 2.0 * radius)

    # r-Adaptive density-weighted monitor function: concentrates quad rings toward painted density,
    # drawn Flow Guides, and high-detail anatomy (faces, eyes, mouths, fingers, teeth, claws)
    # without adding any T-junctions or extra irregular poles!
    # r-Adaptive density-weighted relaxation: strong for artist-painted VGroups & Flow Guides,
    # gentle & noise-safe for automatic anatomical curvature detail, finishing with 2 uniform
    # quality-fairing iterations (while keeping sharp edges & Flow Guides locked!).
    has_artist_guide = surf.has_density or (extra_guides is not None and extra_guides.n > 0)
    use_r_adapt = adaptive_density or has_artist_guide
    guide_rad = float(2.5 * np.median(mean_e)) if len(mean_e) else 0.0
    if has_artist_guide:
        alpha = min(2.0, 0.85 * max(density_strength - 1.0, 0.8)) if surf.has_density else 1.4
        n_adapt = max(iterations, 8)
    elif adaptive_density:
        alpha = 0.55
        n_adapt = max(iterations, 4)
    else:
        alpha = 0.0
        n_adapt = 0
    n_total = max(iterations, n_adapt + (2 if alpha > 0.0 else 0))

    d_eff = None
    for it in range(n_total):
        if alpha > 0.0 and it < n_adapt:
            if d_eff is None or (it % 4 == 0):
                d_eff = surf.effective_density_at(v, auto_detail=adaptive_density, guide_radius=guide_rad)
            dw = 1.0 + alpha * d_eff
            W = A.multiply(dw[None, :])
            wsum = np.maximum(np.asarray(W.sum(axis=1)).ravel(), 1e-12)
            avg = (W @ v) / wsum[:, None]
        else:
            avg = (A @ v) / deg[:, None]
        delta = avg - v
        _, fid, _, _ = surf.closest_oriented(v, vn)
        nrm = surf.face_normals[fid]
        delta -= np.einsum("ij,ij->i", delta, nrm)[:, None] * nrm
        delta[locked] = 0.0
        v = v + step * delta
        v = surf.closest_oriented(v, vn)[0]
        if border.n and bnd.any():
            v[bnd] = border.project(v[bnd])[0]
        if sym_plane is not None and on_sym.any():
            v[on_sym] = sym_plane.project(v[on_sym])
        if on_sharp.any():
            v[on_sharp] = sharp.project(v[on_sharp])[0]
        if it == 1 and preserve_sharp and sharp.n:
            # Re-capture vertices that relaxed near a sharp crease so sharp ridges snap cleanly.
            _, d_re = sharp.project(v)
            on_sharp = on_sharp | ((d_re < 0.85 * radius) & ~locked & ~bnd)
            if on_sharp.any():
                v[on_sharp] = sharp.project(v[on_sharp])[0]
        if on_guide.any() and extra_guides is not None:
            # Project onto drawn Flow Guide curve AND keep on reference surface!
            v[on_guide] = surf.closest(extra_guides.project(v[on_guide])[0])[0]
        v[locked] = lock_pos[locked]

    pm.vertices = v
    # Inversion-free Symmetric Dirichlet fairing pass on free interior quad vertices
    # (keeps all sharp creases, corners, guides, tips, boundaries & symmetry seams locked!).
    if pm.quad_ratio > 0.5 and iterations >= 4:
        from .fairing import symmetric_dirichlet_fair
        sd_lock = locked | bnd | on_sharp | on_guide | on_sym
        pm = symmetric_dirichlet_fair(pm, surf, locked_mask=sd_lock, iterations=4, sym_plane=sym_plane)
    pm.meta["feature_vertices"] = np.nonzero(on_sharp | on_guide | locked)[0]
    return pm
