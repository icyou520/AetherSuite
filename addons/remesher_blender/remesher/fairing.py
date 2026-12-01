"""Inversion-free Symmetric Dirichlet quad fairing (Smith & Schaefer).

Minimizes the tangent-plane Symmetric Dirichlet distortion energy across all 4 corners
of every quad:

    E_SD(J) = 0.5 * (||J||_F^2 + ||J^{-1}||_F^2)
            = 0.5 * ||J||_F^2 * (1 + 1 / det(J)^2)

As det(J) -> 0+ (an approaching quad fold/inversion), E_SD -> +inf, acting as an exact
mathematical barrier against flipped or collapsed quads while driving every free quad
toward ideal 90-degree squareness and isotropic aspect ratio.
"""

from __future__ import annotations

import math

import numpy as np

from .polymesh import PolyMesh
from .surface import Surface, mesh_vertex_normals


def _quad_corner_sd_energy_and_grad(v: np.ndarray, quads: np.ndarray,
                                    target_h: np.ndarray):
    """Vectorized Symmetric Dirichlet energy & analytical 3D gradient over all 4 quad corners.

    For each corner triangle (v_c, v_a=v_next, v_b=v_prev) with e1 = v_a - v_c, e2 = v_b - v_c,
    ideal right-triangle edge length h:
      ||J||_F^2 = (|e1|^2 + |e2|^2) / h^2
      det(J)    = ((e1 x e2) . n_hat) / h^2
      E(J)      = 0.5 * ||J||_F^2 * (1 + 1 / det(J)^2)

    Returns:
      total_energy: float
      grad: (nV, 3) analytical gradient dE / dv
      n_inverted: int count of inverted/degenerate corners (det <= 1e-6)
      valid_mask: (4 * nQ,) bool mask of corners with det > 1e-6
    """
    nV = len(v)
    nQ = len(quads)
    if nQ == 0:
        return 0.0, np.zeros((nV, 3), dtype=np.float64), 0, np.zeros(0, dtype=bool)

    # Quad unit normals (from diagonals, invariant to slight non-planarity)
    p0, p1, p2, p3 = v[quads[:, 0]], v[quads[:, 1]], v[quads[:, 2]], v[quads[:, 3]]
    qn = np.cross(p2 - p0, p3 - p1)
    qlen = np.linalg.norm(qn, axis=1, keepdims=True)
    qn = np.where(qlen > 1e-20, qn / np.maximum(qlen, 1e-20), np.array([[0.0, 0.0, 1.0]]))

    # Build all 4*nQ corner triples (c, a=next, b=prev)
    ic = np.concatenate([quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]])
    ia = np.concatenate([quads[:, 1], quads[:, 2], quads[:, 3], quads[:, 0]])
    ib = np.concatenate([quads[:, 3], quads[:, 0], quads[:, 1], quads[:, 2]])
    n_rep = np.tile(qn, (4, 1))
    inv_h2 = np.tile(1.0 / np.maximum(target_h * target_h, 1e-24), 4)

    e1 = v[ia] - v[ic]
    e2 = v[ib] - v[ic]
    s1 = np.einsum("ij,ij->i", e1, e1)
    s2 = np.einsum("ij,ij->i", e2, e2)
    frob2 = (s1 + s2) * inv_h2  # ||J||_F^2

    c12 = np.cross(e1, e2)
    det = np.einsum("ij,ij->i", c12, n_rep) * inv_h2  # signed det(J)

    valid = det > 1e-5
    n_inv = int((~valid).sum())
    if not valid.any():
        return float("inf"), np.zeros((nV, 3), dtype=np.float64), n_inv, valid

    # Clamp det slightly for numerical safety on extreme sliver corners while still penalizing heavily
    d_safe = np.where(valid, det, 1e-5)
    inv_d2 = 1.0 / (d_safe * d_safe)
    inv_d3 = inv_d2 / d_safe

    # E = 0.5 * frob2 * (1 + 1/det^2)  (minimum is 2.0 at exact square!)
    e_corner = np.where(valid, 0.5 * frob2 * (1.0 + inv_d2), 0.0)
    total_e = float(e_corner.sum())

    # Analytical derivatives:
    #   dE / d(frob2) = 0.5 * (1 + 1/det^2)
    #   dE / d(det)   = -frob2 / det^3
    #   d(frob2)/de1  = 2 * inv_h2 * e1
    #   d(frob2)/de2  = 2 * inv_h2 * e2
    #   d(det)/de1    = inv_h2 * (e2 x n_hat)
    #   d(det)/de2    = inv_h2 * (n_hat x e1)
    c_frob = np.where(valid, (1.0 + inv_d2) * inv_h2, 0.0)
    c_det = np.where(valid, -frob2 * inv_d3 * inv_h2, 0.0)

    # Cap per-corner gradient magnitude on near-degenerate corners so a single sliver never swamps the mesh
    c_frob = np.minimum(c_frob, 1e6 * inv_h2)
    c_det = np.maximum(c_det, -1e6 * inv_h2)

    g_e1 = c_frob[:, None] * e1 + c_det[:, None] * np.cross(e2, n_rep)
    g_e2 = c_frob[:, None] * e2 + c_det[:, None] * np.cross(n_rep, e1)

    grad = np.zeros((nV, 3), dtype=np.float64)
    np.add.at(grad, ia, g_e1)
    np.add.at(grad, ib, g_e2)
    np.add.at(grad, ic, -(g_e1 + g_e2))
    return total_e, grad, n_inv, valid


def symmetric_dirichlet_fair(pm: PolyMesh, surf: Surface,
                             locked_mask: np.ndarray | None = None,
                             iterations: int = 8,
                             sym_plane=None) -> PolyMesh:
    """Run inversion-free tangential Symmetric Dirichlet fairing on free quad vertices.

    Strictly preserves all locked vertices (sharp corners, feature curves, boundaries)
    and uses backtracking line-search to guarantee zero newly inverted quads and
    monotonically decreasing distortion energy.
    """
    quad_mask = pm.faces[:, 3] >= 0
    if not quad_mask.any() or iterations <= 0:
        return pm

    pm = pm.copy()
    v = pm.vertices.copy()
    nV = len(v)
    quads = pm.faces[quad_mask]

    locked = np.zeros(nV, dtype=bool)
    if locked_mask is not None:
        locked |= locked_mask[:nV]

    # Always protect open boundary vertices (and symmetry seam vertices if present)
    de = np.sort(pm.directed_edges(), axis=1)
    ue, ec = np.unique(de, axis=0, return_counts=True)
    bnd_verts = ue[ec == 1].ravel()
    locked[bnd_verts] = True

    free = ~locked
    if not free.any():
        return pm

    # Target ideal edge length per quad: sqrt(current quad area), gently clamped so we optimize
    # quad squareness & isotropy without fighting deliberate adaptive density or holding loops.
    p0, p1, p2, p3 = v[quads[:, 0]], v[quads[:, 1]], v[quads[:, 2]], v[quads[:, 3]]
    q_area = 0.5 * np.linalg.norm(np.cross(p2 - p0, p3 - p1), axis=1)
    med_h = math.sqrt(max(float(np.median(q_area)), 1e-24))
    target_h = np.clip(np.sqrt(np.maximum(q_area, 1e-24)), 0.35 * med_h, 3.0 * med_h)

    # Diagonal scale preconditioner (approximate local Hessian diagonal ~ incident_quads * 8 / h^2)
    h_diag = np.zeros(nV, dtype=np.float64)
    w_q = 8.0 / np.maximum(target_h * target_h, 1e-24)
    for k in range(4):
        np.add.at(h_diag, quads[:, k], w_q)
    inv_H = np.where(h_diag > 1e-24, 1.0 / np.maximum(h_diag, 1e-24), 0.0)

    # Local max step cap per vertex (0.25x local mean edge length)
    e = pm.edges()
    L = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    esum = np.bincount(e.ravel(), weights=np.repeat(L, 2), minlength=nV)
    ecnt = np.maximum(np.bincount(e.ravel(), minlength=nV), 1)
    max_step = 0.25 * (esum / ecnt)

    e_cur, grad, n_inv_cur, _ = _quad_corner_sd_energy_and_grad(v, quads, target_h)
    if not np.isfinite(e_cur):
        return pm

    # Compute initial vertex normals for 6D (x, y, z, s*n) normal-aware projection (prevents thin-wall snap-through!).
    vn = mesh_vertex_normals(pm)

    for _ in range(iterations):
        # Preconditioned descent direction in the surface tangent plane
        d = -grad * inv_H[:, None]
        d[locked] = 0.0

        _, fid, _, _ = surf.closest_oriented(v[free], vn[free])
        nrm = surf.face_normals[fid]
        df = d[free]
        df -= np.einsum("ij,ij->i", df, nrm)[:, None] * nrm
        dlen = np.linalg.norm(df, axis=1)
        cap = max_step[free]
        over = dlen > cap
        if over.any():
            df[over] *= (cap[over] / np.maximum(dlen[over], 1e-30))[:, None]
        d[free] = df

        if float(np.linalg.norm(df, axis=1).max()) < 1e-9 * max(surf.diag, 1.0):
            break

        # Backtracking line-search: strictly accept ONLY inversion-free energy-decreasing steps!
        accepted = False
        alpha = 0.65
        for _ls in range(5):
            v_try = v.copy()
            v_try[free] = surf.closest_oriented(v[free] + alpha * d[free], vn[free])[0]
            if sym_plane is not None:
                # Never cross symmetry half-space
                sd = sym_plane.signed_dist(v_try[free])
                neg = sd < 0.0
                if neg.any():
                    idx_f = np.nonzero(free)[0][neg]
                    v_try[idx_f] = sym_plane.project(v_try[idx_f])
            e_try, g_try, n_inv_try, _ = _quad_corner_sd_energy_and_grad(v_try, quads, target_h)
            if n_inv_try <= n_inv_cur and e_try < e_cur * (1.0 - 1e-5):
                v = v_try
                e_cur = e_try
                grad = g_try
                n_inv_cur = n_inv_try
                accepted = True
                break
            alpha *= 0.45
        if not accepted:
            break

    pm.vertices = v
    return pm
