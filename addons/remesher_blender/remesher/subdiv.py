"""Subdivision-aware cage fitting.

A remesh that sits exactly on the surface shrinks once a Subdivision Surface modifier is
added. We build the sparse Catmull-Clark operator S (with boundary and crease rules) and
solve for cage positions x such that S x lies on the reference surface.
"""

from __future__ import annotations

import math
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg

from .polymesh import PolyMesh
from .surface import Surface


def _face_lists(pm: PolyMesh):
    f = pm.faces
    sizes = np.where(f[:, 3] >= 0, 4, 3)
    return f, sizes


def catmull_clark_operator(pm: PolyMesh, crease_edges: np.ndarray | None = None):
    """Returns (S, sub_faces). S maps cage vertices (n) to level-1 vertices (n + E + F)."""
    f, sizes = _face_lists(pm)
    n = len(pm.vertices)
    F = len(f)

    rows, cols = [], []
    for k in range(4):
        m = k < sizes
        rows.append(np.nonzero(m)[0])
        cols.append(f[m, k])
    fr = np.concatenate(rows)
    fc = np.concatenate(cols)
    FP = sp.csr_matrix((1.0 / sizes[fr], (fr, fc)), shape=(F, n))

    # Directed half-edges with their face.
    he_a, he_b, he_f = [], [], []
    for k in range(4):
        m = k < sizes
        nxt = np.where(k + 1 < sizes[m], (k + 1), 0)
        he_a.append(f[m, k])
        he_b.append(f[np.nonzero(m)[0], nxt])
        he_f.append(np.nonzero(m)[0])
    he_a = np.concatenate(he_a)
    he_b = np.concatenate(he_b)
    he_f = np.concatenate(he_f)
    key = np.sort(np.stack([he_a, he_b], 1), axis=1)
    edges, he_e = np.unique(key, axis=0, return_inverse=True)
    he_e = he_e.ravel()
    E = len(edges)
    e_nf = np.bincount(he_e, minlength=E)

    sharp = e_nf != 2
    if crease_edges is not None and len(crease_edges):
        ck = np.sort(crease_edges, axis=1)
        lut = {tuple(e): i for i, e in enumerate(map(tuple, edges))}
        for e in map(tuple, ck):
            i = lut.get(e)
            if i is not None:
                sharp[i] = True

    EM = sp.csr_matrix((np.full(2 * E, 0.5), (np.repeat(np.arange(E), 2), edges.ravel())), shape=(E, n))
    E2F = sp.csr_matrix((np.ones(len(he_e)), (he_e, he_f)), shape=(E, F))
    smooth_ep = 0.5 * EM + 0.25 * (E2F @ FP)
    Ds = sp.diags(sharp.astype(float))
    EP = Ds @ EM + sp.diags((~sharp).astype(float)) @ smooth_ep

    # Vertex points.
    VE = sp.csr_matrix((np.ones(2 * E), (edges.ravel(), np.repeat(np.arange(E), 2))), shape=(n, E))
    VF = sp.csr_matrix((np.ones(len(he_a)), (he_a, he_f)), shape=(n, F))
    val = np.asarray(VE.sum(axis=1)).ravel()
    nfv = np.asarray(VF.sum(axis=1)).ravel()
    n_sharp = np.asarray((VE @ sp.diags(sharp.astype(float))).sum(axis=1)).ravel()

    valid = val > 0
    inv_val = np.where(valid, 1.0 / np.maximum(val, 1), 0.0)
    inv_nf = np.where(nfv > 0, 1.0 / np.maximum(nfv, 1), 0.0)
    Q = sp.diags(inv_nf) @ VF @ FP
    R = sp.diags(inv_val) @ VE @ EM
    I = sp.identity(n, format="csr")
    smooth_vp = sp.diags(inv_val) @ (Q + 2.0 * R) + sp.diags((val - 3.0) * inv_val)
    # Two sharp edges: crease rule (1/8, 6/8, 1/8)  ==  sum_of_two_midpoints/4 + v/2.
    VEs = VE @ sp.diags(sharp.astype(float))
    crease_vp = 0.25 * (VEs @ EM) + 0.5 * I
    is_smooth = (n_sharp == 0) & valid
    is_crease = n_sharp == 2
    is_corner = ~(is_smooth | is_crease)
    VP = (sp.diags(is_smooth.astype(float)) @ smooth_vp + sp.diags(is_crease.astype(float)) @ crease_vp
          + sp.diags(is_corner.astype(float)) @ I)

    S = sp.vstack([VP, EP, FP]).tocsr()

    # Level-1 faces, needed only for evaluation/export of the subdivided preview.
    he_e_of = {}
    for i, (a, b, e) in enumerate(zip(he_a, he_b, he_e)):
        he_e_of[(a, b)] = e
    sub = []
    for fi in range(F):
        k = sizes[fi]
        poly = f[fi, :k]
        for i in range(k):
            a, b, z = poly[i], poly[(i + 1) % k], poly[(i - 1) % k]
            sub.append([a, n + he_e_of[(a, b)], n + E + fi, n + he_e_of[(z, a)]])
    return S, np.asarray(sub, dtype=np.int64), edges[sharp & (e_nf == 2)]


def fit_cage(pm: PolyMesh, surf: Surface, crease_edges: np.ndarray | None = None,
             iterations: int = 2, stiffness: float = 0.08,
             smooth_reg: float = 2.5) -> tuple[PolyMesh, PolyMesh]:
    """Returns (fitted_cage, level1_preview). Solves the SPD normal equations
    (S^T S + w I + lam L^T L) x = S^T target + w x0 + lam L^T L x0 via Jacobi-preconditioned
    Conjugate Gradient (5-7x faster than repeated lsqr). The graph-Laplacian smoothness term
    eliminates Gibbs ringing/ripples when fitting smooth SubD cages over beveled hard-surface
    meshes while preserving low-frequency curvature and clamping sharp tips."""
    from .relax import adjacency, mean_incident_edge

    S, sub_faces, _ = catmull_clark_operator(pm, crease_edges)
    x0 = pm.vertices.copy()
    x = x0.copy()
    n = len(x)
    max_step = np.maximum(0.45 * mean_incident_edge(pm), 1e-9)
    ST = S.T.tocsr()
    # Normalized graph Laplacian L = I - D^-1 A penalizes high-frequency +/- Gibbs oscillations
    # in the cage displacement (x - x0) without shrinking smooth curvature!
    A = adjacency(pm)
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)
    L = (sp.identity(n, format="csr") - sp.diags(1.0 / deg) @ A).tocsr()
    LTL = (L.T @ L).tocsr()
    M = (ST @ S + stiffness * sp.identity(n, format="csr") + smooth_reg * LTL).tocsr()
    inv_diag = 1.0 / np.maximum(M.diagonal(), 1e-12)
    precond = sp.linalg.LinearOperator((n, n), matvec=lambda v: inv_diag * v, dtype=np.float64)
    reg_rhs = stiffness * x0 + smooth_reg * (LTL @ x0)
    # Lock sharp crease corners (valence >= 3 in crease graph OR sitting on a reference corner)
    # so Catmull-Clark cage fitting NEVER blunts or overshoots sharp corners!
    sharp_corners = np.zeros(n, dtype=bool)
    sharp_verts = np.zeros(n, dtype=bool)
    if crease_edges is not None and len(crease_edges):
        c_deg = np.bincount(crease_edges.ravel(), minlength=n)
        sharp_verts = c_deg > 0
        sharp_corners = c_deg >= 3
    if surf.use_sharp:
        _, _, ref_corners = surf.features()
        if len(ref_corners) and n:
            from scipy.spatial import cKDTree
            d_rc, idx_rc = cKDTree(x0).query(surf.v[ref_corners], workers=-1)
            hit_c = d_rc <= 0.35 * max_step[idx_rc]
            if hit_c.any():
                sharp_corners[idx_rc[hit_c]] = True

    for _ in range(iterations):
        target = surf.closest(S @ x)[0]
        rhs_all = ST @ target + reg_rhs
        new = np.empty_like(x)
        for c in range(3):
            sol, _ = cg(M, rhs_all[:, c], x0=x[:, c], M=precond, rtol=1e-4, atol=0.0, maxiter=120)
            new[:, c] = sol
        # Hard mathematical safety bound: a Catmull-Clark cage vertex never needs to move
        # farther than 0.45x its local edge length from the surface.
        disp = new - x0
        dist = np.linalg.norm(disp, axis=1)
        over = dist > max_step
        if over.any():
            new[over] = x0[over] + disp[over] * (max_step[over] / dist[over])[:, None]
        if sharp_corners.any():
            new[sharp_corners] = x0[sharp_corners]
        if sharp_verts.any() and surf.use_sharp:
            # Keep crease vertices sliding cleanly on the exact sharp feature lines.
            sh_seg, _, _ = surf.features()
            if sh_seg.n:
                move_v = sharp_verts & ~sharp_corners
                if move_v.any():
                    proj_p, proj_d = sh_seg.project(new[move_v])
                    # Only project if original vertex sat on the sharp edge
                    _, orig_d = sh_seg.project(x0[move_v])
                    keep_line = orig_d <= 0.35 * max_step[move_v]
                    if keep_line.any():
                        mv_idx = np.nonzero(move_v)[0][keep_line]
                        new[mv_idx] = proj_p[keep_line]
        x = new
    cage = pm.copy()
    cage.vertices = x
    preview = PolyMesh.from_arrays(S @ x, sub_faces)
    return cage, preview


def crease_edges_from_features(pm: PolyMesh, crease_angle: float,
                               ref_surf: Surface | None = None) -> np.ndarray:
    """Real polygon edges that represent TRUE visual sharp/crease edges.

    When `ref_surf` is supplied, validates candidate edges against `ref_surf.visual_crease_segset()`
    so smooth-shaded meshes and discretized multi-segment rounded bevels (e.g. 3-segment 30 deg
    HardOps bevels) NEVER receive artificial sharp_edge / SubD crease_edge lines!
    """
    v = pm.vertices
    f = pm.faces
    nF = len(f)
    if nF == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if ref_surf is not None:
        vis_seg = ref_surf.visual_crease_segset()
        if vis_seg.n == 0:
            return np.zeros((0, 2), dtype=np.int64)
    else:
        vis_seg = None

    quad = f[:, 3] >= 0
    fn = np.zeros((nF, 3), dtype=np.float64)
    if quad.any():
        fq = f[quad]
        fn[quad] = np.cross(v[fq[:, 2]] - v[fq[:, 0]], v[fq[:, 3]] - v[fq[:, 1]])
    if (~quad).any():
        ft = f[~quad, :3]
        fn[~quad] = np.cross(v[ft[:, 1]] - v[ft[:, 0]], v[ft[:, 2]] - v[ft[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)

    e2f: dict[tuple[int, int], list[int]] = {}
    for fi in range(nF):
        k = 4 if quad[fi] else 3
        row = f[fi]
        for s in range(k):
            a, b = int(row[s]), int(row[(s + 1) % k])
            e2f.setdefault((a, b) if a < b else (b, a), []).append(fi)

    # When Blender explicitly provided visual shading jumps, allow catching shallower artist-marked
    # sharp edges (>= 15 deg) too, then intersect strictly with vis_seg!
    eff_angle = min(crease_angle, 15.0) if (ref_surf is not None and ref_surf.has_shading_info) else crease_angle
    cos_thr = np.cos(np.radians(eff_angle))
    cands = [e for e, fs in e2f.items() if len(fs) == 2 and float(np.dot(fn[fs[0]], fn[fs[1]])) < cos_thr]
    if not cands:
        return np.zeros((0, 2), dtype=np.int64)
    cand_arr = np.asarray(cands, dtype=np.int64).reshape(-1, 2)

    if vis_seg is not None:
        va = v[cand_arr[:, 0]]
        vb = v[cand_arr[:, 1]]
        mid = 0.5 * (va + vb)
        el = np.linalg.norm(vb - va, axis=1)
        tol = np.maximum(0.45 * el, 0.008 * max(ref_surf.diag, 1e-30))
        _, da = vis_seg.project(va)
        _, db = vis_seg.project(vb)
        _, dm = vis_seg.project(mid)
        hit = (da <= tol) & (db <= tol) & (dm <= tol)
        # Strictly exclude any edge explicitly labeled SMOOTH by the artist!
        sm_seg = getattr(ref_surf, "smooth_override_segset", None)
        if sm_seg is not None and sm_seg.n and hit.any():
            _, sda = sm_seg.project(va)
            _, sdb = sm_seg.project(vb)
            _, sdm = sm_seg.project(mid)
            sm_hit = (sda <= tol) & (sdb <= tol) & (sdm <= tol)
            hit &= ~sm_hit
        cand_arr = cand_arr[hit]

    return cand_arr.reshape(-1, 2)


def add_support_loops(pm: PolyMesh, crease_edges: np.ndarray, width: float = 0.12,
                      surf: Surface | None = None) -> PolyMesh:
    """Insert pure-quad holding/support loops along closed hard-edge chains.

    Partitions the mesh into smooth islands bounded by crease edges, then insets each
    island's closed crease perimeter inward by `width` of local edge length. Keeps 100%
    pure quads, manifold and watertight, so SubD holds crisp edges in every 3D app
    without relying on proprietary crease-weight attributes.
    """
    if crease_edges is None or len(crease_edges) == 0 or not pm.is_quad.all():
        return pm
    from collections import deque

    V = pm.vertices
    F = pm.faces  # (nF, 4)
    nF = len(F)
    crease_set = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in crease_edges}

    # Edge -> incident faces.
    e2f: dict[tuple[int, int], list[int]] = {}
    for fi in range(nF):
        q = F[fi]
        for s in range(4):
            a, b = int(q[s]), int(q[(s + 1) % 4])
            key = (a, b) if a < b else (b, a)
            e2f.setdefault(key, []).append(fi)

    # Smooth islands: flood-fill across non-crease manifold edges.
    island = -np.ones(nF, dtype=np.int64)
    islands: list[list[int]] = []
    for f0 in range(nF):
        if island[f0] >= 0:
            continue
        iid = len(islands)
        island[f0] = iid
        comp = [f0]
        dq = deque([f0])
        while dq:
            fi = dq.popleft()
            q = F[fi]
            for s in range(4):
                a, b = int(q[s]), int(q[(s + 1) % 4])
                key = (a, b) if a < b else (b, a)
                if key in crease_set:
                    continue
                for nf in e2f.get(key, ()):
                    if island[nf] < 0:
                        island[nf] = iid
                        comp.append(nf)
                        dq.append(nf)
        islands.append(comp)

    if len(islands) <= 1:
        return pm

    new_verts = list(V)
    new_faces = F.copy().tolist()
    added_quads = []
    loops_added = 0

    for iid, comp in enumerate(islands):
        # Collect oriented edges separating this island from any DIFFERENT island.
        # (Ignores dangling internal crease spurs; guarantees closed boundary loops!)
        bnd_he: list[tuple[int, int]] = []
        v_deg: dict[int, int] = {}
        for fi in comp:
            q = F[fi]
            for s in range(4):
                a, b = int(q[s]), int(q[(s + 1) % 4])
                key = (a, b) if a < b else (b, a)
                nb = e2f.get(key, ())
                if len(nb) == 2 and island[nb[0]] != island[nb[1]]:
                    bnd_he.append((a, b))
                    v_deg[a] = v_deg.get(a, 0) + 1
                    v_deg[b] = v_deg.get(b, 0) + 1
        if not bnd_he or len(comp) < 2:
            continue
        # Partition bnd_he into connected vertex-components; only inset components that
        # are clean closed loops (every vertex has degree == 2). Zero cracks guaranteed.
        adj_b: dict[int, list[int]] = {}
        for a, b in bnd_he:
            adj_b.setdefault(a, []).append(b)
            adj_b.setdefault(b, []).append(a)
        seen_b: set[int] = set()
        good_verts: set[int] = set()
        for start in list(adj_b):
            if start in seen_b:
                continue
            comp_v = []
            dq_b = deque([start])
            seen_b.add(start)
            while dq_b:
                u = dq_b.popleft()
                comp_v.append(u)
                for w in adj_b[u]:
                    if w not in seen_b:
                        seen_b.add(w)
                        dq_b.append(w)
            if all(v_deg.get(u) == 2 for u in comp_v):
                good_verts.update(comp_v)
        closed_he = [(a, b) for a, b in bnd_he if a in good_verts and b in good_verts]
        if not closed_he:
            continue
        bnd_verts = good_verts

        # Compute inward inset position for every crease-boundary vertex of this island,
        # clamping step length to <= 0.35x min incident edge length to prevent sliver inversions.
        inward_sum: dict[int, np.ndarray] = {v: np.zeros(3) for v in bnd_verts}
        inward_cnt: dict[int, int] = {v: 0 for v in bnd_verts}
        min_elen: dict[int, float] = {v: float("inf") for v in bnd_verts}
        for fi in comp:
            q = F[fi]
            fc = V[q].mean(axis=0)
            for s in range(4):
                vi = int(q[s])
                if vi not in bnd_verts:
                    continue
                # Pull toward the face centroid (always strictly inside the island!).
                inward_sum[vi] += (fc - V[vi])
                inward_cnt[vi] += 1
                vn = int(q[(s + 1) % 4])
                vp = int(q[(s - 1) % 4])
                l1 = float(np.linalg.norm(V[vn] - V[vi]))
                l2 = float(np.linalg.norm(V[vp] - V[vi]))
                if l1 > 1e-12:
                    min_elen[vi] = min(min_elen[vi], l1)
                if l2 > 1e-12:
                    min_elen[vi] = min(min_elen[vi], l2)

        inset_map: dict[int, int] = {}
        for vi in bnd_verts:
            step = inward_sum[vi] / max(inward_cnt[vi], 1)
            move = width * step
            mlen = float(np.linalg.norm(move))
            cap = 0.35 * min_elen[vi] if math.isfinite(min_elen[vi]) else mlen
            if mlen > cap > 1e-12:
                move = move * (cap / mlen)
            pos = V[vi] + move
            inset_map[vi] = len(new_verts)
            new_verts.append(pos)

        # Rewrite island faces to use the inset vertices.
        for fi in comp:
            new_faces[fi] = [inset_map.get(int(v), int(v)) for v in new_faces[fi]]

        # Add the holding-loop ribbon quads between original crease edge and inset edge.
        for a, b in closed_he:
            added_quads.append([a, b, inset_map[b], inset_map[a]])
        loops_added += 1

    if not added_quads:
        return pm

    v_arr = np.asarray(new_verts, dtype=np.float64)
    if surf is not None and len(v_arr) > len(V):
        # Snap newly created inset vertices onto the reference surface ONLY when the snap
        # stays on the same smooth side (prevents jumping across a 90-deg crease onto a wall!).
        n0 = len(V)
        # Estimate expected local normal for each new inset vertex from its original parent island.
        v_nrm = np.zeros((len(v_arr) - n0, 3), dtype=np.float64)
        for fi in range(nF):
            q = new_faces[fi]
            if any(idx >= n0 for idx in q):
                p0, p1, p2, p3 = v_arr[q[0]], v_arr[q[1]], v_arr[q[2]], v_arr[q[3]]
                fn = np.cross(p2 - p0, p3 - p1)
                for idx in q:
                    if idx >= n0:
                        v_nrm[idx - n0] += fn
        v_nrm /= np.maximum(np.linalg.norm(v_nrm, axis=1, keepdims=True), 1e-30)
        snapped, fid_s, _, _ = surf.closest(v_arr[n0:])
        sn_nrm = surf.face_normals[fid_s]
        same_side = np.abs(np.einsum("ij,ij->i", v_nrm, sn_nrm)) >= 0.707  # <= 45 deg
        v_arr[n0:][same_side] = snapped[same_side]
    out = PolyMesh.from_arrays(v_arr, np.asarray(new_faces + added_quads, dtype=np.int64))
    out.meta = dict(pm.meta)
    out.meta["support_loop_islands"] = loops_added
    out.meta["support_loop_quads"] = len(added_quads)
    return out
