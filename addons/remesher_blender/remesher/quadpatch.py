"""Structured Quad-Patch / Motorcycle-Graph Solver (QuadWild-style).

Takes a field-aligned quad mesh, partitions it into exact topological rectangles via the
combinatorial Motorcycle Graph (Eppstein et al. 2008), solves curvature-adaptive integer
subdivisions across opposite patch sides using HiGHS MILP (zero T-junctions, zero
spirals), and re-tessellates every patch as a regular (M x N) grid.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp
import trimesh

from . import methods
from .polymesh import PolyMesh, split_trimesh


def _build_quad_topology(pm: PolyMesh):
    """Half-edge tables for a pure quad mesh. Returns None if non-manifold or has tris."""
    if len(pm.faces) == 0 or not pm.is_quad.all():
        return None
    F = len(pm.faces)
    V = len(pm.vertices)
    faces = pm.faces  # (F, 4)
    # Half-edge h = 4*f + s goes from faces[f, s] -> faces[f, (s+1)%4].
    he_u = faces.ravel()
    he_v = np.roll(faces, -1, axis=1).ravel()
    he_f = np.repeat(np.arange(F), 4)
    he_s = np.tile(np.arange(4), F)

    # Directed edge lookup for twins.
    edge_map: dict[tuple[int, int], int] = {}
    twin = -np.ones(4 * F, dtype=np.int64)
    for h in range(4 * F):
        u, v = int(he_u[h]), int(he_v[h])
        if (u, v) in edge_map:
            return None  # non-manifold directed edge
        edge_map[(u, v)] = h
    for h in range(4 * F):
        t = edge_map.get((int(he_v[h]), int(he_u[h])), -1)
        twin[h] = t

    # Outgoing half-edges per vertex.
    v_out: list[list[int]] = [[] for _ in range(V)]
    for h in range(4 * F):
        v_out[int(he_u[h])].append(h)

    is_bnd_v = np.zeros(V, dtype=bool)
    for h in range(4 * F):
        if twin[h] < 0:
            is_bnd_v[int(he_u[h])] = True
            is_bnd_v[int(he_v[h])] = True

    # Vertex valence = number of incident undirected edges.
    edges = np.sort(np.stack([he_u, he_v], 1), axis=1)
    uniq_e = np.unique(edges, axis=0)
    val = np.bincount(uniq_e.ravel(), minlength=V)

    return {
        "F": F, "V": V, "faces": faces,
        "u": he_u, "v": he_v, "f": he_f, "s": he_s,
        "twin": twin, "v_out": v_out, "is_bnd_v": is_bnd_v, "val": val,
    }


def _opposite_outgoing(topo, h_in: int) -> int:
    """Given incoming half-edge u->v at an interior valence-4 vertex v, return straight-ahead v->w."""
    # Rotate around v: h_in ends at v; next edge of h_in's face leaves v: h1 = f*4 + (s+1)%4.
    # Twin of h1 enters v on the next face; its next edge h2 leaves v (that's straight across!).
    f1 = topo["f"][h_in]
    s1 = (topo["s"][h_in] + 1) % 4
    h1 = int(f1 * 4 + s1)
    t1 = int(topo["twin"][h1])
    if t1 < 0:
        return -1
    f2 = topo["f"][t1]
    s2 = (topo["s"][t1] + 1) % 4
    return int(f2 * 4 + s2)


def _sharp_undirected_edges(pm: PolyMesh, topo, crease_angle: float) -> set[tuple[int, int]]:
    if crease_angle <= 0:
        return set()
    v = pm.vertices
    f = pm.faces
    nrm = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 3]] - v[f[:, 1]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    cos_thr = math.cos(math.radians(crease_angle))
    sharp = set()
    twin = topo["twin"]
    hu, hv, hf = topo["u"], topo["v"], topo["f"]
    for h in range(len(twin)):
        t = int(twin[h])
        if t > h:
            if float(np.dot(nrm[hf[h]], nrm[hf[t]])) < cos_thr:
                a, b = int(hu[h]), int(hv[h])
                sharp.add((a, b) if a < b else (b, a))
    return sharp


def _motorcycle_graph(pm: PolyMesh, topo, crease_angle: float) -> set[tuple[int, int]]:
    """Trace combinatorial Motorcycle Graph. Returns set of cut undirected edges (min, max)."""
    V = topo["V"]
    val = topo["val"]
    is_bnd = topo["is_bnd_v"]
    twin = topo["twin"]
    hu, hv = topo["u"], topo["v"]

    cut_edges: set[tuple[int, int]] = set()
    visited_v = np.zeros(V, dtype=bool)

    # All boundary edges and sharp crease edges are pre-cut.
    for h in range(len(twin)):
        if twin[h] < 0:
            a, b = int(hu[h]), int(hv[h])
            cut_edges.add((a, b) if a < b else (b, a))
            visited_v[a] = True
            visited_v[b] = True

    sharp = _sharp_undirected_edges(pm, topo, crease_angle)
    for a, b in sharp:
        cut_edges.add((a, b))
        visited_v[a] = True
        visited_v[b] = True

    # Launch motorcycles from singularities, sharp-edge corners, and boundary non-regular corners.
    sharp_deg = np.zeros(V, dtype=np.int64)
    for a, b in sharp:
        sharp_deg[a] += 1
        sharp_deg[b] += 1

    # Also detect 90-degree turns along sharp creases (two adjacent sharp edges on one quad).
    sharp_turn = np.zeros(V, dtype=bool)
    faces = topo["faces"]
    for f in range(topo["F"]):
        for s in range(4):
            v0 = int(faces[f, s])
            vp = int(faces[f, (s + 3) % 4])
            vn = int(faces[f, (s + 1) % 4])
            e1 = (v0, vp) if v0 < vp else (vp, v0)
            e2 = (v0, vn) if v0 < vn else (vn, v0)
            if e1 in sharp and e2 in sharp:
                sharp_turn[v0] = True

    singular = ((~is_bnd) & (val != 4)) | (is_bnd & (val != 3)) | (sharp_deg >= 3) | (sharp_deg == 1) | sharp_turn
    visited_v[singular] = True

    q = deque()
    for vi in np.nonzero(singular)[0]:
        for h in topo["v_out"][int(vi)]:
            a, b = int(hu[h]), int(hv[h])
            e = (a, b) if a < b else (b, a)
            if e not in cut_edges:
                q.append(h)

    def advance(queue):
        while queue:
            h = queue.popleft()
            a, b = int(hu[h]), int(hv[h])
            e = (a, b) if a < b else (b, a)
            if e in cut_edges:
                continue
            cut_edges.add(e)
            if visited_v[b]:
                continue
            visited_v[b] = True
            if not is_bnd[b] and val[b] == 4:
                nxt = _opposite_outgoing(topo, h)
                if nxt >= 0:
                    queue.append(nxt)

    advance(q)

    # Guarantee zero non-rectangular patches (e.g. cylindrical bands or remaining L-corners):
    # if any patch is non-rectangular, cut one straight loop across it and repeat.
    for _ in range(16):
        patches = _flood_patches(topo, cut_edges)
        fixed_any = False
        for comp in patches:
            if _extract_patch_grid(topo, comp, cut_edges) is not None:
                continue
            # Pick a cut-boundary vertex of this patch and shoot a motorcycle inward.
            for f in comp:
                for s in range(4):
                    h = f * 4 + s
                    a, b = int(hu[h]), int(hv[h])
                    e = (a, b) if a < b else (b, a)
                    if e not in cut_edges and visited_v[a]:
                        q.append(h)
                        fixed_any = True
                        break
                if fixed_any:
                    break
        if not fixed_any:
            break
        advance(q)

    return cut_edges


def _flood_patches(topo, cut_edges: set[tuple[int, int]]) -> list[set[int]]:
    F = topo["F"]
    twin = topo["twin"]
    hu, hv, hf = topo["u"], topo["v"], topo["f"]
    patch_id = -np.ones(F, dtype=np.int64)
    patches: list[set[int]] = []
    for f0 in range(F):
        if patch_id[f0] >= 0:
            continue
        pid = len(patches)
        comp = {f0}
        patch_id[f0] = pid
        dq = deque([f0])
        while dq:
            f = dq.popleft()
            for s in range(4):
                h = f * 4 + s
                a, b = int(hu[h]), int(hv[h])
                if ((a, b) if a < b else (b, a)) in cut_edges:
                    continue
                t = int(twin[h])
                if t >= 0:
                    nf = int(hf[t])
                    if patch_id[nf] < 0:
                        patch_id[nf] = pid
                        comp.add(nf)
                        dq.append(nf)
        patches.append(comp)
    return patches


def _extract_patch_grid(topo, patch_faces: set[int], cut_edges: set[tuple[int, int]]):
    """Lay out a connected patch of quads into an exact (m0 x n0) face grid and ((m0+1)x(n0+1)) vertex grid.
    Returns (v_grid, f_grid) or None if the patch is not a simple topological rectangle."""
    faces = topo["faces"]
    twin = topo["twin"]
    hu, hv, hf, hs = topo["u"], topo["v"], topo["f"], topo["s"]

    def is_cut(h: int) -> bool:
        a, b = int(hu[h]), int(hv[h])
        return ((a, b) if a < b else (b, a)) in cut_edges or twin[h] < 0

    # Pick a corner seed: a face in patch_faces with two adjacent cut edges (bottom & left).
    seed_f, seed_s = -1, 0
    for f in patch_faces:
        cuts = [is_cut(f * 4 + s) for s in range(4)]
        for s in range(4):
            if cuts[s] and cuts[(s + 3) % 4]:
                seed_f, seed_s = f, s
                break
        if seed_f >= 0:
            break
    if seed_f < 0:
        # Pure torus / cylinder patch without corners: pick arbitrary start.
        seed_f = next(iter(patch_faces))
        seed_s = 0

    # Walk right along the bottom row (crossing slot (s+1)%4) and up each column (crossing slot (s+2)%4).
    def step_across(f: int, s_bot: int, side: int):
        """Move from face f (whose bottom edge is local slot s_bot) across `side` (1=right, 2=top).
        Returns (next_f, next_s_bot) or None."""
        h = f * 4 + (s_bot + side) % 4
        if is_cut(h):
            return None
        t = int(twin[h])
        if t < 0:
            return None
        nf = int(hf[t])
        if nf not in patch_faces:
            return None
        # Twin half-edge t is the opposite side of nf:
        # if we crossed right (side=1), t is nf's left edge (slot (next_s_bot + 3)%4) -> next_s_bot = (s_t + 1)%4.
        # if we crossed top (side=2), t is nf's bottom edge (slot next_s_bot) -> next_s_bot = s_t.
        st = int(hs[t])
        ns = (st + 1) % 4 if side == 1 else st
        return nf, ns

    # Trace bottom row (j = 0).
    row0 = [(seed_f, seed_s)]
    seen = {seed_f}
    while True:
        nxt = step_across(*row0[-1], side=1)
        if nxt is None or nxt[0] in seen:
            break
        row0.append(nxt)
        seen.add(nxt[0])
    m0 = len(row0)

    # Trace upward from every column of row0.
    grid_rows = [row0]
    while True:
        prev = grid_rows[-1]
        nxt_row = []
        ok = True
        for f, s in prev:
            nxt = step_across(f, s, side=2)
            if nxt is None or nxt[0] in seen:
                ok = False
                break
            nxt_row.append(nxt)
        if not ok:
            break
        for f, _ in nxt_row:
            seen.add(f)
        grid_rows.append(nxt_row)
    n0 = len(grid_rows)

    if len(seen) != len(patch_faces):
        return None  # non-rectangular (e.g. cylinder or spiral patch)

    # Build (m0+1, n0+1) vertex index grid.
    vg = np.empty((m0 + 1, n0 + 1), dtype=np.int64)
    for j in range(n0):
        for i in range(m0):
            f, s = grid_rows[j][i]
            vg[i, j] = faces[f, s]
            if i == m0 - 1:
                vg[i + 1, j] = faces[f, (s + 1) % 4]
            if j == n0 - 1:
                vg[i, j + 1] = faces[f, (s + 3) % 4]
            if i == m0 - 1 and j == n0 - 1:
                vg[i + 1, j + 1] = faces[f, (s + 2) % 4]
    return vg


def _vertex_curvature(pm: PolyMesh, smooth_iters: int = 3) -> np.ndarray:
    """Normalized smooth mean-curvature proxy in [0, 1] per vertex."""
    v = pm.vertices
    n = len(v)
    e = pm.edges()
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.concatenate([e[:, 0], e[:, 1]]),
                                             np.concatenate([e[:, 1], e[:, 0]]))), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)
    lap = (A @ v) / deg[:, None] - v
    el = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    v_el = np.bincount(e.ravel(), weights=np.repeat(el, 2), minlength=n) / deg
    # Dimensionless discrete curvature: ||Laplacian|| / local_edge_length.
    k = np.linalg.norm(lap, axis=1) / np.maximum(v_el, 1e-30)
    for _ in range(smooth_iters):
        k = 0.5 * k + 0.5 * ((A @ k) / deg)
    p95 = float(np.percentile(k, 95)) if len(k) else 1.0
    return np.clip(k / max(p95, 1e-12), 0.0, 2.0)


def _resample_polyline(pts: np.ndarray, k: int) -> np.ndarray:
    """Resample polyline pts (L, 3) into k+1 evenly arc-length spaced points."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    total = s[-1]
    if total < 1e-30:
        return np.repeat(pts[:1], k + 1, axis=0)
    t = np.linspace(0.0, total, k + 1)
    out = np.empty((k + 1, 3), dtype=np.float64)
    for c in range(3):
        out[:, c] = np.interp(t, s, pts[:, c])
    return out


def _retessellate_patch(V: np.ndarray, vg: np.ndarray, bot_pts: np.ndarray, top_pts: np.ndarray,
                        left_pts: np.ndarray, right_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Re-sample an (m0 x n0) patch grid to (M x N) using bilinear sampling of the original
    curved grid + Coons boundary blend so edges match the resampled arcs identically."""
    m0, n0 = vg.shape[0] - 1, vg.shape[1] - 1
    M, N = len(bot_pts) - 1, len(left_pts) - 1
    orig = V[vg]  # (m0+1, n0+1, 3)

    # Parameter coordinates along bottom/top and left/right.
    u = np.linspace(0.0, m0, M + 1)
    w = np.linspace(0.0, n0, N + 1)
    iu = np.clip(np.floor(u).astype(int), 0, m0 - 1)
    iw = np.clip(np.floor(w).astype(int), 0, n0 - 1)
    fu = (u - iu)[:, None, None]
    fw = (w - iw)[None, :, None]

    # Bilinear interpolation on the original curved (m0 x n0) grid.
    p00 = orig[iu[:, None], iw[None, :]]
    p10 = orig[iu[:, None] + 1, iw[None, :]]
    p01 = orig[iu[:, None], iw[None, :] + 1]
    p11 = orig[iu[:, None] + 1, iw[None, :] + 1]
    G = ((1 - fu) * (1 - fw) * p00 + fu * (1 - fw) * p10
         + (1 - fu) * fw * p01 + fu * fw * p11)

    # Coons correction so the boundary of G equals the exact resampled arcs.
    s = np.linspace(0.0, 1.0, M + 1)[:, None, None]
    t = np.linspace(0.0, 1.0, N + 1)[None, :, None]
    db = bot_pts[:, None, :] - G[:, 0:1, :]
    dt = top_pts[:, None, :] - G[:, N:N + 1, :]
    dl = left_pts[None, :, :] - G[0:1, :, :]
    dr = right_pts[None, :, :] - G[M:M + 1, :, :]
    d00, d10, d01, d11 = db[0:1, 0:1], db[M:M + 1, 0:1], dt[0:1, 0:1], dt[M:M + 1, 0:1]
    corr = ((1 - t) * db + t * dt + (1 - s) * dl + s * dr
            - ((1 - s) * (1 - t) * d00 + s * (1 - t) * d10 + (1 - s) * t * d01 + s * t * d11))
    G = G + corr

    # Flatten (M+1, N+1) -> quads.
    pts = G.reshape(-1, 3)
    ii, jj = np.meshgrid(np.arange(M), np.arange(N), indexing="ij")
    i0 = (ii * (N + 1) + jj).ravel()
    i1 = ((ii + 1) * (N + 1) + jj).ravel()
    i2 = ((ii + 1) * (N + 1) + jj + 1).ravel()
    i3 = (ii * (N + 1) + jj + 1).ravel()
    quads = np.stack([i0, i1, i2, i3], axis=1)
    return pts, quads


def _solve_patch_component(pm: PolyMesh, target_faces: int, crease_angle: float,
                           adaptive_strength: float = 2.0) -> PolyMesh | None:
    topo = _build_quad_topology(pm)
    if topo is None:
        return None
    cut_edges = _motorcycle_graph(pm, topo, crease_angle)
    patches = _flood_patches(topo, cut_edges)

    # Extract rectangular grids for every patch.
    v_grids = []
    for comp in patches:
        vg = _extract_patch_grid(topo, comp, cut_edges)
        if vg is None:
            return None  # non-rectangular patch -> let caller fall back
        v_grids.append(vg)

    # Identify junction vertices (nodes where >= 3 cut edges meet, or patch corners).
    cut_deg = np.zeros(topo["V"], dtype=np.int64)
    for a, b in cut_edges:
        cut_deg[a] += 1
        cut_deg[b] += 1
    is_node = cut_deg != 2
    for vg in v_grids:
        for c in (vg[0, 0], vg[-1, 0], vg[0, -1], vg[-1, -1]):
            is_node[int(c)] = True

    # Split every patch side into macro-arcs between junction nodes.
    arc_map: dict[tuple[int, ...], int] = {}
    arcs: list[list[int]] = []  # each arc = list of vertex indices

    def split_side(chain: np.ndarray) -> list[tuple[int, bool]]:
        """Split a vertex chain into [(arc_id, reversed), ...]."""
        res = []
        start = 0
        for i in range(1, len(chain)):
            if i == len(chain) - 1 or is_node[int(chain[i])]:
                seg = [int(x) for x in chain[start:i + 1]]
                rev_seg = seg[::-1]
                k_fwd, k_rev = tuple(seg), tuple(rev_seg)
                if k_fwd in arc_map:
                    res.append((arc_map[k_fwd], False))
                elif k_rev in arc_map:
                    res.append((arc_map[k_rev], True))
                else:
                    aid = len(arcs)
                    arcs.append(seg)
                    arc_map[k_fwd] = aid
                    res.append((aid, False))
                start = i
        return res

    patch_sides = []
    for vg in v_grids:
        bot = split_side(vg[:, 0])
        top = split_side(vg[:, -1])
        left = split_side(vg[0, :])
        right = split_side(vg[-1, :])
        patch_sides.append((bot, top, left, right))

    A = len(arcs)
    if A == 0:
        return None

    # Curvature-weighted arc length -> desired integer subdivision count per arc.
    V = pm.vertices
    curv = _vertex_curvature(pm)
    arc_w = np.zeros(A, dtype=np.float64)
    for aid, chain in enumerate(arcs):
        pts = V[chain]
        seg_l = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        seg_c = 0.5 * (curv[chain[:-1]] + curv[chain[1:]])
        arc_w[aid] = float(np.sum(seg_l * (1.0 + adaptive_strength * seg_c)))

    # Predict total faces at scale=1 -> choose scale so predicted faces == target_faces.
    pred_at_1 = 0.0
    for bot, top, left, right in patch_sides:
        wu = 0.5 * (sum(arc_w[a] for a, _ in bot) + sum(arc_w[a] for a, _ in top))
        wv = 0.5 * (sum(arc_w[a] for a, _ in left) + sum(arc_w[a] for a, _ in right))
        pred_at_1 += wu * wv
    scale = math.sqrt(max(target_faces, len(patches)) / max(pred_at_1, 1e-30))
    target_k = np.maximum(arc_w * scale, 1.0)

    # Exact MILP: k_a in Z_{>=1}, sum_bot k == sum_top k, sum_left k == sum_right k.
    # Variables: [k_0..k_{A-1}, s_0..s_{A-1}], minimize sum w_a * s_a, s_a >= |k_a - target_k_a|.
    eq_rows, eq_cols, eq_vals = [], [], []
    row = 0
    for bot, top, left, right in patch_sides:
        for side_a, side_b in ((bot, top), (left, right)):
            coeffs: dict[int, float] = {}
            for aid, _ in side_a:
                coeffs[aid] = coeffs.get(aid, 0.0) + 1.0
            for aid, _ in side_b:
                coeffs[aid] = coeffs.get(aid, 0.0) - 1.0
            if any(abs(c) > 0 for c in coeffs.values()):
                for aid, c in coeffs.items():
                    if c != 0.0:
                        eq_rows.append(row)
                        eq_cols.append(aid)
                        eq_vals.append(c)
                row += 1

    # Inequality rows: k_a - s_a <= target_k_a  and  -k_a - s_a <= -target_k_a.
    ar = np.arange(A)
    ineq_rows = np.concatenate([ar, ar, A + ar, A + ar])
    ineq_cols = np.concatenate([ar, A + ar, ar, A + ar])
    ineq_vals = np.concatenate([np.ones(A), -np.ones(A), -np.ones(A), -np.ones(A)])
    M_ineq = sp.csr_matrix((ineq_vals, (ineq_rows, ineq_cols)), shape=(2 * A, 2 * A))
    u_ineq = np.concatenate([target_k, -target_k])
    l_ineq = np.full(2 * A, -np.inf)

    constraints = [LinearConstraint(M_ineq, l_ineq, u_ineq)]
    if row > 0:
        M_eq = sp.csr_matrix((eq_vals, (eq_rows, eq_cols)), shape=(row, 2 * A))
        constraints.append(LinearConstraint(M_eq, np.zeros(row), np.zeros(row)))

    c_obj = np.concatenate([np.zeros(A), 1.0 / np.maximum(target_k, 1.0)])
    integrality = np.concatenate([np.ones(A, dtype=int), np.zeros(A, dtype=int)])
    max_k = np.maximum(np.ceil(target_k * 4.0) + 4.0, 8.0)
    bounds = Bounds(lb=np.concatenate([np.ones(A), np.zeros(A)]),
                    ub=np.concatenate([max_k, np.full(A, np.inf)]))

    sol = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=constraints,
               options={"time_limit": 5.0})
    if not sol.success or sol.x is None:
        return None
    k_int = np.maximum(np.rint(sol.x[:A]).astype(int), 1)

    # Layout Embedding Optimization: smooth interior vertices of non-sharp, non-boundary
    # motorcycle-graph macro-arcs (endpoints stay 100% fixed!) to eliminate zigzag patch borders.
    sharp_e = _sharp_undirected_edges(pm, topo, crease_angle) if crease_angle > 0 else set()
    arc_pts = []
    for aid, chain in enumerate(arcs):
        pts_raw = V[chain]
        is_hard_arc = False
        for i in range(len(chain) - 1):
            a, b = int(chain[i]), int(chain[i + 1])
            ek = (a, b) if a < b else (b, a)
            if ek in sharp_e or (topo["is_bnd_v"][a] and topo["is_bnd_v"][b]):
                is_hard_arc = True
                break
        if not is_hard_arc and len(pts_raw) >= 4:
            sm = pts_raw.copy()
            for _ in range(3):
                sm[1:-1] = 0.25 * sm[:-2] + 0.50 * sm[1:-1] + 0.25 * sm[2:]
            pts_raw = sm
        arc_pts.append(_resample_polyline(pts_raw, int(k_int[aid])))

    def side_pts(side_spec):
        segs = []
        for idx, (aid, rev) in enumerate(side_spec):
            pts = arc_pts[aid][::-1] if rev else arc_pts[aid]
            segs.append(pts if idx == 0 else pts[1:])
        return np.vstack(segs)

    # Re-tessellate every patch as an exact (M x N) regular quad grid.
    all_v, all_f = [], []
    v_off = 0
    for vg, (bot, top, left, right) in zip(v_grids, patch_sides):
        bp, tp, lp, rp = side_pts(bot), side_pts(top), side_pts(left), side_pts(right)
        if len(bp) != len(tp) or len(lp) != len(rp):
            return None
        pv, pf = _retessellate_patch(V, vg, bp, tp, lp, rp)
        all_v.append(pv)
        all_f.append(pf + v_off)
        v_off += len(pv)

    # Weld shared patch-boundary vertices cleanly by spatial quantization.
    v_cat = np.vstack(all_v)
    f_cat = np.vstack(all_f)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    tol = max(1e-7 * diag, 1e-12)
    keys = np.rint(v_cat / tol).astype(np.int64)
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    out = PolyMesh.from_arrays(v_cat[first], inv[f_cat])
    out.remove_unreferenced()
    out.meta["quad_patches"] = len(patches)
    return out


def quad_patch(ref: trimesh.Trimesh, target_faces: int, crease_angle: float = 0.0,
               adaptive_strength: float = 2.0) -> PolyMesh:
    """Zero-spiral curvature-adaptive quad-patch remeshing per component."""
    parts = split_trimesh(ref)
    if len(parts) > 64:
        parts = [ref]
    areas = np.array([p.area for p in parts])
    budgets = [max(24, int(round(target_faces * a / max(areas.sum(), 1e-300)))) for a in areas]
    out = []
    for part, budget in zip(parts, budgets):
        # Coarser base layout gives fewer singularities -> larger, cleaner macro patches.
        base_budget = int(np.clip(budget * 0.65, 900, 8000))
        base = methods.quad_field(part, base_budget, crease_angle=crease_angle, extrinsic=True, smooth_iter=2)
        res = _solve_patch_component(base, budget, crease_angle=crease_angle,
                                     adaptive_strength=adaptive_strength)
        if res is None or res.n_faces < 6 or not methods._covers(res, part):
            res = methods.quad_field(part, budget, crease_angle=crease_angle, extrinsic=True, smooth_iter=2)
        out.append(res)
    res = PolyMesh.concatenate(out)
    if len(out) == 1 and "quad_patches" in out[0].meta:
        res.meta["quad_patches"] = out[0].meta["quad_patches"]
    else:
        res.meta["quad_patches"] = sum(p.meta.get("quad_patches", 0) for p in out)
    return res
