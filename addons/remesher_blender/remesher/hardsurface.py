"""Feature-Exact Hard-Surface Remesher (zero stair-stepping, exact corners & bevel loops).

Extracts the exact 1D feature network (sharp creases + Blender Marked Sharp/Crease/Seam/
Material boundaries + open borders) and 0D corners, decomposes the mesh into smooth panels,
resamples every feature chain conformally (adaptive to curvature & painted density maps),
remeshes each panel to match those exact shared boundary nodes:
  - Planar 4-corner plates  -> exact Coons structured quad grids
  - Planar N-gons / holes   -> 2D Constrained Delaunay Triangulation (+ exact hole recovery)
  - Bevel / cylinder strips -> exact annular quad rings (zero spirals, zero triangles)
  - Smooth curved panels    -> harmonic Tutte UV + 2D CDT mapped back onto the exact surface
Then optionally pairs triangles & performs one global conformal midpoint split for 100% pure
quads with zero cracks and zero T-junctions.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, cKDTree
import trimesh

from .polymesh import PolyMesh
from .surface import Surface


# --------------------------------------------------------------- 2D geometry & CDT
def _point_in_poly_2d(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test. poly: (M, 2), pts: (N, 2)."""
    x, y = pts[:, 0], pts[:, 1]
    x1, y1 = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    inside = np.zeros(len(pts), dtype=bool)
    for i in range(len(poly)):
        yi, yj = y1[i], y2[i]
        xi, xj = x1[i], x2[i]
        cond = (yi > y) != (yj > y)
        if not cond.any():
            continue
        x_int = xi + (y[cond] - yi) * (xj - xi) / (yj - yi + 1e-30)
        inside[cond] ^= (x[cond] < x_int)
    return inside


def _signed_area_2d(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _dist_point_to_segments_2d(pts: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> np.ndarray:
    """Minimum distance from each point in pts (N,2) to segments (S,2)-(S,2)."""
    if not len(pts) or not len(seg_a):
        return np.full(len(pts), np.inf)
    ab = seg_b - seg_a
    ab2 = np.maximum(np.sum(ab * ab, axis=1), 1e-30)
    out = np.full(len(pts), np.inf)
    chunk = 512
    for s in range(0, len(pts), chunk):
        p = pts[s:s + chunk]  # (C, 2)
        ap = p[:, None, :] - seg_a[None, :, :]
        t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab2[None, :], 0.0, 1.0)
        proj = seg_a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d = np.linalg.norm(p[:, None, :] - proj, axis=2)
        out[s:s + chunk] = d.min(axis=1)
    return out


def _seg_intersect_proper_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def cross(u, v):
        return u[0] * v[1] - u[1] * v[0]
    ab = b - a
    cd = d - c
    c1 = cross(ab, c - a)
    c2 = cross(ab, d - a)
    c3 = cross(cd, a - c)
    c4 = cross(cd, b - c)
    return (c1 * c2 < -1e-18) and (c3 * c4 < -1e-18)


def _recover_constrained_edges_2d(pts: np.ndarray, tris: np.ndarray,
                                  req_edges: list[tuple[int, int]]) -> np.ndarray:
    """Recover all required boundary/hole edges in a 2D triangulation via Lawson edge flipping."""
    tris = [list(t) for t in tris]

    def build_edge_map():
        em: dict[tuple[int, int], list[int]] = defaultdict(list)
        for ti, t in enumerate(tris):
            if t[0] < 0:
                continue
            for k in range(3):
                a, b = t[k], t[(k + 1) % 3]
                key = (a, b) if a < b else (b, a)
                em[key].append(ti)
        return em

    em = build_edge_map()
    for u, v in req_edges:
        key = (u, v) if u < v else (v, u)
        if key in em:
            continue
        pu, pv = pts[u], pts[v]
        # Iteratively flip any triangulation edge that strictly crosses segment (u, v).
        for _ in range(64):
            crossing = []
            for ekey, tlist in em.items():
                if len(tlist) != 2:
                    continue
                a, b = ekey
                if a in (u, v) or b in (u, v):
                    continue
                if _seg_intersect_proper_2d(pu, pv, pts[a], pts[b]):
                    crossing.append(ekey)
            if not crossing:
                break
            flipped_any = False
            for ekey in crossing:
                tlist = em.get(ekey)
                if not tlist or len(tlist) != 2:
                    continue
                t1, t2 = tlist
                a, b = ekey
                # Find opposite vertices c, d in t1, t2.
                tri1, tri2 = tris[t1], tris[t2]
                c = next((x for x in tri1 if x != a and x != b), -1)
                d = next((x for x in tri2 if x != a and x != b), -1)
                if c < 0 or d < 0 or c == d:
                    continue
                # Check strict convexity of quad (a, c, b, d) before flipping (a,b) -> (c,d).
                pa, pb, pc, pd = pts[a], pts[b], pts[c], pts[d]
                if not _seg_intersect_proper_2d(pa, pb, pc, pd):
                    continue
                # Orient new triangles (c, d, a) and (d, c, b) CCW.
                def orient_ccw(i0, i1, i2):
                    p0, p1, p2 = pts[i0], pts[i1], pts[i2]
                    area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
                    return [i0, i1, i2] if area >= 0 else [i0, i2, i1]
                tris[t1] = orient_ccw(c, d, a)
                tris[t2] = orient_ccw(d, c, b)
                em = build_edge_map()
                flipped_any = True
                if key in em:
                    break
            if key in em or not flipped_any:
                break
    return np.asarray([t for t in tris if t[0] >= 0], dtype=np.int64)


def _cdt_2d(loops: list[np.ndarray], target_h: float,
            minimal_interior: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Constrained 2D triangulation of a planar region with outer boundary + optional holes.

    loops[0] is the outer boundary (M_0, 2); loops[1:] are hole loops.
    Returns (all_pts_2d, tris) where indices 0..sum(M_k)-1 correspond 1-to-1 with the
    concatenated input loop vertices in order!
    """
    bnd_pts = np.vstack(loops)
    n_bnd = len(bnd_pts)
    req_edges: list[tuple[int, int]] = []
    seg_a_list, seg_b_list = [], []
    off = 0
    for lp in loops:
        m = len(lp)
        for i in range(m):
            req_edges.append((off + i, off + (i + 1) % m))
        seg_a_list.append(lp)
        seg_b_list.append(np.roll(lp, -1, axis=0))
        off += m
    seg_a = np.vstack(seg_a_list)
    seg_b = np.vstack(seg_b_list)

    # Generate well-spaced interior Steiner grid points inside outer loop & outside holes.
    lo = loops[0].min(axis=0)
    hi = loops[0].max(axis=0)
    span = hi - lo
    step = target_h * (2.2 if minimal_interior else 1.0)
    interior = np.zeros((0, 2), dtype=np.float64)
    if step > 1e-12 and span[0] > 1.3 * step and span[1] > 1.3 * step:
        nx = min(int(math.floor(span[0] / step)), 120)
        ny = min(int(math.floor(span[1] / step)), 120)
        if nx >= 1 and ny >= 1:
            xs = np.linspace(lo[0] + 0.5 * span[0] / (nx + 1), hi[0] - 0.5 * span[0] / (nx + 1), nx)
            ys = np.linspace(lo[1] + 0.5 * span[1] / (ny + 1), hi[1] - 0.5 * span[1] / (ny + 1), ny)
            gx, gy = np.meshgrid(xs, ys)
            # Offset alternate rows slightly for near-equilateral spacing (better triangles & quads).
            gx[1::2] += 0.35 * (xs[1] - xs[0]) if nx > 1 else 0.0
            cand = np.column_stack([gx.ravel(), gy.ravel()])
            inside = _point_in_poly_2d(cand, loops[0])
            for hole in loops[1:]:
                inside &= ~_point_in_poly_2d(cand, hole)
            cand = cand[inside]
            if len(cand):
                d = _dist_point_to_segments_2d(cand, seg_a, seg_b)
                cand = cand[d > 0.52 * min(step, target_h)]
                interior = cand

    all_pts = np.vstack([bnd_pts, interior]) if len(interior) else bnd_pts
    # Deterministic perturbation for Delaunay degeneracy safety on collinear CAD boundaries:
    # nudge every maximal collinear run along each boundary loop strictly INWARD by a strictly
    # concave parabola f(t) = eps * 4*t*(1-t) along the loop's inward normal (LEFT for CCW outer,
    # LEFT for CW holes). Because f'' < 0, every chord between non-adjacent collinear vertices
    # lies strictly OUTSIDE the polygon while every boundary edge (i, i+1) faces the interior!
    rng = np.random.default_rng(42)
    scale = max(float(np.linalg.norm(span)), 1e-12)
    pts_j = all_pts.copy()
    if len(interior):
        pts_j[n_bnd:] += rng.normal(0.0, 1e-10 * scale, size=(len(interior), 2))
    eps_arch = 1e-7 * scale
    off = 0
    for lp in loops:
        m = len(lp)
        if m >= 3:
            # Identify straight (collinear) vertices where turn angle is ~0.
            prev_v = lp[(np.arange(m) - 1) % m]
            next_v = lp[(np.arange(m) + 1) % m]
            e1 = lp - prev_v
            e2 = next_v - lp
            l1 = np.maximum(np.linalg.norm(e1, axis=1), 1e-30)
            l2 = np.maximum(np.linalg.norm(e2, axis=1), 1e-30)
            u1 = e1 / l1[:, None]
            u2 = e2 / l2[:, None]
            cross = np.abs(u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0])
            dot = u1[:, 0] * u2[:, 0] + u1[:, 1] * u2[:, 1]
            is_col = (cross < 1e-3) & (dot > 0.999)
            if is_col.any() and not is_col.all():
                # Walk maximal runs of collinear vertices bounded by non-collinear corners.
                corners_idx = np.nonzero(~is_col)[0]
                for ci in range(len(corners_idx)):
                    c0 = int(corners_idx[ci])
                    c1 = int(corners_idx[(ci + 1) % len(corners_idx)])
                    run_len = (c1 - c0) % m
                    if run_len <= 1:
                        continue
                    d_vec = lp[c1] - lp[c0]
                    dl = float(np.linalg.norm(d_vec))
                    if dl < 1e-15:
                        continue
                    # Left normal (-dy, dx) / dl points strictly INWARD for CCW outer & CW holes.
                    in_nrm = np.array([-d_vec[1] / dl, d_vec[0] / dl], dtype=np.float64)
                    for step_k in range(1, run_len):
                        idx_v = (c0 + step_k) % m
                        t = step_k / float(run_len)
                        pts_j[off + idx_v] += (eps_arch * 4.0 * t * (1.0 - t)) * in_nrm
        off += m

    tri_obj = Delaunay(pts_j)
    tris = tri_obj.simplices.astype(np.int64)
    tris = _recover_constrained_edges_2d(pts_j, tris, req_edges)

    # Orient all triangles strictly CCW using pts_j (exact geometry of Delaunay(pts_j) so
    # exterior collinear slivers NEVER flip sign from floating-point noise on unperturbed all_pts!).
    if len(tris):
        p0, p1, p2 = pts_j[tris[:, 0]], pts_j[tris[:, 1]], pts_j[tris[:, 2]]
        area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
        valid = np.abs(area2) > 1e-18 * scale * scale
        tris = tris[valid]
        area2 = area2[valid]
        neg = area2 < 0
        if neg.any():
            tris[neg] = tris[neg][:, [0, 2, 1]]

    if not len(tris):
        return all_pts, tris

    # Exact topological inside/outside classification using directed constrained boundary edges:
    # loops[0] is CCW (interior on LEFT) and holes loops[1:] are CW (interior on LEFT).
    # Any CCW triangle containing directed edge (u -> v) is strictly INSIDE;
    # any CCW triangle containing reversed edge (v -> u) is strictly OUTSIDE (kills concave-arc chord leaks!).
    req_dir = set(req_edges)
    req_rev = {(v, u) for (u, v) in req_edges}
    req_undir = {(u, v) if u < v else (v, u) for (u, v) in req_edges}

    n_t = len(tris)
    is_ext = np.zeros(n_t, dtype=bool)
    is_int_seed = np.zeros(n_t, dtype=bool)
    non_bnd_adj: dict[tuple[int, int], list[int]] = defaultdict(list)

    for ti in range(n_t):
        a, b, c = int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])
        for u_e, v_e in ((a, b), (b, c), (c, a)):
            if (u_e, v_e) in req_rev:
                is_ext[ti] = True
            elif (u_e, v_e) in req_dir:
                is_int_seed[ti] = True
            key = (u_e, v_e) if u_e < v_e else (v_e, u_e)
            if key not in req_undir:
                non_bnd_adj[key].append(ti)

    is_int_seed &= ~is_ext
    keep = np.zeros(n_t, dtype=bool)
    if is_int_seed.any():
        t_adj: list[list[int]] = [[] for _ in range(n_t)]
        for tlist in non_bnd_adj.values():
            if len(tlist) == 2:
                t0, t1 = tlist
                t_adj[t0].append(t1)
                t_adj[t1].append(t0)
        stack = [int(i) for i in np.nonzero(is_int_seed)[0]]
        for s_i in stack:
            keep[s_i] = True
        while stack:
            cur = stack.pop()
            for nb in t_adj[cur]:
                if not keep[nb] and not is_ext[nb]:
                    keep[nb] = True
                    stack.append(nb)
    else:
        # Fallback if boundary recovery was incomplete on a degenerate loop: centroid PIP + never keep exterior!
        cent = all_pts[tris].mean(axis=1)
        keep = _point_in_poly_2d(cent, loops[0])
        for hole in loops[1:]:
            keep &= ~_point_in_poly_2d(cent, hole)
        keep &= ~is_ext

    tris = tris[keep]
    return all_pts, tris


# --------------------------------------------------------------- feature graph
def _extract_feature_graph(ref: trimesh.Trimesh, feature_edges: np.ndarray,
                           boundary_edges: np.ndarray):
    """Decompose ref into smooth panels bounded by feature_edges + boundary_edges, and
    trace exact 0D corners and 1D feature chains."""
    nV = len(ref.vertices)
    nF = len(ref.faces)
    feat_set: set[tuple[int, int]] = set()
    for arr in (feature_edges, boundary_edges):
        if len(arr):
            for a, b in arr:
                a, b = int(a), int(b)
                feat_set.add((a, b) if a < b else (b, a))

    # Build face adjacency across NON-feature interior edges -> smooth panels.
    fa = ref.face_adjacency
    fae = ref.face_adjacency_edges
    keep_adj = np.ones(len(fa), dtype=bool)
    for idx in range(len(fa)):
        a, b = int(fae[idx, 0]), int(fae[idx, 1])
        if ((a, b) if a < b else (b, a)) in feat_set:
            keep_adj[idx] = False
    good = fa[keep_adj]
    if len(good):
        adj = sp.coo_matrix(
            (np.ones(2 * len(good)),
             (np.concatenate([good[:, 0], good[:, 1]]),
              np.concatenate([good[:, 1], good[:, 0]]))),
            shape=(nF, nF),
        )
        n_panels, face_panel = connected_components(adj, directed=False)
    else:
        n_panels = nF
        face_panel = np.arange(nF, dtype=np.int64)

    # Also mark any edge between two DIFFERENT panels as a feature edge (handles closed loops).
    for idx in range(len(fa)):
        if face_panel[fa[idx, 0]] != face_panel[fa[idx, 1]]:
            a, b = int(fae[idx, 0]), int(fae[idx, 1])
            feat_set.add((a, b) if a < b else (b, a))

    # Build vertex adjacency on the feature graph and detect 0D corners.
    fadj: dict[int, list[int]] = defaultdict(list)
    for a, b in feat_set:
        fadj[a].append(b)
        fadj[b].append(a)

    corners: set[int] = set()
    v = ref.vertices
    cos_turn = math.cos(math.radians(180.0 - 38.0))
    for u, nbs in fadj.items():
        if len(nbs) != 2:
            corners.add(u)
        else:
            d1 = v[nbs[0]] - v[u]
            d2 = v[nbs[1]] - v[u]
            l1, l2 = np.linalg.norm(d1), np.linalg.norm(d2)
            if l1 > 1e-12 and l2 > 1e-12:
                if float(np.dot(d1, d2) / (l1 * l2)) > cos_turn:
                    corners.add(u)

    # Trace 1D feature chains: open chains (corner -> corner) and closed loops.
    visited_edges: set[tuple[int, int]] = set()
    chains: list[tuple[list[int], bool]] = []  # (vertex_ids, is_closed)

    def ekey(a, b):
        return (a, b) if a < b else (b, a)

    # 1) Open chains starting from corners.
    for c in sorted(corners):
        for nb in fadj[c]:
            ek = ekey(c, nb)
            if ek in visited_edges:
                continue
            path = [c, nb]
            visited_edges.add(ek)
            prev, cur = c, nb
            while cur not in corners:
                nbs = fadj[cur]
                nxt = nbs[0] if nbs[1] == prev else nbs[1]
                ek2 = ekey(cur, nxt)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(nxt)
                prev, cur = cur, nxt
            chains.append((path, path[0] == path[-1]))

    # 2) Remaining closed loops (no corners on the loop, e.g. circular bolt holes!).
    for a, b in sorted(feat_set):
        ek = (a, b)
        if ek in visited_edges:
            continue
        path = [a, b]
        visited_edges.add(ek)
        prev, cur = a, b
        while True:
            nbs = fadj[cur]
            if len(nbs) != 2:
                break
            nxt = nbs[0] if nbs[1] == prev else nbs[1]
            ek2 = ekey(cur, nxt)
            if ek2 in visited_edges:
                if nxt == path[0]:
                    path.append(nxt)
                break
            visited_edges.add(ek2)
            path.append(nxt)
            prev, cur = cur, nxt
        chains.append((path, len(path) >= 4 and path[0] == path[-1]))

    return n_panels, face_panel, corners, chains, feat_set


def _compute_chain_counts(v: np.ndarray, chains: list[tuple[list[int], bool]],
                          target_h: float, surf: Surface, want_quads: bool,
                          density_strength: float = 2.5) -> tuple[list[int], list[float]]:
    """Compute initial curvature + density adaptive segment counts and lengths for every chain."""
    counts: list[int] = []
    lengths: list[float] = []
    for path, is_closed in chains:
        pts = v[path]
        segs = np.diff(pts, axis=0)
        lens = np.linalg.norm(segs, axis=1)
        total_len = float(lens.sum())
        lengths.append(total_len)
        if total_len < 1e-12:
            counts.append(0)
            continue
        dirs = segs / np.maximum(lens[:, None], 1e-30)
        if len(dirs) >= 2:
            dots = np.clip(np.sum(dirs[:-1] * dirs[1:], axis=1), -1.0, 1.0)
            turn_total = float(np.arccos(dots).sum())
            if is_closed:
                d_end = float(np.clip(np.dot(dirs[-1], dirs[0]), -1.0, 1.0))
                turn_total += math.acos(d_end)
        else:
            turn_total = 0.0
        dens_mult = 1.0
        if surf.has_density:
            w = float(surf.density_at(pts).mean())
            dens_mult = 1.0 + w * (density_strength - 1.0)
        h_eff = max(target_h / dens_mult, 1e-9)
        n_len = max(1, int(round(total_len / h_eff)))
        n_curv = int(math.ceil(turn_total / math.radians(18.0))) if turn_total > math.radians(20.0) else 1
        n_seg = max(n_len, n_curv)
        if is_closed:
            n_seg = max(n_seg, 12 if turn_total > math.radians(180.0) else 6)
            if want_quads and n_seg % 2 == 1:
                n_seg += 1
        counts.append(min(n_seg, 256))
    return counts, lengths


def _sync_quad_chains(ref: trimesh.Trimesh, panel_faces_map: dict[int, list[int]],
                      chains: list[tuple[list[int], bool]],
                      counts: list[int], lengths: list[float]) -> list[int]:
    """Globally optimal integer chain-count synchronization via Mixed-Integer Linear Programming
    (`scipy.optimize.milp` / HiGHS), enforcing:
      1) Opposite-side segment equality (n_a == n_b) on every 4-chain panel (Coons pure-quad grids)
      2) Exact even perimeter parity (sum n_c == 2 * k_p) on every panel boundary loop
      3) Even counts (n_c == 2 * k_c) on every closed sharp loop (circular holes/rims)
      4) Minimum L1 deviation sum |n_c - n_target_c| from curvature/density target counts.
    Falls back cleanly to Union-Find heuristic if infeasible or > 500 chains."""
    # Map directed raw edges -> (cid, dir).
    e2c: dict[tuple[int, int], tuple[int, int]] = {}
    for cid, (path, _) in enumerate(chains):
        for i in range(len(path) - 1):
            a, b = path[i], path[i + 1]
            e2c[(a, b)] = (cid, +1)
            e2c[(b, a)] = (cid, -1)

    dummy_nodes = [[0, 1] for _ in chains]
    n_c = len(chains)
    if n_c == 0:
        return list(counts)

    # Collect 4-sided opposite pairs AND all panel boundary loops (for even-perimeter parity).
    opp_pairs: list[tuple[int, int]] = []
    parity_loops: list[list[int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for flist in panel_faces_map.values():
        fids = np.asarray(flist, dtype=np.int64)
        loops = _panel_boundary_loops(ref, fids, e2c, chains, dummy_nodes)
        for lp in loops:
            cids = [it[0] for it in lp if counts[it[0]] > 0]
            if cids:
                parity_loops.append(cids)
        if len(loops) == 1 and len(loops[0]) == 4:
            cids = [it[0] for it in loops[0]]
            if not any(chains[c][1] for c in cids):
                for c_a, c_b in ((cids[0], cids[2]), (cids[1], cids[3])):
                    la, lb = lengths[c_a], lengths[c_b]
                    if la > 1e-12 and lb > 1e-12 and max(la, lb) / min(la, lb) <= 1.85:
                        pk = (c_a, c_b) if c_a < c_b else (c_b, c_a)
                        if pk not in seen_pairs and c_a != c_b:
                            seen_pairs.add(pk)
                            opp_pairs.append(pk)

    # Try exact MILP solve when problem size is compact (solves in ~2-10 ms via HiGHS).
    if n_c <= 500 and (opp_pairs or parity_loops):
        try:
            from scipy.optimize import Bounds, LinearConstraint, milp

            # Deduplicate parity loops (identical chain multisets yield identical constraints).
            uniq_loops: list[dict[int, int]] = []
            seen_lkeys: set[tuple[tuple[int, int], ...]] = set()
            for cids in parity_loops:
                mult: dict[int, int] = defaultdict(int)
                for c in cids:
                    mult[c] += 1
                # Drop loops where every chain appears an even number of times (always even!).
                odd_mult = {c: m for c, m in mult.items() if m % 2 == 1}
                if not odd_mult:
                    continue
                lkey = tuple(sorted(odd_mult.items()))
                if lkey not in seen_lkeys:
                    seen_lkeys.add(lkey)
                    uniq_loops.append(odd_mult)

            closed_ids = [c for c in range(n_c) if chains[c][1] and counts[c] > 0]
            n_l = len(uniq_loops)
            n_cl = len(closed_ids)
            # Variables:
            #   [0 .. n_c-1]             : integer chain counts n_c
            #   [n_c .. 2*n_c-1]         : continuous L1 deviation d_c >= |n_c - target_c|
            #   [2*n_c .. 2*n_c+n_l-1]   : integer half-perimeters k_l (sum_{c in loop} n_c - 2 k_l == 0)
            #   [2*n_c+n_l .. +n_cl-1]   : integer half-counts k_cl (n_c - 2 k_cl == 0 for closed chains)
            n_var = 2 * n_c + n_l + n_cl
            c_obj = np.zeros(n_var, dtype=np.float64)
            # Slightly prefer keeping longer chains closer to target
            for c in range(n_c):
                c_obj[n_c + c] = 1.0 + 0.05 * min(lengths[c], 10.0)

            integrality = np.zeros(n_var, dtype=np.int32)
            integrality[:n_c] = 1
            integrality[2 * n_c:] = 1

            lb = np.zeros(n_var, dtype=np.float64)
            ub = np.full(n_var, 256.0, dtype=np.float64)
            for c in range(n_c):
                t_c = counts[c]
                if t_c <= 0:
                    lb[c] = ub[c] = 0.0
                else:
                    lb[c] = max(1.0, float(min(t_c, 6 if chains[c][1] else 1)))
                    # Allow up to 2.5x adjustment for clean global synchronization
                    ub[c] = min(256.0, max(float(t_c) * 2.5 + 4.0, 12.0))
            ub[n_c:2 * n_c] = 256.0
            for i in range(n_l):
                lb[2 * n_c + i] = 1.0
                ub[2 * n_c + i] = 2048.0
            for i in range(n_cl):
                lb[2 * n_c + n_l + i] = 3.0
                ub[2 * n_c + n_l + i] = 128.0

            rows_i, cols_i, vals_i = [], [], []
            clb, cub = [], []
            r = 0

            # L1 constraints: n_c - d_c <= target_c  AND  -n_c - d_c <= -target_c
            for c in range(n_c):
                t_c = float(counts[c])
                rows_i.extend([r, r]); cols_i.extend([c, n_c + c]); vals_i.extend([1.0, -1.0])
                clb.append(-np.inf); cub.append(t_c); r += 1
                rows_i.extend([r, r]); cols_i.extend([c, n_c + c]); vals_i.extend([-1.0, -1.0])
                clb.append(-np.inf); cub.append(-t_c); r += 1

            # Opposite-side equality on 4-chain panels: n_a - n_b == 0
            for c_a, c_b in opp_pairs:
                if counts[c_a] > 0 and counts[c_b] > 0:
                    rows_i.extend([r, r]); cols_i.extend([c_a, c_b]); vals_i.extend([1.0, -1.0])
                    clb.append(0.0); cub.append(0.0); r += 1

            # Even perimeter parity on every panel loop: sum_{c in loop} n_c - 2 * k_l == 0
            for i, mult in enumerate(uniq_loops):
                for c, m in mult.items():
                    rows_i.append(r); cols_i.append(c); vals_i.append(float(m))
                rows_i.append(r); cols_i.append(2 * n_c + i); vals_i.append(-2.0)
                clb.append(0.0); cub.append(0.0); r += 1

            # Closed sharp loop evenness: n_c - 2 * k_cl == 0
            for i, c in enumerate(closed_ids):
                rows_i.extend([r, r]); cols_i.extend([c, 2 * n_c + n_l + i]); vals_i.extend([1.0, -2.0])
                clb.append(0.0); cub.append(0.0); r += 1

            A_con = sp.csc_matrix((vals_i, (rows_i, cols_i)), shape=(r, n_var))
            res = milp(
                c=c_obj,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_con, clb, cub),
                options={"time_limit": 0.4},
            )
            if res.success and res.x is not None:
                sol = [int(round(res.x[c])) if counts[c] > 0 else 0 for c in range(n_c)]
                if all((sol[c] >= 1 if counts[c] > 0 else True) for c in range(n_c)):
                    return sol
        except Exception:
            pass

    # Fallback: Union-Find opposite-side synchronization.
    parent = list(range(n_c))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for c_a, c_b in opp_pairs:
        union(c_a, c_b)

    groups: dict[int, list[int]] = defaultdict(list)
    for cid in range(n_c):
        if counts[cid] > 0:
            groups[find(cid)].append(cid)

    synced = list(counts)
    for members in groups.values():
        if len(members) <= 1:
            continue
        ns = [counts[c] for c in members]
        if max(ns) <= 2 * max(min(ns), 1):
            target_n = min(max(ns), 256)
            for c in members:
                synced[c] = target_n
    return synced


def _resample_chains(v: np.ndarray, chains: list[tuple[list[int], bool]],
                     counts: list[int]):
    """Conformal arc-length resampling of every feature chain using pre-synced counts.

    Returns:
      global_pts: list[np.ndarray] of 3D coordinates (global vertex IDs 0..N-1)
      chain_nodes: list[list[int]] global node IDs along each chain (closed loops omit repeated end)
      edge_to_chain: dict[(u, v) directed input edge] -> (chain_id, direction +1/-1)
    """
    global_pts: list[np.ndarray] = []
    corner_gid: dict[int, int] = {}

    def get_corner(vi: int) -> int:
        gid = corner_gid.get(vi)
        if gid is None:
            gid = len(global_pts)
            corner_gid[vi] = gid
            global_pts.append(v[vi].copy())
        return gid

    chain_nodes: list[list[int]] = []
    edge_to_chain: dict[tuple[int, int], tuple[int, int]] = {}

    for cid, (path, is_closed) in enumerate(chains):
        n_seg = counts[cid]
        pts = v[path]
        segs = np.diff(pts, axis=0)
        lens = np.linalg.norm(segs, axis=1)
        total_len = float(lens.sum())
        if total_len < 1e-12 or n_seg < 1:
            chain_nodes.append([])
            continue
        cum = np.concatenate([[0.0], np.cumsum(lens)])

        # Sample interior positions at uniform arc-length intervals.
        ts = np.linspace(0.0, total_len, n_seg + 1)
        nodes: list[int] = []
        if is_closed:
            for s in ts[:-1]:
                idx = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(lens) - 1))
                frac = (s - cum[idx]) / max(lens[idx], 1e-30)
                p = pts[idx] + frac * segs[idx]
                gid = len(global_pts)
                global_pts.append(p)
                nodes.append(gid)
        else:
            nodes.append(get_corner(path[0]))
            for s in ts[1:-1]:
                idx = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(lens) - 1))
                frac = (s - cum[idx]) / max(lens[idx], 1e-30)
                p = pts[idx] + frac * segs[idx]
                gid = len(global_pts)
                global_pts.append(p)
                nodes.append(gid)
            nodes.append(get_corner(path[-1]))

        chain_nodes.append(nodes)
        for i in range(len(path) - 1):
            a, b = path[i], path[i + 1]
            edge_to_chain[(a, b)] = (cid, +1)
            edge_to_chain[(b, a)] = (cid, -1)

    return global_pts, chain_nodes, edge_to_chain


def _panel_boundary_loops(ref: trimesh.Trimesh, fids: np.ndarray,
                          edge_to_chain: dict[tuple[int, int], tuple[int, int]],
                          chains: list[tuple[list[int], bool]],
                          chain_nodes: list[list[int]]) -> list[list[tuple[int, int, list[int]]]]:
    """Trace directed boundary loops of a panel as sequences of (chain_id, dir, global_nodes)."""
    f = ref.faces[fids]
    # Directed half-edges of this panel.
    he = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    he_set = {(int(a), int(b)) for a, b in he}
    # Panel boundary directed half-edges: those whose twin (b, a) is NOT in this panel.
    bnd_next: dict[int, list[int]] = defaultdict(list)
    for a, b in he_set:
        if (b, a) not in he_set:
            bnd_next[a].append(b)

    visited: set[tuple[int, int]] = set()
    loops: list[list[tuple[int, int, list[int]]]] = []

    for start_a, nexts in list(bnd_next.items()):
        for start_b in nexts:
            if (start_a, start_b) in visited:
                continue
            # Walk raw boundary vertices of this loop.
            raw_edges = []
            a, b = start_a, start_b
            while (a, b) not in visited:
                visited.add((a, b))
                raw_edges.append((a, b))
                cands = [x for x in bnd_next.get(b, ()) if (b, x) not in visited]
                if not cands:
                    break
                a, b = b, cands[0]
            if not raw_edges or raw_edges[-1][1] != raw_edges[0][0]:
                continue

            # Compress consecutive raw edges belonging to the same feature chain.
            chain_seq: list[tuple[int, int]] = []
            ok = True
            for u, w in raw_edges:
                hit = edge_to_chain.get((u, w))
                if hit is None:
                    ok = False
                    break
                if not chain_seq or chain_seq[-1] != hit:
                    chain_seq.append(hit)
            if not ok or not chain_seq:
                continue
            if len(chain_seq) > 1 and chain_seq[0] == chain_seq[-1]:
                chain_seq.pop()

            loop_items: list[tuple[int, int, list[int]]] = []
            for cid, d in chain_seq:
                nodes = chain_nodes[cid]
                if not nodes:
                    ok = False
                    break
                is_closed = chains[cid][1]
                if is_closed:
                    seq = list(nodes) if d > 0 else list(reversed(nodes))
                else:
                    # Open chain: exclude trailing corner so consecutive chains stitch cleanly.
                    seq = list(nodes[:-1]) if d > 0 else list(reversed(nodes[1:]))
                loop_items.append((cid, d, seq))
            if ok and loop_items:
                loops.append(loop_items)
    return loops


# --------------------------------------------------------------- panel remeshers
def _panel_basis(normals: np.ndarray, areas: np.ndarray):
    n = np.sum(normals * areas[:, None], axis=0)
    n /= max(np.linalg.norm(n), 1e-30)
    ref_ax = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref_ax)
    u /= max(np.linalg.norm(u), 1e-30)
    w = np.cross(n, u)
    return u, w, n


def _try_quad_grid_4sided(loop_items, global_pts: list[np.ndarray], panel_surf: Surface | None):
    """Exact Coons-interpolated pure-quad grid for a 4-chain panel with matching opposite sides."""
    if len(loop_items) != 4:
        return None
    # Reconstruct full endpoint-inclusive chains c0, c1, c2, c3.
    seqs = [it[2] for it in loop_items]
    n0, n1, n2, n3 = len(seqs[0]), len(seqs[1]), len(seqs[2]), len(seqs[3])
    if n0 != n2 or n1 != n3 or n0 < 1 or n1 < 1:
        return None
    c0 = seqs[0] + [seqs[1][0]]
    c1 = seqs[1] + [seqs[2][0]]
    c2 = list(reversed(seqs[2] + [seqs[3][0]]))
    c3 = list(reversed(seqs[3] + [seqs[0][0]]))

    pts_arr = np.asarray(global_pts, dtype=np.float64)
    p00, p10 = pts_arr[c0[0]], pts_arr[c0[-1]]
    p01, p11 = pts_arr[c2[0]], pts_arr[c2[-1]]
    grid = np.full((n0 + 1, n1 + 1), -1, dtype=np.int64)
    grid[:, 0] = c0
    grid[-1, :] = c1
    grid[:, -1] = c2
    grid[0, :] = c3

    inner_pts = []
    inner_ij = []
    for i in range(1, n0):
        u = i / n0
        for j in range(1, n1):
            v = j / n1
            p = ((1 - v) * pts_arr[c0[i]] + v * pts_arr[c2[i]]
                 + (1 - u) * pts_arr[c3[j]] + u * pts_arr[c1[j]]
                 - ((1 - u) * (1 - v) * p00 + u * (1 - v) * p10
                    + (1 - u) * v * p01 + u * v * p11))
            inner_pts.append(p)
            inner_ij.append((i, j))

    if inner_pts:
        ip = np.asarray(inner_pts, dtype=np.float64)
        if panel_surf is not None:
            ip = panel_surf.closest(ip)[0]
        base = len(global_pts)
        for k, (i, j) in enumerate(inner_ij):
            global_pts.append(ip[k])
            grid[i, j] = base + k

    quads = []
    for i in range(n0):
        for j in range(n1):
            quads.append([grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]])
    return np.asarray(quads, dtype=np.int64)


def _try_annular_strip(loops, global_pts: list[np.ndarray], panel_surf: Surface, target_h: float,
                       want_quads: bool):
    """Exact annular rings for cylindrical walls, circular bolt-hole barrels, and closed bevels
    bounded by 2 loops (even when the two rims have different chain splits or vertex counts!)."""
    if len(loops) != 2:
        return None, None
    a = [gid for _, _, seq in loops[0] for gid in seq]
    b = [gid for _, _, seq in loops[1] for gid in seq]
    na, nb = len(a), len(b)
    if na < 3 or nb < 3:
        return None, None

    pts = np.asarray(global_pts, dtype=np.float64)
    pa = pts[a]
    pb = pts[b]
    perim_a = float(np.linalg.norm(np.roll(pa, -1, axis=0) - pa, axis=1).sum())
    perim_b = float(np.linalg.norm(np.roll(pb, -1, axis=0) - pb, axis=1).sum())
    if min(perim_a, perim_b) < 1e-12 or max(perim_a, perim_b) / min(perim_a, perim_b) > 3.5:
        return None, None
    pts_before = len(global_pts)

    # Align orientation & cyclic start of loop b to loop a using normalized arc-length correspondence.
    def arc_param(p):
        d = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        tot = float(d.sum())
        if tot < 1e-12:
            return np.linspace(0.0, 1.0, len(p), endpoint=False)
        return np.concatenate([[0.0], np.cumsum(d[:-1])]) / tot

    ta = arc_param(pa)
    best_cost = np.inf
    best_b = None
    best_pb_at_a = None
    for cand_b in (b, list(reversed(b))):
        pbc = pts[cand_b]
        # Test all cyclic shifts (nb is small) to guarantee exact twist-free alignment.
        for sh in range(nb):
            pr = np.roll(pbc, -sh, axis=0)
            tb = arc_param(pr)
            idx = np.clip(np.searchsorted(tb, ta, side="right") - 1, 0, nb - 1)
            nxt = (idx + 1) % nb
            span = np.where(nxt > idx, tb[nxt] - tb[idx], 1.0 - tb[idx])
            frac = np.clip((ta - tb[idx]) / np.maximum(span, 1e-12), 0.0, 1.0)
            interp = pr[idx] + frac[:, None] * (pr[nxt] - pr[idx])
            cost = float(np.mean(np.linalg.norm(pa - interp, axis=1)))
            if cost < best_cost:
                best_cost = cost
                best_b = cand_b[sh:] + cand_b[:sh]
                best_pb_at_a = interp

    if best_b is None:
        return None, None
    pb_aligned = pts[best_b]
    pb_at_a = best_pb_at_a
    mean_width = float(np.linalg.norm(pb_at_a - pa, axis=1).mean())
    n_rings = max(1, min(64, int(round(mean_width / max(target_h, 1e-9)))))

    quads = []
    tris = []
    if na == nb:
        grid = np.zeros((n_rings + 1, na), dtype=np.int64)
        grid[0] = a
        grid[-1] = best_b
        for r in range(1, n_rings):
            t = r / n_rings
            ring_p = panel_surf.closest((1.0 - t) * pa + t * pb_aligned)[0]
            base = len(global_pts)
            for p in ring_p:
                global_pts.append(p)
            grid[r] = np.arange(base, base + na, dtype=np.int64)
        for r in range(n_rings):
            for i in range(na):
                j = (i + 1) % na
                quads.append([grid[r, i], grid[r, j], grid[r + 1, j], grid[r + 1, i]])
    else:
        # Build clean quad rings from loop a up to ring (n_rings - 1), then stitch the last band
        # conformally between prev_ring (na) and best_b (nb) locked by normalized arc progress.
        prev_ring = list(a)
        for r in range(1, n_rings):
            t = r / n_rings
            ring_p = panel_surf.closest((1.0 - t) * pa + t * pb_at_a)[0]
            base = len(global_pts)
            for p in ring_p:
                global_pts.append(p)
            cur_ring = list(range(base, base + na))
            for i in range(na):
                j = (i + 1) % na
                quads.append([prev_ring[i], prev_ring[j], cur_ring[j], cur_ring[i]])
            prev_ring = cur_ring

        tb_aligned = arc_param(pb_aligned)
        ta_ext = np.append(ta, 1.0)
        tb_ext = np.append(tb_aligned, 1.0)
        ia = ib = 0
        while ia < na or ib < nb:
            u0, u1 = prev_ring[ia % na], prev_ring[(ia + 1) % na]
            v0, v1 = best_b[ib % nb], best_b[(ib + 1) % nb]
            if ia == na:
                tris.append([u0, v1, v0])
                ib += 1
            elif ib == nb:
                tris.append([u0, u1, v0])
                ia += 1
            elif ta_ext[ia + 1] <= tb_ext[ib + 1]:
                tris.append([u0, u1, v0])
                ia += 1
            else:
                tris.append([u0, v1, v0])
                ib += 1

    # Orient all emitted faces consistently with panel_surf outward normals.
    all_v = np.asarray(global_pts, dtype=np.float64)
    qarr = np.asarray(quads, dtype=np.int64) if quads else np.zeros((0, 4), dtype=np.int64)
    tarr = np.asarray(tris, dtype=np.int64) if tris else np.zeros((0, 3), dtype=np.int64)
    sample_n = []
    sample_c = []
    if len(qarr):
        sample_c.append(all_v[qarr].mean(axis=1))
        sample_n.append(np.cross(all_v[qarr[:, 1]] - all_v[qarr[:, 0]], all_v[qarr[:, 2]] - all_v[qarr[:, 0]]))
    if len(tarr):
        sample_c.append(all_v[tarr].mean(axis=1))
        sample_n.append(np.cross(all_v[tarr[:, 1]] - all_v[tarr[:, 0]], all_v[tarr[:, 2]] - all_v[tarr[:, 0]]))
    if sample_c:
        sc = np.vstack(sample_c)
        sn = np.vstack(sample_n)
        _, fid, _, dists = panel_surf.closest(sc)
        sl = np.linalg.norm(sn, axis=1)
        dots = np.einsum("ij,ij->i", sn, panel_surf.face_normals[fid]) / np.maximum(sl, 1e-30)
        if float(np.sum(dots * sl)) < 0:
            if len(qarr):
                qarr = qarr[:, [0, 3, 2, 1]]
            if len(tarr):
                tarr = tarr[:, [0, 2, 1]]
            dots = -dots
        # Reject if the two loops are NOT a true annular tube (e.g. box outline + bolt hole -> folds/bridging).
        if float(np.mean(dots < 0.1)) > 0.08 or float(np.percentile(dists, 95)) > 0.08 * panel_surf.diag:
            del global_pts[pts_before:]
            return None, None
    if not want_quads and len(qarr):
        qt = np.vstack([qarr[:, [0, 1, 2]], qarr[:, [0, 2, 3]]])
        tarr = np.vstack([tarr, qt]) if len(tarr) else qt
        qarr = np.zeros((0, 4), dtype=np.int64)
    return tarr, qarr


def _poly_self_intersects_2d(pts: np.ndarray) -> bool:
    """Fast O(n^2) check whether a small closed 2D polygon has any non-adjacent edge crossing."""
    n = len(pts)
    if n < 4:
        return False
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = pts[j], pts[(j + 1) % n]
            if _seg_intersect_proper_2d(a, b, c, d):
                return True
    return False


def _point_to_poly_dist_2d(pts: np.ndarray, poly: np.ndarray) -> float:
    """Minimum Euclidean distance from any point in pts to the segments of closed polygon poly."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    ab2 = np.maximum(np.sum(ab * ab, axis=1), 1e-30)
    # Broadcast (N, M, 2) — loops are small (< 128 verts).
    ap = pts[:, None, :] - a[None, :, :]
    t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab2[None, :], 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    d = np.linalg.norm(pts[:, None, :] - proj, axis=2)
    return float(d.min())


def _planar_hole_offset_rings(loop_2d: list[np.ndarray], loop_gids: list[list[int]],
                              global_pts: list[np.ndarray], origin: np.ndarray,
                              u: np.ndarray, w: np.ndarray, target_h: float) -> list[list[int]]:
    """Grow 1 clean concentric pure-quad collar ring outward around every interior planar hole
    (bolt holes, slots, cutouts) so every hole gets AAA hand-modeled concentric quad support loops."""
    collar_quads: list[list[int]] = []
    if len(loop_2d) < 2:
        return collar_quads

    outer = loop_2d[0]
    for k in range(1, len(loop_2d)):
        hole = loop_2d[k]
        hgids = loop_gids[k]
        nh = len(hole)
        if nh < 4:
            continue

        # Outward unit edge normals for a CW interior hole: rotate edge tangent (dx, dy) by +90 deg -> (-dy, dx).
        e_next = np.roll(hole, -1, axis=0) - hole
        el = np.maximum(np.linalg.norm(e_next, axis=1, keepdims=True), 1e-12)
        en = np.column_stack([-e_next[:, 1], e_next[:, 0]]) / el
        en_prev = np.roll(en, 1, axis=0)
        v_out = en + en_prev
        vl = np.linalg.norm(v_out, axis=1, keepdims=True)
        # Miter compensation clamped to 1.4x so sharp rectangular cutout corners stay well-behaved.
        cos_half = np.maximum(0.5 * vl, 0.71)
        v_dir = np.where(vl > 1e-12, v_out / np.maximum(vl, 1e-12) / cos_half, en)

        # Clearance to outer boundary and all other holes (using already-updated loops).
        clr = _point_to_poly_dist_2d(hole, outer)
        for j in range(1, len(loop_2d)):
            if j != k:
                clr = min(clr, _point_to_poly_dist_2d(hole, loop_2d[j]))

        mean_e = float(el.mean())
        d = min(0.65 * max(target_h, mean_e), 0.28 * clr)
        if d < 0.08 * min(target_h, mean_e) or d <= 1e-9:
            continue

        ring = hole + d * v_dir
        # Verify strictly outward expansion, no self-intersections, and strictly inside outer loop.
        if abs(_signed_area_2d(ring)) <= abs(_signed_area_2d(hole)):
            continue
        if _poly_self_intersects_2d(ring):
            continue
        if not bool(_point_in_poly_2d(ring, outer).all()):
            continue
        # Ensure ring stays clear of other holes.
        other_ok = True
        for j in range(1, len(loop_2d)):
            if j != k and _point_to_poly_dist_2d(ring, loop_2d[j]) < 0.12 * d:
                other_ok = False
                break
        if not other_ok:
            continue

        # Emit the concentric quad collar in CCW orientation (hole is CW, ring is outer -> [h_i, h_{i+1}, r_{i+1}, r_i] is CCW!).
        base = len(global_pts)
        ring_3d = origin[None, :] + ring[:, 0:1] * u[None, :] + ring[:, 1:2] * w[None, :]
        for p in ring_3d:
            global_pts.append(p)
        rgids = list(range(base, base + nh))
        for i in range(nh):
            j = (i + 1) % nh
            collar_quads.append([hgids[i], hgids[j], rgids[j], rgids[i]])

        loop_2d[k] = ring
        loop_gids[k] = rgids

    return collar_quads


def _remesh_planar_panel(loops, global_pts: list[np.ndarray], u: np.ndarray, w: np.ndarray,
                         n: np.ndarray, target_h: float, want_quads: bool,
                         minimal_interior: bool) -> tuple[np.ndarray, np.ndarray]:
    """Remesh a planar panel (with or without holes). Returns (tris, quads)."""
    if len(loops) == 1 and want_quads:
        q = _try_quad_grid_4sided(loops[0], global_pts, panel_surf=None)
        if q is not None:
            # Verify orientation matches panel normal n.
            all_v = np.asarray(global_pts, dtype=np.float64)
            qn = np.cross(all_v[q[:, 1]] - all_v[q[:, 0]], all_v[q[:, 2]] - all_v[q[:, 0]])
            if float(np.sum(qn @ n)) < 0:
                q = q[:, [0, 3, 2, 1]]
            return np.zeros((0, 3), dtype=np.int64), q

    pts_arr = np.asarray(global_pts, dtype=np.float64)
    loop_gids: list[list[int]] = []
    loop_2d: list[np.ndarray] = []
    origin = pts_arr[loops[0][0][2][0]]

    for lp in loops:
        gids = [gid for _, _, seq in lp for gid in seq]
        if len(gids) < 3:
            continue
        p3 = pts_arr[gids] - origin
        p2 = np.column_stack([p3 @ u, p3 @ w])
        loop_gids.append(gids)
        loop_2d.append(p2)

    if not loop_2d:
        return np.zeros((0, 3), dtype=np.int64), np.zeros((0, 4), dtype=np.int64)

    # Outer loop has the largest absolute signed area.
    areas = [abs(_signed_area_2d(p2)) for p2 in loop_2d]
    outer_idx = int(np.argmax(areas))
    if outer_idx != 0:
        loop_2d[0], loop_2d[outer_idx] = loop_2d[outer_idx], loop_2d[0]
        loop_gids[0], loop_gids[outer_idx] = loop_gids[outer_idx], loop_gids[0]

    # Ensure outer loop is CCW in (u, w) plane; interior holes CW.
    if _signed_area_2d(loop_2d[0]) < 0:
        loop_2d[0] = loop_2d[0][::-1]
        loop_gids[0] = loop_gids[0][::-1]
    for k in range(1, len(loop_2d)):
        if _signed_area_2d(loop_2d[k]) > 0:
            loop_2d[k] = loop_2d[k][::-1]
            loop_gids[k] = loop_gids[k][::-1]

    # Grow concentric pure-quad collars around interior holes before CDT fill!
    collar_quads = (
        _planar_hole_offset_rings(loop_2d, loop_gids, global_pts, origin, u, w, target_h)
        if want_quads and len(loop_2d) >= 2
        else []
    )

    all_2d, local_tris = _cdt_2d(loop_2d, target_h, minimal_interior=minimal_interior)
    if not len(local_tris):
        qarr = np.asarray(collar_quads, dtype=np.int64) if collar_quads else np.zeros((0, 4), dtype=np.int64)
        return np.zeros((0, 3), dtype=np.int64), qarr

    flat_gids = [gid for gids in loop_gids for gid in gids]
    n_bnd = len(flat_gids)
    # Map interior 2D points back to 3D plane.
    if len(all_2d) > n_bnd:
        new_2d = all_2d[n_bnd:]
        new_3d = origin[None, :] + new_2d[:, 0:1] * u[None, :] + new_2d[:, 1:2] * w[None, :]
        base = len(global_pts)
        for p in new_3d:
            global_pts.append(p)
        gid_map = np.array(flat_gids + list(range(base, base + len(new_3d))), dtype=np.int64)
    else:
        gid_map = np.array(flat_gids, dtype=np.int64)

    tris = gid_map[local_tris]
    qarr = np.asarray(collar_quads, dtype=np.int64) if collar_quads else np.zeros((0, 4), dtype=np.int64)
    return tris, qarr


def _remesh_disk_harmonic_uv(ref: trimesh.Trimesh, fids: np.ndarray, loop_items,
                             global_pts: list[np.ndarray], panel_surf: Surface,
                             target_h: float) -> np.ndarray | None:
    """Tutte harmonic UV parameterization + 2D CDT for ANY single-loop curved panel
    (180-deg half-cylinders, 3-way rounded suitcase corners, curved fenders, 90-deg fillets).
    Mathematically guaranteed bijective (zero folds) on any topological disk!"""
    from .surface import closest_on_triangles

    sub_f_raw = ref.faces[fids]
    uniq_v, inv = np.unique(sub_f_raw, return_inverse=True)
    sv = ref.vertices[uniq_v]
    sf = inv.reshape(-1, 3)
    nV, nF = len(sv), len(sf)
    # Count undirected edges & verify Euler characteristic == 1 (topological disk).
    edges = np.sort(np.vstack([sf[:, [0, 1]], sf[:, [1, 2]], sf[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(edges, axis=0, return_counts=True)
    nE = len(ue)
    if (nV - nE + nF) != 1:
        return None

    # Walk the single directed boundary loop of the submesh.
    he = np.vstack([sf[:, [0, 1]], sf[:, [1, 2]], sf[:, [2, 0]]])
    he_set = {(int(a), int(b)) for a, b in he}
    nxt_map = {a: b for a, b in he_set if (b, a) not in he_set}
    if not nxt_map:
        return None
    start = next(iter(nxt_map))
    bnd_local = [start]
    cur = nxt_map.get(start)
    while cur is not None and cur != start and len(bnd_local) <= nV:
        bnd_local.append(cur)
        cur = nxt_map.get(cur)
    if cur != start or len(bnd_local) < 3 or len(bnd_local) != len(nxt_map):
        return None

    # Normalized cumulative 3D arc length along the submesh boundary -> map onto circle of area == panel area.
    bp = sv[bnd_local]
    seg_l = np.linalg.norm(np.roll(bp, -1, axis=0) - bp, axis=1)
    perim = float(seg_l.sum())
    if perim < 1e-12:
        return None
    s_orig = np.concatenate([[0.0], np.cumsum(seg_l[:-1])]) / perim
    panel_area = float(ref.area_faces[fids].sum())
    R = math.sqrt(max(panel_area, 1e-12) / math.pi)
    ang_orig = 2.0 * math.pi * s_orig
    uv_bnd = np.column_stack([R * np.cos(ang_orig), R * np.sin(ang_orig)])

    # Solve discrete-conformal Cotangent Laplace-Beltrami for interior vertices
    # (positive-clamped cotangent weights -> angle-preserving AND guaranteed bijective by Tutte's theorem!).
    bnd_mask = np.zeros(nV, dtype=bool)
    bnd_mask[bnd_local] = True
    uv = np.zeros((nV, 2), dtype=np.float64)
    uv[bnd_local] = uv_bnd
    inner_idx = np.nonzero(~bnd_mask)[0]
    if len(inner_idx):
        p0, p1, p2 = sv[sf[:, 0]], sv[sf[:, 1]], sv[sf[:, 2]]
        def _cot(va, vb):
            dot = np.einsum("ij,ij->i", va, vb)
            cr = np.linalg.norm(np.cross(va, vb), axis=1)
            return np.clip(dot / np.maximum(cr, 1e-18), 0.0, 1e3)
        c0 = 0.5 * _cot(p1 - p0, p2 - p0)  # opposite edge (1, 2)
        c1 = 0.5 * _cot(p2 - p1, p0 - p1)  # opposite edge (2, 0)
        c2 = 0.5 * _cot(p0 - p2, p1 - p2)  # opposite edge (0, 1)
        ii = np.concatenate([sf[:, 1], sf[:, 2], sf[:, 2], sf[:, 0], sf[:, 0], sf[:, 1]])
        jj = np.concatenate([sf[:, 2], sf[:, 1], sf[:, 0], sf[:, 2], sf[:, 1], sf[:, 0]])
        ww = np.maximum(np.concatenate([c0, c0, c1, c1, c2, c2]), 1e-3)
        W = sp.coo_matrix((ww, (ii, jj)), shape=(nV, nV)).tocsr()
        wsum = np.maximum(np.asarray(W.sum(axis=1)).ravel(), 1e-12)
        L = sp.diags(wsum) - W
        L_ii = L[inner_idx][:, inner_idx].tocsc()
        L_ib = L[inner_idx][:, bnd_mask]
        rhs = -(L_ib @ uv[bnd_mask])
        try:
            uv[inner_idx, 0] = spsolve(L_ii, rhs[:, 0])
            uv[inner_idx, 1] = spsolve(L_ii, rhs[:, 1])
        except Exception:
            return None

    # Align resampled global loop nodes onto the exact same circle using nearest arc-length correspondence.
    gids = [gid for _, _, seq in loop_items for gid in seq]
    if len(gids) < 3:
        return None
    pts_arr = np.asarray(global_pts, dtype=np.float64)
    gp = pts_arr[gids]
    # Find closest original boundary vertex to gp[0] and determine matching direction.
    sh = int(np.argmin(np.linalg.norm(bp - gp[0], axis=1)))
    bp_shift = np.roll(bp, -sh, axis=0)
    s_shift = (np.roll(s_orig, -sh) - s_orig[sh]) % 1.0
    # Determine whether gp progresses in +s or -s direction.
    d_fwd = float(np.linalg.norm(gp[1] - bp_shift[1 % len(bp_shift)]))
    d_bwd = float(np.linalg.norm(gp[1] - bp_shift[-1]))
    g_segs = np.linalg.norm(np.roll(gp, -1, axis=0) - gp, axis=1)
    g_tot = float(g_segs.sum())
    if g_tot < 1e-12:
        return None
    s_g = np.concatenate([[0.0], np.cumsum(g_segs[:-1])]) / g_tot
    if d_bwd < d_fwd:
        s_circle = (s_orig[sh] - s_g) % 1.0
        # Reverse order so CDT outer loop stays CCW in 2D.
        gids = list(reversed(gids))
        s_circle = s_circle[::-1]
    else:
        s_circle = (s_orig[sh] + s_g) % 1.0

    ang_g = 2.0 * math.pi * s_circle
    bnd_2d = np.column_stack([R * np.cos(ang_g), R * np.sin(ang_g)])
    if _signed_area_2d(bnd_2d) < 0:
        bnd_2d = bnd_2d[::-1]
        gids = list(reversed(gids))

    all_2d, local_tris = _cdt_2d([bnd_2d], target_h, minimal_interior=False)
    if not len(local_tris):
        return None

    n_bnd = len(gids)
    if len(all_2d) > n_bnd:
        new_2d = all_2d[n_bnd:]
        # Map interior 2D points back to 3D via exact 2D UV triangle barycentric interpolation!
        uv3 = np.column_stack([uv, np.zeros(nV)])
        tri_uv = uv3[sf]
        tri_cent = tri_uv.mean(axis=1)
        tree_uv = cKDTree(tri_cent[:, :2])
        k_q = min(12, nF)
        _, cand = tree_uv.query(new_2d, k=k_q)
        if k_q == 1:
            cand = cand[:, None]
        m = len(new_2d)
        qq = np.repeat(np.column_stack([new_2d, np.zeros(m)]), k_q, axis=0)
        cf = cand.ravel()
        t_cand = tri_uv[cf]
        cp, bc = closest_on_triangles(qq, t_cand[:, 0], t_cand[:, 1], t_cand[:, 2])
        d = np.linalg.norm(cp - qq, axis=1).reshape(m, k_q)
        best = np.argmin(d, axis=1)
        rows = np.arange(m) * k_q + best
        best_f = cf[rows]
        best_b = bc[rows]
        tri_3d = sv[sf[best_f]]
        new_3d = np.einsum("nk,nkc->nc", best_b, tri_3d)
        new_3d = panel_surf.closest(new_3d)[0]
        base = len(global_pts)
        for p in new_3d:
            global_pts.append(p)
        gid_map = np.array(gids + list(range(base, base + len(new_3d))), dtype=np.int64)
    else:
        gid_map = np.array(gids, dtype=np.int64)

    tris = gid_map[local_tris]
    # Orient triangles consistently with panel_surf outward normals; reject if harmonic map folded.
    all_v = np.asarray(global_pts, dtype=np.float64)
    cent = all_v[tris].mean(axis=1)
    _, fid, _, _ = panel_surf.closest(cent)
    tn = np.cross(all_v[tris[:, 1]] - all_v[tris[:, 0]], all_v[tris[:, 2]] - all_v[tris[:, 0]])
    tl = np.linalg.norm(tn, axis=1)
    dots = np.einsum("ij,ij->i", tn, panel_surf.face_normals[fid]) / np.maximum(tl, 1e-30)
    if float(np.sum(dots * tl)) < 0:
        tris = tris[:, [0, 2, 1]]
        dots = -dots
    if float(np.mean(dots < 0.05)) > 0.06:
        return None
    return tris


def _remesh_curved_panel_harmonic(ref: trimesh.Trimesh, fids: np.ndarray, loops,
                                  global_pts: list[np.ndarray], panel_surf: Surface,
                                  target_h: float, want_quads: bool):
    """Remesh a curved smooth panel:
    1) Exact 4-sided Coons quad grid (bevels, chamfers, curved armor strips).
    2) Exact annular strip (cylinders, bolt-hole barrels, closed bevels, even na != nb).
    3) Planar heightfield CDT + reprojection (curved plates with holes, < 78 deg spread).
    4) Tutte harmonic UV + 2D CDT (ANY single-loop curved panel up to 360 deg: half-cylinders,
       3-way rounded suitcase corners, curved fillets, 5+ chain curved panels)."""
    if len(loops) == 1:
        q = _try_quad_grid_4sided(loops[0], global_pts, panel_surf=panel_surf)
        if q is not None:
            all_v = np.asarray(global_pts, dtype=np.float64)
            cent = all_v[q].mean(axis=1)
            _, fid, _, _ = panel_surf.closest(cent)
            qn = np.cross(all_v[q[:, 1]] - all_v[q[:, 0]], all_v[q[:, 2]] - all_v[q[:, 0]])
            if float(np.sum(np.einsum("ij,ij->i", qn, panel_surf.face_normals[fid]))) < 0:
                q = q[:, [0, 3, 2, 1]]
            if want_quads:
                return np.zeros((0, 3), dtype=np.int64), q
            qt = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
            return qt, np.zeros((0, 4), dtype=np.int64)

    if len(loops) == 2:
        t_ann, q_ann = _try_annular_strip(loops, global_pts, panel_surf, target_h, want_quads=want_quads)
        if t_ann is not None:
            return t_ann, q_ann

    # Heightfield over mean normal plane (covers curved plates WITH holes, domes, shallow fillets).
    fn = ref.face_normals[fids]
    fa = ref.area_faces[fids]
    u, w, n = _panel_basis(fn, fa)
    if float((fn @ n).min()) > math.cos(math.radians(78.0)):
        tris, quads = _remesh_planar_panel(loops, global_pts, u, w, n, target_h,
                                           want_quads=False, minimal_interior=False)
        if len(tris):
            bnd_set = {gid for lp in loops for _, _, seq in lp for gid in seq}
            uv_ids = np.unique(tris)
            inner = np.array([int(vi) for vi in uv_ids if int(vi) not in bnd_set], dtype=np.int64)
            if len(inner):
                pts_in = np.asarray([global_pts[i] for i in inner], dtype=np.float64)
                proj = panel_surf.closest(pts_in)[0]
                for k, vi in enumerate(inner):
                    global_pts[int(vi)] = proj[k]
            return tris, quads

    # General Tutte harmonic UV for ANY single-loop high-curvature disk (180-deg half-cylinders,
    # 3-way rounded corners, multi-chain fillets).
    if len(loops) == 1:
        t_uv = _remesh_disk_harmonic_uv(ref, fids, loops[0], global_pts, panel_surf, target_h)
        if t_uv is not None and len(t_uv):
            return t_uv, np.zeros((0, 4), dtype=np.int64)
    return None, None


# --------------------------------------------------------------- quad pairing + midpoint split
def _pair_tris_to_quads(v: np.ndarray, tris: np.ndarray, locked_edges: set[tuple[int, int]]):
    """Greedy high-quality pairing of adjacent triangles into quads (never crosses feature edges)."""
    if not len(tris):
        return np.zeros((0, 3), dtype=np.int64), np.zeros((0, 4), dtype=np.int64)
    e2t: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for ti, t in enumerate(tris):
        for k in range(3):
            a, b = int(t[k]), int(t[(k + 1) % 3])
            key = (a, b) if a < b else (b, a)
            if key not in locked_edges:
                e2t[key].append((ti, k))

    cands = []
    for key, adj in e2t.items():
        if len(adj) != 2:
            continue
        (t1, k1), (t2, k2) = adj
        a, b = int(tris[t1, k1]), int(tris[t1, (k1 + 1) % 3])
        c = int(tris[t1, (k1 + 2) % 3])
        d = int(tris[t2, (k2 + 2) % 3])
        if c == d:
            continue
        # Quad vertices in CCW order: (a, d, b, c).
        p = v[[a, d, b, c]]
        e = np.roll(p, -1, axis=0) - p
        el = np.linalg.norm(e, axis=1)
        if el.min() < 1e-12:
            continue
        eu = e / el[:, None]
        # Prefer right angles (dot ~ 0) and similar edge lengths + coplanarity.
        dots = np.abs(np.sum(eu * np.roll(eu, 1, axis=0), axis=1))
        n1 = np.cross(p[1] - p[0], p[2] - p[0])
        n2 = np.cross(p[2] - p[0], p[3] - p[0])
        l1, l2 = np.linalg.norm(n1), np.linalg.norm(n2)
        if l1 < 1e-14 or l2 < 1e-14:
            continue
        copl = float(np.dot(n1, n2) / (l1 * l2))
        if copl < 0.75:
            continue
        score = float(1.0 - dots.max()) * copl * (el.min() / el.max())
        if score > 0.25:
            cands.append((score, t1, t2, (a, d, b, c)))

    cands.sort(key=lambda x: x[0], reverse=True)
    used = np.zeros(len(tris), dtype=bool)
    quads = []
    for _, t1, t2, q in cands:
        if used[t1] or used[t2]:
            continue
        used[t1] = used[t2] = True
        quads.append(q)
    rem_tris = tris[~used]
    return rem_tris, np.asarray(quads, dtype=np.int64) if quads else np.zeros((0, 4), dtype=np.int64)


def _conformal_midpoint_quads(v: np.ndarray, tris: np.ndarray, quads: np.ndarray,
                              surf: Surface, feature_v: set[int]) -> tuple[PolyMesh, np.ndarray]:
    """One conformal midpoint split turning all tris (3 quads) and quads (4 quads) into 100% pure quads."""
    verts = list(v)
    edge_mid: dict[tuple[int, int], int] = {}
    new_feat = set(feature_v)

    def mid(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        m = edge_mid.get(key)
        if m is None:
            m = len(verts)
            verts.append(0.5 * (v[a] + v[b]))
            edge_mid[key] = m
            if a in feature_v and b in feature_v:
                new_feat.add(m)
        return m

    out_quads = []
    for f_arr, k in ((tris, 3), (quads, 4)):
        for poly in f_arr:
            c = len(verts)
            verts.append(v[poly].mean(axis=0))
            for i in range(k):
                a = int(poly[i])
                b = int(poly[(i + 1) % k])
                z = int(poly[(i - 1) % k])
                out_quads.append([a, mid(a, b), c, mid(z, a)])

    va = np.asarray(verts, dtype=np.float64)
    # Snap newly created feature-edge midpoints onto exact curved feature chains (exact bolt circles!),
    # keeping symmetry/open boundary midpoints strictly on bnd_set (never pulled off by nearby creases!),
    # and reproject newly created interior vertices onto exact reference surface.
    sharp_set, bnd_set, _ = surf.features()
    new_feat_arr = np.array([i for i in range(len(v), len(va)) if i in new_feat], dtype=np.int64)
    if len(new_feat_arr):
        on_bnd = np.zeros(len(new_feat_arr), dtype=bool)
        if bnd_set.n:
            bp, bd = bnd_set.project(va[new_feat_arr])
            on_bnd = bd < 0.01 * surf.diag
            if on_bnd.any():
                va[new_feat_arr[on_bnd]] = bp[on_bnd]
        rem_f = new_feat_arr[~on_bnd]
        if len(rem_f) and sharp_set.n:
            sp_p, sp_d = sharp_set.project(va[rem_f])
            ok = sp_d < 0.025 * surf.diag
            va[rem_f[ok]] = sp_p[ok]
    interior = np.array([i for i in range(len(v), len(va)) if i not in new_feat], dtype=np.int64)
    if len(interior):
        va[interior] = surf.closest(va[interior])[0]
    pm = PolyMesh.from_arrays(va, np.asarray(out_quads, dtype=np.int64))
    return pm, np.array(sorted(new_feat), dtype=np.int64)


def _detect_fillet_seams(ref: trimesh.Trimesh, flat_deg: float = 3.0,
                         min_turn_deg: float = 6.0, min_area_frac: float = 0.004) -> list[tuple[int, int]]:
    """Detect smooth bevel/fillet tangent seams (e.g. HardOps/Boxcutter 22-deg bevels & 3-way
    rounded suitcase corners): finds significant planar flat regions and marks the edges where
    a planar flat transitions into a curved bevel strip."""
    if not len(ref.face_adjacency):
        return []
    n_f = len(ref.faces)
    fn = ref.face_normals
    fa = ref.area_faces
    total_area = float(fa.sum())
    if total_area <= 1e-20:
        return []

    adj_f = ref.face_adjacency
    adj_e = ref.face_adjacency_edges
    adj_ang = ref.face_adjacency_angles
    flat_rad = math.radians(flat_deg)
    turn_rad = math.radians(min_turn_deg)

    # Group faces into planar flat clusters via BFS over edges with dihedral < flat_deg.
    nbrs: list[list[int]] = [[] for _ in range(n_f)]
    for (f0, f1), ang in zip(adj_f, adj_ang):
        if ang < flat_rad:
            nbrs[int(f0)].append(int(f1))
            nbrs[int(f1)].append(int(f0))

    cos_flat = math.cos(flat_rad)
    is_flat_face = np.zeros(n_f, dtype=bool)
    visited = np.zeros(n_f, dtype=bool)
    for fi in range(n_f):
        if visited[fi]:
            continue
        seed_n = fn[fi]
        comp = [fi]
        visited[fi] = True
        head = 0
        while head < len(comp):
            cur = comp[head]
            head += 1
            for nb in nbrs[cur]:
                if not visited[nb] and float(np.dot(fn[nb], seed_n)) >= cos_flat:
                    visited[nb] = True
                    comp.append(nb)
        c_area = float(fa[comp].sum())
        if len(comp) >= 2 and c_area >= min_area_frac * total_area:
            is_flat_face[comp] = True

    if not is_flat_face.any() or is_flat_face.all():
        return []

    # Edges where ONE side is a planar flat and the OTHER side is a curved bevel/fillet (turn >= min_turn_deg).
    fillet_edges: list[tuple[int, int]] = []
    for (f0, f1), (u, w), ang in zip(adj_f, adj_e, adj_ang):
        if (is_flat_face[int(f0)] != is_flat_face[int(f1)]) and ang >= turn_rad:
            a, b = int(u), int(w)
            fillet_edges.append((a, b) if a < b else (b, a))
    return fillet_edges


def _seam_cut_edges_for_panel(ref: trimesh.Trimesh, fids: np.ndarray) -> list[tuple[int, int]]:
    """Bisect a closed or high-curvature multi-hole panel along its PCA mid-plane,
    returning the interior mesh edges separating the two halves so they become clean sub-panels."""
    f = ref.faces[fids]
    cent = ref.triangles_center[fids]
    c_mean = cent.mean(axis=0)
    cc = cent - c_mean
    # Pick the widest principal axis so the cut splits a cylinder lengthwise / sphere in half cleanly.
    cov = cc.T @ cc
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Try middle or largest axis so both halves are well-populated.
    best_edges: list[tuple[int, int]] = []
    for ax_idx in (1, 2, 0):
        ax = eigvecs[:, ax_idx]
        side = (cc @ ax) >= 0.0
        if side.all() or (~side).all():
            continue
        # Find shared interior edges between side==True and side==False faces.
        e_side: dict[tuple[int, int], bool] = {}
        cut: list[tuple[int, int]] = []
        for k, tri in enumerate(f):
            s = bool(side[k])
            for j in range(3):
                a, b = int(tri[j]), int(tri[(j + 1) % 3])
                key = (a, b) if a < b else (b, a)
                prev = e_side.get(key)
                if prev is None:
                    e_side[key] = s
                elif prev != s:
                    cut.append(key)
        if cut:
            best_edges = cut
            break
    return best_edges


# --------------------------------------------------------------- main entry
def hard_surface_exact(ref: trimesh.Trimesh, target_faces: int, surf: Surface,
                       want_quads: bool = True, minimal_planar: bool = False,
                       density_strength: float = 2.5) -> PolyMesh | None:
    """Feature-exact hard-surface remesher (v2: Coons quad grids, unequal-rim annular strips,
    Tutte harmonic UV for arbitrary 1-loop curved panels, opposite-chain sync, and automatic
    PCA seam-splitting for closed/cross-drilled curved panels). Returns None if unsuitable."""
    if len(ref.faces) < 4 or ref.area <= 1e-20:
        return None
    # Strip any zero-area degenerate sliver triangles (e.g. from planar booleans/slices)
    # without altering vertex indices so surf.feature_edge_indices() stays aligned!
    good_f = ref.area_faces > 1e-12 * ref.area
    if not good_f.all():
        if int(good_f.sum()) < 4:
            return None
        ref = trimesh.Trimesh(ref.vertices, ref.faces[good_f], process=False)

    sharp_edges = surf.feature_edge_indices()
    e = np.sort(ref.edges, axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    bnd_edges = uniq[counts == 1]

    # Detect smooth HardOps/Boxcutter bevel/fillet tangent seams (flat <-> curved bevel transitions)
    # for panel decomposition only (never adds harsh SubD creases on smooth fillets!).
    fillet_seams = _detect_fillet_seams(ref)
    if not len(sharp_edges) and not len(bnd_edges) and not fillet_seams:
        return None

    # Allow up to 4 automatic PCA seam-cut passes for closed, over-wrapped (>115 deg), or
    # multi-hole high-curvature panels (filleted suitcase boxes, cross-drilled cylinders, domes).
    extra_seams: list[tuple[int, int]] = list(fillet_seams)
    cos_hf = math.cos(math.radians(78.0))
    cos_wrap = math.cos(math.radians(115.0))
    for _pass in range(5):
        if extra_seams:
            se_arr = np.asarray(extra_seams, dtype=np.int64)
            all_sharp = np.vstack([sharp_edges, se_arr]) if len(sharp_edges) else se_arr
        else:
            all_sharp = sharp_edges
        n_panels, face_panel, corners, chains, feat_set = _extract_feature_graph(ref, all_sharp, bnd_edges)
        if n_panels < 2 or n_panels > 6000 or not chains:
            return None

        panel_faces_map: dict[int, list[int]] = defaultdict(list)
        for fi, pid in enumerate(face_panel):
            panel_faces_map[int(pid)].append(fi)

        if _pass == 4:
            break
        e2c_raw: dict[tuple[int, int], tuple[int, int]] = {}
        for cid, (path, _) in enumerate(chains):
            for i in range(len(path) - 1):
                a, b = path[i], path[i + 1]
                e2c_raw[(a, b)] = (cid, +1)
                e2c_raw[(b, a)] = (cid, -1)
        dummy_nodes = [[0, 1] for _ in chains]
        added_any = False
        for flist in panel_faces_map.values():
            fids = np.asarray(flist, dtype=np.int64)
            if len(fids) < 6:
                continue
            loops = _panel_boundary_loops(ref, fids, e2c_raw, chains, dummy_nodes)
            fn = ref.face_normals[fids]
            fa = ref.area_faces[fids]
            _, _, n = _panel_basis(fn, fa)
            min_dot = float((fn @ n).min())
            too_curved = min_dot <= cos_hf
            over_wrapped = min_dot <= cos_wrap
            # Check if a 2-loop curved panel is a true annular tube (similar rim perimeters) vs wrapped box+hole.
            is_non_annular_2loop = False
            if len(loops) == 2 and too_curved:
                perims = []
                for lp in loops:
                    p_len = 0.0
                    for cid, _, _ in lp:
                        pts_c = ref.vertices[chains[cid][0]]
                        p_len += float(np.linalg.norm(np.diff(pts_c, axis=0), axis=1).sum())
                    perims.append(p_len)
                if min(perims) > 1e-12 and max(perims) / min(perims) > 3.5:
                    is_non_annular_2loop = True
            if (not loops) or (len(loops) >= 3 and too_curved) or is_non_annular_2loop or (len(loops) == 1 and over_wrapped):
                cut_e = _seam_cut_edges_for_panel(ref, fids)
                if cut_e:
                    extra_seams.extend(cut_e)
                    added_any = True
        if not added_any:
            break

    # Target edge length (account for 1 midpoint split when quad-filling mixed panels).
    if want_quads:
        pre_faces = max(12.0, target_faces / 4.2)
        target_h = math.sqrt(ref.area / pre_faces)
    else:
        target_h = math.sqrt(4.0 * ref.area / (math.sqrt(3.0) * max(target_faces, 12)))

    chain_counts, chain_lengths = _compute_chain_counts(
        ref.vertices, chains, target_h, surf, want_quads=want_quads,
        density_strength=density_strength,
    )
    if want_quads:
        chain_counts = _sync_quad_chains(ref, panel_faces_map, chains, chain_counts, chain_lengths)

    global_pts, chain_nodes, edge_to_chain = _resample_chains(ref.vertices, chains, chain_counts)
    n_feature_verts = len(global_pts)
    feature_v_set = set(range(n_feature_verts))

    # Layout Embedding Optimization (Eurographics 2026): distinguish geometric feature boundaries
    # (sharp edges, open/symmetry boundaries, and flat-to-fillet tangent seams -> HARD LOCKED!)
    # from purely artificial PCA unwrap seam cuts inside smooth curved shells (SOFT interior
    # vertices allowed to slide tangentially under Symmetric Dirichlet fairing!).
    geo_hard_set: set[tuple[int, int]] = set()
    for arr_e in (sharp_edges, bnd_edges):
        if len(arr_e):
            for a, b in arr_e:
                ai, bi = int(a), int(b)
                geo_hard_set.add((ai, bi) if ai < bi else (bi, ai))
    for a, b in fillet_seams:
        ai, bi = int(a), int(b)
        geo_hard_set.add((ai, bi) if ai < bi else (bi, ai))

    soft_pca_v: set[int] = set()
    for cid, (path, is_closed) in enumerate(chains):
        nodes = chain_nodes[cid]
        if len(nodes) < 3:
            continue
        is_geo = any(
            ((path[i], path[i + 1]) if path[i] < path[i + 1] else (path[i + 1], path[i])) in geo_hard_set
            for i in range(len(path) - 1)
        )
        if not is_geo:
            # Unlock strictly interior vertices of artificial PCA cut chains (never endpoints!).
            soft_pca_v.update(nodes if is_closed else nodes[1:-1])

    # Build locked feature edges set in global vertex IDs (protects all panel borders during pairing).
    locked_edges: set[tuple[int, int]] = set()
    for cid, nodes in enumerate(chain_nodes):
        if len(nodes) < 2:
            continue
        is_closed = chains[cid][1]
        m = len(nodes)
        lim = m if is_closed else m - 1
        for i in range(lim):
            a, b = nodes[i], nodes[(i + 1) % m]
            locked_edges.add((a, b) if a < b else (b, a))

    all_tris = []
    all_quads = []

    cos_planar = math.cos(math.radians(3.5))
    for pid, flist in panel_faces_map.items():
        fids = np.asarray(flist, dtype=np.int64)
        loops = _panel_boundary_loops(ref, fids, edge_to_chain, chains, chain_nodes)
        if not loops:
            return None
        fn = ref.face_normals[fids]
        fa = ref.area_faces[fids]
        u, w, n = _panel_basis(fn, fa)
        is_planar = bool(float((fn @ n).min()) >= cos_planar)
        if is_planar:
            t, q = _remesh_planar_panel(loops, global_pts, u, w, n, target_h,
                                        want_quads=want_quads,
                                        minimal_interior=(minimal_planar and not want_quads))
        else:
            sub_f = ref.faces[fids]
            uniq_v, inv = np.unique(sub_f, return_inverse=True)
            sub_mesh = trimesh.Trimesh(ref.vertices[uniq_v], inv.reshape(-1, 3), process=False)
            panel_surf = Surface(sub_mesh, use_sharp=False, samples=max(4 * len(fids), 2000))
            t, q = _remesh_curved_panel_harmonic(ref, fids, loops, global_pts, panel_surf,
                                                 target_h, want_quads=want_quads)
            if t is None:
                return None
        if len(t):
            all_tris.append(t)
        if len(q):
            all_quads.append(q)

    tris = np.vstack(all_tris) if all_tris else np.zeros((0, 3), dtype=np.int64)
    quads = np.vstack(all_quads) if all_quads else np.zeros((0, 4), dtype=np.int64)
    if not len(tris) and not len(quads):
        return None
    va = np.asarray(global_pts, dtype=np.float64)

    hard_v_set = feature_v_set - soft_pca_v
    if want_quads:
        if len(tris):
            rem_t, paired_q = _pair_tris_to_quads(va, tris, locked_edges)
            if len(paired_q):
                quads = np.vstack([quads, paired_q]) if len(quads) else paired_q
            if len(rem_t):
                # One global conformal midpoint split -> guaranteed 100% pure quads, 0 T-junctions!
                # Passing hard_v_set keeps sharp/boundary/fillet seams 100% locked while freeing
                # strictly interior vertices of artificial PCA unwrap cuts for distortion fairing!
                pm, feat_arr = _conformal_midpoint_quads(va, rem_t, quads, surf, hard_v_set)
            else:
                pm = PolyMesh.from_arrays(va, quads)
                feat_arr = np.array(sorted(hard_v_set), dtype=np.int64)
        else:
            pm = PolyMesh.from_arrays(va, quads)
            feat_arr = np.array(sorted(hard_v_set), dtype=np.int64)
    else:
        if len(quads):
            qt = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
            tris = np.vstack([tris, qt]) if len(tris) else qt
        pm = PolyMesh.from_arrays(va, tris)
        feat_arr = np.array(sorted(hard_v_set), dtype=np.int64)

    pm.remove_unreferenced()
    if want_quads:
        pm, feat_arr = _cleanup_quad_topology(pm, feat_arr, surf)
    # Orthogonal + Laplacian + Symmetric Dirichlet interior-only tangential fairing.
    pm = _relax_interior_only(pm, surf, feat_arr, iterations=22)
    return pm


def _cleanup_quad_topology(pm: PolyMesh, locked_indices: np.ndarray, surf: Surface) -> tuple[PolyMesh, np.ndarray]:
    """Topological quad pole cleanup strictly on interior quads (never touches locked feature vertices):
    1) Valence-2 doublet collapse (merges 2 quads sharing 2 edges at a valence-2 vertex into 1 clean quad).
    2) Valence-3 diamond collapse (collapses an interior quad whose two opposite vertices both have valence 3,
       eliminating two valence-3 poles simultaneously without introducing any triangles or holes)."""
    if pm.quad_ratio < 0.99 or pm.n_faces < 4:
        return pm, locked_indices
    v = pm.vertices.copy()
    f = pm.faces.copy()  # (F, 4) all >= 0
    n_v = len(v)
    locked = np.zeros(n_v, dtype=bool)
    locked[locked_indices[locked_indices < n_v]] = True

    # Also protect any boundary vertex.
    de = np.sort(pm.directed_edges(), axis=1)
    ue, ec = np.unique(de, axis=0, return_counts=True)
    locked[ue[ec == 1].ravel()] = True

    alive = np.ones(len(f), dtype=bool)

    for _pass in range(3):
        # Build vertex -> incident alive quad list and vertex edge valence.
        v2f: list[list[int]] = [[] for _ in range(n_v)]
        v_nbrs: list[set[int]] = [set() for _ in range(n_v)]
        for fi in np.nonzero(alive)[0]:
            q = f[fi]
            for k in range(4):
                a = int(q[k])
                b = int(q[(k + 1) % 4])
                v2f[a].append(int(fi))
                v_nbrs[a].add(b)
                v_nbrs[b].add(a)

        changed = False
        touched_f: set[int] = set()

        # 1) Doublet collapse: strictly interior vertex with valence == 2 and 2 incident quads.
        for vi in range(n_v):
            if locked[vi] or len(v2f[vi]) != 2 or len(v_nbrs[vi]) != 2:
                continue
            f1, f2 = v2f[vi]
            if f1 in touched_f or f2 in touched_f or not alive[f1] or not alive[f2]:
                continue
            q1 = list(map(int, f[f1]))
            q2 = list(map(int, f[f2]))
            i1 = q1.index(vi)
            i2 = q2.index(vi)
            # Rotate so vi is at index 0: [vi, a, c, b] and [vi, b, d, a].
            a1, c1, b1 = q1[(i1 + 1) % 4], q1[(i1 + 2) % 4], q1[(i1 + 3) % 4]
            a2, c2, b2 = q2[(i2 + 1) % 4], q2[(i2 + 2) % 4], q2[(i2 + 3) % 4]
            if a1 == b2 and b1 == a2 and c1 != c2 and len({a1, c1, b1, c2}) == 4:
                f[f1] = [a1, c1, b1, c2]
                alive[f2] = False
                touched_f.add(f1)
                touched_f.add(f2)
                changed = True

        # 2) Valence-3 diamond collapse: interior quad [a, b, c, d] where opposite vertices (a, c)
        #    are both unlocked valence-3 vertices and b, d have valence >= 4 (so neither becomes a doublet).
        for fi in np.nonzero(alive)[0]:
            fi_int = int(fi)
            if fi_int in touched_f:
                continue
            q = list(map(int, f[fi_int]))
            for k in (0, 1):
                a, b, c, d = q[k], q[(k + 1) % 4], q[(k + 2) % 4], q[(k + 3) % 4]
                if locked[a] or locked[c]:
                    continue
                if len(v_nbrs[a]) != 3 or len(v_nbrs[c]) != 3:
                    continue
                if len(v_nbrs[b]) < 4 or len(v_nbrs[d]) < 4:
                    continue
                # Ensure none of the quads incident to a or c were already modified this pass.
                inc = set(v2f[a]) | set(v2f[c])
                if inc & touched_f:
                    continue
                # Ensure a and c share ONLY {b, d} as common neighbors (prevents non-manifold pinch!).
                if (v_nbrs[a] & v_nbrs[c]) != {b, d}:
                    continue
                # Ensure collapsing c -> a won't create any degenerate quad.
                ok_merge = True
                for ofi in inc:
                    if ofi == fi_int:
                        continue
                    oq = [a if int(x) == c else int(x) for x in f[ofi]]
                    if len(set(oq)) != 4:
                        ok_merge = False
                        break
                if not ok_merge:
                    continue
                # Collapse diamond fi: delete fi and merge vertex c -> a at midpoint projected onto surf.
                mid_p = surf.closest(np.array([0.5 * (v[a] + v[c])]))[0][0]
                v[a] = mid_p
                alive[fi_int] = False
                for ofi in inc:
                    if ofi == fi_int:
                        continue
                    f[ofi] = [a if int(x) == c else int(x) for x in f[ofi]]
                    touched_f.add(ofi)
                touched_f.add(fi_int)
                changed = True
                break

        if not changed:
            break

    new_f = f[alive]
    # Compact vertices while preserving exact locked indices.
    used_v, inv = np.unique(new_f, return_inverse=True)
    new_v = v[used_v]
    new_f_comp = inv.reshape(-1, 4)
    new_locked = np.nonzero(locked[used_v])[0].astype(np.int64)
    out_pm = PolyMesh.from_arrays(new_v, new_f_comp)
    return out_pm, new_locked


def _relax_interior_only(pm: PolyMesh, surf: Surface, locked_indices: np.ndarray,
                         iterations: int = 14) -> PolyMesh:
    """Relax strictly interior vertices tangentially using blended Laplacian + quad-parallelogram
    orthogonality fairing while keeping every corner & feature curve 100% exact."""
    from .relax import adjacency
    from .surface import mesh_vertex_normals
    pm = pm.copy()
    v = pm.vertices
    vn = mesh_vertex_normals(pm)
    n = len(v)
    locked = np.zeros(n, dtype=bool)
    valid = locked_indices[locked_indices < n]
    locked[valid] = True
    if locked.all():
        return pm
    A = adjacency(pm)
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)
    free = ~locked

    quads = pm.faces[pm.faces[:, 3] >= 0]
    has_q = len(quads) > 0
    if has_q:
        q_i0, q_i1, q_i2, q_i3 = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
        q_cnt = np.bincount(quads.ravel(), minlength=n).astype(np.float64)
        q_has = q_cnt > 0

    for _ in range(iterations):
        lap = (A @ v) / deg[:, None]
        if has_q:
            # Parallelogram ideal for each corner of every quad: p_ideal = p_prev + p_next - p_opp.
            ortho = np.zeros_like(v)
            for cur, prv, nxt, opp in ((q_i0, q_i3, q_i1, q_i2),
                                       (q_i1, q_i0, q_i2, q_i3),
                                       (q_i2, q_i1, q_i3, q_i0),
                                       (q_i3, q_i2, q_i0, q_i1)):
                np.add.at(ortho, cur, v[prv] + v[nxt] - v[opp])
            ortho[q_has] /= q_cnt[q_has, None]
            ortho[~q_has] = lap[~q_has]
            target = 0.50 * lap + 0.50 * ortho
        else:
            target = lap
        delta = target - v
        _, fid, _, _ = surf.closest_oriented(v[free], vn[free])
        nrm = surf.face_normals[fid]
        d_free = delta[free]
        d_free -= np.einsum("ij,ij->i", d_free, nrm)[:, None] * nrm
        v[free] = surf.closest_oriented(v[free] + 0.45 * d_free, vn[free])[0]
    pm.vertices = v
    if has_q:
        from .fairing import symmetric_dirichlet_fair
        pm = symmetric_dirichlet_fair(pm, surf, locked_mask=locked, iterations=6)
    pm.meta["feature_vertices"] = np.nonzero(locked)[0]
    return pm
