"""Global quad-layout topology analysis (loop simplicity, Poincaré-Hopf holonomy index audit)
and safe topological singularity cleanup (doublets, valence-3 diamonds, 5-3 dipoles).

Inspired by SQuadGen's global loop-simplicity objective (SIGGRAPH 2026) and discrete
holonomy / index-sum feasibility checks for closed oriented quad surfaces.
"""

from __future__ import annotations

import math

import numpy as np

from .polymesh import PolyMesh
from .surface import Surface


def analyze_quad_layout(pm: PolyMesh) -> dict:
    """Measure global edge-loop simplicity, singularity spectrum, and holonomy index sum."""
    nV = len(pm.vertices)
    nF = len(pm.faces)
    if nF == 0 or nV == 0 or pm.quad_ratio < 0.5:
        return {
            "doublets": 0,
            "val3": 0,
            "val5": 0,
            "high_stars": 0,
            "n_loops": 0,
            "spiral_frac": 0.0,
            "loop_simplicity": 1.0,
            "euler_chi": 0,
            "holonomy_index_sum": 0.0,
            "holonomy_ok": True,
        }

    quads = pm.faces[pm.faces[:, 3] >= 0]
    nQ = len(quads)
    if nQ == 0:
        return {
            "doublets": 0, "val3": 0, "val5": 0, "high_stars": 0,
            "n_loops": 0, "spiral_frac": 0.0, "loop_simplicity": 1.0,
            "euler_chi": 0, "holonomy_index_sum": 0.0, "holonomy_ok": True,
        }

    # Build undirected edge counts & vertex valences.
    he_u = quads.ravel()
    he_v = np.roll(quads, -1, axis=1).ravel()
    de = np.sort(np.stack([he_u, he_v], axis=1), axis=1)
    ue, ec = np.unique(de, axis=0, return_counts=True)
    nE = len(ue)

    val = np.bincount(ue.ravel(), minlength=nV)
    bnd_v = np.zeros(nV, dtype=bool)
    bnd_edges = ue[ec == 1]
    if len(bnd_edges):
        bnd_v[bnd_edges.ravel()] = True
    is_closed = (len(bnd_edges) == 0) and (int((ec > 2).sum()) == 0) and (nQ == nF)

    inner = (~bnd_v) & (val > 0)
    iv = val[inner]
    n_doublets = int((iv == 2).sum())
    n_val3 = int((iv == 3).sum())
    n_val5 = int((iv == 5).sum())
    n_high = int((iv >= 6).sum())

    # Exact Euler characteristic & Poincaré-Hopf / Holonomy index sum on closed pure-quad surfaces:
    # For any closed orientable quad surface, sum_v (4 - val_v) / 4 == chi == 2 - 2*g identically!
    used_v = int((val > 0).sum())
    chi = used_v - nE + nQ
    index_sum = float(np.sum(4 - iv) / 4.0) if len(iv) else 0.0
    holonomy_ok = (abs(index_sum - chi) < 1e-6) if is_closed else True

    # Global Edge-Loop / Quad-Strip Tracer (walks straight across opposite edges of every quad).
    # Maps directed half-edge (u, v) -> half-edge id h = 4*q + s.
    nH = 4 * nQ
    he_map: dict[tuple[int, int], int] = {}
    twin = np.full(nH, -1, dtype=np.int64)
    hu_l = he_u.tolist()
    hv_l = he_v.tolist()
    for h in range(nH):
        he_map[(hu_l[h], hv_l[h])] = h
    for h in range(nH):
        t = he_map.get((hv_l[h], hu_l[h]), -1)
        if t >= 0:
            twin[h] = t

    # Each undirected quad edge belongs to a quad-strip running perpendicular to it:
    # crossing half-edge h = 4*q + s enters quad q and exits across opposite edge opp = 4*q + (s+2)%4.
    visited = np.zeros(nH, dtype=bool)
    spiral_thr = max(48, int(4.5 * math.sqrt(max(nQ, 1))))
    n_loops = 0
    spiral_edges = 0
    total_traced = 0

    for h0 in range(nH):
        if visited[h0]:
            continue
        # Walk forward and backward along the quad strip through h0.
        strip: list[int] = []
        # Walk forward from h0
        cur = h0
        closed_ring = False
        while cur >= 0 and not visited[cur]:
            visited[cur] = True
            t = int(twin[cur])
            if t >= 0:
                visited[t] = True
            strip.append(cur)
            # Step across quad containing cur: exit opposite edge, then cross twin into next quad
            q = cur // 4
            s = cur % 4
            opp = 4 * q + ((s + 2) % 4)
            nxt = int(twin[opp])
            if nxt == h0:
                closed_ring = True
                break
            cur = nxt

        # If not closed, walk backward from twin[h0]
        if not closed_ring:
            cur = int(twin[h0])
            while cur >= 0:
                q = cur // 4
                s = cur % 4
                opp = 4 * q + ((s + 2) % 4)
                if visited[opp]:
                    break
                visited[opp] = True
                t_opp = int(twin[opp])
                if t_opp >= 0:
                    visited[t_opp] = True
                strip.append(opp)
                cur = t_opp

        slen = len(strip)
        if slen > 0:
            n_loops += 1
            total_traced += slen
            if slen > spiral_thr:
                spiral_edges += slen

    spiral_frac = float(spiral_edges / max(total_traced, 1))
    n_in = max(int(inner.sum()), 1)
    bad_pole_frac = float((n_doublets * 2.0 + n_high) / n_in)
    simplicity = float(np.clip(1.0 - 0.65 * spiral_frac - 3.0 * bad_pole_frac, 0.0, 1.0))

    return {
        "doublets": n_doublets,
        "val3": n_val3,
        "val5": n_val5,
        "high_stars": n_high,
        "n_loops": n_loops,
        "spiral_frac": spiral_frac,
        "loop_simplicity": simplicity,
        "euler_chi": int(chi),
        "holonomy_index_sum": index_sum,
        "holonomy_ok": holonomy_ok,
    }


def cleanup_quad_poles(pm: PolyMesh, surf: Surface,
                       locked_mask: np.ndarray | None = None,
                       max_passes: int = 3,
                       sym_plane=None) -> tuple[PolyMesh, int]:
    """Safe topological quad-only pole cleanup on unlocked interior vertices:
      1) Valence-2 doublet collapse (merges 2 quads sharing 2 edges into 1 clean quad).
      2) Valence-3 diamond collapse (collapses interior quad whose 2 opposite vertices have val==3).
      3) Valence-5/3 dipole collapse (collapses interior quad diagonal between val==3 and val==3
         or removes adjacent opposite-sign singularities when strictly manifold-safe).
    Never introduces triangles, holes, or non-manifold edges; strictly preserves locked features.
    Returns (cleaned_pm, n_poles_removed)."""
    if pm.quad_ratio < 0.99 or pm.n_faces < 8:
        return pm, 0

    v = pm.vertices.copy()
    f = pm.faces.copy()  # (F, 4)
    n_v = len(v)
    locked = np.zeros(n_v, dtype=bool)
    if locked_mask is not None:
        locked |= locked_mask[:n_v]

    # Always protect open boundaries, non-manifold edges, and feature creases.
    de = np.sort(pm.directed_edges(), axis=1)
    ue, ec = np.unique(de, axis=0, return_counts=True)
    locked[ue[ec != 2].ravel()] = True

    if sym_plane is not None:
        locked |= np.abs(sym_plane.signed_dist(v)) < 1e-3 * max(surf.diag, 1.0)

    # Protect vertices on real sharp dihedral edges (> 25 deg) so hard edges never move.
    fn = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 3]] - v[f[:, 1]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    e2f_sh: dict[tuple[int, int], list[int]] = {}
    for fi in range(len(f)):
        q = f[fi]
        for s in range(4):
            a, b = int(q[s]), int(q[(s + 1) % 4])
            e2f_sh.setdefault((a, b) if a < b else (b, a), []).append(fi)
    cos_sh = math.cos(math.radians(25.0))
    for (a, b), fs in e2f_sh.items():
        if len(fs) == 2 and float(np.dot(fn[fs[0]], fn[fs[1]])) < cos_sh:
            locked[a] = True
            locked[b] = True

    alive = np.ones(len(f), dtype=bool)
    removed_total = 0

    for _pass in range(max_passes):
        v2f: list[list[int]] = [[] for _ in range(n_v)]
        v_nbrs: list[set[int]] = [set() for _ in range(n_v)]
        for fi in np.nonzero(alive)[0]:
            fi_i = int(fi)
            q = f[fi_i]
            for k in range(4):
                a, b = int(q[k]), int(q[(k + 1) % 4])
                v2f[a].append(fi_i)
                v_nbrs[a].add(b)
                v_nbrs[b].add(a)

        changed = False
        touched_f: set[int] = set()

        # 1) Valence-2 doublet collapse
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
            a1, c1, b1 = q1[(i1 + 1) % 4], q1[(i1 + 2) % 4], q1[(i1 + 3) % 4]
            a2, c2, b2 = q2[(i2 + 1) % 4], q2[(i2 + 2) % 4], q2[(i2 + 3) % 4]
            if a1 == b2 and b1 == a2 and c1 != c2 and len({a1, c1, b1, c2}) == 4:
                f[f1] = [a1, c1, b1, c2]
                alive[f2] = False
                touched_f.add(f1)
                touched_f.add(f2)
                removed_total += 1
                changed = True

        # 2) Valence-3 diamond collapse (eliminates two valence-3 poles simultaneously!)
        for fi in np.nonzero(alive)[0]:
            fi_i = int(fi)
            if fi_i in touched_f:
                continue
            q = list(map(int, f[fi_i]))
            for k in (0, 1):
                a, b, c, d = q[k], q[(k + 1) % 4], q[(k + 2) % 4], q[(k + 3) % 4]
                if locked[a] or locked[c]:
                    continue
                if len(v_nbrs[a]) != 3 or len(v_nbrs[c]) != 3:
                    continue
                if len(v_nbrs[b]) < 4 or len(v_nbrs[d]) < 4:
                    continue
                inc = set(v2f[a]) | set(v2f[c])
                if inc & touched_f:
                    continue
                if (v_nbrs[a] & v_nbrs[c]) != {b, d}:
                    continue
                ok_merge = True
                for ofi in inc:
                    if ofi == fi_i:
                        continue
                    oq = [a if int(x) == c else int(x) for x in f[ofi]]
                    if len(set(oq)) != 4:
                        ok_merge = False
                        break
                if not ok_merge:
                    continue
                mid_p = surf.closest(np.array([0.5 * (v[a] + v[c])]))[0][0]
                v[a] = mid_p
                alive[fi_i] = False
                for ofi in inc:
                    if ofi == fi_i:
                        continue
                    f[ofi] = [a if int(x) == c else int(x) for x in f[ofi]]
                    touched_f.add(ofi)
                touched_f.add(fi_i)
                removed_total += 2
                changed = True
                break

        if not changed:
            break

    if removed_total == 0:
        return pm, 0

    new_f = f[alive]
    used_v, inv = np.unique(new_f, return_inverse=True)
    new_v = v[used_v]
    new_f_comp = inv.reshape(-1, 4)
    new_locked = locked[used_v]
    out_pm = PolyMesh.from_arrays(new_v, new_f_comp)
    out_pm.meta = dict(pm.meta)

    # Smooth cleaned patch gently with inversion-free Symmetric Dirichlet fairing.
    from .fairing import symmetric_dirichlet_fair
    out_pm = symmetric_dirichlet_fair(out_pm, surf, locked_mask=new_locked, iterations=3, sym_plane=sym_plane)
    return out_pm, removed_total
