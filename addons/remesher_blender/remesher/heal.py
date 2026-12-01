"""Closed-loop local self-healing: fix bad elements and refine only high-error pockets.

- Triangle meshes: conformal red-green (1-to-4 / 1-to-3 / 1-to-2) edge refinement.
- Quad meshes: pure-quad 3x3 pocket split + 4-quad transition collar (100% quads, zero
  T-junctions, zero cracks).
"""

from __future__ import annotations

import numpy as np

from .metrics import element_quality
from .polymesh import PolyMesh
from .relax import adjacency, boundary_vertices
from .surface import Surface


def face_errors(pm: PolyMesh, surf: Surface, include_reverse: bool = True,
                return_targets: bool = False):
    """Two-sided max surface deviation (normalized by bbox diag) per face.

    Forward error samples centroid + edge midpoints -> reference surface.
    Reverse error maps reference vertices (always including sharp protrusion tips like
    teeth, claws, horns, spines) -> closest remeshed face, catching shaved-off protrusions
    that forward-only error misses completely!
    """
    v = pm.vertices
    f = pm.faces
    nF = len(f)
    if nF == 0:
        return (np.zeros(0), {}) if return_targets else np.zeros(0)
    diag = max(surf.diag, 1e-30)
    quad = f[:, 3] >= 0
    sizes = np.where(quad, 4, 3)
    cent = np.where(quad[:, None], v[f].sum(1), v[f[:, :3]].sum(1)) / sizes[:, None]
    pts = [cent]
    for k in range(4):
        nxt = np.where(k + 1 < sizes, f[:, (k + 1) % 4], f[:, 0])
        m = k < sizes
        mid = cent.copy()
        mid[m] = 0.5 * (v[f[m, k]] + v[nxt[m]])
        pts.append(mid)
    stacked = np.vstack(pts)
    err = surf.closest(stacked)[3].reshape(5, nF).max(axis=0) / diag
    targets: dict[int, tuple[float, np.ndarray]] = {}

    if include_reverse and len(surf.v):
        import trimesh
        tris, src_poly = pm.triangulate(return_map=True)
        if len(tris):
            tm = trimesh.Trimesh(v, tris, process=False)
            cand_surf = Surface(tm, use_sharp=False,
                                samples=min(250_000, max(30_000, 4 * len(tris))))
            n_ref = len(surf.v)
            if n_ref <= 80_000:
                ref_pts = surf.v
            else:
                step = max(1, n_ref // 75_000)
                idx = np.arange(0, n_ref, step, dtype=np.int64)
                tips = surf.protrusion_tips()
                if len(tips):
                    idx = np.unique(np.concatenate([idx, tips]))
                ref_pts = surf.v[idx]
            _, hit_tri, _, d_rev = cand_surf.closest(ref_pts)
            d_norm = d_rev / diag
            hit_poly = src_poly[hit_tri]
            np.maximum.at(err, hit_poly, d_norm)
            if return_targets:
                # Track the single highest-deviation uncaptured original point per remeshed face
                # (used during local refinement to pull shaved-off tooth/claw tips back out!).
                order = np.argsort(d_norm)[::-1]
                for idx_i in order:
                    dn = float(d_norm[idx_i])
                    if dn < 1.5e-4:
                        break
                    pf = int(hit_poly[idx_i])
                    if pf not in targets:
                        targets[pf] = (dn, ref_pts[idx_i].copy())
    if return_targets:
        return err, targets
    return err


def _heal_bad_elements(pm: PolyMesh, surf: Surface, min_q: float = 0.15, iters: int = 4,
                       sym_plane=None) -> tuple[PolyMesh, int]:
    """Targeted tangential smoothing on vertices of poor-quality faces, monotonic acceptance."""
    pm = pm.copy()
    q0 = element_quality(pm)
    bad_f = np.nonzero(q0 < min_q)[0]
    if not len(bad_f):
        return pm, 0
    A = adjacency(pm)
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)
    bnd = boundary_vertices(pm)
    sharp, border, _ = surf.features()

    # Pin boundary vertices AND sharp crease/corner vertices (whose incident face normals
    # span >20 deg) so smoothing never rounds off hard-surface edges or corners.
    v = pm.vertices.copy()
    f = pm.faces
    quad = f[:, 3] >= 0
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if np.any(quad):
        fn[quad] += np.cross(v[f[quad, 2]] - v[f[quad, 0]], v[f[quad, 3]] - v[f[quad, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    cand_v = np.unique(f[bad_f][f[bad_f] >= 0])
    cand_v = cand_v[~bnd[cand_v]]
    if not len(cand_v):
        return pm, 0
    cand_set = set(cand_v.tolist())
    v2f: dict[int, list[int]] = {int(vi): [] for vi in cand_v}
    for fi in range(len(f)):
        k = 4 if f[fi, 3] >= 0 else 3
        for s in range(k):
            vi = int(f[fi, s])
            if vi in cand_set:
                v2f[vi].append(fi)
    cos_pin = float(np.cos(np.radians(20.0)))
    smooth_v = []
    for vi in cand_v:
        fis = v2f[int(vi)]
        if len(fis) >= 2:
            ns = fn[fis]
            if float((ns @ ns.T).min()) < cos_pin:
                continue
        smooth_v.append(int(vi))
    if not smooth_v:
        return pm, 0
    cand_v = np.asarray(smooth_v, dtype=np.int64)

    moved = 0
    for _ in range(iters):
        avg = (A @ v) / deg[:, None]
        proposals = v[cand_v] + 0.5 * (avg[cand_v] - v[cand_v])
        proposals = surf.closest(proposals)[0]
        if sym_plane is not None:
            on_seam = np.abs(sym_plane.signed_dist(v[cand_v])) < 1e-4 * surf.diag
            proposals[on_seam] = sym_plane.project(proposals[on_seam])
        for idx, vi in enumerate(cand_v):
            fis = v2f[int(vi)]
            if not fis:
                continue
            sub_before = PolyMesh(v, f[fis])
            q_before = float(element_quality(sub_before).min())
            old_p = v[vi].copy()
            v[vi] = proposals[idx]
            q_after = float(element_quality(PolyMesh(v, f[fis])).min())
            if q_after > q_before + 1e-4:
                moved += 1
            else:
                v[vi] = old_p
    pm.vertices = v
    return pm, moved


def _refine_tris(pm: PolyMesh, hot: np.ndarray, surf: Surface, sym_plane=None) -> PolyMesh:
    """Conformal red-green triangle refinement (1-to-4 / 1-to-3 / 1-to-2, zero T-junctions)."""
    v = pm.vertices
    f = pm.faces[:, :3]
    hot_edges: set[tuple[int, int]] = set()
    for fi in np.nonzero(hot)[0]:
        a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
        for u, w in ((a, b), (b, c), (c, a)):
            hot_edges.add((u, w) if u < w else (w, u))

    new_v = list(v)
    mid_of: dict[tuple[int, int], int] = {}
    for u, w in hot_edges:
        mid_of[(u, w)] = len(new_v)
        new_v.append(0.5 * (v[u] + v[w]))

    # Snap new midpoints onto reference surface (and sharp features / symmetry plane).
    if len(new_v) > len(v):
        nv = np.asarray(new_v[len(v):], dtype=np.float64)
        nv = surf.closest(nv)[0]
        sharp, border, _ = surf.features()
        if sharp.n:
            sp_pts, sp_d = sharp.project(nv)
            e_lens = np.array([np.linalg.norm(v[u] - v[w]) for u, w in hot_edges])
            snap = sp_d < 0.2 * e_lens
            nv[snap] = sp_pts[snap]
        if sym_plane is not None:
            on_sym = np.abs(sym_plane.signed_dist(nv)) < 1e-4 * surf.diag
            nv[on_sym] = sym_plane.project(nv[on_sym])
        new_v[len(v):] = nv.tolist()

    def mid(u, w):
        return mid_of.get((u, w) if u < w else (w, u), -1)

    out_f = []
    for fi in range(len(f)):
        a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
        m = [mid(a, b), mid(b, c), mid(c, a)]
        cnt = sum(x >= 0 for x in m)
        if cnt == 0:
            out_f.append([a, b, c])
        elif cnt == 3:
            mab, mbc, mca = m
            out_f += [[a, mab, mca], [mab, b, mbc], [mca, mbc, c], [mab, mbc, mca]]
        elif cnt == 1:
            k = next(i for i in range(3) if m[i] >= 0)
            verts = [a, b, c]
            x, y, z = verts[k], verts[(k + 1) % 3], verts[(k + 2) % 3]
            mxy = m[k]
            out_f += [[x, mxy, z], [mxy, y, z]]
        else:  # cnt == 2: rotate so the unmarked edge is (y, z)
            k = next(i for i in range(3) if m[i] < 0)
            verts = [a, b, c]
            y, z, x = verts[k], verts[(k + 1) % 3], verts[(k + 2) % 3]
            mzx, mxy = m[(k + 1) % 3], m[(k + 2) % 3]
            out_f.append([x, mxy, mzx])
            # Split remaining quad (mxy, y, z, mzx) along shorter diagonal.
            p = np.asarray(new_v)
            if np.linalg.norm(p[mxy] - p[z]) <= np.linalg.norm(p[y] - p[mzx]):
                out_f += [[mxy, y, z], [mxy, z, mzx]]
            else:
                out_f += [[mxy, y, mzx], [y, z, mzx]]

    out = PolyMesh.from_arrays(np.asarray(new_v, dtype=np.float64), np.asarray(out_f, dtype=np.int64))
    out.meta = dict(pm.meta)
    return out


def _refine_quads(pm: PolyMesh, hot: np.ndarray, surf: Surface, sym_plane=None,
                  max_fraction: float = 0.35,
                  hot_targets: dict[int, tuple[float, np.ndarray]] | None = None,
                  tip_thresh: float = 0.0) -> PolyMesh | None:
    """Pure-quad local refinement: 3x3 split inside hotspot patch H, 4-quad transition collar
    along single-edge neighbors. Keeps 100% pure quads, zero T-junctions, zero cracks, and
    pulls newly created interior vertices directly out to shaved-off protrusion tips."""
    if not pm.is_quad.all():
        return None
    v = pm.vertices
    f = pm.faces
    nF = len(f)

    # Edge -> incident faces.
    e2f: dict[tuple[int, int], list[int]] = {}
    for fi in range(nF):
        q = f[fi]
        for s in range(4):
            a, b = int(q[s]), int(q[(s + 1) % 4])
            e2f.setdefault((a, b) if a < b else (b, a), []).append(fi)

    # Only absorb exterior quads with >= 3 split edges into H (never cascades!).
    # Quads with 1, 2-opposite, or 2-adjacent split edges use exact pure-quad transition templates.
    in_h = hot.copy()
    while True:
        added = False
        for fi in np.nonzero(~in_h)[0]:
            q = f[fi]
            touch = 0
            for s in range(4):
                a, b = int(q[s]), int(q[(s + 1) % 4])
                nb = e2f.get((a, b) if a < b else (b, a), ())
                if any(in_h[nf] for nf in nb if nf != fi):
                    touch += 1
            if touch >= 3:
                in_h[fi] = True
                added = True
        if not added:
            break
        if in_h.mean() > max_fraction:
            return None

    # Trisect every edge of every face in H (oriented pair (a,b) -> (p1 at 1/3, p2 at 2/3)).
    new_v = list(v)
    edge_pts: dict[tuple[int, int], tuple[int, int]] = {}

    def trisect(a: int, b: int) -> tuple[int, int]:
        if (a, b) in edge_pts:
            return edge_pts[(a, b)]
        if (b, a) in edge_pts:
            p2, p1 = edge_pts[(b, a)]
            return p1, p2
        i1 = len(new_v)
        new_v.append((2.0 * v[a] + v[b]) / 3.0)
        i2 = len(new_v)
        new_v.append((v[a] + 2.0 * v[b]) / 3.0)
        edge_pts[(a, b)] = (i1, i2)
        return i1, i2

    out_f = []
    interior_pull: list[tuple[list[int], np.ndarray]] = []
    # 1) Split every quad in H into a 3x3 grid of 9 pure quads.
    for fi in np.nonzero(in_h)[0]:
        a, b, c, d = (int(x) for x in f[fi])
        ab1, ab2 = trisect(a, b)
        bc1, bc2 = trisect(b, c)
        dc1, dc2 = trisect(d, c)
        ad1, ad2 = trisect(a, d)
        # 4 interior points via bilinear interpolation.
        va, vb, vc, vd = v[a], v[b], v[c], v[d]
        grid = np.zeros((4, 4), dtype=np.int64)
        grid[0, :] = [a, ab1, ab2, b]
        grid[3, :] = [d, dc1, dc2, c]
        grid[1, 0], grid[2, 0] = ad1, ad2
        grid[1, 3], grid[2, 3] = bc1, bc2
        inner_ids = []
        for r in (1, 2):
            tv = r / 3.0
            for col in (1, 2):
                tu = col / 3.0
                p = ((1 - tu) * (1 - tv) * va + tu * (1 - tv) * vb
                     + tu * tv * vc + (1 - tu) * tv * vd)
                vid = len(new_v)
                grid[r, col] = vid
                inner_ids.append(vid)
                new_v.append(p)
        if hot_targets is not None:
            hit = hot_targets.get(int(fi))
            if hit is not None and hit[0] > tip_thresh:
                interior_pull.append((inner_ids, hit[1]))
        for r in range(3):
            for col in range(3):
                out_f.append([grid[r, col], grid[r, col + 1], grid[r + 1, col + 1], grid[r + 1, col]])

    # 2) Exterior faces: 0 split edges (unchanged), 1 (4-quad), 2 opposite (3-quad), 2 adjacent (5-quad).
    for fi in np.nonzero(~in_h)[0]:
        q = [int(x) for x in f[fi]]
        splits = [s for s in range(4) if (q[s], q[(s + 1) % 4]) in edge_pts or (q[(s + 1) % 4], q[s]) in edge_pts]
        if len(splits) == 0:
            out_f.append(q)
        elif len(splits) == 1:
            s0 = splits[0]
            a, b, c, d = q[s0], q[(s0 + 1) % 4], q[(s0 + 2) % 4], q[(s0 + 3) % 4]
            p1, p2 = trisect(a, b)
            va, vb, vc, vd = v[a], v[b], v[c], v[d]
            q1 = len(new_v)
            new_v.append(0.35 * va + 0.15 * vb + 0.15 * vc + 0.35 * vd)
            q2 = len(new_v)
            new_v.append(0.15 * va + 0.35 * vb + 0.35 * vc + 0.15 * vd)
            out_f += [[a, p1, q1, d], [p1, p2, q2, q1], [p2, b, c, q2], [d, q1, q2, c]]
        elif len(splits) == 2 and (splits[1] - splits[0]) == 2:
            # 2 opposite edges: 3 parallel quad strips.
            s0 = splits[0]
            a, b, c, d = q[s0], q[(s0 + 1) % 4], q[(s0 + 2) % 4], q[(s0 + 3) % 4]
            ab1, ab2 = trisect(a, b)
            dc1, dc2 = trisect(d, c)
            out_f += [[a, ab1, dc1, d], [ab1, ab2, dc2, dc1], [ab2, b, c, dc2]]
        elif len(splits) == 2:
            # 2 adjacent edges: rotate so split edges are (a, b) and (b, c); 5-quad L-corner template.
            s0 = splits[0] if (splits[1] == (splits[0] + 1) % 4) else splits[1]
            a, b, c, d = q[s0], q[(s0 + 1) % 4], q[(s0 + 2) % 4], q[(s0 + 3) % 4]
            ab1, ab2 = trisect(a, b)
            bc1, bc2 = trisect(b, c)
            va, vb, vc, vd = v[a], v[b], v[c], v[d]
            p = len(new_v)
            new_v.append(0.15 * va + 0.55 * vb + 0.15 * vc + 0.15 * vd)
            qv = len(new_v)
            new_v.append(0.25 * va + 0.20 * vb + 0.25 * vc + 0.30 * vd)
            out_f += [
                [ab2, b, bc1, p],
                [ab1, ab2, p, qv],
                [p, bc1, bc2, qv],
                [a, ab1, qv, d],
                [qv, bc2, c, d],
            ]
        else:
            return None

    # Project all newly inserted vertices onto reference surface (and sharp features / symmetry plane).
    v_arr = np.asarray(new_v, dtype=np.float64)
    n0 = len(v)
    if len(v_arr) > n0:
        nv = surf.closest(v_arr[n0:])[0]
        sharp, _, _ = surf.features()
        if sharp.n:
            sp_pts, sp_d = sharp.project(nv)
            med_e = float(np.median(np.linalg.norm(v[pm.edges()[:, 0]] - v[pm.edges()[:, 1]], axis=1)))
            snap = sp_d < 0.12 * med_e
            nv[snap] = sp_pts[snap]
        if sym_plane is not None:
            on_sym = np.abs(sym_plane.signed_dist(nv)) < 1e-4 * surf.diag
            nv[on_sym] = sym_plane.project(nv[on_sym])
        v_arr[n0:] = nv
        # Bidirectional protrusion recovery: pull the closest new interior vertex directly out to
        # any shaved-off original tip (tooth/claw/horn) and bias its 3 sibling interior vertices
        # onto the protrusion walls so the silhouette recovers cleanly without spikes.
        if interior_pull:
            mid_queries = []
            mid_vids = []
            for inner_ids, tpt in interior_pull:
                pts_i = v_arr[inner_ids]
                k_best = int(np.argmin(np.linalg.norm(pts_i - tpt, axis=1)))
                best_vid = inner_ids[k_best]
                v_arr[best_vid] = tpt
                for j, vid in enumerate(inner_ids):
                    if j != k_best:
                        mid_vids.append(vid)
                        mid_queries.append(0.55 * v_arr[vid] + 0.45 * tpt)
            if mid_queries:
                pulled = surf.closest(np.asarray(mid_queries, dtype=np.float64))[0]
                if sym_plane is not None:
                    on_seam = np.abs(sym_plane.signed_dist(pulled)) < 1e-4 * surf.diag
                    pulled[on_seam] = sym_plane.project(pulled[on_seam])
                v_arr[mid_vids] = pulled

    out = PolyMesh.from_arrays(v_arr, np.asarray(out_f, dtype=np.int64))
    out.meta = dict(pm.meta)
    return out


def heal_mesh(pm: PolyMesh, surf: Surface, tolerance: float, sym_plane=None,
              allow_refine: bool = True, density_strength: float = 2.5,
              max_refine_passes: int = 1) -> tuple[PolyMesh, dict]:
    """Closed-loop self-healing: fix bad elements and locally refine error pockets & shaved protrusions."""
    info = {"quality_healed_verts": 0, "refined_faces": 0, "faces_before": pm.n_faces}
    if pm.n_faces == 0:
        return pm, info

    pm, moved = _heal_bad_elements(pm, surf, sym_plane=sym_plane)
    info["quality_healed_verts"] = moved

    if allow_refine:
        q_before = float(element_quality(pm).mean())
        for rpass in range(max_refine_passes):
            err, targets = face_errors(pm, surf, include_reverse=True, return_targets=True)
            hot = err > (2.5 * tolerance)
            density_driven = False
            if rpass == 0 and surf.has_density and density_strength > 1.05:
                v, f = pm.vertices, pm.faces
                quad = f[:, 3] >= 0
                sizes = np.where(quad, 4, 3)
                cent = np.where(quad[:, None], v[f].sum(1), v[f[:, :3]].sum(1)) / sizes[:, None]
                dw = surf.density_at(cent)
                dense_hot = dw > 0.45
                if dense_hot.any() and float(dense_hot.mean()) <= 0.45:
                    hot = hot | dense_hot
                    density_driven = True
            frac = float(hot.mean())
            max_frac = 0.48 if density_driven else 0.25
            if not (0 < frac <= max_frac):
                break
            refined = None
            if pm.quad_ratio == 1.0:
                refined = _refine_quads(pm, hot, surf, sym_plane=sym_plane,
                                        max_fraction=min(0.45, max_frac + 0.12),
                                        hot_targets=targets, tip_thresh=3.5 * tolerance)
            elif pm.quad_ratio == 0.0:
                refined = _refine_tris(pm, hot, surf, sym_plane=sym_plane)
            if refined is None or refined.n_faces <= pm.n_faces:
                break
            q_after = float(element_quality(refined).mean())
            if not density_driven and q_after < q_before - 0.04:
                break
            err_after = face_errors(refined, surf, include_reverse=True)
            improved = (
                density_driven
                or err_after.mean() < err.mean() * 0.98
                or np.percentile(err_after, 95) < np.percentile(err, 95) * 0.95
            )
            if improved:
                info["refined_faces"] += int(hot.sum())
                pm = refined
                q_before = q_after
            else:
                break
    info["faces_after"] = pm.n_faces
    return pm, info
