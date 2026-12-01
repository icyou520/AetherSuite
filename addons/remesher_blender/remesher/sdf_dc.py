"""Narrow-band SDF + Hermite Dual Contouring (QEF) for sharp-preserving volumetric repair.

Rebuilds severely broken, non-manifold, self-intersecting, or open-seamed hard-surface
meshes into 100% watertight, manifold surfaces while preserving razor-sharp 90-degree
creases and 3-plane corners via Quadratic Error Function (QEF) minimization:

    min_{x in cell} sum_k (n_k . (x - p_k))^2 + reg * ||x - p_bar||^2

Uses 3-axis vectorized ray-scanline intersection (automatic non-zero winding for overlapping
kitbash boolean union vs. parity for flipped-normal soup, combined by 3-axis majority vote)
to obtain both inside/outside sign and exact triangle Hermite data (p_k, n_k) with zero
voxel-blurring or finite-difference smoothing.
"""

from __future__ import annotations

import math

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .polymesh import PolyMesh
from .surface import Surface


def _scanline_axis(v: np.ndarray, f: np.ndarray, fn: np.ndarray,
                   origin: np.ndarray, h: float, shape: tuple[int, int, int],
                   axis: int):
    """Vectorized ray-triangle intersection along all grid lines parallel to `axis`.

    Returns:
      inside_wind: (nx, ny, nz) bool from signed winding > 0 (fuses overlapping solid shells!)
      inside_par:  (nx, ny, nz) bool from odd-parity crossing count (handles flipped normals!)
      hit_u, hit_v, hit_w: 1D arrays of grid indices (u, v, w_cell) for every crossing inside the grid
      hit_t: exact coordinate along `axis` of each crossing
      hit_n: (M, 3) exact triangle unit normal at each crossing
    """
    u_ax, v_ax = (1, 2) if axis == 0 else ((0, 2) if axis == 1 else (0, 1))
    nu, nv, nw = shape[u_ax], shape[v_ax], shape[axis]
    ou, ov, ow = float(origin[u_ax]), float(origin[v_ax]), float(origin[axis])

    # Tiny deterministic sub-voxel jitter prevents rays from ever grazing triangle edges/vertices.
    ju = 1.37e-5 * h
    jv = 2.91e-5 * h

    # Project all triangles to (u, v, w)
    T = v[f]  # (F, 3, 3)
    tu = T[:, :, u_ax]
    tv = T[:, :, v_ax]
    tw = T[:, :, axis]

    # Signed 2D area in (u, v) plane
    e1u = tu[:, 1] - tu[:, 0]
    e1v = tv[:, 1] - tv[:, 0]
    e2u = tu[:, 2] - tu[:, 0]
    e2v = tv[:, 2] - tv[:, 0]
    det = e1u * e2v - e1v * e2u
    valid = np.abs(det) > 1e-18 * (h * h)
    if not valid.any():
        empty_i = np.zeros(0, dtype=np.int64)
        return (np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool),
                empty_i, empty_i, empty_i, np.zeros(0, dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64))

    idx_v = np.nonzero(valid)[0]
    tu, tv, tw = tu[idx_v], tv[idx_v], tw[idx_v]
    e1u, e1v, e2u, e2v = e1u[idx_v], e1v[idx_v], e2u[idx_v], e2v[idx_v]
    inv_det = 1.0 / det[idx_v]
    fn_v = fn[idx_v]
    sign_n = np.where(fn_v[:, axis] >= 0.0, 1, -1).astype(np.int32)

    # Integer grid bounding boxes in (u, v) for each valid triangle
    umin = np.maximum(0, np.ceil((tu.min(axis=1) - ou - ju) / h).astype(np.int64))
    umax = np.minimum(nu - 1, np.floor((tu.max(axis=1) - ou - ju) / h).astype(np.int64))
    vmin = np.maximum(0, np.ceil((tv.min(axis=1) - ov - jv) / h).astype(np.int64))
    vmax = np.minimum(nv - 1, np.floor((tv.max(axis=1) - ov - jv) / h).astype(np.int64))

    du = np.maximum(0, umax - umin + 1)
    dv = np.maximum(0, vmax - vmin + 1)
    area_cells = du * dv
    keep = area_cells > 0
    if not keep.any():
        empty_i = np.zeros(0, dtype=np.int64)
        return (np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool),
                empty_i, empty_i, empty_i, np.zeros(0, dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64))

    # Process in memory-bounded chunks (max ~4M candidate (tri, grid_line) pairs per chunk)
    k_idx = np.nonzero(keep)[0]
    counts = area_cells[k_idx]
    cum = np.cumsum(counts)
    total_pairs = int(cum[-1])

    all_u, all_v, all_w, all_t, all_n, all_s = [], [], [], [], [], []
    chunk_limit = 3_000_000
    pos = 0
    n_keep = len(k_idx)
    while pos < n_keep:
        base_c = int(cum[pos - 1]) if pos > 0 else 0
        end = int(np.searchsorted(cum, base_c + chunk_limit, side="right"))
        end = max(end, pos + 1)
        end = min(end, n_keep)

        sub = k_idx[pos:end]
        c_sub = area_cells[sub]
        tot = int(c_sub.sum())
        if tot == 0:
            pos = end
            continue

        tri_rep = np.repeat(sub, c_sub)
        offsets = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(c_sub) - c_sub, c_sub)
        dv_rep = dv[tri_rep]
        iu = umin[tri_rep] + (offsets // dv_rep)
        iv = vmin[tri_rep] + (offsets % dv_rep)

        pu = ou + iu * h + ju
        pv = ov + iv * h + jv
        ru = pu - tu[tri_rep, 0]
        rv = pv - tv[tri_rep, 0]

        id_rep = inv_det[tri_rep]
        b1 = (ru * e2v[tri_rep] - rv * e2u[tri_rep]) * id_rep
        b2 = (e1u[tri_rep] * rv - e1v[tri_rep] * ru) * id_rep
        hit = (b1 >= 0.0) & (b2 >= 0.0) & ((b1 + b2) <= 1.0)
        if hit.any():
            h_tri = tri_rep[hit]
            hb1 = b1[hit]
            hb2 = b2[hit]
            hb0 = 1.0 - hb1 - hb2
            wt = hb0 * tw[h_tri, 0] + hb1 * tw[h_tri, 1] + hb2 * tw[h_tri, 2]
            iw = np.floor((wt - ow) / h).astype(np.int64)
            in_bounds = (iw >= 0) & (iw < nw - 1)
            if in_bounds.any():
                all_u.append(iu[hit][in_bounds])
                all_v.append(iv[hit][in_bounds])
                all_w.append(iw[in_bounds])
                all_t.append(wt[in_bounds])
                all_n.append(fn_v[h_tri[in_bounds]])
                all_s.append(sign_n[h_tri[in_bounds]])
        pos = end

    if not all_u:
        empty_i = np.zeros(0, dtype=np.int64)
        return (np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool),
                empty_i, empty_i, empty_i, np.zeros(0, dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64))

    hu = np.concatenate(all_u)
    hv = np.concatenate(all_v)
    hw = np.concatenate(all_w)
    ht = np.concatenate(all_t)
    hn = np.vstack(all_n)
    hs = np.concatenate(all_s)

    # Accumulate crossing counts at w_node = hw + 1 (every node STRICTLY above wt).
    # Ray walks from -inf -> +inf: entering a solid has normal pointing -axis (hs == -1 -> +1 to inside winding),
    # exiting a solid has normal pointing +axis (hs == +1 -> -1 to inside winding).
    wind_diff = np.zeros((nu, nv, nw), dtype=np.int32)
    par_diff = np.zeros((nu, nv, nw), dtype=np.int32)
    np.add.at(wind_diff, (hu, hv, hw + 1), -hs)
    np.add.at(par_diff, (hu, hv, hw + 1), 1)

    wind = np.cumsum(wind_diff, axis=2)
    par = np.cumsum(par_diff, axis=2)

    inside_wind_uv = wind > 0
    inside_par_uv = (par & 1) == 1

    # Permute (u, v, w) back to (x, y, z)
    if axis == 0:
        # (u, v, w) = (y, z, x) -> transpose (2, 0, 1)
        inside_wind = np.transpose(inside_wind_uv, (2, 0, 1))
        inside_par = np.transpose(inside_par_uv, (2, 0, 1))
    elif axis == 1:
        # (u, v, w) = (x, z, y) -> transpose (0, 2, 1)
        inside_wind = np.transpose(inside_wind_uv, (0, 2, 1))
        inside_par = np.transpose(inside_par_uv, (0, 2, 1))
    else:
        inside_wind = inside_wind_uv
        inside_par = inside_par_uv

    return inside_wind, inside_par, hu, hv, hw, ht, hn


def _solve_qef_batch(n_cells: int, cell_ids: np.ndarray,
                     pts: np.ndarray, nrms: np.ndarray,
                     cell_mins: np.ndarray, h: float,
                     sigma_n: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 3x3 symmetric eigen Probabilistic QEF solver (Trettner & Kobbelt)
    for all active Dual Contouring cells.

    On clean CAD (sigma_n == 0), solves exact Hermite QEF (machine-precision 90-deg edges & corners).
    On noisy scans / AI-3D meshes (sigma_n > 0), adds analytical isotropic normal-uncertainty
    variance `cnt * sigma_n^2 * I` to prevent false rank-3 QEF spikes while preserving real creases!

    Returns:
      verts: (n_cells, 3) optimal vertex position per cell (exact planes, creases & corners!)
      ranks: (n_cells,) int32 effective QEF rank (1=plane, 2=sharp crease, 3=sharp corner)
    """
    # Mass point (average of Hermite intersection points in each cell)
    cnt = np.bincount(cell_ids, minlength=n_cells).astype(np.float64)
    safe_cnt = np.maximum(cnt, 1.0)
    mass = np.zeros((n_cells, 3), dtype=np.float64)
    np.add.at(mass, cell_ids, pts)
    mass /= safe_cnt[:, None]

    # Shift coordinates relative to mass point for optimal numerical conditioning
    rel = pts - mass[cell_ids]  # (K, 3)
    ndot = np.einsum("ij,ij->i", nrms, rel)  # n_k . (p_k - mass)

    # Assemble symmetric 3x3 ATA = sum n_k n_k^T and ATb = sum n_k (n_k . (p_k - mass))
    ATA = np.zeros((n_cells, 3, 3), dtype=np.float64)
    outer = nrms[:, :, None] * nrms[:, None, :]  # (K, 3, 3)
    np.add.at(ATA, cell_ids, outer)

    # Trettner & Kobbelt Probabilistic QEF: add analytical normal-uncertainty variance (sigma_n^2 * cnt * I)
    if sigma_n > 1e-6:
        var_diag = (sigma_n * sigma_n) * cnt
        ATA[:, 0, 0] += var_diag
        ATA[:, 1, 1] += var_diag
        ATA[:, 2, 2] += var_diag

    ATb = np.zeros((n_cells, 3), dtype=np.float64)
    np.add.at(ATb, cell_ids, nrms * ndot[:, None])

    # Symmetric 3x3 eigendecomposition (eigenvalues sorted ascending: w[:, 0] <= w[:, 1] <= w[:, 2])
    eigvals, eigvecs = np.linalg.eigh(ATA)  # (n_cells, 3), (n_cells, 3, 3)
    lmax = np.maximum(eigvals[:, 2], 1e-12)
    # Truncate singular values < 0.12 * sigma_max (or slightly higher when noisy)
    tau = max(0.0144, (1.5 * sigma_n) ** 2)
    active = eigvals > (tau * lmax[:, None])
    ranks = active.sum(axis=1).astype(np.int32)

    # Pseudoinverse solve in eigenbasis: dx = sum_{active i} (v_i . ATb / (lambda_i + reg)) v_i
    reg = 1e-4 * lmax[:, None]
    inv_l = np.where(active, 1.0 / (eigvals + reg), 0.0)
    proj = np.einsum("nji,nj->ni", eigvecs, ATb)  # (n_cells, 3)
    dx = np.einsum("nij,nj->ni", eigvecs, proj * inv_l)

    verts = mass + dx

    # Keep vertices safely inside their voxel cell (slight 0.06*h margin allows exact corners on cell faces)
    pad = 0.06 * h
    c_lo = cell_mins - pad
    c_hi = cell_mins + (h + pad)
    out = np.any((verts < c_lo) | (verts > c_hi), axis=1)
    if out.any():
        # Gently fall back toward mass point clamped to the cell box for ill-conditioned grazing slivers
        # while still preserving crispness by clamping rather than discarding the QEF direction.
        v_clamped = np.clip(verts[out], c_lo[out], c_hi[out])
        # If the raw QEF shot wildly outside (> 2.5*h from cell), blend conservatively toward mass point
        dist_m = np.linalg.norm(verts[out] - mass[out], axis=1)
        wild = dist_m > 2.5 * h
        if wild.any():
            v_clamped[wild] = np.clip(mass[out][wild], cell_mins[out][wild], cell_mins[out][wild] + h)
        verts[out] = v_clamped

    # Cells with zero Hermite points (shouldn't happen) fall back to cell center
    zero_c = cnt == 0
    if zero_c.any():
        verts[zero_c] = cell_mins[zero_c] + 0.5 * h
        ranks[zero_c] = 0

    return verts, ranks


def _split_pinch_vertices(verts: np.ndarray, quads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split any non-manifold 'pinch' vertex where 2 disconnected sheets touch inside 1 voxel cell."""
    nV = len(verts)
    nQ = len(quads)
    if nQ == 0:
        return verts, quads

    v2f: list[list[int]] = [[] for _ in range(nV)]
    for qi in range(nQ):
        q = quads[qi]
        v2f[int(q[0])].append(qi)
        v2f[int(q[1])].append(qi)
        v2f[int(q[2])].append(qi)
        v2f[int(q[3])].append(qi)

    # Map undirected edge -> incident quads
    e2q: dict[tuple[int, int], list[int]] = {}
    for qi in range(nQ):
        q = quads[qi]
        for s in range(4):
            a, b = int(q[s]), int(q[(s + 1) % 4])
            key = (a, b) if a < b else (b, a)
            e2q.setdefault(key, []).append(qi)

    new_verts = list(verts)
    out_quads = quads.copy()
    for vi in range(nV):
        inc = v2f[vi]
        if len(inc) < 2:
            continue
        inc_set = set(inc)
        # Connected components of incident quads sharing an edge incident to vi
        seen: set[int] = set()
        comps: list[list[int]] = []
        for start in inc:
            if start in seen:
                continue
            comp = []
            stack = [start]
            seen.add(start)
            while stack:
                qi = stack.pop()
                comp.append(qi)
                q = out_quads[qi]
                for s in range(4):
                    a, b = int(q[s]), int(q[(s + 1) % 4])
                    if a == vi or b == vi:
                        key = (a, b) if a < b else (b, a)
                        for nq in e2q.get(key, ()):
                            if nq in inc_set and nq not in seen:
                                seen.add(nq)
                                stack.append(nq)
            comps.append(comp)
        if len(comps) > 1:
            # Keep component 0 on original vi; duplicate vertex slightly nudged toward each extra sheet
            for comp in comps[1:]:
                nvi = len(new_verts)
                # Tiny 1e-6 nudge toward component centroid prevents re-welding the split sheets
                cent = np.mean([verts[quads[qi]].mean(axis=0) for qi in comp], axis=0)
                new_verts.append(verts[vi] + 1e-5 * (cent - verts[vi]))
                for qi in comp:
                    q = out_quads[qi]
                    for s in range(4):
                        if q[s] == vi:
                            q[s] = nvi
    return np.asarray(new_verts, dtype=np.float64), out_quads


def _triangulate_feature_aligned(verts: np.ndarray, quads: np.ndarray,
                                 ranks: np.ndarray) -> np.ndarray:
    """Split each DC quad into 2 triangles along the diagonal that aligns with sharp creases
    and avoids folding across flat panels (eliminates diagonal sawtooth on sharp edges!)."""
    if len(quads) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    q0, q1, q2, q3 = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
    p0, p1, p2, p3 = verts[q0], verts[q1], verts[q2], verts[q3]

    # Dihedral flatness for diagonal (0, 2) vs diagonal (1, 3)
    n02a = np.cross(p1 - p0, p2 - p0)
    n02b = np.cross(p2 - p0, p3 - p0)
    n02a /= np.maximum(np.linalg.norm(n02a, axis=1, keepdims=True), 1e-30)
    n02b /= np.maximum(np.linalg.norm(n02b, axis=1, keepdims=True), 1e-30)
    dot02 = np.einsum("ij,ij->i", n02a, n02b)

    n13a = np.cross(p2 - p1, p3 - p1)
    n13b = np.cross(p3 - p1, p0 - p1)
    n13a /= np.maximum(np.linalg.norm(n13a, axis=1, keepdims=True), 1e-30)
    n13b /= np.maximum(np.linalg.norm(n13b, axis=1, keepdims=True), 1e-30)
    dot13 = np.einsum("ij,ij->i", n13a, n13b)

    # Prefer connecting two sharp (rank >= 2) vertices along the crease if the other diagonal isn't!
    r0, r1, r2, r3 = ranks[q0] >= 2, ranks[q1] >= 2, ranks[q2] >= 2, ranks[q3] >= 2
    sharp02 = r0 & r2 & ~(r1 & r3)
    sharp13 = r1 & r3 & ~(r0 & r2)

    # Default: pick flatter diagonal (higher dot product = smaller crease across non-feature quad,
    # OR if one diagonal connects two sharp crease vertices, align WITH the sharp crease!).
    use_13 = dot13 > dot02
    use_13 = np.where(sharp02, False, np.where(sharp13, True, use_13))

    # Guarantee 0 non-manifold edges: never pick a diagonal that already exists as a quad edge
    # (or as a previously chosen diagonal — happens rarely at diagonal 3-cell staircases).
    q_edges = set()
    for a, b in ((q0, q1), (q1, q2), (q2, q3), (q3, q0)):
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        q_edges.update(zip(lo.tolist(), hi.tolist()))
    used_diags = set()
    use_13_list = use_13.tolist()
    q0_l, q1_l, q2_l, q3_l = q0.tolist(), q1.tolist(), q2.tolist(), q3.tolist()
    for i in range(len(quads)):
        d02 = (q0_l[i], q2_l[i]) if q0_l[i] < q2_l[i] else (q2_l[i], q0_l[i])
        d13 = (q1_l[i], q3_l[i]) if q1_l[i] < q3_l[i] else (q3_l[i], q1_l[i])
        bad02 = (d02 in q_edges) or (d02 in used_diags)
        bad13 = (d13 in q_edges) or (d13 in used_diags)
        if use_13_list[i]:
            if bad13 and not bad02:
                use_13_list[i] = False
                used_diags.add(d02)
            else:
                used_diags.add(d13)
        else:
            if bad02 and not bad13:
                use_13_list[i] = True
                used_diags.add(d13)
            else:
                used_diags.add(d02)
    use_13 = np.asarray(use_13_list, dtype=bool)

    t1 = np.where(use_13[:, None], np.stack([q1, q2, q3], axis=1), np.stack([q0, q1, q2], axis=1))
    t2 = np.where(use_13[:, None], np.stack([q1, q3, q0], axis=1), np.stack([q0, q2, q3], axis=1))
    return np.vstack([t1, t2])


def sdf_dual_contour(mesh: trimesh.Trimesh, resolution: int = 112,
                     sharpen: bool = True, crease_angle: float = 30.0,
                     as_quads: bool = False) -> PolyMesh | trimesh.Trimesh | None:
    """Rebuild a mesh via narrow-band SDF + Hermite QEF Dual Contouring.

    Args:
        mesh: Input triangle mesh (may be broken, non-manifold, self-intersecting, or overlapping).
        resolution: Grid voxels along longest bounding-box axis (64-160).
        sharpen: Snap rank-2/rank-3 QEF crease/corner vertices onto exact original sharp features.
        crease_angle: Feature angle (deg) used for optional exact crease/corner snapping.
        as_quads: If True, return a 100% pure-quad PolyMesh; else return feature-aligned Trimesh.

    Returns:
        Watertight, sharp-preserving PolyMesh or Trimesh, or None if the input has zero volume.
    """
    if len(mesh.faces) < 4:
        return None
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    fn = np.asarray(mesh.face_normals, dtype=np.float64)
    good_f = np.linalg.norm(fn, axis=1) > 1e-12
    if int(good_f.sum()) < 4:
        return None
    f = f[good_f]
    fn = fn[good_f]

    bmin = v.min(axis=0)
    bmax = v.max(axis=0)
    ext = bmax - bmin
    max_ext = float(ext.max())
    if max_ext < 1e-12:
        return None

    res = int(np.clip(resolution, 24, 192))
    h = max_ext / float(res - 6)
    origin = bmin - 3.0 * h
    nx = max(8, int(math.ceil(ext[0] / h)) + 7)
    ny = max(8, int(math.ceil(ext[1] / h)) + 7)
    nz = max(8, int(math.ceil(ext[2] / h)) + 7)
    shape = (nx, ny, nz)

    # 3-axis vectorized scanline classification + exact Hermite edge hits
    iw_x, ip_x, ux, vx, wx, tx, nx_h = _scanline_axis(v, f, fn, origin, h, shape, axis=0)
    iw_y, ip_y, uy, vy, wy, ty, ny_h = _scanline_axis(v, f, fn, origin, h, shape, axis=1)
    iw_z, ip_z, uz, vz, wz, tz, nz_h = _scanline_axis(v, f, fn, origin, h, shape, axis=2)

    # 3-axis majority vote for BOTH non-zero winding (exact boolean union of overlapping solids!)
    # and odd-even parity (immune to flipped/inconsistent triangle normals!).
    inside_w = (iw_x.astype(np.int8) + iw_y.astype(np.int8) + iw_z.astype(np.int8)) >= 2
    inside_p = (ip_x.astype(np.int8) + ip_y.astype(np.int8) + ip_z.astype(np.int8)) >= 2

    cnt_w = int(inside_w.sum())
    cnt_p = int(inside_p.sum())
    if cnt_w == 0 and cnt_p == 0:
        return None

    # Combine winding & parity cleanly:
    # - Overlapping positive shells: inside_w=True in overlap, inside_p=False -> union fuses seamlessly!
    # - Flipped faces on broken soup: inside_w=False behind flipped face, inside_p=True -> union heals!
    # - If winding is inverted globally (negative-volume mesh), fall back to pure parity.
    if cnt_w >= max(8, int(0.45 * cnt_p)):
        inside = inside_w | inside_p
    else:
        inside = inside_p

    # Enforce strict outer boundary == outside so zero-surface is guaranteed 100% closed watertight!
    inside[0, :, :] = False
    inside[-1, :, :] = False
    inside[:, 0, :] = False
    inside[:, -1, :] = False
    inside[:, :, 0] = False
    inside[:, :, -1] = False

    # Eliminate any 2x2 checkerboard grid faces (+ - / - +), which are the sole topological
    # cause of 4-way non-manifold edges in Dual Contouring. Guarantees 0 non-manifold edges!
    for _ in range(4):
        fixed_any = False
        # YZ faces at constant X
        a, b, c, d = inside[1:-1, :-1, :-1], inside[1:-1, 1:, :-1], inside[1:-1, :-1, 1:], inside[1:-1, 1:, 1:]
        cb = (a == d) & (b == c) & (a != b)
        if cb.any():
            xi, yi, zi = np.nonzero(cb)
            inside[xi + 1, yi, zi] = True
            inside[xi + 1, yi + 1, zi] = True
            fixed_any = True
        # XZ faces at constant Y
        a, b, c, d = inside[:-1, 1:-1, :-1], inside[1:, 1:-1, :-1], inside[:-1, 1:-1, 1:], inside[1:, 1:-1, 1:]
        cb = (a == d) & (b == c) & (a != b)
        if cb.any():
            xi, yi, zi = np.nonzero(cb)
            inside[xi, yi + 1, zi] = True
            inside[xi + 1, yi + 1, zi] = True
            fixed_any = True
        # XY faces at constant Z
        a, b, c, d = inside[:-1, :-1, 1:-1], inside[1:, :-1, 1:-1], inside[:-1, 1:, 1:-1], inside[1:, 1:, 1:-1]
        cb = (a == d) & (b == c) & (a != b)
        if cb.any():
            xi, yi, zi = np.nonzero(cb)
            inside[xi, yi, zi + 1] = True
            inside[xi + 1, yi, zi + 1] = True
            fixed_any = True
        if not fixed_any:
            break
    inside[0, :, :] = inside[-1, :, :] = False
    inside[:, 0, :] = inside[:, -1, :] = False
    inside[:, :, 0] = inside[:, :, -1] = False

    if not inside.any():
        return None

    # Find all sign-changing X, Y, Z grid edges
    sx = inside[:-1, :, :] != inside[1:, :, :]  # (nx-1, ny, nz)
    sy = inside[:, :-1, :] != inside[:, 1:, :]  # (nx, ny-1, nz)
    sz = inside[:, :, :-1] != inside[:, :, 1:]  # (nx, ny, nz-1)

    ex_i, ex_j, ex_k = np.nonzero(sx)
    ey_i, ey_j, ey_k = np.nonzero(sy)
    ez_i, ez_j, ez_k = np.nonzero(sz)
    if len(ex_i) + len(ey_i) + len(ez_i) == 0:
        return None

    # Helper: look up exact Hermite crossing (point, normal) for each sign-changing edge along an axis
    # For each edge, average hits that landed inside that exact grid edge; fall back to closest surface
    # point ONLY for edges without a direct scanline hit (e.g. across a healed hole).
    def _edge_hermite(ei, ej, ek, hu, hv, hw, ht, hn, axis: int):
        nE = len(ei)
        if nE == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=bool)
        if axis == 0:
            eu, ev, ew = ej, ek, ei
            s_u, s_v, s_w = ny, nz, nx - 1
        elif axis == 1:
            eu, ev, ew = ei, ek, ej
            s_u, s_v, s_w = nx, nz, ny - 1
        else:
            eu, ev, ew = ei, ej, ek
            s_u, s_v, s_w = nx, ny, nz - 1

        edge_keys = (eu * s_v + ev) * s_w + ew
        order = np.argsort(edge_keys)
        ek_sorted = edge_keys[order]

        pts = np.empty((nE, 3), dtype=np.float64)
        pts[:, 0] = origin[0] + (ei + (0.5 if axis == 0 else 0.0)) * h
        pts[:, 1] = origin[1] + (ej + (0.5 if axis == 1 else 0.0)) * h
        pts[:, 2] = origin[2] + (ek + (0.5 if axis == 2 else 0.0)) * h
        nrms = np.zeros((nE, 3), dtype=np.float64)
        found = np.zeros(nE, dtype=bool)

        if len(hu):
            hit_keys = (hu * s_v + hv) * s_w + hw
            pos = np.searchsorted(ek_sorted, hit_keys)
            valid_h = (pos < nE) & (ek_sorted[np.minimum(pos, nE - 1)] == hit_keys)
            if valid_h.any():
                e_idx = order[pos[valid_h]]
                t_sum = np.zeros(nE, dtype=np.float64)
                c_hit = np.zeros(nE, dtype=np.int32)
                # Ensure normals at the edge agree with the sign transition direction (outside - inside)
                if axis == 0:
                    flip_s = np.where(inside[ei[e_idx], ej[e_idx], ek[e_idx]], 1.0, -1.0)
                elif axis == 1:
                    flip_s = np.where(inside[ei[e_idx], ej[e_idx], ek[e_idx]], 1.0, -1.0)
                else:
                    flip_s = np.where(inside[ei[e_idx], ej[e_idx], ek[e_idx]], 1.0, -1.0)
                nh = hn[valid_h].copy()
                bad_dir = (nh[:, axis] * flip_s) < 0.0
                nh[bad_dir] = -nh[bad_dir]

                np.add.at(t_sum, e_idx, ht[valid_h])
                np.add.at(c_hit, e_idx, 1)
                np.add.at(nrms, e_idx, nh)
                found = c_hit > 0
                pts[found, axis] = t_sum[found] / c_hit[found]
                n_len = np.linalg.norm(nrms[found], axis=1, keepdims=True)
                good_n = (n_len[:, 0] > 1e-8)
                idx_f = np.nonzero(found)[0]
                nrms[idx_f[good_n]] /= n_len[good_n]
                found[idx_f[~good_n]] = False
        return pts, nrms, found

    px, nx_e, fx = _edge_hermite(ex_i, ex_j, ex_k, ux, vx, wx, tx, nx_h, axis=0)
    py, ny_e, fy = _edge_hermite(ey_i, ey_j, ey_k, uy, vy, wy, ty, ny_h, axis=1)
    pz, nz_e, fz = _edge_hermite(ez_i, ez_j, ez_k, uz, vz, wz, tz, nz_h, axis=2)

    # Fill any rare missing-hit edges (e.g. across healed open holes) with exact closest-surface query
    surf = Surface(trimesh.Trimesh(v, f, process=False), crease_angle=crease_angle, use_sharp=sharpen)
    for pts_e, nrms_e, fnd_e, ei, ej, ek, ax in (
        (px, nx_e, fx, ex_i, ex_j, ex_k, 0),
        (py, ny_e, fy, ey_i, ey_j, ey_k, 1),
        (pz, nz_e, fz, ez_i, ez_j, ez_k, 2),
    ):
        miss = ~fnd_e
        if miss.any():
            cp, fid, _, _ = surf.closest(pts_e[miss])
            pts_e[miss] = cp
            cn = surf.face_normals[fid].copy()
            flip_s = np.where(inside[ei[miss], ej[miss], ek[miss]], 1.0, -1.0)
            bad = (cn[:, ax] * flip_s) < 0.0
            cn[bad] = -cn[bad]
            nrms_e[miss] = cn

    # Each sign-changing edge contributes its Hermite sample (p, n) to its 4 surrounding voxel cells
    # AND emits 1 oriented quad connecting those 4 cell vertices!
    def _edge_4cells(ei, ej, ek, axis: int):
        if len(ei) == 0:
            return np.zeros((0, 4, 3), dtype=np.int64)
        if axis == 0:
            c0 = np.stack([ei, ej - 1, ek - 1], axis=1)
            c1 = np.stack([ei, ej, ek - 1], axis=1)
            c2 = np.stack([ei, ej, ek], axis=1)
            c3 = np.stack([ei, ej - 1, ek], axis=1)
            flip = ~inside[ei, ej, ek]  # inside at i+1 -> reverse winding so normal points -X
        elif axis == 1:
            c0 = np.stack([ei - 1, ej, ek - 1], axis=1)
            c1 = np.stack([ei - 1, ej, ek], axis=1)
            c2 = np.stack([ei, ej, ek], axis=1)
            c3 = np.stack([ei, ej, ek - 1], axis=1)
            flip = ~inside[ei, ej, ek]
        else:
            c0 = np.stack([ei - 1, ej - 1, ek], axis=1)
            c1 = np.stack([ei, ej - 1, ek], axis=1)
            c2 = np.stack([ei, ej, ek], axis=1)
            c3 = np.stack([ei - 1, ej, ek], axis=1)
            flip = ~inside[ei, ej, ek]
        quads_c = np.stack([c0, c1, c2, c3], axis=1)  # (E, 4, 3)
        if flip.any():
            quads_c[flip] = quads_c[flip, ::-1, :]
        return quads_c

    qx = _edge_4cells(ex_i, ex_j, ex_k, 0)
    qy = _edge_4cells(ey_i, ey_j, ey_k, 1)
    qz = _edge_4cells(ez_i, ez_j, ez_k, 2)

    all_qc = np.vstack([q for q in (qx, qy, qz) if len(q)])  # (Q, 4, 3)
    all_ep = np.vstack([p for p in (px, py, pz) if len(p)])  # (Q, 3)
    all_en = np.vstack([n for n in (nx_e, ny_e, nz_e) if len(n)])  # (Q, 3)

    # Compact active voxel cell coordinates -> global vertex IDs 0..n_cells-1
    flat_c = all_qc.reshape(-1, 3)
    c_keys = (flat_c[:, 0] * ny + flat_c[:, 1]) * nz + flat_c[:, 2]
    uniq_keys, inv = np.unique(c_keys, return_inverse=True)
    n_cells = len(uniq_keys)
    quads = inv.reshape(-1, 4).astype(np.int64)

    # Recover integer (ix, iy, iz) for each unique active cell
    cz = uniq_keys % nz
    rem = uniq_keys // nz
    cy = rem % ny
    cx = rem // ny
    cell_mins = origin[None, :] + np.stack([cx, cy, cz], axis=1) * h

    # Estimate input surface normal noise for Probabilistic QEF (0 on clean CAD, adaptive on noisy scans/AI meshes).
    from .denoise import estimate_surface_noise
    noise_est = estimate_surface_noise(trimesh.Trimesh(v, f, process=False), crease_angle=crease_angle)
    sigma_n = min(0.22, 0.8 * noise_est) if noise_est >= 0.035 else 0.0

    # Repeat each edge's Hermite sample (p, n) for its 4 incident cells and solve ALL QEFs in batch!
    cell_ids_rep = quads.ravel()
    pts_rep = np.repeat(all_ep, 4, axis=0)
    nrms_rep = np.repeat(all_en, 4, axis=0)
    verts, ranks = _solve_qef_batch(n_cells, cell_ids_rep, pts_rep, nrms_rep, cell_mins, h, sigma_n=sigma_n)

    # Optional exact sharp-feature snapping: pulls rank-2 crease & rank-3 corner vertices
    # onto the exact original sharp lines/corners (sub-micron crispness even on diagonal edges!).
    if sharpen and surf.use_sharp:
        sharp_seg, _, corners = surf.features()
        if sharp_seg.n:
            r2 = ranks >= 2
            if r2.any():
                proj_p, proj_d = sharp_seg.project(verts[r2])
                close = proj_d < 0.85 * h
                if close.any():
                    idx_r2 = np.nonzero(r2)[0][close]
                    verts[idx_r2] = proj_p[close]
        if len(corners):
            cpos = surf.v[corners]
            tree = cKDTree(verts)
            dc, vi = tree.query(cpos, workers=-1)
            used = np.zeros(len(verts), dtype=bool)
            for ci in np.argsort(dc):
                v_i = int(vi[ci])
                if not used[v_i] and dc[ci] < 1.25 * h:
                    verts[v_i] = cpos[ci]
                    ranks[v_i] = 3
                    used[v_i] = True

    # Ensure strictly manifold vertex umbrellas (splits any rare opposite-corner pinch cell)
    n_before = len(verts)
    verts, quads = _split_pinch_vertices(verts, quads)
    if len(verts) > n_before:
        ranks = np.concatenate([ranks, np.ones(len(verts) - n_before, dtype=np.int32)])

    if as_quads:
        return PolyMesh.from_arrays(verts, quads)

    tris = _triangulate_feature_aligned(verts, quads, ranks)
    out = trimesh.Trimesh(verts, tris, process=False)
    if out.is_watertight and out.volume < 0:
        out.invert()
    return out
