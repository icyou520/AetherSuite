"""Fast closest-point queries, feature-line snapping, and density field sampling."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _filter_true_sharp_edges_geo(mesh: trimesh.Trimesh, crease_angle: float,
                                 hard_angle_deg: float = 52.0) -> np.ndarray:
    """Distinguish true isolated sharp creases from discretized multi-segment smooth bevels/fillets
    using pure reference geometry (works on raw STL/OBJ/PLY without Blender shading normals).

    Merges coplanar triangles (< 5 deg) into logical facets, then checks each inter-facet edge
    with dihedral angle in [crease_angle, hard_angle_deg): if either adjacent facet is a narrow
    bevel strip whose opposite parallel boundary also bends in the same convex/concave direction
    by a comparable moderate angle, the edge is a smooth bevel rib (excluded); otherwise it is
    a genuine sharp crease (kept). Edges >= hard_angle_deg (e.g. 90 deg CAD corners) are kept.
    """
    if not len(mesh.face_adjacency):
        return np.zeros((0, 2), dtype=np.int64)
    from collections import defaultdict
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    fa = mesh.face_adjacency
    fae = mesh.face_adjacency_edges
    ang_deg = np.degrees(mesh.face_adjacency_angles)
    nF = len(mesh.faces)

    # 1) Merge near-coplanar triangles (< 5 deg) into logical polygons/strips.
    flat = ang_deg < 5.0
    if flat.any():
        gf = fa[flat]
        A = sp.coo_matrix(
            (np.ones(2 * len(gf)),
             (np.concatenate([gf[:, 0], gf[:, 1]]), np.concatenate([gf[:, 1], gf[:, 0]]))),
            shape=(nF, nF),
        )
        n_patches, f_patch = connected_components(A, directed=False)
    else:
        n_patches = nF
        f_patch = np.arange(nF, dtype=np.int64)

    # 2) Aggregate inter-patch edges: angle, convexity sign, and mean edge direction.
    v = np.asarray(mesh.vertices, dtype=np.float64)
    fn = np.asarray(mesh.face_normals, dtype=np.float64)
    fc = np.asarray(mesh.triangles_center, dtype=np.float64)

    pair_data: dict[tuple[int, int], list[tuple[int, float, float, np.ndarray]]] = defaultdict(list)
    non_flat_idx = np.nonzero(~flat)[0]
    for idx in non_flat_idx:
        f0, f1 = int(fa[idx, 0]), int(fa[idx, 1])
        p0, p1 = int(f_patch[f0]), int(f_patch[f1])
        if p0 == p1:
            continue
        key = (p0, p1) if p0 < p1 else (p1, p0)
        a_v, b_v = int(fae[idx, 0]), int(fae[idx, 1])
        ed = v[b_v] - v[a_v]
        el = float(np.linalg.norm(ed))
        if el < 1e-12:
            continue
        # Convexity sign: +1 if convex (faces bend away from shared outward normal), -1 if concave.
        # Vector from f0 centroid to f1 centroid dotted with n0 is negative for convex edges!
        sgn = -1.0 if float(np.dot(fc[f1] - fc[f0], fn[f0])) >= 0.0 else 1.0
        pair_data[key].append((idx, float(ang_deg[idx]), sgn, ed / el))

    # Summarize each inter-patch boundary and build patch -> incident boundaries map.
    pair_info: dict[tuple[int, int], tuple[float, float, np.ndarray, list[int]]] = {}
    patch_nbrs: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for key, items in pair_data.items():
        idxs = [x[0] for x in items]
        mean_ang = float(np.mean([x[1] for x in items]))
        mean_sgn = 1.0 if sum(x[2] for x in items) >= 0.0 else -1.0
        # Align edge directions with first segment before averaging.
        d0 = items[0][3]
        d_acc = np.zeros(3, dtype=np.float64)
        for _, _, _, d in items:
            d_acc += d if float(np.dot(d, d0)) >= 0.0 else -d
        dl = float(np.linalg.norm(d_acc))
        d_dir = d_acc / dl if dl > 1e-12 else d0
        pair_info[key] = (mean_ang, mean_sgn, d_dir, idxs)
        patch_nbrs[key[0]].append(key)
        patch_nbrs[key[1]].append(key)

    # 3) Classify each inter-patch boundary as true crease vs smooth bevel rib.
    keep_idx: list[int] = []
    for key, (theta, sgn, d_dir, idxs) in pair_info.items():
        if theta < crease_angle:
            continue
        if theta >= hard_angle_deg:
            keep_idx.extend(idxs)
            continue
        # Moderate angle in [crease_angle, hard_angle_deg): check if part of a multi-segment bevel ladder!
        is_bevel_rib = False
        for pid in key:
            for okey in patch_nbrs[pid]:
                if okey == key:
                    continue
                o_ang, o_sgn, o_dir, _ = pair_info[okey]
                if o_sgn != sgn:
                    continue
                if o_ang >= max(10.0, 0.35 * theta) and o_ang <= 2.2 * theta:
                    if abs(float(np.dot(d_dir, o_dir))) >= 0.72:
                        is_bevel_rib = True
                        break
            if is_bevel_rib:
                break
        if not is_bevel_rib:
            keep_idx.extend(idxs)

    if not keep_idx:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(fae[keep_idx], dtype=np.int64)


def mesh_vertex_normals(pm) -> np.ndarray:
    """Fast area-weighted unit vertex normals for a PolyMesh (quads + tris)."""
    v = pm.vertices
    f = pm.faces
    nV = len(v)
    vn = np.zeros((nV, 3), dtype=np.float64)
    if len(f) == 0 or nV == 0:
        return vn
    quad = f[:, 3] >= 0
    if quad.any():
        fq = f[quad]
        qn = np.cross(v[fq[:, 2]] - v[fq[:, 0]], v[fq[:, 3]] - v[fq[:, 1]])
        for k in range(4):
            np.add.at(vn, fq[:, k], qn)
    if (~quad).any():
        ft = f[~quad, :3]
        tn = np.cross(v[ft[:, 1]] - v[ft[:, 0]], v[ft[:, 2]] - v[ft[:, 0]])
        for k in range(3):
            np.add.at(vn, ft[:, k], tn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(ln > 1e-20, vn / np.maximum(ln, 1e-20), np.array([[0.0, 0.0, 1.0]]))
    return vn


def closest_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray):
    """Vectorized closest point on triangles (Ericson). Returns (points, barycentrics)."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    n = len(p)
    bary = np.zeros((n, 3))
    done = np.zeros(n, dtype=bool)

    def assign(mask, w):
        nonlocal done
        m = mask & ~done
        bary[m] = w[m] if w.ndim == 2 else w
        done |= m

    one = np.ones(n)
    zero = np.zeros(n)
    assign((d1 <= 0) & (d2 <= 0), np.stack([one, zero, zero], 1))
    assign((d3 >= 0) & (d4 <= d3), np.stack([zero, one, zero], 1))
    assign((d6 >= 0) & (d5 <= d6), np.stack([zero, zero, one], 1))

    vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        v_ab = np.nan_to_num(d1 / (d1 - d3))
        assign((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack([1 - v_ab, v_ab, zero], 1))
        vb = d5 * d2 - d1 * d6
        w_ac = np.nan_to_num(d2 / (d2 - d6))
        assign((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack([1 - w_ac, zero, w_ac], 1))
        va = d3 * d6 - d5 * d4
        w_bc = np.nan_to_num((d4 - d3) / ((d4 - d3) + (d5 - d6)))
        assign((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), np.stack([zero, 1 - w_bc, w_bc], 1))
        denom = va + vb + vc
        denom = np.where(np.abs(denom) < 1e-300, 1e-300, denom)
        v = vb / denom
        w = vc / denom
        assign(np.ones(n, dtype=bool), np.stack([1 - v - w, v, w], 1))
    pts = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:3] * c
    return pts, bary


class Surface:
    """Reference surface for projection, feature snapping, and optional painted density maps."""

    def __init__(self, mesh: trimesh.Trimesh, crease_angle: float = 35.0, samples: int | None = None,
                 k: int = 6, use_sharp: bool = True,
                 extra_feature_segs: np.ndarray | None = None,
                 density_pts: np.ndarray | None = None,
                 density_vals: np.ndarray | None = None,
                 shading_sharp_segs: np.ndarray | None = None,
                 smooth_override_segs: np.ndarray | None = None,
                 has_shading_info: bool = False):
        self.mesh = mesh
        self.use_sharp = use_sharp
        self.v = np.asarray(mesh.vertices, dtype=np.float64)
        self.f = np.asarray(mesh.faces, dtype=np.int64)
        self.k = k
        self.diag = float(np.linalg.norm(self.v.max(0) - self.v.min(0))) if len(self.v) else 0.0
        nf = len(self.f)
        if samples is None:
            samples = int(min(max(4 * nf, 200_000), 3_000_000))
        rng = np.random.default_rng(1)
        areas = mesh.area_faces
        prob = areas / max(areas.sum(), 1e-300)
        extra = rng.choice(nf, size=max(samples - nf, 0), p=prob) if nf else np.zeros(0, int)
        fid = np.concatenate([np.arange(nf), extra])
        r1 = np.sqrt(rng.random(len(fid)))
        r2 = rng.random(len(fid))
        w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
        w[:nf] = 1.0 / 3.0
        tri = self.v[self.f[fid]]
        pts = np.einsum("nk,nkc->nc", w, tri)
        self.sample_face = fid
        self._sample_pts = pts
        self.tree = cKDTree(pts)
        self._tree6d = None
        self._scale6d = 0.0
        self.face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
        self._vnormals = None
        self.crease_angle = crease_angle
        self._features = None
        self._feature_edge_indices = None
        self.extra_feature_segs = (
            np.asarray(extra_feature_segs, dtype=np.float64).reshape(-1, 2, 3)
            if extra_feature_segs is not None and len(extra_feature_segs)
            else None
        )
        if density_pts is not None and density_vals is not None and len(density_pts):
            self._density_tree = cKDTree(np.asarray(density_pts, dtype=np.float64))
            self._density_vals = np.clip(np.asarray(density_vals, dtype=np.float64), 0.0, 1.0)
        else:
            self._density_tree = None
            self._density_vals = None
        self._auto_detail_vals = None
        self._auto_detail_tree = None
        self._protrusion_tips = None
        self._extra_segset = (
            _SegmentSet.from_pairs(self.extra_feature_segs)
            if self.extra_feature_segs is not None and len(self.extra_feature_segs)
            else None
        )
        self.has_shading_info = bool(has_shading_info)
        self.shading_sharp_segs = (
            np.asarray(shading_sharp_segs, dtype=np.float64).reshape(-1, 2, 3)
            if shading_sharp_segs is not None and len(shading_sharp_segs)
            else None
        )
        self.smooth_override_segs = (
            np.asarray(smooth_override_segs, dtype=np.float64).reshape(-1, 2, 3)
            if smooth_override_segs is not None and len(smooth_override_segs)
            else None
        )
        self._smooth_override_segset = (
            _SegmentSet.from_pairs(self.smooth_override_segs)
            if self.smooth_override_segs is not None and len(self.smooth_override_segs)
            else None
        )
        self._visual_crease_segset = None

    @property
    def has_density(self) -> bool:
        return self._density_tree is not None

    @property
    def extra_segset(self):
        return self._extra_segset

    @property
    def smooth_override_segset(self):
        return self._smooth_override_segset

    def density_at(self, p: np.ndarray) -> np.ndarray:
        """Return painted density weights in [0, 1] at query positions (0 = default)."""
        if self._density_tree is None:
            return np.zeros(len(p), dtype=np.float64)
        _, idx = self._density_tree.query(np.asarray(p, dtype=np.float64), workers=-1)
        return self._density_vals[idx]

    def auto_detail_density(self) -> np.ndarray:
        """Multi-scale intrinsic curvature & cavity prominence in [0, 1] per reference vertex.
        Automatically concentrates quad density onto anatomical/fine detail (faces, eyes,
        mouths, fingers, teeth, claws) while leaving broad flat regions lean."""
        if self._auto_detail_vals is not None:
            return self._auto_detail_vals
        import scipy.sparse as sp
        n = len(self.v)
        if n < 12 or not len(self.f):
            self._auto_detail_vals = np.zeros(n, dtype=np.float64)
            return self._auto_detail_vals
        e = np.vstack([self.f[:, [0, 1]], self.f[:, [1, 2]], self.f[:, [2, 0]]])
        rows = np.concatenate([e[:, 0], e[:, 1]])
        cols = np.concatenate([e[:, 1], e[:, 0]])
        A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
        A.data[:] = 1.0
        deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
        inv_deg = sp.diags(1.0 / deg)
        P = inv_deg @ A  # row-stochastic 1-ring averaging operator

        # Mean local edge length per vertex for scale-invariant curvature.
        e_len = np.linalg.norm(self.v[e[:, 0]] - self.v[e[:, 1]], axis=1)
        s_len = np.bincount(e.ravel(), weights=np.repeat(e_len, 2), minlength=n)
        c_len = np.maximum(np.bincount(e.ravel(), minlength=n), 1)
        h_v = np.maximum(s_len / c_len, 1e-12 * max(self.diag, 1.0))

        # Multi-scale curvature: fine (2-ring) + anatomical macro (8-ring) discrete mean curvature.
        # Works identically on coarse 1k meshes AND dense 90k alpha-wrapped sculpts!
        v2 = P @ (P @ self.v)
        v8 = v2
        for _ in range(6):
            v8 = P @ v8
        c_fine = np.linalg.norm(v2 - self.v, axis=1) / h_v
        c_macro = np.linalg.norm(v8 - self.v, axis=1) / (h_v * 3.0)
        curv = 0.40 * c_fine + 0.60 * c_macro

        # Skip auto-detail on noisy raw scans where fine-scale noise overwhelms macro anatomy.
        if float(np.median(c_fine)) > 1.8 * max(float(np.median(c_macro)), 1e-9):
            self._auto_detail_vals = np.zeros(n, dtype=np.float64)
            return self._auto_detail_vals

        # Smooth 6 passes so density transitions are silky-smooth across whole anatomical regions.
        for _ in range(6):
            curv = P @ curv

        lo = float(np.percentile(curv, 35))
        hi = float(np.percentile(curv, 95))
        if hi - lo < 1e-9:
            self._auto_detail_vals = np.zeros(n, dtype=np.float64)
        else:
            norm = np.clip((curv - lo) / (hi - lo), 0.0, 1.0)
            self._auto_detail_vals = norm
        self._auto_detail_tree = cKDTree(self.v)
        return self._auto_detail_vals

    def effective_density_at(self, p: np.ndarray, auto_detail: bool = True,
                             guide_radius: float = 0.0) -> np.ndarray:
        """Combined density weight in [0, 1]: painted VGroup + Flow Guide proximity + auto detail."""
        p = np.asarray(p, dtype=np.float64)
        out = self.density_at(p)
        if auto_detail and len(self.v) >= 12:
            vals = self.auto_detail_density()
            if self._auto_detail_tree is not None:
                _, idx = self._auto_detail_tree.query(p, workers=-1)
                # Blend auto detail gently (artist paint always dominates if painted).
                auto_w = 0.65 * vals[idx]
                out = np.maximum(out, auto_w)
        if self._extra_segset is not None and self._extra_segset.n and guide_radius > 0:
            _, gd = self._extra_segset.project(p)
            guide_w = np.clip(1.0 - gd / max(guide_radius, 1e-12), 0.0, 1.0) * 0.85
            out = np.maximum(out, guide_w)
        return out

    def protrusion_tips(self) -> np.ndarray:
        """Detect sharp convex anatomical tips (teeth, claws, horns, spines) as vertex indices.
        Uses positive Gaussian angle deficit + 2-ring outward prominence + local maximum filter
        so single-vertex scan noise is ignored while true sharp tips are pinned during remeshing."""
        if self._protrusion_tips is not None:
            return self._protrusion_tips
        import scipy.sparse as sp
        n = len(self.v)
        if n < 12 or len(self.f) < 12:
            self._protrusion_tips = np.zeros(0, dtype=np.int64)
            return self._protrusion_tips

        f = self.f
        v = self.v
        # 1) Discrete Gaussian angle deficit K_v = 2*pi - sum(incident triangle angles).
        ang_sum = np.zeros(n, dtype=np.float64)
        for k in range(3):
            i0 = f[:, k]
            i1 = f[:, (k + 1) % 3]
            i2 = f[:, (k + 2) % 3]
            u = v[i1] - v[i0]
            w = v[i2] - v[i0]
            un = np.maximum(np.linalg.norm(u, axis=1), 1e-30)
            wn = np.maximum(np.linalg.norm(w, axis=1), 1e-30)
            cos_a = np.clip(np.einsum("ij,ij->i", u, w) / (un * wn), -1.0, 1.0)
            np.add.at(ang_sum, i0, np.arccos(cos_a))
        K = 2.0 * np.pi - ang_sum

        # Exclude boundary vertices (open edges have artificially large angle deficit).
        e_all = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        ue, ecnt = np.unique(e_all, axis=0, return_counts=True)
        bnd = np.zeros(n, dtype=bool)
        bnd[ue[ecnt == 1].ravel()] = True

        # 2) Multi-ring outward prominence along vertex normal (rejects flat creases & micro-noise).
        rows = np.concatenate([ue[:, 0], ue[:, 1]])
        cols = np.concatenate([ue[:, 1], ue[:, 0]])
        A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
        A.data[:] = 1.0
        deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
        P = sp.diags(1.0 / deg) @ A
        elen = np.linalg.norm(v[ue[:, 0]] - v[ue[:, 1]], axis=1)
        s_len = np.bincount(ue.ravel(), weights=np.repeat(elen, 2), minlength=n)
        c_len = np.maximum(np.bincount(ue.ravel(), minlength=n), 1)
        h_v = np.maximum(s_len / c_len, 1e-12 * max(self.diag, 1.0))

        v1 = P @ v
        v2 = P @ v1
        vn = self.vertex_normals
        prom1 = np.einsum("ij,ij->i", v - v1, vn) / h_v
        prom2 = np.einsum("ij,ij->i", v - v2, vn) / (2.0 * h_v)

        cand = (~bnd) & (K > 0.70) & (prom1 > 0.18) & (prom2 > 0.22)
        if not cand.any():
            self._protrusion_tips = np.zeros(0, dtype=np.int64)
            return self._protrusion_tips

        # 3) Local maximum of prominence*K in 1-ring so each tooth/claw gets 1 clean apex pin.
        score = np.where(cand, K * prom2, -1.0)
        cand_ids = np.nonzero(cand)[0]
        tips = []
        indptr, indices = A.indptr, A.indices
        for vi in cand_ids:
            nbrs = indices[indptr[vi]:indptr[vi + 1]]
            if len(nbrs) and score[vi] >= score[nbrs].max() - 1e-12:
                tips.append(int(vi))
        self._protrusion_tips = np.asarray(tips, dtype=np.int64)
        return self._protrusion_tips

    @property
    def vertex_normals(self):
        if self._vnormals is None:
            self._vnormals = np.asarray(self.mesh.vertex_normals, dtype=np.float64)
        return self._vnormals

    def closest(self, p: np.ndarray, chunk: int = 150_000):
        """Returns (points, face_ids, barycentrics, distances)."""
        p = np.asarray(p, dtype=np.float64)
        n = len(p)
        out_p = np.empty((n, 3))
        out_f = np.empty(n, dtype=np.int64)
        out_b = np.empty((n, 3))
        out_d = np.empty(n)
        k = self.k
        for s in range(0, n, chunk):
            q = p[s:s + chunk]
            _, idx = self.tree.query(q, k=k, workers=-1)
            idx = idx.reshape(len(q), k)
            cand = self.sample_face[idx]
            m = len(q)
            qq = np.repeat(q, k, axis=0)
            cf = cand.ravel()
            tri = self.v[self.f[cf]]
            cp, bc = closest_on_triangles(qq, tri[:, 0], tri[:, 1], tri[:, 2])
            d = np.linalg.norm(cp - qq, axis=1).reshape(m, k)
            best = np.argmin(d, axis=1)
            rows = np.arange(m) * k + best
            out_p[s:s + m] = cp[rows]
            out_f[s:s + m] = cf[rows]
            out_b[s:s + m] = bc[rows]
            out_d[s:s + m] = d[np.arange(m), best]
        return out_p, out_f, out_b, out_d

    def closest_oriented(self, points: np.ndarray, normals: np.ndarray,
                         normal_weight: float = 0.015,
                         min_dot: float = 0.15,
                         batch: int = 100_000):
        """6D Position+Normal closest-point projection (Lévy & Bonneel):
        embeds samples as (x, y, z, s*nx, s*ny, s*nz) where s = normal_weight * diag.
        Prevents thin-wall snap-through and back-face bleeding on mugs/brackets/ribs
        while never teleporting vertices near 90-deg creases!"""
        points = np.asarray(points, dtype=np.float64)
        normals = np.asarray(normals, dtype=np.float64)
        n = len(points)
        if n == 0 or len(self.f) == 0:
            return self.closest(points, batch=batch)
        s6 = max(normal_weight * self.diag, 1e-9)
        if self._tree6d is None or abs(self._scale6d - s6) > 1e-12:
            sn = self.face_normals[self.sample_face]
            pts6 = np.hstack([self._sample_pts, s6 * sn])
            self._tree6d = cKDTree(pts6)
            self._scale6d = s6

        out_p = np.empty((n, 3))
        out_f = np.empty(n, dtype=np.int64)
        out_b = np.empty((n, 3))
        out_d = np.empty(n)
        k = min(max(self.k, 10), len(self.sample_face))
        q6_all = np.hstack([points, s6 * normals])
        for st in range(0, n, batch):
            q = points[st:st + batch]
            qn = normals[st:st + batch]
            q6 = q6_all[st:st + batch]
            _, idx = self._tree6d.query(q6, k=k, workers=-1)
            if k == 1:
                idx = idx[:, None]
            cand = self.sample_face[idx]
            m = len(q)
            qq = np.repeat(q, k, axis=0)
            cf = cand.ravel()
            tri = self.v[self.f[cf]]
            cp, bc = closest_on_triangles(qq, tri[:, 0], tri[:, 1], tri[:, 2])
            d3 = np.linalg.norm(cp - qq, axis=1).reshape(m, k)
            # Pick the closest front-facing triangle (dot >= min_dot) to prevent thin-wall snap-through.
            fn_c = self.face_normals[cf].reshape(m, k, 3)
            dots = np.einsum("mki,mi->mk", fn_c, qn)
            cost = np.where(dots >= min_dot, d3, d3 + 0.08 * self.diag)
            best = np.argmin(cost, axis=1)
            rows = np.arange(m) * k + best
            out_p[st:st + m] = cp[rows]
            out_f[st:st + m] = cf[rows]
            out_b[st:st + m] = bc[rows]
            out_d[st:st + m] = d3[np.arange(m), best]
        return out_p, out_f, out_b, out_d

    def smooth_normals_at(self, faces: np.ndarray, bary: np.ndarray) -> np.ndarray:
        vn = self.vertex_normals[self.f[faces]]
        n = np.einsum("nk,nkc->nc", bary, vn)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)

    # ---------------------------------------------------------------- features
    def feature_edge_indices(self) -> np.ndarray:
        """Vertex-index pairs (E, 2) of all sharp + artist-constrained edges on self.mesh."""
        if self._feature_edge_indices is None:
            self.features()
        return self._feature_edge_indices

    def features(self):
        """(sharp_segments, boundary_segments, corners) of the reference."""
        if self._features is not None:
            return self._features
        m = self.mesh
        segs_list = []
        if self.use_sharp and len(m.face_adjacency):
            ang = m.face_adjacency_angles
            segs_ang = self._long_chains(m.face_adjacency_edges[ang > np.radians(self.crease_angle)])
            if len(segs_ang):
                segs_list.append(segs_ang)

        # Match explicit Blender Sharp/Crease/Seam/Material/Guide segments onto mesh edges.
        extra_segset = None
        if self.extra_feature_segs is not None and len(self.extra_feature_segs):
            extra_segset = _SegmentSet.from_pairs(self.extra_feature_segs)
            if len(m.face_adjacency_edges):
                ue = m.face_adjacency_edges
                va, vb = self.v[ue[:, 0]], self.v[ue[:, 1]]
                mid = 0.5 * (va + vb)
                _, da = extra_segset.project(va)
                _, db = extra_segset.project(vb)
                _, dm = extra_segset.project(mid)
                tol = max(1.5e-3 * self.diag, 1e-6)
                hit = (da < tol) & (db < tol) & (dm < tol)
                if hit.any():
                    segs_list.append(ue[hit])

        if segs_list:
            segs_sharp = np.unique(np.sort(np.vstack(segs_list), axis=1), axis=0)
        else:
            segs_sharp = np.zeros((0, 2), dtype=np.int64)

        # Artist FORCE SMOOTH override: strictly strip any sharp edge lying on a smooth-labeled edge.
        if self._smooth_override_segset is not None and self._smooth_override_segset.n and len(segs_sharp):
            va, vb = self.v[segs_sharp[:, 0]], self.v[segs_sharp[:, 1]]
            mid = 0.5 * (va + vb)
            _, da = self._smooth_override_segset.project(va)
            _, db = self._smooth_override_segset.project(vb)
            _, dm = self._smooth_override_segset.project(mid)
            tol = max(2.0e-3 * self.diag, 1e-6)
            sm_hit = (da < tol) & (db < tol) & (dm < tol)
            segs_sharp = segs_sharp[~sm_hit]

        e = np.sort(m.edges, axis=1)
        uniq, counts = np.unique(e, axis=0, return_counts=True)
        segs_bnd = uniq[counts == 1]
        allseg = np.vstack([segs_sharp, segs_bnd]) if (len(segs_sharp) or len(segs_bnd)) else np.zeros((0, 2), dtype=np.int64)
        corners = np.zeros(0, dtype=np.int64)
        if len(allseg):
            deg = np.bincount(allseg.ravel(), minlength=len(self.v))
            corners = np.nonzero((deg == 1) | (deg >= 3))[0]
            corners = np.union1d(corners, self._bent_vertices(allseg, deg))

        # Include raw extra segments in the projection SegmentSet too (survives alpha-wrap rebuilds).
        if extra_segset is not None:
            raw_a = self.v[segs_sharp[:, 0]] if len(segs_sharp) else np.zeros((0, 3))
            raw_b = self.v[segs_sharp[:, 1]] if len(segs_sharp) else np.zeros((0, 3))
            comb = np.stack([
                np.vstack([raw_a, extra_segset.a]),
                np.vstack([raw_b, extra_segset.b]),
            ], axis=1)
            sharp_set = _SegmentSet.from_pairs(comb)
        else:
            sharp_set = _SegmentSet(self.v, segs_sharp)

        self._feature_edge_indices = segs_sharp
        self._features = (sharp_set, _SegmentSet(self.v, segs_bnd), corners)
        return self._features

    def visual_crease_segset(self):
        """Return a _SegmentSet of TRUE visual sharp/crease edges (excluding smooth multi-segment bevels!).

        Priority:
          1. If source shading info came from Blender (corner_normals discontinuities + explicit
             Mark Sharp / Edge Crease), respect it EXACTLY: smooth-shaded meshes with zero normal
             splits return an empty set so smooth rounded bevels NEVER get artificial creases.
          2. Otherwise (raw STL/OBJ/PLY without shading info), run geometric bevel-ladder analysis
             on the reference mesh: multi-segment bevel strips (20°-52° parallel same-sign steps)
             are excluded while isolated sharp creases and >= 52° rims are preserved.
        """
        if self._visual_crease_segset is not None:
            return self._visual_crease_segset
        if self.has_shading_info:
            if self.shading_sharp_segs is not None and len(self.shading_sharp_segs):
                self._visual_crease_segset = _SegmentSet.from_pairs(self.shading_sharp_segs)
            else:
                self._visual_crease_segset = _SegmentSet(self.v, np.zeros((0, 2), dtype=np.int64))
            return self._visual_crease_segset

        # Pure-geometry automatic bevel-ladder vs isolated-crease classifier on self.mesh.
        m = self.mesh
        true_edges = _filter_true_sharp_edges_geo(m, self.crease_angle)
        if len(true_edges):
            true_edges = self._long_chains(true_edges)
        if self._smooth_override_segset is not None and self._smooth_override_segset.n and len(true_edges):
            va, vb = self.v[true_edges[:, 0]], self.v[true_edges[:, 1]]
            mid = 0.5 * (va + vb)
            _, da = self._smooth_override_segset.project(va)
            _, db = self._smooth_override_segset.project(vb)
            _, dm = self._smooth_override_segset.project(mid)
            tol = max(2.0e-3 * self.diag, 1e-6)
            true_edges = true_edges[~((da < tol) & (db < tol) & (dm < tol))]
        if self._extra_segset is not None and self._extra_segset.n:
            raw_a = self.v[true_edges[:, 0]] if len(true_edges) else np.zeros((0, 3))
            raw_b = self.v[true_edges[:, 1]] if len(true_edges) else np.zeros((0, 3))
            comb = np.stack([
                np.vstack([raw_a, self._extra_segset.a]),
                np.vstack([raw_b, self._extra_segset.b]),
            ], axis=1)
            self._visual_crease_segset = _SegmentSet.from_pairs(comb)
        else:
            self._visual_crease_segset = _SegmentSet(self.v, true_edges)
        return self._visual_crease_segset

    def _long_chains(self, segs: np.ndarray, min_frac: float = 0.012) -> np.ndarray:
        """Drop crease fragments shorter than min_frac of the diagonal unless they form a closed loop
        (preserving small circular bolt holes and chamfers on CAD parts)."""
        if not len(segs):
            return segs
        from scipy.sparse.csgraph import connected_components
        import scipy.sparse as sp
        n = len(self.v)
        A = sp.coo_matrix((np.ones(len(segs)), (segs[:, 0], segs[:, 1])), shape=(n, n))
        _, lab = connected_components(A, directed=False)
        L = np.linalg.norm(self.v[segs[:, 0]] - self.v[segs[:, 1]], axis=1)
        deg = np.bincount(segs.ravel(), minlength=n)
        comp = lab[segs[:, 0]]
        total = np.bincount(comp, weights=L)
        # Keep closed loops even if small (bolt holes, rivets), plus open chains >= min_frac * diag.
        n_comp = int(comp.max()) + 1
        has_open_end = np.zeros(n_comp, dtype=bool)
        end_v = np.nonzero(deg == 1)[0]
        if len(end_v):
            has_open_end[lab[end_v]] = True
        keep = (total[comp] >= min_frac * self.diag) | (~has_open_end[comp] & (total[comp] >= 0.003 * self.diag))
        return segs[keep]

    def _bent_vertices(self, segs, deg, max_turn_deg=45.0):
        cand = np.nonzero(deg == 2)[0]
        if not len(cand):
            return cand
        nb = {}
        for a, b in segs:
            nb.setdefault(a, []).append(b)
            nb.setdefault(b, []).append(a)
        out = []
        cos_thr = np.cos(np.radians(180.0 - max_turn_deg))
        for vtx in cand:
            n = nb.get(vtx)
            if not n or len(n) != 2:
                continue
            d1 = self.v[n[0]] - self.v[vtx]
            d2 = self.v[n[1]] - self.v[vtx]
            c = np.dot(d1, d2) / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-30)
            if c > cos_thr:
                out.append(vtx)
        return np.asarray(out, dtype=np.int64)


class _SegmentSet:
    def __init__(self, v: np.ndarray, segs: np.ndarray):
        self.a = v[segs[:, 0]] if len(segs) else np.zeros((0, 3))
        self.b = v[segs[:, 1]] if len(segs) else np.zeros((0, 3))
        self._build()

    @classmethod
    def from_pairs(cls, pairs: np.ndarray) -> "_SegmentSet":
        obj = cls.__new__(cls)
        pairs = np.asarray(pairs, dtype=np.float64).reshape(-1, 2, 3)
        obj.a = pairs[:, 0].copy()
        obj.b = pairs[:, 1].copy()
        obj._build()
        return obj

    def _build(self):
        self.n = len(self.a)
        if self.n:
            lens = np.linalg.norm(self.b - self.a, axis=1)
            valid = lens > 1e-12
            if not valid.all():
                self.a = self.a[valid]
                self.b = self.b[valid]
                lens = lens[valid]
                self.n = len(self.a)
        if self.n:
            step = max(np.median(lens) * 0.5, 1e-12)
            cnt = np.clip(np.ceil(lens / step).astype(int), 1, 64)
            sid = np.repeat(np.arange(self.n), cnt)
            t = (np.concatenate([np.arange(c) for c in cnt]) + 0.5) / np.repeat(cnt, cnt)
            pts = self.a[sid] + t[:, None] * (self.b - self.a)[sid]
            self.sid = sid
            self.tree = cKDTree(pts)

    def project(self, p: np.ndarray, k: int = 4):
        """Closest point on the segment set. Returns (points, distances)."""
        if self.n == 0:
            return p.copy(), np.full(len(p), np.inf)
        k = min(k, len(self.sid))
        _, idx = self.tree.query(p, k=k, workers=-1)
        idx = idx.reshape(len(p), k)
        s = self.sid[idx]
        a, b = self.a[s], self.b[s]
        ab = b - a
        t = np.einsum("nkc,nkc->nk", p[:, None, :] - a, ab) / np.maximum(np.einsum("nkc,nkc->nk", ab, ab), 1e-30)
        t = np.clip(t, 0, 1)
        cp = a + t[..., None] * ab
        d = np.linalg.norm(cp - p[:, None, :], axis=2)
        best = np.argmin(d, axis=1)
        r = np.arange(len(p))
        return cp[r, best], d[r, best]
