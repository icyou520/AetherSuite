"""Automatic bilateral symmetry detection, exact half-slicing, and mirror-welding.

Detects reflection planes (canonical X/Y/Z through origin and centroid, plus PCA axes),
refines the plane via symmetric point-pair matching, slices the reference mesh cleanly on
the plane, and mirrors + welds the remeshed half with a clean center edge loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import trimesh

from .polymesh import PolyMesh
from .surface import Surface


@dataclass
class SymmetryPlane:
    origin: np.ndarray   # (3,) point on the plane
    normal: np.ndarray   # (3,) unit normal
    mean_err: float      # bidirectional Chamfer distance / diag
    p95_err: float
    axis: str            # 'x' | 'y' | 'z' | 'custom'

    def reflect(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        d = (p - self.origin) @ self.normal
        return p - 2.0 * np.expand_dims(d, -1) * self.normal

    def signed_dist(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p, dtype=np.float64) - self.origin) @ self.normal

    def project(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        d = (p - self.origin) @ self.normal
        return p - np.expand_dims(d, -1) * self.normal


def _eval_plane(pts: np.ndarray, surf: Surface, origin: np.ndarray, normal: np.ndarray,
                diag: float) -> tuple[float, float, np.ndarray, np.ndarray]:
    normal = normal / max(np.linalg.norm(normal), 1e-30)
    d = (pts - origin) @ normal
    refl = pts - 2.0 * d[:, None] * normal[None, :]
    cp, _, _, dist = surf.closest(refl)
    mean_e = float(dist.mean() / max(diag, 1e-30))
    p95_e = float(np.percentile(dist, 95) / max(diag, 1e-30))
    return mean_e, p95_e, dist, cp


def _refine_plane(pts: np.ndarray, surf: Surface, origin: np.ndarray, normal: np.ndarray,
                  diag: float, iters: int = 3) -> tuple[np.ndarray, np.ndarray, float, float]:
    o, n = origin.copy(), normal / max(np.linalg.norm(normal), 1e-30)
    mean_e, p95_e, dist, cp = _eval_plane(pts, surf, o, n, diag)
    for _ in range(iters):
        thr = max(np.percentile(dist, 80), 1e-4 * diag)
        good = dist <= thr
        if good.sum() < 20:
            break
        p1, p2 = pts[good], cp[good]
        diff = p1 - p2
        keep = np.linalg.norm(diff, axis=1) > 0.02 * diag
        if keep.sum() < 20:
            break
        diff = diff[keep]
        signs = np.where((diff @ n) >= 0, 1.0, -1.0)
        n_new = (diff * signs[:, None]).mean(axis=0)
        ln = np.linalg.norm(n_new)
        if ln < 1e-12:
            break
        n_new /= ln
        o_new = 0.5 * (p1[keep] + p2[keep]).mean(axis=0)
        m2, p2e, d2, cp2 = _eval_plane(pts, surf, o_new, n_new, diag)
        if m2 < mean_e:
            o, n, mean_e, p95_e, dist, cp = o_new, n_new, m2, p2e, d2, cp2
        else:
            break
    # Snap almost-canonical axes to exact canonical normals (cleaner for artists).
    for k, ax in enumerate(np.eye(3)):
        if abs(np.dot(n, ax)) > 0.999:
            n_snap = ax.copy()
            o_snap = o.copy()
            if abs(o_snap[k]) < 2e-3 * diag:
                o_snap[k] = 0.0
            ms, ps, _, _ = _eval_plane(pts, surf, o_snap, n_snap, diag)
            if ms <= mean_e * 1.15 + 2e-4:
                o, n, mean_e, p95_e = o_snap, n_snap, ms, ps
            break
    return o, n, mean_e, p95_e


def detect_symmetry(mesh: trimesh.Trimesh, mode: str = "auto", surf: Surface | None = None,
                    mean_tol: float = 3e-3, p95_tol: float = 1.2e-2) -> Optional[SymmetryPlane]:
    """Detect or construct a bilateral symmetry plane. mode: 'auto' | 'x' | 'y' | 'z' | 'off'."""
    if mode == "off" or len(mesh.faces) < 12:
        return None
    diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    if diag < 1e-12:
        return None
    if surf is None:
        surf = Surface(mesh, use_sharp=False)
    pts, _ = trimesh.sample.sample_surface(mesh, min(4_000, max(1_500, len(mesh.faces))), seed=11)
    pts = np.asarray(pts, dtype=np.float64)
    centroid = pts.mean(axis=0)

    axis_map = {"x": np.array([1.0, 0.0, 0.0]), "y": np.array([0.0, 1.0, 0.0]), "z": np.array([0.0, 0.0, 1.0])}
    if mode in axis_map:
        n = axis_map[mode]
        o0 = np.zeros(3)
        m0, p0, _, _ = _eval_plane(pts, surf, o0, n, diag)
        mc, pc, _, _ = _eval_plane(pts, surf, centroid, n, diag)
        o, me, pe = (o0, m0, p0) if m0 <= mc * 1.1 else (centroid, mc, pc)
        return SymmetryPlane(o, n, me, pe, mode)

    candidates = []
    # Canonical axes through world origin and through centroid (X first: standard character axis).
    for name, ax in axis_map.items():
        candidates.append((name, np.zeros(3), ax))
        candidates.append((name, centroid, ax))
    # PCA axes for rotated models.
    cov = np.cov((pts - centroid).T)
    _, vecs = np.linalg.eigh(cov)
    for k in range(3):
        candidates.append(("custom", centroid, vecs[:, k]))

    best = None
    for name, o0, n0 in candidates:
        me, pe, _, _ = _eval_plane(pts, surf, o0, n0, diag)
        if me > mean_tol * 5:
            continue
        o, n, me, pe = _refine_plane(pts, surf, o0, n0, diag)
        # Prefer canonical X when tied (e.g. spheres/tori/characters symmetric in multiple axes).
        if best is None or me < best.mean_err - 2e-4:
            ax_name = "custom"
            for an, av in axis_map.items():
                if abs(np.dot(n, av)) > 0.999:
                    ax_name = an
                    break
            if n[np.argmax(np.abs(n))] < 0:
                n = -n
            best = SymmetryPlane(o, n, me, pe, ax_name)

    if best is None or best.mean_err > mean_tol or best.p95_err > p95_tol:
        return None
    # Make sure both sides actually have geometry (reject planes off to one side).
    sd = best.signed_dist(pts)
    if (sd > 0.01 * diag).mean() < 0.25 or (sd < -0.01 * diag).mean() < 0.25:
        return None
    # Strict tail-asymmetry & thickness-relative verification on mesh vertices:
    # catches localized asymmetric CAD/boolean cuts (e.g. off-center scoops, chamfers, bosses)
    # on thin parts whose long diagonal hides a large relative thickness mismatch!
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) > 6000:
        step = max(1, len(verts) // 6000)
        v_check = verts[::step]
    else:
        v_check = verts
    ext_n = float(np.ptp(best.signed_dist(v_check)))
    if ext_n < 1e-9:
        return None
    dv = surf.closest(best.reflect(v_check))[3]
    v_p99 = float(np.percentile(dv, 99))
    if (v_p99 / max(diag, 1e-30)) > 5.5e-3 or (v_p99 / ext_n) > 1.2e-2:
        return None
    return best


def slice_half(mesh: trimesh.Trimesh, plane: SymmetryPlane, eps: float = 1e-7) -> trimesh.Trimesh:
    """Exact clip of a triangle mesh to the half-space signed_dist(v) >= 0."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    diag = float(np.linalg.norm(v.max(0) - v.min(0))) if len(v) else 1.0
    tol = eps * max(diag, 1.0)
    sd = plane.signed_dist(v)
    # Snap tiny slivers directly onto the plane so we don't create degenerate triangles.
    on_plane = np.abs(sd) <= tol
    v = v.copy()
    v[on_plane] = plane.project(v[on_plane])
    sd[on_plane] = 0.0

    pos = sd >= 0.0
    f_pos = pos[f]
    cnt = f_pos.sum(axis=1)

    out_v = list(v)
    out_f = []
    # Keep triangles completely on the + side (drop degenerate ones lying entirely on the plane).
    all_pos = cnt == 3
    not_flat_on_plane = ~(on_plane[f[:, 0]] & on_plane[f[:, 1]] & on_plane[f[:, 2]])
    out_f.extend(f[all_pos & not_flat_on_plane].tolist())

    edge_cut: dict[tuple[int, int], int] = {}

    def cut(a: int, b: int) -> int:
        if on_plane[a]:
            return a
        if on_plane[b]:
            return b
        key = (a, b) if a < b else (b, a)
        idx = edge_cut.get(key)
        if idx is not None:
            return idx
        da, db = sd[a], sd[b]
        t = da / (da - db)
        p = plane.project(v[a] + t * (v[b] - v[a]))
        idx = len(out_v)
        out_v.append(p)
        edge_cut[key] = idx
        return idx

    # 1 vertex on + side -> 1 triangle; 2 vertices on + side -> 2 triangles (preserving winding).
    for fi in np.nonzero((cnt == 1) | (cnt == 2))[0]:
        tri = f[fi]
        pflags = f_pos[fi]
        if cnt[fi] == 1:
            k = int(np.argmax(pflags))
            a, b, c = int(tri[k]), int(tri[(k + 1) % 3]), int(tri[(k + 2) % 3])
            ab, ac = cut(a, b), cut(a, c)
            if len({a, ab, ac}) == 3:
                out_f.append([a, ab, ac])
        else:
            k = int(np.argmin(pflags))  # the single negative vertex
            c, a, b = int(tri[k]), int(tri[(k + 1) % 3]), int(tri[(k + 2) % 3])
            ca, cb = cut(a, c), cut(b, c)
            if len({a, b, cb}) == 3:
                out_f.append([a, b, cb])
            if len({a, cb, ca}) == 3:
                out_f.append([a, cb, ca])

    if not out_f:
        return trimesh.Trimesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), process=False)
    ov = np.asarray(out_v, dtype=np.float64)
    of = np.asarray(out_f, dtype=np.int64)
    # Drop zero-area degenerate slivers created when an original edge sits on the symmetry plane.
    a2 = np.linalg.norm(np.cross(ov[of[:, 1]] - ov[of[:, 0]], ov[of[:, 2]] - ov[of[:, 0]]), axis=1)
    of = of[a2 > 1e-12 * diag * diag]
    res = trimesh.Trimesh(ov, of, process=False)
    res.remove_unreferenced_vertices()
    return res


def pin_to_plane(pm: PolyMesh, plane: SymmetryPlane, snap_dist: float) -> np.ndarray:
    """Snap boundary vertices close to the symmetry plane strictly onto it. Returns seam mask."""
    d = np.sort(pm.directed_edges(), axis=1)
    uniq, counts = np.unique(d, axis=0, return_counts=True)
    bnd = np.zeros(len(pm.vertices), dtype=bool)
    bnd[uniq[counts == 1].ravel()] = True
    sd = np.abs(plane.signed_dist(pm.vertices))
    seam = bnd & (sd <= snap_dist)
    pm.vertices[seam] = plane.project(pm.vertices[seam])
    # Never let non-seam vertices cross to the negative side of the plane.
    neg = (~seam) & (plane.signed_dist(pm.vertices) < 0.0)
    if neg.any():
        pm.vertices[neg] = plane.project(pm.vertices[neg])
    return seam


def mirror_and_weld(pm: PolyMesh, plane: SymmetryPlane, snap_dist: float | None = None) -> PolyMesh:
    """Mirror a half-mesh across the symmetry plane and weld along the center seam."""
    pm = pm.copy()
    if len(pm.faces) == 0:
        return pm
    e = pm.edges()
    med_e = float(np.median(np.linalg.norm(pm.vertices[e[:, 0]] - pm.vertices[e[:, 1]], axis=1))) if len(e) else 1e-3
    if snap_dist is None:
        snap_dist = 0.35 * med_e
    seam = pin_to_plane(pm, plane, snap_dist)

    n = len(pm.vertices)
    mirror_map = np.empty(n, dtype=np.int64)
    mirror_map[seam] = np.nonzero(seam)[0]
    non_seam = np.nonzero(~seam)[0]
    mirror_map[non_seam] = n + np.arange(len(non_seam))

    new_v = np.vstack([pm.vertices, plane.reflect(pm.vertices[non_seam])])

    # Mirror faces and flip winding so outward normals stay consistent.
    f = pm.faces
    mf = np.full_like(f, -1)
    quad = f[:, 3] >= 0
    if quad.any():
        mf[quad] = mirror_map[f[quad][:, [0, 3, 2, 1]]]
    if (~quad).any():
        mf[~quad, :3] = mirror_map[f[~quad][:, [0, 2, 1]]]

    out = PolyMesh(new_v, np.vstack([f, mf]), meta=dict(pm.meta))
    out.normalize_degenerate()
    out.remove_unreferenced()
    # Propagate feature_vertices symmetrically if present.
    feat = pm.meta.get("feature_vertices")
    if feat is not None and len(feat):
        feat = np.asarray(feat, dtype=np.int64)
        feat = feat[feat < n]
        out.meta["feature_vertices"] = np.unique(np.concatenate([feat, mirror_map[feat]]))
    out.meta["symmetry_axis"] = plane.axis
    return out
