"""Per-corner shading normals with hard edges (auto-smooth by angle)."""

from __future__ import annotations

import numpy as np

from .polymesh import PolyMesh


def polygon_normals(pm: PolyMesh) -> np.ndarray:
    """Area-weighted (unnormalized) Newell normals per polygon."""
    v = pm.vertices
    f = pm.faces
    sizes = np.where(f[:, 3] >= 0, 4, 3)
    n = np.zeros((len(f), 3))
    for k in range(4):
        cur = f[:, k]
        nxt = np.where(k + 1 < sizes, f[:, (k + 1) % 4], f[:, 0])
        valid = k < sizes
        a = v[cur[valid]]
        b = v[nxt[valid]]
        n[valid] += np.cross(a, b)
    return 0.5 * n


def corner_normals(pm: PolyMesh, angle_deg: float | None) -> np.ndarray:
    """(F, 4, 3) unit normals per polygon corner. angle_deg=None -> fully smooth."""
    f = pm.faces
    F = len(f)
    fn = polygon_normals(pm)
    fnu = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    valid = f >= 0
    face_of = np.repeat(np.arange(F)[:, None], 4, axis=1)[valid]
    slot_of = np.tile(np.arange(4), (F, 1))[valid]
    vert_of = f[valid]
    out = np.zeros((F, 4, 3))

    if angle_deg is None:
        vn = np.zeros_like(pm.vertices)
        np.add.at(vn, vert_of, fn[face_of])
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
        out[face_of, slot_of] = vn[vert_of]
        return out

    order = np.argsort(vert_of, kind="stable")
    vs = vert_of[order]
    starts = np.flatnonzero(np.r_[True, vs[1:] != vs[:-1]])
    sizes = np.diff(np.r_[starts, len(vs)])
    # All (i, j) corner pairs sharing a vertex.
    rep = np.repeat(sizes, sizes)
    gstart = np.repeat(starts, sizes)
    i_idx = np.repeat(np.arange(len(vs)), rep)
    within = np.arange(rep.sum()) - np.repeat(np.cumsum(rep) - rep, rep)
    j_idx = np.repeat(gstart, rep) + within
    ci = order[i_idx]
    cj = order[j_idx]
    fi, fj = face_of[ci], face_of[cj]
    same = np.einsum("ij,ij->i", fnu[fi], fnu[fj]) >= np.cos(np.radians(angle_deg))
    acc = np.zeros((len(vert_of), 3))
    np.add.at(acc, ci[same], fn[fj[same]])
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-30)
    out[face_of, slot_of] = acc
    return out


def unique_normals(cn: np.ndarray, faces: np.ndarray):
    """Dedupe corner normals -> (normals (N,3), face_normal_idx (F,4) -1 padded)."""
    valid = faces >= 0
    flat = np.round(cn[valid], 5)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    idx = -np.ones(faces.shape, dtype=np.int64)
    idx[valid] = inv.ravel()
    return uniq / np.maximum(np.linalg.norm(uniq, axis=1, keepdims=True), 1e-30), idx
