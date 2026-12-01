"""Quad-preserving automatic UV atlas.

xatlas only charts triangles, so its seams sometimes run through a quad's diagonal and
would force that quad to be split. We chart with xatlas, move every split quad's second
triangle into the chart of its first (unfolding it across the shared diagonal), then pack
all charts once. Large meshes are cut into spatial patches (along polygon edges) that are
charted in parallel: xatlas charting is superlinear, so this is many times faster.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
import xatlas
from scipy.sparse.csgraph import connected_components

from .io import _corner_slots
from .polymesh import PolyMesh

PATCH_TRIS = 22_000


def _pack_options(texture_size: int, padding_px: int | None):
    po = xatlas.PackOptions()
    pack_res = min(int(texture_size), 512)
    pad_final = padding_px if padding_px is not None else max(2, texture_size // 256)
    po.resolution = pack_res
    po.padding = max(1, int(round(pad_final * pack_res / texture_size)))
    po.bilinear = True
    po.blockAlign = True
    po.rotate_charts = True
    po.bruteForce = False
    return po


def _tri_charts(idx: np.ndarray, n_uv: int) -> np.ndarray:
    """Chart id per triangle = connected component through shared UV vertices."""
    nt = len(idx)
    rows = np.repeat(np.arange(nt), 3)
    A = sp.csr_matrix((np.ones(3 * nt), (rows, idx.ravel())), shape=(nt, n_uv))
    _, lab = connected_components(A @ A.T, directed=False)
    return lab


def _chart(vertices: np.ndarray, faces: np.ndarray):
    """Chart one patch. Returns (uvs in world units, tri_uv_idx, tris, src)."""
    pm = PolyMesh(vertices, faces)
    tris, src = pm.triangulate(return_map=True)
    V = pm.vertices
    atlas = xatlas.Atlas()
    atlas.add_mesh(V.astype(np.float32), tris.astype(np.uint32))
    co = xatlas.ChartOptions()
    co.max_iterations = 1
    co.straightness_weight = 12.0
    po = xatlas.PackOptions()
    po.resolution = 512
    po.padding = 1
    atlas.generate(co, po)
    _, idx, uvs = atlas[0]
    idx = np.asarray(idx, dtype=np.int64).copy()
    scale = np.array([atlas.width, atlas.height], dtype=np.float64) / max(atlas.texels_per_unit, 1e-30)
    uvs = np.asarray(uvs, dtype=np.float64) * scale
    uvs, idx = _rejoin_quads(V, tris, src, pm.faces, idx, uvs)
    return uvs, idx, tris, src


def _rejoin_quads(V, tris, src, polys_all, idx, uvs):
    chart = _tri_charts(idx, len(uvs))
    polys = polys_all[src]
    is_quad_tri = polys[:, 3] >= 0
    # Triangles are sorted by source face, so quad halves are adjacent pairs.
    pair_first = np.nonzero(is_quad_tri[:-1] & (src[:-1] == src[1:]))[0]
    split = pair_first[chart[pair_first] != chart[pair_first + 1]]
    if not len(split):
        return uvs, idx
    lookup = {}
    for t in range(len(tris)):
        for k in range(3):
            lookup[(chart[t], tris[t, k])] = idx[t, k]
    extra = []
    n_uv = len(uvs)

    def uv_of(i):
        return uvs[i] if i < len(uvs) else extra[i - len(uvs)]

    for t1 in split:
        t2 = t1 + 1
        c = chart[t1]
        shared = [v for v in tris[t2] if v in tris[t1]]
        if len(shared) != 2:
            continue
        a, b = shared
        if (c, a) not in lookup or (c, b) not in lookup:
            continue
        opp = [w for w in tris[t1] if w not in (a, b)][0]
        new_idx = idx[t2].copy()
        for k in range(3):
            v = tris[t2, k]
            existing = lookup.get((c, v))
            if existing is None:
                extra.append(_unfold(V[a], V[b], V[v], uv_of(lookup[(c, a)]), uv_of(lookup[(c, b)]),
                                     uv_of(lookup[(c, opp)])))
                existing = n_uv
                n_uv += 1
                lookup[(c, v)] = existing
            new_idx[k] = existing
        idx[t2] = new_idx
        chart[t2] = c
    if extra:
        uvs = np.vstack([uvs, np.asarray(extra)])
    return uvs, idx


def _unfold(pa, pb, pv, ua, ub, uopp):
    """UV for vertex v of triangle (a,b,v), unfolded across edge ab opposite to 'opp'."""
    e = pb - pa
    L = np.linalg.norm(e)
    eu = ub - ua
    Lu = np.linalg.norm(eu)
    if L < 1e-30 or Lu < 1e-30:
        return ua.copy()
    ex = e / L
    rel = pv - pa
    x = np.dot(rel, ex)
    y = np.linalg.norm(rel - x * ex)
    ux = eu / Lu
    uy = np.array([-ux[1], ux[0]])
    if np.dot(uopp - ua, uy) > 0:
        uy = -uy
    return ua + (Lu / L) * (x * ux + y * uy)


def _patches(pm: PolyMesh, n_tris: int) -> list[np.ndarray]:
    k = int(math.ceil(n_tris / PATCH_TRIS))
    if k <= 1:
        return [np.arange(pm.n_faces)]
    from scipy.cluster.vq import kmeans2
    f = pm.faces
    sizes = np.where(f[:, 3] >= 0, 4, 3)
    cent = np.where(f[:, 3:4] >= 0, pm.vertices[f].sum(1), pm.vertices[f[:, :3]].sum(1)) / sizes[:, None]
    _, lab = kmeans2(cent, k, minit="++", seed=0)
    return [np.nonzero(lab == i)[0] for i in range(k) if np.any(lab == i)]


def _sub(pm: PolyMesh, fids: np.ndarray):
    f = pm.faces[fids]
    used = np.unique(f[f >= 0])
    remap = -np.ones(len(pm.vertices), dtype=np.int64)
    remap[used] = np.arange(len(used))
    g = f.copy()
    g[g >= 0] = remap[g[g >= 0]]
    return pm.vertices[used], g


def unwrap(pm: PolyMesh, texture_size: int = 2048, padding_px: int | None = None) -> PolyMesh:
    n_tris = int(np.sum(np.where(pm.faces[:, 3] >= 0, 2, 1)))
    groups = _patches(pm, n_tris)
    subs = [_sub(pm, g) for g in groups]
    if len(subs) == 1:
        results = [_chart(*subs[0])]
    else:
        workers = min(len(subs), os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda sv: _chart(*sv), subs))

    # Merge patches into one UV mesh (polygon order = concatenation of groups).
    all_uv, poly_faces, poly_uvs = [], [], []
    uv_off = 0
    for g, (_, loc_f), (uvs, idx, tris, src) in zip(groups, subs, results):
        polys = pm.faces[g]
        slots = _corner_slots(loc_f[src], tris)
        fu = -np.ones((len(g), 4), dtype=np.int64)
        conflict = np.zeros(len(g), dtype=bool)
        for k in range(3):
            cur = fu[src, slots[:, k]]
            new = idx[:, k] + uv_off
            conflict[src[(cur >= 0) & (cur != new)]] = True
            fu[src, slots[:, k]] = new
        if conflict.any():
            keep = ~conflict[src]
            pad = -np.ones((int((~keep).sum()), 1), np.int64)
            gl = np.nonzero(~conflict)[0]
            glob_tris = _globalize(pm, g, tris[~keep])
            poly_faces += [polys[gl], np.hstack([glob_tris, pad])]
            poly_uvs += [fu[gl], np.hstack([idx[~keep] + uv_off, pad])]
        else:
            poly_faces.append(polys)
            poly_uvs.append(fu)
        all_uv.append(uvs)
        uv_off += len(uvs)
    faces = np.vstack(poly_faces)
    face_uvs = np.vstack(poly_uvs)
    uvs = np.vstack(all_uv)

    # Pack every chart of every patch together at one texel density.
    out = PolyMesh(pm.vertices, faces, meta=dict(pm.meta))
    tris, src = out.triangulate(return_map=True)
    slots = _corner_slots(faces[src], tris)
    tri_uv = np.take_along_axis(face_uvs[src], slots, axis=1)
    pack = xatlas.Atlas()
    pack.add_uv_mesh(uvs.astype(np.float32), tri_uv.astype(np.uint32))
    pack.generate(xatlas.ChartOptions(), _pack_options(texture_size, padding_px))
    pmap, pidx, puv = pack[0]
    pidx = np.asarray(pidx, dtype=np.int64)
    new_fu = -np.ones_like(face_uvs)
    for k in range(3):
        new_fu[src, slots[:, k]] = pidx[:, k]
    out.uvs = np.asarray(puv, dtype=np.float64)
    out.face_uvs = new_fu
    out.meta["uv_patches"] = len(groups)
    return out


def _local_faces(pm: PolyMesh, g: np.ndarray) -> np.ndarray:
    return _sub(pm, g)[1]


def _globalize(pm: PolyMesh, g: np.ndarray, local_tris: np.ndarray) -> np.ndarray:
    f = pm.faces[g]
    used = np.unique(f[f >= 0])
    return used[local_tris]
