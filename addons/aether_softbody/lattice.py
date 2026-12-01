"""Conforming tetrahedral lattice (Kuhn, 6 tets per voxel) with barycentric surface embedding."""

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

# cube corner c = x + 2y + 4z; each tet follows one axis ordering from corner 0 to corner 7
KUHN = np.array([(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)])
CORNERS = np.array([(c & 1, (c >> 1) & 1, (c >> 2) & 1) for c in range(8)])
# axis order (largest local coordinate first) -> Kuhn tet containing the point
ORDER_TO_TET = {(0, 1, 2): 0, (0, 2, 1): 1, (1, 0, 2): 2, (1, 2, 0): 3, (2, 0, 1): 4, (2, 1, 0): 5}


def _inside(bvh, pts, h):
    keep = np.zeros(len(pts), bool)
    for i, p in enumerate(pts):
        loc, nrm, _idx, dist = bvh.find_nearest(Vector(p))
        if loc is None:
            continue
        keep[i] = dist < 0.87 * h or (Vector(p) - loc).dot(nrm) < 0.0
    return keep


def build(verts, tris, res):
    """verts (N,3) world, tris (M,3). Returns lattice dict."""
    lo, hi = verts.min(0), verts.max(0)
    ext = np.maximum(hi - lo, 1e-4)
    h = float(ext.max() / res)
    n = np.maximum(np.ceil(ext / h).astype(int), 1)
    origin = lo - (n * h - ext) / 2.0
    bvh = BVHTree.FromPolygons([tuple(v) for v in verts], [tuple(t) for t in tris])

    ijk = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    keep = _inside(bvh, origin + (ijk + 0.5) * h, h)
    vc = np.clip(np.floor((verts - origin) / h).astype(int), 0, n - 1)
    flat = lambda c: (c[:, 0] * n[1] + c[:, 1]) * n[2] + c[:, 2]
    keep[flat(vc)] = True
    cells = ijk[keep]

    corner_ijk = (cells[:, None, :] + CORNERS[None]).reshape(-1, 3)
    key = (corner_ijk[:, 0] * (n[1] + 1) + corner_ijk[:, 1]) * (n[2] + 1) + corner_ijk[:, 2]
    ukey, inv = np.unique(key, return_inverse=True)
    cell_corners = inv.reshape(-1, 8)
    gi = np.stack([ukey // ((n[1] + 1) * (n[2] + 1)), (ukey // (n[2] + 1)) % (n[1] + 1), ukey % (n[2] + 1)], 1)
    X = origin + gi * h
    # mirror the Kuhn split per axis by cell parity: neighbouring cells alternate diagonals (isotropic,
    # still conforming because shared faces keep matching diagonals)
    mask = (cells[:, 0] & 1) | ((cells[:, 1] & 1) << 1) | ((cells[:, 2] & 1) << 2)
    local_ids = KUHN[None, :, :] ^ mask[:, None, None]
    tets = np.take_along_axis(cell_corners[:, None, :].repeat(6, 1), local_ids, axis=2).reshape(-1, 4)
    P = X[tets]
    det = np.linalg.det(np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]], 2))
    flip = det < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]

    cell_index = -np.ones(int(np.prod(n)), int)
    cell_index[flat(cells)] = np.arange(len(cells))
    return dict(X=X, tets=tets, h=h, origin=origin, n=n, cell_index=cell_index, flat=flat)


def embed(lat, pts):
    """Barycentric weights of points in the lattice tets. Returns (tet ids, weights (P,4))."""
    h, origin, n = lat["h"], lat["origin"], lat["n"]
    c = np.clip(np.floor((pts - origin) / h).astype(int), 0, n - 1)
    cid = lat["cell_index"][lat["flat"](c)]
    missing = cid < 0
    if missing.any():
        kept = np.nonzero(lat["cell_index"] >= 0)[0]
        kc = np.stack([kept // (n[1] * n[2]), (kept // n[2]) % n[1], kept % n[2]], 1)
        for i in np.nonzero(missing)[0]:
            j = np.argmin(((kc - c[i]) ** 2).sum(1))
            c[i] = kc[j]
            cid[i] = lat["cell_index"][kept[j]]
    local = (pts - origin) / h - c
    flip = (c & 1).astype(bool)
    local = np.where(flip, 1.0 - local, local)
    order = np.argsort(-local, axis=1)
    sub = np.array([ORDER_TO_TET[tuple(o)] for o in order])
    tid = cid * 6 + sub
    T = lat["X"][lat["tets"][tid]]
    D = np.stack([T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], T[:, 3] - T[:, 0]], axis=2)
    b = np.linalg.solve(D, (pts - T[:, 0])[..., None])[..., 0]
    w = np.concatenate([1.0 - b.sum(1, keepdims=True), b], 1)
    return tid, w


def sample_surface(verts, tris, spacing, rng):
    """Mesh vertices plus area-uniform samples so contacts cover big faces."""
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    k = int(min(max(area.sum() / (spacing ** 2), 0), 6000))
    pts = [verts]
    if k > 0 and area.sum() > 0:
        f = rng.choice(len(tris), k, p=area / area.sum())
        u, v = rng.random(k), rng.random(k)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        pts.append(a[f] + (b[f] - a[f]) * u[:, None] + (c[f] - a[f]) * v[:, None])
    return np.concatenate(pts, 0)
