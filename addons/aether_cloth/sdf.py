"""Object-local signed distance grids for colliders (closed meshes) or thin shells (open meshes)."""

import numpy as np


class SDF:
    def __init__(self, data, origin, spacing, scale):
        self.data = np.ascontiguousarray(data, np.float32)
        self.origin = origin
        self.spacing = spacing
        self.scale = scale

    @property
    def dims(self):
        sz, sy, sx = self.data.shape
        return sx, sy, sz


def mesh_sdf(ob, depsgraph, max_dim=64, shell=None):
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    ev = ob.evaluated_get(depsgraph)
    me = ev.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    ev.to_mesh_clear()
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    if not bm.faces:
        bm.free()
        return None
    closed = all(e.is_manifold for e in bm.edges)
    co = np.array([v.co[:] for v in bm.verts], np.float64)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    scale = float(np.mean([abs(c) for c in ob.matrix_world.to_scale()])) or 1.0
    ext0 = co.max(0) - co.min(0)
    h = max(float(ext0.max()) / (max_dim - 5), 1e-4)
    thick = shell if shell is not None else 1.5 * h
    lo, hi = co.min(0) - 3 * h, co.max(0) + 3 * h
    dims = np.maximum(np.ceil((hi - lo) / h).astype(int) + 1, 2)
    sx, sy, sz = (int(d) for d in dims)
    xs, ys, zs = (lo[a] + np.arange(dims[a]) * h for a in range(3))
    dist = np.empty((sz, sy, sx), np.float32)
    find = bvh.find_nearest
    for k, z in enumerate(zs):
        for j, y in enumerate(ys):
            row = dist[k, j]
            for i, x in enumerate(xs):
                r = find(Vector((x, y, z)))
                row[i] = r[3] if r[3] is not None else 1e3
    if closed:
        inside = np.zeros((sz, sy, sx), bool)
        up = Vector((0.0, 0.0, 1.0))
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                hits = []
                o = Vector((x + 1.37e-4 * h, y + 2.11e-4 * h, lo[2] - h))
                for _ in range(64):
                    loc, _n, _i, _d = bvh.ray_cast(o, up)
                    if loc is None:
                        break
                    hits.append(loc.z)
                    o = Vector((o.x, o.y, loc.z + 1e-5 * h + 1e-7))
                if len(hits) >= 2:
                    inside[:, j, i] = (np.searchsorted(np.array(hits), zs) % 2) == 1
        dist[inside] *= -1.0
    else:
        dist -= thick
    return SDF(dist, (float(lo[0]), float(lo[1]), float(lo[2])), float(h), scale)
