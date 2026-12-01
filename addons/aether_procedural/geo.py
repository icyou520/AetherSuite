"""Procedural geometry detail held in numpy arrays: points, prims (polygons / polylines), attributes, groups."""

import numpy as np

CLASSES = ("point", "vertex", "prim", "detail")


def _as2(a):
    a = np.asarray(a)
    return a.reshape(len(a), -1) if a.ndim == 1 else a


class PackedGroup:
    """Shared geometry prototype + (K, 4, 4) transform matrices + per-instance attributes (Packed Geometry)."""
    __slots__ = ("geo", "matrices", "attrs")

    def __init__(self, geo, matrices, attrs=None):
        self.geo = geo
        self.matrices = np.ascontiguousarray(matrices, np.float32).reshape(-1, 4, 4)
        self.attrs = dict(attrs) if attrs else {}

    def __len__(self):
        return len(self.matrices)

    def copy(self, deep=False):
        return PackedGroup(
            self.geo.copy(deep) if deep else self.geo,
            self.matrices.copy() if deep else self.matrices,
            {k: (v.copy() if deep else v) for k, v in self.attrs.items()},
        )

    def transformed(self, M):
        M = np.asarray(M, np.float32)
        return PackedGroup(self.geo, np.einsum("ij,kjl->kil", M, self.matrices), dict(self.attrs))

    def unpack(self):
        """Realize all K instances into one merged Geo (vectorized)."""
        k = len(self.matrices)
        src = self.geo
        if k == 0 or not src.npoints:
            return Geo()
        np0, nv0, nf0 = src.npoints, src.nverts, src.nprims
        R = self.matrices[:, :3, :3]  # (K, 3, 3)
        T = self.matrices[:, :3, 3]   # (K, 3)
        # (K, np0, 3)
        P = np.einsum("kij,nj->kni", R, src.P) + T[:, None, :]
        out = Geo()
        out.P = P.reshape(-1, 3).astype(np.float32)
        if nf0:
            offs = (np.arange(k, dtype=np.int64) * np0)[:, None]
            out.verts = (src.verts[None, :] + offs).reshape(-1)
            sizes = np.tile(src.sizes(), k)
            out.starts = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
            out.closed = np.tile(src.closed, k)
            for name, v in src.vertex.items():
                out.vertex[name] = np.tile(v, (k,) + (1,) * (v.ndim - 1))
            for name, v in src.prim.items():
                out.prim[name] = np.tile(v, (k,) + (1,) * (v.ndim - 1))
            for name, v in src.rgroups.items():
                out.rgroups[name] = np.tile(v, k)
        for name, v in src.point.items():
            if name == "N" and v.shape == (np0, 3):
                invT = np.linalg.inv(R).transpose(0, 2, 1)
                N = np.einsum("kij,nj->kni", invT, v).reshape(-1, 3)
                N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
                out.point[name] = N.astype(np.float32)
            else:
                out.point[name] = np.tile(v, (k,) + (1,) * (v.ndim - 1))
        for name, v in src.pgroups.items():
            out.pgroups[name] = np.tile(v, k)
        for name, v in self.attrs.items():
            out.point[name] = np.repeat(v, np0, axis=0)
            if nf0:
                out.prim[name] = np.repeat(v, nf0, axis=0)
        for name, v in src.detail.items():
            out.detail[name] = v
        return out


class Geo:
    __slots__ = ("P", "starts", "verts", "closed", "point", "vertex", "prim", "detail",
                 "pgroups", "rgroups", "volumes", "packed")

    def __init__(self, P=None, prims=None, closed=True):
        self.P = np.zeros((0, 3), np.float32) if P is None else np.ascontiguousarray(P, np.float32).reshape(-1, 3)
        self.starts = np.zeros(1, np.int64)
        self.verts = np.zeros(0, np.int64)
        self.closed = np.zeros(0, bool)
        self.point, self.vertex, self.prim, self.detail = {}, {}, {}, {}
        self.pgroups, self.rgroups = {}, {}
        self.volumes = {}
        self.packed = []
        if prims is not None:
            self.set_prims(prims, closed)

    # ----------------------------------------------------------------- topology
    def set_prims(self, prims, closed=True):
        if isinstance(prims, np.ndarray) and prims.ndim == 2:
            sizes = np.full(len(prims), prims.shape[1], np.int64)
            verts = prims.reshape(-1).astype(np.int64)
        else:
            prims = list(prims)
            sizes = np.array([len(p) for p in prims], np.int64)
            verts = np.fromiter((i for p in prims for i in p), np.int64, int(sizes.sum()))
        self.starts = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        self.verts = verts
        self.closed = np.full(len(sizes), bool(closed)) if np.isscalar(closed) else np.asarray(closed, bool)
        return self

    @property
    def npoints(self):
        return len(self.P)

    @property
    def nprims(self):
        return len(self.starts) - 1

    @property
    def nverts(self):
        return len(self.verts)

    @property
    def npacked(self):
        return sum(len(pg) for pg in self.packed)

    @property
    def nvolumes(self):
        return len(self.volumes)

    def sizes(self):
        return np.diff(self.starts)

    def vert_prim(self):
        return np.repeat(np.arange(self.nprims), self.sizes())

    def copy(self, deep=False):
        g = Geo.__new__(Geo)
        c = (lambda a: a.copy()) if deep else (lambda a: a)
        g.P, g.starts, g.verts, g.closed = c(self.P), c(self.starts), c(self.verts), c(self.closed)
        for k in ("point", "vertex", "prim", "detail", "pgroups", "rgroups"):
            setattr(g, k, {n: c(v) for n, v in getattr(self, k).items()})
        g.volumes = {n: (v.copy() if deep else v) for n, v in self.volumes.items()}
        g.packed = [pg.copy(deep) for pg in self.packed]
        return g

    def unpack(self):
        """Return a Geo with all packed instances realized into polygons/points."""
        if not self.packed:
            return self
        parts = []
        if self.npoints or self.nprims or self.volumes:
            base = self.copy()
            base.packed = []
            parts.append(base)
        for pg in self.packed:
            parts.append(pg.unpack())
        return Geo.merge(parts)

    def attrs(self, cls):
        return getattr(self, cls)

    def count(self, cls):
        return {"point": self.npoints, "vertex": self.nverts, "prim": self.nprims, "detail": 1}[cls]

    def find(self, name):
        for cls in ("point", "vertex", "prim", "detail"):
            if name in getattr(self, cls):
                return cls
        return None

    def set_attr(self, cls, name, value, comps=None):
        n = self.count(cls)
        v = np.asarray(value)
        if v.dtype == np.float64:
            v = v.astype(np.float32)
        if cls == "detail":
            getattr(self, cls)[name] = np.array(v)
            return
        if v.ndim == 0 or (v.ndim == 1 and comps and len(v) == comps and n != comps):
            v = np.broadcast_to(v, (n,) + v.shape).copy()
        elif v.ndim == 1 and comps and comps > 1:
            v = np.broadcast_to(v, (n, comps)).copy()
        getattr(self, cls)[name] = v

    # ----------------------------------------------------------------- derived
    def prim_normals(self):
        n = np.zeros((self.nprims, 3), np.float32)
        if not self.nprims:
            return n
        P = self.P[self.verts]
        nxt = np.arange(self.nverts) + 1
        nxt[self.starts[1:] - 1] = self.starts[:-1]
        cr = np.cross(P, P[nxt])
        np.add.at(n, self.vert_prim(), cr)
        n[~self.closed] = 0
        L = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.maximum(L, 1e-12)

    def prim_areas(self):
        if not self.nprims:
            return np.zeros(0, np.float32)
        P = self.P[self.verts]
        nxt = np.arange(self.nverts) + 1
        nxt[self.starts[1:] - 1] = self.starts[:-1]
        n = np.zeros((self.nprims, 3))
        np.add.at(n, self.vert_prim(), np.cross(P, P[nxt]))
        a = 0.5 * np.linalg.norm(n, axis=1)
        a[~self.closed] = 0
        return a

    def prim_centers(self):
        c = np.zeros((self.nprims, 3), np.float64)
        np.add.at(c, self.vert_prim(), self.P[self.verts])
        return (c / np.maximum(self.sizes(), 1)[:, None]).astype(np.float32)

    def point_normals(self):
        pn = self.prim_normals() * self.prim_areas()[:, None]
        n = np.zeros((self.npoints, 3), np.float64)
        np.add.at(n, self.verts, pn[self.vert_prim()])
        L = np.linalg.norm(n, axis=1, keepdims=True)
        out = n / np.maximum(L, 1e-12)
        out[L[:, 0] < 1e-12] = (0, 0, 1)
        return out.astype(np.float32)

    def normals(self):
        N = self.point.get("N")
        if N is not None and N.shape == (self.npoints, 3):
            return N
        return self.point_normals()

    def edges(self):
        """Unique undirected edges as (E, 2) point index pairs."""
        if not self.nverts:
            return np.zeros((0, 2), np.int64)
        nxt = np.arange(self.nverts) + 1
        last = self.starts[1:] - 1
        nxt[last] = self.starts[:-1]
        a, b = self.verts, self.verts[nxt]
        keep = np.ones(self.nverts, bool)
        keep[last[~self.closed]] = False
        e = np.sort(np.stack([a[keep], b[keep]], 1), axis=1)
        e = e[e[:, 0] != e[:, 1]]
        return np.unique(e, axis=0) if len(e) else e

    def bbox(self):
        los, his = [], []
        if self.npoints:
            los.append(self.P.min(0))
            his.append(self.P.max(0))
        for pg in self.packed:
            if len(pg) and pg.geo.npoints:
                plo, phi = pg.geo.bbox()
                corners = np.array([[x, y, z] for x in (plo[0], phi[0]) for y in (plo[1], phi[1])
                                    for z in (plo[2], phi[2])], np.float32)
                w = np.einsum("kij,nj->kni", pg.matrices[:, :3, :3], corners) + pg.matrices[:, None, :3, 3]
                los.append(w.reshape(-1, 3).min(0))
                his.append(w.reshape(-1, 3).max(0))
        for v in self.volumes.values():
            if v.active_voxels:
                vlo, vhi = v.bbox_world()
                los.append(vlo)
                his.append(vhi)
        if not los:
            return np.zeros(3, np.float32), np.zeros(3, np.float32)
        return np.min(los, axis=0).astype(np.float32), np.max(his, axis=0).astype(np.float32)

    # ----------------------------------------------------------------- editing
    def transform(self, M, mask=None):
        M = np.asarray(M, np.float64)
        g = self.copy()
        sel = slice(None) if mask is None else mask
        P = g.P.copy()
        P[sel] = (P[sel] @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
        g.P = P
        if "N" in g.point:
            nm = np.linalg.inv(M[:3, :3]).T
            N = g.point["N"].copy()
            N[sel] = N[sel] @ nm.T
            N[sel] /= np.maximum(np.linalg.norm(N[sel], axis=1, keepdims=True), 1e-12)
            g.point["N"] = N.astype(np.float32)
        if mask is None and g.packed:
            g.packed = [pg.transformed(M) for pg in g.packed]
        return g

    def keep_prims(self, mask, drop_points=True):
        mask = np.asarray(mask, bool)
        vmask = np.repeat(mask, self.sizes())
        g = self.copy()
        sizes = self.sizes()[mask]
        g.starts = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        g.verts = self.verts[vmask]
        g.closed = self.closed[mask]
        g.vertex = {k: v[vmask] for k, v in self.vertex.items()}
        g.prim = {k: v[mask] for k, v in self.prim.items()}
        g.rgroups = {k: v[mask] for k, v in self.rgroups.items()}
        if drop_points:
            used = np.zeros(self.npoints, bool)
            used[g.verts] = True
            used |= self.unused_points()
            g = g.keep_points(used, _prims_ok=True)
        return g

    def keep_points(self, mask, _prims_ok=False):
        """Keep points in mask; prims touching removed points are removed."""
        mask = np.asarray(mask, bool)
        g = self
        if not _prims_ok and self.nprims:
            bad = ~mask[self.verts]
            badprim = np.zeros(self.nprims, bool)
            np.logical_or.at(badprim, self.vert_prim(), bad)
            if badprim.any():
                g = self.keep_prims(~badprim, drop_points=False)
        out = g.copy()
        remap = np.full(g.npoints, -1, np.int64)
        remap[mask] = np.arange(int(mask.sum()))
        out.P = g.P[mask]
        out.verts = remap[g.verts]
        out.point = {k: v[mask] for k, v in g.point.items()}
        out.pgroups = {k: v[mask] for k, v in g.pgroups.items()}
        return out

    def unused_points(self):
        used = np.zeros(self.npoints, bool)
        used[self.verts] = True
        return ~used

    def reverse(self, mask=None):
        g = self.copy()
        idx = np.arange(self.nverts)
        vp = self.vert_prim()
        st = self.starts[vp]
        en = self.starts[vp + 1] - 1
        rev = st + en - idx
        if mask is not None:
            m = np.asarray(mask, bool)[vp]
            rev = np.where(m, rev, idx)
        g.verts = self.verts[rev]
        g.vertex = {k: v[rev] for k, v in self.vertex.items()}
        return g

    def unshare(self):
        """Every vertex gets its own point (Facet 'Unique Points')."""
        g = self.copy()
        g.P = self.P[self.verts]
        g.point = {k: v[self.verts] for k, v in self.point.items()}
        g.pgroups = {k: v[self.verts] for k, v in self.pgroups.items()}
        g.verts = np.arange(self.nverts, dtype=np.int64)
        return g

    # ----------------------------------------------------------------- merge
    @staticmethod
    def merge(geos):
        geos = [g for g in geos if g is not None]
        if not geos:
            return Geo()
        if len(geos) == 1:
            return geos[0]
        out = Geo()
        out.P = np.concatenate([g.P for g in geos]).astype(np.float32)
        offs = np.cumsum([0] + [g.npoints for g in geos])
        out.verts = np.concatenate([g.verts + o for g, o in zip(geos, offs)]).astype(np.int64)
        sizes = np.concatenate([g.sizes() for g in geos])
        out.starts = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        out.closed = np.concatenate([g.closed for g in geos])
        for cls in ("point", "vertex", "prim"):
            names = {}
            for g in geos:
                for k, v in getattr(g, cls).items():
                    names.setdefault(k, v)
            d = {}
            for k, ref in names.items():
                parts = []
                for g in geos:
                    v = getattr(g, cls).get(k)
                    n = g.count(cls)
                    if v is None or v.shape[1:] != ref.shape[1:]:
                        v = np.zeros((n,) + ref.shape[1:], ref.dtype)
                        if k == "Cd":
                            v[:] = 1
                    parts.append(v.astype(ref.dtype, copy=False))
                d[k] = np.concatenate(parts)
            setattr(out, cls, d)
        for g in geos:
            for k, v in g.detail.items():
                out.detail.setdefault(k, v)
        for grp in ("pgroups", "rgroups"):
            cls = "point" if grp == "pgroups" else "prim"
            names = set()
            for g in geos:
                names |= set(getattr(g, grp))
            setattr(out, grp, {k: np.concatenate([getattr(g, grp).get(k, np.zeros(g.count(cls), bool)) for g in geos])
                               for k in names})
        mats = []
        for g in geos:
            for m in g.detail.get("materials", np.array([], object)).tolist():
                if m not in mats:
                    mats.append(m)
        if mats:
            out.detail["materials"] = np.array(mats, object)
            parts = []
            for g in geos:
                local = g.detail.get("materials", np.array([], object)).tolist()
                mi = g.prim.get("material_index")
                if mi is None or not local:
                    parts.append(np.full(g.nprims, -1, np.int32))
                else:
                    lut = np.array([mats.index(m) for m in local] + [-1], np.int32)
                    parts.append(lut[np.clip(mi, -1, len(local) - 1)])
            out.prim["material_index"] = np.concatenate(parts)
        for g in geos:
            for k, v in g.volumes.items():
                out.volumes[k] = v
            out.packed.extend(g.packed)
        return out

    def gather(self, point_src, verts, sizes, closed, prim_src, vert_src=None, P=None):
        """New geometry whose points / prims / vertices copy attributes from source indices of this one."""
        point_src = np.asarray(point_src, np.int64)
        prim_src = np.asarray(prim_src, np.int64)
        g = Geo()
        g.P = (self.P[point_src] if P is None else np.asarray(P)).astype(np.float32).reshape(-1, 3)
        g.verts = np.asarray(verts, np.int64)
        sizes = np.asarray(sizes, np.int64)
        g.starts = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        g.closed = np.asarray(closed, bool)
        g.point = {k: v[point_src] for k, v in self.point.items() if k != "N" or P is None}
        g.prim = {k: v[prim_src] for k, v in self.prim.items()}
        if vert_src is not None:
            vert_src = np.asarray(vert_src, np.int64)
            g.vertex = {k: v[vert_src] for k, v in self.vertex.items()}
        g.detail = dict(self.detail)
        g.pgroups = {k: v[point_src] for k, v in self.pgroups.items()}
        g.rgroups = {k: v[prim_src] for k, v in self.rgroups.items()}
        return g

    def next_vertex(self):
        """Index of the following vertex in the same prim (cyclic)."""
        nxt = np.arange(self.nverts) + 1
        if self.nprims:
            nxt[self.starts[1:] - 1] = self.starts[:-1]
        return nxt

    # ----------------------------------------------------------------- misc
    def stats(self):
        return {"points": self.npoints, "prims": self.nprims, "verts": self.nverts}

    def signature(self):
        return (self.npoints, self.nprims, self.nverts)


def triangles(geo, prim_mask=None):
    """Fan triangulation of closed prims: (tri point ids (T,3), tri vertex ids (T,3), tri prim ids (T,))."""
    sizes = geo.sizes()
    ok = geo.closed & (sizes >= 3)
    if prim_mask is not None:
        ok &= np.asarray(prim_mask, bool)
    prims = np.where(ok)[0]
    if not len(prims):
        z = np.zeros((0, 3), np.int64)
        return z, z, np.zeros(0, np.int64)
    ntri = sizes[prims] - 2
    tp = np.repeat(prims, ntri)
    local = np.arange(int(ntri.sum())) - np.repeat(np.cumsum(ntri) - ntri, ntri)
    s = geo.starts[tp]
    tv = np.stack([s, s + local + 1, s + local + 2], 1)
    return geo.verts[tv], tv, tp


# --------------------------------------------------------------------- groups / patterns
def parse_group(geo, pattern, cls="point"):
    """Group selection syntax: 'name', '0-10', '0 3 5', '!name', '@P.y>0', '*'. Empty = all."""
    n = geo.count(cls)
    pattern = (pattern or "").strip()
    if not pattern or pattern == "*":
        return np.ones(n, bool)
    mask = np.zeros(n, bool)
    groups = geo.pgroups if cls == "point" else geo.rgroups
    if pattern.startswith("@"):
        from . import ax_script
        return np.asarray(ax_script.eval_mask(geo, pattern[1:], cls), bool)
    for tok in pattern.replace(",", " ").split():
        neg = tok.startswith("!") or tok.startswith("^")
        t = tok[1:] if neg else tok
        if t in groups:
            m = groups[t]
        elif t == "*":
            m = np.ones(n, bool)
        else:
            m = np.zeros(n, bool)
            try:
                if "-" in t[1:]:
                    a, b = t.split("-", 1) if not t.startswith("-") else ("0", t[1:])
                    step = 1
                    if ":" in b:
                        b, s = b.split(":")
                        step = max(1, int(s))
                    m[int(a):int(b) + 1:step] = True
                else:
                    i = int(t)
                    if 0 <= i < n:
                        m[i] = True
            except ValueError:
                pass
        mask = mask & ~m if neg else mask | m
    if all(tok.startswith(("!", "^")) for tok in pattern.split()):
        mask = ~np.zeros(n, bool)
        for tok in pattern.split():
            t = tok[1:]
            if t in groups:
                mask &= ~groups[t]
    return mask


def prim_mask_to_points(geo, pmask):
    m = np.zeros(geo.npoints, bool)
    m[geo.verts[np.repeat(np.asarray(pmask, bool), geo.sizes())]] = True
    return m


def point_mask_to_prims(geo, mask, all_points=False):
    vm = np.asarray(mask, bool)[geo.verts]
    out = np.zeros(geo.nprims, bool) if not all_points else np.ones(geo.nprims, bool)
    vp = geo.vert_prim()
    if all_points:
        np.logical_and.at(out, vp, vm)
    else:
        np.logical_or.at(out, vp, vm)
    return out


# --------------------------------------------------------------------- matrices
def euler_matrix(rx, ry, rz, order="XYZ"):
    rx, ry, rz = np.radians([rx, ry, rz])
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    X = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    m = {"X": X, "Y": Y, "Z": Z}
    R = np.eye(3)
    for a in order:
        R = m[a] @ R
    return R


def trs(t=(0, 0, 0), r=(0, 0, 0), s=(1, 1, 1), pivot=(0, 0, 0), order="XYZ"):
    M = np.eye(4)
    R = euler_matrix(*r, order=order) @ np.diag(s)
    p = np.asarray(pivot, np.float64)
    M[:3, :3] = R
    M[:3, 3] = np.asarray(t, np.float64) + p - R @ p
    return M


def frames_from_N_up(N, up=None):
    """Per-point 3x3 rotation matrices whose +Z follows N (Copy to Points orientation convention)."""
    N = np.asarray(N, np.float64)
    n = len(N)
    z = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    if up is None:
        up = np.tile((0.0, 1.0, 0.0), (n, 1))
    up = np.asarray(up, np.float64)
    par = np.abs(np.einsum("ij,ij->i", z, up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12))) > 0.999
    up = up.copy()
    up[par] = (1.0, 0.0, 0.0)
    x = np.cross(up, z)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=2)


def quat_to_matrix(q):
    q = np.asarray(q, np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], 1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], 1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1)], 1)


# --------------------------------------------------------------------- connectivity
def connectivity(geo):
    """Connected component id per point and per prim (union-find over prim edges)."""
    n = geo.npoints
    lab = np.arange(n)
    if geo.nverts:
        a = geo.verts
        b = geo.verts[geo.starts[geo.vert_prim()]]
        while True:
            m = np.minimum(lab[a], lab[b])
            old = lab.copy()
            np.minimum.at(lab, a, m)
            np.minimum.at(lab, b, m)
            lab = np.minimum(lab, lab[lab])
            lab = lab[lab]
            if np.array_equal(lab, old):
                break
    _, pid = np.unique(lab, return_inverse=True)
    prim_id = pid[geo.verts[geo.starts[:-1]]] if geo.nprims else np.zeros(0, np.int64)
    return pid.astype(np.int32), prim_id.astype(np.int32)
