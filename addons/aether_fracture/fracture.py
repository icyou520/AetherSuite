"""Procedural material fracture: convex cell cutting, jagged interiors, glue bonds."""

import math
import random

import bmesh
import numpy as np
from mathutils import Vector, noise
from mathutils.bvhtree import BVHTree

CAP_LAYER = "af_plane"
EPS = 1e-6
DENSE = 20_000  # source faces above which cells are cut from closed blocks of the source (Chunks)


# --------------------------------------------------------------------------- source

def source_bmesh(obj, depsgraph):
    ob_eval = obj.evaluated_get(depsgraph)
    me = ob_eval.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    ob_eval.to_mesh_clear()
    bm.transform(obj.matrix_world)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bm.normal_update()
    bm.faces.layers.int.new(CAP_LAYER)
    return bm


class Chunks:
    """Fast exact cutting of dense sources. Each cell is first clipped out of a box (cheap) to learn which of
    its planes actually bound it and how far it reaches. The real mesh is then cut only by those planes,
    starting from the smallest closed block of the source that holds the cell. Blocks nest: level L splits
    each axis into overlapping spans 1/2^L across at 1/2^(L+1) steps, and a block is sliced (and capped) out
    of its parent one axis at a time. The block's caps lie outside the cell and get clipped away, so pieces
    are the same as cutting the whole mesh. Cells are visited in key order so only one chain of blocks is
    held at a time."""

    def __init__(self, bm):
        self.src = bm
        co = np.array([v.co[:] for v in bm.verts])
        self.lo, self.hi = co.min(0), co.max(0)
        self.ext = np.maximum(self.hi - self.lo, 1e-9)
        self.margin = 1e-3 * float(self.ext.max()) + 1e-6
        self.levels = int(np.clip(np.ceil(np.log(max(len(bm.faces), 1) / 2000.0) / np.log(8.0)), 1, 5))
        self.cache = {}

    def free(self):
        for bm in self.cache.values():
            bm.free()
        self.cache.clear()

    def _span(self, a, L, j):
        stride = self.ext[a] / 2 ** (L + 1)
        s0 = self.lo[a] + j * stride
        return (self.lo[a] - 1.0 if j == 0 else s0), (self.hi[a] + 1.0 if j == 2 ** (L + 1) - 2 else s0 + 2 * stride)

    def _slice(self, parent, axis, a, b):
        bm = parent.copy()
        no = np.eye(3)[axis]
        for co, n in ((a, -no), (b, no)):
            if not bm.verts or (n[axis] < 0 and co <= self.lo[axis]) or (n[axis] > 0 and co >= self.hi[axis]):
                continue
            p = np.zeros(3)
            p[axis] = co
            res = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-6,
                                         plane_co=Vector(p), plane_no=Vector(n), clear_outer=True)
            cut = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge) and e.is_valid]
            if cut:
                bmesh.ops.holes_fill(bm, edges=cut, sides=0)
        out = bm.copy()
        bm.free()
        return out

    def block(self, key):
        """Closed block for key (a chain of (axis, level, span) slices); drops cached blocks off the chain."""
        if not key:
            return self.src
        for k in [k for k in self.cache if k != key[:len(k)]]:
            self.cache.pop(k).free()
        if key not in self.cache:
            a, L, j = key[-1]
            self.cache[key] = self._slice(self.block(key[:-1]), a, *self._span(a, L, j))
        return self.cache[key]

    def plan(self, cell):
        """(block key, bounding planes) of a cell, or None when it misses the object's box."""
        planes = list(cell.get("box", [])) + list(cell["planes"])
        bm = _box_bmesh(self.lo - self.margin, self.hi + self.margin)
        cap = bm.faces.layers.int[CAP_LAYER]
        site = cell["site"]
        order = sorted(range(len(planes)), key=lambda i: abs((planes[i][0] - site).dot(planes[i][1])))
        for i in order:
            co, no = planes[i]
            vs = [(v.co - co).dot(no) for v in bm.verts]
            if not vs or min(vs) >= -EPS:
                bm.free()
                return None
            if max(vs) <= EPS:
                continue
            res = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-6,
                                         plane_co=co, plane_no=no, clear_outer=True)
            cut = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge) and e.is_valid]
            for f in bmesh.ops.holes_fill(bm, edges=cut, sides=0)["faces"]:
                f[cap] = i + 1
        used = {f[cap] - 1 for f in bm.faces if f[cap] > 0}
        used = [i for i in order if i in used]
        co = np.array([v.co[:] for v in bm.verts])
        bm.free()
        lo, hi = co.min(0) - self.margin, co.max(0) + self.margin
        key = []
        for L in range(1, self.levels + 1):
            for a in range(3):
                j = int(np.clip((lo[a] - self.lo[a]) // (self.ext[a] / 2 ** (L + 1)), 0, 2 ** (L + 1) - 2))
                s0, s1 = self._span(a, L, j)
                if s0 <= lo[a] and hi[a] <= s1:
                    key.append((a, L, j))
        return tuple(key), [planes[i] for i in used]

    def cut(self, key, planes, keys, interior_mat):
        """The piece: the block clipped by the cell's bounding planes, caps tagged like cut_cell."""
        bm = self.block(key).copy()
        cap = bm.faces.layers.int[CAP_LAYER]
        for co, no in planes:
            if not bm.faces:
                break
            res = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-6,
                                         plane_co=co, plane_no=no, clear_outer=True)
            cut = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge) and e.is_valid]
            if not cut:
                continue
            pid = keys.get(co, no) + 1
            for f in bmesh.ops.holes_fill(bm, edges=cut, sides=0)["faces"]:
                f[cap] = pid
                f.material_index = interior_mat
                f.smooth = False
        if len(bm.faces) < 4:
            bm.free()
            return None
        out = bm.copy()
        bm.free()
        return out


def _box_bmesh(lo, hi):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    c, s = (np.asarray(lo) + hi) / 2, np.asarray(hi) - lo
    for v in bm.verts:
        v.co = Vector(c + np.asarray(v.co) * s)
    bm.faces.layers.int.new(CAP_LAYER)
    return bm


def bounds(bm):
    co = np.array([v.co[:] for v in bm.verts])
    return co.min(0), co.max(0)


class Inside:
    """Point-in-closed-mesh test via a backface ray hit."""

    def __init__(self, bm):
        self.bvh = BVHTree.FromBMesh(bm)
        self.dir = Vector((0.5773, 0.5774, 0.5772)).normalized()

    def __call__(self, p):
        hit = self.bvh.ray_cast(Vector(p), self.dir)
        return hit[0] is not None and hit[1].dot(self.dir) > 0.0


# --------------------------------------------------------------------------- patterns

def _sample_inside(rng, inside, lo, hi, n, center=None, sigma=None, tries=40, density=None):
    out = []
    for _ in range(n * tries):
        if len(out) >= n:
            break
        if center is None:
            p = lo + rng.random(3) * (hi - lo)
        else:
            p = center + rng.normal(0.0, sigma, 3)
            if np.any(p < lo) or np.any(p > hi):
                continue
        if density is not None and rng.random() > density(p):
            continue
        if inside(p):
            out.append(p)
    return out


def _voronoi_cells(sites, metric):
    """Cells as plane lists. Anisotropic metric keeps cells convex (linear map)."""
    P = np.asarray(sites, dtype=np.float64)
    n = len(P)
    M = np.asarray(metric, dtype=np.float64)
    Q = P * np.sqrt(M)
    d2 = ((Q[:, None, :] - Q[None, :, :]) ** 2).sum(-1)
    order = np.argsort(d2, axis=1)[:, 1:]
    cells = []
    for i in range(n):
        planes = []
        for j in order[i]:
            nrm = M * (P[j] - P[i])
            ln = np.linalg.norm(nrm)
            if ln < 1e-12:
                continue
            planes.append((Vector((P[i] + P[j]) * 0.5), Vector(nrm / ln)))
        cells.append({"site": Vector(P[i]), "planes": planes})
    return cells


def _thin_axes(lo, hi):
    ext = hi - lo
    t = int(np.argmin(ext))
    rest = [a for a in range(3) if a != t]
    return t, rest


def impact_point(lo, hi, uvw):
    return lo + (hi - lo) * np.asarray(uvw, dtype=np.float64)


def build_cells(bm, cfg):
    rng = np.random.default_rng(cfg["seed"])
    lo, hi = bounds(bm)
    inside = Inside(bm)
    impact = impact_point(lo, hi, cfg["impact_uvw"])
    pattern = cfg["pattern"]

    if pattern == "BRICK":
        return _brick_cells(rng, lo, hi, impact, cfg), impact

    if pattern == "GLASS":
        t, (a, b) = _thin_axes(lo, hi)
        mid = 0.5 * (lo[t] + hi[t])
        rmax = float(np.linalg.norm(np.maximum(np.abs(hi - impact), np.abs(impact - lo))[[a, b]]))
        rings, spokes = cfg["glass_rings"], cfg["glass_spokes"]
        r0 = max(cfg["cluster_radius_m"], 1e-3)
        g = (rmax / r0) ** (1.0 / max(rings - 1, 1))
        radii = [0.0] + [r0 * g ** k for k in range(rings)]
        sites = []
        for _ in range(max(3, spokes // 3)):
            ang = rng.random() * math.tau
            rr = rng.random() * r0 * 0.6
            sites.append((ang, rr))
        base_angles = np.sort(rng.random(spokes) * math.tau)
        for k in range(1, len(radii) - 1):
            r_mid = 0.5 * (radii[k] + radii[k + 1]) * (1.0 + 0.15 * rng.normal())
            for s in range(spokes):
                nxt = base_angles[(s + 1) % spokes] + (math.tau if s == spokes - 1 else 0.0)
                ang = 0.5 * (base_angles[s] + nxt) + 0.08 * rng.normal()
                sites.append((ang, r_mid))
        pts = []
        for ang, rr in sites:
            p = impact.copy()
            p[t] = mid
            p[a] += rr * math.cos(ang)
            p[b] += rr * math.sin(ang)
            if np.all(p >= lo - 1e-4) and np.all(p <= hi + 1e-4):
                pts.append(p)
        return _voronoi_cells(pts, (1.0, 1.0, 1.0)), impact

    n = max(2, int(cfg["num_pieces"]))
    n_c = int(round(n * cfg["impact_cluster"]))
    pts = _sample_inside(rng, inside, lo, hi, n_c, center=impact, sigma=cfg["cluster_radius_m"] * 0.5)
    pts += _sample_inside(rng, inside, lo, hi, n - len(pts), density=_field_density(cfg))
    metric = np.ones(3)
    if pattern == "WOOD":
        grain = int(np.argmax(hi - lo))
        metric[grain] = 1.0 / max(cfg["grain_stretch"], 1.0) ** 2
    return _voronoi_cells(pts, metric), impact


def _field_density(cfg):
    """Seed acceptance from the Aether Field: denser (smaller pieces) where it is high."""
    w = cfg.get("seed_field")
    if w is None:
        return None
    s = cfg.get("field_strength", 1.0)
    return lambda p: max(0.08, 1.0 - s + w(p))


MAX_BRICKS = 600


def _brick_cells(rng, lo, hi, impact, cfg):
    t, rest = _thin_axes(lo, hi)
    z = 2 if 2 in rest else rest[-1]
    h = [a for a in rest if a != z][0]
    bl, _, bh = cfg["brick_size_m"]
    # real bricks on a building-sized object would be hundreds of thousands of cuts: grow them to fit
    count = ((hi[z] - lo[z]) / bh) * ((hi[h] - lo[h]) / bl)
    if count > MAX_BRICKS:
        k = math.sqrt(count / MAX_BRICKS)
        bl, bh = bl * k, bh * k
        cfg["note"] = f"bricks scaled x{k:.3g} to stay under {MAX_BRICKS} pieces"
    cells = []
    rows = max(1, int(round((hi[z] - lo[z]) / bh)))
    bh = (hi[z] - lo[z]) / rows
    ax_h, ax_z = np.eye(3)[h], np.eye(3)[z]
    for r in range(rows):
        z0, z1 = lo[z] + r * bh, lo[z] + (r + 1) * bh
        x = lo[h] - (0.5 * bl if r % 2 else 0.0)
        while x < hi[h] - 1e-6:
            x0, x1 = max(x, lo[h]), min(x + bl, hi[h])
            x += bl
            if x1 - x0 < 0.15 * bl:
                continue
            box = []
            if x1 < hi[h] - 1e-6:
                box.append((Vector(ax_h * x1), Vector(ax_h)))
            if x0 > lo[h] + 1e-6:
                box.append((Vector(ax_h * x0), Vector(-ax_h)))
            if z1 < hi[z] - 1e-6:
                box.append((Vector(ax_z * z1), Vector(ax_z)))
            if z0 > lo[z] + 1e-6:
                box.append((Vector(ax_z * z0), Vector(-ax_z)))
            c = np.zeros(3)
            c[h], c[z], c[t] = 0.5 * (x0 + x1), 0.5 * (z0 + z1), 0.5 * (lo[t] + hi[t])
            dist = np.linalg.norm((c - impact)[[h, z]])
            fw = cfg.get("seed_field")
            if dist < cfg["cluster_radius_m"] * cfg["impact_cluster"] * 2.0 or (fw is not None and fw(c) > 0.5):
                k = 2 + int(rng.integers(0, 3))
                bmin = c.copy(); bmax = c.copy()
                bmin[h], bmin[z], bmin[t] = x0, z0, lo[t]
                bmax[h], bmax[z], bmax[t] = x1, z1, hi[t]
                sub = [bmin + rng.random(3) * (bmax - bmin) for _ in range(k)]
                for sc in _voronoi_cells(sub, (1.0, 1.0, 1.0)):
                    sc["box"] = box
                    cells.append(sc)
            else:
                cells.append({"site": Vector(c), "planes": [], "box": box})
    return cells


# --------------------------------------------------------------------------- cutting

class PlaneKeys:
    """Canonical ids so both sides of a shared cut agree on plane & normal sign."""

    def __init__(self):
        self.ids = {}
        self.normals = []
        self.points = []

    def get(self, co, no):
        n = Vector(no)
        for c in n:
            if abs(c) > 1e-6:
                if c < 0:
                    n = -n
                break
        d = n.dot(co)
        key = (round(n.x, 4), round(n.y, 4), round(n.z, 4), round(d, 4))
        idx = self.ids.get(key)
        if idx is None:
            idx = len(self.normals)
            self.ids[key] = idx
            self.normals.append(n)
            self.points.append(n * d)
        return idx


def cut_cell(src, cell, keys, interior_mat, owned=False):
    """Clip a copy of the source (or the source itself when `owned`) by the cell's half-spaces.

    Voronoi planes are visited nearest-first; once a bisector lies farther from the
    site than every remaining vertex, no later plane can cut, so the cell is exact.
    """
    bm = src if owned else src.copy()
    cap = bm.faces.layers.int[CAP_LAYER]
    site = cell["site"]
    box = [(co, no, False) for co, no in cell.get("box", [])]
    vor = [(co, no, True) for co, no in sorted(cell["planes"], key=lambda p: abs((p[0] - site).dot(p[1])))]
    for co, no, is_vor in box + vor:
        if not bm.verts:
            break
        if is_vor:
            rmax = max((v.co - site).length for v in bm.verts)
            if abs((co - site).dot(no)) > rmax + EPS:
                break
        ds = [(v.co - co).dot(no) for v in bm.verts]
        if max(ds) <= EPS:
            continue
        if min(ds) >= -EPS:
            bm.free()
            return None
        res = bmesh.ops.bisect_plane(
            bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-6,
            plane_co=co, plane_no=no, clear_outer=True)
        cut_edges = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge) and e.is_valid]
        if not cut_edges:
            continue
        pid = keys.get(co, no) + 1
        for f in bmesh.ops.holes_fill(bm, edges=cut_edges, sides=0)["faces"]:
            f[cap] = pid
            f.material_index = interior_mat
            f.smooth = False
    if len(bm.faces) < 4:
        bm.free()
        return None
    # the clipped copy keeps memory pools sized for the whole source: hundreds of pieces of a dense mesh
    # would hold gigabytes, so keep a right-sized copy
    out = bm.copy()
    bm.free()
    return out


def mass_props(bm):
    tris = bm.calc_loop_triangles()
    if not tris:
        return 0.0, Vector()
    v = np.array([[l.vert.co[:] for l in t] for t in tris])
    vol6 = np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2]))
    vol = vol6.sum() / 6.0
    if abs(vol) < 1e-12:
        return 0.0, Vector(v.reshape(-1, 3).mean(0))
    com = (vol6[:, None] * v.sum(1)).sum(0) / (4.0 * vol6.sum())
    return float(abs(vol)), Vector(com)


def cap_patches(bm, keys):
    """Per plane id: area, area-weighted centroid, in-plane 2D bbox."""
    cap = bm.faces.layers.int[CAP_LAYER]
    out = {}
    for f in bm.faces:
        pid = f[cap]
        if pid <= 0:
            continue
        a = f.calc_area()
        if a < 1e-9:
            continue
        rec = out.setdefault(pid - 1, {"area": 0.0, "c": Vector(), "pts": []})
        rec["area"] += a
        rec["c"] += f.calc_center_median() * a
        rec["pts"].extend(v.co.copy() for v in f.verts)
    for pid, rec in out.items():
        rec["c"] /= max(rec["area"], 1e-12)
        n = keys.normals[pid]
        u = n.orthogonal().normalized()
        w = n.cross(u)
        uv = np.array([(p.dot(u), p.dot(w)) for p in rec["pts"]])
        rec["box"] = (uv.min(0), uv.max(0))
        rec["basis"] = (u, w)
        del rec["pts"]
    return out


def find_bonds(pieces, keys):
    by_plane = {}
    for i, pc in enumerate(pieces):
        for pid, rec in pc["patches"].items():
            side = (pc["com"] - keys.points[pid]).dot(keys.normals[pid]) > 0.0
            by_plane.setdefault(pid, ([], []))[int(side)].append((i, rec))
    bonds = []
    for pid, (neg, pos) in by_plane.items():
        n = keys.normals[pid]
        for i, ra in neg:
            for j, rb in pos:
                lo = np.maximum(ra["box"][0], rb["box"][0])
                hi = np.minimum(ra["box"][1], rb["box"][1])
                ov = np.prod(np.clip(hi - lo, 0.0, None))
                if ov < 1e-6:
                    continue
                area = min(ov, ra["area"], rb["area"])
                u, w = ra["basis"]
                mid = 0.5 * (lo + hi)
                c = u * mid[0] + w * mid[1] + keys.points[pid]
                bonds.append((i, j, float(area), c))
    return bonds


# --------------------------------------------------------------------------- jagged interiors

def _fbm(p, octaves=4):
    s, amp, tot = 0.0, 1.0, 0.0
    for _ in range(octaves):
        s += amp * noise.noise(p, noise_basis="PERLIN_ORIGINAL")
        tot += amp
        amp *= 0.5
        p = p * 2.03
    return s / tot


def jag_interior(bm, keys, amp, freq, detail, seed):
    """Refine cut faces and return per-vertex displacement (world-consistent across seams)."""
    cap = bm.faces.layers.int[CAP_LAYER]
    if amp <= 0.0:
        return None
    caps = [f for f in bm.faces if f[cap] > 0]
    if not caps:
        return None
    bmesh.ops.triangulate(bm, faces=caps, quad_method="BEAUTY", ngon_method="BEAUTY")
    for _ in range(4):
        caps = [f for f in bm.faces if f[cap] > 0]
        long_edges = {e for f in caps for e in f.edges if e.calc_length() > detail}
        if not long_edges:
            break
        bmesh.ops.subdivide_edges(bm, edges=list(long_edges), cuts=1, use_grid_fill=True)
        tri = [f for f in bm.faces if f[cap] > 0 and len(f.verts) > 3]
        if tri:
            bmesh.ops.triangulate(bm, faces=tri)
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()

    plane_of = {}
    fixed = set()
    for v in bm.verts:
        pids = {f[cap] for f in v.link_faces}
        if 0 in pids or len(pids) != 1 or v.is_boundary:
            fixed.add(v.index)
        else:
            plane_of[v.index] = next(iter(pids)) - 1
    ring = {i: 0 for i in fixed}
    frontier = list(fixed)
    for r in (1, 2):
        nxt = []
        for i in frontier:
            for e in bm.verts[i].link_edges:
                o = e.other_vert(bm.verts[i]).index
                if o not in ring:
                    ring[o] = r
                    nxt.append(o)
        frontier = nxt
    off = Vector((seed * 13.17, seed * 7.31, seed * 3.77))
    disp = np.zeros((len(bm.verts), 3))
    for i, pid in plane_of.items():
        w = min(ring.get(i, 3), 2) / 2.0
        if w <= 0.0:
            continue
        p = bm.verts[i].co
        disp[i] = np.array(keys.normals[pid]) * amp * w * _fbm(p * freq + off)
    return disp


# --------------------------------------------------------------------------- pipeline

def fracture(bm_src, cfg, interior_mat, progress=None):
    random.seed(cfg["seed"])
    cells, impact = build_cells(bm_src, cfg)
    keys = PlaneKeys()
    pieces = []
    chunks = Chunks(bm_src) if len(bm_src.faces) > DENSE else None
    if chunks is None:
        cut = ((cell, cut_cell(bm_src, cell, keys, interior_mat)) for cell in cells)
    else:
        plans = [(i, p) for i, p in enumerate(map(chunks.plan, cells)) if p is not None]
        plans.sort(key=lambda ip: ip[1][0])
        done = {}
        for n, (i, (k, planes)) in enumerate(plans):
            done[i] = chunks.cut(k, planes, keys, interior_mat)
            if progress:
                progress(n / len(plans))
        cut = ((cells[i], done[i]) for i in sorted(done))
    for n, (cell, bm) in enumerate(cut):
        if progress and chunks is None:
            progress(n / len(cells))
        if bm is None:
            continue
        vol, com = mass_props(bm)
        if vol < 1e-8:
            bm.free()
            continue
        pieces.append({"bm": bm, "vol": vol, "com": com, "patches": cap_patches(bm, keys)})
    if chunks is not None:
        chunks.free()
    bonds = find_bonds(pieces, keys)
    # interior noise is tuned in metres for objects about a metre across: on a building it would subdivide
    # every cut face hundreds of times over, on a tiny object the bumps would be bigger than the pieces
    lo, hi = bounds(bm_src)
    size = float(max(hi - lo))
    detail = min(max(cfg["detail_m"], size / 60.0), max(size / 8.0, 1e-4))
    amp = min(cfg["noise_amp_m"], 0.02 * size)
    freq = cfg["noise_freq"] * (cfg["noise_amp_m"] / amp if amp > 0 else 1.0)
    if detail > cfg["detail_m"]:
        freq = min(freq, 0.5 / detail)
    for pc in pieces:
        pc["disp"] = jag_interior(pc["bm"], keys, amp, freq, detail, cfg["seed"])
    return pieces, bonds, Vector(impact)
