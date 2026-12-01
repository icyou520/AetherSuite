"""Geometry files: native OBJ / PLY / STL readers, lossless .aprgeo (npz) cache files, Blender importer fallback."""

import os
import re

import bpy
import numpy as np

from .geo import Geo

NATIVE_READ = (".obj", ".ply", ".stl", ".aprgeo", ".npz")
NATIVE_WRITE = (".obj", ".ply", ".aprgeo")
IMPORTERS = {
    ".abc": ("wm.alembic_import", {}),
    ".usd": ("wm.usd_import", {}), ".usda": ("wm.usd_import", {}), ".usdc": ("wm.usd_import", {}),
    ".usdz": ("wm.usd_import", {}),
    ".fbx": ("import_scene.fbx", {}),
    ".glb": ("import_scene.gltf", {}), ".gltf": ("import_scene.gltf", {}),
}


def expand(path, frame, node_name="", hip=None):
    """Path variables: $F, $F4, ${F4}, $FF, $HIP, $JOB, $OS, $T (fps 24 assumed for $T only)."""
    hip = hip or (os.path.dirname(bpy.data.filepath) if bpy.data.filepath else bpy.app.tempdir)
    f = float(frame)

    def rep(m):
        name = m.group(1) or m.group(2)
        if name in ("HIP", "JOB"):
            return hip
        if name == "OS":
            return node_name
        if name == "FF":
            return f"{f:g}"
        if name == "T":
            return f"{f / 24.0:g}"
        mm = re.fullmatch(r"F(\d?)", name)
        if mm:
            w = int(mm.group(1) or 0)
            return str(int(round(f))).zfill(w)
        return m.group(0)
    out = re.sub(r"\$\{([A-Z]+\d?)\}|\$([A-Z]+\d?)", rep, path or "")
    return bpy.path.abspath(out) if out.startswith("//") else os.path.expanduser(out)


def is_time_dependent(path):
    return bool(re.search(r"\$\{?F", path or ""))


# --------------------------------------------------------------------- read
def read(path):
    ext = os.path.splitext(path)[1].lower()
    if not os.path.exists(path):
        raise FileNotFoundError(f"file not found: {path}")
    if ext == ".obj":
        return read_obj(path)
    if ext == ".ply":
        return read_ply(path)
    if ext == ".stl":
        return read_stl(path)
    if ext in (".aprgeo", ".npz"):
        return read_aprgeo(path)
    if ext in IMPORTERS:
        return read_with_importer(path, ext)
    raise ValueError(f"unsupported file type '{ext}'")


def read_obj(path):
    with open(path, "r", errors="replace") as fh:
        lines = fh.read().splitlines()
    V, VT, VN, faces, fcls, ftex, fnor, groups, mats, fmat = [], [], [], [], [], [], [], {}, [], []
    cur_groups, cur_mat = [], -1
    for ln in lines:
        if not ln or ln[0] == "#":
            continue
        parts = ln.split()
        if not parts:
            continue
        t = parts[0]
        if t == "v":
            V.append([float(x) for x in parts[1:4]])
        elif t == "vt":
            VT.append([float(x) for x in parts[1:3]] + [0.0] * (2 - len(parts[1:3])))
        elif t == "vn":
            VN.append([float(x) for x in parts[1:4]])
        elif t in ("f", "l"):
            idx, tex, nor = [], [], []
            for p in parts[1:]:
                s = p.split("/")
                idx.append(int(s[0]))
                tex.append(int(s[1]) if len(s) > 1 and s[1] else 0)
                nor.append(int(s[2]) if len(s) > 2 and s[2] else 0)
            faces.append(idx)
            ftex.append(tex)
            fnor.append(nor)
            fcls.append(t == "f")
            for gname in cur_groups:
                groups.setdefault(gname, []).append(len(faces) - 1)
            fmat.append(cur_mat)
        elif t in ("g", "o"):
            cur_groups = [re.sub(r"\W", "_", x) for x in parts[1:]] or []
        elif t == "usemtl":
            nm = " ".join(parts[1:])
            if nm not in mats:
                mats.append(nm)
            cur_mat = mats.index(nm)
    nv = len(V)
    P = np.array(V, np.float32).reshape(-1, 3)

    def fix(i, n):
        return i - 1 if i > 0 else n + i
    prims = [[fix(i, nv) for i in f] for f in faces]
    g = Geo(P, prims, closed=np.array(fcls, bool))
    if VT and any(any(t) for t in ftex):
        vt = np.array(VT, np.float32)
        ti = np.array([fix(i, len(VT)) if i else 0 for f in ftex for i in f], np.int64)
        g.vertex["uv"] = vt[np.clip(ti, 0, len(vt) - 1)]
    if VN and any(any(t) for t in fnor):
        vn = np.array(VN, np.float32)
        ni = np.array([fix(i, len(VN)) if i else 0 for f in fnor for i in f], np.int64)
        g.vertex["N"] = vn[np.clip(ni, 0, len(vn) - 1)]
    n = g.nprims
    for gname, ids in groups.items():
        m = np.zeros(n, bool)
        m[ids] = True
        g.rgroups[gname] = m
    if mats:
        g.detail["materials"] = np.array(mats, object)
        g.prim["material_index"] = np.array(fmat, np.int32)
    return g


_PLY_T = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2",
          "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4",
          "double": "f8", "float64": "f8"}


def read_ply(path):
    with open(path, "rb") as fh:
        data = fh.read()
    end = data.find(b"end_header")
    head = data[:end].decode("ascii", "replace").splitlines()
    body_start = data.find(b"\n", end) + 1
    fmt, elements = "ascii", []
    for ln in head:
        p = ln.split()
        if not p:
            continue
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            elements.append([p[1], int(p[2]), []])
        elif p[0] == "property" and elements:
            if p[1] == "list":
                elements[-1][2].append((p[4], "list", _PLY_T[p[2]], _PLY_T[p[3]]))
            else:
                elements[-1][2].append((p[2], _PLY_T[p[1]]))
    out = {}
    if fmt == "ascii":
        tokens = data[body_start:].split()
        pos = 0
        for name, count, props in elements:
            if all(len(pr) == 2 for pr in props):
                k = len(props)
                arr = np.array(tokens[pos:pos + count * k], np.float64).reshape(count, k)
                pos += count * k
                out[name] = {pr[0]: arr[:, j] for j, pr in enumerate(props)}
            else:
                lists = []
                for _ in range(count):
                    for pr in props:
                        if len(pr) > 2:
                            c = int(tokens[pos])
                            lists.append([int(x) for x in tokens[pos + 1:pos + 1 + c]])
                            pos += 1 + c
                        else:
                            pos += 1
                out[name] = {"__lists": lists}
    else:
        bo = "<" if "little" in fmt else ">"
        pos = body_start
        for name, count, props in elements:
            if all(len(pr) == 2 for pr in props):
                dt = np.dtype([(pr[0], bo + pr[1]) for pr in props])
                arr = np.frombuffer(data, dt, count, pos)
                pos += dt.itemsize * count
                out[name] = {pr[0]: arr[pr[0]].astype(np.float64) for pr in props}
            else:
                lst = [pr for pr in props if len(pr) > 2][0]
                ct, it = np.dtype(bo + lst[2]), np.dtype(bo + lst[3])
                first = int(np.frombuffer(data, ct, 1, pos)[0]) if count else 0
                fields = [(pr[0], bo + pr[1]) if len(pr) == 2 else ("__n", ct.str) for pr in props]
                fields = [f if f[0] != "__n" else f for f in fields]
                uniform = len(props) == 1
                lists = None
                if uniform and count:
                    dt = np.dtype([("__n", ct), ("__v", it, (first,))])
                    if pos + dt.itemsize * count <= len(data):
                        arr = np.frombuffer(data, dt, count, pos)
                        if np.all(arr["__n"] == first):
                            lists = arr["__v"].astype(np.int64)
                            pos += dt.itemsize * count
                if lists is None:
                    lists = []
                    for _ in range(count):
                        for pr in props:
                            if len(pr) > 2:
                                c = int(np.frombuffer(data, ct, 1, pos)[0])
                                pos += ct.itemsize
                                lists.append(np.frombuffer(data, it, c, pos).astype(np.int64).tolist())
                                pos += it.itemsize * c
                            else:
                                pos += np.dtype(pr[1]).itemsize
                out[name] = {"__lists": lists}
    v = out.get("vertex", {})
    P = np.stack([v.get("x", []), v.get("y", []), v.get("z", [])], 1).astype(np.float32) if v else np.zeros((0, 3))
    faces = out.get("face", {}).get("__lists", [])
    g = Geo(P, faces if not isinstance(faces, np.ndarray) else faces)
    if "nx" in v:
        g.point["N"] = np.stack([v["nx"], v["ny"], v["nz"]], 1).astype(np.float32)
    for r, gg, b in (("red", "green", "blue"), ("r", "g", "b")):
        if r in v:
            c = np.stack([v[r], v[gg], v[b]], 1)
            g.point["Cd"] = (c / 255.0 if c.max(initial=0) > 1.0 else c).astype(np.float32)
            break
    for u, w in (("s", "t"), ("u", "v"), ("texture_u", "texture_v")):
        if u in v:
            g.point["uv"] = np.stack([v[u], v[w]], 1).astype(np.float32)
            break
    return g


def read_stl(path):
    with open(path, "rb") as fh:
        data = fh.read()
    tri = None
    if len(data) >= 84:
        n = int(np.frombuffer(data, "<u4", 1, 80)[0])
        if 84 + n * 50 == len(data):
            dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            tri = np.frombuffer(data, dt, n, 84)["v"].reshape(-1, 3)
    if tri is None:
        txt = data.decode("ascii", "replace")
        nums = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", txt)
        tri = np.array(nums, np.float32).reshape(-1, 3)
    uniq, inv = np.unique(tri, axis=0, return_inverse=True)
    return Geo(uniq.astype(np.float32), inv.reshape(-1, 3))


def read_aprgeo(path):
    z = np.load(path, allow_pickle=False)
    g = Geo(z["P"])
    g.starts, g.verts, g.closed = z["starts"].astype(np.int64), z["verts"].astype(np.int64), z["closed"].astype(bool)
    for key in z.files:
        if ":" not in key:
            continue
        cls, name = key.split(":", 1)
        a = z[key]
        if a.dtype.kind == "U":
            a = a.astype(object)
        if cls in ("point", "vertex", "prim", "detail"):
            getattr(g, cls)[name] = a
        elif cls == "pgroup":
            g.pgroups[name] = a.astype(bool)
        elif cls == "rgroup":
            g.rgroups[name] = a.astype(bool)
    return g


def read_with_importer(path, ext):
    op_name, kw = IMPORTERS[ext]
    mod, fn = op_name.split(".")
    op = getattr(getattr(bpy.ops, mod), fn)
    before = set(bpy.data.objects)
    try:
        op(filepath=path, **kw)
    except Exception as e:
        raise RuntimeError(f"Blender importer failed: {e}")
    new = [o for o in bpy.data.objects if o not in before]
    from . import meshio
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        geos = [meshio.from_object(o, dg, world=True) for o in new if o.type in ("MESH", "CURVE", "SURFACE", "FONT")]
        return Geo.merge(geos)
    finally:
        for o in new:
            data = o.data
            bpy.data.objects.remove(o)
            if isinstance(data, bpy.types.Mesh) and data.users == 0:
                bpy.data.meshes.remove(data)


# --------------------------------------------------------------------- write
def write(g, path):
    ext = os.path.splitext(path)[1].lower()
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    if ext == ".obj":
        return write_obj(g, path)
    if ext == ".ply":
        return write_ply(g, path)
    if ext in (".aprgeo", ".npz"):
        return write_aprgeo(g, path)
    raise ValueError(f"cannot write '{ext}' (use .aprgeo, .obj or .ply)")


def write_aprgeo(g, path):
    arrays = {"P": g.P, "starts": g.starts, "verts": g.verts, "closed": g.closed}
    for cls in ("point", "vertex", "prim", "detail"):
        for k, v in getattr(g, cls).items():
            a = np.asarray(v)
            arrays[f"{cls}:{k}"] = a.astype(str) if a.dtype == object else a
    for k, v in g.pgroups.items():
        arrays[f"pgroup:{k}"] = v
    for k, v in g.rgroups.items():
        arrays[f"rgroup:{k}"] = v
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def write_obj(g, path):
    out = [f"# Aether Procedural  points {g.npoints}  prims {g.nprims}"]
    out.extend(f"v {p[0]:.6g} {p[1]:.6g} {p[2]:.6g}" for p in g.P)
    uv = g.vertex.get("uv")
    if uv is not None:
        out.extend(f"vt {t[0]:.6g} {t[1]:.6g}" for t in uv)
    sizes = g.sizes()
    for i in range(g.nprims):
        s, e = g.starts[i], g.starts[i + 1]
        tag = "f" if g.closed[i] else "l"
        if uv is not None and g.closed[i]:
            out.append(tag + " " + " ".join(f"{g.verts[j] + 1}/{j + 1}" for j in range(s, e)))
        else:
            out.append(tag + " " + " ".join(str(v + 1) for v in g.verts[s:e]))
    del sizes
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")


def write_ply(g, path):
    closed = g.closed & (g.sizes() >= 3)
    keep = np.where(closed)[0]
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {g.npoints}",
            "property float x", "property float y", "property float z"]
    cd = g.point.get("Cd")
    if cd is not None:
        head += ["property uchar red", "property uchar green", "property uchar blue"]
    head += [f"element face {len(keep)}", "property list uchar int vertex_indices", "end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode("ascii"))
        if cd is not None:
            dt = np.dtype([("p", "<f4", 3), ("c", "u1", 3)])
            arr = np.empty(g.npoints, dt)
            arr["p"] = g.P
            arr["c"] = np.clip(np.asarray(cd)[:, :3] * 255, 0, 255).astype(np.uint8)
            fh.write(arr.tobytes())
        else:
            fh.write(g.P.astype("<f4").tobytes())
        sizes = g.sizes()
        for i in keep:
            s, e = g.starts[i], g.starts[i + 1]
            fh.write(np.uint8(sizes[i]).tobytes() + g.verts[s:e].astype("<i4").tobytes())
