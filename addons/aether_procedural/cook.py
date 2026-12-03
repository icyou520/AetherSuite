"""Cook engine: pull-based evaluation from display/render flags, per-node cache keyed by evaluated parameters."""

import hashlib
import os
import time
import traceback

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Matrix

from . import meshio
from .geo import Geo
from .trees import TREE, Inputs

COLLECTION = "Aether Procedural"
INTERNAL = "APR Internal"


class NodeError(Exception):
    pass


class CookCancelled(NodeError):
    """Raised when a heavy cook is cancelled by the user."""


class Entry:
    __slots__ = ("key", "geo", "ms", "error", "warnings", "time_dep", "cooks", "stamp")

    def __init__(self):
        self.key, self.geo, self.ms, self.error, self.warnings = None, None, 0.0, "", []
        self.time_dep, self.cooks, self.stamp = False, 0, 0.0


CACHE = {}
WRITTEN = {}
REFS = {"objects": set(), "trees": set()}
VERSIONS = {}
TEMPLATES = []
STATE = {
    "pending": False, "cooking": False, "last": 0.0, "cooks": 0,
    "auto_cook": True, "dirty": False,
    "cancel": False, "progress": 0.0, "active_node": "", "total_ms": 0.0,
}


def request_cancel():
    """Request cooperative cancellation of the currently running cook."""
    STATE["cancel"] = True


def clear_cancel():
    STATE["cancel"] = False


def check_cancel():
    """Check inside heavy iterative geometry and dynamics nodes; raises CookCancelled if cancelled."""
    if STATE.get("cancel"):
        raise CookCancelled("Cook cancelled")


def set_progress(fraction, label=""):
    """Report live cook progress (0..1) to Blender's window manager and HUD."""
    frac = max(0.0, min(1.0, float(fraction)))
    STATE["progress"] = frac
    if label:
        STATE["active_node"] = str(label)
    wm = getattr(bpy.context, "window_manager", None) if bpy.context else None
    if wm is not None:
        try:
            wm.progress_update(int(frac * 100))
        except Exception:
            pass


def cook_profile(tree=None):
    """Return sorted performance entries [(node, ms, cooks, error, pts, prims)] for `tree` (or all trees)."""
    rows = []
    trees = [tree] if tree is not None else [t for t in bpy.data.node_groups if t.bl_idname == TREE]
    for t in trees:
        if t is None:
            continue
        for n in t.nodes:
            e = entry(n)
            if e is None:
                continue
            pts = e.geo.npoints if e.geo is not None else 0
            prims = e.geo.nprims if e.geo is not None else 0
            rows.append((n, float(e.ms), int(e.cooks), e.error, pts, prims))
    rows.sort(key=lambda r: r[1], reverse=True)
    return rows


def nid(node):
    return (node.id_data.as_pointer(), node.name)


def entry(node):
    try:
        return CACHE.get(nid(node))
    except ReferenceError:
        return None


def forget(node):
    try:
        CACHE.pop(nid(node), None)
    except ReferenceError:
        pass


# --------------------------------------------------------------------- context
class Ctx:
    def __init__(self, scene=None, frame=None, depsgraph=None):
        self.scene = scene or bpy.context.scene
        self.frame = float(self.scene.frame_current + self.scene.frame_subframe) if frame is None else float(frame)
        r = self.scene.render
        self.fps = r.fps / r.fps_base if r.fps_base else 24.0
        self.depsgraph = depsgraph
        self.hip = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else bpy.app.tempdir
        self.stack = []
        self.current = {}
        self.subnet = []
        self.loop = []
        self.solver_prev = None
        self.keys = {}
        self.used_time = False

    def dg(self):
        if self.depsgraph is None:
            self.depsgraph = bpy.context.evaluated_depsgraph_get()
        return self.depsgraph

    def inputs_of(self, node, i):
        ins = self.current.get(nid(node))
        return ins[i] if ins is not None else None

    def at_frame(self, frame):
        c = Ctx(self.scene, frame, self.depsgraph)
        c.subnet, c.loop, c.solver_prev = self.subnet, self.loop, self.solver_prev
        return c

    def warn(self, node, msg):
        e = CACHE.setdefault(nid(node), Entry())
        if msg not in e.warnings:
            e.warnings.append(msg)


# --------------------------------------------------------------------- graph helpers
def link_ok(l):
    if l.is_muted or l.from_node is None or l.to_node is None:
        return False
    if l.is_valid:
        return True
    return (not l.from_socket.enabled or not l.to_socket.enabled) and (
        l.from_socket.bl_idname == l.to_socket.bl_idname
        or l.from_node.bl_idname == "NodeReroute"
        or l.to_node.bl_idname == "NodeReroute"
    )


def _follow(link):
    n = link.from_node
    seen = 0
    while n.bl_idname == "NodeReroute" and seen < 64:
        ls = [l for l in n.inputs[0].links if link_ok(l)]
        if not ls:
            return None
        n = ls[0].from_node
        link = ls[0]
        seen += 1
    return n, link.from_socket


def input_nodes(node, i):
    if i >= len(node.inputs):
        return []
    sock = node.inputs[i]
    links = [l for l in sock.links if link_ok(l)]
    if len(links) > 1:
        links.sort(key=lambda l: -getattr(l, "multi_input_sort_id", 0))
    out = []
    for l in links:
        r = _follow(l)
        if r:
            out.append(r)
    return out


def display_node(tree, render=False):
    flag = "flag_render" if render else "flag_display"
    for n in tree.nodes:
        if getattr(n, flag, False):
            return n
    if render:
        return display_node(tree)
    return None


def output_node(tree, index=0):
    for n in tree.nodes:
        if n.bl_idname == "APR_GEO_output" and getattr(n, "output_index", 0) == index:
            return n
    return display_node(tree)


def fcurve_for(node, prop):
    tree = node.id_data
    ad = tree.animation_data
    if not ad or not ad.action:
        return []
    path = f'nodes["{node.name}"].{prop}'
    try:
        from bpy_extras import anim_utils
        cb = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)
        fcs = cb.fcurves if cb else []
    except Exception:
        fcs = getattr(ad.action, "fcurves", [])
    return [f for f in fcs if f.data_path == path]


# --------------------------------------------------------------------- cooking
def _hash(obj):
    return hashlib.blake2b(repr(obj).encode(), digest_size=12).hexdigest()


def _key_value(v):
    if isinstance(v, bpy.types.ID):
        try:
            return ("ID", type(v).__name__, v.name_full)
        except ReferenceError:
            return None
    if isinstance(v, float):
        return round(v, 7)
    if isinstance(v, tuple):
        return tuple(_key_value(x) for x in v)
    return v


def cook_node(node, ctx, output_index=0):
    """Returns (geo, key). Raises nothing: errors are stored on the node's cache entry."""
    i = nid(node)
    if i in ctx.stack:
        e = CACHE.setdefault(i, Entry())
        e.error = "Cook loop: node depends on itself"
        return Geo(), "loop"
    ctx.stack.append(i)
    try:
        return _cook(node, ctx, i)
    finally:
        ctx.stack.pop()


def gather_inputs(node, ctx, frame_ctx=None):
    c = frame_ctx or ctx
    lists, keys = [], []
    for s in range(len(node.inputs)):
        geos = []
        for src, sock in input_nodes(node, s):
            g, k = cook_node(src, c)
            geos.append(g)
            keys.append((s, k))
        lists.append(geos)
    return lists, keys


def _cook(node, ctx, i):
    if not hasattr(node, "cook"):
        return Geo(), "none"
    lists = None
    if getattr(node, "OWN_INPUTS", False) and not node.flag_bypass:
        try:
            lists, keys = node.gather(ctx, node.eval_params(ctx))
        except Exception:
            lists = None
    if lists is None:
        lists, keys = gather_inputs(node, ctx)
    ctx.keys[i] = tuple(keys)
    ins = Inputs(lists)
    e = CACHE.get(i)
    if node.flag_bypass:
        g = ins.first()
        key = _hash(("bypass", tuple(keys)))
        e = e or Entry()
        e.key, e.geo, e.error, e.warnings, e.ms = key, g, "", [], 0.0
        CACHE[i] = e
        return g, key
    ctx.current[i] = ins
    try:
        p = node.eval_params(ctx)
        perr = ""
    except Exception as ex:
        p, perr = None, f"Parameter: {ex}"
    td = False
    if p is not None:
        try:
            td = node.is_time_dependent(p)
            extra = node.extra_key(ctx, p)
        except Exception as ex:
            extra, perr = None, f"{ex}"
        kv = tuple(sorted((k, _key_value(v)) for k, v in p.items()))
        sp_key = tuple((s.name, s.kind, _key_value(s.value())) for s in getattr(node, "spares", ()))
        rm_key = tuple(r.key() for r in getattr(node, "ramps", ()))
        key = _hash((node.bl_idname, kv, sp_key, rm_key, tuple(keys), ctx.frame if td else None, extra,
                     tuple(ctx.subnet[-1][1]) if ctx.subnet else None, ctx.loop[-1][1] if ctx.loop else None))
    else:
        key = _hash(("err", perr, tuple(keys), ctx.frame))
    if e is not None and e.key == key and e.geo is not None:
        return e.geo, key
    e = Entry() if e is None else e
    e.warnings = []
    CACHE[i] = e
    t0 = time.perf_counter()
    STATE["active_node"] = node.name
    if perr:
        e.error = perr
        g = ins.first()
    else:
        try:
            check_cancel()
            g = node.cook(ctx, ins, p)
            if g is None:
                g = Geo()
            e.error = ""
        except CookCancelled as ex:
            e.error = str(ex)
            g = ins.first()
        except NodeError as ex:
            e.error = str(ex)
            g = Geo()
        except Exception as ex:
            e.error = f"{type(ex).__name__}: {ex}"
            tb = traceback.format_exc()
            print(f"[Aether Procedural] {node.id_data.name}/{node.name} failed:\n{tb}")
            g = Geo()
    e.ms = (time.perf_counter() - t0) * 1000.0
    e.key, e.geo, e.time_dep = key, g, td
    e.cooks += 1
    e.stamp = time.time()
    STATE["cooks"] += 1
    ctx.current.pop(i, None)
    return g, key


def cook_tree_output(tree, ctx, render=False):
    n = display_node(tree, render)
    if n is None:
        return Geo(), "empty", None
    g, k = cook_node(n, ctx)
    return g, k, n


def resolve_parm(node, path):
    """'parm', 'node/parm', '../node/parm', '../parent_parm', '/scene/geo1/box1/parm' -> (node, parm)."""
    parts = path.strip().split("/")
    prop = parts[-1]
    nodes = parts[:-1]
    if path.startswith("/"):
        full = "/".join(parts[:-2])
        tree = bpy.data.node_groups.get(full or "/scene") if full else None
        name = parts[-2] if len(parts) >= 2 else ""
        n = tree.nodes.get(name) if tree else None
        return (n, prop) if n else (None, prop)
    cur = node
    ctree = getattr(node, "child", None)
    if not nodes:
        return cur, prop
    for seg in nodes:
        if seg == "" or seg == ".":
            continue
        if seg == "..":
            if cur is None:
                return None, prop
            ctree = cur.id_data
            cur = parent_node(ctree)
        else:
            search = ctree if ctree is not None else (cur.id_data if cur is not None else None)
            if search is None:
                return None, prop
            n = search.nodes.get(seg)
            if n is None:
                return None, prop
            cur = n
            ctree = getattr(n, "child", None)
    return cur, prop


def parent_node(tree):
    for t in bpy.data.node_groups:
        if t.bl_idname != TREE:
            continue
        for n in t.nodes:
            if getattr(n, "child", None) == tree:
                return n
    return None


# --------------------------------------------------------------------- outputs
def _collection(scene, name, hidden=False):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    if col.name not in scene.collection.children:
        try:
            scene.collection.children.link(col)
        except RuntimeError:
            pass
    if hidden:
        lc = _find_layer_collection(bpy.context.view_layer.layer_collection, col.name)
        if lc is not None and not lc.hide_viewport:
            lc.hide_viewport = True
        col.hide_render = True
    return col


def _find_layer_collection(lc, name):
    if lc.collection.name == name:
        return lc
    for c in lc.children:
        r = _find_layer_collection(c, name)
        if r:
            return r
    return None


def internal_collection(scene=None):
    return _collection(scene or bpy.context.scene, INTERNAL, hidden=True)


def output_object(objnode, scene, suffix=""):
    attr = "out_render" if suffix else "out_object"
    ob = getattr(objnode, attr, None)
    if ob is not None:
        try:
            ob.name
        except ReferenceError:
            ob = None
    if ob is None or ob.type != "MESH":
        name = objnode.name + suffix
        me = bpy.data.meshes.new(name)
        ob = bpy.data.objects.new(name, me)
        ob["apr_managed"] = True
        setattr(objnode, attr, ob)
    col = _collection(scene, COLLECTION)
    if ob.name not in col.objects:
        col.objects.link(ob)
    return ob


def _write_object(ob, g, key, objnode, p, ctx=None):
    wid = ob.name_full
    if WRITTEN.get(wid) != key:
        materials = [p["material"]] if p.get("material") else None
        meshio.to_mesh(g, ob.data, materials)
        meshio.write_vertex_groups(ob, g)
        WRITTEN[wid] = key
    M = np.array(objnode.world_matrix(ctx, p) if (ctx is not None and hasattr(objnode, "world_matrix"))
                 else objnode.matrix(p))
    if not np.allclose(np.array(ob.matrix_world), M, atol=1e-7):
        ob.matrix_world = Matrix(M.tolist())


def _detail_str(g, name):
    v = g.detail.get(name)
    if v is None:
        return ""
    v = np.asarray(v, object).reshape(-1)
    return str(v[0]) if len(v) else ""


def _volume_file(objnode, g, key, ctx):
    """(path, local matrix) of the VDB to render for g: a file referenced by detail 'vdb_file' (e.g. a smoke
    cache) or g's in-memory volumes written under $HIP/apr_cache/vol."""
    path = _detail_str(g, "vdb_file")
    if path:
        M = g.detail.get("vdb_matrix")
        M = np.asarray(M, np.float64).reshape(4, 4) if M is not None and np.asarray(M).size == 16 else np.eye(4)
        return (path, M) if os.path.isfile(path) else (None, None)
    if not g.volumes:
        return None, None
    from . import vdb as VDB
    if not VDB.available():
        return None, None
    hip = getattr(ctx, "hip", None) or bpy.app.tempdir
    folder = os.path.join(hip, "apr_cache", "vol", "".join(c if c.isalnum() else "_" for c in objnode.name))
    os.makedirs(folder, exist_ok=True)
    tag = hashlib.md5(repr(key).encode()).hexdigest()[:12]
    path = os.path.join(folder, f"vol_{tag}.vdb")
    if not os.path.isfile(path):
        grids = []
        for nm, v in g.volumes.items():
            gr = v.grid.deepCopy()
            gr.name = nm
            grids.append(gr)
        VDB._vdb.write(path, grids=grids)
    return path, np.eye(4)


def _write_volume(objnode, g, key, ctx, p, show, render):
    """Drive the container's companion Volume object from g (hidden when g carries no volume)."""
    ob = getattr(objnode, "out_volume", None)
    if ob is not None:
        try:
            ob.name
        except ReferenceError:
            ob = None
    path, Mloc = _volume_file(objnode, g, key, ctx) if g is not None else (None, None)
    if path is None:
        if ob is not None:
            ob.hide_render = True
            ob.hide_viewport = True
        return
    if ob is None:
        vd = bpy.data.volumes.new(objnode.name + ".volume")
        ob = bpy.data.objects.new(objnode.name + ".volume", vd)
        ob["apr_managed"] = True
        objnode.out_volume = ob
    col = _collection(ctx.scene, COLLECTION)
    if ob.name not in col.objects:
        col.objects.link(ob)
    vd = ob.data
    if bpy.path.abspath(vd.filepath) != path:
        vd.filepath = path
        vd.sequence_mode = "CLIP"
        vd.is_sequence = False
    mname = _detail_str(g, "volume_material")
    mat = bpy.data.materials.get(mname) if mname else p.get("material")
    if mat is not None and (not vd.materials or vd.materials[0] != mat):
        vd.materials.clear()
        vd.materials.append(mat)
    M = np.array(objnode.world_matrix(ctx, p) if hasattr(objnode, "world_matrix") else objnode.matrix(p)) @ Mloc
    if not np.allclose(np.array(ob.matrix_world), M, atol=1e-7):
        ob.matrix_world = Matrix(M.tolist())
    ob.hide_viewport = not show
    ob.hide_render = not render


def cook_objnode(objnode, ctx):
    tree = objnode.child
    if tree is None:
        return
    p = objnode.eval_params(ctx)
    g, k, dn = cook_tree_output(tree, ctx)
    ob = output_object(objnode, ctx.scene)
    vis = objnode.flag_display
    if ob.hide_get() == vis:
        try:
            ob.hide_set(not vis)
        except RuntimeError:
            pass
    _write_object(ob, g, k, objnode, p, ctx)
    rn = display_node(tree, render=True)
    if rn is not None and dn is not None and rn != dn:
        rg, rk = cook_node(rn, ctx)
        rob = output_object(objnode, ctx.scene, ".render")
        rob.hide_viewport = True
        rob.hide_render = False
        ob.hide_render = True
        _write_object(rob, rg, rk, objnode, p, ctx)
        if hasattr(objnode, "out_volume"):
            _write_volume(objnode, rg, rk, ctx, p, False, True)
    else:
        ob.hide_render = not objnode.flag_display
        rob = getattr(objnode, "out_render", None)
        if rob is not None:
            try:
                rob.hide_render = True
            except ReferenceError:
                pass
        if hasattr(objnode, "out_volume"):
            _write_volume(objnode, g, k, ctx, p, vis, vis)
    M = objnode.world_matrix(ctx, p) if hasattr(objnode, "world_matrix") else objnode.matrix(p)
    for n in tree.nodes:
        if getattr(n, "flag_template", False) and n != dn:
            tg, tk = cook_node(n, ctx)
            TEMPLATES.append((M, tg, tk))


def obj_trees():
    return [t for t in bpy.data.node_groups if t.bl_idname == TREE and t.apr_context == "SCENE"]


def cook_all(scene=None, depsgraph=None, frame=None):
    if STATE["cooking"]:
        return
    STATE["cooking"] = True
    STATE["cancel"] = False
    STATE["progress"] = 0.0
    STATE["active_node"] = ""
    t_all = time.perf_counter()
    wm = getattr(bpy.context, "window_manager", None) if bpy.context else None
    prog = False
    if wm is not None and not bpy.app.background:
        try:
            wm.progress_begin(0, 100)
            prog = True
        except Exception:
            prog = False
    try:
        scene = scene or bpy.context.scene
        ctx = Ctx(scene, frame, depsgraph)
        REFS["objects"].clear()
        REFS["trees"].clear()
        TEMPLATES.clear()
        trees = obj_trees()
        nodes = [n for t in trees for n in t.nodes]
        total = max(1, len(nodes))
        for idx, n in enumerate(nodes):
            if STATE["cancel"]:
                break
            set_progress(idx / total, n.name)
            try:
                if hasattr(n, "cook_obj"):
                    n.cook_obj(ctx)
                elif hasattr(n, "matrix") and n.child is not None:
                    cook_objnode(n, ctx)
            except Exception:
                traceback.print_exc()
        _prune()
        STATE["last"] = time.time()
        STATE["dirty"] = False
    finally:
        STATE["total_ms"] = (time.perf_counter() - t_all) * 1000.0
        STATE["progress"] = 1.0
        STATE["active_node"] = ""
        STATE["cooking"] = False
        if prog:
            try:
                wm.progress_end()
            except Exception:
                pass
    _redraw()


def _prune():
    if len(CACHE) < 256:
        return
    valid = set()
    for t in bpy.data.node_groups:
        if t.bl_idname == TREE:
            p = t.as_pointer()
            for n in t.nodes:
                valid.add((p, n.name))
    for k in list(CACHE):
        if k not in valid:
            del CACHE[k]


def _redraw():
    wm = bpy.context.window_manager if bpy.context else None
    if not wm:
        return
    for w in wm.windows:
        for a in w.screen.areas:
            if a.type in ("NODE_EDITOR", "VIEW_3D", "PROPERTIES", "SPREADSHEET"):
                a.tag_redraw()


# --------------------------------------------------------------------- scheduling
def _tick():
    STATE["pending"] = False
    try:
        cook_all()
    except Exception:
        traceback.print_exc()
    return None


def schedule(tree=None):
    if STATE["cooking"]:
        return
    if not STATE["auto_cook"]:
        STATE["dirty"] = True
        _redraw()
        return
    if bpy.app.background:
        STATE["pending"] = True
        return
    if not STATE["pending"]:
        STATE["pending"] = True
        bpy.app.timers.register(_tick, first_interval=0.03)


def flush():
    """Run a pending auto-cook now (background mode / tests)."""
    if STATE["pending"]:
        STATE["pending"] = False
        cook_all()
        return True
    return False


def invalidate(node=None):
    if node is None:
        CACHE.clear()
        WRITTEN.clear()
    else:
        forget(node)
        for k in list(WRITTEN):
            WRITTEN.pop(k)
    schedule()


# --------------------------------------------------------------------- handlers
@persistent
def _on_frame(scene, depsgraph=None):
    if not STATE["auto_cook"]:
        STATE["dirty"] = True
        _redraw()
        return
    if any(True for _ in obj_trees()):
        cook_all(scene, depsgraph)


@persistent
def _on_load(*_):
    from .trees import ensure_vertical
    CACHE.clear()
    WRITTEN.clear()
    VERSIONS.clear()
    for t in bpy.data.node_groups:
        if t.bl_idname == TREE:
            ensure_vertical(t)
    if any(True for _ in obj_trees()):
        if bpy.app.background:
            cook_all()
        else:
            schedule()


@persistent
def _on_depsgraph(scene, depsgraph):
    if STATE["cooking"]:
        return
    hit = False
    for u in depsgraph.updates:
        idb = u.id
        if isinstance(idb, bpy.types.Object):
            o = idb.original
            if o.get("apr_carrier") and o.get("apr_owner") and u.is_updated_geometry:
                hit = True
                continue
            if o.get("apr_managed") or o.get("apr_carrier"):
                continue
            if o.name in REFS["objects"] and (u.is_updated_geometry or u.is_updated_transform):
                VERSIONS[("OB", o.name)] = VERSIONS.get(("OB", o.name), 0) + 1
                hit = True
        elif isinstance(idb, bpy.types.NodeTree):
            t = idb.original
            if t.bl_idname != TREE and t.name in REFS["trees"]:
                VERSIONS[("NT", t.name)] = VERSIONS.get(("NT", t.name), 0) + 1
                hit = True
    if hit:
        schedule()


def version(kind, name):
    return VERSIONS.get((kind, name), 0)


def _poll_texts():
    """Text datablocks have no update notifications: recook scripts whose code text changed."""
    texts = REFS.get("texts")
    if texts:
        for name, h in list(texts.items()):
            t = bpy.data.texts.get(name)
            if t is None:
                texts.pop(name, None)
                continue
            if hashlib.md5(t.as_string().encode()).hexdigest() != h:
                texts[name] = None
                schedule()
                break
    return 0.4


def register():
    if not bpy.app.background and not bpy.app.timers.is_registered(_poll_texts):
        bpy.app.timers.register(_poll_texts, first_interval=1.0, persistent=True)
    bpy.app.handlers.frame_change_post.append(_on_frame)
    bpy.app.handlers.load_post.append(_on_load)
    bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)


def unregister():
    if bpy.app.timers.is_registered(_poll_texts):
        bpy.app.timers.unregister(_poll_texts)
    for lst, fn in ((bpy.app.handlers.frame_change_post, _on_frame), (bpy.app.handlers.load_post, _on_load),
                    (bpy.app.handlers.depsgraph_update_post, _on_depsgraph)):
        while fn in lst:
            lst.remove(fn)
