"""Dynamics networks: a Dynamics Network owns a dynamics tree of Sim Objects -> Solvers. Bakes run on demand in an isolated
temporary scene, are written to a per-frame .aprgeo cache, and play back (and auto-cook downstream) per frame."""

import fnmatch
import hashlib
import json
import os
import shutil
import tempfile
import time
import traceback

import bpy
import numpy as np

from .. import cook as C
from .. import geo_io, meshio
from .. import params as PR
from ..geo import Geo
from ..trees import APR_Node

DATA = "APR_DataSocket"
ROLES = [("BODY", "Simulated Body", "Cloth / soft body / fluid volume / fractured object"),
         ("COLLIDER", "Collider", "Static or animated collision geometry"),
         ("EMITTER", "Emitter / Source", "Continuously emits (particles, smoke, fluid inflow)"),
         ("DOMAIN", "Domain", "Simulation box (fluids, MPM, smoke); auto-created from the bounds if missing")]
FIELD_MODES = [("NONE", "None", ""), ("ACTIVATE", "Activate", "The field switches the simulation on"),
               ("PIN", "Pin", "Field holds points in place"), ("TEAR", "Tear", "Field weakens / tears"),
               ("SPREAD", "Spread", "Field drives melt / crack / burn spread"),
               ("BREAK", "Break", "Field breaks glue (fracture)")]


# --------------------------------------------------------------------- object descriptors
class SimObject:
    __slots__ = ("node", "name", "role", "geo", "ob", "pin_group", "velocity", "field_layer", "field_mode",
                 "animated", "src", "p")

    def __init__(self, node, p, geo, src):
        self.node, self.p, self.geo, self.src = node, p, geo, src
        self.name = p["object_name"] or node.name
        self.role = p["role"]
        self.pin_group = p["pin_group"]
        if not self.pin_group and geo is not None:
            vgs = geo.detail.get("apr_vgroups")
            if vgs is not None:
                for item in np.asarray(vgs, object).reshape(-1).tolist():
                    nm = str(item).split(":", 1)[0]
                    if nm == "pin":
                        self.pin_group = "pin"
                        break
        self.velocity = tuple(p["velocity"])
        self.field_layer = p["field_layer"]
        self.field_mode = p["field_mode"]
        self.animated = p["animated"]
        self.ob = None


def _source_node(objnode, dynnet, p):
    """(node, socket_index_on_dynnet or None)."""
    if p["source"] == "GEO":
        path = p["geopath"].strip()
        if not path:
            return None
        n, _ = C.resolve_parm(dynnet, path.rstrip("/") + "/_")
        return n
    i = int(p["source"][-1]) - 1
    srcs = C.input_nodes(dynnet, i)
    return srcs[0][0] if srcs else None


def is_solver(n):
    return hasattr(n, "solve")


def upstream(n, kinds=("object",)):
    """Walk Data inputs: returns SimObject nodes feeding this node (through Merge, Force, and Constraint nodes)."""
    out = []
    seen = set()
    def _walk(cur):
        for s in range(len(cur.inputs)):
            for src, _sock in C.input_nodes(cur, s):
                if src.name in seen:
                    continue
                seen.add(src.name)
                if getattr(src, "flag_bypass", False):
                    _walk(src)
                    continue
                if getattr(src, "IS_SIMOBJECT", False):
                    out.append(src)
                elif getattr(src, "IS_MERGE", False) or getattr(src, "IS_FORCE", False) or getattr(src, "IS_CONSTRAINT", False):
                    _walk(src)
    _walk(n)
    return out


def material_map(n, flag):
    """{sim object node name: nearest upstream node carrying `flag`} for objects wired into n."""
    out = {}
    seen = set()

    def _walk(cur, mat):
        for s in range(len(cur.inputs)):
            for src, _sock in C.input_nodes(cur, s):
                key = (src.name, mat.name if mat is not None else "")
                if key in seen:
                    continue
                seen.add(key)
                if getattr(src, "flag_bypass", False):
                    _walk(src, mat)
                elif getattr(src, "IS_SIMOBJECT", False):
                    out.setdefault(src.name, mat)
                elif getattr(src, flag, False):
                    _walk(src, src)
                elif getattr(src, "IS_MERGE", False) or getattr(src, "IS_FORCE", False) or getattr(src, "IS_CONSTRAINT", False):
                    _walk(src, mat)
    _walk(n, None)
    return out


def forces_of(n):
    """Walk Data inputs and return all active Force & Constraint Dynamics nodes in upstream-to-downstream order."""
    out = []
    seen = set()
    def _walk(cur):
        for s in range(len(cur.inputs)):
            for src, _sock in C.input_nodes(cur, s):
                if src.name in seen:
                    continue
                seen.add(src.name)
                if getattr(src, "flag_bypass", False):
                    _walk(src)
                    continue
                if getattr(src, "IS_FORCE", False) or getattr(src, "IS_CONSTRAINT", False):
                    _walk(src)
                    out.append(src)
                elif getattr(src, "IS_MERGE", False):
                    _walk(src)
    _walk(n)
    return out


def solvers_of(out_node):
    if out_node is None:
        return []
    if is_solver(out_node):
        return [out_node]
    if getattr(out_node, "IS_MERGE", False) or getattr(out_node, "IS_FORCE", False) or getattr(out_node, "IS_CONSTRAINT", False):
        res = []
        for s in range(len(out_node.inputs)):
            for src, _sock in C.input_nodes(out_node, s):
                res.extend(solvers_of(src))
        return res
    return []


# --------------------------------------------------------------------- quarantine of user sim outputs
def _addon_markers():
    """Custom-property markers and global names the Aether bakes look up across all of bpy.data."""
    props = ["ac_dir", "ac_hidden", "av_dir", "av_hidden", "am_dir", "am_hidden"]
    objects = ["AFL_Liquid", "AFL_LiquidVDB", "AFL_Whitewater", "AP_Particles", "AF_Root", "AF_Debris"]
    collections = ["Aether Cloth Output", "Aether Weaver Output", "Aether MPM Output", "Aether Fluids Output",
                   "Aether Particles Output", "AF_Pieces", "AF_RigidBodies", "AF_Glue", "AF_FX", "AF_DebrisChips",
                   "Aether Smoke"]
    return props, objects, collections


class Quarantine:
    """Temporarily hide the user's own sim outputs from the add-ons' global clear/replace code; restore after."""

    def __init__(self):
        self.props, self.objs, self.cols = [], [], []

    def __enter__(self):
        props, objects, collections = _addon_markers()
        for ob in bpy.data.objects:
            for k in props:
                if k in ob.keys():
                    self.props.append((ob, k, ob[k]))
                    del ob[k]
        for name in objects:
            ob = bpy.data.objects.get(name)
            if ob is not None:
                ob.name = name + ".apr_hold"
                self.objs.append((ob, name))
        for name in collections:
            c = bpy.data.collections.get(name)
            if c is not None:
                c.name = name + ".apr_hold"
                self.cols.append((c, name))
        return self

    def __exit__(self, *exc):
        for ob, name in self.objs:
            try:
                other = bpy.data.objects.get(name)
                if other is not None and other != ob:
                    other.name = name + ".apr_bake"
                ob.name = name
            except ReferenceError:
                pass
        for c, name in self.cols:
            try:
                other = bpy.data.collections.get(name)
                if other is not None and other != c:
                    other.name = name + ".apr_bake"
                c.name = name
            except ReferenceError:
                pass
        for ob, k, v in self.props:
            try:
                ob[k] = v
            except ReferenceError:
                pass
        return False


# --------------------------------------------------------------------- bake job (temporary scene)
def _DATA_COLLS():
    return ((bpy.types.Mesh, bpy.data.meshes), (bpy.types.Volume, bpy.data.volumes),
            (bpy.types.PointCloud, bpy.data.pointclouds), (bpy.types.Curve, bpy.data.curves))


class Job:
    def __init__(self, scene, start, end, dynnet):
        self.user_scene = scene
        self.start, self.end = int(start), int(end)
        self.dynnet = dynnet
        self.tmp = bpy.data.scenes.new("APR_DYN_bake")
        t, s = self.tmp, scene
        t.render.fps, t.render.fps_base = s.render.fps, s.render.fps_base
        t.gravity, t.use_gravity = s.gravity, s.use_gravity
        t.unit_settings.scale_length = s.unit_settings.scale_length
        t.frame_start, t.frame_end = self.start, self.end
        t.frame_current = self.start
        self.workdir = tempfile.mkdtemp(prefix="apr_dyn_")
        self.extra = {}
        self.animated = []
        self._handler = None

    def override(self, **kw):
        return bpy.context.temp_override(scene=self.tmp, view_layer=self.tmp.view_layers[0], **kw)

    def mesh_object(self, geo, name):
        me = bpy.data.meshes.new(f"APR_dyn_{name}")
        meshio.to_mesh(geo, me)
        ob = bpy.data.objects.new(f"APR_dyn_{name}", me)
        self.tmp.collection.objects.link(ob)
        for gname, mask in geo.pgroups.items():
            idx = np.where(np.asarray(mask, bool))[0].tolist()
            vg = ob.vertex_groups.new(name=gname)
            if idx:
                vg.add(idx, 1.0, "REPLACE")
        meshio.write_vertex_groups(ob, geo)
        for k, v in geo.detail.items():
            if k.startswith("afd_layer:"):
                layer = k.split(":", 1)[1]
                path = str(np.asarray(v).reshape(-1)[0])
                layers = dict(ob.get("afd_layers", {}))
                layers[layer] = path
                ob["afd_layers"] = layers
                ob["afd_dir"] = path
        return ob

    def box_object(self, lo, hi, name):
        lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
        c = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])], np.float32)
        faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        return self.mesh_object(Geo(c, faces), name)

    def materialize(self, objs):
        for o in objs:
            o.ob = self.mesh_object(o.geo, o.name)
            if o.animated:
                self.animated.append(o)
        if self.animated:
            def pre(scene, *_):
                if scene != self.tmp:
                    return
                for o in self.animated:
                    if o.src is None:
                        continue
                    g, _k = C.cook_node(o.src, C.Ctx(self.user_scene, scene.frame_current))
                    try:
                        meshio.to_mesh(g, o.ob.data)
                    except ReferenceError:
                        pass
            self._handler = pre
            bpy.app.handlers.frame_change_pre.insert(0, pre)

    def bounds(self, objs, pad=0.25, roles=("BODY", "EMITTER", "COLLIDER")):
        pts = [o.geo.P for o in objs if o.role in roles and o.geo.npoints]
        if not pts:
            return np.array([-1, -1, 0.0]), np.array([1, 1, 2.0])
        P = np.concatenate(pts)
        lo, hi = P.min(0), P.max(0)
        size = float(np.max(hi - lo)) or 1.0
        return lo - size * pad, hi + size * pad

    def sample(self, outputs):
        """outputs: list of (object, sampler(ob_eval, dg) -> Geo | None). Steps frames in order (built-in
        solvers simulate while stepping) and returns {frame: Geo}."""
        res = {}
        for f in range(self.start, self.end + 1):
            self.tmp.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            parts = []
            for ob, fn in outputs:
                try:
                    e = ob.evaluated_get(dg)
                except ReferenceError:
                    continue
                g = fn(e, dg) if fn is not None else meshio.from_geometry_set(e, np.array(e.matrix_world))
                if g is None or g.npoints == 0:
                    continue
                g.point["name"] = np.full(g.npoints, ob.get("apr_simname", ob.name), object)
                parts.append(g)
            res[f] = Geo.merge(parts) if parts else Geo()
        return res

    def cleanup(self):
        if self._handler is not None:
            lst = bpy.app.handlers.frame_change_pre
            while self._handler in lst:
                lst.remove(self._handler)
        tmp = self.tmp
        mine = [o for o in tmp.objects if all(s == tmp for s in o.users_scene)]
        elsewhere = set()
        for s in bpy.data.scenes:
            if s != tmp:
                elsewhere.update(s.collection.children_recursive)
        cols = [c for c in tmp.collection.children_recursive if c not in elsewhere]
        rbw = tmp.rigidbody_world
        if rbw is not None and rbw.collection is not None:
            cols.append(rbw.collection)
        for o in mine:
            data = o.data
            try:
                bpy.data.objects.remove(o, do_unlink=True)
            except ReferenceError:
                continue
            if data is not None and getattr(data, "users", 1) == 0:
                for typ, coll in _DATA_COLLS():
                    if isinstance(data, typ):
                        try:
                            coll.remove(data)
                        except (ReferenceError, RuntimeError):
                            pass
                        break
        for c in set(cols):
            try:
                if not c.objects and not c.children:
                    bpy.data.collections.remove(c)
            except ReferenceError:
                pass
        bpy.data.scenes.remove(tmp)
        if os.path.basename(self.workdir).startswith("apr_dyn_"):
            shutil.rmtree(self.workdir, ignore_errors=True)


def _enable_addon(name):
    import importlib.util
    if importlib.util.find_spec(name) is None:
        raise C.NodeError(f"Add-on '{name}' is not installed")
    import addon_utils
    loaded, enabled = addon_utils.check(name)
    if not enabled:
        addon_utils.enable(name, default_set=False, persistent=False)
    import importlib
    return importlib.import_module(name)


# --------------------------------------------------------------------- Dynamics nodes
class _DynNode(APR_Node):
    CONTEXTS = ("DYN",)
    SOCKET = DATA
    INPUTS = ()
    OUTPUTS = ("Output",)


class _SimObjectBase(_DynNode):
    CATEGORY = "Objects"
    IS_SIMOBJECT = True
    PARAMS = ("object_name", "source", "geopath", "role", "animated", "pin_group", "velocity",
              ("Field Mask", ("field_layer", "field_mode")))
    object_name: PR.S("Object Name", desc="Name in the simulation (point attribute 'name' in the result)")
    source: PR.E("Geometry Source", [("INPUT1", "First Context Geometry", "Dynamics Network input 1"),
                                ("INPUT2", "Second Context Geometry", ""), ("INPUT3", "Third Context Geometry", ""),
                                ("INPUT4", "Fourth Context Geometry", ""), ("GEO", "Geometry Path", "")], desc="Where this simulation object pulls its input geometry from")
    geopath: PR.S("Geometry Path", desc="e.g. ../../box1 (relative to the Dynamics Network node)")
    role: PR.E("Role", ROLES, desc="Physical role in the solver: Simulated Body, Collider, Emitter/Source, or Domain")
    animated: PR.B("Use Deforming Geometry", False, desc="Re-cook the source every frame (animated colliders, "
                                                             "deforming emitters)")
    pin_group: PR.S("Pin Group", desc="Point group pinned in place (cloth / weaver / soft body)")
    velocity: PR.V("Initial Velocity", subtype="VELOCITY", desc="Initial linear velocity vector in m/s at simulation start")
    field_layer: PR.S("Field Layer", desc="Aether Fields layer (from a Field Layer node upstream)")
    field_mode: PR.E("Field Use", FIELD_MODES, desc="How the Aether Field mask drives this object (Activate, Pin, Tear, Spread, or Break)")

    def parm_visible(self, name):
        if name == "geopath":
            return self.source == "GEO"
        return True


class APR_DYN_object(_SimObjectBase, bpy.types.Node):
    """A simulated object: geometry from a Dynamics Network input or a geometry path, with its role in the solve"""
    bl_idname = "APR_DYN_object"
    bl_label = "Sim Object"
    bl_icon = "OBJECT_DATA"


class APR_DYN_static(_SimObjectBase, bpy.types.Node):
    """Static / animated collision object"""
    bl_idname = "APR_DYN_static"
    bl_label = "Static Object"
    bl_icon = "MESH_CUBE"
    role: PR.E("Role", ROLES, default="COLLIDER", desc="Simulation role (defaults to Collider for Static Object)")


class APR_DYN_merge(_DynNode, bpy.types.Node):
    """Merge objects (into one solver) or solvers (into one result)"""
    bl_idname = "APR_DYN_merge"
    bl_label = "Merge"
    bl_icon = "SELECT_EXTEND"
    CATEGORY = "Utility"
    IS_MERGE = True
    INPUTS = ("Input",)
    MULTI = True


class APR_DYN_dot(_DynNode, bpy.types.Node):
    """Compact wire-routing dot for clean dynamics network wiring"""
    bl_idname = "APR_DYN_dot"
    bl_label = "Dot"
    bl_icon = "RADIOBUT_ON"
    CATEGORY = "Utility"
    IS_MERGE = True
    INPUTS = ("Input",)
    bl_width_default = 56
    bl_width_min = 40

    def draw_label(self):
        return ""

    def draw_node(self, context, layout):
        pass


# --------------------------------------------------------------------- Dynamics Network
_FRAMES = {}


def _read_frame(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    hit = _FRAMES.get(path)
    if hit is not None and hit[0] == st.st_mtime_ns:
        return hit[1]
    g = geo_io.read_aprgeo(path)
    if len(_FRAMES) > 96:
        _FRAMES.pop(next(iter(_FRAMES)))
    _FRAMES[path] = (st.st_mtime_ns, g)
    return g


def _safe(s):
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


def dyn_signature(dynnet):
    from .geo_bridge import tree_signature
    t = dynnet.child
    parts = [tree_signature(t) if t is not None else "",
             tuple((k, C._key_value(v)) for k, v in sorted(dynnet.eval_params(C.Ctx()).items())
                   if k not in ("cache_dir",))]
    return hashlib.md5(repr(parts).encode()).hexdigest()


_DYN_RAM = {}


class APR_GEO_dynnet(APR_Node, bpy.types.Node):
    """Dynamics Network: dive in (I) to wire Sim Objects & Forces into Solvers; Particle Solver (Live) runs live in RAM or Bake to disk"""
    bl_idname = "APR_GEO_dynnet"
    bl_label = "Dynamics Network"
    bl_icon = "PHYSICS"
    CATEGORY = "Dynamics"
    CHILD = "DYN"
    INPUTS = ("Input 1", "Input 2", "Input 3", "Input 4")
    TIME_DEP = True
    PARAMS = ("frame_range", "live_ram", "cache_dir", "initial")
    frame_range: PR.IV("Simulation Frames", (1, 120), desc="Start and end frame range simulated by this Dynamics Network")
    live_ram: PR.B("Live RAM Playback", True,
                   desc="Auto-simulate live-capable solvers (Particle Solver (Live)) in RAM on timeline scrub without baking")
    cache_dir: PR.S("Cache Folder", "", subtype="DIR_PATH", desc="Empty = $HIP/apr_cache/dyn/<network path>")
    initial: PR.E("Before Bake", [("INPUT", "Show Input 1", ""), ("EMPTY", "No Geometry", "")], desc="What to display before the simulation has been baked")

    def setup_child(self):
        o = self.child.nodes.new("APR_DYN_object")
        o.location = (0, 0)

    def folder(self, ctx=None):
        hip = ctx.hip if ctx else (os.path.dirname(bpy.data.filepath) if bpy.data.filepath else bpy.app.tempdir)
        if self.cache_dir.strip():
            return bpy.path.abspath(geo_io.expand(self.cache_dir, 1, self.name, hip))
        return os.path.join(hip, "apr_cache", "dyn", _safe(f"{self.id_data.apr_path}/{self.name}"))

    def meta(self, ctx=None):
        path = os.path.join(self.folder(ctx), "meta.json")
        try:
            with open(path) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def extra_key(self, ctx, p):
        path = os.path.join(self.folder(ctx), "meta.json")
        try:
            m = os.stat(path).st_mtime_ns
        except OSError:
            m = None
        return (m, dyn_signature(self))

    def _cook_live(self, ctx, solvers, p):
        start = int(p["frame_range"][0])
        target = int(round(ctx.frame))
        sig = dyn_signature(self)
        me = C.nid(self)
        slot = _DYN_RAM.get(me)
        if slot is None or slot["sig"] != sig:
            slot = {"sig": sig, "states": {}, "frames": {}}
            _DYN_RAM[me] = slot
        if target < start:
            target = start
        if target in slot["frames"]:
            return slot["frames"][target]
        have = [fr for fr in slot["states"] if start <= fr <= target]
        cur_f = max(have) if have else start - 1
        states = slot["states"].get(cur_f)
        if states is None:
            states = [None] * len(solvers)
        for f in range(cur_f + 1, target + 1):
            cf = ctx.at_frame(f)
            parts = []
            new_states = []
            for si, solver in enumerate(solvers):
                objs = []
                for on in upstream(solver):
                    op = on.eval_params(cf)
                    src = _source_node(on, self, op)
                    g = C.cook_node(src, cf)[0] if src is not None else Geo()
                    objs.append(SimObject(on, op, g, src))
                forces = [(fn, fn.eval_params(cf)) for fn in forces_of(solver)]
                sp = solver.eval_params(cf)
                st, g = solver.step_live(states[si], objs, forces, sp, f, start, cf)
                new_states.append(st)
                if g is not None and g.npoints:
                    parts.append(g)
            states = new_states
            slot["states"][f] = states
            slot["frames"][f] = Geo.merge(parts) if parts else Geo()
        return slot["frames"][target]

    def cook(self, ctx, ins, p):
        m = self.meta(ctx)
        if m is None:
            if p["live_ram"] and self.child is not None:
                out = C.display_node(self.child)
                solvers = solvers_of(out)
                if solvers and all(hasattr(s, "step_live") for s in solvers):
                    return self._cook_live(ctx, solvers, p)
            ctx.warn(self, "Not baked: click Bake Simulation")
            return ins.first() if p["initial"] == "INPUT" else Geo()
        if m.get("signature") != dyn_signature(self):
            ctx.warn(self, "Out of date: the dynamics network changed since the bake")
        f = int(round(min(max(ctx.frame, m["start"]), m["end"])))
        g = _read_frame(os.path.join(self.folder(ctx), f"dyn.{f:04d}.aprgeo"))
        if g is None:
            ctx.warn(self, f"frame {f} missing from cache")
            return Geo()
        return g

    def draw_extra(self, layout, context):
        m = self.meta()
        row = layout.row(align=True)
        row.scale_y = 1.3
        row.operator("aether_procedural.dyn_bake", icon="PHYSICS").node = self.name
        row.operator("aether_procedural.dyn_clear", text="", icon="TRASH").node = self.name
        slot = _DYN_RAM.get(C.nid(self))
        if m is None and slot:
            layout.label(text=f"Live RAM: {len(slot['frames'])} frame(s) cached", icon="PLAY")
        elif m is None:
            layout.label(text="No cache", icon="INFO")
        else:
            stale = m.get("signature") != dyn_signature(self)
            layout.label(text=f"Cached {m['start']}-{m['end']} · {m.get('seconds', 0):.1f}s"
                         + (" · OUT OF DATE" if stale else ""), icon="ERROR" if stale else "CHECKMARK")
            for s in m.get("solvers", [])[:6]:
                layout.label(text=f"  {s}")

    # ----------------------------------------------------------- bake
    def bake(self, scene=None, progress=None):
        scene = scene or bpy.context.scene
        tree = self.child
        if tree is None:
            raise C.NodeError("Dynamics Network has no network")
        out = C.display_node(tree)
        solvers = solvers_of(out)
        if not solvers:
            raise C.NodeError("Set the display flag on a solver (or a Merge of solvers) inside the dynamics network")
        start, end = int(self.frame_range[0]), int(max(self.frame_range[1], self.frame_range[0] + 1))
        ctx0 = C.Ctx(scene, start)
        t0 = time.time()
        frames = {f: [] for f in range(start, end + 1)}
        labels = []
        was = C.STATE["cooking"]
        C.STATE["cooking"] = True
        orig_frame = scene.frame_current
        try:
            for si, solver in enumerate(solvers):
                objs = []
                for on in upstream(solver):
                    p = on.eval_params(ctx0)
                    src = _source_node(on, self, p)
                    if src is None:
                        raise C.NodeError(f"{on.name}: no source geometry")
                    g, _k = C.cook_node(src, ctx0)
                    objs.append(SimObject(on, p, g, src))
                if not objs:
                    raise C.NodeError(f"{solver.name}: connect Sim Objects to it")
                job = Job(scene, start, end, self)
                try:
                    with Quarantine():
                        try:
                            with job.override():
                                job.materialize(objs)
                                for o in objs:
                                    o.ob["apr_simname"] = o.name
                                sp = solver.eval_params(ctx0)
                                job.extra["forces"] = [(fn, fn.eval_params(ctx0)) for fn in forces_of(solver)]
                                if hasattr(solver, "bake_direct"):
                                    res = solver.bake_direct(job, objs, sp)
                                else:
                                    outputs = solver.solve(job, objs, sp)
                                    res = job.sample(outputs)
                        finally:
                            with job.override():
                                solver.after(job)
                            job.cleanup()
                except C.NodeError:
                    raise
                except Exception as e:
                    traceback.print_exc()
                    raise C.NodeError(f"{solver.name}: {type(e).__name__}: {e}")
                for f, g in res.items():
                    frames[f].append(g)
                labels.append(f"{solver.name} ({solver.bl_label}): {len(objs)} object(s)")
                if progress:
                    progress(si + 1, len(solvers))
        finally:
            C.STATE["cooking"] = was
            if scene.frame_current != orig_frame:
                scene.frame_set(orig_frame)
        folder = self.folder(ctx0)
        os.makedirs(folder, exist_ok=True)
        for fn in os.listdir(folder):
            if fn.startswith("dyn.") and fn.endswith(".aprgeo"):
                os.remove(os.path.join(folder, fn))
        for f, parts in frames.items():
            geo_io.write_aprgeo(Geo.merge(parts) if parts else Geo(), os.path.join(folder, f"dyn.{f:04d}.aprgeo"))
        meta = {"signature": dyn_signature(self), "start": start, "end": end, "seconds": time.time() - t0,
                "solvers": labels, "baked": time.strftime("%Y-%m-%d %H:%M:%S")}
        tmpm = os.path.join(folder, "meta.json.tmp")
        with open(tmpm, "w") as fh:
            json.dump(meta, fh, indent=1)
        os.replace(tmpm, os.path.join(folder, "meta.json"))
        C.forget(self)
        return meta

    def clear_cache(self):
        _DYN_RAM.pop(C.nid(self), None)
        folder = self.folder()
        if not os.path.isdir(folder):
            C.forget(self)
            return 0
        n = 0
        for fn in os.listdir(folder):
            if (fn.startswith("dyn.") and fn.endswith(".aprgeo")) or fn == "meta.json":
                os.remove(os.path.join(folder, fn))
                n += 1
        C.forget(self)
        return n


# --------------------------------------------------------------------- Dynamics Import / File Cache
class APR_GEO_dynimport(APR_Node, bpy.types.Node):
    """Fetch simulated objects (by name pattern) from a Dynamics Network's cache"""
    bl_idname = "APR_GEO_dynimport"
    bl_label = "Dynamics Import"
    bl_icon = "IMPORT"
    CATEGORY = "Dynamics"
    INPUTS = ()
    TIME_DEP = True
    PARAMS = ("dynpath", "objpattern")
    dynpath: PR.S("Dynamics Network", "../dynnet1", desc="Path to a Dynamics Network node")
    objpattern: PR.S("Objects", "*", desc="Object name pattern(s), space separated, e.g. cloth* collider")

    def _net(self, p):
        n, _ = C.resolve_parm(self, p["dynpath"].strip().rstrip("/") + "/_")
        return n if n is not None and n.bl_idname == "APR_GEO_dynnet" else None

    def extra_key(self, ctx, p):
        n = self._net(p)
        e = C.entry(n) if n is not None else None
        return (n.name if n else None, e.key if e else None)

    def cook(self, ctx, ins, p):
        n = self._net(p)
        if n is None:
            raise C.NodeError(f"No Dynamics Network at '{p['dynpath']}'")
        g, _k = C.cook_node(n, ctx)
        pats = p["objpattern"].split() or ["*"]
        if pats == ["*"] or "name" not in g.point:
            return g
        names = g.point["name"]
        keep = np.zeros(g.npoints, bool)
        for u in set(names.tolist()):
            if any(fnmatch.fnmatchcase(str(u), pt) for pt in pats):
                keep |= names == u
        return g.keep_points(keep)


class APR_GEO_filecache(APR_Node, bpy.types.Node):
    """Save the input to disk per frame (Save to Disk), then Load from Disk to skip cooking upstream"""
    bl_idname = "APR_GEO_filecache"
    bl_label = "File Cache"
    bl_icon = "DISK_DRIVE"
    CATEGORY = "Import"
    OWN_INPUTS = True
    PARAMS = ("load_from_disk", "filepath", "frame_range")
    load_from_disk: PR.B("Load from Disk", False, desc="Read cached frames directly from disk instead of cooking upstream nodes")
    filepath: PR.S("Geometry File", "$HIP/geo/$OS.$F4.aprgeo", subtype="FILE_PATH", desc="File sequence pattern ($HIP blend folder, $OS node name, $F4 padded frame)")
    frame_range: PR.IV("Start/End", (1, 120), desc="Frames written by Save to Disk")

    def is_time_dependent(self, p):
        return super().is_time_dependent(p) or geo_io.is_time_dependent(p["filepath"])

    def path(self, frame, hip=None):
        hip = hip or (os.path.dirname(bpy.data.filepath) if bpy.data.filepath else bpy.app.tempdir)
        return geo_io.expand(self.filepath, frame, self.name, hip)

    def gather(self, ctx, p):
        if not p["load_from_disk"]:
            return None
        path = self.path(ctx.frame, ctx.hip)
        try:
            st = os.stat(path)
            k = (path, st.st_mtime_ns, st.st_size)
        except OSError:
            k = (path, None)
        return [[] for _ in self.inputs], [("file", k)]

    def cook(self, ctx, ins, p):
        if not p["load_from_disk"]:
            return ins.first()
        path = self.path(ctx.frame, ctx.hip)
        if not os.path.exists(path):
            ctx.warn(self, f"missing: {os.path.basename(path)}")
            return Geo()
        return _read_frame(path) if path.endswith(".aprgeo") else geo_io.read(path)

    def draw_extra(self, layout, context):
        row = layout.row()
        row.scale_y = 1.2
        row.operator("aether_procedural.filecache_save", icon="FILE_TICK").node = self.name

    def save(self, scene=None):
        scene = scene or bpy.context.scene
        srcs = C.input_nodes(self, 0)
        if not srcs:
            raise C.NodeError("Nothing connected")
        a, b = int(self.frame_range[0]), int(self.frame_range[1])
        n = 0
        for f in range(a, max(a, b) + 1):
            ctx = C.Ctx(scene, f)
            g, _k = C.cook_node(srcs[0][0], ctx)
            geo_io.write(g, self.path(f, ctx.hip))
            n += 1
        return n


# --------------------------------------------------------------------- operators
def _node(context, name):
    from ..ui.panels import active_network
    sp, tree = active_network(context)
    return tree.nodes.get(name) if tree else None


class APR_OT_dop_bake(bpy.types.Operator):
    """Bake the simulation over its frame range (runs the solvers in an isolated temporary scene)"""
    bl_idname = "aether_procedural.dyn_bake"
    bl_label = "Bake Simulation"
    node: bpy.props.StringProperty(description="Target Dynamics Network node name")

    def execute(self, context):
        n = _node(context, self.node)
        if n is None:
            return {"CANCELLED"}
        wm = context.window_manager
        wm.progress_begin(0, 100)
        if context.window:
            context.window.cursor_set("WAIT")
        try:
            m = n.bake(context.scene, lambda k, t: wm.progress_update(int(100 * k / max(t, 1))))
        except C.NodeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            wm.progress_end()
            if context.window:
                context.window.cursor_set("DEFAULT")
        C.schedule()
        self.report({"INFO"}, f"Baked frames {m['start']}-{m['end']} in {m['seconds']:.1f}s")
        return {"FINISHED"}


class APR_OT_dop_clear(bpy.types.Operator):
    """Delete this Dynamics Network's cached frames"""
    bl_idname = "aether_procedural.dyn_clear"
    bl_label = "Clear Cache"
    node: bpy.props.StringProperty(description="Target Dynamics Network node name")

    def execute(self, context):
        n = _node(context, self.node)
        if n is None:
            return {"CANCELLED"}
        k = n.clear_cache()
        C.schedule()
        self.report({"INFO"}, f"Removed {k} cache file(s)")
        return {"FINISHED"}


class APR_OT_filecache_save(bpy.types.Operator):
    """Cook the input for every frame in range and write it to disk"""
    bl_idname = "aether_procedural.filecache_save"
    bl_label = "Save to Disk"
    node: bpy.props.StringProperty(description="Target File Cache geometry node name")

    def execute(self, context):
        n = _node(context, self.node)
        if n is None:
            return {"CANCELLED"}
        try:
            k = n.save(context.scene)
        except C.NodeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        n.load_from_disk = True
        self.report({"INFO"}, f"Wrote {k} frame(s)")
        return {"FINISHED"}


CLASSES = (APR_DYN_object, APR_DYN_static, APR_DYN_merge, APR_DYN_dot, APR_GEO_dynnet, APR_GEO_dynimport, APR_GEO_filecache,
           APR_OT_dop_bake, APR_OT_dop_clear, APR_OT_filecache_save)
