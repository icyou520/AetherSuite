"""Flow nodes: File, Time Shift, Subnet / Subnet Input, For-Each (Begin + End blocks)."""

import hashlib
import os

import bpy
import numpy as np

from .. import cook as C
from .. import params as PR
from ..geo import Geo, connectivity
from ..trees import APR_Node


# --------------------------------------------------------------------- File
class APR_GEO_file(APR_Node, bpy.types.Node):
    """Read geometry from disk (.obj .ply .stl .aprgeo natively; .abc .usd .fbx .glb via Blender) or write it"""
    bl_idname = "APR_GEO_file"
    bl_label = "File"
    bl_icon = "FILE_FOLDER"
    CATEGORY = "Import"
    PARAMS = ("mode", "filepath", "missing")
    mode: PR.E("File Mode", [("READ", "Read Files", ""), ("WRITE", "Write Files", "Write input 1 on every cook"),
                             ("NONE", "No Operation", "Pass input 1 through")], desc="Read geometry from disk, write input geometry to disk, or pass through")
    filepath: PR.S("Geometry File", "$HIP/geo/$OS.$F4.aprgeo", subtype="FILE_PATH",
                   desc="$F / $F4 frame, $HIP blend folder, $OS node name")
    missing: PR.E("Missing Frame", [("ERROR", "Report Error", ""), ("EMPTY", "No Geometry", "")], desc="Action when a read file does not exist on disk")

    def is_time_dependent(self, p):
        from .. import geo_io
        return super().is_time_dependent(p) or geo_io.is_time_dependent(p["filepath"])

    def _path(self, ctx, p):
        from .. import geo_io
        return geo_io.expand(p["filepath"], ctx.frame, self.name, ctx.hip)

    def extra_key(self, ctx, p):
        if p["mode"] != "READ":
            return None
        path = self._path(ctx, p)
        try:
            st = os.stat(path)
            return (path, st.st_mtime_ns, st.st_size)
        except OSError:
            return (path, None)

    def cook(self, ctx, ins, p):
        from .. import geo_io
        if p["mode"] == "NONE":
            return ins.first()
        path = self._path(ctx, p)
        if p["mode"] == "WRITE":
            g = ins.first()
            geo_io.write(g, path)
            return g
        if not os.path.exists(path):
            if p["missing"] == "EMPTY":
                ctx.warn(self, f"missing: {os.path.basename(path)}")
                return Geo()
            raise C.NodeError(f"File not found: {path}")
        return geo_io.read(path)


# --------------------------------------------------------------------- Time Shift
class APR_GEO_timeshift(APR_Node, bpy.types.Node):
    """Cook the input at another frame (freeze, offset or retime)"""
    bl_idname = "APR_GEO_timeshift"
    bl_label = "Time Shift"
    bl_icon = "TIME"
    CATEGORY = "Utility"
    OWN_INPUTS = True
    PARAMS = ("frame", "clamp", "frame_range")
    frame: PR.F("Frame", 1.0, desc="Defaults to the expression $F; type a number to freeze")
    clamp: PR.B("Clamp to Range", False, desc="Clamp the evaluated frame number between Range start and end")
    frame_range: PR.V("Range", (1.0, 250.0), size=2, subtype="NONE", desc="Minimum and maximum frame bounds when Clamp to Range is enabled")

    def on_init(self):
        e = self.exprs.add()
        e.param, e.text, e.enabled = "frame", "$F", True

    def _frame(self, p):
        f = p["frame"]
        if p["clamp"]:
            f = min(max(f, p["frame_range"][0]), p["frame_range"][1])
        return f

    def gather(self, ctx, p):
        return C.gather_inputs(self, ctx, ctx.at_frame(self._frame(p)))

    def cook(self, ctx, ins, p):
        return ins.first()


# --------------------------------------------------------------------- Subnet
_SUBNET_OUT = {}


class APR_GEO_subnet(APR_Node, bpy.types.Node):
    """Collapse a network into one node / Aether Asset (dive in with I; promote parameters & save as Aether Asset)"""
    bl_idname = "APR_GEO_subnet"
    bl_label = "Subnetwork"
    bl_icon = "NODETREE"
    CATEGORY = "Utility"
    CHILD = "GEO"
    INPUTS = ("Input 1", "Input 2", "Input 3", "Input 4")
    asset_name: PR.S("Asset Name", desc="Name when saved as an Aether Asset")

    def draw_label(self):
        return self.asset_name or self.name

    def setup_child(self):
        t = self.child
        a = t.nodes.new("APR_GEO_subnetinput")
        a.location = (0, 0)
        o = t.nodes.new("APR_GEO_output")
        o.location = (0, -160)
        t.links.new(a.outputs[0], o.inputs[0])
        o.flag_display = o.flag_render = True

    def extra_key(self, ctx, p):
        i = C.nid(self)
        ins = ctx.current.get(i)
        ctx.subnet.append((ins.lists if ins else [], ctx.keys.get(i, ())))
        try:
            out = C.output_node(self.child) if self.child else None
            g, k = C.cook_node(out, ctx) if out else (Geo(), "empty")
        finally:
            ctx.subnet.pop()
        _SUBNET_OUT[i] = g
        return k

    def cook(self, ctx, ins, p):
        return _SUBNET_OUT.pop(C.nid(self), None) or Geo()

    def draw_extra(self, layout, context):
        if self.spares:
            box = layout.box()
            box.label(text="Promoted Parameters", icon="PROPERTIES")
            for s in self.spares:
                r = box.row(align=True)
                r.label(text=s.name)
                r.prop(s, {"FLOAT": "f", "INT": "i", "VECTOR": "v", "COLOR": "c", "STRING": "s"}[s.kind], text="")
        box = layout.box()
        box.label(text="Aether Asset", icon="ASSET_MANAGER")
        box.prop(self, "asset_name", text="Name")
        row = box.row(align=True)
        op = row.operator("aether_procedural.asset_promote", text="Promote Param", icon="EXPORT")
        op.subnet, op.tree = self.name, self.id_data.name
        op2 = row.operator("aether_procedural.asset_save", text="Save Asset", icon="FILE_TICK")
        op2.subnet, op2.tree = self.name, self.id_data.name


class APR_GEO_subnetinput(APR_Node, bpy.types.Node):
    """Inside a subnet: one of the subnet node's inputs"""
    bl_idname = "APR_GEO_subnetinput"
    bl_label = "Subnet Input"
    bl_icon = "IMPORT"
    CATEGORY = "Utility"
    INPUTS = ()
    PARAMS = ("input_index",)
    input_index: PR.I("Input", 0, min=0, max=3, desc="0 = first input of the subnet node")

    def cook(self, ctx, ins, p):
        if not ctx.subnet:
            return Geo()
        lists = ctx.subnet[-1][0]
        i = p["input_index"]
        if i < len(lists) and lists[i]:
            return lists[i][0]
        return Geo()


# --------------------------------------------------------------------- For-Each
def _reaches(node, target, memo):
    k = node.name
    if k in memo:
        return memo[k]
    memo[k] = False
    if node == target:
        memo[k] = True
        return True
    for s in range(len(node.inputs)):
        for src, _ in C.input_nodes(node, s):
            if _reaches(src, target, memo):
                memo[k] = True
                return True
    return False


def _tree_sig(tree, ctx, depth=0):
    if tree is None or depth > 8:
        return None
    parts = []
    for n in tree.nodes:
        if not hasattr(n, "eval_params"):
            continue
        try:
            kv = tuple(sorted((k, C._key_value(v)) for k, v in n.eval_params(ctx).items()))
        except Exception as e:
            kv = str(e)
        parts.append((n.name, n.bl_idname, kv, n.flag_bypass, n.flag_display,
                      _tree_sig(n.child, ctx, depth + 1) if n.child else None,
                      tuple(sorted((len(s.links), s.links[0].from_node.name if s.links else "") for s in n.inputs))))
    return hashlib.blake2b(repr(parts).encode(), digest_size=10).hexdigest()


def body_signature(node, begin, ctx, memo, seen):
    if node == begin:
        return ("begin",)
    if node.name in seen:
        return seen[node.name]
    if not _reaches(node, begin, memo):
        _, k = C.cook_node(node, ctx)
        seen[node.name] = ("ext", k)
        return seen[node.name]
    try:
        p = node.eval_params(ctx)
        kv = tuple(sorted((k, C._key_value(v)) for k, v in p.items()))
        extra = node.extra_key(ctx, p) if node.bl_idname != "APR_GEO_subnet" else _tree_sig(node.child, ctx)
        td = ctx.frame if node.is_time_dependent(p) else None
    except Exception as e:
        kv, extra, td = str(e), None, None
    ins = []
    for s in range(len(node.inputs)):
        for src, _ in C.input_nodes(node, s):
            ins.append((s, body_signature(src, begin, ctx, memo, seen)))
    sig = (node.bl_idname, node.name, node.flag_bypass, kv, C._key_value(extra) if not isinstance(extra, tuple)
           else extra, td, tuple(ins))
    seen[node.name] = sig
    return sig


PIECES = [("CONNECTED", "Connected Pieces", "Each connected piece of geometry"),
          ("ATTRIBUTE", "Named / Attribute Pieces", "One iteration per unique value of an attribute"),
          ("POINTS", "Each Point", ""), ("PRIMS", "Each Primitive", ""),
          ("NUMBER", "Count (Fetch Input)", "N iterations over the whole input"),
          ("FEEDBACK", "Feedback", "Each iteration receives the previous iteration's output")]


class APR_GEO_foreach_begin(APR_Node, bpy.types.Node):
    """For-Each Begin: inside the loop it outputs the current piece (or the feedback geometry)"""
    bl_idname = "APR_GEO_foreach_begin"
    bl_label = "Block Begin"
    bl_icon = "LOOP_FORWARDS"
    CATEGORY = "Utility"
    TAB = False

    def paired_end(self):
        for n in self.id_data.nodes:
            if n.bl_idname == "APR_GEO_foreach_end" and n.begin_name == self.name:
                return n
        return None

    def cook(self, ctx, ins, p):
        me = C.nid(self)
        for e in reversed(ctx.loop):
            if e[0] == me:
                return e[2]
        end = self.paired_end()
        if end is not None:
            pe = end.eval_params(ctx)
            pieces = end.pieces(ins.first(), pe)
            if pieces:
                return pieces[0][0]
        return ins.first()

    def draw_extra(self, layout, context):
        end = self.paired_end()
        layout.label(text=f"Block End: {end.name}" if end else "No Block End points at this node", icon="LINKED")


class APR_GEO_foreach_end(APR_Node, bpy.types.Node):
    """For-Each loop (Block End). Adding it also creates its Block Begin; build the body between them"""
    bl_idname = "APR_GEO_foreach_end"
    bl_label = "For-Each Loop"
    bl_icon = "LOOP_BACK"
    CATEGORY = "Utility"
    OWN_INPUTS = True
    PARAMS = ("begin_name", "piece", "piece_attr", "iterations", "max_iterations")
    begin_name: PR.S("Block Begin", desc="Name of the Block Begin node of this loop")
    piece: PR.E("Iterate Over", PIECES, desc="How to split the input per iteration (Connected pieces, Attribute, Points, Prims, Count, or Feedback)")
    piece_attr: PR.S("Piece Attribute", "name", desc="Point or primitive attribute whose unique values define each loop piece")
    iterations: PR.I("Iterations", 10, min=1, smax=1000, desc="Number of loop passes for Count or Feedback modes")
    max_iterations: PR.I("Max Iterations", 0, min=0, desc="Stop after this many pieces (0 = all)")

    def parm_visible(self, name):
        if name == "piece_attr":
            return self.piece == "ATTRIBUTE"
        if name == "iterations":
            return self.piece in ("NUMBER", "FEEDBACK")
        return True

    def on_init(self):
        t = self.id_data
        b = t.nodes.new("APR_GEO_foreach_begin")
        self.begin_name = b.name
        t.links.new(b.outputs[0], self.inputs[0])
        b.flag_display = b.flag_render = False
        self.flag_display = self.flag_render = True

    def entry_node(self):
        return self.id_data.nodes.get(self.begin_name) or self

    def after_place(self):
        b = self.id_data.nodes.get(self.begin_name)
        if b is not None:
            self.location = (b.location.x, b.location.y - 220)
            b.select = True

    def on_free(self):
        pass

    def _begin(self, p):
        b = self.id_data.nodes.get(p["begin_name"])
        if b is None or b.bl_idname != "APR_GEO_foreach_begin":
            raise C.NodeError(f"Block Begin '{p['begin_name']}' not found")
        return b

    def gather(self, ctx, p):
        b = self._begin(p)
        lists, keys = C.gather_inputs(b, ctx)
        src = C.input_nodes(self, 0)
        body = body_signature(src[0][0], b, ctx, {}, {}) if src else None
        return lists, list(keys) + [("body", C._hash(body))]

    def pieces(self, g, p):
        """[(piece_geo, label)] for merge modes; feedback / count handled in cook."""
        mode = p["piece"]
        out = []
        if mode in ("NUMBER", "FEEDBACK"):
            return [(g, i) for i in range(p["iterations"])]
        if mode == "CONNECTED":
            if g.nprims:
                _, rid = connectivity(g)
                for k in range(int(rid.max()) + 1 if len(rid) else 0):
                    out.append((g.keep_prims(rid == k), k))
            else:
                mode = "POINTS"
        if mode == "ATTRIBUTE":
            name = p["piece_attr"].strip()
            cls = "prim" if name in g.prim else ("point" if name in g.point else None)
            if cls is None:
                raise C.NodeError(f"piece attribute '{name}' not found")
            vals = np.asarray(g.attrs(cls)[name])
            keys = vals.astype(str) if vals.dtype == object else vals.reshape(len(vals), -1)[:, 0]
            for v in dict.fromkeys(keys.tolist()):
                m = keys == v
                piece = g.keep_prims(m) if cls == "prim" else g.keep_points(m)
                piece.detail["value"] = np.array(v, object) if isinstance(v, str) else np.float32(v)
                out.append((piece, v))
        elif mode == "POINTS":
            for i in range(g.npoints):
                m = np.zeros(g.npoints, bool)
                m[i] = True
                out.append((g.keep_points(m), i))
        elif mode == "PRIMS":
            for i in range(g.nprims):
                m = np.zeros(g.nprims, bool)
                m[i] = True
                out.append((g.keep_prims(m), i))
        if p["max_iterations"] > 0:
            out = out[:p["max_iterations"]]
        return out

    def cook(self, ctx, ins, p):
        b = self._begin(p)
        src = ins.first()
        body = C.input_nodes(self, 0)
        if not body:
            return src
        body_node = body[0][0]
        me = C.nid(b)
        mode = p["piece"]
        if mode == "FEEDBACK":
            cur = src
            n = p["iterations"]
            for it in range(n):
                piece = cur.copy()
                piece.detail["iteration"] = np.int32(it)
                piece.detail["numiterations"] = np.int32(n)
                ctx.loop.append((me, (me, it, C._hash(("fb", it))), piece, it, n))
                try:
                    cur, _ = C.cook_node(body_node, ctx)
                finally:
                    ctx.loop.pop()
            return cur
        pieces = self.pieces(src, p)
        n = len(pieces)
        results = []
        for it, (piece, label) in enumerate(pieces):
            piece = piece.copy()
            piece.detail["iteration"] = np.int32(it)
            piece.detail["numiterations"] = np.int32(n)
            ctx.loop.append((me, (me, it), piece, it, n))
            try:
                g, _ = C.cook_node(body_node, ctx)
            finally:
                ctx.loop.pop()
            results.append(g)
        out = Geo.merge(results) if results else Geo()
        if out is not None:
            out = out.copy()
            for k in ("iteration", "numiterations", "value"):
                out.detail.pop(k, None)
        return out


# --------------------------------------------------------------------- Geometry Solver (frame-to-frame RAM feedback)
_SOLVER_CACHE = {}


class APR_GEO_prevframe(APR_Node, bpy.types.Node):
    """Inside a Geometry Solver: outputs the geometry produced on the previous frame (or Input 1 on Start Frame)"""
    bl_idname = "APR_GEO_prevframe"
    bl_label = "Prev Frame"
    bl_icon = "RECOVER_LAST"
    CATEGORY = "Dynamics"
    INPUTS = ()

    def cook(self, ctx, ins, p):
        if ctx.solver_prev is not None:
            return ctx.solver_prev.copy()
        if ctx.subnet and ctx.subnet[-1][0] and ctx.subnet[-1][0][0]:
            return ctx.subnet[-1][0][0][0].copy()
        return Geo()


class APR_GEO_geosolver(APR_Node, bpy.types.Node):
    """Geometry Solver: dive in (I) to run any geometry network iteratively frame-by-frame with RAM feedback"""
    bl_idname = "APR_GEO_geosolver"
    bl_label = "Geometry Solver"
    bl_icon = "PHYSICS"
    CATEGORY = "Dynamics"
    CHILD = "GEO"
    INPUTS = ("Input 1", "Input 2", "Input 3", "Input 4")
    TIME_DEP = True
    OWN_INPUTS = True
    PARAMS = ("start_frame", "substeps", "max_frames")
    start_frame: PR.I("Start Frame", 1, desc="First frame where the solver resets to Input 1")
    substeps: PR.I("Substeps", 1, min=1, max=16, desc="Number of iterative solver substeps evaluated per frame")
    max_frames: PR.I("Max Cached Frames", 500, min=10, max=5000, desc="Maximum number of simulated frames kept in RAM cache")

    def setup_child(self):
        t = self.child
        pf = t.nodes.new("APR_GEO_prevframe")
        pf.name = "Prev_Frame"
        pf.location = (-100, 120)
        inp = t.nodes.new("APR_GEO_subnetinput")
        inp.name = "Input_1"
        inp.location = (100, 120)
        o = t.nodes.new("APR_GEO_output")
        o.location = (0, -80)
        t.links.new(pf.outputs[0], o.inputs[0])
        pf.flag_display = pf.flag_render = False
        inp.flag_display = inp.flag_render = False
        o.flag_display = o.flag_render = True

    def gather(self, ctx, p):
        # Gather inputs at start_frame for initial signature, plus current frame inputs
        f = int(round(ctx.frame))
        sf = int(p["start_frame"])
        lists, keys = C.gather_inputs(self, ctx)
        if f != sf:
            _, k0 = C.gather_inputs(self, ctx, ctx.at_frame(sf))
        else:
            k0 = keys
        sig = C._hash((sf, p["substeps"], _tree_sig(self.child, ctx), tuple(k0)))
        return lists, list(keys) + [("solver_sig", sig), ("frame", f)]

    def cook(self, ctx, ins, p):
        if self.child is None:
            return ins.first()
        sf = int(p["start_frame"])
        substeps = max(1, int(p["substeps"]))
        target = int(round(ctx.frame))
        me = C.nid(self)

        # Cook start_frame input 1 for signature
        c0 = ctx.at_frame(sf)
        lists0, k0 = C.gather_inputs(self, c0)
        init_geo = lists0[0][0].copy() if (lists0 and lists0[0]) else Geo()
        sig = C._hash((sf, substeps, _tree_sig(self.child, c0), tuple(k0)))

        slot = _SOLVER_CACHE.get(me)
        if slot is None or slot["sig"] != sig:
            slot = {"sig": sig, "frames": {sf: init_geo}}
            _SOLVER_CACHE[me] = slot
        frames = slot["frames"]

        if target <= sf:
            return frames[sf]
        if target in frames:
            return frames[target]

        out_node = C.output_node(self.child)
        if out_node is None:
            return init_geo

        # Resume from the highest cached frame <= target
        have = [fr for fr in frames if sf <= fr <= target]
        cur_f = max(have) if have else sf
        cur_g = frames[cur_f]

        max_f = int(p["max_frames"])
        for f in range(cur_f + 1, target + 1):
            for sub in range(substeps):
                tf = (f - 1) + (sub + 1) / float(substeps)
                cf = ctx.at_frame(tf)
                flists, fkeys = C.gather_inputs(self, cf)
                step_key = (("solver_step", f, sub, C._hash((f, sub, cur_g.npoints, cur_g.nprims))),)
                cf.solver_prev = cur_g
                cf.subnet.append((flists, tuple(fkeys) + step_key))
                try:
                    cur_g, _ = C.cook_node(out_node, cf)
                finally:
                    cf.subnet.pop()
                    cf.solver_prev = None
            frames[f] = cur_g
            if len(frames) > max_f:
                oldest = min(k for k in frames if k != sf)
                del frames[oldest]
        return cur_g

    def reset_cache(self):
        _SOLVER_CACHE.pop(C.nid(self), None)
        C.forget(self)

    def draw_extra(self, layout, context):
        slot = _SOLVER_CACHE.get(C.nid(self))
        n = len(slot["frames"]) if slot else 0
        row = layout.row(align=True)
        op = row.operator("aether_procedural.solver_reset", text=f"Reset Cache ({n}f)", icon="FILE_REFRESH")
        op.node, op.tree = self.name, self.id_data.name


class APR_OT_solver_reset(bpy.types.Operator):
    """Clear this Geometry Solver's RAM simulation cache"""
    bl_idname = "aether_procedural.solver_reset"
    bl_label = "Reset Geometry Solver"
    node: bpy.props.StringProperty(description="Target Geometry Solver node name")
    tree: bpy.props.StringProperty(description="Owning network node tree name")

    def execute(self, context):
        t = bpy.data.node_groups.get(self.tree)
        n = t.nodes.get(self.node) if t else None
        if n is not None and hasattr(n, "reset_cache"):
            n.reset_cache()
            C.schedule(t)
        return {"FINISHED"}


CLASSES = (APR_GEO_file, APR_GEO_timeshift, APR_GEO_subnet, APR_GEO_subnetinput, APR_GEO_foreach_begin,
           APR_GEO_foreach_end, APR_GEO_prevframe, APR_GEO_geosolver, APR_OT_solver_reset)
