"""Bridge nodes: run geometry through standard Blender (any mesh modifier, Geometry Nodes groups, bmesh operators)
and the Tessera remesher."""

import hashlib
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import uuid

import bmesh
import bpy
import numpy as np

from .. import carrier as CR
from .. import cook as C
from .. import geo_io, meshio
from .. import params as PR
from ..geo import Geo, parse_group, triangles
from ..trees import APR_Node

MOD_NAME = "APR"
REALIZE_TREE = "APR Realize Instances"

# ------------------------------------------------------------------ RNA helpers
_SKIP = {"rna_type", "name", "type", "show_viewport", "show_render", "show_in_editmode", "show_on_cage",
         "show_expanded", "is_active", "use_pin_to_last", "is_override_data", "use_apply_on_spline",
         "execution_time", "persistent_uid", "show_in_editmode", "is_override_data", "debug_options"}
_OPERAND = ("object", "target", "offset_object", "mirror_object", "start_cap", "end_cap")


def _editable(struct):
    for p in struct.bl_rna.properties:
        if p.identifier in _SKIP or p.is_readonly or p.type == "COLLECTION":
            continue
        yield p


def _val(v):
    if isinstance(v, bpy.types.ID):
        try:
            return ("ID", v.name_full)
        except ReferenceError:
            return None
    if isinstance(v, bpy.types.bpy_struct):
        return None
    if hasattr(v, "__len__") and not isinstance(v, str):
        try:
            return tuple(round(x, 7) if isinstance(x, float) else x for x in v)
        except TypeError:
            return None
    if isinstance(v, float):
        return round(v, 7)
    return v


def rna_signature(struct):
    out = []
    for p in _editable(struct):
        try:
            out.append((p.identifier, _val(getattr(struct, p.identifier))))
        except Exception:
            pass
    return tuple(out)


def rna_copy(src, dst):
    for p in _editable(src):
        v = getattr(src, p.identifier)
        if isinstance(v, bpy.types.bpy_struct) and not isinstance(v, bpy.types.ID):
            continue
        try:
            setattr(dst, p.identifier, v)
        except Exception:
            pass


def referenced_objects(struct):
    obs = []
    for p in _editable(struct):
        if p.type == "POINTER":
            v = getattr(struct, p.identifier, None)
            if isinstance(v, bpy.types.Object) and not v.get("apr_carrier"):
                obs.append(v)
    return obs


def track_objects(obs):
    for o in obs:
        C.REFS["objects"].add(o.name)
    return tuple((o.name, C.version("OB", o.name), tuple(map(tuple, o.matrix_world))) for o in obs)


def _input_key(node, ctx):
    return repr(ctx.keys.get(C.nid(node)))


# ------------------------------------------------------------------ carriers owned by a node
class CarrierMixin:
    carrier_id: bpy.props.StringProperty(options={"HIDDEN"}, description="Internal unique ID for this node's hidden Blender carrier object")

    def carrier_name(self, suffix=""):
        if not self.carrier_id:
            self.carrier_id = uuid.uuid4().hex[:10]
        return f"APR_carrier_{self.carrier_id}{suffix}"

    def carrier(self, create=True, suffix=""):
        name = self.carrier_name(suffix)
        ob = bpy.data.objects.get(name)
        if ob is None and create:
            ob = CR.persistent(f"{self.carrier_id}{suffix}", None)
            ob["apr_owner"] = self.carrier_id
        return ob

    def feed(self, ob, geo, key):
        """Write the input geometry only when it changed (keeps modifier caches warm)."""
        if ob.get("apr_in_key") != key:
            meshio.to_mesh(geo, ob.data)
            ob["apr_in_key"] = key

    def aux(self, index, geo, key):
        ob = self.carrier(suffix=f"_in{index}")
        self.feed(ob, geo, key)
        return ob

    def free_carriers(self):
        if not self.carrier_id:
            return
        for o in [o for o in bpy.data.objects if o.name.startswith(f"APR_carrier_{self.carrier_id}")]:
            try:
                CR.remove(o)
            except (ReferenceError, RuntimeError):
                pass

    def evaluate_carrier(self, ob, world=False):
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        return meshio.from_geometry_set(ob.evaluated_get(dg)) if hasattr(bpy.types.Object, "evaluated_geometry") \
            else meshio.from_object(ob, dg, world=world)


# ------------------------------------------------------------------ Blender Modifier node
_MESH_MODS = ("ARRAY", "BEVEL", "BOOLEAN", "BUILD", "CAST", "CORRECTIVE_SMOOTH", "CURVE", "DATA_TRANSFER",
              "DECIMATE", "DISPLACE", "EDGE_SPLIT", "LAPLACIANSMOOTH", "LATTICE", "MASK", "MESH_DEFORM",
              "MIRROR", "NORMAL_EDIT", "OCEAN", "REMESH", "SCREW", "SHRINKWRAP", "SIMPLE_DEFORM", "SKIN", "SMOOTH",
              "SOLIDIFY", "SUBSURF", "SURFACE_DEFORM", "TRIANGULATE", "UV_PROJECT", "UV_WARP", "WARP", "WAVE",
              "WEIGHTED_NORMAL", "WELD", "WIREFRAME", "MULTIRES", "LAPLACIANDEFORM", "VERTEX_WEIGHT_EDIT",
              "VERTEX_WEIGHT_MIX", "VERTEX_WEIGHT_PROXIMITY")


def _mod_items():
    items = []
    for it in bpy.types.Modifier.bl_rna.properties["type"].enum_items:
        if it.identifier in _MESH_MODS:
            items.append((it.identifier, it.name, it.description, it.icon, len(items)))
    return items or [("SUBSURF", "Subdivision Surface", "", "MOD_SUBSURF", 0)]


_MOD_ITEMS = _mod_items()


def _mod_type_update(self, context):
    self.modifier(reset=True)
    PR.touch(self, context)


class APR_GEO_blendermodifier(CarrierMixin, APR_Node, bpy.types.Node):
    """Any Blender mesh modifier as a procedural node (its full settings are this node's parameters)"""
    bl_idname = "APR_GEO_blendermodifier"
    bl_label = "Blender Modifier"
    bl_icon = "MODIFIER"
    CATEGORY = "Blender"
    INPUTS = ("Input 1", "Operand")
    PARAMS = ("mod_type",)
    mod_type: bpy.props.EnumProperty(name="Modifier", description="Blender mesh modifier to apply procedurally to the input geometry",
                                     items=_MOD_ITEMS, default=_MOD_ITEMS[0][0] if not any(
        i[0] == "SUBSURF" for i in _MOD_ITEMS) else "SUBSURF", update=_mod_type_update)

    def modifier(self, reset=False):
        ob = self.carrier()
        m = ob.modifiers.get(MOD_NAME)
        if m is not None and (reset or m.type != self.mod_type):
            ob.modifiers.remove(m)
            m = None
        if m is None:
            m = ob.modifiers.new(MOD_NAME, self.mod_type)
            if self.mod_type == "SUBSURF":
                m.levels = 2
        return m

    def on_init(self):
        self.carrier_id = uuid.uuid4().hex[:10]
        self.modifier()

    def on_copy(self, node):
        src = node.modifier()
        self.carrier_id = uuid.uuid4().hex[:10]
        rna_copy(src, self.modifier())

    def on_free(self):
        self.free_carriers()

    def extra_key(self, ctx, p):
        m = self.modifier()
        return (rna_signature(m), track_objects(referenced_objects(m)))

    def draw_extra(self, layout, context):
        m = self.carrier(create=False)
        m = m.modifiers.get(MOD_NAME) if m else None
        if m is None:
            layout.operator("aether_procedural.carrier_repair", icon="FILE_REFRESH").node = self.name
            return
        box = layout.box()
        col = box.column()
        for p in _editable(m):
            if p.type == "POINTER" and not isinstance(getattr(m, p.identifier, None), (bpy.types.ID, type(None))):
                continue
            col.prop(m, p.identifier)
        if self.inputs[1].is_linked:
            layout.label(text="Operand input drives the modifier's object/target", icon="LINKED")

    def cook(self, ctx, ins, p):
        ob = self.carrier()
        m = self.modifier()
        self.feed(ob, ins.first(), _input_key(self, ctx))
        if ins.connected(1):
            aux = self.aux(2, ins[1], repr([k for k in ctx.keys.get(C.nid(self), ()) if k[0] == 1]))
            for name in _OPERAND:
                if hasattr(m, name) and m.bl_rna.properties[name].type == "POINTER":
                    try:
                        if getattr(m, name) is None or getattr(m, name).get("apr_carrier"):
                            setattr(m, name, aux)
                            break
                    except (TypeError, AttributeError):
                        pass
        return self.evaluate_carrier(ob)


# ------------------------------------------------------------------ Geometry Nodes node
def _gn_poll(self, tree):
    return tree.bl_idname == "GeometryNodeTree"


def _gn_sockets(ng, in_out="INPUT"):
    if ng is None:
        return []
    return [i for i in ng.interface.items_tree if getattr(i, "item_type", "") == "SOCKET" and i.in_out == in_out]


def _gn_input(mod, ident):
    props = getattr(mod, "properties", None)
    if props is not None and hasattr(props, "inputs"):
        return getattr(props.inputs, ident, None)
    return None


def _gn_get(mod, ident):
    s = _gn_input(mod, ident)
    if s is not None:
        return getattr(s, "value", None)
    try:
        return mod[ident]
    except (KeyError, TypeError):
        return None


def _gn_set(mod, ident, value):
    s = _gn_input(mod, ident)
    if s is not None and hasattr(s, "value"):
        s.value = value
        return
    try:
        mod[ident] = value
    except TypeError:
        pass


def _tree_uses_time(ng, seen=None):
    seen = seen or set()
    if ng is None or ng.name in seen:
        return False
    seen.add(ng.name)
    for n in ng.nodes:
        if n.bl_idname in ("GeometryNodeInputSceneTime", "GeometryNodeSimulationInput", "GeometryNodeSimulationOutput"):
            return True
        if getattr(n, "node_tree", None) is not None and _tree_uses_time(n.node_tree, seen):
            return True
    return False


def _subtrees(ng, out=None):
    out = out if out is not None else []
    if ng is None or ng in out:
        return out
    out.append(ng)
    for n in ng.nodes:
        if getattr(n, "node_tree", None) is not None:
            _subtrees(n.node_tree, out)
    return out


_NODE_BASE = None


def tree_signature(ng):
    """Structural hash of a node tree: nodes, their settings, unlinked input values and links."""
    global _NODE_BASE
    if _NODE_BASE is None:
        _NODE_BASE = {p.identifier for p in bpy.types.Node.bl_rna.properties} | {"location", "width", "select"}
    h = hashlib.md5()
    for n in ng.nodes:
        parts = [n.name, n.bl_idname, bool(n.mute)]
        for p in n.bl_rna.properties:
            if p.identifier in _NODE_BASE or p.type == "COLLECTION":
                continue
            try:
                parts.append((p.identifier, _val(getattr(n, p.identifier))))
            except Exception:
                pass
        for s in n.inputs:
            if not s.is_linked and hasattr(s, "default_value"):
                try:
                    parts.append((s.identifier, _val(s.default_value)))
                except Exception:
                    pass
        h.update(repr(parts).encode())
    for l in ng.links:
        h.update(repr((l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier,
                       l.is_muted)).encode())
    return h.hexdigest()


def realize_tree():
    ng = bpy.data.node_groups.get(REALIZE_TREE)
    if ng is not None and ng.bl_idname == "GeometryNodeTree":
        return ng
    ng = bpy.data.node_groups.new(REALIZE_TREE, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")
    rl = ng.nodes.new("GeometryNodeRealizeInstances")
    gi.location, rl.location, go.location = (-300, 0), (0, 0), (300, 0)
    ng.links.new(gi.outputs[0], rl.inputs[0])
    ng.links.new(rl.outputs[0], go.inputs[0])
    return ng


def new_gn_group(name="APR Geometry Nodes"):
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")
    gi.location, go.location = (-300, 0), (300, 0)
    ng.links.new(gi.outputs[0], go.inputs[0])
    ng.is_modifier = True
    return ng


class APR_GEO_geometrynodes(CarrierMixin, APR_Node, bpy.types.Node):
    """Run a Geometry Nodes group on the input (group inputs become parameters; inputs 2-4 feed Object sockets)"""
    bl_idname = "APR_GEO_geometrynodes"
    bl_label = "Geometry Nodes"
    bl_icon = "GEOMETRY_NODES"
    CATEGORY = "Blender"
    INPUTS = ("Input 1", "Input 2", "Input 3", "Input 4")
    PARAMS = ("node_group", "realize")
    node_group: PR.NG("Node Group", poll=_gn_poll, desc="Geometry Nodes group to evaluate")
    realize: PR.B("Realize Instances", True, desc="Turn instances into real geometry (packed instances -> unpacked polygons)")

    def modifier(self):
        ob = self.carrier()
        m = ob.modifiers.get(MOD_NAME)
        if m is None or m.type != "NODES":
            if m is not None:
                ob.modifiers.remove(m)
            m = ob.modifiers.new(MOD_NAME, "NODES")
        if m.node_group != self.node_group:
            m.node_group = self.node_group
        r = ob.modifiers.get("APR_realize")
        if self.realize and r is None:
            r = ob.modifiers.new("APR_realize", "NODES")
            r.node_group = realize_tree()
        elif not self.realize and r is not None:
            ob.modifiers.remove(r)
        return m

    def on_init(self):
        self.carrier_id = uuid.uuid4().hex[:10]

    def on_copy(self, node):
        src = node.modifier()
        self.carrier_id = uuid.uuid4().hex[:10]
        dst = self.modifier()
        for s in _gn_sockets(self.node_group):
            v = _gn_get(src, s.identifier)
            if v is not None:
                _gn_set(dst, s.identifier, v)

    def on_free(self):
        self.free_carriers()

    def is_time_dependent(self, p):
        return super().is_time_dependent(p) or _tree_uses_time(self.node_group)

    def extra_key(self, ctx, p):
        if self.node_group is None:
            return None
        m = self.modifier()
        vals, obs = [], []
        for s in _gn_sockets(self.node_group):
            v = _gn_get(m, s.identifier)
            vals.append((s.identifier, _val(v)))
            if isinstance(v, bpy.types.Object) and not v.get("apr_carrier"):
                obs.append(v)
        trees = []
        for t in _subtrees(self.node_group):
            C.REFS["trees"].add(t.name)
            trees.append((t.name, C.version("NT", t.name), tree_signature(t)))
        return (tuple(vals), tuple(trees), track_objects(obs))

    def draw_extra(self, layout, context):
        row = layout.row(align=True)
        row.operator("aether_procedural.gn_new", icon="ADD").node = self.name
        if self.node_group is not None:
            row.operator("aether_procedural.gn_edit", icon="NODETREE").node = self.name
        if self.node_group is None:
            return
        ob = self.carrier(create=False)
        m = ob.modifiers.get(MOD_NAME) if ob else None
        if m is None or m.node_group != self.node_group:
            layout.label(text="Inputs appear after the first cook", icon="INFO")
            return
        box = layout.box()
        box.label(text="Group Inputs")
        col = box.column()
        geo_i = 0
        for s in _gn_sockets(self.node_group):
            st = getattr(s, "socket_type", "")
            if st == "NodeSocketGeometry":
                col.label(text=f"{s.name}: {'Input 1' if geo_i == 0 else 'not fed (use an Object socket)'}",
                          icon="MESH_DATA")
                geo_i += 1
                continue
            inp = _gn_input(m, s.identifier)
            if inp is not None and hasattr(inp, "value"):
                col.prop(inp, "value", text=s.name)
            elif s.identifier in m.keys() if hasattr(m, "keys") else False:
                col.prop(m, f'["{s.identifier}"]', text=s.name)
            else:
                col.label(text=f"{s.name} (field input)")

    def cook(self, ctx, ins, p):
        if self.node_group is None:
            ctx.warn(self, "No node group: pick one or click New")
            return ins.first()
        ob = self.carrier()
        m = self.modifier()
        self.feed(ob, ins.first(), _input_key(self, ctx))
        keys = ctx.keys.get(C.nid(self), ())
        obj_socks = [s for s in _gn_sockets(self.node_group) if getattr(s, "socket_type", "") == "NodeSocketObject"]
        for i in range(1, 4):
            if not ins.connected(i):
                continue
            if i - 1 >= len(obj_socks):
                ctx.warn(self, f"Input {i + 1} is connected but the group has no Object input #{i}")
                continue
            aux = self.aux(i + 1, ins[i], repr([k for k in keys if k[0] == i]))
            if _gn_get(m, obj_socks[i - 1].identifier) != aux:
                _gn_set(m, obj_socks[i - 1].identifier, aux)
        if ctx.frame != ctx.scene.frame_current and _tree_uses_time(self.node_group):
            ctx.warn(self, "Geometry Nodes evaluates at the scene frame")
        return self.evaluate_carrier(ob)


# ------------------------------------------------------------------ bmesh Op node
BM_OPS = [
    ("TRIANGULATE", "Triangulate", "Split faces into triangles"),
    ("JOIN_TRIANGLES", "Triangles to Quads", "Join triangle pairs into quads"),
    ("BEVEL", "Bevel Edges", "Bevel all (or grouped faces') edges"),
    ("BEVEL_VERTS", "Bevel Vertices", "Bevel vertices"),
    ("INSET", "Inset Region", "Inset selected faces as one region"),
    ("INSET_INDIVIDUAL", "Inset Individual", "Inset every face"),
    ("POKE", "Poke Faces", "Add a center point fan to every face"),
    ("SUBDIVIDE_EDGES", "Subdivide Edges", "Cut every edge"),
    ("UNSUBDIVIDE", "Un-Subdivide", "Reverse subdivision"),
    ("DISSOLVE_LIMIT", "Limited Dissolve", "Merge coplanar faces"),
    ("DISSOLVE_DEGENERATE", "Dissolve Degenerate", "Remove zero-area faces / zero-length edges"),
    ("REMOVE_DOUBLES", "Merge by Distance", "Weld points closer than the distance"),
    ("RECALC_NORMALS", "Recalculate Normals", "Make normals consistent (outside)"),
    ("REVERSE", "Flip Normals", "Reverse face winding"),
    ("HOLES_FILL", "Fill Holes", "Close boundary loops"),
    ("BEAUTIFY", "Beautify Faces", "Rotate triangle edges for better shape"),
    ("SMOOTH", "Smooth Vertices", "Laplacian-like point smoothing"),
    ("BISECT", "Bisect Plane", "Cut along a plane (optionally clear one side)"),
    ("CONVEX_HULL", "Convex Hull", "Convex hull of the points"),
    ("WIREFRAME", "Wireframe", "Solid wireframe from edges"),
    ("SOLIDIFY", "Solidify", "Give faces thickness"),
    ("EXTRUDE_INDIVIDUAL", "Extrude Faces Individual", "Extrude every face along its normal"),
    ("SPIN", "Spin", "Lathe the geometry around an axis"),
]
_BM_PARMS = {
    "TRIANGULATE": ("quad_method",),
    "JOIN_TRIANGLES": ("angle",),
    "BEVEL": ("amount", "segments", "profile"),
    "BEVEL_VERTS": ("amount", "segments", "profile"),
    "INSET": ("amount", "depth"),
    "INSET_INDIVIDUAL": ("amount", "depth"),
    "POKE": ("amount",),
    "SUBDIVIDE_EDGES": ("segments", "amount"),
    "UNSUBDIVIDE": ("segments",),
    "DISSOLVE_LIMIT": ("angle",),
    "DISSOLVE_DEGENERATE": ("dist",),
    "REMOVE_DOUBLES": ("dist",),
    "SMOOTH": ("amount", "segments"),
    "BISECT": ("origin", "direction", "clear"),
    "WIREFRAME": ("amount",),
    "SOLIDIFY": ("amount",),
    "EXTRUDE_INDIVIDUAL": ("amount",),
    "SPIN": ("origin", "direction", "angle", "segments"),
}


class APR_GEO_bmeshop(APR_Node, bpy.types.Node):
    """Run one of Blender's bmesh operators (bevel, inset, dissolve, bisect, hull, ...) on the input"""
    bl_idname = "APR_GEO_bmeshop"
    bl_label = "bmesh Op"
    bl_icon = "EDITMODE_HLT"
    CATEGORY = "Blender"
    PARAMS = ("op", "group", "amount", "depth", "segments", "profile", "angle", "dist", "origin", "direction",
              "clear", "quad_method")
    op: PR.E("Operation", BM_OPS, desc="Blender bmesh modeling operator to execute on the input mesh")
    group: PR.S("Group", desc="Primitive group / pattern the operation applies to (empty = all)")
    amount: PR.F("Amount", 0.1, desc="Offset / thickness / factor")
    depth: PR.F("Depth", 0.0, desc="Outward or inward raise depth for Inset operations")
    segments: PR.I("Segments", 1, min=1, smax=32, desc="Subdivision cuts, bevel segments, smooth iterations, or spin steps")
    profile: PR.F("Profile", 0.5, min=0.0, max=1.0, desc="Bevel superellipse shape (0.5 = circular round, <0.5 = concave, >0.5 = sharp)")
    angle: PR.F("Angle", 5.0, min=0.0, max=360.0, desc="Degrees")
    dist: PR.F("Distance", 0.001, min=0.0, desc="Merge or degenerate collapse distance threshold")
    origin: PR.V("Origin", desc="Plane or spin axis center point")
    direction: PR.V("Direction", (0.0, 0.0, 1.0), desc="Bisect plane normal or spin rotation axis")
    clear: PR.E("Clear", [("NONE", "Keep Both", ""), ("ABOVE", "Clear Above", ""), ("BELOW", "Clear Below", "")], desc="Optionally delete geometry above or below the bisect cut plane")
    quad_method: PR.E("Quad Method", [("BEAUTY", "Beauty", ""), ("FIXED", "Fixed", ""),
                                       ("FIXED_ALTERNATE", "Fixed Alternate", ""), ("SHORTEST_DIAGONAL",
                                                                                   "Shortest Diagonal", "")], desc="Method used to split quads when triangulating")

    def parm_visible(self, name):
        if name in ("op", "group"):
            return True
        return name in _BM_PARMS.get(self.op, ())

    def cook(self, ctx, ins, p):
        g = ins.first()
        if g.npoints == 0:
            return g
        me = bpy.data.meshes.new("APR_bm")
        try:
            meshio.to_mesh(g, me)
            bm = bmesh.new()
            try:
                bm.from_mesh(me)
                faces = list(bm.faces)
                if p["group"].strip():
                    sel = parse_group(g, p["group"], "prim")
                    closed = np.where(g.closed & (g.sizes() >= 3))[0]
                    keep = set(np.where(sel[closed])[0].tolist()) if len(closed) else set()
                    faces = [f for f in bm.faces if f.index in keep]
                self._run(bm, faces, p)
                bm.normal_update()
                bm.to_mesh(me)
            finally:
                bm.free()
            return meshio.from_mesh(me)
        finally:
            bpy.data.meshes.remove(me)

    def _run(self, bm, faces, p):
        op = p["op"]
        O = bmesh.ops
        fverts = list({v for f in faces for v in f.verts}) if faces else list(bm.verts)
        fedges = list({e for f in faces for e in f.edges}) if faces else list(bm.edges)
        if op == "TRIANGULATE":
            O.triangulate(bm, faces=faces, quad_method=p["quad_method"])
        elif op == "JOIN_TRIANGLES":
            a = math.radians(p["angle"] if p["angle"] > 0 else 40.0)
            O.join_triangles(bm, faces=faces, angle_face_threshold=a, angle_shape_threshold=a)
        elif op in ("BEVEL", "BEVEL_VERTS"):
            geom = fverts + fedges if op == "BEVEL" else fverts
            O.bevel(bm, geom=geom, offset=p["amount"], segments=max(1, p["segments"]), profile=p["profile"],
                    affect="EDGES" if op == "BEVEL" else "VERTICES", offset_type="OFFSET")
        elif op == "INSET":
            O.inset_region(bm, faces=faces, thickness=p["amount"], depth=p["depth"], use_even_offset=True)
        elif op == "INSET_INDIVIDUAL":
            O.inset_individual(bm, faces=faces, thickness=p["amount"], depth=p["depth"], use_even_offset=True)
        elif op == "POKE":
            O.poke(bm, faces=faces, offset=p["amount"])
        elif op == "SUBDIVIDE_EDGES":
            O.subdivide_edges(bm, edges=fedges, cuts=max(1, p["segments"]), use_grid_fill=True,
                              smooth=p["amount"])
        elif op == "UNSUBDIVIDE":
            O.unsubdivide(bm, verts=fverts, iterations=max(1, p["segments"]))
        elif op == "DISSOLVE_LIMIT":
            O.dissolve_limit(bm, angle_limit=math.radians(p["angle"]), verts=fverts, edges=fedges)
        elif op == "DISSOLVE_DEGENERATE":
            O.dissolve_degenerate(bm, dist=p["dist"], edges=fedges)
        elif op == "REMOVE_DOUBLES":
            O.remove_doubles(bm, verts=fverts, dist=p["dist"])
        elif op == "RECALC_NORMALS":
            O.recalc_face_normals(bm, faces=faces)
        elif op == "REVERSE":
            O.reverse_faces(bm, faces=faces)
        elif op == "HOLES_FILL":
            O.holes_fill(bm, edges=list(bm.edges), sides=0)
        elif op == "BEAUTIFY":
            O.beautify_fill(bm, faces=faces, edges=fedges)
        elif op == "SMOOTH":
            for _ in range(max(1, p["segments"])):
                O.smooth_vert(bm, verts=fverts, factor=p["amount"], use_axis_x=True, use_axis_y=True,
                              use_axis_z=True)
        elif op == "BISECT":
            n = np.asarray(p["direction"], float)
            n = n / max(np.linalg.norm(n), 1e-12)
            geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
            O.bisect_plane(bm, geom=geom, plane_co=p["origin"], plane_no=tuple(n), dist=1e-6,
                           clear_outer=p["clear"] == "ABOVE", clear_inner=p["clear"] == "BELOW")
        elif op == "CONVEX_HULL":
            r = O.convex_hull(bm, input=list(bm.verts))
            dead = [v for v in r["geom_interior"] + r["geom_unused"] if isinstance(v, bmesh.types.BMVert)]
            old = [f for f in bm.faces if f not in set(x for x in r["geom"] if isinstance(x, bmesh.types.BMFace))]
            O.delete(bm, geom=old, context="FACES_ONLY")
            if dead:
                O.delete(bm, geom=list(set(dead)), context="VERTS")
            loose = [e for e in bm.edges if not e.link_faces]
            if loose:
                O.delete(bm, geom=loose, context="EDGES")
        elif op == "WIREFRAME":
            O.wireframe(bm, faces=faces, thickness=p["amount"], use_replace=True, use_even_offset=True)
        elif op == "SOLIDIFY":
            O.solidify(bm, geom=faces, thickness=p["amount"])
        elif op == "EXTRUDE_INDIVIDUAL":
            r = O.extrude_discrete_faces(bm, faces=faces)
            for f in r["faces"]:
                f.normal_update()
                d = f.normal * p["amount"]
                for v in f.verts:
                    v.co += d
        elif op == "SPIN":
            axis = np.asarray(p["direction"], float)
            axis = axis / max(np.linalg.norm(axis), 1e-12)
            geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
            O.spin(bm, geom=geom, cent=p["origin"], axis=tuple(axis), angle=math.radians(p["angle"] or 360.0),
                   steps=max(1, p["segments"]), use_merge=abs((p["angle"] or 360.0) - 360.0) < 1e-4,
                   use_duplicate=True)


# ------------------------------------------------------------------ Tessera Remesh node
_RESULTS = {}
_FORCE = set()

_WORKER = r'''
import json, sys
import numpy as np
inp, out, cfg = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
import trimesh
from remesher import Settings, remesh_mesh
d = np.load(inp)
m = trimesh.Trimesh(d["v"], d["f"], process=False)
res = remesh_mesh(m, Settings.from_dict(cfg))
pm = res.mesh
np.savez(out, v=np.asarray(pm.vertices, np.float64), f=np.asarray(pm.faces, np.int64))
'''


def tessera_backend():
    """('inprocess', None, None) | ('subprocess', python, project_dir) | ('native', None, None)."""
    if importlib.util.find_spec("remesher") is not None:
        try:
            importlib.import_module("remesher.pipeline")
            return "inprocess", None, None
        except Exception:
            pass
    mod = sys.modules.get("remesher_blender")
    if mod is None:
        try:
            mod = importlib.import_module("remesher_blender")
        except Exception:
            mod = None
    if mod is not None and hasattr(mod, "core_command"):
        try:
            py, proj, _extra = mod.core_command()
            if py and proj and os.path.abspath(py) != os.path.abspath(sys.executable):
                return "subprocess", py, proj
            if py and proj:
                if proj not in sys.path:
                    sys.path.insert(0, proj)
                if importlib.util.find_spec("remesher") is not None:
                    return "inprocess", None, None
        except Exception:
            pass
    proj = os.environ.get("REMESHER_PROJECT_DIR", "")
    py = os.path.join(proj, ".venv", "bin", "python") if proj else ""
    if proj and os.path.isfile(py):
        return "subprocess", py, proj
    return "native", None, None


def _poly_to_geo(v, f):
    f = np.asarray(f, np.int64)
    if f.ndim == 1:
        f = f.reshape(-1, 3)
    sizes = (f >= 0).sum(1)
    verts = f[f >= 0]
    g = Geo(np.asarray(v, np.float32))
    g.starts = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    g.verts = verts.astype(np.int64)
    g.closed = np.ones(len(sizes), bool)
    return g


class APR_GEO_tessera(APR_Node, bpy.types.Node):
    """Tessera remesher: clean quads / game-ready triangles (falls back to Blender's voxel remesh + decimate)"""
    bl_idname = "APR_GEO_tessera"
    bl_label = "Tessera Remesh"
    bl_icon = "MOD_REMESH"
    CATEGORY = "Blender"
    PARAMS = ("cook_mode", ("Tessera", ("mode", "topology", "target_faces", "quality", "repair", "preserve_sharp",
                                        "crease_angle", "adaptive", "symmetry", "seed")),
              ("Fallback (no Tessera core)", ("voxel_size",)))
    cook_mode: PR.E("Cook", [("MANUAL", "On Demand (click Remesh)", "Heavy node: only recompute on request"),
                             ("AUTO", "Auto", "Recompute whenever the input or a parameter changes")], desc="Compute only when Remesh is clicked (recommended) or automatically on every change")
    mode: PR.E("Mode", [("game", "Game", ""), ("photoreal", "Photoreal", "")], desc="Optimization profile: low-poly Game asset or high-detail Photoreal mesh")
    topology: PR.E("Topology", [("auto", "Auto", ""), ("quad", "Quads", ""), ("tri", "Triangles", "")], desc="Preferred output polygon topology (Quads, Triangles, or Auto)")
    target_faces: PR.I("Target Faces", 0, min=0, desc="0 = automatic from a fidelity tolerance")
    quality: PR.E("Quality", [("fast", "Fast", ""), ("balanced", "Balanced", ""), ("best", "Best", "")], "balanced", desc="Remesh solver effort vs speed trade-off")
    repair: PR.E("Repair", [("auto", "Auto", ""), ("off", "Off", ""), ("light", "Light", ""),
                            ("rebuild", "Rebuild", ""), ("sdf", "SDF", "")], desc="Pre-remesh mesh repair stage for non-manifold or broken input meshes")
    preserve_sharp: PR.B("Preserve Sharp", True, desc="Detect and lock hard crease edges above Crease Angle")
    crease_angle: PR.F("Crease Angle", 35.0, min=0.0, max=180.0, desc="Dihedral angle threshold in degrees treated as a sharp feature edge")
    adaptive: PR.B("Adaptive Density", True, desc="Concentrate smaller polygons in high-curvature details and larger ones on flat surfaces")
    symmetry: PR.E("Symmetry", [("auto", "Auto", ""), ("x", "X", ""), ("y", "Y", ""), ("z", "Z", ""),
                                ("off", "Off", "")], "off", desc="Enforce mirror-symmetric remesh topology across the chosen axis")
    seed: PR.I("Seed", 0, desc="Random seed for deterministic remeshing")
    voxel_size: PR.F("Voxel Size", 0.0, min=0.0, desc="0 = from target faces / bounding box")

    def _hash(self, ctx, p):
        kv = tuple(sorted((k, v) for k, v in p.items() if k != "cook_mode"))
        return hashlib.md5(repr((_input_key(self, ctx), kv)).encode()).hexdigest()

    def extra_key(self, ctx, p):
        i = C.nid(self)
        r = _RESULTS.get(i)
        return (r[0] if r else None, i in _FORCE, self._hash(ctx, p) if p["cook_mode"] == "AUTO" else None)

    def _cache_path(self, ctx):
        safe = "".join(c if c.isalnum() else "_" for c in f"{self.id_data.apr_path}_{self.name}")
        return os.path.join(ctx.hip, "apr_cache", f"tessera_{safe}.aprgeo")

    def draw_extra(self, layout, context):
        kind, _py, proj = tessera_backend()
        row = layout.row(align=True)
        row.scale_y = 1.3
        row.operator("aether_procedural.tessera_cook", icon="MOD_REMESH").node = self.name
        txt = {"inprocess": "Tessera core: in Blender", "subprocess": f"Tessera core: {proj}",
               "native": "Tessera core not found: Blender voxel remesh fallback"}[kind]
        layout.label(text=txt, icon="CHECKMARK" if kind != "native" else "ERROR")

    def cook(self, ctx, ins, p):
        g = ins.first()
        i = C.nid(self)
        h = self._hash(ctx, p)
        r = _RESULTS.get(i)
        if r is None:
            path = self._cache_path(ctx)
            if os.path.isfile(path):
                try:
                    cg = geo_io.read_aprgeo(path)
                    ch = cg.detail.pop("tessera_hash", None)
                    if ch is not None:
                        r = _RESULTS[i] = (str(np.asarray(ch).reshape(-1)[0]), cg)
                except Exception:
                    r = None
        forced = i in _FORCE
        _FORCE.discard(i)
        if r is not None and r[0] == h:
            return r[1]
        if p["cook_mode"] == "MANUAL" and not forced:
            if r is not None:
                ctx.warn(self, "Out of date: click Remesh")
                return r[1]
            ctx.warn(self, "Click Remesh to compute (showing input)")
            return g
        if g.nprims == 0:
            return g
        out = self.remesh(g, p, ctx)
        _RESULTS[i] = (h, out)
        try:
            path = self._cache_path(ctx)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            sg = out.copy()
            sg.detail["tessera_hash"] = np.array([h], object)
            geo_io.write_aprgeo(sg, path)
        except Exception as e:
            ctx.warn(self, f"cache not written: {e}")
        return out

    def _settings(self, p):
        return {"mode": p["mode"], "topology": p["topology"], "target_faces": int(p["target_faces"]),
                "quality": p["quality"], "repair": p["repair"], "preserve_sharp": bool(p["preserve_sharp"]),
                "crease_angle": float(p["crease_angle"]), "adaptive": bool(p["adaptive"]),
                "symmetry": p["symmetry"], "seed": int(p["seed"]), "uv": False, "bake_normal": False,
                "bake_albedo": False, "lods": 0, "export_glb": False}

    def remesh(self, g, p, ctx):
        tri, _tv, _tp = triangles(g)
        if not len(tri):
            raise C.NodeError("Tessera needs polygons")
        kind, py, proj = tessera_backend()
        cfg = self._settings(p)
        if kind == "inprocess":
            import trimesh
            from remesher import Settings, remesh_mesh
            res = remesh_mesh(trimesh.Trimesh(g.P.astype(np.float64), tri, process=False), Settings.from_dict(cfg))
            return _poly_to_geo(res.mesh.vertices, res.mesh.faces)
        if kind == "subprocess":
            with tempfile.TemporaryDirectory(prefix="apr_tessera_") as td:
                fin, fout, wk = (os.path.join(td, n) for n in ("in.npz", "out.npz", "worker.py"))
                np.savez(fin, v=g.P.astype(np.float64), f=tri.astype(np.int64))
                with open(wk, "w") as fh:
                    fh.write(_WORKER)
                env = dict(os.environ, PYTHONPATH=proj + os.pathsep + os.environ.get("PYTHONPATH", ""))
                r = subprocess.run([py, wk, fin, fout, json.dumps(cfg)], cwd=proj, env=env, capture_output=True,
                                   text=True, timeout=1800)
                if r.returncode != 0 or not os.path.isfile(fout):
                    tail = (r.stderr or r.stdout or "").strip().splitlines()[-1:] or ["unknown error"]
                    raise C.NodeError(f"Tessera: {tail[0][:160]}")
                d = np.load(fout)
                return _poly_to_geo(d["v"], d["f"])
        ctx.warn(self, "Tessera core not found: used Blender voxel remesh")
        return self._native(g, p)

    def _native(self, g, p):
        lo, hi = g.bbox()
        diag = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) or 1.0
        target = int(p["target_faces"]) or 5000
        vs = p["voxel_size"] or max(diag / math.sqrt(target * 1.5), diag / 400.0)

        def setup(ob):
            m = ob.modifiers.new("remesh", "REMESH")
            m.mode = "VOXEL"
            m.voxel_size = vs
            m.adaptivity = 0.0
            m.use_smooth_shade = False
        out = CR.with_modifiers(g, setup)
        if out.nprims > target:
            ratio = target / max(out.nprims, 1)

            def dec(ob):
                m = ob.modifiers.new("dec", "DECIMATE")
                m.ratio = ratio
            out = CR.with_modifiers(out, dec)
        return out


# ------------------------------------------------------------------ operators
def _node(context, name):
    from ..ui.panels import active_network
    sp, tree = active_network(context)
    return tree.nodes.get(name) if tree else None


class APR_OT_tessera_cook(bpy.types.Operator):
    """Run the Tessera remesh now (the result is cached next to the .blend in apr_cache/)"""
    bl_idname = "aether_procedural.tessera_cook"
    bl_label = "Remesh"
    node: bpy.props.StringProperty(description="Target Tessera Remesh node name")

    def execute(self, context):
        n = _node(context, self.node)
        if n is None:
            return {"CANCELLED"}
        _FORCE.add(C.nid(n))
        context.window.cursor_set("WAIT")
        try:
            C.cook_all()
        finally:
            context.window.cursor_set("DEFAULT")
        e = C.entry(n)
        if e and e.error:
            self.report({"ERROR"}, e.error)
        return {"FINISHED"}


class APR_OT_gn_new(bpy.types.Operator):
    """Create a new Geometry Nodes group for this node"""
    bl_idname = "aether_procedural.gn_new"
    bl_label = "New Group"
    bl_options = {"UNDO"}
    node: bpy.props.StringProperty(description="Target Geometry Nodes geometry node name")

    def execute(self, context):
        n = _node(context, self.node)
        if n is None:
            return {"CANCELLED"}
        n.node_group = new_gn_group(f"{n.name} nodes")
        return {"FINISHED"}


class APR_OT_gn_edit(bpy.types.Operator):
    """Edit this node's Geometry Nodes group (opens a Geometry Node Editor in the parameter pane)"""
    bl_idname = "aether_procedural.gn_edit"
    bl_label = "Edit Group"
    node: bpy.props.StringProperty(description="Target Geometry Nodes geometry node name")

    def execute(self, context):
        n = _node(context, self.node)
        if n is None or n.node_group is None:
            return {"CANCELLED"}
        target = next((a for a in context.screen.areas if a.type == "NODE_EDITOR"
                       and a.spaces.active.tree_type == "GeometryNodeTree"), None)
        if target is None:
            target = next((a for a in context.screen.areas if a.type == "PROPERTIES"), context.area)
        target.ui_type = "GeometryNodeTree"
        sp = target.spaces.active
        sp.pin = True
        sp.node_tree = n.node_group
        return {"FINISHED"}


class APR_OT_carrier_repair(bpy.types.Operator):
    """Recreate this node's hidden Blender carrier object"""
    bl_idname = "aether_procedural.carrier_repair"
    bl_label = "Recreate Modifier"
    bl_options = {"UNDO"}
    node: bpy.props.StringProperty(description="Target Blender Modifier geometry node name")

    def execute(self, context):
        n = _node(context, self.node)
        if n is None:
            return {"CANCELLED"}
        n.modifier()
        C.invalidate(n)
        return {"FINISHED"}


def gn_editor_header(self, context):
    if not context.window.workspace.name.startswith("Aether Procedural"):
        return
    st = context.space_data
    if getattr(st, "tree_type", "") != "GeometryNodeTree" or not getattr(st, "pin", False):
        return
    self.layout.operator("aether_procedural.pane_tab", text="Back to Parameters",
                         icon="PROPERTIES").ui_type = "PROPERTIES"


CLASSES = (APR_GEO_blendermodifier, APR_GEO_geometrynodes, APR_GEO_bmeshop, APR_GEO_tessera,
           APR_OT_tessera_cook, APR_OT_gn_new, APR_OT_gn_edit, APR_OT_carrier_repair)


def register():
    bpy.types.NODE_HT_header.append(gn_editor_header)


def unregister():
    try:
        bpy.types.NODE_HT_header.remove(gn_editor_header)
    except Exception:
        pass
