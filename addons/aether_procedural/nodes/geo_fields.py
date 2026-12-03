"""Aether Fields nodes: Field Layer (bake a growth / spread / heat field on the input), Attribute from Field (sample a
baked layer onto points) and Growth Geometry (vines, scatter, coating driven by a field)."""

import hashlib
import importlib
import importlib.util
import json
import os
import uuid

import bpy
import numpy as np
from mathutils.kdtree import KDTree

from .. import carrier as CR
from .. import cook as C
from .. import meshio
from .. import params as PR
from ..geo import Geo
from ..trees import APR_Node
from .dyn import _enable_addon
from .geo_bridge import CarrierMixin, _gn_input, _gn_sockets, _val, realize_tree, track_objects

ADDON = "aether_fields"
_LAYER_SKIP = {"cache", "preview", "color", "name", "auto_bake", "show", "rna_type"}
_OUTPUT_PROPS = ("channel", "low", "high", "contrast", "invert", "smooth", "strength", "output_name")
_SEED_PROPS = ("seed_mode", "seed_group", "seed_object", "seed_radius", "seed_count", "seed_band", "seed_random")


def _available():
    return importlib.util.find_spec(ADDON) is not None


def _mods():
    afd = _enable_addon(ADDON)
    return afd, importlib.import_module(f"{ADDON}.bake"), importlib.import_module(f"{ADDON}.fieldmask")


def layer_signature(layer):
    out = []
    for p in layer.bl_rna.properties:
        if p.identifier in _LAYER_SKIP or p.is_readonly or p.type == "COLLECTION":
            continue
        try:
            out.append((p.identifier, _val(getattr(layer, p.identifier))))
        except Exception:
            pass
    return tuple(out)


def _channels(folder, frame):
    """{channel: float32[verts]} sampled at frame from ch_<CHAN>.npy (uint8 [frames, verts])."""
    try:
        with open(os.path.join(folder, "meta.json")) as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        return {}
    start = float(meta.get("start", 1))
    out = {}
    for fn in sorted(os.listdir(folder)):
        if not (fn.startswith("ch_") and fn.endswith(".npy")):
            continue
        a = np.load(os.path.join(folder, fn), mmap_mode="r")
        if a.ndim != 2 or not len(a):
            continue
        t = min(max(frame - start, 0.0), len(a) - 1)
        i0 = int(t)
        i1 = min(i0 + 1, len(a) - 1)
        w = t - i0
        out[fn[3:-4].lower()] = ((1 - w) * a[i0].astype(np.float32) + w * a[i1].astype(np.float32)) / 255.0
    return out


class APR_GEO_fieldlayer(CarrierMixin, APR_Node, bpy.types.Node):
    """Bake an Aether Fields layer (fire front, ivy, rust, frost, melt ...) on the input; outputs per-point channels"""
    bl_idname = "APR_GEO_fieldlayer"
    bl_label = "Field Layer"
    bl_icon = "FORCE_TURBULENCE"
    CATEGORY = "Fields"
    TIME_DEP = True
    PARAMS = ("cook_mode", "channels")
    cook_mode: PR.E("Bake", [("AUTO", "Auto", "Re-bake whenever the input or the layer settings change"),
                             ("MANUAL", "On Demand", "Only re-bake when you click Bake Field")], desc="Automatically re-bake on edits or wait until Bake Field is clicked")
    channels: PR.B("All Channels", True, desc="Also output every raw solver channel as <name>_<channel>")

    @classmethod
    def available(cls):
        return _available()

    def on_init(self):
        self.carrier_id = uuid.uuid4().hex[:10]

    def on_copy(self, node):
        self.carrier_id = uuid.uuid4().hex[:10]
        src = node.layer(create=False)
        dst = self.layer()
        if src is not None and dst is not None:
            for p in src.bl_rna.properties:
                if p.identifier not in _LAYER_SKIP and not p.is_readonly and p.type != "COLLECTION":
                    try:
                        setattr(dst, p.identifier, getattr(src, p.identifier))
                    except Exception:
                        pass

    def on_free(self):
        try:
            _afd, B, _fm = _mods()
            ob = self.carrier(create=False)
            if ob is not None:
                B.clear(ob)
        except Exception:
            pass
        self.free_carriers()

    def layer(self, create=True, preset=None):
        ob = self.carrier(create=create)
        if ob is None:
            return None
        f = getattr(ob, "aether_field", None)
        if f is None:
            if not create:
                return None
            _mods()
            f = ob.aether_field
        if len(f.layers):
            return f.layers[0]
        if not create:
            return None
        afd, _B, _fm = _mods()
        lay = afd.new_layer(ob, preset=preset or "NONE", name=self.name)
        lay.auto_bake = False
        return lay

    def _sig(self, ctx, layer):
        sc = ctx.scene
        rng = (sc.frame_start, sc.frame_end) if getattr(layer, "use_scene_range", True) else None
        return hashlib.md5(repr((C.nid(self)[1], repr(ctx.keys.get(C.nid(self))), layer_signature(layer),
                                 rng)).encode()).hexdigest()

    def extra_key(self, ctx, p):
        layer = self.layer()
        ob = self.carrier()
        return (self._sig(ctx, layer), ob.get("apr_field_sig"), C.nid(self) in _FORCE)

    def cook(self, ctx, ins, p):
        _afd, B, FM = _mods()
        g = ins.first().copy()
        if g.npoints == 0:
            return g
        ob = self.carrier()
        self.feed(ob, g, repr(ctx.keys.get(C.nid(self))))
        layer = self.layer()
        sig = self._sig(ctx, layer)
        forced = C.nid(self) in _FORCE
        _FORCE.discard(C.nid(self))
        if ob.get("apr_field_sig") != sig:
            if p["cook_mode"] == "AUTO" or forced:
                B.bake(bpy.context, ob, layer)
                ob["apr_field_sig"] = sig
            elif layer.cache:
                ctx.warn(self, "Out of date: click Bake Field")
            else:
                ctx.warn(self, "Not baked: click Bake Field")
                return g
        name = B.attr_name(layer)
        w = FM.weights(ob, ctx.frame, g.npoints, layer.name)
        if w is None:
            ctx.warn(self, "Field has a different point count than the input: re-bake")
            return g
        g.point[name] = np.asarray(w, np.float32)
        folder = bpy.path.abspath(layer.cache)
        if p["channels"]:
            for ch, arr in _channels(folder, ctx.frame).items():
                if len(arr) == g.npoints:
                    g.point[f"{name}_{ch}"] = arr
        g.detail[f"afd_layer:{layer.name}"] = np.array([folder], object)
        g.detail["afd_carrier"] = np.array([ob.name], object)
        g.detail["afd_layer"] = np.array([layer.name], object)
        return g

    def draw_extra(self, layout, context):
        if not _available():
            layout.label(text="Aether Fields is not installed", icon="ERROR")
            return
        row = layout.row(align=True)
        row.scale_y = 1.2
        row.operator("aether_procedural.field_bake", icon="FORCE_TURBULENCE").node = self.name
        ob = self.carrier(create=False)
        layer = ob.aether_field.layers[0] if ob is not None and hasattr(ob, "aether_field") and \
            len(ob.aether_field.layers) else None
        if layer is None:
            layout.label(text="The layer is created on the first cook", icon="INFO")
            return
        box = layout.box()
        col = box.column()
        col.prop(layer, "preset")
        col.prop(layer, "solver")
        pre = layer.solver.lower() + "_"
        sub = box.box().column()
        sub.label(text="Solver")
        for prop in layer.bl_rna.properties:
            if prop.identifier.startswith(pre):
                sub.prop(layer, prop.identifier)
        sub = box.box().column()
        sub.label(text="Seeds")
        for k in _SEED_PROPS:
            if hasattr(layer, k):
                sub.prop(layer, k)
        sub = box.box().column()
        sub.label(text="Output")
        for k in ("use_scene_range", "frame_start", "frame_end") + _OUTPUT_PROPS:
            if hasattr(layer, k):
                sub.prop(layer, k)


_FORCE = set()


class APR_GEO_attribfromfield(APR_Node, bpy.types.Node):
    """Sample a baked field layer (from input 2's Field Layer, or a scene object) onto the input points"""
    bl_idname = "APR_GEO_attribfromfield"
    bl_label = "Attribute from Field"
    bl_icon = "MOD_VERTEX_WEIGHT"
    CATEGORY = "Fields"
    INPUTS = ("Points", "Field Geometry")
    TIME_DEP = True
    PARAMS = ("object", "layer_name", "attr_name", "method")
    object: PR.O("Field Object", desc="Scene object with Aether Fields layers (used when input 2 is empty)")
    layer_name: PR.S("Layer", desc="Layer name (empty = active layer)")
    attr_name: PR.S("Attribute", "field", desc="Point attribute name storing the sampled field weight")
    method: PR.E("Match", [("NEAREST", "Nearest Point", "Closest field vertex (any topology)"),
                           ("INDEX", "Point Number", "Same point order as the field mesh")], desc="How to match input points to field mesh vertices")

    @classmethod
    def available(cls):
        return _available()

    def _source(self, ins, p):
        g2 = ins[1]
        if g2 is not None and "afd_carrier" in g2.detail:
            ob = bpy.data.objects.get(str(g2.detail["afd_carrier"].reshape(-1)[0]))
            layer = str(g2.detail["afd_layer"].reshape(-1)[0])
            return ob, layer, False
        return p["object"], p["layer_name"], True

    def extra_key(self, ctx, p):
        o = p["object"]
        return track_objects([o]) if o is not None else None

    def cook(self, ctx, ins, p):
        _afd, B, FM = _mods()
        g = ins.first().copy()
        ob, layer, world = self._source(ins, p)
        if ob is None:
            raise C.NodeError("Connect a Field Layer to input 2 or pick a Field Object")
        if not FM.has_field(ob, layer):
            raise C.NodeError(f"'{ob.name}' has no baked field layer '{layer or '(active)'}'")
        w = FM.weights(ob, ctx.frame, None, layer)
        if w is None:
            raise C.NodeError("Field could not be read")
        if p["method"] == "INDEX" and len(w) == g.npoints:
            g.point[p["attr_name"]] = np.asarray(w, np.float32)
            return g
        me = ob.data
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        if world:
            M = np.array(ob.matrix_world)
            co = co @ M[:3, :3].T + M[:3, 3]
        n = min(len(co), len(w))
        kd = KDTree(n)
        for i in range(n):
            kd.insert(co[i], i)
        kd.balance()
        idx = np.fromiter((kd.find(v)[1] for v in g.P), np.int64, g.npoints)
        g.point[p["attr_name"]] = np.asarray(w, np.float32)[idx]
        return g


VINE_STYLES = [("IVY", "Ivy (vines + leaves)", ""), ("BARE", "Bare Vines (roots, veins)", "")]
SCATTER_STYLES = [(k, k.replace("_", " ").title(), "") for k in ("MOSS", "CRYSTALS", "MUSHROOMS", "THORNS",
                                                                  "BARNACLES", "FUR")]
COAT_STYLES = [(k, k.replace("_", " ").title(), "") for k in ("MOSS_CARPET", "ICE", "SLIME", "RUST_CRUST", "SNOW")]


class APR_GEO_growth(CarrierMixin, APR_Node, bpy.types.Node):
    """Grow geometry from a Field Layer: vines (Vines / Branching layers), scatter or coating"""
    bl_idname = "APR_GEO_growth"
    bl_label = "Growth Geometry"
    bl_icon = "OUTLINER_OB_CURVES"
    CATEGORY = "Fields"
    INPUTS = ("Field Layer",)
    TIME_DEP = True
    PARAMS = ("kind", "vine_style", "scatter_style", "coat_style", "realize", "keep_surface")
    kind: PR.E("Kind", [("VINES", "Vines", ""), ("SCATTER", "Scatter", ""), ("COATING", "Coating", "")], "SCATTER", desc="Type of procedural growth geometry driven by the field mask")
    vine_style: PR.E("Style", VINE_STYLES, desc="Vine growth style (Ivy with leaves or Bare Vines)")
    scatter_style: PR.E("Style", SCATTER_STYLES, desc="Organic scatter asset type grown across the field")
    coat_style: PR.E("Style", COAT_STYLES, desc="Surface coating material/shell style grown across the field")
    realize: PR.B("Realize Instances", True, desc="Convert generated growth instances into real mesh geometry")
    keep_surface: PR.B("Keep Surface", False, desc="Merge the input surface into the output")

    @classmethod
    def available(cls):
        return _available()

    def parm_visible(self, name):
        return {"vine_style": self.kind == "VINES", "scatter_style": self.kind == "SCATTER",
                "coat_style": self.kind == "COATING"}.get(name, True)

    def style(self, p):
        return p[{"VINES": "vine_style", "SCATTER": "scatter_style", "COATING": "coat_style"}[p["kind"]]]

    def on_init(self):
        self.carrier_id = uuid.uuid4().hex[:10]

    def on_copy(self, node):
        self.carrier_id = uuid.uuid4().hex[:10]

    def on_free(self):
        self.free_carriers()

    def _growth_obj(self):
        return bpy.data.objects.get(self.carrier_name("_growth"))

    def extra_key(self, ctx, p):
        ob = self._growth_obj()
        m = ob.modifiers.get("Aether Growth") if ob else None
        vals = ()
        if m is not None and m.node_group is not None:
            vals = tuple((s.identifier, _val(getattr(_gn_input(m, s.identifier), "value", None)))
                         for s in _gn_sockets(m.node_group))
        return vals

    def cook(self, ctx, ins, p):
        afd, B, _FM = _mods()
        geo_mod = importlib.import_module(f"{ADDON}.geo")
        g = ins.first()
        if "afd_carrier" not in g.detail:
            raise C.NodeError("Input 1 must come from a Field Layer node")
        surf = bpy.data.objects.get(str(g.detail["afd_carrier"].reshape(-1)[0]))
        lname = str(g.detail["afd_layer"].reshape(-1)[0])
        layer = surf.aether_field.layers.get(lname) if surf is not None else None
        if layer is None or not layer.cache:
            raise C.NodeError("The Field Layer is not baked yet")
        kind, style = p["kind"], self.style(p)
        want = repr((surf.name, lname, kind, style))
        ob = self._growth_obj()
        if ob is not None and ob.get("apr_growth_sig") != want:
            CR.remove(ob)
            ob = None
        if ob is None:
            ob = geo_mod.create(bpy.context, surf, layer, kind, style)
            for c in list(ob.users_collection):
                c.objects.unlink(ob)
            C.internal_collection().objects.link(ob)
            ob.name = self.carrier_name("_growth")
            ob["apr_carrier"] = True
            ob["apr_owner"] = self.carrier_id
            ob["apr_growth_sig"] = want
            ob.hide_render = True
        if kind == "VINES" and ob.get("apr_field_sig") != surf.get("apr_field_sig"):
            geo_mod.refresh(surf, layer)
            ob["apr_field_sig"] = surf.get("apr_field_sig", "")
        r = ob.modifiers.get("APR_realize")
        if p["realize"] and r is None:
            r = ob.modifiers.new("APR_realize", "NODES")
            r.node_group = realize_tree()
        elif not p["realize"] and r is not None:
            ob.modifiers.remove(r)
        if abs(ctx.frame - (ctx.scene.frame_current + ctx.scene.frame_subframe)) > 1e-3:
            ctx.warn(self, "Growth follows the scene frame (Time Shift has no effect here)")
        B.apply(surf, ctx.frame)
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        out = meshio.from_geometry_set(ob.evaluated_get(dg))
        if p["keep_surface"]:
            out = Geo.merge([g, out])
        return out

    def draw_extra(self, layout, context):
        ob = self._growth_obj()
        m = ob.modifiers.get("Aether Growth") if ob else None
        if m is None or m.node_group is None:
            layout.label(text="Growth inputs appear after the first cook", icon="INFO")
            return
        box = layout.box()
        box.label(text="Growth")
        col = box.column()
        for s in _gn_sockets(m.node_group):
            if s.name in ("Surface", "Attribute") or getattr(s, "socket_type", "") == "NodeSocketGeometry":
                continue
            inp = _gn_input(m, s.identifier)
            if inp is not None and hasattr(inp, "value"):
                col.prop(inp, "value", text=s.name)


def _node(context, name):
    from ..ui.panels import active_network
    sp, tree = active_network(context)
    return tree.nodes.get(name) if tree else None


class APR_OT_field_bake(bpy.types.Operator):
    """Bake this Field Layer now"""
    bl_idname = "aether_procedural.field_bake"
    bl_label = "Bake Field"
    node: bpy.props.StringProperty(description="Target Field Layer geometry node name")

    def execute(self, context):
        n = _node(context, self.node)
        if n is None:
            return {"CANCELLED"}
        _FORCE.add(C.nid(n))
        C.cook_all()
        e = C.entry(n)
        if e and e.error:
            self.report({"ERROR"}, e.error)
        return {"FINISHED"}


CLASSES = (APR_GEO_fieldlayer, APR_GEO_attribfromfield, APR_GEO_growth, APR_OT_field_bake)
