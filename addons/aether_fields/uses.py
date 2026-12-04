"""'Use In' buttons: hand a field to a simulation as an emitter or mask, if that add-on is installed."""

import bpy
from bpy.props import EnumProperty

from . import bake, params

# id, label, icon, description
TARGETS = (
    ("SMOKE", "Smoke Emitter", "MOD_FLUIDSIM", "Smoke emits only where the field is"),
    ("FLUIDS", "Fluid Emitter", "MOD_OCEAN", "Liquid is emitted only where the field is"),
    ("PARTICLES", "Particle Source", "PARTICLES", "Particles are born where the field is"),
    ("CLOTH_ACTIVATE", "Cloth Activate", "MOD_CLOTH",
     "Turns into cloth only where the field has reached; the rest holds its shape until then"),
    ("CLOTH_PIN", "Cloth Pins", "MOD_CLOTH", "Cloth is held wherever the field is, frame by frame"),
    ("CLOTH_TEAR", "Cloth Tear", "MOD_CLOTH", "Cloth tears where the field is"),
    ("WEAVER_ACTIVATE", "Weaver Activate", "MOD_SOFT",
     "Simulates only where the field has reached; the rest holds its shape until then"),
    ("WEAVER_PIN", "Weaver Pins", "MOD_SOFT", "Weaver is held wherever the field is, frame by frame"),
    ("WEAVER_SPREAD", "Weaver Spread", "MOD_SOFT", "The field drives Weaver's Spread effects (melt, soften, crack)"),
    ("SOFT_ACTIVATE", "Softbody Activate", "MOD_SOFT",
     "Goes soft only where the field has reached; the rest holds its shape until then"),
    ("SOFT_PIN", "Softbody Pins", "MOD_SOFT", "The softbody is held wherever the field is, frame by frame"),
    ("MPM_ACTIVATE", "MPM Activate", "PARTICLES",
     "The MPM material simulates only where the field has reached; the rest holds its shape until then"),
    ("FRACTURE", "Fracture Region", "MOD_EXPLODE", "Glue is weak where the field is, so it breaks there"),
)
FOR_KEYS = {"Smoke": ("SMOKE",), "Fluids": ("FLUIDS",), "Particles": ("PARTICLES",), "Cloth": ("CLOTH_PIN", "CLOTH_TEAR"),
            "Weaver": ("WEAVER_PIN", "WEAVER_SPREAD"), "Fracture": ("FRACTURE",), "Softbody": ("SOFT_PIN",)}
# fields whose area only grows: the natural fit for "simulate where it has reached"
GROWING = {"COVERED", "MELTED", "WETNESS", "CRACKS", "AREA", "VINES", "VEINS", "GROWN", "WALLS", "AMOUNT"}
ACTIVATE = ("CLOTH_ACTIVATE", "WEAVER_ACTIVATE", "SOFT_ACTIVATE", "MPM_ACTIVATE")


WEAVER_EFFECT = {"BURN_AWAY": "BURN", "FIRE_FRONT": "BURN", "MELT_WAVE": "MELT", "MELT": "MELT",
                 "HOT_SURFACE": "MELT", "TORCH": "MELT", "HEAT": "MELT", "CRACK": "CRACK"}


def _rna_has(struct_type, prop):
    return struct_type is not None and prop in struct_type.bl_rna.properties


def _item_type(scene_prop, coll):
    grp = scene_prop.bl_rna.properties.get(coll) if scene_prop else None
    return grp.fixed_type if grp else None


def available(context, ob, tid):
    sc = context.scene
    if tid == "SMOKE":
        s = getattr(sc, "aether_smoke", None)
        return s is not None and "emitter_field" in s.bl_rna.properties
    if tid == "FLUIDS":
        s = getattr(ob, "aether_fluid", None)
        return s is not None and "use_field" in s.bl_rna.properties
    if tid == "PARTICLES":
        s = getattr(sc, "aether_particles", None)
        t = _item_type(s, "sources")
        return t is not None and "mask" in t.properties and "FIELD" in [i.identifier for i in t.properties["mask"].enum_items]
    if tid.startswith("CLOTH"):
        t = _item_type(getattr(sc, "aether_cloth", None), "cloths")
        return t is not None and "field_mode" in t.properties
    if tid.startswith("WEAVER"):
        t = _item_type(getattr(sc, "aether_weaver", None), "objects")
        return t is not None and "field_mode" in t.properties
    if tid.startswith("SOFT"):
        s = getattr(ob, "aether_soft", None)
        return s is not None and "field_mode" in s.bl_rna.properties
    if tid == "MPM_ACTIVATE":
        s = getattr(ob, "aether_mpm", None)
        return s is not None and "field_mode" in s.bl_rna.properties
    if tid == "FRACTURE":
        s = getattr(sc, "aether_fracture", None)
        return s is not None and "field_mode" in s.bl_rna.properties
    return False


def _find_or_add(coll, ob):
    for it in coll:
        if getattr(it, "object", None) == ob:
            return it
    it = coll.add()
    it.object = ob
    return it


def _mode(item, want):
    """Pin combines with Tear / Spread as BOTH; Activate replaces whatever was set."""
    cur = item.field_mode
    if want == "ACTIVATE" or cur in ("NONE", "ACTIVATE", want):
        item.field_mode = want
    elif cur != "BOTH":
        item.field_mode = "BOTH"


def _layer(item, layer):
    """Point the simulation at this layer (older sim add-ons without layer support read the active one)."""
    if layer is not None and "field_layer" in item.bl_rna.properties:
        item.field_layer = layer.name


def use(context, ob, tid):
    sc = context.scene
    layer = bake.active(ob)
    if tid == "SMOKE":
        s = sc.aether_smoke
        s.emitter_obj = ob
        s.emitter_field = True
        _layer(s, layer)
    elif tid == "FLUIDS":
        s = ob.aether_fluid
        if s.role not in ("FLUID", "EMITTER", "MELT"):
            s.role = "EMITTER"
        s.use_field = True
        _layer(s, layer)
    elif tid == "PARTICLES":
        it = _find_or_add(sc.aether_particles.sources, ob)
        it.mask = "FIELD"
        _layer(it, layer)
    elif tid.startswith("CLOTH"):
        it = _find_or_add(sc.aether_cloth.cloths, ob)
        _mode(it, tid.split("_")[1])
        _layer(it, layer)
    elif tid.startswith("WEAVER"):
        it = _find_or_add(sc.aether_weaver.objects, ob)
        _mode(it, tid.split("_")[1])
        _layer(it, layer)
        if tid == "WEAVER_SPREAD" and layer is not None:
            it.use_spread = True
            effect = WEAVER_EFFECT.get(layer.preset) or WEAVER_EFFECT.get(layer.solver)
            if effect:
                it.effect = effect
    elif tid.startswith("SOFT"):
        s = ob.aether_soft
        s.role = "SOFT"
        s.field_mode = tid.split("_")[1]
        _layer(s, layer)
    elif tid == "MPM_ACTIVATE":
        s = ob.aether_mpm
        if s.role != "MATERIAL":
            raise RuntimeError("Make the object an MPM Material first (an MPM object preset, or Objects ▸ Material)")
        s.field_mode = "ACTIVATE"
        _layer(s, layer)
    elif tid == "FRACTURE":
        if sc.aether_fracture.field_mode == "NONE":
            sc.aether_fracture.field_mode = "BREAK"
        _layer(sc.aether_fracture, layer)


class AFD_OT_use(bpy.types.Operator):
    bl_idname = "aether_fields.use"
    bl_label = "Use Field In"
    bl_description = "Hand this field to a simulation as an emitter or mask"
    bl_options = {"REGISTER", "UNDO"}

    target: EnumProperty(items=[(t[0], t[1], t[3], t[2], i) for i, t in enumerate(TARGETS)])

    def execute(self, context):
        ob = context.active_object
        if ob is None or not available(context, ob, self.target):
            self.report({"WARNING"}, "That simulation add-on is not enabled")
            return {"CANCELLED"}
        try:
            use(context, ob, self.target)
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        label = next(t[1] for t in TARGETS if t[0] == self.target)
        self.report({"INFO"}, f"{ob.name} → {label}")
        return {"FINISHED"}


def draw(layout, context, ob):
    s = bake.active(ob)
    if s is None:
        return
    rec = set()
    if s.preset != "NONE":
        pr = params.preset(s.preset)
        for sim in pr[3].split(" · "):
            rec.update(FOR_KEYS.get(sim, ()))
    if s.channel in GROWING:
        rec.update(ACTIVATE)
    avail = [t for t in TARGETS if available(context, ob, t[0])]
    if not avail:
        return
    header, body = layout.panel("aether_fields_uses", default_closed=False)
    header.label(text="Use In", icon="LINKED")
    if body is None:
        return
    avail.sort(key=lambda t: t[0] not in rec)
    grid = body.box().grid_flow(columns=2, even_columns=True, align=True)
    for tid, label, icon, _d in avail:
        grid.operator("aether_fields.use", text=label, icon="CHECKMARK" if tid in rec else icon).target = tid


def register():
    bpy.utils.register_class(AFD_OT_use)


def unregister():
    bpy.utils.unregister_class(AFD_OT_use)
