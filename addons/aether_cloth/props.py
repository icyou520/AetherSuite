import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)

from . import presets

# density kg/m², stretch N/m, bend, compression softness, friction, tear strain, tear on
FABRICS = {
    "SILK": ("Silk", 0.06, 1500.0, 0.004, 0.2, 0.25, 0.20, False),
    "COTTON": ("Cotton", 0.15, 4000.0, 0.03, 0.3, 0.5, 0.22, False),
    "DENIM": ("Denim", 0.40, 9000.0, 0.4, 0.4, 0.6, 0.30, False),
    "LEATHER": ("Leather", 0.90, 8000.0, 2.0, 0.6, 0.7, 0.40, False),
    "RUBBER": ("Rubber", 0.60, 80.0, 0.05, 1.0, 0.9, 1.20, False),
    "PAPER": ("Paper", 0.08, 30000.0, 0.6, 0.15, 0.4, 0.08, True),
    "PLASTIC": ("Plastic Sheet", 0.10, 600.0, 0.02, 0.3, 0.3, 0.60, False),
}
FABRIC_ITEMS = [(k, v[0], "") for k, v in FABRICS.items()] + [("CUSTOM", "Custom", "")]


def _apply_fabric(self, context):
    f = FABRICS.get(self.fabric)
    if f is None:
        return
    _l, self.density, self.stretch, self.bend, self.compress, self.friction, self.tear_strain, tear = f
    if tear:
        self.use_tear = True


def _vg_items(self, context):
    ob = self.object
    items = [("", "None", "")]
    if ob is not None:
        items += [(g.name, g.name, "") for g in ob.vertex_groups]
    return items


def _render_update(self, context):
    from . import bake
    bake.refresh_modifiers(context.scene)


class AC_Cloth(bpy.types.PropertyGroup):
    name: StringProperty(default="Cloth", description="Display name for this cloth item in the simulation list")
    enabled: BoolProperty(default=True, description="Include this cloth object in the simulation bake")
    object: PointerProperty(name="Object", type=bpy.types.Object, poll=lambda s, o: o.type == "MESH",
                            description="Mesh object simulated as cloth")
    fabric: EnumProperty(name="Fabric", items=FABRIC_ITEMS, default="COTTON", update=_apply_fabric,
                         description="Physical fabric preset auto-filling weight, stretch, bend, friction, and tearing")
    density: FloatProperty(name="Weight (kg/m²)", default=0.15, min=0.005, soft_max=3.0,
                           description="Surface mass density of the fabric in kilograms per square meter (silk ~0.06, denim ~0.40)")
    stretch: FloatProperty(name="Stretch Stiffness (N/m)", default=4000.0, min=1.0, soft_max=100000.0,
                           description="Resistance to stretching along edges (higher = stiffer woven fabric, lower = elastic)")
    bend: FloatProperty(name="Bend Stiffness", default=0.03, min=0.0001, soft_max=20.0, precision=4,
                        description="Resistance to folding and creasing (silk ~0.004, leather ~2.0)")
    compress: FloatProperty(name="Compression Softness", default=0.3, min=0.0, max=1.0,
                            description="Below 1 the cloth buckles into folds instead of resisting compression")
    friction: FloatProperty(name="Friction", default=0.5, min=0.0, max=1.0,
                            description="Sliding friction coefficient when rubbing against colliders or itself")
    use_tear: BoolProperty(name="Tearable", default=False,
                           description="Allow cloth edges to rip apart when overstretched")
    tear_strain: FloatProperty(name="Tear at Stretch", default=0.22, min=0.005, soft_max=3.0, subtype="FACTOR",
                               description="Edges tear when stretched by this fraction of their rest length")
    tear_var: FloatProperty(name="Raggedness", default=0.4, min=0.0, max=0.95,
                            description="Random variation of tear strength per edge (ragged tears)")
    weak_group: StringProperty(name="Weak Spots", description="Vertex group: weight 1 = tears at 40% of the strength")
    pin_group: StringProperty(name="Pin Group", description="Vertex group pinned to the cloth object (follows its "
                                                            "animation)")
    self_collision: BoolProperty(name="Self Collision", default=False,
                                 description="Prevent cloth folds from passing through themselves (adds solve time)")
    follow_anim: FloatProperty(name="Follow Animation", default=0.0, min=0.0, max=1.0,
                               description="Pull the cloth toward the object's animated (and deforming) shape every "
                                           "frame. 0 free, 0.1-0.3 follows loosely, 1 locked to the animation")
    follow_release: IntProperty(name="Release Frame", default=0, min=0,
                                description="Stop following at this frame and fly free with the animation's "
                                            "velocity (0 = follow the whole shot)")
    inherit_motion: BoolProperty(name="Inherit Motion", default=True,
                                 description="Start with the velocity the object's animation has at the start frame")
    field_mode: EnumProperty(name="Field", default="NONE", description="Use this object's Aether Fields bake",
                             items=[("NONE", "Off", "Ignore the field"),
                                    ("ACTIVATE", "Activate", "Becomes cloth only where the field has reached: the "
                                                             "rest holds its shape until the field gets there"),
                                    ("PIN", "Pin", "Pinned wherever the field is above the threshold, frame by frame"),
                                    ("TEAR", "Tear", "The cloth tears where the field rises above the threshold"),
                                    ("BOTH", "Pin + Tear", "Pin and tear")])
    field_threshold: FloatProperty(name="Field Threshold", default=0.5, min=0.0, max=1.0,
                                   description="Field value that counts as reached")
    field_layer: StringProperty(name="Field Layer",
                                description="Which of the object's Aether Field layers to follow (empty = the "
                                            "active layer)")
    thickness: FloatProperty(name="Render Thickness", default=0.003, min=0.0, soft_max=0.05, unit="LENGTH",
                           update=_render_update,
                           description="Solidify modifier thickness added visually to the baked cloth mesh")
    smooth: BoolProperty(name="Smooth", default=True, description="Subdivision surface on the result",
                         update=_render_update)


class AC_Handle(bpy.types.PropertyGroup):
    name: StringProperty(default="Handle", description="Display name for this grab handle")
    enabled: BoolProperty(default=True, description="Enable this handle to pull/pin cloth vertices during the bake")
    cloth: PointerProperty(name="Cloth", type=bpy.types.Object, poll=lambda s, o: o.type == "MESH",
                           description="Cloth mesh object grabbed by this handle")
    group: StringProperty(name="Vertex Group", description="Vertex group on the cloth object pulled by the Driver")
    object: PointerProperty(name="Driver", type=bpy.types.Object,
                            description="Grabbed vertices follow this object's motion (animate it to pull)")
    release: IntProperty(name="Release Frame", default=0, min=0, description="0 = never let go")


class AC_Collider(bpy.types.PropertyGroup):
    name: StringProperty(default="Collider", description="Display name for this collider")
    enabled: BoolProperty(default=True, description="Include this collider in the simulation bake")
    object: PointerProperty(name="Object", type=bpy.types.Object, poll=lambda s, o: o.type == "MESH",
                            description="Static or animated mesh object that cloth collides with or is sliced by")
    mode: EnumProperty(name="Mode", items=[("COLLIDE", "Collide", "Cloth rests on and is pushed by it"),
                                           ("CUT", "Blade", "Slices the cloth wherever it passes")],
                       description="Standard collision body or Blade mode that cuts through cloth triangles")
    friction: FloatProperty(name="Friction", default=0.5, min=0.0, max=1.0,
                            description="Surface sliding friction of this collider against cloth")
    thickness: FloatProperty(name="Outer Thickness", default=0.01, min=0.0, soft_max=0.1, unit="LENGTH",
                             description="Collision offset margin around the collider surface to prevent poke-through")


class AC_Settings(bpy.types.PropertyGroup):
    preset: EnumProperty(name="Preset", items=presets.enum_items(),
                         description="Quick-start cloth demo scene preset")
    cloths: CollectionProperty(type=AC_Cloth)
    cloth_index: IntProperty(description="Active cloth entry in the list")
    handles: CollectionProperty(type=AC_Handle)
    handle_index: IntProperty(description="Active handle entry in the list")
    colliders: CollectionProperty(type=AC_Collider)
    collider_index: IntProperty(description="Active collider entry in the list")

    gravity: FloatVectorProperty(name="Gravity", size=3, default=(0.0, 0.0, -9.81), subtype="ACCELERATION",
                                 description="World gravity acceleration vector in m/s²")
    damping: FloatProperty(name="Air Damping", default=0.2, min=0.0, soft_max=5.0,
                           description="Global velocity damping that settles cloth jitter and flutter")
    use_ground: BoolProperty(name="Ground", default=True,
                             description="Collide cloth with an infinite flat ground plane")
    ground_height: FloatProperty(name="Height", default=0.0, unit="LENGTH",
                                 description="World Z height of the ground collision plane")
    ground_friction: FloatProperty(name="Ground Friction", default=0.6, min=0.0, max=1.0,
                                   description="Sliding friction against the ground plane")

    use_wind: BoolProperty(name="Wind", default=False,
                           description="Apply aerodynamic wind drag and lift forces to cloth faces")
    wind_object: PointerProperty(name="Direction", type=bpy.types.Object,
                                 description="Optional object whose Z axis points downwind")
    wind_vector: FloatVectorProperty(name="Direction", size=3, default=(1.0, 0.0, 0.0),
                                     description="Wind direction vector used when no Direction object is assigned")
    wind_speed: FloatProperty(name="Speed (m/s)", default=8.0, min=0.0, soft_max=60.0,
                              description="Base wind speed in meters per second")
    gust: FloatProperty(name="Gusts", default=0.4, min=0.0, soft_max=2.0,
                        description="Strength of turbulent wind gusts relative to base speed")
    gust_freq: FloatProperty(name="Gust Rate", default=1.0, min=0.0, soft_max=10.0,
                             description="How rapidly wind gusts fluctuate over time")
    air_drag: FloatProperty(name="Air Drag", default=0.6, min=0.0, soft_max=5.0,
                            description="0.5 x air density x drag coefficient")
    air_lift: FloatProperty(name="Lift", default=0.2, min=0.0, soft_max=3.0,
                            description="Aerodynamic lift perpendicular to wind causing realistic flag fluttering")

    frame_start: IntProperty(name="Start", default=1, description="First frame of the cloth simulation bake")
    frame_end: IntProperty(name="End", default=120, description="Last frame of the cloth simulation bake")
    substeps: IntProperty(name="Substeps", default=8, min=1, soft_max=40,
                          description="Physics substeps per frame (increase for fast motion or stiff fabrics)")
    iterations: IntProperty(name="Iterations", default=10, min=1, soft_max=60,
                            description="XPBD constraint iterations per substep (higher = less unwanted stretching)")
    thickness: FloatProperty(name="Collision Distance", default=0.008, min=0.0005, soft_max=0.1, unit="LENGTH",
                             description="Minimum separation distance between cloth vertices and colliders")
    self_distance: FloatProperty(name="Self Distance", default=0.0, min=0.0, soft_max=0.1, unit="LENGTH",
                                 description="0 = automatic (40% of the average edge length)")
    max_tears: IntProperty(name="Tears / Substep", default=48, min=1, soft_max=1000,
                           description="Limits how many edges can break per substep so rips propagate")

    cache_dir: StringProperty(subtype="DIR_PATH", description="Folder storing baked cloth vertex cache files")
    last_stats: StringProperty(description="Summary statistics from the most recent cloth bake")
    baking: BoolProperty(default=False, description="True while a background cloth bake is running")
    progress: FloatProperty(default=0.0, description="Current cloth bake completion percentage (0..1)")


CLASSES = (AC_Cloth, AC_Handle, AC_Collider, AC_Settings)
