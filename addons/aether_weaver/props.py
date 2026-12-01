import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)

from . import air, presets

KINDS = [("CLOTH", "Cloth", "Stretch + bend, tearable", "MOD_CLOTH", 0),
         ("BALLOON", "Balloon", "Cloth with pressure: inflate, deflate, pop", "MESH_UVSPHERE", 1),
         ("SOFTBODY", "Softbody", "Surface + internal struts (+ optional pressure), plasticity", "MOD_SOFT", 2),
         ("HAIR", "Hair / Strings", "Edges become strands with bend stiffness", "OUTLINER_OB_CURVES", 3),
         ("GRAINS", "Grains", "Fill the volume with sand grains (friction, cohesion, glue)", "STICKY_UVS_DISABLE", 4),
         ("RIGID", "Rigid Pieces", "Loose parts stay rigid and are glued together", "MOD_EXPLODE", 5),
         ("FLUID", "Fluid", "Fill the volume with position-based fluid (viscosity, surface tension)", "MOD_FLUIDSIM", 6)]

EFFECTS = [("MELT", "Melt", "Constraints soften and flow where the front passes"),
           ("CRACK", "Crack", "Glue / struts / cloth break where the front passes"),
           ("BURN", "Burn", "Cloth burns away into spreading holes")]


def _render_update(self, context):
    from . import bake
    bake.refresh_modifiers(context.scene)


class AV_Object(bpy.types.PropertyGroup):
    name: StringProperty(default="Weaver", description="Display name for this Weaver object")
    enabled: BoolProperty(default=True, description="Include this object in the Weaver simulation")
    object: PointerProperty(name="Object", type=bpy.types.Object, poll=lambda s, o: o.type in {"MESH", "CURVE"},
                            description="Mesh or curve object simulated by Weaver")
    kind: EnumProperty(name="Type", items=KINDS, default="CLOTH",
                       description="Weaver material model: Cloth, Balloon, Softbody, Hair, Grains, Rigid Pieces, or Fluid")
    density: FloatProperty(name="Density", default=0.15, min=1e-4, soft_max=3000.0,
                           description="kg/m² (cloth, balloon, softbody), kg/m (hair), kg/m³ (grains, rigid)")
    thickness: FloatProperty(name="Point Radius", default=0.008, min=0.0005, soft_max=0.1, unit="LENGTH",
                             description="Collision sphere radius of each particle / grain (controls spacing and thickness)")
    friction: FloatProperty(name="Friction", default=0.5, min=0.0, max=2.0,
                            description="Sliding friction coefficient during contacts and self-collisions")
    self_collision: BoolProperty(name="Self Collision", default=True,
                                 description="Resolve particle-to-particle collisions so layers, grains, and folds don't overlap")
    stretch: FloatProperty(name="Stretch Stiffness (N/m)", default=4000.0, min=1.0, soft_max=200000.0,
                           description="Resistance to edge stretching (higher = tauter fabric, lower = rubbery)")
    bend: FloatProperty(name="Bend Stiffness", default=0.03, min=1e-5, soft_max=50.0, precision=4,
                        description="Resistance to bending/folding across adjacent faces or hair segments")
    compress: FloatProperty(name="Compression Softness", default=0.3, min=0.0, soft_max=10.0,
                            description="Allows compression buckling into natural wrinkles (0 = rigid against compression)")
    pin_group: StringProperty(name="Pin Group", description="Vertex group pinned in place or animated along with the object")
    pin_soft: BoolProperty(name="Soft Pin", default=False, description="Pinned points are pulled to the target "
                           "by a spring instead of locked to it")
    pin_stiffness: FloatProperty(name="Pin Stiffness", default=0.3, min=0.001, max=1.0,
                                 description="Spring pull strength when Soft Pin is enabled (1 = tight, lower = elastic)")
    pin_match: BoolProperty(name="Match Animation", default=False,
                            description="Pins follow the deforming mesh (armature, shape keys, modifiers), "
                                        "not just the object transform")
    follow_anim: FloatProperty(name="Follow Animation", default=0.0, min=0.0, max=1.0,
                               description="Pull the whole object toward its animated (and deforming) shape every "
                                           "frame. 0 free, 0.2-0.5 follows with jiggle, 1 locked to the animation")
    follow_release: IntProperty(name="Release Frame", default=0, min=0,
                                description="Stop following at this frame and fly free with the animation's "
                                            "velocity (0 = follow the whole shot)")
    inherit_motion: BoolProperty(name="Inherit Motion", default=True,
                                 description="Start with the velocity the object's animation has at the start frame")
    rest_scale: FloatProperty(name="Rest Length Scale", default=1.0, min=0.05, soft_max=3.0,
                              description="Multiplies every rest length (animate: < 1 shrinks, > 1 grows)")
    stiff_group: StringProperty(name="Stiffness Map", description="Vertex group scaling stretch / bend stiffness")
    stiff_min: FloatProperty(name="Stiffness at 0", default=0.05, min=0.0001, max=1.0,
                             description="Stiffness multiplier where the map weight is 0")
    shape_stiffness: FloatProperty(name="Shape Match", default=0.0, min=0.0, max=1.0,
                                   description="Pull back toward the rest shape (softbody / jelly)")
    mass_scale: FloatProperty(name="Collision Mass Scale", default=1.0, min=0.01, soft_max=100.0,
                              description="Layer shock: makes this object heavier in contacts only")
    obj_damping: FloatProperty(name="Damping", default=0.0, min=0.0, soft_max=20.0,
                               description="Extra velocity damping for this object (1/s)")
    radius_var: FloatProperty(name="Size Variation", default=0.0, min=0.0, max=0.8,
                              description="Random grain / particle radius variation")
    # fluid
    viscosity: FloatProperty(name="Viscosity", default=0.05, min=0.0, max=1.0,
                             description="0 = water, 0.5 = syrup, 1 = honey / goo")
    surface_tension: FloatProperty(name="Surface Tension", default=0.1, min=0.0, soft_max=1.0,
                                   description="Cohesive pull rounding fluid drops and holding streams together")
    # stitch / attach
    stitch_object: PointerProperty(name="Stitch To", type=bpy.types.Object,
                                   description="Another Weaver object: nearby points get glued (attached) to it")
    stitch_group: StringProperty(name="Stitch Group", description="Only these points stitch (empty = all)")
    stitch_distance: FloatProperty(name="Search Distance", default=0.05, min=0.0, soft_max=1.0, unit="LENGTH",
                                   description="Maximum distance to search for attachment points on the Stitch To object")
    stitch_stiffness: FloatProperty(name="Stitch Stiffness (N/m)", default=5000.0, min=0.1, soft_max=1e6,
                                    description="Spring stiffness holding stitched points together")
    stitch_strength: FloatProperty(name="Breaks at", default=0.0, min=0.0, soft_max=5.0,
                                   description="Stretch at which a stitch breaks (0 = never)")
    stitch_pull: BoolProperty(name="Sew Closed", default=False,
                              description="Stitches pull the points together instead of keeping the gap")
    # tearing
    use_tear: BoolProperty(name="Tearable", default=False,
                           description="Allow mesh edges to tear open when stretched beyond Tear at Stretch")
    tear_strain: FloatProperty(name="Tear at Stretch", default=0.2, min=0.005, soft_max=3.0,
                               description="Fractional stretch threshold at which cloth edges rip apart")
    tear_var: FloatProperty(name="Raggedness", default=0.4, min=0.0, max=0.95,
                            description="Random per-edge tear threshold variation for organic jagged rips")
    weak_group: StringProperty(name="Weak Spots", description="Vertex group lowering tear strength where painted")
    # plasticity
    plastic_thr: FloatProperty(name="Plastic Threshold", default=0.1, min=0.0, soft_max=1.0,
                               description="Strain beyond which the rest shape gives way")
    plastic_rate: FloatProperty(name="Plastic Rate", default=0.0, min=0.0, soft_max=50.0, description="0 = elastic")
    # pressure
    use_pressure: BoolProperty(name="Pressure", default=True,
                               description="Maintain enclosed internal volume pressure (for balloons and pillows)")
    inflation: FloatProperty(name="Inflation", default=1.0, min=0.0, soft_max=4.0,
                             description="Target volume / rest volume (animate to inflate or deflate)")
    pressure_stiffness: FloatProperty(name="Pressure Stiffness", default=1.0, min=0.001, soft_max=10.0,
                                      description="How firmly internal gas pressure resists squashing")
    fill: EnumProperty(name="Filled With", items=air.FILL, default="NONE",
                       description="Gas inside: adds buoyancy and the mass of the gas and the air it pushes")
    # softbody
    strut_stiffness: FloatProperty(name="Strut Stiffness (N/m)", default=800.0, min=0.1, soft_max=100000.0,
                                   description="Stiffness of internal cross-bracing struts supporting a Softbody volume")
    # grains
    cohesion: FloatProperty(name="Cohesion", default=0.0, min=0.0, max=1.0, description="Wet sand clumping")
    use_glue: BoolProperty(name="Glue", default=False, description="Grains / pieces stick until broken")
    glue_stiffness: FloatProperty(name="Glue Stiffness (N/m)", default=2000.0, min=0.1, soft_max=1e6,
                                  description="Stiffness of glue constraints binding adjacent grains or rigid pieces")
    glue_strength: FloatProperty(name="Glue Breaks at", default=0.15, min=0.0, soft_max=2.0,
                                 description="Stretch at which glue breaks (0 = unbreakable)")
    glue_distance: FloatProperty(name="Glue Distance", default=0.0, min=0.0, soft_max=0.5, unit="LENGTH",
                                 description="0 = automatic")
    # spread
    use_spread: BoolProperty(name="Spread", default=False,
                             description="Enable an advancing Melt, Crack, or Burn front across the object")
    effect: EnumProperty(name="Effect", items=EFFECTS, default="MELT",
                         description="Physical transformation driven by the spread front (Melt, Crack, or Burn)")
    seed_group: StringProperty(name="Seed Group", description="Vertex group where the front starts")
    seed_object: PointerProperty(name="Seed Object", type=bpy.types.Object,
                                 description="Ignites points it touches (animate it: a flame, a hot iron, an impact)")
    seed_radius: FloatProperty(name="Seed Radius", default=0.15, min=0.0, soft_max=2.0, unit="LENGTH",
                               description="Activation distance around the Seed Object")
    seed_count: IntProperty(name="Random Seeds", default=0, min=0, soft_max=50,
                            description="Number of random ignition points scattered across the object")
    spread_start: IntProperty(name="Start Frame", default=1,
                              description="Frame when the spread front begins expanding")
    spread_speed: FloatProperty(name="Speed (m/s)", default=0.3, min=0.0001, soft_max=10.0,
                                description="Propagation speed of the spread front in meters per second")
    spread_noise: FloatProperty(name="Speed Noise", default=0.6, min=0.0, max=0.95,
                                description="Irregularity making the advancing front organic and uneven")
    noise_scale: FloatProperty(name="Noise Scale", default=3.0, min=0.01, soft_max=50.0,
                               description="Spatial frequency of the spread speed noise pattern")
    spread_ramp: FloatProperty(name="Ramp (s)", default=0.6, min=0.01, soft_max=10.0,
                               description="Time from first touch to full effect")
    melt_softness: FloatProperty(name="Melt Softness", default=3000.0, min=1.0, soft_max=1e6,
                                 description="Compliance multiplier when fully melted")
    melt_flow: FloatProperty(name="Melt Flow", default=6.0, min=0.0, soft_max=50.0,
                             description="Plastic flow rate when fully melted")
    crack_at: FloatProperty(name="Crack at", default=0.3, min=0.0, max=1.0,
                            description="Spread progress value (0..1) at which constraints break or burn through")
    hold: BoolProperty(name="Hold Until Reached", default=False,
                       description="Points / pieces stay fixed until the front reaches them")
    # aether fields
    field_mode: EnumProperty(name="Field", default="NONE", description="Use this object's Aether Fields bake",
                             items=[("NONE", "Off", "Ignore the field"),
                                    ("ACTIVATE", "Activate", "Simulates only where the field has reached: the rest "
                                                             "holds its shape until the field gets there"),
                                    ("PIN", "Pin", "Pinned wherever the field is above the threshold, frame by frame"),
                                    ("SPREAD", "Spread", "The field drives the Spread effect (melt / crack / burn) "
                                                         "instead of the seeds"),
                                    ("BOTH", "Pin + Spread", "Pin and drive the Spread effect")])
    field_threshold: FloatProperty(name="Field Threshold", default=0.5, min=0.0, max=1.0,
                                   description="Field value that counts as reached")
    field_layer: StringProperty(name="Field Layer",
                                description="Which of the object's Aether Field layers to follow (empty = the "
                                            "active layer)")
    # render
    render_thickness: FloatProperty(name="Render Thickness", default=0.0, min=0.0, soft_max=0.05, unit="LENGTH",
                                    update=_render_update,
                                    description="Solidify visual thickness added to the baked mesh (0 = off)")
    smooth: BoolProperty(name="Smooth", default=False, update=_render_update,
                         description="Add a Subdivision Surface modifier to smooth the baked output")


class AV_Handle(bpy.types.PropertyGroup):
    name: StringProperty(default="Handle", description="Display name for this Weaver grab handle")
    enabled: BoolProperty(default=True, description="Enable this handle during the bake")
    target: PointerProperty(name="Weaver Object", type=bpy.types.Object,
                            description="Simulated Weaver object grabbed by this handle")
    group: StringProperty(name="Vertex Group", description="Vertex group pulled by the Driver object")
    object: PointerProperty(name="Driver", type=bpy.types.Object,
                            description="Animated driver object that pulls the grabbed vertices")
    release: IntProperty(name="Release Frame", default=0, min=0, description="0 = never let go")
    stiffness: FloatProperty(name="Stiffness", default=1.0, min=0.001, max=1.0, description="1 = locked, lower = spring")


class AV_Collider(bpy.types.PropertyGroup):
    name: StringProperty(default="Collider", description="Display name for this Weaver collider")
    enabled: BoolProperty(default=True, description="Include this collider in the Weaver simulation")
    object: PointerProperty(name="Object", type=bpy.types.Object, poll=lambda s, o: o.type == "MESH",
                            description="Static or animated collision mesh")
    mode: EnumProperty(name="Mode", items=[("COLLIDE", "Collide", ""), ("CUT", "Blade", "Cuts constraints")],
                       description="Solid collision surface or Blade mode that slices Weaver constraints")
    friction: FloatProperty(name="Friction", default=0.5, min=0.0, max=2.0,
                            description="Sliding friction coefficient of this collider")
    thickness: FloatProperty(name="Outer Thickness", default=0.005, min=0.0, soft_max=0.1, unit="LENGTH",
                             description="Collision offset shell thickness preventing penetration")


class AV_Settings(bpy.types.PropertyGroup):
    preset: EnumProperty(name="Preset", items=presets.enum_items(),
                         description="One-click Weaver demo scene preset")
    objects: CollectionProperty(type=AV_Object)
    object_index: IntProperty(description="Active Weaver object in the list")
    handles: CollectionProperty(type=AV_Handle)
    handle_index: IntProperty(description="Active handle in the list")
    colliders: CollectionProperty(type=AV_Collider)
    collider_index: IntProperty(description="Active collider in the list")
    gravity: FloatVectorProperty(name="Gravity", size=3, default=(0.0, 0.0, -9.81), subtype="ACCELERATION",
                                 description="World gravity acceleration vector in m/s²")
    damping: FloatProperty(name="Air Damping", default=0.15, min=0.0, soft_max=5.0,
                           description="Global velocity damping settling motion and jitter")
    use_ground: BoolProperty(name="Ground", default=True, description="Collide with an infinite flat ground plane")
    ground_height: FloatProperty(name="Height", default=0.0, unit="LENGTH",
                                 description="World Z elevation of the ground plane")
    ground_friction: FloatProperty(name="Ground Friction", default=0.6, min=0.0, max=2.0,
                                   description="Sliding friction against the ground plane")
    use_wind: BoolProperty(name="Wind", default=False, description="Apply aerodynamic wind forces to Weaver objects")
    wind_vector: FloatVectorProperty(name="Direction", size=3, default=(1.0, 0.0, 0.0),
                                     description="Direction vector of the wind")
    wind_speed: FloatProperty(name="Speed (m/s)", default=6.0, min=0.0, soft_max=60.0,
                              description="Base wind speed in meters per second")
    gust: FloatProperty(name="Gusts", default=0.4, min=0.0, soft_max=2.0,
                        description="Turbulent wind gust intensity relative to base speed")
    gust_freq: FloatProperty(name="Gust Rate", default=1.0, min=0.0, soft_max=10.0,
                             description="Speed at which wind gusts change over time")
    air_drag: FloatProperty(name="Air Drag", default=0.4, min=0.0, soft_max=5.0,
                            description="Aerodynamic drag force pushing cloth and strands downwind")
    air_lift: FloatProperty(name="Lift", default=0.1, min=0.0, soft_max=3.0,
                            description="Aerodynamic lift causing natural flapping and billowing")
    turbulence: FloatProperty(name="Turbulence", default=0.0, min=0.0, soft_max=50.0, description="Noise force (m/s²)")
    turb_scale: FloatProperty(name="Scale", default=1.0, min=0.01, soft_max=20.0, unit="LENGTH",
                              description="Spatial size of turbulent swirls in meters")
    turb_speed: FloatProperty(name="Flow", default=1.0, min=0.0, soft_max=10.0,
                              description="Animation speed of the turbulence noise field")
    attractor: PointerProperty(name="Attractor", type=bpy.types.Object, description="Pulls points toward it")
    attract_strength: FloatProperty(name="Strength", default=10.0, soft_min=-100.0, soft_max=100.0,
                                    description="m/s² (negative repels)")
    attract_radius: FloatProperty(name="Radius", default=2.0, min=0.01, soft_max=20.0, unit="LENGTH",
                                  description="Effective influence radius around the Attractor object")
    attract_swirl: FloatProperty(name="Swirl", default=0.0, soft_min=-50.0, soft_max=50.0,
                                 description="Tangential force around the attractor's Z axis")
    time_scale: FloatProperty(name="Time Scale", default=1.0, min=0.01, soft_max=4.0,
                              description="Playback speed multiplier (< 1 slow-motion, > 1 faster physics)")
    sleep: FloatProperty(name="Sleep Speed", default=0.0, min=0.0, soft_max=0.2,
                         description="Points slower than this come to rest (kills jitter); 0 = off")
    preroll: IntProperty(name="Drape Frames", default=0, min=0, soft_max=200,
                         description="Simulate this many frames before the start (settle / drape)")
    drape_rest: BoolProperty(name="Draped Shape is Rest", default=False,
                             description="After draping, the settled shape becomes the rest shape")
    frame_start: IntProperty(name="Start", default=1, description="First frame of the Weaver bake")
    frame_end: IntProperty(name="End", default=120, description="Last frame of the Weaver bake")
    substeps: IntProperty(name="Substeps", default=6, min=1, soft_max=40,
                          description="Solver substeps per frame (higher = stiffer constraints & cleaner collisions)")
    iterations: IntProperty(name="Iterations", default=12, min=1, soft_max=80,
                            description="XPBD constraint iterations per substep")
    thickness: FloatProperty(name="Collision Distance", default=0.002, min=0.0, soft_max=0.1, unit="LENGTH",
                             description="Extra global collision separation margin")
    max_breaks: IntProperty(name="Breaks / Substep", default=200, min=1, soft_max=10000,
                            description="Maximum tears or glue breaks allowed per substep for progressive cracking")
    cache_dir: StringProperty(subtype="DIR_PATH", description="Folder storing baked Weaver cache files")
    last_stats: StringProperty(description="Summary statistics from the latest Weaver bake")
    baking: BoolProperty(default=False, description="True while a Weaver bake is in progress")
    progress: FloatProperty(default=0.0, description="Current Weaver bake progress (0..1)")


CLASSES = (AV_Object, AV_Handle, AV_Collider, AV_Settings)
