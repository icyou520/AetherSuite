import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)

from . import presets

FORCE_ITEMS = [("GRAVITY", "Gravity", "Constant acceleration", "SORT_DESC", 0),
               ("DRAG", "Drag", "Air resistance", "MOD_SMOOTH", 1),
               ("WIND", "Wind", "Push toward a wind velocity, with gusts (object Z sets direction)", "FORCE_WIND", 2),
               ("CURL", "Curl Noise", "Swirling, divergence-free turbulence", "FORCE_TURBULENCE", 3),
               ("VORTEX", "Vortex", "Swirl around an axis (object Z), with pull and lift", "FORCE_VORTEX", 4),
               ("ATTRACT", "Attract", "Pull toward a point or object (negative repels)", "FORCE_FORCE", 5),
               ("TURBULENCE", "Jitter", "Random per-particle kicks", "RNDCURVE", 6),
               ("SPEED_LIMIT", "Speed Limit", "Clamp speed between min and max", "DRIVER_DISTANCE", 7),
               ("INTERACT", "Flock / Interact", "Separation, alignment and cohesion between particles", "COMMUNITY", 8)]

GEN_ITEMS = [("ALL", "All", ""), ("PARENTS", "Parents", "Only emitted particles"),
             ("CHILDREN", "Children", "Only replicated particles")]


class AP_Replicate(bpy.types.PropertyGroup):
    enabled: BoolProperty(name="Replicate", default=False,
                          description="Spawn child burst particles on collision or death")
    count: IntProperty(name="Count", default=8, min=1, soft_max=500, description="Children per event")
    probability: FloatProperty(name="Probability", default=1.0, min=0.0, max=1.0,
                               description="Chance (0..1) that an event spawns child particles")
    speed: FloatProperty(name="Speed (m/s)", default=3.0, min=0.0, soft_max=50,
                         description="Initial burst velocity of spawned child particles")
    spread: FloatProperty(name="Spread", default=1.0, min=0.0, max=2.0,
                          description="1 = hemisphere around the impact normal, 2 = full sphere")
    inherit: FloatProperty(name="Inherit Velocity", default=0.3, soft_min=0.0, soft_max=1.0,
                           description="Fraction of the parent particle's velocity inherited by children")
    life: FloatProperty(name="Life (s)", default=1.0, min=0.01, soft_max=20,
                        description="Average lifetime of spawned child particles in seconds")
    life_var: FloatProperty(name="Life Variance", default=0.3, min=0.0, max=1.0,
                            description="Random lifetime variation fraction for child particles")
    size_scale: FloatProperty(name="Size Scale", default=0.5, min=0.01, soft_max=2.0,
                              description="Child particle radius relative to the parent particle's size")
    drag: FloatProperty(name="Drag Factor", default=1.0, min=0.0, soft_max=10,
                        description="Air drag multiplier applied to child particles")
    color_mode: EnumProperty(name="Color", items=[("INHERIT", "Inherit", ""),
                                                 ("PER_PARENT", "Random per Parent", "One hue per burst"),
                                                 ("RANDOM", "Random", "")],
                             description="How child particle colors are chosen")
    hue_min: FloatProperty(name="Hue Min", default=0.0, min=0.0, max=1.0,
                           description="Minimum HSV hue for random child colors")
    hue_max: FloatProperty(name="Hue Max", default=1.0, min=0.0, max=1.0,
                           description="Maximum HSV hue for random child colors")
    max_gen: IntProperty(name="Generations", default=1, min=1, max=5,
                         description="How many times children can replicate again")


class AP_Source(bpy.types.PropertyGroup):
    name: StringProperty(default="Source", description="Display name for this particle emitter")
    enabled: BoolProperty(default=True, description="Enable emission from this source during the bake")
    object: PointerProperty(name="Object", type=bpy.types.Object,
                            description="Object from which particles are emitted (empty = world origin)")
    emit_from: EnumProperty(name="Emit From", items=[("POINT", "Origin", "Object origin, along local Z"),
                                                      ("VERTS", "Vertices", ""), ("FACES", "Surface", ""),
                                                      ("VOLUME", "Volume", "Inside a closed mesh")],
                            default="FACES",
                            description="Spawn locations on the source object: Origin, Vertices, Surface faces, or interior Volume")
    rate: FloatProperty(name="Rate (/s)", default=500.0, min=0.0, soft_max=100000,
                        description="Continuous particle birth rate in particles per second")
    burst_count: IntProperty(name="Burst", default=0, min=0, soft_max=100000, description="Extra particles at once")
    burst_frame: IntProperty(name="Burst Frame", default=1,
                             description="Frame on which the instantaneous Burst particles are spawned")
    frame_start: IntProperty(name="Start", default=1, description="First frame this source emits particles")
    frame_end: IntProperty(name="End", default=250, description="Last frame this source emits particles")
    speed_normal: FloatProperty(name="Normal Speed", default=1.0, soft_min=-20, soft_max=50,
                                description="Speed along the surface normal (or object Z for Origin)")
    velocity: FloatVectorProperty(name="Velocity", subtype="VELOCITY", size=3,
                                  description="Constant world-space initial velocity added to emitted particles (m/s)")
    inherit: FloatProperty(name="Inherit Motion", default=0.0, soft_min=0.0, soft_max=1.0,
                           description="Take on the emitter's own velocity")
    spread: FloatProperty(name="Cone Spread (°)", default=10.0, min=0.0, max=180.0,
                          description="Random angular spread cone in degrees around the emission direction")
    speed_var: FloatProperty(name="Speed Variance", default=0.2, min=0.0, max=1.0,
                             description="Random speed variation fraction applied at particle birth")
    life: FloatProperty(name="Life (s)", default=2.0, min=0.01, soft_max=60,
                        description="Average particle lifetime in seconds")
    life_var: FloatProperty(name="Life Variance", default=0.2, min=0.0, max=1.0,
                            description="Random lifetime variation fraction per particle")
    size: FloatProperty(name="Size (m)", default=0.01, min=0.0001, soft_max=1.0, subtype="DISTANCE", precision=4,
                        description="Base particle radius in meters")
    size_var: FloatProperty(name="Size Variance", default=0.3, min=0.0, max=1.0,
                            description="Random size variation fraction per particle")
    drag: FloatProperty(name="Drag Factor", default=1.0, min=0.0, soft_max=10,
                        description="Multiplies drag, wind and curl coupling (light particles > 1)")
    color_mode: EnumProperty(name="Color", items=[("CONSTANT", "Constant", ""), ("RANDOM", "Random Hue", "")],
                             description="Assign a single color or randomized HSV hues per particle")
    color: FloatVectorProperty(name="Color", subtype="COLOR", size=3, default=(1.0, 0.6, 0.2), min=0, max=1,
                               description="Base RGB color assigned when Color is Constant")
    hue_min: FloatProperty(name="Hue Min", default=0.0, min=0.0, max=1.0,
                           description="Minimum HSV hue for random particle color")
    hue_max: FloatProperty(name="Hue Max", default=1.0, min=0.0, max=1.0,
                           description="Maximum HSV hue for random particle color")
    saturation: FloatProperty(name="Saturation", default=0.8, min=0.0, max=1.0,
                              description="HSV color saturation for random particle hues")
    value: FloatProperty(name="Value", default=1.0, min=0.0, max=1.0,
                         description="HSV brightness value for random particle hues")
    mask: EnumProperty(name="Mask", items=[("NONE", "None", ""), ("VGROUP", "Vertex Group", ""),
                                           ("SWEEP", "Sweep", "Emit from a band that moves across the object "
                                                              "between Start and End (disintegrate)"),
                                           ("FIELD", "Aether Field", "Emit where the object's Aether Field is (animated)")],
                       description="Mask where on the source mesh particles can be born")
    field_amount: FloatProperty(name="Field Influence", default=1.0, min=0.0, max=1.0,
                                description="1 = births only where the field is, 0 = ignore the field")
    field_layer: StringProperty(name="Field Layer",
                                description="Which of the object's Aether Field layers to follow (empty = the "
                                            "active layer)")
    vgroup: StringProperty(name="Vertex Group", description="Vertex group controlling emission probability across the mesh")
    sweep_axis: EnumProperty(name="Axis", items=[("X", "X", ""), ("Y", "Y", ""), ("Z", "Z", "")], default="X",
                             description="Axis along which the disintegration Sweep band travels")
    sweep_reverse: BoolProperty(name="Reverse", description="Reverse the travel direction of the Sweep band")
    sweep_band: FloatProperty(name="Band", default=0.05, min=0.001, max=1.0,
                              description="Normalized thickness of the moving Sweep emission band")


class AP_Force(bpy.types.PropertyGroup):
    name: StringProperty(default="Force", description="Display name for this particle force")
    enabled: BoolProperty(default=True, description="Enable this force during the particle simulation")
    type: EnumProperty(name="Type", items=FORCE_ITEMS,
                       description="Type of force applied to particles (Gravity, Drag, Wind, Curl Noise, Vortex, Attract, etc.)")
    object: PointerProperty(name="Object", type=bpy.types.Object,
                            description="Optional: position / axis (local Z) of the force")
    generations: EnumProperty(name="Affects", items=GEN_ITEMS,
                              description="Apply force to All particles, only original Parents, or only replicated Children")
    strength: FloatProperty(name="Strength", default=1.0, soft_min=-50, soft_max=50,
                            description="Force magnitude or target speed multiplier")
    vector: FloatVectorProperty(name="Vector", size=3, default=(0.0, 0.0, -9.81),
                                description="Direction and magnitude vector for Gravity or Wind forces")
    frequency: FloatProperty(name="Frequency (1/m)", default=1.0, min=0.0, soft_max=20,
                             description="Spatial frequency of Curl Noise turbulence swirls (higher = smaller eddies)")
    evolution: FloatProperty(name="Evolution", default=0.5, min=0.0, soft_max=10, description="Noise change over time")
    coupling: FloatProperty(name="Coupling (1/s)", default=2.0, min=0.0, soft_max=50,
                            description="How quickly particles adopt the field velocity (0 = add as force)")
    gust: FloatProperty(name="Gusts (m/s)", default=0.0, min=0.0, soft_max=20,
                        description="Random gust amplitude added on top of steady Wind speed")
    radius: FloatProperty(name="Radius (m)", default=0.0, min=0.0, soft_max=50, description="0 = infinite")
    falloff: FloatProperty(name="Falloff", default=1.0, min=0.0, soft_max=4,
                           description="Distance falloff exponent inside Radius (higher = sharper drop-off)")
    inverse_square: BoolProperty(name="Gravity Falloff (1/r²)",
                                 description="Use realistic inverse-square gravitational attraction near the attractor")
    pull: FloatProperty(name="Pull", default=0.0, soft_min=-20, soft_max=20,
                        description="Inward radial pull toward the Vortex axis (negative pushes outward)")
    lift: FloatProperty(name="Lift", default=0.0, soft_min=-20, soft_max=20,
                        description="Upward acceleration along the Vortex axis")
    min_speed: FloatProperty(name="Min Speed", default=0.0, min=0.0, soft_max=50,
                             description="Lower speed clamp for the Speed Limit force (m/s)")
    max_speed: FloatProperty(name="Max Speed", default=10.0, min=0.0, soft_max=200,
                             description="Upper speed clamp for the Speed Limit force (m/s)")
    separation: FloatProperty(name="Separation", default=3.0, min=0.0, soft_max=50,
                              description="Flocking repulsion keeping nearby particles from crowding together")
    alignment: FloatProperty(name="Alignment", default=1.0, min=0.0, soft_max=20,
                             description="Flocking force steering particles to match neighbors' travel direction")
    cohesion: FloatProperty(name="Cohesion", default=0.5, min=0.0, soft_max=20,
                            description="Flocking attraction pulling particles toward the center of nearby neighbors")


class AP_Collider(bpy.types.PropertyGroup):
    name: StringProperty(default="Collider", description="Display name for this particle collider")
    enabled: BoolProperty(default=True, description="Include this collider in the particle simulation")
    object: PointerProperty(name="Object", type=bpy.types.Object, poll=lambda s, o: o.type == "MESH",
                            description="Mesh object that particles bounce off, stick to, slide along, or die on")
    mode: EnumProperty(name="Response", items=[("BOUNCE", "Bounce", ""), ("STICK", "Stick", ""),
                                                ("KILL", "Kill", ""), ("SLIDE", "Slide", "")],
                       description="What happens when a particle hits this collider")
    bounce: FloatProperty(name="Bounce", default=0.4, min=0.0, max=1.0,
                          description="Elasticity of rebound on impact (0 = dead stop, 1 = full bounce)")
    friction: FloatProperty(name="Friction", default=0.2, min=0.0, max=1.0,
                            description="Tangential velocity lost when hitting or sliding across the collider")
    replicate: PointerProperty(type=AP_Replicate, description="Settings for spawning secondary splash/spark children on impact")


def _shape_update(self, context):
    from . import bake
    bake.refresh_look(context.scene)


class AP_Settings(bpy.types.PropertyGroup):
    preset: EnumProperty(name="Preset", items=presets.enum_items(),
                         description="Quick-start particle simulation preset")
    sources: CollectionProperty(type=AP_Source)
    forces: CollectionProperty(type=AP_Force)
    colliders: CollectionProperty(type=AP_Collider)
    source_index: IntProperty(description="Active source in the list")
    force_index: IntProperty(description="Active force in the list")
    collider_index: IntProperty(description="Active collider in the list")
    death: PointerProperty(type=AP_Replicate, description="Child particles spawned when a particle reaches end of life")

    use_ground: BoolProperty(name="Ground", default=True, description="Collide particles with an infinite horizontal ground plane")
    ground_height: FloatProperty(name="Height", default=0.0, subtype="DISTANCE",
                                 description="World Z elevation of the ground collision plane")
    ground_mode: EnumProperty(name="Response", items=[("BOUNCE", "Bounce", ""), ("STICK", "Stick", ""),
                                                       ("KILL", "Kill", ""), ("SLIDE", "Slide", "")],
                              description="How particles react on hitting the ground plane")
    ground_bounce: FloatProperty(name="Bounce", default=0.3, min=0.0, max=1.0,
                                 description="Vertical elasticity when bouncing off the ground plane")
    ground_friction: FloatProperty(name="Friction", default=0.3, min=0.0, max=1.0,
                                   description="Horizontal velocity damping on ground impact")
    ground_replicate: PointerProperty(type=AP_Replicate, description="Secondary child burst spawned on ground impacts")

    frame_start: IntProperty(name="Start", default=1, description="First frame of the particle bake")
    frame_end: IntProperty(name="End", default=120, description="Last frame of the particle bake")
    preroll: IntProperty(name="Pre-roll", default=0, min=0, soft_max=500,
                         description="Frames simulated before Start (already snowing at frame 1)")
    substeps: IntProperty(name="Substeps", default=2, min=1, soft_max=20,
                          description="Simulation substeps per frame (higher = cleaner fast collisions and curls)")
    seed: IntProperty(name="Seed", default=1, description="Master random seed for deterministic particle playback")
    max_particles: IntProperty(name="Max Particles", default=2_000_000, min=100, soft_max=20_000_000,
                               description="Safety cap on maximum simultaneous live particles")

    shape: EnumProperty(name="Shape", items=[("POINTS", "Spheres", ""), ("STREAK", "Streaks", "Stretched along velocity"),
                                             ("CARD", "Cards", "Spinning flat cards (confetti, leaves)"),
                                             ("INSTANCE", "Instance", "Copy an object onto each particle")],
                        update=_shape_update,
                        description="Render geometry used to visualize particles in the viewport and render")
    look: EnumProperty(name="Look", items=[("GLOW", "Glow", "Emissive, fades with age"),
                                           ("SPARK", "Sparks", "Blackbody: white-hot to red"),
                                           ("SOLID", "Solid", "Particle color"), ("SNOW", "Snow", ""),
                                           ("DUST", "Dust", ""), ("CONFETTI", "Confetti", ""),
                                           ("WATER", "Water", "")],
                       update=_shape_update,
                       description="Pre-built shader look assigned to the particle output")
    instance_object: PointerProperty(name="Instance", type=bpy.types.Object, update=_shape_update,
                                     description="Custom object instanced onto each particle when Shape is Instance")
    align_velocity: BoolProperty(name="Align to Velocity", default=True, update=_shape_update,
                                 description="Aim instanced objects along each particle's travel direction")
    streak_length: FloatProperty(name="Streak Length (s)", default=0.03, min=0.001, soft_max=0.5,
                                 description="Streak = velocity × this time", update=_shape_update)
    size_mult: FloatProperty(name="Size Multiplier", default=1.0, min=0.0, soft_max=10, update=_shape_update,
                             description="Post-bake visual scale multiplier for all particle geometry")
    glow: FloatProperty(name="Glow Strength", default=10.0, min=0.0, soft_max=200, update=_shape_update,
                        description="Emission strength for Glow and Sparks shaders")
    spin: FloatProperty(name="Spin (rad/s)", default=6.0, min=0.0, soft_max=50, update=_shape_update,
                        description="Tumbling rotation speed for spinning Card particles")

    cache_dir: StringProperty(subtype="DIR_PATH", description="Folder storing baked particle cache files")
    last_stats: StringProperty(description="Summary statistics from the latest particle bake")
    baking: BoolProperty(default=False, description="True while a particle bake is running")
    progress: FloatProperty(default=0.0, description="Current particle bake completion percentage (0..1)")


CLASSES = (AP_Replicate, AP_Source, AP_Force, AP_Collider, AP_Settings)
