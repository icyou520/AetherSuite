"""MPM materials in real units (Pa, kg/m³, Pa·s) and the shaders their outputs get.

Temperatures are on the Aether scale: 0 cold, 0.5 the melting point, 1 hot."""

import math

import bpy

MODELS = [("ELASTIC", "Elastic", "Springs back to its shape (jelly, rubber)"),
          ("SNOW", "Snow", "Packs and breaks apart; gets harder as it is compressed"),
          ("SAND", "Granular", "Dry or wet grains that pile up at their friction angle"),
          ("FLUID", "Liquid", "Flows freely (water, honey)"),
          ("PLASTIC", "Plastic", "Holds its shape until pushed past its yield stress, then flows or dents "
                                 "(mud, clay, toothpaste, metal)")]
MODEL_ID = {"ELASTIC": 0, "SNOW": 1, "SAND": 2, "FLUID": 3, "PLASTIC": 4}

OUTPUTS = [("AUTO", "Auto", "The look that suits the material"),
           ("MESH", "Mesh", "Your mesh, bent and squashed by the simulation (keeps UVs and materials)"),
           ("SURFACE", "Surface", "A smooth surface meshed around the particles (liquids, pastes, melts)"),
           ("POINTS", "Points", "One sphere per particle (sand, rubble)")]

# E Young's modulus, nu Poisson ratio, rho density; see the object settings for the rest
MATERIALS = {
    "JELLY": dict(label="Jelly", model="ELASTIC", E=3.0e4, nu=0.33, rho=1050, visc=0.4, out="MESH",
                  color=(0.95, 0.12, 0.18), trans=0.75, rough=0.08, sss=0.3),
    "RUBBER": dict(label="Rubber", model="ELASTIC", E=3.0e5, nu=0.42, rho=1100, visc=1.0, out="MESH",
                   color=(0.9, 0.42, 0.06), rough=0.45),
    "SNOW": dict(label="Snow", model="SNOW", E=1.4e5, nu=0.2, rho=400, theta_c=0.025, theta_s=0.0075,
                 hardening=10.0, out="SURFACE", color=(0.92, 0.95, 1.0), rough=0.7, sss=0.6),
    "WET_SNOW": dict(label="Wet Snow", model="SNOW", E=1.0e5, nu=0.2, rho=550, theta_c=0.04, theta_s=0.006,
                     hardening=6.0, out="SURFACE", color=(0.88, 0.92, 0.98), rough=0.45, sss=0.5),
    "SAND": dict(label="Sand", model="SAND", E=3.5e5, nu=0.3, rho=1600, friction=33.0, cohesion=0.0,
                 out="POINTS", color=(0.78, 0.62, 0.38), rough=0.9),
    "WET_SAND": dict(label="Wet Sand", model="SAND", E=3.5e5, nu=0.3, rho=1900, friction=40.0, cohesion=0.004,
                     out="POINTS", color=(0.45, 0.34, 0.2), rough=0.75),
    "WATER": dict(label="Water", model="FLUID", rho=1000, bulk=2.0e5, visc=0.001, out="SURFACE",
                  color=(0.8, 0.93, 1.0), trans=1.0, rough=0.02, ior=1.333, absorb=(0.55, 0.85, 0.9)),
    "HONEY": dict(label="Honey", model="FLUID", rho=1400, bulk=5.0e4, visc=8.0, out="SURFACE", tension=0.6,
                  color=(1.0, 0.6, 0.15), trans=1.0, rough=0.04, ior=1.5, absorb=(0.95, 0.5, 0.06)),
    "MUD": dict(label="Mud", model="PLASTIC", E=1.5e5, nu=0.35, rho=1700, yield_stress=250.0, plastic_visc=30.0,
                out="SURFACE", color=(0.2, 0.13, 0.08), rough=0.55),
    "TOOTHPASTE": dict(label="Toothpaste", model="PLASTIC", E=3.0e4, nu=0.35, rho=1300, yield_stress=120.0,
                       plastic_visc=6.0, out="SURFACE", color=(0.95, 0.97, 1.0), rough=0.25, sss=0.4),
    "CLAY": dict(label="Clay", model="PLASTIC", E=6.0e5, nu=0.35, rho=1800, yield_stress=1.5e3, plastic_visc=30.0,
                 yield_hardening=5.0e3, out="MESH", color=(0.72, 0.38, 0.22), rough=0.7),
    "DOUGH": dict(label="Dough", model="PLASTIC", E=1.0e5, nu=0.35, rho=1200, yield_stress=600.0,
                  plastic_visc=150.0, yield_hardening=3.0e3, visc=2.0, out="MESH", color=(0.93, 0.82, 0.62),
                  rough=0.6, sss=0.3),
    "SLIME": dict(label="Slime", model="PLASTIC", E=2.0e4, nu=0.4, rho=1100, yield_stress=25.0, plastic_visc=4.0,
                  visc=0.5, out="SURFACE", color=(0.45, 1.0, 0.25), trans=0.6, rough=0.06,
                  absorb=(0.35, 0.9, 0.15)),
    "METAL": dict(label="Metal", model="PLASTIC", E=1.5e6, nu=0.3, rho=2700, yield_stress=3.0e4, plastic_visc=0.0,
                  yield_hardening=1.0e5, out="MESH", color=(0.8, 0.8, 0.82), rough=0.25, metal=1.0),
    "FOAM": dict(label="Foam", model="SNOW", E=4.0e4, nu=0.1, rho=120, theta_c=0.12, theta_s=0.02, hardening=3.0,
                 out="MESH", color=(0.95, 0.85, 0.3), rough=0.85),
    "LAVA": dict(label="Lava", model="PLASTIC", E=3.0e5, nu=0.3, rho=2600, yield_stress=8.0e3, plastic_visc=200.0,
                 melt=True, melt_point=0.5, melt_width=0.12, liquid_visc=2.0, conductivity=1.5, temperature=1.0,
                 out="SURFACE", color=(0.05, 0.035, 0.03), rough=0.6, glow=(1.0, 0.18, 0.01), glow_strength=2.0),
    "CHOCOLATE": dict(label="Melting Chocolate", model="ELASTIC", E=8.0e4, nu=0.3, rho=1300, melt=True,
                      melt_point=0.5, melt_width=0.08, liquid_visc=1.5, conductivity=3.0, temperature=0.0,
                      out="SURFACE", color=(0.09, 0.035, 0.018), rough=0.3, sss=0.15),
    "WAX": dict(label="Melting Wax", model="ELASTIC", E=1.0e5, nu=0.3, rho=900, melt=True, melt_point=0.5,
                melt_width=0.1, liquid_visc=0.6, conductivity=2.0, temperature=0.0, out="SURFACE",
                color=(0.95, 0.9, 0.78), rough=0.2, sss=0.7),
    "BRITTLE": dict(label="Brittle Rock", model="ELASTIC", E=1.0e6, nu=0.25, rho=2200, damage=True,
                    damage_strain=0.012, damage_rate=0.15, friction=35.0, out="POINTS", color=(0.55, 0.52, 0.48),
                    rough=0.85),
}

# heat a melting material gets from warm air (with no heater) and from heater colliders
HEAT_RATE = 6.0


def enum_items():
    return [(k, v["label"], "") for k, v in MATERIALS.items()] + [("CUSTOM", "Custom", "Your own settings")]


def apply(p, kind):
    """Copy a material's physics onto object settings p (AM_ObjectSettings)."""
    m = MATERIALS[kind]
    p.model = m["model"]
    p.density = m["rho"]
    p.youngs = m.get("E", 1.0e5)
    p.poisson = m.get("nu", 0.3)
    p.theta_c, p.theta_s, p.hardening = m.get("theta_c", 0.025), m.get("theta_s", 0.0075), m.get("hardening", 10.0)
    p.friction_angle, p.cohesion = m.get("friction", 33.0), m.get("cohesion", 0.0)
    p.bulk, p.tension = m.get("bulk", 2.0e5), m.get("tension", 0.0)
    p.viscosity = m.get("visc", 0.0)
    p.yield_stress, p.plastic_visc = m.get("yield_stress", 1.0e3), m.get("plastic_visc", 10.0)
    p.yield_hardening = m.get("yield_hardening", 0.0)
    p.use_melt = m.get("melt", False)
    p.melt_point, p.melt_width = m.get("melt_point", 0.5), m.get("melt_width", 0.1)
    p.liquid_viscosity = m.get("liquid_visc", 1.0)
    p.conductivity = m.get("conductivity", 1.0)
    p.use_damage = m.get("damage", False)
    p.damage_strain, p.damage_rate = m.get("damage_strain", 0.01), m.get("damage_rate", 0.2)
    if "temperature" in m:
        p.temperature = m["temperature"]


def lame(E, nu):
    nu = min(max(nu, 0.0), 0.49)
    return E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))


def params(p, out):
    """Fill engine MatParams `out` from object settings p; returns the material's wave speed (m/s)."""
    from .engine import F_DAMAGE, F_MELT
    mu, lam = lame(p.youngs, p.poisson)
    out.model = MODEL_ID[p.model]
    out.flags = (F_MELT if p.use_melt else 0) | (F_DAMAGE if p.use_damage else 0)
    out.density = p.density
    out.mu, out.lam = mu, lam
    out.theta_c, out.theta_s, out.hardening = p.theta_c, p.theta_s, p.hardening
    s = math.sin(math.radians(p.friction_angle))
    out.alpha = math.sqrt(2 / 3) * 2 * s / (3 - s)
    out.cohesion = p.cohesion
    out.bulk = p.bulk
    out.tension = p.tension
    out.viscosity = p.viscosity
    out.yield_stress, out.plastic_visc, out.yield_hardening = p.yield_stress, p.plastic_visc, p.yield_hardening
    out.melt_point, out.melt_width = p.melt_point, p.melt_width
    out.liquid_bulk = max(p.bulk if p.model == "FLUID" else lam + 2 * mu / 3, 2.0e4) * 0.5
    out.liquid_visc = p.liquid_viscosity
    out.damage_strain, out.damage_rate = p.damage_strain, p.damage_rate
    out.conductivity = p.conductivity
    if p.model == "FLUID":
        c = math.sqrt(p.bulk / p.density)
    else:
        c = math.sqrt((lam + 2 * mu) / p.density)
        if p.model == "SNOW":
            c *= math.sqrt(min(5.0, math.exp(p.hardening * 0.1)))
        if p.use_melt:
            c = max(c, math.sqrt(out.liquid_bulk / p.density))
    return c


def viscosity_of(p):
    """Largest explicit viscosity (Pa·s) the material can reach (limits the time step)."""
    v = p.viscosity
    if p.use_melt:
        v = max(v, p.liquid_viscosity)
    return v


def default_output(p):
    kind = MATERIALS.get(p.material)
    if kind is not None:
        return kind["out"]
    return {"ELASTIC": "MESH", "SNOW": "SURFACE", "SAND": "POINTS", "FLUID": "SURFACE",
            "PLASTIC": "SURFACE"}[p.model]


# --------------------------------------------------------------------------- shaders

def _input(node, *names):
    for n in names:
        if n in node.inputs:
            return node.inputs[n]
    return None


def shader(kind):
    spec = MATERIALS.get(kind) or dict(label="Custom", color=(0.7, 0.7, 0.7), rough=0.5)
    name = "AM_" + spec["label"].replace(" ", "")
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (500, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 100)
    bsdf.inputs["Base Color"].default_value = (*spec["color"], 1.0)
    bsdf.inputs["Roughness"].default_value = spec.get("rough", 0.5)
    _input(bsdf, "IOR").default_value = spec.get("ior", 1.45)
    if spec.get("metal"):
        bsdf.inputs["Metallic"].default_value = spec["metal"]
    t = _input(bsdf, "Transmission Weight", "Transmission")
    if t is not None:
        t.default_value = spec.get("trans", 0.0)
    if spec.get("sss"):
        s = _input(bsdf, "Subsurface Weight", "Subsurface")
        if s is not None:
            s.default_value = spec["sss"]
    if spec.get("glow"):
        # the particles' temperature drives the glow: hot lava shines, cooled crust is dark rock
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "temperature"
        attr.location = (-500, -150)
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.location = (-300, -150)
        mr.inputs["From Min"].default_value = 0.35
        mr.inputs["From Max"].default_value = 0.9
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = spec["glow_strength"]
        nt.links.new(attr.outputs["Fac"], mr.inputs["Value"])
        _input(bsdf, "Emission Color", "Emission").default_value = (*spec["glow"], 1.0)
        nt.links.new(mr.outputs["Result"], _input(bsdf, "Emission Strength"))
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    if spec.get("absorb"):
        vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
        vol.location = (100, -350)
        vol.inputs["Color"].default_value = (*spec["absorb"], 1.0)
        vol.inputs["Density"].default_value = 6.0
        nt.links.new(vol.outputs[0], out.inputs["Volume"])
    see_through = spec.get("trans", 0.0) > 0.5
    m.diffuse_color = (*spec["color"], 0.6 if see_through else 1.0)
    if see_through:
        for a, val in (("surface_render_method", "BLENDED"), ("use_screen_refraction", True),
                       ("use_raytrace_refraction", True)):
            if hasattr(m, a):
                try:
                    setattr(m, a, val)
                except (TypeError, AttributeError):
                    pass
    return m
