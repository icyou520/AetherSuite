"""Blender side: sources / forces / colliders -> particle sim -> per-frame caches played back on a points mesh."""

import glob
import math
import os
import shutil
import tempfile
import time

import bpy
import numpy as np
from bpy.app.handlers import persistent

from . import emit, sdf, sim, wind
from .kernel import mat

OUT = "AP_Particles"
COLL = "Aether Particles Output"


def cache_root():
    if bpy.data.filepath:
        return os.path.join(os.path.splitext(bpy.data.filepath)[0] + "_aether_cache", "particles")
    return os.path.join(tempfile.gettempdir(), "aether_particles")


def _rep(r):
    if r is None or not r.enabled:
        return None
    return sim.Replicate(count=r.count, speed=r.speed, spread=r.spread, inherit=r.inherit, life=r.life,
                         life_var=r.life_var, size_scale=r.size_scale, color_mode=r.color_mode, hue_min=r.hue_min,
                         hue_max=r.hue_max, max_gen=r.max_gen, drag=r.drag, prob=r.probability)


def _resp(mode, bounce, friction):
    if mode == "SLIDE":
        return 0.0, friction
    return bounce, friction


class Ground:
    def __init__(self, height, mode, bounce, friction, replicate):
        self.height, self.mode = height, mode
        self.bounce, self.friction = _resp(mode, bounce, friction)
        self.replicate = replicate


GEN = {"ALL": None, "PARENTS": {0}, "CHILDREN": {1, 2, 3, 4, 5}}


def _force_k(f, M):
    """Parameter vector for a force; M is the (lerped) object matrix or None."""
    t = f.type
    if M is not None:
        M4 = M.reshape(4, 4)
        pos = M4[:3, 3]
        ax = M4[:3, 2] / (np.linalg.norm(M4[:3, 2]) + 1e-12)
    else:
        pos, ax = np.zeros(3), np.array([0, 0, 1.0])
    if t == "GRAVITY":
        return list(np.asarray(f.vector) * f.strength)
    if t == "DRAG":
        return [f.strength]
    if t == "WIND":
        w = ax * f.strength if M is not None else np.asarray(f.vector) * f.strength
        return [*w, f.coupling, f.gust, f.frequency, f.evolution]
    if t == "CURL":
        return [f.strength, f.frequency, f.evolution, f.coupling, 13.7, -4.1, 7.3]
    if t == "VORTEX":
        return [*pos, *ax, f.strength, f.pull, f.lift, f.radius, f.falloff, f.coupling]
    if t == "ATTRACT":
        p = pos if M is not None else np.asarray(f.vector)
        return [*p, f.strength, f.radius, 1.0 if f.inverse_square else 0.0, max(0.05, 0.1 * (f.radius or 1.0))]
    if t == "TURBULENCE":
        return [f.strength]
    if t == "SPEED_LIMIT":
        return [f.min_speed, f.max_speed]
    return []


_active = None  # the bake in progress: a second one would delete its cache folder (and in MPM resize its GPU buffers)
BUSY = "A bake is already running: let it finish or press Esc to stop it first"


def busy():
    return _active is not None


def release(b=None):
    global _active
    if b is None or _active is b:
        _active = None


class Bake:
    def __init__(self, context):
        global _active
        if _active is not None:
            raise RuntimeError(BUSY)
        self._setup(context)
        _active = self

    def _setup(self, context):
        self.scene = scene = context.scene
        s = self.s = scene.aether_particles
        self.ctx_frame = scene.frame_current
        self.f0, self.f1 = s.frame_start, max(s.frame_start, s.frame_end)
        self.sources = [x for x in s.sources if x.enabled and (x.object is not None or x.emit_from == "POINT")]
        if not self.sources:
            raise RuntimeError("Add a Source (select an object and press + in Sources)")
        self.forces = [f for f in s.forces if f.enabled]
        self.folder = os.path.join(cache_root(), time.strftime("bake_%Y%m%d_%H%M%S"))
        os.makedirs(self.folder, exist_ok=True)
        self.rng = np.random.default_rng(s.seed)
        self.ps = sim.Particles()
        dg = context.evaluated_depsgraph_get()
        scene.frame_set(self.f0)
        self.colliders = []
        for c in s.colliders:
            if not (c.enabled and c.object is not None and c.object.type == "MESH"):
                continue
            g = sdf.mesh_sdf(c.object, dg)
            if g is None:
                continue
            b, fr = _resp(c.mode, c.bounce, c.friction)
            col = sim.Collider(g, c.mode, b, fr, _rep(c.replicate), c.object.name)
            col.ob = c.object
            self.colliders.append(col)
        self.ground = Ground(s.ground_height, s.ground_mode, s.ground_bounce, s.ground_friction,
                             _rep(s.ground_replicate)) if s.use_ground else None
        self.death = _rep(s.death)
        self.acc = [0.0] * len(self.sources)
        self.t0 = time.time()
        self.frames_done = 0
        self.peak = 0

    def _mats(self):
        m = {}
        for src in self.sources:
            if src.object is not None:
                m[src.object.name] = mat(src.object.matrix_world)
        for f in self.forces:
            if f.object is not None:
                m[f.object.name] = mat(f.object.matrix_world)
        for c in self.colliders:
            m[c.ob.name] = mat(c.ob.matrix_world)
        return m

    def run(self):
        scene, s, ps, rng = self.scene, self.s, self.ps, self.rng
        fps = scene.render.fps / scene.render.fps_base
        dtf = 1.0 / fps
        S = max(1, s.substeps)
        dt = dtf / S
        I = np.eye(4).ravel()
        start = self.f0 - s.preroll
        total = self.f1 - start + 1
        scene.frame_set(start)
        now = self._mats()
        for f in range(start, self.f1 + 1):
            prev = now
            if f != start:
                scene.frame_set(f)
                now = self._mats()
            scene_wind = wind.sample(scene, exclude={fo.object.name for fo in self.forces if fo.object is not None})
            dg = bpy.context.evaluated_depsgraph_get()
            caches = [emit.SourceCache(src, dg) if (src.frame_start <= f <= src.frame_end or
                                                     (src.burst_count and src.burst_frame == f)) else None
                      for src in self.sources]
            lerp = lambda name, a: (prev[name] + (now[name] - prev[name]) * a) if name in now else I
            for k in range(S):
                a0, a1 = k / S, (k + 1) / S
                time_s = (f - start + a1) * dtf
                for si, src in enumerate(self.sources):
                    cache = caches[si]
                    if cache is None:
                        continue
                    name = src.object.name if src.object is not None else ""
                    M1, M0 = lerp(name, a1), lerp(name, a0)
                    cnt = 0
                    if src.frame_start <= f <= src.frame_end:
                        self.acc[si] += src.rate * dt
                        cnt = int(self.acc[si])
                        self.acc[si] -= cnt
                    if src.burst_count and src.burst_frame == f and k == 0:
                        cnt += src.burst_count
                    span = max(1e-6, src.frame_end - src.frame_start)
                    progress = min(1.0, max(0.0, (f - 1 + a1 - src.frame_start + 1) / span))
                    room = s.max_particles - ps.n
                    if cnt > 0 and room > 0:
                        emit.emit(ps, cache, min(cnt, room), M1, M0, dt, progress, rng, frac_dt=dt,
                                  frame=f - 1 + a1)
                forces, inter = [], None
                for fo in self.forces:
                    if fo.type == "INTERACT":
                        inter = sim.Interact(fo.radius or 0.2, fo.separation, fo.alignment, fo.cohesion)
                        continue
                    M = lerp(fo.object.name, a1) if fo.object is not None else None
                    forces.append(sim.Force(fo.type, _force_k(fo, M), GEN[fo.generations]))
                if scene_wind is not None:
                    # Wind objects: air at that velocity, 1/s coupling (light particles follow it within ~1 s)
                    forces.append(sim.Force("WIND", [*scene_wind[0], 1.0, scene_wind[1], 0.5, 0.3], None))
                for c in self.colliders:
                    c.M = np.ascontiguousarray(lerp(c.ob.name, a1))
                    c.Mprev = np.ascontiguousarray(lerp(c.ob.name, a0))
                    c.Minv = np.ascontiguousarray(np.linalg.inv(c.M.reshape(4, 4)).ravel())
                sim.step(ps, dt, time_s, f * S + k, forces, self.colliders, self.ground, self.death, rng, inter)
                if ps.n > s.max_particles:
                    ps.keep(np.arange(ps.n) < s.max_particles)
            self.peak = max(self.peak, ps.n)
            self.steps_done = getattr(self, "steps_done", 0) + 1
            if f >= self.f0:
                self._write(f)
                self.frames_done += 1
            yield f, total

    def _write(self, f):
        ps = self.ps
        n = ps.n
        np.savez(os.path.join(self.folder, f"p_{f:04d}.npz"),
                 P=ps["P"], V=ps["V"].astype(np.float16), A=(ps["age"] / np.maximum(ps["life"], 1e-6)).astype(np.float16),
                 T=ps["age"].astype(np.float16), S=ps["size"].astype(np.float16),
                 C=(np.clip(ps["col"], 0, 1) * 255).astype(np.uint8), I=ps["id"], G=ps["gen"])

    def finish(self, cancelled=False):
        try:
            return self._finish(cancelled)
        finally:
            release(self)

    def _finish(self, cancelled=False):
        s, scene = self.s, self.scene
        el = time.time() - self.t0
        nf = self.frames_done
        if nf:
            build_output(scene, self.folder)
        s.cache_dir = self.folder
        s.last_stats = (f"{'Stopped' if cancelled else 'Baked'} {nf} frames in {el:.1f}s ({el / max(1, nf):.2f}s/f)"
                        f" · peak {self.peak:,} particles")
        last = self.f0 + nf - 1
        scene.frame_set(self.ctx_frame if self.f0 <= self.ctx_frame <= last else self.f0)
        return s.last_stats


def simulate(context, progress=None):
    b = Bake(context)
    try:
        for _f, total in b.run():
            if progress:
                progress(b.frames_done, total)
    except BaseException:
        release(b)
        raise
    return b.finish()


# --------------------------------------------------------------------------- materials

def _attr(nt, name, instancer, loc):
    a = nt.nodes.new("ShaderNodeAttribute")
    a.attribute_name = name
    a.attribute_type = "INSTANCER" if instancer else "GEOMETRY"
    a.location = loc
    return a


def _math(nt, op, a, b=None, loc=(0, 0)):
    m = nt.nodes.new("ShaderNodeMath")
    m.operation = op
    m.location = loc
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            m.inputs[i].default_value = v
        else:
            nt.links.new(v, m.inputs[i])
    return m.outputs[0]


def particle_material(look, instancer, glow):
    name = f"AP_{look.title()}{'_I' if instancer else ''}"
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    col = _attr(nt, "Col", instancer, (-700, 200))
    age = _attr(nt, "age", instancer, (-700, -100))
    inv = _math(nt, "SUBTRACT", 1.0, age.outputs["Fac"], (-500, -100))
    if look in ("GLOW", "SPARK"):
        em = nt.nodes.new("ShaderNodeEmission")
        em.location = (300, 0)
        fade = _math(nt, "POWER", inv, 1.5, (-300, -100))
        strength = _math(nt, "MULTIPLY", fade, glow, (-100, -100))
        if look == "SPARK":
            # fresh sparks overlap densely at the source; ramp them in so the emitter doesn't clip to white
            ramp = _math(nt, "MULTIPLY_ADD", age.outputs["Fac"], 25.0, (-300, -300))
            ramp.node.inputs[2].default_value = 0.15
            ramp.node.use_clamp = True
            strength = _math(nt, "MULTIPLY", strength, ramp, (0, -200))
        nt.links.new(strength, em.inputs["Strength"])
        if look == "SPARK":
            bb = nt.nodes.new("ShaderNodeBlackbody")
            bb.location = (0, 150)
            t = _math(nt, "MULTIPLY_ADD", _math(nt, "POWER", inv, 2.0, (-300, 150)), 2400.0, (-100, 150))
            t.node.inputs[2].default_value = 1000.0
            nt.links.new(t, bb.inputs["Temperature"])
            nt.links.new(bb.outputs[0], em.inputs["Color"])
        else:
            nt.links.new(col.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        m.diffuse_color = (1.0, 0.6, 0.2, 1.0)
        return m
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    b.location = (200, 0)
    if look == "SOLID":
        nt.links.new(col.outputs["Color"], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 0.4
    elif look == "SNOW":
        b.inputs["Base Color"].default_value = (0.95, 0.97, 1.0, 1.0)
        b.inputs["Roughness"].default_value = 0.6
        if "Subsurface Weight" in b.inputs:
            b.inputs["Subsurface Weight"].default_value = 0.4
    elif look == "DUST":
        nt.links.new(col.outputs["Color"], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 1.0
    elif look == "CONFETTI":
        nt.links.new(col.outputs["Color"], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 0.3
        b.inputs["Metallic"].default_value = 0.5
    elif look == "WATER":
        b.inputs["Base Color"].default_value = (0.7, 0.82, 0.95, 1.0)
        b.inputs["Roughness"].default_value = 0.05
        b.inputs["IOR"].default_value = 1.333
        b.inputs["Specular IOR Level"].default_value = 1.0
        t = b.inputs.get("Transmission Weight")
        if t is not None:
            t.default_value = 0.5
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    m.diffuse_color = (0.8, 0.8, 0.8, 1.0)
    return m


# --------------------------------------------------------------------------- geometry nodes

def _tree(s, mat_):
    ng = bpy.data.node_groups.new("AP_Render", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gin = N.new("NodeGroupInput")
    gout = N.new("NodeGroupOutput")
    gout.location = (1400, 0)

    def named(name, dtype, loc):
        n = N.new("GeometryNodeInputNamedAttribute")
        n.data_type = dtype
        n.inputs["Name"].default_value = name
        n.location = loc
        return n.outputs["Attribute"]

    def vmath(op, a, b=None, loc=(0, 0)):
        n = N.new("ShaderNodeVectorMath")
        n.operation = op
        n.location = loc
        L.new(a, n.inputs[0])
        if b is not None:
            if isinstance(b, (int, float)):
                n.inputs[3].default_value = b  # Scale input
            elif isinstance(b, tuple):
                n.inputs[1].default_value = b
            else:
                L.new(b, n.inputs[1])
        return n.outputs["Value"] if op in ("LENGTH", "DOT_PRODUCT", "DISTANCE") else n.outputs["Vector"]

    def fmath(op, a, b, loc=(0, 0)):
        n = N.new("ShaderNodeMath")
        n.operation = op
        n.location = loc
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    size = fmath("MULTIPLY", named("size", "FLOAT", (-600, -300)), s.size_mult, (-400, -300))
    m2p = N.new("GeometryNodeMeshToPoints")
    m2p.location = (0, 0)
    L.new(gin.outputs[0], m2p.inputs["Mesh"])
    L.new(fmath("MULTIPLY", size, 0.5, (-200, -300)), m2p.inputs["Radius"])
    last = m2p.outputs["Points"]
    if s.shape != "POINTS":
        iop = N.new("GeometryNodeInstanceOnPoints")
        iop.location = (700, 0)
        L.new(last, iop.inputs["Points"])
        vel = named("velocity", "FLOAT_VECTOR", (-600, -600))
        if s.shape == "STREAK":
            cyl = N.new("GeometryNodeMeshCylinder")
            cyl.inputs["Vertices"].default_value = 6
            cyl.inputs["Radius"].default_value = 0.5
            cyl.inputs["Depth"].default_value = 1.0
            cyl.location = (300, 300)
            L.new(cyl.outputs["Mesh"], iop.inputs["Instance"])
            speed = vmath("LENGTH", vel, None, (-300, -600))
            length = fmath("MAXIMUM", fmath("MULTIPLY", speed, s.streak_length, (-100, -600)), size, (100, -600))
            comb = N.new("ShaderNodeCombineXYZ")
            comb.location = (300, -400)
            L.new(size, comb.inputs[0])
            L.new(size, comb.inputs[1])
            L.new(length, comb.inputs[2])
            L.new(comb.outputs[0], iop.inputs["Scale"])
            al = N.new("FunctionNodeAlignRotationToVector")
            al.axis = "Z"
            al.location = (300, -650)
            L.new(vel, al.inputs["Vector"])
            L.new(al.outputs["Rotation"], iop.inputs["Rotation"])
        else:
            if s.shape == "CARD":
                grid = N.new("GeometryNodeMeshGrid")
                grid.inputs["Size X"].default_value = 1.0
                grid.inputs["Size Y"].default_value = 0.6
                grid.location = (300, 300)
                L.new(grid.outputs["Mesh"], iop.inputs["Instance"])
            else:
                info = N.new("GeometryNodeObjectInfo")
                info.inputs["As Instance"].default_value = True
                info.inputs["Object"].default_value = s.instance_object
                info.location = (300, 300)
                L.new(info.outputs["Geometry"], iop.inputs["Instance"])
            L.new(size, iop.inputs["Scale"])
            if s.shape == "INSTANCE" and s.align_velocity:
                al = N.new("FunctionNodeAlignRotationToVector")
                al.axis = "Y"
                al.location = (300, -650)
                L.new(vel, al.inputs["Vector"])
                L.new(al.outputs["Rotation"], iop.inputs["Rotation"])
            else:
                rnd = N.new("FunctionNodeRandomValue")
                rnd.data_type = "FLOAT_VECTOR"
                rnd.location = (-300, -800)
                rv = next(o for o in rnd.outputs if o.type == "VECTOR" and o.enabled)
                tt = named("t", "FLOAT", (-300, -1000))
                # euler = rnd * 2pi + t * spin * (rnd - 0.5) * 2
                ang = vmath("SCALE", rv, 2 * math.pi, (-100, -750))
                centered = vmath("SUBTRACT", rv, (0.5, 0.5, 0.5), (-100, -1100))
                sc = N.new("ShaderNodeVectorMath")
                sc.operation = "SCALE"
                sc.location = (300, -1000)
                L.new(centered, sc.inputs[0])
                L.new(fmath("MULTIPLY", tt, 2.0 * s.spin, (100, -1250)), sc.inputs[3])
                eul = vmath("ADD", ang, sc.outputs["Vector"], (500, -850))
                e2r = N.new("FunctionNodeEulerToRotation")
                e2r.location = (650, -850)
                L.new(eul, e2r.inputs[0])
                L.new(e2r.outputs[0], iop.inputs["Rotation"])
        last = iop.outputs["Instances"]
    setm = N.new("GeometryNodeSetMaterial")
    setm.location = (1150, 0)
    setm.inputs["Material"].default_value = mat_
    L.new(last, setm.inputs["Geometry"])
    L.new(setm.outputs["Geometry"], gout.inputs[0])
    return ng


def refresh_look(scene):
    ob = bpy.data.objects.get(OUT)
    if ob is None:
        return
    s = scene.aether_particles
    mod = next((m for m in ob.modifiers if m.type == "NODES"), None)
    if mod is None:
        mod = ob.modifiers.new("Aether Particles", "NODES")
    old = mod.node_group
    mod.node_group = _tree(s, particle_material(s.look, s.shape != "POINTS", s.glow))
    if old is not None and old.users == 0:
        bpy.data.node_groups.remove(old)


def build_output(scene, folder):
    s = scene.aether_particles
    c = bpy.data.collections.get(COLL) or bpy.data.collections.new(COLL)
    if c.name not in scene.collection.children:
        scene.collection.children.link(c)
    _remove()
    me = bpy.data.meshes.new(OUT)
    ob = bpy.data.objects.new(OUT, me)
    c.objects.link(ob)
    ob["ap_dir"] = folder
    refresh_look(scene)
    update(scene)


def _remove():
    ob = bpy.data.objects.get(OUT)
    if ob is not None:
        me = ob.data
        for m in ob.modifiers:
            if m.type == "NODES" and m.node_group and m.node_group.users <= 1:
                ng = m.node_group
                m.node_group = None
                bpy.data.node_groups.remove(ng)
        bpy.data.objects.remove(ob, do_unlink=True)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)


# --------------------------------------------------------------------------- playback

def _abs(p):
    return bpy.path.abspath(p) if p.startswith("//") else p


def update(scene):
    for ob in scene.objects:
        d = ob.get("ap_dir")
        if not d or ob.type != "MESH":
            continue
        folder = _abs(d)
        path = os.path.join(folder, f"p_{scene.frame_current:04d}.npz")
        me = ob.data
        if not os.path.isfile(path):
            files = sorted(glob.glob(os.path.join(folder, "p_*.npz")))
            if files and scene.frame_current > int(os.path.basename(files[-1])[2:6]):
                path = files[-1]
            else:
                me.clear_geometry()
                me.update()
                continue
        try:
            z = np.load(path)
        except Exception:
            continue
        P = z["P"]
        n = len(P)
        me.clear_geometry()
        if n:
            me.vertices.add(n)
            me.vertices.foreach_set("co", P.ravel())
            cols = np.ones((n, 4), np.float32)
            cols[:, :3] = z["C"].astype(np.float32) / 255.0
            for name, typ, data in (("velocity", "FLOAT_VECTOR", z["V"].astype(np.float32)),
                                    ("age", "FLOAT", z["A"].astype(np.float32)),
                                    ("t", "FLOAT", z["T"].astype(np.float32)),
                                    ("size", "FLOAT", z["S"].astype(np.float32)),
                                    ("Col", "FLOAT_COLOR", cols),
                                    ("id", "INT", z["I"].astype(np.int32)),
                                    ("gen", "INT", z["G"].astype(np.int32))):
                a = me.attributes.get(name) or me.attributes.new(name, typ, "POINT")
                key = {"FLOAT_VECTOR": "vector", "FLOAT_COLOR": "color"}.get(typ, "value")
                a.data.foreach_set(key, np.ascontiguousarray(data).ravel())
        me.update()


@persistent
def frame_handler(scene, *_):
    try:
        update(scene)
    except Exception as e:
        print("[Aether Particles]", e)


def clear(scene):
    if _active is not None:
        raise RuntimeError(BUSY)
    s = scene.aether_particles
    ob = bpy.data.objects.get(OUT)
    folder = _abs(ob["ap_dir"]) if ob is not None and ob.get("ap_dir") else None
    _remove()
    c = bpy.data.collections.get(COLL)
    if c is not None and not c.all_objects:
        bpy.data.collections.remove(c)
    if folder and os.path.abspath(folder).startswith(os.path.abspath(cache_root())) and os.path.isdir(folder):
        shutil.rmtree(folder, ignore_errors=True)
    s.last_stats = ""
    s.cache_dir = ""
