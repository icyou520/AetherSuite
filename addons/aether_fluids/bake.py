"""Blender side: roles -> FLIP solver -> VDB surface sequence + whitewater point caches."""

import concurrent.futures
import glob
import math
import os
import shutil
import tempfile
import time

import bpy
import numpy as np
from bpy.app.handlers import persistent

from . import anim, fieldmask, materials, solver, waves, wind
from .kernel import mat

COLL = "Aether Fluids Output"
LIQUID = "AFL_Liquid"
VOLUME = "AFL_LiquidVDB"
WHITE = "AFL_Whitewater"

# substep whitewater params that are not exposed (physically tuned defaults)
VORT = (2.0, 12.0)
CURV = (2.0, 12.0)


def cache_root():
    if bpy.data.filepath:
        return os.path.join(os.path.splitext(bpy.data.filepath)[0] + "_aether_cache", "fluids")
    return os.path.join(tempfile.gettempdir(), "aether_fluids")


def role_objects(scene, role):
    return [o for o in scene.objects if o.type == "MESH" and o.aether_fluid.role == role]


def domain_object(scene):
    d = role_objects(scene, "DOMAIN")
    return d[0] if d else None


def domain_bounds(ob):
    M = ob.matrix_world
    pts = np.array([(M @ __import__("mathutils").Vector(c))[:] for c in ob.bound_box])
    return pts.min(0), pts.max(0)


def grid_info(scene):
    dom = domain_object(scene)
    if dom is None:
        return None
    lo, hi = domain_bounds(dom)
    s = scene.aether_fluids
    dx = float((hi - lo).max()) / s.resolution
    dims = np.maximum(np.ceil((hi - lo) / dx - 1e-6).astype(int), 2)
    return lo, hi, dx, tuple(int(d) for d in dims)


def open_mask(s):
    bits = (s.open_nx, s.open_px, s.open_ny, s.open_py, s.open_nz, s.open_pz)
    return sum(1 << i for i, b in enumerate(bits) if b)


def _gravity(scene):
    s = scene.aether_fluids
    g = np.array(scene.gravity[:] if scene.use_gravity else (0.0, 0.0, 0.0), np.float64)
    return tuple(g * s.gravity)


def _ww_params(s, g):
    return [0.0, s.ww_emission, VORT[0], VORT[1], CURV[0], CURV[1], s.ww_energy_min, s.ww_energy_max,
            s.ww_lifetime, s.ww_buoyancy, s.ww_bubble_drag, s.ww_spray_drag, g[0], g[1], g[2],
            s.ww_trapped_air, s.ww_crest, 0.08, 0.5, s.ww_foam_decay]


# --------------------------------------------------------------------------- bake (generator, one frame per yield)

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
        s = self.s = scene.aether_fluids
        self.ctx_frame = scene.frame_current
        info = grid_info(scene)
        if info is None:
            raise RuntimeError("No fluid domain: select a box and press Domain")
        self.lo, self.hi, self.dx, dims = info
        if dims[0] * dims[1] * dims[2] > 40_000_000:
            raise RuntimeError(f"Grid {dims} is too large; lower the resolution")
        self.f0, self.f1 = s.frame_start, max(s.frame_end, s.frame_start)
        self.folder = os.path.join(cache_root(), time.strftime("bake_%Y%m%d_%H%M%S"))
        os.makedirs(self.folder, exist_ok=True)
        self.sim = solver.FluidSim(self.lo, self.hi, self.dx, open_mask(s), cap=200_000,
                                   ww_cap=s.ww_max if s.use_whitewater else 0)
        self.fluids = role_objects(scene, "FLUID") + role_objects(scene, "MELT")
        self.emitters = role_objects(scene, "EMITTER")
        self.colliders = role_objects(scene, "COLLIDER")
        if not (self.fluids or self.emitters):
            raise RuntimeError("Nothing to simulate: mark a mesh as Liquid, Meltable or Emitter")
        self.heat_on = s.use_melting
        self.heaters = [o for o in self.colliders if o.aether_fluid.heater] if self.heat_on else []
        spec = materials.LIQUIDS.get(s.liquid)
        self.nu = s.viscosity
        self.nu_solid = s.solid_viscosity
        self.Tm, self.soft = 0.5, max(0.01, s.melt_softness)
        self.freeze_T = self.Tm - self.soft + 0.02
        self.heater_field = None
        self.collider_mask = np.zeros(self.sim.cells, bool)
        dg = context.evaluated_depsgraph_get()
        scene.frame_set(self.f0)
        self.sdf = {}
        for o in self.fluids + self.emitters + self.colliders:
            sd = solver.mesh_sdf(o, dg, self.dx)
            if sd is not None:
                self.sdf[o.name] = sd
        self.field_idx = {}
        for o in self.fluids + self.emitters:
            if o.aether_fluid.use_field and o.name in self.sdf and \
                    fieldmask.has_field(o, o.aether_fluid.field_layer):
                idx, nv = solver.nearest_vertex_grid(o, dg, self.sdf[o.name])
                if idx is not None:
                    self.field_idx[o.name] = (idx, nv)
        # world velocity (m/s) of animated liquids / emitters, added to what they emit
        self.anim_vel = {}
        self.moving = [o for o in self.fluids + self.emitters
                       if o.aether_fluid.inherit_motion and o.aether_fluid.role != "MELT" and anim.is_animated(o)]
        for o in self.moving:
            c = np.array(o.matrix_world.translation, np.float64)[None]
            self.anim_vel[o.name] = tuple(float(v) for v in anim.start_velocity(scene, o, c, self.f0)[0])
        self.rng = np.random.default_rng(1)
        self.gravity = _gravity(scene)
        self.waves = {o.name: waves.WaveField(o, self.gravity, self.lo, self.hi)
                      for o in self.fluids if o.aether_fluid.role == "FLUID" and o.aether_fluid.use_waves}
        self.ww = _ww_params(s, self.gravity)
        self.t0 = time.time()
        self.frames_done = 0
        self.sub_total = 0
        self.max_particles = 0
        self._writer = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._pending = None

    def _mats(self):
        return {o.name: mat(o.matrix_world) for o in self.colliders + self.emitters}

    def _boundary(self, prev, now, a0, a1, dt):
        sim = self.sim
        sim.clear_solid()
        for o in self.colliders:
            sd = self.sdf.get(o.name)
            if sd is None:
                continue
            m0 = solver.lerp_mat(prev[o.name], now[o.name], a0)
            m1 = solver.lerp_mat(prev[o.name], now[o.name], a1)
            sim.raster(sd, solver.inv(m1), m0, dt)
        if self.heat_on:
            self.collider_mask = (sim.a["solid"] < 0).ravel()
            sim.drop_frozen(dt, self.gravity)
            sim.raster_frozen(self.freeze_T)

    def _emit(self, objs, mats, frame, field_frame=None):
        sim = self.sim
        for o in objs:
            sd = self.sdf.get(o.name)
            if sd is None:
                continue
            p = o.aether_fluid
            if o.aether_fluid.role == "EMITTER" and not (p.emit_start <= frame <= p.emit_end):
                continue
            m = mats[o.name] if o.name in mats else mat(o.matrix_world)
            n0 = sim.n
            minv = solver.inv(m)
            vel = tuple(p.velocity)
            if o.name in self.anim_vel:
                vel = tuple(a + b for a, b in zip(vel, self.anim_vel[o.name]))
            sim.emit(sd, m, minv, vel, p.temperature, lock=float(p.role == "MELT"))
            fi = self.field_idx.get(o.name)
            if fi is not None and sim.n > n0:
                w = fieldmask.weights(o, frame if field_frame is None else field_frame, nverts=fi[1],
                                      layer=p.field_layer)
                if w is not None:
                    pw = w[solver.sdf_cell_lookup(sd, fi[0], minv, sim.x[n0:sim.n])]
                    if p.role == "EMITTER":
                        keep = self.rng.random(len(pw), dtype=np.float32) < pw
                    else:
                        keep = pw > 0.5
                    sim.keep_new(n0, keep)
            wf = self.waves.get(o.name)
            if wf is not None:
                wf.seed(sim, n0, sim.n)

    def _write(self, frame):
        s, sim = self.s, self.sim
        scal = (1.0 - sim.melt(self.Tm, self.soft)) if self.heat_on and sim.n else None
        surf = sim.surface(s.surface_detail, s.particle_radius, scalar=scal)
        band = 3.0 * self.dx / max(1, s.surface_detail)
        ww = None
        if s.use_whitewater:
            n = sim.wn
            ww = (sim.wx[:n].copy(), sim.wv[:n].astype(np.float16), sim.wt[:n].copy())
        # files are written on a worker thread while the next frame simulates (the C kernel releases the GIL)
        if self._pending is not None:
            self._pending.result()
        self._pending = self._writer.submit(self._write_files, frame, surf, band, ww)

    def _write_files(self, frame, surf, band, ww):
        solver.write_vdb(os.path.join(self.folder, f"fluid_{frame:04d}.vdb"), surf, band)
        if ww is not None:
            np.savez(os.path.join(self.folder, f"ww_{frame:04d}.npz"), x=ww[0], v=ww[1], t=ww[2])

    def _flush(self):
        if self._pending is not None:
            self._pending.result()
            self._pending = None
        self._writer.shutdown(wait=True)

    def _heater_field(self, mats):
        sim = self.sim
        sim.clear_solid()
        field = np.full(sim.cells, np.nan, np.float32)
        for o in self.heaters:
            sd = self.sdf.get(o.name)
            if sd is None:
                continue
            sim.a["solid"].fill(solver.SOLID_FAR)
            m = mats[o.name]
            sim.raster(sd, solver.inv(m), m, 1.0)
            hit = (sim.a["solid"] < 0.5 * self.dx).ravel()
            field[hit] = np.fmax(field[hit], o.aether_fluid.heat_temperature)
        self.heater_field = field
        sim.clear_solid()

    def run(self):
        """Yield after each written frame: (frame, frames_total)."""
        scene, s, sim = self.scene, self.s, self.sim
        total = self.f1 - self.f0 + 1
        now = self._mats()
        if self.heaters:
            self._heater_field(now)
        self._boundary(now, now, 0.0, 1.0, 1.0 / 24)
        sim.mark()
        self._emit(self.fluids, now, self.f0)
        self._emit(self.emitters, now, self.f0)
        self._write(self.f0)
        self.frames_done = 1
        yield self.f0, total
        fps = scene.render.fps / scene.render.fps_base
        dtf = 1.0 / fps
        for f in range(self.f0 + 1, self.f1 + 1):
            prev = now
            scene.frame_set(f)
            now = self._mats()
            scene_wind = wind.sample(scene)
            for o in self.moving:
                if o.name in now and o.name in prev:
                    self.anim_vel[o.name] = tuple(float(v) for v in (now[o.name][:3, 3] - prev[o.name][:3, 3]) * fps)
            if self.heaters:
                self._heater_field(now)
            t = 0.0
            ns = solver.substeps(max(sim.max_speed(), 0.5), self.dx, dtf, s.cfl, s.min_substeps, s.max_substeps)
            dt = dtf / ns
            for k in range(ns):
                a0, a1 = k / ns, (k + 1) / ns
                self._boundary(prev, now, a0, a1, dt)
                if self.emitters:
                    em = {o: solver.lerp_mat(prev[o], now[o], a1) for o in prev if o in now}
                    sim.mark()
                    self._emit(self.emitters, em, f, field_frame=f - 1 + a1)
                cv, pf = sim.material_fields(self.nu, self.nu_solid, s.flip_ratio, self.Tm, self.soft, self.heat_on)
                sim.step(dt, self.gravity, s.flip_ratio, s.pressure_iterations, cvisc=cv, pflip=pf)
                tw = (f - self.f0 - 1) * dtf + t + dt
                for wf in self.waves.values():
                    wf.relax(sim, tw, dt)
                if s.use_whitewater:
                    self.ww[0] = dt
                    sim.whitewater(self.ww)
                if scene_wind is not None:
                    sim.blow(wind.gusty(scene_wind[0], scene_wind[1], tw), dt,
                             s.ww_spray_drag if s.use_whitewater else 0.0)
                t += dt
            if self.heat_on:
                sim.mark()
                sim.heat(dtf, s.heat_spread * 1e-4, s.air_temperature, s.air_coupling, self.collider_mask,
                         self.heater_field)
            self.sub_total += ns
            self.max_particles = max(self.max_particles, sim.n)
            self._write(f)
            self.frames_done += 1
            yield f, total

    def finish(self, cancelled=False):
        try:
            return self._finish(cancelled)
        finally:
            release(self)

    def _finish(self, cancelled=False):
        scene, s = self.scene, self.s
        self._flush()
        el = time.time() - self.t0
        nf = self.frames_done
        last = self.f0 + nf - 1
        if nf:
            build_outputs(scene, self.folder, self.f0, last)
        sub = self.sub_total / max(1, nf - 1)
        s.last_stats = (f"{'Stopped' if cancelled else 'Baked'} {nf} frames in {el:.1f}s "
                        f"({el / max(1, nf):.2f}s/f) · {self.sim.nx}×{self.sim.ny}×{self.sim.nz} · "
                        f"{self.max_particles:,} particles · {sub:.1f} substeps"
                        + (f" · {self.sim.wn:,} whitewater" if s.use_whitewater else "")
                        + (f" · {float(self.sim.melt(self.Tm, self.soft).mean()) * 100:.0f}% melted"
                           if self.heat_on and self.sim.n else ""))
        s.cache_dir = self.folder
        scene.frame_set(self.ctx_frame if self.f0 <= self.ctx_frame <= last else self.f0)
        return s.last_stats


def simulate(context, progress=None):
    b = Bake(context)
    try:
        for f, total in b.run():
            if progress:
                progress(b.frames_done, total)
    except BaseException:
        release(b)
        raise
    return b.finish()


# --------------------------------------------------------------------------- outputs

def _collection(scene):
    c = bpy.data.collections.get(COLL)
    if c is None:
        c = bpy.data.collections.new(COLL)
    if c.name not in scene.collection.children:
        scene.collection.children.link(c)
    return c


def _remove(name):
    ob = bpy.data.objects.get(name)
    if ob is not None:
        data = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if data is not None and data.users == 0:
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Volume):
                bpy.data.volumes.remove(data)


def white_material():
    m = bpy.data.materials.get("AFL_WhiteWater") or bpy.data.materials.new("AFL_WhiteWater")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (-300, 0)
    bsdf.inputs["Base Color"].default_value = (0.95, 0.97, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.45
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.3
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    m.diffuse_color = (0.95, 0.97, 1.0, 1.0)
    return m


def _liquid_tree(vol_ob, smoothing, mat_):
    ng = bpy.data.node_groups.new("AFL_LiquidSurface", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, Lk = ng.nodes, ng.links
    gout = N.new("NodeGroupOutput")
    gout.location = (1400, 0)
    N.new("NodeGroupInput").location = (-400, 0)
    info = N.new("GeometryNodeObjectInfo")
    info.inputs["Object"].default_value = vol_ob
    info.transform_space = "RELATIVE"
    gs = N.new("GeometryNodeGetNamedGrid")
    gs.data_type = "FLOAT"
    gs.inputs["Name"].default_value = "surface"
    gs.location = (200, 100)
    gv = N.new("GeometryNodeGetNamedGrid")
    gv.data_type = "VECTOR"
    gv.inputs["Name"].default_value = "velocity"
    gv.location = (200, -200)
    mean = N.new("GeometryNodeSDFGridMean")
    mean.name = "Smooth"
    mean.inputs["Width"].default_value = 1
    mean.inputs["Iterations"].default_value = smoothing
    mean.location = (400, 100)
    g2m = N.new("GeometryNodeGridToMesh")
    g2m.inputs["Threshold"].default_value = 0.0
    g2m.inputs["Adaptivity"].default_value = 0.0
    g2m.location = (600, 100)
    sample = N.new("GeometryNodeSampleGrid")
    sample.data_type = "FLOAT_VECTOR" if "FLOAT_VECTOR" in [i.identifier for i in sample.bl_rna.properties["data_type"].enum_items] else "VECTOR"
    sample.location = (600, -200)
    pos = N.new("GeometryNodeInputPosition")
    pos.location = (400, -350)
    store = N.new("GeometryNodeStoreNamedAttribute")
    store.data_type = "FLOAT_VECTOR"
    store.domain = "POINT"
    store.inputs["Name"].default_value = "velocity"
    store.location = (850, 0)
    smooth = N.new("GeometryNodeSetShadeSmooth")
    smooth.location = (1050, 0)
    setm = N.new("GeometryNodeSetMaterial")
    setm.inputs["Material"].default_value = mat_
    setm.location = (1230, 0)
    Lk.new(info.outputs["Geometry"], gs.inputs["Volume"])
    Lk.new(info.outputs["Geometry"], gv.inputs["Volume"])
    Lk.new(gs.outputs["Grid"], mean.inputs["Grid"])
    Lk.new(mean.outputs["Grid"], g2m.inputs["Grid"])
    Lk.new(gv.outputs["Grid"], sample.inputs["Grid"])
    Lk.new(pos.outputs["Position"], sample.inputs["Position"])
    Lk.new(g2m.outputs["Mesh"], store.inputs["Geometry"])
    Lk.new(sample.outputs["Value"], store.inputs["Value"])
    gsol = N.new("GeometryNodeGetNamedGrid")
    gsol.data_type = "FLOAT"
    gsol.inputs["Name"].default_value = "solid"
    gsol.location = (200, -500)
    ssol = N.new("GeometryNodeSampleGrid")
    ssol.data_type = "FLOAT"
    ssol.location = (600, -500)
    store2 = N.new("GeometryNodeStoreNamedAttribute")
    store2.data_type = "FLOAT"
    store2.domain = "POINT"
    store2.inputs["Name"].default_value = "solid"
    store2.location = (1000, -150)
    Lk.new(info.outputs["Geometry"], gsol.inputs["Volume"])
    Lk.new(gsol.outputs["Grid"], ssol.inputs["Grid"])
    Lk.new(pos.outputs["Position"], ssol.inputs["Position"])
    Lk.new(store.outputs["Geometry"], store2.inputs["Geometry"])
    Lk.new(ssol.outputs["Value"], store2.inputs["Value"])
    Lk.new(store2.outputs["Geometry"], smooth.inputs["Geometry"])
    Lk.new(smooth.outputs["Geometry"], setm.inputs["Geometry"])
    Lk.new(setm.outputs["Geometry"], gout.inputs[0])
    return ng


def _white_tree(mat_):
    ng = bpy.data.node_groups.new("AFL_WhitewaterPoints", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, Lk = ng.nodes, ng.links
    gin = N.new("NodeGroupInput")
    gout = N.new("NodeGroupOutput")
    gout.location = (700, 0)
    attr = N.new("GeometryNodeInputNamedAttribute")
    attr.data_type = "FLOAT"
    attr.inputs["Name"].default_value = "radius"
    attr.location = (0, -200)
    m2p = N.new("GeometryNodeMeshToPoints")
    m2p.location = (250, 0)
    setm = N.new("GeometryNodeSetMaterial")
    setm.inputs["Material"].default_value = mat_
    setm.location = (480, 0)
    Lk.new(gin.outputs[0], m2p.inputs["Mesh"])
    Lk.new(attr.outputs["Attribute"], m2p.inputs["Radius"])
    Lk.new(m2p.outputs["Points"], setm.inputs["Geometry"])
    Lk.new(setm.outputs["Geometry"], gout.inputs[0])
    return ng


def build_outputs(scene, folder, f0, f1):
    s = scene.aether_fluids
    coll = _collection(scene)
    for n in (LIQUID, VOLUME, WHITE):
        _remove(n)
    for ng in [g for g in bpy.data.node_groups if g.name.startswith(("AFL_LiquidSurface", "AFL_WhitewaterPoints"))]:
        if ng.users == 0:
            bpy.data.node_groups.remove(ng)

    vol = bpy.data.volumes.new(VOLUME)
    vol.filepath = os.path.join(folder, f"fluid_{f0:04d}.vdb")
    vol.is_sequence = True
    vol.frame_start = f0
    vol.frame_duration = f1 - f0 + 1
    vol.frame_offset = f0 - 1
    vol.sequence_mode = "EXTEND"
    vob = bpy.data.objects.new(VOLUME, vol)
    coll.objects.link(vob)
    vob.hide_render = True
    vob.display_type = "BOUNDS"
    vob.hide_set(True)

    me = bpy.data.meshes.new(LIQUID)
    lob = bpy.data.objects.new(LIQUID, me)
    coll.objects.link(lob)
    mod = lob.modifiers.new("Aether Liquid", "NODES")
    mod.node_group = _liquid_tree(vob, s.surface_smoothing,
                                  materials.liquid_material(s.liquid if s.liquid != "CUSTOM" else "WATER"))
    lob["afl_cache"] = folder

    if s.use_whitewater and glob.glob(os.path.join(folder, "ww_*.npz")):
        wme = bpy.data.meshes.new(WHITE)
        wob = bpy.data.objects.new(WHITE, wme)
        coll.objects.link(wob)
        wm = wob.modifiers.new("Aether Whitewater", "NODES")
        wm.node_group = _white_tree(white_material())
        wob["afl_ww_dir"] = folder
        wob["afl_ww_radius"] = [s.ww_size_spray, s.ww_size_foam, s.ww_size_bubble]
        wob["afl_ww_show"] = [int(s.ww_show_spray), int(s.ww_show_foam), int(s.ww_show_bubble)]
        update_whitewater(scene)
    for o in role_objects(scene, "FLUID") + role_objects(scene, "EMITTER") + role_objects(scene, "MELT"):
        o.hide_render = True
        o.display_type = "WIRE"


def apply_surface_settings(scene):
    ob = bpy.data.objects.get(LIQUID)
    if ob is None:
        return
    for m in ob.modifiers:
        if m.type == "NODES" and m.node_group and "Smooth" in m.node_group.nodes:
            m.node_group.nodes["Smooth"].inputs["Iterations"].default_value = scene.aether_fluids.surface_smoothing
    s = scene.aether_fluids
    w = bpy.data.objects.get(WHITE)
    if w is not None:
        w["afl_ww_radius"] = [s.ww_size_spray, s.ww_size_foam, s.ww_size_bubble]
        w["afl_ww_show"] = [int(s.ww_show_spray), int(s.ww_show_foam), int(s.ww_show_bubble)]
        update_whitewater(scene)


# --------------------------------------------------------------------------- whitewater playback

def _abs(p):
    return bpy.path.abspath(p) if p.startswith("//") else p


def update_whitewater(scene):
    for ob in scene.objects:
        d = ob.get("afl_ww_dir")
        if not d or ob.type != "MESH":
            continue
        folder = _abs(d)
        f = scene.frame_current
        path = os.path.join(folder, f"ww_{f:04d}.npz")
        if not os.path.isfile(path):
            files = sorted(glob.glob(os.path.join(folder, "ww_*.npz")))
            if not files:
                continue
            frames = [int(os.path.basename(p)[3:7]) for p in files]
            path = files[0] if f < frames[0] else (files[-1] if f > frames[-1] else None)
            if path is None:
                continue
        try:
            z = np.load(path)
            x, t, v = z["x"], z["t"], z["v"].astype(np.float32)
        except Exception:
            continue
        rad = np.array(list(ob.get("afl_ww_radius", [0.004, 0.006, 0.003])), np.float32)
        show = np.array(list(ob.get("afl_ww_show", [1, 1, 1])), bool)
        keep = show[t] if len(t) else np.zeros(0, bool)
        x, t, v = x[keep], t[keep], v[keep]
        me = ob.data
        me.clear_geometry()
        n = len(x)
        if n:
            me.vertices.add(n)
            me.vertices.foreach_set("co", x.ravel())
            for name, typ, data in (("radius", "FLOAT", rad[t] * (0.7 + 0.6 * ((np.arange(n) * 2654435761) % 1000) / 1000.0)),
                                    ("wtype", "INT", t.astype(np.int32)),
                                    ("velocity", "FLOAT_VECTOR", v.ravel())):
                a = me.attributes.get(name) or me.attributes.new(name, typ, "POINT")
                a.data.foreach_set("vector" if typ == "FLOAT_VECTOR" else "value", np.ascontiguousarray(data).ravel())
        me.update()


@persistent
def frame_handler(scene, *_):
    try:
        update_whitewater(scene)
    except Exception as e:
        print("[Aether Fluids] whitewater:", e)


# --------------------------------------------------------------------------- clear

def clear(scene, delete_files=True):
    if _active is not None:
        raise RuntimeError(BUSY)
    s = scene.aether_fluids
    folders = set()
    for n in (LIQUID, WHITE):
        ob = bpy.data.objects.get(n)
        if ob is not None:
            for key in ("afl_cache", "afl_ww_dir"):
                if ob.get(key):
                    folders.add(_abs(ob[key]))
    for n in (LIQUID, VOLUME, WHITE):
        _remove(n)
    c = bpy.data.collections.get(COLL)
    if c is not None and not c.all_objects:
        bpy.data.collections.remove(c)
    for ng in [g for g in bpy.data.node_groups if g.name.startswith(("AFL_LiquidSurface", "AFL_WhitewaterPoints"))]:
        if ng.users == 0:
            bpy.data.node_groups.remove(ng)
    if delete_files:
        root = os.path.abspath(cache_root())
        for f in folders:
            if os.path.abspath(f).startswith(root) and os.path.isdir(f):
                shutil.rmtree(f, ignore_errors=True)
    for o in role_objects(scene, "FLUID") + role_objects(scene, "EMITTER") + role_objects(scene, "MELT"):
        o.display_type = "WIRE"
    s.last_stats = ""
    s.cache_dir = ""
