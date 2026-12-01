"""Bake: Blender scene -> Cloth solver -> per-frame npz cache -> torn mesh playback."""

import os
import tempfile
import time

import bpy
import numpy as np
from bpy.app.handlers import persistent

from . import anim, fieldmask, materials, sdf, solver, wind

COLL = "Aether Cloth Output"
PREFIX = "AC_"


def cache_root():
    if bpy.data.filepath:
        base = os.path.splitext(bpy.path.abspath(bpy.data.filepath))[0] + "_aether_cache"
        return os.path.join(base, "cloth")
    return os.path.join(tempfile.gettempdir(), "aether_cloth")


def mat(m):
    return np.ascontiguousarray(np.array([list(r) for r in m], np.float64))


def _weights(ob, me, name):
    w = np.zeros(len(me.vertices), np.float32)
    g = ob.vertex_groups.get(name) if name else None
    if g is None:
        return w
    gi = g.index
    for v in me.vertices:
        for e in v.groups:
            if e.group == gi:
                w[v.index] = e.weight
    return w


def field_hold(m, f):
    """Which of a field mover's vertices are held at frame f: Pin follows the field, Activate holds
    until the field has reached (and never re-holds)."""
    activate, thr, layer = m["field"]
    w = fieldmask.weights(m["ob"], f, len(m["idx"]), layer=layer)
    if w is None:
        return np.zeros(len(m["idx"]), bool) if not activate else ~m["reached"]
    if activate:
        m["reached"] |= w > thr
        return ~m["reached"]
    return w > thr


def _fabric_piece(c):
    return solver.Piece(density=c.density, stretch=c.stretch, bend=c.bend, compress=c.compress, friction=c.friction,
                        tear=c.use_tear, tear_strain=c.tear_strain, tear_var=c.tear_var,
                        self_collide=c.self_collision)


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
        s = self.s = scene.aether_cloth
        self.ctx_frame = scene.frame_current
        self.f0, self.f1 = s.frame_start, max(s.frame_start + 1, s.frame_end)
        cl = [c for c in s.cloths if c.enabled and c.object is not None and c.object.type == "MESH"]
        if not cl:
            raise RuntimeError("Add a Cloth object (select a mesh and press + in Cloth)")
        clear(scene)
        scene.frame_set(self.f0)
        dg = context.evaluated_depsgraph_get()
        X, T, P, UV, MI, SM, WK = [], [], [], [], [], [], []
        self.items = []
        self.field_tears = []
        off = 0
        pin_owner = []
        field_holds = []
        for pi, c in enumerate(cl):
            ob = c.object
            ev = ob.evaluated_get(dg)
            me = ev.to_mesh()
            me.calc_loop_triangles()
            co = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            M = mat(ob.matrix_world)
            co = co @ M[:3, :3].T + M[:3, 3]
            nt = len(me.loop_triangles)
            tri = np.empty(nt * 3, np.int32)
            me.loop_triangles.foreach_get("vertices", tri)
            loops = np.empty(nt * 3, np.int32)
            me.loop_triangles.foreach_get("loops", loops)
            uv = np.zeros((nt * 3, 2), np.float32)
            if me.uv_layers.active is not None:
                u = np.empty(len(me.loops) * 2, np.float32)
                me.uv_layers.active.data.foreach_get("uv", u)
                uv = u.reshape(-1, 2)[loops]
            mi = np.empty(nt, np.int32)
            me.loop_triangles.foreach_get("material_index", mi)
            sm = np.empty(nt, bool)
            me.loop_triangles.foreach_get("use_smooth", sm)
            pin = _weights(ob, me, c.pin_group) > 0.5
            fl = c.field_layer
            if c.field_mode in ("PIN", "BOTH", "ACTIVATE") and \
                    fieldmask.weights(ob, self.f0, len(me.vertices), layer=fl) is not None:
                field_holds.append((ob, np.arange(len(co)) + off, c.field_mode == "ACTIVATE", c.field_threshold, fl))
            if c.field_mode in ("TEAR", "BOTH") and \
                    fieldmask.weights(ob, self.f0, len(me.vertices), layer=fl) is not None:
                self.field_tears.append((ob, off, len(me.vertices), c.field_threshold, fl))
            weak = _weights(ob, me, c.weak_group)
            groups = {g.name: _weights(ob, me, g.name) for g in ob.vertex_groups}
            ev.to_mesh_clear()
            X.append(co)
            T.append(tri.reshape(-1, 3) + off)
            P.append(np.full(nt, pi, np.int32))
            UV.append(uv.reshape(-1, 3, 2))
            MI.append(mi)
            SM.append(sm)
            WK.append(weak)
            pin_owner.append((ob, np.nonzero(pin)[0] + off))
            self.items.append(dict(cloth=c, ob=ob, off=off, nv=len(co), groups=groups))
            off += len(co)
        X = np.concatenate(X)
        self.cloth = solver.Cloth(X, np.concatenate(T), np.concatenate(P), [_fabric_piece(c) for c in cl],
                                  weak=np.concatenate(WK))
        self.static = dict(tri_piece=np.concatenate(P), uv=np.concatenate(UV), mat=np.concatenate(MI),
                           smooth=np.concatenate(SM), names=np.array([c.object.name for c in cl]))
        # follows: whole cloths pulled toward their animated (deforming) shape by a per-iteration spring
        self.follows = []
        for it in self.items:
            c, ob = it["cloth"], it["ob"]
            if c.inherit_motion and anim.is_animated(ob):
                sl = slice(it["off"], it["off"] + it["nv"])
                self.cloth.v[sl] = anim.start_velocity(scene, ob, self.cloth.x[sl], self.f0)
            if c.follow_anim > 0:
                f = c.follow_anim
                k = 1.0 if f >= 1.0 else 1.0 - (1.0 - f) ** (1.0 / max(1, s.substeps * s.iterations))
                self.follows.append(dict(ob=ob, off=it["off"], nv=it["nv"], k=k, release=c.follow_release,
                                         M0inv=np.linalg.inv(mat(ob.matrix_world))))
        # movers: kinematic vertex sets that follow an object's motion since the start frame
        self.movers = []
        for ob, idx in pin_owner:
            if len(idx):
                self.movers.append(dict(ob=ob, idx=idx, release=0, M0inv=np.linalg.inv(mat(ob.matrix_world))))
        # field holds: the field decides every frame which of these vertices are held (Pin) or not yet free
        for ob, idx, activate, thr, fl in field_holds:
            self.movers.append(dict(ob=ob, idx=idx, release=0, M0inv=np.linalg.inv(mat(ob.matrix_world)),
                                    field=(activate, thr, fl), reached=np.zeros(len(idx), bool)))
        for h in s.handles:
            if not (h.enabled and h.cloth is not None and h.object is not None):
                continue
            it = next((i for i in self.items if i["ob"] == h.cloth), None)
            if it is None or h.group not in it["groups"]:
                continue
            idx = np.nonzero(it["groups"][h.group] > 0.5)[0] + it["off"]
            if len(idx):
                self.movers.append(dict(ob=h.object, idx=idx, release=h.release,
                                        M0inv=np.linalg.inv(mat(h.object.matrix_world))))
        self.colliders = []
        cloth_obs = {i["ob"] for i in self.items}
        for c in s.colliders:
            if not (c.enabled and c.object is not None and c.object.type == "MESH") or c.object in cloth_obs:
                continue
            g = sdf.mesh_sdf(c.object, dg)
            if g is None:
                continue
            col = solver.Collider(g, c.mode, c.friction, c.thickness, c.object.name)
            col.ob = c.object
            self.colliders.append(col)
        e = self.cloth.E
        mean_edge = float(np.mean(self.cloth.L0)) if len(e) else 0.02
        self.self_radius = s.self_distance or 0.4 * mean_edge
        self.folder = os.path.join(cache_root(), time.strftime("bake_%Y%m%d_%H%M%S"))
        os.makedirs(self.folder, exist_ok=True)
        np.savez(os.path.join(self.folder, "static.npz"), **self.static)
        self.t0 = time.time()
        self.frames_done = 0
        self.steps_done = 0
        self.written_topo = -1

    def _mover_D(self):
        return [mat(m["ob"].matrix_world) @ m["M0inv"] for m in self.movers]

    def _follow_P(self):
        """World target of every followed cloth vertex at the current frame (deforming mesh when it keeps
        its vertex count, else the start shape carried by the object transform)."""
        out = []
        dg = bpy.context.evaluated_depsgraph_get()
        for fl in self.follows:
            ob = fl["ob"]
            M = mat(ob.matrix_world)
            ev = ob.evaluated_get(dg)
            me = ev.to_mesh()
            n = len(me.vertices)
            co = np.empty(n * 3, np.float32)
            me.vertices.foreach_get("co", co)
            ev.to_mesh_clear()
            if n == fl["nv"]:
                out.append((co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]).astype(np.float32))
            else:
                D = M @ fl["M0inv"]
                X0 = self.cloth.X0[fl["off"]:fl["off"] + fl["nv"]]
                out.append((X0 @ D[:3, :3].T + D[:3, 3]).astype(np.float32))
        return out

    def _col_M(self):
        return [mat(c.ob.matrix_world) for c in self.colliders]

    def _wind(self):
        s = self.s
        scene_wind = wind.sample(self.scene, exclude={s.wind_object.name} if s.use_wind and s.wind_object else ())
        if not s.use_wind and scene_wind is None:
            if s.air_drag <= 0 and s.air_lift <= 0:
                return None
            return dict(vel=(0.0, 0.0, 0.0), drag=s.air_drag, lift=s.air_lift, gust=0.0, freq=0.0)
        d, gust = np.zeros(3), 0.0
        if s.use_wind:
            d = np.array(s.wind_object.matrix_world.col[2][:3]) if s.wind_object is not None else \
                np.array(s.wind_vector, np.float64)
            d = d / (np.linalg.norm(d) + 1e-12) * s.wind_speed
            gust = s.gust
        if scene_wind is not None:
            d, gust = d + scene_wind[0], max(gust, scene_wind[1])
        return dict(vel=d, drag=s.air_drag, lift=s.air_lift, gust=gust, freq=s.gust_freq)

    def _write(self, f):
        c = self.cloth
        if c.topo != self.written_topo:
            np.save(os.path.join(self.folder, f"t_{c.topo:05d}.npy"), c.tris)
            self.written_topo = c.topo
        np.savez(os.path.join(self.folder, f"c_{f:04d}.npz"), X=c.x, topo=np.int32(c.topo))

    def run(self):
        scene, s, c = self.scene, self.s, self.cloth
        fps = scene.render.fps / scene.render.fps_base
        S = max(1, s.substeps)
        dt = 1.0 / fps / S
        total = self.f1 - self.f0 + 1
        ground = (s.ground_height, s.ground_friction) if s.use_ground else None
        g = tuple(s.gravity)
        Dn, Cn, Fn = self._mover_D(), self._col_M(), self._follow_P()
        anchor = c.X0.copy()
        self._write(self.f0)
        self.frames_done = 1
        self.steps_done = 1
        yield self.f0, total
        for f in range(self.f0 + 1, self.f1 + 1):
            Dp, Cp, Fp = Dn, Cn, Fn
            scene.frame_set(f)
            Dn, Cn, Fn = self._mover_D(), self._col_M(), self._follow_P()
            fol = [i for i, fl in enumerate(self.follows) if not fl["release"] or f < fl["release"]]
            wind = self._wind()
            kin = np.zeros(len(c.X0), bool)
            active = [mi for mi, m in enumerate(self.movers) if not m["release"] or f < m["release"]]
            owner = np.full(len(c.X0), -1, np.int64)
            for mi in active:
                m = self.movers[mi]
                idx = m["idx"]
                if "field" in m:
                    h = field_hold(m, f)
                    new = h & ~m.get("held", h)
                    m["held"] = h
                    if new.any():
                        # caught by the field: held where it is now, not snapped back to its start place
                        p = np.nonzero(np.isin(c.orig, idx[new]))[0]
                        Di = np.linalg.inv(Dp[mi])
                        anchor[c.orig[p]] = c.x[p] @ Di[:3, :3].T + Di[:3, 3]
                    idx = idx[h]
                kin[idx] = True
                owner[idx] = mi
            c.set_kinematic(kin)
            if self.field_tears:
                cut = np.zeros(len(c.X0), bool)
                for ob, off, nv, thr, fl in self.field_tears:
                    fw = fieldmask.weights(ob, f, nv, layer=fl)
                    if fw is not None:
                        cut[off:off + nv] = fw > thr
                c.set_field_cut(cut)
            for k in range(S):
                a0, a1 = k / S, (k + 1) / S
                for ci, col in enumerate(self.colliders):
                    M1 = Cp[ci] + (Cn[ci] - Cp[ci]) * a1
                    M0 = Cp[ci] + (Cn[ci] - Cp[ci]) * a0
                    col.M = np.ascontiguousarray(M1.ravel())
                    col.Mprev = np.ascontiguousarray(M0.ravel())
                    col.Minv = np.ascontiguousarray(np.linalg.inv(M1).ravel())
                targets = None
                if active:
                    kin_p = kin[c.orig]
                    idx = np.nonzero(kin_p)[0]
                    pos = np.empty((len(idx), 3), np.float32)
                    ow = owner[c.orig[idx]]
                    for mi in np.unique(ow):
                        D = Dp[mi] + (Dn[mi] - Dp[mi]) * a1
                        sel = ow == mi
                        X0 = anchor[c.orig[idx[sel]]]
                        pos[sel] = X0 @ D[:3, :3].T + D[:3, 3]
                    targets = (idx, pos)
                soft = None
                if fol:
                    n0 = len(c.X0)
                    tgt = np.zeros((n0, 3), np.float32)
                    kk = np.zeros(n0, np.float32)
                    for i in fol:
                        fl = self.follows[i]
                        sl = slice(fl["off"], fl["off"] + fl["nv"])
                        tgt[sl] = Fp[i] + (Fn[i] - Fp[i]) * a1
                        kk[sl] = fl["k"]
                    kk[kin] = 0.0
                    si = np.nonzero(kk[c.orig] > 0)[0]
                    o = c.orig[si]
                    soft = (si, tgt[o], kk[o][:, None])
                t = (f - self.f0 + a1) * dt * S
                c.step(dt, g, s.damping, s.iterations, self.colliders, ground, wind, targets=targets,
                       thickness=s.thickness, self_radius=self.self_radius, max_tears=s.max_tears, time=t,
                       soft=soft)
            self._write(f)
            self.frames_done += 1
            self.steps_done += 1
            yield f, total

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
            build_outputs(scene, self.folder)
        s.cache_dir = self.folder
        torn = f" · {self.cloth.torn_edges:,} edges torn" if self.cloth.torn_edges else ""
        s.last_stats = (f"{'Stopped' if cancelled else 'Baked'} {nf} frames in {el:.1f}s ({el / max(1, nf):.2f}s/f)"
                        f" · {self.cloth.n:,} verts{torn}")
        last = self.f0 + nf - 1
        scene.frame_set(self.ctx_frame if self.f0 <= self.ctx_frame <= last else self.f0)
        return s.last_stats


def simulate(context):
    b = Bake(context)
    try:
        for _ in b.run():
            pass
    except BaseException:
        release(b)
        raise
    return b.finish()


# --------------------------------------------------------------------------- output

def _abs(p):
    return bpy.path.abspath(p) if p.startswith("//") else p


def smooth_ok(me, max_faces=40_000, max_valence=16):
    """Subdivision only for coarse meshes: on dense imports, and where many edges meet (UV-sphere poles),
    a Subdivision Surface takes seconds and gigabytes on every frame change. Dense meshes look smooth anyway."""
    if len(me.polygons) > max_faces:
        return False
    ev = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", ev)
    return not len(ev) or int(np.bincount(ev).max()) <= max_valence


def refresh_modifiers(scene):
    s = scene.aether_cloth
    for c in s.cloths:
        if c.object is None:
            continue
        out = bpy.data.objects.get(PREFIX + c.object.name)
        if out is None:
            continue
        sol = out.modifiers.get("Thickness")
        if c.thickness > 0:
            sol = sol or out.modifiers.new("Thickness", "SOLIDIFY")
            sol.thickness, sol.offset = c.thickness, 0.0
        elif sol is not None:
            out.modifiers.remove(sol)
        sub = out.modifiers.get("Smooth")
        if c.smooth and smooth_ok(out.data):
            sub = sub or out.modifiers.new("Smooth", "SUBSURF")
            sub.levels, sub.render_levels = 1, 2
        elif sub is not None:
            out.modifiers.remove(sub)
        if sub is not None and sol is not None and list(out.modifiers).index(sub) > list(out.modifiers).index(sol):
            out.modifiers.move(list(out.modifiers).index(sub), 0)


def build_outputs(scene, folder):
    s = scene.aether_cloth
    coll = bpy.data.collections.get(COLL) or bpy.data.collections.new(COLL)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    st = np.load(os.path.join(folder, "static.npz"))
    for pi, name in enumerate(st["names"].tolist()):
        src = bpy.data.objects.get(name)
        out_name = PREFIX + name
        old = bpy.data.objects.get(out_name)
        if old is not None:
            me_old = old.data
            bpy.data.objects.remove(old, do_unlink=True)
            if me_old.users == 0:
                bpy.data.meshes.remove(me_old)
        me = bpy.data.meshes.new(out_name)
        ob = bpy.data.objects.new(out_name, me)
        coll.objects.link(ob)
        c = next((x for x in s.cloths if x.object == src), None)
        if src is not None and len(src.data.materials):
            for m in src.data.materials:
                me.materials.append(m)
        else:
            me.materials.append(materials.fabric_material(c.fabric if c else "COTTON"))
        ob["ac_dir"] = folder
        ob["ac_piece"] = pi
        ob["ac_topo"] = -1
        if src is not None:
            src.hide_viewport = src.hide_render = True
            src["ac_hidden"] = True
    update(scene)
    refresh_modifiers(scene)


_mem = {}


def _load_frame(folder, f):
    key = (folder, f)
    if key in _mem:
        return _mem[key]
    p = os.path.join(folder, f"c_{f:04d}.npz")
    if not os.path.isfile(p):
        return None
    z = np.load(p)
    data = (z["X"], int(z["topo"]))
    if len(_mem) > 8:
        _mem.clear()
    _mem[key] = data
    return data


_topo = {}


def _topology(folder, topo, piece, static):
    key = (folder, topo, piece)
    if key in _topo:
        return _topo[key]
    tris = np.load(os.path.join(folder, f"t_{topo:05d}.npy"))
    sel = static["tri_piece"] == piece
    t = tris[sel]
    used, local = np.unique(t, return_inverse=True)
    res = (used, local.reshape(-1, 3).astype(np.int32), sel)
    if len(_topo) > 32:
        _topo.clear()
    _topo[key] = res
    return res


_static = {}


def _static_of(folder):
    if folder not in _static:
        z = np.load(os.path.join(folder, "static.npz"))
        _static[folder] = {k: z[k] for k in z.files}
    return _static[folder]


def _rebuild_mesh(me, nv, local, uv, mi, sm):
    me.clear_geometry()
    nt = len(local)
    me.vertices.add(nv)
    me.loops.add(nt * 3)
    me.polygons.add(nt)
    me.loops.foreach_set("vertex_index", local.ravel())
    me.polygons.foreach_set("loop_start", np.arange(0, nt * 3, 3, dtype=np.int32))
    me.polygons.foreach_set("material_index", mi)
    me.polygons.foreach_set("use_smooth", sm)
    layer = me.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", uv.reshape(-1).astype(np.float32))


def update(scene):
    f = scene.frame_current
    for ob in [o for o in bpy.data.objects if o.get("ac_dir")]:
        folder = _abs(ob["ac_dir"])
        if not os.path.isdir(folder):
            continue
        fr = _load_frame(folder, f)
        if fr is None:
            fs = sorted(int(n[2:6]) for n in os.listdir(folder) if n.startswith("c_"))
            if not fs:
                continue
            fr = _load_frame(folder, fs[0] if f < fs[0] else fs[-1])
        X, topo = fr
        st = _static_of(folder)
        piece = int(ob["ac_piece"])
        used, local, sel = _topology(folder, topo, piece, st)
        me = ob.data
        if ob.get("ac_topo") != topo or len(me.vertices) != len(used):
            _rebuild_mesh(me, len(used), local, st["uv"][sel], st["mat"][sel], st["smooth"][sel])
            ob["ac_topo"] = topo
        me.vertices.foreach_set("co", X[used].ravel())
        me.update()


@persistent
def frame_handler(scene, *_):
    if scene.aether_cloth.baking:
        return
    update(scene)


def clear(scene):
    if _active is not None:
        raise RuntimeError(BUSY)
    for ob in [o for o in bpy.data.objects if o.get("ac_dir")]:
        me = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if me.users == 0:
            bpy.data.meshes.remove(me)
    for ob in bpy.data.objects:
        if ob.get("ac_hidden"):
            ob.hide_viewport = ob.hide_render = False
            del ob["ac_hidden"]
    c = bpy.data.collections.get(COLL)
    if c is not None and not c.objects:
        bpy.data.collections.remove(c)
    _mem.clear()
    _topo.clear()
    _static.clear()
