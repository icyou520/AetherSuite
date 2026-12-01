"""XPBD soft-body solver (struts + tet volume) on embedded tet lattices.

Units are SI. Stiffness comes from Young's modulus E (Pa) and Poisson ratio ν:
strut compliance α = L0 / (E h²), volume compliance α = V0 / K with K = E / (3(1 − 2ν)).
Constraints are solved Jacobi-style (vectorised) with small substeps; contacts act on
embedded surface samples so the visible mesh touches what it hits.
"""

import numpy as np

from . import air, kernel, wind

RELAX = 1.6
COMPRESS_LIMIT = 0.3  # struts never shorter than this fraction of rest (foam densification)
MAX_SEPARATION = 0.5  # m/s, body-body depenetration speed cap ("max separation")


def _scatter(n, idx, vals):
    out = np.zeros((n, 3))
    for k in range(3):
        out[:, k] = np.bincount(idx, vals[:, k], minlength=n)
    return out


def _count(n, idx):
    return np.maximum(np.bincount(idx, minlength=n), 1).astype(float)


class Body:
    def __init__(self, name, lat, mat, mesh_tid, mesh_w, sp_tid, sp_w, sp_rest, mesh_volume, pin_mask):
        self.name, self.lat, self.mat = name, lat, mat
        self.mesh_tid, self.mesh_w = mesh_tid, mesh_w
        self.sp_tid, self.sp_w, self.sp_rest = sp_tid, sp_w, sp_rest
        self.mesh_volume, self.pin_mask = mesh_volume, pin_mask


class Collider:
    def __init__(self, sdf, lo, cell, mats, friction, restitution):
        self.sdf, self.lo, self.cell = sdf, lo, cell
        self.grad = np.stack(np.gradient(sdf, cell), -1)
        self.mats = mats  # world matrices per frame (F,4,4)
        self.friction, self.restitution = friction, restitution
        self._c = None

    def sample(self, p_local, lib=None):
        if lib is not None:
            if self._c is None:
                self._c = (np.ascontiguousarray(self.sdf, np.float64), np.ascontiguousarray(self.grad, np.float64),
                           np.array(self.sdf.shape, np.int32), np.ascontiguousarray(self.lo, np.float64).reshape(3))
            sdf, grad, dim, lo = self._c
            n = len(p_local)
            d, gr = np.empty(n), np.empty((n, 3))
            lib.sdf_query(n, np.ascontiguousarray(p_local, np.float64), sdf, grad, dim, lo, float(self.cell), d, gr)
            return d, gr
        g = (p_local - self.lo) / self.cell
        n = np.array(self.sdf.shape)
        inside = np.all((g >= 0) & (g <= n - 1.001), axis=1)
        g = np.clip(g, 0, n - 1.001)
        i0 = np.floor(g).astype(int)
        f = g - i0
        d = np.zeros(len(p_local))
        gr = np.zeros((len(p_local), 3))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    wt = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) *
                          (f[:, 2] if dz else 1 - f[:, 2]))
                    ii = (i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz)
                    d += wt * self.sdf[ii]
                    gr += wt[:, None] * self.grad[ii]
        d[~inside] = 1e9
        return d, gr


def hash_pairs(P, radius):
    """All index pairs (i < j) closer than radius, via a uniform hash grid."""
    if len(P) < 2:
        return np.zeros((0, 2), int)
    c = np.floor(P / radius).astype(np.int64)
    K = lambda q: (q[:, 0] * 73856093) ^ (q[:, 1] * 19349663) ^ (q[:, 2] * 83492791)
    keys = K(c)
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    uk, start, cnt = np.unique(sk, return_index=True, return_counts=True)
    out = []
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            for oz in (-1, 0, 1):
                nk = K(c + np.array([ox, oy, oz]))
                pos = np.clip(np.searchsorted(uk, nk), 0, len(uk) - 1)
                ok = uk[pos] == nk
                ii = np.nonzero(ok)[0]
                if len(ii) == 0:
                    continue
                cc = cnt[pos[ii]]
                rep_i = np.repeat(ii, cc)
                base = np.repeat(start[pos[ii]], cc)
                off = np.arange(len(rep_i)) - np.repeat(np.cumsum(cc) - cc, cc)
                jj = order[base + off]
                m = rep_i < jj
                out.append(np.stack([rep_i[m], jj[m]], 1))
    if not out:
        return np.zeros((0, 2), int)
    pr = np.concatenate(out)
    code = np.unique(pr[:, 0].astype(np.int64) * len(P) + pr[:, 1])
    pr = np.stack([code // len(P), code % len(P)], 1)
    d = np.linalg.norm(P[pr[:, 0]] - P[pr[:, 1]], axis=1)
    return pr[d < radius]


class World:
    def __init__(self, bodies, colliders, cfg):
        self.bodies, self.colliders, self.cfg = bodies, colliders, cfg
        xs, ws, tets, edges, l0, ae, v0s, av, damp, idamp, plast = [], [], [], [], [], [], [], [], [], [], []
        sp_tid, sp_w, sp_body, sp_rest, sp_mu, sp_e, pin_idx, pin_body = [], [], [], [], [], [], [], []
        tau_t, w_free = [], []
        off = 0
        toff = 0
        self.body_off = []
        for bi, b in enumerate(bodies):
            m, lat = b.mat, b.lat
            X, T = lat["X"], lat["tets"]
            P = X[T]
            D = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]], 2)
            vol = np.linalg.det(D) / 6.0
            flip = vol < 0
            T = T.copy()
            T[flip] = T[flip][:, [0, 2, 1, 3]]
            vol = np.abs(vol)
            E, nu = m["E"], min(m["nu"], 0.495)
            K = E / (3.0 * (1.0 - 2.0 * nu))
            scale = b.mesh_volume / max(vol.sum(), 1e-12) if b.mesh_volume else 1.0
            mass = np.zeros(len(X))
            np.add.at(mass, T.ravel(), np.repeat(m["rho"] * vol * scale / 4.0, 4))
            w = 1.0 / np.maximum(mass, 1e-9)
            w_free.append(w.copy())
            pins = np.nonzero(b.pin_mask)[0]
            w[pins] = 0.0
            e = np.concatenate([T[:, [a, c]] for a in range(4) for c in range(a + 1, 4)])
            e = np.unique(np.sort(e, 1), axis=0)
            L = np.linalg.norm(X[e[:, 1]] - X[e[:, 0]], axis=1)
            h = lat["h"]
            xs.append(X); ws.append(w); tets.append(T + off); edges.append(e + off); l0.append(L)
            ae.append(L / (E * h * h)); v0s.append(vol); av.append(vol / K)
            damp.append(np.full(len(X), m["damping"])); idamp.append(np.full(len(e), m["internal_damping"]))
            tau_t.append(np.full(len(T), m["internal_damping"] * 1e-3))
            plast.append(np.full(len(e), bi))
            tid = b.sp_tid
            sp_tid.append(T[tid] + off); sp_w.append(b.sp_w); sp_body.append(np.full(len(tid), bi))
            sp_rest.append(b.sp_rest); sp_mu.append(np.full(len(tid), m["friction"]))
            sp_e.append(np.full(len(tid), m["restitution"]))
            pin_idx.append(pins + off); pin_body.append(np.full(len(pins), bi))
            b.T_local = T
            b.vscale = scale
            b.lat_mass = mass
            self.body_off.append((off, toff))
            off += len(X)
            toff += len(T)
        cat = np.concatenate
        self.x = cat(xs).astype(float); self.X0 = self.x.copy(); self.w = cat(ws); self.w_free = cat(w_free)
        self.anchor = self.X0.copy()
        self.v = np.zeros_like(self.x)
        self.tets, self.edges = cat(tets), cat(edges)
        self.L0, self.ae, self.V0, self.av = cat(l0), cat(ae), cat(v0s), cat(av)
        self.damp, self.idamp, self.edge_body = cat(damp), cat(idamp), cat(plast)
        self.tau_e, self.tau_t = self.idamp * 1e-3, cat(tau_t)
        self.sp_tid, self.sp_w, self.sp_body = cat(sp_tid), cat(sp_w), cat(sp_body)
        self.sp_rest, self.sp_mu, self.sp_e = cat(sp_rest), cat(sp_mu), cat(sp_e)
        self.pin_idx, self.pin_body = cat(pin_idx), cat(pin_body)
        self.N = len(self.x)
        self.cnt_e = _count(self.N, self.edges.ravel())
        self.cnt_t = _count(self.N, self.tets.ravel())
        self.body_h = np.array([b.lat["h"] for b in bodies])
        self.thick = cfg["thickness"]
        self.sp_r = np.concatenate([np.full(len(b.sp_tid), b.sp_radius) for b in bodies]) + self.thick
        self.pairs = np.zeros((0, 2), int)
        self.lib = kernel.load() if cfg.get("use_kernel", True) else None
        self.e32 = np.ascontiguousarray(self.edges, np.int32)
        self.t32 = np.ascontiguousarray(self.tets, np.int32)
        self.le = np.zeros(len(self.edges))
        self.lv = np.zeros(len(self.tets))
        self.sv32 = np.ascontiguousarray(self.sp_tid, np.int32)
        self.sw64 = np.ascontiguousarray(self.sp_w, np.float64)
        self.smu64 = np.ascontiguousarray(self.sp_mu, np.float64)
        self.bodysdf = None
        if self.lib is not None and len(bodies) > 1 and all(getattr(b, "rest_sdf", None) for b in bodies):
            grids = [b.rest_sdf for b in bodies]
            sizes = [g[0].size for g in grids]
            self.bodysdf = dict(
                tet_body=np.repeat(np.arange(len(bodies)), [len(b.T_local) for b in bodies]).astype(np.int32),
                sv=np.ascontiguousarray(self.sp_tid, np.int32), sw=np.ascontiguousarray(self.sp_w, np.float64),
                sb=np.ascontiguousarray(self.sp_body, np.int32), mu=np.ascontiguousarray(self.sp_mu, np.float64),
                off=np.ascontiguousarray(np.concatenate([[0], np.cumsum(sizes)[:-1]]), np.int32),
                dim=np.ascontiguousarray([g[0].shape for g in grids], np.int32).ravel(),
                lo=np.ascontiguousarray([g[1] for g in grids], np.float64).ravel(),
                cell=np.ascontiguousarray([g[2] for g in grids], np.float64),
                sdf=np.ascontiguousarray(np.concatenate([g[0].ravel() for g in grids]), np.float64),
                hash_cell=float(self.body_h.max()))

    # ---------------------------------------------------------------- setup
    def set_initial_velocity(self, bi, lin, ang, extra=None):
        off = self.body_off[bi][0]
        n = len(self.bodies[bi].lat["X"])
        sl = slice(off, off + n)
        com = self.x[sl].mean(0)
        self.v[sl] = np.asarray(lin) + np.cross(np.asarray(ang), self.x[sl] - com)
        if extra is not None:
            self.v[sl] += extra

    # ---------------------------------------------------------------- helpers
    def surface(self, x):
        return np.einsum("sk,skd->sd", self.sp_w, x[self.sp_tid])

    def _spread(self, dpos, which, field):
        """Distribute point corrections dpos (k,3) at surface samples `which` onto lattice vertices."""
        tid, bw = self.sp_tid[which], self.sp_w[which]
        ww = bw * self.w[tid]
        denom = np.maximum((bw * ww).sum(1), 1e-12)
        contrib = (ww / denom[:, None])[:, :, None] * dpos[:, None, :]
        idx = tid.ravel()
        acc = _scatter(self.N, idx, contrib.reshape(-1, 3))
        cnt = np.maximum(np.bincount(idx, minlength=self.N), 1)[:, None]
        field += acc / cnt

    # ---------------------------------------------------------------- constraints
    def _struts(self, dt):
        i, j = self.edges[:, 0], self.edges[:, 1]
        d = self.x[j] - self.x[i]
        L = np.linalg.norm(d, axis=1)
        n = d / np.maximum(L, 1e-12)[:, None]
        C = L - self.L0
        wi, wj = self.w[i], self.w[j]
        dl = -C / np.maximum(wi + wj + self.ae / (dt * dt), 1e-12)
        dx = np.concatenate([(-wi * dl)[:, None] * n, (wj * dl)[:, None] * n])
        acc = _scatter(self.N, np.concatenate([i, j]), dx)
        self.x += RELAX * acc / self.cnt_e[:, None]

    def _volumes(self, dt):
        T = self.tets
        p = self.x[T]
        a, b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
        g1, g2, g3 = np.cross(b, c) / 6.0, np.cross(c, a) / 6.0, np.cross(a, b) / 6.0
        g0 = -(g1 + g2 + g3)
        V = np.einsum("ij,ij->i", a, g1)
        C = V - self.V0
        G = np.stack([g0, g1, g2, g3], 1)
        wv = self.w[T]
        denom = (wv * (G * G).sum(2)).sum(1) + self.av / (dt * dt)
        dl = -C / np.maximum(denom, 1e-18)
        dx = (wv * dl[:, None])[:, :, None] * G
        acc = _scatter(self.N, T.ravel(), dx.reshape(-1, 3))
        self.x += RELAX * acc / self.cnt_t[:, None]

    def _contacts(self, x_prev, frame_t):
        sp = self.surface(self.x)
        S = len(sp)
        depth = np.full(S, -1e9)
        nrm = np.zeros((S, 3))
        mu = self.sp_mu.copy()
        rest = self.sp_e.copy()
        touch = np.zeros(S, bool)
        if self.cfg["floor"]:
            dfl = self.cfg["floor_z"] + self.thick - sp[:, 2]
            if self.lib is not None:
                # resolved in C each iteration; only record touches for restitution
                touch = dfl > -0.5 * self.thick
                nrm[touch] = (0.0, 0.0, 1.0)
            else:
                better = dfl > depth
                depth[better] = dfl[better]
                nrm[better] = (0.0, 0.0, 1.0)
        for col in self.colliders:
            M = _lerp_mat(col.mats, frame_t)
            Mi = np.linalg.inv(M)
            pl = sp @ Mi[:3, :3].T + Mi[:3, 3]
            d, g = col.sample(pl, self.lib)
            dc = self.thick - d
            better = dc > depth
            if better.any():
                gw = g[better] @ M[:3, :3].T
                gw /= np.maximum(np.linalg.norm(gw, axis=1), 1e-12)[:, None]
                depth[better] = dc[better]
                nrm[better] = gw
                mu[better] = np.sqrt(mu[better] * col.friction)
                rest[better] = 0.5 * (rest[better] + col.restitution)
        hit = depth > 0
        self.contact = (hit | touch, nrm, rest)
        if not hit.any():
            return
        k = np.nonzero(hit)[0]
        dn = depth[k][:, None] * nrm[k]
        prev = self.surface(x_prev)[k]
        dp = sp[k] + dn - prev
        dpt = dp - (dp * nrm[k]).sum(1, keepdims=True) * nrm[k]
        lt = np.linalg.norm(dpt, axis=1)
        lim = mu[k] * depth[k]
        f = np.where(lt < lim, 1.0, np.minimum(0.8 * lim / np.maximum(lt, 1e-12), 1.0))
        corr = dn - f[:, None] * dpt
        delta = np.zeros_like(self.x)
        self._spread(corr, k, delta)
        self.x += delta

    def _pairs_solve(self, x_prev):
        if len(self.pairs) == 0:
            return
        sp = self.surface(self.x)
        a, b = self.pairs[:, 0], self.pairs[:, 1]
        d = sp[a] - sp[b]
        dist = np.linalg.norm(d, axis=1)
        pen = self.sp_r[a] + self.sp_r[b] - dist
        m = pen > 0
        if not m.any():
            return
        a, b, d, dist, pen = a[m], b[m], d[m], dist[m], pen[m]
        n = d / np.maximum(dist, 1e-12)[:, None]
        prev = self.surface(x_prev)
        rel = (sp[a] - prev[a]) - (sp[b] - prev[b])
        relt = rel - (rel * n).sum(1, keepdims=True) * n
        lt = np.linalg.norm(relt, axis=1)
        mu = 0.5 * (self.sp_mu[a] + self.sp_mu[b])
        f = np.minimum(mu * pen / np.maximum(lt, 1e-12), 1.0)
        push = 0.5 * pen[:, None] * n - 0.5 * f[:, None] * relt
        delta = np.zeros_like(self.x)
        self._spread(push, a, delta)
        self._spread(-push, b, delta)
        self.x += delta

    def _restitution(self, v_pre_sp):
        hit, nrm, rest = self.contact
        if not hit.any():
            return
        k = np.nonzero(hit)[0]
        vs = self.surface(self.v)[k]
        vn = (vs * nrm[k]).sum(1)
        vn_pre = (v_pre_sp[k] * nrm[k]).sum(1)
        bounce = vn_pre < -0.25
        target = np.where(bounce, -rest[k] * vn_pre, np.maximum(vn, 0.0))
        dv = (target - vn)[:, None] * nrm[k]
        delta = np.zeros_like(self.v)
        self._spread(dv, k, delta)
        self.v += delta

    def _internal_damping(self, dt):
        """numpy fallback only; the C kernel damps inside the constraints (XPBD gamma)."""
        if self.lib is not None:
            return
        i, j = self.edges[:, 0], self.edges[:, 1]
        d = self.x[j] - self.x[i]
        n = d / np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
        rel = ((self.v[j] - self.v[i]) * n).sum(1)
        k = 1.0 - np.exp(-3.0 * self.idamp * dt)
        wi, wj = self.w[i], self.w[j]
        s = k * rel / np.maximum(wi + wj, 1e-12)
        dv = np.concatenate([(wi * s)[:, None] * n, (-wj * s)[:, None] * n])
        acc = _scatter(self.N, np.concatenate([i, j]), dv)
        self.v += acc / self.cnt_e[:, None]

    def _plasticity(self):
        ys = np.array([b.mat["yield"] for b in self.bodies])[self.edge_body]
        cr = np.array([b.mat["creep"] for b in self.bodies])[self.edge_body]
        if not (cr > 0).any():
            return
        i, j = self.edges[:, 0], self.edges[:, 1]
        L = np.linalg.norm(self.x[j] - self.x[i], axis=1)
        s = (L - self.L0) / self.L0
        over = (np.abs(s) > ys) & (cr > 0)
        self.L0[over] += cr[over] * (L[over] - self.L0[over]) * (1.0 - ys[over] / np.abs(s[over]))
        p = self.x[self.tets]
        V = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6.0
        tb = np.repeat(np.arange(len(self.bodies)), [len(b.T_local) for b in self.bodies])
        tcr = np.array([b.mat["creep"] for b in self.bodies])[tb]
        self.V0 += 0.25 * tcr * (np.maximum(V, 0.2 * self.V0) - self.V0)

    def set_pins(self, bi, mask, frame_t):
        """Change which lattice nodes of body bi follow the animation (between frames). Newly pinned nodes
        are held where they are now, not snapped back to their rest place."""
        off = self.body_off[bi][0]
        sl = slice(off, off + len(mask))
        new = np.nonzero(mask & (self.w[sl] > 0))[0] + off
        if len(new):
            mats = self.bodies[bi].pin_mats
            M = _lerp_mat(mats, frame_t) @ np.linalg.inv(mats[0])
            self.anchor[new] = (self.x[new] - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T
        self.w[sl] = np.where(mask, 0.0, self.w_free[sl])
        keep = self.pin_body != bi
        pins = np.nonzero(mask)[0] + off
        self.pin_idx = np.concatenate([self.pin_idx[keep], pins]).astype(self.pin_idx.dtype)
        self.pin_body = np.concatenate([self.pin_body[keep], np.full(len(pins), bi)]).astype(self.pin_body.dtype)

    def _apply_pins(self, frame_t):
        if len(self.pin_idx) == 0:
            return
        for bi in np.unique(self.pin_body):
            idx = self.pin_idx[self.pin_body == bi]
            mats = self.bodies[bi].pin_mats
            M = _lerp_mat(mats, frame_t) @ np.linalg.inv(mats[0])
            self.x[idx] = self.anchor[idx] @ M[:3, :3].T + M[:3, 3]

    def _follow(self, frame_t, sub):
        """Goal spring toward the animated rest pose; `follow` is the share of the offset removed per frame."""
        for bi, b in enumerate(self.bodies):
            f = getattr(b, "follow", 0.0)
            if f <= 0.0 or frame_t > getattr(b, "follow_until", np.inf):
                continue
            off = self.body_off[bi][0]
            sl = slice(off, off + len(b.lat["X"]))
            M = _lerp_mat(b.pin_mats, frame_t) @ np.linalg.inv(b.pin_mats[0])
            tgt = self.X0[sl] @ M[:3, :3].T + M[:3, 3]
            a = 1.0 if f >= 1.0 else 1.0 - (1.0 - f) ** (1.0 / sub)
            free = self.w[sl] > 0
            self.x[sl][free] += a * (tgt[free] - self.x[sl][free])

    def _gas(self, g, dt, wind=None):
        """Gas-filled bodies move as skin + gas in air: buoyancy, added mass and sphere drag replace plain
        gravity on the whole body (the lattice masses still carry the elastic and contact response).
        With a scene wind (m/s) every body also feels drag relative to the moving air."""
        for bi, b in enumerate(self.bodies):
            gas = getattr(b, "gas", None)
            if gas is None and wind is None:
                continue
            off, toff = self.body_off[bi]
            sl = slice(off, off + len(b.lat["X"]))
            p = self.x[self.tets[toff:toff + len(b.T_local)]]
            V = b.vscale * float(np.einsum("ij,ij->i", p[:, 1] - p[:, 0],
                                           np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])).sum() / 6.0)
            free = self.w[sl] > 0
            if not free.any():
                continue
            m = b.lat_mass[free][:, None]
            vcom = (self.v[sl][free] * m).sum(0) / max(float(m.sum()), 1e-12)
            rel = vcom if wind is None else vcom - wind
            if gas is not None:
                dv = (air.accel(g, b.skin_mass, V, gas, rel) - g) * dt
            else:
                dv = air.drag(V, float(b.lat_mass.sum()), rel) * dt
            vs = self.v[sl]
            vs[free] += dv

    def _find_pairs(self, fps):
        multi = len(self.bodies) > 1 and self.bodysdf is None
        if not multi and not self.cfg["self_collision"]:
            return np.zeros((0, 2), int)
        sp = self.surface(self.x)
        vrel = 2.0 * np.linalg.norm(self.v - self.v.mean(0), axis=1).max() / fps
        reach = 2.0 * self.sp_r.max() + min(vrel, self.body_h.max())
        if self.lib is not None:
            if not hasattr(self, "_sp_body32"):
                self._sp_body32 = np.ascontiguousarray(self.sp_body, np.int32)
                self._sp_rest = np.ascontiguousarray(self.sp_rest, np.float64)
                self._excl = np.ascontiguousarray(2.5 * self.body_h, np.float64)
            pr = kernel.pairs(self.lib, sp, self._sp_body32, self._sp_rest, self._excl,
                              self.cfg["self_collision"], reach)
            if self.bodysdf is not None:
                pr = pr[self.sp_body[pr[:, 0]] == self.sp_body[pr[:, 1]]]
            return pr
        pr = hash_pairs(sp, reach)
        if len(pr):
            same = self.sp_body[pr[:, 0]] == self.sp_body[pr[:, 1]]
            if self.bodysdf is not None:
                keep = same
            elif self.cfg["self_collision"]:
                rest_d = np.linalg.norm(self.sp_rest[pr[:, 0]] - self.sp_rest[pr[:, 1]], axis=1)
                keep = ~same | (rest_d > 2.5 * self.body_h[self.sp_body[pr[:, 0]]])
            else:
                keep = ~same
            pr = pr[keep]
        return pr

    # ---------------------------------------------------------------- frame
    def step_frame(self, frame_index, fps):
        cfg = self.cfg
        sub = cfg["substeps"]
        dt = 1.0 / (fps * sub)
        g = np.array([0.0, 0.0, cfg["gravity"]])
        free = self.w > 0
        self.pairs = self._find_pairs(fps)
        a_e = self.ae / (dt * dt)
        a_v = self.av / (dt * dt)
        g_e = self.tau_e / dt
        g_t = self.tau_t / dt
        winds = cfg.get("wind")
        for s in range(sub):
            ft = frame_index + (s + 1) / sub
            x_prev = self.x.copy()
            v_pre_sp = self.surface(self.v)
            self.v *= np.exp(-self.damp * dt)[:, None]
            self.v[free] += g * dt
            w = None
            if winds is not None:
                i = min(int(ft), len(winds) - 2)
                (w0, gu), (w1, _g1) = winds[i], winds[i + 1]
                w = wind.gusty(w0 + (w1 - w0) * (ft - i), gu, ft / fps)
            self._gas(g, dt, w)
            self.x += self.v * dt
            self._apply_pins(ft)
            self._follow(ft, sub)
            for it in range(cfg["iterations"]):
                if self.lib is not None:
                    self.lib.solve(1, self.x, x_prev, self.w, len(self.e32), self.e32, self.L0, a_e, g_e, self.le,
                                   len(self.t32), self.t32, self.V0, a_v, g_t, self.lv, int(it == 0), COMPRESS_LIMIT)
                else:
                    self._struts(dt)
                    self._volumes(dt)
                if self.bodysdf is not None:
                    bs = self.bodysdf
                    self.lib.body_collide(self.N, self.x, x_prev, self.X0, self.w, len(self.t32), self.t32,
                                          bs["tet_body"], len(bs["sv"]), bs["sv"], bs["sw"], bs["sb"], bs["mu"],
                                          bs["off"], bs["dim"], bs["lo"], bs["cell"], bs["sdf"], self.thick,
                                          bs["hash_cell"], MAX_SEPARATION * dt,
                                          len(self.bodies), int(it == 0))
                if self.lib is not None and cfg["floor"]:
                    self.lib.floor_collide(len(self.sv32), self.sv32, self.sw64, self.smu64, self.x, x_prev, self.w,
                                           cfg["floor_z"], self.thick)
                self._pairs_solve(x_prev)
            self._contacts(x_prev, ft)
            self._apply_pins(ft)
            self.v = (self.x - x_prev) / dt
            self._restitution(v_pre_sp)
            self._internal_damping(dt)
            self.v[~free] = 0.0
        self._plasticity()

    def mesh_positions(self, bi):
        b = self.bodies[bi]
        off = self.body_off[bi][0]
        T = b.T_local[b.mesh_tid] + off
        return np.einsum("vk,vkd->vd", b.mesh_w, self.x[T])


def _lerp_mat(mats, t):
    t = min(max(t, 0.0), len(mats) - 1.0)
    i = int(np.floor(t))
    j = min(i + 1, len(mats) - 1)
    f = t - i
    return mats[i] * (1.0 - f) + mats[j] * f
