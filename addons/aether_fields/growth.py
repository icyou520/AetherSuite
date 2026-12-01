"""Growth solvers: vines, branching networks, fractal frost / lichen, colonies and weathering.

Same generator interface as solvers.py. Vines and Branch also leave their paths on the graph
(G.paths: points, birth time, width, parent) so the add-on can grow real geometry along them.
G.project(p) -> (point on surface, normal) is set by the bake (BVH); without it the nearest vertex is used."""

import heapq
import math

import numpy as np

UP = np.array((0.0, 0.0, 1.0))


def _tangent(d, nrm):
    d = d - nrm * float(np.dot(d, nrm))
    ln = float(np.linalg.norm(d))
    return d / ln if ln > 1e-9 else None


def _rotate(d, axis, ang):
    c, s = math.cos(ang), math.sin(ang)
    return d * c + np.cross(axis, d) * s + axis * float(np.dot(axis, d)) * (1 - c)


def _project(G, p):
    f = getattr(G, "project", None)
    if f is not None:
        return f(p)
    i = int(np.argmin(((G.co - p) ** 2).sum(1)))
    return G.co[i].astype(np.float64), G.normals[i].astype(np.float64)


def _first_times(sources, frames, fps, thresh=0.5):
    t = None
    for k, f in enumerate(frames):
        s = sources(f)
        if t is None:
            t = np.full(len(s), np.inf, np.float64)
        hit = (s > thresh) & ~np.isfinite(t)
        t[hit] = k / fps
    return t


def _starts(G, sources, frames, fps, count, rng):
    """Seed vertices and their start times; spread-out picks when there are more seed vertices than wanted."""
    t0 = _first_times(sources, frames, fps)
    idx = np.flatnonzero(np.isfinite(t0))
    if not len(idx):
        idx = rng.choice(G.n, min(G.n, max(1, count)), replace=False)
        return idx, np.zeros(len(idx))
    if len(idx) > count:
        pick = [int(rng.choice(idx))]
        d = np.linalg.norm(G.co[idx] - G.co[pick[0]], axis=1)
        for _ in range(count - 1):
            k = int(np.argmax(d * (0.6 + 0.4 * rng.random(len(idx)))))
            pick.append(int(idx[k]))
            d = np.minimum(d, np.linalg.norm(G.co[idx] - G.co[idx[k]], axis=1))
        idx = np.array(pick)
    return idx, t0[idx]


def _kd(G):
    if getattr(G, "_kd", None) is None:
        try:
            from mathutils.kdtree import KDTree
            kd = KDTree(G.n)
            for i, c in enumerate(G.co.tolist()):
                kd.insert(c, i)
            kd.balance()
            G._kd = kd
        except ImportError:
            G._kd = False
    return G._kd


def _arrival_near(G, P, T, r, speed):
    """Earliest time each vertex is within r of a path point (path point time + distance / speed)."""
    Tv = np.full(G.n, np.inf)
    if not len(P):
        return Tv
    kd = _kd(G)
    if kd:
        for p, t in zip(P.tolist(), T.tolist()):
            for _co, i, d in kd.find_range(p, r):
                v = t + d / speed
                if v < Tv[i]:
                    Tv[i] = v
        return Tv
    for a in range(0, G.n, 2048):
        d = np.linalg.norm(G.co[a:a + 2048, None, :] - P[None], axis=2)
        v = np.where(d < r, T[None] + d / speed, np.inf)
        Tv[a:a + 2048] = v.min(1)
    return Tv


def _dijkstra(G, T, cost_sorted, label=None):
    """Arrival times from T (finite = sources) with per-directed-edge costs in G.nbr order.
    With label, each vertex also takes the label of the source that reached it first."""
    T = T.copy()
    heap = [(T[v], int(v)) for v in np.flatnonzero(np.isfinite(T))]
    heapq.heapify(heap)
    ptr, nbr = G.ptr, G.nbr
    cs = cost_sorted
    while heap:
        tv, v = heapq.heappop(heap)
        if tv > T[v]:
            continue
        for k in range(ptr[v], ptr[v + 1]):
            u = nbr[k]
            c = cs(v, k) if callable(cs) else cs[k]
            nt = tv + c
            if nt < T[u]:
                T[u] = nt
                if label is not None:
                    label[u] = label[v]
                heapq.heappush(heap, (nt, u))
    return T


def _ramp(fps):
    return lambda a, w: np.clip(a / max(w, 1.0 / fps), 0.0, 1.0).astype(np.float32)


def _front(a, width):
    return np.where(a >= 0, np.exp(-np.maximum(a, 0) / max(width, 1e-3)), 0.0).astype(np.float32)


def _path_channels(G, p, frames, fps, names):
    """Mask channels around G.paths: the line itself, a wider area, and the growing tips."""
    P, T = G.paths["P"], G.paths["T"]
    speed = max(p["speed"], 1e-4)
    line_r = max(p["width"] * 2.5, G.h * 1.1)
    area_r = max(p.get("reach", 0.08), line_r)
    Tl = _arrival_near(G, P, T, line_r, speed)
    Ta = _arrival_near(G, P, T, area_r, speed * 0.5)
    ramp = _ramp(fps)
    for k, _f in enumerate(frames):
        t = k / fps
        yield {names[0]: ramp(t - Tl, 0.1), names[1]: _front(t - Tl, 0.25), names[2]: ramp(t - Ta, 0.5)}


def _sample_surface(G, n, rng):
    tris = getattr(G, "tris", None)
    if tris is None or not len(tris):
        i = rng.integers(0, G.n, n)
        return G.co[i].astype(np.float64)
    a, b, c = G.co[tris[:, 0]], G.co[tris[:, 1]], G.co[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    k = rng.choice(len(tris), n, p=area / max(area.sum(), 1e-12))
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return (a[k] + (b[k] - a[k]) * u[:, None] + (c[k] - a[k]) * v[:, None]).astype(np.float64)


# --------------------------------------------------------------------------- vines

def run_vines(G, p, frames, fps, sources):
    """Tips crawl over the surface (continuous, projected onto it each step), climbing, wandering, curling
    and branching; points are stamped with the time the tip passed."""
    rng = np.random.default_rng(p["seed"])
    ds = p["step"] if p["step"] > 0 else max(G.h * 0.6, p["width"] * 1.5, 1e-4)
    speed = max(p["speed"], 1e-4)
    t_end = (len(frames) - 1) / fps
    seeds, t0 = _starts(G, sources, frames, fps, int(p["max_starts"]), rng)
    P, T, par, W, gen_ = [], [], [], [], []
    cell = ds * 1.5
    grid = {}

    def add(pos, t, parent, w, g, br):
        i = len(P)
        P.append(pos)
        T.append(t)
        par.append(parent)
        W.append(w)
        gen_.append(g)
        grid.setdefault(tuple((pos // cell).astype(int)), []).append((i, br))
        return i

    def crowded(pos, br):
        c = (pos // cell).astype(int)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for i, b in grid.get((c[0] + dx, c[1] + dy, c[2] + dz), ()):
                        if b != br and np.dot(P[i] - pos, P[i] - pos) < (ds * 0.9) ** 2:
                            return True
        return False

    heap, count, branches = [], 0, 0
    max_len = p["max_length"] if p["max_length"] > 0 else 1e9
    for v, t in zip(seeds, t0):
        pos, nrm = _project(G, G.co[v].astype(np.float64))
        root = add(pos, float(t), -1, p["width"], 0, -1)
        for a in range(int(p["arms"])):
            d = _tangent(UP * p["climb"] + rng.normal(size=3) * (1 - abs(p["climb"]) * 0.7), nrm)
            if d is None:
                continue
            heapq.heappush(heap, (float(t), count, root, pos, d, 0.0, 0, max_len, branches, rng.random() * 6.3))
            count += 1
            branches += 1
    max_br = int(p["max_branches"])
    while heap and len(P) < 400_000:
        t, _c, pi, pos, d, L, g, mlen, br, phase = heapq.heappop(heap)
        if t > t_end or L >= mlen:
            continue
        _q, nrm = _project(G, pos)
        turn = p["wander"] * rng.normal(size=3)
        upt = _tangent(UP, nrm)
        if upt is not None:
            turn += p["climb"] * upt
        if p["curl"] > 0:
            turn += p["curl"] * 2.0 * math.sin(phase) * np.cross(nrm, d)
        nd = _tangent(d + 0.5 * turn, nrm)
        if nd is None:
            nd = d
        q, n2 = _project(G, pos + nd * ds)
        mv = q - pos
        ml = float(np.linalg.norm(mv))
        if ml < ds * 0.15:
            continue
        nd = _tangent(mv / ml, n2)
        if nd is None:
            continue
        if p["avoid"] > 0 and L > 3 * ds and crowded(q, br):
            if rng.random() < p["avoid"]:
                nd2 = _rotate(nd, n2, (1 if rng.random() < 0.5 else -1) * 1.1)
                q2, n3 = _project(G, pos + nd2 * ds)
                if crowded(q2, br):
                    continue
                q, n2, nd = q2, n3, _tangent(nd2, n3) if _tangent(nd2, n3) is not None else nd2
                ml = float(np.linalg.norm(q - pos))
        nt = t + ml / speed
        w = p["width"] * (p["taper"] ** g) * (1.0 - 0.5 * min(L / max(mlen, 1e-6), 1.0))
        i = add(q, nt, pi, w, g, br)
        heapq.heappush(heap, (nt, count, i, q, nd, L + ml, g, mlen, br, phase + p["curl_rate"] * ml))
        count += 1
        if branches < max_br and rng.random() < p["branching"] * ml:
            bd = _rotate(nd, n2, math.radians(p["branch_angle"]) * (1 if rng.random() < 0.5 else -1)
                         * rng.uniform(0.7, 1.3))
            cl = min(mlen - L, max_len * p["branch_length"] ** (g + 1))
            heapq.heappush(heap, (nt, count, i, q, bd, 0.0, g + 1, cl, branches, rng.random() * 6.3))
            count += 1
            branches += 1
    G.paths = dict(P=np.array(P, np.float32).reshape(-1, 3), T=np.array(T, np.float32),
                   parent=np.array(par, np.int32), W=np.array(W, np.float32), gen=np.array(gen_, np.int16))
    yield from _path_channels(G, p, frames, fps, ("VINES", "TIPS", "AREA"))


# --------------------------------------------------------------------------- branch (space colonization)

def run_branch(G, p, frames, fps, sources):
    """Space colonization over the surface: scattered attractors pull the nearest node; nodes grow toward
    them one step at a time and attractors they reach are used up. Roots, leaf veins, mycelium."""
    rng = np.random.default_rng(p["seed"])
    ds = p["step"] if p["step"] > 0 else max(G.h * 0.8, 1e-4)
    speed = max(p["speed"], 1e-4)
    dt = ds / speed
    t_end = (len(frames) - 1) / fps
    A = _sample_surface(G, int(p["attractors"]), rng)
    if p["climb"]:
        # thin out attractors against the preferred direction so growth leans that way
        z = (A[:, 2] - A[:, 2].min()) / max(np.ptp(A[:, 2]), 1e-9)
        keep = rng.random(len(A)) < np.clip(0.5 + p["climb"] * (z - 0.5) * 1.6, 0.05, 1.0)
        A = A[keep]
    infl = max(p["influence"], ds * 2)
    kill = max(p["kill"], ds * 1.2)
    seeds, t0 = _starts(G, sources, frames, fps, int(p["max_starts"]), rng)
    P, T, par = [], [], []
    pending = sorted(zip(t0.tolist(), seeds.tolist()))
    alive = np.ones(len(A), bool)
    near_i = np.full(len(A), -1, np.int64)
    near_d = np.full(len(A), np.inf)
    max_nodes = int(p["max_nodes"])

    def add_nodes(pos, times, parents):
        base = len(P)
        P.extend(pos)
        T.extend(times)
        par.extend(parents)
        X = np.asarray(pos)
        d = np.linalg.norm(A[:, None, :] - X[None], axis=2)
        k = np.argmin(d, 1)
        dm = d[np.arange(len(A)), k]
        better = dm < near_d
        near_d[better] = dm[better]
        near_i[better] = base + k[better]
        alive[(d < kill).any(1)] = False

    t = pending[0][0] if pending else 0.0
    while t <= t_end and len(P) < max_nodes:
        while pending and pending[0][0] <= t + 1e-9:
            t_s, v = pending.pop(0)
            q, _n = _project(G, G.co[v].astype(np.float64))
            add_nodes([q], [t_s], [-1])
        sel = alive & (near_d < infl) & (near_i >= 0)
        if not sel.any():
            if not pending:
                break
            t = max(t + dt, pending[0][0])
            continue
        ni = near_i[sel]
        vec = A[sel] - np.asarray(P)[ni]
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
        grow = np.unique(ni)
        acc = np.zeros((len(P), 3))
        np.add.at(acc, ni, vec)
        new_p, new_par = [], []
        for v in grow.tolist():
            base = np.asarray(P[v])
            _q, nrm = _project(G, base)
            d = acc[v] + p["jitter"] * rng.normal(size=3)
            d = _tangent(d, nrm)
            if d is None:
                continue
            q, _n2 = _project(G, base + d * ds)
            if np.linalg.norm(q - base) < ds * 0.2:
                continue
            new_p.append(q)
            new_par.append(v)
        t += dt
        if not new_p:
            break
        add_nodes(new_p, [t] * len(new_p), new_par)
    par = np.array(par, np.int32)
    n = len(P)
    # pipe model: a branch is as thick as the branches it feeds combined
    e = 2.4
    w = np.full(n, p["tip_width"], np.float64)
    acc = np.zeros(n)
    for i in range(n - 1, -1, -1):
        if acc[i] > 0:
            w[i] = max(w[i], acc[i] ** (1.0 / e))
        if par[i] >= 0:
            acc[par[i]] += w[i] ** e
    w = np.minimum(w, p["width"])
    G.paths = dict(P=np.array(P, np.float32).reshape(-1, 3), T=np.array(T, np.float32), parent=par,
                   W=w.astype(np.float32), gen=np.zeros(n, np.int16))
    yield from _path_channels(G, p, frames, fps, ("VEINS", "TIPS", "AREA"))


# --------------------------------------------------------------------------- fractal (dielectric breakdown)

def run_fractal(G, p, frames, fps, sources):
    """Dielectric-breakdown growth over the vertex graph: a potential is relaxed around the grown cluster and
    perimeter vertices join with probability ~ potential^Branchiness. 0 = solid blob, 1 = DLA (frost,
    lichen, coral), 3+ = thin lightning-like streaks."""
    rng = np.random.default_rng(p["seed"])
    t0 = _first_times(sources, frames, fps)
    if not np.isfinite(t0).any():
        t0[rng.choice(G.n, min(G.n, 3), replace=False)] = 0.0
    grown = np.zeros(G.n, bool)
    T = np.full(G.n, np.inf)
    phi = np.ones(G.n, np.float32)
    lam = np.float32(max(p["screening"], 1e-4))
    dt = G.h / max(p["speed"], 1e-4)
    eta = p["branchiness"]
    stick = p["stickiness"]
    iters = int(p["iterations"])
    t_sim = 0.0
    rings = int(round(p["thickness"] / G.h)) if p["thickness"] > 0 else 0
    ramp = _ramp(fps)
    for k, _f in enumerate(frames):
        t_frame = k / fps
        while t_sim <= t_frame:
            new = (t0 <= t_sim) & ~grown
            grown |= new
            T[new] = t_sim
            for _ in range(iters):
                s = np.bincount(G.i, G.w * phi[G.j], G.n)
                phi = ((s + lam) / (G.deg + lam)).astype(np.float32)
                phi[grown] = 0.0
            per = np.zeros(G.n, bool)
            per[G.j[grown[G.i]]] = True
            per &= ~grown
            cand = np.flatnonzero(per)
            if len(cand):
                pc = phi[cand]
                prob = stick * (pc / max(float(pc.max()), 1e-9)) ** eta
                hit = cand[rng.random(len(cand)) < prob]
                grown[hit] = True
                T[hit] = t_sim
            t_sim += dt
        a = t_frame - T
        cov = ramp(a, 0.1)
        if rings:
            cov = np.clip(_dilate(G, cov, rings, 0.75), 0, 1)
        yield {"GROWN": cov, "EDGE": _front(a, 0.3)}


def _dilate(G, u, rings, decay):
    for _ in range(int(rings)):
        m = u.copy()
        np.maximum.at(m, G.i, u[G.j] * decay)
        u = m
    return u


# --------------------------------------------------------------------------- cells (colonies)

def run_cells(G, p, frames, fps, sources):
    """Many colonies start at random places and times and grow at their own speeds until they meet:
    mould, lichen patches, scales, crystal grains. Walls are where two colonies touch."""
    rng = np.random.default_rng(p["seed"])
    t0 = _first_times(sources, frames, fps)
    T = np.full(G.n, np.inf)
    label = np.full(G.n, -1, np.int64)
    src = np.flatnonzero(np.isfinite(t0))
    extra = rng.choice(G.n, min(G.n, int(p["count"])), replace=False) if p["count"] > 0 else np.zeros(0, int)
    starts = np.concatenate([src, extra]).astype(np.int64)
    st_t = np.concatenate([t0[src], rng.random(len(extra)) * p["stagger"]])
    for k, (v, t) in enumerate(zip(starts.tolist(), st_t.tolist())):
        if t < T[v]:
            T[v] = t
            label[v] = k
    sp = np.clip(1.0 + p["speed_var"] * rng.normal(size=max(len(starts), 1)), 0.15, None) * p["speed"]
    noise = np.ones(G.n, np.float32)
    if p["noise"] > 0:
        noise = np.clip(1.0 + p["noise"] * (G.field_noise(p["noise_scale"], 3, 3) * 2 - 1) * 2, 0.05, None)
    nL, nbr = G.nbr_L, G.nbr

    def cost(v, k):
        return nL[k] / max(sp[label[v]] * 0.5 * (noise[v] + noise[nbr[k]]), 1e-6)

    T = _dijkstra(G, T, cost, label)
    if p["max_size"] > 0:
        # a colony stops after travelling Max Size at its own speed
        own = np.maximum(label, 0)
        T[np.isfinite(T) & (T > st_t[own] + p["max_size"] / sp[own])] = np.inf
    val = np.where(label >= 0, (label * 0.6180339887) % 1.0, 0.0).astype(np.float32)
    rings = max(1, int(round(p["wall"] / G.h)))
    ramp = _ramp(fps)
    for k, _f in enumerate(frames):
        t = k / fps
        cov = ramp(t - T, 0.15)
        lab = np.where(cov > 0.5, label, -1)
        wall = ((lab[G.i] >= 0) & (lab[G.j] >= 0) & (lab[G.i] != lab[G.j])).astype(np.float32)
        wv = np.zeros(G.n, np.float32)
        np.maximum.at(wv, G.i, wall)
        wv = _dilate(G, wv, rings - 1, 0.7) if rings > 1 else wv
        yield {"COVERED": cov, "WALLS": wv, "CELL": val * cov}


# --------------------------------------------------------------------------- weathering

def _curvature(G):
    """Signed curvature per vertex: >0 in creases and hollows, <0 on edges and bumps (units of 1/h)."""
    mean = np.zeros((G.n, 3))
    for c in range(3):
        mean[:, c] = np.bincount(G.i, G.w * G.co[G.j, c], G.n) / G.deg
    k = ((mean - G.co) * G.normals).sum(1) / max(G.h, 1e-9)
    return G.smooth(k.astype(np.float32), 2)


def run_weather(G, p, frames, fps, sources):
    """Where a surface ages first: up-facing, down-facing, creases and edges are weighted, broken up by
    noise; it starts at spots (spores / pits / seeds) and creeps outward, favouring susceptible areas.
    Moss, rust, dirt, snow, patina."""
    rng = np.random.default_rng(p["seed"])
    nz = G.normals[:, 2]
    k = _curvature(G)
    crease = np.clip(k * 3.0, 0, 1)
    edge = np.clip(-k * 3.0, 0, 1)
    S = (0.25 + p["prefer_up"] * np.clip(nz, 0, 1) + p["prefer_down"] * np.clip(-nz, 0, 1)
         + p["prefer_crease"] * crease + p["prefer_edge"] * edge)
    S = S / max(float(np.percentile(S, 98)), 1e-6)
    if p["noise"] > 0:
        S = S * (1 - p["noise"]) + p["noise"] * S * 2.0 * G.field_noise(p["noise_scale"], 4, 7)
    S = np.clip(S, 0, 1).astype(np.float32)
    cover = float(np.clip(p.get("coverage", 1.0), 0.0, 1.0))
    if cover < 1.0:
        # only the most susceptible share can weather; it reaches 1 at the top of the range again
        lo = float(np.quantile(S, 1.0 - cover))
        S = np.where(S >= lo, 0.15 + 0.85 * (S - lo) / max(1.0 - lo, 1e-6), 0.0).astype(np.float32)
    rate = max(p["rate"], 1e-4)
    T = (1.0 - S) / rate + 0.15 / rate * rng.random(G.n)
    T[S < 0.02] = np.inf
    t0 = _first_times(sources, frames, fps)
    n_sp = int(p["spores"])
    n_ok = int((S > 0).sum())
    if n_sp > 0 and n_ok:
        pick = rng.choice(G.n, min(n_ok, n_sp), replace=False, p=S / S.sum())
        t0[pick] = np.minimum(t0[pick], rng.random(len(pick)) * (1.0 / rate) * 0.5)
    if np.isfinite(t0).any() and p["creep"] > 0:
        order = np.argsort(G.i, kind="stable")
        sv = np.where(S[G.j] > 0, 0.15 + S[G.j], 0.0) * p["creep"]
        cost = np.where(sv > 0, G.L / np.maximum(sv, 1e-6), np.inf)[order]
        T = np.minimum(T, _dijkstra(G, t0, cost))
    ramp = _ramp(fps)
    soft = max(p["softness"], 0.02)
    for k_, _f in enumerate(frames):
        t = k_ / fps
        cov = ramp(t - T, soft)
        yield {"COVERED": cov, "AMOUNT": cov * (0.35 + 0.65 * S)}


SOLVERS = (
    ("VINES", "Vines", "Tendrils crawl over the surface, climbing, curling and branching: ivy, creepers", "OUTLINER_OB_CURVES"),
    ("BRANCH", "Branching", "Branching networks that colonise the surface: roots, veins, mycelium", "SNAP_NORMAL"),
    ("FRACTAL", "Fractal", "Fractal growth (dielectric breakdown): frost, lichen, coral, burn streaks", "FREEZE"),
    ("CELLS", "Colonies", "Many colonies grow until they meet: mould, lichen patches, scales, grains", "MESH_GRID"),
    ("WEATHER", "Weathering", "Ages the surface where it is most exposed: moss, rust, dirt, snow", "WORLD"),
)

CHANNELS = {
    "VINES": (("VINES", "Vines", "The vines themselves"), ("TIPS", "Growing Tips", "Where vines are growing right now"),
              ("AREA", "Area", "The area around the vines (leaf cover)")),
    "BRANCH": (("VEINS", "Branches", "The branch network"), ("TIPS", "Growing Tips", "Where branches are growing now"),
               ("AREA", "Area", "The area the network covers")),
    "FRACTAL": (("GROWN", "Grown", "Everything grown so far"), ("EDGE", "Growing Edge", "The newest growth")),
    "CELLS": (("COVERED", "Covered", "Everything the colonies cover"), ("WALLS", "Walls", "Where colonies meet"),
              ("CELL", "Cell Value", "A random value per colony")),
    "WEATHER": (("COVERED", "Covered", "Weathered area"), ("AMOUNT", "Amount", "Thicker where most exposed")),
}

DEFAULTS = {
    "VINES": dict(speed=0.25, width=0.006, climb=0.5, wander=0.35, curl=0.0, curl_rate=25.0, branching=2.0,
                  branch_angle=40.0, branch_length=0.6, max_length=0.0, max_branches=200, taper=0.75, arms=2,
                  max_starts=3, avoid=0.6, reach=0.06, step=0.0, seed=1),
    "BRANCH": dict(speed=0.2, width=0.012, tip_width=0.0015, attractors=3000, influence=0.25, kill=0.03,
                   jitter=0.3, climb=0.0, max_starts=2, max_nodes=30000, reach=0.05, step=0.0, seed=1),
    "FRACTAL": dict(speed=0.3, branchiness=1.2, stickiness=0.5, screening=0.002, iterations=8, thickness=0.0,
                    seed=1),
    "CELLS": dict(count=40, speed=0.12, speed_var=0.35, stagger=1.5, noise=0.4, noise_scale=0.2, wall=0.01,
                  max_size=0.0, seed=1),
    "WEATHER": dict(rate=0.5, coverage=0.7, prefer_up=1.0, prefer_down=0.0, prefer_crease=0.6, prefer_edge=0.0, noise=0.6,
                    noise_scale=0.15, spores=20, creep=0.15, softness=0.4, seed=1),
}

RUN = {"VINES": run_vines, "BRANCH": run_branch, "FRACTAL": run_fractal, "CELLS": run_cells, "WEATHER": run_weather}

PATHS = {"VINES", "BRANCH"}
