"""Camera solve from 2D tracks.

1. keyframes by parallax / track survival
2. initial pair: essential matrix with a homography degeneracy test (falls back to a tripod / nodal solve)
3. incremental: PnP + triangulation + periodic bundle adjustment with outlier rejection
4. focal length: sweep of starting values when unknown, then refined (with k1, k2) in the final adjustment
5. every frame: PnP against the solved points (motion-only), gaps interpolated
6. whole shot: every frame and every track refined together (alternating structure / motion passes),
   with optional rolling-shutter readout and per-frame focal length (zoom)"""

import math
import time

import cv2
import numpy as np

from . import ba

F35_SWEEP = (36.0, 26.0, 50.0, 18.0, 75.0)


def f_from_35(f35, W, H):
    return f35 / 36.0 * max(W, H)


def kmat(f, c):
    return np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])


def normalize(xy, intr, c):
    if abs(intr[1]) < 1e-12 and abs(intr[2]) < 1e-12:
        return (xy - c) / intr[0]
    pts = cv2.undistortPoints(xy.reshape(-1, 1, 2).astype(np.float64), kmat(intr[0], c),
                              np.array([intr[1], intr[2], 0.0, 0.0]))
    return pts.reshape(-1, 2)


def bearings(n):
    v = np.concatenate([n, np.ones((len(n), 1))], 1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def triangulate(Ra, ta, Rb, tb, na, nb):
    """Batched 2-view DLT (normalized coords). Ra (n,3,3) ... -> X (n,3)."""
    Pa = np.concatenate([Ra, ta[:, :, None]], 2)
    Pb = np.concatenate([Rb, tb[:, :, None]], 2)
    A = np.stack([na[:, :1] * Pa[:, 2] - Pa[:, 0], na[:, 1:] * Pa[:, 2] - Pa[:, 1],
                  nb[:, :1] * Pb[:, 2] - Pb[:, 0], nb[:, 1:] * Pb[:, 2] - Pb[:, 1]], 1)
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[:, -1]
    w = np.where(np.abs(Xh[:, 3:]) < 1e-12, 1e-12, Xh[:, 3:])
    return Xh[:, :3] / w


def ray_angle(Ra, ta, Rb, tb, X):
    Ca = -np.einsum("nji,nj->ni", Ra, ta)
    Cb = -np.einsum("nji,nj->ni", Rb, tb)
    a, b = X - Ca, X - Cb
    cs = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))


def depth(R, t, X):
    return np.einsum("nj,nj->n", R[:, 2], X) + t[:, 2]


def baseline_ratio(st):
    """Extent of the solved camera path relative to the median scene depth (0 for a nodal shot)."""
    fr = sorted(st["kfs"][r] for r in st["reg"])
    C = np.array([-st["R"][f].T @ st["t"][f] for f in fr])
    X = st["X"][st["has"]]
    if len(C) < 2 or not len(X):
        return 0.0
    X = X[:: max(1, len(X) // 400)]
    dep = np.median(np.linalg.norm(X[None] - C[:: max(1, len(C) // 40), None], axis=2))
    return float(2 * np.linalg.norm(C - C.mean(0), axis=1).max() / max(dep, 1e-12))


def select_keyframes(T, disp=0.03, survive=0.55, max_gap=24):
    n = T.n_frames
    size = max(T.W, T.H)
    kfs = [0]
    last = 0
    tl, xl = T.at(0)
    for f in range(1, n):
        tf, xf = T.at(f)
        com, ia, ib = np.intersect1d(tl, tf, assume_unique=True, return_indices=True)
        if len(com) < 40:
            if f - 1 > last:
                kfs.append(f - 1)
                last = f - 1
                tl, xl = T.at(last)
                com, ia, ib = np.intersect1d(tl, tf, assume_unique=True, return_indices=True)
            if len(com) < 40:
                kfs.append(f)
                last, tl, xl = f, tf, xf
                continue
        d = np.median(np.linalg.norm(xl[ia] - xf[ib], axis=1)) / size
        if d > disp or len(com) < survive * len(tl) or f - last >= max_gap:
            kfs.append(f)
            last, tl, xl = f, tf, xf
    if kfs[-1] != n - 1:
        kfs.append(n - 1)
    return kfs


class Solver:
    def __init__(self, T, focal=None, quality="BALANCED", log=None, progress=None):
        self.T = T
        self.c = np.array([(T.W - 1) / 2.0, (T.H - 1) / 2.0])
        self.focal_known = focal is not None
        self.f_init = focal if focal is not None else f_from_35(36.0, T.W, T.H)
        self.scale_px = max(1.0, max(T.W, T.H) / 1920.0)
        self.thr = 3.0 * self.scale_px
        self.min_angle = 1.0
        self.quality = quality
        self.log = log or (lambda *a: None)
        self.progress = progress or (lambda *a: None)
        self.rejected = np.zeros(len(T.tid), bool)
        self.subset = None
        self._hcache = {}
        self.zoom = False
        self.focal_trend = None

    def _intr(self, st, f):
        """Intrinsics of frame f (per-frame focal when solving a zoom)."""
        fk = st.get("fk")
        if fk is None or f not in fk:
            return st["intr"]
        return np.array([fk[f], st["intr"][1], st["intr"][2]])

    # ------------------------------------------------------------------ helpers

    def kf_obs(self, f):
        """(tids, xy, global obs idx) for frame f without rejected observations."""
        idx = self.T.obs_index(f)
        keep = ~self.rejected[idx]
        if self.subset is not None:
            keep &= self.subset[self.T.tid[idx]]
        idx = idx[keep]
        return self.T.tid[idx], self.T.xy[idx], idx

    # ------------------------------------------------------------------ initialisation

    def find_init(self, kfs, intr, pairs=None):
        best = None
        K = len(kfs)
        if pairs is None:
            pairs = [(i, j) for i in range(min(K - 1, 6)) for j in range(i + 1, min(K, i + 12))]
        rng = np.random.default_rng(1)
        broken = set()
        for i, j in pairs:
            if i in broken:
                continue
            ta, xa, _ = self.kf_obs(kfs[i])
            tb, xb, _ = self.kf_obs(kfs[j])
            com, ia, ib = np.intersect1d(ta, tb, assume_unique=True, return_indices=True)
            if len(com) < 50:
                broken.add(i)
                continue
            if len(com) > 600:
                sel = np.sort(rng.choice(len(com), 600, replace=False))
                com, ia, ib = com[sel], ia[sel], ib[sel]
            na, nb = normalize(xa[ia], intr, self.c), normalize(xb[ib], intr, self.c)
            th = 1.5 * self.scale_px / intr[0]
            E, me = cv2.findEssentialMat(na, nb, np.eye(3), cv2.RANSAC, 0.999, th)
            if E is None or me is None:
                continue
            E = E[:3]
            ne = int(me.sum())
            if ne < 40:
                continue
            key = (kfs[i], kfs[j])
            if key not in self._hcache:
                Hm, mh = cv2.findHomography(xa[ia], xb[ib], cv2.RANSAC, 1.5 * self.scale_px)
                self._hcache[key] = int(mh.sum()) / len(com) if mh is not None else 0.0
            nh = self._hcache[key] * len(com)
            if True:
                if nh > 0.92 * ne:
                    continue
                _, Rr, tr, pm = cv2.recoverPose(E, na, nb, np.eye(3), mask=me.copy())
                inl = pm.ravel() > 0
                if inl.sum() < 30:
                    continue
                ra = bearings(na[inl])
                rb = bearings(nb[inl]) @ Rr          # rays of b expressed in a's frame
                ang = np.degrees(np.arccos(np.clip((ra * rb).sum(1), -1, 1)))
                med = float(np.median(ang))
                if med < 1.0:
                    continue
                score = inl.sum() * min(med, 6.0)
                if best is None or score > best[0]:
                    best = (score, i, j, Rr, tr.ravel(), com[inl], na[inl], nb[inl], med)
        if best is None:
            return None
        # triangulate the init pair with every common track, not just the sample
        _, i, j, Rr, tr, _, _, _, med = best
        ta, xa, _ = self.kf_obs(kfs[i])
        tb, xb, _ = self.kf_obs(kfs[j])
        com, ia, ib = np.intersect1d(ta, tb, assume_unique=True, return_indices=True)
        return (best[0], i, j, Rr, tr, com, normalize(xa[ia], intr, self.c), normalize(xb[ib], intr, self.c), med)

    # ------------------------------------------------------------------ incremental solve

    def solve_keyframes(self, kfs, f0, max_kf=None, final=True, pair=None):
        T = self.T
        intr = np.array([f0, 0.0, 0.0])
        kfs = list(kfs[:max_kf]) if max_kf else list(kfs)
        init = self.find_init(kfs, intr, [pair] if pair else None)
        if init is None and pair:
            init = self.find_init(kfs, intr)
        if init is None:
            return None
        _, i, j, Rr, tr, com, na, nb, med = init
        self.init_pair = (i, j)
        nt = T.n_tracks
        X = np.zeros((nt, 3))
        has = np.zeros(nt, bool)
        R = {kfs[i]: np.eye(3), kfs[j]: Rr}
        t = {kfs[i]: np.zeros(3), kfs[j]: tr}
        I3 = np.broadcast_to(np.eye(3), (len(com), 3, 3))
        Z3 = np.zeros((len(com), 3))
        Xi = triangulate(I3, Z3, np.broadcast_to(Rr, I3.shape), np.broadcast_to(tr, Z3.shape), na, nb)
        ok = (depth(I3, Z3, Xi) > 0) & (depth(np.broadcast_to(Rr, I3.shape), np.broadcast_to(tr, Z3.shape), Xi) > 0)
        ok &= ray_angle(I3, Z3, np.broadcast_to(Rr, I3.shape), np.broadcast_to(tr, Z3.shape), Xi) > self.min_angle * 0.5
        X[com[ok]] = Xi[ok]
        has[com[ok]] = True
        reg = [i, j]
        st = dict(X=X, has=has, R=R, t=t, intr=intr, kfs=kfs, reg=reg, first=kfs[i])
        if self.zoom:
            st["fk"] = {kfs[i]: float(f0), kfs[j]: float(f0)}
        self._triangulate_new(st, kfs[j])
        self._ba(st, free_f=False)
        # grow outwards
        lo, hi = min(reg), max(reg)
        pending = [k for k in range(lo + 1, hi) if k not in reg]
        for k in pending:
            self._add(st, k)
        nxt_ba = len(reg) * 1.3
        fails = {"lo": 0, "hi": 0}
        total = len(kfs)
        while True:
            cand = []
            if lo > 0 and fails["lo"] < 3:
                cand.append(("lo", lo - 1))
            if hi < len(kfs) - 1 and fails["hi"] < 3:
                cand.append(("hi", hi + 1))
            if not cand:
                break
            side, k = max(cand, key=lambda c: self._n_corr(st, kfs[c[1]]))
            if self._add(st, k):
                fails[side] = 0
            else:
                fails[side] += 1
            if side == "lo":
                lo = k
            else:
                hi = k
            if len(st["reg"]) >= nxt_ba:
                self._ba(st, free_f=not self.focal_known and len(st["reg"]) >= 5, iters=8, tol=1e-3)
                nxt_ba = len(st["reg"]) * 1.3 + 1
            self.progress(len(st["reg"]), total)
        if final:
            self._retriangulate(st)
            free_k = len(st["reg"]) >= 8 and not self.zoom
            for rnd in range(2):
                self._ba(st, free_f=not self.focal_known, free_k=free_k, iters=30 if rnd else 12,
                         tol=1e-6 if rnd else 1e-4)
        else:
            self._ba(st, free_f=not self.focal_known)
        return st

    def _n_corr(self, st, f):
        tids, _, _ = self.kf_obs(f)
        return int(st["has"][tids].sum())

    def _pnp(self, st, f, guess=None, focal=None):
        """-> (R, t, n_inliers, rms[, focal]); with a zoom the frame's focal is refined too."""
        tids, xy, _ = self.kf_obs(f)
        m = st["has"][tids]
        if m.sum() < 12:
            return None
        obj, img = st["X"][tids[m]], xy[m]
        intr = st["intr"].copy()
        if focal is not None:
            intr[0] = focal
        K = kmat(intr[0], self.c)
        dist = np.array([intr[1], intr[2], 0.0, 0.0])
        try:
            if guess is not None:
                rv0 = cv2.Rodrigues(guess[0])[0]
                ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, K, dist, rv0.copy(), guess[1].reshape(3, 1).copy(), True,
                                                     200, self.thr, 0.999, None, cv2.SOLVEPNP_ITERATIVE)
            else:
                ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, K, dist, iterationsCount=300,
                                                     reprojectionError=self.thr, confidence=0.999,
                                                     flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            return None
        if not ok or inl is None or len(inl) < 12 or len(inl) < 0.25 * m.sum():
            return None
        inl = inl.ravel()
        rv, tv = cv2.solvePnPRefineLM(obj[inl], img[inl], K, dist, rv, tv)
        Rk, tk = cv2.Rodrigues(rv)[0], tv.ravel()
        if self.zoom:
            n = len(inl)
            R2, t2, _, _, info = ba.bundle_adjust(
                Rk[None], tk[None], obj[inl], np.zeros(n, np.int64), np.arange(n), img[inl], intr, self.c,
                fixed_cams=(), fix_points=True, iters=15, huber=1.5 * self.scale_px, fcam=np.array([intr[0]]),
                free_fcam=True)
            fz = float(info["fcam"][0])
            if np.isfinite(info["cost"]) and 0.4 * intr[0] < fz < 2.5 * intr[0]:
                Rk, tk = R2[0], t2[0]
                err = info["err"]
                return Rk, tk, len(inl), float(np.sqrt((np.minimum(err, 1e3) ** 2).mean())), fz
        proj, _ = cv2.projectPoints(obj[inl], rv, tv, K, dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - img[inl], axis=1)
        return Rk, tk, len(inl), float(np.sqrt((err ** 2).mean())), intr[0]

    def _focal_trend(self, st):
        """Relative focal change over the keyframes when each one is fitted with its own focal."""
        z, self.zoom = self.zoom, True
        fs = []
        for r in sorted(st["reg"]):
            f = st["kfs"][r]
            res = self._pnp(st, f, (st["R"][f], st["t"][f]))
            if res is not None:
                fs.append(res[4])
        self.zoom = z
        if len(fs) < 6:
            return 0.0
        fs = smooth(np.array(fs), 1.5)
        spread = float((np.percentile(fs, 90) - np.percentile(fs, 10)) / np.median(fs))
        self.log(f"focal trend over keyframes: {spread * 100:.1f}%")
        self.focal_trend = spread
        return spread

    def _add(self, st, k):
        f = st["kfs"][k]
        nb = [r for r in st["reg"]]
        near = min(nb, key=lambda r: abs(r - k))
        fn = st["kfs"][near]
        fg = st["fk"][fn] if "fk" in st else None
        res = self._pnp(st, f, focal=fg) or self._pnp(st, f, (st["R"][fn], st["t"][fn]), focal=fg)
        if res is None:
            return False
        st["R"][f], st["t"][f] = res[0], res[1]
        if "fk" in st:
            st["fk"][f] = res[4]
        st["reg"].append(k)
        self._triangulate_new(st, f)
        return True

    def _triangulate_new(self, st, f):
        T, kfs = self.T, st["kfs"]
        tids, xy, _ = self.kf_obs(f)
        need = ~st["has"][tids]
        cand_t, cand_xy = tids[need], xy[need]
        if not len(cand_t):
            return
        kf_idx = kfs.index(f)
        others = sorted((r for r in st["reg"] if kfs[r] != f), key=lambda r: -abs(r - kf_idx))
        intr = self._intr(st, f)
        nf = normalize(cand_xy, intr, self.c)
        Rf, tf_ = st["R"][f], st["t"][f]
        remaining = np.ones(len(cand_t), bool)
        for r in others:
            if abs(r - kf_idx) > 40 or not remaining.any():
                continue
            g = kfs[r]
            tg, xg, _ = self.kf_obs(g)
            com, ia, ib = np.intersect1d(cand_t, tg, assume_unique=True, return_indices=True)
            sel = remaining[ia]
            ia, ib = ia[sel], ib[sel]
            if not len(ia):
                continue
            intr_g = self._intr(st, g)
            ng = normalize(xg[ib], intr_g, self.c)
            n = len(ia)
            Ra = np.broadcast_to(Rf, (n, 3, 3))
            ta = np.broadcast_to(tf_, (n, 3))
            Rb = np.broadcast_to(st["R"][g], (n, 3, 3))
            tb = np.broadcast_to(st["t"][g], (n, 3))
            Xn = triangulate(Ra, ta, Rb, tb, nf[ia], ng)
            ok = (depth(Ra, ta, Xn) > 0) & (depth(Rb, tb, Xn) > 0) & (ray_angle(Ra, ta, Rb, tb, Xn) > self.min_angle)
            ua, _ = ba.project(Ra, ta, Xn, intr, self.c)
            ub, _ = ba.project(Rb, tb, Xn, intr_g, self.c)
            ok &= (np.linalg.norm(ua - cand_xy[ia], axis=1) < 2 * self.thr) & \
                  (np.linalg.norm(ub - xg[ib], axis=1) < 2 * self.thr)
            st["X"][cand_t[ia[ok]]] = Xn[ok]
            st["has"][cand_t[ia[ok]]] = True
            remaining[ia[ok]] = False

    def _retriangulate(self, st):
        for r in sorted(st["reg"]):
            self._triangulate_new(st, st["kfs"][r])

    def _ba(self, st, free_f=False, free_k=False, iters=20, tol=1e-6):
        frames = sorted(st["kfs"][r] for r in st["reg"])
        fidx = {f: i for i, f in enumerate(frames)}
        cams, pts, obs, gidx = [], [], [], []
        for f in frames:
            tids, xy, idx = self.kf_obs(f)
            m = st["has"][tids]
            cams.append(np.full(m.sum(), fidx[f]))
            pts.append(tids[m])
            obs.append(xy[m])
            gidx.append(idx[m])
        cam, ptg, ob, gi = map(np.concatenate, (cams, pts, obs, gidx))
        used, pt = np.unique(ptg, return_inverse=True)
        Rm = np.stack([st["R"][f] for f in frames])
        tm = np.stack([st["t"][f] for f in frames])
        Xm = st["X"][used]
        first = fidx[st["first"]] if st["first"] in fidx else 0
        prior = (st["intr"][0], 0.5 * st["intr"][0], 0.25)
        fc = np.array([st["fk"][f] for f in frames]) if "fk" in st else None
        R2, t2, X2, intr2, info = ba.bundle_adjust(
            Rm, tm, Xm, cam, pt, ob, st["intr"], self.c, fixed_cams=(first,),
            free_intr=(free_f, free_k, free_k), iters=iters, huber=self.scale_px * 1.5, intr_prior=prior, tol=tol,
            fcam=fc, free_fcam=fc is not None)
        if not np.isfinite(info["cost"]) or intr2[0] <= 0:
            return
        for f, i in fidx.items():
            st["R"][f], st["t"][f] = R2[i], t2[i]
            if fc is not None:
                st["fk"][f] = float(info["fcam"][i])
        if fc is not None:
            intr2[0] = float(np.median(info["fcam"]))
        st["X"][used] = X2
        st["intr"] = intr2
        bad = info["err"] > 2 * self.thr
        self.rejected[gi[bad]] = True
        # points left with < 2 observations are dropped
        good_cnt = np.bincount(pt[~bad], minlength=len(used))
        st["has"][used[good_cnt < 2]] = False
        ok = ~bad
        st["rms"] = float(np.sqrt((info["err"][ok] ** 2).mean())) if ok.any() else float("nan")
        st["n_obs"] = int(ok.sum())
        st["cost"] = float(info["cost"]) / max(1, len(ob))

    # ------------------------------------------------------------------ tripod / nodal

    def solve_tripod(self, kfs, f0):
        T = self.T
        intr = np.array([f0, 0.0, 0.0])
        R = {kfs[0]: np.eye(3)}
        for a, b in zip(kfs[:-1], kfs[1:]):
            ta, xa, _ = self.kf_obs(a)
            tb, xb, _ = self.kf_obs(b)
            com, ia, ib = np.intersect1d(ta, tb, assume_unique=True, return_indices=True)
            Rr = np.eye(3)
            if len(com) >= 8:
                na, nb = normalize(xa[ia], intr, self.c), normalize(xb[ib], intr, self.c)
                Hm, _ = cv2.findHomography(na, nb, cv2.RANSAC, 2.0 * self.scale_px / f0)
                if Hm is not None:
                    U, _, Vt = np.linalg.svd(Hm)
                    Rr = U @ Vt
                    if np.linalg.det(Rr) < 0:
                        Rr = -Rr
            R[b] = Rr @ R[a]
        X = np.zeros((T.n_tracks, 3))
        cnt = np.zeros(T.n_tracks)
        for f in kfs:
            tids, xy, _ = self.kf_obs(f)
            X[tids] += bearings(normalize(xy, intr, self.c)) @ R[f]
            cnt[tids] += 1
        has = cnt >= 2
        X[has] = X[has] / np.linalg.norm(X[has], axis=1, keepdims=True) * 10.0
        st = dict(X=X, has=has, R=R, t={f: np.zeros(3) for f in kfs}, intr=intr, kfs=list(kfs),
                  reg=list(range(len(kfs))), first=kfs[0], tripod=True)
        frames = list(kfs)
        for rnd in range(3):
            fidx = {f: i for i, f in enumerate(frames)}
            cams, pts, obs, gidx = [], [], [], []
            for f in frames:
                tids, xy, idx = self.kf_obs(f)
                m = st["has"][tids]
                cams.append(np.full(m.sum(), fidx[f]))
                pts.append(tids[m])
                obs.append(xy[m])
                gidx.append(idx[m])
            cam, ptg, ob, gi = map(np.concatenate, (cams, pts, obs, gidx))
            used, pt = np.unique(ptg, return_inverse=True)
            free_f = not self.focal_known
            R2, t2, X2, intr2, info = ba.bundle_adjust(
                np.stack([R[f] for f in frames]), np.zeros((len(frames), 3)), X[used], cam, pt, ob, st["intr"],
                self.c, fixed_cams=(0,), free_intr=(free_f, rnd == 2 and len(frames) >= 8, rnd == 2 and len(frames) >= 8),
                fix_t=True, iters=30, huber=self.scale_px * 1.5, intr_prior=(st["intr"][0], 0.6 * st["intr"][0], 0.25))
            for f, i in fidx.items():
                R[f] = R2[i]
            X[used] = X2 / np.linalg.norm(X2, axis=1, keepdims=True) * 10.0
            st["intr"] = intr2
            bad = info["err"] > 2 * self.thr
            self.rejected[gi[bad]] = True
            ok = ~bad
            st["rms"] = float(np.sqrt((info["err"][ok] ** 2).mean())) if ok.any() else float("nan")
            st["cost"] = float(info["cost"]) / max(1, len(ob))
        return st

    def _rot_only(self, st, f, Rguess):
        tids, xy, _ = self.kf_obs(f)
        m = st["has"][tids]
        if m.sum() < 8:
            return None
        D = st["X"][tids[m]]
        D = D / np.linalg.norm(D, axis=1, keepdims=True)
        B = bearings(normalize(xy[m], st["intr"], self.c))
        w = np.ones(len(B))
        Rk = Rguess
        for _ in range(4):
            Hm = (B * w[:, None]).T @ D
            U, _, Vt = np.linalg.svd(Hm)
            S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
            Rk = U @ S @ Vt
            err = np.linalg.norm(D @ Rk.T - B, axis=1) * st["intr"][0]
            w = (err < 2 * self.thr).astype(float)
            if w.sum() < 8:
                return None
        return Rk, float(np.sqrt((err[w > 0] ** 2).mean()))

    # ------------------------------------------------------------------ main

    def run(self, mode="AUTO", lens="FIXED"):
        """lens: FIXED, ZOOM or AUTO (fixed, with a per-frame focal solve tried when the fixed one fits poorly)."""
        self.zoom = lens == "ZOOM"
        T = self.T
        t0 = time.time()
        disp = {"FAST": 0.04, "BALANCED": 0.03, "BEST": 0.022}[self.quality]
        kfs = select_keyframes(T, disp=disp)
        self.log(f"keyframes {len(kfs)} of {T.n_frames}")
        f0 = self.f_init
        st = None
        weak = True
        if mode != "TRIPOD":
            if not self.focal_known:
                best = None
                rs = np.random.default_rng(5)
                self.subset = rs.random(T.n_tracks) < min(1.0, 900.0 / max(1, T.n_tracks) * 3)
                pair = None
                for f35 in F35_SWEEP:
                    self.rejected[:] = False
                    s = self.solve_keyframes(kfs, f_from_35(f35, T.W, T.H), max_kf=16, final=False, pair=pair)
                    pair = getattr(self, "init_pair", None)
                    if s is None or len(s["reg"]) < 0.6 * min(16, len(kfs)):
                        continue
                    score = s.get("cost", 1e9) * (1 + 0.5 * (1 - len(s["reg"]) / min(16, len(kfs))))
                    self.log(f"focal sweep {f35:.0f}mm -> f {s['intr'][0] * 36 / max(T.W, T.H):.1f}mm "
                             f"rms {s.get('rms', 0):.3f} score {score:.3f}")
                    good = s.get("rms", 9) < 0.8 * self.scale_px
                    if best is not None and good and best[2] and abs(s["intr"][0] / best[1] - 1) < 0.02:
                        if score < best[0]:
                            best = (score, s["intr"][0], good)
                        break
                    if best is None or score < best[0]:
                        best = (score, s["intr"][0], good)
                self.subset = None
                if best is not None:
                    f0 = best[1]
            self.rejected[:] = False
            self.progress(0, 1, "solve")
            st = self.solve_keyframes(kfs, f0)
            if lens == "AUTO" and not self.focal_known and st is not None and (
                    len(st["reg"]) < 0.8 * len(kfs) or self._focal_trend(st) > 0.008):
                rej = self.rejected.copy()
                self.rejected[:] = False
                self.zoom = True
                zs = self.solve_keyframes(kfs, f0)
                ok = zs is not None and len(zs["reg"]) >= len(st["reg"]) * 0.9
                if ok:
                    fz = np.array(list(zs["fk"].values()))
                    spread = (np.percentile(fz, 95) - np.percentile(fz, 5)) / np.median(fz)
                    self.log(f"zoom solve: rms {zs['rms']:.3f}px vs fixed {st['rms']:.3f}px, "
                             f"focal {fz.min():.0f}-{fz.max():.0f}px")
                    ok = zs["rms"] < 0.8 * st["rms"] and spread > 0.03
                if ok:
                    st = zs
                else:
                    self.zoom = False
                    self.rejected[:] = rej
            weak = st is None
            if st is not None:
                base = baseline_ratio(st)
                self.log(f"free solve: {len(st['reg'])}/{len(kfs)} keyframes, {int(st['has'].sum())} points, "
                         f"baseline/depth {base:.3f}")
                weak = len(st["reg"]) < 0.5 * len(kfs) or base < 0.05
        if mode == "AUTO" and weak:
            free = st
            free_rej = self.rejected.copy()
            self.rejected[:] = False
            trip = self.solve_tripod(kfs, f0)
            self.log(f"tripod check: rms {trip.get('rms', 0):.3f}px")
            if free is None or trip.get("rms", 1e9) < 1.5 * max(free.get("rms", 1e9), 0.3 * self.scale_px):
                self.log("tripod / nodal solve")
                st = trip
            else:
                st = free
                self.rejected[:] = free_rej
        elif st is None:
            if mode == "FREE":
                raise RuntimeError("Not enough parallax to solve camera motion (try Tripod mode)")
            self.log("tripod / nodal solve")
            self.rejected[:] = False
            st = self.solve_tripod(kfs, f0)
        self.log(f"keyframe solve {time.time() - t0:.2f}s  f={st['intr'][0]:.1f}px k1={st['intr'][1]:.4f} "
                 f"k2={st['intr'][2]:.4f} rms={st.get('rms', 0):.3f}px")
        return self.all_frames(st)

    def all_frames(self, st):
        T = self.T
        n = T.n_frames
        Rs = np.zeros((n, 3, 3))
        ts = np.zeros((n, 3))
        valid = np.zeros(n, bool)
        err = np.full(n, np.nan)
        solved = {st["kfs"][r] for r in st["reg"]}
        tripod = st.get("tripod", False)
        fk = st.get("fk")
        fl = np.full(n, float(st["intr"][0]))
        for f in solved:
            Rs[f], ts[f], valid[f] = st["R"][f], st["t"][f], True
            if fk is not None:
                fl[f] = fk[f]
        order = sorted(solved)
        if not order:
            raise RuntimeError("Camera solve failed")
        start = order[0]
        seq = list(range(start, n)) + list(range(start - 1, -1, -1))
        prev = None
        for f in seq:
            if f == start - 1:
                prev = None
            near = f if valid[f] and f in solved else None
            g = prev if prev is not None else min(order, key=lambda k: abs(k - f))
            guess_R, guess_t = Rs[g], ts[g]
            if tripod:
                res = self._rot_only(st, f, guess_R)
                if res is not None:
                    Rs[f], ts[f], valid[f], err[f] = res[0], np.zeros(3), True, res[1]
            else:
                res = self._pnp(st, f, (guess_R, guess_t), focal=fl[g] if fk is not None else None)
                if res is not None:
                    Rs[f], ts[f], valid[f], err[f] = res[0], res[1], True, res[3]
                    if fk is not None:
                        fl[f] = res[4]
                elif near is None:
                    valid[f] = False
            if valid[f]:
                prev = f
            if f % 20 == 0:
                self.progress(f, n, "frames")
        _fill_gaps(Rs, ts, valid)
        if fk is not None and valid.any():
            idx = np.nonzero(valid)[0]
            fl = np.interp(np.arange(n), idx, fl[idx])
        ok = np.isfinite(err)
        return dict(R=Rs, t=ts, valid=valid, frame_err=err, X=st["X"], has=st["has"], intr=st["intr"],
                    c=self.c, kfs=np.array(sorted(solved)), tripod=tripod,
                    fcam=fl if fk is not None else None, zoom=fk is not None,
                    rms=float(np.sqrt(np.nanmean(err[ok] ** 2))) if ok.any() else float("nan"))


# ---------------------------------------------------------------------- whole-shot refinement

def velocities(R, t):
    """Per-frame angular velocity (camera frame, rad/frame) and centre velocity (world, units/frame)."""
    n = len(R)
    C = -np.einsum("nji,nj->ni", R, t)
    w = np.zeros((n, 3))
    if n < 2:
        return w, np.zeros((n, 3))
    a = np.r_[0, np.arange(n - 2), n - 2]
    b = np.r_[1, np.arange(2, n), n - 1]
    rel = R[b] @ R[a].transpose(0, 2, 1)
    for k in range(n):
        w[k] = cv2.Rodrigues(rel[k])[0].ravel()
    span = (b - a)[:, None].astype(float)
    return w / span, (C[b] - C[a]) / span


def smooth(v, sigma):
    if sigma <= 0 or len(v) < 3:
        return v.copy()
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(v, r, mode="edge")
    return np.convolve(p, k, mode="valid")


class ShotRefiner:
    """Joint refinement of every frame of the shot. All observations of the valid frames take part;
    cameras and points are refined alternately (each pass is exact and cheap: points are independent
    given cameras, cameras are independent given points), intrinsics are shared or per frame."""

    def __init__(self, solver, res, lens="FIXED", log=None, max_per_frame=None):
        self.S, self.T = solver, solver.T
        self.log = log or solver.log
        T = self.T
        self.res = res
        self.n = T.n_frames
        self.R, self.t = res["R"].copy(), res["t"].copy()
        self.valid = res["valid"].copy()
        self.intr = np.array(res["intr"], np.float64)
        self.fcam = np.full(self.n, self.intr[0]) if res.get("fcam") is None else np.array(res["fcam"], np.float64)
        self.zoom = lens == "ZOOM" or bool(res.get("zoom"))
        self.tripod = bool(res.get("tripod"))
        self.X, self.has = res["X"].copy(), res["has"].copy()
        self.rs = 0.0
        self.c, self.thr, self.scale = solver.c, solver.thr, solver.scale_px
        frames = np.nonzero(self.valid)[0]
        idx = np.concatenate([T.obs_index(f) for f in frames]) if len(frames) else np.zeros(0, np.int64)
        if max_per_frame and len(idx):
            # keep the longest tracks of every frame: they carry the best-determined points
            length = np.bincount(T.tid, minlength=T.n_tracks)[T.tid[idx]]
            o = np.lexsort((-length, T.frame[idx]))
            fr = T.frame[idx][o]
            rank = np.arange(len(o)) - np.searchsorted(fr, fr)
            idx = np.sort(idx[o[rank < max_per_frame]])
        self.all_idx = idx
        self.bad = np.zeros(len(idx), bool)

    # -------------------------------------------------------------- observations

    def _obs(self, frame_sel=None, track_sel=None):
        T = self.T
        idx, bad = self.all_idx, self.bad
        m = ~bad & self.has[T.tid[idx]] & self.valid[T.frame[idx]]
        if frame_sel is not None:
            m &= frame_sel[T.frame[idx]]
        if track_sel is not None:
            m &= track_sel[T.tid[idx]]
        return np.nonzero(m)[0]

    def _rs_fn(self, fr, y):
        w, v = velocities(self.R, self.t)
        s_o = y / self.T.H - 0.5
        wo = s_o[:, None] * w[fr]
        vo = np.zeros((len(fr), 3)) if self.tripod else s_o[:, None] * v[fr]
        return lambda rs: (ba.expmap(rs * wo), rs * vo)

    # -------------------------------------------------------------- triangulation of every long track

    def triangulate_missing(self, min_len=4):
        T, S = self.T, self.S
        if self.tripod:
            return 0
        idx = self.all_idx[~self.bad]
        idx = idx[~self.has[T.tid[idx]] & self.valid[T.frame[idx]]]
        if not len(idx):
            return 0
        tid, fr, xy = T.tid[idx], T.frame[idx], T.xy[idx]
        o = np.lexsort((fr, tid))
        tid, fr, xy = tid[o], fr[o], xy[o]
        starts = np.r_[0, np.nonzero(np.diff(tid))[0] + 1]
        ends = np.r_[starts[1:], len(tid)]
        long = (ends - starts) >= min_len
        a, b = starts[long], ends[long] - 1
        if not len(a):
            return 0
        fa, fb = fr[a], fr[b]
        na = np.stack([normalize(xy[i:i + 1], [self.fcam[f], self.intr[1], self.intr[2]], self.c)[0]
                       for i, f in zip(a, fa)])
        nb = np.stack([normalize(xy[i:i + 1], [self.fcam[f], self.intr[1], self.intr[2]], self.c)[0]
                       for i, f in zip(b, fb)])
        Ra, ta, Rb, tb = self.R[fa], self.t[fa], self.R[fb], self.t[fb]
        Xn = triangulate(Ra, ta, Rb, tb, na, nb)
        ok = (depth(Ra, ta, Xn) > 0) & (depth(Rb, tb, Xn) > 0) & (ray_angle(Ra, ta, Rb, tb, Xn) > S.min_angle)
        ids = tid[a[ok]]
        self.X[ids] = Xn[ok]
        self.has[ids] = True
        return int(ok.sum())

    # -------------------------------------------------------------- passes

    def _pack(self, sel):
        T = self.T
        gi = self.all_idx[sel]
        fr, tid, ob = T.frame[gi], T.tid[gi], T.xy[gi]
        frames, cam = np.unique(fr, return_inverse=True)
        used, pt = np.unique(tid, return_inverse=True)
        return frames, cam, used, pt, ob, fr

    def _pass(self, sel, structure, free_f, free_k, iters, rs=None, free_rs=False):
        rs = self.rs if rs is None else rs
        frames, cam, used, pt, ob, fr = self._pack(sel)
        rs_fn = self._rs_fn(fr, ob[:, 1]) if (rs or free_rs) else None
        fc = self.fcam[frames] if self.zoom else None
        prior = None
        if self.zoom and not structure:
            n_k = np.bincount(cam, minlength=len(frames)).astype(float)
            tgt = smooth(self.fcam, 2.0)[frames]
            prior = (tgt, 0.02 * n_k / (0.01 * tgt) ** 2)
        hub = self.scale * 1.5
        ip = (self.intr[0], 0.5 * self.intr[0], 0.25)
        R2, t2, X2, intr2, info = ba.bundle_adjust(
            self.R[frames], self.t[frames], self.X[used], cam, pt, ob, self.intr, self.c,
            fixed_cams=np.arange(len(frames)) if structure else (),
            free_intr=(False, False, False) if structure else (free_f and not self.zoom, free_k, free_k),
            fix_t=self.tripod and not structure, fix_points=not structure, iters=iters, huber=hub, intr_prior=ip,
            tol=1e-5, fcam=fc, free_fcam=self.zoom and not structure and free_f, fcam_prior=prior,
            rs_fn=rs_fn, rs=rs, free_rs=free_rs and not structure)
        if not np.isfinite(info["cost"]):
            return None
        if structure:
            if self.tripod:
                X2 = X2 / np.maximum(np.linalg.norm(X2, axis=1, keepdims=True), 1e-9) * 10.0
            self.X[used] = X2
        else:
            self.R[frames], self.t[frames], self.intr = R2, t2, intr2
            if self.zoom and info["fcam"] is not None:
                self.fcam[frames] = info["fcam"]
            else:
                self.fcam[:] = intr2[0]
            if free_rs:
                self.rs = float(np.clip(info["rs"], -1.0, 1.5))
        return info, sel, cam, frames

    def cost(self, sel, rs):
        frames, cam, used, pt, ob, fr = self._pack(sel)
        E, b = self._rs_fn(fr, ob[:, 1])(rs) if rs else (None, None)
        fc = self.fcam[frames] if self.zoom else None
        u, Z = ba.observe(self.R[frames], self.t[frames], self.X[used], cam, pt, self.intr, self.c, fc, E, b)
        e = np.linalg.norm(u - ob, axis=1)
        h = self.scale * 1.5
        rho = np.where(e <= h, e * e, 2 * h * e - h * h)
        return float(np.where(Z > 0, rho, 4 * h * h).mean()), e

    def round(self, free_f, free_k, sel=None, rs=None, s_iters=3, m_iters=4, reject=True, free_rs=False):
        sel = self._obs() if sel is None else sel
        if not len(sel):
            return
        self._pass(sel, True, False, False, s_iters, rs)
        r = self._pass(sel, False, free_f, free_k, m_iters, rs, free_rs)
        if r is not None and reject:
            info = r[0]
            bad = info["err"] > 2 * self.thr
            self.bad[sel[bad]] = True
            good = sel[~bad]
            cnt = np.bincount(self.T.tid[self.all_idx[good]], minlength=self.T.n_tracks)
            self.has &= cnt >= 2

    # -------------------------------------------------------------- rolling shutter

    def _subset(self, max_tracks=2000, max_frames=None):
        frames = np.nonzero(self.valid)[0]
        fsel = None
        if max_frames and len(frames) > max_frames:
            fsel = np.zeros(self.n, bool)
            fsel[frames[::int(math.ceil(len(frames) / max_frames))]] = True
        rng = np.random.default_rng(3)
        tsel = rng.random(self.T.n_tracks) < min(1.0, max_tracks / max(1, self.has.sum()))
        return self._obs(fsel, tsel)

    def _save(self):
        return (self.R.copy(), self.t.copy(), self.X.copy(), self.intr.copy(), self.fcam.copy(), self.rs, self.zoom)

    def _load(self, st):
        self.R, self.t, self.X, self.intr, self.fcam = (a.copy() for a in st[:5])
        self.rs, self.zoom = st[5], st[6]

    def joint(self, sel, free_f, free_k, free_rs=False, iters=20, rs=None):
        """Cameras, points, intrinsics (and readout) together on a frame / track subset."""
        rs = self.rs if rs is None else rs
        frames, cam, used, pt, ob, fr = self._pack(sel)
        rs_fn = self._rs_fn(fr, ob[:, 1]) if (rs or free_rs) else None
        fc = self.fcam[frames] if self.zoom else None
        ip = (self.intr[0], 0.5 * self.intr[0], 0.25)
        R2, t2, X2, intr2, info = ba.bundle_adjust(
            self.R[frames], self.t[frames], self.X[used], cam, pt, ob, self.intr, self.c, fixed_cams=(0,),
            free_intr=(free_f and not self.zoom, free_k, free_k), fix_t=self.tripod, iters=iters,
            huber=self.scale * 1.5, intr_prior=ip, tol=1e-6, fcam=fc, free_fcam=self.zoom and free_f,
            rs_fn=rs_fn, rs=rs, free_rs=free_rs)
        if not np.isfinite(info["cost"]):
            return None
        if self.tripod:
            X2 = X2 / np.maximum(np.linalg.norm(X2, axis=1, keepdims=True), 1e-9) * 10.0
        self.R[frames], self.t[frames], self.X[used], self.intr = R2, t2, X2, intr2
        if self.zoom and info["fcam"] is not None:
            self.fcam = np.interp(np.arange(self.n), frames, info["fcam"])
        elif not self.zoom:
            self.fcam[:] = intr2[0]
        if free_rs:
            self.rs = float(np.clip(info["rs"], -1.0, 1.5))
        return info

    def _spread(self, tsel, free_f, free_k):
        """Brings every frame onto the joint solution (motion with the subset points), then all points."""
        sel = self._obs(None, tsel)
        self._pass(sel, False, free_f, False, 6)
        self._pass(self._obs(), True, False, False, 4)

    def global_step(self, free_f, free_k, free_rs=False, rs=None, rounds=2):
        sel = self._subset(2000, 60)
        if len(sel) < 300:
            return None
        info = None
        for _ in range(rounds):
            info = self.joint(sel, free_f, free_k, free_rs, 20, rs)
        tsel = np.zeros(self.T.n_tracks, bool)
        tsel[self.T.tid[self.all_idx[sel]]] = True
        self._spread(tsel, free_f, free_k)
        return info

    def estimate_rs(self, free_f, free_k):
        """Readout time as a fraction of the frame interval (rows top->bottom); 0 = global shutter.
        Leaves the state on the rolling-shutter solution when one is accepted."""
        if self.valid.sum() < 10:
            return 0.0
        sel = self._subset(2000, 60)
        if len(sel) < 500:
            return 0.0
        st = self._save()
        for _ in range(2):
            self.joint(sel, free_f, free_k, False, 20, 0.0)
        c0 = self.cost(sel, 0.0)[0]
        self._load(st)
        self.rs = 0.0
        for _ in range(3):
            self.joint(sel, free_f, free_k, True, 20)
        est = self.rs
        c1 = self.cost(sel, est)[0]
        gain = 1 - c1 / max(c0, 1e-12)
        self.log(f"rolling shutter: readout {est:+.3f} frame, cost {c0:.4f} -> {c1:.4f} ({gain * 100:.1f}%)")
        if gain > 0.02 and abs(est) > 0.03:
            tsel = np.zeros(self.T.n_tracks, bool)
            tsel[self.T.tid[self.all_idx[sel]]] = True
            self._spread(tsel, free_f, free_k)
            return est
        self._load(st)
        return 0.0

    # -------------------------------------------------------------- zoom detection

    def zoom_test(self):
        """Per-frame focal on a track subset; True if the lens clearly changes over the shot."""
        if self.valid.sum() < 10:
            return False
        sel = self._subset(1500)
        if len(sel) < 500:
            return False
        st = self._save()
        for _ in range(2):
            self.round(False, False, sel, None, 2, 3, reject=False)
        c0 = self.cost(sel, self.rs)[0]
        self.zoom = True
        for _ in range(2):
            self.round(True, False, sel, None, 2, 3, reject=False)
        c1 = self.cost(sel, self.rs)[0]
        frames = np.nonzero(self.valid)[0]
        f = smooth(self.fcam[frames], 3.0)
        lo, hi = np.percentile(f, [5, 95])
        spread = (hi - lo) / np.median(f)
        gain = 1 - c1 / max(c0, 1e-12)
        self.log(f"zoom test: focal {lo:.0f}-{hi:.0f}px ({spread * 100:.1f}%), cost gain {gain * 100:.1f}%")
        zoom = spread > 0.025 and gain > 0.05
        fc = self.fcam.copy()
        self._load(st)
        if zoom:
            self.zoom, self.fcam = True, fc
        return zoom

    # -------------------------------------------------------------- main

    def run(self, rs_mode="AUTO", rs_value=0.0, lens="AUTO", rounds=4):
        t0 = time.time()
        free_f, free_k = not self.S.focal_known or self.zoom, not self.zoom
        added = self.triangulate_missing()
        sel = self._obs()
        c_start = self.cost(sel, 0.0)[0] if len(sel) else 0.0
        self.log(f"whole shot: {int(self.valid.sum())} frames, {len(sel)} observations, +{added} points")
        self.round(free_f, free_k)
        trend = self.S.focal_trend
        if lens == "AUTO" and not self.zoom and (trend is None or trend > 0.004) and self.zoom_test() \
                and not self.tripod:
            # the fixed-lens solve is the wrong starting point for a zoom: start over per frame
            out = dict(self.res)
            out["restart_zoom"] = True
            return out
        if rs_mode == "AUTO":
            self.rs = self.estimate_rs(free_f, free_k)
        else:
            self.rs = float(rs_value) if rs_mode == "MANUAL" else 0.0
            self.global_step(free_f, free_k)
        for _ in range(max(0, rounds - 1)):
            self.round(free_f, free_k)
        self.triangulate_missing()
        self.round(free_f, free_k, m_iters=8)
        sel = self._obs()
        cst, e = self.cost(sel, self.rs)
        fr = self.T.frame[self.all_idx[sel]]
        cnt = np.bincount(fr, minlength=self.n)
        se = np.bincount(fr, weights=np.minimum(e, 2 * self.thr) ** 2, minlength=self.n)
        err = np.where(cnt > 0, np.sqrt(se / np.maximum(cnt, 1)), np.nan)
        err[~self.valid] = np.nan
        self.log(f"whole shot {time.time() - t0:.2f}s  cost {c_start:.4f} -> {cst:.4f}  points {int(self.has.sum())}  "
                 f"f={np.median(self.fcam[self.valid]):.1f}px{' (zoom)' if self.zoom else ''}  k1={self.intr[1]:.4f}")
        R, t = self.R.copy(), self.t.copy()
        _fill_gaps(R, t, self.valid)
        out = dict(self.res)
        ok = np.isfinite(err)
        out.update(R=R, t=t, frame_err=err, X=self.X, has=self.has, intr=self.intr, rolling_shutter=self.rs,
                   fcam=self.fcam.copy() if self.zoom else None, zoom=self.zoom,
                   obs_count=np.bincount(self.T.tid[self.all_idx[sel]], minlength=self.T.n_tracks),
                   rms=float(np.sqrt(np.nanmean(err[ok] ** 2))) if ok.any() else float("nan"))
        return out


def _slerp(Ra, Rb, a):
    rel = Rb @ Ra.T
    w = cv2.Rodrigues(rel)[0].ravel()
    return cv2.Rodrigues(w * a)[0] @ Ra


def _fill_gaps(Rs, ts, valid):
    n = len(valid)
    idx = np.nonzero(valid)[0]
    if not len(idx):
        return
    for f in range(n):
        if valid[f]:
            continue
        lo = idx[idx < f]
        hi = idx[idx > f]
        if not len(lo):
            Rs[f], ts[f] = Rs[hi[0]], ts[hi[0]]
        elif not len(hi):
            Rs[f], ts[f] = Rs[lo[-1]], ts[lo[-1]]
        else:
            a, b = lo[-1], hi[0]
            u = (f - a) / (b - a)
            Rs[f] = _slerp(Rs[a], Rs[b], u)
            Ca = -Rs[a].T @ ts[a]
            Cb = -Rs[b].T @ ts[b]
            ts[f] = -Rs[f] @ (Ca + (Cb - Ca) * u)
