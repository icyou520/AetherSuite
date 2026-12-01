"""Sparse bundle adjustment: Levenberg-Marquardt with a Schur complement on the points.

Camera model (OpenCV axes: x right, y down, z forward):
    Xc = R X + t,   x = Xc.xy / Xc.z,   d = 1 + k1 r^2 + k2 r^4,   u = f d x + c
Rotations are updated by left-multiplication with exp([dw]x). Shared intrinsics f, k1, k2 are optional
parameters; the principal point stays at the image centre. Huber-robust (IRLS).

Optional per-camera focal lengths (zoom) and per-observation pose offsets for rolling shutter:
    Xc = E_o (R (X - b_o) + t)      E_o = exp(dt_o w_cam), b_o = dt_o v_cam   (w, v: camera velocities)"""

import numpy as np


def skew(v):
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1),
                     np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def expmap(w):
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    K = skew(w)
    small = th < 1e-10
    ths = np.where(small, 1.0, th)
    A = np.where(small, 1.0, np.sin(ths) / ths)
    B = np.where(small, 0.5, (1 - np.cos(ths)) / ths ** 2)
    return np.eye(3) + A * K + B * (K @ K)


def project(R, t, X, intr, c):
    """Points X (n,3) with per-point R (n,3,3), t (n,3) -> pixels (n,2), depth (n,)."""
    Xc = np.einsum("nij,nj->ni", R, X) + t
    Z = Xc[:, 2]
    Zs = np.where(np.abs(Z) < 1e-9, 1e-9, Z)
    x = Xc[:, :2] / Zs[:, None]
    r2 = (x * x).sum(1)
    d = 1 + intr[1] * r2 + intr[2] * r2 * r2
    return intr[0] * d[:, None] * x + c, Z


def residuals(R, t, X, cam, pt, obs, intr, c):
    u, Z = project(R[cam], t[cam], X[pt], intr, c)
    return u - obs, Z


def _pairs(pt, n_pts):
    order = np.argsort(pt, kind="stable")
    counts = np.bincount(pt, minlength=n_pts)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    A, B = [], []
    for k in np.unique(counts):
        if k == 0:
            continue
        ps = np.nonzero(counts == k)[0]
        ids = order[starts[ps][:, None] + np.arange(k)[None]]
        A.append(np.repeat(ids, k, axis=1).ravel())
        B.append(np.tile(ids, (1, k)).ravel())
    if not A:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(A), np.concatenate(B)


class _Groups:
    """Fast segment sums of per-observation rows into bins (bins may be empty)."""

    def __init__(self, idx, n):
        self.order = np.argsort(idx, kind="stable")
        s = idx[self.order]
        self.bins, self.starts = np.unique(s, return_index=True)
        self.n = n

    def sum(self, vals):
        out = np.zeros((self.n,) + vals.shape[1:])
        if len(self.starts):
            out[self.bins] = np.add.reduceat(vals[self.order], self.starts, axis=0)
        return out


def observe(R, t, X, cam, pt, intr, c, fcam=None, rsE=None, rsb=None):
    """Projection of every observation -> (u (N,2), depth (N,))."""
    Xp = X[pt] if rsb is None else X[pt] - rsb
    Xc = np.einsum("nij,nj->ni", R[cam], Xp) + t[cam]
    if rsE is not None:
        Xc = np.einsum("nij,nj->ni", rsE, Xc)
    Z = Xc[:, 2]
    Zs = np.where(np.abs(Z) < 1e-9, 1e-9, Z)
    x = Xc[:, :2] / Zs[:, None]
    r2 = (x * x).sum(1)
    d = 1 + intr[1] * r2 + intr[2] * r2 * r2
    f = intr[0] if fcam is None else fcam[cam][:, None]
    return f * d[:, None] * x + c, Z


def bundle_adjust(R, t, X, cam, pt, obs, intr, c, fixed_cams=(0,), free_intr=(False, False, False),
                  fix_t=False, fix_points=False, iters=25, huber=2.0, intr_prior=None, point_ok=None, tol=1e-6,
                  fcam=None, free_fcam=False, fcam_prior=None, rsE=None, rsb=None, rs_fn=None, rs=0.0, free_rs=False):
    """Refines R (C,3,3), t (C,3), X (P,3) and the free intrinsics; returns (R, t, X, intr, info).
    cam / pt index the observation arrays obs (N,2). intr_prior: (f0, sigma_f, sigma_k).
    fcam (C,): per-camera focal lengths (then intr[0] is unused); free_fcam refines them.
    fcam_prior: (target (C,), weight (C,)) adds weight * (f - target)^2 per camera.
    rs_fn(rs) -> (rsE, rsb): rolling-shutter terms as a function of the readout; with free_rs the readout
    is refined as a shared parameter (numerical derivative). info["rs"] holds the result."""
    R, t, X, intr = R.copy(), t.copy(), X.copy(), np.array(intr, np.float64)
    fcam = None if fcam is None else np.array(fcam, np.float64)
    if fcam is not None:
        free_intr = (False, free_intr[1], free_intr[2])
    else:
        free_fcam = False
    C, P, N = len(R), len(X), len(obs)
    nb = 3 if fix_t else 6
    bs = nb + (1 if free_fcam else 0)
    free = np.ones(C, bool)
    locked = np.zeros(C, bool)
    if free_fcam:
        locked[np.asarray(fixed_cams, np.int64)] = True      # pose held, focal still free
    else:
        free[np.asarray(fixed_cams, np.int64)] = False
    free_c = np.nonzero(free)[0]
    Cf = len(free_c)
    slot = np.full(C, -1, np.int64)
    slot[free_c] = np.arange(Cf)
    lock_k = locked[free_c]
    fi = np.array([i for i in range(3) if free_intr[i]], np.int64)
    if rs_fn is None:
        free_rs = False
    else:
        rsE, rsb = rs_fn(rs)
    ni = len(fi) + (1 if free_rs else 0)
    n_c = Cf * bs
    n = n_c + ni
    so = slot[cam]
    obs_free = so >= 0
    gp_pt = _Groups(pt, P)
    gp_cam = _Groups(np.where(obs_free, so, Cf), Cf + 1)
    step = max(256, int(4e6 / max(n_c, 1) / 3))
    chunks = [(a, min(P, a + step)) for a in range(0, P, step)]
    by_pt = np.argsort(pt, kind="stable")
    bounds = np.searchsorted(pt[by_pt], [a for a, _ in chunks] + [P])
    obs_chunk = {a: by_pt[bounds[i]:bounds[i + 1]] for i, (a, _) in enumerate(chunks)}
    dense = not fix_points
    if not free_fcam:
        fcam_prior = None
    lam = 1e-3
    info = dict(iters=0, cost0=None, cost=None)

    def cost_of(R_, t_, X_, intr_, fc_, E_, b_):
        u, Z = observe(R_, t_, X_, cam, pt, intr_, c, fc_, E_, b_)
        e = np.linalg.norm(u - obs, axis=1)
        rho = np.where(e <= huber, e * e, 2 * huber * e - huber * huber)
        rho = np.where(Z > 1e-6, rho, 4 * huber * huber)
        tot = rho.sum()
        if intr_prior is not None:
            f0, sf, sk = intr_prior
            if fc_ is None:
                tot += ((intr_[0] - f0) / sf) ** 2
            tot += (intr_[1] / sk) ** 2 + (intr_[2] / sk) ** 2
        if fcam_prior is not None:
            tot += (fcam_prior[1] * (fc_ - fcam_prior[0]) ** 2).sum()
        return tot

    cost = cost_of(R, t, X, intr, fcam, rsE, rsb)
    info["cost0"] = cost
    rel = 1.0
    for it in range(iters):
        Rc, tc = R[cam], t[cam]
        Xp = X[pt] if rsb is None else X[pt] - rsb
        Y = np.einsum("nij,nj->ni", Rc, Xp)
        Xr = Y + tc
        Xc = Xr if rsE is None else np.einsum("nij,nj->ni", rsE, Xr)
        Z = Xc[:, 2]
        valid = Z > 1e-6
        Zs = np.where(valid, Z, 1.0)
        x = Xc[:, :2] / Zs[:, None]
        r2 = (x * x).sum(1)
        _, k1, k2 = intr
        fo = intr[0] if fcam is None else fcam[cam]
        fo_v = np.broadcast_to(fo, (N,)) if np.ndim(fo) == 0 else fo
        d = 1 + k1 * r2 + k2 * r2 * r2
        r = fo_v[:, None] * d[:, None] * x + c - obs
        e = np.linalg.norm(r, axis=1)
        w = np.where(e <= huber, 1.0, huber / np.maximum(e, 1e-12)) * valid
        Mx = d[:, None, None] * np.eye(2) + 2 * (k1 + 2 * k2 * r2)[:, None, None] * x[:, :, None] * x[:, None, :]
        Pz = np.zeros((N, 2, 3))
        Pz[:, 0, 0] = 1 / Zs
        Pz[:, 1, 1] = 1 / Zs
        Pz[:, :, 2] = -x / Zs[:, None]
        Ju = fo_v[:, None, None] * Mx @ Pz
        if rsE is not None:
            Ju = Ju @ rsE
        Jp = Ju @ Rc if not fix_points else None
        if Cf:
            parts = [Ju @ (-skew(Y))]
            if not fix_t:
                parts.append(Ju)
            if free_fcam:
                parts.append((d[:, None] * x)[:, :, None])
            Jc = np.concatenate(parts, 2)                               # (N, 2, bs)
        Ji = np.stack([d[:, None] * x, fo_v[:, None] * x * r2[:, None], fo_v[:, None] * x * (r2 * r2)[:, None]],
                      2)[:, :, fi]
        if free_rs:
            h_rs = 1e-3
            ua, _ = observe(R, t, X, cam, pt, intr, c, fcam, *rs_fn(rs + h_rs))
            ub, _ = observe(R, t, X, cam, pt, intr, c, fcam, *rs_fn(rs - h_rs))
            Ji = np.concatenate([Ji, ((ua - ub) / (2 * h_rs))[:, :, None]], 2)
        w3 = w[:, None, None]
        wJi = Ji * w3
        wJp = Jp * w3 if Jp is not None else None
        if Cf:
            wJc = Jc * w3
            Ucc = gp_cam.sum(np.matmul(wJc.transpose(0, 2, 1), Jc))[:Cf]
            Uci = gp_cam.sum(np.matmul(wJc.transpose(0, 2, 1), Ji))[:Cf]
            gc = gp_cam.sum(np.einsum("nki,nk->ni", wJc, r))[:Cf]
        else:
            Ucc, Uci, gc = np.zeros((0, bs, bs)), np.zeros((0, bs, ni)), np.zeros((0, bs))
        Uii = np.einsum("nki,nkj->ij", wJi, Ji)
        gi = np.einsum("nki,nk->i", wJi, r)
        if not fix_points:
            Wc = np.matmul(wJc.transpose(0, 2, 1), Jp) if Cf else None
            Wi = gp_pt.sum(np.matmul(wJi.transpose(0, 2, 1), Jp))
            V = gp_pt.sum(np.matmul(wJp.transpose(0, 2, 1), Jp))
            gp = gp_pt.sum(np.einsum("nki,nk->ni", wJp, r))
            dV = np.diagonal(V, axis1=1, axis2=2).copy()
        if intr_prior is not None and len(fi):
            f0, sf, sk = intr_prior
            ref = np.array([f0, 0.0, 0.0])[fi]
            sig = np.array([sf, sk, sk])[fi]
            Uii = Uii.copy()
            Uii[:len(fi), :len(fi)] += np.diag(1.0 / sig ** 2)
            gi = gi.copy()
            gi[:len(fi)] += (intr[fi] - ref) / sig ** 2
        if fcam_prior is not None and Cf:
            pw = fcam_prior[1][free_c]
            Ucc[:, nb, nb] += pw
            gc[:, nb] += pw * (fcam[free_c] - fcam_prior[0][free_c])
        dUc = np.diagonal(Ucc, axis1=1, axis2=2).copy()
        dUi = np.diag(Uii).copy()
        improved = False
        for _try in range(8):
            Ucd = Ucc + (lam * dUc + 1e-9)[:, :, None] * np.eye(bs)
            if lock_k.any():
                lk = np.nonzero(lock_k)[0]
                Ucd[lk[:, None], np.arange(nb)[None], np.arange(nb)[None]] += 1e14
            if not dense:
                # block-diagonal cameras, Schur on the shared intrinsics
                Ainv = np.linalg.inv(Ucd)
                if ni:
                    AU = Ainv @ Uci                                          # (Cf, bs, ni)
                    Sii = Uii + np.diag(lam * dUi + 1e-9) - np.einsum("kbi,kbj->ij", Uci, AU)
                    ri = -gi + np.einsum("kbi,kb->i", AU, gc)
                    try:
                        dci = np.linalg.solve(Sii, ri)
                    except np.linalg.LinAlgError:
                        lam *= 10
                        continue
                    dcm = np.einsum("kab,kb->ka", Ainv, -gc - Uci @ dci)
                else:
                    dci = np.zeros(0)
                    dcm = np.einsum("kab,kb->ka", Ainv, -gc)
                dX = np.zeros_like(X)
            else:
                S = np.zeros((n, n))
                for k in range(Cf):
                    S[k * bs:(k + 1) * bs, k * bs:(k + 1) * bs] = Ucd[k]
                rhs = -np.concatenate([gc.reshape(-1), gi])
                if ni:
                    S[:n_c, n_c:] = Uci.reshape(n_c, ni)
                    S[n_c:, :n_c] = S[:n_c, n_c:].T
                    S[n_c:, n_c:] = Uii + np.diag(lam * dUi + 1e-9)
                if not fix_points:
                    Vinv = np.linalg.inv(V + (lam * dV + 1e-9)[:, :, None] * np.eye(3))
                    L = np.linalg.cholesky(0.5 * (Vinv + Vinv.transpose(0, 2, 1)))
                    h = np.matmul(L.transpose(0, 2, 1), gp[:, :, None])[:, :, 0]
                    Hi = np.matmul(L.transpose(0, 2, 1), Wi.transpose(0, 2, 1)) if ni else None
                    for a, b in chunks:
                        sel = obs_chunk[a]
                        o = sel[obs_free[sel]]
                        if not len(o) or not n_c:
                            continue
                        Go = np.matmul(Wc[o], L[pt[o]])
                        G = np.zeros((n_c, 3 * (b - a)))
                        rows = (so[o] * bs)[:, None, None] + np.arange(bs)[None, :, None]
                        cols = ((pt[o] - a) * 3)[:, None, None] + np.arange(3)[None, None, :]
                        G[rows, cols] = Go
                        S[:n_c, :n_c] -= G @ G.T
                        rhs[:n_c] += G @ h[a:b].reshape(-1)
                        if ni:
                            Hc = Hi[a:b].reshape(-1, ni)
                            Sci = G @ Hc
                            S[:n_c, n_c:] -= Sci
                            S[n_c:, :n_c] -= Sci.T
                    if ni:
                        Hall = Hi.reshape(-1, ni)
                        S[n_c:, n_c:] -= Hall.T @ Hall
                        rhs[n_c:] += Hall.T @ h.reshape(-1)
                try:
                    dc = np.linalg.solve(S, rhs) if n else np.zeros(0)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                dcm = dc[:n_c].reshape(Cf, bs)
                dci = dc[n_c:]
                if fix_points:
                    dX = np.zeros_like(X)
                else:
                    if Cf:
                        dco = np.zeros((N, bs))
                        dco[obs_free] = dcm[so[obs_free]]
                        acc = gp_pt.sum(np.einsum("nij,ni->nj", Wc, dco))
                    else:
                        acc = np.zeros((P, 3))
                    if ni:
                        acc += np.einsum("pij,pi->pj", Wi, np.broadcast_to(dci, (P, ni)))
                    dX = np.einsum("pij,pj->pi", Vinv, -gp - acc)
                    if point_ok is not None:
                        dX[~point_ok] = 0
            R2, t2, intr2 = R.copy(), t.copy(), intr.copy()
            if lock_k.any():
                dcm = dcm.copy()
                dcm[lock_k, :nb] = 0.0
            R2[free_c] = expmap(dcm[:, :3]) @ R[free_c]
            if not fix_t:
                t2[free_c] = t[free_c] + dcm[:, 3:6]
            fc2 = None
            if fcam is not None:
                fc2 = fcam.copy()
                if free_fcam:
                    fc2[free_c] = np.maximum(fcam[free_c] + dcm[:, nb], 1.0)
            intr2[fi] += dci[:len(fi)]
            rs2, E2, b2 = rs, rsE, rsb
            if free_rs:
                rs2 = rs + float(dci[-1])
                E2, b2 = rs_fn(rs2)
            X2 = X + dX
            c2 = cost_of(R2, t2, X2, intr2, fc2, E2, b2)
            if np.isfinite(c2) and c2 < cost:
                rel = (cost - c2) / max(cost, 1e-12)
                R, t, X, intr, fcam, cost = R2, t2, X2, intr2, fc2, c2
                rs, rsE, rsb = rs2, E2, b2
                lam = max(lam / 3, 1e-7)
                improved = True
                break
            lam *= 6
        info["iters"] = it + 1
        if not improved or rel < tol:
            break
    info["cost"] = cost
    u, Z = observe(R, t, X, cam, pt, intr, c, fcam, rsE, rsb)
    info["err"] = np.where(Z > 0, np.linalg.norm(u - obs, axis=1), 1e9)
    info["fcam"] = fcam
    info["rs"] = rs
    return R, t, X, intr, info
