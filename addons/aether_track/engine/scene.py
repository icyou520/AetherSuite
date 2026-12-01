"""Orientation and scale of a solve: floor plane, up axis, origin under the first camera.

World frame produced (Blender convention): Z up, the first camera looks along +Y, origin on the floor
below the first camera. Scale is left to the caller (camera height or a known distance)."""

import numpy as np


def centers(R, t):
    return -np.einsum("nji,nj->ni", R, t)


def camera_up(R):
    """World direction of each camera's image 'up' (OpenCV -y)."""
    return -R[:, 1, :]


def camera_forward(R):
    return R[:, 2, :]


def fit_plane(P, w=None):
    w = np.ones(len(P)) if w is None else w
    c = (P * w[:, None]).sum(0) / w.sum()
    _, _, Vt = np.linalg.svd((P - c) * np.sqrt(w)[:, None])
    return Vt[-1], c


def find_floor(X, C, up_guess, rng=None, iters=600, max_tilt=35.0):
    """RANSAC plane among the points that lies below the cameras with a normal near up_guess.
    Returns (normal, point_on_plane, inlier_fraction) or None."""
    rng = rng or np.random.default_rng(3)
    if len(X) < 30:
        return None
    up_guess = up_guess / np.linalg.norm(up_guess)
    cam_h = C @ up_guess
    below = X @ up_guess < np.median(cam_h)
    P = X[below]
    if len(P) < 30:
        return None
    # depth error grows with distance: tolerance ~ d^2, weight ~ 1/d^2
    sub = C[:: max(1, len(C) // 60)]
    dist = np.sqrt(((P[:, None, :] - sub[None]) ** 2).sum(-1).min(1))
    dmed = np.median(dist)
    near = dist < 2.5 * dmed
    P, dist = P[near], dist[near]
    if len(P) < 30:
        return None
    rel = np.maximum(dist / dmed, 0.3)
    thr = 0.008 * dmed * rel ** 2
    wts = 1.0 / rel ** 2
    cos_tilt = np.cos(np.radians(max_tilt))
    best = None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        nrm = np.cross(s[1] - s[0], s[2] - s[0])
        ln = np.linalg.norm(nrm)
        if ln < 1e-12:
            continue
        nrm /= ln
        if nrm @ up_guess < 0:
            nrm = -nrm
        if nrm @ up_guess < cos_tilt:
            continue
        dc = (C - s[0]) @ nrm
        if (dc <= 0).mean() > 0.05:
            continue
        inl = np.abs((P - s[0]) @ nrm) < thr
        score = wts[inl].sum()
        if best is None or score > best[0]:
            best = (score, inl)
    if best is None or best[1].sum() < max(25, 0.06 * len(P)):
        return None
    inl = best[1]
    for k in range(4):
        nrm, p0 = fit_plane(P[inl], wts[inl])
        if nrm @ up_guess < 0:
            nrm = -nrm
        inl = np.abs((P - p0) @ nrm) < thr * (1.0 if k < 2 else 0.6)
    return nrm, p0, float(inl.sum()) / len(X)


def align(R, t, X, has, valid, tripod=False):
    """Returns dict(M=4x4 world-from-solve (rotation + translation, unit scale), height=raw camera height,
    floor=bool)."""
    v = valid if valid.any() else np.ones(len(R), bool)
    C = centers(R[v], t[v])
    up = camera_up(R[v]).mean(0)
    up /= np.linalg.norm(up)
    Xs = X[has]
    floor = None if tripod else find_floor(Xs, C, up)
    if floor is not None:
        z, p0 = floor[0], floor[1]
        found = True
    else:
        z = up
        if len(Xs) and not tripod:
            hgt = Xs @ z
            low = np.percentile(hgt, 3)
            p0 = z * low if low < (C @ z).min() else C[0] - z * 1.0
        else:
            p0 = C[0] - z * 1.0
        found = False
    C0 = C[0]
    fwd = camera_forward(R[v][:1])[0]
    y = fwd - z * (fwd @ z)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross(z, [1.0, 0, 0])
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    Q = np.stack([x, y, z])                     # rows: world axes in solve coordinates
    origin = C0 - z * ((C0 - p0) @ z)
    M = np.eye(4)
    M[:3, :3] = Q
    M[:3, 3] = -Q @ origin
    heights = (C - p0) @ z
    return dict(M=M, height=float(np.median(heights)) if len(heights) else 1.0, floor=found)
