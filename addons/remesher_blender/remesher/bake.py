"""Texture baking from the original model onto the remeshed UV layout.

Normal maps: tangent space, smooth low-poly normals (matching how the OBJ/GLB are shaded),
high-poly normal interpolated at the closest surface point. Albedo: original textures,
vertex colors or material colors transferred through the same correspondence.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

from .io import ColorSource, render_arrays
from .polymesh import PolyMesh
from .surface import Surface


def tangents(pos, uvs, nrm, faces):
    T = pos[faces]
    W = uvs[faces]
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    d1, d2 = W[:, 1] - W[:, 0], W[:, 2] - W[:, 0]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-20, 1e-20, r)
    sdir = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    tdir = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    tan = np.zeros_like(pos)
    bit = np.zeros_like(pos)
    for k in range(3):
        np.add.at(tan, faces[:, k], sdir)
        np.add.at(bit, faces[:, k], tdir)
    t = tan - nrm * np.einsum("ij,ij->i", nrm, tan)[:, None]
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-30)
    w = np.sign(np.einsum("ij,ij->i", np.cross(nrm, t), bit))
    w[w == 0] = 1.0
    return t, w


def rasterize(uvs: np.ndarray, faces: np.ndarray, size: int):
    """Texel centers covered by each UV triangle. Returns (texel_y, texel_x, face, bary)."""
    P = uvs[faces] * size                                  # (F,3,2), y up
    P[..., 1] = size - P[..., 1]
    mn = np.floor(P.min(axis=1)).astype(int)
    mx = np.ceil(P.max(axis=1)).astype(int)
    mn = np.clip(mn, 0, size - 1)
    mx = np.clip(mx, 0, size)
    out_y, out_x, out_f, out_b = [], [], [], []
    w = mx[:, 0] - mn[:, 0]
    h = mx[:, 1] - mn[:, 1]
    cnt = np.maximum(w, 0) * np.maximum(h, 0)
    order = np.argsort(cnt)
    # Process in batches of triangles with similar bbox sizes for vectorization.
    batch = 4096
    for s in range(0, len(order), batch):
        ids = order[s:s + batch]
        ids = ids[cnt[ids] > 0]
        if not len(ids):
            continue
        reps = cnt[ids]
        fid = np.repeat(ids, reps)
        local = np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps)
        ww = np.repeat(w[ids], reps)
        x = mn[fid, 0] + local % ww
        y = mn[fid, 1] + local // ww
        px = np.stack([x + 0.5, y + 0.5], 1)
        a, b, c = P[fid, 0], P[fid, 1], P[fid, 2]
        v0, v1, v2 = b - a, c - a, px - a
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        den = np.where(np.abs(den) < 1e-20, 1e-20, den)
        bb = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        bc = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        ba = 1 - bb - bc
        eps = -1e-4
        inside = (ba >= eps) & (bb >= eps) & (bc >= eps)
        out_y.append(y[inside]); out_x.append(x[inside]); out_f.append(fid[inside])
        out_b.append(np.stack([ba, bb, bc], 1)[inside])
    if not out_y:
        return (np.zeros(0, int),) * 3 + (np.zeros((0, 3)),)
    y = np.concatenate(out_y); x = np.concatenate(out_x); f = np.concatenate(out_f); b = np.concatenate(out_b)
    # Keep one owner per texel.
    lin = y * size + x
    _, first = np.unique(lin, return_index=True)
    return y[first], x[first], f[first], np.clip(b[first], 0, 1)


def dilate(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill every empty texel with its nearest baked texel (seam-safe padding for mipmaps)."""
    if not mask.any() or mask.all():
        return img
    _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    return img[iy, ix]


def bake(pm: PolyMesh, size: int, normal_surf: Surface | None, color_surf: Surface | None,
         colors: ColorSource | None, convention: str = "opengl", log=lambda *a: None) -> dict:
    pos, uvs, nrm, faces, _ = render_arrays(pm)
    tan, tw = tangents(pos, uvs, nrm, faces)
    ty, tx, tf, tb = rasterize(uvs, faces, size)
    mask = np.zeros((size, size), dtype=bool)
    mask[ty, tx] = True
    fc = faces[tf]
    p = np.einsum("nk,nkc->nc", tb, pos[fc])
    n = np.einsum("nk,nkc->nc", tb, nrm[fc])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    t = np.einsum("nk,nkc->nc", tb, tan[fc])
    t -= n * np.einsum("ij,ij->i", n, t)[:, None]
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-30)
    w = np.sign(np.einsum("nk,nk->n", tb, tw[fc]))
    w[w == 0] = 1
    b = np.cross(n, t) * w[:, None]
    out = {}

    hf = hb = None
    if normal_surf is not None:
        log(f"bake: normal map {size}x{size} ({len(p)} texels)")
        _, hf, hb, _ = normal_surf.closest(p)
        hn = normal_surf.smooth_normals_at(hf, hb)
        ts = np.stack([np.einsum("ij,ij->i", hn, t), np.einsum("ij,ij->i", hn, b),
                       np.einsum("ij,ij->i", hn, n)], 1)
        ts[:, 2] = np.maximum(ts[:, 2], 0.05)
        ts /= np.linalg.norm(ts, axis=1, keepdims=True)
        if convention == "directx":
            ts[:, 1] *= -1
        img = np.zeros((size, size, 3))
        img[...] = (0.5, 0.5, 1.0)
        img[ty, tx] = ts * 0.5 + 0.5
        out["normal"] = dilate(img, mask)

    if colors is not None and color_surf is not None:
        log(f"bake: albedo {size}x{size}")
        if color_surf is normal_surf and hf is not None:
            cf, cb = hf, hb
        else:
            _, cf, cb, _ = color_surf.closest(p)
        col = colors.sample(cf, cb)
        img = np.zeros((size, size, 3))
        img[ty, tx] = col
        out["albedo"] = dilate(img, mask)
        if colors.has_orm:
            log(f"bake: metallic/roughness {size}x{size}")
            orm = colors.sample_orm(cf, cb)
            oimg = np.zeros((size, size, 3))
            oimg[...] = (1.0, 0.6, 0.0)
            oimg[ty, tx] = orm
            out["metallic_roughness"] = dilate(oimg, mask)
    out["coverage"] = float(mask.mean())
    return out


def save_png(path: str, img: np.ndarray) -> None:
    Image.fromarray(np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)).save(path, optimize=True)
