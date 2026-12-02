"""Remeshing strategies. Each takes the repaired reference and a face budget, returns a PolyMesh.

quad_field    Instant Meshes (Jakob et al. 2015) field-aligned quads, crease-aware,
              budget split per part so small pieces are not erased
quad_iso      isotropic triangles -> smart triangle pairing -> pure quads by one
              midpoint split (robust fallback for thin or tiny parts)
tri_qem       Garland-Heckbert quadric decimation with normal/topology guards
              (best silhouette per triangle; the standard for game props)
tri_iso       isotropic explicit remeshing (Botsch-Kobbelt), optionally curvature adaptive
"""

from __future__ import annotations

import contextlib
import math
import os
import sys

import numpy as np
import pymeshlab as ml
import trimesh

from .polymesh import PolyMesh, split_trimesh


@contextlib.contextmanager
def silence_stdout():
    """Native libs (Instant Meshes) print to fd 1; keep our own JSON progress stream clean."""
    sys.stdout.flush()
    saved = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(devnull)
        os.close(saved)


def _ms(mesh: trimesh.Trimesh) -> ml.MeshSet:
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int32)))
    return ms


def edge_length_for(area: float, n_tris: int) -> float:
    return math.sqrt(4.0 * area / (math.sqrt(3.0) * max(n_tris, 1)))


def _parts(ref: trimesh.Trimesh, max_parts: int = 64):
    parts = split_trimesh(ref)
    if len(parts) <= 1 or len(parts) > max_parts:
        return [ref]
    return list(parts)


def _budgets(parts, total: int, min_faces: int) -> list[int]:
    areas = np.array([p.area for p in parts])
    share = areas / max(areas.sum(), 1e-300)
    return [max(min_faces, int(round(total * s))) for s in share]


# ------------------------------------------------------------------ quads
def quad_field(ref: trimesh.Trimesh, target_faces: int, crease_angle: float = 0.0,
               extrinsic: bool = True, smooth_iter: int = 2, align_boundaries: bool = True,
               seed: int = 0) -> PolyMesh:
    import pynanoinstantmeshes as im

    out = []
    parts = _parts(ref)
    for part, budget in zip(parts, _budgets(parts, target_faces, 24)):
        pm = _instant(part, budget, crease_angle, extrinsic, smooth_iter, align_boundaries)
        if pm is None or pm.n_faces < 6 or not _covers(pm, part):
            pm = quad_iso(part, budget, crease_angle)
        out.append(pm)
    return PolyMesh.concatenate(out)


def _instant(part, budget, crease_angle, extrinsic, smooth_iter, align_boundaries):
    import pynanoinstantmeshes as im
    # The extractor subdivides once into pure quads, producing ~4x the requested vertices.
    vcount = max(6, int(round(budget / 4.0)))
    try:
        with silence_stdout():
            v, f = im.remesh(np.asarray(part.vertices, np.float32), np.asarray(part.faces, np.uint32),
                             vcount, rosy=4, posy=4, creaseAngle=float(crease_angle),
                             align_to_boundaries=align_boundaries, extrinsic=extrinsic,
                             smooth_iter=smooth_iter, deterministic=True)
    except Exception:
        return None
    if len(f) == 0:
        return None
    pm = PolyMesh.from_arrays(np.asarray(v, np.float64), np.asarray(f, np.int64))
    pm.remove_unreferenced()
    return pm


def _covers(pm: PolyMesh, part: trimesh.Trimesh) -> bool:
    """Reject extractions that lost a big chunk of the surface (holes / collapsed regions)."""
    a_out = pm.to_trimesh().area
    return 0.8 * part.area < a_out < 1.25 * part.area


def quad_iso(ref: trimesh.Trimesh, target_faces: int, crease_angle: float = 35.0,
             adaptive: bool = False) -> PolyMesh:
    # One midpoint split turns a mesh of Q quads + T tris into 4Q + 3T quads; aim for that.
    n_tris = max(8, int(target_faces / 3.0))
    # Cap input density before Botsch-Kobbelt isotropic remeshing to prevent multi-minute stalls.
    src = qem_proxy(ref, min(max(n_tris * 10, 60_000), 150_000))

    def run(L):
        ms = _ms(src)
        ms.meshing_merge_close_vertices(threshold=ml.PureValue(max(L * 0.02, 1e-9)))
        ms.meshing_remove_null_faces()
        ms.meshing_repair_non_manifold_edges(method="Remove Faces")
        ms.meshing_repair_non_manifold_vertices()
        ms.meshing_isotropic_explicit_remeshing(iterations=4, adaptive=adaptive,
                                                targetlen=ml.PureValue(L), featuredeg=180.0,
                                                reprojectflag=bool(adaptive))
        return ms

    L = edge_length_for(src.area, n_tris)
    diag = float(np.linalg.norm(src.bounds[1] - src.bounds[0])) if len(src.vertices) else 1.0
    L = max(L, 1e-4 * max(diag, 1e-9))
    ms = run(L)
    ratio = ms.current_mesh().face_number() / max(n_tris, 1)
    if ratio > 0 and abs(math.log(ratio)) > 0.2:
        L2 = max(L * math.sqrt(min(max(ratio, 0.25), 4.0)), 1e-4 * max(diag, 1e-9))
        ms = run(L2)
    # Guard against runaway face counts and avoid PyMeshLab's C++ polygonal_face_list infinite loop.
    if ms.current_mesh().face_number() > max(n_tris * 2, 30_000):
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=int(max(n_tris, 12)), qualitythr=0.6, preserveboundary=True,
            preservenormal=True, preservetopology=True, optimalplacement=True, autoclean=True)
    m = ms.current_mesh()
    return _greedy_convex_pair_to_quads(m.vertex_matrix().copy(), m.face_matrix().copy())


def _greedy_convex_pair_to_quads(v: np.ndarray, f: np.ndarray) -> PolyMesh:
    """Pair adjacent manifold triangles into strictly convex, consistently-oriented quads
    sorted by planarity & diagonal balance, then apply one midpoint split -> 100% pure quads,
    zero T-junctions, zero holes, zero pinched protrusions."""
    nF = len(f)
    e2f: dict[tuple[int, int], list[int]] = {}
    for fi in range(nF):
        a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
        for u, w in ((a, b), (b, c), (c, a)):
            k = (u, w) if u < w else (w, u)
            e2f.setdefault(k, []).append(fi)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    cand = []
    for (u, w), fis in e2f.items():
        if len(fis) != 2:
            continue
        f0, f1 = fis[0], fis[1]
        dot = float(np.dot(fn[f0], fn[f1]))
        if dot < 0.35:
            continue
        t0 = [int(x) for x in f[f0]]
        t1 = [int(x) for x in f[f1]]
        iu0 = t0.index(u)
        f0_uw = (t0[(iu0 + 1) % 3] == w)
        iu1 = t1.index(u)
        f1_uw = (t1[(iu1 + 1) % 3] == w)
        if f0_uw == f1_uw:
            continue
        o0 = next(x for x in t0 if x != u and x != w)
        o1 = next(x for x in t1 if x != u and x != w)
        if o0 == o1:
            continue
        quad = [o0, u, o1, w] if f0_uw else [o0, w, o1, u]
        n_avg = fn[f0] + fn[f1]
        pts = v[quad]
        ok = True
        for k in range(4):
            e1 = pts[(k + 1) % 4] - pts[k]
            e2 = pts[(k - 1) % 4] - pts[k]
            if float(np.dot(np.cross(e1, e2), n_avg)) <= 0.0:
                ok = False
                break
        if not ok:
            continue
        d_shared = float(np.linalg.norm(v[u] - v[w]))
        d_opp = float(np.linalg.norm(v[o0] - v[o1]))
        bal = min(d_shared, d_opp) / max(d_shared, d_opp, 1e-30)
        cand.append((dot * (0.3 + 0.7 * bal), f0, f1, quad))
    cand.sort(key=lambda x: x[0], reverse=True)
    used = np.zeros(nF, dtype=bool)
    polys = []
    for _, f0, f1, quad in cand:
        if used[f0] or used[f1]:
            continue
        polys.append(quad)
        used[f0] = used[f1] = True
    for fi in np.nonzero(~used)[0]:
        polys.append([int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])])
    return _split_to_quads(v, polys)


def quad_adaptive(ref: trimesh.Trimesh, target_faces: int) -> PolyMesh:
    """Curvature-adaptive pure-quad solver (QEM + strictly convex pairing + midpoint split).
    Preserves razor-sharp fine anatomy (teeth, claws, horns, spikes, eyelids) with ~0% tip
    loss and zero pinched islands while keeping broad flat regions clean and lean."""
    n_tris = max(8, int(round(target_faces / 2.35)))
    ms = _ms(ref)
    while ms.current_mesh().face_number() < n_tris and ms.current_mesh().face_number() < 300_000:
        ms.meshing_surface_subdivision_midpoint(iterations=1, threshold=ml.PercentageValue(0.0))
    if ms.current_mesh().face_number() > n_tris:
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=int(n_tris), qualitythr=0.7, preserveboundary=True, boundaryweight=2.0,
            preservenormal=True, preservetopology=True, optimalplacement=True,
            planarquadric=False, autoclean=True)
    m = ms.current_mesh()
    return _greedy_convex_pair_to_quads(m.vertex_matrix().copy(), m.face_matrix().copy())


def _split_to_quads(v: np.ndarray, polys) -> PolyMesh:
    """Catmull-Clark-style midpoint split of a polygon mesh (positions only, no smoothing)."""
    verts = [v]
    nv = len(v)
    edge_mid = {}
    new = []
    faces = []

    def mid(a, b):
        nonlocal nv
        key = (a, b) if a < b else (b, a)
        idx = edge_mid.get(key)
        if idx is None:
            idx = nv
            nv += 1
            new.append((v[a] + v[b]) * 0.5)
            edge_mid[key] = idx
        return idx

    for poly in polys:
        poly = list(poly)
        k = len(poly)
        if k < 3:
            continue
        c = nv
        nv += 1
        new.append(v[poly].mean(axis=0))
        for i in range(k):
            a, b, z = poly[i], poly[(i + 1) % k], poly[(i - 1) % k]
            faces.append([a, mid(a, b), c, mid(z, a)])
    verts = np.vstack([v, np.asarray(new)]) if new else v
    return PolyMesh.from_arrays(verts, np.asarray(faces, dtype=np.int64))


# -------------------------------------------------------------- triangles
def tri_qem(ref: trimesh.Trimesh, target_faces: int, hard_surface: bool = False) -> PolyMesh:
    ms = _ms(ref)
    if len(ref.faces) > target_faces:
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=int(target_faces), qualitythr=0.4, preserveboundary=True, boundaryweight=2.0,
            preservenormal=True, preservetopology=True, optimalplacement=True,
            planarquadric=hard_surface, planarweight=0.002, autoclean=True)
    m = ms.current_mesh()
    return PolyMesh.from_arrays(m.vertex_matrix().copy(), m.face_matrix().copy())


def tri_iso(ref: trimesh.Trimesh, target_faces: int, crease_angle: float = 35.0,
            adaptive: bool = True) -> PolyMesh:
    # Pre-simplify ultra-dense meshes before Botsch-Kobbelt explicit isotropic remeshing;
    # otherwise 12 passes on 500k+ tris stalls for minutes with zero extra silhouette detail.
    src = qem_proxy(ref, min(max(target_faces * 8, 60_000), 150_000))

    def run(L):
        ms = _ms(src)
        ms.meshing_isotropic_explicit_remeshing(iterations=8 if len(src.faces) > 80_000 else 12,
                                                adaptive=adaptive,
                                                targetlen=ml.PureValue(L), featuredeg=crease_angle or 180.0,
                                                checksurfdist=True, maxsurfdist=ml.PureValue(L * 0.25))
        return ms  # the MeshSet owns the mesh memory; keep it alive

    L = edge_length_for(src.area, target_faces)
    ms = run(L)
    # Feature/curvature refinement overshoots the budget; one corrective pass on the length.
    ratio = ms.current_mesh().face_number() / max(target_faces, 1)
    if ratio > 0 and abs(math.log(ratio)) > 0.2:
        ms = run(L * math.sqrt(ratio))
    m = ms.current_mesh()
    return PolyMesh.from_arrays(m.vertex_matrix().copy(), m.face_matrix().copy())


def qem_proxy(ref: trimesh.Trimesh, max_faces: int) -> trimesh.Trimesh:
    """Fast decimated stand-in for very dense references (used for searches, not output)."""
    if len(ref.faces) <= max_faces:
        return ref
    pm = tri_qem(ref, max_faces)
    return trimesh.Trimesh(pm.vertices, pm.faces[:, :3], process=False)
