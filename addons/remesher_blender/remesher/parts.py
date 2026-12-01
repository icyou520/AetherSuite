"""Per-part semantic classification, overlap grouping, and floater cleanup.

Splits a model into real parts (after micro-welding soup seams), accurately distinguishes
open single-sided sheets (cloth, capes, leaves) from open-rooted volumetric parts (teeth,
claws, horns), groups interpenetrating/embedded sub-parts with their parent solid (even on
million-poly sculpts via AABB-cropped intersection tests), and supports explicit part modes:
  auto      - hybrid per-part classification + fuse interpenetrating/embedded solids
  fuse      - combine everything into one unified watertight shell (no floaters)
  separate  - keep every part independent (never boolean-merged)
  main_only - keep only the main shell(s), dropping tiny floating debris
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pymeshlab as ml
import trimesh
from scipy.spatial import cKDTree

from .analyze import analyze, self_intersection_fraction
from .polymesh import split_trimesh


@dataclass
class SemanticPart:
    mesh: trimesh.Trimesh
    kind: str            # 'thin_shell' | 'hard_surface' | 'organic' | 'broken_soup'
    analysis: dict
    weight: float        # complexity-weighted budget share


def _micro_weld(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])) if len(mesh.faces) else 0.0
    if diag <= 0:
        return mesh
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int32)))
    ms.meshing_merge_close_vertices(threshold=ml.PureValue(1e-5 * diag))
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_null_faces()
    ms.meshing_remove_unreferenced_vertices()
    m = ms.current_mesh()
    return trimesh.Trimesh(m.vertex_matrix().copy(), m.face_matrix().copy(), process=False)


def _is_thin_shell(m: trimesh.Trimesh, a: dict) -> bool:
    """True for open single-sided sheets (cloth, capes, leaves), False for closed solids
    and open-rooted volumetric parts (teeth, claws, horns, cups)."""
    if a["boundary_edges"] == 0 or a["surface_area"] <= 1e-20:
        return False
    if a["nonmanifold_edges"] > 0.01 * max(a["faces"], 1):
        return False
    v, f = m.vertices, m.faces
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    be = uniq[counts == 1]
    if not len(be):
        return False
    bnd_len = float(np.linalg.norm(v[be[:, 0]] - v[be[:, 1]], axis=1).sum())
    # Perimeter/sqrt(area): flat disk ~= 3.54; open hemisphere ~= 2.51; closed solid = 0.
    ratio = bnd_len / np.sqrt(a["surface_area"])
    if ratio <= 2.2:
        return False
    # Key distinction vs open-rooted teeth/cones/cups:
    # A real sheet's open boundary wraps around its full silhouette (bnd_diag / mesh_diag > 0.72),
    # whereas an open-rooted tooth cone only has a small hole at the base (bnd_diag / mesh_diag ~ 0.35-0.55).
    mesh_diag = float(np.linalg.norm(m.bounds[1] - m.bounds[0]))
    bv = v[np.unique(be)]
    bnd_diag = float(np.linalg.norm(bv.max(0) - bv.min(0)))
    if mesh_diag > 1e-12 and (bnd_diag / mesh_diag) < 0.70:
        return False
    return True


def _aabb_overlap(a: trimesh.Trimesh, b: trimesh.Trimesh, pad: float = 0.0) -> bool:
    return bool(np.all(a.bounds[0] - pad <= b.bounds[1]) and np.all(b.bounds[0] - pad <= a.bounds[1]))


def _crop_to_box(m: trimesh.Trimesh, lo: np.ndarray, hi: np.ndarray) -> trimesh.Trimesh:
    """Fast face-subset crop to an AABB so intersection checks stay O(100) even on 5M-poly sculpts."""
    tv = m.vertices[m.faces]
    fmin = tv.min(axis=1)
    fmax = tv.max(axis=1)
    keep = np.all((fmin <= hi) & (fmax >= lo), axis=1)
    if not keep.any():
        return trimesh.Trimesh()
    sub_f = m.faces[keep]
    uniq, inv = np.unique(sub_f, return_inverse=True)
    return trimesh.Trimesh(m.vertices[uniq], inv.reshape(-1, 3), process=False)


def _parts_intersect_or_embed(a: trimesh.Trimesh, b: trimesh.Trimesh, global_diag: float) -> bool:
    """True if parts interpenetrate OR a small sub-part (tooth/claw) is socket-embedded in the other."""
    pad = 0.004 * global_diag
    if not _aabb_overlap(a, b, pad=pad):
        return False
    lo = np.maximum(a.bounds[0], b.bounds[0]) - pad
    hi = np.minimum(a.bounds[1], b.bounds[1]) + pad
    ca = _crop_to_box(a, lo, hi)
    cb = _crop_to_box(b, lo, hi)
    if len(ca.faces) == 0 or len(cb.faces) == 0:
        return False
    # 1) Exact triangle-triangle intersection inside the cropped overlap box.
    comb = trimesh.util.concatenate([ca, cb])
    if self_intersection_fraction(comb, max_faces=80_000) > 1e-5:
        return True
    # 2) Socket-embedded tiny part (e.g. tooth sitting inside gums just barely touching):
    small, big = (a, b) if a.area < b.area else (b, a)
    if small.area < 0.05 * big.area:
        c_big = cb if big is b else ca
        tree = cKDTree(c_big.vertices)
        pts = small.vertices if len(small.vertices) <= 500 else small.vertices[::max(1, len(small.vertices) // 500)]
        d, _ = tree.query(pts)
        # If >=15% of the small part's vertices touch/sit within 0.3% diag of the parent, bind them.
        if float((d < 0.003 * global_diag).mean()) >= 0.15:
            return True
    return False


def _complexity_weight(m: trimesh.Trimesh, a: dict) -> float:
    area = max(a["surface_area"], 1e-12)
    ang = m.face_adjacency_angles
    if len(ang):
        el = np.linalg.norm(m.vertices[m.face_adjacency_edges[:, 0]]
                            - m.vertices[m.face_adjacency_edges[:, 1]], axis=1)
        curv = float(np.sum(el * ang) / max(np.sqrt(area), 1e-12))
    else:
        curv = 0.0
    return float(area * (1.0 + 0.15 * min(curv, 25.0)))


def classify_parts(mesh: trimesh.Trimesh, crease_angle: float = 35.0,
                   merge_parts: bool | None = None, part_mode: str = "auto",
                   min_part_pct: float = 0.0, max_parts: int = 32) -> list[SemanticPart]:
    """Split and classify a mesh into semantic parts for hybrid remeshing."""
    diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])) if len(mesh.faces) else 0.0
    welded = _micro_weld(mesh)
    raw_parts = split_trimesh(welded)

    # Filter dust / user-configured tiny floating fragments.
    total_area = sum(p.area for p in raw_parts)
    if min_part_pct > 0.0:
        min_area = (min_part_pct / 100.0) * total_area
        parts = [p for p in raw_parts if len(p.faces) >= 4 and p.area >= min_area]
    else:
        parts = [p for p in raw_parts
                 if len(p.faces) >= 4 and (p.area > 5e-4 * total_area
                                           or float(np.linalg.norm(p.bounds[1] - p.bounds[0])) > 1.5e-2 * diag)]
    if not parts:
        parts = [max(raw_parts, key=lambda p: p.area)] if raw_parts else [welded]

    # Mode: keep only the main shell (instant floating-debris killer).
    if part_mode == "main_only" and len(parts) > 1:
        main = max(parts, key=lambda p: p.area)
        a = analyze(main, crease_angle, check_intersections=len(main.faces) < 3_000_000)
        return [SemanticPart(main, _kind_of(main, a), a, 1.0)]

    # Mode: fuse everything into one unified shell.
    if part_mode == "fuse":
        m = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
        a = analyze(m, crease_angle, check_intersections=len(m.faces) < 3_000_000)
        kind = "broken_soup" if len(parts) > 1 else _kind_of(m, a)
        return [SemanticPart(m, kind, a, 1.0)]

    # Single component or massive shredded triangle soup (> 256 loose fragments).
    if len(parts) == 1 or len(parts) > 256:
        m = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
        a = analyze(m, crease_angle, check_intersections=len(m.faces) < 3_000_000)
        return [SemanticPart(m, _kind_of(m, a), a, 1.0)]

    # Classify components first so true thin sheets aren't merged into solids.
    part_a = [analyze(p, crease_angle, check_intersections=len(p.faces) < 150_000) for p in parts]
    max_area = max(p.area for p in parts)
    thin_flags = [_is_thin_shell(p, a) for p, a in zip(parts, part_a)]

    # Group interpenetrating or embedded sub-parts (e.g. dinosaur teeth/claws in jaw, kitbash solids)
    # BEFORE checking max_parts so 1 body + 40 teeth collapses cleanly into 1 semantic solid!
    n = len(parts)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    allow_merge = (part_mode != "separate") and (merge_parts is not False)
    if allow_merge:
        # Sort largest-first so small teeth/claws quickly find and bind to the main body.
        order = sorted(range(n), key=lambda i: parts[i].area, reverse=True)
        for pos_i, i in enumerate(order):
            for j in order[pos_i + 1:]:
                if find(i) == find(j):
                    continue
                # Never merge a large true thin sheet (cape/cloth) into a solid.
                if thin_flags[i] and parts[i].area > 0.05 * max_area:
                    continue
                if thin_flags[j] and parts[j].area > 0.05 * max_area:
                    continue
                if merge_parts is True or _parts_intersect_or_embed(parts[i], parts[j], diag):
                    union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    # If still > max_parts after grouping overlaps (e.g. scattered rivets/leaves), handle monolithically.
    if len(groups) > max_parts:
        m = trimesh.util.concatenate(parts)
        a = analyze(m, crease_angle, check_intersections=len(m.faces) < 3_000_000)
        return [SemanticPart(m, _kind_of(m, a), a, 1.0)]

    out: list[SemanticPart] = []
    for idxs in groups.values():
        if len(idxs) == 1:
            m = parts[idxs[0]]
            a = part_a[idxs[0]]
            kind = "thin_shell" if thin_flags[idxs[0]] else _kind_of(m, a)
        else:
            m = trimesh.util.concatenate([parts[i] for i in idxs])
            a = analyze(m, crease_angle, check_intersections=len(m.faces) < 500_000)
            # Multiple overlapping/embedded parts grouped together ALWAYS need boolean/volumetric fusion.
            kind = "broken_soup"
        out.append(SemanticPart(m, kind, a, _complexity_weight(m, a)))

    if len(out) == 1:
        out[0].weight = 1.0
    else:
        wsum = sum(p.weight for p in out)
        for p in out:
            p.weight /= max(wsum, 1e-30)
    return out


def _kind_of(m: trimesh.Trimesh, a: dict) -> str:
    if _is_thin_shell(m, a):
        return "thin_shell"
    if a["severity"] == "broken":
        return "broken_soup"
    return "hard_surface" if a["hard_surface"] else "organic"
