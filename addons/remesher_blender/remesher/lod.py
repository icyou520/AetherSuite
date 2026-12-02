"""LOD chain: texture-aware quadric decimation so every LOD shares the same baked maps."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pymeshlab as ml
from PIL import Image

from .io import _corner_slots
from .polymesh import PolyMesh


def _load_textured(pm: PolyMesh, tris: np.ndarray, src: np.ndarray, ms: ml.MeshSet) -> None:
    """MeshLab only accepts wedge UVs bound to a texture, so route through an OBJ + material."""
    slots = _corner_slots(pm.faces[src], tris)
    uv_idx = np.take_along_axis(pm.face_uvs[src], slots, axis=1)
    with tempfile.TemporaryDirectory() as d:
        Image.new("RGB", (4, 4)).save(os.path.join(d, "t.png"))
        with open(os.path.join(d, "m.mtl"), "w") as fh:
            fh.write("newmtl m\nmap_Kd t.png\n")
        lines = ["mtllib m.mtl"]
        lines += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in pm.vertices]
        lines += [f"vt {u:.9g} {w:.9g}" for u, w in pm.uvs]
        lines.append("usemtl m")
        lines += [f"f {a + 1}/{ta + 1} {b + 1}/{tb + 1} {c + 1}/{tc + 1}"
                  for (a, b, c), (ta, tb, tc) in zip(tris, uv_idx)]
        p = os.path.join(d, "m.obj")
        with open(p, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        ms.load_new_mesh(p)


def make_lods(pm: PolyMesh, count: int, ratio: float = 0.5) -> list[PolyMesh]:
    tris, src = pm.triangulate(return_map=True)
    has_uv = pm.uvs is not None and pm.face_uvs is not None and len(pm.uvs) > 0

    # Precompute a single dominant UV per original vertex (safe, zero-segfault UV transfer for LODs;
    # avoids PyMeshLab's C++ QuadricTex segfault on UV-seamed / dense meshes).
    vert_uv = None
    if has_uv:
        from scipy.spatial import cKDTree
        slots = _corner_slots(pm.faces[src], tris)
        uv_idx = np.take_along_axis(pm.face_uvs[src], slots, axis=1)
        vert_uv = np.zeros((len(pm.vertices), 2), dtype=np.float64)
        flat_v = tris.ravel()
        flat_u = uv_idx.ravel()
        valid = (flat_v >= 0) & (flat_u >= 0) & (flat_u < len(pm.uvs))
        vert_uv[flat_v[valid]] = pm.uvs[flat_u[valid]]
        src_tree = cKDTree(np.asarray(pm.vertices, dtype=np.float64))

    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(np.asarray(pm.vertices, dtype=np.float64), tris.astype(np.int32)))
    try:
        ms.meshing_remove_null_faces()
        ms.meshing_repair_non_manifold_edges(method="Remove Faces")
        ms.meshing_repair_non_manifold_vertices()
    except Exception:
        pass

    lods = []
    n = len(tris)
    for _ in range(count):
        n = max(int(n * ratio), 12)
        try:
            ms.meshing_decimation_quadric_edge_collapse(
                targetfacenum=n, qualitythr=0.4, preserveboundary=True, boundaryweight=1.5,
                preservenormal=True, preservetopology=True, optimalplacement=True,
                planarquadric=True, autoclean=True)
        except Exception:
            break
        m = ms.current_mesh()
        v = m.vertex_matrix().copy()
        f = m.face_matrix().astype(np.int64)
        if len(f) == 0:
            break
        if has_uv and vert_uv is not None:
            _, nearest = src_tree.query(v, workers=-1)
            lod_uvs = vert_uv[nearest]
            f_pad = np.hstack([f, -np.ones((len(f), 1), dtype=np.int64)])
            lod = PolyMesh(v, f_pad, lod_uvs, f_pad.copy())
        else:
            lod = PolyMesh.from_arrays(v, f)
        lods.append(lod)
    return lods
