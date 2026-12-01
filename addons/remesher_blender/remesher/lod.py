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
    has_uv = pm.uvs is not None and pm.face_uvs is not None
    ms = ml.MeshSet()
    if has_uv:
        _load_textured(pm, tris, src, ms)
    else:
        ms.add_mesh(ml.Mesh(pm.vertices, tris.astype(np.int32)))
    lods = []
    n = len(tris)
    for i in range(count):
        n = max(int(n * ratio), 12)
        if has_uv:
            ms.meshing_decimation_quadric_edge_collapse_with_texture(
                targetfacenum=n, qualitythr=0.4, extratcoordw=1.0, preserveboundary=True,
                boundaryweight=1.5, optimalplacement=True, preservenormal=True, planarquadric=True)
        else:
            ms.meshing_decimation_quadric_edge_collapse(
                targetfacenum=n, qualitythr=0.4, preserveboundary=True, preservenormal=True,
                preservetopology=True, optimalplacement=True, planarquadric=True)
        m = ms.current_mesh()
        v = m.vertex_matrix().copy()
        f = m.face_matrix().astype(np.int64)
        lod = PolyMesh.from_arrays(v, f)
        if has_uv and m.has_wedge_tex_coord():
            w = m.wedge_tex_coord_matrix().reshape(-1, 2)
            uniq, inv = np.unique(np.round(w, 7), axis=0, return_inverse=True)
            lod = PolyMesh(v, np.hstack([f, -np.ones((len(f), 1), np.int64)]), uniq,
                           np.hstack([inv.reshape(-1, 3), -np.ones((len(f), 1), np.int64)]))
        lods.append(lod)
    return lods
