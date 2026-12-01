"""Mixed tri/quad mesh container used throughout the pipeline.

Faces are stored as an (F, 4) int array; triangles have face[3] == -1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import trimesh


@dataclass
class PolyMesh:
    vertices: np.ndarray
    faces: np.ndarray
    uvs: Optional[np.ndarray] = None        # (U, 2)
    face_uvs: Optional[np.ndarray] = None   # (F, 4) indices into uvs, -1 padded
    meta: dict = field(default_factory=dict)

    @staticmethod
    def from_arrays(vertices, faces) -> "PolyMesh":
        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        if f.ndim != 2 or f.shape[1] not in (3, 4):
            raise ValueError("faces must be (F,3) or (F,4)")
        if f.shape[1] == 3:
            f = np.hstack([f, -np.ones((len(f), 1), dtype=np.int64)])
        pm = PolyMesh(v, f)
        pm.normalize_degenerate()
        return pm

    @staticmethod
    def from_trimesh(m: trimesh.Trimesh) -> "PolyMesh":
        return PolyMesh.from_arrays(m.vertices, m.faces)

    @property
    def is_quad(self) -> np.ndarray:
        return self.faces[:, 3] >= 0

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    @property
    def quad_ratio(self) -> float:
        return float(self.is_quad.mean()) if len(self.faces) else 0.0

    def normalize_degenerate(self) -> None:
        """Collapse quads with a repeated index into triangles, drop faces with < 3 unique verts."""
        f = self.faces
        keep = np.ones(len(f), dtype=bool)
        out = f.copy()
        quad = f[:, 3] >= 0
        rep = quad & ((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 3])
                      | (f[:, 3] == f[:, 0]) | (f[:, 0] == f[:, 2]) | (f[:, 1] == f[:, 3]))
        for i in np.nonzero(rep)[0]:
            q = f[i]
            uniq = [q[0]]
            for k in (1, 2, 3):
                if q[k] != uniq[-1]:
                    uniq.append(q[k])
            if len(uniq) > 1 and uniq[-1] == uniq[0]:
                uniq.pop()
            if len(set(uniq)) != len(uniq):
                keep[i] = False
                continue
            if len(uniq) == 4:
                continue
            if len(uniq) == 3:
                out[i] = [uniq[0], uniq[1], uniq[2], -1]
            else:
                keep[i] = False
        tri = out[:, 3] < 0
        bad = tri & ((out[:, 0] == out[:, 1]) | (out[:, 1] == out[:, 2]) | (out[:, 0] == out[:, 2]))
        keep &= ~bad
        self.faces = out[keep]
        if self.face_uvs is not None:
            self.face_uvs = self.face_uvs[keep]

    def triangulate(self, return_map: bool = False):
        """Split quads along the shorter diagonal. Returns (tris, face_index_of_each_tri)."""
        f = self.faces
        quad = f[:, 3] >= 0
        tris = [f[~quad, :3]]
        src = [np.nonzero(~quad)[0]]
        q = f[quad]
        if len(q):
            v = self.vertices
            d02 = np.linalg.norm(v[q[:, 0]] - v[q[:, 2]], axis=1)
            d13 = np.linalg.norm(v[q[:, 1]] - v[q[:, 3]], axis=1)
            use02 = d02 <= d13
            t1 = np.where(use02[:, None], q[:, [0, 1, 2]], q[:, [0, 1, 3]])
            t2 = np.where(use02[:, None], q[:, [0, 2, 3]], q[:, [1, 2, 3]])
            qi = np.nonzero(quad)[0]
            tris += [t1, t2]
            src += [qi, qi]
        tris = np.vstack(tris).astype(np.int64)
        src = np.concatenate(src)
        order = np.argsort(src, kind="stable")
        tris, src = tris[order], src[order]
        if return_map:
            return tris, src
        return tris

    def to_trimesh(self, process: bool = False) -> trimesh.Trimesh:
        return trimesh.Trimesh(self.vertices.copy(), self.triangulate(), process=process)

    def edges(self) -> np.ndarray:
        """Unique undirected polygon edges (E, 2)."""
        f = self.faces
        quad = f[:, 3] >= 0
        tri = f[~quad]
        qd = f[quad]
        e = [tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]],
             qd[:, [0, 1]], qd[:, [1, 2]], qd[:, [2, 3]], qd[:, [3, 0]]]
        e = np.sort(np.vstack(e), axis=1)
        return np.unique(e, axis=0)

    def directed_edges(self) -> np.ndarray:
        f = self.faces
        quad = f[:, 3] >= 0
        tri = f[~quad]
        qd = f[quad]
        return np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]],
                          qd[:, [0, 1]], qd[:, [1, 2]], qd[:, [2, 3]], qd[:, [3, 0]]])

    def remove_unreferenced(self) -> None:
        used = np.unique(self.faces[self.faces >= 0])
        remap = -np.ones(len(self.vertices), dtype=np.int64)
        remap[used] = np.arange(len(used))
        self.vertices = self.vertices[used]
        f = self.faces.copy()
        m = f >= 0
        f[m] = remap[f[m]]
        self.faces = f

    def clean_faces(self) -> int:
        """Drop degenerate (repeated vertex) and duplicate faces so OBJ import matches 1-to-1."""
        if not len(self.faces):
            return 0
        f = self.faces
        quad = f[:, 3] >= 0
        ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
        ok &= ~quad | ((f[:, 3] != f[:, 0]) & (f[:, 3] != f[:, 1]) & (f[:, 3] != f[:, 2]))
        seen = set()
        for i in np.nonzero(ok)[0]:
            row = f[i, :4] if quad[i] else f[i, :3]
            key = tuple(sorted(int(x) for x in row))
            if key in seen:
                ok[i] = False
            else:
                seen.add(key)
        dropped = int((~ok).sum())
        if dropped:
            self.faces = f[ok]
            if self.face_uvs is not None:
                self.face_uvs = self.face_uvs[ok]
            self.remove_unreferenced()
        return dropped

    def prune_floaters(self, min_face_frac: float = 0.01, keep_largest_only: bool = False) -> int:
        """Remove tiny disconnected floating islands (e.g. pinched-off tooth tips)."""
        if len(self.faces) < 16:
            return 0
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        e = self.edges()
        if not len(e):
            return 0
        n = len(self.vertices)
        A = sp.coo_matrix(
            (np.ones(2 * len(e)), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))),
            shape=(n, n),
        )
        n_comp, labels = connected_components(A, directed=False)
        if n_comp <= 1:
            return 0
        face_comp = labels[self.faces[:, 0]]
        counts = np.bincount(face_comp, minlength=n_comp)
        if keep_largest_only:
            best_c = int(np.argmax(counts))
            keep = face_comp == best_c
        else:
            thr = max(16, int(round(min_face_frac * len(self.faces))))
            keep = counts[face_comp] >= thr
            if not keep.any():
                keep = face_comp == int(np.argmax(counts))
        dropped = int((~keep).sum())
        if dropped:
            self.faces = self.faces[keep]
            if self.face_uvs is not None:
                self.face_uvs = self.face_uvs[keep]
            self.remove_unreferenced()
        return dropped

    def copy(self) -> "PolyMesh":
        return PolyMesh(
            self.vertices.copy(), self.faces.copy(),
            None if self.uvs is None else self.uvs.copy(),
            None if self.face_uvs is None else self.face_uvs.copy(),
            dict(self.meta),
        )

    @staticmethod
    def concatenate(parts: list["PolyMesh"]) -> "PolyMesh":
        vs, fs, off = [], [], 0
        for p in parts:
            f = p.faces.copy()
            f[f >= 0] += off
            vs.append(p.vertices)
            fs.append(f)
            off += len(p.vertices)
        if not vs:
            return PolyMesh(np.zeros((0, 3)), np.zeros((0, 4), dtype=np.int64))
        return PolyMesh(np.vstack(vs), np.vstack(fs))


def split_trimesh(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    """Fast connected-component split via scipy (no networkx dependency)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    nf = len(mesh.faces)
    if nf == 0:
        return []
    adj = mesh.face_adjacency
    if len(adj):
        A = coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(nf, nf))
        n_comp, lab = connected_components(A, directed=False)
    else:
        n_comp, lab = nf, np.arange(nf)
    if n_comp == 1:
        return [mesh]
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.faces)
    out = []
    order = np.argsort(lab, kind="stable")
    ls = lab[order]
    starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]])
    ends = np.r_[starts[1:], len(ls)]
    for s, e in zip(starts, ends):
        cf = f[order[s:e]]
        used = np.unique(cf)
        remap = -np.ones(len(v), dtype=np.int64)
        remap[used] = np.arange(len(used))
        out.append(trimesh.Trimesh(v[used], remap[cf], process=False))
    return out
