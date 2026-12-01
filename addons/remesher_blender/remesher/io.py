"""Loading (any trimesh format, textures kept for baking) and writing (quad OBJ, GLB)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import trimesh
from PIL import Image

from .polymesh import PolyMesh


@dataclass
class ColorSource:
    """Per-face color & PBR lookup on the original (pre-repair) triangle soup."""
    corner_uv: Optional[np.ndarray]      # (F, 3, 2)
    face_image: Optional[np.ndarray]     # (F,) index into images, -1 = none
    images: list
    corner_color: Optional[np.ndarray]   # (F, 3, 3) linear-ish 0..1 vertex colors
    base_color: Optional[np.ndarray]     # (F, 3) material base color
    face_orm: Optional[np.ndarray] = None      # (F,) index into orm_images, -1 = none
    orm_images: list = None                    # glTF metallicRoughnessTexture (R=AO, G=Rough, B=Metal)
    orm_factor: Optional[np.ndarray] = None    # (F, 3) [1.0, roughnessFactor, metallicFactor]

    @property
    def has_orm(self) -> bool:
        return bool(self.orm_images) or (self.orm_factor is not None)

    def sample(self, face_ids: np.ndarray, bary: np.ndarray) -> np.ndarray:
        out = np.full((len(face_ids), 3), 0.8)
        if self.base_color is not None:
            out = self.base_color[face_ids].copy()
        if self.corner_color is not None:
            c = np.einsum("nk,nkc->nc", bary, self.corner_color[face_ids])
            out = c if self.base_color is None else out * c
        if self.corner_uv is not None and self.images:
            uv = np.einsum("nk,nkc->nc", bary, self.corner_uv[face_ids])
            img_ids = self.face_image[face_ids]
            for k, img in enumerate(self.images):
                sel = img_ids == k
                if not sel.any():
                    continue
                h, w = img.shape[:2]
                u = np.mod(uv[sel, 0], 1.0) * (w - 1)
                v = (1.0 - np.mod(uv[sel, 1], 1.0)) * (h - 1)
                out[sel] = _bilinear(img, u, v) * (out[sel] if self.base_color is not None else 1.0)
        return np.clip(out, 0.0, 1.0)

    def sample_orm(self, face_ids: np.ndarray, bary: np.ndarray) -> np.ndarray:
        """Sample glTF metallicRoughness (R=AO/1, G=roughness, B=metallic) in [0, 1]."""
        if self.orm_factor is not None:
            out = self.orm_factor[face_ids].copy()
        else:
            out = np.tile(np.array([[1.0, 0.6, 0.0]]), (len(face_ids), 1))
        if self.corner_uv is not None and self.orm_images and self.face_orm is not None:
            uv = np.einsum("nk,nkc->nc", bary, self.corner_uv[face_ids])
            orm_ids = self.face_orm[face_ids]
            for k, img in enumerate(self.orm_images):
                sel = orm_ids == k
                if not sel.any():
                    continue
                h, w = img.shape[:2]
                u = np.mod(uv[sel, 0], 1.0) * (w - 1)
                v = (1.0 - np.mod(uv[sel, 1], 1.0)) * (h - 1)
                out[sel] = _bilinear(img, u, v) * out[sel]
        return np.clip(out, 0.0, 1.0)


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(x).astype(int), 0, w - 1)
    y0 = np.clip(np.floor(y).astype(int), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
            + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)


@dataclass
class LoadedModel:
    mesh: trimesh.Trimesh          # raw triangle soup, unprocessed
    colors: Optional[ColorSource]
    name: str
    hints: object = None           # optional BlenderHints from native .rmsh.npz bridge


def _image_to_array(img) -> Optional[np.ndarray]:
    if img is None:
        return None
    if not isinstance(img, Image.Image):
        return None
    return np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0


def load(path: str) -> LoadedModel:
    if path.lower().endswith(".npz"):
        from .bridge import load_bridge
        mesh, hints = load_bridge(path)
        name = os.path.splitext(os.path.basename(path))[0]
        if name.endswith(".rmsh"):
            name = name[:-5]
        return LoadedModel(mesh=mesh, colors=None, name=name, hints=hints)
    obj = trimesh.load(path, process=False, maintain_order=True)
    if isinstance(obj, trimesh.Scene):
        geoms = []
        for node in obj.graph.nodes_geometry:
            transform, gname = obj.graph[node]
            g = obj.geometry[gname]
            if isinstance(g, trimesh.Trimesh) and len(g.faces):
                g = g.copy()
                g.apply_transform(transform)
                geoms.append(g)
    elif isinstance(obj, trimesh.Trimesh):
        geoms = [obj]
    else:
        raise ValueError(f"{path}: no triangle geometry found (got {type(obj).__name__})")
    if not geoms:
        raise ValueError(f"{path}: file contains no faces")

    images, orm_images, corner_uv, face_image, face_orm, corner_col, base_col, orm_fac = [], [], [], [], [], [], [], []
    any_tex = any_col = any_base = any_orm = False
    for g in geoms:
        nf = len(g.faces)
        uv = np.zeros((nf, 3, 2))
        fi = -np.ones(nf, dtype=np.int64)
        fo = -np.ones(nf, dtype=np.int64)
        col = np.ones((nf, 3, 3))
        base = np.full((nf, 3), 1.0)
        orm = np.tile(np.array([[1.0, 0.6, 0.0]]), (nf, 1))
        vis = g.visual
        if isinstance(vis, trimesh.visual.TextureVisuals):
            mat = vis.material
            img = None
            orm_img = None
            if isinstance(mat, trimesh.visual.material.PBRMaterial):
                img = mat.baseColorTexture
                orm_img = getattr(mat, "metallicRoughnessTexture", None)
                if mat.baseColorFactor is not None:
                    bf = np.asarray(mat.baseColorFactor[:3], dtype=np.float64)
                    if bf.max() > 1.0:
                        bf = bf / 255.0
                    base[:] = bf
                    any_base = True
                rf = getattr(mat, "roughnessFactor", None)
                mf = getattr(mat, "metallicFactor", None)
                if orm_img is not None:
                    orm[:, 1] = 1.0 if rf is None else float(rf)
                    orm[:, 2] = 1.0 if mf is None else float(mf)
                else:
                    if rf is not None:
                        orm[:, 1] = float(rf)
                    if mf is not None:
                        orm[:, 2] = float(mf)
                    if rf is not None or mf is not None:
                        any_orm = True
            elif isinstance(mat, trimesh.visual.material.SimpleMaterial):
                img = mat.image
                if getattr(mat, "diffuse", None) is not None:
                    df = np.asarray(mat.diffuse[:3], dtype=np.float64)
                    if df.max() > 1.0:
                        df = df / 255.0
                    base[:] = df
                    any_base = True
            has_valid_uv = vis.uv is not None and len(vis.uv) == len(g.vertices)
            arr = _image_to_array(img)
            if arr is not None and has_valid_uv:
                images.append(arr)
                fi[:] = len(images) - 1
                uv = np.asarray(vis.uv, dtype=np.float64)[g.faces]
                any_tex = True
            oarr = _image_to_array(orm_img)
            if oarr is not None and has_valid_uv:
                orm_images.append(oarr)
                fo[:] = len(orm_images) - 1
                if not any_tex:
                    uv = np.asarray(vis.uv, dtype=np.float64)[g.faces]
                any_orm = True
        elif isinstance(vis, trimesh.visual.ColorVisuals) and vis.kind == "vertex":
            vc = np.asarray(vis.vertex_colors, dtype=np.float64)[:, :3] / 255.0
            col = vc[g.faces]
            any_col = True
        elif isinstance(vis, trimesh.visual.ColorVisuals) and vis.kind == "face":
            fc = np.asarray(vis.face_colors, dtype=np.float64)[:, :3] / 255.0
            col = np.repeat(fc[:, None, :], 3, axis=1)
            any_col = True
        corner_uv.append(uv)
        face_image.append(fi)
        face_orm.append(fo)
        corner_col.append(col)
        base_col.append(base)
        orm_fac.append(orm)

    mesh = trimesh.util.concatenate([trimesh.Trimesh(g.vertices, g.faces, process=False) for g in geoms])
    colors = None
    if any_tex or any_col or any_base or any_orm:
        colors = ColorSource(
            corner_uv=np.concatenate(corner_uv) if (any_tex or bool(orm_images)) else None,
            face_image=np.concatenate(face_image) if any_tex else None,
            images=images,
            corner_color=np.concatenate(corner_col) if any_col else None,
            base_color=np.concatenate(base_col) if any_base else None,
            face_orm=np.concatenate(face_orm) if orm_images else None,
            orm_images=orm_images,
            orm_factor=np.concatenate(orm_fac) if any_orm else None,
        )
    name = os.path.splitext(os.path.basename(path))[0]
    return LoadedModel(mesh=mesh, colors=colors, name=name)


def write_obj(path: str, pm: PolyMesh, material: Optional[dict] = None) -> None:
    """Write a mixed tri/quad OBJ. material: {'name', 'albedo', 'normal'} texture file names."""
    lines = []
    mtl_name = None
    if material:
        mtl_file = os.path.splitext(os.path.basename(path))[0] + ".mtl"
        mtl_name = material.get("name", "remeshed")
        lines.append(f"mtllib {mtl_file}")
        _write_mtl(os.path.join(os.path.dirname(path) or ".", mtl_file), mtl_name, material)
    from .normals import corner_normals, unique_normals

    v = pm.vertices
    lines.extend(f"v {x:.7g} {y:.7g} {z:.7g}" for x, y, z in v)
    has_uv = pm.uvs is not None and pm.face_uvs is not None
    if has_uv:
        lines.extend(f"vt {u:.7g} {w:.7g}" for u, w in pm.uvs)
    nrm, fn_idx = unique_normals(corner_normals(pm, pm.meta.get("smooth_angle")), pm.faces)
    lines.extend(f"vn {x:.5f} {y:.5f} {z:.5f}" for x, y, z in nrm)
    if mtl_name:
        lines.append(f"usemtl {mtl_name}")
    lines.append("s 1")
    fu = pm.face_uvs if has_uv else None
    for i, f in enumerate(pm.faces):
        n = 4 if f[3] >= 0 else 3
        fnr = fn_idx[i]
        if has_uv:
            lines.append("f " + " ".join(f"{f[k] + 1}/{fu[i, k] + 1}/{fnr[k] + 1}" for k in range(n)))
        else:
            lines.append("f " + " ".join(f"{f[k] + 1}//{fnr[k] + 1}" for k in range(n)))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _write_mtl(path: str, name: str, material: dict) -> None:
    lines = [f"newmtl {name}", "Ka 0 0 0", "Kd 0.8 0.8 0.8", "Ks 0.04 0.04 0.04", "Ns 50", "d 1", "illum 2"]
    if material.get("albedo"):
        lines.append(f"map_Kd {material['albedo']}")
    if material.get("normal"):
        lines.append(f"map_Bump -bm 1.0 {material['normal']}")
        lines.append(f"norm {material['normal']}")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def render_arrays(pm: PolyMesh):
    """Triangulated arrays split by (position, uv, shading normal), the way GPUs want them.
    Returns (positions, uvs or None, normals, faces, source_vertex)."""
    from .normals import corner_normals, unique_normals

    tris, src = pm.triangulate(return_map=True)
    slots = _corner_slots(pm.faces[src], tris)
    cn = corner_normals(pm, pm.meta.get("smooth_angle"))
    nrm_u, nrm_idx = unique_normals(cn, pm.faces)
    n_idx = np.take_along_axis(nrm_idx[src], slots, axis=1)
    has_uv = pm.uvs is not None and pm.face_uvs is not None
    cols = [tris.ravel(), n_idx.ravel()]
    if has_uv:
        cols.append(np.take_along_axis(pm.face_uvs[src], slots, axis=1).ravel())
    keys = np.stack(cols, axis=1)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    pos = pm.vertices[uniq[:, 0]]
    nrm = nrm_u[uniq[:, 1]]
    uvs = pm.uvs[uniq[:, 2]] if has_uv else None
    return pos, uvs, nrm, inv.reshape(-1, 3), uniq[:, 0]


def to_render_trimesh(pm: PolyMesh, albedo_png: Optional[str] = None,
                      normal_png: Optional[str] = None,
                      orm_png: Optional[str] = None) -> trimesh.Trimesh:
    """Triangulated mesh with explicit split normals and UVs, for GLB / game engines."""
    verts, uvs, nrm, faces, _ = render_arrays(pm)
    if uvs is None:
        return trimesh.Trimesh(verts, faces, vertex_normals=nrm, process=False)
    material = trimesh.visual.material.PBRMaterial(
        name="remeshed",
        baseColorTexture=Image.open(albedo_png) if albedo_png else None,
        baseColorFactor=None if albedo_png else [204, 204, 204, 255],
        normalTexture=Image.open(normal_png) if normal_png else None,
        metallicRoughnessTexture=Image.open(orm_png) if orm_png else None,
        metallicFactor=1.0 if orm_png else 0.0,
        roughnessFactor=1.0 if orm_png else 0.6,
    )
    visual = trimesh.visual.TextureVisuals(uv=uvs, material=material)
    return trimesh.Trimesh(verts, faces, visual=visual, vertex_normals=nrm, process=False)


def _corner_slots(polys: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """For each triangle corner, the slot (0..3) of that vertex inside its source polygon."""
    slots = np.zeros(tris.shape, dtype=np.int64)
    for k in range(3):
        slots[:, k] = np.argmax(polys == tris[:, k:k + 1], axis=1)
    return slots


def write_glb(path: str, pm: PolyMesh, albedo_png=None, normal_png=None, orm_png=None) -> None:
    m = to_render_trimesh(pm, albedo_png, normal_png, orm_png)
    m.export(path)
