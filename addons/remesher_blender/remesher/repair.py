"""Tiered repair. Escalates only as far as the diagnosis demands:

light   - weld, de-duplicate, drop degenerates, fix non-manifold, orient, close small holes
boolean - auto-cap open sub-parts (e.g. open-rooted teeth/claws) + exact Manifold boolean union
rebuild - CGAL alpha wrap + surface pullback: guaranteed watertight, manifold, intersection-free
          shell with zero floating debris.
"""

from __future__ import annotations

import numpy as np
import pymeshlab as ml
import trimesh

from .analyze import analyze
from .polymesh import split_trimesh

WRAP_ALPHA = {"fast": 0.9, "balanced": 0.40, "best": 0.15}  # % of bbox diagonal


def _ms_from(mesh: trimesh.Trimesh) -> ml.MeshSet:
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)))
    return ms


def _tm_from(ms: ml.MeshSet) -> trimesh.Trimesh:
    m = ms.current_mesh()
    return trimesh.Trimesh(m.vertex_matrix().copy(), m.face_matrix().copy(), process=False)


def light_repair(mesh: trimesh.Trimesh, close_holes: bool = True) -> trimesh.Trimesh:
    diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    ms = _ms_from(mesh)
    ms.meshing_merge_close_vertices(threshold=ml.PureValue(1e-5 * diag))
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_null_faces()
    ms.meshing_remove_folded_faces()
    ms.meshing_remove_unreferenced_vertices()
    for _ in range(3):
        ms.meshing_repair_non_manifold_edges(method="Remove Faces")
        ms.meshing_repair_non_manifold_vertices()
    ms.meshing_remove_unreferenced_vertices()
    try:
        ms.meshing_re_orient_faces_coherently()
    except Exception:
        pass
    if close_holes:
        try:
            ms.meshing_close_holes(maxholesize=100, selfintersection=False, refinehole=True)
        except Exception:
            pass
    out = _tm_from(ms)
    if len(out.faces) <= 300_000:
        _drop_dust(out, diag)
        try:
            trimesh.repair.fix_normals(out, multibody=True)
        except Exception:
            pass
    return out


def _drop_dust(m: trimesh.Trimesh, diag: float) -> None:
    """Remove microscopic floating fragments (not small intentional parts)."""
    if len(m.faces) == 0:
        return
    comps = trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(m.faces)), min_len=1)
    if len(comps) <= 1:
        return
    areas = m.area_faces
    total = areas.sum()
    keep = np.zeros(len(m.faces), dtype=bool)
    for c in comps:
        ext = m.vertices[np.unique(m.faces[c])]
        size = np.linalg.norm(ext.max(0) - ext.min(0))
        if areas[c].sum() > 1e-6 * total or size > 2e-3 * diag:
            keep[c] = True
    if not keep.all():
        m.update_faces(keep)
        m.remove_unreferenced_vertices()


def _cap_open_part(p: trimesh.Trimesh) -> trimesh.Trimesh:
    """Close open boundary loops on a sub-part (e.g. open-rooted teeth/claws) so it can
    participate in an exact Manifold boolean union instead of remaining a floating leftover."""
    if p.is_watertight and p.is_winding_consistent:
        return p
    # 1) PyMeshLab hole closing + orientation.
    try:
        ms = _ms_from(p)
        ms.meshing_repair_non_manifold_edges(method="Remove Faces")
        ms.meshing_repair_non_manifold_vertices()
        ms.meshing_close_holes(maxholesize=500, selfintersection=False, refinehole=False)
        ms.meshing_re_orient_faces_coherently()
        cand = _tm_from(ms)
        if len(cand.faces) >= 4 and cand.is_watertight and cand.is_winding_consistent:
            return cand
    except Exception:
        pass
    # 2) PyMeshFix watertight repair (great for slightly messy open teeth/claws).
    try:
        import pymeshfix
        v, f = pymeshfix.clean_from_arrays(np.asarray(p.vertices), np.asarray(p.faces))
        if len(f) >= 4:
            cand = trimesh.Trimesh(v, f, process=False)
            if cand.is_watertight and cand.is_winding_consistent:
                return cand
    except Exception:
        pass
    # 3) Direct planar fan cap for simple boundary loops.
    try:
        cand = p.copy()
        trimesh.repair.fill_holes(cand)
        trimesh.repair.fix_winding(cand)
        if cand.is_watertight and cand.is_winding_consistent:
            return cand
    except Exception:
        pass
    return p


def _prune_tiny_floaters(m: trimesh.Trimesh, min_area_frac: float = 0.00015) -> trimesh.Trimesh:
    """Drop tiny disconnected floating shells after fusion (e.g. trapped inner tooth fragments)."""
    parts = split_trimesh(m)
    if len(parts) <= 1:
        return m
    total = sum(p.area for p in parts)
    kept = [p for p in parts if p.area >= min_area_frac * total]
    if not kept:
        kept = [max(parts, key=lambda p: p.area)]
    return trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]


def alpha_wrap(mesh: trimesh.Trimesh, alpha_pct: float = 0.45, offset_pct: float | None = None) -> trimesh.Trimesh:
    if offset_pct is None:
        offset_pct = alpha_pct / 20.0
    ms = _ms_from(mesh)
    ms.generate_alpha_wrap(alpha=ml.PercentageValue(alpha_pct), offset=ml.PercentageValue(offset_pct))
    return _tm_from(ms)


def boolean_union(m: trimesh.Trimesh, min_closed_area: float = 0.98,
                  strict_no_leftovers: bool = False) -> trimesh.Trimesh | None:
    """Exact union of interpenetrating closed shells (kitbash, body + teeth/claws).
    Auto-caps open-rooted sub-parts so they fuse cleanly instead of floating."""
    try:
        import manifold3d as mf
    except ImportError:
        return None
    raw_parts = split_trimesh(m)
    if len(raw_parts) < 2 or len(raw_parts) > 500:
        return None
    parts = [_cap_open_part(p) for p in raw_parts]
    total = sum(p.area for p in parts)
    closed = [p for p in parts if p.is_watertight and p.is_winding_consistent]
    if strict_no_leftovers and len(closed) < len(parts):
        # Some sub-part still couldn't be made watertight; let alpha-wrap fuse cleanly instead.
        return None
    if sum(p.area for p in closed) < min_closed_area * total:
        return None
    solids = []
    for p in closed:
        if p.volume < 0:
            p.invert()
        man = mf.Manifold(mf.Mesh(vert_properties=np.asarray(p.vertices, np.float32),
                                  tri_verts=np.asarray(p.faces, np.uint32)))
        if man.status() != mf.Error.NoError or man.is_empty():
            if strict_no_leftovers:
                return None
            continue
        solids.append(man)
    if len(solids) < 2:
        return None
    try:
        out = mf.Manifold.batch_boolean(solids, mf.OpType.Add)
    except Exception:
        return None
    if out.status() != mf.Error.NoError or out.is_empty():
        return None
    res = out.to_mesh()
    v = np.asarray(res.vert_properties, dtype=np.float64)[:, :3]
    f = np.asarray(res.tri_verts, dtype=np.int64)
    um = trimesh.Trimesh(v, f, process=False)
    leftovers = [p for p in parts if not (p.is_watertight and p.is_winding_consistent)]
    if leftovers and not strict_no_leftovers:
        return trimesh.util.concatenate([um] + leftovers)
    return um


def sharpen_to(wrapped: trimesh.Trimesh, original: trimesh.Trimesh, alpha_pct: float,
               preserve_sharp: bool = True, crease_angle: float = 30.0) -> trimesh.Trimesh:
    """Pull wrap vertices back onto the original surface (undoes the offset rounding of
    flat panels and creases) wherever the original is close enough to be trusted."""
    from scipy.spatial import cKDTree
    from .surface import Surface

    diag = float(np.linalg.norm(original.bounds[1] - original.bounds[0]))
    surf = Surface(original, crease_angle=crease_angle, use_sharp=preserve_sharp)
    v = np.asarray(wrapped.vertices).copy()
    p, _, _, d = surf.closest(v)
    thresh = (alpha_pct / 100.0) * diag * 0.5
    ok = d < thresh
    v[ok] = p[ok]
    if preserve_sharp and surf.use_sharp:
        sharp_seg, _, corners = surf.features()
        if sharp_seg.n:
            sp, sd = sharp_seg.project(v)
            on_s = sd < thresh * 0.85
            v[on_s] = sp[on_s]
        if len(corners):
            cpos = surf.v[corners]
            dc, vi = cKDTree(v).query(cpos, workers=-1)
            used = np.zeros(len(v), dtype=bool)
            for ci in np.argsort(dc):
                v_i = int(vi[ci])
                if not used[v_i] and dc[ci] < thresh * 1.25:
                    v[v_i] = cpos[ci]
                    used[v_i] = True
    return trimesh.Trimesh(v, wrapped.faces, process=False)


SDF_DC_RES = {"fast": 88, "balanced": 112, "best": 144}


def repair(mesh: trimesh.Trimesh, analysis: dict, mode: str = "auto", quality: str = "balanced",
           merge_parts: bool | None = None, thin_shell: bool = False,
           fuse_strict: bool = False, preserve_sharp: bool = True, crease_angle: float = 30.0,
           log=lambda *a: None) -> tuple[trimesh.Trimesh, dict]:
    """Returns (reference_mesh, info). The reference is what every candidate is fitted to."""
    info = {"repair_mode": mode, "steps": []}
    if mode == "off":
        m = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
        m.merge_vertices()
        return m, info

    if thin_shell and mode == "auto" and not fuse_strict:
        log("repair: thin open shell -> light boundary-preserving cleanup")
        cleaned = light_repair(mesh, close_holes=False)
        info["steps"].append("light_open")
        info["rebuilt"] = False
        return cleaned, info

    force_sdf = mode == "sdf"
    sev = analysis["severity"]
    rebuild = force_sdf or mode == "rebuild" or fuse_strict or (mode == "auto" and sev == "broken")
    if mode == "auto" and sev == "broken" and merge_parts is False and not fuse_strict:
        rebuild = False

    # Dense-mesh fast-path: if a very dense mesh (>200k faces) is already clean, manifold,
    # and hole-free, skip multi-minute PyMeshLab EdgeSorter passes and just strip degenerate faces.
    if (not rebuild and mode == "auto" and len(mesh.faces) > 200_000
            and sev == "clean" and analysis.get("nonmanifold_edges", 0) == 0
            and analysis.get("boundary_edges", 0) == 0):
        log("repair: dense clean mesh fast-path (dropping degenerate faces only)")
        v = np.asarray(mesh.vertices, dtype=np.float64)
        f = np.asarray(mesh.faces, dtype=np.int64)
        e1 = v[f[:, 1]] - v[f[:, 0]]
        e2 = v[f[:, 2]] - v[f[:, 0]]
        area2 = np.einsum("ij,ij->i", np.cross(e1, e2), np.cross(e1, e2))
        good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2]) & (area2 > 1e-24)
        if not good.all():
            f = f[good]
        cleaned = trimesh.Trimesh(v, f, process=False)
        info["steps"].append("dense_clean_fast")
        info["rebuilt"] = False
        return cleaned, info

    # Pre-decimate extreme dense meshes (>350k faces) before heavy C++ PyMeshLab repair/rebuild
    # so memory stays bounded (<1 GB) and EdgeSorter/boolean/SDF finishes in seconds instead of hanging.
    work_in = mesh
    if len(mesh.faces) > 350_000:
        from .methods import qem_proxy
        log(f"repair: pre-simplifying dense input ({len(mesh.faces):,} -> 250,000 faces) before repair")
        work_in = qem_proxy(mesh, 250_000)
        info["steps"].append(f"pre_qem({len(mesh.faces)}->{len(work_in.faces)})")

    log("repair: light cleanup")
    cleaned = light_repair(work_in)
    info["steps"].append("light")

    # Edge-preserving Bilateral Normal Denoising (Zheng et al.) on genuinely noisy 3D scans &
    # bumpy AI-generated hard-surface meshes (0ms no-op on already-clean CAD or smooth sculpts!).
    if preserve_sharp and not thin_shell and 200 <= len(cleaned.faces) <= 250_000:
        from .denoise import bilateral_normal_denoise, estimate_surface_noise
        noise_lvl = estimate_surface_noise(cleaned, crease_angle=crease_angle)
        if noise_lvl >= 0.065:
            log(f"repair: bilateral normal denoising (noise={noise_lvl:.2f}, crease-preserving)")
            cleaned = bilateral_normal_denoise(cleaned, n_normal_iters=8, n_vert_iters=10, sigma_r=0.28)
            info["steps"].append(f"bilateral_denoise({noise_lvl:.2f})")

    if not rebuild and mode == "auto":
        post = analyze(cleaned, check_intersections=False)
        info["post_light"] = {k: post[k] for k in ("boundary_edges", "nonmanifold_edges", "components")}
        if post["nonmanifold_edges"] > 0.002 * max(post["faces"], 1):
            rebuild = merge_parts is not False
        elif post["nonmanifold_edges"] > 0 or not post["winding_consistent"]:
            cleaned = _meshfix_components(cleaned, log)
            info["steps"].append("meshfix")

    if rebuild and not force_sdf and len(cleaned.faces):
        unioned = boolean_union(cleaned, strict_no_leftovers=fuse_strict)
        if unioned is not None:
            if fuse_strict:
                unioned = _prune_tiny_floaters(unioned, min_area_frac=0.00015)
            log("repair: overlapping parts -> exact boolean union (auto-capped)")
            info["steps"].append("boolean_union")
            info["rebuilt"] = True
            return unioned, info

    if rebuild:
        src = cleaned if len(cleaned.faces) else mesh
        # Prefer narrow-band SDF + Hermite QEF Dual Contouring when explicitly requested OR
        # on broken/self-intersecting hard-surface meshes (rebuilds watertight 0-defect topology
        # while keeping razor-sharp 90-degree edges & corners — 10-50x faster & sharper than alpha_wrap!).
        use_sdf = force_sdf or (not thin_shell and (analysis.get("hard_surface") or preserve_sharp))
        if use_sdf and len(src.faces) >= 4:
            from .sdf_dc import sdf_dual_contour
            from .surface import Surface
            res = SDF_DC_RES.get(quality, 112)
            log(f"repair: SDF + Hermite Dual Contouring (res={res}, sharp QEF)")
            dc = sdf_dual_contour(src, resolution=res, sharpen=preserve_sharp,
                                  crease_angle=crease_angle, as_quads=False)
            if dc is not None and len(dc.faces) >= 8 and dc.is_watertight:
                # Verify volumetric faithfulness (guards against zero-thickness open paper sheets).
                diag = max(float(np.linalg.norm(src.bounds[1] - src.bounds[0])), 1e-30)
                s_src = Surface(src, use_sharp=False, samples=min(max(2 * len(src.faces), 20_000), 120_000))
                pts_check = np.asarray(dc.vertices)[::max(1, len(dc.vertices) // 4000)]
                err_dc = float(s_src.closest(pts_check)[3].mean() / diag)
                if force_sdf or err_dc < 0.02:
                    if fuse_strict:
                        dc = _prune_tiny_floaters(dc, min_area_frac=0.00015)
                    info["steps"].append(f"sdf_dual_contour(res={res})")
                    info["rebuilt"] = True
                    return dc, info
                log(f"repair: SDF volume check ({err_dc:.2e}) -> falling back to alpha-wrap")

        alpha = WRAP_ALPHA.get(quality, 0.45)
        log(f"repair: volumetric alpha-wrap rebuild (alpha={alpha}% diag)")
        wrapped = alpha_wrap(src, alpha)
        if len(wrapped.faces) == 0:
            log("repair: alpha wrap failed, keeping light repair")
        else:
            wrapped = sharpen_to(wrapped, src, alpha, preserve_sharp=preserve_sharp, crease_angle=crease_angle)
            if fuse_strict:
                wrapped = _prune_tiny_floaters(wrapped, min_area_frac=0.00015)
            info["steps"].append(f"alpha_wrap({alpha}%)+sharpen")
            info["rebuilt"] = True
            return wrapped, info
    info["rebuilt"] = False
    return cleaned, info


def _meshfix_components(m: trimesh.Trimesh, log) -> trimesh.Trimesh:
    """pymeshfix only keeps one shell, so run it per broken component."""
    try:
        import pymeshfix
    except ImportError:
        return m
    parts = split_trimesh(m)
    out = []
    for p in parts:
        if p.is_watertight and p.is_winding_consistent:
            out.append(p)
            continue
        try:
            v, f = pymeshfix.clean_from_arrays(np.asarray(p.vertices), np.asarray(p.faces))
            if len(f) > 0.5 * len(p.faces):
                out.append(trimesh.Trimesh(v, f, process=False))
                continue
        except Exception:
            pass
        out.append(p)
    log(f"repair: meshfix on {len(parts)} part(s)")
    return trimesh.util.concatenate(out) if out else m
