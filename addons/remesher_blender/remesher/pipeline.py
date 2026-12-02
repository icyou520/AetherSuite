"""One-click pipeline: classify parts -> repair -> symmetry -> budget -> race -> heal -> subdiv -> UV/bake/LOD."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np
import trimesh

from . import hardsurface, methods, quadpatch
from .analyze import analyze
from .bake import bake, save_png
from .bridge import BlenderHints, transfer_face_materials
from .config import AUTO_FACE_LIMITS, AUTO_TOLERANCE, Settings
from .heal import heal_mesh
from .io import ColorSource, load, write_glb, write_obj
from .lod import make_lods
from .metrics import evaluate
from .parts import SemanticPart, classify_parts
from .polymesh import PolyMesh
from .relax import relax_project
from .repair import repair
from .subdiv import add_support_loops, crease_edges_from_features, fit_cage
from .surface import Surface
from .symmetry import detect_symmetry, mirror_and_weld, slice_half
from .uv import unwrap

Logger = Callable[[str, float, str], None]
RELAX_ITERS = {"fast": 2, "balanced": 4, "best": 6}


def _default_log(stage: str, progress: float, msg: str) -> None:
    print(f"[{progress * 100:5.1f}%] {stage}: {msg}", flush=True)


@dataclass
class Result:
    mesh: PolyMesh
    settings: Settings
    report: dict
    lods: list = field(default_factory=list)
    textures: dict = field(default_factory=dict)   # name -> float image array
    creases: Optional[np.ndarray] = None
    subdiv_preview: Optional[PolyMesh] = None
    face_materials: Optional[np.ndarray] = None


# ----------------------------------------------------------------- budget
def _mean_two_sided(pm: PolyMesh, ref_surf: Surface, n: int = 20_000) -> float:
    tm = pm.to_trimesh()
    if len(tm.faces) == 0:
        return float("inf")
    cand = Surface(tm, samples=min(300_000, 8 * len(tm.faces) + 20_000))
    p1, _ = trimesh.sample.sample_surface(tm, n, seed=3)
    p2, _ = trimesh.sample.sample_surface(ref_surf.mesh, n, seed=4)
    d = np.concatenate([ref_surf.closest(np.asarray(p1))[3], cand.closest(np.asarray(p2))[3]])
    return float(d.mean() / max(ref_surf.diag, 1e-30))


def auto_budget(ref: trimesh.Trimesh, ref_surf: Surface, mode: str, hard: bool,
                limits: tuple[int, int], log) -> tuple[int, list]:
    """Smallest QEM triangle count meeting the mode's fidelity tolerance (log-scale bisection)."""
    tol = AUTO_TOLERANCE[mode]
    lo, hi = limits
    hi = min(hi, max(lo, len(ref.faces)))
    proxy = methods.qem_proxy(ref, min(len(ref.faces), max(4 * hi, 200_000)))
    trace = []
    if len(proxy.faces) <= lo:
        return len(proxy.faces), trace
    err_hi = _mean_two_sided(methods.tri_qem(proxy, hi, hard), ref_surf)
    trace.append((hi, err_hi))
    if err_hi > tol:
        return hi, trace
    a, b = math.log(lo), math.log(hi)
    for _ in range(7):
        mid = int(round(math.exp((a + b) / 2)))
        err = _mean_two_sided(methods.tri_qem(proxy, mid, hard), ref_surf)
        trace.append((mid, err))
        log("budget", 0.18, f"{mid} tris -> mean error {err:.2e} (tolerance {tol:.1e})")
        if err <= tol:
            b = math.log(mid)
        else:
            a = math.log(mid)
        if b - a < 0.08:
            break
    return int(round(math.exp(b))), trace


def refine_budget(fn, src, ref_surf: Surface, guess: int, tol: float, limits, relax: bool,
                  sharp: bool, log, sym_plane=None, half_src=None, half_surf=None,
                  steps: int = 3) -> tuple[int, list]:
    """Correct a budget guess with the real method: surface error ~ h^2 ~ 1/faces."""
    lo, hi = limits
    F = int(np.clip(guess, lo, hi))
    trace = []
    for _ in range(steps):
        pm = _run_candidate(fn, src, F, relax, 1, sharp, ref_surf, sym_plane, half_src, half_surf)
        if pm is None or pm.n_faces == 0:
            break
        err = _mean_two_sided(pm, ref_surf)
        trace.append((F, pm.n_faces, err))
        log("budget", 0.2, f"probe {F} faces -> mean error {err:.2e} (tolerance {tol:.1e})")
        if not np.isfinite(err) or abs(math.log(max(err, 1e-30) / tol)) < 0.15:
            break
        nxt = int(np.clip(F * err / tol, max(lo, F / 4), min(hi, F * 4)))
        if nxt == F:
            break
        F = nxt
    ok = [t for t in trace if t[2] <= tol]
    if ok:
        return min(ok, key=lambda t: t[0])[0], trace
    return F, trace


def _run_candidate(fn, src, target, needs_relax, relax_iters, sharp, ref_surf,
                   sym_plane=None, half_src=None, half_surf=None,
                   adaptive_density: bool = True, density_strength: float = 2.5) -> PolyMesh | None:
    if sym_plane is not None and half_src is not None and half_surf is not None:
        pm = fn(half_src, max(12, int(round(target / 2.0))), half_surf)
        if pm is None:
            return None
        if needs_relax and pm.n_faces:
            pm = relax_project(pm, half_surf, relax_iters, preserve_sharp=sharp, sym_plane=sym_plane,
                               adaptive_density=adaptive_density, density_strength=density_strength)
        return mirror_and_weld(pm, sym_plane)
    pm = fn(src, target, ref_surf)
    if pm is None:
        return None
    if needs_relax and pm.n_faces:
        pm = relax_project(pm, ref_surf, relax_iters, preserve_sharp=sharp,
                           adaptive_density=adaptive_density, density_strength=density_strength)
    return pm


# ------------------------------------------------------------- candidates
def _candidates(s: Settings, hard: bool, sharp: bool = False,
                thin_shell: bool = False, has_extra_features: bool = False):
    c = s.crease_angle if sharp else 0.0
    q = s.quality
    want_hs = (hard or sharp or has_extra_features) and not thin_shell
    if s.topology == "quad":
        cands = []
        if want_hs:
            cands.append(("hs_exact",
                          lambda r, t, sf: hardsurface.hard_surface_exact(
                              r, t, sf, want_quads=True, minimal_planar=False,
                              density_strength=s.density_strength),
                          False))
        cands.append(("quad_field", lambda r, t, sf: methods.quad_field(r, t, c, extrinsic=True, smooth_iter=2), True))
        if q in ("balanced", "best"):
            cands.append(("quad_patch",
                          lambda r, t, sf: quadpatch.quad_patch(r, t, c, adaptive_strength=2.0 if s.adaptive else 0.0),
                          True))
            cands.append(("quad_field_intrinsic",
                          lambda r, t, sf: methods.quad_field(r, t, c, extrinsic=False, smooth_iter=2), True))
            if s.adaptive and not hard:
                cands.append(("quad_adaptive",
                              lambda r, t, sf: methods.quad_adaptive(r, t), True))
        if q == "best":
            cands.append(("quad_field_raw",
                          lambda r, t, sf: methods.quad_field(r, t, c, extrinsic=True, smooth_iter=0,
                                                              align_boundaries=thin_shell), True))
            cands.append(("quad_iso", lambda r, t, sf: methods.quad_iso(r, t, c or 180.0, adaptive=False), True))
    else:
        game = s.mode == "game"
        cands = []
        if want_hs:
            cands.append(("hs_exact",
                          lambda r, t, sf: hardsurface.hard_surface_exact(
                              r, t, sf, want_quads=False, minimal_planar=game,
                              density_strength=s.density_strength),
                          False))
        if game or q != "fast":
            cands.append(("tri_qem", lambda r, t, sf: methods.tri_qem(r, t, hard), False))
        if (not game) or q != "fast":
            cands.append(("tri_iso", lambda r, t, sf: methods.tri_iso(r, t, c or 180.0, adaptive=s.adaptive), True))
        if q == "best":
            cands.append(("tri_qem_curved", lambda r, t, sf: methods.tri_qem(r, t, False), False))
            cands.append(("tri_iso_uniform", lambda r, t, sf: methods.tri_iso(r, t, c or 180.0, adaptive=False), True))
    return cands


# -------------------------------------------------------------- per-part core
def _remesh_part(part: SemanticPart, base_settings: Settings, has_texture: bool,
                 budget_override: int, limits: tuple[int, int],
                 p0: float, p1: float, tag: str, log: Logger,
                 hints: BlenderHints | None = None,
                 global_sym=None, is_multi_part: bool = False):
    """Run repair -> symmetry -> budget -> candidate race -> self-heal -> subdiv on one part."""
    def plog(stage, frac, msg):
        log(stage, p0 + (p1 - p0) * frac, f"{tag}{msg}")

    a = part.analysis
    thin = part.kind == "thin_shell"
    s = base_settings.resolve(a, has_texture=has_texture)
    if thin and base_settings.topology == "auto":
        s.topology = "quad"

    fuse_strict = (base_settings.part_mode == "fuse") or (part.kind == "broken_soup" and base_settings.part_mode != "separate")
    ref, rinfo = repair(part.mesh, a, s.repair, s.quality, s.merge_parts, thin_shell=thin,
                        fuse_strict=fuse_strict, preserve_sharp=s.preserve_sharp,
                        crease_angle=s.crease_angle,
                        log=lambda m: plog("repair", 0.08, m))
    if len(ref.faces) == 0:
        raise RuntimeError("Repair produced an empty mesh")
    plog("repair", 0.14, f"reference ({part.kind}): {len(ref.faces)} faces, steps={rinfo['steps']}")

    # If repair rebuilt/welded triangle soup, re-check hard_surface on the clean reference
    # (unwelded soup has no shared edges, so dihedral angles couldn't be measured pre-repair).
    if rinfo.get("rebuilt") or a["boundary_edges"] > a["faces"]:
        ref_hard = analyze(ref, s.crease_angle, check_intersections=False)["hard_surface"]
    else:
        ref_hard = a["hard_surface"]
    hard = ref_hard and not thin
    extra_segs = hints.feature_segments if hints is not None else None
    sh_segs = hints.shading_sharp_segments if hints is not None else None
    sm_segs = hints.smooth_override_segments if hints is not None else None
    has_sh = bool(hints.has_shading_info) if hints is not None else False
    dens_pts = hints.density_points if hints is not None else None
    dens_vals = hints.density_values if hints is not None else None
    # Detect real sharp feature edges even on curved-dominant hard-surface models (e.g. helmets,
    # armor plates, sci-fi receivers, weapon barrels with razor-sharp cutouts/crests) whenever
    # preserve_sharp is enabled, while avoiding triggering on smooth organic sculpts with stray slivers.
    probe_sharp = (s.preserve_sharp and not thin) or (extra_segs is not None)
    ref_surf = Surface(ref, crease_angle=s.crease_angle, use_sharp=probe_sharp,
                       extra_feature_segs=extra_segs, density_pts=dens_pts, density_vals=dens_vals,
                       shading_sharp_segs=sh_segs, smooth_override_segs=sm_segs, has_shading_info=has_sh)
    has_meaningful_sharp = False
    if probe_sharp and not hard and extra_segs is None:
        se_idx = ref_surf.feature_edge_indices()
        if len(se_idx) >= 12:
            s_seg, _, _ = ref_surf.features()
            sharp_len = float(np.linalg.norm(s_seg.b - s_seg.a, axis=1).sum())
            # Require coherent 1D crease chains (high degree-2 fraction, few isolated noise spikes)
            # so curved hard-surface models (helmets/armor) trigger while noisy 3D scans do not!
            vdeg = np.bincount(se_idx.ravel(), minlength=len(ref.vertices))
            nz = vdeg[vdeg > 0]
            frac_deg2 = float(np.mean(nz == 2)) if len(nz) else 0.0
            frac_deg1 = float(np.mean(nz == 1)) if len(nz) else 1.0
            if sharp_len >= 0.35 * max(ref_surf.diag, 1e-30) and frac_deg2 >= 0.72 and frac_deg1 <= 0.15:
                has_meaningful_sharp = True
    sharp = s.preserve_sharp and not thin and (hard or has_meaningful_sharp or (extra_segs is not None))
    if not sharp and extra_segs is None:
        ref_surf.use_sharp = False
        ref_surf._features = None

    # Symmetry detection: on multi-part models, only apply the GLOBAL symmetry plane to parts
    # that genuinely straddle it (prevents off-center teeth/eyes from getting bogus local symmetry).
    sym_plane = None
    if len(ref.faces) >= 24:
        if is_multi_part and global_sym is not None:
            sd = global_sym.signed_dist(ref.vertices)
            if float(sd.min()) < -0.02 * ref_surf.diag and float(sd.max()) > 0.02 * ref_surf.diag:
                # Verify this part itself is symmetric across the global plane.
                pts = ref.vertices[::max(1, len(ref.vertices) // 2000)]
                mp = global_sym.reflect(pts)
                merr = float(ref_surf.closest(mp)[3].mean()) / max(ref_surf.diag, 1e-30)
                if merr < 0.015:
                    sym_plane = global_sym
        elif not is_multi_part:
            sym_plane = detect_symmetry(ref, s.symmetry, ref_surf)
        else:
            # Multi-part without a global plane: only allow local symmetry on large central parts.
            if part.weight >= 0.30:
                sym_plane = detect_symmetry(ref, s.symmetry, ref_surf)
    half_ref = half_surf = None
    if sym_plane is not None:
        h = slice_half(ref, sym_plane)
        if len(h.faces) >= 12:
            half_ref = h
            half_surf = Surface(h, crease_angle=s.crease_angle, use_sharp=sharp or (extra_segs is not None),
                                extra_feature_segs=extra_segs, density_pts=dens_pts, density_vals=dens_vals,
                                shading_sharp_segs=sh_segs, has_shading_info=has_sh)
            plog("symmetry", 0.18, f"locked to {sym_plane.axis}-plane (err={sym_plane.mean_err:.2e})")
        else:
            sym_plane = None

    if budget_override > 0:
        target = int(budget_override)
        trace_b, trace_r = [], []
    else:
        tri_budget, trace_b = auto_budget(ref, ref_surf, s.mode, hard, limits, plog)
        target = tri_budget if s.topology == "tri" else max(tri_budget, min(limits[0], 200))
        if s.topology == "tri" and s.mode == "photoreal":
            target = int(tri_budget * 1.6)
        trace_r = []

    work_ref = methods.qem_proxy(ref, min(max(120_000, target * 12), 250_000))
    work_half = methods.qem_proxy(half_ref, min(max(60_000, target * 6), 140_000)) if half_ref is not None else None
    cands = _candidates(s, hard, sharp=sharp, thin_shell=thin, has_extra_features=(extra_segs is not None))

    # Prioritize curvature-adaptive quad solver when sharp anatomical tips (teeth/claws/horns) exist,
    # and trim slow redundant fallbacks on tiny sub-parts (< 400 faces).
    has_tips = len(ref_surf.protrusion_tips()) > 0
    if has_tips and s.topology == "quad":
        adapt = [c for c in cands if c[0] == "quad_adaptive"]
        if adapt:
            cands = adapt + [c for c in cands if c[0] != "quad_adaptive"]
    if len(ref.faces) < 400 and len(cands) > 3:
        cands = [c for c in cands if c[0] not in ("quad_field_intrinsic", "quad_field_raw", "quad_iso", "tri_iso_uniform")]

    ref_cand = next((c for c in cands if c[2]), None)
    if budget_override <= 0 and ref_cand is not None:
        _, fn0, needs_relax0 = ref_cand
        nf = len(ref.faces)
        if s.mode == "photoreal" and s.quality == "best":
            dense_cap = int(nf * 1.25)
        else:
            dense_cap = int(nf * (0.5 if s.topology == "quad" else 1.0))
        cap = max(dense_cap, min(3 * nf, 20_000))
        lo, hi = limits
        hi = min(hi, max(cap, lo))
        target, trace_r = refine_budget(fn0, work_ref, ref_surf, target, AUTO_TOLERANCE[s.mode],
                                        (lo, hi), needs_relax0, sharp, plog,
                                        sym_plane=sym_plane, half_src=work_half, half_surf=half_surf)
    plog("budget", 0.25, f"target {target} {'quads' if s.topology == 'quad' else 'triangles'}")

    tol = AUTO_TOLERANCE[s.mode]
    want_q = s.topology == "quad"
    fallback_names = {"quad_field_intrinsic", "quad_field_raw", "quad_iso", "tri_iso_uniform", "tri_qem_curved"}
    if has_tips:
        fallback_names.add("quad_patch")
    scored = []
    for i, (name, fn, needs_relax) in enumerate(cands):
        # Early-exit short-circuit: once primary solvers already achieve an elite result,
        # skip slower trailing fallbacks (2-3x faster with zero quality loss).
        if name in fallback_names and len(scored) >= 1:
            top_sc, _, _, top_m = min(scored, key=lambda x: x[0])
            if (top_sc < 2.0 and top_m["mean_dist"] <= 0.6 * tol
                    and top_m["flipped_fraction"] < 0.002
                    and (not want_q or top_m["quad_ratio"] >= 0.99)):
                continue
        frac = 0.28 + 0.50 * i / max(len(cands), 1)
        plog("remesh", frac, f"candidate {i + 1}/{len(cands)}: {name}")
        try:
            use_full = name.startswith("tri_qem") or name == "hs_exact"
            src = ref if use_full else work_ref
            hsrc = half_ref if use_full else work_half
            pm = _run_candidate(fn, src, target, needs_relax, RELAX_ITERS[s.quality], sharp, ref_surf,
                                sym_plane=sym_plane, half_src=hsrc, half_surf=half_surf,
                                adaptive_density=(s.adaptive and not hard),
                                density_strength=s.density_strength)
            if pm is None or pm.n_faces == 0:
                plog("remesh", frac, f"{name} skipped (not applicable)")
                continue
            m = evaluate(pm, ref_surf, target, tol, want_quads=want_q)
        except Exception as e:
            plog("remesh", frac, f"{name} failed: {e!r}")
            continue
        if not m.get("faces"):
            plog("remesh", frac, f"{name} produced no faces")
            continue
        m["method"] = name
        scored.append((m["score"], name, pm, m))
        plog("remesh", frac, f"{name}: score={m['score']:.3f} faces={m['faces']} "
                             f"err={m['mean_dist']:.2e} quality={m['mean_quality']:.2f} quads={m['quad_ratio']:.0%}")
    if not scored:
        raise RuntimeError(f"All remeshing strategies failed on part ({part.kind})")
    scored.sort(key=lambda x: x[0])
    _, best_name, best, best_m = scored[0]
    plog("select", 0.80, f"winner: {best_name}")

    # Closed-loop local self-healing (quality repair + localized error-pocket & density refinement).
    # Never add 3x3 transition collars to SubD cages (unless artist painted density) or to
    # hs_exact / quad_adaptive (which already resolve every sharp feature & tooth tip directly).
    heal_info = None
    if s.self_heal:
        can_refine = (not s.subdiv_ready or ref_surf.has_density) and best_name not in ("hs_exact", "quad_adaptive")
        healed, heal_info = heal_mesh(best, ref_surf, tol, sym_plane=sym_plane,
                                      allow_refine=can_refine,
                                      density_strength=s.density_strength)
        if heal_info["refined_faces"] or heal_info["quality_healed_verts"]:
            healed_m = evaluate(healed, ref_surf, healed.n_faces, tol, want_quads=s.topology == "quad")
            if (ref_surf.has_density
                    or (healed_m["mean_dist"] <= max(best_m["mean_dist"] * 1.02, tol * 0.5)
                        and healed_m["mean_quality"] >= best_m["mean_quality"] - 0.04)):
                best = healed
                best_m = healed_m
                plog("heal", 0.85, f"healed {heal_info['quality_healed_verts']} verts, "
                                   f"refined {heal_info['refined_faces']} hot faces -> {best.n_faces} faces")
            else:
                heal_info["rejected"] = True

    # Safe topological quad pole cleanup (removes valence-2 doublets & valence-3 diamonds on
    # unlocked interior quads across ALL quad solvers without disturbing creases or symmetry!).
    if s.topology == "quad" and best.quad_ratio >= 0.99 and best_name != "hs_exact":
        from .topology import cleanup_quad_poles
        feat_v = best.meta.get("feature_vertices")
        lmask = np.zeros(len(best.vertices), dtype=bool)
        if feat_v is not None and len(feat_v):
            fv = np.asarray(feat_v, dtype=np.int64)
            lmask[fv[fv < len(best.vertices)]] = True
        cleaned_pm, n_poles = cleanup_quad_poles(best, ref_surf, locked_mask=lmask, max_passes=2, sym_plane=sym_plane)
        if n_poles > 0:
            cm = evaluate(cleaned_pm, ref_surf, cleaned_pm.n_faces, tol, want_quads=True)
            if (cm["mean_dist"] <= max(best_m["mean_dist"] * 1.03, tol * 0.5)
                    and cm["mean_quality"] >= best_m["mean_quality"] - 0.015
                    and cm["terms"]["topology"] <= best_m["terms"]["topology"]):
                best = cleaned_pm
                best_m = cm
                plog("topology", 0.86, f"cleaned {n_poles} awkward quad poles -> {best.n_faces} quads")

    # Prune degenerate/duplicate faces and remesher-artifact micro-floaters,
    # NEVER deleting real sub-parts (teeth, eyes, claws) that existed in the reference mesh!
    best.clean_faces()
    from .polymesh import split_trimesh
    if len(split_trimesh(ref)) == 1:
        best.prune_floaters(min_face_frac=0.0005 if fuse_strict else 0.01, keep_largest_only=True)

    best.meta["smooth_angle"] = s.crease_angle if (sharp and not s.subdiv_ready) else None

    # Extract ONLY TRUE visual sharp/crease edges (respecting source Blender shading discontinuities
    # AND automatic geometric bevel-ladder detection so smooth rounded bevels NEVER get creased!).
    creases = crease_edges_from_features(best, s.crease_angle, ref_surf=ref_surf) if sharp else None
    preview = None
    subdiv_info = None
    if s.subdiv_ready and s.topology == "quad":
        loops_added = 0
        if s.support_loops and creases is not None and len(creases):
            plog("subdiv", 0.88, "inserting pure-quad holding loops along hard edges")
            # Note: add_support_loops preserves all original crease edge vertex indices 0..n0-1,
            # so `creases` remains the exact set of true sharp edges (never marking inner holding loops!).
            best = add_support_loops(best, creases, width=0.25, surf=ref_surf)
            loops_added = int(best.meta.get("support_loop_quads", 0))
        plog("subdiv", 0.92, "fitting cage so the subdivided surface matches the original")
        # Fit using the same sharp creases Blender applies via SubSurf (use_creases=True),
        # while the pure-quad holding loops ALSO keep edges crisp in apps without crease weights.
        fit_creases = creases if (creases is not None and len(creases)) else None
        cage, preview = fit_cage(best, ref_surf, fit_creases)
        # Fast sampled vertex-distance check (avoids building two 250k-face KDTrees just for logging).
        pv = preview.vertices
        step_p = max(1, len(pv) // 12_000)
        fit_err = float(ref_surf.closest(pv[::step_p])[3].mean() / max(ref_surf.diag, 1e-30))
        subdiv_info = {
            "fitted_mean_dist": fit_err,
            "crease_edges": 0 if creases is None else int(len(creases)),
            "support_loop_quads": loops_added,
        }
        plog("subdiv", 0.98, f"subdivided cage fitted (err={fit_err:.2e}, support quads={loops_added})")
        cage.meta = dict(best.meta)
        cage.meta["smooth_angle"] = None
        best = cage

    part_report = {
        "kind": part.kind,
        "repair": rinfo,
        "symmetry": None if sym_plane is None else {"axis": sym_plane.axis, "mean_err": sym_plane.mean_err},
        "target_faces": target,
        "budget_search": trace_b,
        "budget_refine": trace_r,
        "candidates": [x[3] for x in scored],
        "winner": best_name,
        "heal": heal_info,
        "subdiv": subdiv_info,
        "metrics": best_m,
    }
    return best, ref, ref_surf, creases, preview, part_report, s


# --------------------------------------------------------------- pipeline
def remesh_mesh(mesh: trimesh.Trimesh, settings: Settings, colors: ColorSource | None = None,
                log: Logger | None = None, hints: BlenderHints | None = None) -> Result:
    log = log or _default_log
    t0 = time.time()
    settings.validate()
    report: dict = {"timings": {}}

    def lap(name):
        report["timings"][name] = round(time.time() - t0, 2)

    log("analyze", 0.02, f"{len(mesh.faces)} faces")
    a = analyze(mesh, settings.crease_angle, check_intersections=len(mesh.faces) < 350_000, hints=hints)
    report["input"] = a
    s_global = settings.resolve(a, has_texture=colors is not None)
    report["settings"] = s_global.to_dict()
    g_str = str(a["genus"]) if a.get("genus") is not None else "open"
    log("analyze", 0.05,
        f"class={a.get('mesh_class', 'UNKNOWN')} severity={a['severity']} hard_surface={a['hard_surface']} "
        f"genus={g_str} components={a['components']} nonmanifold={a['nonmanifold_edges']} "
        f"holes={a['boundary_edges']} creases={a.get('true_crease_count', 0)} bevels={a.get('bevel_rib_count', 0)} "
        f"noise={a.get('surface_noise', 0.0):.3f} labels=+{a.get('user_crease_labels', 0)}/-{a.get('user_smooth_labels', 0)} "
        f"self-intersections={a['self_intersection_fraction']:.1%}")

    if settings.per_part:
        parts = classify_parts(mesh, settings.crease_angle, settings.merge_parts,
                               part_mode=settings.part_mode, min_part_pct=settings.min_part_pct)
    else:
        kind = "broken_soup" if a["severity"] == "broken" else ("hard_surface" if a["hard_surface"] else "organic")
        parts = [SemanticPart(mesh, kind, a, 1.0)]
    if len(parts) > 1:
        summary = ", ".join(f"{p.kind}({len(p.mesh.faces)}f)" for p in parts)
        log("analyze", 0.07, f"hybrid per-part mode: {len(parts)} semantic parts [{summary}]")
    lap("analyze")

    # Detect global symmetry plane once for multi-part models so sub-parts share the global axis.
    global_sym = None
    if len(parts) > 1 and settings.symmetry != "off" and len(mesh.faces) >= 24:
        g_surf = Surface(mesh, use_sharp=False, samples=min(max(2 * len(mesh.faces), 40_000), 200_000))
        global_sym = detect_symmetry(mesh, settings.symmetry, g_surf)

    lo_g, hi_g = AUTO_FACE_LIMITS[settings.mode]
    out_meshes, out_refs, out_creases, part_reports = [], [], [], []
    v_off = 0
    best_preview = None
    last_s = s_global
    n_parts = len(parts)
    for idx, part in enumerate(parts):
        p0 = 0.08 + 0.68 * idx / n_parts
        p1 = 0.08 + 0.68 * (idx + 1) / n_parts
        tag = f"[part {idx + 1}/{n_parts} {part.kind}] " if n_parts > 1 else ""
        if settings.target_faces > 0:
            p_budget = max(48, int(round(settings.target_faces * part.weight)))
            p_limits = (48, max(p_budget, 200))
        else:
            p_budget = 0
            p_limits = (max(120, int(round(lo_g * part.weight))), max(400, int(round(hi_g * part.weight))))
        pm, ref, ref_surf, creases, preview, prep, ps = _remesh_part(
            part, settings, colors is not None, p_budget, p_limits, p0, p1, tag, log,
            hints=hints, global_sym=global_sym, is_multi_part=(n_parts > 1))
        out_meshes.append(pm)
        out_refs.append(ref)
        if creases is not None and len(creases):
            out_creases.append(creases + v_off)
        v_off += len(pm.vertices)
        part_reports.append(prep)
        best_preview = preview
        last_s = ps

    lap("remesh")

    if n_parts == 1:
        best = out_meshes[0]
        full_ref = out_refs[0]
        p0r = part_reports[0]
        report["repair"] = p0r["repair"]
        report["symmetry"] = p0r["symmetry"]
        report["target_faces"] = p0r["target_faces"]
        report["budget_search"] = p0r["budget_search"]
        report["budget_refine"] = p0r["budget_refine"]
        report["candidates"] = p0r["candidates"]
        report["winner"] = p0r["winner"]
        report["heal"] = p0r["heal"]
        if p0r["subdiv"] is not None:
            report["subdiv"] = p0r["subdiv"]
        best_m = p0r["metrics"]
        s = last_s
    else:
        best = PolyMesh.concatenate(out_meshes)
        # Keep hard-edge shading if any part wanted sharp normals.
        angles = [m.meta.get("smooth_angle") for m in out_meshes if m.meta.get("smooth_angle") is not None]
        best.meta["smooth_angle"] = min(angles) if angles else None
        full_ref = trimesh.util.concatenate(out_refs)
        full_surf = Surface(full_ref, crease_angle=s_global.crease_angle, use_sharp=False)
        best_m = evaluate(best, full_surf, best.n_faces, AUTO_TOLERANCE[s_global.mode],
                          want_quads=s_global.topology == "quad")
        report["parts"] = part_reports
        report["repair"] = {"steps": sorted({st for pr in part_reports for st in pr["repair"].get("steps", [])})}
        report["winner"] = "hybrid(" + "+".join(sorted({pr["winner"] for pr in part_reports})) + ")"
        report["target_faces"] = sum(pr["target_faces"] for pr in part_reports)
        s = s_global

    creases_all = np.vstack(out_creases) if out_creases else None
    face_mats = transfer_face_materials(best, hints) if hints is not None else None
    res = Result(mesh=best, settings=s, report=report, creases=creases_all,
                 subdiv_preview=best_preview, face_materials=face_mats)

    if s.uv:
        log("uv", 0.80, "unwrapping (quad-preserving)")
        res.mesh = unwrap(res.mesh, s.texture_size)
        lap("uv")
        if s.bake_normal or s.bake_albedo:
            bake_ref_surf = ref_surf if n_parts == 1 else Surface(full_ref, crease_angle=s.crease_angle, use_sharp=False)
            same_mesh = (len(full_ref.faces) == len(mesh.faces)
                         and np.array_equal(full_ref.faces, mesh.faces)
                         and len(full_ref.vertices) == len(mesh.vertices))
            if s.bake_albedo and colors is not None:
                color_surf = bake_ref_surf if same_mesh else Surface(mesh, use_sharp=False)
            else:
                color_surf = None
            baked = bake(res.mesh, s.texture_size, bake_ref_surf if s.bake_normal else None, color_surf,
                         colors if s.bake_albedo else None, s.normal_convention,
                         log=lambda m: log("bake", 0.86, m))
            res.textures = {k: v for k, v in baked.items() if k in ("normal", "albedo", "metallic_roughness")}
            report["bake_coverage"] = baked["coverage"]
            lap("bake")

    if s.lods > 0:
        log("lod", 0.92, f"building {s.lods} LODs")
        res.lods = make_lods(res.mesh, s.lods)
        for lod in res.lods:
            lod.meta["smooth_angle"] = res.mesh.meta.get("smooth_angle")
        report["lods"] = [l.n_faces for l in res.lods]
        lap("lod")

    report["output"] = {"faces": res.mesh.n_faces, "vertices": int(len(res.mesh.vertices)),
                        "quad_ratio": res.mesh.quad_ratio, **{k: best_m[k] for k in
                        ("mean_dist", "p95_dist", "max_dist", "normal_dev_deg", "mean_quality", "irregular_vertices")}}
    report["timings"]["total"] = round(time.time() - t0, 2)
    return res


def _plain_subdivide(pm: PolyMesh, creases):
    from .subdiv import catmull_clark_operator
    S, faces, _ = catmull_clark_operator(pm, creases)
    return S @ pm.vertices, faces


def save_result(res: Result, out_dir: str, name: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    files = {}
    tex = {}
    for kind, img in res.textures.items():
        p = os.path.join(out_dir, f"{name}_{kind}.png")
        save_png(p, img)
        tex[kind] = p
        files[kind] = p
    material = None
    if res.mesh.uvs is not None:
        material = {"name": f"{name}_mat",
                    "albedo": os.path.basename(tex["albedo"]) if "albedo" in tex else None,
                    "normal": os.path.basename(tex["normal"]) if "normal" in tex else None}
    obj = os.path.join(out_dir, f"{name}_remeshed.obj")
    write_obj(obj, res.mesh, material)
    files["obj"] = obj
    if res.settings.export_glb:
        glb = os.path.join(out_dir, f"{name}_remeshed.glb")
        write_glb(glb, res.mesh, tex.get("albedo"), tex.get("normal"), tex.get("metallic_roughness"))
        files["glb"] = glb
    for i, lod in enumerate(res.lods, 1):
        p = os.path.join(out_dir, f"{name}_LOD{i}.glb")
        write_glb(p, lod, tex.get("albedo"), tex.get("normal"), tex.get("metallic_roughness"))
        files[f"lod{i}"] = p
    if res.creases is not None and len(res.creases):
        p = os.path.join(out_dir, f"{name}_creases.json")
        with open(p, "w") as fh:
            json.dump({"edges": res.creases.tolist()}, fh)
        files["creases"] = p
    if res.face_materials is not None and len(res.face_materials):
        p = os.path.join(out_dir, f"{name}_materials.npy")
        np.save(p, res.face_materials)
        files["materials"] = p
    res.report["files"] = files
    rp = os.path.join(out_dir, f"{name}_report.json")
    with open(rp, "w") as fh:
        json.dump(res.report, fh, indent=2, default=_json_default)
    files["report"] = rp
    return files


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


def remesh_file(path: str, out_dir: str, settings: Settings | None = None, log: Logger | None = None,
                name: str | None = None, hints_path: str | None = None) -> dict:
    settings = settings or Settings()
    log = log or _default_log
    log("load", 0.0, path)
    model = load(path)
    hints = model.hints
    if hints_path and hints is None:
        from .bridge import load_bridge
        _, hints = load_bridge(hints_path)
    res = remesh_mesh(model.mesh, settings, model.colors, log, hints=hints)
    files = save_result(res, out_dir, name or model.name)
    log("done", 1.0, f"wrote {files['obj']}")
    return res.report
