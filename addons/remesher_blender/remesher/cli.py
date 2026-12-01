"""Command line: `remesher model.fbx -o out/ --mode game`."""

from __future__ import annotations

import argparse
import json
import sys

from .config import MODES, PART_MODES, QUALITIES, REPAIRS, SYMMETRIES, TOPOLOGIES, Settings


def _tri(v: str):
    v = v.lower()
    if v == "auto":
        return None
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("expected auto/on/off")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="remesher", description="One-click remeshing for broken 3D models.")
    p.add_argument("input", nargs="?", help="mesh file (obj, ply, stl, glb, gltf, off, 3mf, ...)")
    p.add_argument("-o", "--out", default=None, help="output directory (default: <input>_remeshed)")
    p.add_argument("--preset", default=None, help="apply a built-in quality preset (see --list-presets)")
    p.add_argument("--list-presets", action="store_true", help="print all available presets and exit")
    p.add_argument("--name", default=None, help="output base name")
    p.add_argument("--mode", choices=MODES, default="game")
    p.add_argument("--topology", choices=TOPOLOGIES, default="auto")
    p.add_argument("--faces", type=int, default=0, help="target face count (0 = automatic)")
    p.add_argument("--quality", choices=QUALITIES, default="balanced")
    p.add_argument("--repair", choices=REPAIRS, default="auto")
    p.add_argument("--crease-angle", type=float, default=35.0)
    p.add_argument("--no-sharp", action="store_true", help="do not preserve hard edges")
    p.add_argument("--merge-parts", type=_tri, default=None, metavar="auto|on|off")
    p.add_argument("--no-per-part", action="store_true", help="disable hybrid per-part classification")
    p.add_argument("--part-mode", choices=PART_MODES, default="auto",
                   help="auto (hybrid+fuse overlaps) | fuse (single shell) | separate | main_only (drop floaters)")
    p.add_argument("--min-part-pct", type=float, default=0.0,
                   help="drop disconnected islands smaller than this %% of total surface area")
    p.add_argument("--density-strength", type=float, default=2.5,
                   help="density multiplier for painted Blender vertex groups")
    p.add_argument("--symmetry", choices=SYMMETRIES, default="auto", help="bilateral symmetry plane")
    p.add_argument("--subdiv-ready", type=_tri, default=None, metavar="auto|on|off")
    p.add_argument("--support-loops", type=_tri, default=None, metavar="auto|on|off",
                   help="insert pure-quad holding loops along hard edges for SubD")
    p.add_argument("--no-heal", action="store_true", help="disable closed-loop local self-healing")
    p.add_argument("--no-adaptive", action="store_true", help="disable automatic curvature/detail density adaptation")
    p.add_argument("--uv", type=_tri, default=None, metavar="auto|on|off")
    p.add_argument("--bake-normal", type=_tri, default=None, metavar="auto|on|off")
    p.add_argument("--bake-albedo", type=_tri, default=None, metavar="auto|on|off")
    p.add_argument("--texture-size", type=int, default=0)
    p.add_argument("--normal-convention", choices=("opengl", "directx"), default="opengl")
    p.add_argument("--lods", type=int, default=-1)
    p.add_argument("--no-glb", action="store_true")
    p.add_argument("--hints", default=None, help="optional .rmsh.npz Blender hints bundle (sharp/seams/materials/density)")
    p.add_argument("--json-progress", action="store_true", help="emit machine-readable progress lines")
    p.add_argument("--gui", action="store_true", help="launch the local web app instead")
    p.add_argument("--port", type=int, default=8765)
    return p


def settings_from_args(a) -> Settings:
    if getattr(a, "preset", None):
        from .presets import preset_settings
        s = preset_settings(a.preset)
        # Allow explicit CLI flags to override the preset when provided.
        if a.faces:
            s.target_faces = a.faces
        return s
    return Settings(
        mode=a.mode, topology=a.topology, target_faces=a.faces, quality=a.quality, repair=a.repair,
        preserve_sharp=not a.no_sharp, crease_angle=a.crease_angle, adaptive=not a.no_adaptive,
        merge_parts=a.merge_parts,
        per_part=not a.no_per_part, part_mode=a.part_mode, min_part_pct=a.min_part_pct,
        density_strength=a.density_strength, symmetry=a.symmetry, subdiv_ready=a.subdiv_ready,
        support_loops=a.support_loops, self_heal=not a.no_heal, uv=a.uv, bake_normal=a.bake_normal, bake_albedo=a.bake_albedo,
        texture_size=a.texture_size, normal_convention=a.normal_convention, lods=a.lods,
        export_glb=not a.no_glb,
    )


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.list_presets:
        from .presets import PRESETS
        for p in PRESETS:
            print(f"{p.id:18s} [{p.tier:7s}] {p.name} — {p.tagline} ({p.budget_label})")
        return 0
    if a.gui:
        from .gui.server import serve
        serve(port=a.port)
        return 0
    if not a.input:
        build_parser().print_help()
        return 2

    import os
    from .pipeline import remesh_file

    out = a.out or os.path.splitext(a.input)[0] + "_remeshed"

    if a.json_progress:
        def log(stage, progress, msg):
            sys.stdout.write(json.dumps({"stage": stage, "progress": round(progress, 4), "message": msg}) + "\n")
            sys.stdout.flush()
    else:
        log = None
    try:
        report = remesh_file(a.input, out, settings_from_args(a), log=log, name=a.name, hints_path=a.hints)
    except Exception as e:
        if a.json_progress:
            sys.stdout.write(json.dumps({"stage": "error", "progress": 1.0, "message": repr(e)}) + "\n")
        else:
            print(f"error: {e}", file=sys.stderr)
        return 1
    if a.json_progress:
        sys.stdout.write(json.dumps({"stage": "result", "progress": 1.0, "files": report["files"],
                                     "output": report["output"], "winner": report["winner"]}) + "\n")
    else:
        o = report["output"]
        print(f"\n{report['winner']}: {o['faces']} faces ({o['quad_ratio']:.0%} quads), "
              f"mean deviation {o['mean_dist']:.2e} of bbox diagonal, element quality {o['mean_quality']:.2f}")
        for k, v in report["files"].items():
            print(f"  {k:8s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
