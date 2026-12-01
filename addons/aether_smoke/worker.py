"""Aether Smoke — Isolated Apple Metal GPU Worker Process.

Runs completely outside Blender's GUI process so our Metal GPU compute context NEVER
contends with Blender 5.3's EEVEE Metal or Cycles Metal GPU renderers.
Supports two modes:
  1. Batch Bake:   python worker.py /path/to/job.json
  2. Live Daemon:  python worker.py --interactive  (newline-delimited JSON over stdin/stdout)
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

# Ensure sibling modules (solver.py) are importable when invoked as a script
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import solver


def _make_emitters(ems_raw: list[dict]) -> list[solver.EmitterData]:
    return [
        solver.EmitterData(
            cx=float(e["cx"]), cy=float(e["cy"]), cz=float(e["cz"]),
            rx=float(e["rx"]), ry=float(e["ry"]), rz=float(e["rz"]),
            vx=float(e["vx"]), vy=float(e["vy"]), vz=float(e["vz"]),
            radial_vel=float(e["radial_vel"]),
            density=float(e["density"]),
            temperature=float(e["temperature"]),
            fuel=float(e["fuel"]),
            noise_amp=float(e["noise_amp"]),
            noise_scale=float(e["noise_scale"]),
            shape=int(e["shape"]),
        )
        for e in ems_raw
    ]


def _make_params(nx: int, ny: int, nz: int, voxel_size: float, dt: float, sim_time: float, sim_cfg: dict) -> solver.SimParams:
    return solver.SimParams(
        nx=nx, ny=ny, nz=nz,
        dt=dt, voxel_size=float(voxel_size), time=sim_time,
        buoyancy=float(sim_cfg["buoyancy"]),
        smoke_weight=float(sim_cfg["smoke_weight"]),
        vorticity=float(sim_cfg["vorticity"]),
        curl_strength=float(sim_cfg["curl_strength"]),
        curl_scale=float(sim_cfg["curl_scale"]),
        curl_speed=float(sim_cfg["curl_speed"]),
        disturbance=float(sim_cfg.get("disturbance", 0.0)),
        disturb_scale=float(sim_cfg.get("disturb_scale", 0.14)),
        shredding=float(sim_cfg.get("shredding", 0.0)),
        wisp_sharpen=float(sim_cfg.get("wisp_sharpen", 0.35)),
        turb_cool_boost=float(sim_cfg.get("turb_cool_boost", 0.65)),
        density_dissolve=float(sim_cfg["density_dissolve"]),
        temp_cooling=float(sim_cfg["temp_cooling"]),
        fuel_burn_rate=float(sim_cfg["fuel_burn_rate"]),
        flame_decay=float(sim_cfg["flame_decay"]),
        heat_release=float(sim_cfg["heat_release"]),
        soot_yield=float(sim_cfg["soot_yield"]),
        expansion=float(sim_cfg["expansion"]),
        vel_damping=float(sim_cfg["vel_damping"]),
        wind_x=float(sim_cfg["wind"][0]),
        wind_y=float(sim_cfg["wind"][1]),
        wind_z=float(sim_cfg["wind"][2]),
        wind_gust=float(sim_cfg["wind_gust"]),
        closed_floor=int(sim_cfg["closed_floor"]),
        closed_walls=int(sim_cfg["closed_walls"]),
        sor_omega=1.65,
        rb_parity=0,
        tx_cnt=(nx + 7) // 8,
        ty_cnt=(ny + 7) // 8,
        tz_cnt=(nz + 3) // 4,
    )


def _load_mesh_bank(npz_path: str | None, meta_list: list[dict]) -> dict[str, dict]:
    """Load saved collider triangle arrays from an .npz file."""
    bank = {}
    if not npz_path or not os.path.isfile(npz_path) or not meta_list:
        return bank
    with np.load(npz_path) as data:
        for item in meta_list:
            key = item["key"]
            if key in data:
                bank[key] = {
                    "local_tris": np.ascontiguousarray(data[key], dtype=np.float32),
                    "is_closed": bool(item.get("is_closed", True)),
                }
    return bank


def run_batch(job_path: str):
    with open(job_path, "r", encoding="utf-8") as fh:
        job = json.load(fh)

    if job.get("cmd") == "device_name":
        print(json.dumps({"device": solver.get_gpu_device_name()}), flush=True)
        return

    nx = int(job["nx"])
    ny = int(job["ny"])
    nz = int(job["nz"])
    voxel_size = float(job["voxel_size"])
    origin = tuple(float(v) for v in job["origin"])
    cache_dir = str(job["cache_dir"])
    f_start = int(job["frame_start"])
    f_end = int(job["frame_end"])
    dt = float(job["dt"])
    pressure_iters = int(job["pressure_iters"])
    substeps = int(job["substeps"])
    export_fire = bool(job["export_fire"])
    sim_cfg = job["sim"]
    frames_emitters = job["frames_emitters"]
    collider_vel_scale = float(job.get("collider_vel_scale", 1.5))

    # Load per-frame Metal GPU collider meshes & transforms
    mesh_bank = _load_mesh_bank(job.get("collider_meshes_path"), job.get("collider_meshes_meta") or [])
    frames_colliders = job.get("frames_colliders") or []
    solid_path = job.get("solid_mask_path")
    field_path = job.get("field_points_path")
    field_pts = dict(np.load(field_path)) if field_path and os.path.isfile(field_path) else None

    os.makedirs(cache_dir, exist_ok=True)
    for fn in os.listdir(cache_dir):
        if fn.startswith("smoke_") and fn.endswith(".vdb"):
            try:
                os.remove(os.path.join(cache_dir, fn))
            except OSError:
                pass

    t0 = time.perf_counter()
    sim = solver.AetherMetalSession(nx, ny, nz, voxel_size, origin)
    try:
        if not mesh_bank and solid_path and os.path.isfile(solid_path):
            mask = np.load(solid_path)
            sim.set_solid_mask(mask)

        n_frames = f_end - f_start + 1
        prev_mats: dict[str, np.ndarray] = {}
        static_voxelized = False

        for idx in range(n_frames):
            frame = f_start + idx
            emitters = _make_emitters(frames_emitters[idx] if idx < len(frames_emitters) else [])
            params = _make_params(nx, ny, nz, voxel_size, dt, float(idx * dt), sim_cfg)
            if field_pts is not None:
                pts = field_pts.get(f"f{idx}", np.zeros((0, 4), np.float32))
                sim.set_source_mask(solver.splat_source_mask(pts, nx, ny, nz))

            # Update per-frame moving/static colliders directly on Metal GPU!
            frame_substeps = substeps
            if mesh_bank and idx < len(frames_colliders):
                fcols = frames_colliders[idx]
                entries = []
                any_moved = False
                for fc in fcols:
                    key = fc["key"]
                    mdata = mesh_bank.get(key)
                    if mdata is None:
                        continue
                    m_curr = np.asarray(fc["mat"], dtype=np.float32).reshape(4, 4)
                    m_prev = prev_mats.get(key, m_curr)
                    if not np.allclose(m_curr, m_prev, atol=1e-5):
                        any_moved = True
                    prev_mats[key] = m_curr
                    entries.append({
                        "local_tris": mdata["local_tris"],
                        "is_closed": mdata["is_closed"],
                        "mat_curr": m_curr,
                        "mat_prev": m_prev,
                        "vel_scale": collider_vel_scale,
                    })

                if idx == 0 or any_moved or not static_voxelized:
                    sim.voxelize_colliders(entries, dt_frame=dt, vel_scale=collider_vel_scale)
                    static_voxelized = True
                if any_moved:
                    # Extra substep prevents tunneling when colliders sweep fast through smoke
                    frame_substeps = max(frame_substeps, 2)

            sim.step(params, emitters, pressure_iters=pressure_iters, substeps=frame_substeps)
            vdb_path = os.path.join(cache_dir, f"smoke_{frame:04d}.vdb")
            sim.queue_vdb_export(vdb_path, export_fire=export_fire)

        total_bytes = sim.wait_exports()
    finally:
        sim.close()

    elapsed = time.perf_counter() - t0
    print(json.dumps({
        "ok": True,
        "elapsed": elapsed,
        "total_bytes": total_bytes,
        "frames": f_end - f_start + 1,
        "dims": [nx, ny, nz],
    }), flush=True)


def run_interactive():
    """Persistent isolated Metal GPU daemon for real-time viewport collider interaction!"""
    sim = None
    nx = ny = nz = 0
    voxel_size = 0.05
    sim_time = 0.0
    mesh_bank: dict[str, dict] = {}
    prev_mats: dict[str, np.ndarray] = {}
    last_had_colliders = False

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")

            if cmd == "quit":
                print(json.dumps({"ok": True}), flush=True)
                break

            elif cmd == "init":
                if sim is not None:
                    sim.close()
                    sim = None
                nx = int(req["nx"])
                ny = int(req["ny"])
                nz = int(req["nz"])
                voxel_size = float(req["voxel_size"])
                origin = tuple(float(v) for v in req["origin"])
                sim = solver.AetherMetalSession(nx, ny, nz, voxel_size, origin)
                sim_time = 0.0
                prev_mats.clear()
                last_had_colliders = False
                mesh_bank = _load_mesh_bank(req.get("collider_meshes_path"), req.get("collider_meshes_meta") or [])
                print(json.dumps({"ok": True, "dims": [nx, ny, nz]}), flush=True)

            elif cmd == "update_meshes":
                mesh_bank = _load_mesh_bank(req.get("collider_meshes_path"), req.get("collider_meshes_meta") or [])
                # Drop prev_mats for removed colliders
                prev_mats = {k: v for k, v in prev_mats.items() if k in mesh_bank}
                print(json.dumps({"ok": True, "count": len(mesh_bank)}), flush=True)

            elif cmd == "reset":
                if sim is not None:
                    sim.reset()
                    sim_time = 0.0
                prev_mats.clear()
                print(json.dumps({"ok": True}), flush=True)

            elif cmd == "step":
                if sim is None:
                    print(json.dumps({"ok": False, "error": "Not initialized"}), flush=True)
                    continue
                t0 = time.perf_counter()
                dt = float(req.get("dt", 1.0 / 24.0))
                vel_dt = float(req.get("vel_dt", dt))
                vel_scale = float(req.get("collider_vel_scale", 1.5))
                pressure_iters = int(req.get("pressure_iters", 14))
                substeps = int(req.get("substeps", 1))
                export_fire = bool(req.get("export_fire", False))
                out_vdb = str(req["out_vdb"])

                # Update live collider positions & compute real-time drag velocities!
                fcols = req.get("colliders") or []
                entries = []
                any_moved = False
                for fc in fcols:
                    key = fc["key"]
                    mdata = mesh_bank.get(key)
                    if mdata is None:
                        continue
                    m_curr = np.asarray(fc["mat"], dtype=np.float32).reshape(4, 4)
                    m_prev = prev_mats.get(key, m_curr)
                    if not np.allclose(m_curr, m_prev, atol=1e-5):
                        any_moved = True
                    prev_mats[key] = m_curr
                    entries.append({
                        "local_tris": mdata["local_tris"],
                        "is_closed": mdata["is_closed"],
                        "mat_curr": m_curr,
                        "mat_prev": m_prev,
                        "vel_scale": vel_scale,
                    })

                if entries or last_had_colliders:
                    sim.voxelize_colliders(entries, dt_frame=max(vel_dt, 1e-3), vel_scale=vel_scale)
                    last_had_colliders = bool(entries)

                emitters = _make_emitters(req.get("emitters") or [])
                fpts = req.get("field_points")
                sim.set_source_mask(None if fpts is None else solver.splat_source_mask(np.asarray(fpts, np.float32), nx, ny, nz))
                params = _make_params(nx, ny, nz, voxel_size, dt, sim_time, req["sim"])
                step_sub = max(substeps, 2) if any_moved else substeps
                sim.step(params, emitters, pressure_iters=pressure_iters, substeps=step_sub)
                sim_time += dt

                # Atomic write via tmp + os.replace so Blender NEVER reads a half-written VDB!
                tmp_vdb = out_vdb + ".tmp"
                nbytes = sim.write_vdb_sync(tmp_vdb, export_fire=export_fire)
                os.replace(tmp_vdb, out_vdb)

                ms = (time.perf_counter() - t0) * 1000.0
                print(json.dumps({"ok": True, "vdb": out_vdb, "ms": round(ms, 1), "bytes": nbytes}), flush=True)

            else:
                print(json.dumps({"ok": False, "error": f"Unknown cmd: {cmd}"}), flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), flush=True)

    if sim is not None:
        sim.close()


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--interactive":
        run_interactive()
        return
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Missing job JSON path"}), flush=True)
        sys.exit(1)
    run_batch(sys.argv[1])


if __name__ == "__main__":
    main()
