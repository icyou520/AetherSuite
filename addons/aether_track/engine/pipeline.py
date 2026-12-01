"""Video -> camera solve, end to end. Writes result.npz + result.json into an output folder."""

import json
import os
import time

import numpy as np

from . import scene, sfm, tracker


def run(video, out_dir, quality="BALANCED", focal_mm=None, sensor_mm=36.0, mode="AUTO", start=0, end=None,
        progress=None, log=None, refine=True, rolling_shutter="AUTO", rs_value=0.0, lens="AUTO"):
    """rolling_shutter: AUTO / OFF / MANUAL (rs_value = readout as a fraction of the frame interval).
    lens: AUTO (fixed unless a zoom is detected) / FIXED / ZOOM."""
    log = log or (lambda *a: None)
    progress = progress or (lambda *a: None)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    def prog_track(i, n):
        progress("track", i, n)

    T, fps = tracker.track(video, quality, start, end, progress=prog_track)
    t_track = time.time() - t0
    log(f"tracked {T.n_frames} frames, {T.n_tracks} tracks, {len(T.tid)} observations in {t_track:.2f}s")
    focal_px = focal_mm / sensor_mm * max(T.W, T.H) if focal_mm else None

    def prog_solve(i, n, stage="solve"):
        progress(stage, i, n)

    S = sfm.Solver(T, focal=focal_px, quality=quality, log=log, progress=prog_solve)
    res = S.run(mode, lens=lens)
    t_kf = time.time() - t0 - t_track
    if refine:
        progress("refine", 0, 1)
        cap = {"FAST": 600, "BALANCED": None, "BEST": None}[quality]
        rounds = {"FAST": 2, "BALANCED": 3, "BEST": 5}[quality]
        ref = sfm.ShotRefiner(S, res, log=log, max_per_frame=cap).run(
            rs_mode=rolling_shutter, rs_value=rs_value, lens=lens, rounds=rounds)
        if ref.get("restart_zoom"):
            log("zoom detected: solving again with a per-frame focal length")
            S = sfm.Solver(T, focal=focal_px, quality=quality, log=log, progress=prog_solve)
            res = S.run(mode, lens="ZOOM")
            ref = sfm.ShotRefiner(S, res, log=log, max_per_frame=cap).run(
                rs_mode=rolling_shutter, rs_value=rs_value, lens="ZOOM", rounds=rounds)
        res = ref
        progress("refine", 1, 1)
        cnt = res["obs_count"]
    else:
        cnt = np.bincount(T.tid[~S.rejected], minlength=T.n_tracks)
    t_solve = time.time() - t0 - t_track
    al = scene.align(res["R"], res["t"], res["X"], res["has"], res["valid"], res["tripod"])
    keep = res["has"] & (cnt >= 3)
    W, H = T.W, T.H
    fcam = res.get("fcam")
    focal_frames = (np.asarray(fcam) if fcam is not None else np.full(T.n_frames, res["intr"][0])) / max(W, H) * sensor_mm
    np.savez(os.path.join(out_dir, "result.npz"), R=res["R"], t=res["t"], valid=res["valid"],
             frame_err=res["frame_err"], X=res["X"][keep], colors=T.colors[keep], M=al["M"],
             focal_mm=focal_frames)
    f = float(np.median(fcam[res["valid"]])) if fcam is not None else float(res["intr"][0])
    meta = dict(video=os.path.abspath(video), width=W, height=H, fps=fps, frames=T.n_frames, start=start,
                focal_px=f, focal_mm=f / max(W, H) * sensor_mm, sensor_mm=sensor_mm, k1=float(res["intr"][1]),
                k2=float(res["intr"][2]), rms=res["rms"], tripod=bool(res["tripod"]), floor=al["floor"],
                height_raw=al["height"], keyframes=int(len(res["kfs"])), tracks=int(T.n_tracks),
                points=int(keep.sum()), solved=int(res["valid"].sum()), quality=quality,
                zoom=bool(res.get("zoom", False)), rolling_shutter=float(res.get("rolling_shutter", 0.0)),
                focal_min_mm=float(focal_frames.min()), focal_max_mm=float(focal_frames.max()),
                time_track=t_track, time_keyframes=t_kf, time_solve=t_solve, time_total=time.time() - t0)
    with open(os.path.join(out_dir, "result.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    log(f"done in {meta['time_total']:.2f}s: rms {meta['rms']:.3f}px, focal {meta['focal_mm']:.2f}mm, "
        f"floor {'found' if al['floor'] else 'not found'}")
    return meta
