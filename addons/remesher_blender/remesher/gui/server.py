"""Standalone local app: drop a model, click Remesh, inspect before/after, download.

Runs entirely on this machine (stdlib HTTP server + a three.js page). Each job runs the
CLI in a subprocess so a crash in a native library can never take the app down.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
WORK = os.path.join(tempfile.gettempdir(), "remesher_app")
ALLOWED_EXT = {".obj", ".ply", ".stl", ".glb", ".gltf", ".off", ".3mf"}
SETTING_FLAGS = {
    "mode": "--mode", "topology": "--topology", "faces": "--faces", "quality": "--quality",
    "repair": "--repair", "crease_angle": "--crease-angle", "texture_size": "--texture-size",
    "normal_convention": "--normal-convention", "lods": "--lods", "uv": "--uv",
    "bake_normal": "--bake-normal", "bake_albedo": "--bake-albedo", "subdiv_ready": "--subdiv-ready",
    "support_loops": "--support-loops", "symmetry": "--symmetry", "merge_parts": "--merge-parts",
    "part_mode": "--part-mode",
}

JOBS: dict[str, dict] = {}
LOCK = threading.Lock()


def _run_job(job_id: str, src: str, settings: dict) -> None:
    job = JOBS[job_id]
    out = os.path.join(WORK, job_id, "out")
    cmd = [sys.executable, "-m", "remesher", src, "-o", out, "--json-progress"]
    for key, flag in SETTING_FLAGS.items():
        val = settings.get(key)
        if val not in (None, ""):
            cmd += [flag, str(val)]
    if settings.get("preserve_sharp") is False:
        cmd.append("--no-sharp")
    if settings.get("per_part") in (False, "off"):
        cmd.append("--no-per-part")
    if settings.get("self_heal") in (False, "off"):
        cmd.append("--no-heal")
    if settings.get("adaptive") in (False, "off"):
        cmd.append("--no-adaptive")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=root)
    job["proc"] = proc
    for line in proc.stdout:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        with LOCK:
            if msg.get("stage") == "result":
                job["result"] = msg
            elif msg.get("stage") == "error":
                job["error"] = msg.get("message")
            else:
                job["progress"] = msg.get("progress", job["progress"])
                job["log"].append(f"{msg.get('stage')}: {msg.get('message')}")
    proc.wait()
    with LOCK:
        job["done"] = True
        if "result" not in job and "error" not in job:
            job["error"] = f"exit code {proc.returncode}"
        if "result" in job:
            with open(job["result"]["files"]["report"]) as fh:
                job["report"] = json.load(fh)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, default=str).encode())

    def _file(self, path):
        if not os.path.isfile(path):
            return self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
        ext = os.path.splitext(path)[1].lower()
        ctype = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".png": "image/png",
                 ".json": "application/json", ".glb": "model/gltf-binary"}.get(ext, "application/octet-stream")
        with open(path, "rb") as fh:
            self._send(200, fh.read(), ctype)

    def do_GET(self):
        url = urlparse(self.path)
        parts = [unquote(p) for p in url.path.strip("/").split("/") if p]
        if not parts:
            return self._file(os.path.join(STATIC, "index.html"))
        if parts[0] == "static" and len(parts) == 2:
            return self._file(os.path.join(STATIC, os.path.basename(parts[1])))
        if parts == ["api", "presets"]:
            from ..presets import CATEGORIES, PRESETS
            return self._json({
                "categories": [{"id": cid, "label": lbl} for cid, lbl in CATEGORIES],
                "presets": [p.to_dict() for p in PRESETS],
            })
        if parts[0] == "api" and len(parts) >= 3 and parts[1] == "job":
            job = JOBS.get(parts[2])
            if not job:
                return self._json({"error": "unknown job"}, 404)
            if len(parts) == 3:
                with LOCK:
                    return self._json({k: job.get(k) for k in
                                       ("progress", "log", "done", "error", "report", "name")})
            if parts[3] == "input":
                return self._file(job["preview_input"])
            if parts[3] == "file" and len(parts) == 5 and job.get("result"):
                files = job["result"]["files"]
                path = files.get(parts[4])
                if path:
                    return self._file(path)
        return self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    def do_POST(self):
        url = urlparse(self.path)
        if url.path == "/api/install-blender":
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            script = os.path.join(root, "tools", "install_blender_addon.py")
            if not os.path.isfile(script):
                return self._json({"error": "installer script not found"}, 404)
            r = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=root)
            if r.returncode != 0:
                return self._json({"error": (r.stderr or r.stdout).strip() or "install failed"}, 500)
            return self._json({"ok": True, "message": r.stdout.strip()})
        if url.path != "/api/remesh":
            return self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
        q = parse_qs(url.query)
        name = os.path.basename(q.get("name", ["model.obj"])[0])
        ext = os.path.splitext(name)[1].lower()
        if ext not in ALLOWED_EXT:
            return self._json({"error": f"unsupported file type {ext}"}, 400)
        settings = json.loads(q.get("settings", ["{}"])[0])
        length = int(self.headers.get("Content-Length", 0))
        job_id = uuid.uuid4().hex[:12]
        d = os.path.join(WORK, job_id)
        os.makedirs(d, exist_ok=True)
        src = os.path.join(d, name)
        with open(src, "wb") as fh:
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 1 << 20))
                if not chunk:
                    break
                fh.write(chunk)
                remaining -= len(chunk)
        preview = os.path.join(d, "input_preview.glb")
        try:
            from ..io import load
            load(src).mesh.export(preview)
        except Exception as e:
            return self._json({"error": f"could not read model: {e}"}, 400)
        JOBS[job_id] = {"progress": 0.0, "log": [], "done": False, "name": name, "preview_input": preview}
        threading.Thread(target=_run_job, args=(job_id, src, settings), daemon=True).start()
        return self._json({"job": job_id})


def serve(port: int = 8765, open_browser: bool = True) -> None:
    os.makedirs(WORK, exist_ok=True)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Remesher app running at {url}  (Ctrl+C to quit)", flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
