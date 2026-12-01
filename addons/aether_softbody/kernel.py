"""Compile-on-demand C kernel (clang/cc/gcc); returns None if no compiler, so numpy is used instead."""

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile

import numpy as np

SRC = os.path.join(os.path.dirname(__file__), "xpbd.c")
_lib = None
_tried = False


def _cache_dir():
    try:
        import bpy
        return bpy.utils.user_resource("CONFIG", path="aether_softbody", create=True)
    except Exception:
        d = os.path.join(tempfile.gettempdir(), "aether_softbody")
        os.makedirs(d, exist_ok=True)
        return d


def load():
    global _lib, _tried
    if _tried:
        return _lib
    _tried = True
    with open(SRC, "rb") as f:
        tag = hashlib.sha1(f.read() + platform.machine().encode()).hexdigest()[:10]
    ext = {"Darwin": ".dylib", "Windows": ".dll"}.get(platform.system(), ".so")
    out = os.path.join(_cache_dir(), f"xpbd_{tag}{ext}")
    pre = os.path.join(os.path.dirname(SRC), "bin", os.path.basename(out))
    if os.path.isfile(pre):
        out = pre
    if not os.path.isfile(out):
        cc = next((c for c in ("clang", "cc", "gcc") if shutil.which(c)), None)
        if cc is None:
            return None
        cmd = [cc, "-O3", "-shared", "-fPIC", SRC, "-o", out]
        if platform.system() == "Darwin":
            cmd.insert(2, "-ffp-contract=fast")
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=60)
        except Exception as e:
            print("[Aether Softbody] C kernel unavailable, using numpy:", e)
            return None
    try:
        lib = ctypes.CDLL(out)
    except OSError:
        return None
    D, I = np.ctypeslib.ndpointer(np.float64, flags="C"), np.ctypeslib.ndpointer(np.int32, flags="C")
    lib.solve.argtypes = [ctypes.c_int, D, D, D, ctypes.c_int, I, D, D, D, D, ctypes.c_int, I, D, D, D, D,
                          ctypes.c_int, ctypes.c_double]
    lib.solve.restype = None
    lib.pairs.argtypes = [ctypes.c_int, D, I, D, D, ctypes.c_int, ctypes.c_double, I, ctypes.c_int, I, I,
                          ctypes.c_int]
    lib.pairs.restype = ctypes.c_int
    lib.body_collide.argtypes = [ctypes.c_int, D, D, D, D, ctypes.c_int, I, I, ctypes.c_int, I, D, I, D,
                                 I, I, D, D, D, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                 ctypes.c_int, ctypes.c_int]
    lib.body_collide.restype = ctypes.c_int
    lib.floor_collide.argtypes = [ctypes.c_int, I, D, D, D, D, D, ctypes.c_double, ctypes.c_double]
    lib.floor_collide.restype = None
    lib.sdf_query.argtypes = [ctypes.c_int, D, D, D, I, D, ctypes.c_double, D, D]
    lib.sdf_query.restype = None
    _lib = lib
    return lib


def pairs(lib, P, body, rest, excl, selfc, reach):
    n = len(P)
    P = np.ascontiguousarray(P, np.float64)
    nh = max(2 * n, 64)
    head, nxt = np.empty(nh, np.int32), np.empty(n, np.int32)
    cap = 16 * n
    while True:
        out = np.empty(2 * cap, np.int32)
        m = lib.pairs(n, P, body, rest, excl, int(selfc), float(reach), head, nh, nxt, out, cap)
        if m <= cap:
            return out[:2 * m].reshape(-1, 2).astype(np.int64)
        cap = m
    return lib
