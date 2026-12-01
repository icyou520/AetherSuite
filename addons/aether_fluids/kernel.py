"""Compile-on-demand C FLIP kernel (clang/cc/gcc) bound with ctypes."""

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile

import numpy as np

SRC = os.path.join(os.path.dirname(__file__), "flip.c")
_lib = None
_err = None

F = ctypes.POINTER(ctypes.c_float)
U8 = ctypes.POINTER(ctypes.c_uint8)
D = ctypes.POINTER(ctypes.c_double)


class Grid(ctypes.Structure):
    _fields_ = [("nx", ctypes.c_int), ("ny", ctypes.c_int), ("nz", ctypes.c_int), ("open", ctypes.c_int),
                ("dx", ctypes.c_double), ("ox", ctypes.c_double), ("oy", ctypes.c_double), ("oz", ctypes.c_double)] + \
               [(n, F) for n in ("u", "v", "w", "uo", "vo", "wo", "mu", "mv", "mw")] + \
               [(n, U8) for n in ("fu", "fv", "fw")] + \
               [("solid", F), ("sv", F), ("flag", U8), ("occ", F)] + \
               [(n, D) for n in ("p", "r", "z", "s", "q", "pre", "diag")]


def _cache_dir():
    try:
        import bpy
        return bpy.utils.user_resource("CONFIG", path="aether_fluids", create=True)
    except Exception:
        d = os.path.join(tempfile.gettempdir(), "aether_fluids")
        os.makedirs(d, exist_ok=True)
        return d


def error():
    return _err


def load():
    global _lib, _err
    if _lib is not None:
        return _lib
    with open(SRC, "rb") as f:
        tag = hashlib.sha1(f.read() + platform.machine().encode()).hexdigest()[:10]
    ext = {"Darwin": ".dylib", "Windows": ".dll"}.get(platform.system(), ".so")
    out = os.path.join(_cache_dir(), f"flip_{tag}{ext}")
    pre = os.path.join(os.path.dirname(SRC), "bin", os.path.basename(out))
    if os.path.isfile(pre):
        out = pre
    if not os.path.isfile(out):
        cc = next((c for c in ("clang", "cc", "gcc") if shutil.which(c)), None)
        if cc is None:
            _err = "No C compiler found (install Xcode Command Line Tools: xcode-select --install)"
            raise RuntimeError(_err)
        cmd = [cc, "-O3", "-ffast-math", "-shared", "-fPIC", SRC, "-o", out]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            _err = "C kernel failed to compile:\n" + r.stderr[-2000:]
            raise RuntimeError(_err)
    lib = ctypes.CDLL(out)
    G = ctypes.POINTER(Grid)
    i, d, u32 = ctypes.c_int, ctypes.c_double, ctypes.c_uint32
    sig = {
        "raster_collider": (None, [G, F, i, i, i, d, d, d, d, D, D, d, d]),
        "emit": (i, [G, i, i, F, F, F, i, i, i, d, d, d, d, D, d, d, d, i, i, i, i, i, i, u32]),
        "mark": (None, [G, i, F]),
        "p2g": (None, [G, i, F, F, i]),
        "forces": (None, [G, d, d, d, d]),
        "project": (i, [G, i, d, i]),
        "extrapolate": (None, [G, i]),
        "g2p": (None, [G, i, F, F, d, F]),
        "advect": (i, [G, i, F, F, F, F, d, d]),
        "viscosity": (i, [G, F, d, i, d]),
        "max_speed": (d, [i, F]),
        "levelset": (None, [i, F, F, i, i, i, d, d, d, d, d, d, F, F, F, F, F]),
        "whitewater": (i, [G, D, i, i, F, F, F, U8, u32]),
        "wave_relax": (None, [i, F, F, i, D, D, d, d]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(lib, name)
        fn.restype = res
        fn.argtypes = args
    _lib = lib
    return lib


def fp(a):
    return a.ctypes.data_as(F)


def u8(a):
    return a.ctypes.data_as(U8)


def dp(a):
    return a.ctypes.data_as(D)


def mat(m):
    """4×4 mathutils / nested matrix -> contiguous float64 array."""
    return np.ascontiguousarray(np.array([list(r) for r in m], np.float64).ravel())
