"""Compile-on-demand C particle kernel (clang/cc/gcc) bound with ctypes."""

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile

import numpy as np

SRC = os.path.join(os.path.dirname(__file__), "particle_ops.c")
_lib = None

F = ctypes.POINTER(ctypes.c_float)
U8 = ctypes.POINTER(ctypes.c_uint8)
U32 = ctypes.POINTER(ctypes.c_uint32)
D = ctypes.POINTER(ctypes.c_double)

FORCE_TYPES = {"GRAVITY": 0, "DRAG": 1, "WIND": 2, "CURL": 3, "VORTEX": 4, "ATTRACT": 5, "TURBULENCE": 6,
               "SPEED_LIMIT": 7}


def _cache_dir():
    try:
        import bpy
        return bpy.utils.user_resource("CONFIG", path="aether_particles", create=True)
    except Exception:
        d = os.path.join(tempfile.gettempdir(), "aether_particles")
        os.makedirs(d, exist_ok=True)
        return d


def load():
    global _lib
    if _lib is not None:
        return _lib
    with open(SRC, "rb") as f:
        tag = hashlib.sha1(f.read() + platform.machine().encode()).hexdigest()[:10]
    ext = {"Darwin": ".dylib", "Windows": ".dll"}.get(platform.system(), ".so")
    out = os.path.join(_cache_dir(), f"particle_ops_{tag}{ext}")
    pre = os.path.join(os.path.dirname(SRC), "bin", os.path.basename(out))
    if os.path.isfile(pre):
        out = pre
    if not os.path.isfile(out):
        cc = next((c for c in ("clang", "cc", "gcc") if shutil.which(c)), None)
        if cc is None:
            raise RuntimeError("No C compiler found (install Xcode Command Line Tools: xcode-select --install)")
        r = subprocess.run([cc, "-O3", "-ffast-math", "-shared", "-fPIC", SRC, "-o", out],
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise RuntimeError("C kernel failed to compile:\n" + r.stderr[-2000:])
    lib = ctypes.CDLL(out)
    i, d = ctypes.c_int, ctypes.c_double
    lib.force.restype = None
    lib.force.argtypes = [i, F, F, F, U32, U8, i, D, d, d, i]
    lib.interact.restype = None
    lib.interact.argtypes = [i, F, F, d, d, d, d, d, i, F]
    lib.collide_sdf.restype = i
    lib.collide_sdf.argtypes = [i, F, F, F, U8, U8, F, i, i, i, d, d, d, d, D, D, D, d, d, d, d, d]
    _lib = lib
    return lib


def fp(a):
    return None if a is None else a.ctypes.data_as(F)


def u8(a):
    return None if a is None else a.ctypes.data_as(U8)


def u32(a):
    return None if a is None else a.ctypes.data_as(U32)


def dp(a):
    return a.ctypes.data_as(D)


def mat(m):
    return np.ascontiguousarray(np.array([list(r) for r in m], np.float64).ravel())
