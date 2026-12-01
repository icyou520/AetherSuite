"""Native MPM engine: compiled on first use (Metal GPU on macOS, multi-core CPU elsewhere), driven with ctypes.

Every particle and grid buffer lives in memory shared with the GPU and is exposed as a NumPy view, so Python
writes initial state and reads results without copies."""

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native")
c_int, c_float = ctypes.c_int, ctypes.c_float

B_X, B_V, B_C, B_F, B_S, B_M, B_MX, B_G, B_H, B_SDF, B_MATS, B_COLS, B_STATS = range(13)
F_MELT, F_DAMAGE = 1, 2
C_MODES = {"SLIP": 0, "STICKY": 1, "SLIDE": 2}
HELD = 0x10000  # added to a particle's material id: it moves at its set velocity (mpm_common.h)


class MatParams(ctypes.Structure):
    _fields_ = [("model", c_int), ("flags", c_int)] + [(n, c_float) for n in (
        "density", "mu", "lam", "theta_c", "theta_s", "hardening", "alpha", "cohesion", "bulk", "tension",
        "viscosity", "yield_stress", "plastic_visc", "yield_hardening", "melt_point", "melt_width", "liquid_bulk",
        "liquid_visc", "damage_strain", "damage_rate", "conductivity", "pad0")]


class ColliderDesc(ctypes.Structure):
    _fields_ = [("M0", c_float * 12), ("M1", c_float * 12), ("I0", c_float * 12), ("I1", c_float * 12),
                ("origin", c_float * 3), ("h", c_float), ("dims", c_int * 3), ("offset", c_int),
                ("friction", c_float), ("thickness", c_float), ("temperature", c_float), ("heat_rate", c_float),
                ("mode", c_int), ("heats", c_int), ("pad1", c_int), ("pad2", c_int)]


class StepParams(ctypes.Structure):
    _fields_ = [(n, c_int) for n in ("n_particles", "n_markers", "nx", "ny", "nz", "n_colliders", "use_ground",
                                     "fixed")] + \
               [("dx", c_float), ("inv_dx", c_float), ("dt", c_float), ("frame_dt", c_float),
                ("origin", c_float * 3), ("frac", c_float), ("gravity", c_float * 3), ("damping", c_float),
                ("ground_z", c_float), ("ground_friction", c_float), ("ambient_temp", c_float), ("cooling", c_float),
                ("m_ref", c_float), ("drag", c_float), ("wind", c_float * 3), ("vmax", c_float),
                ("qm", c_float), ("qp", c_float), ("qh", c_float), ("pad1", c_float),
                ("blo", c_int * 3), ("bn", c_int * 3)]


def _cache_dir():
    try:
        import bpy
        return bpy.utils.user_resource("CONFIG", path="aether_mpm", create=True)
    except Exception:
        d = os.path.join(tempfile.gettempdir(), "aether_mpm_lib")
        os.makedirs(d, exist_ok=True)
        return d


def _read(name):
    with open(os.path.join(HERE, name), "r") as f:
        return f.read()


_lib = None


def library():
    global _lib
    if _lib is not None:
        return _lib
    mac = platform.system() == "Darwin"
    src = "mpm_metal.m" if mac else "mpm_cpu.c"
    names = ("mpm_common.h", "mpm_cpu.c", "mpm_metal.m", "mpm_kernels.metal")
    tag = hashlib.sha1(("".join(_read(n) for n in names) + platform.machine()).encode()).hexdigest()[:12]
    ext = {"Darwin": ".dylib", "Windows": ".dll"}.get(platform.system(), ".so")
    out = os.path.join(_cache_dir(), f"mpm_{tag}{ext}")
    pre = os.path.join(os.path.dirname(HERE), "bin", os.path.basename(out))
    if os.path.isfile(pre):
        out = pre
    if not os.path.isfile(out):
        cc = next((c for c in ("clang", "cc", "gcc") if shutil.which(c)), None)
        if cc is None:
            raise RuntimeError("No C compiler found (install Xcode Command Line Tools: xcode-select --install)")
        cmd = [cc, "-O3", "-ffast-math", "-shared", "-fPIC", os.path.join(HERE, src), "-I", HERE, "-o", out + ".tmp"]
        if mac:
            cmd += ["-fobjc-arc", "-framework", "Metal", "-framework", "Foundation"]
            if platform.machine() == "arm64":
                cmd += ["-mcpu=apple-m1"]
        else:
            cmd += ["-lm"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            raise RuntimeError("MPM engine failed to compile:\n" + r.stderr[-2000:])
        os.replace(out + ".tmp", out)
    lib = ctypes.CDLL(out)
    vp, cp = ctypes.c_void_p, ctypes.c_char_p
    for name, res, args in (("mpm_create", vp, [c_int, cp, cp, c_int]), ("mpm_backend", c_int, [vp]),
                            ("mpm_device", cp, [vp]), ("mpm_alloc", c_int, [vp] + [c_int] * 8),
                            ("mpm_ptr", vp, [vp, c_int]),
                            ("mpm_run", c_int, [vp, ctypes.POINTER(StepParams), c_int, c_float, c_float]),
                            ("mpm_last_ms", ctypes.c_double, [vp]), ("mpm_destroy", None, [vp]),
                            ("mpm_sizes", c_int, [ctypes.POINTER(c_int)])):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    sz = (c_int * 3)()
    lib.mpm_sizes(sz)
    want = (ctypes.sizeof(MatParams), ctypes.sizeof(ColliderDesc), ctypes.sizeof(StepParams))
    if tuple(sz) != want:
        raise RuntimeError(f"MPM engine struct layout mismatch {tuple(sz)} != {want}")
    _lib = lib
    return lib


def msl_source():
    return _read("mpm_common.h") + "\n" + _read("mpm_kernels.metal")


class Engine:
    """One simulation's buffers. gpu=False forces the CPU backend."""

    def __init__(self, gpu=True):
        self.lib = library()
        err = ctypes.create_string_buffer(2048)
        self.h = self.lib.mpm_create(1 if gpu else 0, msl_source().encode(), err, 2048)
        if not self.h:
            raise RuntimeError("MPM engine could not start: " + err.value.decode(errors="replace"))
        self.gpu = bool(self.lib.mpm_backend(self.h))
        self.device = self.lib.mpm_device(self.h).decode(errors="replace")
        self.gpu_error = err.value.decode(errors="replace") if gpu and not self.gpu else ""
        if gpu and not self.gpu:
            print("Aether MPM: GPU unavailable, using the CPU:", self.gpu_error)
        self.np = self.nm = 0
        self.dims = (0, 0, 0)

    def _view(self, which, shape, dtype):
        n = int(np.prod(shape))
        ptr = self.lib.mpm_ptr(self.h, which)
        ct = ctypes.c_int32 if dtype == np.int32 else (ctypes.c_uint32 if dtype == np.uint32 else c_float)
        if n == 0:
            return np.zeros(shape, dtype)
        return np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(ct)), shape=(n,)).reshape(shape)

    def alloc(self, n_particles, n_markers, dims, n_sdf, n_mats, n_cols):
        nx, ny, nz = (int(d) for d in dims)
        if self.lib.mpm_alloc(self.h, int(n_particles), int(n_markers), nx, ny, nz, int(n_sdf), int(n_mats),
                              int(n_cols)) != 0:
            raise RuntimeError("Not enough memory for the MPM buffers (lower the resolution)")
        self.np, self.nm, self.dims = int(n_particles), int(n_markers), (nx, ny, nz)
        n = self.np
        self.X = self._view(B_X, (n, 4), np.float32)
        self.V = self._view(B_V, (n, 4), np.float32)
        self.C = self._view(B_C, (n, 9), np.float32)
        self.F = self._view(B_F, (n, 9), np.float32)
        self.S = self._view(B_S, (n, 4), np.float32)
        self.M = self._view(B_M, (n,), np.int32)
        self.MX = self._view(B_MX, (self.nm, 4), np.float32)
        self.SDF = self._view(B_SDF, (int(n_sdf),), np.float32)
        self.stats = self._view(B_STATS, (16,), np.uint32)
        self.invalidate()
        mp = self.lib.mpm_ptr(self.h, B_MATS)
        cp = self.lib.mpm_ptr(self.h, B_COLS)
        self.mats = (MatParams * max(1, n_mats)).from_address(mp)
        self.cols = (ColliderDesc * max(1, n_cols)).from_address(cp)

    def grid_velocity(self):
        nx, ny, nz = self.dims
        return self._view(B_G, (nz, ny, nx, 4), np.float32)

    def run(self, sp, nsub, frac0=0.0, dfrac=0.0):
        r = self.lib.mpm_run(self.h, ctypes.byref(sp), int(nsub), float(frac0), float(dfrac))
        if r != 0:
            raise RuntimeError(f"MPM step failed on the {'GPU' if self.gpu else 'CPU'} ({r})")
        return self.lib.mpm_last_ms(self.h)

    def max_speed(self):
        """Fastest particle during the last run."""
        return float(self.stats[:1].view(np.float32)[0])

    def invalidate(self):
        """Particles or markers were added or moved from Python: the next run works on the whole grid."""
        self.stats[1:4] = 0xFFFFFFFF
        self.stats[4:7] = 0

    def close(self):
        if self.h:
            self.lib.mpm_destroy(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


_shared = {}


def shared(gpu=True):
    """One engine per backend for the whole session: the GPU kernels compile once, buffers are reused."""
    key = bool(gpu)
    e = _shared.get(key)
    if e is None or not e.h:
        e = _shared[key] = Engine(gpu)
    return e


def lame(E, nu):
    return E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
