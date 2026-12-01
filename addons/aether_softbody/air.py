"""Gas-filled bodies in air (sea level, 20 °C): buoyancy, the mass of the fill gas and the air it drags along."""

import numpy as np

AIR = 1.204  # kg/m³
GAS = {"AIR": AIR, "HELIUM": 0.166, "HYDROGEN": 0.084}
FILL = [("NONE", "Nothing", "No gas: weight and drag come from the skin / material alone"),
        ("AIR", "Air", "Blown up by mouth: no lift, so it drifts down slowly and floats on a breath"),
        ("HELIUM", "Helium", "Party balloon: lighter than air, it rises and bobs against what it hits")]
SPHERE_CD = 0.47


def accel(gravity, skin_mass, volume, fill_rho, vel=None, area=None):
    """Whole-body acceleration (m/s²) of a gas-filled skin, including buoyancy and the added mass of
    displaced air; quadratic sphere drag when `vel` is given (`area`: frontal area, default the
    equal-volume sphere)."""
    g = np.asarray(gravity, np.float64)
    V = max(float(volume), 0.0)
    m = skin_mass + fill_rho * V
    inertia = m + 0.5 * AIR * V
    a = g * (m - AIR * V) / max(inertia, 1e-12)
    if vel is not None:
        a = a + drag(V, m, vel, area)
    return a


def drag(volume, mass, vel, area=None):
    """Acceleration (m/s²) quadratic sphere drag gives a body of `mass` moving at `vel` through still air
    (pass body velocity minus wind velocity in wind); `area` defaults to the equal-volume sphere."""
    V = max(float(volume), 0.0)
    if area is None:
        area = np.pi * (3.0 * V / (4.0 * np.pi)) ** (2.0 / 3.0)
    v = np.asarray(vel, np.float64)
    return -0.5 * AIR * SPHERE_CD * area * np.linalg.norm(v) * v / max(mass + 0.5 * AIR * V, 1e-12)
