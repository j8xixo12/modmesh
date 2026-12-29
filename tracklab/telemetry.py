"""Bounded engineering telemetry for one local simulation session.

After the last publication, call ``save(path)`` to write an NPZ archive.
Read with ``numpy.load(path, allow_pickle=False)``. Named numeric arrays
share a row axis in capture order (oldest retained publication first).
Corner arrays are FL, FR, RL, RR; pose vectors are XYZ and roll/pitch/yaw.
Acceleration and angular velocity are world XYZ; centers are world XYZ.
Unit suffixes describe the native quantities; RPM is in rev/min, controls
without suffixes are unitless, and slip is normalized elastic deflection.
Work is cumulative and signed. Missing optional pressure/work is NaN.
"""

from collections import deque
from functools import partial
from math import isclose, isfinite
import os
from pathlib import Path

import numpy as np

from .vehicle import PERIOD


_SCALARS = (
    ("time_s", "time"),
    ("steer_rad", "steer"),
    ("throttle", "throttle"),
    ("brake", "brake"),
    ("clutch", "clutch"),
    ("speed_m_s", "speed"),
    ("engine_rpm", "rpm"),
    ("yaw_rate_rad_s", "yaw_rate"),
    ("steering_torque_nm", "steering_torque"),
    ("rack_m", "rack"),
)
_VECTORS = (
    ("position_m", "position", 3),
    ("rpy_rad", "rpy", 3),
    ("fx_n", "fx", 4),
    ("fy_n", "fy", 4),
    ("fz_n", "fz", 4),
    ("wheel_rate_rad_s", "omega", 4),
    ("brake_torque_nm", "brake_torque", 4),
    ("travel_m", "travel", 4),
    ("slip_x", "slip_x", 4),
    ("slip_y", "slip_y", 4),
    ("heading_rad", "heading", 4),
    ("drive_torque_nm", "drive_torque", 4),
    ("acceleration_m_s2", "acceleration", 3),
    ("angular_velocity_rad_s", "angular_velocity", 3),
)
_TIRES = (
    ("contact_vx_m_s", "vx"), ("slip_vx_m_s", "sx"),
    ("slip_vy_m_s", "sy"), ("radius_m", "radius"),
    ("capacity_n", "capacity"), ("aligning_nm", "mz"),
    ("active_stations", "active"),
)
_WORK = ("engine", "clutch", "shaft_damping", "shaft_elastic",
         "gearbox", "differential", "brake",
         "aerodynamic", "suspension", "rack", "normal", "slip", "rolling",
         "road")
_HEAT = ("tread_c", "carcass_c", "gas_c", "tire_kpa", "tire_wear",
         "grip_factor")
_ROW = np.dtype([
    *((name, "f8") for name, _ in _SCALARS),
    ("gear", "i8"),
    *((name, "f8", (size,)) for name, _, size in _VECTORS),
    ("centers_m", "f8", (4, 3)),
    *((name, "f8", (4,)) for name, _ in _TIRES),
    ("pressure_pa", "f8", (4,)),
    *((f"{name}_work_j", "f8") for name in _WORK),
])
_MISSING = float("nan")


def _vector(key, values, size):
    row = tuple(map(float, values))
    if len(row) != size:
        raise ValueError(f"expected {size} values for {key}")
    return row


class Telemetry:
    """Capture native publications in memory from a single producer."""

    def __init__(self, capacity):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self._rows = deque(maxlen=capacity)
        self._captured = 0
        self._clock_discontinuities = 0
        self._heat = None

    def append(self, snapshot):
        """Copy one publication's whitelisted numeric fields without I/O."""
        scalars = tuple(float(snapshot[key]) for _, key in _SCALARS)
        stamp = scalars[0]
        if not isfinite(stamp) or stamp < 0.0:
            raise ValueError("time must be finite and nonnegative")
        vectors = tuple(_vector(key, snapshot[key], size)
                        for _, key, size in _VECTORS)
        centers = tuple(_vector("centers", center, 3)
                        for center in snapshot["centers"])
        if len(centers) != 4:
            raise ValueError("expected 4 values for centers")
        tires = snapshot["tires"]
        if len(tires) != 4:
            raise ValueError("expected 4 values for tires")
        tire_values = tuple(tuple(float(tire[key]) for tire in tires)
                            for _, key in _TIRES)
        pressure = snapshot.get("pressure")
        if pressure is None:
            pressure = (_MISSING,) * 4
        pressure = _vector("pressure", pressure, 4)
        balance = snapshot.get("balance") or {}
        work = balance.get("work") or {}
        work = tuple(float(work.get(key, _MISSING)) for key in _WORK)
        present = tuple(key in snapshot for key in _HEAT)
        if any(present) and not all(present):
            raise ValueError("thermal fields must be supplied together")
        heat_enabled = all(present)
        if self._heat is not None and self._heat != heat_enabled:
            raise ValueError("inconsistent thermal fields across capture")
        heat = tuple(_vector(key, snapshot[key], 4) for key in _HEAT) \
            if heat_enabled else ()
        for key, values in zip(_HEAT, heat):
            if not all(isfinite(value) for value in values):
                raise ValueError(f"{key} must contain only finite values")
            if key in ("tire_kpa", "grip_factor") and min(values) < 0:
                raise ValueError(f"{key} must be nonnegative")
            if key == "tire_wear" and any(not 0 <= v <= 1 for v in values):
                raise ValueError("tire_wear must lie in [0, 1]")
        row = (*scalars, int(snapshot["gear"]), *vectors, centers,
               *tire_values, pressure, *work, *heat)

        if self._rows and not isclose(stamp - self._rows[-1][0], PERIOD,
                                      rel_tol=0.0, abs_tol=1e-10):
            self._clock_discontinuities += 1
        self._rows.append(row)
        self._heat = heat_enabled
        self._captured += 1

    def summary(self):
        """Count all accepted rows, evictions, and off-period transitions.

        The first capture sets the clock baseline, even if it is not at zero.
        Gaps, repeats and backward steps count once each, including across
        rows that have since been overwritten.
        """
        return {
            "captured": self._captured,
            "retained": len(self._rows),
            "overwritten": self._captured - len(self._rows),
            "clock_discontinuities": self._clock_discontinuities,
        }

    def arrays(self):
        """Return independent numeric arrays in capture order."""
        dtype = (np.dtype(_ROW.descr + [(key, "f8", (4,)) for key in _HEAT])
                 if self._heat else _ROW)
        rows = np.array(list(self._rows), dtype=dtype)
        return {name: rows[name].copy() for name in dtype.names}

    def save(self, path):
        """Write a new owner-only archive after capture has finished."""
        arrays = self.arrays()
        path = Path(path)
        stream = open(path, "xb", opener=partial(os.open, mode=0o600))
        try:
            with stream:
                os.fchmod(stream.fileno(), 0o600)
                np.savez(stream, **arrays)
        except BaseException:
            path.unlink()
            raise


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
