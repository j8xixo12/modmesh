# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Adapt a track simulation capture to the suspension replay result."""

import math
import zipfile
import zlib

import numpy as np
from numpy.lib import npyio


_SCALARS = {
    'steer': 'steer_rad',
    'throttle': 'throttle',
    'brake': 'brake',
    'clutch': 'clutch',
    'rpm': 'engine_rpm',
    'gear': 'gear',
    'steering_torque': 'steering_torque_nm',
    'rack': 'rack_m',
    'vehicle_speed': 'speed_m_s',
    'yaw_rate': 'yaw_rate_rad_s',
}
_CORNERS = {
    'heading': 'heading_rad',
    'fz': 'fz_n',
    'omega': 'wheel_rate_rad_s',
    'fx': 'fx_n',
    'fy': 'fy_n',
    'capacity': 'capacity_n',
    'travel': 'travel_m',
    'aligning': 'aligning_nm',
    'slip_x': 'slip_x',
    'slip_y': 'slip_y',
    'slip_vx': 'slip_vx_m_s',
    'slip_vy': 'slip_vy_m_s',
    'brake_torque': 'brake_torque_nm',
    'drive_torque': 'drive_torque_nm',
}
_HEAT = ('tread_c', 'carcass_c', 'gas_c', 'tire_kpa', 'tire_wear',
         'grip_factor')
_PERIOD = 0.003  # s
_CLOCK_TOL = 1e-10  # s
_FORCE_TOL = 1e-7  # N
_MAX_ROWS = 20001  # One minute, including the initial state.
_MAX_BYTES = 32 * 1024**2


def _array(arrays, key, shape=None):
    try:
        values = np.asarray(arrays[key])
    except KeyError:
        raise ValueError(f"missing {key}") from None
    if shape is not None and values.shape != shape:
        raise ValueError(f"{key} must have shape {shape}, got {values.shape}")
    if values.dtype.kind not in 'iuf':
        raise ValueError(f"{key} must contain real numbers")
    dtype = values.dtype if key == 'gear' else 'float64'
    with np.errstate(over='ignore'):
        values = values.astype(dtype, copy=True)
    if not np.isfinite(values).all():
        raise ValueError(f"{key} must contain only finite values")
    return values


def _body_xy(vectors, rpy):
    """Apply Rx(-roll) Ry(-pitch) Rz(-yaw), returning body X and Y."""
    sr, sp, sy = np.sin(rpy).T
    cr, cp, cy = np.cos(rpy).T
    world_x, world_y, world_z = vectors.T
    try:
        with np.errstate(over='raise', invalid='raise'):
            x_yaw = cy * world_x + sy * world_y
            y_yaw = -sy * world_x + cy * world_y
            x_body = cp * x_yaw - sp * world_z
            z_pitch = sp * x_yaw + cp * world_z
            return x_body, cr * y_yaw + sr * z_pitch
    except FloatingPointError as exc:
        raise ValueError("world vector overflows body coordinates") from exc


def _utilization(fz, capacity, fx, fy):
    if np.any(fz < 0) or np.any(capacity < 0):
        raise ValueError("normal loads and friction capacities must be >= 0")
    with np.errstate(over='ignore'):
        force = np.hypot(fx, fy)
    if np.any(force - capacity > _FORCE_TOL):
        raise ValueError("tire force exceeds friction capacity")
    return np.divide(np.minimum(force, capacity), capacity,
                     out=np.zeros_like(force), where=(fz > 0) & (capacity > 0))


def convert(arrays):
    """Return independent replay data from ``Telemetry.arrays()``.

    Snapshot keys keep their native units. Plot aliases share the snapshot
    arrays; display-unit conversions belong to the channel catalog.
    """
    time = _array(arrays, 'time_s')
    if time.ndim != 1 or time.size < 2:
        raise ValueError("time_s must be one-dimensional with at least 2 rows")
    if time.size > _MAX_ROWS:
        raise ValueError("the replay window supports up to 60 seconds")
    if np.any(time < 0) or not np.allclose(
        np.diff(time), _PERIOD, rtol=0, atol=_CLOCK_TOL,
    ):
        raise ValueError("time_s must be nonnegative and increase by 3 ms")
    row_count = len(time)
    out = {key: _array(arrays, name, (row_count,))
           for key, name in _SCALARS.items()}
    for key in ('throttle', 'brake', 'clutch'):
        if np.any((out[key] < 0) | (out[key] > 1)):
            raise ValueError(f"{key} must lie in [0, 1]")
    if not np.isin(out['gear'], np.arange(-1, 7, dtype='int64')).all():
        raise ValueError("gear must be an integer from -1 to 6")
    out.update((key, _array(arrays, name, (row_count, 4)))
               for key, name in _CORNERS.items())
    present = tuple(key in arrays for key in _HEAT)
    if any(present) and not all(present):
        raise ValueError("thermal fields must be supplied together")
    if all(present):
        out.update((key, _array(arrays, key, (row_count, 4))) for key in _HEAT)
        for key in ('tire_kpa', 'grip_factor'):
            if np.any(out[key] < 0):
                raise ValueError(f"{key} must be nonnegative")
        if np.any((out['tire_wear'] < 0) | (out['tire_wear'] > 1)):
            raise ValueError("tire_wear must lie in [0, 1]")
    rpy = _array(arrays, 'rpy_rad', (row_count, 3))
    acceleration = _array(arrays, 'acceleration_m_s2', (row_count, 3))
    angular_velocity = _array(arrays, 'angular_velocity_rad_s', (row_count, 3))
    ax, ay = _body_xy(acceleration, rpy)
    roll_rate, pitch_rate = _body_xy(angular_velocity, rpy)
    roll, pitch, _ = rpy.T
    out.update(
        time=time - time[0], start_s=float(time[0]), rpy=rpy,
        roll=roll, pitch=pitch,
        roll0=roll[0], pitch0=pitch[0], ax=ax, ay=ay,
        roll_rate=roll_rate, pitch_rate=pitch_rate,
        position=_array(arrays, 'position_m', (row_count, 3)),
        centers=_array(arrays, 'centers_m', (row_count, 4, 3)),
        steering_wheel=out['steer'], wheel_steer=out['heading'],
        wheel_angle=0.5 * out['heading'][:, 0] + 0.5 * out['heading'][:, 1],
        wheel_rate=out['omega'], loads=out['fz'],
        tire_fx=out['fx'], tire_fy=out['fy'],
        utilization=_utilization(out['fz'], out['capacity'],
                                 out['fx'], out['fy']),
    )
    return out


def _check_members(archive):
    if len(set(archive.files)) != len(archive.files):
        raise ValueError("duplicate keys in telemetry archive")
    members = archive.zip.infolist()
    if len(members) > 128:
        raise ValueError("too many telemetry fields")
    if sum(info.file_size for info in members) > _MAX_BYTES:
        raise ValueError("telemetry exceeds 32 MiB uncompressed")
    # The NPY shape determines how much memory NumPy will allocate.
    headers = {(1, 0): np.lib.format.read_array_header_1_0,
               (2, 0): np.lib.format.read_array_header_2_0}
    for info in members:
        with archive.zip.open(info) as stream:
            read = headers.get(np.lib.format.read_magic(stream))
            if not read or not info.filename.endswith('.npy'):
                raise ValueError("expected numeric NPY telemetry fields")
            shape, _, dtype = read(stream)
            if dtype.hasobject:
                raise ValueError("object arrays require pickle; "
                                 "telemetry uses allow_pickle=False")
            if (dtype.kind not in 'iuf' or not 1 <= len(shape) <= 3
                    or any(size <= 0 for size in shape)
                    or math.prod(shape) * dtype.itemsize
                    != info.file_size - stream.tell()):
                raise ValueError("invalid telemetry field size or type")


def load(path):
    """Read a numeric replay result from a telemetry NPZ archive."""
    try:
        with open(path, 'rb') as stream:
            if (stream.seek(0, 2) > _MAX_BYTES
                    or not zipfile.is_zipfile(stream)):
                raise ValueError("expected a telemetry NPZ of at most 32 MiB")
            stream.seek(0)
            archive = np.load(stream, allow_pickle=False)
            if not isinstance(archive, npyio.NpzFile):
                raise ValueError("expected a telemetry NPZ archive")
            with archive:
                _check_members(archive)
                return convert(archive)
    except (OSError, EOFError, RuntimeError, zipfile.BadZipFile,
            zlib.error) as exc:
        raise ValueError(f"cannot read telemetry archive: {exc}") from exc


def load_local(path):
    """Protect the Pilot process before opening a possibly private capture."""
    try:
        from tracklab.tools import private_replay
    except ImportError as exc:
        raise RuntimeError("local capture protection unavailable") from exc
    private_replay.protect()
    return load(path)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
