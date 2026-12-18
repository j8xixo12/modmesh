# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Read a RaceChrono CSV export and take the vehicle motion from it.

RaceChrono publishes no specification of its CSV export; this reader
follows what the third-party importers of the format do:

* CSV v3 ("Format 3"): metadata lines, then a row of channel keys that
  starts with ``timestamp``, then a row of units and a row of sources,
  then the samples (one row per sample, empty cells for a channel without
  a sample at that time).
* The older single-header export: one row of display names with the unit
  in parentheses, for example ``Lateral acceleration (G)``.

So the reader finds the header row by its first cell, takes the units from
a units row or from the parentheses, and finds a channel by a list of
names (:data:`ALIASES`); every name is normalized (lower case, the unit in
parentheses dropped, spaces to underscores).  :func:`read_csv` returns
the columns in SI units; :func:`vehicle_motion` takes the accelerations
and rates in the axes of :mod:`suspension.car` (x forward, y left, z up)
and checks the signs with the GPS: the lateral acceleration must follow V
r with the yaw rate r = -d(bearing)/dt (the bearing turns clockwise), and
the longitudinal acceleration must follow dV/dt.

A real export (RaceChrono Pro 10.2, a phone GPS and the CAN bus of the car)
shows what the checks must stand:

* The GPS bearing updates about once a second; the rows between two fixes
  repeat it.  The GPS rates come from the fixes only (:func:`_gps_rate`),
  and a check compares the two signals low-passed over
  :data:`CHECK_WINDOW` (:func:`_lowpass`).
* A channel comes more than once, for example ``lateral_acc`` from
  ``calc`` (derived from the GPS) and from ``200: canbus`` (the sensor of
  the car), with opposite signs.  A measured channel wins over a ``calc``
  one (:func:`_find`).
"""

import csv
import math
import re

import numpy as np

__all__ = [
    'ALIASES',
    'MAX_GAP',
    'MissingPosition',
    'gps_track',
    'read_csv',
    'vehicle_motion',
]

#: The names a channel goes by, normalized (see :func:`_key`).
ALIASES = {
    'time': ('timestamp', 'time', 'elapsed_time'),
    'lap_number': ('lap_number',),
    'speed': ('speed', 'gps_speed'),
    'bearing': ('bearing', 'heading', 'gps_bearing'),
    'latitude': ('latitude', 'gps_latitude', 'lat'),
    'longitude': ('longitude', 'gps_longitude', 'lon', 'lng'),
    'altitude': ('altitude', 'gps_altitude', 'elevation'),
    'longitudinal_acc': ('longitudinal_acc', 'longitudinal_acceleration',
                         'longitudinal_g'),
    'lateral_acc': ('lateral_acc', 'lateral_acceleration', 'lateral_g'),
    'x_rate': ('x_rate_of_rotation', 'x_rotation_rate', 'gyro_x',
               'x_gyro', 'rotation_rate_x'),
    'y_rate': ('y_rate_of_rotation', 'y_rotation_rate', 'gyro_y',
               'y_gyro', 'rotation_rate_y'),
    'z_rate': ('z_rate_of_rotation', 'z_rotation_rate', 'gyro_z',
               'z_gyro', 'rotation_rate_z', 'yaw_rate'),
    'steering': ('steering_angle', 'steering_wheel_angle', 'steering'),
}

STANDARD_GRAVITY = 9.80665
#: The mean radius of the Earth (m, IUGG) of the flat map of
#: :func:`gps_track`.
EARTH_RADIUS = 6371008.8

#: Do not interpolate across more than one nominal phone GPS period (s).
MAX_GAP = 1.0

#: Unit (normalized) to scale into SI.
_UNITS = {
    '': 1.0, 's': 1.0, 'unixtime': 1.0, 'ms': 1e-3,
    'm/s': 1.0, 'km/h': 1.0 / 3.6, 'kph': 1.0 / 3.6, 'mph': 0.44704,
    'g': STANDARD_GRAVITY, 'm/s2': 1.0, 'm/s^2': 1.0, 'm/s\xb2': 1.0,
    'deg/s': math.pi / 180.0, '\xb0/s': math.pi / 180.0, 'rad/s': 1.0,
    'deg': math.pi / 180.0, '\xb0': math.pi / 180.0, 'rad': 1.0,
    'm': 1.0, 'km': 1e3,
}
_CHANNEL_UNITS = {
    'time': ('s', 'ms', 'unixtime'),
    'lap_number': (),
    'speed': ('m/s', 'km/h', 'kph', 'mph'),
    'altitude': ('m', 'km'),
    **dict.fromkeys(('latitude', 'longitude', 'bearing', 'steering'),
                    ('deg', '\xb0', 'rad')),
    **dict.fromkeys(('lateral_acc', 'longitudinal_acc'),
                    ('g', 'm/s2', 'm/s^2', 'm/s\xb2')),
    **dict.fromkeys(('x_rate', 'y_rate', 'z_rate'),
                    ('deg/s', '\xb0/s', 'rad/s')),
}


class MissingPosition(ValueError):
    """The log has too few positions for a map."""


def _key(name):
    """A column name without its unit, in lower case, with underscores."""
    name = re.sub(r'\(.*?\)', '', name).strip().lower()
    return re.sub(r'[\s\-]+', '_', name)


def _unit_of(name):
    found = re.search(r'\(([^)]*)\)', name)
    return found.group(1).strip() if found else ''


def _number(text):
    try:
        return float(text)
    except ValueError:
        return None


def read_csv(path):
    """Read a RaceChrono CSV export.

    :return: dict with ``columns`` (``[(key, unit, source)]`` in file
        order), ``data`` (``{index: array}`` in SI units, NaN where a
        channel has no sample), ``meta`` (the metadata lines as ``{name:
        value}``), and ``format`` (3 with a units row, else 2)
    :raises ValueError: without a header row that starts with a time
        column. Units are checked when a channel is selected.
    """
    with open(path, newline='', encoding='utf-8-sig') as fobj:
        rows = list(csv.reader(fobj))
    head = None
    for k, row in enumerate(rows):
        if row and _key(row[0]) in ALIASES['time'] and len(row) >= 2:
            head = k
            break
    if head is None:
        raise ValueError(f"{path}: no header row that starts with a time "
                         "column")
    meta = {row[0].strip(): ",".join(row[1:]).strip()
            for row in rows[:head] if row and row[0].strip()}
    names = rows[head]
    # The rows after the header that are not numbers: units, then sources.
    extra = []
    k = head + 1
    while k < len(rows) and rows[k] and _number(rows[k][0]) is None \
            and len(extra) < 2:
        extra.append(rows[k])
        k += 1
    units = extra[0] if extra else [_unit_of(n) for n in names]
    sources = extra[1] if len(extra) > 1 else [''] * len(names)
    body = [row for row in rows[k:] if row and _number(row[0]) is not None]
    columns, data = [], {}
    for j, name in enumerate(names):
        unit = units[j].strip() if j < len(units) else ''
        norm = unit.lower().replace(' ', '')
        if norm not in _UNITS:
            # A channel of no interest may have any unit; it is kept raw.
            scale = None
        else:
            scale = _UNITS[norm]
        values = np.array([
            (_number(row[j]) if j < len(row) and row[j].strip() else None)
            for row in body], dtype='float64')
        if scale is not None:
            values = values * scale
        columns.append((_key(name), unit,
                        sources[j].strip() if j < len(sources) else ''))
        data[j] = values
    return {'columns': columns, 'data': data, 'meta': meta,
            'format': 3 if extra else 2}


def _find(log, channel, prefer=None):
    """The column index of a channel, or None.  With several columns of
    the channel the one whose source contains ``prefer`` wins, else the
    first measured one (a source that is not ``calc``), else the first."""
    hits = [j for j, (key, _, _) in enumerate(log['columns'])
            if key in ALIASES[channel]]
    if not hits:
        return None

    def priority(j):
        source = log['columns'][j][2].lower()
        if prefer and prefer in source:
            return 0
        return 2 if source == 'calc' else 1

    j = min(hits, key=priority)
    key, unit, _ = log['columns'][j]
    if unit and unit.lower().replace(' ', '') not in _CHANNEL_UNITS[channel]:
        raise ValueError(f"{key}: unsupported unit {unit!r}")
    return j


def _fill(time, values):
    """Interpolate the missing samples (NaN) of a channel over time."""
    good = np.isfinite(values)
    if good.sum() < 2:
        return None
    samples = np.flatnonzero(good)
    filled = np.interp(time, time[good], values[good],
                       left=np.nan, right=np.nan)
    for k in np.flatnonzero(np.diff(time[good]) > MAX_GAP):
        filled[samples[k] + 1:samples[k + 1]] = np.nan
    return filled


#: The smallest |agreement| that sets a sign from the GPS.
MIN_AGREEMENT = 0.3
#: The low-pass window (s) of the sign checks.
CHECK_WINDOW = 1.0
#: The linear range of the steering zero: |a_y| below (m/s^2) and the
#: speed above (m/s).
STEER_ZERO_RANGE = (3.0, 15.0)
#: The fewest samples in the linear range for a steering zero.
STEER_ZERO_SAMPLES = 100


def _gps_rate(time, values):
    """The time derivative of a GPS channel from its fixes: the rows that
    repeat the last value until the next fix are left out."""
    good = np.isfinite(values)
    if not good.all():
        rate = np.full_like(values, np.nan)
        rate[good] = _gps_rate(time[good], values[good])
        return rate
    keep = np.concatenate([[True], np.diff(values) != 0.0])
    if keep.sum() < 3:
        return np.gradient(values, time)
    return np.interp(time, time[keep], np.gradient(values[keep],
                                                   time[keep]))


def _lowpass(time, values, window=CHECK_WINDOW):
    """The moving mean of a signal over ``window`` (s), on any time
    spacing (the difference of its running integral)."""
    integral = np.concatenate([[0.0], np.cumsum(
        0.5 * (values[1:] + values[:-1]) * np.diff(time))])
    lo = np.clip(time - 0.5 * window, time[0], time[-1])
    hi = np.clip(time + 0.5 * window, time[0], time[-1])
    return (np.interp(hi, time, integral)
            - np.interp(lo, time, integral)) / (hi - lo)


def _agreement(a, b):
    """The correlation of two signals; for a constant one, the cosine of
    the signals themselves (their means then decide the sign)."""
    ac, bc = a - a.mean(), b - b.mean()
    den = math.sqrt(float(ac @ ac) * float(bc @ bc))
    if den > 1e-12 * max(1.0, float(a @ a) * float(b @ b)):
        return float(ac @ bc) / den
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / den if den > 0.0 else 0.0


def _sign_agreement(time, values, reference):
    good = np.isfinite(values) & np.isfinite(reference)
    if good.sum() < 2:
        return None
    return _agreement(_lowpass(time[good], values[good]),
                      _lowpass(time[good], reference[good]))


class _Info(str):
    """An informational motion note. Plain strings remain warnings."""

    __slots__ = ()
    level = 'info'


def _signed(time, values, reference, name, what, notes):
    """``values`` with the sign that agrees with ``reference`` (both
    low-passed for the check)."""
    c = _sign_agreement(time, values, reference)
    if c is None:
        notes.append(f"{name}: insufficient overlap with {what}, "
                     "the logged sign is kept")
        return values
    if abs(c) < MIN_AGREEMENT:
        notes.append(f"{name}: the agreement with {what} is weak ({c:+.2f}); "
                     "the logged sign is kept")
        return values
    message = f"{name} sign from {what} (agreement {abs(c):.2f}"
    if c < 0.0:
        notes.append(message + ", the logged sign is flipped)")
        return -values
    notes.append(_Info(message + ")"))
    return values


def _steering(time, wheel, ay, speed, notes):
    """The steering wheel angle, + to the left, from its zero.

    The sign is the one that agrees with a_y (+ in a left turn).  The zero
    of the angle sensor is the intercept b of the fit angle = a (a_y /
    V^2) + b, the angle against the path curvature, over the linear range
    (:data:`STEER_ZERO_RANGE`): a car that drives straight has no
    curvature.  Without a speed the logged zero is kept.
    """
    wheel = _signed(time, wheel, ay, "steering angle", "a_y", notes)
    if speed is None:
        notes.append("steering angle: no speed, the logged zero is kept")
        return wheel
    a_max, v_min = STEER_ZERO_RANGE
    lin = np.isfinite(wheel) & (np.abs(ay) < a_max) & (speed > v_min)
    if lin.sum() < STEER_ZERO_SAMPLES:
        notes.append("steering angle: too few samples in the linear range, "
                     "the logged zero is kept")
        return wheel
    fit = np.linalg.lstsq(np.column_stack(
        [ay[lin] / speed[lin] ** 2, np.ones(int(lin.sum()))]), wheel[lin],
        rcond=None)[0]
    notes.append(_Info(
        f"steering angle: zero offset {math.degrees(fit[1]):+.2f} deg "
        "removed (fit against the path curvature)"))
    return wheel - fit[1]


def _samples(log):
    """The rows of a log in time order, one for each time: ``(rows,
    time)``."""
    time = log['data'][_find(log, 'time')]
    order = np.argsort(time, kind='stable')
    good = np.isfinite(time[order])
    order = order[good]
    time = time[order]
    if not len(time):
        raise ValueError("the log has no finite timestamps")
    keep = np.concatenate([[True], np.diff(time) > 0.0])
    return order[keep], time[keep]


def gps_track(log):
    """The path of the GPS positions of a log on a flat map.

    A row that repeats the position of the row before is left out.  (The
    export of RaceChrono Pro 10.2 moves the position on every row, also
    between two GPS fixes, so the path has the rate of the log.)  The map
    is the tangent plane at the mean position, x to the east and y to the
    north; on the few kilometres of a circuit its error is far below the
    accuracy of a GPS fix.

    The height is the GPS altitude above the lowest point of the path.  A
    GPS altitude is several times less accurate than the position: it shows
    the rise and fall of a circuit, not the camber of a corner.

    :return: dict with ``time`` (s from the first sample of the log, the
        time of :func:`vehicle_motion`), ``x``, ``y`` (m), and ``z`` (m
        above the lowest point; None without an altitude channel). ``laps``
        lists (number, first sample, last sample) in seconds from log start.
    :raises ValueError: without a latitude and a longitude channel, or with
        fewer than two positions
    """
    columns = [_find(log, name) for name in ('latitude', 'longitude')]
    if None in columns:
        raise MissingPosition("the log has no GPS position (latitude and "
                              "longitude)")
    order, time = _samples(log)
    start = time[0]
    laps = []
    column = _find(log, 'lap_number')
    if column is not None:
        numbers = log['data'][column][order]
        changes = np.flatnonzero(numbers[1:] != numbers[:-1]) + 1
        for first, stop in zip(np.r_[0, changes], np.r_[changes, len(time)]):
            number = float(numbers[first])
            if number.is_integer() and stop - first >= 2:
                laps.append((int(number), float(time[first] - start),
                             float(time[stop - 1] - start)))

    angles = []
    for j in columns:
        values = log['data'][j][order]
        # read_csv gives rad for a unit it knows; a position without a
        # unit is in degrees.
        angles.append(values if log['columns'][j][1] else np.radians(values))
    lat, lon = angles
    good = np.isfinite(lat) & np.isfinite(lon)
    column = _find(log, 'altitude')
    height = None
    if column is not None:
        height = log['data'][column][order]
        if not np.isfinite(height[good]).all():
            height = None
    time, lat, lon = time[good], lat[good], lon[good]
    if height is not None:
        height = height[good]
    if len(time):
        fix = np.concatenate([[True], (np.diff(lat) != 0.0)
                              | (np.diff(lon) != 0.0)])
        time, lat, lon = time[fix], lat[fix], lon[fix]
        if height is not None:
            height = height[fix]
    if len(time) < 2:
        raise MissingPosition("the log has fewer than two GPS positions")
    lat0, lon0 = float(np.mean(lat)), float(np.mean(lon))
    return {'time': time - start, 'laps': laps,
            'x': EARTH_RADIUS * math.cos(lat0) * (lon - lon0),
            'y': EARTH_RADIUS * (lat - lat0),
            'z': None if height is None else height - float(height.min())}


def vehicle_motion(log, gyro_axes=('x', 'y', 'z'), gyro_signs=(1, 1, 1),
                   prefer_source=None):
    """The motion of the vehicle in the axes of :mod:`suspension.car` (x
    forward, y left, z up).

    The accelerations take their signs from the GPS when the speed and the
    bearing are there (see the module docstring); the sign checks go to
    ``notes``.  The gyro is in the axes of the logging device: give the
    device axes along the vehicle x, y, z in ``gyro_axes`` and their signs
    in ``gyro_signs`` (a phone mounted in landscape, for example, has its
    x axis across the car).  The z sign is checked against the GPS yaw
    rate.

    :param prefer_source: a source name (for example ``acc`` or ``calc``)
        to pick among duplicate channels
    :return: dict with ``time`` (s from the first sample), ``ax``, ``ay``
        (m/s^2), and when present ``speed`` (m/s), ``roll_rate``,
        ``pitch_rate``, ``yaw_rate`` (rad/s, about the vehicle x, y, z),
        ``gps_yaw_rate``, ``steering_wheel`` (rad, + to the left, see
        :func:`_steering`); and ``notes`` (list of str). Missing edges
        and gaps longer than :data:`MAX_GAP` remain NaN.
    :raises ValueError: without a time or a lateral acceleration channel
    """
    data = log['data']
    order, time = _samples(log)
    notes = []

    def channel(name):
        j = _find(log, name, prefer_source)
        if j is None:
            return None
        sources = [src for key, _, src in log['columns']
                   if key in ALIASES[name]]
        if len(sources) > 1:
            notes.append(_Info(f"{name}: {len(sources)} columns "
                               f"({', '.join(sources)}); using "
                               f"{log['columns'][j][2]}"))
        values = data[j][order].copy()
        if 'bearing' == name:
            # Unwrap before the gaps are filled: 359 deg to 1 deg is +2.
            good = np.isfinite(values)
            values[good] = np.unwrap(values[good])
        return _fill(time, values)

    out = {'time': time - time[0], 'notes': notes}
    ay = channel('lateral_acc')
    if ay is None:
        raise ValueError("the log has no lateral acceleration channel")
    ax = channel('longitudinal_acc')
    if ax is None:
        ax = np.zeros_like(ay)
        notes.append("no longitudinal acceleration channel: a_x = 0")
    speed = channel('speed')
    bearing = channel('bearing')
    if speed is not None:
        out['speed'] = speed
        ax = _signed(time, ax, _gps_rate(time, speed), "a_x", "dV/dt",
                     notes)
    if speed is not None and bearing is not None:
        r_gps = -_gps_rate(time, bearing)
        out['gps_yaw_rate'] = r_gps
        ay = _signed(time, ay, speed * r_gps, "a_y",
                     "V r of the GPS bearing", notes)
    else:
        notes.append("no GPS speed and bearing: the a_y sign is taken as "
                     "+ to the left (assumed)")
    out['ax'], out['ay'] = ax, ay
    wheel = channel('steering')
    if wheel is not None:
        out['steering_wheel'] = _steering(time, wheel, ay, speed, notes)
    rates = {}
    for axis in ('x', 'y', 'z'):
        values = channel(f'{axis}_rate')
        if values is not None:
            rates[axis] = values
    names = ('roll_rate', 'pitch_rate', 'yaw_rate')
    for name, axis, sign in zip(names, gyro_axes, gyro_signs):
        if axis in rates:
            out[name] = sign * rates[axis]
    if 'yaw_rate' in out and 'gps_yaw_rate' in out:
        c = _sign_agreement(time, out['yaw_rate'], out['gps_yaw_rate'])
        if c is None:
            notes.append("gyro yaw rate: insufficient overlap with GPS")
        elif c < 0.0:
            notes.append(f"the gyro yaw rate opposes the GPS one "
                         f"(correlation {c:.2f}): check gyro_axes and "
                         "gyro_signs")
        else:
            message = ("gyro yaw rate matches the GPS one "
                       f"(correlation {c:.2f})")
            notes.append(_Info(message) if c >= MIN_AGREEMENT else message)
    if rates:
        notes.append(f"gyro axes (device axes along vehicle x, y, z): "
                     f"{gyro_axes}, signs {gyro_signs} (assumed)")
    return out

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
