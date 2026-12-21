# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Read a RaceChrono CSV export and take the driver and vehicle data from it.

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
the columns in SI units except percent and rpm. :func:`driver_channels`
keeps the raw samples and signs; :func:`vehicle_motion` takes accelerations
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
import decimal
import math
import re

import numpy as np

__all__ = [
    'ALIASES',
    'MAX_GAP',
    'MissingPosition',
    'driver_channels',
    'gps_track',
    'read_csv',
    'select_speed',
    'time_gaps',
    'vehicle_motion',
]

_WHEELS = {'fl': ('fl', 'lf', 'front_left', 'left_front'),
           'fr': ('fr', 'rf', 'front_right', 'right_front'),
           'rl': ('rl', 'lr', 'rear_left', 'left_rear'),
           'rr': ('rr', 'rear_right', 'right_rear')}
_TIRE_CHANNELS = {
    f'tire_{quantity}_{wheel}': tuple(
        alias for tire in ('tire', 'tyre', 'tpms')
        for field in fields for corner in locations
        for alias in (f'{tire}_{field}_{corner}', f'{corner}_{tire}_{field}',
                      f'{tire}_{corner}_{field}'))
    for wheel, locations in _WHEELS.items()
    for quantity, fields in (('temp', ('temp', 'temperature')),
                             ('pressure', ('pressure', 'press')))
}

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
    'x_rate': ('x_rate_of_rotation', 'x_rotation_rate', 'gyro_x', 'x_rate',
               'x_gyro', 'rotation_rate_x'),
    'y_rate': ('y_rate_of_rotation', 'y_rotation_rate', 'gyro_y', 'y_rate',
               'y_gyro', 'rotation_rate_y'),
    'z_rate': ('z_rate_of_rotation', 'z_rotation_rate', 'gyro_z', 'z_rate',
               'z_gyro', 'rotation_rate_z', 'yaw_rate'),
    'steering': ('steering_angle', 'steering_wheel_angle', 'steering'),
    'distance_traveled': ('distance_traveled', 'distance_travelled'),
    'accuracy': ('accuracy', 'gps_accuracy'),
    'gps_rate': ('device_update_rate', 'gps_update_rate'),
    'accelerator_pos': ('accelerator_pos', 'accelerator_position',
                        'accelerator_pedal_position'),
    'throttle_pos': ('throttle_position', 'throttle_pos'),
    'brake_pos': ('brake_pos', 'brake_position'),
    'clutch_pos': ('clutch_pos', 'clutch_position'),
    'brake_pressure': ('brake_pressure',),
    'gear': ('gear',),
    'rpm': ('rpm', 'engine_rpm', 'engine_speed'),
    'wheel_speed_fl': ('wheel_speed_fl', 'front_left_wheel_speed'),
    'wheel_speed_fr': ('wheel_speed_fr', 'front_right_wheel_speed'),
    'wheel_speed_rl': ('wheel_speed_rl', 'rear_left_wheel_speed'),
    'wheel_speed_rr': ('wheel_speed_rr', 'rear_right_wheel_speed'),
    'drift_angle': ('drift_angle', 'vehicle_drift_angle', 'gps_drift_angle'),
    **_TIRE_CHANNELS,
}

STANDARD_GRAVITY = 9.80665
#: The mean radius of the Earth (m, IUGG) of the flat map of
#: :func:`gps_track`.
EARTH_RADIUS = 6371008.8

#: Do not interpolate across more than one nominal phone GPS period (s).
MAX_GAP = 1.0

_CELSIUS = ('c', 'degc', '\xb0c', 'celsius')
_FAHRENHEIT = ('f', 'degf', '\xb0f', 'fahrenheit')
_KELVIN = ('k', 'kelvin')

#: Unit (normalized) to scale into SI.
_UNITS = {
    '': 1.0, 's': 1.0, 'unixtime': 1.0, 'ms': 1e-3,
    'm/s': 1.0, 'km/h': 1.0 / 3.6, 'kph': 1.0 / 3.6, 'mph': 0.44704,
    'g': STANDARD_GRAVITY, 'm/s2': 1.0, 'm/s^2': 1.0, 'm/s\xb2': 1.0,
    'deg/s': math.pi / 180.0, '\xb0/s': math.pi / 180.0, 'rad/s': 1.0,
    'deg': math.pi / 180.0, '\xb0': math.pi / 180.0, 'rad': 1.0,
    'm': 1.0, 'km': 1e3,
    '%': 1.0, 'rpm': 1.0, 'pa': 1.0, 'kpa': 1e3, 'bar': 1e5, 'hz': 1.0,
    'psi': 6894.757293168,
}
_CHANNEL_UNITS = {
    'time': ('s', 'ms', 'unixtime'),
    'lap_number': (),
    'speed': ('m/s', 'km/h', 'kph', 'mph'),
    'altitude': ('m', 'km'),
    **dict.fromkeys(('latitude', 'longitude', 'bearing', 'steering',
                     'drift_angle'),
                    ('deg', '\xb0', 'rad')),
    **dict.fromkeys(('lateral_acc', 'longitudinal_acc'),
                    ('g', 'm/s2', 'm/s^2', 'm/s\xb2')),
    **dict.fromkeys(('x_rate', 'y_rate', 'z_rate'),
                    ('deg/s', '\xb0/s', 'rad/s')),
    **dict.fromkeys(('distance_traveled', 'accuracy'), ('m', 'km')),
    'gps_rate': ('hz',),
    **dict.fromkeys(('accelerator_pos', 'throttle_pos', 'brake_pos',
                     'clutch_pos'), ('%',)),
    'brake_pressure': ('pa', 'kpa', 'bar'),
    **{key: (_CELSIUS + _FAHRENHEIT + _KELVIN if '_temp_' in key
             else ('pa', 'kpa', 'bar', 'psi')) for key in _TIRE_CHANNELS},
    'gear': ('',),
    'rpm': ('rpm',),
    **dict.fromkeys(('wheel_speed_fl', 'wheel_speed_fr', 'wheel_speed_rl',
                     'wheel_speed_rr'), ('m/s', 'km/h', 'kph', 'mph')),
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


def _elapsed(rows, column, values, scale):
    """Subtract the origin before rounding Unix timestamps to floats."""
    seconds = np.full_like(values, np.nan, dtype='float64')
    valid = np.flatnonzero(np.isfinite(values))
    if valid.size:
        try:
            stamps = [decimal.Decimal(rows[i][column]) for i in valid]
            origin = min(stamps)
            unit = decimal.Decimal(str(scale))
            with decimal.localcontext(decimal.Context()):
                seconds[valid] = [float((t - origin) * unit) for t in stamps]
        except decimal.DecimalException as exc:
            raise ValueError("invalid RaceChrono timestamp") from exc
    return seconds


def read_csv(path):
    """Read a RaceChrono CSV export.

    :return: dict with ``columns`` (``[(key, unit, source)]`` in file
        order), ``data`` (``{index: array}`` in SI for supported units,
        except percent, rpm and temperatures in Celsius, NaN where a
        channel has no sample),
        ``elapsed`` (seconds from the earliest finite stamp for each time
        column, keyed by index), ``meta`` (the metadata lines as
        ``{name: value}``), ``skipped`` (rows without a numeric time),
        and ``format`` (3 with a units row, else 2)
    :raises ValueError: for a CSV error or a missing header starting with
        a time column. Units are checked when a channel is selected.
    """
    with open(path, newline='', encoding='utf-8-sig') as fobj:
        reader = csv.reader(fobj)
        try:
            rows = list(reader)
        except csv.Error as exc:
            raise ValueError(
                f"{path}: CSV error on line {reader.line_num}: {exc}") from exc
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
    # A missing first timestamp can leave a row of numeric samples.
    extra = []
    k = head + 1
    while k < len(rows) and rows[k] and len(extra) < 2:
        if any(_number(cell) is not None for cell in rows[k]):
            break
        extra.append(rows[k])
        k += 1
    units = extra[0] if extra else [_unit_of(n) for n in names]
    sources = extra[1] if len(extra) > 1 else [''] * len(names)
    body, skipped = [], 0
    for row in rows[k:]:
        if row:
            if _number(row[0]) is None:
                skipped += 1
            else:
                body.append(row)
    columns, data, elapsed = [], {}, {}
    for j, name in enumerate(names):
        key = _key(name)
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
        elif norm in _FAHRENHEIT:
            values = (values - 32.) / 1.8
        elif norm in _KELVIN:
            values = values - 273.15
        if key in ALIASES['time'] and (
                not norm or norm in _CHANNEL_UNITS['time']):
            elapsed[j] = _elapsed(body, j, values, scale)
        source = sources[j].strip() if j < len(sources) else ''
        columns.append((key, unit, source))
        data[j] = values
    return {'columns': columns, 'data': data, 'elapsed': elapsed, 'meta': meta,
            'skipped': skipped, 'format': 3 if extra else 2}


def _columns(log, channel, prefer=None, can_first=False):
    """Order matching columns by source, keeping file order within ties."""
    def priority(j):
        source = log['columns'][j][2].lower()
        if prefer and prefer.lower() in source:
            return -1
        if 'calc' in source:
            return 3
        if can_first and 'can' in source:
            return 0
        if can_first and 'gps' in source:
            return 1
        return 2

    hits = [j for j, (key, _, _) in enumerate(log['columns'])
            if key in ALIASES[channel]]
    return sorted(hits, key=priority)


def _supported_columns(log, channel, prefer=None):
    hits = _columns(log, channel, prefer)
    usable = []
    for j in hits:
        unit = log['columns'][j][1].lower().replace(' ', '')
        if not unit or unit in _CHANNEL_UNITS[channel]:
            usable.append(j)
    if hits and not usable:
        key, unit, _ = log['columns'][hits[0]]
        raise ValueError(f"{key}: unsupported unit {unit!r}")
    return usable


def _find(log, channel, prefer=None, order=None):
    """Find a column, preferring usable replay samples on the given rows."""
    hits = _supported_columns(log, channel, prefer)
    if not hits:
        return None
    if order is not None and len(hits) > 1:
        for j in hits:
            if np.isfinite(log['data'][j][order]).sum() >= 2:
                return j
    return hits[0]


def time_gaps(time, max_gap=MAX_GAP, *, last=None):
    """Flag intervals longer than ``max_gap`` seconds on the log clock.

    For held readings, ``last`` gives the last time at each reading.
    Allow one clock ULP at the boundary: 2.22 - 1.22 can exceed 1 s.
    """
    last = time if last is None else last
    return time[1:] > np.nextafter(last[:-1] + max_gap, np.inf)


def _fill(time, values):
    """Interpolate the missing samples (NaN) of a channel over time."""
    good = np.isfinite(values)
    if good.sum() < 2:
        return None
    samples = np.flatnonzero(good)
    filled = np.interp(time, time[good], values[good],
                       left=np.nan, right=np.nan)
    for k in np.flatnonzero(time_gaps(time[good])):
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


def _finite_runs(time, good=None):
    """Yield contiguous finite slices with at least two observations."""
    if len(time) < 2:
        return iter(())
    connected = ~time_gaps(time)
    if good is not None:
        connected &= good[1:] & good[:-1]
    adjacent = np.empty(len(time), dtype='bool')
    adjacent[0], adjacent[1:] = False, connected
    starts = np.flatnonzero(connected & ~adjacent[:-1])
    adjacent[:-1], adjacent[-1] = connected, False
    stops = np.flatnonzero(connected & ~adjacent[1:]) + 2
    return (slice(start, stop) for start, stop in zip(starts, stops))


def _gps_segments(time, values):
    """Yield groups of fixes no more than :data:`MAX_GAP` apart.

    Adjacent repeats can be a held fix. Equal readings separated by blank
    rows count as distinct updates. A wholly constant run has zero slope.
    """
    rows = np.flatnonzero(np.isfinite(values))
    for span in _finite_runs(time[rows]):
        indices = rows[span]
        updates = (np.diff(values[indices]) != 0.) | (np.diff(indices) > 1)
        if not updates.any():
            yield indices
            continue
        fixes = indices[np.r_[True, updates]]
        for part in _finite_runs(time[fixes]):
            yield fixes[part]


def _gps_rate(time, values):
    """Align the derivative to the log clock only between supported fixes."""
    rate = np.full_like(values, np.nan, dtype='float64')
    for indices in _gps_segments(time, values):
        t, v = time[indices], values[indices]
        # Weight adjacent slopes on the uneven clock. Differencing first
        # keeps a constant signal exactly zero before sign normalization.
        dt = np.diff(t)
        slopes = np.diff(v) / dt
        middle = ((slopes[:-1] * dt[1:] + slopes[1:] * dt[:-1])
                  / (dt[:-1] + dt[1:]))
        derivative = np.r_[slopes[0], middle, slopes[-1]]
        interval = slice(indices[0], indices[-1] + 1)
        rate[interval] = np.interp(time[interval], t, derivative)
    return rate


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
    """Use centered correlation for a two-direction reference, else cosine."""
    if np.any(b < 0.0) and np.any(b > 0.0):
        ac, bc = a - a.mean(), b - b.mean()
        den = math.sqrt(float(ac @ ac) * float(bc @ bc))
        if den > 1e-12 * max(1.0, float(a @ a) * float(b @ b)):
            return float(ac @ bc) / den
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / den if den > 0.0 else 0.0


def _sign_agreement(time, values, reference):
    good = np.isfinite(values) & np.isfinite(reference)
    pairs = []
    for idx in _finite_runs(time, good):
        pairs.append((_lowpass(time[idx], values[idx]),
                      _lowpass(time[idx], reference[idx])))
    if not pairs:
        return None
    a, b = (np.concatenate(part) for part in zip(*pairs))
    return _agreement(a, b)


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
    curvature. Keep the logged zero unless the samples span both turning
    directions, so the fit does not extrapolate to straight ahead.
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
    curvature = ay[lin] / speed[lin] ** 2
    if not curvature.min() < 0.0 < curvature.max():
        notes.append("steering angle: need both turn directions in the "
                     "linear range, the logged zero is kept")
        return wheel
    ones = np.ones(len(curvature), dtype='float64')
    basis = np.column_stack([curvature, ones])
    fit = np.linalg.lstsq(basis, wheel[lin], rcond=None)[0]
    notes.append(_Info(
        f"steering angle: zero offset {math.degrees(fit[1]):+.2f} deg "
        "removed (fit against the path curvature)"))
    return wheel - fit[1]


def _merge_rows(log, first, repeats, notes):
    """Take complementary readings only when all shared readings agree."""
    data = log['data'].copy()
    merged = conflicts = 0
    for i, j in zip(first, repeats):
        missing = []
        for key, column in data.items():
            if not math.isfinite(column[j]):
                continue
            if not math.isfinite(column[i]):
                missing.append(key)
            elif column[i] != column[j]:
                conflicts += 1
                break
        else:
            for key in missing:
                if data[key] is log['data'][key]:
                    data[key] = data[key].copy()
                data[key][i] = data[key][j]
            merged += len(missing)
    if notes is not None and (merged or conflicts):
        notes.append(f"Duplicate rows: kept {merged} complementary readings; "
                     f"ignored {conflicts} conflicting rows")
    return dict(log, data=data)


def _samples(log, notes=None):
    """The log, retained row indices and increasing seconds from the first."""
    clock = _find(log, 'time')
    if notes is not None and not log['columns'][clock][1]:
        notes.append("No timestamp unit: assuming seconds")
    time = log.get('elapsed', {}).get(clock, log['data'][clock])
    order = np.argsort(time, kind='stable')
    good = np.isfinite(time[order])
    order = order[good]
    time = time[order]
    if not len(time):
        raise ValueError("the log has no finite timestamps")
    keep = np.concatenate([[True], np.diff(time) > 0.0])
    if notes is not None:
        skipped = log.get('skipped', 0) + len(log['data'][clock]) - keep.sum()
        if skipped:
            notes.append(f"Skipped {skipped} duplicate or invalid timestamps")
    if not keep.all():
        first = order[time.searchsorted(time[~keep])]
        log = _merge_rows(log, first, order[~keep], notes)
    return log, order[keep], time[keep] - time[0]


def _laps(log, order, time):
    laps, fragments = [], set()
    column = _find(log, 'lap_number', order=order)
    if column is None:
        return laps, fragments
    numbers = log['data'][column][order]
    valid = np.isfinite(numbers) & (numbers == np.trunc(numbers))
    labels = np.where(valid, numbers, np.inf)
    changes = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    uncertain = ~valid[:-1] | ~valid[1:] | time_gaps(time)
    for first, stop in zip(np.r_[0, changes], np.r_[changes, len(time)]):
        if not valid[first]:
            continue
        number = int(numbers[first])
        # A single row can be the other part of a split lap.
        if stop - first < 2:
            fragments.add(number)
            continue
        if (first and uncertain[first - 1]) or (
                stop < len(time) and uncertain[stop - 1]):
            fragments.add(number)
        laps.append((number, float(time[first]), float(time[stop - 1])))
    return laps, fragments


def driver_channels(log):
    """Return raw driver channels on the sorted, deduplicated log clock.

    ``time`` is seconds from the first finite timestamp, and ``laps`` holds
    (number, start, end) in those seconds, independent of GPS positions.
    ``fragments`` flags lap numbers with isolated samples, missing markers
    or gaps longer than :data:`MAX_GAP` at a boundary.
    ``data`` maps available channel names to arrays in SI units, except
    pedal positions in percent, rpm in revolutions per minute and
    ``tire_temp_*`` in Celsius. Tire pressures are Pa. Samples
    are not interpolated, and absent samples remain NaN. Acceleration,
    steering and z rate retain their logged signs and steering zero.
    ``sources`` and ``units`` map each returned channel to the original
    source and unit. ``notes`` describes rejected units, unknown scaling
    and dropped timestamps. Channels with no usable units or finite
    samples are omitted. Unitless gear is accepted.

    Speed prefers CAN, then GPS, then other measured sources, then calc.
    Other channels prefer measured sources over calc. An isolated sample
    ranks after a series. ``speeds`` lists all available speed columns as
    (source, unit, values in m/s) in order. ``speed_index`` identifies the
    selected column even when labels repeat. See :func:`select_speed`.
    """
    notes, data, sources, units = [], {}, {}, {}
    log, order, time = _samples(log, notes)
    speeds = []
    names = ('speed', 'longitudinal_acc', 'lateral_acc', 'steering',
             'z_rate', 'distance_traveled', 'accuracy', 'gps_rate',
             'accelerator_pos', 'throttle_pos', 'brake_pos', 'clutch_pos',
             'brake_pressure', 'gear', 'rpm', 'wheel_speed_fl',
             'wheel_speed_fr', 'wheel_speed_rl', 'wheel_speed_rr',
             'drift_angle', *_TIRE_CHANNELS)
    for name in names:
        candidates = []
        for j in _columns(log, name, can_first=name == 'speed'):
            key, unit, source = log['columns'][j]
            if name == 'gps_rate' and key == 'device_update_rate' \
                    and 'gps' not in source.lower():
                continue
            norm = unit.lower().replace(' ', '')
            if not norm and name != 'gear':
                notes.append(f"{key}: unknown scaling without a unit")
                continue
            if norm not in _CHANNEL_UNITS[name]:
                notes.append(f"{key}: unsupported unit {unit!r}")
                continue
            values = log['data'][j][order]
            finite = np.isfinite(values)
            if not finite.any():
                notes.append(f"{key}: no finite samples from {source}")
                continue
            values[~finite] = np.nan
            candidates.append((source, unit, values))
        if candidates:
            if len(candidates) > 1:
                candidates.sort(key=lambda c: np.isfinite(c[2]).sum() < 2)
            sources[name], units[name], data[name] = candidates[0]
            if name == 'speed':
                speeds = candidates
    try:
        laps, fragments = _laps(log, order, time)
    except ValueError as exc:
        notes.append(str(exc))
        laps, fragments = [], set()
    return {'time': time, 'laps': laps, 'fragments': fragments,
            'data': data,
            'sources': sources, 'units': units, 'notes': notes,
            'speeds': speeds, 'speed_index': 0 if speeds else None}


def select_speed(driver, index) -> dict:
    """Select one speed source for all laps without modifying the input."""
    if index < 0:
        raise IndexError("a speed index must be nonnegative")
    source, unit, values = driver['speeds'][index]
    return dict(driver, speed_index=index,
                sources=dict(driver['sources'], speed=source),
                units=dict(driver['units'], speed=unit),
                data=dict(driver['data'], speed=values))


def _positions(log, order, time):
    """Use one receiver for both coordinates and skip stationary repeats."""
    latitudes = _supported_columns(log, 'latitude')
    longitudes = _supported_columns(log, 'longitude')
    if not latitudes or not longitudes:
        raise MissingPosition("the log has no GPS position (latitude and "
                              "longitude)")

    def angles(j):
        values = log['data'][j][order]
        return values if log['columns'][j][1] else np.radians(values)

    for i in latitudes:
        lat = angles(i)
        src = log['columns'][i][2]
        for j in longitudes:
            other = log['columns'][j][2]
            if src and other and src.lower() != other.lower():
                continue
            lon = angles(j)
            good = np.flatnonzero((np.abs(lat) <= math.pi / 2)
                                  & (np.abs(lon) <= math.pi))
            if len(good) < 2:
                continue
            move = (np.diff(lat[good]) != 0.) | (np.diff(lon[good]) != 0.)
            if move.any():
                split = move | (np.diff(good) > 1) | time_gaps(time[good])
                fix = good[np.r_[True, split]]
                last = good[np.r_[split, True]]
                return fix, last, lat[fix], lon[fix], src or other
    raise MissingPosition("the log has fewer than two GPS positions "
                          "from one source")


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
        above the lowest point; None without matching altitude). ``laps``
        lists (number, first sample, last sample) in seconds from log start.
        ``last_time`` gives the last consecutive sample at each position
        so a lap can start during a held fix. ``source`` names the receiver.
    :raises ValueError: without a latitude and a longitude channel, or with
        fewer than two positions
    """
    log, order, time = _samples(log)
    laps, _ = _laps(log, order, time)
    fix, last, lat, lon, source = _positions(log, order, time)
    height = None
    for column in _supported_columns(log, 'altitude', prefer=source):
        other = log['columns'][column][2]
        if source and other and source.lower() != other.lower():
            continue
        values = log['data'][column][order[fix]]
        if np.isfinite(values).all():
            height = values
            break
    lat0, lon0 = float(np.mean(lat)), float(np.mean(lon))
    return {'time': time[fix], 'last_time': time[last],
            'laps': laps, 'source': source,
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
        :func:`_steering`); ``sources`` (selected channel sources) and
        ``notes`` (list of str). Missing edges and gaps longer than
        :data:`MAX_GAP` remain NaN.
    :raises ValueError: without a time or a lateral acceleration channel
    """
    notes, selected, raw = [], {}, {}
    log, order, time = _samples(log, notes)

    def channel(name):
        j = _find(log, name, prefer_source, order)
        if j is None:
            return None
        sources = [src for key, _, src in log['columns']
                   if key in ALIASES[name]]
        if len(sources) > 1:
            notes.append(_Info(f"{name}: {len(sources)} columns "
                               f"({', '.join(sources)}); using "
                               f"{log['columns'][j][2]}"))
        values = log['data'][j][order]
        if 'bearing' == name:
            # Unwrap before the gaps are filled: 359 deg to 1 deg is +2.
            good = np.isfinite(values)
            values[good] = np.unwrap(values[good])
        if name in ('speed', 'bearing'):
            raw[name] = values
        filled = _fill(time, values)
        if filled is not None:
            _, unit, source = log['columns'][j]
            selected[name] = source
            if not unit:
                assumed = ('m/s^2' if name.endswith('_acc') else
                           'rad/s' if name.endswith('_rate') else
                           'm/s' if name == 'speed' else 'rad')
                notes.append(f"{name}: no unit, assuming {assumed}")
        return filled

    out = {'time': time, 'notes': notes, 'sources': selected}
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
        ax = _signed(time, ax, _gps_rate(time, raw['speed']), "a_x", "dV/dt",
                     notes)
    if speed is not None and bearing is not None:
        r_gps = -_gps_rate(time, raw['bearing'])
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
        elif abs(c) < MIN_AGREEMENT:
            notes.append(f"gyro yaw rate: weak agreement with GPS ({c:+.2f})")
        elif c < 0.0:
            notes.append(f"the gyro yaw rate opposes the GPS one "
                         f"(correlation {c:.2f}): check gyro_axes and "
                         "gyro_signs")
        else:
            notes.append(_Info("gyro yaw rate matches the GPS one "
                               f"(correlation {c:.2f})"))
    if rates:
        notes.append(f"gyro axes (device axes along vehicle x, y, z): "
                     f"{gyro_axes}, signs {gyro_signs} (assumed)")
    return out

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
