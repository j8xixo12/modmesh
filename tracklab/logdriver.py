"""Causal driver inputs from a local RaceChrono v3 CAN export."""

import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path

import numpy as np

from . import calibrated, recording
from .validation import require


_RELEASE = recording._RELEASE_US
_CAN = (('speed', 'm/s'), ('steering_angle', 'deg'), ('accelerator_pos', '%'),
        ('brake_pos', '%'), ('gear', ''), ('clutch_pos', '%'))
_WHEELS = tuple(f'wheel_speed_{w}' for w in ('fl', 'fr', 'rl', 'rr'))
_OPTIONAL = (
    ('lap_number', '', ''), ('latitude', 'deg', 'gps'),
    ('longitude', 'deg', 'gps'), ('bearing', 'deg', 'gps'),
    ('rpm', 'rpm', 'canbus'), ('yaw_rate', 'deg/s', 'canbus'),
    ('lateral_acc', 'G', 'canbus'), ('longitudinal_acc', 'G', 'canbus'),
    *((key, 'm/s', 'canbus') for key in _WHEELS),
)
_PRE_ROLL = 12_000_000  # us to search back for an unbraked approach
_GEAR_AGE = 100_000
MAX_SECONDS = 60


def file_version(stat):
    """Identify a local CSV revision without including read access time."""
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
            stat.st_ctime_ns)


def _indices(header, units, sources):
    require(len(header) == len(units) == len(sources),
            'Expected a RaceChrono v3 header, units and sources')
    cols = recording._index
    clock = cols(header, units, sources, 'elapsed_time', 's', False)
    data = {name: cols(header, units, sources, name, unit)
            for name, unit in _CAN}
    for name, unit, source in _OPTIONAL:
        matches = [i for i, field in enumerate(header)
                   if field == name and units[i] == unit and
                   (not source or
                    sources[i].split(':')[-1].strip().lower() == source)]
        if len(matches) == 1:
            data[name] = matches[0]
    return clock, data


def _number(text):
    try:
        value = float(text)
    except ValueError:
        return math.nan
    return value if math.isfinite(value) else math.nan


@dataclass(frozen=True)
class Log:
    path: Path
    version: tuple
    clock: np.ndarray
    stamps: np.ndarray
    stamp_elapsed: np.ndarray
    data: dict

    def check_file(self):
        require(self.version == file_version(self.path.stat()),
                'CSV changed. Reopen the log before comparing.')

    def bounds(self, start, length):
        """Map Pilot timestamp bounds to elapsed seconds from the first row."""
        def elapsed(t):
            us = round(t * 1e6)
            if us <= 0:
                return us
            if us > self.stamps[-1]:
                # Leave an out-of-log request for the selection check.
                return us + int(self.clock[-1] - self.stamps[-1])
            return round(float(np.interp(us, self.stamps, self.stamp_elapsed)))

        first, last = elapsed(start), elapsed(start + length)
        if last <= self.clock[-1] and length <= MAX_SECONDS:
            last = min(last, first + MAX_SECONDS * 1_000_000)
        return first / 1e6, (last - first) / 1e6

    @property
    def duration(self):
        return int(self.clock[-1]) / 1e6


def read(path, *, cancel=None):
    """Validate both clocks. Keep the final row at a repeated elapsed time."""
    path = Path(path)
    rows = []
    start = origin = 0
    with path.open(encoding='utf-8-sig', newline='') as stream:
        version = file_version(os.fstat(stream.fileno()))
        reader = csv.reader(stream)
        for n, header in enumerate(reader):
            if n % 512 == 0 and cancel and cancel():
                raise InterruptedError('Loading cancelled')
            if header and header[0] == 'Format':
                require(header[1:2] == ['3'], 'Expected RaceChrono format 3')
            if header and header[0] == 'timestamp':
                break
        else:
            raise ValueError('Expected a RaceChrono v3 timestamp header')
        units, sources = next(reader, []), next(reader, [])
        time, cols = _indices(header, units, sources)
        unit = units[0].strip().lower().replace(' ', '')
        require(unit in ('', 's', 'unixtime', 'ms'),
                'Unsupported timestamp unit')
        scale = 0.001 if unit == 'ms' else 1.0
        for n, row in enumerate(reader):
            if n % 512 == 0 and cancel and cancel():
                raise InterruptedError('Loading cancelled')
            if not row:
                continue
            require(len(row) > time, 'Missing elapsed time')
            elapsed = recording._us(row[time])
            stamp = _number(row[0]) * scale
            require(0 <= stamp < 1e10, 'Invalid timestamp')
            if not rows:
                start, origin = elapsed, stamp
            t, ts = elapsed - start, round((stamp - origin) * 1e6)
            require(abs(t - ts) <= 1001,
                    'Timestamp and elapsed time disagree by more than 1 ms')
            if rows:
                require(t >= rows[-1][0] and ts >= rows[-1][1],
                        'Clock moved backwards')
            rows.append((t, ts, *(_number(row[i]) if i < len(row)
                                  else math.nan for i in cols.values())))
    require(len(rows) >= 2, 'Too few distinct CAN samples')
    matrix = np.array(rows, dtype='float64').T
    elapsed, stamps = matrix[:2].astype('int64')
    # Pilot keeps the first row at each timestamp. The frozen CAN driver
    # keeps the last row at each elapsed time. The clocks can tie separately.
    if (sources[0].strip().lower() == 'calc'
            and sources[time].strip().lower() != 'calc'):
        stamps = elapsed
    first = np.r_[True, np.diff(stamps) > 0]
    last = np.r_[np.diff(elapsed) > 0, True]
    stamps, stamp_elapsed = stamps[first], elapsed[first]
    clock = elapsed[last]
    require(len(clock) >= 2, 'Too few distinct CAN samples')
    data = {name: values[last] for name, values in
            zip(cols, matrix[2:], strict=True)}
    for values in (clock, stamps, stamp_elapsed, *data.values()):
        values.flags.writeable = False
    log = Log(path, version, clock, stamps, stamp_elapsed, data)
    log.check_file()
    return log


@dataclass(frozen=True)
class Segment:
    speed: float
    rpm: float
    controls: tuple
    skip: int
    start_us: int
    max_age_us: int
    gear_age_us: int

    @property
    def duration(self):
        return (len(self.controls) - self.skip // 2) * _RELEASE / 1e6

    @property
    def preroll(self):
        return self.skip // 2 * _RELEASE / 1e6


def _valid(mask, times, message):
    failed = np.flatnonzero(~mask)
    if len(failed):
        at = times[failed[0]] / 1e6
        raise ValueError(f'{message} at {at:.6f} s. Reselect the segment.')


def _validate_rows(clock, raw, start, stop):
    sl = slice(start, stop)
    times = clock[sl]
    for key, _ in _CAN:
        values = raw[key][sl]
        _valid(np.isfinite(values), times, f'Missing CAN {key}')
        if key.endswith('_pos'):
            _valid((values >= 0) & (values <= 100), times,
                   f'Invalid {key} percentage')
        elif key == 'gear':
            _valid((values >= 1) & (values <= 6), times,
                   'Expected a forward gear')
        elif key == 'steering_angle':
            rack = np.deg2rad(values - calibrated.HAND_ZERO_DEG)
            _valid(abs(rack * calibrated.MODEL.rack_gain) <= 0.043, times,
                   'Steering exceeds the calibrated rack travel')


def _launch(data, chosen, gear, valid, first):
    brake = data['brake_pos'][chosen]
    steer = data['steering_angle'][chosen] - calibrated.HAND_ZERO_DEG
    speed = data['speed'][chosen]
    candidates = (valid & (speed > 0) & (speed <= 90) & (abs(steer) < 15)
                  & (brake == 0) & (data['clutch_pos'][chosen] == 0))
    for i in np.flatnonzero(candidates[:first + 1])[::-1]:
        # Keep the first 180 ms of launch clear of heavy braking.
        if not np.all(brake[i:i + 30] <= 2):
            continue
        rpm = calibrated.launch_rpm(float(speed[i]), gear[i])
        if 850 < rpm < 7500:
            return int(i), float(speed[i]), rpm
    raise ValueError('No rolling launch in the preceding 12 s. Choose a '
                     'straight with a forward gear, clutch engaged, brake '
                     'released and engine between 850 and 7500 rpm.')


def select(log, start, length):
    """Sample at 6 ms. A non-grid tail shorter than one release is omitted."""
    log.check_file()
    start = recording._us(start)
    span = recording._us(length)
    clock, data = log.clock, log.data
    require(start + span <= clock[-1], 'Selection extends beyond the log')
    require(_RELEASE <= span <= MAX_SECONDS * 1_000_000,
            f'Select 0.006 to {MAX_SECONDS} s. Use Shift+drag on a plot.')
    first = min(start, _PRE_ROLL) // _RELEASE
    releases = start + np.arange(-first, span // _RELEASE,
                                 dtype='int64') * _RELEASE
    chosen = np.searchsorted(clock, releases, side='right') - 1
    age = releases - clock[chosen]
    lo = clock.searchsorted(releases[0] - _GEAR_AGE)
    stop = clock.searchsorted(start + span)
    raw_gear = data['gear'][lo:stop]
    integers = np.flatnonzero(raw_gear == np.rint(raw_gear)) + lo
    last = integers.searchsorted(chosen, side='right') - 1
    require(len(integers), 'No integer CAN gear in this interval')
    gear_index = integers[last.clip(min=0)]
    gear = data['gear'][gear_index]
    gear_age = releases - clock[gear_index]
    fresh = (last >= 0) & (gear_age <= _GEAR_AGE)
    current = age <= recording._MAX_AGE_US
    _valid(current[first:], releases[first:], 'CAN data older than 60 ms')
    _valid(fresh[first:], releases[first:], 'Integer gear older than 100 ms')
    _validate_rows(clock, data, chosen[first], stop)
    valid = current & fresh & (gear >= 1) & (gear <= 6)
    begin, speed, rpm = _launch(data, chosen, gear, valid, first)
    if begin < first:
        _validate_rows(clock, data, chosen[begin], chosen[first])
        _valid(current[begin:first], releases[begin:first],
               'Pre-roll CAN data older than 60 ms')
        _valid(fresh[begin:first], releases[begin:first],
               'Pre-roll integer gear older than 100 ms')
    _valid((gear[begin:] >= 1) & (gear[begin:] <= 6), releases[begin:],
           'Expected a forward gear')
    rows = chosen[begin:]
    hand = calibrated.HAND_ZERO_DEG - data['steering_angle'][rows]
    controls = tuple(
        dict(steer=float(angle), throttle=float(data['accelerator_pos'][i])
             / 100, brake=float(data['brake_pos'][i]) / 100, gear=int(g),
             clutch=1 - float(data['clutch_pos'][i]) / 100)
        for i, angle, g in zip(rows, np.deg2rad(hand), gear[begin:],
                               strict=True))
    return Segment(speed, rpm, controls, 2 * (first - begin), start,
                   int(age[begin:].max()), int(gear_age[begin:].max()))


def wheel_stats(speeds):
    """Return permutation-invariant four-wheel speeds in km/h from m/s."""
    require(speeds.ndim == 2 and speeds.shape[1] == 4,
            'Expected all four wheel speeds')
    values = speeds * 3.6
    return dict(wheel_mean=values.mean(axis=1), wheel_min=values.min(axis=1),
                wheel_max=values.max(axis=1))


def overlays(log, segment):
    """Interpolate optional observations for display after forward solving."""
    count = 2 * len(segment.controls) - segment.skip + 1
    ticks = segment.start_us + np.arange(count, dtype='int64') * (
        _RELEASE // 2)
    clock = log.clock
    launch = ticks[0] - segment.skip * (_RELEASE // 2)

    def samples(key, times=ticks):
        if key not in log.data:
            return None
        sl = slice(clock.searchsorted(times[0], side='right') - 1,
                   clock.searchsorted(times[-1]) + 1)
        values = log.data[key][sl]
        if not np.isfinite(values).all():
            return None
        if key == 'bearing':
            if not np.all((values >= 0) & (values <= 360)):
                return None
            angles = np.unwrap(values, period=360)
            return np.interp(times, clock[sl], angles) % 360
        return np.interp(times, clock[sl], values)

    measured = {}
    for key, name, scale in (('speed', 'speed', 3.6), ('rpm', 'rpm', 1),
                             ('yaw_rate', 'yaw_rate', 1),
                             ('lateral_acc', 'specific_y', 1),
                             ('longitudinal_acc', 'specific_x', 1)):
        values = samples(key)
        if values is not None:
            measured[name] = scale * values
    wheels = [v for key in _WHEELS if (v := samples(key)) is not None]
    if len(wheels) == 4:
        measured.update(wheel_stats(np.column_stack(wheels)))
    lat, lon = samples('latitude'), samples('longitude')
    bearing = samples('bearing', [launch])
    if (lat is None or lon is None or bearing is None
            or np.max(abs(lat)) >= 90
            or np.max(abs(lon)) > 180 or np.ptp(lon) > 180):
        return None, measured
    east = np.deg2rad(lon - lon[0]) * math.cos(math.radians(lat[0]))
    north = np.deg2rad(lat - lat[0])
    angle = math.radians(bearing[0])
    s, c = math.sin(angle), math.cos(angle)
    xy = 6371000 * np.column_stack((s * east + c * north,
                                    -c * east + s * north))
    if np.max(np.linalg.norm(np.diff(xy, axis=0), axis=1)) > 0.5:
        return None, measured
    return xy, measured


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
