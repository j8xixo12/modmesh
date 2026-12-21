# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Extract the recorded inputs and GPS reference for free driving."""

import numpy as np

from . import driving
from . import racechrono as rc

__all__ = ['MAX_DURATION', 'comparison', 'reference_lap', 'trim_record',
           'window']

MAX_DURATION = 600


def reference_lap(log, ref, speed=None):
    """Select one recorded lap number and optional zero-based speed index.

    :param log: result of :func:`racechrono.read_csv`
    :return: :func:`driving.lap` with optional GPS track in log time
    """
    driver = rc.driver_channels(log)
    spans = [s for s in driver['laps'] if s[0] == ref]
    if len(spans) != 1:
        raise ValueError("Select a unique recorded reference lap number")
    if not driver['speeds']:
        raise ValueError("No usable speed channel")
    if speed is not None:
        driver = rc.select_speed(driver, speed)
    lap = driving.lap(driver, spans[0])
    lap['notes'].extend(driver['notes'])
    try:
        lap['gps'] = rc.gps_track(log)
    except ValueError as exc:
        lap['gps'] = None
        lap['notes'].append(str(exc))
    lap['steering_check'] = _steering_check(lap)
    return lap


def _steering_check(lap):
    """Screen the logged sign against changes of GPS heading on the lap."""
    gps = lap['gps']
    if gps is None or 'steering' not in lap['data']:
        return None
    time = np.arange(0., lap['time'][-1], .5, dtype='float64')
    if len(time) < 12:
        return None
    try:
        x, y = (_sample(gps['time'] - lap['start'], gps[k], time, 'GPS')
                for k in ('x', 'y'))
        wheel = _sample(lap['time'], lap['data']['steering'], time[1:-1],
                        'steering')
    except ValueError:
        return None
    dx, dy = np.diff(x), np.diff(y)
    moving = np.hypot(dx, dy) >= 3.
    turn = np.diff(np.unwrap(np.arctan2(dy, dx)))
    valid = moving[:-1] & moving[1:] & (abs(turn) < np.pi / 2)
    angle = turn[valid]
    if (len(angle) < 10 or np.count_nonzero(angle > .05) < 2
            or np.count_nonzero(angle < -.05) < 2
            or np.std(wheel[valid]) < np.radians(2)):
        return None
    return float(np.corrcoef(angle, wheel[valid])[0, 1])


def _sample(time, values, target, key):
    good = np.isfinite(values)
    t, y = time[good], values[good]
    if not len(t) or target[0] < t[0] - 1e-9 or target[-1] > t[-1] + 1e-9:
        raise ValueError(f"{key}: missing window edges")
    first = max(0, t.searchsorted(target[0] + 1e-9, 'right') - 1)
    stop = t.searchsorted(target[-1] - 1e-9) + 1
    if rc.time_gaps(t[first:stop]).any():
        raise ValueError(f"{key}: gap over {rc.MAX_GAP:g} s")
    if key.endswith('_pos') and np.any(
            (y[first:stop] < 0) | (y[first:stop] > 100)):
        raise ValueError(f"{key}: expected 0 to 100%")
    return np.interp(target, t, y)


def window(lap, start, duration, *, zero=0.0, sign=1) -> dict:
    """Sample a reference lap from ``start`` seconds into the lap.

    Linear interpolation at up to 10 ms spacing. Steering is
    ``sign * (logged - zero)`` in radians, positive left. Use accelerator
    position (otherwise throttle) and brake position, never pressure.
    Missing pedal channels mean zero demand and are flagged. GPS is
    translated to the start and rotated along the first 0.25 s chord.

    :return: ``inputs`` for :func:`simulate`, recorded ``speed`` (m/s),
        optional ``x``, ``y`` (m) on the input clock, and ``notes``
    """
    if not (0 <= start and 0 < duration <= MAX_DURATION
            and start + duration <= lap['time'][-1] + 1e-9):
        raise ValueError(f"Choose 0 < duration <= {MAX_DURATION} s "
                         "within the lap")
    if sign not in (-1, 1) or not np.isfinite(zero):
        raise ValueError("Invalid steering sign or zero")
    count = int(np.ceil(duration * 100))
    time = np.linspace(0, duration, count + 1, dtype='float64')
    target = time + start
    data = lap['data']
    notes = list(lap['notes'])
    check = lap.get('steering_check')
    if check is not None and sign * check < -.5:
        notes.insert(0, "Warning: steering sign conflicts with GPS turns "
                     f"on this lap (correlation {sign * check:.2f}).")

    def read(key):
        if key not in data:
            if key.endswith('_pos'):
                notes.append(f"Missing {key}: assuming zero")
                return np.zeros_like(time, dtype='float64')
            raise ValueError(f"Missing {key} channel")
        return _sample(lap['time'], data[key], target, key)

    pedal = 'accelerator_pos'
    if pedal not in data and 'throttle_pos' in data:
        pedal = 'throttle_pos'
        notes.append("Using throttle position as drive")
    speed = read('speed')
    inputs = {'time': time, 'speed': speed[0],
              'steering': sign * (read('steering') - zero),
              'drive': read(pedal) / 100, 'brake': read('brake_pos') / 100}
    out = {'inputs': inputs, 'speed': speed, 'notes': notes}
    gps = lap['gps']
    if gps is not None:
        try:
            # A held fix can straddle the lap boundary.
            stamps = np.column_stack((gps['time'], gps['last_time']))
            stamps = stamps.ravel() - lap['start']
            keep = ((stamps >= 0) & (stamps <= lap['time'][-1])
                    & np.r_[True, np.diff(stamps) > 0])
            xy = np.column_stack([
                _sample(stamps[keep], np.repeat(gps[k], 2)[keep],
                        target, 'GPS') for k in ('x', 'y')])
            xy -= xy[0]
            chord = xy[min(25, len(time) - 1)]
            length = np.linalg.norm(chord)
            if length < 1:
                raise ValueError("GPS: initial chord shorter than 1 m")
            c, s = chord / length
            out['x'], out['y'] = (xy @ [[c, -s], [s, c]]).T
        except ValueError as exc:
            notes.append(str(exc))
    if gps is not None and 'x' in out:
        source = lap['sources'].get('accuracy')
        if source and source.lower() == gps['source'].lower():
            try:
                accuracy = read('accuracy')
                if accuracy.min() > 0:
                    out['gps_accuracy'] = accuracy
            except ValueError as exc:
                notes.append(str(exc))
        if 'gps_accuracy' in out:
            worst = out['gps_accuracy'].max()
            notes.append(f"Reported GPS accuracy up to {worst:.2f} m. "
                         "Heading and alignment uncertainty unknown.")
        else:
            notes.append("GPS uncertainty unknown for this window.")
    return out


def trim_record(record, end):
    """Keep window samples through run-relative ``end`` (s), interpolating
    only the final sample if it falls between recorded times.
    """
    inputs = record['inputs']
    time = np.asarray(inputs['time'], dtype='float64')
    if (time.ndim != 1 or len(time) < 2 or time[0] != 0
            or not np.isfinite(time).all() or np.any(np.diff(time) <= 0)
            or not 0 < end <= time[-1]):
        raise ValueError("Need a positive end within an increasing window")
    target = np.append(time[:time.searchsorted(end)], end)

    def trim(values):
        values = np.asarray(values, dtype='float64')
        if values.shape != time.shape or not np.isfinite(values).all():
            raise ValueError("Need matching finite recorded histories")
        return np.interp(target, time, values)

    out: dict = dict(record, inputs=dict(inputs, time=target))
    for key in ('steering', 'drive', 'brake'):
        out['inputs'][key] = trim(inputs[key])
    for key in ('speed', 'x', 'y', 'gps_accuracy'):
        if key in record:
            out[key] = trim(record[key])
    if 'notes' in record:
        out['notes'] = list(record['notes'])
    return out


def comparison(record, result):
    """Compare one complete open-loop run on the recorded input clock.

    RMS errors include initial alignment and speed initialization. Repeated
    GPS fixes and resampled values are not independent measurements.
    """
    time = record['inputs']['time']
    clock = result['time']
    if clock[0] != time[0] or clock[-1] != time[-1]:
        raise ValueError("Model and recording must cover the same window")

    def error(key):
        return np.interp(time, clock, result[key]) - record[key]

    speed = error('speed')
    out = {'speed_error': speed, 'speed_rms': np.sqrt(np.mean(speed**2))}
    if 'x' in record:
        distance = np.hypot(error('x'), error('y'))
        out.update(separation=distance,
                   position_rms=np.sqrt(np.mean(distance**2)))
    return out


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
