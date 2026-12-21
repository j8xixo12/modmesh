# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Compare recorded laps without a vehicle or an acceleration replay.

Distances start at the first retained sample of each lap. Even at equal
distance, two cars taking different lines may be at different positions.
"""

import collections

import numpy as np

from . import racechrono as rc

__all__ = [
    'brake_pressure_note',
    'consistency',
    'lap',
    'time_delta',
]


def _distances(time, data):
    """Keep only distances that give an unambiguous elapsed time."""
    result = {}
    for key in ('speed', 'distance_traveled'):
        if key not in data:
            continue
        values = data[key]
        good = np.isfinite(values)
        if not (good[0] and good[-1]) or len(time) < 2 \
                or rc.time_gaps(time[good]).any():
            continue
        if not good.all():
            values = np.interp(time, time[good], values[good])
        if key == 'speed':
            if (values < 0.0).any():
                continue
            ds = 0.5 * (values[:-1] + values[1:]) * np.diff(time)
            distance = np.r_[0.0, np.cumsum(ds)]
        else:
            distance = values - values[0]
        if (np.diff(distance) > 0.0).all():
            result[key] = distance
    return result


def _pedals(time, data):
    """Durations on the pedal, with observed coverage in seconds."""
    durations = {}
    for key, threshold in (('brake_pos', 0.0), ('accelerator_pos', 95.0)):
        if key not in data:
            continue
        values = data[key]
        sampled = np.isfinite(values)
        readings = values[sampled]
        valid = (readings >= 0) & (readings <= 100)
        stamps = time[sampled]
        covered = ~rc.time_gaps(stamps) & valid[:-1] & valid[1:]
        active = readings[:-1] > threshold
        if covered.any():
            dt = np.diff(stamps)
            durations[key] = (float(dt[covered & active].sum()),
                              float(dt[covered].sum()))
    return durations


def brake_pressure_note(data):
    """Flag zero readings during strong logged deceleration with pedal on."""
    if not {'brake_pressure', 'brake_pos', 'longitudinal_acc'} <= data.keys():
        return None
    pressure = data['brake_pressure']
    pedal = data['brake_pos']
    ax = data['longitudinal_acc']
    braking = ((pedal > 0) & (pedal <= 100) & np.isfinite(pressure)
               & np.isfinite(ax) & (ax < -0.6 * rc.STANDARD_GRAVITY))
    zero = np.count_nonzero(braking & (pressure == 0))
    if zero:
        return (f"Suspect brake pressure: zero in {zero}/{braking.sum()} "
                "samples with brake pedal > 0% and logged a_x < -0.6 g")
    return None


def _fragments(driver):
    counts = collections.Counter(n for n, _, _ in driver['laps'])
    return {n for n, count in counts.items() if count > 1}.union(
        driver.get('fragments', ()))


def lap(driver, span=None):
    """Slice :func:`racechrono.driver_channels` by a recorded lap span.

    :param span: one ``(number, start, end)`` from ``driver['laps']``,
        or None for the entire log
    :return: elapsed ``time``, raw ``data``, overall ``start``, channel
        ``sources``, selected ``speed_index``, available ``distances``
        (m), ``distance_difference`` (log minus integral as
        a fraction of the integral, or None), ``pedals`` (active and
        covered seconds for brake > 0% and accelerator > 95%), and quality
        ``notes``. Integrate speed by the trapezoidal rule. Interpolate
        speed and distance, and hold pedal readings, only between samples
        at most :data:`racechrono.MAX_GAP` seconds apart.
    """
    clock = driver['time']
    interval = slice(None)
    notes = []
    if span is not None:
        number, start, end = span
        interval = slice(clock.searchsorted(start),
                         clock.searchsorted(end, side='right'))
        if start <= clock[0] or end >= clock[-1]:
            notes.append("Lap touches the log boundary; may be incomplete")
        if number in _fragments(driver):
            notes.append("Possible lap fragment: missing or repeated markers "
                         "or a time gap at a lap boundary")
    time = clock[interval]
    if not len(time):
        raise ValueError("no samples in this lap")
    if rc.time_gaps(time).any():
        notes.append(f"Time gap over {rc.MAX_GAP:g} s; use elapsed time")
    data = {key: values[interval] for key, values in driver['data'].items()}
    pressure = brake_pressure_note(data)
    if pressure:
        notes.append(pressure)
    distances = _distances(time, data)
    for key in ('speed', 'distance_traveled'):
        if key in data and key not in distances:
            notes.append(f"No distance from {key}: check gaps, missing "
                         "edges or non-increasing distance")
        elif key in distances and not np.isfinite(data[key]).all():
            notes.append(f"Distance from {key} interpolates missing inputs "
                         f"over at most {rc.MAX_GAP:g} s")
    relative = None
    if len(distances) == 2:
        integral = distances['speed'][-1]
        difference = distances['distance_traveled'][-1] - integral
        relative = float(difference / integral)
        notes.append(f"Log distance - speed integral: {difference:+.1f} m "
                     f"({relative:+.1%}).")
    return {'time': time - time[0], 'start': float(time[0]), 'data': data,
            'sources': dict(driver.get('sources', {})),
            'speed_index': driver.get('speed_index'),
            'distances': distances, 'distance_difference': relative,
            'pedals': _pedals(time, data), 'notes': notes}


def time_delta(reference, other, source='speed'):
    """Return shared distances (m) and other minus reference time (s).

    A positive value means the other lap reached this distance later.
    Keep both sets of samples and never extrapolate either lap.

    :raises ValueError: if the distance is unavailable or the sources differ
    """
    if any(source not in item['distances'] for item in (reference, other)):
        raise ValueError(f"both laps need a distance from {source}")
    if (reference['sources'].get(source) != other['sources'].get(source)
            or (source == 'speed'
                and reference['speed_index'] != other['speed_index'])):
        raise ValueError(f"both laps need the same {source} source")
    a, b = (item['distances'][source] for item in (reference, other))
    common = np.union1d(a[a <= b[-1]], b[b <= a[-1]])
    delta = (np.interp(common, b, other['time'])
             - np.interp(common, a, reference['time']))
    return common, delta


def consistency(driver):
    """Median and median absolute deviation (s) of recorded lap spans.

    Omit fragments, file boundaries and timestamp gaps.
    Traffic and pit laps still need review by the driver.
    """
    time = driver['time']
    durations = []
    fragments = _fragments(driver)
    for number, start, end in driver['laps']:
        if number in fragments or start <= time[0] or end >= time[-1]:
            continue
        part = time[time.searchsorted(start):time.searchsorted(end, 'right')]
        if not rc.time_gaps(part).any():
            durations.append(end - start)
    if len(durations) < 2:
        return None
    durations = np.asarray(durations, dtype='float64')
    median = np.median(durations)
    return {'count': len(durations), 'median': float(median),
            'mad': float(np.median(np.abs(durations - median)))}

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
