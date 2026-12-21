# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Compare manually marked corners on a common GPS map."""

import numpy as np

from . import driving, racechrono as rc

__all__ = ['Session']

GATES = ('Entry', 'Apex', 'Exit')
HALF_WIDTH = 15.0  # metres either side of the reference path


def _gate(path, index):
    if not 0 < index < len(path) - 1:
        raise ValueError("Choose an interior GPS fix")
    steps = np.diff(path[index - 1:index + 2], axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    if min(lengths) == 0 or steps[0] @ steps[1] <= 0:
        raise ValueError("Unclear direction at reference gate")
    tangent = (steps / lengths[:, None]).sum(axis=0)
    tangent /= np.linalg.norm(tangent)
    return path[index], tangent


def _crossing(path, time, gate):
    origin, tangent = gate
    relative = path - origin
    along = relative @ tangent
    lateral = relative @ np.array([-tangent[1], tangent[0]], dtype='float64')
    for j in np.flatnonzero((along[:-1] == 0) & (along[1:] == 0)):
        low, high = sorted(lateral[j:j + 2])
        if low <= -HALF_WIDTH and high >= HALF_WIDTH:
            raise ValueError("ambiguous crossing along gate")
    # Count a vertex on the gate once, including a touch and retreat.
    hits = np.flatnonzero((along == 0) & (abs(lateral) <= HALF_WIDTH))
    i = np.flatnonzero(along[:-1] * along[1:] < 0)
    ratio = along[i] / (along[i] - along[i + 1])
    offset = lateral[i] + ratio * (lateral[i + 1] - lateral[i])
    valid = np.flatnonzero(abs(offset) <= HALF_WIDTH)
    count = len(valid) + len(hits)
    if count == 0:
        raise ValueError(f"no crossing within {HALF_WIDTH:g} m")
    if count > 1:
        raise ValueError("ambiguous crossings; check nearby turns")
    if len(hits):
        j = hits[0]
        if not (0 < j < len(path) - 1 and along[j - 1] < 0 < along[j + 1]):
            raise ValueError("reverse or unconfirmed crossing")
        step = path[j + 1] - path[j - 1]
        stamp, side = time[j], lateral[j]
    else:
        k = valid[0]
        j = i[k]
        step = path[j + 1] - path[j]
        stamp = time[j] + ratio[k] * (time[j + 1] - time[j])
        side = offset[k]
    if step @ tangent < .5 * np.linalg.norm(step):
        raise ValueError("reverse or heading differs by over 60 degrees")
    return stamp, side


def _corrections(wheel):
    """Count pairs of direction reversals with 3 degree hysteresis."""
    low = high = wheel[0]
    direction = reversals = 0
    threshold = np.radians(3)
    for value in wheel[1:]:
        low, high = min(low, value), max(high, value)
        if direction <= 0 and value - low >= threshold:
            reversals += direction != 0
            direction, high = 1, value
        elif direction >= 0 and high - value >= threshold:
            reversals += direction != 0
            direction, low = -1, value
    return reversals // 2


def _metrics(lap, times):
    entry, apex, exit_time = times
    data = lap['data']
    result: dict[str, float] = dict(zip(GATES, times))
    result['Segment (s)'] = exit_time - entry
    clock = lap['time']
    grid = np.r_[entry, clock[(clock > entry) & (clock < apex)], apex]
    trail = {}
    for name in ('speed', 'longitudinal_acc', 'steering', 'brake_pos',
                 'throttle_pos', 'accelerator_pos'):
        if name not in data:
            continue
        finite = np.isfinite(data[name])
        t, values = clock[finite], data[name][finite]
        first = t.searchsorted(entry, 'right') - 1
        last = t.searchsorted(exit_time)
        if first < 0 or last >= len(t):
            continue
        t, values = t[first:last + 1], values[first:last + 1]
        if rc.time_gaps(t).any():
            continue
        if name.endswith('_pos'):
            if min(values) < 0 or max(values) > 100:
                continue
            on = values > 0
            changes = (on[1:] != on[:-1]) & (t[1:] <= exit_time)
            starts = t[1:][changes & on[1:]]
            if name == 'brake_pos':
                trail[name] = on[t.searchsorted(grid[:-1], 'right') - 1]
                if len(starts) and not on[0]:
                    result['Brake onset (s)'] = starts[0] - entry
                releases = t[1:][changes & ~on[1:]]
                if len(releases):
                    result['Release (s)'] = releases[0] - entry
            elif len(starts):
                label = 'Throttle' if name == 'throttle_pos' else 'Pedal'
                result[f'{label} pickup (s)'] = starts[0] - entry
        else:
            samples = np.r_[entry, t[1:-1], exit_time]
            y = np.interp(samples, t, values)
            if name == 'speed' and values.min() >= 0:
                result['Minimum (m/s)'] = y.min()
                result['Exit (m/s)'] = y[-1]
            elif name == 'longitudinal_acc':
                result['Peak -ax (m/s2)'] = max(0., -y.min())
            elif name == 'steering':
                result['Corrections'] = _corrections(y)
                trail[name] = np.interp(grid, t, values)
    if len(trail) == 2:
        wheel = trail['steering']
        limit = np.radians(5)
        # On a linear ramp, the fraction of travel inside +/-5 deg equals
        # the fraction of time there. A stationary wheel uses its angle.
        travel = abs(np.diff(wheel))
        inside = abs(np.diff(np.clip(wheel, -limit, limit)))
        fraction = np.divide(inside, travel, where=travel > 0,
                             out=(abs(wheel[:-1]) < limit).astype('float64'))
        duration = np.diff(grid) * (1 - fraction)
        result['Trail proxy (s)'] = duration[trail['brake_pos']].sum()
    return result


class Session:
    """Prepare one log for gate editing and repeated comparisons.

    :param log: result of :func:`racechrono.read_csv`
    :param ref: recorded lap number
    :param speed: speed column index as in :func:`racechrono.select_speed`
    """

    def __init__(self, log, ref, speed=None):
        driver = rc.driver_channels(log)
        if speed is not None:
            driver = rc.select_speed(driver, speed)
        track = rc.gps_track(log)
        self.source = track['source']
        self.driver = driver
        self.ref = ref
        self.paths, self.times, self.laps, self.excluded = {}, {}, {}, {}
        fragments = driving._fragments(driver)
        for span in driver['laps']:
            number, start, end = span
            lap = driving.lap(driver, span)
            inside = (track['time'] >= start) & (track['time'] <= end)
            t = track['time'][inside] - start
            if number in fragments or start <= driver['time'][0] \
                    or end >= driver['time'][-1]:
                self.excluded[number] = "fragment or file boundary"
            elif len(t) < 5 or rc.time_gaps(lap['time']).any() \
                    or rc.time_gaps(np.r_[0., t, end - start]).any():
                self.excluded[number] = "insufficient GPS or time gap"
            else:
                self.paths[number] = np.c_[track['x'][inside],
                                           track['y'][inside]]
                self.times[number] = t
                self.laps[number] = lap
        if ref not in self.laps:
            reason = self.excluded.get(ref, "select a complete recorded lap")
            raise ValueError(f"Reference lap {ref}: {reason}")

    def endpoints(self, index):
        """Map coordinates of the ends of one reference gate."""
        origin, tangent = _gate(self.paths[self.ref], index)
        normal = np.array([-tangent[1], tangent[0]], dtype='float64')
        return origin + np.outer([-HALF_WIDTH, HALF_WIDTH], normal)

    def _accuracy(self, number):
        values = self.laps[number]['data'].get('accuracy')
        source = self.driver['sources'].get('accuracy')
        if not source or source.lower() != self.source.lower() \
                or values is None or not np.isfinite(values).all() \
                or values.min() <= 0:
            return np.inf
        return values.max()

    def compare(self, indices, numbers):
        """Cross three ordered reference GPS fix indices on selected laps.

        Return ``rows``, ``excluded`` reasons and ``spread`` (count,
        median, median absolute deviation) per available metric. Gate
        times are lap seconds, pedal transitions are seconds after entry.
        Line is positive left of reference. Only report differences
        exceeding the sum of both laps' worst logged accuracy estimates.
        ``line_range`` is the resolved part of the range across all
        selected laps (metres after subtracting position uncertainties).
        """
        if len(indices) != 3 or not indices[0] < indices[1] < indices[2]:
            raise ValueError("Choose entry, apex and exit in order")
        gates = [_gate(self.paths[self.ref], i) for i in indices]
        numbers = tuple(numbers)
        rows, excluded = {}, {}
        lines = []
        for number in dict.fromkeys([self.ref, *numbers]):
            if number not in self.laps:
                excluded[number] = self.excluded.get(number, "unknown lap")
                continue
            times, offsets = [], []
            label = 'Gate'
            try:
                for label, gate in zip(GATES, gates):
                    time, offset = _crossing(self.paths[number],
                                             self.times[number], gate)
                    times.append(time)
                    offsets.append(offset)
                if not times[0] < times[1] < times[2]:
                    raise ValueError("wrong gate order")
            except ValueError as exc:
                if number == self.ref:
                    raise ValueError(f"Reference {label}: {exc}") from exc
                excluded[number] = f"{label}: {exc}"
                continue
            if number not in numbers:
                continue
            row = _metrics(self.laps[number], times)
            accuracy = self._accuracy(number)
            limit = self._accuracy(self.ref) + accuracy
            lines.append((offsets, accuracy))
            for label, offset in zip(GATES, offsets):
                if abs(offset) > limit:
                    row[f'{label} left (m)'] = offset
                    row['Line +/- (m)'] = limit
            rows[number] = row
        spread = {}
        for key in dict.fromkeys(k for row in rows.values() for k in row):
            values = np.array([r[key] for r in rows.values() if key in r],
                              dtype='float64')
            if len(values) >= 2 and not key.endswith(' (m)'):
                median = np.median(values)
                spread[key] = (len(values), median,
                               np.median(abs(values - median)))
        ranges = {}
        if len(lines) >= 2 and np.isfinite(self._accuracy(self.ref)):
            for i, label in enumerate(GATES):
                low = max(x[i] - error for x, error in lines)
                high = min(x[i] + error for x, error in lines)
                if low > high:
                    ranges[f'{label} left (m)'] = low - high
        return {'rows': rows, 'spread': spread, 'excluded': excluded,
                'line_range': ranges}


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
