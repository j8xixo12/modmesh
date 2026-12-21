# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Shaft and travel-stop observations of an acceleration replay."""

import numpy as np

from . import car, racechrono

__all__ = ['measured_travel', 'metrics', 'sample', 'travel_comparison']


def sample(mbs, handles):
    """Read one record at the last force evaluation, in car.CORNERS order."""
    row = []
    stops = handles.get('stops', {})
    for name in car.CORNERS:
        state = mbs.get_curve_damper_state(handles['corners'][name].spring)
        if name in stops:
            stop = mbs.get_length_stop_state(stops[name])
            limits = (stop['engaged'], stop['penetration'], stop['force'],
                      stop['length'] - stop['min_length'],
                      stop['max_length'] - stop['length'])
        else:
            limits = (0, 0., 0., np.nan, np.nan)
        row.append((state['length'], state['velocity'], state['damper_force'],
                    *limits))
    return row


def metrics(time, loads, states):
    """Return sample-by-corner arrays in SI and per-corner summaries.

    Travel is shortening since the start (+ bump like wheel travel).
    Velocity is dL/dt (+ rebound); force is tension (+ rebound), excluding
    spring and stops. Compression and rebound retain those signs. Energy
    (J) integrates force times velocity at the record cadence. Histogram
    counts share 21 equal bins centered around zero across all corners.

    Engagement is -1 bump, +1 droop, 0 free. Remaining shaft motion to
    each stop is negative in penetration and NaN without stops. Unloading
    is loss of normal load from the first record, positive for a decrease.
    Transfer (N, front and rear columns) is half of right minus left load,
    positive to the right, including any imbalance at the start.
    """
    length, velocity, force, engaged, penetration, stop_force, bump, droop = (
        np.moveaxis(np.asarray(states, dtype='float64'), 2, 0))
    power = force * velocity
    work = (power[:-1] + power[1:]) * 0.5 * np.diff(time)[:, None]
    limit = max(0.0105, float(np.max(np.abs(velocity))))
    edges = np.linspace(-limit, limit, 22, dtype='float64')
    counts = np.array([np.histogram(v, edges)[0] for v in velocity.T],
                      dtype='int64')
    return dict(length=length, travel=length[0] - length, velocity=velocity,
                force=force, compression=np.where(velocity < 0., force, 0.),
                rebound=np.where(velocity > 0., force, 0.),
                power=power, energy=work.sum(axis=0),
                edges=edges, histogram=counts,
                engaged=engaged.astype('int8'), penetration=penetration,
                stop_force=stop_force, bump_remaining=bump,
                droop_remaining=droop, unloading=loads[0] - loads,
                unloaded=loads <= 0.,
                transfer=(loads[:, 1::2] - loads[:, ::2]) * 0.5)


def measured_travel(log, inside, count):
    """Read explicitly named bump-positive travel in m or mm, keeping gaps.

    Accept wheel_travel_fl and shaft_travel_fl (also damper_travel_fl),
    etc., or front_left_wheel_travel etc. Skip ambiguous duplicate sensors.
    Return metres keyed by (corner, 'wheel' or 'shaft') on log_time.
    """
    log, order, _ = racechrono._samples(log)
    rows = order[inside][:count]
    measured = {}
    for name in car.CORNERS:
        short = ''.join(word[0] for word in name.split('_'))
        for kind, labels in [('wheel', ('wheel',)),
                             ('shaft', ('shaft', 'damper'))]:
            keys = {key for label in labels for corner in (name, short)
                    for key in (f'{label}_travel_{corner}',
                                f'{corner}_{label}_travel')}
            matches = [(j, unit.lower())
                       for j, (key, unit, _) in enumerate(log['columns'])
                       if key in keys and unit.lower() in ('m', 'mm')]
            if len(matches) == 1:
                j, unit = matches[0]
                values = log['data'][j][rows]
                if np.isfinite(values).sum() >= 2:
                    measured[name, kind] = values * (.001 if unit == 'mm'
                                                     else 1.)
    return measured


def travel_comparison(run, index, kind):
    """Measured travel aligned at the first valid pair and RMS error (m)."""
    values = run.get('measured_travel', {}).get((car.CORNERS[index], kind))
    if values is None:
        return None
    source = run if kind == 'wheel' else run['dampers']
    y = np.interp(run['log_time'], run['time'], source['travel'][:, index])
    good = np.isfinite(values)
    first = np.flatnonzero(good)[0]
    aligned = values - values[first] + y[first]
    return aligned, np.sqrt(np.mean((aligned[good] - y[good]) ** 2))

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
