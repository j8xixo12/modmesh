# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Recorded tire diagnostics and sensitivity of prescribed-motion loads."""

import numpy as np

from .racechrono import STANDARD_GRAVITY


def recorded(driver, front_track=None, rear_track=None, yaw_sign=None):
    """Return native-clock demand (g) and right minus left speeds (m/s).

    Supply tracks in metres and the multiplier converting logged z rate to
    left-positive yaw. The rigid-body term is the longitudinal component
    only. Steering, sideslip, rolling radii and sensor timing can all affect
    the residual. No interpolation or replay defaults enter these traces.
    """
    if yaw_sign not in (None, -1, 1):
        raise ValueError("yaw sign must be +1 or -1")
    time = np.asarray(driver['time'], dtype='float64')

    def channel(name):
        values = driver['data'].get(name)
        if values is None:
            return np.full(time.shape, np.nan, dtype='float64')
        values = np.asarray(values, dtype='float64')
        if values.shape != time.shape:
            raise ValueError(f"invalid {name} samples")
        return np.where(np.isfinite(values), values, np.nan)

    ax = channel('longitudinal_acc') / STANDARD_GRAVITY
    ay = channel('lateral_acc') / STANDARD_GRAVITY
    result: dict = dict(time=time, ax=ax, ay=ay, demand=np.hypot(ax, ay))
    for axle, width in [('front', front_track), ('rear', rear_track)]:
        left = channel(f'wheel_speed_{axle[0]}l')
        right = channel(f'wheel_speed_{axle[0]}r')
        turn = np.full(time.shape, np.nan, dtype='float64')
        if width is not None:
            if not np.isfinite(width) or width <= 0:
                raise ValueError("track width must be positive")
            if yaw_sign is not None:
                turn = channel('z_rate') * yaw_sign * width
        result[axle] = dict(difference=right - left, turn=turn,
                            residual=right - left - turn)
    return result


def _loads(out):
    if not out.get('completed') or out.get('clipped') \
            or out.get('stop_reason'):
        raise ValueError("a complete, unclipped replay is required")
    time = np.asarray(out.get('time'), dtype='float64')
    loads = np.asarray(out.get('loads'), dtype='float64')
    if time.ndim != 1 or time.size < 2 or not np.isfinite(time).all() \
            or (np.diff(time) <= 0).any() or loads.shape != (time.size, 4) \
            or not np.isfinite(loads).all() or (loads < 0).any():
        raise ValueError("invalid replay clock or wheel loads")
    return loads


def metrics(out, rate_factor=1.):
    """Summarize a replay in FL, FR, RL, RR order on its output grid.

    Loads are N. Fz/k in mm is the equivalent static deflection at each
    load, ignoring damping. Varying the assumed rate holds loads fixed.
    """
    loads = _loads(out)
    try:
        inputs = out['inputs']
        rates = np.repeat([inputs['setups'][a]['tire_rate']
                           for a in ('front', 'rear')], 2).astype('float64')
        rates *= inputs['tire_factor'] * rate_factor
    except (KeyError, TypeError) as exc:
        raise ValueError("missing tire rate assumptions") from exc
    if not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError("effective tire rates must be positive")
    return dict(rate=rates, compliance=1 / rates, deflection=loads / rates,
                minimum=loads.min(axis=0), maximum=loads.max(axis=0),
                mean=loads.mean(axis=0), std=loads.std(axis=0),
                unloaded=(loads == 0).sum(axis=0))


def sensitivity(store, stem, exponents=(.8, .9, 1.),
                front_factors=(.9, 1., 1.1)):
    """Compare a matched ResultStore pair under common tire assumptions.

    Index = sample mean of sum(weight * (Fz / 4000 N)**exponent).
    Weight is one at the rear and a relative front multiplier representing
    unknown pressure/temperature effects. These illustrative ranges are
    uncalibrated. Higher ranks first for this index alone. No slip forces,
    absolute reserve, lap time or changes to the replay are inferred.
    """
    a, b = store.pair(stem)
    loads = np.stack([_loads(s['out']) for s in (a, b)])
    rows = []
    winners = set()
    factors = tuple(front_factors)
    for exponent in exponents:
        if not np.isfinite(exponent) or not 0 < exponent <= 1:
            raise ValueError("load exponent must be in (0, 1]")
        axle = ((loads / 4000.) ** exponent).mean(axis=1).reshape(2, 2, 2)
        front, rear = axle.sum(axis=2).T
        for factor in factors:
            if not np.isfinite(factor) or factor <= 0:
                raise ValueError("relative front factor must be positive")
            x, y = front * factor + rear
            winner = 'tie'
            if not np.isclose(x, y, rtol=1e-10, atol=1e-12):
                winner = 'A' if x > y else 'B'
                winners.add(winner)
            rows.append(dict(exponent=exponent, front_factor=factor,
                             A=x, B=y, winner=winner))
    if not rows:
        raise ValueError("supply at least one tire scenario")
    result: dict = dict(rows=rows, reversal=len(winners) == 2)
    for slot, snapshot in zip(('A', 'B'), (a, b)):
        result[slot] = metrics(dict(snapshot['out'],
                                    inputs=snapshot['inputs']))
    return result

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
