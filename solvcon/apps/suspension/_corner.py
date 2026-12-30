# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Phase detection and response estimates on the common replay clock."""

from typing import NamedTuple

import numpy as np

from ._channels import DEG

PHASES = ("Braking", "Trail braking", "Turn-in", "Mid-corner / apex",
          "Corner exit", "Re-acceleration")
_STEERING = 5 / DEG
_SMOOTH = 0.060
_BASELINE = 0.150
_PLATEAU = 0.250
_DWELL = 0.060

PHASE_RULES = (
    "A's replay commands: centered 60 ms average; at least 3% brake, "
    "5 deg signed steering, or 15% throttle. Runs shorter than 90 ms "
    "are ignored. Trail braking overlaps turning. Turn-in and exit split "
    "around the middle window (20% of the turn on either side of peak "
    "lateral acceleration). Re-acceleration starts at or after that peak "
    "until the next turn, with throttle above threshold and brake below it."
)
RESPONSE_RULES = (
    "Yaw delay: sustained departure (at least 1 deg/s and 3 baseline SD "
    "for 60 ms) relative to 150 ms of stable steering before onset "
    "(ending 30 ms before onset). "
    "Rise to 90%, overshoot and settling require a stable final 250 ms "
    "of steering and yaw (within 5% of the target change or the noise "
    "floor). Settling is the first entry into that band with no later "
    "exit in the response window. Centered 60 ms smoothing precedes "
    "differentiation: zero nominal lag, with about 30 ms of look-ahead."
)


class Phase(NamedTuple):
    name: str
    first: int
    last: int


def _samples(time, seconds):
    """Inclusive sample count for a duration on the converted replay grid."""
    return int(np.ceil(seconds / (time[1] - time[0]) - 1e-9)) + 1


def smooth(values, time):
    width = 2 * ((_samples(time, _SMOOTH) - 1) // 2) + 1
    radius = width // 2
    padded = np.pad(values, (radius, radius), mode='edge')
    kernel = np.full(width, 1 / width, dtype='float64')
    return np.convolve(padded, kernel, mode='valid')


def derivative(values, time):
    return np.gradient(smooth(values, time), time)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2] - 1)


def corner_phases(result):
    """Return inclusive detected ranges, with overlapping phases retained."""
    time = result['time']
    steer = smooth(result['steer'], time)
    brake = smooth(result['brake'], time) >= 0.03
    throttle = smooth(result['throttle'], time) >= 0.15
    lateral = abs(smooth(result['ay'], time))
    minimum = _samples(time, 0.090)
    turns = sorted((first, last) for direction in (1, -1)
                   for first, last in runs(direction * steer >= _STEERING)
                   if last - first + 1 >= minimum)
    masks = {"Braking": brake}
    for name in ("Trail braking", "Re-acceleration"):
        masks[name] = np.zeros(len(time), dtype='bool')
    phases = []
    for number, (first, last) in enumerate(turns):
        apex = first + int(np.argmax(lateral[first:last + 1]))
        half = round((last - first) * 0.20)
        middle_first = max(first, apex - half)
        middle_last = min(last, apex + half)
        for name, begin, end in (
            ("Turn-in", first, max(first, middle_first - 1)),
            ("Mid-corner / apex", middle_first, middle_last),
            ("Corner exit", middle_last + 1, last),
        ):
            if begin <= end:
                phases.append(Phase(name, int(begin), int(end)))
        masks["Trail braking"][first:last + 1] = brake[first:last + 1]
        end = turns[number + 1][0] if number + 1 < len(turns) else len(time)
        masks["Re-acceleration"][apex:end] = (
            throttle[apex:end] & ~brake[apex:end])
    phases.extend(Phase(name, int(first), int(last))
                  for name, mask in masks.items()
                  for first, last in runs(mask)
                  if last - first + 1 >= minimum)
    return sorted(phases, key=lambda phase: (phase.first, phase.name))


def turn_bounds(result, onset):
    """Stop the response at steering release or a change of turn direction."""
    time = result['time']
    steer = smooth(result['steer'], time)
    active = np.flatnonzero(abs(steer[onset:onset + _samples(time, _BASELINE)])
                            >= _STEERING)
    if not active.size:
        return onset
    first = onset + int(active[0])
    hold = steer[first:] * np.sign(steer[first]) >= _STEERING
    stop = np.flatnonzero(~hold)
    return first + int(stop[0]) - 1 if stop.size else len(steer) - 1


def yaw_response(time, steering, yaw, onset, last):
    """Return seconds and percent, with unavailable metrics omitted."""
    baseline_count = _samples(time, _BASELINE)
    gap = (_samples(time, _SMOOTH) - 1) // 2
    pre = baseline_count + gap
    if onset < pre or last <= onset:
        return {}
    first = onset - pre
    held = steering[first:first + baseline_count]
    steer_band = max(1 / DEG, 0.05 * abs(held.mean()))
    if np.any(abs(held - held.mean()) > steer_band):
        return {}
    yaw = np.asarray(yaw, dtype='float64')
    if not np.isfinite(yaw[first:last + 1]).all():
        return {}
    filtered = smooth(yaw[first:last + 1], time[first:last + 1])
    baseline = filtered[:baseline_count]
    response = filtered[pre:] - baseline.mean()
    floor = max(1 / DEG, 3 * baseline.std())
    dwell = _samples(time, _DWELL)
    departure = min((first for sign in (1, -1)
                     for first, end in runs(sign * response >= floor)
                     if end - first + 1 >= dwell), default=None)
    if departure is None:
        return {}
    direction = np.sign(response[departure])
    response = direction * response
    elapsed = time[onset:last + 1] - time[onset]
    metrics = {'delay': elapsed[departure]}
    count = _samples(time, _PLATEAU)
    if len(response) < count + dwell:
        return metrics
    target = response[-count:].mean()
    band = max(floor, 0.05 * target)
    steer = smooth(steering, time)
    held = steer[last - count + 1:last + 1]
    steer_band = max(1 / DEG, 0.05 * abs(held.mean()))
    if (target <= 2 * floor or np.any(abs(response[-count:] - target) > band)
            or np.any(abs(held - held.mean()) > steer_band)):
        return metrics
    reached = np.flatnonzero(response[departure:] >= 0.90 * target)
    if reached.size:
        metrics['rise'] = elapsed[departure + reached[0]]
    outside = np.flatnonzero(abs(response - target) > band)
    settled = max(departure, outside[-1] + 1) if outside.size else departure
    metrics['settling'] = elapsed[settled]
    metrics['overshoot'] = 100 * max(0, response.max() / target - 1)
    return metrics


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
