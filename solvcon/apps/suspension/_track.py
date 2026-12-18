# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The geometry of the 3D map of a driving log: the path with its height, the
bands of one color it is drawn in, the lines from the path down to the
ground, and the place of a time on it.

A path is the dict of :meth:`~._session.SuspensionSession.log_track`:
``time`` (s), ``x`` (east, m), ``y`` (north, m), and ``z`` (m above the
lowest point, or None).  The 3D map draws the height times an exaggeration:
the 20 m a circuit rises over a kilometre do not show at one to one.
"""

import numpy as np

from . import _channels

__all__ = [
    'COLOR_BY',
    'REPLAY_COLORS',
    'banded_segments',
    'curtain_segments',
    'overlay',
    'path_points',
    'place',
    'ramp',
    'ray_on_path',
    'replay_values',
    'values',
    'window_points',
    'zoom_about',
]

#: What the color of the path can show: key and label.
COLOR_BY = (('speed', "Speed"), ('height', "Height"))
REPLAY_COLORS = {
    'ay': ("Lateral acceleration", "g"),
    'braking': ("Braking", "g"),
    'roll': ("Roll", "deg"),
    'transfer': ("Load transfer", "kN (left minus right)"),
}


def replay_values(out, key):
    """Return model samples in the display units of ``REPLAY_COLORS``."""
    if key == 'ay':
        return np.asarray(out['ay']) / _channels.GRAVITY
    if key == 'braking':
        return np.maximum(0, -np.asarray(out['ax'])) / _channels.GRAVITY
    if key == 'roll':
        return np.degrees(np.asarray(out['roll']) - out['roll0'])
    if key == 'transfer':
        fl, fr, rl, rr = np.asarray(out['loads']).T
        return (fl + rl - fr - rr) * 1e-3
    raise KeyError(key)


def overlay(track, out, key, exaggeration):
    """Align path vertices and model samples on their shared log interval."""
    stamps = np.asarray(track['time'], dtype='float64')
    replay = out['start'] + np.asarray(out['time'], dtype='float64')
    times = np.union1d(stamps, replay)
    times = times[(times >= max(stamps[0], replay[0])) &
                  (times <= min(stamps[-1], replay[-1]))]
    points = path_points(track, exaggeration)
    path = np.column_stack([np.interp(times, stamps, coord)
                            for coord in points.T])
    return path, np.interp(times, replay, replay_values(out, key))


def path_points(track, exaggeration=1.0):
    """The points of a path, ``(n, 3)`` in m: the height times
    ``exaggeration`` (0 for a path without one)."""
    x = np.asarray(track['x'], dtype='float64')
    z = np.zeros_like(x) if track.get('z') is None \
        else np.asarray(track['z'], dtype='float64') * float(exaggeration)
    return np.column_stack([x, np.asarray(track['y'], dtype='float64'), z])


def values(track, key):
    """What the color of each point of a path shows: its ``height`` (m, 0
    without one) or its ``speed`` (m/s, from the positions and the
    times)."""
    time = np.asarray(track['time'], dtype='float64')
    if 'height' == key:
        return np.zeros_like(time) if track.get('z') is None \
            else np.asarray(track['z'], dtype='float64')
    if 'speed' == key:
        step = np.hypot(np.diff(track['x']), np.diff(track['y']))
        rate = step / np.maximum(np.diff(time), 1e-9)
        # The speed of a point: the mean of the two segments it ends.
        return np.concatenate([[rate[0]], 0.5 * (rate[1:] + rate[:-1]),
                               [rate[-1]]])
    raise KeyError(key)


def ramp(count):
    """``count`` colors (r, g, b in 0 to 1) from low to high: blue, green,
    yellow, red."""
    stops = np.array([[0.15, 0.35, 0.85], [0.15, 0.70, 0.40],
                      [0.95, 0.80, 0.15], [0.85, 0.20, 0.15]])
    at = np.linspace(0.0, len(stops) - 1.0, int(count))
    return [tuple(float(np.interp(a, np.arange(len(stops)), stops[:, k]))
                  for k in range(3)) for a in at]


def banded_segments(points, value, bands, limits=None):
    """The segments of a path in ``bands`` groups of equal value range, for
    a draw call of one color each.

    :param points: the path, ``(n, 3)``
    :param value: the value of each point (``n``)
    :param limits: full color range before subsampling, if any
    :return: ``[ends]`` of length ``bands``: the segment ends of each band
        from the lowest value to the highest, ``(2 m, 3)``; a segment is
        in the band of the mean value of its two ends
    """
    points = np.asarray(points, dtype='float64')
    value = np.asarray(value, dtype='float64')
    mean = 0.5 * (value[1:] + value[:-1])
    lo, hi = limits if limits is not None else (value.min(), value.max())
    if hi - lo <= 0.0:
        band = np.zeros(len(mean), dtype='int64')
    else:
        band = np.minimum(((mean - lo) / (hi - lo) * bands).astype('int64'),
                          bands - 1)
    out = []
    for k in range(bands):
        at = np.nonzero(band == k)[0]
        ends = np.empty((2 * len(at), 3))
        ends[0::2] = points[at]
        ends[1::2] = points[at + 1]
        out.append(ends)
    return out


def curtain_segments(points, every):
    """Vertical lines from the ground (z = 0) to every ``every``-th point
    of a path: the height of the path at a glance.  Segment ends, ``(2 m,
    3)``."""
    top = np.asarray(points, dtype='float64')[::max(1, int(every))]
    ends = np.empty((2 * len(top), 3))
    ends[0::2] = top
    ends[0::2, 2] = 0.0
    ends[1::2] = top
    return ends


def window_points(track, window, exaggeration=1.0, interpolate=False):
    """The points of the part of a path from ``window[0]`` to
    ``window[1]`` (s), ``(m, 3)``; optionally include interpolated ends."""
    points = path_points(track, exaggeration)
    if window is None:
        return points[:0]
    time = np.asarray(track['time'], dtype='float64')
    inside = (time >= window[0]) & (time <= window[1])
    if not interpolate:
        return points[inside]
    times = np.union1d(time[inside], window)
    times = times[(times >= time[0]) & (times <= time[-1])]
    return np.column_stack([np.interp(times, time, coord)
                            for coord in points.T])


def place(track, time, exaggeration=1.0):
    """The point of a path at ``time`` (s) and the heading there.

    :return: ``(point, yaw)``: the point (3, m) and the direction driven
        (rad from +x, east, toward +y, north), or None for a time outside
        the path
    """
    stamps = np.asarray(track['time'], dtype='float64')
    if time is None or not stamps[0] <= time <= stamps[-1]:
        return None
    at = int(np.clip(np.searchsorted(stamps, time), 1, len(stamps) - 1))
    pair = slice(at - 1, at + 1)
    x, y = track['x'][pair], track['y'][pair]
    z = (0.0 if track.get('z') is None else
         np.interp(time, stamps[pair], track['z'][pair]) * exaggeration)
    point = np.array([np.interp(time, stamps[pair], x),
                      np.interp(time, stamps[pair], y), z], dtype='float64')
    step = (x[1] - x[0], y[1] - y[0])
    return point, float(np.arctan2(step[1], step[0]))


def ray_on_path(points, origin, direction):
    """The place of the path ``points`` (``(n, 3)``) that a camera at
    ``origin`` looks at along ``direction``: the point of that ray as far
    away as the path point nearest to the ray by angle.

    A plane of one height does not do: a map is seen from the side, and
    the heights of the path are drawn exaggerated.

    :return: the point (3, m), or None with all of the path behind the
        camera
    """
    points = np.asarray(points, dtype='float64')
    origin = np.asarray(origin, dtype='float64')
    direction = np.asarray(direction, dtype='float64')
    direction = direction / np.linalg.norm(direction)
    offset = points - origin
    along = offset @ direction
    ahead = along > 0.0
    if not ahead.any():
        return None
    aside = np.linalg.norm(offset - np.outer(along, direction), axis=1)
    angle = np.where(ahead, aside / np.where(ahead, along, 1.0), np.inf)
    return origin + along[np.argmin(angle)] * direction


def zoom_about(position, target, anchor, factor, nearest, farthest):
    """Move a camera toward ``anchor`` (``factor`` under 1) or away from
    it, so that ``anchor`` stays at its pixel.

    :param nearest, farthest: the limits (m) of the distance from the
        camera to ``anchor``
    :return: ``(position, target)`` of the camera after the move
    """
    position = np.asarray(position, dtype='float64')
    target = np.asarray(target, dtype='float64')
    anchor = np.asarray(anchor, dtype='float64')
    away = float(np.linalg.norm(position - anchor))
    if away <= 0.0:
        return position, target
    factor = float(np.clip(factor * away, nearest, farthest)) / away
    return (anchor + factor * (position - anchor),
            anchor + factor * (target - anchor))

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
