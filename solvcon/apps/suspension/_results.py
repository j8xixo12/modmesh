# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The last replay of each vehicle, its changed inputs, and two retained
replays for a controlled setup comparison.

A result is never dropped because an input changed.  It stays to look at
and is marked stale, with the changes that made it so; a new run of the
analysis replaces it.  A change back to the value the result was computed
with takes the mark away again.
"""

from __future__ import annotations

import copy
import math
import numbers

import numpy as np

from . import _channels, _session

__all__ = [
    'ResultStore',
]


def _check_series(data, keys):
    time = np.asarray(data.get('time'), dtype='float64')
    for key in keys:
        samples = np.asarray(data.get(key), dtype='float64')
        if samples.ndim != 1 or samples.shape != time.shape \
                or samples.size < 2 or not np.isfinite(samples).all():
            raise ValueError(f"missing or invalid {key} samples")
    if (time[1:] <= time[:-1]).any():
        raise ValueError("replay times must increase")
    return time


def _check_replay(out, inputs):
    if not isinstance(out.get('path'), str) or not out['path']:
        raise ValueError("missing replay path")
    raw = out.get('replay_input')
    if not isinstance(raw, dict) or not {'time', 'ax', 'ay'} <= raw.keys():
        raise ValueError("missing replay input")
    for name, data in (('start', out), ('speed', raw)):
        number = data.get(name)
        if not isinstance(number, numbers.Real) or not math.isfinite(number):
            raise ValueError(f"missing or invalid replay {name}")
    if 'yaw_stiffness' in out:
        stiffness = out['yaw_stiffness']
        if not isinstance(stiffness, numbers.Real) \
                or not math.isfinite(stiffness) or stiffness <= 0.:
            raise ValueError("invalid replay yaw_stiffness")
        if inputs.get('yaw_stiffness', stiffness) != stiffness:
            raise ValueError("replay yaw_stiffness differs from inputs")
    keys = ('time', 'ax', 'ay')
    if 'yaw_moment' in out:
        keys += ('yaw_moment',)
    time = _check_series(out, keys)
    raw_time = _check_series(raw, raw.keys() - {'speed'})
    count = out.get('expected_records')
    if 'expected_records' in out and (
            not isinstance(count, numbers.Integral) or count != time.size):
        raise ValueError("replay output coverage has an invalid record count")
    step = time[1] - time[0]
    tolerance = max(1e-12, step * 1e-7)
    expected = np.arange(time.size, dtype='float64') * step
    if not np.allclose(time, expected, rtol=0., atol=tolerance):
        raise ValueError("replay times must follow a regular elapsed clock")
    # Without a solver count, a tail within roundoff of a full step could
    # be a missing final record.
    limit = time[-1] + step
    if count is None:
        limit -= tolerance
    if abs(raw_time[0]) > tolerance \
            or not time[-1] - tolerance <= raw_time[-1] < limit:
        raise ValueError("replay output coverage is incomplete")
    try:
        channels = _channels.replay_channels(out)
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid model response: {exc}") from exc
    for key, channel in channels.items():
        if channel.logged:
            continue
        if channel.values.shape != channel.time.shape \
                or not np.isfinite(channel.values).all():
            raise ValueError(f"invalid model response: {key}")


def _log_changed(out):
    return 'revision' in out and (
        out['revision'] is None
        or _session.log_revision(out.get('path')) != out['revision'])


def _check_pair(a, b):
    left, right = a['out'], b['out']
    missing = object()
    if left.get('revision', missing) != right.get('revision', missing):
        raise ValueError("log revision differs")
    for key in ('path', 'start', 'time', 'ax', 'ay', 'yaw_stiffness'):
        if not np.array_equal(left.get(key, missing), right.get(key, missing)):
            raise ValueError(f"replay {key} differs")
    if _log_changed(left):
        raise ValueError("saved log changed or missing on disk; reopen the "
                         "log and repeat both replays")
    for key in ('window', 'sources', 'gyro_axes', 'gyro_signs',
                'yaw_stiffness'):
        if a['inputs'].get(key, missing) != b['inputs'].get(key, missing):
            raise ValueError(f"replay {key} differs")
    raw_a, raw_b = left['replay_input'], right['replay_input']
    if raw_a.keys() != raw_b.keys():
        raise ValueError("different driving channels")
    for key in raw_a:
        if not np.array_equal(raw_a[key], raw_b[key]):
            raise ValueError(f"driving input {key} differs")


class ResultStore(object):
    """The latest result and saved A/B snapshots per vehicle stem."""

    def __init__(self):
        self._results = {}
        #: ``{stem: {key: (label, old, new)}}``: the inputs that differ
        #: from the ones the result was computed with.
        self._changes = {}
        self._originals = {}
        self._pin_errors = {}
        self._pins = {}

    def put(self, stem, out, inputs=None):
        """Keep ``out`` as the result of ``stem``; the result it replaces
        and its changes go."""
        self._results[stem] = out
        self._changes[stem] = {}
        self._originals.pop(stem, None)
        self._pin_errors.pop(stem, None)
        if isinstance(out, dict) and out.get('completed') \
                and not out.get('stop_reason') and not out.get('clipped'):
            if inputs is None:
                inputs = out.get('inputs')
            if isinstance(inputs, dict):
                self._originals[stem] = copy.deepcopy(
                    {'out': out, 'inputs': inputs})
                try:
                    if 'inputs' in out and out['inputs'] != inputs:
                        raise ValueError("replay inputs differ from "
                                         "embedded inputs")
                    _check_replay(**self._originals[stem])
                except (TypeError, ValueError) as exc:
                    self._pin_errors[stem] = str(exc)

    def get(self, stem):
        """The result of ``stem``, or None."""
        return self._results.get(stem)

    def can_pin(self, stem):
        """Only the latest complete run on the current inputs can be kept."""
        return stem in self._originals and stem not in self._pin_errors \
            and not self.stale(stem)

    def begin_replay(self, stem):
        """Keep plots and slots but block pinning until a new run succeeds."""
        self._originals.pop(stem, None)
        self._pin_errors.pop(stem, None)

    @staticmethod
    def _slot(slot):
        if slot not in ('A', 'B'):
            raise ValueError("slot must be 'A' or 'B'")

    def pin(self, stem, slot):
        """Pin the original successful run and its inputs in a slot."""
        self._slot(slot)
        if not self.can_pin(stem):
            if stem in self._pin_errors and not self.stale(stem):
                raise ValueError(self._pin_errors[stem])
            reason = self.describe(stem)
            raise ValueError("run a complete replay with the current setup"
                             + (f": {reason}" if reason else ""))
        self._pins[stem, slot] = self._originals[stem]

    def snapshot(self, stem, slot) -> dict | None:
        """Return an independent copy of a pinned run, or None."""
        self._slot(slot)
        return copy.deepcopy(self._pins.get((stem, slot)))

    def summary(self, stem, slot) -> dict | None:
        """The settings, actual window and warnings, without 3D frames."""
        self._slot(slot)
        snap = self._pins.get((stem, slot))
        if snap is None:
            return None
        out = snap['out']
        return copy.deepcopy({
            'inputs': snap['inputs'], 'path': out['path'],
            'start': out['start'], 'duration': float(out['time'][-1]),
            'lift_time': out.get('lift_time'), 'notes': out.get('notes', []),
            'grip_warning': out.get('grip_warning'),
            'unsteered': out.get('unsteered'),
            'speed': out.get('speed'), 'steer_ratio': out.get('steer_ratio'),
        })

    def _pair(self, stem):
        a, b = (self._pins.get((stem, slot)) for slot in ('A', 'B'))
        if a is None or b is None:
            raise ValueError("keep both A and B before comparing")
        _check_pair(a, b)
        return a, b

    def pair(self, stem):
        """Return independent snapshots after verifying the driving input."""
        return tuple(copy.deepcopy(snap) for snap in self._pair(stem))

    def responses(self, stem):
        """Model channels of a matched pair in display units, keyed by name.

        Each value holds A, B and the pointwise B minus A as Channels.
        """
        a, b = (_channels.replay_channels(snap['out'])
                for snap in self._pair(stem))
        result = {}
        for key, first in a.items():
            if first.group in ('Input', 'Steering') or first.logged \
                    or key not in b:
                continue
            first = first._replace(time=first.time.copy())
            second = b[key]._replace(time=b[key].time.copy())
            diff = first._replace(values=second.values - first.values)
            result[key] = first, second, diff
        if not result:
            raise ValueError("no common model responses")
        return result

    def change(self, stem, key, label, old, new):
        """Note that the input ``key`` of ``stem`` changed from ``old`` to
        ``new``.  The first ``old`` of a key is the value the result was
        computed with; a change back to it removes the note.  A vehicle
        without a result takes no note.

        :param label: the name of the input in words
        """
        changes = self._changes.get(stem)
        if changes is None:
            return
        first = changes[key][1] if key in changes else old
        if first == new:
            changes.pop(key, None)
        else:
            changes[key] = (label, first, new)

    def compare(self, stem, before, now):
        """Note every input that differs between two states of the inputs
        (``{key: (label, value)}``)."""
        for key in sorted(set(before) | set(now)):
            label = (now.get(key) or before[key])[0]
            old = before[key][1] if key in before else "none"
            new = now[key][1] if key in now else "none"
            if old != new:
                self.change(stem, key, label, old, new)

    def _changes_for(self, stem):
        """Include edits on disk even when no widget reported a change."""
        changes = self._changes.get(stem, {})
        saved = self._originals.get(stem)
        out = saved['out'] if saved else self.get(stem)
        if isinstance(out, dict) and _log_changed(out):
            return dict(changes, log_revision=(
                "log file", "as replayed", "changed or missing on disk"))
        return changes

    def stale(self, stem):
        """Whether the result of ``stem`` was computed with other inputs
        than the ones set now."""
        return bool(self._changes_for(stem))

    def describe(self, stem):
        """The changes since the result in words (empty: none)."""
        return "; ".join(f"{label} {old} -> {new}" for label, old, new
                         in self._changes_for(stem).values())

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
