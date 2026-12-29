"""Collect and validate publications from one 3 ms run."""

import gc
import math
import time
from copy import deepcopy
from numbers import Integral, Real

import numpy as np

from .clocks import _PERIOD_NS
from .validation import check_publication, require
from .vehicle import build


_RECEIPTS = dict(steer=0.0, throttle=0.0, brake=0.0, clutch=0.0, gear=0)


def _command_count(commands):
    try:
        count = len(commands)
    except TypeError as exc:
        raise ValueError("commands must be a sized sequence") from exc
    require(count > 0, "commands must not be empty")
    return count


def _validate_command(command, label):
    require(isinstance(command, dict), f"{label}: expected a command dict")
    require(command.keys() <= _RECEIPTS.keys() | {"frames", "capacity"},
            f"{label}: unknown command key")
    frames = command.get("frames", 1)
    require(isinstance(frames, Integral) and not isinstance(frames, bool)
            and frames == 1,
            f"{label}: command must advance exactly one frame")
    for key in command.keys() & _RECEIPTS.keys():
        value = command[key]
        if key == "gear":
            require(isinstance(value, Integral)
                    and not isinstance(value, bool),
                    f"{label}: gear must be an integer")
        else:
            _check_finite_number(value, f"{label}.{key}", allow_bool=False)
    capacity = command.get("capacity")
    if capacity is not None:
        require(isinstance(capacity, (list, tuple, np.ndarray))
                and (not isinstance(capacity, np.ndarray)
                     or capacity.ndim == 1)
                and len(capacity) == 4,
                f"{label}: expected four brake capacities")
        for value in capacity:
            _check_finite_number(value, f"{label}.capacity", allow_bool=False)


def _commands_match(actual, expected):
    if actual.keys() != expected.keys():
        return False
    for key, value in actual.items():
        other = expected[key]
        if isinstance(value, np.ndarray) or isinstance(other, np.ndarray):
            if (type(value) is not type(other)
                    or not np.array_equal(value, other)):
                return False
        elif value != other:
            return False
    return True


def buffer(count, rows=None):
    """Leave an unambiguous sentinel after a failed call's completed prefix."""
    if rows is None:
        rows = np.empty((count, 3), dtype="int64")
    require(isinstance(rows, np.ndarray) and rows.shape == (count, 3)
            and rows.dtype == np.int64, "invalid timing buffer")
    rows.fill(-1)
    return rows


def collect(setup, commands, *, paced, generate=None, full=False, rows=None):
    """Return int64 wall-start, wall-finish, CPU rows (ns) and step dicts.

    Wall times are relative to launch. With ``generate``, invoke it at each
    even zero-based index in service and reuse its command on the next frame.
    After timing, compare the issued commands to ``commands`` for every frame.
    Service includes generated-command checks and copying, publication
    conversion and, with ``full``, capturing coordinates as a tuple in each
    snapshot. It excludes release waits and post-run comparisons.
    ``commands`` must contain one command dict per frame, with at least one
    frame. An empty dict uses the runner's defaults.
    """
    count = _command_count(commands)
    require(generate is None or callable(generate),
            "generate must be callable")
    if generate is None:
        commands = tuple(commands)
        require(len(commands) == count, "unexpected command count")
        for frame, command in enumerate(commands, 1):
            _validate_command(command, f"frame {frame}")
    runner = build(setup)
    step = runner.step
    timings = buffer(count, rows)
    snapshots = [None] * count
    issued = [None] * count if generate is not None else None
    gc_enabled = gc.isenabled()
    try:
        gc.disable()
        launch = time.monotonic_ns()
        for index in range(count):
            if generate is None:
                command = commands[index]
            start = time.monotonic_ns()
            if paced:
                release = launch + index * _PERIOD_NS
                while start < release:
                    time.sleep((release - start) / 1_000_000_000)
                    start = time.monotonic_ns()
            cpu_start = time.thread_time_ns()
            if generate is not None and index % 2 == 0:
                command = generate(index)
                _validate_command(command, f"frame {index + 1}: generated")
                # The generator may reuse its dict or capacity buffer.
                command = deepcopy(command)
            if issued is not None:
                issued[index] = command
            snapshots[index] = step(**command)
            if full:
                require("coordinates" not in snapshots[index],
                        "publication already has coordinates")
                snapshots[index]["coordinates"] = tuple(
                    runner.coordinates(include_twist=True))
            cpu = time.thread_time_ns() - cpu_start
            finish = time.monotonic_ns()
            timings[index] = start - launch, finish - launch, cpu
    finally:
        if gc_enabled:
            gc.enable()
        else:
            gc.disable()
    if issued is not None:
        for frame, (actual, expected) in enumerate(
                zip(issued, commands, strict=True), 1):
            _validate_command(expected, f"frame {frame}: expected")
            require(_commands_match(actual, expected),
                    f"frame {frame}: generated command differs from expected")
    return timings, snapshots


def _check_finite_number(value, path, *, allow_bool):
    require(isinstance(value, Real)
            and (allow_bool or not isinstance(value, bool)),
            f"expected numeric {path}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    require(finite, f"nonfinite {path}")


def _check_finite(value, path):
    if isinstance(value, dict):
        for key, item in value.items():
            _check_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_finite(item, f"{path}[{index}]")
    else:
        _check_finite_number(value, path, allow_bool=True)


def check_receipts(snapshot, command, label):
    for key, default in _RECEIPTS.items():
        require(key in snapshot, f"{label}: missing {key} command receipt")
        require(snapshot[key] == command.get(key, default),
                f"{label}: unexpected {key} command receipt")
    capacity = command.get("capacity")
    if capacity is not None:
        require("brake_capacity" in snapshot,
                f"{label}: missing capacity command receipt")
        received = snapshot["brake_capacity"]
        require(isinstance(received, (list, tuple))
                and tuple(received) == tuple(capacity),
                f"{label}: unexpected capacity command receipt")


def check(setup, commands, snapshots, reference=None):
    """Validate clocks, health and receipts; compare whole dicts if supplied.

    The reference is an untimed sequence of step dicts without an initial
    snapshot, including coordinates when collected with ``full=True``.
    """
    count = _command_count(commands)
    require(len(snapshots) == count, "unexpected publication count")
    if reference is not None:
        require(len(reference) == count, "unexpected reference count")
    for frame, (command, snapshot) in enumerate(
            zip(commands, snapshots, strict=True), 1):
        label = f"frame {frame}"
        _validate_command(command, label)
        require(isinstance(snapshot, dict),
                f"{label}: expected publication dict")
        if "coordinates" in snapshot:
            require(isinstance(snapshot["coordinates"], tuple)
                    and bool(snapshot["coordinates"]),
                    f"{label}: expected a nonempty coordinates tuple")
        _check_finite(snapshot, label)
        check_receipts(snapshot, command, label)
        check_publication(snapshot, frame, setup)
        if reference is not None:
            require(snapshot == reference[frame - 1],
                    f"{label}: publication differs from reference")


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
