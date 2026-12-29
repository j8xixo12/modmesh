"""Exercise the tick collector without running a timing study."""

import copy
import gc
from types import SimpleNamespace

import numpy as np
import pytest

from tracklab import clocks, ticks
from tracklab.validation import HEALTH
from tracklab.vehicle import PERIOD, Setup, build


class Clock:
    def __init__(self):
        self.wall = 10_000_000_000
        self.cpu = 500_000
        self.waits = []

    def monotonic_ns(self):
        return self.wall

    def thread_time_ns(self):
        return self.cpu

    def sleep(self, seconds):
        duration = round(seconds * 1_000_000_000)
        assert duration > 0
        self.waits.append(duration)
        self.wall += min(duration, 1_000_000)


@pytest.mark.parametrize("paced", [False, True])
def test_collect_ticks(monkeypatch, paced):
    clock = Clock()
    monkeypatch.setattr(ticks, "time", clock)
    setup = Setup()
    commands = [{"steer": 0.1}, {"gear": 2}, {"brake": 0.2}]
    publications = [{"full": [1]}, {"full": [2]}, {"full": [3]}]
    durations = [4_000_000, 500_000, 200_000]
    issued = []
    gc_enabled = gc.isenabled()

    def step(**command):
        assert not gc.isenabled()
        index = len(issued)
        issued.append(command)
        clock.wall += durations[index]
        clock.cpu += durations[index] // 2
        return publications[index]

    def prepare(config):
        assert config is setup and gc.isenabled() == gc_enabled
        clock.wall += 8_000_000
        return SimpleNamespace(step=step)

    monkeypatch.setattr(ticks, "build", prepare)
    rows, snapshots = ticks.collect(setup, commands, paced=paced)
    third = 6_000_000 if paced else 4_500_000
    np.testing.assert_array_equal(rows, [
        [0, 4_000_000, 2_000_000],
        [4_000_000, 4_500_000, 250_000],
        [third, third + 200_000, 100_000],
    ])
    assert clocks._runs([rows], len(commands))[0] is rows
    assert clock.waits == ([1_500_000, 500_000] if paced else [])
    assert issued == commands
    assert all(a is b for a, b in zip(snapshots, publications, strict=True))
    assert gc.isenabled() == gc_enabled


@pytest.mark.parametrize("paced", [False, True])
def test_ticks_generates_only_in_even_frame_service(monkeypatch, paced):
    clock = Clock()
    launch = clock.wall
    monkeypatch.setattr(ticks, "time", clock)
    calls, issued = [], []
    command = {"capacity": [0.0] * 4}

    class Expected(list):
        def __iter__(self):
            assert len(issued) == len(self)
            return super().__iter__()

        def __getitem__(self, index):
            assert len(issued) == len(self)
            return super().__getitem__(index)

    commands = Expected({"capacity": [float(i // 2 * 2)] * 4}
                        for i in range(5))

    def generate(index):
        assert len(issued) == index
        if paced:
            assert clock.wall == launch + index * clocks._PERIOD_NS
        calls.append(index)
        clock.wall += 3_600_000 if index == 0 else 600_000
        clock.cpu += 300_000
        command["capacity"][:] = [float(index)] * 4
        return command

    def step(**kwargs):
        issued.append(copy.deepcopy(kwargs))
        clock.wall += 200_000
        clock.cpu += 100_000
        return {}

    monkeypatch.setattr(ticks, "build", lambda _: SimpleNamespace(step=step))
    rows, _ = ticks.collect(Setup(), commands, paced=paced, generate=generate)
    assert (rows[:, 1] - rows[:, 0]).tolist() == [
        3_800_000, 200_000, 800_000, 200_000, 800_000,
    ]
    assert rows[:, 2].tolist() == [400_000, 100_000, 400_000, 100_000, 400_000]
    assert calls == [0, 2, 4]
    assert issued == commands


@pytest.mark.parametrize("bad_frame", [1, 2])
def test_ticks_rejects_command_mismatch_after_timing(monkeypatch, bad_frame):
    clock = Clock()
    monkeypatch.setattr(ticks, "time", clock)
    commands = [{"steer": 0.25} for _ in range(3)]
    commands[bad_frame - 1]["steer"] = np.nextafter(0.25, 1.0)
    issued = []

    def step(**command):
        issued.append(command)
        clock.wall += 200_000
        return {}

    monkeypatch.setattr(ticks, "build", lambda _: SimpleNamespace(step=step))
    with pytest.raises(ValueError, match=f"frame {bad_frame}: generated"):
        ticks.collect(Setup(), commands, paced=False,
                      generate=lambda _: {"steer": 0.25})
    assert issued == [{"steer": 0.25}] * len(commands)


def test_ticks_full_coordinates_in_service(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(ticks, "time", clock)
    calls = []

    def step():
        calls.append("step")
        clock.wall += 200_000
        clock.cpu += 100_000
        return {}

    def coordinates(*, include_twist):
        assert include_twist
        calls.append("coordinates")
        clock.wall += 50_000
        clock.cpu += 25_000
        return [clock.wall]

    runner = SimpleNamespace(step=step, coordinates=coordinates)
    monkeypatch.setattr(ticks, "build", lambda _: runner)
    rows, snapshots = ticks.collect(Setup(), [{}] * 2, paced=False, full=True)
    assert calls == ["step", "coordinates"] * 2
    assert rows.tolist() == [[0, 250_000, 125_000],
                             [250_000, 500_000, 125_000]]
    assert snapshots == [{"coordinates": (10_000_250_000,)},
                         {"coordinates": (10_000_500_000,)}]

    existing = {"coordinates": (1,)}
    runner.step = lambda: existing
    with pytest.raises(ValueError, match="already has coordinates"):
        ticks.collect(Setup(), [{}], paced=False, full=True)
    assert existing == {"coordinates": (1,)}


@pytest.mark.parametrize("enabled", [False, True])
def test_ticks_restores_gc_on_step_failure(monkeypatch, enabled):
    monkeypatch.setattr(ticks, "time", Clock())

    def step():
        assert not gc.isenabled()
        raise RuntimeError("step failed")

    monkeypatch.setattr(ticks, "build", lambda _: SimpleNamespace(step=step))
    original = gc.isenabled()
    try:
        (gc.enable if enabled else gc.disable)()
        with pytest.raises(RuntimeError, match="step failed"):
            ticks.collect(Setup(), [{}], paced=False)
        assert gc.isenabled() == enabled
    finally:
        (gc.enable if original else gc.disable)()


@pytest.mark.parametrize(("command", "message"), [
    ({"frames": 2}, "exactly one frame"),
    ({"frames": True}, "exactly one frame"),
    ({"frames": 1.0}, "exactly one frame"),
    ({"gear": 1.0}, "gear must be an integer"),
    ({"steer": float("inf")}, "nonfinite.*steer"),
    ({"capacity": [0, 0, 0]}, "expected four brake capacities"),
    ({"capacity": [0, 0, 0, "0"]}, "expected numeric.*capacity"),
    (None, "expected a command dict"),
])
@pytest.mark.parametrize("generated", [False, True])
def test_ticks_rejects_invalid_command(monkeypatch, command, message,
                                       generated):
    def step(**kwargs):
        pytest.fail("an invalid command reached the runner")

    monkeypatch.setattr(ticks, "build", lambda _: SimpleNamespace(step=step))
    commands = [{}] if generated else [command]
    generate = (lambda _: command) if generated else None
    with pytest.raises(ValueError, match=message):
        ticks.collect(Setup(), commands, paced=False, generate=generate)


def test_ticks_rejects_empty_commands_and_noncallable_generator():
    with pytest.raises(ValueError, match="commands must not be empty"):
        ticks.collect(Setup(), [], paced=False)
    with pytest.raises(ValueError, match="generate must be callable"):
        ticks.collect(Setup(), [{}], paced=False, generate=1)


def publication(setup, frame):
    steps = frame * setup.substeps
    evaluations = 1 + 5 * steps
    health = dict.fromkeys(HEALTH, 0.0)
    health["balance"] = {"quaternion_error": health.pop("quaternion_error")}
    return dict(ticks=steps, controls=(frame + 1) // 2, brake_splits=0,
                relaxation_splits=0, max_relaxation_factor=0.0,
                slip_x=[0.0] * 4, slip_y=[0.0] * 4,
                evaluations=evaluations, time=frame * PERIOD, surface_splits=0,
                systems=evaluations, solves=2 * evaluations,
                tires=[dict(force=[3.0, 2.0, 1.0], fx=3, fy=2, fz=1,
                            active=1, capacity=4) for _ in range(4)],
                brake_capacity=[1, 2, 3, 4], brake_torque=[0] * 4,
                pressure=[0] * 4, **dict(ticks._RECEIPTS, throttle=0.2),
                **health)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("controls", 0, "publication clock"),
    ("slip_x", [0, 0, 1e20, 0], "unstable"),
    ("max_relaxation_factor", 0.751, "unresolved tire"),
    ("power_error", HEALTH["power_error"], "health limit"),
    ("balance", {"quaternion_error": -1e-8}, "health limit"),
    ("tires", [{"force": [float("nan")]}], r"nonfinite frame 1\.tires"),
    ("throttle", 0.3, "throttle command receipt"),
    ("gear", 1, "gear command receipt"),
    ("brake_capacity", [1, 2, 3, 5], "capacity command receipt"),
])
def test_ticks_check_rejects_bad_publication(field, value, message):
    setup = Setup()
    commands = [{"throttle": 0.2, "capacity": [1, 2, 3, 4]}]
    snapshot = publication(setup, 1)
    snapshot[field] = value
    with pytest.raises(ValueError, match=message):
        ticks.check(setup, commands, [snapshot])


def test_ticks_check_requires_exact_aligned_reference():
    setup = Setup()
    commands = [{"throttle": 0.2}] * 2
    snapshots = [publication(setup, n) for n in (1, 2)]
    reference = copy.deepcopy(snapshots)
    ticks.check(setup, commands, snapshots, reference)
    with pytest.raises(ValueError, match="publication count"):
        ticks.check(setup, commands, snapshots[:1])
    with pytest.raises(ValueError, match="reference count"):
        ticks.check(setup, commands, snapshots, reference[:1])
    reference[1]["tires"][0]["force"][1] = np.nextafter(2.0, 3.0)
    with pytest.raises(ValueError, match="frame 2: publication differs"):
        ticks.check(setup, commands, snapshots, reference)


@pytest.mark.parametrize("missing", [*ticks._RECEIPTS, "brake_capacity"])
@pytest.mark.parametrize("marker", ["coordinates", "bodies", None])
def test_ticks_check_requires_complete_receipts(missing, marker):
    setup = Setup()
    command = {"throttle": 0.2, "capacity": [1, 2, 3, 4]}
    snapshot = publication(setup, 1)
    snapshot.update(ticks._RECEIPTS, throttle=0.2, brake_capacity=[1, 2, 3, 4])
    if marker:
        snapshot[marker] = (0.0,) if marker == "coordinates" else 1
    del snapshot[missing]
    with pytest.raises(ValueError, match="missing .* command receipt"):
        ticks.check(setup, [command], [snapshot])


@pytest.mark.parametrize("full", [False, True])
def test_ticks_native_synthetic_probe(full):
    setup = Setup(substeps=2)
    commands = [{"gear": 1, "throttle": 0.1, "brake": 0.1, "clutch": 0.3},
                {"steer": 0.01, "capacity": (10.0, 10.0, 5.0, 5.0)}]
    commands = [command for command in commands for _ in range(2)]
    runner = build(setup)
    reference = []
    for command in commands:
        snapshot = runner.step(**command)
        if full:
            snapshot["coordinates"] = tuple(
                runner.coordinates(include_twist=True))
            assert len(snapshot["coordinates"]) == snapshot["bodies"] * 14 + 20
            assert snapshot["coordinates"][-1] == (
                snapshot["powertrain"]["twist"])
        reference.append(snapshot)

    def generate(index):
        return commands[index].copy()

    rows, snapshots = ticks.collect(setup, commands, paced=False, full=full,
                                    generate=generate if full else None)
    clocks._runs([rows], len(commands))
    ticks.check(setup, commands, snapshots, reference)
    if full:
        reference[-1]["coordinates"] = reference[-1]["coordinates"][:-1]
        with pytest.raises(ValueError, match="frame 4: publication differs"):
            ticks.check(setup, commands, snapshots, reference)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
