"""Independent checks for the synthetic driver and geometric lap timer."""

import json

import pytest

from tracklab import circuit


def _snapshot(position, time=0.0, yaw=0.0, speed=9.0, gear=1):
    return dict(
        position=(*position, 0.48), time=time, rpy=(0.0, 0.0, yaw),
        speed=speed, gear=gear, rod_error=1e-9, driver_error=1e-12,
        drive_torque=(0.0, 0.0, 20.0, 20.0), brake_torque=(0.0,) * 4,
        centers=[(*position, 0.3)] * 4,
        tires=[dict(active=1, material=0) for _ in range(4)],
    )


def test_command_steers_and_uses_both_pedals():
    straight = circuit.command(_snapshot((12, 0)))
    assert straight["steer"] == pytest.approx(0.0)
    assert straight["throttle"] > 0
    assert straight["brake"] == 0
    assert straight["gear"] == 1
    assert circuit.command(_snapshot((12, 1)))["steer"] < 0

    turn_in = circuit.command(_snapshot((79, 0), speed=14))
    assert turn_in["steer"] > 0
    assert turn_in["throttle"] == 0
    assert turn_in["brake"] > 0
    assert turn_in["gear"] == 2
    assert circuit.command(_snapshot((12, 0), speed=12, gear=2))["gear"] == 2
    assert circuit.command(_snapshot((12, 0), speed=12, gear=1))["gear"] == 1


def test_timer_requires_forward_in_corridor_ordered_crossings():
    timer = circuit._LapTimer()

    def crossing(before, after, time=0):
        return timer.observe(_snapshot(before, time),
                             _snapshot(after, time + 3))

    assert crossing((1, 0), (-2, 0)) is None  # Reverse.
    assert crossing((-2, 6), (1, 6)) is None  # Outside the gate.
    assert timer.start_time is None
    assert crossing((-2, 0), (1, 0)) is None
    assert timer.start_time == pytest.approx(2)
    assert crossing((-1, 0), (2, 0)) is None  # Start-line recross.
    assert crossing((41, 64), (39, 64)) is None  # Missed right bend.
    assert crossing((111, 31), (112, 34)) is None
    assert crossing((41, 64), (39, 64)) is None
    assert crossing((-32, 33), (-32, 31)) is None
    assert crossing((-1, 0), (2, 0), 12) == pytest.approx(13)


class _Runner:
    def __init__(self, initial, samples):
        self.state = initial
        self.samples = iter(samples)

    def snapshot(self):
        return self.state

    def step(self, **controls):
        assert controls == circuit.command(self.state)
        self.state = next(self.samples)
        return self.state


def test_lap_reports_the_scripted_finish(monkeypatch):
    points = [(1, 0), (112, 31), (112, 33), (41, 64), (39, 64),
              (-32, 33), (-32, 31), (-1, 0), (2, 0)]
    samples = [_snapshot(point, step * circuit.PERIOD)
               for step, point in enumerate(points, 1)]
    samples[0]["tires"][0]["material"] = 1
    runner = _Runner(_snapshot((-2, 0)), samples)
    monkeypatch.setattr(circuit, "build", lambda setup: runner)
    result = circuit.lap()
    assert result["steps"] == len(samples)
    assert result["lap_time_s"] == pytest.approx((8 - 1 / 3) * circuit.PERIOD)
    assert result["max_rod_error"] == 1e-9
    assert result["kerb_samples"] == [1, 0, 0, 0]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("wheel_off_road", [False, True])
def test_lap_failures(monkeypatch, wheel_off_road):
    sample = _snapshot((-1, 0), circuit.PERIOD)
    if wheel_off_road:
        sample["centers"][1] = (-1, -4.1, 0.3)
    runner = _Runner(_snapshot((-2, 0)), [sample])
    monkeypatch.setattr(circuit, "build", lambda setup: runner)
    message = "left road" if wheel_off_road else "incomplete circuit lap"
    with pytest.raises(RuntimeError, match=message):
        circuit.lap(max_time=circuit.PERIOD)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
