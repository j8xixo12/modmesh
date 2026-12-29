"""Short scripted laps and aligned traces, with no native simulation."""

import json

import numpy as np
import pytest

from tracklab import circuit, lapcheck, validation

_POINTS = [(-2, 0), (1, 0), (112, 31), (112, 33), (41, 64), (39, 64),
           (-32, 33), (-32, 31), (-1, 0), (2, 0)]


def _config(setup):
    assert (setup.road, setup.stations, setup.speed, setup.rpm) == (
        "circuit", 9, 9.0, 4100.0)
    return setup.substeps, setup.scalar, setup.schur


def _trace(setup, commands, full):
    n = len(commands) + 1
    series = {k: np.zeros(n, dtype="float64") for k in validation.KEYS}
    series.update(position=np.zeros((n, 3), dtype="float64"),
                  velocity=np.zeros((n, 3), dtype="float64"))
    if full:
        series["state"] = np.zeros((n, 2), dtype="float64")
    summary = dict(frames=n - 1, substeps=setup.substeps, scalar=setup.scalar,
                   health_failures=[])
    return validation.Trace(series, summary)


@pytest.fixture
def feedback(monkeypatch):
    histories = {}

    class Runner:
        def __init__(self, applied, tag):
            self.applied = applied
            self.tag = tag

        def snapshot(self):
            frame = len(self.applied)
            position = (*_POINTS[frame], 0.48)
            return dict(
                frame=frame, tag=self.tag, position=position,
                time=frame * circuit.PERIOD, rpy=(0.0,) * 3, speed=9.0,
                gear=1, rod_error=0.0, driver_error=0.0,
                drive_torque=(0.0,) * 4, brake_torque=(0.0,) * 4,
                centers=[position] * 4,
                tires=[dict(active=9, material=0)] * 4,
            )

        def step(self, **controls):
            assert controls == dict(steer=0.01 * len(self.applied),
                                    throttle=0.1 * self.tag)
            self.applied.append(controls)
            return self.snapshot()

    def build(setup):
        config = _config(setup)
        assert config not in histories
        histories[config] = []
        return Runner(histories[config], len(histories))

    def command(before):
        return dict(steer=0.01 * before["frame"], throttle=0.1 * before["tag"])

    monkeypatch.setattr(circuit, "build", build)
    monkeypatch.setattr(circuit, "command", command)

    def check(snapshot, frame, setup):
        assert snapshot["frame"] == frame
        assert _config(setup) in histories

    monkeypatch.setattr(validation, "check_publication", check)
    return histories


def test_lapcheck_replays_only_source_commands(monkeypatch, feedback):
    replays = {}

    def run(setup, commands, *, full=False):
        config = _config(setup)
        assert config not in replays
        replays[config] = list(commands), full
        return _trace(setup, commands, full)

    monkeypatch.setattr(validation, "run", run)
    result = lapcheck.study()
    fixed = result["fixed_commands"]
    assert fixed["ok"]
    assert fixed["command_source"] == "explicit3"
    assert fixed["command_frames"] == len(_POINTS) - 1
    source = feedback[(3, False, True)]
    assert len(source) == len(_POINTS) - 1
    assert all(commands == source for commands, _ in replays.values())
    candidates = {(n, scalar, True) for n in (2, 3)
                  for scalar in (False, True)}
    dense = {(n, scalar, False) for n, scalar, _ in candidates}
    references = {(12, False, False), (24, False, False)}
    assert set(replays) == candidates | dense | references
    assert all(full == (config not in references)
               for config, (_, full) in replays.items())
    assert set(feedback) == candidates | references
    assert len({run[0]["throttle"] for run in feedback.values()}) == 6
    assert set(fixed["candidates"]) == {
        "explicit2", "explicit3", "scalar2", "scalar3"}
    assert all(lap["ok"] and lap["summary"]["steps"] == len(source)
               for lap in result["closed_loop"].values())
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_lapcheck_reports_comparison_and_run_failures(monkeypatch, feedback):
    def run(setup, commands, *, full=False):
        config = _config(setup)
        if config == (3, True, False):
            raise RuntimeError("solver stopped")
        trace = _trace(setup, commands, full)
        if config == (2, True, True):
            for key in ("abs_mode", "lifts", "landings"):
                trace.series[key][-1] = 1
            trace.summary["health_failures"].append("driver_error")
        if config == (2, False, True):
            trace.series["state"][-1, 0] = 1
        return trace

    monkeypatch.setattr(validation, "run", run)
    result = lapcheck.study()
    fixed = result["fixed_commands"]
    assert not fixed["ok"]
    assert fixed["refinement"]["ok"]
    checks = fixed["candidates"]
    assert checks["explicit2"]["same_solver_input"]["failures"] == ["state"]
    assert checks["scalar2"]["same_solver_input"]["failures"] == [
        "abs_mode", "lifts", "landings", "test:driver_error"]
    assert checks["scalar3"]["same_solver_input"]["blocked_by"] == [
        "scalar3_dense"]
    assert fixed["runs"]["scalar3_dense"]["error"] == (
        "RuntimeError: solver stopped")
    assert checks["explicit3"]["admitted"]
    assert all(lap["ok"] for lap in result["closed_loop"].values())


def test_lapcheck_incomplete_source_blocks_only_replay(monkeypatch, feedback):
    build = circuit.build

    def failing_build(setup):
        if _config(setup) == (24, False, False):
            raise RuntimeError("left road")
        runner = build(setup)
        if _config(setup) == (3, False, True):
            step = runner.step

            def off_road(**controls):
                snapshot = step(**controls)
                snapshot["centers"][0] = (1, -6, 0.48)
                return snapshot

            runner.step = off_road
        return runner

    def no_replay(*args, **kwargs):
        pytest.fail("attempted fixed replay without a completed source lap")

    monkeypatch.setattr(circuit, "build", failing_build)
    monkeypatch.setattr(validation, "run", no_replay)
    result = lapcheck.study()
    fixed = result["fixed_commands"]
    assert not fixed["ok"]
    assert fixed["blocked_by"] == ["explicit3"]
    assert fixed["command_frames"] == 1
    assert fixed["runs"] == {}
    closed_loop = result["closed_loop"]
    assert len(feedback) == 5
    assert len(closed_loop) == 6
    assert closed_loop["explicit3"]["error"].startswith(
        "RuntimeError: left road at ")
    assert closed_loop["dense24"]["error"] == "RuntimeError: left road"
    assert closed_loop["dense12"]["ok"]


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
