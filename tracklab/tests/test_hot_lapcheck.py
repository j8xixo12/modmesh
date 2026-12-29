"""Thermal lapcheck orchestration without running full laps."""

import json

import numpy as np
import pytest

from tracklab import __main__ as cli
from tracklab import lapcheck, validation
from tracklab.vehicle import LAWS


def _mock_laps(monkeypatch, failed_source=None, failed_run=None):
    seen = []

    def feedback(setup, *, on_command):
        assert (setup.scalar, setup.schur, setup.substeps, setup.stations,
                setup.effective_radius, setup.rim, setup.thermal) == (
                    True, True, 3, 3, True, True, True)
        on_command(dict(steer=0.1, throttle=0.2))
        if setup.law == failed_source:
            return dict(ok=False, error="incomplete")
        return dict(ok=True, summary=dict(steps=1))

    def run(setup, commands, *, full=False):
        seen.append((setup.law, setup.substeps, setup.scalar, setup.schur,
                     full, commands))
        if setup.law == failed_run and not setup.schur and setup.scalar:
            raise RuntimeError("solver stopped")
        n = len(commands) + 1
        series = {k: np.zeros(n) for k in validation.KEYS}
        series.update(position=np.zeros((n, 3)), velocity=np.zeros((n, 3)))
        series.update({k: np.ones((n, 4)) for k in validation.THERMAL_LIMIT})
        if full:
            series["state"] = np.zeros((n, 2))
        return validation.Trace(series, dict(
            frames=n - 1, substeps=setup.substeps, scalar=setup.scalar,
            health_failures=[]))

    monkeypatch.setattr(lapcheck, "_feedback", feedback)
    monkeypatch.setattr(validation, "run", run)
    return seen


def test_hot_success(monkeypatch):
    seen = _mock_laps(monkeypatch)
    result = lapcheck.thermal_study()
    assert result["passed"] and set(result["thermal_laws"]) == set(LAWS)
    assert len(seen) == 24
    assert all(x[-1] == [dict(steer=0.1, throttle=0.2)] for x in seen)
    for law in result["thermal_laws"].values():
        assert len(law["runs"]) == 6 and len(law["tests"]) == 12
        assert len(law["command_sha256"]) == 64
        assert law["command_frames"] == 1 and law["passed"]
        assert all(set(validation.THERMAL_LIMIT) <= set(c["errors"])
                   for c in law["tests"].values())


def test_hot_failures_are_isolated(monkeypatch):
    laws = list(LAWS)
    seen = _mock_laps(monkeypatch, laws[0], laws[1])
    result = lapcheck.thermal_study()
    assert not result["passed"]
    assert result["thermal_laws"][laws[0]]["blocked_by"] == ["scalar3"]
    assert all(item[0] != laws[0] for item in seen)
    failed = result["thermal_laws"][laws[1]]
    assert failed["runs"]["scalar3_dense"]["error"] == (
        "RuntimeError: solver stopped")
    assert failed["tests"]["scalar3_vs_scalar3_dense"]["blocked_by"] == [
        "scalar3_dense"]
    assert all(result["thermal_laws"][law]["passed"] for law in laws[2:])


def test_thermal_cli_writes_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(cli.study, "environment", lambda: {})
    monkeypatch.setattr(lapcheck, "thermal_study",
                        lambda jobs: dict(passed=False, thermal_laws={}))
    path = tmp_path / "report.json"
    assert cli.main(["lapcheck", "--thermal", "--jobs", "2",
                     "--output", str(path)]) == 1
    assert not json.loads(path.read_text())["passed"]


def test_thermal_incomplete_stream_blocks_only_its_law(monkeypatch):
    _mock_laps(monkeypatch)
    feedback = lapcheck._feedback
    first = next(iter(LAWS))

    def incomplete(setup, *, on_command):
        result = feedback(setup, on_command=on_command)
        if setup.law == first:
            result["summary"]["steps"] = 2
        return result

    monkeypatch.setattr(lapcheck, "_feedback", incomplete)
    result = lapcheck.thermal_study()
    assert result["thermal_laws"][first]["source"]["error"] == (
        "incomplete command stream")
    assert all(result["thermal_laws"][law]["passed"]
               for law in LAWS if law != first)


def test_cli_default_and_thermal_success(monkeypatch, capsys):
    monkeypatch.setattr(cli.study, "environment", lambda: {})
    monkeypatch.setattr(lapcheck, "study", lambda jobs: dict(default=jobs))
    monkeypatch.setattr(lapcheck, "thermal_study",
                        lambda jobs: dict(passed=True, thermal_laws={}))
    assert cli.main(["lapcheck"]) == 0
    assert json.loads(capsys.readouterr().out) == dict(
        environment={}, default=1)
    assert cli.main(["lapcheck", "--thermal"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"]


@pytest.mark.parametrize("jobs", [0, 17, True])
def test_thermal_rejects_invalid_jobs(jobs):
    with pytest.raises(ValueError):
        lapcheck.thermal_study(jobs)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
