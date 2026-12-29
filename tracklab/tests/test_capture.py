"""Exercise synthetic CLI telemetry and destination safety."""

import json

import numpy as np
import pytest

from tracklab import __main__ as cli
from tracklab.vehicle import PERIOD, Setup, build


def test_short_run_exports_all_publications(tmp_path, monkeypatch, capsys):
    commands = [dict(brake=0.2)] * 3
    monkeypatch.setattr(cli, "scenario",
                        lambda name: (Setup(speed=5.0), commands))
    path = tmp_path / "capture.npz"
    assert cli.main(["run", "turn", "--telemetry", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["result"]["frames"] == len(commands)
    with np.load(path, allow_pickle=False) as data:
        expected = np.arange(4, dtype="float64") * PERIOD
        np.testing.assert_allclose(data["time_s"], expected, atol=1e-10)
    contents = path.read_bytes()
    with pytest.raises(SystemExit):
        cli.main(["run", "turn", "--telemetry", str(path)])
    assert path.read_bytes() == contents


@pytest.mark.parametrize("action", ["run", "lap"])
def test_conflicting_destinations_rejected_before_run(
        action, tmp_path, monkeypatch):
    path = tmp_path / "output"
    monkeypatch.setattr(cli, "execute", lambda *a: pytest.fail("ran"))
    with pytest.raises(SystemExit):
        cli.main([action, "--output", str(path),
                  "--telemetry", str(tmp_path / "." / "output")])
    assert not path.exists()


@pytest.mark.parametrize("existing", ["output", "telemetry"])
def test_existing_destination_rejected_before_writes(
        existing, tmp_path, monkeypatch):
    output = tmp_path / "output.json"
    archive = tmp_path / "archive.npz"
    path = output if existing == "output" else archive
    path.write_text("preserve")
    monkeypatch.setattr(cli, "execute", lambda *a: pytest.fail("ran"))
    with pytest.raises(SystemExit):
        cli.main(["run", "--output", str(output),
                  "--telemetry", str(archive)])
    assert path.read_text() == "preserve"
    assert not (archive if existing == "output" else output).exists()


def test_lap_callback_and_failed_run_leave_no_archive(tmp_path, monkeypatch):
    path = tmp_path / "lap.npz"

    def fail_lap(setup, *, on_snapshot):
        assert on_snapshot is not None
        raise RuntimeError("rejected lap")

    monkeypatch.setattr(cli.circuit, "lap", fail_lap)
    with pytest.raises(RuntimeError, match="rejected lap"):
        cli.main(["lap", "--telemetry", str(path)])
    assert not path.exists()


def test_lap_exports_initial_and_final_samples(tmp_path, monkeypatch, capsys):
    path = tmp_path / "lap.npz"

    def short_lap(setup, *, on_snapshot):
        car = build(setup)
        on_snapshot(car.snapshot())
        on_snapshot(car.step())
        return {"steps": 1}

    monkeypatch.setattr(cli.circuit, "lap", short_lap)
    assert cli.main(["lap", "--stations", "1", "--telemetry", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["steps"] == 1
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_allclose(data["time_s"], [0, PERIOD], atol=1e-10)


def test_legacy_json_is_unchanged_without_capture(monkeypatch, capsys):
    monkeypatch.setattr(cli, "scenario",
                        lambda name: (Setup(speed=5.0), [dict()] * 2))
    assert cli.main(["run", "turn"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert set(result) == {"configuration", "case", "result"}
    assert result["result"]["frames"] == 2


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
