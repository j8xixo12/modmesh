"""Synthetic fixed-pair model persistence and identity regressions."""

from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tracklab import fixed, paired
from tracklab.tools import tune_settings
from tracklab.validation import THERMAL_LIMIT
from tracklab.vehicle import PERIOD, TIRE_OPTIONS, Setup, Suspension


class SyntheticTelemetry:
    def __init__(self, window):
        n = fixed.FRAMES + 1
        commands = window.commands()
        self.data = {
            "time_s": np.arange(n, dtype="float64") * PERIOD,
            "speed_m_s": np.full(n, window.speed_m_s, dtype="float64"),
            "engine_rpm": np.full(n, window.engine_rpm, dtype="float64"),
            "fz_n": np.ones((n, 4), dtype="float64"),
            "rpy_rad": np.zeros((n, 3), dtype="float64"),
            "travel_m": np.zeros((n, 4), dtype="float64"),
            "position_m": np.zeros((n, 3), dtype="float64"),
            "yaw_rate_rad_s": np.zeros(n, dtype="float64"),
            "steering_torque_nm": np.zeros(n, dtype="float64"),
        }
        for key in ("steer", "throttle", "brake", "gear", "clutch"):
            name = "steer_rad" if key == "steer" else key
            self.data[name] = np.array(
                [0, *(row[key] for row in commands)],
                dtype="int64" if key == "gear" else "float64")

    def arrays(self):
        return self.data

    def save(self, path):
        np.savez(path, **self.data)


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setattr(tune_settings.private_replay, "protect", lambda: None)
    window = fixed.demo()
    model = Setup(profile="cup", stations=3, dry_compound=True,
                  alternate=True, thermal=True, tire_c=38, ambient_c=19,
                  road_c=42, cold_kpa=230, effective_radius=True,
                  rim=True, exponent=4.2, load_gain_y=0.2)
    suspension = Suspension(front_spring=1.2, rear_damper=0.9, rear_bar=1.15)
    keys = ("state", "fz", "omega", "pressure", "abs_mode", "lifts",
            "landings", "travel", *THERMAL_LIMIT)
    series = {k: np.zeros((1, 4), dtype="float64") for k in keys}
    trace = SimpleNamespace(summary={"substeps": 3}, series=series)
    a = paired.Capture(window, paired.BASE, trace, SyntheticTelemetry(window),
                       model)
    b = paired.Capture(window, suspension, trace, SyntheticTelemetry(window),
                       model)
    folder = tmp_path / "pair"
    paired.save_pair(folder, a, b)
    return folder, window, model, suspension, a


def test_v2_round_trip_preserves_full_vehicle_and_suspension(saved):
    folder, window, model, suspension, _ = saved
    data = json.loads((folder / "pair.json").read_text())
    assert data["format"] == paired.FORMAT
    assert data["setup"] == asdict(window.setup(3, model=model))
    assert model.law == "alternate"
    assert tune_settings.restore(folder, (window,), with_model=True) == (
        0, suspension, 3, model)
    with pytest.raises(ValueError, match="vehicle model"):
        tune_settings.restore(folder, (window,))


def test_prethermal_v1_defaults_missing_tire_options(saved):
    folder, window, _, suspension, _ = saved
    path = folder / "pair.json"
    data = json.loads(path.read_text())
    del data["format"]
    data["setup"] = asdict(window.setup())
    for key in TIRE_OPTIONS:
        del data["setup"][key]
    path.write_text(json.dumps(data))
    assert tune_settings.restore(folder, (window,), with_model=True) == (
        0, suspension, 3, Setup())
    assert tune_settings.restore(folder, (window,)) == (0, suspension, 3)


@pytest.mark.parametrize("problem", [
    "format", "missing_setup", "partial_tire", "unknown_model", "bad_law",
    "bad_pressure", "missing_factor", "baseline", "verification",
    "missing_file", "changed_command", "duplicate_window",
])
def test_invalid_or_inconsistent_pair_is_rejected(saved, problem):
    folder, window, _, _, _ = saved
    path = folder / "pair.json"
    data = json.loads(path.read_text())
    windows = (window,)
    if problem == "format":
        data["format"] = "tracklab/fixed-pair/v99"
    elif problem == "missing_setup":
        del data["setup"]["bias"]
    elif problem == "partial_tire":
        del data["setup"]["thermal"]
    elif problem == "unknown_model":
        data["setup"]["profile"] = "unknown"
    elif problem == "bad_law":
        data["setup"]["magic_formula"] = True
    elif problem == "bad_pressure":
        data["setup"]["cold_kpa"] = 99
    elif problem == "missing_factor":
        del data["factors"]["B"]["front_spring"]
    elif problem == "baseline":
        data["factors"]["A"]["rear_bar"] = 1.1
    elif problem == "verification":
        data["verification"] = {"passed": True}
    elif problem == "missing_file":
        (folder / "B.npz").unlink()
    elif problem == "changed_command":
        telemetry = SyntheticTelemetry(window)
        telemetry.data["throttle"][10] += 0.1
        telemetry.save(folder / "B.npz")
    else:
        windows = (window, window)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        tune_settings.restore(folder, windows, with_model=True)


def test_wrong_model_baseline_rejected_before_replay(saved, monkeypatch):
    _, window, model, suspension, baseline = saved

    def unexpected(*args, **kwargs):
        pytest.fail("wrong baseline must not start a replay")

    monkeypatch.setattr(paired, "replay", unexpected)
    for other in (Setup(), replace(model, cold_kpa=240),
                  replace(model, thermal=False), model.with_law("dry")):
        with pytest.raises(ValueError, match="wrong baseline"):
            paired.pair(window, suspension, baseline=baseline, model=other)


def test_legacy_six_rate_save_restores(saved):
    folder, window, model, suspension, _ = saved
    path = folder / "pair.json"
    data = json.loads(path.read_text())
    for setting in data["factors"].values():
        for key in ("front_camber", "rear_camber", "caster", "front_toe",
                    "rear_toe"):
            del setting[key]
    path.write_text(json.dumps(data))
    assert tune_settings.restore(folder, (window,), with_model=True) == (
        0, suspension, 3, model)


def test_alignment_round_trip(saved):
    folder, window, model, _, _ = saved
    path = folder / "pair.json"
    data = json.loads(path.read_text())
    data["factors"]["B"].update(front_camber=-1.23, rear_toe=0.12)
    path.write_text(json.dumps(data))
    _, suspension, _, _ = tune_settings.restore(folder, (window,),
                                                with_model=True)
    assert suspension.front_camber == -1.23
    assert suspension.rear_toe == 0.12
    tune_settings.check_precision(suspension)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
