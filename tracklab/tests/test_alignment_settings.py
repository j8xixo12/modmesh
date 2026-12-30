"""Synthetic alignment CLI and precision regressions."""

from dataclasses import asdict

import pytest

from tracklab import paired
from tracklab.tools import tune, tune_settings
from tracklab.vehicle import ALIGNMENT_LIMITS, Suspension


@pytest.mark.parametrize("name", ALIGNMENT_LIMITS)
def test_alignment_cli_saves_delta(name, tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(tune.fixed, "demo", lambda: object())

    def pair(window, suspension, level, *, model):
        captured.update(asdict(suspension))
        return None, None

    monkeypatch.setattr(tune.paired, "pair", pair)
    monkeypatch.setattr(tune.paired, "save_pair", lambda *a, **kw: None)
    assert tune.main(["--" + name.replace("_", "-"), "-0.25",
                      "--save", str(tmp_path / "pair")]) == 0
    assert captured[name] == -0.25
    assert captured["rear_bar"] == 1.0


@pytest.mark.parametrize("name", ALIGNMENT_LIMITS)
def test_alignment_precision_and_bounds(name):
    tune_settings.check_precision(Suspension(**{name: -0.25}))
    with pytest.raises(ValueError, match="two decimals"):
        tune_settings.check_precision(Suspension(**{name: 0.123}))
    with pytest.raises(ValueError):
        Suspension(**{name: ALIGNMENT_LIMITS[name][1] + 0.01})


def test_study_settings_keep_six_rates():
    for setting in paired.SETTINGS.values():
        assert len(paired.rate_settings(setting)) == 6
        assert not (set(paired.rate_settings(setting)) & set(ALIGNMENT_LIMITS))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
