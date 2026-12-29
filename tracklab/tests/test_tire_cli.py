"""Exercise research tire options through the synthetic CLI."""

import json

import pytest

from tracklab import __main__ as cli, paired
from tracklab.tools import tune
from tracklab.vehicle import Setup


@pytest.mark.parametrize("action", ["run", "lap"])
@pytest.mark.parametrize("law", ["brush", "mf", "dry", "alternate"])
def test_model_options_reach_run_and_lap(action, law, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli, "scenario", lambda _: (Setup(), []))
    monkeypatch.setattr(cli.study, "summarize",
                        lambda case, cfg, commands, **kw: seen.append(cfg))
    monkeypatch.setattr(cli.circuit, "lap",
                        lambda cfg, **kw: seen.append(cfg))
    assert cli.main([action, "--law", law, "--thermal", "--tire-c", "30",
                     "--ambient-c", "20", "--road-c", "40",
                     "--cold-kpa", "220", "--effective-radius", "--rim"]) == 0
    cfg = seen[0]
    assert cfg.law == law and cfg.thermal and cfg.rim and cfg.effective_radius
    assert (cfg.tire_c, cfg.ambient_c, cfg.road_c, cfg.cold_kpa) == (
        30, 20, 40, 220)
    assert json.loads(capsys.readouterr().out)["configuration"]["thermal"]


@pytest.mark.parametrize("action", ["run", "lap", "tune"])
@pytest.mark.parametrize("options", [
    ["--law", "dry", "--mf"], ["--tire-c", "nan"],
    ["--road-c", "121"], ["--cold-kpa", "99"],
])
def test_invalid_options_do_not_create_results(action, options, tmp_path):
    target = tmp_path / "result"
    destination = "--save" if action == "tune" else "--output"
    with pytest.raises(SystemExit) as error:
        cli.main([action, *options, destination, str(target)])
    assert error.value.code == 2
    assert not target.exists()


@pytest.mark.parametrize("option", [
    ["--law", "brush"], ["--mf"], ["--thermal"], ["--tire-c", "25"],
    ["--ambient-c", "25"], ["--road-c", "35"], ["--cold-kpa", "200"],
    ["--effective-radius"], ["--rim"], ["--stations", "1"],
    ["--profile", "hybrid"],
])
def test_resume_rejects_explicit_model_options(option, tmp_path):
    with pytest.raises(SystemExit) as error:
        tune.main(["--resume", str(tmp_path / "missing"), *option])
    assert error.value.code == 2


def test_tune_passes_model_to_pair(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(paired, "pair",
                        lambda window, suspension, level, model:
                        seen.append(model) or (None, None))
    monkeypatch.setattr(paired, "save_pair", lambda *args, **kwargs: None)
    assert tune.main(["--save", str(tmp_path / "result"), "--law", "dry",
                      "--stations", "3", "--profile", "cup", "--thermal"]
                     ) == 0
    assert seen[0].law == "dry" and seen[0].thermal
    assert (seen[0].stations, seen[0].profile) == (3, "cup")


def test_alias_and_resume_model(monkeypatch, tmp_path):
    seen = []
    model = Setup().with_law("mf")
    monkeypatch.setattr(tune.tune_settings, "restore",
                        lambda path, windows, with_model:
                        (0, paired.REAR_BAR, 3, model))
    monkeypatch.setattr(paired, "pair",
                        lambda window, suspension, level, model:
                        seen.append(model) or (None, None))
    monkeypatch.setattr(paired, "save_pair", lambda *args, **kwargs: None)
    assert tune.main(["--save", str(tmp_path / "a"), "--mf"]) == 0
    assert tune.main(["--save", str(tmp_path / "b"), "--resume",
                      str(tmp_path / "saved")]) == 0
    assert seen == [model, model]


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
