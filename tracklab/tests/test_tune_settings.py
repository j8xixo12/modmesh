"""Restoring a pair selects local commands and discards prior results."""

from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from tracklab import fixed, paired
from tracklab.tools import tune, tune_settings


@pytest.fixture
def saved(monkeypatch, tmp_path):
    monkeypatch.setattr(tune.private_replay, "protect", lambda: None)
    demo = fixed.demo()
    commands = demo.commands()
    fields = {"time_s": np.arange(fixed.FRAMES + 1, dtype="float64") * .003}
    for name, value in (("engine_rpm", demo.engine_rpm),
                        ("speed_m_s", demo.speed_m_s)):
        fields[name] = np.full(fixed.FRAMES + 1, value, dtype="float64")
    for key in ("throttle", "brake", "steer", "gear", "clutch"):
        fields["steer_rad" if key == "steer" else key] = np.array(
            [0, *(row[key] for row in commands)],
            dtype="int64" if key == "gear" else "float64")
    for name in ("A.npz", "B.npz"):
        np.savez(tmp_path / name, **fields)
    meta = dict(source="synthetic", setup=asdict(demo.setup(3)),
                factors=dict(A=asdict(paired.BASE),
                             B=asdict(paired.FRONT_SPRING)),
                verification=None)
    fixed.write_json(tmp_path / "pair.json", meta)
    return tmp_path, demo, fields, meta


@pytest.mark.parametrize(("n", "verify", "expected"), [
    (3, None, 3), (24, None, 24), (24, {"passed": False}, "verify"),
])
def test_matching_requires_a_unique_command_stream(saved, n, verify, expected):
    folder, demo, _, meta = saved
    meta.update(setup=asdict(demo.setup(n)), verification=verify)
    (folder / "pair.json").write_text(json.dumps(meta))
    different = replace(demo, controls=tuple(reversed(demo.controls)))
    windows = (different, replace(demo, gear=5), demo)
    assert tune_settings.restore(folder, windows) == (
        2, paired.FRONT_SPRING, expected)
    with pytest.raises(ValueError, match="one matching"):
        tune_settings.restore(folder, (*windows, demo))


def test_restore_preserves_large_changes_and_zero_rates(saved):
    folder, demo, _, meta = saved
    meta["factors"]["B"].update(front_spring=0.35, rear_spring=2.25,
                                front_damper=0, rear_bar=0)
    (folder / "pair.json").write_text(json.dumps(meta))
    _, rates, _ = tune_settings.restore(folder, (demo,))
    assert asdict(rates) == meta["factors"]["B"]


@pytest.mark.parametrize("factor", [1.e-18, 1.e308])
def test_viewer_rejects_unrepresentable_percentages(factor):
    with pytest.raises(ValueError):
        tune_settings.check_precision(paired.Suspension(front_spring=factor))


@pytest.mark.parametrize(("file", "key", "index"), [
    ("A", "steer_rad", -1), ("B", "gear", 1), ("A", "time_s", 5),
    ("B", "engine_rpm", 0), ("A", "speed_m_s", 0), ("B", "throttle", 3),
    ("A", "brake", 7), ("B", "clutch", 9),
])
def test_one_changed_input_prevents_restore(saved, file, key, index):
    folder, demo, fields, _ = saved
    fields[key][index] += 1
    np.savez(folder / f"{file}.npz", **fields)
    with pytest.raises(ValueError, match="one matching"):
        tune_settings.restore(folder, (demo,))


@pytest.mark.parametrize("problem", [
    "source", "baseline", "factor", "setup", "precision", "duplicate",
    "shape", "dtype", "object", "corrupt", "link", "range",
])
def test_malformed_settings_fail_closed(saved, problem):
    folder, demo, fields, meta = saved
    if problem == "source":
        meta["source"] = "private"
    elif problem == "baseline":
        meta["factors"]["A"]["rear_bar"] = 1.1
    elif problem == "factor":
        del meta["factors"]["B"]["rear_bar"]
    elif problem == "range":
        meta["factors"]["B"]["rear_bar"] = -0.01
    elif problem == "setup":
        meta["setup"]["lsd"] = False
    elif problem == "precision":
        with pytest.raises(ValueError, match="four decimals"):
            tune_settings.check_precision(paired.Suspension(front_bar=1.12345))
        return
    elif problem == "link":
        (folder / "B.npz").unlink()
        (folder / "B.npz").symlink_to(folder / "A.npz")
    elif problem == "corrupt":
        (folder / "A.npz").write_bytes(b"damaged")
    elif problem in ("shape", "dtype", "object"):
        a = fields["brake"]
        fields["brake"] = {"shape": a[:, None], "dtype": a.astype("int64"),
                           "object": a.astype("object")}[problem]
        np.savez(folder / "B.npz", **fields)
    blob = json.dumps(meta)
    if problem == "duplicate":
        blob = '{"source":"synthetic",' + blob[1:]
    (folder / "pair.json").write_text(blob)
    with pytest.raises(ValueError):
        tune_settings.restore(folder, (demo,))


@pytest.mark.parametrize("option", [
    ["--window", "1"], ["--rear-bar", "1.1"], ["--verify"], ["--reference"],
])
def test_saved_settings_cannot_be_silently_overridden(option):
    with pytest.raises(SystemExit) as info:
        tune.main(["--resume", "unread", *option])
    assert info.value.code == 2


def test_recompute_ignores_old_scores(saved):
    folder, _, _, meta = saved
    meta["B_minus_A"] = {"front_peak_travel_mm": 100.0}
    (folder / "pair.json").write_text(json.dumps(meta))
    dest = folder / "rerun"
    assert tune.main(["--resume", str(folder), "--save", str(dest)]) == 0
    result = json.loads((dest / "pair.json").read_text())
    assert result["factors"] == meta["factors"]
    assert result["B_minus_A"]["front_peak_travel_mm"] < -1.0


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
