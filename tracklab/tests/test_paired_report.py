"""Ensure complete numerical checks and equal weighting of repeated laps."""

import copy
import json

import numpy as np
import pytest

from tracklab import fixed, paired, recording, validation
from tracklab.tools import paired_report as report, paired_study as study


def test_saved_record_reconstructs_every_comparison_field(tmp_path):
    w = fixed.demo()
    capture = paired.replay(w)
    folder = tmp_path / "case"
    receipt = study._save(folder, capture)
    arrays, initial, trace = report._run(folder, receipt, w, 3)
    assert (initial == capture.trace.series["state"][0]).all()
    for name in validation.KEYS:
        assert (trace.series[name] == capture.trace.series[name]).all()
    assert paired.measures(arrays) == paired.measures(
        capture.telemetry.arrays())
    with pytest.raises(ValueError, match="configuration"):
        report._run(folder, receipt, w, 12)
    summary = folder / "summary.json"
    data = json.loads(summary.read_text())
    data["abs_dumps"] += 1
    summary.write_text(json.dumps(data))
    receipt[summary.name] = recording.checksum(summary)
    with pytest.raises(ValueError, match="brake state"):
        report._run(folder, receipt, w, 3)
    with np.load(folder / "audit.npz", allow_pickle=False) as z:
        audit = dict(z)
    audit["abs_mode"] = audit["abs_mode"][:, 0]
    np.savez(folder / "audit.npz", **audit)
    receipt["audit.npz"] = recording.checksum(folder / "audit.npz")
    with pytest.raises(ValueError, match="audit state"):
        report._run(folder, receipt, w, 3)
    (folder / "audit.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="altered"):
        report._run(folder, receipt, w, 3)


def test_pedal_masks_exclude_launch_overlap_and_inactive_frames():
    n = fixed.FRAMES + 1
    a = dict(brake=np.zeros(n, dtype="float64"),
             throttle=np.zeros(n, dtype="float64"),
             fz_n=np.zeros((n, 4), dtype="float64"),
             rpy_rad=np.zeros((n, 3), dtype="float64"),
             yaw_rate_rad_s=np.zeros(n, dtype="float64"))
    a["brake"][165:171] = 0.51
    a["throttle"][169:173] = 0.17
    a["brake"][171:173] = 0.05
    a["fz_n"][:, 3] = 1000
    a["fz_n"][167:169, 3] = 40
    a["fz_n"][171:173, 3] = 60
    b = dict(a, fz_n=a["fz_n"] * 2)
    phases = report._pedals({"base": a, "rear_bar": b})
    for phase, value in (("brake", 40), ("gas", 60)):
        assert phases[phase]["count"] == 2
        scores = phases[phase]["values"]
        assert scores["base"]["rear_load_rms_n"] == value
        assert scores["rear_bar"]["rear_load_rms_n"] == 2 * value
    a["throttle"][:] = 0.05
    with pytest.raises(ValueError, match="empty scoring"):
        report._pedals({"base": a})


def _rows():
    good = dict(ok=True, failures=[], errors={"force_n": 0},
                discrete_differences={})
    methods = study.LEVELS
    rows = []
    for i in range(22):
        group = min(i + 1, 5)
        results = {n: {
            k: {"rear_load_rms_n": 1000 + (0 if k == "base" else 10 * group)}
            for k in paired.SETTINGS} for n in methods}
        checks = {p: {k: copy.deepcopy(good) for k in paired.SETTINGS}
                  for p in report._pairs(methods)}
        switches = {n: {k: {"lifts": 0} for k in paired.SETTINGS}
                    for n in methods}
        sep = {n: {k: {"end_separation_m": 0.04} for k in paired.SETTINGS}
               for n in methods}
        rows.append(dict(group=group, results=results, separation=sep,
                         switches=switches, checks=checks))
    return rows


def test_unequal_event_counts_do_not_upweight_one_lap():
    rows = _rows()
    result = report.aggregate(rows, study.LEVELS)
    effect = result["effects"]["24"]["changes"]["rear_bar"]["rear_load_rms_n"]
    assert effect["mean"] == 30
    assert effect["leave_one_lap_out"] == [25, 35]
    assert effect["positive_laps"] == 5 and effect["positive_windows"] == 22
    assert result["primary"]["passed"]
    with pytest.raises(ValueError, match="22 cases"):
        report.aggregate(rows[:-1], study.LEVELS)


@pytest.mark.parametrize("pair, verdict", [
    ((3, 12), True), ((3, 24), True), ((12, 24), False),
])
def test_discrete_failure_is_retained_without_dropping_a_window(pair, verdict):
    rows = _rows()
    rows[-1]["checks"][pair]["rear_bar"].update(
        ok=False, failures=["abs_mode"],
        discrete_differences={"abs_mode": dict(samples=2, with_pressure=0)})
    result = report.aggregate(rows, study.LEVELS)
    label = "%d_vs_%d" % pair
    gate = result["checks"][label]["rear_bar"]
    assert gate["passed"] == 21 and gate["count"] == 22
    assert gate["abs_differing_samples"] == 2
    assert result["admitted"]["rear_bar"] == 21
    assert result["primary"]["passed"] is verdict
    assert result["effects"]["24"]["means"]["rear_bar"]["rear_load_rms_n"] \
        == 1030


@pytest.mark.parametrize("level, value", [(12, 1100), (24, 995)])
def test_refinement_or_a_reversed_lap_can_defeat_the_screen(level, value):
    rows = _rows()
    rows[0]["results"][level]["rear_bar"]["rear_load_rms_n"] = value
    result = report.aggregate(rows, study.LEVELS)
    assert not result["primary"]["passed"]


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
