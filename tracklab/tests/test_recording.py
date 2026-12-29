"""Synthetic regression tests for archived recording processing."""

import csv
from dataclasses import replace
import itertools
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tracklab import recording as rec
from tracklab import ticks


CAL = dict(coast=1, per_percent=0.1, centre_deg=0,
           hand_sign=1, yaw_sign=1)


@pytest.mark.parametrize("stamp", [
    "1.00000000000000000000000000001", "1e-40", "NaN", "-1", "bad",
])
def test_timestamp_must_be_exact_to_microseconds(stamp):
    with pytest.raises(ValueError):
        rec._us(stamp)
    assert rec._us("1.1234560") == 1123456


@pytest.mark.parametrize("tau", [0, 0.08])
def test_baselines_use_controls_and_initial_speed_only(tau):
    meta = dict(geometry=dict(wb=2.31, ratio=15.5),
                lag=dict(gain=0.8, tau_s=tau))
    data = dict(speed=np.full(101, 12.0, dtype="float64"),
                hand=np.full(101, 15.5, dtype="float64"),
                brake=np.zeros(101, dtype="float64"),
                yaw=np.full(101, 4.0, dtype="float64"))
    data.update(rec._baselines(data, CAL, meta["geometry"], meta["lag"]))
    assert data["geo"][-1] == pytest.approx(
        np.rad2deg(10 * np.tan(np.deg2rad(1)) / 2.31))
    data["speed"][1:] += 30
    data["yaw"][:] = -20
    rec._verify_baselines(data, CAL, meta)
    for k in ("lag", "geo"):
        with pytest.raises(ValueError, match="control-only"):
            rec._verify_baselines(dict(data, **{k: data["yaw"]}), CAL, meta)


def test_stream_causal_hold_and_exact_boundary(monkeypatch):
    monkeypatch.setattr(rec, "_command",
                        lambda hand, brake, cal: (hand, brake))
    times = np.arange(0, 2020000, 6000, dtype="int")
    data = np.column_stack((times, times / 1000, times / 1000,
                            times / 1000, times * 0))
    data[1, 0] = 6001
    speed, commands = rec._stream(data, 0, CAL)
    assert speed == 0
    assert len(commands) == 666
    assert commands[2][1] == 0
    assert commands[4][1] == 12
    assert commands[400][1] == 1200
    assert commands[400][0] == pytest.approx(1200)
    assert all(commands[i] == commands[i + 1] for i in range(0, 666, 2))
    data[1, 0] = 6000
    assert rec._stream(data, 0, CAL)[1][2][1] == 6


def test_stream_rejects_missing_and_stale():
    data = np.array([[1000, 2, 3, 4, 5], [2000000, 2, 3, 4, 5]],
                    dtype="int")
    with pytest.raises(ValueError, match="missing or stale"):
        rec._stream(data, 0, CAL)
    with pytest.raises(ValueError, match="missing or stale"):
        rec._stream(data, 1000, CAL)
    with pytest.raises(ValueError, match="invalid brake"):
        rec._command(0, -1, CAL)
    with pytest.raises(ValueError, match="invalid CAN"):
        rec._stream(data[::-1], 0, CAL)
    with pytest.raises(ValueError, match="invalid CAN"):
        rec._stream(np.full((10, 5), np.nan, dtype="float64"), 0, CAL)


def causal_data(start):
    offsets = np.r_[[-1, 0, 6001, 12000, 72001],
                    np.arange(84000, 2016000, 12000, dtype="int64")]
    hand = offsets / 19343
    brake = np.arange(len(offsets), dtype="float64") / 37 + 1
    return np.column_stack(
        (start + offsets, offsets + 13, hand, brake, -offsets))


def test_recording_entry_generates_exact_commands(monkeypatch, tmp_path):
    start = 1000003
    data = causal_data(start)
    cal = dict(CAL, hand_sign=-1, centre_deg=1.3)
    key = "L5-01"
    geometry, lag = dict(wb=2.3, ratio=15), dict(tau_s=0.1, gain=1.1)
    (tmp_path / "run.json").write_text(json.dumps(dict(
        fit=dict(calibration=cal), sha256="run", log_sha256="log",
        geometry=geometry, lag=lag)))
    (tmp_path / "frozen.json").write_text(
        json.dumps(dict(sha256="run", log_sha256="log")))
    times = start + np.arange(101, dtype="int64") * 20000
    samples = {k: np.interp(times, data[:, 0], data[:, col])
               for k, col in (("speed", 1), ("hand", 2), ("brake", 3),
                              ("yaw", 4))}
    samples["hand"] = (samples["hand"] - cal["centre_deg"]) * cal["hand_sign"]
    samples.update(rec._baselines(samples, cal, geometry, lag))
    np.savez(tmp_path / f"{key}.npz", **samples)
    monkeypatch.setattr(rec, "checksum", lambda _: "log")
    monkeypatch.setattr(rec, "_source", lambda _: {5: data})
    monkeypatch.setattr(rec, "_selection", lambda *_: (
        {key: dict(lap=5, start_s="1.000003")}, set()))

    entry, = rec.entries(tmp_path, tmp_path, None, stream=True)
    offline, = rec.entries(tmp_path, tmp_path, None)
    assert offline.generate is None and offline.ages_us == ()
    assert (entry.speed, entry.commands) == rec._stream(data, start, cal)
    assert entry.speed == 13
    assert len(entry.ages_us) == 333
    assert entry.ages_us[:4] == (0, 6000, 0, 6000)
    assert entry.ages_us[12:14] == (60000, 5999)
    assert all(type(age) is int for age in entry.ages_us)
    assert entry.generate(2)["capacity"] == rec._command(
        0, data[1, 3], cal)["capacity"]
    assert entry.generate(4)["capacity"] == rec._command(
        0, data[3, 3], cal)["capacity"]

    # Scrubbing the source after setup cannot change the callable's inputs.
    data[:] = np.nan
    for i in reversed(range(0, 666, 2)):
        command = entry.generate(i)
        assert command == entry.commands[i] == entry.commands[i + 1]
        assert command is not entry.commands[i]
        command["capacity"][0] = -1
        command.clear()
        assert entry.generate(i) == entry.commands[i]

    issued = []
    converted = []

    def step(**command):
        issued.append(command)
        return {}

    monkeypatch.setattr(ticks, "build", lambda _: SimpleNamespace(step=step))
    reused = {"capacity": []}

    def reuse_command(index):
        command = entry.generate(index)
        reused["steer"] = command["steer"]
        reused["capacity"][:] = command["capacity"]
        return reused

    original_command = rec._command

    def convert(hand, brake, cal):
        converted.append((hand, brake))
        return original_command(hand, brake, cal)

    with monkeypatch.context() as patch:
        patch.setattr(rec, "_command", convert)
        ticks.collect(None, entry.commands, paced=False,
                      generate=entry.generate)
    assert len(converted) == 333
    assert issued == entry.commands
    ticks.collect(None, entry.commands, paced=False, generate=reuse_command)
    entry.commands[2]["steer"] = np.nextafter(entry.commands[2]["steer"], 1)
    with pytest.raises(ValueError, match="generated command differs"):
        ticks.collect(None, entry.commands, paced=False,
                      generate=entry.generate)
    assert rec.parallel(entry.generate, [0, 664], 2) == [
        entry.commands[0], entry.commands[664]]


def test_recording_generator_rejects_bad_indices_and_stale_samples():
    start = 1000003
    data = causal_data(start)
    _, _, generate, _ = rec._stream_inputs(data, start, CAL)
    for index in (-2, 1, 665, 666, 2.0, False, "2"):
        with pytest.raises(ValueError, match="invalid stream frame"):
            generate(index)
    assert generate(np.int64(2)) == generate(2)
    data[3, 0] -= 1
    with pytest.raises(ValueError, match="missing or stale"):
        rec._stream_inputs(data, start, CAL)
    times = list(generate.times_us)
    times[2] -= 1
    stale = replace(generate, times_us=tuple(times))
    with pytest.raises(ValueError, match="missing or stale"):
        stale(24)
    with pytest.raises(ValueError, match="missing or stale"):
        rec._stream_inputs(causal_data(start)[1:], start - 1, CAL)


def test_recording_stream_summary_counts_dense_resolution_failures():
    passed = dict(failures=[], errors=dict.fromkeys(rec.LIMIT, 0.0))
    candidate = dict(admitted=False, resolution=passed,
                     same_solver_input=passed, against_fine=passed,
                     dense_against_fine=dict(failures=["position_m"]),
                     dense_resolution=dict(failures=["yaw_dps"]),
                     explicit_comparison=passed)
    row = dict(refinement=passed, candidates=dict.fromkeys(
        ("explicit2", "explicit3", "scalar2", "scalar3"), candidate))
    for result in rec.stream_summary([row, row]).values():
        assert result["admitted"] == 0
        assert result["failure_counts"] == {
            "dense_resolution:yaw_dps": 2, "dense_fine:position_m": 2}


def make_log(path, mutate=None):
    rows = []
    for lap in range(5, 10):
        for i in range(150):
            rows.append([str(lap * 1000 + i), str(lap * 10 + i / 100),
                         str(lap), "10", "2", "3", "4"])
    if mutate:
        mutate(rows)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "elapsed_time", "lap_number", "speed",
                         "steering_angle", "brake_pos", "yaw_rate"])
        writer.writerow(["", "s", "", "m/s", "deg", "%", "deg/s"])
        writer.writerow(["", "", "", "canbus", "canbus", "canbus", "canbus"])
        writer.writerows(rows)


def test_source_duplicate_last_wins(tmp_path):
    def duplicate(rows):
        row = rows[1].copy()
        row[3] = "42"
        rows.insert(2, row)
    path = tmp_path / "synthetic.csv"
    make_log(path, duplicate)
    laps = rec._source(path)
    assert laps[5].shape == (150, 5)
    assert laps[5][1, 1] == 42
    assert laps[5][1, 0] == 10000


@pytest.mark.parametrize("mutation", [
    lambda rows: rows[1].__delitem__(slice(1, 5)),
    lambda rows: rows[1].__setitem__(1, "1"),
    lambda rows: rows[1].__setitem__(3, "nan"),
    lambda rows: rows[1].__setitem__(1, "50.0000001"),
    lambda rows: rows.__delitem__(slice(1, 8)),
])
def test_source_rejects_bad_data(tmp_path, mutation):
    path = tmp_path / "synthetic.csv"
    make_log(path, mutation)
    with pytest.raises(ValueError):
        rec._source(path)


def selection_fixture(path):
    events = {f"L{5 + i % 5}-{i:02d}": {"lap": 5 + i % 5}
              for i in range(22)}
    matched = set(list(events)[::2] + list(events)[1::2][:7])
    with (path / "private.jsonl").open("w") as f:
        for event, setting, law, run in itertools.product(
                events, ("base", "coarse"), ("mf", "sctm"), (0, 1)):
            f.write(json.dumps(dict(event=event, setting=setting, law=law,
                                    run=run, matched=event in matched)) + "\n")
    return events, matched


def test_selection_and_inconsistent_receipt(tmp_path):
    events, matched = selection_fixture(tmp_path)
    starts, fixed = rec._selection(tmp_path, {"events": events})
    assert starts == events
    assert fixed == matched
    assert len(starts) == 22 and len(fixed) == 18
    path = tmp_path / "private.jsonl"
    lines = path.read_text().splitlines()
    row = json.loads(lines[-1])
    row["matched"] = not row["matched"]
    lines[-1] = json.dumps(row)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="inconsistent matched"):
        rec._selection(tmp_path, {"events": events})


def test_verify_and_offline(monkeypatch):
    times = np.arange(101, dtype="int") * 20000
    data = np.column_stack((times, 10 + times / 1e6, times / 1e6,
                            2 + times / 1e6, times / 1e6))
    samples = dict(speed=data[:, 1].copy(), hand=data[:, 2].copy(),
                   brake=data[:, 3].copy(), yaw=data[:, 4].copy())
    rec._verify(data, 0, samples, CAL)
    monkeypatch.setattr(rec, "_command",
                        lambda hand, brake, cal: (hand, brake))
    commands = rec._offline(samples, CAL)
    assert len(commands) == 667
    assert commands[0] == (0, 2)
    assert commands[-1][1] == pytest.approx(3.998)
    altered = dict(samples, yaw=samples["yaw"] + 0.1)
    with pytest.raises(ValueError, match="archived yaw differs"):
        rec._verify(data, 0, altered, CAL)
    with pytest.raises(ValueError, match="truncated"):
        rec._verify(data[:-1], 0, samples, CAL)
    with pytest.raises(ValueError, match="invalid archived"):
        rec._verify(data, 0, dict(
            samples, yaw=np.full(101, np.nan, dtype="float64")), CAL)


def row(value):
    return dict(mse=dict(lag=value + 1, brush=value, mf=value + 1),
                speed=dict(brush=value, mf=value),
                passed=dict(brush=True, mf=False),
                errors={k: {m: value for m in rec.LIMIT}
                        for k in ("brush", "mf")})


def test_aggregation_cluster_pairing_and_subsets(monkeypatch):
    laps = [5, 5, 6, 7, 8, 9]
    rows = [row(i + 1) for i in range(len(laps))]
    picks = itertools.product(range(5), repeat=5)
    grouped = [[r for r, lap in zip(rows, laps) if lap == n]
               for n in range(5, 10)]
    differences = []
    for pick in picks:
        chosen = [r for i in pick for r in grouped[i]]
        differences.append(np.sqrt(np.mean(
            [r["mse"]["brush"] for r in chosen]))
                           - np.sqrt(np.mean([r["mse"]["lag"]
                                              for r in chosen])))
    result = rec._aggregate(rows, laps)
    assert result["delta_vs_lag_95_dps"]["brush"] == pytest.approx(
        np.quantile(differences, [0.025, 0.975]))
    assert result["windows"] == 6
    assert result["step_admissions"] == dict(brush=6, mf=0)

    group = [rec.Entry(5 + i % 5, i < 18, 99, ["private input"], {}, {})
             for i in range(22)]
    monkeypatch.setattr(rec, "entries", lambda *args: group)
    monkeypatch.setattr(rec, "parallel", lambda fn, entries, jobs:
                        [row(i + 1) for i in range(len(entries))])
    monkeypatch.setattr(rec, "environment", lambda: {})
    monkeypatch.setattr(rec, "checksum", lambda path: "synthetic")
    out = rec.regression(SimpleNamespace(archive=None, replay=None, log=None,
                                         stream=False, jobs=1))
    assert out["all"]["windows"] == 22
    assert out["original_matched"]["windows"] == 18
    assert out["all"]["yaw_rms_dps"]["brush"] == pytest.approx(
        np.sqrt(np.mean(np.arange(1, 23, dtype="int"))))
    assert out["original_matched"]["yaw_rms_dps"]["brush"] == pytest.approx(
        np.sqrt(np.mean(np.arange(1, 19, dtype="int"))))
    text = json.dumps(out)
    assert "private input" not in text
    assert '"lap"' not in text and '"commands"' not in text


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
