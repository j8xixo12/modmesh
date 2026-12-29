"""Check the timing protocol on synthetic inputs and deterministic clocks."""

import itertools
import json

import numpy as np
import pytest

from tracklab import devices, endurance, live, mockcheck, timing, validation


class Clock:
    def __init__(self):
        self.now = 10_000_000_000

    def sleep(self, seconds):
        self.now += round(seconds * 1e9)

    def monotonic_ns(self):
        self.now += 30000
        return self.now

    thread_time_ns = monotonic_ns

    def monotonic(self):
        return self.monotonic_ns() / 1e9


def test_balanced_measurements():
    sine = list(timing._schedule("sine"))
    assert len(sine) == len(set(sine)) == 192
    assert sine[0] == (0, 0, "explicit2_dense", False)
    for name in ("explicit2", "scalar2", "explicit3", "scalar3"):
        for offset in range(0, 16, 4):
            assert sum(k[2].startswith(name) for k in sine[offset::16]) == 3
        for paced in (False, True):
            differences = [
                sine.index((0, p, name + "_schur", paced))
                - sine.index((0, p, name + "_dense", paced))
                for p in range(12)]
            assert sorted(differences) == [-1] * 6 + [1] * 6
        blocks = [k for k in sine[::4] if k[2].startswith(name)]
        assert sum(k[3] for k in blocks) == 6
    stream = list(timing._schedule("stream"))
    assert len(stream) == len(set(stream)) == 352
    assert [stream[88 * p][0] for p in range(4)] == [0, 21, 0, 21]
    for i in range(22):
        first = [k[2:] for k in stream[::4] if k[0] == i]
        assert set(first) == set(itertools.product((2, 3), (False, True)))
    for case in ("parking", "turn"):
        assert len(set(timing._schedule(case))) == 8
        assert all(k[2] == "scalar3_schur" for k in timing._schedule(case))


def test_reject_inadmissible_comparison():
    limits = validation.LIMIT
    check = dict(ok=True, failures=[], limits=limits, discrete_differences={},
                 errors=dict.fromkeys(limits, 0.0))
    timing._admit_comparison(check, limits)
    for change in (dict(ok=False), dict(failures=["lifts"]), dict(limits={}),
                   dict(discrete_differences=dict(abs_mode=1)),
                   dict(errors=dict(check["errors"], force_n=25.0))):
        with pytest.raises(ValueError):
            timing._admit_comparison(dict(check, **change), limits)


def test_check_numerical_receipt_against_timed_configuration():
    cfg, commands, _ = timing._workload("turn", 0, "scalar3_schur", [])
    run = validation.run(cfg, commands[:2]).summary
    timing._check_run(run, cfg, 2)
    for change in (dict(substeps=2), dict(frames=1), dict(scalar=False),
                   dict(schur=False), dict(stations=1), dict(road="bank"),
                   dict(peaks=dict(run["peaks"], joint_error=1.0)),
                   dict(health_failures=["rod_error"]),
                   dict(end=dict(run["end"], controls=2))):
        with pytest.raises(ValueError):
            timing._check_run(dict(run, **change), cfg, 2)


def test_untimed_reference_and_live_generator_match():
    for case in ("parking", "sine", "turn"):
        cfg, commands, generate = timing._workload(
            case, 0, "scalar3_schur", [])
        assert cfg.scalar and cfg.schur and cfg.substeps == 3
        assert [generate(i - i % 2) for i in range(len(commands))] == commands
        expected = timing._reference(cfg, commands[:6])
        assert len(expected) == 6
        assert len(expected[-1]["coordinates"]) > 0


def test_recompute_local_clocks_and_reject_reordering(tmp_path):
    case = "turn"
    order = list(timing._schedule(case))
    release = np.arange(450, dtype="int64") * 3000000
    runs = np.stack([np.column_stack(
        (release, release + 1000, np.zeros_like(release))) for _ in order])
    np.save(tmp_path / "runs.npy", runs)
    path = tmp_path / "runs.jsonl"
    path.write_text("".join(json.dumps(k) + "\n" for k in order))
    result = timing._summary(tmp_path, case)
    assert result["configurations"]["scalar3_schur"]["all_on_time"]
    path.write_text("".join(json.dumps(k) + "\n" for k in order[::-1]))
    with pytest.raises(ValueError, match="reordered"):
        timing._summary(tmp_path, case)


def test_failed_run_preserves_prefix_and_later_trials(monkeypatch, tmp_path):
    monkeypatch.setattr(timing.ticks, "time", Clock())
    monkeypatch.setitem(timing._SYNTHETIC, "turn", (1, 2))
    cfg, commands, generate = timing._workload("turn", 0, "scalar3_schur", [])
    monkeypatch.setattr(timing, "_workload",
                        lambda *a: (cfg, commands[:2], generate))
    collect = timing.ticks.collect

    def fail_first(*args, paced, rows, **kwargs):
        if not paced:
            rows[0] = [0, 100, 80]
            raise ValueError("synthetic failure")
        return collect(*args, paced=paced, rows=rows, **kwargs)

    monkeypatch.setattr(timing.ticks, "collect", fail_first)
    with pytest.raises(ValueError, match="1 failed run"):
        timing._collect(tmp_path, "turn", [])
    rows = np.load(tmp_path / "runs.npy", allow_pickle=False)
    assert rows[0].tolist() == [[0, 100, 80], [-1, -1, -1]]
    assert np.all(rows[1] >= 0)
    failure = json.loads((tmp_path / "failure-0.json").read_text())
    assert failure["reason"] == "synthetic failure"
    with pytest.raises(ValueError, match="missing"):
        timing._summary(tmp_path, "turn")


def test_circuit_publications_match_across_clocks_and_stop(monkeypatch,
                                                           tmp_path):
    clock = Clock()
    for module in (devices, live, mockcheck):
        monkeypatch.setattr(module, "time", clock)
    reports = endurance.collect(tmp_path, frames=10)
    for key in endurance.MODES:
        saved = json.loads((tmp_path / (key + ".json")).read_text())
        assert saved == reports[key]
    arrays = endurance.read(tmp_path)
    result = endurance.summarize(arrays, reports)
    assert result["continuous"]["all_on_time"]
    assert result["strict_on_time"] == 10
    assert result["strict_prefix_checked"] == 10
    arrays["stop"][4:] = -1
    arrays["stop_digest"][5:] = np.zeros((), dtype="V32")
    reports["stop"].update(reason="overrun", publications=5, samples=5,
                           steps=5, deadline_misses=1,
                           detection_to_cleanup_ms=0.1)
    with pytest.raises(ValueError, match="dispatch count"):
        endurance.summarize(arrays, reports)
    reports["stop"].update(force_updates=5, force_submission_attempts=5)
    result = endurance.summarize(arrays, reports)
    assert result["strict_on_time"] == 4
    assert result["strict_prefix_checked"] == 5
    arrays["stop_digest"][4] = arrays["stop_digest"][3]
    with pytest.raises(ValueError, match="publication mismatch"):
        endurance.summarize(arrays, reports)
    arrays["stop"][8, 2] = 0
    with pytest.raises(ValueError, match="sentinel"):
        endurance.summarize(arrays, reports)


def test_new_private_directory_required(tmp_path):
    with pytest.raises(ValueError, match="new measurement directory"):
        timing.main([str(tmp_path), "--checks", str(tmp_path)])
    with pytest.raises(SystemExit):
        timing.main([str(tmp_path), "--verify", "--archive", str(tmp_path)])
    assert not list(tmp_path.iterdir())


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
