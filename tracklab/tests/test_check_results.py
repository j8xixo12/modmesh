"""Test the portable checker independently of any recorded input files."""

import json

import numpy as np
import pytest

from tracklab import clocks, timing_summary
from tracklab.tools import check_results as check
from tracklab.tools import confirm_timing, pack_results


def test_checker_requires_all_files(tmp_path):
    manifest = tmp_path / "manifest.json"
    data = {name: "0" * 64 for name in check.FILES}
    del data["stress.json"]
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="missing report"):
        check.verify(tmp_path)
    data["stress.json"] = "0" * 64
    data["unexpected.txt"] = "0" * 64
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unexpected"):
        check.verify(tmp_path)


@pytest.mark.parametrize("payload", [
    '{"x": 1, "x": 2}', '{"x": NaN}', '{"x": 1e999}',
])
def test_checker_rejects_ambiguous_numbers(tmp_path, payload):
    path = tmp_path / "results.json"
    path.write_text(payload)
    with pytest.raises(ValueError):
        check._read(path)


@pytest.mark.parametrize("key", check.LIMIT)
def test_numerical_boundaries_are_strict(key):
    errors = dict.fromkeys(check.LIMIT, 0.0)
    row = dict(errors=errors, limits=check.LIMIT.copy(), failures=[],
               discrete_differences={}, ok=True)
    assert check._comparison(row)
    errors[key] = check.LIMIT[key]
    with pytest.raises(ValueError, match="verdict"):
        check._comparison(row)
    row.update(ok=False, failures=[key])
    assert not check._comparison(row)
    row["limits"][key] *= 2
    with pytest.raises(ValueError, match="limits"):
        check._comparison(row)


def test_zero_pressure_still_counts_for_abs():
    row = dict(errors=dict.fromkeys(check.LIMIT, 0.0),
               limits=check.LIMIT.copy(), failures=[], ok=True,
               discrete_differences={"abs_mode": dict(
                   samples=2, first=[527, 3], with_pressure=0)})
    with pytest.raises(ValueError, match="verdict"):
        check._comparison(row)
    row.update(failures=["abs_mode"], ok=False)
    assert not check._comparison(row)
    row["discrete_differences"]["abs_mode"]["with_pressure"] = 3
    with pytest.raises(ValueError, match="invalid ABS"):
        check._comparison(row)


def test_late_but_recovered_is_distinct_from_on_time():
    free = np.array([[0, 1, 0], [1, 2, 0]], dtype="int64")
    due = clocks._PERIOD_NS
    paced = np.array([[0, due + 1, 0], [due + 1, 2 * due, 0]], dtype="int64")
    row = clocks.summarize([free], [paced], frames=2)
    assert row["passed"] and not row["all_on_time"]
    assert check._clock(row, 1, 2) == 1
    for key in ("all_on_time", "passed"):
        with pytest.raises(ValueError, match="timing gates"):
            check._clock(dict(row, **{key: not row[key]}), 1, 2)
    with pytest.raises(ValueError, match="denominator"):
        check._clock(row, 2, 2)
    row["free"]["service"]["rows"] = []
    with pytest.raises(ValueError, match="unexpected service"):
        check._clock(row, 1, 2)
    del row["free"]["service"]["rows"]
    row["paced"]["backlog_ms"]["recovered_runs"] = 0
    with pytest.raises(ValueError, match="timing gates"):
        check._clock(row, 1, 2)


def test_streaks_do_not_cross_runs():
    due = clocks._PERIOD_NS
    release = np.arange(3, dtype="int64") * due
    free = np.column_stack((release, release + 1, release * 0))
    first = free.copy()
    first[2, 1] += due
    second = free.copy()
    second[0, 1] += due
    second[1, 0] += 1
    row = timing_summary.repetition([free] * 2, [first, second], frames=3)
    assert row["worst_consecutive_paced_misses"] == 1
    assert check._repetition(row, 2, 3) == 2
    for change in (dict(worst_consecutive_paced_misses=0),
                   dict(worst_consecutive_paced_misses=2),
                   dict(late_ticks_followed_by_recovery=0)):
        with pytest.raises(ValueError, match="miss streaks"):
            check._repetition(dict(row, **change), 2, 3)


def test_subset_cannot_create_more_misses():
    period = clocks._PERIOD_NS
    fast = np.array([[0, 1, 1]], dtype="int64")
    slow = np.array([[0, period + 1, 1]], dtype="int64")
    full = clocks.summarize([fast] * 8, [fast] * 7 + [slow], frames=1)
    full.update(windows=2, windows_with_misses=1, passes_with_misses=1)
    subset = clocks.summarize([fast] * 4, [fast] * 4, frames=1)
    subset.update(windows=1, windows_with_misses=0, passes_with_misses=0)
    check._check_subset(full, subset)
    subset["paced"]["deadline_misses"]["count"] = 2
    with pytest.raises(ValueError, match="timing subset"):
        check._check_subset(full, subset)


def test_miss_counts_include_short_steps_starting_late(tmp_path):
    ms = 1_000_000
    rows = np.array([[1, 9, 4], [9, 10, 1], [10, 11, 1], [11, 12, 1]],
                    dtype="int64") * ms
    np.savez(tmp_path / "paced.npz", rows=rows)
    result = pack_results._delivery(tmp_path)
    assert result == dict(
        ideal_reader_120hz=dict(gap_ns=9 * ms, gaps_over_frame=1,
                                min_pairs=0, max_pairs=1),
        started_after_deadline=2, wall_over_budget=1, cpu_over_budget=1,
        late_with_short_service=2,
        worst_slot_ns=dict(start_lag=ms, wall=8 * ms, cpu=4 * ms,
                           elapsed=9 * ms))
    clock = clocks.summarize([rows], [rows], frames=4, stride=1)["paced"]
    check._delivery(result, clock)
    for name in ("started_after_deadline", "wall_over_budget",
                 "cpu_over_budget", "late_with_short_service"):
        with pytest.raises(ValueError, match="circuit"):
            check._delivery(dict(result, **{name: -1}), clock)
    result["worst_slot_ns"]["elapsed"] += 1
    with pytest.raises(ValueError, match="circuit slot"):
        check._delivery(result, clock)


def test_equal_deadline_has_no_backlog(tmp_path):
    period = clocks._PERIOD_NS
    rows = np.array([[0, period, period]], dtype="int64")
    np.savez(tmp_path / "paced.npz", rows=rows)
    result = pack_results._delivery(tmp_path)
    clock = clocks.summarize([rows], [rows], frames=1, stride=1)["paced"]
    check._delivery(result, clock)
    assert result["wall_over_budget"] == result["cpu_over_budget"] == 0
    assert result["late_with_short_service"] == 0
    result["ideal_reader_120hz"]["max_pairs"] = 1
    with pytest.raises(ValueError, match="ideal reader"):
        check._delivery(result, clock)


@pytest.mark.parametrize("wait_ms", [0, 6, 7, 9, 14, 22, 32, 98])
def test_reader_bounds_match_direct_sampling(wait_ms):
    step = clocks._PERIOD_NS
    due = np.arange(1, 41, dtype="int64") * step
    finish = due - 1
    finish[5] += wait_ms * 1_000_000
    finish[22] += wait_ms * 1_000_000
    finish = np.maximum.accumulate(finish)
    bounds = pack_results._ideal_reader(finish, step)
    edges = np.maximum(finish, due) * 3
    frame = 25_000_000
    phases = {0, 3 * due[-1] % frame, *(edges % frame)}
    counts = []
    for phase in phases:
        times = np.arange(phase, 3 * due[-1], frame)
        states = np.searchsorted(edges, times, side="right")
        counts.append(np.count_nonzero(np.diff(states) == 0))
    assert bounds["min_pairs"] == min(counts)
    assert bounds["max_pairs"] == max(counts)


def test_corrupted_rig_is_not_packaged(tmp_path):
    items = {name: dict(file=name + ".json", status="complete",
                        sha256="0" * 64) for name in check.RIGS}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(status="complete", items=items)))
    (tmp_path / "axlerig_cup.json").write_text("{}")
    with pytest.raises(ValueError, match="rig receipt"):
        pack_results._rigs(tmp_path, tmp_path / "out")


def test_repeat_never_reuses_existing_directory(tmp_path):
    previous = tmp_path / "complete.json"
    previous.write_text("partial")
    with pytest.raises(ValueError, match="must be new"):
        confirm_timing.repeat(tmp_path, tmp_path / "missing")
    assert previous.read_text() == "partial"


def test_packer_preserves_an_existing_output(tmp_path):
    output = tmp_path / "study.zip"
    output.write_bytes(b"prior results")
    with pytest.raises(ValueError, match="new bundle"):
        pack_results.pack(tmp_path, tmp_path, tmp_path, output)
    assert output.read_bytes() == b"prior results"


def test_replay_refuses_individual_rows():
    sample = dict(environment={}, code_sha256="dummy",
                  fit="frozen training laps", mode="offline_2000ms",
                  threshold=check.LIMIT, torque_per_decel=1066 * 0.3 + 4 / 0.3,
                  all={}, original_matched={})
    stream = dict(sample, mode="causal_1998ms", raw_rows=[])
    with pytest.raises(ValueError, match="unexpected replay data"):
        check._replay(dict(regression=sample, stream=stream))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
