"""Tests for aggregate timing summaries."""

import numpy as np
import pytest

from tracklab import clocks, timing_summary


def make_runs(frames):
    release = np.arange(frames, dtype="int64") * clocks._PERIOD_NS
    free = np.column_stack((release // 2, release // 2 + 1, release * 0))
    paced = np.column_stack((release, release + 1, release * 0))
    return free, paced


def balanced():
    free, paced = make_runs(666)
    keys = [(w, p, n, mode) for w in range(22) for p in range(4)
            for n in (2, 3) for mode in (False, True)]
    return {key: paced if key[3] else free for key in reversed(keys)}


def test_grouped_counts_and_gates():
    runs = balanced()
    late = runs[0, 0, 2, True].copy()
    late[0, 1] = clocks._PERIOD_NS + 1
    late[1, 0] = late[0, 1]
    runs[0, 0, 2, True] = late
    result = timing_summary.grouped(runs, [True] * 18 + [False] * 4)
    leaf = result["all"]["scalar2"]
    assert leaf["windows"] == 22
    assert leaf["passes"] == 88
    assert leaf["windows_with_misses"] == 1
    assert leaf["passes_with_misses"] == 1
    assert leaf["passed"] and not leaf["all_on_time"]
    assert leaf["paced"]["backlog_ms"]["worst_peak"] == 0.000001
    assert leaf["by_pass_throughput"]["min"] > 1.25
    assert result["original_matched"]["scalar3"]["all_on_time"]
    assert result["original_matched"]["scalar2"]["windows"] == 18


def test_grouped_rejects_bad_keys_and_rows():
    runs = balanced()
    matched = [True] * 18 + [False] * 4
    with pytest.raises(ValueError):
        timing_summary.grouped(runs, [1] * 18 + [False] * 4)
    removed = runs.pop((0, 0, 2, False))
    with pytest.raises(ValueError):
        timing_summary.grouped(runs, matched)
    runs[(False, 0, 2, False)] = removed
    with pytest.raises(ValueError):
        timing_summary.grouped(runs, matched)
    del runs[(False, 0, 2, False)]
    runs[(0, 0, 2, False)] = removed.astype("float64")
    with pytest.raises(ValueError):
        timing_summary.grouped(runs, matched)
    invalid = removed.copy()
    invalid[0, 1] = -1
    runs[(0, 0, 2, False)] = invalid
    with pytest.raises(ValueError):
        timing_summary.grouped(runs, matched)


def test_repetition_streak_recovery_and_validation():
    free, paced = make_runs(5)
    paced[0, 1] = clocks._PERIOD_NS + 1
    paced[1, 0] = paced[0, 1]
    paced[1, 1] = 2 * clocks._PERIOD_NS + 1
    paced[2, 0] = paced[1, 1]
    result = timing_summary.repetition([free], [paced], frames=5)
    assert result["worst_consecutive_paced_misses"] == 2
    assert result["late_ticks_followed_by_recovery"] == 1
    assert not result["all_on_time"]
    with pytest.raises(ValueError):
        timing_summary.repetition([free], [paced[:-1]], frames=5)
    with pytest.raises(ValueError):
        timing_summary.repetition([free], [paced], frames=True)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
