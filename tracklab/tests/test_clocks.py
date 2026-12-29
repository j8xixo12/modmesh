"""Synthetic checks for relative timing summaries."""

import json

import numpy as np
import pytest

from tracklab import clocks


def run(rows):
    return np.array(rows, dtype="int64")


def test_summary_and_json():
    free = [run([[0, 2_000_000, 1_000_000],
                 [2_000_000, 4_000_000, 1_000_000]])]
    paced = [run([[0, 4_000_000, 2_000_000],
                  [4_000_000, 6_000_000, 1_000_000]])]
    result = clocks.summarize(free, paced, frames=2)
    assert result["free"]["throughput"]["pooled"] == 1.5
    assert result["paced"]["deadline_misses"] == {
        "count": 1, "fraction": 0.5, "affected_runs": 1}
    assert result["paced"]["backlog_ms"] == {
        "worst_peak": 1.0, "worst_final": 0.0, "recovered_runs": 1}
    assert result["paced"]["command_release_to_first_state_ms"]["p50"] == 4
    assert result["free"]["service"]["thread_cpu_ms"]["max"] == 1
    assert result["passed"] is True
    assert not result["all_on_time"]
    json.dumps(result, allow_nan=False)


def test_backlog_screen_does_not_guarantee_deadlines():
    free = [run([[0, 2_000_000, 0], [2_000_000, 4_000_000, 0]])]
    paced = [run([[0, 5_900_000, 0], [5_900_000, 8_900_000, 0]])]
    result = clocks.summarize(free, paced, frames=2)
    assert result["passed"] and not result["all_on_time"]
    assert result["paced"]["deadline_misses"]["fraction"] == 1
    exact = [run([[0, 3_000_000, 0], [3_000_000, 6_000_000, 0]])]
    result = clocks.summarize(free, exact, frames=2)
    assert result["passed"] and result["all_on_time"]


def test_thresholds_and_pooled_throughput():
    free = [run([[0, 2_400_000, 0]]), run([[0, 1_200_000, 0]])]
    paced = [run([[0, 6_000_000, 0]]), run([[0, 11_330_000, 0]])]
    result = clocks.summarize(free, paced, frames=1)
    assert result["free"]["throughput"]["pooled"] == pytest.approx(5 / 3)
    assert result["paced"]["backlog_ms"]["worst_peak"] == 8.33
    assert result["passed"] is False  # final backlog exceeds 3 ms
    assert clocks.summarize(free, paced[:1] * 2, frames=1)["passed"]
    free[0][0, 1] += 1
    assert not clocks.summarize(free, paced[:1] * 2, frames=1)["passed"]


def test_peak_backlog_boundary():
    free = [run([[0, 1, 0], [1, 2, 0], [2, 3, 0], [3, 4, 0]])]
    paced = [run([[0, 11_330_000, 0], [11_330_000, 11_330_000, 0],
                  [11_330_000, 11_330_000, 0],
                  [11_330_000, 12_000_000, 0]])]
    assert clocks.summarize(free, paced, frames=4)["passed"]
    paced[0][0, 1] += 1
    paced[0][1:4, 0] += 1
    paced[0][1:3, 1] += 1
    assert not clocks.summarize(free, paced, frames=4)["passed"]


@pytest.mark.parametrize("bad", [
    [], [np.zeros((1, 3), dtype="float64")], [run([[0, 0, 0]])],
    [run([[1, 0, 0]])], [run([[0, 1, -1]])],
    [run([[0, 2, 0], [1, 3, 0]])], [run([[0, 1, 1_000_000_000]])],
])
def test_invalid_runs(bad):
    good = [run([[0, 1, 0]])]
    with pytest.raises(ValueError):
        clocks.summarize(bad, good, frames=1)


def test_invalid_parameters_and_pacing():
    good = [run([[0, 1, 0], [1, 2, 0]])]
    for kwargs in ({"frames": 0}, {"frames": True},
                   {"frames": 2, "stride": 0},
                   {"frames": 2, "stride": 1.5}):
        with pytest.raises(ValueError):
            clocks.summarize(good, good, **kwargs)
    with pytest.raises(ValueError):
        clocks.summarize(good, good, frames=2)
    with pytest.raises(ValueError):
        clocks.summarize(good, good * 2, frames=2)


def test_paired_speedup():
    baseline = [run([[0, 12, 0]]), run([[0, 24, 0]])]
    candidate = [run([[0, 10, 0]]), run([[0, 20, 0]])]
    result = clocks.paired_speedup(baseline, candidate)
    assert result == {"median": 1.2, "ci95": [1.2, 1.2], "material": True}
    assert result == clocks.paired_speedup(baseline, candidate)
    assert not clocks.paired_speedup([run([[0, 11, 0]])],
                                     [run([[0, 10, 0]])])["material"]
    with pytest.raises(ValueError):
        clocks.paired_speedup(baseline, candidate[:1])
    with pytest.raises(ValueError):
        clocks.paired_speedup(baseline, [run([[0, 0, 0]])] * 2)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
