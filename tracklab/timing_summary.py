"""Aggregate admitted timings without identifying individual runs."""

import numpy as np

from . import clocks


def grouped(runs, matched):
    """Summarize balanced windows, pooling each pass across selected windows.

    Pass counts refer to window/pass pairs. By-pass throughput is the pooled
    free throughput for a pass index across the selected windows.
    """
    if not isinstance(runs, dict):
        raise ValueError("runs must be a dict")
    if (not isinstance(matched, list) or len(matched) != 22
            or any(type(value) is not bool for value in matched)
            or sum(matched) != 18):
        raise ValueError("matched must contain exactly 18 true booleans")
    expected = {(w, p, n, paced) for w in range(22) for p in range(4)
                for n in (2, 3) for paced in (False, True)}
    for key in runs:
        if (type(key) is not tuple or len(key) != 4
                or any(type(value) is not int for value in key[:3])
                or type(key[3]) is not bool):
            raise ValueError("invalid run key types")
    if set(runs) != expected:
        raise ValueError("runs must contain all balanced keys")
    clocks._runs(list(runs.values()), 666)

    result = {}
    for group, windows in (
            ("all", list(range(22))),
            ("original_matched", [w for w in range(22) if matched[w]])):
        result[group] = {}
        for n in (2, 3):
            free = [runs[w, p, n, False] for w in windows for p in range(4)]
            paced = [runs[w, p, n, True] for w in windows for p in range(4)]
            summary = clocks.summarize(free, paced, frames=666)
            pass_throughput = []
            for p in range(4):
                elapsed = sum(int(runs[w, p, n, False][-1, 1])
                              for w in windows)
                pass_throughput.append(
                    len(windows) * 666 * clocks._PERIOD_NS / elapsed)
            deadlines = (np.arange(666, dtype="int64") + 1) * clocks._PERIOD_NS
            has_miss = [bool(np.any(run[:, 1] > deadlines)) for run in paced]
            summary["by_pass_throughput"] = {
                "min": min(pass_throughput), "max": max(pass_throughput)}
            summary["windows"] = len(windows)
            summary["passes"] = len(paced)
            summary["windows_with_misses"] = sum(
                any(has_miss[i:i + 4]) for i in range(0, len(has_miss), 4))
            summary["passes_with_misses"] = sum(has_miss)
            result[group][f"scalar{n}"] = summary
    return result


def repetition(free, paced, *, frames, stride=2):
    """Summarize pairs and consecutive misses within each paced run.

    A recovery is a late tick immediately followed by an on-time tick in the
    same run. Consecutive miss streaks also stop at run boundaries.
    """
    summary = clocks.summarize(free, paced, frames=frames, stride=stride)
    deadlines = (np.arange(frames, dtype="int64") + 1) * clocks._PERIOD_NS
    worst = recoveries = 0
    for run in paced:
        misses = run[:, 1] > deadlines
        streak = 0
        for miss in misses:
            if miss:
                streak += 1
                worst = max(worst, streak)
            else:
                recoveries += int(streak > 0)
                streak = 0
    summary["worst_consecutive_paced_misses"] = worst
    summary["late_ticks_followed_by_recovery"] = recoveries
    return summary


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
