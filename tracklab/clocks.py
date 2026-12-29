"""Summarize relative tick timings without retaining individual runs."""

import numpy as np

from .vehicle import PERIOD


_PERIOD_NS = round(PERIOD * 1_000_000_000)
_MS_NS = 1_000_000


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _runs(runs, frames):
    if not isinstance(runs, list) or not runs:
        raise ValueError("runs must be a nonempty list")
    if frames > np.iinfo(np.int64).max // _PERIOD_NS:
        raise ValueError("frames exceeds the supported timing range")
    for run in runs:
        if (not isinstance(run, np.ndarray) or run.dtype != np.int64
                or run.shape != (frames, 3)):
            raise ValueError("each run must be an int64 (frames, 3) array")
        start, finish, cpu = run.T
        if (np.any(run < 0) or np.any(finish < start)
                or np.any(start[1:] < finish[:-1]) or finish[-1] == 0):
            raise ValueError("invalid tick timing")
        # thread_time_ns and monotonic_ns use distinct clock sources.
        if np.any(cpu - (finish - start) > 10_000):
            raise ValueError("thread CPU time exceeds wall interval")
    return runs


def _percentiles(values):
    values = np.asarray(values, dtype="float64") / _MS_NS
    result = np.percentile(values, [50, 95, 99, 100])
    return dict(zip(("p50", "p95", "p99", "max"), map(float, result)))


def _service(runs):
    return {
        "wall_ms": _percentiles(np.concatenate(
            [run[:, 1] - run[:, 0] for run in runs])),
        "thread_cpu_ms": _percentiles(np.concatenate(
            [run[:, 2] for run in runs])),
    }


def summarize(free, paced, *, frames, stride=2):
    """Return JSON-safe paired-run timing metrics.

    Tick i is released at i * 3 ms and due at (i + 1) * 3 ms.
    Backlog is positive finish lateness. A recovered run has positive
    peak backlog and no backlog at its last tick. Command latency is
    measured from release to finish for ticks 0, stride, 2 * stride, ...
    Percentiles pool ticks across runs, not run-level percentiles.
    ``passed`` is the historical throughput/backlog screen. Only
    ``all_on_time`` requires no observed paced deadline misses.
    """
    frames = _positive_int(frames, "frames")
    stride = _positive_int(stride, "stride")
    _runs(free, frames)
    _runs(paced, frames)
    if len(free) != len(paced):
        raise ValueError("free and paced must contain equal numbers of runs")

    releases = np.arange(frames, dtype="int64") * _PERIOD_NS
    deadlines = releases + _PERIOD_NS
    if any(np.any(run[:, 0] < releases) for run in paced):
        raise ValueError("paced ticks cannot start before release")

    simulated = frames * _PERIOD_NS
    throughputs = [simulated / int(run[-1, 1]) for run in free]
    pooled = len(free) * simulated / sum(int(run[-1, 1]) for run in free)
    lateness = [run[:, 1] - deadlines for run in paced]
    peaks = [max(0, int(np.max(item))) for item in lateness]
    finals = [max(0, int(item[-1])) for item in lateness]
    misses = sum(int(np.count_nonzero(item > 0)) for item in lateness)
    return {
        "runs": len(free),
        "frames": frames,
        "stride": stride,
        "free": {
            "throughput": {
                "pooled": pooled,
                "min": min(throughputs),
                "max": max(throughputs),
            },
            "service": _service(free),
        },
        "paced": {
            "service": _service(paced),
            "command_release_to_first_state_ms": _percentiles(
                np.concatenate([run[::stride, 1] - releases[::stride]
                                for run in paced])),
            "deadline_misses": {
                "count": misses,
                "fraction": misses / (len(paced) * frames),
                "affected_runs": sum(peak > 0 for peak in peaks),
            },
            "backlog_ms": {
                "worst_peak": max(peaks) / _MS_NS,
                "worst_final": max(finals) / _MS_NS,
                "recovered_runs": sum(
                    peak > 0 and final == 0
                    for peak, final in zip(peaks, finals)),
            },
        },
        "all_on_time": misses == 0,
        "passed": (min(throughputs) >= 1.25
                   and max(peaks) <= 8_330_000
                   and max(finals) <= _PERIOD_NS),
    }


def paired_speedup(baseline, candidate):
    """Bootstrap the median paired finish-time ratio with a fixed seed.

    Both lists contain nonempty int64 runs with the same frame count.
    The interval is the percentile interval from 50,000 paired resamples.
    """
    if (not isinstance(baseline, list) or not baseline
            or not isinstance(baseline[0], np.ndarray)
            or baseline[0].ndim != 2):
        raise ValueError("baseline must be a nonempty list of runs")
    frames = _positive_int(baseline[0].shape[0], "frames")
    _runs(baseline, frames)
    _runs(candidate, frames)
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate must have equal length")
    ratios = np.array([int(a[-1, 1]) / int(b[-1, 1])
                       for a, b in zip(baseline, candidate)], dtype="float64")
    rng = np.random.default_rng(0)
    medians = np.empty(50_000, dtype="float64")
    # Bound the temporary sample array for large run counts.
    batch = max(1, min(1000, 1_000_000 // len(ratios)))
    for start in range(0, len(medians), batch):
        count = min(batch, len(medians) - start)
        indices = rng.integers(len(ratios), size=(count, len(ratios)))
        medians[start:start + count] = np.median(ratios[indices], axis=1)
    low, high = np.percentile(medians, [2.5, 97.5])
    return {
        "median": float(np.median(ratios)),
        "ci95": [float(low), float(high)],
        "material": bool(low > 1.10),
    }


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
