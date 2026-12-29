"""Compare a continuously paced circuit with the stop-on-miss mock loop."""

from dataclasses import asdict
import gc
import hashlib
import json
import marshal

import numpy as np

from . import circuit, clocks, live, mockcheck, timing_summary, vehicle
from .validation import require


FRAMES = 100000
MODES = ("free", "paced", "stop")


class _History:
    """Keep fixed-size receipts for the published numeric dictionaries."""

    def __init__(self, frames):
        self.index = 0
        self.latest = None
        self.digests = np.zeros(frames, dtype='V32')

    def observe(self, frame, snapshot):
        require(frame == self.index + 1, "missing mock publication")
        # Format 2 stores binary floats without encoding alias relationships.
        payload = marshal.dumps(snapshot, 2)
        self.digests[self.index] = hashlib.sha256(payload).digest()
        self.index = frame
        self.latest = snapshot

    def command(self):
        return circuit.command(self.latest)

    def publish(self, status):
        self.observe(status.step, status.snapshot)


def _check_stop(rows, report):
    """Reconcile the on-time prefix with the synchronous dispatch count."""
    n = int(np.count_nonzero(rows[:, 0] >= 0))
    require(np.all(rows[n:] == -1), "invalid sentinel after stop")
    if n:
        clocks._runs([rows[:n]], n)
        release = np.arange(n, dtype='int64') * clocks._PERIOD_NS
        require(np.all(rows[:n, 0] >= release)
                and np.all(rows[:n, 1] < release + clocks._PERIOD_NS),
                "invalid strict slot")
    require(report["mode"] == "mock" and not report["shutdown_errors"],
            "invalid mock or failed cleanup")
    require(n <= report["publications"] == report["force_updates"]
            <= report["force_submission_attempts"] <= report["steps"]
            <= report["samples"] <= min(n + 1, len(rows)),
            "unexpected dispatch count")
    if n == len(rows):
        require(report["reason"] == "duration"
                and report["deadline_misses"] == 0, "invalid completion")
    else:
        require(report["reason"] == "overrun"
                and report["deadline_misses"] == 1
                and report["detection_to_cleanup_ms"] >= 0,
                "unexplained stop")
    return n


def summarize(arrays, reports):
    """Derive the timing gates and verify all matching publication prefixes."""
    strict = reports["stop"]
    n = _check_stop(arrays["stop"], strict)
    count = len(arrays["free"])
    require(len(arrays["stop"]) == count, "wrong stop limit")
    result = timing_summary.repetition(
        [arrays["free"]], [arrays["paced"]], frames=count, stride=1)
    for key in MODES:
        end = strict["publications"] if key == "stop" else count
        digest = arrays[key + "_digest"]
        require(digest.dtype == np.dtype("V32") and digest.shape == (count,)
                and np.all(digest[:end] != np.zeros((), dtype="V32"))
                and np.all(digest[end:] == np.zeros((), dtype="V32"))
                and np.array_equal(digest[:end], arrays["free_digest"][:end]),
                "mock publication mismatch")
    for key in ("free", "paced"):
        run = reports[key]
        require(run["normal_gc"] is True and run["substeps"] == 3
                and run["frames"] == run["force_updates"] == count
                and run["paced"] is (key == "paced"), "invalid loop settings")
    for field in ("laps", "min_lap_time_s", "max_lap_time_s", "peaks",
                  "balance_peaks", "max_lateral_error_m", "max_road_offset_m"):
        require(reports["free"][field] == reports["paced"][field],
                f"circuit result mismatch: {field}")
    late = result["paced"]["deadline_misses"]["count"]
    peak = result["paced"]["backlog_ms"]["worst_peak"]
    worst = reports["paced"]["worst_deadline_overrun_ns"]
    require(late == reports["paced"]["deadline_misses"]
            and round(peak * 1e6) == worst,
            "paced counters disagree")
    return dict(continuous=result, mock=reports, strict_on_time=n,
                strict_prefix_checked=strict["publications"])


def collect(directory, frames=FRAMES):
    """Run serially without physical inputs, outputs or display."""
    require(gc.isenabled(), "normal GC required")
    reports = {}
    setup = mockcheck._SETUP
    require(setup.substeps == 3, "unexpected circuit configuration")
    for key in MODES:
        history = _History(frames)
        rows = np.full((frames, 3), -1, dtype="int64")
        try:
            if key == "stop":
                history.latest = vehicle.build(setup).snapshot()
                status = live.run_live(
                    duration=frames * vehicle.PERIOD, setup=setup, rows=rows,
                    mock_command=history.command, on_status=history.publish)
                reports[key] = asdict(status)
            else:
                _, reports[key] = mockcheck.collect(
                    frames, paced=key == "paced", rows=rows, normal_gc=True,
                    observe=history.observe)
        finally:
            with (directory / (key + ".npz")).open("xb") as stream:
                np.savez(stream, rows=rows, digest=history.digests)
        with (directory / (key + ".json")).open("x") as stream:
            json.dump(reports[key], stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
    return reports


def read(directory):
    arrays = {}
    for key in MODES:
        with np.load(directory / (key + ".npz"), allow_pickle=False) as data:
            arrays[key], arrays[key + "_digest"] = data["rows"], data["digest"]
    return arrays


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
