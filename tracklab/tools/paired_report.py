"""Re-read private trajectories and publish only pooled suspension effects."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics

import numpy as np

from tracklab import fixed, paired, study, telemetry, validation
from tracklab.tools import paired_study
from tracklab.validation import require


_FIELDS = dict(
    position="position_m", yaw_rate="yaw_rate_rad_s", speed="speed_m_s",
    omega="wheel_rate_rad_s", fx="fx_n", fy="fy_n", fz="fz_n",
    rpm="engine_rpm", steering_torque="steering_torque_nm",
    brake_torque="brake_torque_nm", pressure="pressure_pa", travel="travel_m",
    drive_torque="drive_torque_nm", brake_work="brake_work_j")
_EXTRA = dict(velocity=(3,), abs_mode=(4,), lifts=(4,), landings=(4,),
              kpc_torque=())
_PRIMARY = "rear_load_rms_n"
_SCREEN = 25.0


def _json(path, digest=None):
    if digest is not None:
        require(study.checksum(path) == digest, "altered private receipt")
    return json.loads(path.read_text())


def _verify_study(path, windows, version, levels):
    complete = _json(path / "complete.json")
    require(complete["failures"] == 0
            and len(complete["receipts"]) == len(windows),
            "incomplete window collection")
    info = _json(path / "study.json", complete["study"])
    require(info["version"] == version and info["levels"] == list(levels)
            and info["windows"] == len(windows)
            and info["frames"] == fixed.FRAMES
            and info["order"] == list(paired.SETTINGS)
            and info["settings"] == {
                k: paired.rate_settings(v) for k, v in paired.SETTINGS.items()}
            and info["launch_fields"] == ["speed", "rpm"]
            and info["setups"] == [paired_study.configuration(windows[0], n)
                                   for n in levels]
            and info["limits"] == validation.LIMIT
            and info["score_first"] == paired.SCORE.start
            and info["primary"] == _PRIMARY and info["screen_n"] == _SCREEN,
            "incompatible study")
    return complete["receipts"]


def _run(path, receipt, window, level):
    require(set(receipt) == {"summary.json", "telemetry.npz", "audit.npz"}
            and all(study.checksum(path / k) == v for k, v in receipt.items()),
            "missing or altered private run")
    summary = _json(path / "summary.json")
    config = window.setup(level)
    require(all(summary[k] == getattr(config, k) for k in
                ("substeps", "schur", "scalar", "road", "stations"))
            and summary["frames"] == fixed.FRAMES
            and summary["end"]["mass"] == 1066
            and summary["end"]["bodies"] == (12 if config.scalar else 16)
            and not summary["health_failures"]
            and all(0 <= summary["peaks"][k] < v
                    for k, v in validation.HEALTH.items()),
            "wrong configuration or failed health checks")
    validation.check_clock(summary["end"], fixed.FRAMES, config)
    with np.load(path / "telemetry.npz", allow_pickle=False) as f:
        arrays = dict(f)
    require(set(arrays) == set(telemetry._ROW.names) and all(
        x.shape == (fixed.FRAMES + 1, *telemetry._ROW.fields[k][0].shape)
        and x.dtype == telemetry._ROW.fields[k][0].base
        and np.isfinite(x).all() for k, x in arrays.items()),
        "invalid trajectory")
    paired.check_inputs(window, arrays)
    with np.load(path / "audit.npz", allow_pickle=False) as f:
        extra = dict(f)
    state = extra.pop("initial")
    require(set(extra) == set(_EXTRA) and state.shape == (
        14 * (12 if config.scalar else 16) + 20,)
        and state.dtype == "float64" and np.isfinite(state).all()
        and all(x.shape == (fixed.FRAMES + 1, *_EXTRA[key])
                and x.dtype == ("int64" if key in ("abs_mode", "lifts",
                                                   "landings") else "float64")
                and np.isfinite(x).all() for key, x in extra.items()),
        "missing initial or audit state")
    series = {key: arrays[name] for key, name in _FIELDS.items()}
    series.update(extra)
    mode, pressure = series["abs_mode"], series["pressure"]
    dumps = int(((mode[1::2] < 0) & (pressure[1::2] > 0)).sum())
    require(set(series) == set(validation.KEYS)
            and np.all(series["fz"] >= 0)
            and np.all(pressure >= 0) and np.all(np.isin(mode, [-1, 0, 1]))
            and summary["abs_dumps"] == dumps
            and all(np.array_equal(series[k][-1], summary["end"][k])
                    for k in ("lifts", "landings", "position", "omega",
                              "speed", "rpm")),
            "invalid recorded contact or brake state")
    return arrays, state, validation.Trace(series, summary)


def _window(folders, w, levels):
    saved = {}
    for folder, digest, group in folders:
        receipt = _json(folder / "files.json", digest)
        require(set(receipt) == {f"{k}_{n}" for k in paired.SETTINGS
                                 for n in group}, "incomplete settings")
        for n in group:
            saved[n] = {}
            for label in paired.SETTINGS:
                key = f"{label}_{n}"
                saved[n][label] = _run(folder / key, receipt[key], w, n)

    results, differences, checks, switches = {}, {}, {}, {}
    for n in levels:
        results[n], differences[n], switches[n] = {}, {}, {}
        baseline, state, a = saved[n]["base"]
        for label, (arrays, initial, trace) in saved[n].items():
            require(np.array_equal(state, initial)
                    and all(np.array_equal(a.series[k][0], trace.series[k][0])
                            for k in ("fz", "omega", "pressure", "abs_mode",
                                      "travel", "lifts", "landings")),
                    "mismatched initial state")
            results[n][label] = paired.measures(arrays)
            modes = trace.series["abs_mode"]
            different = a.series["abs_mode"] != modes
            pressure = (a.series["pressure"] > 0) | (
                trace.series["pressure"] > 0)
            switches[n][label] = dict(
                pressure_dumps=trace.summary["abs_dumps"],
                mode_changes_from_base=int(different.sum()),
                changes_under_pressure=int((different & pressure).sum()),
                affected_windows=int(different.any()),
                lifts=int(np.sum(trace.series["lifts"][-1])))
            if label != "base":
                differences[n][label] = paired.separation(baseline, arrays)
    for lo, hi in _pairs(levels):
        checks[lo, hi] = {k: validation.compare(
            saved[lo][k][2], saved[hi][k][2]) for k in paired.SETTINGS}
    phases = _pedals({k: data[0] for k, data in saved[levels[-1]].items()})
    return dict(group=w.group, results=results, pedals=phases,
                separation=differences,
                checks=checks, switches=switches)


def _pedals(arrays):
    """Use only the shared command applied in the preceding interval."""
    base = arrays["base"]
    gas, brake = base["throttle"] > 0.05, base["brake"] > 0.05
    score = np.zeros(len(gas), dtype="bool")
    score[paired.SCORE] = True
    phases = {}
    for name, select in (("brake", brake & ~gas), ("gas", gas & ~brake)):
        mask = score & select
        phases[name] = dict(
            count=int(mask.sum()),
            values={k: paired.rms_metrics(a, mask) for k, a in arrays.items()})
    return phases


def _explore(rows):
    groups = [r["group"] for r in rows]
    count = (fixed.FRAMES + 1 - paired.SCORE.start) * len(rows)
    out = {}
    for phase in ("brake", "gas"):
        observations = [r["pedals"][phase] for r in rows]
        values = [o["values"] for o in observations]
        frames = sum(o["count"] for o in observations)
        count -= frames
        changes = {label: {metric: _statistics(
            [v[label][metric] - v["base"][metric] for v in values], groups)
            for metric in values[0][label]}
            for label in paired.SETTINGS if label != "base"}
        out[phase] = dict(frames=frames, changes=changes,
                          under_100ms=sum(o["count"] * 3 < 100
                                          for o in observations))
    require(count >= 0, "overlapping pedal intervals")
    return dict(threshold=0.05, other_frames=count, **out)


def _pairs(levels):
    return [(3, n) for n in levels[1:]] + list(zip(levels[1:], levels[2:]))


def _means(values, groups):
    return [statistics.fmean(v for v, group in zip(values, groups, strict=True)
                             if group == selected)
            for selected in sorted(set(groups))]


def _statistics(values, groups):
    means = _means(values, groups)
    leave = [statistics.fmean(means[:i] + means[i + 1:])
             for i in range(len(means))]
    return dict(mean=statistics.fmean(means),
                between_lap_sd=statistics.stdev(means),
                leave_one_lap_out=[min(leave), max(leave)],
                positive_laps=sum(x > 0 for x in means),
                positive_windows=sum(x > 0 for x in values),
                negative_windows=sum(x < 0 for x in values))


def _effects(rows, groups, level):
    values = [r["results"][level] for r in rows]
    means, changes, separation = {}, {}, {}
    for label in paired.SETTINGS:
        means[label] = {key: statistics.fmean(_means(
            [v[label][key] for v in values], groups)) for key in
            values[0][label]}
        if label == "base":
            continue
        changes[label] = {key: _statistics(
            [v[label][key] - v["base"][key] for v in values], groups)
            for key in means[label]}
        distances = [r["separation"][level][label] for r in rows]
        separation[label] = {key: statistics.fmean(_means(
            [v[key] for v in distances], groups)) for key in distances[0]}
    switches = {}
    for label in paired.SETTINGS:
        data = [r["switches"][level][label] for r in rows]
        switches[label] = {k: sum(v[k] for v in data) for k in data[0]}
    return dict(means=means, changes=changes, separation=separation,
                switches=switches)


def _numeric(checks):
    cases = list(checks)
    failures = Counter(k for c in cases for k in c["failures"])
    return dict(count=len(cases), passed=sum(int(c["ok"]) for c in cases),
                failures=dict(failures),
                peak={k: max(c["errors"][k] for c in cases)
                      for k in cases[0]["errors"]},
                abs_differing_samples=sum(c["discrete_differences"].get(
                    "abs_mode", {}).get("samples", 0) for c in cases),
                abs_with_pressure=sum(c["discrete_differences"].get(
                    "abs_mode", {}).get("with_pressure", 0) for c in cases))


def aggregate(rows, levels):
    groups = [r["group"] for r in rows]
    require(len(rows) == 22 and set(groups) == set(range(1, 6)),
            "expected all 22 cases across five laps")
    effects = {str(n): _effects(rows, groups, n) for n in levels}
    checks = {f"{lo}_vs_{hi}": {
        k: _numeric(r["checks"][lo, hi][k] for r in rows)
        for k in paired.SETTINGS} for lo, hi in _pairs(levels)}
    lo, hi = levels[-2:]
    reference = {k: all(r["checks"][lo, hi][k]["ok"] for r in rows)
                 for k in paired.SETTINGS}
    admitted = {k: sum(all(r["checks"][p][k]["ok"] for p in _pairs(levels))
                       for r in rows) for k in paired.SETTINGS}
    result = effects[str(hi)]["changes"]["rear_bar"][_PRIMARY]

    def delta(row, n):
        v = row["results"][n]
        return v["rear_bar"][_PRIMARY] - v["base"][_PRIMARY]

    spread = max(abs(delta(r, hi) - delta(r, lo)) for r in rows)
    passed = (reference["base"] and reference["rear_bar"]
              and result["positive_laps"] == 5
              and result["mean"] >= _SCREEN and result["mean"] > spread)
    return dict(
        windows=len(rows), laps=len(set(groups)), frames=fixed.FRAMES,
        releases=fixed.RELEASES, score_first=paired.SCORE.start,
        settings={k: paired.rate_settings(v)
                  for k, v in paired.SETTINGS.items()},
        levels=list(levels), limits=validation.LIMIT, checks=checks,
        valid_reference=reference, admitted=admitted, effects=effects,
        primary=dict(metric=_PRIMARY, setting="rear_bar", screen_n=_SCREEN,
                     max_window_refinement_n=spread, passed=passed))


def report(inputs, directory, *, finer=None):
    windows = fixed.load(inputs)
    version = paired_study.identity(inputs)
    levels = paired_study.LEVELS
    sources = [(directory, _verify_study(directory, windows, version, levels),
                levels)]
    if finer is not None:
        sources.append((finer, _verify_study(finer, windows, version, (48,)),
                        (48,)))
        levels += (48,)
    rows = []
    for i, w in enumerate(windows):
        folders = [(path / f"w{i + 1:02}", receipts[i], group)
                   for path, receipts, group in sources]
        rows.append(_window(folders, w, levels))
    data = aggregate(rows, levels)
    data["exploratory_pedals"] = _explore(rows)
    require(math.isfinite(data["primary"]["max_window_refinement_n"]),
            "nonfinite primary metric")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--finer", type=Path)
    args = vars(parser.parse_args())
    target = args.pop("output")
    result = report(**args)
    fixed.write_json(target, result)
    print("Valid reference:", result["valid_reference"])
    print("Three-step admissions:", result["admitted"])
    print("Rear bar:", result["primary"])


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
