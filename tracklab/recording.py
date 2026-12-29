"""Local regression on the frozen RaceChrono windows.

No raw samples, lap identifiers, coordinates, timestamps, file names or
private hashes go into the returned aggregate. The training transformation
is frozen. Neither variant feeds back any measured response after launch.
"""

from bisect import bisect_right
from collections import Counter
import csv
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
import itertools
import json
import math
from numbers import Integral
import re
from typing import Callable

import numpy as np

from .study import checksum, environment, parallel
from .validation import LIMIT, capacity, compare, require, resolution, run
from .vehicle import PERIOD, Setup


_GRID = np.arange(101, dtype="float64") * 0.020
_SCORE = slice(25, 101)
_TEST = (5, 6, 7, 8, 9)
_RADIUS = 0.30
_MASS = 1066.0
_INERTIA = 1.0
_CONVERSION = _MASS * _RADIUS + 4 * _INERTIA / _RADIUS
_HAND = "steering_angle"
_STREAM_RELEASES = 333
_RELEASE_US = 6000
_MAX_AGE_US = 60000


@dataclass(frozen=True)
class Entry:
    """Preflight commands and optional live controls for one window."""

    lap: int
    matched: bool
    speed: float
    commands: list
    observation: dict
    archived: dict
    generate: Callable[[int], dict] | None = None
    ages_us: tuple[int, ...] = ()


def _selection(replay, metadata):
    starts = {k: v for k, v in metadata["events"].items()
              if v["lap"] in _TEST}
    require(len(starts) == 22 and
            {x["lap"] for x in starts.values()} == set(_TEST),
            "expected 22 frozen held-out starts across all five laps")
    records = {}
    with (replay / "private.jsonl").open() as raw:
        for line in raw:
            r = json.loads(line)
            key = (r["event"], r["setting"], r["law"], r["run"])
            require(key not in records and type(r["matched"]) is bool,
                    "repeated or invalid replay decision")
            records[key] = r["matched"]
    expected = set(itertools.product(
        starts, ("base", "coarse"), ("mf", "sctm"), (0, 1)))
    require(set(records) == expected, "incomplete replay receipt")
    fixed = {k for k, _, _, _ in records if records[k, "base", "mf", 0]}
    require(len(fixed) == 18 and all(
        (key[0] in fixed) == matched for key, matched in records.items()),
        "inconsistent matched subset")
    return starts, fixed


def _index(header, units, sources, name, unit, can=True):
    columns = [i for i, value in enumerate(header)
               if value == name and (not can or
                                     sources[i].split(":")[-1].strip().lower()
                                     == "canbus")]
    require(len(columns) == 1 and units[columns[0]] == unit,
            f"missing or ambiguous {name} ({unit})")
    return columns[0]


def _us(value):
    try:
        seconds = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("invalid elapsed time") from exc
    require(seconds.is_finite() and 0 <= seconds < 10**9,
            "invalid elapsed time")
    if not seconds:
        return 0
    require(seconds.adjusted() >= -6, "sub-microsecond elapsed time")
    numerator, denominator = seconds.as_integer_ratio()
    stamp, remainder = divmod(numerator * 1000000, denominator)
    require(not remainder,
            "sub-microsecond or invalid elapsed time")
    return stamp


def _source(log, fields=(("speed", "m/s"), (_HAND, "deg"),
                         ("brake_pos", "%"), ("yaw_rate", "deg/s"))):
    rows = {}
    previous = None
    with log.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        h = next((r for r in reader if r and r[0] == "timestamp"), None)
        require(h is not None, "missing RaceChrono header")
        units, sources = next(reader, []), next(reader, [])
        require(len(h) == len(units) == len(sources), "unaligned units")
        cols = [_index(h, units, sources, *s) for s in (
            ("elapsed_time", "s", False), ("lap_number", "", False),
            *fields)]
        for r in reader:
            if not r:
                continue
            require(len(r) > max(cols), "incomplete CAN row")
            time = _us(r[cols[0]])
            require(previous is None or time >= previous, "reversed clock")
            previous = time
            rows[time] = tuple(r[c] for c in cols[1:])
    laps = {}
    for lap in _TEST:
        data = np.array([[t, *row[1:]] for t, row in rows.items()
                         if row[0] == str(lap)], dtype="float64")
        require(data.ndim == 2 and data.shape[0] >= 150
                and np.isfinite(data).all()
                and np.all(np.diff(data[:, 0]) <= 60000), "invalid CAN lap")
        data[:, 0] -= data[0, 0]
        laps[lap] = data
    return laps


def _ramp(time):
    u = np.clip(time / 0.2, 0, 1)
    return u**3 * (10.0 - 15.0 * u + 6.0 * u**2)


def _command(hand, brake, cal):
    decel = cal["coast"] + cal["per_percent"] * brake
    require(brake >= 0.0 and decel > 0.0, "invalid brake demand")
    return dict(steer=math.radians(hand),
                capacity=capacity(float(decel * _CONVERSION)))


def _stream_command(hand, brake, elapsed_us, cal):
    angle = (hand - cal["centre_deg"]) * cal["hand_sign"]
    return _command(angle * _ramp(elapsed_us / 1e6), brake, cal)


@dataclass(frozen=True)
class _CausalCommands:
    """Look up and convert one command at its 6 ms release."""

    start_us: int
    times_us: tuple[int, ...]
    controls: tuple[tuple[float, float], ...]
    _cal: dict

    def __call__(self, index):
        require(isinstance(index, Integral) and not isinstance(index, bool)
                and 0 <= index < 2 * _STREAM_RELEASES and index % 2 == 0,
                "invalid stream frame index")
        elapsed = (int(index) // 2) * _RELEASE_US
        release = self.start_us + elapsed
        row = bisect_right(self.times_us, release) - 1
        require(row >= 0 and release - self.times_us[row] <= _MAX_AGE_US,
                "missing or stale steering and brake sample")
        hand, brake = self.controls[row]
        return _stream_command(hand, brake, elapsed, self._cal)


def _stream_inputs(data, start, cal):
    """Prepare the independent preflight sequence and its live input window."""
    require(data.ndim == 2 and data.shape[1] == 5 and len(data)
            and np.isfinite(data[:, (0, 2, 3)]).all(),
            "invalid CAN stream")
    stamps = data[:, 0]
    require(np.all(np.abs(stamps) < 10**15)
            and np.all(stamps == np.floor(stamps))
            and -10**15 < start < 10**15 and int(start) == start,
            "invalid CAN stream clock")
    times = stamps.astype("int64")
    require(np.all(np.diff(times) > 0), "invalid CAN stream clock")
    start = int(start)
    elapsed = np.arange(_STREAM_RELEASES, dtype="int64") * _RELEASE_US
    release = start + elapsed
    indices = np.searchsorted(times, release, side="right") - 1
    require(indices[0] >= 0, "missing or stale steering and brake sample")
    ages = release - times[indices]
    require(ages.max() <= _MAX_AGE_US,
            "missing or stale steering and brake sample")
    speed = float(data[indices[0], 1])
    require(math.isfinite(speed), "invalid CAN stream")
    controls = data[:, 2:4]
    commands = []
    for offset, row in zip(elapsed, controls[indices], strict=True):
        hand, brake = row
        command = _stream_command(float(hand), float(brake), int(offset), cal)
        commands.extend((command, command))
    window = slice(indices[0], indices[-1] + 1)
    generate = _CausalCommands(
        start, tuple(times[window].tolist()),
        tuple(map(tuple, controls[window].tolist())),
        {k: cal[k] for k in ("centre_deg", "hand_sign", "coast",
                             "per_percent")},
    )
    return speed, commands, generate, tuple(ages.tolist())


def _stream(data, start, cal):
    require(np.isfinite(data).all(), "invalid CAN stream")
    speed, commands, _, _ = _stream_inputs(data, start, cal)
    return speed, commands


def _hand(samples):
    weights = np.array([1, 4, 6, 4, 1], dtype="float64") / 16
    smoothed = np.convolve(np.pad(samples["hand"], 2, mode="edge"),
                           weights, "valid")
    return smoothed * _ramp(_GRID)


def _offline(samples, cal):
    release = np.arange(667, dtype="float64") * PERIOD
    hand = np.interp(release, _GRID, _hand(samples))
    brake = np.interp(release, _GRID, samples["brake"])
    return [_command(h, b, cal) for h, b in zip(hand, brake, strict=True)]


def _baselines(samples, cal, geometry, fit):
    """Reconstruct both archived predictors from controls and launch speed."""
    wb, ratio = geometry["wb"], geometry["ratio"]
    tau, gain = fit["tau_s"], fit["gain"]
    require(0 < wb < 10 and 0 < ratio < 100 and 0 <= tau <= 0.3
            and 0 < gain < 2, "invalid frozen baseline parameters")
    decel = cal["coast"] + cal["per_percent"] * samples["brake"]
    step = _GRID[1]
    loss = np.cumsum(0.5 * step * (decel[:-1] + decel[1:]))
    speed = samples["speed"][0] - np.r_[0., loss]
    delta = np.deg2rad(_hand(samples)) / ratio
    geo = np.rad2deg(speed * np.tan(delta) / wb)
    delay = geo.copy()
    if tau:
        alpha = math.exp(-step / tau)
        for i in range(1, len(delay)):
            delay[i] = alpha * delay[i - 1] + (1 - alpha) * geo[i]
    return dict(geo=geo, lag=gain * delay)


def _verify_baselines(samples, cal, meta):
    predicted = _baselines(samples, cal, meta["geometry"], meta["lag"])
    for name, values in predicted.items():
        require(np.allclose(values, samples[name], rtol=1e-12, atol=1e-10),
                f"archived {name} differs from control-only prediction")


def _verify(data, start, sample, cal):
    require(all(x.shape == (101,) and np.isfinite(x).all()
                for x in sample.values()), "invalid archived window")
    for k, col, scale, zero in (
            ("hand", 2, cal["hand_sign"], cal["centre_deg"]),
            ("brake", 3, 1, 0), ("speed", 1, 1, 0),
            ("yaw", 4, cal["yaw_sign"], 0)):
        times = start + np.arange(101, dtype="int64") * 20000
        require(0 <= times[0] and times[-1] <= data[-1, 0],
                "truncated raw window")
        expected = (np.interp(times, data[:, 0], data[:, col]) - zero) * scale
        require(np.allclose(expected, sample[k], rtol=0, atol=1e-6),
                f"archived {k} differs from frozen log")


def entries(archive, replay, log, stream=False):
    """Verify the original selection and keep private signals in memory."""
    meta = json.loads((archive / "run.json").read_text())
    frozen = json.loads((replay / "frozen.json").read_text())
    require("sha256" in frozen and "log_sha256" in frozen
            and all(meta[k] == v for k, v in frozen.items())
            and checksum(log) == meta["log_sha256"],
            "log or original replay version changed")
    starts, fixed = _selection(replay, meta)
    cal = meta["fit"]["calibration"]
    require(cal["coast"] > 0 and cal["per_percent"] > 0
            and all(cal[k] in (-1, 1) for k in ("hand_sign", "yaw_sign")),
            "invalid frozen training fit")
    laps = _source(log)
    result = []
    for key, event in starts.items():
        require(re.fullmatch(r"L[5-9]-[0-9]{2}", key) is not None,
                "invalid window identifier")
        lap = event["lap"]
        data = laps[lap]
        start = _us(event["start_s"])
        with np.load(archive / f"{key}.npz", allow_pickle=False) as file:
            samples = {k: file[k] for k in
                       ("yaw", "speed", "hand", "brake", "lag", "geo")}
        _verify(data, start, samples, cal)
        _verify_baselines(samples, cal, meta)
        previous = {}
        generate, ages = None, ()
        if stream:
            speed, commands, generate, ages = _stream_inputs(
                data, start, cal)
        else:
            speed = float(samples["speed"][0])
            commands = _offline(samples, cal)
            for label in ("mf", "sctm"):
                if key not in fixed:
                    continue
                path = archive / f"{key}_base_{label}.npz"
                with np.load(path, allow_pickle=False) as trace:
                    old = trace["yaw"]
                require(old.shape == (101,) and np.isfinite(old).all(),
                        "invalid reference prediction")
                previous["previous_" + label] = old
        result.append(Entry(lap, key in fixed, speed, commands,
                            samples, previous, generate=generate,
                            ages_us=ages))
    return result


def _setup(speed):
    return Setup(speed=speed, rolling=0, drag_area=0, abs_enabled=False,
                 wheel_mass=18, polar=_INERTIA, stations=1)


def _score(entry):
    def mse(y):
        return float(np.mean((y[_SCORE] - entry.observation["yaw"][_SCORE])
                             ** 2))

    metrics = {}
    for label in ("lag", "geo"):
        metrics[label] = mse(entry.observation[label])
    metrics.update({k: mse(x) for k, x in entry.archived.items()})
    errors, speeds, passed = {}, {}, {}
    for law in ("brush", "mf"):
        cfg = replace(_setup(entry.speed), magic_formula=law == "mf")
        fine = run(replace(cfg, substeps=6), entry.commands)
        coarse = run(cfg, entry.commands)
        check = compare(coarse, fine)
        passed[law] = check["ok"]
        errors[law] = check["errors"]
        times = np.arange(len(entry.commands) + 1, dtype="float64") * PERIOD
        yaw = np.rad2deg(np.interp(_GRID, times, fine.series["yaw_rate"]))
        metrics[law] = mse(yaw)
        vel = np.linalg.norm(fine.series["velocity"][:, :2], axis=1)
        speed = np.interp(_GRID, times, vel)
        speeds[law] = float(np.mean(
            (speed[_SCORE] - entry.observation["speed"][_SCORE]) ** 2))
    return dict(mse=metrics, speed=speeds, errors=errors, passed=passed)


def _paired(rows, laps, key, baseline="lag"):
    """Enumerate all ordered 5-lap bootstrap resamples, preserving counts."""
    counts = np.array([laps.count(i) for i in _TEST], dtype="int64")
    require(counts.min() > 0, "insufficient matched lap coverage")
    picks = np.array(list(itertools.product(range(5), repeat=5)),
                     dtype="int64")

    def pooled(metric):
        sums = np.array([
            sum(r["mse"][metric] for r, lap in zip(rows, laps, strict=True)
                if lap == i) for i in _TEST
        ], dtype="float64")
        return np.sqrt(sums[picks].sum(axis=1) / counts[picks].sum(axis=1))

    return np.quantile(pooled(key) - pooled(baseline), [0.025, 0.975]).tolist()


def _aggregate(rows, laps):
    require(rows and len(rows) == len(laps), "mismatched predictions")
    keys = set.intersection(*(set(r["mse"]) for r in rows))
    law = ("brush", "mf")
    return dict(
        windows=len(rows),
        yaw_rms_dps={k: math.sqrt(np.mean([r["mse"][k] for r in rows]))
                     for k in keys},
        speed_rms_m_s={k: math.sqrt(np.mean([r["speed"][k] for r in rows]))
                       for k in law},
        delta_vs_lag_95_dps={k: _paired(rows, laps, k) for k in law},
        delta_brush_vs_mf_95_dps=_paired(rows, laps, "brush", "mf"),
        step_admissions={k: sum(r["passed"][k] for r in rows) for k in law},
        peak_step_error={k: {m: max(r["errors"][k][m] for r in rows)
                             for m in LIMIT} for k in law},
    )


def _preflight(entry):
    return resolution(_setup(entry.speed), entry.commands)


def stream_summary(rows):
    out = {}
    for key in ("explicit2", "explicit3", "scalar2", "scalar3"):
        failures = Counter()
        errors = {k: 0.0 for k in LIMIT}
        count = 0
        for r in rows:
            case = r["candidates"][key]
            count += int(case["admitted"])
            for source, check in (("refinement", r["refinement"]),
                                  ("time_step", case["resolution"]),
                                  ("fine", case["against_fine"]),
                                  ("dense_fine", case["dense_against_fine"]),
                                  ("dense_resolution",
                                   case["dense_resolution"]),
                                  ("paired", case["same_solver_input"]),
                                  ("rotors", case["explicit_comparison"])):
                failures.update(f"{source}:{k}" for k in check["failures"])
            for k in errors:
                errors[k] = max(errors[k], case["resolution"]["errors"][k])
        out[key] = dict(windows=len(rows), admitted=count,
                        failure_counts=dict(failures), max_errors=errors)
    return out


def regression(args):
    group = entries(args.archive, args.replay, args.log, args.stream)
    rows = parallel(_preflight if args.stream else _score, group, args.jobs)
    out = dict(environment=environment(), code_sha256=checksum(__file__),
               mode="causal_1998ms" if args.stream else "offline_2000ms",
               torque_per_decel=_CONVERSION, fit="frozen training laps",
               threshold=LIMIT)
    for label, fixed in (("all", False), ("original_matched", True)):
        ix = [i for i, e in enumerate(group) if e.matched or not fixed]
        subset = [rows[i] for i in ix]
        if args.stream:
            out[label] = stream_summary(subset)
        else:
            out[label] = _aggregate(subset, [group[i].lap for i in ix])
    return out


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
