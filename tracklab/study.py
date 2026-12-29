"""Offline synthetic vehicle checks. Keep failed configurations visible."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from . import alignment, circuit, geometry, legacy
from .validation import (CASES, HEALTH, LIMIT, SAME, STRESS, resolution, run,
                         scenario)
from .vehicle import PERIOD, Setup, build


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment():
    """Record compiled and source identities without local device IDs."""
    root = Path(__file__).resolve().parents[1]
    manifest = {}
    for directory, suffixes in (("cpp/solvcon/multibody", ("cpp", "hpp")),
                                ("solvcon/multibody/suspension", ("py",))):
        for ext in suffixes:
            for p in sorted((root / directory).rglob(f"*.{ext}")):
                manifest[str(p.relative_to(root))] = checksum(p)
    for name in ("vehicle", "geometry", "validation", "alignment",
                 "study", "legacy", "circuit", "lapcheck"):
        path = root / "tracklab" / f"{name}.py"
        manifest[str(path.relative_to(root))] = checksum(path)
    native = sys.modules.get("_solvcon") or sys.modules["solvcon._solvcon"]
    lib = Path(native.__file__).resolve()
    if root not in lib.parents:
        raise RuntimeError("a different checkout supplied the native module")
    thp = Path("/sys/kernel/mm/transparent_hugepage/enabled")
    info = Path("/proc/cpuinfo")
    cpu = platform.processor()
    if info.is_file():
        cpu = next((x.split(":", 1)[1].strip()
                    for x in info.read_text().splitlines()
                    if x.startswith("model name")), cpu)
    return dict(
        native_sha256=checksum(lib),
        sources_sha256=hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        platform=platform.platform(), processor=cpu,
        thp=thp.read_text().strip() if thp.is_file() else None,
        compiler=subprocess.check_output(
            ["c++", "--version"], text=True).splitlines()[0],
        python=platform.python_version(), numpy=np.__version__,
        extension=lib.name,
    )


def parallel(fn, items, jobs):
    if not 1 <= jobs <= 16:
        raise ValueError("jobs must be in [1,16]")
    if jobs == 1:
        return list(map(fn, items))
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(jobs, mp_context=context) as pool:
        return list(pool.map(fn, items))


def stopping(s):
    """Separate a body-speed sign change from sustained rest after braking."""
    speed = s["speed"]
    moving = np.flatnonzero(abs(speed) > 1.0)
    if not moving.size:
        return {}
    start = moving[-1]
    direction = math.copysign(1, speed[start])
    along = direction * speed
    x = s["position"][:, 0]
    reverse = np.flatnonzero(along[start:] <= 0)
    out = {}
    if reverse.size:
        i = start + reverse[0]
        q = along[i - 1] / (along[i - 1] - along[i])
        path = direction * x[i - 1:]
        out["zero_crossing"] = dict(
            time_s=float((i - 1 + q) * PERIOD),
            x_m=float(x[i - 1] + q * (x[i] - x[i - 1])),
            rebound_m_s=float(-along[i:].min()),
            retreat_x_m=float((np.maximum.accumulate(path) - path).max()),
        )
    slow = ((np.linalg.norm(s["velocity"], axis=1) < 0.01)
            & (abs(s["omega"]).max(axis=1) < 1e-5))
    last_motion = np.flatnonzero(~slow)
    i = int(last_motion[-1]) + 1 if last_motion.size else 0
    if (len(slow) - 1 - i) * PERIOD >= 0.5:
        out["settled"] = dict(
            time_s=i * PERIOD, duration_s=(len(slow) - i - 1) * PERIOD,
            x_m=float(x[i]), delta_x_m=float(x[i] - x[0]),
            max_wheel_rate_rad_s=float(abs(s["omega"][i:]).max()),
            max_body_speed_m_s=float(np.linalg.norm(
                s["velocity"][i:], axis=1).max()),
        )
    return out


def summarize(name, setup, commands, *, on_snapshot=None):
    trace = run(setup, commands, on_snapshot=on_snapshot)
    out = trace.summary
    s = trace.series
    if name in ("abs", "lock", "split", "split_step", "shift", "reverse"):
        out.update(stopping(s))
        locked = abs(s["omega"]) < 1e-4
        moving = abs(s["speed"]) > 2
        out["locked_above_2m_s"] = np.count_nonzero(
            locked[moving], axis=0).tolist()
    if name == "parking":
        end = 1200
        out["park_end_speed_m_s"] = float(s["speed"][end])
        out["park_delta_m"] = float(
            s["position"][end, 0] - s["position"][0, 0])
        out["held_force_n"] = float(s["fx"][end].sum())
        out["downslope_weight_n"] = out["end"]["mass"] * 9.81 * math.sin(
            setup.slope)
    return out


def _case(args):
    name, changes, mode = args
    setup, commands = scenario(name)
    setup = replace(setup, **changes)
    if mode == "resolution":
        return resolution(setup, commands)
    return summarize(name, setup, commands)


def audit_matrices():
    """Exercise vehicle loads and unit brake reactions on actual matrices."""
    results = {}
    for scalar in (False, True):
        for stopped in (False, True):
            car = build(Setup(speed=0 if stopped else 18, stations=9,
                              scalar=scalar, audit=True))
            s = car.step(brake=0.5, steer=0.38, frames=40)
            key = f"{s['bodies']}/" + ("park" if stopped else "roll")
            results[key] = {k: s[k] for k in (
                "residual", "solver_difference", "order", "bodies",
                "evaluations", "systems", "solves", "dof", "mass")}
    return results


def _lap(spec):
    scalar, stations = spec
    return circuit.lap(Setup(road="circuit", speed=9, rpm=4100,
                             scalar=scalar, stations=stations))


def suite(jobs=1):
    profiles = ("street", "hybrid", "cup")
    tasks = {k: (k, {}, "scenario") for k in CASES}
    for profile in ("street", "cup"):
        for case in ("turn", "abs", "kerb"):
            tasks[f"{profile}_{case}"] = (
                case, dict(profile=profile), "scenario")
    for n in (1, 3):
        tasks[f"kerb_{n}"] = ("kerb", dict(stations=n), "scenario")
    tasks["turn_open"] = ("turn", dict(lsd=False), "scenario")
    tasks["lock_full_length"] = (
        "lock", dict(low_speed_scale=1.0), "scenario")
    tasks["lock_original_damping"] = (
        "lock", dict(low_speed_damping=1600.0, low_speed_scale=1), "scenario")
    tasks["split_step"] = ("split_step", {}, "scenario")
    tasks["sine_mf"] = ("sine", dict(magic_formula=True), "scenario")
    results = parallel(_case, tasks.values(), jobs)
    return dict(environment=environment(),
                configurations={k: geometry.audit(geometry.vehicle_model(k))
                                for k in profiles},
                alignment={k: alignment.audit(k) for k in profiles},
                actual_matrices=audit_matrices(), legacy=legacy.compare(),
                scenarios=dict(zip(tasks, results, strict=True)),
                laps=parallel(_lap, [(False, 1), (False, 9), (True, 9)],
                              jobs))


def convergence(names, jobs=1):
    if not names or len(set(names)) != len(names):
        raise ValueError("specify distinct scenario names")
    if set(names) - {*CASES, *STRESS}:
        raise ValueError("choose 'all' alone or name individual cases")
    todo = [(name, {}, "resolution") for name in names]
    results = parallel(_case, todo, jobs)
    return dict(environment=environment(), thresholds=LIMIT,
                same_step=SAME, health=HEALTH,
                scenarios=dict(zip(names, results, strict=True)))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
