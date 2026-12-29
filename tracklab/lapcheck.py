"""Offline comparisons on the synthetic circuit."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import circuit, validation
from .study import parallel
from .vehicle import LAWS, Setup

_START = Setup(road="circuit", stations=9, speed=9.0, rpm=4100.0)
_SOURCE = "explicit3"
_REFERENCES = {f"dense{n}": replace(_START, substeps=n, schur=False)
               for n in (12, 24)}
_CANDIDATES = {
    f"{kind}{n}": replace(_START, substeps=n, scalar=kind == "scalar")
    for n in (2, 3) for kind in ("explicit", "scalar")
}
_DENSE_PAIRS = {f"{name}_dense": replace(setup, schur=False)
                for name, setup in _CANDIDATES.items()}


def _failure(exc):
    return dict(ok=False, error=f"{type(exc).__name__}: {exc}")


def _feedback(setup, *, on_command=None):
    frame = 0

    def check(s):
        nonlocal frame
        validation.check_publication(s, frame, setup)
        frame += 1

    try:
        summary = circuit.lap(setup, on_command=on_command, on_snapshot=check)
        validation.require(frame == summary["steps"] + 1,
                           "missing lap publications")
        json.dumps(summary, allow_nan=False)
    except (RuntimeError, ValueError) as exc:
        return _failure(exc)
    return dict(ok=True, summary=summary)


def _replay(task):
    setup, commands, full, path = task
    try:
        trace = validation.run(setup, commands, full=full)
        json.dumps(trace.summary, allow_nan=False)
        # Keep the aligned arrays out of the process pool's result queue.
        np.savez(path, **trace.series)
    except (RuntimeError, ValueError, OSError) as exc:
        return _failure(exc)
    return dict(ok=not trace.summary["health_failures"],
                summary=trace.summary)


def _comparison(runs, directory, test, reference, *, same=False):
    missing = [name for name in (test, reference)
               if "summary" not in runs[name]]
    if missing:
        return dict(ok=False, blocked_by=missing)

    def load(name):
        with np.load(directory / f"{name}.npz", allow_pickle=False) as arrays:
            return validation.Trace(dict(arrays), runs[name]["summary"])

    try:
        result = validation.compare(load(test), load(reference), same=same)
        json.dumps(result, allow_nan=False)
    except (RuntimeError, ValueError, OSError) as exc:
        return _failure(exc)
    return result


def _fixed_commands(commands, jobs):
    setups = {**_REFERENCES, **_CANDIDATES, **_DENSE_PAIRS}
    with TemporaryDirectory(prefix="tracklab-lapcheck-") as temp:
        directory = Path(temp)
        tasks = [(setup, commands, name not in _REFERENCES,
                  directory / f"{name}.npz") for name, setup in setups.items()]
        runs = dict(zip(setups, parallel(_replay, tasks, jobs), strict=True))

        refine = _comparison(runs, directory, "dense12", "dense24")
        candidates = {}
        for name, setup in _CANDIDATES.items():
            checks = dict(
                same_solver_input=_comparison(
                    runs, directory, name, f"{name}_dense", same=True),
                resolution=_comparison(runs, directory, name, "dense12"),
                against_fine=_comparison(runs, directory, name, "dense24"),
                dense_resolution=_comparison(
                    runs, directory, f"{name}_dense", "dense12"),
                dense_against_fine=_comparison(
                    runs, directory, f"{name}_dense", "dense24"),
            )
            if setup.scalar:
                checks["explicit_comparison"] = _comparison(
                    runs, directory, name, f"explicit{setup.substeps}")
            admitted = refine["ok"] and all(c["ok"] for c in checks.values())
            candidates[name] = dict(admitted=admitted, **checks)

    return dict(ok=all(c["admitted"] for c in candidates.values()),
                runs=runs, refinement=refine, candidates=candidates)


def thermal_study(jobs=1):
    """Replay each hot scalar feedback stream against six configurations."""
    if type(jobs) is not int or not 1 <= jobs <= 16:
        raise ValueError("jobs must be an integer in [1,16]")
    base = replace(circuit._ROLLING, scalar=True, stations=3,
                   effective_radius=True, rim=True, thermal=True)
    laws = {}
    for law in LAWS:
        start = base.with_law(law)
        commands = []
        source = _feedback(start, on_command=commands.append)
        if source["ok"] and len(commands) != source["summary"]["steps"]:
            source = dict(ok=False, error="incomplete command stream",
                          summary=source["summary"])
        digest = hashlib.sha256(json.dumps(
            commands, sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode("ascii")).hexdigest()
        meta = dict(setup=asdict(start), source=source,
                    command_source="scalar3", command_frames=len(commands),
                    command_sha256=digest, runs={}, tests={}, passed=False)
        laws[law] = meta
        if not source["ok"]:
            meta["blocked_by"] = ["scalar3"]
            continue
        setups = dict(
            explicit24_dense=replace(start, scalar=False, substeps=24,
                                     schur=False),
            explicit12_dense=replace(start, scalar=False, substeps=12,
                                     schur=False),
            scalar3=start, scalar3_dense=replace(start, schur=False),
            explicit3=replace(start, scalar=False),
            explicit3_dense=replace(start, scalar=False, schur=False))
        meta["configurations"] = {k: asdict(v) for k, v in setups.items()}
        with TemporaryDirectory(prefix="tracklab-thermal-") as temp:
            folder = Path(temp)
            tasks = [(cfg, commands, cfg.substeps == 3, folder / f"{n}.npz")
                     for n, cfg in setups.items()]
            runs = dict(zip(setups, parallel(_replay, tasks, jobs),
                            strict=True))
            meta["runs"] = runs
            checks = meta["tests"]

            def check(left, right, same=False):
                checks[f"{left}_vs_{right}"] = _comparison(
                    runs, folder, left, right, same=same)

            check("explicit12_dense", "explicit24_dense")
            check("scalar3", "explicit3")
            for method in ("scalar3", "explicit3"):
                check(method, method + "_dense", True)
                for candidate in (method, method + "_dense"):
                    for reference in ("explicit12_dense", "explicit24_dense"):
                        check(candidate, reference)
        meta["passed"] = (len(checks) == 12
                          and all(r["ok"] for r in runs.values())
                          and all(c["ok"] for c in checks.values()))
    return dict(thermal_laws=laws,
                thresholds=dict(limit=validation.LIMIT, same=validation.SAME,
                                thermal=validation.THERMAL_LIMIT,
                                thermal_same=validation.THERMAL_SAME,
                                health=validation.HEALTH),
                passed=all(m["passed"] for m in laws.values()))


def study(jobs=1):
    """Return fixed-command comparisons and separate feedback lap summaries.

    Replay the explicit three-substep Schur lap's commands from the same
    rolling start, including run-up and finish. A failed source lap blocks
    replay, but all other feedback laps still run independently.
    """
    if type(jobs) is not int or not 1 <= jobs <= 16:
        raise ValueError("jobs must be an integer in [1,16]")

    commands = []
    source = _feedback(_CANDIDATES[_SOURCE], on_command=commands.append)
    if source["ok"]:
        fixed = _fixed_commands(commands, jobs)
    else:
        fixed = dict(ok=False, blocked_by=[_SOURCE], runs={},
                     refinement=None, candidates={})
    fixed.update(command_source=_SOURCE, command_frames=len(commands))

    setups = {**_CANDIDATES, **_REFERENCES}
    others = {name: setup for name, setup in setups.items() if name != _SOURCE}
    feedback = dict(zip(others, parallel(_feedback, others.values(), jobs),
                        strict=True))
    feedback[_SOURCE] = source
    configs = {name: dict(substeps=cfg.substeps, scalar=cfg.scalar,
                          schur=cfg.schur)
               for name, cfg in {**setups, **_DENSE_PAIRS}.items()}
    return dict(
        start=dict(road=_START.road, stations=_START.stations,
                   speed_m_s=_START.speed, rpm=_START.rpm),
        configurations=configs, fixed_commands=fixed, closed_loop=feedback,
    )


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
