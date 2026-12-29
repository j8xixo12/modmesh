"""Run and recheck serial 3 ms measurements in a new private directory.

Use ``taskset -c 6 tracklab/lab py -m tracklab.timing NEW --checks DIR``.
For the causal stream, also supply --archive, --replay and --log. The local
receipts include window order and relative clocks. Only the grouped summaries
are suitable for sharing. Recompute them with ``--verify`` in place of
``--checks DIR``. No device is opened by this experiment.
"""

import argparse
from dataclasses import replace
import itertools
import json
import os
from pathlib import Path

import numpy as np

from . import (clocks, endurance, host, mockcheck, provenance, recording,
               study, ticks, timing_summary, validation, vehicle)
from .validation import require


_SYNTHETIC = {"sine": (12, 1000), "parking": (4, 1600), "turn": (4, 450)}
_BOOL = (False, True)
_NAMES = ("explicit2", "scalar2", "explicit3", "scalar3")
_HOST = ("affinity", "scheduler", "nice", "kernel", "os", "driver",
         "governor", "energy_preference", "smt_siblings", "boost",
         "threadpools", "thread_env", "environment", "build")


def _write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _load(path):
    with path.open() as stream:
        return json.load(stream)


def _admit_comparison(check, limits):
    require(check['ok'] is True and not check['failures']
            and not check['discrete_differences'] and check['limits'] == limits
            and all(0 <= check['errors'][k] < v for k, v in limits.items()),
            "numerical comparison failed")


def _admit(test, names):
    _admit_comparison(test["refinement"], validation.LIMIT)
    for name in names:
        case = test["candidates"][name]
        require(case["admitted"] is True, f"{name} was not admitted")
        _admit_comparison(case["same_solver_input"], validation.SAME)
        for k in ("resolution", "against_fine", "dense_resolution",
                  "dense_against_fine", "explicit_comparison"):
            _admit_comparison(case[k], validation.LIMIT)


def _check_run(summary, setup, frames):
    require(summary["frames"] == frames > 0
            and summary["scalar"] is setup.scalar
            and summary["schur"] is setup.schur
            and summary["substeps"] == setup.substeps
            and summary["road"] == setup.road
            and summary["stations"] == setup.stations,
            "numerical run configuration mismatch")
    require(not summary["health_failures"]
            and all(0 <= summary["peaks"][k] < v
                    for k, v in validation.HEALTH.items()),
            "unhealthy numerical run")
    validation.check_clock(summary["end"], frames, setup)


def _preflight(checks, stream):
    env = study.environment()
    files = {}

    def report(name):
        path = checks / f"{name}.json"
        data = _load(path)
        require(data["environment"] == env, f"{name} version mismatch")
        files[name] = study.checksum(path)
        return data

    data = report("convergence")
    require(data["thresholds"] == validation.LIMIT
            and data["same_step"] == validation.SAME
            and data["health"] == validation.HEALTH, "changed thresholds")
    for name, (_, frames) in _SYNTHETIC.items():
        case = data["scenarios"][name]
        require(case["reference_valid"] is True, "invalid reference")
        names = _NAMES if name == "sine" else ("scalar3",)
        _admit(case, names)
        base, _ = validation.scenario(name)
        for key, n in (("reference", 12), ("fine", 24)):
            _check_run(case[key], replace(base, schur=False, substeps=n),
                       frames)
        for model in names:
            setup, _, _ = _workload(name, 0, model + "_schur", [])
            _check_run(case["candidates"][model]["summary"], setup, frames)
    laps = report("lapcheck")
    fixed = laps["fixed_commands"]
    _admit(fixed, ("scalar3",))
    require(fixed["command_source"] == "explicit3"
            and laps["closed_loop"]["explicit3"]["ok"] is True
            and laps["closed_loop"]["explicit3"]["summary"]["steps"]
            == fixed["command_frames"], "invalid command source")
    for name, n, scalar, schur in (
            ("dense12", 12, False, False), ("dense24", 24, False, False),
            ("explicit3", 3, False, True), ("scalar3", 3, True, True),
            ("scalar3_dense", 3, True, False)):
        run = fixed["runs"][name]
        setup = replace(mockcheck._SETUP, substeps=n, scalar=scalar,
                        schur=schur)
        require(run["ok"] is True, "invalid fixed-command run")
        _check_run(run["summary"], setup, fixed["command_frames"])
    require(laps["closed_loop"]["scalar3"]["ok"] is True
            and laps["configurations"]["scalar3"] == dict(
                substeps=3, schur=True, scalar=True)
            and laps["start"] == dict(road="circuit", stations=9,
                                      speed_m_s=9.0, rpm=4100.0),
            "closed-loop configuration not admitted")
    if stream:
        data = report("stream")
        require(data["mode"] == "causal_1998ms"
                and data["threshold"] == validation.LIMIT
                and data["code_sha256"] == study.checksum(recording.__file__),
                "unexpected stream adapter")
        for group, size in (("all", 22), ("original_matched", 18)):
            for name in _NAMES:
                r = data[group][name]
                require(r["windows"] == r["admitted"] == size
                        and not r["failure_counts"]
                        and all(0 <= r["max_errors"][k] < v
                                for k, v in validation.LIMIT.items()),
                        "incomplete causal preflight")
    return files


def _rotate(options, start):
    n = start % len(options)
    return options[n:] + options[:n]


def _schedule(case):
    """Yield window, round, solver configuration and clock in run order."""
    if case == "stream":
        slots = list(itertools.product((2, 3), _BOOL))
        for p in range(4):
            indices = range(22) if p % 2 == 0 else reversed(range(22))
            for i in indices:
                for n, paced in _rotate(slots, i + p):
                    yield i, p, n, paced
    else:
        configs = _NAMES if case == "sine" else ("scalar3",)
        solvers = ("dense", "schur") if case == "sine" else ("schur",)
        for p in range(_SYNTHETIC[case][0]):
            # Keep each solver pair adjacent and balance both run orders.
            order = _rotate(_BOOL, p // 2 if case == "sine" else p)
            for name in _rotate(configs, p):
                for paced in order:
                    first = p + p // 4 + int(paced)
                    for solver in _rotate(solvers, first):
                        yield 0, p, f"{name}_{solver}", paced


def _workload(case, index, model, entries):
    if case == "stream":
        item = entries[index]
        config = replace(recording._setup(item.speed),
                         substeps=model, scalar=True)
        return config, item.commands, item.generate
    initial, commands = validation.scenario(case)
    config = replace(initial, scalar=model.startswith("scalar"),
                     substeps=int(model.split("_")[0][-1]),
                     schur=model.endswith("_schur"))
    generate = validation.sine if case == "sine" else commands.__getitem__
    return config, commands, generate


def _reference(setup, commands):
    """Warm the configuration and publish the untimed reference trajectory."""
    runner = vehicle.build(setup)
    validation.check_publication(runner.snapshot(), 0, setup)
    expected = []
    for command in commands:
        state = runner.step(**command)
        state["coordinates"] = tuple(runner.coordinates(include_twist=True))
        expected.append(state)
    ticks.check(setup, commands, expected)
    return expected


def _collect(directory, case, entries):
    refs = {}
    plan = list(_schedule(case))
    frames = 666 if case == "stream" else _SYNTHETIC[case][1]
    for i, _, model, _ in plan:
        if (i, model) not in refs:
            setup, commands, generate = _workload(case, i, model, entries)
            require(len(commands) == frames and callable(generate),
                    "invalid workload")
            refs[i, model] = (setup, commands, generate,
                              _reference(setup, commands))
    path = directory / "runs.npy"
    runs = np.lib.format.open_memmap(
        path, mode="w+", dtype="int64", shape=(len(plan), frames, 3))
    runs.fill(-1)
    failures = 0
    with (directory / "runs.jsonl").open('x') as log:
        for index, key in enumerate(plan):
            i, _, model, paced = key
            setup, commands, generate, expected = refs[i, model]
            rows = ticks.buffer(frames)
            try:
                _, snapshots = ticks.collect(
                    setup, commands, paced=paced, generate=generate,
                    full=True, rows=rows)
                ticks.check(setup, commands, snapshots, expected)
                del snapshots
                clocks._runs([rows], frames)
            except (ValueError, RuntimeError) as exc:
                failures += 1
                _write(directory / f"failure-{index}.json",
                       dict(key=key, failure=type(exc).__name__,
                            reason=str(exc)))
                continue
            finally:
                runs[index] = rows
                runs.flush()
            print(json.dumps(key), file=log, flush=True)
    require(not failures, f"{failures} failed runs in {case}")


def _summary(directory, case):
    if case == "endurance":
        arrays = endurance.read(directory)
        require(len(arrays["free"]) == endurance.FRAMES,
                "wrong endurance duration")
        reports = {k: _load(directory / (k + ".json"))
                   for k in endurance.MODES}
        return endurance.summarize(arrays, reports)
    plan = list(_schedule(case))
    with (directory / "runs.jsonl").open() as stream:
        done = [tuple(json.loads(line)) for line in stream]
    require(done == plan, "missing or reordered timing receipts")
    raw = np.load(directory / "runs.npy", allow_pickle=False, mmap_mode="r")
    runs = dict(zip(plan, raw, strict=True))
    require(len(runs) == len(plan), "duplicate timing receipt")
    if case == "stream":
        return timing_summary.grouped(runs, _load(directory / "matched.json"))
    rounds, frames = _SYNTHETIC[case]

    def series(key, paced):
        return [runs[0, p, key, paced] for p in range(rounds)]

    results = {}
    for model in sorted({key[2] for key in plan}):
        results[model] = timing_summary.repetition(
            series(model, False), series(model, True), frames=frames)
    ratios = {}
    if case == "sine":
        for name in _NAMES:
            ratios[name] = clocks.paired_speedup(
                series(name + "_dense", False), series(name + "_schur", False))
    return dict(configurations=results, dense_over_schur=ratios)


def _files(directory):
    return {p.name: study.checksum(p) for p in directory.iterdir()
            if p.is_file() and p.name != "result.json"}


def _host():
    meta = host.require_serial()
    require(meta["scheduler"] == meta["nice"] == 0
            and all(meta[k] is not None for k in _HOST),
            "unexpected scheduler or missing host metadata")
    return meta


def _run(directory, case, entries, initial):
    directory.mkdir(mode=0o700)
    _write(directory / "before.json", _host())
    if case == "endurance":
        endurance.collect(directory)
    else:
        if case == "stream":
            _write(directory / "matched.json", [e.matched for e in entries])
        _collect(directory, case, entries)
    after = _host()
    _write(directory / "after.json", after)
    for stamp in (_load(directory / "before.json"), after):
        require(all(stamp[k] == initial["host"][k] for k in _HOST),
                "timing environment changed")
    require(provenance.verify() == initial["build"], "sources changed")
    _write(directory / "result.json",
           dict(summary=_summary(directory, case), files=_files(directory)))


def verify(directory):
    """Recompute the summaries from the recorded order and raw local clocks."""
    manifest = _load(directory / "complete.json")
    require(manifest["initial"] == study.checksum(directory / "initial.json"),
            "initial timing evidence changed")
    initial = _load(directory / "initial.json")
    cases = [*_SYNTHETIC, "endurance"]
    if "stream" in initial["admission"]:
        cases.append("stream")
    require(set(manifest["results"]) == set(cases), "missing workload")
    for case in cases:
        part = directory / case
        result = _load(part / "result.json")
        require(manifest["results"][case] == study.checksum(
            part / "result.json") and result["files"] == _files(part)
            and result["summary"] == _summary(part, case),
            f"invalid timing results: {case}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checks", type=Path)
    source.add_argument("--verify", action="store_true")
    for key in ("archive", "replay", "log"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args(argv)
    root = args.directory
    files = args.archive, args.replay, args.log
    if any(files) and (not all(files) or args.verify):
        parser.error("use --archive, --replay and --log with --checks")
    if args.verify:
        verify(root)
        return 0
    require(not os.path.lexists(root), "use a new measurement directory")
    initial = dict(host=_host(), build=provenance.verify(),
                   environment=study.environment(),
                   admission=_preflight(args.checks, all(files)))
    entries = recording.entries(*files, stream=True) if all(files) else []
    cases = [*_SYNTHETIC]
    if entries:
        cases.append("stream")
    cases.append("endurance")
    root.mkdir(mode=0o700)
    _write(root / "initial.json", initial)
    results = {}
    for case in cases:
        try:
            _run(root / case, case, entries, initial)
        except (OSError, ValueError, RuntimeError) as exc:
            _write(root / (case + ".error.json"),
                   dict(failure=type(exc).__name__, reason=str(exc)))
            continue
        results[case] = study.checksum(root / case / "result.json")
    require(set(results) == set(cases), "incomplete measurement; see errors")
    require(_preflight(args.checks, bool(entries)) == initial["admission"],
            "admission evidence changed")
    _write(root / "complete.json", dict(
        initial=study.checksum(root / "initial.json"), results=results))
    verify(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
