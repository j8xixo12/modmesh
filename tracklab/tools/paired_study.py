"""Collect private fixed-command A/B trajectories and numerical references."""

import argparse
from dataclasses import asdict
import os
from pathlib import Path

import numpy as np

from tracklab import fixed, host, paired, provenance, study, validation
from tracklab.vehicle import TIRE_OPTIONS


LEVELS = (3, 12, 24)


def identity(inputs):
    return dict(commands=study.checksum(inputs / "commands.json"),
                collector=study.checksum(Path(__file__)),
                build=provenance.verify(), environment=study.environment())


def configuration(w, level):
    return {k: v for k, v in asdict(w.setup(level)).items()
            if k not in ("speed", "rpm", *TIRE_OPTIONS)}


def _save(folder, capture):
    folder.mkdir(mode=0o700)
    trace = capture.trace
    arrays = trace.series
    capture.telemetry.save(folder / "telemetry.npz")
    extra = {k: arrays[k] for k in
             ("velocity", "abs_mode", "lifts", "landings", "kpc_torque")}
    with (folder / "audit.npz").open("xb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        np.savez(stream, initial=arrays["state"][0], **extra)
    fixed.write_json(folder / "summary.json", trace.summary)
    return {p.name: study.checksum(p) for p in folder.iterdir()}


def _case(item):
    folder, w, levels = item
    folder.mkdir(mode=0o700)
    files = {}
    for level in levels:
        baseline = None
        for label, factors in paired.SETTINGS.items():
            key = f"{label}_{level}"
            try:
                capture = paired.replay(w, factors, level)
                if label == "base":
                    baseline = capture
                if baseline is not None:
                    paired.check_pair(baseline, capture)
                files[key] = _save(folder / key, capture)
            except (RuntimeError, ValueError, ArithmeticError) as exc:
                files[key] = {"failure": str(exc)}
    fixed.write_json(folder / "files.json", files)
    return study.checksum(folder / "files.json"), sum(
        "failure" in info for info in files.values())


def collect(inputs, output, jobs, *, finer=False):
    windows = fixed.load(inputs)
    levels = (48,) if finer else LEVELS
    version = identity(inputs)
    host_info = host.describe()
    validation.require(
        1 <= jobs <= 16 and host_info["threadpools"]
        and all(pool["num_threads"] == 1 for pool in host_info["threadpools"]),
        "expected single-threaded numeric libraries and 1-16 jobs")
    output.mkdir(mode=0o700)
    fixed.write_json(output / "study.json", dict(
        version=version, host=host_info, jobs=jobs, levels=levels,
        frames=fixed.FRAMES, windows=len(windows),
        order=list(paired.SETTINGS), limits=validation.LIMIT,
        settings={k: paired.rate_settings(v)
                  for k, v in paired.SETTINGS.items()},
        setups=[configuration(windows[0], n) for n in levels],
        launch_fields=["speed", "rpm"],
        score_first=paired.SCORE.start, primary="rear_load_rms_n",
        screen_n=25.0))
    items = [(output / f"w{i:02}", w, levels)
             for i, w in enumerate(windows, 1)]
    rows = study.parallel(_case, items, jobs)
    validation.require(version == identity(inputs), "study version changed")
    failures = sum(row[1] for row in rows)
    fixed.write_json(output / "complete.json", dict(
        study=study.checksum(output / "study.json"),
        receipts=[row[0] for row in rows], failures=failures))
    validation.require(not failures, "incomplete runs; see private receipts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    freeze = commands.add_parser("freeze")
    for key in ("archive", "replay", "log"):
        freeze.add_argument("--" + key, type=Path, required=True)
    freeze.add_argument("directory", type=Path)
    run = commands.add_parser("collect")
    run.add_argument("inputs", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--jobs", default=1, type=int)
    run.add_argument("--finer", action="store_true",
                     help="independent 0.0625 ms dense reference only")
    args = vars(parser.parse_args())
    if args.pop("action") == "freeze":
        fixed.freeze(**args)
    else:
        collect(**args)


if __name__ == "__main__":
    main()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
