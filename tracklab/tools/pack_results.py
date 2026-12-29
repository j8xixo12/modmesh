"""Produce the portable report bundle from the local accepted receipts."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from tracklab import study, timing
from tracklab.tools import check_results as check
from tracklab.tools import confirm_timing
from tracklab.validation import require


def _save(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


def _ideal_reader(finish, period):
    """Count adjacent equal reads at 120 Hz over the simulated interval."""
    # Thirds of a nanosecond give exact frame periods. A pair can start
    # in [available, next_available - frame), including the initial state.
    frame = 25_000_000
    due = np.arange(1, len(finish) + 1, dtype="int64") * period
    ready = np.maximum(due, finish)
    edges = np.r_[0, ready[ready < due[-1]], due[-1]]
    gaps = np.diff(edges)
    indices = np.flatnonzero(gaps * 3 > frame)
    events = {0: 0}
    pairs = 0
    for i in indices:
        left = 3 * int(edges[i])
        right = 3 * int(edges[i + 1]) - frame
        pairs += right // frame - left // frame
        for edge, delta in ((left, 1), (right, -1)):
            phase = edge % frame
            events[phase] = events.get(phase, 0) + delta
    counts = []
    for phase in sorted(events):
        pairs += events[phase]
        counts.append(pairs)
    return dict(gap_ns=int(gaps.max()), gaps_over_frame=len(indices),
                min_pairs=min(counts), max_pairs=max(counts))


def _delivery(directory):
    """Decompose the worst synthetic circuit slot and count deadline misses."""
    with np.load(directory / "paced.npz", allow_pickle=False) as data:
        start, finish, cpu = data["rows"].T
    period = timing.clocks._PERIOD_NS
    release = np.arange(len(start), dtype="int64") * period
    lag = start - release
    service = finish - start
    elapsed = finish - release
    worst = int(np.argmax(elapsed))
    return dict(
        ideal_reader_120hz=_ideal_reader(finish, period),
        started_after_deadline=int(np.count_nonzero(lag > period)),
        wall_over_budget=int(np.count_nonzero(service > period)),
        cpu_over_budget=int(np.count_nonzero(cpu > period)),
        late_with_short_service=int(np.count_nonzero(
            (elapsed > period) & (service <= period))),
        worst_slot_ns=dict(start_lag=int(lag[worst]), wall=int(service[worst]),
                           cpu=int(cpu[worst]), elapsed=int(elapsed[worst])),
    )


def _timings(clocks, repeat):
    timing.verify(clocks)
    confirm_timing.verify(repeat, clocks)
    initial = check._read(clocks / "initial.json")
    results = {}
    for name in ("sine", "turn", "parking", "stream", "endurance"):
        folder = clocks / name
        for when in ("before", "after"):
            meta = check._read(folder / f"{when}.json")
            require(all(meta[k] == initial["host"][k] for k in timing._HOST),
                    "changed measurement conditions")
        results[name] = check._read(folder / "result.json")["summary"]
    for name in confirm_timing.CASES:
        report = check._read(repeat / name / "result.json")
        results[name + "_repeat"] = report["summary"]
    for key, folder in (("endurance", clocks), ("endurance_repeat", repeat)):
        results[key]["delivery"] = _delivery(folder / "endurance")
    return results, initial


def _versions(root, initial, rigs):
    with ZipFile(root / "timing-local-sources.zip") as archive:
        manifest = json.loads(archive.read("manifest.json"))
        sources = {k: v for k, v in manifest["files"].items()
                   if k.startswith("tracklab/") and k.count("/") == 1
                   and (k.endswith(".py") or k == "tracklab/lab")}
        for name, digest in sources.items():
            require(hashlib.sha256(archive.read(name)).hexdigest()
                    == digest, "archived source mismatch")
    rig_sources = {"tracklab/" + k: v
                   for k, v in check._read(rigs / "sources.json").items()}
    rig_sources["tracklab/lab"] = sources["tracklab/lab"]
    require(check._read(rigs / "environment.json") == initial["environment"],
            "rig environment mismatch")
    keys = ("affinity", "scheduler", "nice", "driver", "governor", "boost",
            "energy_preference", "smt_siblings", "threadpools", "thread_env",
            "build", "os", "kernel", "threadpoolctl_version")
    return dict(
        base=manifest["base"], admission=initial["admission"],
        environment=initial["environment"],
        host={k: initial["host"][k] for k in keys},
        timing=dict(sources=sources, build=initial["build"]),
        rigs=dict(sources=rig_sources, build=check._read(
            rigs / "provenance.json")))


def _rigs(source, target):
    manifest = check._read(source / "manifest.json")
    require(manifest["status"] == "complete", "incomplete rig run")
    target.mkdir()
    for key in sorted(check.RIGS | {"hardpoints_drawing", "sources",
                                    "provenance", "environment"}):
        drawing = key == "hardpoints_drawing"
        name = key + (".png" if drawing else ".json")
        row = manifest["items"][key]
        require(row["file"] == name and row["status"] == "complete"
                and row["sha256"] == study.checksum(source / name),
                f"rig receipt: {key}")
        if key in check.RIGS or drawing:
            dest = "hardpoints.png" if drawing else name
            copyfile(source / name, target / dest)


def _prepare(stage, root, repeat, rigs):
    tools = Path(__file__).parent
    for script in ("check_results.py", "plot_results.py"):
        copyfile(tools / script, stage / script)
    copyfile(tools / "results.md", stage / "README.md")
    for key in check.REPORTS - {"timing", "versions"}:
        name = key + ".json"
        copyfile(root / name, stage / name)
    _rigs(rigs, stage / "rigs")
    data, initial = _timings(root / "clocks", repeat)
    _save(stage / "timing.json", data)
    _save(stage / "versions.json", _versions(root, initial, rigs))
    _save(stage / "manifest.json",
          {k: study.checksum(stage / k) for k in check.FILES})
    check.verify(stage)


def pack(root, repeat, rigs, output):
    require(not output.exists() and not output.is_symlink(),
            "use a new bundle path")
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work)
        _prepare(stage, root, repeat, rigs)
        names = sorted(check.FILES | {"manifest.json"})
        with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
            for name in names:
                archive.write(stage / name, name)
        with ZipFile(output) as archive:
            require(archive.namelist() == names and all(
                archive.read(k) == (stage / k).read_bytes() for k in names),
                "bundle round trip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "repeat", "rigs", "output"):
        parser.add_argument(key, type=Path)
    pack(**vars(parser.parse_args()))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
