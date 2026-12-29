"""Collect offline synthetic rig reports in a new directory."""

import argparse
import json
from pathlib import Path
import sys

from . import (axlerig, differential, fastwheel, handling, hardpoints,
               provenance, skidpad, study, tirerig)


def _write_json(path, value):
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x") as stream:
        stream.write(text)


def _sources():
    root = Path(__file__).resolve().parent
    return {path.name: study.checksum(path)
            for path in sorted(root.glob("*.py"))}


def run(directory, jobs=1):
    if not 1 <= jobs <= 16:
        raise ValueError("jobs must be in [1,16]")
    directory = Path(directory)
    directory.mkdir()
    manifest = {
        "status": "incomplete",
        "description": "Synthetic studies, not physical validation.",
        "items": {},
    }
    manifest_path = directory / "manifest.json"

    def save():
        temporary = directory / "manifest.tmp"
        _write_json(temporary, manifest)
        temporary.replace(manifest_path)

    def collect(name, function, suffix="json"):
        path = directory / f"{name}.{suffix}"
        try:
            if suffix == "json":
                _write_json(path, function())
            else:
                function(path)
            manifest["items"][name] = {
                "status": "complete", "file": path.name,
                "sha256": study.checksum(path),
            }
        except Exception as exc:
            manifest["items"][name] = {
                "status": "failed", "error": f"{type(exc).__name__}: {exc}",
            }
            if path.is_file():
                manifest["items"][name]["partial_file"] = path.name
                manifest["items"][name]["sha256"] = study.checksum(path)
        save()

    save()
    collect("sources", _sources)
    collect("environment", study.environment)
    collect("provenance", provenance.verify)
    collect("tirerig", tirerig.audit)
    collect("fastwheel", fastwheel.audit)
    for profile in ("street", "hybrid", "cup"):
        collect("axlerig_" + profile, lambda: axlerig.audit(profile))
    collect("handling", lambda: handling.audit(jobs))
    collect("differential", lambda: differential.audit(jobs))
    collect("skidpad", lambda: skidpad.audit(jobs))
    collect("hardpoints", hardpoints.coordinates)
    collect("hardpoints_drawing", hardpoints.draw, suffix="png")
    if all(item["status"] == "complete"
           for item in manifest["items"].values()):
        manifest["status"] = "complete"
    save()
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        result = run(args.directory, args.jobs)
    except (OSError, ValueError) as exc:
        print(f"rigs: {exc}", file=sys.stderr)
        return 1
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
