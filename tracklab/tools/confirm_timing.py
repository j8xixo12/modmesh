"""Repeat the balanced sine and circuit blocks on the original host."""

import argparse
import os
from pathlib import Path

from tracklab import timing
from tracklab.validation import require


CASES = ("sine", "endurance")


def _receipt(directory, original):
    checksum = timing.study.checksum
    return dict(initial=checksum(original / "initial.json"),
                results={k: checksum(directory / k / "result.json")
                         for k in CASES})


def verify(directory, original):
    receipt = timing._load(directory / "complete.json")
    first = timing._load(original / "initial.json")
    require(receipt == _receipt(directory, original), "repeat identity")
    for case in CASES:
        folder = directory / case
        result = timing._load(folder / "result.json")
        require(result["files"] == timing._files(folder)
                and result["summary"] == timing._summary(folder, case),
                f"{case} repeat receipts")
        for when in ("before", "after"):
            host = timing._load(folder / f"{when}.json")
            require(all(host[k] == first["host"][k] for k in timing._HOST),
                    "different original and repeat hosts")
    initial = timing.endurance.read(original / "endurance")
    repeated = timing.endurance.read(directory / "endurance")
    require(timing.np.array_equal(initial["free_digest"],
                                  repeated["free_digest"]),
            "different circuit publications across batches")


def repeat(directory, original):
    require(not os.path.lexists(directory), "repeat path must be new")
    timing.verify(original)
    first = timing._load(original / "initial.json")
    host = timing._host()
    for key in timing._HOST:
        require(host[key] == first["host"][key], f"host changed: {key}")
    require(timing.provenance.verify() == first["build"]
            and timing.study.environment() == first["environment"]
            and timing._preflight(original.parent, True) == first["admission"],
            "setup changed before the repeat")
    directory.mkdir(mode=0o700)
    for case in CASES:
        timing._run(directory / case, case, [], first)
    timing._write(directory / "complete.json", _receipt(directory, original))
    verify(directory, original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (verify if args.verify else repeat)(args.directory, args.original)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
