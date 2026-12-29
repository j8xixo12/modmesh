"""Verify a local repeat and export only the pooled suspension results."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tracklab import fixed, paired, study
from tracklab.tools import check_paired, paired_report, paired_study
from tracklab.tools import plot_paired, private_replay
from tracklab.validation import require


_RUN_FILES = ("telemetry.npz", "audit.npz", "summary.json")
_SCRIPTS = ("check_paired.py", "plot_paired.py")


def _match(first, repeat, name):
    a, b = first / name, repeat / name
    require(a.is_file() and b.is_file() and not a.samefile(b)
            and not a.is_symlink() and not b.is_symlink()
            and a.read_bytes() == b.read_bytes(),
            "expected independent, byte-identical inputs and runs")


def _first_version(repeat, sources):
    version = paired_study.identity(repeat)
    if sources is None:
        return version
    with ZipFile(sources) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate source names")
        files = {n: sha256(archive.read(n)).hexdigest() for n in names
                 if n.startswith("tracklab/") and n.count("/") == 1
                 and (n.endswith(".py") or n == "tracklab/lab")}
        require(sha256(archive.read("tracklab/tools/paired_study.py"))
                .hexdigest() == version["collector"], "different collector")
    require(len(files) == version["build"]["tracklab_file_count"],
            "incomplete first source set")
    version["build"]["tracklab_sha256"] = sha256(
        json.dumps(files, sort_keys=True).encode()).hexdigest()
    return version


def compare(first, repeat, *, first_sources=None):
    """Recompute the repeat and check all three files for every earlier run."""
    for name in ("commands.json", "receipt.json"):
        _match(first, repeat, name)
    data = paired_report.report(repeat, repeat / "study")
    check_paired.check(data)
    windows = fixed.load(first)
    a, b = first / "study", repeat / "study"
    version = _first_version(repeat, first_sources)
    receipts = paired_report._verify_study(
        a, windows, version, paired_study.LEVELS)
    require(receipts == paired_report._json(b / "complete.json")["receipts"],
            "different collection receipts")
    for i, digest in enumerate(receipts, 1):
        folder = Path(f"w{i:02}")
        require(study.checksum(a / folder / "files.json") == digest,
                "damaged first collection")
        for n in paired_study.LEVELS:
            for tag in paired.SETTINGS:
                for name in _RUN_FILES:
                    _match(a, b, folder / f"{tag}_{n}" / name)
    return data


def write(data, output):
    """Generate the chart from the checked fields in the new package."""
    require(not output.exists() and not output.is_symlink(), "output exists")
    check_paired.check(data)
    tools = Path(__file__).parent
    files = {name: (tools / name).read_bytes() for name in _SCRIPTS}
    files["README.md"] = (tools / "paired_results.md").read_bytes()
    with TemporaryDirectory(dir=output.parent) as folder:
        summary = Path(folder) / "summary.json"
        chart = Path(folder) / "suspension.png"
        fixed.write_json(summary, data)
        plot_paired.plot(summary, chart)
        files[summary.name] = summary.read_bytes()
        files[chart.name] = chart.read_bytes()
    files["SHA256SUMS"] = "".join(
        f"{sha256(blob).hexdigest()}  {name}\n"
        for name, blob in sorted(files.items())).encode("ascii")
    with ZipFile(output, "x") as archive:
        for name, blob in sorted(files.items()):
            archive.writestr(ZipInfo(name), blob, compress_type=ZIP_DEFLATED)
    with ZipFile(output) as archive:
        require(archive.namelist() == sorted(files)
                and all(archive.read(n) == v for n, v in files.items()),
                "bundle round trip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "repeat", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--first-sources", type=Path,
                        help="local source ZIP for the earlier revision")
    args = parser.parse_args()
    private_replay.protect()
    report = compare(args.first, args.repeat, first_sources=args.first_sources)
    write(report, args.output)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
