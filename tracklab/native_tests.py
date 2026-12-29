"""Compile and run the standalone track tests against an existing build."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent.parent
TESTS = ("asphalt", "brakes", "powertrain", "schur")


def build_settings(build):
    commands = json.loads((build / "compile_commands.json").read_text())
    entries = [
        entry for entry in commands
        if entry["file"].endswith("/track/Schur.cpp")
    ]
    if len(entries) != 1:
        raise ValueError("expected one compile command for track/Schur.cpp")
    entry = entries[0]
    args = entry.get("arguments")
    if args is None:
        args = shlex.split(entry["command"])
    flags = []
    index = 1
    while index < len(args):
        arg = args[index]
        if arg == "-o":
            index += 2
            continue
        if arg not in ("-c", entry["file"]):
            flags.append(arg)
        index += 1
    cache = (build / "CMakeCache.txt").read_text().splitlines()
    blas = next(
        (line.split("=", 1)[1] for line in cache
         if line.startswith("OPENBLAS_LIB:FILEPATH=")), None
    )
    if not blas or not Path(blas).is_file():
        raise ValueError("existing build has no available OpenBLAS library")
    archive = build / "cpp/solvcon/libsolvcon_primary.a"
    if not archive.is_file():
        raise FileNotFoundError(archive)
    return args[0], flags, Path(entry["directory"]), archive, Path(blas)


def run(command, cwd):
    print("+", shlex.join(str(arg) for arg in command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default="build/rel313")
    options = parser.parse_args()
    build = Path(options.build_dir)
    if not build.is_absolute():
        build = ROOT / build
    compiler, flags, cwd, archive, blas = build_settings(build.resolve())
    sources = [ROOT / "tracklab/tests" / (name + ".cpp") for name in TESTS]
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
    schur = ROOT / "cpp/solvcon/multibody/track/Schur.cpp"
    with tempfile.TemporaryDirectory(prefix="tracklab-native-") as tmp:
        tmp = Path(tmp)
        obj = tmp / "Schur.o"
        common = [compiler, *flags, "-UNDEBUG"]
        run([*common, "-c", schur, "-o", obj], cwd)
        for source in sources:
            binary = tmp / source.stem
            run([*common, source, obj, archive, blas,
                 "-Wl,-rpath," + str(blas.parent), "-o", binary], cwd)
            run([binary], ROOT)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print("native tests failed:", exc, file=sys.stderr)
        sys.exit(1)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
