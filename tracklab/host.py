"""Read-only, JSON-safe metadata for single-CPU timing experiments."""

import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
import time

import threadpoolctl
from threadpoolctl import threadpool_info

from . import study


_ROOT = Path(__file__).resolve().parents[1]
_ENV = ("OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES",
        "OPENBLAS_NUM_THREADS", "OPENBLAS_DYNAMIC", "MKL_NUM_THREADS",
        "MKL_DYNAMIC", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS")


def _read(path):
    try:
        return Path(path).read_text().strip() or None
    except (OSError, UnicodeError):
        return None


def _call(fn):
    try:
        return fn()
    except (OSError, ValueError, AttributeError, RuntimeError, KeyError,
            subprocess.SubprocessError):
        return None


def _safe(value):
    if isinstance(value, str) and re.fullmatch(r"[\w.,+:\-\[\] ]*", value):
        return value
    return None


def _flags(value):
    if value is None:
        return None
    try:
        parts = shlex.split(value)
    except ValueError:
        return None
    # Paths and macro values may contain identifying information.
    return [part if (part == "-DNDEBUG" or
                     (re.fullmatch(r"-[A-Za-z0-9_+.,=-]+", part)
                      and not part.startswith(
                          ("-D", "-I", "-L", "-fdebug-prefix"))))
            else "<redacted>" for part in parts]


def _extension_matches(lib, cache, build):
    if not lib or cache.get("CMAKE_HOME_DIRECTORY") != str(_ROOT):
        return False
    target = build / "cpp/binary/pymod_solvcon"
    link = _read(target / "CMakeFiles/_solvcon.dir/link.txt")
    copy = _read(target / "CMakeFiles/_solvcon_py.dir/build.make")
    if not link or not copy:
        return False
    try:
        args = shlex.split(link)
        output = Path(args[args.index("-o") + 1])
        output = (target / output).resolve()
        if output.parent != Path(
                cache["CMAKE_LIBRARY_OUTPUT_DIRECTORY"]).resolve():
            return False
        loaded = Path(lib).resolve()
        if loaded == output:
            return output.is_file()
        for line in copy.splitlines():
            parts = shlex.split(line)
            for i in range(len(parts) - 3):
                if parts[i:i + 2] == ["-E", "copy"]:
                    src = (target / parts[i + 2]).resolve()
                    dst = (target / parts[i + 3]).resolve()
                    if (src == output and dst == loaded and src.is_file()
                            and dst.is_file()):
                        return study.checksum(src) == study.checksum(dst)
    except (OSError, ValueError, IndexError, KeyError):
        return False
    return False


def _build():
    native = sys.modules.get("_solvcon") or sys.modules.get("solvcon._solvcon")
    lib = getattr(native, "__file__", None)
    qt = getattr(native, "HAS_PILOT", False)
    version = f"{sys.version_info.major}{sys.version_info.minor}"
    build = _ROOT / "build" / f"rel{version}{'_qt' if qt else ''}"
    text = _read(build / "CMakeCache.txt")
    keys = ("CMAKE_BUILD_TYPE", "BUILD_QT", "SOLVCON_PROFILE",
            "CMAKE_CXX_COMPILER", "CMAKE_CXX_FLAGS",
            "CMAKE_CXX_FLAGS_DEBUG", "CMAKE_CXX_FLAGS_RELEASE",
            "CMAKE_CXX_FLAGS_RELWITHDEBINFO", "CMAKE_CXX_FLAGS_MINSIZEREL",
            "CMAKE_LIBRARY_OUTPUT_DIRECTORY", "CMAKE_HOME_DIRECTORY")
    cache = {}
    if text:
        for line in text.splitlines():
            if "=" in line and ":" in line.split("=", 1)[0]:
                left, value = line.split("=", 1)
                key = left.split(":", 1)[0]
                if key in keys:
                    cache[key] = value
    matches = (cache.get("BUILD_QT") == ("ON" if qt else "OFF")
               and _extension_matches(lib, cache, build))
    compiler = cache.get("CMAKE_CXX_COMPILER")
    return dict(
        cache_matches_extension_directory=matches,
        provenance=("generated link and copy targets; "
                    "source freshness unverified"),
        type=_safe(cache.get("CMAKE_BUILD_TYPE")),
        qt=_safe(cache.get("BUILD_QT")),
        profile=_safe(cache.get("SOLVCON_PROFILE")),
        compiler=_safe(Path(compiler).name) if compiler else None,
        flags={key.removeprefix("CMAKE_CXX_FLAGS").lower() or "base":
               _flags(cache.get(key)) for key in keys[4:9]},
    )


def describe():
    """Return a JSON-safe snapshot; missing optional information is None."""
    env = _call(study.environment) or {}
    affinity = _call(lambda: sorted(os.sched_getaffinity(0)))
    cpu = affinity[0] if affinity and len(affinity) == 1 else None
    base = f"/sys/devices/system/cpu/cpu{cpu}" if cpu is not None else None
    clocks = {}
    for name in ("monotonic", "perf_counter", "process_time", "thread_time",
                 "time"):
        info = _call(lambda: time.get_clock_info(name))
        clocks[name] = (dict(resolution=info.resolution,
                             monotonic=info.monotonic,
                             adjustable=info.adjustable) if info else None)
    pools = _call(threadpool_info)
    if pools is not None:
        pools = [{key: (p.get(key) if key == "num_threads"
                        else _safe(p.get(key)))
                  for key in ("user_api", "internal_api", "prefix",
                              "version", "num_threads", "threading_layer",
                              "architecture")}
                 for p in pools]
    scheduler = _call(lambda: os.sched_getscheduler(0))
    return dict(
        environment={key: _safe(env.get(key)) for key in (
            "native_sha256", "sources_sha256", "processor", "python", "numpy",
            "thp")},
        affinity=affinity, scheduler=scheduler,
        nice=_call(lambda: os.getpriority(os.PRIO_PROCESS, 0)),
        clocks=clocks, threadpools=pools,
        threadpoolctl_version=_safe(threadpoolctl.__version__),
        thread_env={key: _safe(os.environ.get(key)) for key in _ENV},
        governor=_safe(_read(base + "/cpufreq/scaling_governor"))
        if base else None,
        driver=_safe(_read(base + "/cpufreq/scaling_driver"))
        if base else None,
        energy_preference=_safe(_read(
            base + "/cpufreq/energy_performance_preference"))
        if base else None,
        frequency_khz=_safe(_read(base + "/cpufreq/scaling_cur_freq"))
        if base else None,
        smt_siblings=_safe(_read(base + "/topology/thread_siblings_list"))
        if base else None,
        boost=_read("/sys/devices/system/cpu/cpufreq/boost"),
        intel_no_turbo=_read("/sys/devices/system/cpu/intel_pstate/no_turbo"),
        load_average=_call(lambda: list(os.getloadavg())),
        kernel=_safe(platform.release()), os=_safe(platform.system()),
        build=_build(),
    )


def require_serial(cpu=6):
    """Return the snapshot or raise ValueError if serial timing is unproven."""
    data = describe()
    pools = data["threadpools"]
    build = data["build"]
    missing = []
    if data["affinity"] != [cpu]:
        missing.append("single CPU affinity")
    if (not pools or not any(p.get("user_api") == "blas" for p in pools)
            or any(p.get("user_api") not in ("blas", "openmp")
                   or type(p.get("num_threads")) is not int
                   or p["num_threads"] != 1 for p in pools)):
        missing.append("verified single-thread BLAS/OpenMP pools")
    if (data["scheduler"] is None or data["nice"] is None
            or any(data["clocks"][k] is None
                   for k in ("monotonic", "perf_counter", "process_time",
                             "thread_time"))
            or not data["threadpoolctl_version"]
            or not data["kernel"] or not data["os"]
            or not data["environment"].get("native_sha256")
            or not data["environment"].get("sources_sha256")
            or not build["cache_matches_extension_directory"]
            or any(build[k] is None for k in ("type", "qt", "profile",
                                              "compiler"))
            or build["flags"]["base"] is None):
        missing.append("key metadata")
    if missing:
        raise ValueError("missing or invalid " + ", ".join(missing))
    return data


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
