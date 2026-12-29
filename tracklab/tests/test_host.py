"""Synthetic checks for timing-host metadata and serial validation."""

import json
from types import SimpleNamespace

import pytest

from tracklab import host


def _snapshot():
    return dict(
        affinity=[6], scheduler=0, nice=0,
        clocks={k: {"resolution": 1e-9} for k in (
            "monotonic", "perf_counter", "process_time", "thread_time")},
        threadpoolctl_version="1.0",
        threadpools=[dict(user_api="blas", num_threads=1)],
        kernel="test", os="Linux",
        environment=dict(native_sha256="abc", sources_sha256="def"),
        build=dict(cache_matches_extension_directory=True, type="Release",
                   qt="OFF", profile="OFF", compiler="c++",
                   flags={"base": []}),
    )


def test_host_serial_accepts_verified_pools(monkeypatch):
    data = _snapshot()
    monkeypatch.setattr(host, "describe", lambda: data)
    assert host.require_serial() is data


@pytest.mark.parametrize("change", [
    lambda d: d.update(affinity=[6, 7]),
    lambda d: d.update(affinity=None),
    lambda d: d.update(threadpools=[]),
    lambda d: d.update(threadpools=None),
    lambda d: d["threadpools"][0].update(num_threads=2),
    lambda d: d["threadpools"][0].update(num_threads=None),
    lambda d: d["threadpools"].append(
        dict(user_api="openmp", num_threads=2)),
    lambda d: d["environment"].update(native_sha256=None),
    lambda d: d["build"].update(cache_matches_extension_directory=False),
    lambda d: d["clocks"].update(process_time=None),
    lambda d: d["clocks"].update(thread_time=None),
    lambda d: d.update(threadpoolctl_version=None),
])
def test_host_serial_rejects_unverified(monkeypatch, change):
    data = _snapshot()
    change(data)
    monkeypatch.setattr(host, "describe", lambda: data)
    with pytest.raises(ValueError):
        host.require_serial()


def test_host_describe_redacts_and_handles_missing(monkeypatch):
    monkeypatch.setattr(host.study, "environment", lambda: {
        "native_sha256": "abc", "sources_sha256": "def",
        "extension": "/private/user/lib.so"})
    monkeypatch.setattr(host.os, "sched_getaffinity", lambda _: {6})
    monkeypatch.setattr(host, "_read", lambda path: None)
    monkeypatch.setattr(host, "threadpool_info", lambda: [{
        "user_api": "blas", "internal_api": "openblas", "num_threads": 1,
        "filepath": "/private/user/lib.so", "version": "1.0"}])
    monkeypatch.setenv("OMP_PLACES", "/private/user")
    data = host.describe()
    result = json.dumps(data)
    assert "/private" not in result
    assert data["thread_env"]["OMP_PLACES"] is None
    assert data["threadpools"][0]["num_threads"] == 1
    assert data["governor"] is None
    assert data["build"]["type"] is None


@pytest.mark.parametrize("qt", [False, True])
def test_host_cache_scrubs_paths_and_matches_output(monkeypatch, tmp_path, qt):
    root = tmp_path
    version = host.sys.version_info
    build_dir = f"rel{version.major}{version.minor}{'_qt' if qt else ''}"
    cache = root / "build" / build_dir / "CMakeCache.txt"
    cache.parent.mkdir(parents=True)
    cache.write_text(
        f"CMAKE_HOME_DIRECTORY:INTERNAL={root}\n"
        f"CMAKE_LIBRARY_OUTPUT_DIRECTORY:PATH={root}/solvcon\n"
        "CMAKE_BUILD_TYPE:STRING=Release\n"
        f"BUILD_QT:BOOL={'ON' if qt else 'OFF'}\n"
        "CMAKE_CXX_COMPILER:FILEPATH=/private/user/bin/c++\n"
        "CMAKE_CXX_FLAGS:STRING=-O3 -I/private/user -DUSER=private -DNDEBUG\n")
    target = cache.parent / "cpp/binary/pymod_solvcon"
    link = target / "CMakeFiles/_solvcon.dir/link.txt"
    copy = target / "CMakeFiles/_solvcon_py.dir/build.make"
    link.parent.mkdir(parents=True)
    copy.parent.mkdir(parents=True)
    output = root / "solvcon/lib.so"
    output.parent.mkdir()
    output.write_bytes(b"native")
    loaded = root / "lib.so"
    loaded.write_bytes(b"native")
    link.write_text(f"c++ -shared -o {output} module.o\n")
    copy.write_text(f"\tcmake -E copy {output} {loaded}\n")
    monkeypatch.setattr(host, "_ROOT", root)
    monkeypatch.setitem(host.sys.modules, "_solvcon",
                        SimpleNamespace(__file__=str(loaded), HAS_PILOT=qt))
    build = host._build()
    assert build["cache_matches_extension_directory"]
    assert build["compiler"] == "c++"
    assert build["flags"]["base"] == [
        "-O3", "<redacted>", "<redacted>", "-DNDEBUG"]
    assert str(root) not in json.dumps(build)
    loaded.write_bytes(b"stale")
    assert not host._build()["cache_matches_extension_directory"]
    loaded.write_bytes(b"native")
    copy.write_text(f"\tcmake -E copy {output} {root}/other.so\n")
    assert not host._build()["cache_matches_extension_directory"]
    copy.write_text(f"\tcmake -E copy {root}/other.so {loaded}\n")
    assert not host._build()["cache_matches_extension_directory"]


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
