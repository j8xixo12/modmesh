"""Synthetic CMake Make build fixtures for timing-input freshness."""

import json
import os
from types import SimpleNamespace

import pytest

from tracklab import host, provenance, study


def _time(path, tick):
    ns = 1_700_000_000_000_000_000 + tick
    os.utime(path, ns=(ns, ns))


def _write(path, text, tick):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    _time(path, tick)
    return path


def _fixture(tmp_path, monkeypatch, qt):
    root = tmp_path / "checkout"
    info = host.sys.version_info
    version = f"{info.major}{info.minor}"
    build = root / "build" / f"rel{version}{'_qt' if qt else ''}"
    target = build / "cpp/binary/pymod_solvcon"
    link_dir = target / "CMakeFiles/_solvcon.dir"
    core = build / "cpp/solvcon"
    archive_dir = core / "CMakeFiles/solvcon_primary.dir"
    source_dir = root / "cpp/solvcon/multibody"
    header = _write(root / "cpp/shared detail.hpp", "header", 1)
    sources = [_write(source_dir / name, "source", 1) for name in (
        "Body.cpp", "track/Contact.cpp", "pymod/wrap_track.cpp")]
    module = _write(root / "cpp/binary/pymod_solvcon/module.cpp", "source", 1)
    output = _write(root / "solvcon/_solvcon.so", "extension", 7)
    archive = _write(core / "libsolvcon_primary.a", "archive", 5)
    external = _write(tmp_path / "system.so", "external library", 1)

    def compile_object(obj, source):
        _write(obj, "object", 3)
        escaped = str(header).replace(" ", r"\ ")
        _write(obj.with_suffix(".o.d"),
               f"{obj.relative_to(build)}: \\\n {source} {escaped}\n", 2)
        return obj

    objects = [compile_object(
        archive_dir / source.relative_to(source_dir.parent)
        .with_suffix(".cpp.o"), source) for source in sources]
    direct = compile_object(link_dir / "module.cpp.o", module)
    for directory in (archive_dir, link_dir):
        _write(directory / "flags.make", "CXX_FLAGS = -O3 -DNDEBUG\n", 1)
    members = " ".join(str(obj.relative_to(core)) for obj in objects)
    archive_script = _write(archive_dir / "link.txt",
                            f"ar qc {archive.name} {members}\n"
                            f"ranlib {archive.name}\n", 1)
    inputs = f"{direct.relative_to(target)} ../../solvcon/{archive.name}"
    dep = link_dir / "link.d"
    _write(link_dir / "link.txt",
           "c++ -shared -Wl,--dependency-file=CMakeFiles/_solvcon.dir/link.d "
           f"-o {output} {inputs}\n", 1)
    _write(dep, f"{output}: \\\n {inputs} {external}\n\n{external}:\n", 6)
    _write(build / "CMakeCache.txt",
           f"CMAKE_HOME_DIRECTORY:INTERNAL={root}\n"
           f"CMAKE_LIBRARY_OUTPUT_DIRECTORY:PATH={output.parent}\n"
           "CMAKE_BUILD_TYPE:STRING=Release\n"
           "CMAKE_GENERATOR:INTERNAL=Unix Makefiles\n"
           "CMAKE_CXX_COMPILER:FILEPATH=c++\n"
           "BUILD_CUDA:BOOL=OFF\n"
           "BUILD_METAL:BOOL=OFF\n"
           f"BUILD_QT:BOOL={'ON' if qt else 'OFF'}\n", 1)
    copy_script = _write(target / "CMakeFiles/_solvcon_py.dir/build.make",
                         f"\tcmake -E copy {output} {root}/_solvcon.so\n", 1)
    python = _write(root / "tracklab/__init__.py", "lab module", 1)
    launcher = _write(root / "tracklab/lab", "lab launcher", 1)
    test = _write(root / "tracklab/tests/test_example.py", "lab test", 1)
    native = SimpleNamespace(__file__=str(output), HAS_PILOT=qt)
    monkeypatch.setattr(host, "_ROOT", root)
    monkeypatch.setitem(host.sys.modules, "_solvcon", native)
    monkeypatch.delitem(host.sys.modules, "solvcon._solvcon", raising=False)
    return SimpleNamespace(
        root=root, native=native, header=header, output=output,
        objects=objects, archive=archive, archive_script=archive_script,
        external=external, copy_script=copy_script, python=python,
        launcher=launcher, test=test,
    )


@pytest.mark.parametrize("qt", [False, True])
def test_provenance_manifest(tmp_path, monkeypatch, qt):
    files = _fixture(tmp_path, monkeypatch, qt)
    before = provenance.verify()
    assert before["multibody_unit_count"] == 3
    assert before["object_count"] == 4
    assert before["dependency_count"] == 5
    assert before["link_input_count"] == 3
    assert before["tracklab_file_count"] == 2
    assert before["native_sha256"] == study.checksum(files.output)
    assert str(files.root) not in json.dumps(before)

    _write(files.test, "edited test", 10)
    assert provenance.verify() == before
    _write(files.python, "edited lab module", 10)
    edited = provenance.verify()
    assert edited["tracklab_sha256"] != before["tracklab_sha256"]
    _write(files.launcher, "edited launcher", 10)
    assert provenance.verify()["tracklab_sha256"] != edited["tracklab_sha256"]
    _write(files.header, "different header bytes", 1)
    assert provenance.verify()["dependencies_sha256"] != (
        before["dependencies_sha256"])


@pytest.mark.parametrize(("name", "tick", "message"), [
    ("header", 4, r"stale .*\.o: newer .*shared detail\.hpp"),
    ("archive", 8, r"stale _solvcon\.so: newer .*libsolvcon_primary\.a"),
    ("external", 8, r"stale _solvcon\.so: newer .*system\.so"),
])
def test_provenance_stale(tmp_path, monkeypatch, name, tick, message):
    files = _fixture(tmp_path, monkeypatch, qt=True)
    _time(getattr(files, name), tick)
    with pytest.raises(ValueError, match=message):
        provenance.verify()


def test_provenance_stale_archive_member(tmp_path, monkeypatch):
    files = _fixture(tmp_path, monkeypatch, qt=True)
    _time(files.objects[-1], 6)
    with pytest.raises(ValueError, match=r"stale .*\.a: newer .*wrap_track"):
        provenance.verify()


def test_provenance_unlinked_binding(tmp_path, monkeypatch):
    files = _fixture(tmp_path, monkeypatch, qt=True)
    script = files.archive_script
    lines = script.read_text().splitlines()
    _write(script, f"{lines[0].rsplit(' ', 1)[0]}\n{lines[1]}\n", 1)
    with pytest.raises(ValueError, match="do not cover all multibody sources"):
        provenance.verify()


def test_provenance_wrong_dep_target(tmp_path, monkeypatch):
    files = _fixture(tmp_path, monkeypatch, qt=True)
    dep = files.objects[-1].with_suffix(".o.d")
    _write(dep, f"unrelated.o: {files.header}\n", 2)
    with pytest.raises(ValueError, match="dependency target mismatch"):
        provenance.verify()


def test_provenance_copied_extension(tmp_path, monkeypatch):
    files = _fixture(tmp_path, monkeypatch, qt=True)
    before = provenance.verify()
    copied = _write(files.root / "_solvcon.so", files.output.read_text(), 8)
    files.native.__file__ = str(copied)
    assert provenance.verify() == before
    _write(copied, "stale extension copy", 9)
    with pytest.raises(ValueError, match="does not match generated output"):
        provenance.verify()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
