"""Read-only freshness evidence for the local Release Make build."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
from stat import S_ISREG
import sys

from . import host, study


def _identity(path):
    st = path.stat()
    if not S_ISREG(st.st_mode):
        raise ValueError(f"not a regular file: {path}")
    return (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_dev, st.st_ino)


def _not_newer(inputs, output, stamp):
    limit = stamp(output)
    for path in inputs:
        if stamp(path) > limit:
            raise ValueError(f"stale {output.name}: newer {path}")


def _dep_paths(text, directory, target):
    rules = text.replace("\\\n", " ").splitlines()
    rules = [line.strip() for line in rules if line.strip()]
    tokens = r"(?:\\[ \t#:\\]|\$\$|[^\s\\$#:])+"

    def paths(words):
        if not re.fullmatch(rf"\s*{tokens}(?:\s+{tokens})*\s*", words):
            raise ValueError(f"unsupported dependency syntax: {target.name}")
        return [Path(os.path.abspath(directory / re.sub(
            r"\\(.)|\$\$", lambda m: m[1] or "$", part)))
                for part in re.findall(tokens, words)]

    rule = re.fullmatch(rf"({tokens}):\s*(.*)", rules[0]) if rules else None
    if not rule or paths(rule[1]) != [target]:
        raise ValueError(f"dependency target mismatch: {target.name}")
    # GNU ld (and some compiler flags) append empty prerequisite rules.
    if any(not re.fullmatch(rf"{tokens}:", line) for line in rules[1:]):
        raise ValueError(f"unexpected dependency rule: {target.name}")
    return paths(rule[2])


def _archive_objects(archive, read, stamp):
    script = (archive.parent / "CMakeFiles" /
              f"{archive.stem.removeprefix('lib')}.dir/link.txt")
    lines = read(script).splitlines()
    if len(lines) != 2:
        raise ValueError(f"unsupported archive script: {archive.name}")
    ar, index = map(shlex.split, lines)
    if (len(ar) < 4 or Path(ar[0]).name != "ar"
            or ar[1:3] != ["qc", archive.name]
            or not all(arg.endswith(".o") for arg in ar[3:])
            or len(index) != 2 or Path(index[0]).name != "ranlib"
            or index[1] != archive.name):
        raise ValueError(f"unsupported archive command: {archive.name}")
    objects = [(archive.parent / arg).resolve() for arg in ar[3:]]
    _not_newer([script, *objects], archive, stamp)
    return objects


def _link_inputs(target, build, cache, read, stamp):
    script = target / "CMakeFiles/_solvcon.dir/link.txt"
    args = shlex.split(read(script))
    if (args.count("-o") != 1 or "-shared" not in args
            or args[0] != cache.get("CMAKE_CXX_COMPILER")):
        raise ValueError("unsupported extension link command")
    idx = args.index("-o")
    output = (target / args[idx + 1]).resolve()
    explicit = set()
    depfiles = []
    for arg in args[1:idx] + args[idx + 2:]:
        if arg.startswith("-Wl,--dependency-file="):
            depfiles.append((target / arg.split("=", 1)[1]).resolve())
        elif arg.startswith(("-L", "-Wl,-rpath,")) or arg in (
                "-fPIC", "-O3", "-DNDEBUG", "-flto=auto", "-shared"):
            continue
        elif not arg.startswith(("-", "@")):
            explicit.add((target / arg).resolve())
        else:
            raise ValueError("unsupported extension link argument")
    if len(depfiles) != 1 or not depfiles[0].is_relative_to(build):
        raise ValueError("missing or ambiguous linker dependency file")
    linked = {p.resolve() for p in
              _dep_paths(read(depfiles[0]), target, output)}
    if not explicit or not explicit <= linked or output in linked:
        raise ValueError("link command and dependencies disagree")
    _not_newer([script, *depfiles, *sorted(linked)], output, stamp)

    objects = []
    for path in sorted(linked):
        if path.is_relative_to(build):
            if path.suffix == ".a":
                objects.extend(_archive_objects(path, read, stamp))
            elif path.suffix == ".o":
                objects.append(path)
            else:
                raise ValueError(f"unsupported build link input: {path.name}")
    if not objects or len(set(objects)) != len(objects):
        raise ValueError("missing or ambiguous linked objects")
    return output, linked, objects


def _verify(stamp, read):
    root = host._ROOT
    modules = {id(mod): mod for name in ("_solvcon", "solvcon._solvcon")
               if (mod := sys.modules.get(name)) is not None}
    if len(modules) != 1:
        raise ValueError("missing or ambiguous loaded extension")
    native = next(iter(modules.values()))
    qt = getattr(native, "HAS_PILOT", None)
    lib = getattr(native, "__file__", None)
    if type(qt) is not bool or not lib:
        raise ValueError("missing loaded extension metadata")
    loaded = Path(lib).resolve()
    version = f"{sys.version_info.major}{sys.version_info.minor}"
    build = root / "build" / f"rel{version}{'_qt' if qt else ''}"
    required = {
        "CMAKE_BUILD_TYPE": "Release",
        "CMAKE_GENERATOR": "Unix Makefiles",
        "CMAKE_HOME_DIRECTORY": str(root),
        "BUILD_CUDA": "OFF",
        "BUILD_METAL": "OFF",
        "BUILD_QT": "ON" if qt else "OFF",
    }
    cache = {}
    for line in read(build / "CMakeCache.txt").splitlines():
        if line and not line.startswith(("#", "//")) and "=" in line:
            key, value = line.split("=", 1)
            key = key.split(":", 1)[0]
            if key in cache:
                raise ValueError(f"duplicate CMake cache entry: {key}")
            cache[key] = value
    if any(cache.get(k) != v for k, v in required.items()):
        raise ValueError("expected a local CPU Release Make build")
    target = build / "cpp/binary/pymod_solvcon"
    output, linked, objects = _link_inputs(target, build, cache, read, stamp)
    if not loaded.is_relative_to(root) or not output.is_relative_to(root):
        raise ValueError("extension outside the local checkout")
    stamp(loaded)
    if loaded != output:
        stamp(target / "CMakeFiles/_solvcon_py.dir/build.make")
    if not host._extension_matches(loaded, cache, build):
        raise ValueError("loaded extension does not match generated output")

    multibody = root / "cpp/solvcon/multibody"
    expected = Counter(multibody.rglob("*.cpp"))
    if not expected:
        raise ValueError("missing multibody sources")
    seen = Counter()
    sources = set()
    for obj in objects:
        if not obj.is_relative_to(build):
            raise ValueError("object outside the selected build")
        depfile = obj.with_suffix(".o.d")
        deps = _dep_paths(read(depfile), build, obj)
        source = deps[0]
        if not source.is_relative_to(root) or obj.name != source.name + ".o":
            raise ValueError(f"object source mismatch: {obj.name}")
        obj_target = next((p for p in obj.parents
                           if p.parent.name == "CMakeFiles"), None)
        if obj_target is None:
            raise ValueError(f"object outside a CMake target: {obj.name}")
        if source.is_relative_to(multibody):
            relative = source.relative_to(multibody.parent)
            if obj.relative_to(obj_target) != relative.with_suffix(".cpp.o"):
                raise ValueError(f"multibody object path mismatch: {obj.name}")
            seen[source] += 1
        local = {p for p in deps if p.is_relative_to(root)}
        flags = obj_target / "flags.make"
        _not_newer([depfile, flags, *sorted(local)], obj, stamp)
        sources.update(local)
    if seen != expected:
        raise ValueError("linked objects do not cover all multibody sources")

    lab = root / "tracklab"
    python = {*lab.glob("*.py"), lab / "lab"}
    return dict(
        native_sha256=study.checksum(output),
        dependencies_sha256=_digest(root, sources, stamp),
        tracklab_sha256=_digest(root, python, stamp),
        dependency_count=len(sources), tracklab_file_count=len(python),
        multibody_unit_count=len(seen), object_count=len(objects),
        link_input_count=len(linked),
    )


def _digest(root, paths, stamp):
    manifest = {}
    for path in sorted(paths):
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"in-tree input resolves outside: {path.name}")
        stamp(path)
        manifest[str(path.relative_to(root))] = study.checksum(path)
    encoded = json.dumps(manifest, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def verify():
    """Return local file digests and counts, or raise ValueError.

    Uses generated build metadata and file times as freshness evidence. It
    cannot identify bytes already mapped in memory or prove build origin.
    """
    observed = {}

    def stamp(path):
        if path not in observed:
            observed[path] = _identity(path)
        return observed[path][0]

    def read(path):
        stamp(path)
        return path.read_text()

    try:
        result = _verify(stamp, read)
        if any(_identity(p) != identity for p, identity in observed.items()):
            raise ValueError("build or sources changed during verification")
        return result
    except (OSError, RuntimeError, IndexError) as exc:
        raise ValueError(f"cannot verify local build: {exc}") from exc


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
