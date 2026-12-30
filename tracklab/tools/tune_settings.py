"""Recover a setup from a local A/B directory without trusting past scores."""

from dataclasses import asdict
import json
import math
from pathlib import Path
from zipfile import BadZipFile, ZIP_STORED, ZipFile

import numpy as np

from tracklab import fixed, paired
from tracklab.tools import private_replay
from tracklab.validation import require
from tracklab.vehicle import ALIGNMENT_LIMITS, TIRE_OPTIONS, Setup, Suspension


_FIELDS = ("time_s", "speed_m_s", "engine_rpm", "steer_rad", "throttle",
           "brake", "gear", "clutch")


def _file(directory, name, limit):
    path = directory / name
    require(not path.is_symlink() and path.is_file()
            and 0 < path.stat().st_size <= limit, f"missing or invalid {name}")
    return path


def _inputs(path):
    """Read only the fixed-size input vectors written by Telemetry.save."""
    arrays = {}
    size = (fixed.FRAMES + 1) * 8
    with ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate telemetry fields")
        for key in _FIELDS:
            member = archive.getinfo(key + ".npy")
            require(member.compress_type == ZIP_STORED
                    and size < member.file_size < size + 1024,
                    "unexpected telemetry field size or compression")
            with archive.open(member) as stream:
                require(np.lib.format.read_magic(stream) == (1, 0),
                        "unexpected telemetry format")
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                expected = "int64" if key == "gear" else "float64"
                require(shape == (fixed.FRAMES + 1,) and dtype == expected,
                        "unexpected input shape or type")
                raw = stream.read()
                require(len(raw) == size, "incomplete telemetry field")
                arrays[key] = np.frombuffer(raw, dtype=expected)
    return arrays


def _unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate settings field")
    return obj


def _match(window, setup, model, inputs):
    if window.setup(setup.substeps, model=model) != setup:
        return False
    try:
        for arrays in inputs:
            paired.check_inputs(window, arrays)
    except ValueError:
        return False
    return True


def factor_from_percent(percent):
    return round(percent / 100, 4)


def check_precision(factors):
    for key, value in asdict(factors).items():
        if key in ALIGNMENT_LIMITS:
            require(math.isfinite(value) and value == round(value, 2),
                    "alignment supports up to two decimals per degree")
            continue
        percent = round(100.0 * value, 2)
        require(math.isfinite(percent)
                and value == factor_from_percent(percent),
                "the viewer supports finite percentages with up to "
                "four decimals per factor")


def restore(directory, windows, *, with_model=False):
    """Match both command streams and restore only supported model fields."""
    private_replay.protect()
    directory = Path(directory)
    try:
        require(directory.is_dir() and not directory.is_symlink(),
                "choose a local comparison directory")
        meta = _file(directory, "pair.json", 65536)
        data = json.loads(meta.read_bytes(), object_pairs_hook=_unique)
        source = "private" if windows[0].group else "synthetic"
        require(data["source"] == source, "open the matching input source")
        setup = Setup(**data["setup"])
        fields = asdict(setup)
        if "format" in data:
            require(data["format"] == paired.FORMAT, "unknown pair format")
            model = Setup(**setup.model_options())
            require(model.profile in ("hybrid", "street", "cup"),
                    "unknown vehicle profile")
        else:
            model = Setup()
            if not data["setup"].keys() & set(TIRE_OPTIONS):
                for key in TIRE_OPTIONS:
                    del fields[key]
        require(data["setup"] == fields and setup.substeps in (3, 24),
                "incomplete or unsupported setup")
        factors = data["factors"]
        keys = set(asdict(paired.BASE))
        legacy = set(paired.rate_settings(paired.BASE))
        require(set(factors) == {"A", "B"}
                and set(factors["B"]) == set(factors["A"])
                and set(factors["A"]) in (keys, legacy)
                and Suspension(**factors["A"]) == paired.BASE,
                "incomplete settings or changed baseline")
        suspension = Suspension(**factors["B"])
        level = setup.substeps
        if data["verification"] is not None:
            require(level == 24 and type(data["verification"]) is dict,
                    "inconsistent verification mode")
            level = "verify"
        inputs = [_inputs(_file(directory, name, 2_000_000))
                  for name in ("A.npz", "B.npz")]
        matches = [i for i, w in enumerate(windows)
                   if _match(w, setup, model, inputs)]
        require(len(matches) == 1, "expected one matching launch and driver")
        if with_model:
            return matches[0], suspension, level, model
        require(model == Setup(), "restore this pair with its vehicle model")
        return matches[0], suspension, level
    except (AttributeError, BadZipFile, EOFError, KeyError, OSError,
            OverflowError, RecursionError, RuntimeError, TypeError) as exc:
        raise ValueError("invalid local A/B comparison") from exc


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
