"""Exercise the public aggregate checker with synthetic rows."""

import copy
from hashlib import sha256
import json
import os
import subprocess
import sys
from zipfile import ZipFile

import pytest

from tracklab import paired
from tracklab.tools import check_paired as checker, paired_report as report


@pytest.fixture
def aggregate():
    rows = []
    for i in range(22):
        group = min(i + 1, 5)
        results = {
            n: {method: {key: 1000.0 + (30 if method == "rear_bar" else 0)
                         for key in checker.METRICS}
                for method in paired.SETTINGS}
            for n in (3, 12, 24)}
        checks = {
            pair: {method: dict(ok=True, failures=[],
                                errors=dict.fromkeys(checker.PEAKS, 0.0),
                                discrete_differences={})
                   for method in paired.SETTINGS}
            for pair in report._pairs((3, 12, 24))}
        switches = {
            n: {method: dict.fromkeys(checker.SWITCHES, 0)
                for method in paired.SETTINGS}
            for n in (3, 12, 24)}
        separation = {
            n: {method: dict(yaw_difference_rms_dps=0.0, end_separation_m=0.0)
                for method in checker.CHANGED}
            for n in (3, 12, 24)}
        pedals = {
            phase: dict(count=100, values={
                method: {key: results[24][method][key] for key in checker.RMS}
                for method in paired.SETTINGS})
            for phase in ("brake", "gas")}
        rows.append(dict(group=group, results=results, checks=checks,
                         switches=switches, separation=separation,
                         pedals=pedals))
    result = report.aggregate(rows, (3, 12, 24))
    result["exploratory_pedals"] = report._explore(rows)
    return result


def test_valid_and_cli(aggregate):
    checker.check(aggregate)
    fd = os.memfd_create("summary")
    try:
        os.write(fd, json.dumps(aggregate).encode())
        path = f"/proc/self/fd/{fd}"
        assert checker.read(path) == aggregate
        run = subprocess.run([sys.executable, "-I", checker.__file__, path],
                             pass_fds=(fd,), capture_output=True, text=True,
                             check=False)
    finally:
        os.close(fd)
    assert run.returncode == 0
    assert "raw runs were not verified" in run.stdout


def test_duplicate_json_key_rejected(aggregate):
    text = json.dumps(aggregate).replace('"windows": 22',
                                         '"windows": 22, "windows": 22', 1)
    fd = os.memfd_create("duplicate")
    try:
        os.write(fd, text.encode())
        path = f"/proc/self/fd/{fd}"
        with pytest.raises(ValueError, match="duplicate JSON key"):
            checker.read(path)
        run = subprocess.run([sys.executable, "-I", checker.__file__, path],
                             pass_fds=(fd,), capture_output=True, text=True,
                             check=False)
    finally:
        os.close(fd)
    assert run.returncode == 1
    assert "duplicate JSON key" in run.stderr


def test_portable_export_is_closed_and_verifies_without_packages(
        aggregate, tmp_path):
    pytest.importorskip("matplotlib")
    from tracklab.tools import pack_paired
    path = tmp_path / "bundle.zip"
    with pytest.raises(ValueError, match="unexpected fields"):
        pack_paired.write(dict(aggregate, raw_rows=[]), path)
    assert not path.exists()
    pack_paired.write(aggregate, path)
    with pytest.raises(ValueError, match="exists"):
        pack_paired.write(aggregate, path)
    with ZipFile(path) as archive:
        names = {"check_paired.py", "plot_paired.py", "summary.json",
                 "README.md", "suspension.png"}
        assert archive.namelist() == sorted(names | {"SHA256SUMS"})
        assert archive.read("suspension.png").startswith(b"\x89PNG\r\n\x1a\n")
        assert json.loads(archive.read("summary.json")) == aggregate
        sums = "".join(f"{sha256(archive.read(n)).hexdigest()}  {n}\n"
                       for n in sorted(names))
        assert archive.read("SHA256SUMS").decode() == sums
        archive.extractall(tmp_path)
    run = subprocess.run([sys.executable, "-I", "-S", "-B",
                          str(tmp_path / "check_paired.py")],
                         check=True, capture_output=True, text=True)
    assert "raw runs were not verified" in run.stdout


def test_repeat_rejects_reused_or_different_files(tmp_path):
    pytest.importorskip("matplotlib")
    from tracklab.tools.pack_paired import _match
    a, b = tmp_path / "first", tmp_path / "repeat"
    a.mkdir()
    b.mkdir()
    name = "summary.json"
    (a / name).write_bytes(b"1")
    (b / name).write_bytes(b"1")
    _match(a, b, name)
    with pytest.raises(ValueError, match="independent"):
        _match(a, a, name)
    (b / name).write_bytes(b"2")
    with pytest.raises(ValueError, match="byte-identical"):
        _match(a, b, name)


@pytest.mark.parametrize(("mean", "laps", "positive", "negative"), [
    (0, 5, 22, 0),
    (0, 0, 0, 22),
    (0, 5, 5, 0),
    (-1, 5, 5, 0),
    (1, 0, 1, 1),
    (1, 0, 0, 1),
    (-1, 1, 1, 0),
])
def test_impossible_sign_means(mean, laps, positive, negative):
    value = dict(mean=mean, between_lap_sd=0, leave_one_lap_out=[mean, mean],
                 positive_laps=laps, positive_windows=positive,
                 negative_windows=negative)
    with pytest.raises(ValueError, match="mean"):
        checker.stats(value, "synthetic")


def test_zero_signs_and_mixed_windows():
    value = dict(mean=0, between_lap_sd=0, leave_one_lap_out=[0, 0],
                 positive_laps=0, positive_windows=0, negative_windows=0)
    checker.stats(value, "zero")
    value.update(positive_laps=1, positive_windows=1, negative_windows=1)
    checker.stats(value, "mixed")


def test_nearly_equal_reversed_bounds():
    value = dict(mean=0, between_lap_sd=0,
                 leave_one_lap_out=[1e-12, -1e-12],
                 positive_laps=0, positive_windows=0, negative_windows=0)
    with pytest.raises(ValueError, match="bounds"):
        checker.stats(value, "synthetic")


def test_pressure_dump_limit(aggregate):
    switch = aggregate["effects"]["3"]["switches"]["base"]
    switch["pressure_dumps"] = 666 * 22 * 4
    checker.check(aggregate)
    switch["pressure_dumps"] += 1
    with pytest.raises(ValueError, match="pressure_dumps"):
        checker.check(aggregate)


@pytest.mark.parametrize("key", [
    "mode_changes_from_base", "affected_windows", "lifts",
])
def test_discrete_counts_match_levels(aggregate, key):
    switch = aggregate["effects"]["12"]["switches"]["rear_bar"]
    if key != "lifts":
        switch.update(mode_changes_from_base=1, affected_windows=1)
        if key == "affected_windows":
            aggregate["effects"]["3"]["switches"]["rear_bar"].update(
                mode_changes_from_base=1, affected_windows=2)
            aggregate["effects"]["3"]["switches"]["rear_bar"].update(
                mode_changes_from_base=2)
            switch["mode_changes_from_base"] = 2
    else:
        switch[key] = 1
    with pytest.raises(ValueError, match=key):
        checker.check(aggregate)


@pytest.mark.parametrize(("frames", "short", "message"), [
    (101, 22, "parity"),
    (42, 22, "duration support"),
    (706, 22, "duration support"),
    (32 + 21 * 1164 + 2, 1, "duration support"),
])
def test_pedal_frame_support(aggregate, frames, short, message):
    pedals = aggregate["exploratory_pedals"]
    if frames > 22 * 100:
        pedals["other_frames"] += pedals["gas"]["frames"] - 44
        pedals["gas"].update(frames=44, under_100ms=22)
    pedals["other_frames"] += pedals["brake"]["frames"] - frames
    pedals["brake"].update(frames=frames, under_100ms=short)
    with pytest.raises(ValueError, match=message):
        checker.check(aggregate)


def test_minimum_short_pedal_support(aggregate):
    pedals = aggregate["exploratory_pedals"]
    pedals["other_frames"] += pedals["brake"]["frames"] - 44
    pedals["brake"].update(frames=44, under_100ms=22)
    checker.check(aggregate)


@pytest.mark.parametrize(("frames", "short"), [(704, 22), (22 * 1164, 0)])
def test_maximum_pedal_support(aggregate, frames, short):
    pedals = aggregate["exploratory_pedals"]
    if frames > 22 * 100:
        pedals["other_frames"] += pedals["gas"]["frames"] - 44
        pedals["gas"].update(frames=44, under_100ms=22)
    pedals["other_frames"] += pedals["brake"]["frames"] - frames
    pedals["brake"].update(frames=frames, under_100ms=short)
    checker.check(aggregate)


@pytest.mark.parametrize("change", [
    lambda d: d.update(private="secret"),
    lambda d: d["effects"]["3"]["means"]["base"].update(private=1),
    lambda d: d["checks"]["3_vs_24"]["front_spring"]["peak"].update(
        force_n=25),
    lambda d: d["checks"]["12_vs_24"]["rear_bar"].update(passed=21),
    lambda d: d["effects"]["24"]["changes"]["rear_bar"][
        "rear_load_rms_n"].update(mean=40),
    lambda d: d["primary"].update(max_window_refinement_n=31),
    lambda d: d["effects"]["3"]["switches"]["base"].update(
        mode_changes_from_base=1),
    lambda d: d["exploratory_pedals"].update(other_frames=0),
    lambda d: d["exploratory_pedals"]["brake"].update(under_100ms=22),
    lambda d: d["effects"]["12"]["means"]["base"].update(
        yaw_rms_dps=float("nan")),
    lambda d: d["settings"]["rear_bar"].update(rear_bar=1.2),
    lambda d: d["admitted"].update(base=True),
])
def test_tampering_rejected(aggregate, change):
    data = copy.deepcopy(aggregate)
    change(data)
    with pytest.raises(ValueError):
        checker.check(data)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
