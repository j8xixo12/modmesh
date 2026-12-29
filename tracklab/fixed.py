"""Freeze private driver inputs independently of the suspension responses."""

from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path

import numpy as np

from . import recording
from .study import checksum
from .validation import require
from .vehicle import PERIOD, Setup


RELEASES = 666
FRAMES = 2 * RELEASES
_US = recording._RELEASE_US
_FIELDS = (("speed", "m/s"), ("rpm", "rpm"), ("steering_angle", "deg"),
           ("accelerator_pos", "%"), ("brake_pos", "%"), ("gear", ""),
           ("clutch_pos", "%"))
_FORMAT = "tracklab/driver-6ms/v1"


@dataclass(frozen=True)
class Window:
    """One launch and a fixed sequence of handwheel, throttle and brake."""

    group: int
    speed_m_s: float
    engine_rpm: float
    gear: int
    controls: tuple
    ages_us: tuple

    def __post_init__(self):
        require(type(self.group) is int and 0 <= self.group <= 5
                and type(self.gear) is int and 1 <= self.gear <= 6
                and type(self.speed_m_s) in (float, int)
                and 0 < self.speed_m_s <= 90
                and type(self.engine_rpm) in (float, int)
                and 0 < self.engine_rpm <= 8000, "invalid launch")
        require(type(self.ages_us) is tuple and len(self.ages_us) == RELEASES
                and all(type(x) is int and 0 <= x <= recording._MAX_AGE_US
                        for x in self.ages_us), "missing or stale samples")
        require(type(self.controls) is tuple and len(self.controls) == RELEASES
                and all(type(row) is tuple and len(row) == 3
                        and all(type(v) in (float, int) for v in row)
                        and abs(row[0]) <= 10 and 0 <= row[1] <= 1
                        and 0 <= row[2] <= 1 for row in self.controls),
                "invalid driver controls")

    def setup(self, substeps=3, *, model=Setup()):
        require(model == Setup(**model.model_options()),
                "the fixed driver sets the launch, road and solver")
        return replace(model, speed=self.speed_m_s, rpm=self.engine_rpm,
                       substeps=substeps, schur=substeps == 3,
                       scalar=substeps == 3)

    def commands(self):
        return [dict(steer=hand, throttle=gas, brake=brake,
                     gear=self.gear, clutch=1.0)
                for hand, gas, brake in self.controls for _ in range(2)]


def _window(data, start, cal, group):
    """Inspect intervening rows as well as the last sample at each release."""
    require(data.ndim == 2 and data.shape[1] == 1 + len(_FIELDS)
            and len(data) and np.isfinite(data).all(), "invalid CAN data")
    stamps = data[:, 0]
    end = start + RELEASES * _US
    require(type(start) is int and stamps[0] <= start and end <= stamps[-1]
            and np.all(stamps == np.floor(stamps))
            and np.all(np.diff(stamps) > 0), "invalid window clock")
    release = start + np.arange(RELEASES, dtype="int64") * _US
    chosen = np.searchsorted(stamps, release, side="right") - 1
    raw = data[chosen[0]:np.searchsorted(stamps, end)]
    gear = float(raw[0, 6])
    require(gear.is_integer() and np.all(raw[:, 6] == gear)
            and np.all(raw[:, 7] == 0), "gear change or clutch movement")
    require(np.all((raw[:, 4:6] >= 0) & (raw[:, 4:6] <= 100)),
            "invalid pedal percentage")
    require(cal["hand_sign"] in (-1, 1)
            and math.isfinite(cal["centre_deg"]), "invalid steering fit")
    controls = tuple(
        (math.radians((float(hand) - cal["centre_deg"]) * cal["hand_sign"]),
         float(gas) / 100, float(brake) / 100)
        for hand, gas, brake in data[chosen, 3:6])
    ages = tuple((release - stamps[chosen]).astype("int64").tolist())
    return Window(group, float(raw[0, 1]), float(raw[0, 2]), int(gear),
                  controls, ages)


def _check(windows):
    require(2 * PERIOD * 1e6 == _US and len(windows) == 22
            and {w.group for w in windows} == set(range(1, 6)),
            "incomplete fixed-input study")
    for w in windows:
        hand, gas, brake = zip(*w.controls)
        require(max(map(abs, hand)) > math.radians(10)
                and min(max(gas), max(brake)) > 0.05,
                "window lacks steering, throttle or brake")


def write_json(path, data):
    blob = json.dumps(data, allow_nan=False, sort_keys=True)
    with path.open("x", encoding="ascii") as f:
        path.chmod(0o600)
        f.write(blob + "\n")


def freeze(archive, replay, log, directory):
    """Recheck the historical selection. Save no routes or future responses."""
    original = recording.entries(archive, replay, log, stream=True)
    meta = json.loads((archive / "run.json").read_text())
    starts, _ = recording._selection(replay, meta)
    cal = meta["fit"]["calibration"]
    laps = recording._source(log, _FIELDS)
    windows = []
    for event, entry in zip(starts.values(), original, strict=True):
        lap = event["lap"]
        w = _window(laps[lap], recording._us(event["start_s"]), cal,
                    recording._TEST.index(lap) + 1)
        require(lap == entry.lap and w.speed_m_s == entry.speed
                and w.ages_us[:len(entry.ages_us)] == entry.ages_us,
                "frozen launch or sample clock changed")
        windows.append(w)
    _check(windows)
    require(checksum(log) == meta["log_sha256"], "recording changed")
    directory.mkdir(mode=0o700)
    path = directory / "commands.json"
    write_json(path, dict(format=_FORMAT, windows=list(map(asdict, windows))))
    write_json(directory / "receipt.json", dict(
        commands=checksum(path), log=checksum(log),
        archive=checksum(archive / "run.json"),
        replay=checksum(replay / "private.jsonl"),
        fit=checksum(replay / "frozen.json")))
    require(load(directory) == tuple(windows), "input round trip changed")


def load(directory):
    """Load only anonymous group labels, launch data and driver controls."""
    directory = Path(directory)
    path = directory / "commands.json"
    receipt = json.loads((directory / "receipt.json").read_text())
    require(0 < path.stat().st_size < 2_000_000
            and checksum(path) == receipt["commands"],
            "damaged command file")
    data = json.loads(path.read_text())
    require(set(data) == {"format", "windows"} and data["format"] == _FORMAT,
            "unsupported command file")
    windows = []
    for row in data["windows"]:
        row["controls"] = tuple(map(tuple, row["controls"]))
        row["ages_us"] = tuple(row["ages_us"])
        windows.append(Window(**row))
    _check(windows)
    return tuple(windows)


def demo():
    """A repeatable synthetic brake, turn and exit for the tuning UI."""
    def control(t):
        steer = 0.96 * math.sin(math.pi * min(1, t / 3.996)) ** 2
        gas = 0.65 * min(1, max(0, (t - 2.1) / 1.1))
        brake = 0.27 * math.sin(math.pi * min(1, t / 1.8)) ** 2
        return steer, gas, brake

    return Window(0, 22.0, 4100.0, 3, tuple(
        control(i * _US / 1e6) for i in range(RELEASES)), (0,) * RELEASES)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
