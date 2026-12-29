"""Thermal telemetry uses synthetic publications."""

import numpy as np
import pytest

from tracklab import telemetry
from solvcon.apps.suspension import _channels, _simresult


def snapshot(stamp, thermal=True):
    data = {key: 0.0 for _, key in telemetry._SCALARS}
    data.update({key: [0.0] * size for _, key, size in telemetry._VECTORS})
    data.update(time=stamp, gear=1, centers=[[0.0] * 3 for _ in range(4)])
    data["tires"] = [{key: 0.0 for _, key in telemetry._TIRES}
                     for _ in range(4)]
    data["pressure"] = [300000.0] * 4
    if thermal:
        data.update(tread_c=[50, 51, 52, 53], carcass_c=[40] * 4,
                    gas_c=[30] * 4, tire_kpa=[200] * 4,
                    tire_wear=[0.2] * 4, grip_factor=[0.9] * 4)
    return data


def test_thermal_capture_conversion_and_catalog(tmp_path):
    capture = telemetry.Telemetry(2)
    for stamp in (0, telemetry.PERIOD):
        capture.append(snapshot(stamp))
    arrays = capture.arrays()
    np.testing.assert_array_equal(arrays["pressure_pa"][0], [300000] * 4)
    path = tmp_path / "heat.npz"
    capture.save(path)
    out = _simresult.load(path)
    channels = _channels.replay_channels(out)
    np.testing.assert_array_equal(out["tread_c"][0], [50, 51, 52, 53])
    np.testing.assert_array_equal(channels["tire_wear_fl"].values, [20, 20])
    assert channels["tire_kpa_fl"].unit == "kPa"
    assert channels["tread_c_fr"].unit == "deg C"
    assert "pressure_pa" not in out


@pytest.mark.parametrize("key,value", [
    ("tread_c", [1, 2]),
    ("gas_c", [1, 2, 3, np.nan]),
    ("tire_kpa", [-1] * 4),
    ("tire_wear", [1.1] * 4),
    ("grip_factor", [-1] * 4),
])
def test_invalid_heat_rejected(key, value):
    data = snapshot(0)
    data[key] = value
    capture = telemetry.Telemetry(2)
    with pytest.raises(ValueError):
        capture.append(data)
    assert capture.summary()["captured"] == 0


def test_group_and_capture_consistency():
    capture = telemetry.Telemetry(2)
    data = snapshot(0)
    del data["gas_c"]
    with pytest.raises(ValueError, match="together"):
        capture.append(data)
    capture.append(snapshot(0, False))
    with pytest.raises(ValueError, match="consistent"):
        capture.append(snapshot(telemetry.PERIOD))
    assert not set(telemetry._HEAT) & capture.arrays().keys()


def test_full_minute_archive_with_heat(tmp_path):
    capture = telemetry.Telemetry(20001)
    data = snapshot(0)
    for i in range(20001):
        data["time"] = i * telemetry.PERIOD
        capture.append(data)
    path = tmp_path / "minute.npz"
    capture.save(path)
    assert path.stat().st_size <= _simresult._MAX_BYTES
    assert len(_simresult.load(path)["time"]) == 20001


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
