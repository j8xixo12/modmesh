"""Exercise telemetry with synthetic publications and local archives."""

import os
import stat
from zipfile import ZipFile

import numpy as np
import pytest

from tracklab.telemetry import Telemetry
from tracklab.vehicle import PERIOD, Setup, build


def _snapshot(stamp):
    return dict(
        time=stamp, steer=0.1, throttle=0.2, brake=0.3, clutch=0.4, gear=2,
        position=[1.0, 2.0, 3.0], rpy=[0.1, 0.2, 0.3], speed=4.0,
        rpm=2500.0, yaw_rate=0.5, steering_torque=-0.8,
        fx=[1.0] * 4, fy=[2.0] * 4, fz=[3.0] * 4, omega=[4.0] * 4,
        brake_torque=[-5.0] * 4, travel=[0.01] * 4,
        slip_x=[0.02] * 4, slip_y=[0.03] * 4,
        rack=0.012, heading=[0.1, 0.2, 0.3, 0.4],
        drive_torque=[10, 20, 30, 40], acceleration=[1, 2, 3],
        angular_velocity=[4, 5, 6],
        centers=[[i, i + 1, i + 2] for i in range(4)],
        tires=[dict(vx=i, sx=i + 1, sy=i + 2, radius=i + 3,
                    capacity=i + 4, mz=i + 5, active=i + 6)
               for i in range(4)],
        pressure=[300000.0] * 4, balance={"work": {"brake": -8.0}},
        wall_time="ignored", raw_input="ignored", device_id="ignored",
    )


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_telemetry_requires_positive_integer_capacity(capacity):
    with pytest.raises(ValueError, match="capacity"):
        Telemetry(capacity)


def test_telemetry_clock_checks_survive_overwriting():
    telemetry = Telemetry(1)
    for frame in (5, 6, 8, 8, 7, 8):
        telemetry.append(_snapshot(frame * PERIOD))
    assert telemetry.summary() == dict(
        captured=6, retained=1, overwritten=5, clock_discontinuities=3,
    )

    invalid = _snapshot(9 * PERIOD)
    invalid["fx"].pop()
    with pytest.raises(ValueError, match="fx"):
        telemetry.append(invalid)
    telemetry.append(_snapshot(9 * PERIOD))
    assert telemetry.summary() == dict(
        captured=7, retained=1, overwritten=6, clock_discontinuities=3,
    )


def test_telemetry_archive_copies_and_whitelists(tmp_path):
    telemetry = Telemetry(2)
    telemetry.append(_snapshot(0.0))
    retained = _snapshot(PERIOD)
    telemetry.append(retained)
    retained["position"][0] = 99.0
    retained["pressure"][0] = 99.0
    retained["balance"]["work"]["brake"] = 99.0
    optional = _snapshot(2 * PERIOD)
    del optional["pressure"], optional["balance"]
    telemetry.append(optional)
    path = tmp_path / "telemetry.npz"
    telemetry.save(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with ZipFile(path) as archive:
        assert all(info.date_time == (1980, 1, 1, 0, 0, 0)
                   for info in archive.infolist())
    with np.load(path, allow_pickle=False) as archive:
        assert not {"raw_input", "wall_time", "device_id"} & set(archive.files)
        assert all(archive[name].dtype.kind in "if" for name in archive.files)
        np.testing.assert_array_equal(archive["time_s"], [PERIOD, 2 * PERIOD])
        np.testing.assert_array_equal(archive["position_m"][0], [1, 2, 3])
        np.testing.assert_array_equal(archive["pressure_pa"][0], [300000] * 4)
        np.testing.assert_array_equal(archive["brake_work_j"], [-8, np.nan])
        assert np.isnan(archive["pressure_pa"][1]).all()
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        telemetry.save(path)
    assert path.read_bytes() == original


def test_telemetry_empty_archive_has_consistent_shapes(tmp_path):
    telemetry = Telemetry(3)
    assert telemetry.arrays()["centers_m"].shape == (0, 4, 3)
    assert telemetry.arrays()["contact_vx_m_s"].shape == (0, 4)
    path = tmp_path / "empty.npz"
    telemetry.save(path)
    with np.load(path, allow_pickle=False) as archive:
        assert archive["time_s"].shape == (0,)
        assert archive["pressure_pa"].shape == (0, 4)


def test_telemetry_failed_save_can_be_retried(tmp_path, monkeypatch):
    def fail(stream, **arrays):
        stream.write(b"partial")
        raise OSError("write failed")

    telemetry = Telemetry(1)
    telemetry.append(_snapshot(0.0))
    path = tmp_path / "retry.npz"
    with monkeypatch.context() as patch:
        patch.setattr(np, "savez", fail)
        with pytest.raises(OSError, match="write failed"):
            telemetry.save(path)
    assert not path.exists()
    telemetry.save(path)
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["time_s"], [0.0])


def test_telemetry_accepts_native_publications(tmp_path):
    runner = build(Setup())
    telemetry = Telemetry(2)
    telemetry.append(runner.snapshot())
    snapshot = runner.step(steer=0.1, throttle=0.2, brake=0.3, clutch=0.4,
                           gear=2)
    telemetry.append(snapshot)
    assert telemetry.summary() == dict(
        captured=2, retained=2, overwritten=0, clock_discontinuities=0,
    )
    path = tmp_path / "native.npz"
    telemetry.save(path)
    with np.load(path, allow_pickle=False) as archive:
        keys = dict(
            time_s="time", steer_rad="steer", throttle="throttle",
            brake="brake", clutch="clutch", gear="gear",
            position_m="position", rpy_rad="rpy", speed_m_s="speed",
            engine_rpm="rpm", yaw_rate_rad_s="yaw_rate",
            steering_torque_nm="steering_torque", fx_n="fx", fy_n="fy",
            fz_n="fz", wheel_rate_rad_s="omega",
            brake_torque_nm="brake_torque", travel_m="travel",
            slip_x="slip_x", slip_y="slip_y",
            rack_m="rack", heading_rad="heading",
            drive_torque_nm="drive_torque", acceleration_m_s2="acceleration",
            angular_velocity_rad_s="angular_velocity", centers_m="centers",
            pressure_pa="pressure",
        )
        for name, key in keys.items():
            np.testing.assert_array_equal(archive[name][-1], snapshot[key])
        for name, key in dict(
            contact_vx_m_s="vx", slip_vx_m_s="sx", slip_vy_m_s="sy",
            radius_m="radius", capacity_n="capacity", aligning_nm="mz",
            active_stations="active",
        ).items():
            assert archive[name].shape == (2, 4)
            np.testing.assert_array_equal(
                archive[name][-1], [tire[key] for tire in snapshot["tires"]])
        for key, value in snapshot["balance"]["work"].items():
            assert archive[f"{key}_work_j"][-1] == value


def test_telemetry_new_arrays_are_independent_and_required():
    telemetry = Telemetry(2)
    snapshot = _snapshot(0)
    telemetry.append(snapshot)
    snapshot["centers"][0][0] = 99
    snapshot["tires"][0]["vx"] = 99
    arrays = telemetry.arrays()
    assert arrays["centers_m"].shape == (1, 4, 3)
    expected = dict(
        rack_m=0.012, heading_rad=[0.1, 0.2, 0.3, 0.4],
        drive_torque_nm=[10, 20, 30, 40], acceleration_m_s2=[1, 2, 3],
        angular_velocity_rad_s=[4, 5, 6], contact_vx_m_s=[0, 1, 2, 3],
        slip_vx_m_s=[1, 2, 3, 4], slip_vy_m_s=[2, 3, 4, 5],
        radius_m=[3, 4, 5, 6], capacity_n=[4, 5, 6, 7],
        aligning_nm=[5, 6, 7, 8], active_stations=[6, 7, 8, 9],
    )
    for name, value in expected.items():
        np.testing.assert_array_equal(arrays[name][0], value)
    assert arrays["centers_m"][0, 0, 0] == 0
    arrays["contact_vx_m_s"][0, 0] = 99
    arrays["centers_m"][0, 0, 0] = 99
    assert telemetry.arrays()["contact_vx_m_s"][0, 0] == 0
    assert telemetry.arrays()["centers_m"][0, 0, 0] == 0
    for key in ("rack", "heading", "drive_torque", "acceleration",
                "angular_velocity", "centers", "tires"):
        invalid = _snapshot(PERIOD)
        del invalid[key]
        with pytest.raises(KeyError):
            telemetry.append(invalid)
    for key in ("vx", "sx", "sy", "radius", "capacity", "mz", "active"):
        invalid = _snapshot(PERIOD)
        del invalid["tires"][2][key]
        with pytest.raises(KeyError):
            telemetry.append(invalid)
    for key in ("heading", "drive_torque", "acceleration",
                "angular_velocity", "centers", "tires"):
        invalid = _snapshot(PERIOD)
        invalid[key].pop()
        with pytest.raises(ValueError, match=key):
            telemetry.append(invalid)
    assert telemetry.summary()["captured"] == 1


def test_telemetry_save_permissions_ignore_umask(tmp_path):
    telemetry = Telemetry(1)
    path = tmp_path / "private.npz"
    previous = os.umask(0o777)
    try:
        telemetry.save(path)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
