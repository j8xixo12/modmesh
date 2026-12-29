"""Synthetic full-car checks of differential drive and coast limits."""

import pytest

from tracklab.vehicle import Setup, build


def check_powertrain(snapshot, enabled):
    power = snapshot["powertrain"]
    axle = power["left_torque"] + power["right_torque"]
    shaft_power = power["clutch_torque"] * power["shaft_speed"]
    drive = shaft_power >= 0
    cap = (0.2593 if drive else 0.3939) * abs(axle) / 2 + 9.6
    transfer = power["lsd_torque"]
    assert power["lsd_loss"] >= -1e-9
    efficiency = 0.94 if drive else 1 / 0.94
    assert axle == pytest.approx(2.991 * 2.866 * power["clutch_torque"]
                                 * efficiency, abs=1e-7)
    assert power["left_torque"] == pytest.approx(axle / 2 - transfer)
    assert power["right_torque"] == pytest.approx(axle / 2 + transfer)
    if not enabled:
        assert transfer == 0
        assert power["lsd_loss"] == 0
        return None
    assert abs(transfer) <= cap + 1e-8
    if abs(axle) > 1 and abs(transfer) == pytest.approx(cap, abs=1e-7):
        assert power["lsd_loss"] > 0
        return "drive" if drive else "coast"
    return None


@pytest.mark.parametrize("enabled", [True, False])
def test_lsd_flat_drive_and_coast(enabled):
    car = build(Setup(speed=10, rpm=2750, scalar=True, stations=3,
                      lsd=enabled))
    hits = set()
    for frame in range(630):
        snapshot = car.step(gear=2, clutch=1, steer=1.8,
                            throttle=1 if frame < 325 else 0)
        hits.add(check_powertrain(snapshot, enabled))
    if enabled:
        assert {"drive", "coast"} <= hits


@pytest.mark.parametrize("enabled", [True, False])
def test_lsd_split_road_drive(enabled):
    car = build(Setup(speed=10, rpm=2750, scalar=True, stations=3,
                      road="split", lsd=enabled))
    hits = set()
    for _ in range(325):
        snapshot = car.step(gear=2, clutch=1, throttle=1)
        hits.add(check_powertrain(snapshot, enabled))
    if enabled:
        assert "drive" in hits


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
