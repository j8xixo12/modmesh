# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The vehicle setup file of the full vehicle (``suspension.car``)."""

import copy

import pytest

from solvcon.multibody.suspension import car, tuning


@pytest.fixture(scope="module")
def coilover_car():
    return car.VehicleModel.load("coilover_car")


def test_vehicle_setup_file(coilover_car):
    front = tuning.baseline(coilover_car.front)
    assert front["spring_rate"] == 60.0
    soft = coilover_car.with_setup(front={"spring_rate": 40.0})
    assert soft.front.spring_k == pytest.approx(40e3)
    assert coilover_car.front.spring_k == pytest.approx(60e3)
    raw = copy.deepcopy(coilover_car.raw)
    raw["setup"] = {"front": {"ride_height": -10.0}, "rear": {}}
    low = car.VehicleModel(raw, base_dir=car.DATA_DIR)
    assert low.front.static_travel == pytest.approx(0.01)
