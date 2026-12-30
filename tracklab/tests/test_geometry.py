import json
import math

import numpy as np
import pytest

from solvcon import multibody
from solvcon.multibody.suspension import axle, car
from tracklab import geometry
from tracklab.geometry import audit, mass_center, vehicle_model
from tracklab.vehicle import Setup, design


def test_hybrid_topology_and_full_vehicle_build():
    vm = vehicle_model()
    assert isinstance(vm, car.VehicleModel)
    assert vm.name == "mx5-synthetic-hybrid"
    assert vm.wheelbase == pytest.approx(2.310)
    assert vm.steer_ratio == pytest.approx(15.5)

    models = car.corner_models(multibody, vm)
    for axle_name, x, half_track, outer_count in (
        ("front", 0, 0.745, 3), ("rear", -2.310, 0.750, 5),
    ):
        left = models[f"{axle_name}_left"]
        right = models[f"{axle_name}_right"]
        assert len(left.links) == 5
        assert len({tuple(left.hp[outer])
                    for _, _, outer in left.links.values()}) == outer_count
        assert bool(left.kingpin_joints()) == (axle_name == "front")
        assert left.has_rack == (axle_name == "front")
        if left.has_rack:
            assert left.links["tie_rod"][0] == "rack"
            assert list(right.rack_axis) == pytest.approx(-left.rack_axis)

        for model, y in ((left, half_track), (right, -half_track)):
            assert not model.arms and not model.has_arm
            assert model.spring_body() == "upright"
            assert model.spring_free_offset > 0
            assert model.stops["droop_travel"] < 0 < model.stops["bump_travel"]
            assert model.arb["mass"] > 0
            assert model.upright_mass == 35
            ix, iy, iz = model.upright_inertia
            assert ix >= 1.1 and iz >= 1.1 and iy >= 1.6
            assert model.wheel_radius == pytest.approx(0.300)
            assert model.hp["wheel_center"] == pytest.approx((x, y, 0.300))

        roll = axle.roll_sweep(multibody, left, [-0.004, 0, 0.004])
        assert roll["raw"]["completed"]
        assert np.all(roll["roll_stiffness"] > 0)

    system, handles = car.build(multibody, vm, models=models, with_slip=True)
    assert set(handles["stops"]) == set(car.CORNERS)
    assert set(handles["arbs"]) == {"front", "rear"}
    body_numbers = {number for number, _ in handles["bodies"]}
    body_numbers.update(i for nums in handles["arb_nums"].values()
                        for i in nums)
    positions = np.asarray(system.get_body_positions())
    assert body_numbers == set(range(1, len(positions)))
    assert len(body_numbers) == 11
    assert np.isfinite(positions).all()


@pytest.mark.parametrize(
    "profile, mass, sprung, camber, rates",
    [
        ("street", 1066.0, 915.0, (-0.8, -1.2), (35000.0, 27000.0)),
        ("hybrid", 1066.0, 915.0, (-2.0, -2.0), (87563.4, 52538.1)),
        ("cup", 1122.6, 971.6, (-2.0, -2.0), (87563.4, 52538.1)),
    ],
)
def test_solver_audit(profile, mass, sprung, camber, rates):
    vm = vehicle_model(profile)
    result = audit(vm)
    models, loads = design(vm, Setup(profile=profile))
    for axle_name, load in zip(("front", "rear"), loads):
        for side in ("left", "right"):
            name = f"{axle_name}_{side}"
            assert result["design_wheel_load_n"][name] == pytest.approx(load)
            assert models[name].spring_free_offset == pytest.approx(
                result[axle_name]["spring_free_offset_m"])
    json.dumps(result, allow_nan=False)
    assert result["mass"]["total_kg"] == pytest.approx(mass)
    bodies = result["mass"]["bodies_kg"]
    assert len(bodies) == 11
    assert sum(bodies.values()) == pytest.approx(mass)
    assert bodies["chassis"] == pytest.approx(sprung)
    for side in ("left", "right"):
        assert bodies[f"front_{side}_rack"] == 1.5
        assert bodies[f"front_{side}_bar_half"] == 2.5
        assert bodies[f"rear_{side}_bar_half"] == 1.5
    assert result["track_m"] == pytest.approx({"front": 1.490, "rear": 1.500})

    front, rear = result["front"], result["rear"]
    assert 0 < front["caster_rad"] < math.radians(12)
    assert abs(front["scrub_m"]) < 0.025
    assert 0 < front["trail_m"] < 0.065
    assert rear["scrub_m"] is None and rear["trail_m"] is None
    toe = (0.0, 0.12) if profile == "street" else (0.02, 0.09)
    assert front["toe_rad"] == pytest.approx(math.radians(toe[0]), abs=1e-7)
    assert rear["toe_rad"] == pytest.approx(math.radians(toe[1]), abs=1e-7)
    for corner, angle, rate in zip((front, rear), camber, rates):
        assert corner["camber_rad"] == pytest.approx(
            math.radians(angle), abs=1e-7)
        assert corner["spring_rate_n_per_m"] == pytest.approx(rate, abs=0.1)
        assert 0.8 < corner["spring_motion_ratio"] < 1.1
        assert corner["kc_wheel_rate_n_per_m"] > 0
        sweep = corner["bump_sweep"]
        assert sweep["travel_m"] == pytest.approx(
            [-0.04, -0.002, 0, 0.002, 0.04])
        assert sweep["camber_rad"][-1] < sweep["camber_rad"][0]
        assert 0 < abs(corner["bump_steer_rad_per_m"]) < 0.2

    steer = result["steering"]
    rack_sweep = steer["front_left_sweep"]
    assert rack_sweep["rack_m"] == pytest.approx(
        [-0.02, -0.005, 0, 0.005, 0.02])
    assert np.all(np.diff(rack_sweep["toe_rad"]) > 0)
    assert -11 < steer["mean_front_heading_gain_rad_per_m"] < -7
    left, right = steer["mean_front_heading_change_rad"]
    assert left > 0 > right


def test_profile_tire_and_suspension_choices():
    street, hybrid, cup = map(vehicle_model, ("street", "hybrid", "cup"))
    assert street.front.tire_k == hybrid.front.tire_k < cup.front.tire_k
    assert street.mu_axle == pytest.approx(hybrid.mu_axle)
    assert min(cup.mu_axle) > max(hybrid.mu_axle)
    assert street.front.arb["k"] < hybrid.front.arb["k"] == cup.front.arb["k"]
    with pytest.raises(ValueError, match="unknown profile"):
        vehicle_model("race")


@pytest.mark.parametrize("profile", ["street", "hybrid", "cup"])
def test_mass_center_matches_built_body_positions(profile):
    vm = vehicle_model(profile)
    models = car.corner_models(multibody, vm)
    system, handles = car.build(multibody, vm, models=models)
    bodies = list(handles["bodies"])
    for axle_name, numbers in handles["arb_nums"].items():
        for side, number in zip(("left", "right"), numbers):
            bodies.append((number, models[f"{axle_name}_{side}"].arb["mass"]))
    positions = np.asarray(system.get_body_positions())
    mass = sum(value for _, value in bodies)
    center = sum(value * positions[number] for number, value in bodies) / mass
    assert mass_center(vm) == pytest.approx((mass, center[0], center[2]))


@pytest.mark.parametrize("channel", ["kpi", "trail", "wheel_rate"])
def test_audit_rejects_nonfinite_front_sweep(monkeypatch, channel):
    original = geometry.kc.bump_sweep

    def bad_sweep(mbs, model, travels):
        result = original(mbs, model, travels)
        if model.has_rack:
            result[channel][0] = np.nan
        return result

    monkeypatch.setattr(geometry.kc, "bump_sweep", bad_sweep)
    with pytest.raises(RuntimeError, match="nonfinite"):
        audit(vehicle_model())


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
