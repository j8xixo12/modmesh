import json
import math

import numpy as np
import pytest

from solvcon import multibody
from solvcon.multibody.suspension import car, corner, metrics
from solvcon.multibody.tools.arrays import result_arrays
from tracklab import alignment as alignment_module
from tracklab.alignment import audit
from tracklab.geometry import vehicle_model
from tracklab.vehicle import Setup, design


@pytest.fixture(scope="module", params=["street", "hybrid", "cup"])
def alignment(request):
    return audit(request.param)


def test_four_corner_kinematics(alignment):
    json.dumps(alignment, allow_nan=False)
    assert set(alignment["corners"]) == set(car.CORNERS)
    offsets = np.array(alignment["bump_from_static_m"], dtype="float64")
    assert offsets[[0, -1]] == pytest.approx([-.04, .04])
    assert np.all(np.diff(offsets) > 0)
    static = list(offsets).index(0)
    street = alignment["profile"] == "street"
    models, loads = design(vehicle_model(alignment["profile"]),
                           Setup(profile=alignment["profile"]))

    for name, corner_data in alignment["corners"].items():
        front = name.startswith("front")
        left = name.endswith("left")
        sweep = corner_data["bump_sweep"]
        load = loads[0 if front else 1]
        assert alignment["design_wheel_load_n"][name] == pytest.approx(load)
        assert corner_data["spring_free_offset_m"] == pytest.approx(
            models[name].spring_free_offset)
        assert sweep["travel_m"] == pytest.approx(
            corner_data["static_travel_m"] + offsets)
        camber = (-0.8 if front else -1.2) if street else -2.0
        assert sweep["camber_rad"][static] == pytest.approx(
            math.radians(camber), abs=1e-8)
        assert sweep["camber_rad"][-1] < sweep["camber_rad"][0]
        toe_in = (0.0, 0.12) if street else (0.02, 0.09)
        toe = math.radians(toe_in[0 if front else 1])
        assert sweep["toe_rad"][static] == pytest.approx(toe, abs=1e-8)
        assert all(.85 < ratio < .95 for ratio in sweep["spring_motion_ratio"])
        assert min(sweep["kc_wheel_rate_n_per_m"]) > 0
        assert sweep["roll_center_height_m"][-1] < (
            sweep["roll_center_height_m"][0])
        roll_points = np.array(sweep["roll_center_point_m"], dtype="float64")
        assert roll_points[:, 1] == pytest.approx(
            np.zeros(len(offsets), dtype="float64"))
        assert roll_points[:, 2] == pytest.approx(
            sweep["roll_center_height_m"])
        assert (sweep["contact_patch_m"][static][1] > 0) == left
        if front:
            caster = math.atan2(28, 230) if street else math.radians(8)
            assert sweep["caster_rad"][static] == pytest.approx(caster)
            assert sweep["kpi_rad"][static] == pytest.approx(.205743, abs=1e-6)
            assert sweep["trail_m"][static] == pytest.approx(
                .036953 if street else .040782, abs=1e-6)
            assert sweep["scrub_m"][static] == pytest.approx(
                .008412 if street else .014725, abs=1e-6)
        else:
            assert {"caster_rad", "kpi_rad", "trail_m", "scrub_m"}.isdisjoint(
                sweep)

    for axle in ("front", "rear"):
        corners = alignment["corners"]
        left = corners[f"{axle}_left"]["bump_sweep"]
        right = corners[f"{axle}_right"]["bump_sweep"]
        for key, value in left.items():
            data = np.array(value, dtype="float64")
            if data.ndim == 2:
                data *= [1, -1, 1]
            mirrored = np.array(right[key], dtype="float64")
            assert mirrored == pytest.approx(data, abs=1e-8)


def test_rear_anti_fractions_and_instantaneous_rates(alignment):
    vm = vehicle_model(alignment["profile"])
    models = car.corner_models(multibody, vm)
    offsets = alignment["bump_from_static_m"]
    for name in ("rear_left", "rear_right"):
        sweep = alignment["corners"][name]["bump_sweep"]
        patch_rate = np.array(
            sweep["patch_rate_m_per_m"], dtype="float64")[:, 0]
        center_rate = np.array(
            sweep["center_rate_m_per_m"], dtype="float64")[:, 0]
        transfer = alignment["cg_height_m"] / vm.wheelbase
        assert alignment["sprung_cg_height_m"] == vm.cg_height
        assert alignment["cg_height_m"] < vm.cg_height
        assert sweep["anti_lift_fraction"] == pytest.approx(
            -.30 * patch_rate / transfer)
        assert sweep["anti_squat_fraction"] == pytest.approx(
            -center_rate / transfer)
        assert min(sweep["anti_lift_fraction"]) > 0
        assert sweep["anti_squat_fraction"][0] > 0
        assert sweep["anti_squat_fraction"][-1] < 0

        model = models[name]
        for index in (0, offsets.index(0), len(offsets) - 1):
            q = sweep["travel_m"][index]
            check_step = 1e-4
            system, rig = corner.kc_rig(multibody, model, travel=q)
            solved = result_arrays(system.sweep(
                rig.travel, [rig.z0 + q + step
                             for step in [-check_step, 0, check_step]]))
            assert solved["completed"]
            upright = rig.nums["upright"]
            centers = solved["positions"][:, upright]
            poses = [metrics.rot(quat)
                     for quat in solved["quaternions"][:, upright]]
            patch = np.array(sweep["contact_patch_m"][index], dtype="float64")
            # Freeze the central contact point on the upright for virtual work.
            local = poses[1].T @ (patch - centers[1])
            points = [center + pose @ local
                      for center, pose in zip(centers, poses)]
            width = 2 * check_step
            assert (points[2] - points[0]) / width == pytest.approx(
                sweep["patch_rate_m_per_m"][index], abs=2e-6)
            assert (centers[2] - centers[0]) / width == pytest.approx(
                sweep["center_rate_m_per_m"][index], abs=2e-6)


def test_fixed_wheel_datum_offset(alignment):
    offset = alignment["design_offset"]
    static = alignment["bump_from_static_m"].index(0)
    for axle, wheel_track in (("front", 1.49), ("rear", 1.50)):
        mounts = []
        for side in ("left", "right"):
            name = f"{axle}_{side}"
            data = offset["corners"][name]
            axis = np.array(data["outward_spin_axis"], dtype="float64")
            center = np.array(data["wheel_center_m"], dtype="float64")
            mount = np.array(data["plus_45_mm"]["hub_mount_m"],
                             dtype="float64")
            assert np.linalg.norm(axis) == pytest.approx(1.0)
            assert data["zero"]["hub_mount_m"] == pytest.approx(center)
            assert mount - center == pytest.approx(0.045 * axis)
            assert mount[2] > center[2]
            mounts.append(mount)
            if axle == "front":
                sweep = alignment["corners"][name]["bump_sweep"]
                patch_point = sweep["kingpin_patch_plane_point_m"][static]
                assert data["kingpin_patch_plane_point_m"] == pytest.approx(
                    patch_point, abs=1e-8)
                road_point = data["kingpin_road_point_m"]
                assert road_point[2] == pytest.approx(0.0, abs=1e-12)
                direction = np.array(sweep["kingpin_direction"][static],
                                     dtype="float64")
                assert np.cross(
                    road_point - np.array(patch_point, dtype="float64"),
                    direction) == pytest.approx([0, 0, 0], abs=1e-8)
        track = offset["axles"][axle]
        assert track["wheel_center_track_m"] == pytest.approx(wheel_track)
        assert track["zero_hub_mount_track_m"] == pytest.approx(wheel_track)
        assert track["plus_45_mm_hub_mount_track_m"] == pytest.approx(
            mounts[0][1] - mounts[1][1])
        assert .0898 < track["hub_mount_track_change_m"] < .090


def test_invalid_profile():
    with pytest.raises(ValueError, match="unknown profile"):
        audit("unknown")


@pytest.mark.parametrize("channel", ["kpi", "trail", "patch_rate"])
def test_rejects_nonfinite_sweep(monkeypatch, channel):
    original = alignment_module.kc.bump_sweep

    def bad_sweep(*args, **kwargs):
        result = original(*args, **kwargs)
        result[channel][0] = np.nan
        return result

    monkeypatch.setattr(alignment_module.kc, "bump_sweep", bad_sweep)
    with pytest.raises(RuntimeError, match="nonfinite"):
        audit()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
