"""P0/P6 alignment and longitudinal load-path audit for synthetic profiles."""

import numpy as np

from solvcon import multibody
from solvcon.multibody.suspension import kc, metrics

from .geometry import _check_finite, _design_models, mass_center, vehicle_model


_BUMP_M = np.array([-.04, -.03, -.02, -.01, -.001, 0, .001,
                    .01, .02, .03, .04], dtype="float64")
_REAR_BRAKE_SHARE = 0.30
_REAR_DRIVE_SHARE = 1.0
_MIRROR = np.array([1.0, -1.0, 1.0], dtype="float64")
_SCALARS = {
    "travel_m": "travel",
    "camber_rad": "camber",
    "toe_rad": "toe",
    "spring_motion_ratio": "motion_ratio",
    "kc_wheel_rate_n_per_m": "wheel_rate",
    "roll_center_height_m": "roll_center",
}
_VECTORS = {
    "contact_patch_m": "contact_patch",
    "patch_rate_m_per_m": "patch_rate",
    "center_rate_m_per_m": "center_rate",
    "roll_center_point_m": "roll_center_point",
}
_FRONT_SCALARS = {
    "caster_rad": "caster",
    "kpi_rad": "kpi",
    "trail_m": "trail",
    "scrub_m": "scrub",
}
_FRONT_VECTORS = {
    "kingpin_patch_plane_point_m": "kingpin_point",
    "kingpin_direction": "kingpin_dir",
}


def _corner_sweep(model, vm, cg_height):
    travels = model.static_travel + _BUMP_M
    bump = kc.bump_sweep(multibody, model, travels, steer=0.0)
    if not bump["completed"] or len(bump["travel"]) != len(travels):
        raise RuntimeError(f"{model.name}: {bump['message']}")
    if not np.allclose(bump["travel"], travels, rtol=0, atol=1e-9):
        raise RuntimeError(f"{model.name}: wrong K&C travel samples")

    channels = {**_SCALARS, **_VECTORS}
    if model.has_rack:
        channels.update(_FRONT_SCALARS)
        channels.update(_FRONT_VECTORS)
    sweep = {name: bump[key] for name, key in channels.items()}
    if not model.has_rack:
        # Normalize by the axle's rigid-body load transfer per unit total Fx.
        # q is vertical wheel-center travel, so d(center_z)/dq = 1.
        scale = vm.wheelbase / cg_height
        sweep["anti_lift_fraction"] = (
            -_REAR_BRAKE_SHARE * scale * bump["patch_rate"][:, 0])
        sweep["anti_squat_fraction"] = (
            -_REAR_DRIVE_SHARE * scale * bump["center_rate"][:, 0])
    for name, values in sweep.items():
        if not np.isfinite(values).all():
            raise RuntimeError(f"{model.name}: nonfinite {name}")
    return sweep


def _check_mirror(axle, left, right):
    for name, values in left.items():
        parity = _MIRROR if values.ndim == 2 else 1.0
        if not np.allclose(right[name], values * parity, rtol=0, atol=1e-8):
            raise RuntimeError(f"{axle}: left/right mismatch in {name}")


def _design_offset(models):
    """Mounting-face center for a fixed wheel datum, in design coordinates."""
    corners = {}
    for name, model in models.items():
        center = model.hp["wheel_center"]
        axis = model.spin_axis / np.linalg.norm(model.spin_axis)
        result = {
            "wheel_center_m": center.tolist(),
            "outward_spin_axis": axis.tolist(),
        }
        kingpin = model.kingpin_joints()
        if kingpin is not None:
            direction, point = metrics.ball_joint_axis(
                *(model.hp[joint] for joint in kingpin))
            wheel = metrics.wheel_geometry(
                center, np.eye(3, dtype="float64"), axis,
                model.wheel_radius, model.side)
            patch = wheel["contact_patch"]
            result["kingpin_patch_plane_point_m"] = (
                metrics.steering_axis_metrics(
                    direction, point, patch, model.side)["ground_point"]
                .tolist())
            road = patch.copy()
            road[2] = 0.0
            result["kingpin_road_point_m"] = metrics.steering_axis_metrics(
                direction, point, road, model.side)["ground_point"].tolist()
        for label, offset_m in (("zero", 0.0), ("plus_45_mm", 0.045)):
            result[label] = {
                "offset_m": offset_m,
                "hub_mount_m": (center + offset_m * axis).tolist(),
            }
        corners[name] = result

    tracks = {}
    for axle in ("front", "rear"):
        left, right = (corners[f"{axle}_{side}"] for side in ("left", "right"))
        zero = left["zero"]["hub_mount_m"][1] - right["zero"]["hub_mount_m"][1]
        plus = (left["plus_45_mm"]["hub_mount_m"][1]
                - right["plus_45_mm"]["hub_mount_m"][1])
        tracks[axle] = {
            "wheel_center_track_m": zero,
            "zero_hub_mount_track_m": zero,
            "plus_45_mm_hub_mount_track_m": plus,
            "hub_mount_track_change_m": plus - zero,
        }
    return {"corners": corners, "axles": tracks}


def audit(profile="hybrid"):
    """Return a JSON-safe SI audit of all four corners of a single profile.

    Each sweep is column-oriented. Signed anti fractions use 1.0 for 100%.
    """
    vm = vehicle_model(profile)
    total, cg_x, cg_height = mass_center(vm)
    models, wheel_loads = _design_models(vm)
    sweeps = {name: _corner_sweep(model, vm, cg_height)
              for name, model in models.items()}
    for axle in ("front", "rear"):
        _check_mirror(axle, sweeps[f"{axle}_left"], sweeps[f"{axle}_right"])
    result = {
        "profile": profile,
        "assumptions": {
            **vm.raw["tracklab"],
            "provenance": "Synthetic design assumptions; no measurements.",
            "reference_frame": "x forward, y left, z up; design road z = 0.",
            "design_preload": "Flat road, one tire station; wheel loads "
                              "and spring offsets use the vehicle design.",
            "rig": "Fixed chassis, zero rack travel, one rigid corner at a "
                   "time. Travel q is wheel-center z from design (+ bump). "
                   "Samples span +/-40 mm from static. K&C wheel rate is "
                   "the driver effort gradient, without tire or ARB loads.",
            "signs": "Global vectors mirror in y. Side-normalized scalars "
                     "match: negative camber is top in; toe-in, top-rear "
                     "caster, top-in KPI, outboard scrub and forward "
                     "kingpin ground point (mechanical trail) are positive.",
            "roll_center": "Kinematic front-view construction at y = 0; "
                           "height is z in the fixed design frame.",
            "kingpin": "Front ball-joint line, evaluated with K&C scrub and "
                       "trail at contact patch z. Rear has no rack or "
                       "defined geometric kingpin.",
            "offset_datum": "Design wheel centers, outward spin axes, road, "
                            "contact patches and suspension hardpoints are "
                            "fixed. Mount = center + offset * outward axis. "
                            "Only mounting-face centers move; both front "
                            "kingpin intersections and wheel track stay "
                            "fixed. This does not simulate fitting a wheel "
                            "of another offset to an unchanged hub.",
            "rear_load_paths": "Outboard braking transmits Fx at the "
                               "instantaneous upright-fixed patch point; "
                               "inboard drive transmits equivalent Fx at "
                               "the wheel center with drive reaction taken "
                               "at the chassis. No driveline geometry, "
                               "tire compliance or dynamic pitch modeled.",
            "rear_brake_share": _REAR_BRAKE_SHARE,
            "rear_drive_share": _REAR_DRIVE_SHARE,
            "longitudinal_force_split": "Equal left/right forces per axle.",
            "virtual_work": "Qq = Fx * dx/dq. Braking Fx < 0 and Qq > 0 "
                            "resists lift; drive Fx > 0 and Qq < 0 resists "
                            "squat. Both anti fractions = -rear force share "
                            "* dx/dq * wheelbase / whole-car CG height. "
                            "Reference "
                            "axle transfer is abs(total Fx) * CG height / "
                            "wheelbase, split equally between corners.",
        },
        "wheelbase_m": vm.wheelbase,
        "total_mass_kg": total,
        "cg_x_m": cg_x,
        "cg_height_m": cg_height,
        "sprung_cg_x_m": vm.cg_x,
        "sprung_cg_height_m": vm.cg_height,
        "bump_from_static_m": _BUMP_M.tolist(),
        "design_wheel_load_n": wheel_loads,
        "corners": {
            name: {
                "static_travel_m": models[name].static_travel,
                "spring_rate_n_per_m": models[name].spring_k,
                "spring_free_offset_m": models[name].spring_free_offset,
                "bump_sweep": {key: data.tolist()
                               for key, data in sweep.items()},
            }
            for name, sweep in sweeps.items()
        },
        "design_offset": _design_offset(models),
        "checks": {"finite_sweeps": True, "mirrored_sweeps": True},
    }
    _check_finite(result, profile)
    return result


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
