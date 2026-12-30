"""Synthetic suspension geometry for the track lab.

The left-corner input tables use the VehicleModel file units (mm, N/mm,
N s/mm, kg and kg m^2). VehicleModel converts to SI and places the rear
axle at x = -wheelbase. The design datum is on the road under the front
axle centerline; x is forward, y left, z up.
"""

import math

import numpy as np

from solvcon import multibody
from solvcon.multibody.suspension import car, kc


_WHEELBASE_MM = 2310.0
_RADIUS_MM = 300.0
_UPRIGHT_KG = 35.0
_RACK_HALF_KG = 1.5
_BAR_HALF_KG = (2.5, 1.5)
_STEERING_RATIO = 15.5
_CUP_MARKINGS = (500, 300)
_LBF_PER_IN_TO_N_PER_MM = 4.4482216152605 / 25.4
_PROFILES = {
    "street": (1066.0, "street curb mass", False, False),
    "hybrid": (1066.0, "street curb mass", True, False),
    "cup": (1122.6, "Cup comparison mass", True, True),
}


def _front_links(cup_suspension):
    lower = (12, 698, 205)
    upper_x = lower[0] - (435 - lower[2]) * math.tan(math.radians(8.0))
    upper = (upper_x if cup_suspension else -16, 650, 435)
    return {
        "lower_front": {"chassis": (166, 363, 235), "upright": lower},
        "lower_rear": {"chassis": (-153, 385, 235), "upright": lower},
        "upper_front": {"chassis": (106, 398, 440), "upright": upper},
        "upper_rear": {"chassis": (-137, 415, 440), "upright": upper},
        "tie_rod": {"rack": (-114, 370, 273),
                    "upright": (-108, 682, 247)},
    }


def _rear_links():
    return {
        "lower_lateral": {"chassis": (-82, 380, 251),
                          "upright": (-44, 699, 215)},
        "lower_diagonal": {"chassis": (273, 488, 255),
                           "upright": (62, 686, 221)},
        "upper_lateral": {"chassis": (-99, 424, 427),
                          "upright": (-42, 665, 423)},
        "upper_diagonal": {"chassis": (197, 487, 413),
                           "upright": (50, 656, 411)},
        "toe_link": {"chassis": (155, 408, 281),
                     "upright": (127, 692, 253)},
    }


def _corner(front, profile, cup_suspension, cup_tire):
    index = 0 if front else 1
    axle = ("front", "rear")[index]
    camber = -2.0 if cup_suspension else (-0.8, -1.2)[index]
    tilt = math.radians(-camber)
    toe_in = (0.02, 0.09) if cup_suspension else (0.0, 0.12)
    toe = math.radians(toe_in[index])
    rate = (_CUP_MARKINGS[index] * _LBF_PER_IN_TO_N_PER_MM
            if cup_suspension else (35.0, 27.0)[index])
    data = {
        "name": f"mx5-synthetic-{profile}-{axle}",
        "type": "double_wishbone" if front else "multilink",
        "source": "Original synthetic hardpoints and setup assumptions.",
        "wheel": {
            "center": (0.0, (745.0, 750.0)[index], _RADIUS_MM),
            "radius": _RADIUS_MM,
            "spin_axis": (math.cos(tilt) * math.sin(toe),
                          math.cos(tilt) * math.cos(toe), math.sin(tilt)),
        },
        "links": _front_links(cup_suspension) if front else _rear_links(),
        "upright": {"mass": _UPRIGHT_KG, "inertia": (1.2, 1.7, 1.2)},
        "spring": {
            "chassis": ((24, 535, 659), (-38, 560, 650))[index],
            "upright": ((0, 684, 239), (-56, 691, 238))[index],
            "k": rate,
            "c": ((3.8, 3.0) if cup_suspension else (2.4, 2.0))[index],
        },
        "stops": {"bump_travel": 50 if cup_suspension else 65,
                  "droop_travel": -55 if cup_suspension else -70,
                  "k": 110.0, "k2": 1.8, "c": 1.2},
        "arb": {
            "bar_pivot": ((-233, 403, 295), (236, 427, 310))[index],
            "arm_tip": ((-100, 627, 295), (115, 641, 310))[index],
            "link_point": ((-102, 647, 194), (114, 665, 206))[index],
            "axis": (0.0, 1.0, 0.0),
            "k": ((760.0, 330.0) if cup_suspension
                  else (420.0, 210.0))[index],
            "mass": _BAR_HALF_KG[index],
            "inertia": ((0.065, 0.028, 0.085), (0.041, 0.015, 0.051))[index],
        },
        "tire": {"k": 260.0 if cup_tire else 205.0, "c": 0.25},
    }
    if front:
        data["rack"] = {"axis": (0.0, 1.0, 0.0), "mass": _RACK_HALF_KG}
    return data


def vehicle_model(profile="hybrid") -> car.VehicleModel:
    """Build a fresh research model for ``street``, ``hybrid`` or ``cup``.

    Hybrid combines street curb mass and tire assumptions with candidate Cup
    suspension settings. Cup changes the mass and tires for comparison only.
    None of these profiles represents a measured or authentic chassis.
    """
    if profile not in _PROFILES:
        raise ValueError(
            f"unknown profile {profile!r}; use street, hybrid, or cup")
    nominal_mass, mass_basis, cup_suspension, cup_tire = _PROFILES[profile]
    front = _corner(True, profile, cup_suspension, cup_tire)
    rear = _corner(False, profile, cup_suspension, cup_tire)
    other_mass = 2 * (front["upright"]["mass"] + rear["upright"]["mass"]
                      + front["rack"]["mass"] + front["arb"]["mass"]
                      + rear["arb"]["mass"])
    return car.VehicleModel({
        "name": f"mx5-synthetic-{profile}",
        "source": "Original synthetic geometry; research comparison only.",
        "front": front,
        "rear": rear,
        "wheelbase": _WHEELBASE_MM,
        "sprung_mass": nominal_mass - other_mass,
        "front_fraction": 0.52,
        "cg_height": 480.0,
        "sprung_inertia": (365.0, 1060.0, 1270.0),
        "steer_ratio": _STEERING_RATIO,
        "tire": {
            "cornering_stiffness": 1450.0 if cup_tire else 1050.0,
            "mu": 1.35 if cup_tire else 1.0,
            "relaxation_length": 0.30,
        },
        "tracklab": {
            "profile": profile,
            "nominal_mass_kg": nominal_mass,
            "mass_basis": mass_basis,
            "tire_basis": "Cup candidate" if cup_tire else "street",
            "spring_rate_basis": (
                "Inferred from 500/300 markings assuming lbf/in."
                if cup_suspension else "Synthetic street rate choices."
            ),
        },
    })


def _wheel_frame(camber, toe):
    """Left wheel frame with forward, outward and up axes as columns."""
    ct, st = math.cos(toe), math.sin(toe)
    cc, sc = math.cos(camber), math.sin(camber)
    return np.array(((ct, st * cc, st * sc),
                     (-st, ct * cc, ct * sc),
                     (0.0, -sc, cc)), dtype="float64")


def _apply_alignment(model, *, camber, toe, caster=0.0):
    """Set design alignment on a synthetic left corner before preload.

    Rotate the upright attachments about the wheel center. On the front
    corner, set caster with a fore/aft shift of the upper ball joint.
    Chassis and rack pivots stay fixed; the rig derives new link lengths.
    """
    if not (camber or toe or caster):
        return

    joints = model.kingpin_joints()
    if joints is not None:
        lower, upper = joints
        upper_points = [upper, *model.coincident_points(upper)]
        dx, _, dz = model.hp[upper] - model.hp[lower]
        target_caster = math.atan2(-dx, dz) + math.radians(caster)

    if camber or toe:
        sx, sy, sz = model.spin_axis
        old_camber = math.atan2(-sz, math.hypot(sx, sy))
        old_toe = math.atan2(sx, sy)
        target = _wheel_frame(old_camber + math.radians(camber),
                              old_toe + math.radians(toe))
        rotation = target @ _wheel_frame(old_camber, old_toe).T
        center = model.hp["wheel_center"]
        for name in model.upright_point_names():
            if name != "wheel_center":
                point = center + rotation @ (model.hp[name] - center)
                model.set_hardpoint(name, point)
        model.spin_axis = target[:, 1].copy()

    if joints is not None:
        x_lower, _, z_lower = model.hp[lower]
        _, y_upper, z_upper = model.hp[upper]
        x_upper = x_lower - (z_upper - z_lower) * math.tan(target_caster)
        for name in upper_points:
            model.set_hardpoint(name, (x_upper, y_upper, z_upper))


def mass_center(vm) -> tuple:
    """Return total mass and whole-car x and z CG at the design pose.

    This helper describes the synthetic tracklab topology: massless links,
    uprights containing wheels, rack halves and bar halves at their pivots.
    """
    bodies = [(vm.sprung_mass, vm.cg_x, vm.cg_height)]
    for model in (vm.front, vm.rear):
        if model.arms or model.has_rocker or model.has_arm:
            raise ValueError("mass_center requires the tracklab topology")
        for _ in range(2):
            wheel = model.upright_points()["wheel_center"]
            bodies.append((model.upright_mass, wheel[0], wheel[2]))
            if model.has_rack:
                rack = model.chassis_point("tie_rod_inner")
                bodies.append((model.rack_mass, rack[0], rack[2]))
            if model.arb is not None:
                pivot = model.hp["arb_pivot"]
                bodies.append((model.arb["mass"], pivot[0], pivot[2]))
    total = math.fsum(body[0] for body in bodies)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("invalid total mass")
    x = math.fsum(m * x for m, x, _ in bodies) / total
    z = math.fsum(m * z for m, _, z in bodies) / total
    if not math.isfinite(x) or not math.isfinite(z) or z <= 0:
        raise ValueError("invalid mass center")
    return total, x, z


def _check_finite(value, label):
    if isinstance(value, dict):
        for key, item in value.items():
            _check_finite(item, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_finite(item, label)
    elif isinstance(value, (int, float)) and not math.isfinite(value):
        raise RuntimeError(f"{label}: nonfinite value")


def _check_sweep(result, label, count, coordinate):
    if not result["completed"] or len(result[coordinate]) != count:
        raise RuntimeError(f"{label}: incomplete sweep: {result['message']}")


def _design_models(vm):
    from .vehicle import Setup, design

    profile = vm.raw.get("tracklab", {}).get("profile", "hybrid")
    models, loads = design(vm, Setup(profile=profile))
    wheel_loads = {f"{axle}_{side}": float(load)
                   for axle, load in zip(("front", "rear"), loads)
                   for side in ("left", "right")}
    return models, wheel_loads


def _corner_audit(model):
    z = model.static_travel
    travels = [z + offset for offset in (-0.04, -0.002, 0, 0.002, 0.04)]
    bump = kc.bump_sweep(multibody, model, travels)
    _check_sweep(bump, model.name, len(travels), "travel")
    channels = ("travel", "motion_ratio", "wheel_rate", "camber", "toe")
    if model.kingpin_joints() is not None:
        channels += ("caster", "kpi", "scrub", "trail")
    for key in channels:
        _check_finite(bump[key].tolist(), f"{model.name}.{key}")
    center = 2
    mr = float(bump["motion_ratio"][center])
    result = {
        "loaded_wheel_radius_m": model.wheel_radius,
        "spring_rate_n_per_m": model.spring_k,
        "spring_free_offset_m": model.spring_free_offset,
        "spring_motion_ratio": mr,
        "spring_rate_at_wheel_n_per_m": model.spring_k * mr**2,
        "kc_wheel_rate_n_per_m": float(bump["wheel_rate"][center]),
        "camber_rad": float(bump["camber"][center]),
        "toe_rad": float(bump["toe"][center]),
        "bump_steer_rad_per_m": float(
            (bump["toe"][3] - bump["toe"][1]) / (travels[3] - travels[1])),
        "kingpin_method": bump["kingpin_method"],
        "bump_sweep": {
            "travel_m": bump["travel"].tolist(),
            "camber_rad": bump["camber"].tolist(),
            "toe_rad": bump["toe"].tolist(),
            "spring_motion_ratio": bump["motion_ratio"].tolist(),
        },
    }
    for key, unit in (("caster", "rad"), ("kpi", "rad"),
                      ("scrub", "m"), ("trail", "m")):
        value = float(bump[key][center])
        if model.kingpin_joints() is not None and not math.isfinite(value):
            raise RuntimeError(f"{model.name}: nonfinite {key}")
        result[f"{key}_{unit}"] = value if math.isfinite(value) else None
    _check_finite(result, model.name)
    return result


def audit(vm: car.VehicleModel) -> dict:
    """Run solver K&C at static travel and return a JSON-safe SI audit.

    Corner readings describe the left side (toe-in positive). Travel is
    measured from design, positive in bump. The steering reference uses the
    complete vehicle at rest, positive heading to the left. Positive rack
    means leftward translation of both rack halves. The K&C wheel rate is
    the driver effort gradient with spring preload and changing geometry,
    without tires or anti-roll bars.
    """
    models, wheel_loads = _design_models(vm)
    _, handles = car.build(multibody, vm, models=models)
    by_number = dict(handles["bodies"])
    masses = {"chassis": handles["bodies"][0][1]}
    for name, corner in handles["corners"].items():
        for body, number in corner.nums.items():
            masses[f"{name}_{body}"] = by_number[number]
    # The bar halves exist in the system outside car.build's load-body list.
    for axle in handles["arbs"]:
        for side in ("left", "right"):
            name = f"{axle}_{side}"
            masses[f"{name}_bar_half"] = models[name].arb["mass"]

    front = models["front_left"]
    rear = models["rear_left"]
    racks = [-0.02, -0.005, 0.0, 0.005, 0.02]
    steer = kc.steer_sweep(multibody, front, racks, travel=front.static_travel)
    _check_sweep(steer, front.name, len(racks), "rack")
    for key in ("rack", "toe", "camber"):
        _check_finite(steer[key].tolist(), f"{front.name}.{key}")
    reference = 0.005
    angle_neg = car.kinematic_steer(multibody, vm, -reference)
    angle_pos = car.kinematic_steer(multibody, vm, reference)
    total, cg_x, cg_height = mass_center(vm)
    result = {
        "name": vm.name,
        "source": vm.source,
        "assumptions": {
            **vm.raw.get("tracklab", {}),
            "geometry": "Synthetic hardpoints and alignment; x forward, "
                        "y left, z up, road datum under front axle.",
            "mass": "Uprights include wheels; distance links are massless "
                    "constraints. Rack and bar masses are per half.",
            "setup": "CG, inertia, dampers, stops, bars, tire parameters "
                     "and steering ratio are modeling choices.",
            "design_preload": "Flat road, one tire station; wheel loads "
                              "and spring offsets use the vehicle design.",
        },
        "mass": {
            "bodies_kg": masses,
            "total_kg": total,
            "cg_x_m": cg_x,
            "cg_height_m": cg_height,
            "sprung_cg_x_m": vm.cg_x,
            "sprung_cg_height_m": vm.cg_height,
        },
        "wheelbase_m": vm.wheelbase,
        "track_m": {"front": vm.track(True), "rear": vm.track(False)},
        "design_wheel_load_n": wheel_loads,
        "front": _corner_audit(front),
        "rear": _corner_audit(rear),
        "steering": {
            "steering_ratio": vm.steer_ratio,
            "front_left_sweep": {
                "rack_m": steer["rack"].tolist(),
                "toe_rad": steer["toe"].tolist(),
                "camber_rad": steer["camber"].tolist(),
            },
            "reference_rack_m": [-reference, reference],
            "mean_front_heading_change_rad": [float(angle_neg),
                                              float(angle_pos)],
            "mean_front_heading_gain_rad_per_m": float(
                (angle_pos - angle_neg) / (2 * reference)),
        },
    }
    _check_finite(result, vm.name)
    return result


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
