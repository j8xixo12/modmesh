"""Construct the synthetic chassis and split its rotational inertia once."""

import copy
import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from solvcon import multibody as mb
from solvcon.multibody.suspension import car, corner, kc
from solvcon.multibody.tools.arrays import result_arrays

from .geometry import _apply_alignment, mass_center, vehicle_model

PERIOD = mb.track.PERIOD
TIRE_OPTIONS = (
    "dry_compound", "alternate", "effective_radius", "rim", "thermal",
    "tire_c", "ambient_c", "road_c", "cold_kpa", "exponent", "norm_power",
    "falloff", "brake_gain", "load_gain_x", "load_gain_y",
    "speed_sensitivity", "speed_floor",
)
MODEL_OPTIONS = ("profile", "magic_formula", "stations", "abs_enabled",
                 "lsd", "kpc", "elastic_clutch", "bias", "length_x",
                 "length_y", "rolling", "camber", "trail", *TIRE_OPTIONS)
LAWS = {"brush": "Brush", "mf": "Magic Formula", "dry": "Dry peak",
        "alternate": "Dry cross-slip"}
ALIGNMENT_LIMITS = {
    "front_camber": (-4.0, 4.0),
    "rear_camber": (-4.0, 4.0),
    "caster": (-3.0, 3.0),
    "front_toe": (-1.0, 1.0),
    "rear_toe": (-1.0, 1.0),
}


@dataclass(frozen=True)
class Suspension:
    """Axle rate multipliers and alignment deltas from the profile baseline.

    Alignment is in degrees: positive camber tips the wheel top outward,
    positive caster tips the front steering axis top rearward, and positive
    toe is toe-in per wheel.
    """

    front_spring: float = 1.0
    rear_spring: float = 1.0
    front_damper: float = 1.0
    rear_damper: float = 1.0
    front_bar: float = 1.0
    rear_bar: float = 1.0
    front_camber: float = 0.0
    rear_camber: float = 0.0
    caster: float = 0.0
    front_toe: float = 0.0
    rear_toe: float = 0.0

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key in ALIGNMENT_LIMITS:
                lo, hi = ALIGNMENT_LIMITS[key]
                if type(value) not in (float, int) or not lo <= value <= hi:
                    raise ValueError(f"{key} must be in [{lo}, {hi}] degrees")
                continue
            try:
                valid = (type(value) in (float, int) and math.isfinite(value)
                         and (value > 0 if key.endswith("_spring")
                              else value >= 0))
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError(f"invalid {key} multiplier")

    def apply(self, vm):
        """Adjust a fresh vehicle before deriving its static preload."""
        for axle in ("front", "rear"):
            model = getattr(vm, axle)
            for part, original in (("spring", model.spring_k),
                                   ("damper", model.spring_c),
                                   ("bar", model.arb["k"])):
                name = axle + "_" + part
                try:
                    rate = original * getattr(self, name)
                except OverflowError as exc:
                    raise ValueError(f"invalid scaled {name} rate") from exc
                if not math.isfinite(rate) or (part == "spring" and rate <= 0):
                    raise ValueError(f"invalid scaled {name} rate")
                if part == "spring":
                    model.spring_k = rate
                elif part == "damper":
                    model.spring_c = rate
                else:
                    model.arb["k"] = rate
        _apply_alignment(vm.front, camber=self.front_camber,
                         toe=self.front_toe, caster=self.caster)
        _apply_alignment(vm.rear, camber=self.rear_camber, toe=self.rear_toe)


@dataclass(frozen=True)
class Setup:
    """SI configuration. ``rpm`` is the initial engine speed in rev/min.

    Wheel mass and transverse inertia describe a split of the same upright.
    The scalar version keeps both in the carrier, removing only polar inertia.
    """

    profile: str = "hybrid"
    road: str = "flat"
    speed: float = 0.0
    rpm: float = 850.0
    substeps: int = 3
    stations: int = 1
    scalar: bool = False
    schur: bool = True
    audit: bool = False
    abs_enabled: bool = True
    resolve_edges: bool = True
    kpc: bool = False
    lsd: bool = True
    magic_formula: bool = False
    wheel_mass: float = 18.0
    polar: float = 1.0
    transverse: float = 0.55
    engine_inertia: float = 0.20
    elastic_clutch: bool = True
    shaft_stiffness: float = 1200.0
    shaft_damping: float = 6.0
    clutch_capacity: float = 300.0
    rack_gain: float = -1.0 / (8.8672 * 15.5)
    drag_area: float = 0.62
    slope: float = 0.0
    bias: float = 0.70
    max_brake: float = 5000.0
    length_x: float = 0.20
    length_y: float = 0.30
    rolling: float = 0.012
    camber: float = 0.065
    trail: float = 0.028
    low_speed_damping: float = 8000.0
    low_speed_scale: float = 0.15
    dry_compound: bool = False
    alternate: bool = False
    effective_radius: bool = False
    rim: bool = False
    thermal: bool = False
    tire_c: float = 25.0
    ambient_c: float = 25.0
    road_c: float = 35.0
    cold_kpa: float = 200.0
    exponent: float = 3.0
    norm_power: float = 2.0
    falloff: float = 0.8
    brake_gain: float = 1.0
    load_gain_x: float = 0.0
    load_gain_y: float = 0.0
    speed_sensitivity: float = 0.35
    speed_floor: float = 0.90

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name in ("profile", "road"):
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{name} must be a nonempty string")
            elif type(getattr(Setup, name)) is bool:
                if type(value) is not bool:
                    raise ValueError(f"{name} must be boolean")
            elif (not isinstance(value, (float, int))
                  or isinstance(value, bool)
                  or not math.isfinite(value)):
                raise ValueError(f"{name} must be finite")
        if abs(self.speed) > 90.0:
            raise ValueError("initial speed outside [-90, 90] m/s")
        if type(self.stations) is not int or self.stations not in (1, 3, 9):
            raise ValueError("choose 1, 3 or 9 stations")
        if type(self.substeps) is not int or not 1 <= self.substeps <= 60:
            raise ValueError("substeps must be an integer from 1 to 60")
        if min(self.wheel_mass, self.polar, self.transverse,
               self.engine_inertia, self.length_x, self.length_y) <= 0:
            raise ValueError("mass, inertia and lengths must be positive")
        if min(self.rolling, self.camber, self.trail, self.low_speed_damping,
               self.max_brake, self.drag_area) < 0:
            raise ValueError("negative tire, brake or drag coefficient")
        if self.polar > 2 * self.transverse:
            raise ValueError("wheel inertia violates the triangle inequality")
        if not 0 <= self.bias <= 1:
            raise ValueError("front brake share must be in [0,1]")
        if min(self.shaft_stiffness, self.shaft_damping) <= 0:
            raise ValueError("shaft stiffness and damping must be positive")
        if self.clutch_capacity < 0:
            raise ValueError("negative clutch capacity")
        if not 0 <= self.rpm <= 8000 or abs(self.slope) >= 0.5:
            raise ValueError("invalid engine speed or slope")
        if not 1e-6 < abs(self.rack_gain) < 0.1:
            raise ValueError("invalid steering gain")
        if self.drag_area >= 10 or self.max_brake > 15000:
            raise ValueError("invalid drag area or brake capacity")
        if self.wheel_mass >= 100 or max(self.transverse, self.polar) >= 10:
            raise ValueError("invalid wheel mass or inertia")
        if not 0 < self.low_speed_scale <= 1:
            raise ValueError("invalid low-speed bristle length ratio")
        if self.magic_formula and self.dry_compound:
            raise ValueError("choose one forward tire law")
        if self.alternate and not self.dry_compound:
            raise ValueError("alternate projection requires dry compound")
        if not (all(-20 <= x <= 120 for x in
                    (self.tire_c, self.ambient_c, self.road_c))
                and 100 <= self.cold_kpa <= 350):
            raise ValueError("invalid tire temperature or inflation")
        if not (1 <= self.exponent <= 6 and 1 <= self.norm_power <= 4
                and 0 <= self.falloff <= 1 and 0.5 <= self.brake_gain <= 1.5
                and max(abs(self.load_gain_x), abs(self.load_gain_y)) <= 0.9
                and 0 <= self.speed_sensitivity <= 2
                and 0 <= self.speed_floor <= 1):
            raise ValueError("invalid dry compound parameter")

    @property
    def law(self):
        if self.magic_formula:
            return "mf"
        if self.dry_compound:
            return "alternate" if self.alternate else "dry"
        return "brush"

    def with_law(self, name):
        if name not in LAWS:
            raise ValueError("unknown forward tire law")
        return replace(self, magic_formula=name == "mf",
                       dry_compound=name in ("dry", "alternate"),
                       alternate=name == "alternate")

    def model_options(self):
        """Shared vehicle settings, independent of road, launch and solver."""
        return {key: getattr(self, key) for key in MODEL_OPTIONS}

    def model_label(self):
        heat = "thermal" if self.thermal else "fixed tire state"
        return (f"{self.profile.title()} / {LAWS[self.law]} / "
                f"{self.stations} pt / {heat}")


def _wheel(vm, model, front, setup, load):
    axis = model.spin_axis / np.linalg.norm(model.spin_axis)
    if axis[1] < 0:
        axis = -axis
    horizontal = math.hypot(axis[0], axis[1])
    radius = (model.wheel_radius + load / model.tire_k) / horizontal
    return dict(axis=axis.tolist(), radius=radius, stiffness=model.tire_k,
                rolling_radius=model.wheel_radius / horizontal,
                damping=model.tire_c, curve=vm.tire(front),
                length_x=setup.length_x, length_y=setup.length_y,
                rolling=setup.rolling, camber=setup.camber, trail=setup.trail,
                low_speed_damping=setup.low_speed_damping,
                low_speed_scale=setup.low_speed_scale,
                magic_formula=setup.magic_formula, stations=setup.stations,
                **{k: getattr(setup, k) for k in TIRE_OPTIONS})


def _static_loads(vm, setup):
    """Balance vertical force and pitch moment including the cambered patch."""
    total, x, _ = mass_center(vm)
    half_weight = total * 9.81 / 2
    rear = -half_weight * x / vm.wheelbase
    for _ in range(8):
        loads = (half_weight - rear, rear)
        patches = []
        for front, model, load in zip((True, False), (vm.front, vm.rear),
                                      loads, strict=True):
            spec = _wheel(vm, model, front, setup, load)
            patch = probe(spec, center=model.hp["wheel_center"],
                          axis=spec["axis"])
            if abs(patch["fz"] - load) > 1e-7:
                raise ValueError("design footprint must be fully supported")
            patches.append(patch)
        moment = sum(p["moment"][1] for p in patches)
        target = -(half_weight * x + moment) / vm.wheelbase
        if abs(target - rear) < 1e-9:
            return loads, patches
        rear = target
    raise RuntimeError("static axle loads did not converge")


def _preload(model, patch):
    """Project the contact wrench and upright weight onto unit bump travel."""
    system, rig = corner.kc_rig(mb, model, travel=0.0)
    sweep = result_arrays(system.sweep(rig.travel, [rig.z0]))
    if not sweep["completed"]:
        raise RuntimeError("static suspension rates unavailable")
    up = rig.nums["upright"]
    rate = sweep["domega_ds"][0, up]
    spring_sweep = kc.bump_sweep(mb, model, [0.0])
    ratio = spring_sweep["motion_ratio"][0]
    spring_length = spring_sweep["spring_length"][0]
    effort = (patch["fz"] - 9.81 * model.upright_mass
              + np.dot(patch["moment"], rate))
    if not (effort > 0 and ratio > 0):
        raise ValueError("nonpositive spring preload or motion ratio")
    stiffness = model.spring_k * ratio
    if not math.isfinite(stiffness) or stiffness <= 0:
        raise ValueError("invalid spring preload stiffness")
    offset = float(effort) / float(stiffness)
    free_length = spring_length + offset
    if (not math.isfinite(offset) or offset <= 0
            or not math.isfinite(free_length) or free_length <= spring_length):
        raise ValueError("invalid spring preload offset")
    model.spring_free_offset = offset


def design(vm, setup):
    """Preload a flat reference car before applying slope or road inputs."""
    loads, patches = _static_loads(vm, setup)
    models = {}
    for name, model, patch in zip(("front", "rear"), (vm.front, vm.rear),
                                  patches, strict=True):
        left = copy.deepcopy(model)
        _preload(left, patch)
        models[name + "_left"] = left
        models[name + "_right"] = left.mirrored()
    return models, loads


def _split(model, axis, setup):
    axial = np.outer(axis, axis)
    polar = setup.polar * axial
    wheel = polar + setup.transverse * (np.eye(3, dtype="float64") - axial)
    remaining = np.diag(model.upright_inertia) - wheel
    if (model.upright_mass <= setup.wheel_mass
            or np.min(np.linalg.eigvalsh(remaining)) <= 0):
        raise ValueError("non-positive remaining upright mass or inertia")
    inertia = remaining
    if not setup.scalar:
        model.upright_mass -= setup.wheel_mass
    else:
        inertia = np.diag(model.upright_inertia) - polar
    model.upright_inertia = inertia[[0, 1, 2, 0, 0, 1],
                                    [0, 1, 2, 1, 2, 2]].tolist()


def build(setup=Setup(), *, suspension=Suspension()):
    """Return a native 3 ms driver. Retain no mutable base-system handles."""
    vm = vehicle_model(setup.profile)
    suspension.apply(vm)
    models, loads = design(vm, setup)
    wheels = []
    for name in car.CORNERS:
        model = models[name]
        front = name.startswith("front")
        spec = _wheel(vm, model, front, setup, loads[0 if front else 1])
        _split(model, spec["axis"], setup)
        wheels.append(spec)

    inertia = list(vm.sprung_inertia)
    inertia[0] -= setup.engine_inertia
    if inertia[0] <= 0:
        raise ValueError("non-positive chassis inertia")
    vm.sprung_inertia = inertia
    system, handles = car.build(mb, vm, models=models, speed=setup.speed)
    for name, spec in zip(car.CORNERS, wheels):
        spec["upright"] = handles["corners"][name].nums["upright"]
    return mb.track.Runner(system, wheels, asdict(setup))


def tire_spec(setup=Setup(), front=True):
    """Return an independent bench tire using the vehicle's parameters."""
    vm = vehicle_model(setup.profile)
    model = vm.front if front else vm.rear
    loads, _ = _static_loads(vm, setup)
    return _wheel(vm, model, front, setup, loads[0 if front else 1])


def probe(spec, *, center=(0, 0, 0.3), velocity=(0, 0, 0), omega=0.0,
          axis=(0, 1, 0), carrier=(0, 0, 0), slip=(0, 0),
          road="flat", time=0.0):
    """Query one wheel. Spin is relative to the non-spinning carrier."""
    angular = [w + a * omega for w, a in zip(carrier, axis, strict=True)]
    return mb.track.contact(spec, road, center, velocity, angular, axis,
                            slip, time)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
