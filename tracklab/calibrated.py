"""Frozen Lihpao MX-5 model for open-loop suspension comparisons."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from functools import cache
import math

import numpy as np

from . import vehicle
from .telemetry import Telemetry
from .validation import check_launch_state, check_publication, require


HAND_ZERO_DEG = -2.928430466666714
STEERING_SCALE = 1.0616608255285496
MU = 1.5400908417143844
REAR_OFFSET = 0.04478679640464321
STIFFNESS = (1702.9076416533853, 2124.826090541833)  # N/deg per tire
_TRACK = getattr(vehicle.mb, 'track')


@dataclass(frozen=True)
class _Setup(vehicle.Setup):
    full_load_scale: float = 0.8475529917385493
    pressure_time: float = 0.020
    release_time: float = 0.080

    def __post_init__(self):
        vehicle.Setup(**{f.name: getattr(self, f.name)
                         for f in fields(vehicle.Setup)})


MODEL = _Setup(dry_compound=True, stations=3, thermal=True, rim=True,
               effective_radius=True, substeps=24, scalar=False, schur=False,
               rack_gain=vehicle.Setup.rack_gain * STEERING_SCALE,
               max_brake=3200.8565169384788)


def _curve(base, front):
    mu = MU - REAR_OFFSET if front else MU + REAR_OFFSET
    lateral = base.lateral
    slope = STIFFNESS[0 if front else 1] / math.radians(1)
    b = slope / (lateral['shape'] * mu * base.fz0)
    return type(base)(
        fz0=base.fz0, longitudinal=dict(base.longitudinal, mu=mu),
        lateral=dict(lateral, mu=mu, stiffness=b))


def tire_spec(front):
    """The same per-axle curve used for each of the three contact stations."""
    spec = vehicle.tire_spec(MODEL, front)
    spec['curve'] = _curve(spec['curve'], front)
    return spec


class _Chassis(vehicle.Suspension):
    def apply(self, vm):
        super().apply(vm)
        vm.tires = [_curve(t, i == 0) for i, t in enumerate(vm.tires)]
        vm.cornering_stiffness = [
            t.cornering_stiffness(t.fz0) for t in vm.tires]
        vm.mu_axle = [t.lateral['mu'] for t in vm.tires]
        vm.mu = MU


@cache
def nominal_radii():
    """Nominal rolling radii in simulation corner order, in metres."""
    front, rear = (tire_spec(axle)['rolling_radius'] for axle in (True, False))
    return front, front, rear, rear


def launch_rpm(speed, gear):
    """Match the launch engine to two freely rolling rear wheels."""
    spin = speed / nominal_radii()[-1]
    drive = _TRACK.drive(0, spin, spin, 0, 1, int(gear), True)
    return drive['shaft_speed'] * 30 / math.pi


def _check_launch(cars, setup, rates):
    a, b = [car.coordinates(include_twist=True).ndarray.copy()
            for car in cars]
    aligned = any(getattr(rates, k) for k in vehicle.ALIGNMENT_LIMITS)
    check_launch_state(a, b, aligned=aligned)
    first, second = (car.snapshot() for car in cars)
    same = () if aligned else ('velocity', 'omega', 'fz', 'rpm')
    for key in ('position', 'rpy', *same,
                'travel', 'pressure', 'abs_mode', 'tread_c', 'carcass_c',
                'gas_c', 'tire_kpa', 'tire_wear', 'grip_factor'):
        require(np.array_equal(first[key], second[key]),
                f'Different initial {key}')
    for snapshot in (first, second):
        require(abs(snapshot['speed'] - setup.speed) < 1e-10
                and abs(snapshot['rpm'] - setup.rpm) < 1e-9,
                'Unexpected launch speed or engine speed')
    return first, second


def compare(segment, rates, *, cancel=None, progress=None):
    """Advance two cars in parallel, synchronizing every 3 ms of driving."""
    require(getattr(_TRACK, 'CALIBRATED_DRIVE', False),
            'Rebuild the native MX-5 solver for calibrated drive and brakes')
    require(vehicle.PERIOD == 0.003, 'Expected a 3 ms publication clock')
    if cancel and cancel():
        raise InterruptedError('Comparison cancelled')
    setup = replace(MODEL, speed=segment.speed, rpm=segment.rpm)
    cars = [vehicle.build(setup, suspension=_Chassis(**asdict(r)))
            for r in (vehicle.Suspension(), rates)]
    snapshots = _check_launch(cars, setup, rates)
    frames = 2 * len(segment.controls)
    count = frames - segment.skip + 1
    records = [Telemetry(count) for _ in cars]

    # Runner.step releases the GIL. The caller drives A and owns both records.
    a, b = cars
    command = {}
    with ThreadPoolExecutor(max_workers=1) as worker:
        for frame in range(frames + 1):
            if cancel and cancel():
                raise InterruptedError('Comparison cancelled')
            if frame:
                command = segment.controls[(frame - 1) // 2]
                pending = worker.submit(b.step, **command)
                snapshots = a.step(**command), pending.result()
            for record, sample in zip(records, snapshots, strict=True):
                check_publication(sample, frame, setup)
                for key, value in command.items():
                    require(sample[key] == value,
                            f'{key} differs at frame {frame}')
                if frame >= segment.skip:
                    record.append(sample)
            if progress and (frame % 25 == 0 or frame == frames):
                progress(frame, frames)

    pair = tuple(record.arrays() for record in records)
    for data in pair:
        require(len(data['time_s']) == count and
                all(np.isfinite(a).all() for a in data.values()),
                'Incomplete or non-finite telemetry')
    for key in ('time_s', 'steer_rad', 'throttle', 'brake', 'gear', 'clutch'):
        require(np.array_equal(pair[0][key], pair[1][key]),
                f'A/B mismatch: {key}')
    return pair


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
