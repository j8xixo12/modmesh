# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Quarter-car ride and road holding.

Road holding is the standard deviation of the tire load over the static
load, R = sigma_F / F_static; R below about 0.3 keeps the tire on the road
(a Gaussian load leaves zero load 3.3 standard deviations away).
"""

import math

import numpy as np

from . import kc
from . import road as road_mod
from . import vehicle

__all__ = [  # noqa: F822
    'LinearCorner',
    'TwoDofQuarterCar',
    'point_road_input',
    'simulate',
]


class _LinearRide(object):
    """A linear vertical model M q'' + C q' + K q = b (k_t y + c_t y') on
    the road height y; subclasses define the outputs."""

    def __init__(self, mm, cc, kk, b, tire_k, tire_c, static_load):
        self.M = np.asarray(mm, dtype='float64')
        self.C = np.asarray(cc, dtype='float64')
        self.K = np.asarray(kk, dtype='float64')
        self.b = np.asarray(b, dtype='float64')
        self.tire_k = float(tire_k)
        self.tire_c = float(tire_c)
        self.static_load = float(static_load)

    def response(self, f):
        """Frequency responses per unit road height at ``f`` (Hz): dict of
        complex arrays ``body_acc`` (m/s^2 per m), ``tire_force`` (N per
        m), ``travel`` (m per m, + bump)."""
        w = 2.0 * math.pi * np.asarray(f, dtype='float64')
        out = {'body_acc': [], 'tire_force': [], 'travel': []}
        for wi in w:
            dyn = self.K - wi * wi * self.M + 1j * wi * self.C
            road = self.tire_k + 1j * wi * self.tire_c
            q = np.linalg.solve(dyn, self.b * road)
            out['body_acc'].append(-wi * wi * q[0])
            out['tire_force'].append(road * (1.0 - self.b @ q))
            out['travel'].append(q[1])
        return {key: np.array(val) for key, val in out.items()}


class TwoDofQuarterCar(_LinearRide):
    """The classic 2-DOF quarter car: sprung mass on the suspension
    spring-damper, unsprung mass on the tire spring-damper; coordinates
    (z_s, z_u - z_s) so the second one is the travel (+ bump)."""

    def __init__(self, ms, mu, ks, cs, kt, ct=0.0, gravity=9.81):
        # z_u = z_s + z: kinetic energy ms zs'^2 + mu (zs' + z')^2.
        mm = [[ms + mu, mu], [mu, mu]]
        cc = [[ct, ct], [ct, cs + ct]]
        kk = [[kt, kt], [kt, ks + kt]]
        super().__init__(mm, cc, kk, [1.0, 1.0], kt, ct,
                         (ms + mu) * gravity)
        self.ms, self.mu, self.ks, self.cs = ms, mu, ks, cs


def point_road_input(profile, speed, duration, sample_dt=5e-4):
    """The road input of a point follower: the tire sees the profile height
    under the wheel, with no enveloping (the input the linear models
    assume).

    :rtype: suspension.road.RoadInput
    """
    if speed <= 0.0 or duration <= 0.0:
        raise ValueError("the speed and the duration must be positive")
    n = max(int(math.ceil(duration / sample_dt)), 4)
    times = np.linspace(0.0, duration, n + 1)
    position = profile.start + speed * times
    height = profile.height(position)
    return road_mod.RoadInput('road', f"{profile.name} at "
                              f"{speed * 3.6:g} km/h (point follower)",
                              times, height, np.zeros_like(times), position,
                              profile, None, speed)


def _quarter_pose(s, names, road_input, t):
    """The quarter car pose of a 3D view: ``{body: (position m,
    quaternion)}`` and the effective ``road`` plane under the wheel."""
    pos = np.asarray(s.get_body_positions(), dtype='float64')
    quat = np.asarray(s.get_body_quaternions(), dtype='float64')
    out = {body: (pos[num].copy(), quat[num].copy())
           for body, num in names.items()}
    height, slope, _ = road_input.at(t)
    wheel = pos[names['upright']]
    half = -0.5 * slope
    out['road'] = (np.array([wheel[0], wheel[1], height]),
                   np.array([math.cos(half), 0.0, math.sin(half), 0.0]))
    return out


def simulate(mbs, model, sprung_mass, road_input, dt=1e-3, settle=1.0,
             gravity=9.81, pose_dt=0.01):
    """March the quarter car of a corner model over a road input and
    measure its ride.

    :param settle: time (s) dropped at the start of the statistics
    :return: dict with the sampled ``time`` (s), ``body_acc`` (m/s^2),
        ``tire_force`` (N), ``travel`` (m, + bump), ``road`` (m), and the
        statistics after ``settle``: ``body_acc_rms``, ``tire_force_std``,
        ``tire_load_ratio``, ``travel_std``, and ``airborne`` (s);
        ``poses`` (``{body: (position,
        quaternion)}`` with the ``road`` plane) every ``pose_dt`` seconds
        at ``pose_times``
    """
    s, h = vehicle.quarter_car(mbs, model, sprung_mass, road=road_input,
                               dt=dt, gravity=gravity)
    s.set_integrator('rk45')
    s.set_tolerances(1e-7, 1e-10)
    nums = dict(h['corner'].nums)
    chassis = vehicle.CHASSIS
    z_design = float(model.hp['wheel_center'][2])
    steps = int(math.floor(road_input.duration / dt)) - 1
    rec = {'time': [], 'body_acc': [], 'tire_force': [], 'travel': [],
           'road': []}
    names = dict(nums, chassis=chassis)
    poses, pose_times = [], []
    every = max(1, int(round(pose_dt / dt)))
    for step in range(steps):
        s.solve()
        t = s.get_sim_time()
        if 0 == step % every:
            poses.append(_quarter_pose(s, names, road_input, t))
            pose_times.append(t)
        pos = np.asarray(s.get_body_positions())
        acc = np.asarray(s.get_body_accelerations())
        rec['time'].append(t)
        rec['body_acc'].append(float(acc[chassis][2]))
        rec['tire_force'].append(float(
            mbs.get_tire_state(h['tire'])['normal_force']))
        rec['travel'].append(float(pos[nums['upright']][2]
                                   - pos[chassis][2] - z_design))
        rec['road'].append(road_input.at(t)[0])
    out = {key: np.array(val) for key, val in rec.items()}
    keep = out['time'] >= settle
    acc = out['body_acc'][out['time'] >= out['time'][0] + settle]
    force = out['tire_force'][keep]
    out.update({
        'body_acc_rms': float(np.std(acc)),
        'tire_force_std': float(np.std(force)),
        'tire_load_ratio': float(np.std(force) / h['weight']),
        'travel_std': float(np.std(out['travel'][keep])),
        'airborne': float(dt * np.count_nonzero(force <= 0.0)),
        'static_load': float(h['weight'])})
    out['poses'] = poses
    out['pose_times'] = np.array(pose_times)
    return out


class LinearCorner(_LinearRide):
    """The linear quarter car of a corner model: the exact K&C
    linearization of :func:`vehicle.linear_quarter_car` in (chassis z,
    travel), with the suspension damping c MR^2 on the travel (the damper
    acts on the spring line) and the tire damping on the contact point, at
    the static travel of the model (its ride height).

    :ivar motion_ratio: spring compression per wheel travel at design
    :ivar wheel_rate: wheel rate at design (N/m)
    """

    def __init__(self, mbs, model, sprung_mass, gravity=9.81):
        # The wheel rate under the static spring preload: the spring force
        # times the change of the motion ratio adds to k MR^2.  The quarter
        # car finds the free length that holds the design pose.
        _, handles = vehicle.quarter_car(mbs, model, sprung_mass,
                                         gravity=gravity)
        s0 = float(model.static_travel)
        sweep = kc.bump_sweep(mbs, handles['model'],
                              [s0 - 1e-3, s0, s0 + 1e-3])
        if not sweep['completed']:
            raise RuntimeError(f"ride: the K&C sweep failed: "
                               f"{sweep['message']}")
        self.motion_ratio = float(sweep['motion_ratio'][1])
        self.wheel_rate = float(sweep['wheel_rate'][1])
        _, weight = vehicle.static_tire_deflection(model, sprung_mass,
                                                   gravity)
        lin = vehicle.linear_quarter_car(mbs, model, sprung_mass,
                                         self.wheel_rate, model.tire_k,
                                         tire_load=weight, travel=s0)
        a = lin['a']
        ct = model.tire_c
        c_w = model.spring_c * self.motion_ratio ** 2
        cc = [[ct, ct * a], [ct * a, c_w + ct * a * a]]
        super().__init__(lin['M'], cc, lin['K'], [1.0, a], model.tire_k,
                         ct, weight)
        self.wheel_damping = c_w
        self.patch_rate = a

    def modes(self):
        """The damped modes: ``[(frequency Hz, damping ratio, shape)]`` in
        ascending frequency, ``shape`` the complex amplitudes of (chassis
        z, travel) scaled to a largest magnitude of 1."""
        n = self.M.shape[0]
        first = np.block([[np.zeros((n, n)), np.eye(n)],
                          [-np.linalg.solve(self.M, self.K),
                           -np.linalg.solve(self.M, self.C)]])
        lam, vec = np.linalg.eig(first)
        out = []
        for k in np.argsort(np.abs(lam)):
            if lam[k].imag <= 0.0:
                continue
            shape = vec[:n, k]
            shape = shape / shape[np.argmax(np.abs(shape))]
            out.append((float(abs(lam[k]) / (2.0 * math.pi)),
                        float(-lam[k].real / abs(lam[k])), shape))
        return out

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
