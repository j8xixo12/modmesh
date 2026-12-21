# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Free chassis motion from driver histories and synthetic lap windows."""

import numpy as np
import pytest

from solvcon import multibody
from solvcon.multibody.suspension import car, free_driving, racechrono


def test_lap_window(tmp_path):
    path = tmp_path / 'drive.csv'
    path.write_text(
        'time,lap_number,speed,speed,steering,throttle_pos,brake_pos,'
        'latitude,longitude\n'
        's,,m/s,km/h,deg,%,%,deg,deg\n'
        ',,CAN,GPS,CAN,CAN,CAN,GPS,GPS\n'
        '0,5,0,0,0,0,0,0,0\n'
        '1,7,10,72,5,10,0,0,0\n'
        '1.5,7,11,90,15,30,0,.0001,0\n'
        '2,7,12,108,25,0,50,.0002,-.0001\n')
    log = racechrono.read_csv(path)
    lap = free_driving.reference_lap(log, 7, 1)
    record = free_driving.window(lap, .25, .75, sign=-1, zero=np.radians(5))
    inputs = record['inputs']
    assert inputs['speed'] == pytest.approx(22.5)
    assert record['speed'][-1] == pytest.approx(30)
    assert inputs['steering'][0] == pytest.approx(np.radians(-5))
    assert inputs['drive'][0] == pytest.approx(.2)
    assert inputs['brake'][-1] == pytest.approx(.5)
    assert record['x'][-1] > 15
    assert record['y'][-1] > 10
    assert 'gps_accuracy' not in record
    lap['sources']['accuracy'] = 'GPS'
    lap['data']['accuracy'] = np.full_like(lap['time'], 2., dtype='float64')
    measured = free_driving.window(lap, .25, .75)
    np.testing.assert_equal(measured['gps_accuracy'], 2.)
    lap['sources']['accuracy'] = 'Other'
    assert 'gps_accuracy' not in free_driving.window(lap, .25, .75)
    with pytest.raises(ValueError, match="within the lap"):
        free_driving.window(lap, .5, .6)
    with pytest.raises(ValueError, match="reference lap"):
        free_driving.reference_lap(log, 1)


def test_gaps_and_missing_pedals(tmp_path):
    path = tmp_path / 'drive.csv'
    path.write_text('time (s),lap_number,speed (m/s),steering (deg)\n'
                    '0,3,15,0\n1,3,15,0\n2,3,15,\n3,3,15,10\n')
    lap = free_driving.reference_lap(racechrono.read_csv(path), 3)
    record = free_driving.window(lap, 0, 1)
    assert 'x' not in record
    assert sum('assuming zero' in n for n in record['notes']) == 2
    with pytest.raises(ValueError, match="steering: gap"):
        free_driving.window(lap, 1.5, .5)


def test_gps_sign_warning_keeps_the_drivers_choice(tmp_path):
    path = tmp_path / 'turns.csv'
    heading = np.array([0., .1, .2, .3, .4, .3, .2, .1, 0., -.1,
                        -.2, -.3, -.4, -.3, -.2, -.1], dtype='float64')
    x = np.r_[0., np.cumsum(np.cos(heading))] * .0001
    y = np.r_[0., np.cumsum(np.sin(heading))] * .0001
    steering = np.r_[0., -np.degrees(np.diff(heading)), 0.]
    path.write_text('time (s),lap_number,speed (m/s),steering (deg),'
                    'latitude (deg),longitude (deg)\n'
                    + ''.join(f'{i / 2},3,22,{a},{y[i]},{x[i]}\n'
                              for i, a in enumerate(steering)))
    lap = free_driving.reference_lap(racechrono.read_csv(path), 3)
    left = free_driving.window(lap, 0, 4)
    right = free_driving.window(lap, 0, 4, sign=-1)
    assert 'conflicts with GPS' in left['notes'][0]
    assert not any('conflicts with GPS' in n for n in right['notes'])
    assert left['inputs']['steering'][50] == pytest.approx(-.1)
    assert right['inputs']['steering'][50] == pytest.approx(.1)


def test_full_lap_comparison(tmp_path):
    path = tmp_path / 'lap.csv'
    path.write_text('time (s),lap_number,speed (m/s),steering (deg)\n'
                    + ''.join(f'{i},3,15,0\n' for i in range(121)))
    lap = free_driving.reference_lap(racechrono.read_csv(path), 3)
    record = free_driving.window(lap, 0, 120)
    time = record['inputs']['time']
    record.update(x=time * 15, y=time * 0)
    result = dict(time=[0, 120], x=[3, 1803], y=[4, 4], speed=[14, 14])
    errors = free_driving.comparison(record, result)
    assert errors['speed_rms'] == pytest.approx(1.)
    assert errors['position_rms'] == pytest.approx(5.)
    with pytest.raises(ValueError, match="same window"):
        free_driving.comparison(record, dict(result, time=[0, 119]))


def test_trim_record():
    time = np.array([0., .009, .019, .028], dtype='float64')
    inputs = dict(time=time, steering=time, drive=time, brake=time, speed=5.)
    record = dict(inputs=inputs, speed=5 + time, x=5 * time, y=-time,
                  gps_accuracy=1 + time, notes=['GPS'], label='lap')
    for end in (.003, .019, .024, .028):
        out = free_driving.trim_record(record, end)
        target = np.r_[time[time < end], end]
        for key in ('time', 'steering', 'drive', 'brake'):
            np.testing.assert_allclose(out['inputs'][key], target)
        assert out['inputs']['speed'] == 5
        assert out['notes'] == ['GPS'] and out['label'] == 'lap'
        np.testing.assert_allclose(out['gps_accuracy'], 1 + target)
        result = dict(time=target, speed=5 + target, x=5 * target, y=-target)
        errors = free_driving.comparison(out, result)
        assert errors['position_rms'] == pytest.approx(0.)
        assert errors['speed_rms'] == pytest.approx(0.)
    assert record['inputs'] is inputs and inputs['time'] is time
    np.testing.assert_equal(record['speed'], 5 + time)
    for end in (0., -.1, np.nan, .03):
        with pytest.raises(ValueError):
            free_driving.trim_record(record, end)
    with pytest.raises(ValueError):
        free_driving.trim_record(dict(record, speed=[np.nan] * 4), .02)


def test_partial_braking():
    vm = car.VehicleModel.load('road_car')
    inputs: dict = dict(time=[0, .5], steering=[0, 0], drive=[0, 0],
                        brake=[1, 1], speed=2., ratio=15)
    with pytest.raises(RuntimeError, match='speed below 1 m/s'):
        free_driving.simulate(multibody, vm, **inputs)
    with pytest.raises(ValueError, match='fractions'):
        free_driving.simulate(multibody, vm, keep_partial=True,
                              **dict(inputs, drive=[0, 2]))

    progress, result = list(free_driving.steps(
        multibody, vm, keep_partial=True, **inputs))[-1]
    assert progress == 1
    assert 'speed below 1 m/s at ' in result['stop_reason']
    assert np.all(result['speed'] >= 1)
    end = result['time'][-1]
    assert 0 < end < .5
    motion = result['motion']
    assert end == motion['time'][-1] == result['pose_times'][-1]
    assert len(result['poses']) == len(motion['time']) >= 2
    for key in ('time', 'x', 'y', 'yaw_rate', 'speed'):
        assert len(result[key]) == len(result['time'])
        np.testing.assert_equal(motion[key], result[key][::20])
    full = free_driving.simulate(multibody, vm, keep_partial=True,
                                 **dict(inputs, time=[0, end]))
    assert 'stop_reason' not in full
    np.testing.assert_allclose(result['minimum_load'], full['minimum_load'])


@pytest.mark.parametrize('failure', ['solver', 'invalid'])
def test_partial_failure(monkeypatch, failure):
    vm = car.VehicleModel.load('road_car')
    build = car.build
    original = getattr(multibody, 'get_tire_state')
    fail_at = 1
    calls = 0

    class System:
        def __init__(self, system):
            self.system = system
            self.step = 0

        def __getattr__(self, name):
            return getattr(self.system, name)

        def solve(self):
            self.step += 1
            if self.step == fail_at and failure == 'solver':
                raise RuntimeError('integration error')
            self.system.solve()

    def wrapped(*args, **kwargs):
        nonlocal calls
        system, handles = build(*args, **kwargs)
        if kwargs.get('with_slip'):
            calls = 0
            system = System(system)
        return system, handles

    def state(tire):
        nonlocal calls
        s = original(tire)
        step = calls // 4
        calls += 1
        if step in (12, 23):
            s['normal_force'] = 100. if step == 12 else 10.
        if step == fail_at and failure == 'invalid':
            s['normal_force'] = np.nan
        return s

    monkeypatch.setattr(car, 'build', wrapped)
    monkeypatch.setattr(multibody, 'get_tire_state', state)

    def run(keep):
        return free_driving.simulate(multibody, vm, [0, .05], [0, 0],
                                     [0, 0], [0, 0], 15, ratio=15,
                                     keep_partial=keep)

    with pytest.raises(RuntimeError):
        run(True)
    fail_at = 40
    with pytest.raises(RuntimeError):
        run(False)
    result = run(True)
    marker = 'Solver failed' if failure == 'solver' else 'Invalid state'
    assert result['stop_reason'].startswith(marker + ' at 0.040000 s')
    np.testing.assert_equal(result['motion']['time'], [0., .02])
    assert len(result['poses']) == 2
    assert len(result['time']) == 21
    np.testing.assert_equal(result['minimum_load'], 100.)


def test_free_motion():
    vm = car.VehicleModel.load('road_car')
    clock = [0, .1, .2, .3]
    off = [0] * 4
    steer = np.array([0, 0, .2, .2], dtype='float64')

    def run(angle, drive=off, brake=off):
        return free_driving.simulate(multibody, vm, clock, angle, drive,
                                     brake, 15, ratio=15)

    left, right = run(steer), run(-steer)
    assert left['time'][-1] == pytest.approx(.3)
    assert left['x'][0] == left['y'][0] == 0
    assert left['x'][-1] == pytest.approx(4.5, abs=.02)
    assert left['y'][-1] > .005
    assert left['yaw_rate'][-1] > 0
    np.testing.assert_allclose(left['y'], -right['y'], atol=1e-5)
    assert np.all(left['minimum_load'] > 0)
    motion = left['motion']
    gain = car.kinematic_steer(multibody, vm, .01) / .01
    wheel = getattr(multibody, 'DriveFunction').spline(
        clock + [1.3], [*steer, steer[-1]])
    expected = [wheel.eval(t)[0] for t in motion['time']]
    np.testing.assert_allclose(15 * gain * motion['rack'], expected,
                               atol=1e-12)
    for key in ('time', 'x', 'y', 'speed', 'yaw_rate'):
        np.testing.assert_equal(motion[key], left[key][::20])
    for key in ('yaw', 'roll', 'sideslip'):
        assert motion[key][-1] > 0
        assert right['motion'][key][-1] == pytest.approx(
            -motion[key][-1], abs=1e-5)
    assert np.all(motion['wheel_angle'][-1, :2] > 0)
    assert np.all(motion['slip_angle'][-1, :2] < 0)
    np.testing.assert_allclose(motion['patch_angle'], motion['slip_angle'],
                               atol=1e-12)
    assert np.all(motion['fy'][-1, :2] > 0)
    for key in ('wheel_angle', 'slip_angle', 'force_slip_angle', 'fy'):
        np.testing.assert_allclose(motion[key][-1, :2],
                                   -right['motion'][key][-1, 1::-1],
                                   rtol=1e-4, atol=1e-6)
    assert motion['contact'].all()
    assert not motion['saturation'].any()
    assert len(left['poses']) == len(motion['time'])
    np.testing.assert_array_equal(left['pose_times'], motion['time'])
    assert left['pose_times'][-1] == clock[-1]
    pose = left['poses'][-1]
    np.testing.assert_allclose(pose['chassis'][0][:2], pose['cg'][:2])
    assert set(pose['corners']) == set(left['models']) == set(car.CORNERS)
    assert car._roll_angle(pose['chassis'][1]) == pytest.approx(
        motion['roll'][-1])
    pedals = run(off, [1, 1, 0, 0], [0, 0, 1, 1])
    assert pedals['speed'][100] > 15.1
    assert pedals['speed'][-1] < 14.7
    assert np.all(pedals['motion']['fx'][1, 2:] > 0)
    assert np.all(pedals['motion']['fx'][-1] < 0)
    assert pedals['motion']['pitch'][-1] > 0
    with pytest.raises(ValueError, match="fractions"):
        run(off, [0, 1, 2, 3])
    with pytest.raises(ValueError, match="histories"):
        run([0, np.nan, 1, 0])


def test_patch_motion_during_a_spin():
    # Rolling backward changes the travel direction even when the solver's
    # slip angle, based on absolute longitudinal speed, stays the same.
    arm = np.array([0., 0., -.3], dtype='float64')
    omega = np.array([10., 0., 0.], dtype='float64')
    angle = free_driving._patch_angle
    assert angle(0., [4., 0., 0.], omega, arm) == pytest.approx(
        np.arctan2(3., 4.))
    assert angle(0., [-4., 0., 0.], omega, arm) == pytest.approx(
        np.arctan2(3., -4.))
    assert angle(2 * np.pi, [-4., 0., 0.], -omega, arm) == pytest.approx(
        np.arctan2(-3., -4.))
    assert np.isnan(angle(0., [0., -3., 0.], omega, arm))


def test_pedals_during_first_step():
    vm = car.VehicleModel.load('road_car')
    clock = [0., .002]
    off = [0., 0.]

    def run(drive, brake):
        return free_driving.simulate(multibody, vm, clock, off, drive, brake,
                                     15., ratio=15, dt=.002)

    coast = run(off, off)
    accelerate = run([0., .8], off)
    slow = run(off, [0., .5])
    assert slow['speed'][-1] < coast['speed'][-1] < accelerate['speed'][-1]
    for result, expected in ((accelerate, [0., 0., .4, .4]),
                             (slow, [-.4] * 4)):
        m = result['motion']
        np.testing.assert_allclose(m['fx'][0], 0.)
        np.testing.assert_allclose(m['fx'][-1] / m['loads'][-1], expected)


def test_steering_limit_between_knots():
    vm = car.VehicleModel.load('road_car')
    gain = car.kinematic_steer(multibody, vm, .01) / .01
    wheel = .057 * gain * 15
    with pytest.raises(ValueError, match="60 mm"):
        free_driving.simulate(multibody, vm, [0., 1., 2.], [0., wheel, wheel],
                              [0.] * 3, [0.] * 3, 15., ratio=15)


def test_first_step_relaxes_slip():
    vm = car.VehicleModel.load('road_car')
    vm.relaxation_length = .3
    run = free_driving.simulate(multibody, vm, [0., .002], [0., .001],
                                [0., 0.], [0., 0.], 15., ratio=15, dt=.002)
    motion = run['motion']
    raw = motion['slip_angle'][:, 0]
    relaxed = motion['force_slip_angle'][:, 0]
    assert abs(raw[-1] - raw[0]) > 1e-5
    fraction = (relaxed[-1] - raw[0]) / (raw[-1] - raw[0])
    assert fraction == pytest.approx(1 - np.exp(-15 * .002 / .3), rel=.01)


def test_combined_slip_and_lock():
    vm = car.VehicleModel.load('road_car')
    vm.tires = car.tire_models(dict(mu_x=[.8, .6], mu=[1., .9],
                                    load_exponent=.75), [3000., 4500.])
    vm.relaxation_length = .3
    result = free_driving.simulate(
        multibody, vm, [0, .1, .153], [0, .2, .2], [0] * 3, [.1, .1, 1],
        15, ratio=15, brake_gain=2, dt=.0017)
    motion = result['motion']
    assert motion['time'][0] == 0
    assert motion['time'][-1] == result['pose_times'][-1] == .153
    assert np.all(np.diff(motion['time']) > 0)
    assert motion['saturation'].dtype == bool
    assert not motion['saturation'][1].any()
    assert motion['saturation'][-1].all()
    assert np.all(motion['utilization'][-1] < 1)
    np.testing.assert_allclose(motion['fx'][0], -.2 * motion['loads'][0])
    assert np.all(motion['slip_ratio'][0] < 0)
    np.testing.assert_equal(motion['slip_ratio'][-1], -1)
    assert not np.allclose(motion['slip_angle'], motion['force_slip_angle'])
    for j in range(4):
        load = motion['loads'][:, j]
        tire = vm.tire(j < 2)
        mx, my = np.asarray([tire.friction(f) for f in load],
                            dtype='float64').T
        expected = np.hypot(motion['fx'][:, j] / mx,
                            motion['fy'][:, j] / my) / load
        np.testing.assert_allclose(motion['utilization'][:, j], expected)
        np.testing.assert_allclose(motion['fx_limit'][:, j], mx * load)
        np.testing.assert_allclose(motion['fy_limit'][:, j], my * load)
        inputs = zip(load, motion['slip_ratio'][:, j],
                     motion['force_slip_angle'][:, j])
        forces = [tire.force(*args) for args in inputs]
        np.testing.assert_allclose(np.array(forces, dtype='float64').T,
                                   [motion['fx'][:, j], motion['fy'][:, j]],
                                   atol=1e-9)


def test_unloaded_wheel_recovers_contact(monkeypatch):
    original = car.corner_models

    def short_tire(*args):
        models = original(*args)
        models['front_left'].wheel_radius -= .04
        return models

    monkeypatch.setattr(car, 'corner_models', short_tire)
    vm = car.VehicleModel.load('road_car')
    result = free_driving.simulate(multibody, vm, [0, .045], [0, 0],
                                   [0, 0], [0, 0], 15, ratio=15)
    motion = result['motion']
    contact = motion['contact']
    assert contact.dtype == bool
    assert not contact[1, 0] and contact[-1].all()
    np.testing.assert_equal(contact, motion['loads'] > 0)
    for key in ('utilization', 'slip_ratio', 'fx_limit', 'fy_limit',
                'patch_angle'):
        np.testing.assert_equal(np.isnan(motion[key]), ~contact)
    assert not motion['saturation'][~contact].any()


def test_short_events(monkeypatch):
    vm = car.VehicleModel.load('road_car')
    original = getattr(multibody, 'get_tire_state')
    calls = 0

    def lift(tire):
        nonlocal calls
        state = original(tire)
        if calls == 4 * 7:
            state.update(in_contact=False, normal_force=0., lateral_force=0.)
        calls += 1
        return state

    monkeypatch.setattr(multibody, 'get_tire_state', lift)
    result = free_driving.simulate(
        multibody, vm, [0, .024, .025, .026, .044, .045, .046, .06],
        [0] * 8, [0, 0, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0, 0],
        15, ratio=15, brake_gain=2, drive_gain=2)
    motion = result['motion']
    assert np.all(np.diff(motion['time']) > 0)
    assert np.all(np.diff(result['pose_times']) > 0)
    for step, j, kappa in [(7, 0, np.nan), (25, 2, 1), (45, 1, -1)]:
        t = result['time'][step]
        row, = np.flatnonzero(motion['time'] == t)
        frame, = np.flatnonzero(result['pose_times'] == t)
        pose = result['poses'][frame]
        assert car._roll_angle(pose['chassis'][1]) == pytest.approx(
            motion['roll'][row])
        np.testing.assert_equal(motion['slip_ratio'][row, j], kappa)
        assert motion['saturation'][row, j] == np.isfinite(kappa)
        assert motion['contact'][row, j] == np.isfinite(kappa)
        assert motion['time'][row + 1] == result['time'][step + 1]


def test_curve_peak():
    tire = car.tire_models(dict(longitudinal_stiffness=10000.,
                                shape=1.5), [3000.] * 2)[0]

    def sample(alpha, demand):
        fx, fy, _ = tire.force_for_demand(3000., demand * 3000., alpha)
        state = dict(normal_force=3000., in_contact=True,
                     longitudinal_force=fx, lateral_force=fy,
                     slip_angle=0., force_slip_angle=alpha,
                     longitudinal_demand=demand)
        return free_driving._tire_sample(tire, state)

    peak = np.tan(np.pi / 3) / tire.lateral['stiffness']
    assert not sample(np.arctan(.99 * peak), 0)[1]
    assert sample(-np.arctan(1.01 * peak), 0)[1]
    assert not sample(0., .6)[1]
    assert sample(.01, .6)[1]
    assert np.isnan(sample(np.nan, .2)[2])


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
