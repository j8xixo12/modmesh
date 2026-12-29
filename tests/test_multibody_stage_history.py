# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Check force evaluation clocks and history at accepted integration steps."""

import math

import numpy as np
import pytest

from solvcon import multibody


Z = [0.0, 0.0, 0.0]
IDENTITY = [1.0, 0.0, 0.0, 0.0]
AXIS_Z = [0.0, 0.0, 1.0]


@pytest.fixture
def mbs():
    if not multibody.HAS_MULTIBODY:
        pytest.skip("solvcon is built without the multibody engine")
    return multibody


def free_body(mbs, dt, position=Z, velocity=Z, omega=Z, force=Z):
    system = mbs.DynamicsSystem(dt)
    ground = mbs.create_ground(0)
    body = mbs.create_mobilized_body_quat(
        1, position, velocity, Z, IDENTITY, omega, Z, 1.0,
        [1.0, 1.0, 1.0], force, Z)
    system.Add(ground)
    system.Add(body)
    return system, ground, body


@pytest.mark.parametrize("integrator", ["rk4", "rk45"])
def test_python_force_uses_stage_time(mbs, integrator):
    system, ground, body = free_body(mbs, 0.4)

    def ramp(t, _ground, _body):
        return Z, Z, [t, 0.0, 0.0], Z

    system.Add(mbs.create_python_force(ground, body, ramp))
    system.set_integrator(integrator)
    system.init()
    for t in (0.4, 0.8):
        system.solve()
        assert system.get_sim_time() == pytest.approx(t)
        assert np.asarray(system.get_body_positions())[1, 0] == pytest.approx(
            t ** 3 / 6, abs=1e-12)
        assert np.asarray(system.get_body_velocities())[1, 0] == pytest.approx(
            t ** 2 / 2, abs=1e-12)


def test_rejected_rk45_trial_does_not_change_rsda_winding(mbs):
    system, ground, rotor = free_body(mbs, 0.3, omega=[0.0, 0.0, 8.0])
    system.Add(mbs.create_joint(1, Z, Z, Z, Z, AXIS_Z, AXIS_Z, ground, rotor))
    spring = mbs.create_rsda(ground, rotor, AXIS_Z, AXIS_Z, k=1.0)
    system.Add(spring)
    system.set_integrator("rk45")
    system.init()

    for step in range(1, 4):
        system.solve()
        if step == 1:
            assert system.get_last_rejected() > 0
            assert system.get_last_substeps() > 1
        torque = mbs.get_force_element_loads(spring)["torque_j"]
        # Unit stiffness and inertia give theta(t) = 8 sin(t), past pi.
        assert np.asarray(torque)[2] == pytest.approx(
            -8.0 * math.sin(0.3 * step), abs=1e-7)


def slipping_tire(mbs, dt, vy=0.0):
    # Balance the normal load and suppress lateral force to isolate the lag.
    system, ground, wheel = free_body(
        mbs, dt, position=[0.0, 0.0, 0.25], velocity=[2.0, vy, 0.0],
        force=[0.0, 0.0, -1.0])
    tire = mbs.create_tire(
        ground, wheel, [0.0, 1.0, 0.0], 0.5, 4.0, c_alpha=1.0, mu=0.0,
        relaxation_length=2.0)
    system.Add(tire)
    return system, ground, wheel, tire


@pytest.mark.parametrize("integrator", ["rk4", "rk45"])
@pytest.mark.parametrize("manual_seed", [False, True])
def test_tire_accepts_lag_and_keeps_manual_commit(
        mbs, integrator, manual_seed):
    initial_vy = 1.0 if manual_seed else 0.0
    system, _, _, tire = slipping_tire(mbs, 0.1, vy=initial_vy)
    system.set_integrator(integrator)
    if manual_seed:
        mbs.commit_tire(tire)
    system.init()
    expected = 0.0
    for vy in (1.0, 0.5):
        position = np.asarray(system.get_body_positions())[1].tolist()
        system.set_body_state(1, position, [2.0, vy, 0.0], IDENTITY, [0.0] * 4)
        system.solve()
        alpha = math.atan2(vy, 2.0)
        expected += (alpha - expected) * (-math.expm1(-0.1))
        state = mbs.get_tire_state(tire)
        assert state["slip_angle"] == pytest.approx(alpha, abs=1e-12)
        assert state["force_slip_angle"] == pytest.approx(expected, abs=1e-12)
        if manual_seed:
            mbs.commit_tire(tire)
            mbs.commit_tire(tire)
    system.init()
    assert mbs.get_tire_state(tire)["force_slip_angle"] == pytest.approx(
        expected, abs=1e-12)


def test_tire_advances_at_interior_rk45_endpoints(mbs):
    system, ground, wheel, tire = slipping_tire(mbs, 1.0)

    def lateral_force(t, _ground, _wheel):
        return Z, Z, [0.0, 20.0 * t ** 4, 0.0], Z

    system.Add(mbs.create_python_force(ground, wheel, lateral_force))
    system.set_integrator("rk45")
    system.init()
    system.solve()

    assert system.get_last_rejected() > 0
    assert system.get_last_substeps() > 1
    state = mbs.get_tire_state(tire)
    alpha = math.atan2(4.0, 2.0)
    assert state["slip_angle"] == pytest.approx(alpha, abs=1e-10)
    # Earlier accepted endpoints see less slip than the final state.
    output_only = alpha * (-math.expm1(-1.0))
    assert 0.0 < state["force_slip_angle"] < output_only - 0.01


@pytest.mark.parametrize("integrator", ["rk4", "rk45"])
@pytest.mark.parametrize("fail_at_endpoint", [False, True])
def test_failed_dynamic_stage_can_be_retried(
        mbs, integrator, fail_at_endpoint):
    system, ground, wheel, tire = slipping_tire(mbs, 0.1)
    torque = mbs.DriveFunction.polynomial([0.0, 0.01])
    spring = mbs.create_rsda(ground, wheel, AXIS_Z, AXIS_Z, k=0, torque=torque)
    system.Add(spring)
    armed = False
    failed_after = None
    calls = []

    def lateral_force(t, _ground, _wheel):
        nonlocal failed_after
        clock = system.get_sim_time()
        calls.append(t)
        if armed and t > accepted_time and (t == clock) == fail_at_endpoint:
            if failed_after is None:
                failed_after = len(calls)
            raise ValueError("force callback failed")
        return Z, Z, [0.0, 1.0, 0.0], Z

    system.Add(mbs.create_python_force(ground, wheel, lateral_force))
    system.set_integrator(integrator)
    system.set_tolerances(1e-5, 1e-7)
    system.init()
    system.solve()
    accepted_time = system.get_sim_time()
    positions = np.asarray(system.get_body_positions())
    velocities = np.asarray(system.get_body_velocities())
    quaternions = np.asarray(system.get_body_quaternions())
    tire_state = mbs.get_tire_state(tire)
    rsda_torque = np.asarray(mbs.get_force_element_loads(spring)["torque_j"])

    calls.clear()
    armed = True
    with pytest.raises(ValueError, match="force callback failed"):
        system.solve()
    assert len(calls) == failed_after
    assert system.get_sim_time() == accepted_time
    np.testing.assert_array_equal(system.get_body_positions(), positions)
    np.testing.assert_array_equal(system.get_body_velocities(), velocities)
    np.testing.assert_array_equal(system.get_body_quaternions(), quaternions)
    assert mbs.get_tire_state(tire) == tire_state
    np.testing.assert_array_equal(
        mbs.get_force_element_loads(spring)["torque_j"], rsda_torque)

    armed = False
    system.solve()
    assert system.get_sim_time() == pytest.approx(0.2)
    assert np.asarray(system.get_body_positions())[1, 0] == pytest.approx(0.4)
    lagged = mbs.get_tire_state(tire)["force_slip_angle"]
    assert lagged > tire_state["force_slip_angle"]
    system.init()
    state = mbs.get_tire_state(tire)
    assert state["force_slip_angle"] == pytest.approx(lagged)


@pytest.mark.parametrize("integrator", ["rk4", "rk45"])
def test_failed_trial_restores_force_diagnostics(mbs, integrator):
    system, ground, body = free_body(
        mbs, 0.1, position=[1.0, 0.0, 0.0], velocity=[1.0, 0.0, 0.0],
        omega=AXIS_Z, force=[2.0, 0.0, 0.0])
    zeros = np.zeros((6, 6), dtype="float64").tolist()
    bushing = mbs.create_bushing(ground, body, Z, Z, zeros, zeros)
    damper = mbs.create_curve_damper(
        ground, body, Z, Z, 0.0, 1.0, [-2.0, 2.0], [-0.5, 0.5])
    stop = mbs.create_length_stop(ground, body, Z, Z, max_length=1.01, k=2.0)
    for element in (bushing, damper, stop):
        system.Add(element)

    def diagnostics():
        return (np.asarray(bushing.get_deformation()).tolist(),
                mbs.get_curve_damper_state(damper),
                mbs.get_length_stop_state(stop))

    armed = False
    trial = None

    def fail_after_elements(t, _ground, _body):
        nonlocal trial
        if armed and t > 0.0:
            trial = diagnostics()
            raise ValueError("trial diagnostics")
        return Z, Z, Z, Z

    system.Add(mbs.create_python_force(ground, body, fail_after_elements))
    system.set_integrator(integrator)
    system.init()
    accepted = diagnostics()
    assert accepted[2]["engaged"] == 0

    armed = True
    with pytest.raises(ValueError, match="trial diagnostics"):
        system.solve()
    assert trial[0][0] > accepted[0][0]
    assert trial[0][5] > accepted[0][5]
    for key in ("length", "velocity", "damper_force"):
        assert trial[1][key] > accepted[1][key]
    for key in ("length", "penetration", "force", "engaged"):
        assert trial[2][key] > accepted[2][key]
    assert system.get_sim_time() == 0.0
    restored = diagnostics()

    armed = False
    system.solve()
    assert system.get_sim_time() == pytest.approx(0.1)
    length = np.asarray(system.get_body_positions())[1, 0]
    speed = np.asarray(system.get_body_velocities())[1, 0]
    quat_w, _, _, quat_z = np.asarray(system.get_body_quaternions())[1]
    angle = 2.0 * math.atan2(quat_z, quat_w)
    deformation, damper_state, stop_state = diagnostics()
    assert deformation == pytest.approx(
        [length - 1.0, 0.0, 0.0, 0.0, 0.0, angle])
    assert damper_state == pytest.approx(
        {"length": length, "velocity": speed, "damper_force": 0.25 * speed})
    assert stop_state["engaged"] == 1
    assert stop_state["length"] == pytest.approx(length)
    assert stop_state["penetration"] == pytest.approx(length - 1.01)
    assert stop_state["force"] == pytest.approx(2.0 * (length - 1.01))
    assert restored == accepted


def moving_revolute(mbs, dt):
    system, ground, body = free_body(
        mbs, dt, position=[1.0, 0.0, 0.0], velocity=[0.0, 2.0, 0.0],
        omega=[0.0, 0.0, 2.0])
    joint = mbs.create_joint(
        1, Z, [-1.0, 0.0, 0.0], Z, Z, AXIS_Z, AXIS_Z, ground, body)
    system.Add(joint)
    return system, ground, body


@pytest.mark.parametrize("integrator", ["rk4", "rk45"])
@pytest.mark.parametrize("fail_at_endpoint", [False, True])
def test_failed_moving_joint_stage_restores_reactions(
        mbs, integrator, fail_at_endpoint):
    system, ground, body = moving_revolute(mbs, 0.05)
    armed = False
    calls = []
    failed_after = None

    def load(t, _ground, _body):
        nonlocal failed_after
        calls.append(t)
        at_endpoint = t == system.get_sim_time()
        if armed and t > accepted_time and at_endpoint == fail_at_endpoint:
            if failed_after is None:
                failed_after = len(calls)
            raise ValueError("moving joint trial failed")
        return Z, Z, [0.0, 0.0, 1.0 + t], [0.0, 0.0, 2.0 + t]

    system.Add(mbs.create_python_force(ground, body, load))
    system.set_integrator(integrator)
    system.set_tolerances(1e-5, 1e-7)
    system.init()
    system.solve()
    accepted_time = system.get_sim_time()
    accepted_reaction = system.get_joint_reactions()[0]
    accepted_acceleration = system.get_body_accelerations()
    accepted_angular_acceleration = system.get_body_angular_accelerations()

    armed = True
    with pytest.raises(ValueError, match="moving joint trial failed"):
        system.solve()
    assert len(calls) == failed_after
    assert system.get_sim_time() == accepted_time
    reaction = system.get_joint_reactions()[0]
    for key in ("point_j", "lambda", "force_j", "torque_j"):
        np.testing.assert_array_equal(reaction[key], accepted_reaction[key])
    np.testing.assert_array_equal(
        system.get_body_accelerations(), accepted_acceleration)
    np.testing.assert_array_equal(
        system.get_body_angular_accelerations(), accepted_angular_acceleration)

    armed = False
    system.solve()
    assert system.get_sim_time() == pytest.approx(0.1)
    reaction = system.get_joint_reactions()[0]
    assert np.asarray(reaction["force_j"])[2] == pytest.approx(-1.1)
    assert not np.allclose(reaction["force_j"], accepted_reaction["force_j"])


def test_failed_rk45_moving_joint_retains_interior_solution(mbs):
    system, ground, body = moving_revolute(mbs, 1.0)
    accepted = None
    trial_calls = 0

    def load(t, _ground, _body):
        nonlocal accepted, trial_calls
        if system.get_last_substeps() > 0:
            trial_calls += 1
            # Let one unaccepted stage finish its solve before failing.
            if trial_calls == 2:
                raise ValueError("trial after joint acceptance")
        elif t > 0.0 and t == system.get_sim_time():
            accepted = (t, system.get_joint_reactions()[0]["point_j"])
        return Z, Z, [0.0, 0.0, 1.0 + t], [0.0, 0.0, 2.0 + t]

    system.Add(mbs.create_python_force(ground, body, load))
    system.set_integrator("rk45")
    system.init()
    with pytest.raises(ValueError, match="trial after joint acceptance"):
        system.solve()
    assert trial_calls == 2
    assert system.get_last_rejected() > 0
    assert system.get_last_substeps() == 1
    t, point = accepted
    assert 0.0 < t < 1.0
    assert system.get_sim_time() == t

    reaction = system.get_joint_reactions()[0]
    force = np.asarray(reaction["force_j"])
    assert force[2] == pytest.approx(-(1.0 + t))
    position = np.asarray(system.get_body_positions())[1]
    omega = np.asarray(system.get_body_angular_velocities())[1, 2]
    # Unit mass and inertia at unit radius give a pivot inertia of two.
    alpha = (2.0 + t) / 2.0
    expected = alpha * np.cross(AXIS_Z, position) - omega ** 2 * position
    np.testing.assert_allclose(
        np.asarray(system.get_body_accelerations())[1], expected, atol=1e-7)
    np.testing.assert_allclose(
        np.asarray(system.get_body_angular_accelerations())[1],
        [0.0, 0.0, alpha], atol=1e-7)
    np.testing.assert_array_equal(reaction["point_j"], point)


def test_failed_rk45_trial_keeps_last_interior_endpoint(mbs):
    system, ground, wheel, tire = slipping_tire(mbs, 1.0)
    armed = True
    accepted = None

    def lateral_force(t, _ground, _wheel):
        nonlocal accepted
        if armed and system.get_last_substeps() > 0:
            raise ValueError("force callback failed after acceptance")
        if armed and t > 0.0 and t == system.get_sim_time():
            accepted = (t, np.asarray(system.get_body_positions()),
                        mbs.get_tire_state(tire))
        return Z, Z, [0.0, 20.0 * t ** 4, 0.0], Z

    system.Add(mbs.create_python_force(ground, wheel, lateral_force))
    system.set_integrator("rk45")
    system.init()
    with pytest.raises(ValueError, match="failed after acceptance"):
        system.solve()
    assert system.get_last_substeps() == 1
    t, positions, tire_state = accepted
    assert 0.0 < t < 1.0
    assert system.get_sim_time() == t
    np.testing.assert_array_equal(system.get_body_positions(), positions)
    assert mbs.get_tire_state(tire) == tire_state

    armed = False
    system.solve()
    assert system.get_sim_time() == pytest.approx(t + 1.0)
    assert mbs.get_tire_state(tire)["force_slip_angle"] > (
        tire_state["force_slip_angle"])


def test_rk45_repeated_rejection_restores_state(mbs):
    system, ground, wheel, tire = slipping_tire(mbs, 0.1)
    discontinuity = True

    def lateral_force(t, _ground, _wheel):
        force = 1.0 if discontinuity and t > 0.0 else 0.0
        return Z, Z, [0.0, force, 0.0], Z

    system.Add(mbs.create_python_force(ground, wheel, lateral_force))
    system.set_integrator("rk45")
    system.set_tolerances(1e-30, 1e-30)
    system.init()
    positions = np.asarray(system.get_body_positions())
    tire_state = mbs.get_tire_state(tire)
    with pytest.raises(RuntimeError, match="rk45: step size underflow"):
        system.solve()
    assert system.get_last_rejected() > 1
    assert system.get_last_substeps() == 0
    assert system.get_sim_time() == 0.0
    np.testing.assert_array_equal(system.get_body_positions(), positions)
    assert mbs.get_tire_state(tire) == tire_state

    discontinuity = False
    system.set_tolerances(1e-9, 1e-12)
    system.solve()
    assert system.get_sim_time() == pytest.approx(0.1)


@pytest.mark.parametrize("integrator", ["rk4", "rk45"])
def test_dynamic_step_must_advance_clock(mbs, integrator):
    system, ground, body = free_body(mbs, 0.0)
    calls = []

    def force(t, _ground, _body):
        calls.append(t)
        return Z, Z, Z, Z

    system.Add(mbs.create_python_force(ground, body, force))
    system.set_integrator(integrator)
    system.init()
    calls.clear()
    with pytest.raises(RuntimeError, match="output step cannot advance"):
        system.solve()
    assert not calls
    assert system.get_sim_time() == 0.0


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
