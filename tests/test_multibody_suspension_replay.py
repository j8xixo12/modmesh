# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The replay of a measured acceleration history on the full vehicle
(``suspension.replay``).

* A slow ramp to a steady turn gives the roll, the travel, and the tire
  loads of the steady rig (``car.steady_state``; it meets the roll center
  model of Milliken, RCVD Ch. 18).
* With the contact patches held sideways, a step of a_y rings at the
  natural frequency of the roll model, omega^2 = (K_phi - W_s h') / (I_xx
  + m_s h'^2), with K_phi and h' of ``car.closed_form``.
* ``compare`` recovers the gain and the delay of a scaled, shifted rate.
"""

import itertools
import math

import numpy as np
import pytest

from solvcon import multibody
from solvcon.multibody.suspension import car, replay
from solvcon.multibody.suspension.metrics import rot

G = 9.81
RAMP = np.array([0.0, 1.0, 5.0, 8.0])


@pytest.fixture(scope="module")
def road_car():
    if not multibody.HAS_MULTIBODY:
        pytest.skip("solvcon is built without the multibody engine")
    return car.VehicleModel.load("road_car")


def test_slow_turn_meets_the_steady_rig(road_car):
    run = replay.acceleration_replay(multibody, road_car, RAMP, np.zeros(4),
                                     np.array([0.0, 0.0, 0.5, 0.5]) * G)
    ss = car.steady_state(multibody, road_car, (0.0, 0.25, 0.5))
    assert run["roll"][-1] - run["roll0"] == pytest.approx(
        ss["roll"][-1] - ss["roll"][0], rel=0.01)
    np.testing.assert_allclose(run["loads"][-1], ss["loads"][-1], rtol=0.01)
    # The support carries next to nothing of the 7.9 kN side force.
    assert run["support"].max() < 100.0


def _roll_frequency(run):
    """The natural frequency (rad/s) of the roll after the step, from the
    half period and the half-cycle decrement of the ringing."""
    x = run["roll"] - run["roll"][-1]
    t = run["time"]
    k0 = int(np.searchsorted(t, 0.52))
    ext = [k for k in range(k0 + 1, len(x) - 1)
           if (x[k] - x[k - 1]) * (x[k + 1] - x[k]) < 0.0]
    period = 2.0 * (t[ext[1]] - t[ext[0]])
    dec = math.log(abs(x[ext[0]] / x[ext[1]]))
    zeta = dec / math.sqrt(math.pi ** 2 + dec ** 2)
    return 2.0 * math.pi / period / math.sqrt(1.0 - zeta ** 2), zeta


@pytest.mark.parametrize("stem", ["road_car", "coilover_car"])
def test_roll_step_rings_at_the_roll_model_frequency(road_car, stem):
    vm = car.VehicleModel.load(stem)
    step = np.array([0.0, 0.5, 0.51, 4.0])
    # A slow speed makes the slip damping C_alpha / V of the patches large:
    # the patches stay put, as the roll model assumes.
    run = replay.acceleration_replay(multibody, vm, step, np.zeros(4),
                                     np.array([0.0, 0.0, 0.3, 0.3]) * G,
                                     record_dt=1e-3, speed=1.0)
    omega, zeta = _roll_frequency(run)
    cf = car.closed_form(multibody, vm)
    k_phi, h = sum(cf["roll_stiffness"]), cf["h_prime"]
    m = vm.sprung_mass
    closed = math.sqrt((k_phi - m * G * h) / (vm.sprung_inertia[0]
                                              + m * h * h))
    assert omega == pytest.approx(closed, rel=0.02)
    assert 0.1 < zeta < 0.7
    # At road speed the patches move a little: more damping, a higher
    # frequency (the free car rolls about its mass center, 30 percent).
    fast = replay.acceleration_replay(multibody, vm, step, np.zeros(4),
                                      np.array([0.0, 0.0, 0.3, 0.3]) * G,
                                      record_dt=1e-3, speed=20.0)
    omega_fast, zeta_fast = _roll_frequency(fast)
    assert closed < omega_fast < 1.3 * closed
    assert zeta_fast > zeta


def test_acceleration_replay_steers_with_the_rack(road_car):
    # The rack of the log steers the front wheels of the replay by the
    # steer angle of the linkage; without a rack travel nothing changes.
    time = np.array([0.0, 0.5, 1.0, 1.5])
    zero = np.zeros(4)
    rack = np.array([0.0, 0.0, 0.006, 0.006])
    plain = replay.acceleration_replay(multibody, road_car, time, zero, zero)
    still = replay.acceleration_replay(multibody, road_car, time, zero, zero,
                                       rack=zero)
    steered = replay.acceleration_replay(multibody, road_car, time, zero,
                                         zero, rack=rack)
    np.testing.assert_allclose(still["travel"], plain["travel"], atol=1e-9)
    np.testing.assert_allclose(still["roll"], plain["roll"], atol=1e-9)
    assert steered["rack"][-1] == pytest.approx(0.006)
    assert not plain["rack"].any()

    def heading(run, corner):
        _, quat = run["poses"][-1]["corners"][corner]["upright"]
        ahead = rot(quat) @ np.array([1.0, 0.0, 0.0])
        return math.atan2(ahead[1], ahead[0])

    angle = 0.5 * (heading(steered, "front_left")
                   + heading(steered, "front_right")) \
        - 0.5 * (heading(plain, "front_left") + heading(plain, "front_right"))
    assert angle == pytest.approx(
        car.kinematic_steer(multibody, road_car, 0.006), rel=0.02)
    assert abs(angle) > math.radians(0.5)
    assert heading(steered, "rear_left") == pytest.approx(
        heading(plain, "rear_left"), abs=1e-4)
    with pytest.raises(ValueError, match="one rack travel"):
        replay.acceleration_replay(multibody, road_car, time, zero, zero,
                                   rack=np.zeros(3))


def test_recorded_rack_follows_prescribed_spline(road_car):
    time = np.array([12., 12.1, 12.2], dtype='float64')
    rack = [0., .003, 0.]
    zero = np.zeros(3, dtype='float64')
    run = replay.acceleration_replay(multibody, road_car, time, zero, zero,
                                     rack=rack, record_dt=.05)
    drive = getattr(multibody, "DriveFunction").spline(
        [0., .1, .2, 1.2], rack + [0.])
    expected = [drive.eval(t)[0] for t in run["time"]]
    np.testing.assert_allclose(run["rack"], expected, atol=1e-14)


def test_rigid_tires_take_the_tire_out_of_the_roll(road_car):
    # The same turn on rigid tires: the tire deflection leaves the roll
    # (the roll model without the tire rate), the wheel travel to the body
    # and the loads stay (the load transfer is the same).
    ay = np.array([0.0, 0.0, 0.5, 0.5]) * G
    soft = replay.acceleration_replay(multibody, road_car, RAMP, np.zeros(4),
                                      ay)
    rigid = replay.acceleration_replay(multibody, road_car, RAMP,
                                       np.zeros(4), ay, rigid_tire=True)
    roll = [run["roll"][-1] - run["roll0"] for run in (soft, rigid)]
    # The tire part of the roll, about: the load transfer over the tire
    # rate and the track of each axle, the mean of the two axles (the
    # body is one, so the axles share it by their roll stiffness).
    front, rear = (soft["models"][f"{axle}_left"]
                   for axle in ("front", "rear"))
    shift = soft["loads"][-1] - soft["loads"][0]
    tire = 0.5 * ((shift[1] - shift[0]) / front.tire_k
                  / road_car.track(True)
                  + (shift[3] - shift[2]) / rear.tire_k
                  / road_car.track(False))
    assert roll[0] - roll[1] == pytest.approx(
        (1.0 - 1.0 / replay.RIGID_TIRE) * tire, rel=0.15)
    assert roll[1] < 0.9 * roll[0]
    # The loads stay within the shift of the mass center with the roll and
    # of the roll stiffness split without the tire rates.
    np.testing.assert_allclose(rigid["loads"][-1], soft["loads"][-1],
                               rtol=0.03)
    np.testing.assert_allclose(rigid["travel"][-1], soft["travel"][-1],
                               atol=0.05 * np.abs(soft["travel"][-1]).max())
    # The models of the vehicle keep their tire rate.
    assert rigid["models"]["front_left"].tire_k == pytest.approx(
        replay.RIGID_TIRE * front.tire_k)
    again = replay.acceleration_replay(multibody, road_car, RAMP,
                                       np.zeros(4), ay)
    assert again["models"]["front_left"].tire_k == front.tire_k


def test_tolerances_of_the_acceleration_replay_keep_the_result(
        road_car, monkeypatch):
    # A step into a turn with braking on a coarse output step, so that the
    # tolerances set the integrator step: the default against tolerances a
    # thousand times tighter gives the same body motion and wheel loads.
    # Ten times looser tolerances are outside these bounds.
    time = np.array([0.0, 0.2, 0.22, 1.5])
    ax = np.array([0.0, 0.0, -0.4, -0.4]) * G
    ay = np.array([0.0, 0.0, 0.6, 0.6]) * G
    loose = replay.acceleration_replay(multibody, road_car, time, ax, ay,
                                       dt=0.02)
    monkeypatch.setattr(replay, "TOLERANCES", (1e-7, 1e-10))
    tight = replay.acceleration_replay(multibody, road_car, time, ax, ay,
                                       dt=0.02)
    assert np.abs(tight["roll"] - tight["roll0"]).max() > math.radians(0.5)
    for key in ("roll", "pitch"):
        np.testing.assert_allclose(loose[key], tight[key],
                                   atol=math.radians(2e-5))
    np.testing.assert_allclose(loose["travel"], tight["travel"], atol=1.5e-6)
    np.testing.assert_allclose(loose["loads"], tight["loads"], atol=0.3)


def test_compare_recovers_gain_and_delay():
    t = np.linspace(0.0, 10.0, 1001)
    sim = np.sin(2.0 * math.pi * 0.5 * t)
    measured = 0.8 * np.sin(2.0 * math.pi * 0.5 * (t - 0.1))
    c = replay.compare(t, sim, t, measured)
    assert c["lag"] == pytest.approx(0.1, abs=0.011)
    assert c["gain"] == pytest.approx(0.8 * math.cos(2 * math.pi * 0.05),
                                      rel=1e-3)
    flat = replay.compare(t, sim, t, np.zeros_like(t))
    assert (flat["correlation"], flat["lag"]) == (0.0, 0.0)


@pytest.mark.parametrize("value", [0., 0.1])
def test_compare_flat_signal_has_no_lag_or_correlation(value):
    t = np.arange(6, dtype='float64') * 0.1
    flat = np.full_like(t, value, dtype='float64')
    for sim, measured in ((flat, t), (t, flat), (flat, flat)):
        result = replay.compare(t, sim, t, measured)
        assert (result["correlation"], result["lag"]) == (0., 0.)


def test_compare_missing_samples_and_boundaries():
    t = np.arange(3, dtype='float64')
    result = replay.compare(t, t, t, [0., np.nan, 2.])
    assert result["correlation"] == pytest.approx(1.)
    assert result["gain"] == pytest.approx(1.)
    assert result["rms_error"] == 0.
    assert result["lag"] == 0.
    result = replay.compare(t, t, [-1., 0., 1., 2., 3.],
                            [100., np.nan, 1., 2., 100.], max_lag=2.)
    assert result["correlation"] == pytest.approx(1.)
    assert result["lag"] == 0.


def test_compare_shift_with_missing_boundary():
    t = np.arange(6, dtype='float64')
    sim = np.array([0., 1., 4., 2., 8., 3.], dtype='float64')
    measured = [np.nan, 0., 1., 4., 2., 8.]
    assert replay.compare(t, sim, t, measured, max_lag=2.)["lag"] == 1.


@pytest.mark.parametrize("measured", [[np.nan, np.nan, np.nan],
                                      [np.nan, 1., np.nan]])
def test_compare_rejects_insufficient_overlap(measured):
    t = np.arange(3, dtype='float64')
    with pytest.raises(ValueError, match="two overlapping finite pairs"):
        replay.compare(t, t, t, measured)


@pytest.mark.parametrize("time, values", [
    ([0., np.nan], [0., 1.]), ([0., 0.], [0., 1.]),
    ([0., 1.], [0.]), ([0., 1.], [0., np.inf]),
])
def test_compare_rejects_invalid_simulation(time, values):
    with pytest.raises(ValueError, match="simulation"):
        replay.compare(time, values, [0., 1.], [0., 1.])


def test_even_smoothing_window_is_centered():
    t = np.arange(9, dtype='float64')
    ramp = replay._smooth(t, t, 3.9)
    np.testing.assert_allclose(ramp[2:-2], t[2:-2])
    impulse = replay._smooth(t, t == 4, 3.9)
    np.testing.assert_allclose(impulse, [0, 0, .125, .25, .25, .25, .125,
                                         0, 0])


def test_lift_precedes_loss_of_support(road_car):
    run = replay.acceleration_replay(
        multibody, road_car, [12., 13.], [0., 0.], [0., 3 * G],
        record_dt=0.006, pose_dt=0.02)
    assert 0 < run["lift_time"] < run["time"][-1] < 1
    assert len(run["time"]) < run["expected_records"] == 167
    assert "support" in run["stop_reason"]
    assert run["stop_reason"].endswith(" s")
    assert run["pose_times"][-1] == run["time"][-1]
    assert len(run["poses"]) == len(run["pose_times"])
    assert np.all(run["loads"][:, [0, 2]].max(axis=1) > 0)
    np.testing.assert_allclose(run["ay"], run["time"] * 3 * G)


def test_grip_warning_keeps_the_demand(road_car, monkeypatch):
    monkeypatch.setattr(road_car, "mu", 0.1)
    run = replay.acceleration_replay(
        multibody, road_car, [0., 0.02], [0., 0.], [0., 2.])
    assert "assumed mu = 0.1" in run["grip_warning"]
    assert run["ay"][-1] == 2.
    assert run["lift_time"] is None
    assert not run["stop_reason"]


@pytest.mark.parametrize("options", [
    {"time": [0., np.nan]}, {"ax": [0.]}, {"ay": [np.inf, 0.]},
    {"rack": [0., np.nan]}, {"dt": 0.}, {"record_dt": -1.},
    {"pose_dt": np.inf}, {"brake_bias": 1.1}, {"drive_split": -0.1},
    {"gravity": 0.}, {"speed": np.nan}, {"smooth": -1.},
])
def test_invalid_replay_input(road_car, options):
    inputs = {"time": [0., 0.02], "ax": [0., 0.], "ay": [0., 0.]}
    with pytest.raises(ValueError, match="replay"):
        replay.acceleration_replay(multibody, road_car, **(inputs | options))


@pytest.mark.parametrize("stem", ["road_car", "coilover_car"])
def test_loaded_start_is_a_stable_equilibrium(road_car, stem):
    vm = car.VehicleModel.load(stem)
    time = np.array([12.0, 12.1], dtype="float64")
    ax = np.array([0.0, 0.0], dtype="float64")
    ay = np.array([0.55, 0.55], dtype="float64") * G
    run = replay.acceleration_replay(multibody, vm, time, ax, ay,
                                     record_dt=0.02)

    assert run["time"][0] == 0.0
    assert run["time"][-1] == pytest.approx(0.1)
    assert not run["stop_reason"]
    assert run["lift_time"] is None
    np.testing.assert_allclose(run["ax"], 0.0, atol=1e-12)
    np.testing.assert_allclose(run["ay"], ay[0], atol=1e-12)
    assert np.all(run["loads"][0] > 0.0)
    assert run["loads"][0, 1] > run["loads"][0, 0]
    assert run["loads"][0, 3] > run["loads"][0, 2]
    np.testing.assert_allclose(run["loads"].sum(axis=1), run["mass"] * G,
                               rtol=1e-6)
    assert np.max(np.abs(run["yaw_moment"])) < 1.0
    assert np.max(np.abs(run["roll"] - run["roll0"])) < 1e-7
    assert np.max(np.abs(run["loads"] - run["loads"][0])) < 0.01


def test_rigid_combined_turn_starts_at_full_equilibrium(road_car):
    time = np.array([12.0, 12.1], dtype="float64")
    ax = np.array([0.3, 0.3], dtype="float64") * G
    ay = np.array([-0.8, -0.8], dtype="float64") * G
    run = replay.acceleration_replay(multibody, road_car, time, ax, ay,
                                     rigid_tire=True, record_dt=0.02)

    np.testing.assert_allclose(run["time"],
                               np.linspace(0.0, 0.1, 6, dtype="float64"),
                               atol=1e-12)
    np.testing.assert_allclose(run["ax"], ax[0], atol=1e-12)
    np.testing.assert_allclose(run["ay"], ay[0], atol=1e-12)
    assert not run["stop_reason"]
    assert run["lift_time"] is None
    assert np.all(run["loads"] > 0.0)
    assert run["loads"][0, 0] > run["loads"][0, 1]
    assert run["loads"][0, 2] > run["loads"][0, 3]
    np.testing.assert_allclose(run["loads"].sum(axis=1), run["mass"] * G,
                               rtol=1e-6)
    assert np.max(np.abs(run["roll"] - run["roll0"])) < 1e-7
    assert np.max(np.abs(run["loads"] - run["loads"][0])) < 0.01


def test_mirror_braking_turn_with_steering_rack(road_car):
    time = np.array([0.0, 0.1], dtype="float64")
    ax = np.full(2, -0.35 * G, dtype="float64")
    runs = []
    for sign in (1.0, -1.0):
        ay = np.full(2, sign * 0.75 * G, dtype="float64")
        rack = np.full(2, sign * 0.008, dtype="float64")
        run = replay.acceleration_replay(multibody, road_car, time, ax, ay,
                                         rack=rack, record_dt=0.02)
        assert not run["stop_reason"]
        assert run["lift_time"] is None
        assert run["time"][-1] == pytest.approx(0.1)
        assert np.all(run["loads"] > 0.0)
        assert np.max(run["support"]) < 0.01
        for key in ("roll", "pitch"):
            assert np.max(np.abs(run[key] - run[key][0])) < 1e-7
        assert np.max(np.abs(run["loads"] - run["loads"][0])) < 0.01
        assert np.max(np.abs(run["yaw_moment"]
                             - run["yaw_moment"][0])) < 0.01
        runs.append(run)

    left, right = runs
    assert left["roll"][0] > 0.01
    np.testing.assert_allclose(left["roll"], -right["roll"], atol=1e-7)
    np.testing.assert_allclose(left["pitch"], right["pitch"], atol=1e-7)
    np.testing.assert_allclose(left["loads"], right["loads"][:, [1, 0, 3, 2]],
                               atol=0.01, rtol=0.0)
    assert np.all(left["yaw_moment"] < -100.0)
    np.testing.assert_allclose(left["yaw_moment"], -right["yaw_moment"],
                               atol=0.01, rtol=0.0)


def test_start_loads_must_converge(road_car, monkeypatch):
    forces = itertools.cycle([3000.] * 4 + [4000.] * 4)
    monkeypatch.setattr(multibody, "get_tire_state",
                        lambda tire: {"normal_force": next(forces)})
    with pytest.raises(RuntimeError, match="fixed point"):
        replay.acceleration_replay(multibody, road_car, [0., 0.001],
                                   [0., 0.], [0., 0.])


def _patch_replay_solver(monkeypatch, **methods):
    """Leave the quarter-car solves that set the spring preload intact."""
    build = car.build
    originals = {}

    def patched_build(*args, **kwargs):
        system, handles = build(*args, **kwargs)
        for name, method in methods.items():
            originals[name] = getattr(type(system), name)
            monkeypatch.setattr(type(system), name, method)
        return system, handles

    monkeypatch.setattr(car, "build", patched_build)
    return originals


@pytest.mark.parametrize("seed_converges", [False, True])
def test_seed_cannot_replace_failed_full_load(road_car, monkeypatch,
                                              seed_converges):
    attempts = []

    def record_load(system, num, force, torque):
        if num == 1:
            attempts.append(-force[1] / road_car.sprung_mass / G)
        originals["set_applied_load"](system, num, force, torque)

    def reject_full(system, **kwargs):
        if attempts[-1] == pytest.approx(0.25):
            if not seed_converges:
                return {"converged": False, "message": "seed failure"}
            return originals["find_equilibrium"](system, **kwargs)
        return {"converged": False, "message": "full-load failure"}

    originals = _patch_replay_solver(monkeypatch, set_applied_load=record_load,
                                     find_equilibrium=reject_full)
    with pytest.raises(RuntimeError, match="full-load failure"):
        replay.acceleration_replay(multibody, road_car, [0., 0.02],
                                   [0., 0.], [0.5 * G, 0.5 * G])
    expected = [0.5, 0.25, 0.5] if seed_converges else [0.5, 0.25]
    assert attempts == pytest.approx(expected)


def test_seed_preserves_moving_rack_and_full_input(road_car, monkeypatch):
    time = [12., 12.05, 12.1, 12.15, 12.2]
    ax = np.array([-.27, -.3, -.22, -.1, .02], dtype="float64") * G
    ay = np.array([.62, .7, .69, .63, .57], dtype="float64") * G
    rack = [.006, .007, .0075, .007, .0065]

    def run():
        return replay.acceleration_replay(multibody, road_car, time, ax, ay,
                                          rack=rack, record_dt=.01)

    def fail_once(system, **kwargs):
        monkeypatch.setattr(type(system), "find_equilibrium",
                            originals["find_equilibrium"])
        return {"converged": False, "message": "initial solve failed"}

    direct = run()
    originals = _patch_replay_solver(monkeypatch, find_equilibrium=fail_once)
    seeded = run()
    assert not seeded["stop_reason"]
    assert seeded["time"][-1] == pytest.approx(.2)
    for key in ("time", "ax", "ay", "rack"):
        np.testing.assert_array_equal(seeded[key], direct[key])
    for key in ("roll", "pitch", "travel"):
        np.testing.assert_allclose(seeded[key], direct[key], atol=1.e-7)
    np.testing.assert_allclose(seeded["loads"], direct["loads"], atol=.01)
    np.testing.assert_allclose(seeded["yaw_moment"], direct["yaw_moment"],
                               atol=.01)


def test_solver_failure_is_not_a_partial_replay(road_car, monkeypatch):
    def fail(system):
        raise RuntimeError("unexpected solver failure")

    _patch_replay_solver(monkeypatch, solve=fail)
    with pytest.raises(RuntimeError, match="unexpected solver failure"):
        replay.acceleration_replay(multibody, road_car, [0., 0.02],
                                   [0., 0.], [0., 0.])

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
