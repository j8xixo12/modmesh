"""Native stage coupling, reaction, wheel and command acceptance tests."""

from dataclasses import replace
import math

import numpy as np
import pytest

from solvcon import multibody as mb
from tracklab.geometry import mass_center, vehicle_model
from tracklab.validation import check_clock, compare, run, scenario
from tracklab.vehicle import Setup, build, probe, tire_spec


@pytest.mark.parametrize("profile", ["street", "hybrid", "cup"])
@pytest.mark.parametrize("stations", [1, 3, 9])
def test_preload_equilibrates_whole_vehicle(profile, stations):
    mass, x, _ = mass_center(vehicle_model(profile))
    car = build(Setup(profile=profile, stations=stations))
    s = car.snapshot()
    moment = sum(t["moment"][1] - p[0] * t["fz"]
                 for t, p in zip(s["tires"], s["centers"]))
    assert moment + mass * 9.81 * x == pytest.approx(0, abs=1e-7)
    assert np.linalg.norm(s["acceleration"]) < 1e-10
    settled = car.step(frames=140)
    assert np.linalg.norm(settled["travel"]) < 1e-10
    assert np.linalg.norm(settled["velocity"]) < 1e-10


@pytest.mark.parametrize("profile,mass", [
    ("street", 1066.0), ("hybrid", 1066.0), ("cup", 1122.6),
])
def test_rotation_replaces_existing_inertia(profile, mass):
    snapshots = []
    for scalar in (False, True):
        cfg = Setup(profile=profile, speed=12.0, scalar=scalar)
        car = build(cfg)
        s = car.snapshot()
        snapshots.append(s)
        assert s["mass"] == pytest.approx(mass)
        assert sum(s["fz"]) == pytest.approx(9.81 * mass, rel=1e-10)
        assert s["bodies"] == (12 if scalar else 16)
        assert s["order"] == (158 if scalar else 210)
        assert s["dof"] == (10 if scalar else 14)
        assert s["omega"] == pytest.approx([40.0] * 4, rel=0.003)
        assert max(abs(t["sx"]) for t in s["tires"]) < 1e-10
        check_clock(s, 0, cfg)
        assert len(np.asarray(car.coordinates())) == s["bodies"] * 14 + 19
    explicit, reduced = snapshots
    for key in ("kinetic", "gravity", "omega", "centers"):
        np.testing.assert_allclose(explicit[key], reduced[key], atol=1e-9)
    for key in ("momentum", "angular_momentum"):
        np.testing.assert_allclose(explicit["balance"][key],
                                   reduced["balance"][key], atol=1e-9)


@pytest.mark.parametrize("scalar", [True, False])
def test_audit_vehicle_matrix_and_locked_calipers(scalar):
    cfg = Setup(scalar=scalar, slope=0.06, audit=True)
    car = build(cfg)
    s = car.step(brake=1.0, frames=14)
    check_clock(s, 14, cfg)
    assert s["residual"] < 1e-12
    assert s["solver_difference"] < 1e-10
    assert s["solves"] > 4 * s["systems"]
    assert max(abs(v) for v in s["omega"]) < 1e-6
    assert sum(s["brake_torque"]) > 0
    assert abs(s["balance"]["work_error"]) < 1e-5


def test_substep_states_reproduce_and_are_independent():
    cfg = Setup(speed=15.0, substeps=2, stations=9)
    command = dict(steer=0.5, brake=0.32, gear=3, clutch=0.5)
    car = build(cfg)
    before = np.asarray(car.coordinates()).copy()
    original = car.snapshot()
    for bad in (dict(gear=7), dict(throttle=-0.1), dict(brake=1.1),
                dict(clutch=math.nan), dict(steer=math.inf),
                dict(capacity=[0, 0, 0, -1]), dict(capacity=[0, 0, 0]),
                dict(frames=0)):
        with pytest.raises(ValueError):
            car.step(**bad)
        assert car.snapshot() == original
        np.testing.assert_array_equal(before, np.asarray(car.coordinates()))
    current = car.step(**command, frames=51)
    fresh = build(cfg)
    for frame in range(1, 52):
        s = fresh.step(**command)
        check_clock(s, frame, cfg)
    assert s == current
    np.testing.assert_array_equal(np.asarray(fresh.coordinates()),
                                  np.asarray(car.coordinates()))
    assert current["controls"] == 26
    assert current["yaw_rate"] > 0.0
    assert current["rack"] < 0.0
    assert current["drive_torque"][:2] == [0.0, 0.0]
    assert current["rod_error"] < 1e-6
    assert current["driver_error"] < 1e-6


def test_native_runner_owns_its_assembly(monkeypatch):
    constructor = mb.track.Runner
    monkeypatch.setattr(mb.track, "Runner", lambda *args: args)
    base, wheels, config = build(Setup(speed=12))
    initial = np.array(base.get_body_positions(), dtype="float64", copy=True)
    a = constructor(base, wheels, config)
    b = constructor(base, wheels, config)
    base.set_applied_load(1, [1e5, 0., 0.], [0., 0., 0.])
    cmd = dict(steer=0.9, brake=0.35, frames=31)
    actual = a.step(**cmd)
    assert actual["speed"] < 12
    assert b.step(**cmd) == actual
    np.testing.assert_array_equal(initial, np.asarray(
        base.get_body_positions()))
    with pytest.raises(ValueError):
        constructor(base, wheels, dict(config, polar=2, transverse=0.05))
    base.set_body_state(1, initial[1], [12., 0., 0.],
                        [math.cos(0.1), 0., 0., math.sin(0.1)], [0.] * 4)
    with pytest.raises(ValueError, match="design pose"):
        constructor(base, wheels, config)


@pytest.mark.parametrize("scalar", [False, True])
def test_failure_preserves_last_complete_publication(scalar):
    cfg = Setup(length_x=1e-8, length_y=1e-8, substeps=2, scalar=scalar,
                stations=9)
    car = build(cfg)
    held = dict(gear=1, clutch=0.1, capacity=[10000] * 4)
    last = car.step(**held)
    coordinates = np.array(car.coordinates(include_twist=True),
                           dtype="float64", copy=True)
    assert coordinates[-1] == last["powertrain"]["twist"] > 0
    cmd = dict(steer=9, gear=1, clutch=1, capacity=[10000] * 4)
    with pytest.raises(RuntimeError, match="relaxation"):
        car.step(**cmd)
    assert car.snapshot() == last
    np.testing.assert_array_equal(
        coordinates, np.asarray(car.coordinates(include_twist=True)))
    with pytest.raises(RuntimeError, match="restarted"):
        car.step()
    other = build(cfg)
    other.step(**held)
    with pytest.raises(RuntimeError, match="relaxation"):
        other.step(**cmd, frames=12)
    assert other.snapshot() == last
    np.testing.assert_array_equal(
        coordinates, np.asarray(other.coordinates(include_twist=True)))


def test_override_leaves_abs_running_on_its_own_sample_clock():
    car = build(Setup(speed=7, scalar=True))
    car.step(capacity=[0] * 4)
    car.step(capacity=[0, 0, 9000, 0])
    car.step(brake=1)
    first = car.step(brake=1, capacity=[0] * 4)
    second = car.step(brake=1, capacity=[0] * 4)
    last = car.step(brake=1)
    assert first["brake_torque"] == second["brake_torque"] == [0] * 4
    assert first["abs_mode"][2] == second["abs_mode"][2] == -1
    assert last["abs_mode"][2] == -1
    assert last["brake_capacity"][2] == 0


@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_caliper_dissipates_during_forced_reversal(scalar, sign):
    command = dict(gear=-sign, clutch=1, capacity=[0, 0, 300, 300])
    results = {}
    for steps in (1, 2, 3, 12, 24, 48):
        cfg = Setup(speed=sign * 0.6, rpm=3000, substeps=steps, scalar=scalar)
        car = build(cfg)
        assert car.snapshot()["omega"][2] * sign > 1.9
        s = car.step(**command)
        check_clock(s, 1, cfg)
        assert s["brake_splits"] > 0
        assert s["max_caliper_power"] < 1e-7
        assert s["brake_power"] < -500
        assert s["brake_torque"][2:] == [sign * 300] * 2
        assert max(sign * w for w in s["omega"][2:]) < -1
        ledger = s["balance"]
        assert ledger["work"]["brake"] < -1
        assert abs(ledger["work_error"]) < 0.02
        assert ledger["momentum_error"] < 1e-7
        assert ledger["angular_error"] < 1e-5
        results[steps] = s
    reference = results[48]
    for steps, s in results.items():
        assert s["omega"] == pytest.approx(reference["omega"], abs=0.01)
        assert s["balance"]["work"]["brake"] == pytest.approx(
            reference["balance"]["work"]["brake"], abs=0.01)
        if steps >= 24:
            assert abs(s["balance"]["work_error"]) < 2e-5
    wrong = dict(reference, brake_splits=reference["brake_splits"] - 1)
    with pytest.raises(ValueError, match="clock"):
        check_clock(wrong, 1, cfg)


def test_clock_and_error_checks_fail_closed():
    cfg = Setup(speed=20.0)
    a = run(cfg, [{}] * 8, full=True)
    b = run(replace(cfg, schur=False), [{}] * 8, full=True)
    assert compare(a, b, same=True)["ok"]
    a.series["fx"][-1, 2] += 26.0
    assert "force_n" in compare(a, b)["failures"]
    a.series["position"][4, 2] = math.nan
    with pytest.raises(ValueError, match="position"):
        compare(a, b)
    with pytest.raises(ValueError, match="clock"):
        check_clock(a.summary["end"], 9, cfg)
    b.summary["frames"] -= 1
    with pytest.raises(ValueError, match="incomplete"):
        compare(a, b, same=True)


@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("elastic", [False, True])
def test_power_and_momentum_with_steering_and_moving_road(scalar, elastic):
    cfg = Setup(speed=16.0, rpm=3900, scalar=scalar, road="lift", stations=9,
                elastic_clutch=elastic)
    car = build(cfg)
    initial = car.snapshot()
    car.step(gear=2, clutch=1, steer=0.52, throttle=0.47, frames=120)
    s = car.step(gear=2, clutch=0.7, steer=0.23, brake=0.4, frames=80)
    ledger = s["balance"]
    delta = math.fsum(s[k] - initial[k] for k in ("gravity", "kinetic"))
    assert delta == pytest.approx(math.fsum(ledger["work"].values()),
                                  abs=0.05)
    assert ledger["work"]["brake"] < -1000
    assert ledger["work"]["engine"] > 1000
    assert ledger["work"]["road"] > 0
    assert abs(ledger["work"]["rack"]) > 0.01
    if elastic:
        assert ledger["work"]["clutch"] == 0
        assert ledger["work"]["shaft_damping"] < 0
        assert ledger["work"]["shaft_elastic"] == pytest.approx(
            -s["powertrain"]["shaft_energy"])
    else:
        assert ledger["work"]["clutch"] < 0
        assert ledger["work"]["shaft_damping"] == 0
        assert ledger["work"]["shaft_elastic"] == 0
    for key in ("gearbox", "differential", "aerodynamic", "rolling"):
        assert ledger["work"][key] < 0
    assert ledger["momentum_error"] < 1e-7
    assert ledger["angular_error"] < 1e-4
    assert ledger["quaternion_error"] < 1e-14
    assert s["power_error"] < 1e-7


def test_spin_reduction_matches_explicit_with_camber_and_braking():
    cfg = Setup(speed=17, rpm=3600, stations=9, road="kerb")
    motions = ([dict(gear=3, clutch=1, throttle=0.5)] * 90
               + [dict(brake=0.24, steer=0.37)] * 155)
    explicit = run(cfg, motions)
    reduced = run(replace(cfg, scalar=True), motions)
    assert compare(reduced, explicit)["ok"]
    assert explicit.summary["end"]["balance"]["angular_error"] < 1e-4
    assert reduced.summary["end"]["balance"]["angular_error"] < 1e-4


def test_crest_separation_memory_and_landing():
    cfg, commands = scenario("crest")
    car = build(cfg)
    flying = set()
    for command in commands:
        s = car.step(**command)
        for i, tire in enumerate(s["tires"]):
            if not tire["active"]:
                flying.add(i)
                assert tire["force"] == tire["moment"] == [0.0] * 3
                assert s["slip_x"][i] == s["slip_y"][i] == 0
                assert s["omega"][i] > 80
    assert len(flying) == 4
    assert s["lifts"] == s["landings"] == [1] * 4
    assert min(s["fz"]) > 0


def test_parked_traction_balance_and_release():
    angle = 0.06
    car = build(Setup(slope=angle, scalar=True))
    before = car.snapshot()
    s = car.step(brake=0.7, frames=1100)
    assert abs(s["speed"]) < 1e-5
    assert abs(s["position"][0] - before["position"][0]) < 0.003
    down = s["mass"] * 9.81 * math.sin(angle)
    assert sum(t["force"][0] for t in s["tires"]) == pytest.approx(
        down, abs=0.05)
    assert max(map(abs, s["omega"])) < 1e-9
    assert car.step(frames=300)["speed"] < -0.1


@pytest.mark.parametrize("name", ["lock", "abs", "reverse"])
def test_braking_stops_both_directions_and_abs_is_optional(name):
    cfg, commands = scenario(name)
    t = run(replace(cfg, scalar=True), commands)
    assert abs(t.summary["end"]["speed"]) < 1e-4
    assert max(map(abs, t.summary["end"]["omega"])) < 1e-7
    assert t.summary["max_brake_injection_w"] < 1e-7
    assert t.summary["max_stage_caliper_power_w"] < 1e-7
    assert t.summary["end"]["max_lock_projection"] <= 1e-6
    assert t.summary["end"]["balance"]["work"]["brake"] < -1000
    if name == "lock":
        moving = t.series["speed"] > 5
        assert np.any(abs(t.series["omega"][moving]) < 1e-5)
        assert t.summary["abs_dumps"] == 0
    else:
        assert t.summary["abs_dumps"] > 0
        if name == "reverse":
            assert t.series["speed"].min() < -3
            assert np.max(t.series["omega"][400]) < -1


def test_zero_to_second_and_stop():
    cfg, commands = scenario("shift")
    t = run(replace(cfg, scalar=True), commands)
    assert t.series["speed"][850] > 8
    assert t.series["speed"][1520] > 12
    assert t.series["rpm"][1000] < t.series["rpm"][850]
    assert abs(t.series["speed"][-1]) < 1e-4
    assert not t.summary["health_failures"]


def test_analytic_locked_wheel_force_and_patch_power():
    spec = tire_spec(Setup(rolling=0))
    spec.update(radius=0.31, stiffness=1e5, curve=mb.MagicFormulaTire(
        fz0=1000, longitudinal={"mu": 1.0}, lateral={"mu": 1.0}))
    for sign in (-1, 1):
        s = probe(spec, velocity=(3 * sign, 0, 0), slip=(-sign, 0))
        assert s["fz"] == pytest.approx(1000)
        assert s["fx"] == pytest.approx(-1000 * sign)
        assert s["moment"][1] == pytest.approx(300 * sign)
        assert s["slip_power"] == pytest.approx(-3000)


@pytest.mark.parametrize("options", [
    dict(profile="unknown"), dict(bias=2), dict(road="unknown"),
    dict(polar=5), dict(transverse=5, polar=1.1), dict(wheel_mass=36),
    dict(stations=True), dict(substeps=1.5), dict(speed=math.nan),
    dict(rolling=-1), dict(length_y=0), dict(rack_gain=0),
    dict(low_speed_scale=0), dict(scalar=True, wheel_mass=36),
    dict(rpm=-1), dict(slope=0.5), dict(schur=2), dict(rolling=True),
])
def test_invalid_vehicle_options(options):
    with pytest.raises(ValueError):
        build(Setup(**options))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
