"""Fixed-load, flat-road longitudinal brush passivity near rest only."""

import math

import pytest

from tracklab.vehicle import Setup, probe, tire_spec


@pytest.fixture(scope="module")
def bench():
    spec = tire_spec(Setup(rolling=0, camber=0))
    height = spec["radius"] - 0.01
    load = spec["stiffness"] * 0.01
    tire = spec["curve"]
    curve = tire.longitudinal
    peak = curve["mu"] * load * (load / tire.fz0) ** (
        curve["load_exponent"] - 1)
    capacity = load * min(1.8, peak / load)
    stiffness = curve["stiffness"] * curve["shape"] * peak
    length = spec["length_x"] * spec["low_speed_scale"]
    return spec, height, load, capacity, stiffness, length


def spring(z, capacity, stiffness):
    q = stiffness * abs(z) / (3 * capacity)
    if q >= 1:
        return math.copysign(capacity, z)
    return stiffness * z * (1 - q + q * q / 3)


def energy(z, capacity, stiffness, length):
    a = abs(z)
    limit = 3 * capacity / stiffness
    b = min(a, limit)
    integral = stiffness * (b * b / 2 - b ** 3 / (3 * limit)
                            + b ** 4 / (12 * limit ** 2))
    return length * (integral + capacity * (a - b))


def sample(bench, vx, spin, z):
    spec, height, load, capacity, stiffness, length = bench
    out = probe(spec, center=(0, 0, height), velocity=(vx, 0, 0),
                omega=spin, slip=(z, 0))
    sx = vx - height * spin
    q = stiffness * abs(z) / (3 * capacity)
    transport = max(abs(vx), stiffness * abs(sx) / (3 * capacity))
    unload = max(0, 1 - 1 / q) / 0.01 if q else 0
    rate = (-sx - transport * z) / length - unload * z
    f0 = spring(z, capacity, stiffness)
    raw = f0 - spec["low_speed_damping"] * sx
    force = max(-capacity, min(capacity, raw))
    assert out["fz"] == pytest.approx(load)
    assert out["capacity"] == pytest.approx(capacity)
    assert out["sx"] == pytest.approx(sx, abs=1e-12)
    assert out["rate"][0] == pytest.approx(rate, abs=1e-10)
    assert out["fx"] == pytest.approx(force, abs=1e-9)
    assert out["slip_power"] == pytest.approx(force * sx, abs=1e-9)
    assert out["slip_power"] + length * f0 * rate <= 1e-8
    return out, abs(raw) > capacity


@pytest.mark.parametrize("vx,spin,z", [
    (-0.5, 0, 0), (-0.2, 0, -0.02), (0.4, 1, 0.01),
    (0.3, 0, -0.03), (0, 0, 1), (0, 0, -1),
    (0.05, 80, 0.02), (-0.05, -80, -0.02),
    (0, 0, 0), (0.1, 0, 0), (0, 0, 0.02),
])
def test_instantaneous_balance(bench, vx, spin, z):
    sample(bench, vx, spin, z)


def test_damping_cap_is_exercised(bench):
    out, capped = sample(bench, 0.05, 80, 0.02)
    assert capped
    assert abs(out["fx"]) == pytest.approx(out["capacity"])


@pytest.mark.parametrize("vx,spin", [(0.3, 20), (-0.3, -20), (0.1, 80)])
def test_sliding_then_return_to_rest(bench, vx, spin):
    _, height, _, capacity, stiffness, length = bench
    dt = 0.0001
    z = 0.0
    work = 0.0
    error = 0.0
    # U' is Lipschitz with constant length * stiffness.
    for step in range(5000):
        omega = spin if step < 1000 else vx / height
        out, _ = sample(bench, vx, omega, z)
        work += out["slip_power"] * dt
        dz = out["rate"][0] * dt
        error += 0.5 * length * stiffness * dz * dz
        z += dz
        stored = energy(z, capacity, stiffness, length)
        assert work + stored <= error + 1e-8
        if step == 999:
            sliding_z = abs(z)
    assert sliding_z > 0.01
    assert abs(z) <= sliding_z * math.exp(-abs(vx) * 0.4 / length)
    assert work <= error + 1e-8


def _heated(bench, damping):
    spec, height, load, capacity, stiffness, length = bench
    spec = dict(spec, thermal=True, road_c=25.0, low_speed_damping=damping)
    grip = probe(spec, center=(0, 0, height))["grip_factor"]
    return spec, height, load, capacity * grip, stiffness * grip, length


@pytest.mark.parametrize("vx,spin,z,damping", [
    (0.01, 0, -0.001, 0), (0.01, 0, 0.001, 0), (0, 0, 0.001, 0),
    (0.3, 0, -0.03, 8000), (0.05, 80, 0.02, 8000), (0, 0, -1, 8000),
])
def test_heat_excludes_recoverable_work(bench, vx, spin, z, damping):
    hot = _heated(bench, damping)
    out, _ = sample(hot, vx, spin, z)
    _, _, _, capacity, stiffness, length = hot
    stored = length * spring(z, capacity, stiffness) * out["rate"][0]
    loss = -out["slip_power"] - stored
    tread, carcass, gas, wear = out["heat_rate"]
    assert out["elastic_power"] == pytest.approx(stored)
    assert loss >= -1e-9
    assert 12000 * tread + 40000 * carcass + 1000 * gas == pytest.approx(loss)
    assert wear * 1e8 == pytest.approx(loss)


def test_loading_and_unloading_heat_balance(bench):
    spec, height, _, capacity, stiffness, length = _heated(bench, 0.0)

    def derivative(z, speed):
        out = probe(spec, center=(0, 0, height), velocity=(speed, 0, 0),
                    slip=(z, 0))
        tread, carcass, gas, wear = out["heat_rate"]
        heat = 12000 * tread + 40000 * carcass + 1000 * gas
        return out["rate"][0], out["slip_power"], heat, 1e8 * wear

    # Hold load and thermal properties fixed to isolate the bristle work.
    z = work = heat = wear = 0.0
    steps = 400
    dt = 0.01 / steps
    for speed in (0.01, -0.01):
        for _ in range(steps):
            rate = derivative(z, speed)[0]
            dz, power, loss, abrasion = derivative(z + dt * rate / 2, speed)
            z += dt * dz
            work += dt * power
            heat += dt * loss
            wear += dt * abrasion
        stored = energy(z, capacity, stiffness, length)
        assert heat == pytest.approx(-work - stored, abs=1e-8)
        assert wear == pytest.approx(heat)
    assert 0 < heat < 0.001


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
