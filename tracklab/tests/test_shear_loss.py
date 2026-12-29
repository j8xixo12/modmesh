"""Independent fixed-load checks of transient shear heat and wear."""

import math

import pytest

from tracklab.vehicle import Setup, probe, tire_spec


@pytest.fixture
def bench():
    spec = tire_spec(Setup(thermal=True, road_c=25, rolling=0, camber=0,
                           trail=0, length_x=0.2, length_y=0.4))
    height = spec["radius"] - 0.01
    load = spec["stiffness"] * 0.01
    grip = probe(spec, center=(0, 0, height))["grip_factor"]
    tire = spec["curve"]

    def peak(curve):
        return (curve["mu"] * load
                * (load / tire.fz0) ** (curve["load_exponent"] - 1))

    capacity = min(1.8 * load, peak(tire.longitudinal)) * grip
    cx = (tire.longitudinal["stiffness"] * tire.longitudinal["shape"]
          * peak(tire.longitudinal) * grip)
    cy = (tire.lateral["stiffness"] * tire.lateral["shape"]
          * peak(tire.lateral) * grip)
    return spec, height, load, capacity, cx, cy


def heat_and_wear(out, loss):
    tread, carcass, gas, wear = out["heat_rate"]
    assert 12000 * tread + 40000 * carcass + 1000 * gas == pytest.approx(
        loss, abs=1e-9)
    assert wear * 1e8 == pytest.approx(loss, abs=1e-9)


@pytest.mark.parametrize("direction", [-1, 1])
def test_lateral_closed_form_transient(bench, direction):
    spec, height, load, capacity, _, cy = bench
    spec = dict(spec, low_speed_damping=0)
    length = spec["length_y"] * spec["low_speed_scale"]
    speed = direction * 0.02
    transport = cy * abs(speed) / (3 * capacity)
    duration = 0.3
    steps = 400
    dt = duration / steps
    work = heat = 0.0

    for i in range(steps):
        t = (i + 0.5) * dt
        z = -speed / transport * (1 - math.exp(-transport * t / length))
        rate = -speed / length * math.exp(-transport * t / length)
        q = cy * abs(z) / (3 * capacity)
        assert q < 1
        force = cy * z * (1 - q + q * q / 3)
        elastic = length * force * rate
        loss = -force * speed - elastic
        out = probe(spec, center=(0, 0, height), velocity=(0, speed, 0),
                    slip=(0, z))
        assert out["fz"] == pytest.approx(load)
        assert out["capacity"] == pytest.approx(capacity)
        assert out["rate"][1] == pytest.approx(rate)
        assert out["fy"] == pytest.approx(force)
        assert out["elastic_power"] == pytest.approx(elastic, abs=1e-9)
        assert loss > 0
        heat_and_wear(out, loss)
        work += force * speed * dt
        heat += loss * dt

    z = abs(speed / transport * (1 - math.exp(-transport * duration / length)))
    limit = 3 * capacity / cy
    stored = length * cy * (z * z / 2 - z ** 3 / (3 * limit)
                            + z ** 4 / (12 * limit ** 2))
    assert heat == pytest.approx(-work - stored, abs=1e-5)
    assert stored > heat > 0


@pytest.mark.parametrize("damping", [0, 80000])
def test_combined_instantaneous_projected_loss(bench, damping):
    spec, height, load, capacity, cx, cy = bench
    spec = dict(spec, low_speed_damping=damping)
    sx, sy = 0.01, -0.02
    zx, zy = -0.001, 0.002
    scale = spec["low_speed_scale"]
    lx, ly = scale * spec["length_x"], scale * spec["length_y"]
    q = math.hypot(cx * zx, cy * zy) / (3 * capacity)
    assert q < 1
    gain = 1 - q + q * q / 3
    ex, ey = cx * zx * gain, cy * zy * gain
    transport = math.hypot(cx * sx, cy * sy) / (3 * capacity)
    rx, ry = (-sx - transport * zx) / lx, (-sy - transport * zy) / ly
    fx, fy = ex - damping * sx, ey - damping * sy
    magnitude = math.hypot(fx, fy)
    factor = min(1, capacity / magnitude)
    fx, fy = factor * fx, factor * fy
    elastic = ex * lx * rx + ey * ly * ry
    loss = max(0, -fx * sx - fy * sy - elastic)
    assert (magnitude > capacity) == (damping > 0)
    assert loss > 0
    out = probe(spec, center=(0, 0, height), velocity=(0, sy, 0),
                omega=-sx / height, slip=(zx, zy))
    assert out["fz"] == pytest.approx(load)
    assert out["rate"] == pytest.approx((rx, ry))
    assert (out["fx"], out["fy"]) == pytest.approx((fx, fy))
    assert out["elastic_power"] == pytest.approx(elastic)
    heat_and_wear(out, loss)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
