"""Thermal convergence checks use native synthetic trajectories."""

from dataclasses import replace

import numpy as np
import pytest

from tracklab import validation, vehicle


@pytest.fixture(scope="module")
def traces():
    setup = vehicle.Setup(speed=5, thermal=True, scalar=True, substeps=3)
    commands = [dict(brake=0.3)] * 4
    return (validation.run(setup, commands, full=True),
            validation.run(replace(setup, substeps=6), commands, full=True),
            validation.run(replace(setup, schur=False), commands, full=True))


def test_native_thermal_refinement_and_same_solver(traces):
    base, fine, dense = traces
    for trace in traces:
        for key in validation.THERMAL_LIMIT:
            assert trace.series[key].shape == (5, 4)
            assert np.isfinite(trace.series[key]).all()
    for other, same in ((fine, False), (dense, True)):
        result = validation.compare(base, other, same=same)
        assert result["ok"], result
        for key in validation.THERMAL_LIMIT:
            assert result["errors"][key] == pytest.approx(
                np.max(np.abs(base.series[key] - other.series[key])))
            limits = validation.THERMAL_SAME if same else (
                validation.THERMAL_LIMIT)
            assert result["limits"][key] == limits[key]


@pytest.mark.parametrize("key", list(validation.THERMAL_LIMIT))
def test_thermal_limit_failure_and_actual_maximum(traces, key):
    base, fine, _ = traces
    series = dict(base.series)
    series[key] = fine.series[key].copy()
    delta = 2 * validation.THERMAL_LIMIT[key]
    if key == "tire_wear":
        series[key][2, 1] = delta
    else:
        series[key][2, 1] += delta
    result = validation.compare(validation.Trace(series, base.summary), fine)
    assert key in result["failures"]
    assert result["errors"][key] >= validation.THERMAL_LIMIT[key]


def test_same_solver_thermal_limit(traces):
    base, _, dense = traces
    series = dict(base.series)
    series["grip_factor"] = dense.series["grip_factor"].copy()
    series["grip_factor"][1, 0] += 2 * validation.THERMAL_SAME["grip_factor"]
    result = validation.compare(validation.Trace(series, base.summary), dense,
                                same=True)
    assert "grip_factor" in result["failures"]
    assert result["errors"]["grip_factor"] == pytest.approx(2e-8)


@pytest.mark.parametrize("key,value", [
    ("tread_c", [1, 2]), ("gas_c", [float("nan")] * 4),
    ("tire_kpa", [-1] * 4), ("tire_wear", [1.1] * 4),
    ("grip_factor", [-1] * 4),
])
def test_invalid_snapshot_thermal(key, value):
    setup = vehicle.Setup(thermal=True)
    snapshot = vehicle.build(setup).snapshot()
    snapshot[key] = value
    with pytest.raises(ValueError, match=key):
        validation.check_contact(snapshot, setup)


def test_missing_unexpected_and_mismatched_thermal(traces):
    setup = vehicle.Setup(thermal=True)
    snapshot = vehicle.build(setup).snapshot()
    del snapshot["gas_c"]
    with pytest.raises(ValueError, match="thermal fields"):
        validation.check_contact(snapshot, setup)
    with pytest.raises(ValueError, match="thermal fields"):
        validation.check_contact(snapshot, replace(setup, thermal=False))
    base, fine, _ = traces
    series = dict(fine.series)
    del series["gas_c"]
    with pytest.raises(ValueError, match="thermal fields"):
        validation.compare(base, validation.Trace(series, fine.summary))
    series = {k: v for k, v in fine.series.items()
              if k not in validation.THERMAL_LIMIT}
    with pytest.raises(ValueError, match="thermal fields"):
        validation.compare(validation.Trace(series, fine.summary), base)
    series = dict(fine.series)
    series["gas_c"] = np.zeros((5, 3), dtype="float64")
    with pytest.raises(ValueError, match="gas_c"):
        validation.compare(base, validation.Trace(series, fine.summary))


@pytest.mark.parametrize("option", ["effective_radius", "rim"])
def test_surface_split_clock_options(option):
    setup = vehicle.Setup(**{option: True})
    snapshot = vehicle.build(setup).snapshot()
    snapshot = dict(snapshot, ticks=1, controls=1, surface_splits=1,
                    evaluations=15, systems=15, solves=15,
                    time=vehicle.PERIOD / setup.substeps)
    setup = replace(setup, substeps=1)
    snapshot["time"] = vehicle.PERIOD
    validation.check_clock(snapshot, 1, setup)
    with pytest.raises(ValueError, match="refinement counter"):
        validation.check_clock(snapshot, 1,
                               replace(setup, resolve_edges=False))


def test_nonthermal_contract():
    trace = validation.run(vehicle.Setup(), [{}, {}])
    assert not any(key in trace.series for key in validation.THERMAL_LIMIT)
    result = validation.compare(trace, trace)
    assert result["limits"] == validation.LIMIT
    assert not any(key in result["errors"] for key in validation.THERMAL_LIMIT)


def test_native_optional_surface_configuration():
    setup = vehicle.Setup(speed=5, thermal=True, effective_radius=True,
                          rim=True)
    trace = validation.run(setup, [dict(brake=0.3)] * 3)
    assert trace.series["tread_c"].shape == (4, 4)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
