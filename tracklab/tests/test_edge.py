"""A tread crossing used to select different ABS branches at 1.332 s."""

from dataclasses import replace

import pytest

from tracklab import validation, vehicle


@pytest.mark.parametrize("stations", [1, 3, 9])
def test_station_side_is_independent_of_load(stations):
    spec = vehicle.tire_spec(vehicle.Setup(stations=stations))
    for y, mask in ((-1, 0), (1, (1 << stations) - 1)):
        for height in (0.30, 0.50):
            tire = vehicle.probe(spec, center=(0, y, height),
                                 road="split_step")
            assert tire["low_grip_mask"] == mask
    smooth = vehicle.probe(spec, center=(0, 1, 0.30), road="split")
    assert smooth["low_grip_mask"] == 0


def test_split_edge_preserves_control_schedule_and_abs_decision():
    setup, commands = validation.scenario("split_step")
    setup = replace(setup, scalar=True)
    results = []
    for n in (2, 3):
        cfg = replace(setup, substeps=n)
        trace = validation.run(cfg, commands[:600])
        result = trace.summary["end"]
        assert result["surface_splits"] > 0
        assert result["controls"] == 300
        validation.check_clock(result, 600, cfg)
        with pytest.raises(ValueError, match="refinement counter"):
            validation.check_clock(result, 600, replace(cfg, road="split"))
        wrong = dict(result, surface_splits=result["surface_splits"] - 1)
        with pytest.raises(ValueError, match="clock"):
            validation.check_clock(wrong, 600, cfg)
        results.append(trace)
    assert validation.compare(*results)["ok"]

    control = vehicle.build(replace(setup, resolve_edges=False))
    baseline = control.step(brake=1.0, frames=600)
    assert not baseline["surface_splits"]
    assert baseline["controls"] == result["controls"]


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
