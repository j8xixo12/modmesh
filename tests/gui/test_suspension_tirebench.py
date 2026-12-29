# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""The embedded steady tire bench with synthetic research-car tires."""

import math

import pytest

from solvcon import pilot, testing
from tracklab import tirerig, vehicle

if pilot.enable:
    from PySide6.QtWidgets import QApplication
    from solvcon.apps.suspension import _tirebench
else:
    pytest.skip('Pilot unavailable', allow_module_level=True)


@pytest.fixture
def bench():
    app = QApplication.instance() or QApplication([])
    calls = []

    def specs(front):
        calls.append(front)
        return {
            'Brush': vehicle.tire_spec(vehicle.Setup(), front=front),
            'MF': vehicle.tire_spec(vehicle.Setup(magic_formula=True),
                                    front=front),
            'Brush copy': vehicle.tire_spec(vehicle.Setup(), front=front),
        }

    widget = _tirebench.TireBench(specs)
    yield widget, calls
    widget.close()
    app.processEvents()


def test_sweeps_and_combined_slip_match_native_rig(bench):
    widget, calls = bench
    assert calls == [True]
    assert widget.fx_plot.labels() == ['Brush', 'MF', 'Brush copy']
    widget.angle.setValue(4)
    xs, fx = widget.fx_plot.data('Brush')
    _, fy = widget.fy_plot.data('Brush')
    index = 33
    point = tirerig._point(vehicle.tire_spec(vehicle.Setup()), kappa=xs[index],
                           angle=math.radians(4))
    assert fx[index] == pytest.approx(point['fx_n'])
    assert fy[index] == pytest.approx(point['fy_n'])
    widget.sweep.setCurrentIndex(1)
    widget.kappa.setValue(-0.1)
    xs, fx = widget.fx_plot.data('MF')
    _, fy = widget.fy_plot.data('MF')
    point = tirerig._point(
        vehicle.tire_spec(vehicle.Setup(magic_formula=True)),
        kappa=-0.1, angle=math.radians(xs[index]))
    assert fx[index] == pytest.approx(point['fx_n'])
    assert fy[index] == pytest.approx(point['fy_n'])
    widget.cursor.setValue(xs[index])
    assert widget.fx_plot.cursor == pytest.approx(xs[index])
    assert 'differences vs Brush' in widget.summary.text()
    assert 'Brush copy:' in widget.summary.text()


def test_reload_axle_and_inputs(bench):
    widget, calls = bench
    widget.axle.setCurrentIndex(1)
    widget.reload()
    assert calls == [True, False, False]
    widget.load.setValue(3000)
    widget.camber.setValue(3)
    widget.speed.setValue(20)
    widget.cursor.setValue(0.1)
    xs, fx = widget.fx_plot.data('Brush')
    index = 33
    point = tirerig._point(
        vehicle.tire_spec(vehicle.Setup(), front=False), kappa=xs[index],
        load=3000, camber=math.radians(3), speed=20)
    assert fx[index] == pytest.approx(point['fx_n'])
    widget.speed.setValue(0)
    assert widget.speed.value() > 2.5


def test_zero_slip_and_braking_readouts(bench):
    widget, _ = bench
    for label in widget.fx_plot.labels():
        assert (f'{label}: Fx 0 N (+0), Fy 0 N (+0)'
                in widget.summary.text())

    widget.cursor.setValue(-0.1)
    force = widget.fx_plot.marker('MF')
    change = force - widget.fx_plot.marker('Brush')
    assert force < 0 and change < 0
    assert f'MF: Fx {force:.0f} N ({change:+.0f})' in widget.summary.text()


@pytest.mark.parametrize('lateral', [False, True])
def test_off_grid_cursor_is_native_and_does_not_resweep(
        bench, monkeypatch, lateral):
    widget, _ = bench
    widget.axle.setCurrentIndex(1)
    widget.load.setValue(3000)
    widget.camber.setValue(3)
    widget.speed.setValue(20)
    widget.sweep.setCurrentIndex(int(lateral))
    widget.kappa.setValue(-0.073)
    widget.angle.setValue(4)
    calls = []
    native_point = tirerig._point

    def counted(*args, **kwargs):
        calls.append(kwargs)
        return native_point(*args, **kwargs)

    monkeypatch.setattr(tirerig, '_point', counted)
    x = 1.234 if lateral else 0.017
    widget.cursor.setValue(x)
    assert len(calls) == 3
    for label, setup in [('Brush', vehicle.Setup()),
                         ('MF', vehicle.Setup(magic_formula=True)),
                         ('Brush copy', vehicle.Setup())]:
        point = tirerig._point(
            vehicle.tire_spec(setup, front=False), load=3000, speed=20,
            camber=math.radians(3), kappa=-0.073 if lateral else x,
            angle=math.radians(x if lateral else 4))
        assert widget.fx_plot.marker(label) == pytest.approx(point['fx_n'])
        assert widget.fy_plot.marker(label) == pytest.approx(point['fy_n'])
        assert (f"{label}: Fx {point['fx_n']:.0f} N"
                in widget.summary.text())
    assert widget.fx_plot.cursor == x
    assert widget.fy_plot.cursor == x


@testing.requires_live_window
def test_layout_and_dynamic_specs(bench):
    widget, _ = bench
    widget.resize(1000, 540)
    widget.show()
    QApplication.processEvents()
    assert widget.size().width() <= 1000
    assert widget.size().height() <= 540
    widget._specs = lambda front: {
        'Only': vehicle.tire_spec(vehicle.Setup(), front=front)}
    widget.reload()
    assert widget.fx_plot.labels() == ['Only']
    assert widget.fy_plot.labels() == ['Only']


def test_errors_clear_stale_curves(bench):
    widget, _ = bench

    def fail(front):
        raise ValueError('synthetic failure')

    widget._specs = fail
    widget.reload()
    assert widget.fx_plot.labels() == []
    assert 'synthetic failure' in widget.summary.text()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
