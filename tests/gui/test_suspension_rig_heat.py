# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Thermal states in the embedded steady tire rig."""

import math

import pytest

from solvcon import pilot, testing
from tracklab import tirerig, vehicle

if pilot.enable:
    from PySide6.QtWidgets import QApplication, QScrollArea
    from solvcon.apps.suspension import _tirebench
else:
    pytest.skip('Pilot unavailable', allow_module_level=True)


def specs(front, thermal=True):
    setup = vehicle.Setup(thermal=thermal, tire_c=40, ambient_c=20,
                          cold_kpa=180)
    return {name: vehicle.tire_spec(setup.with_law(law), front=front)
            for name, law in (('Brush', 'brush'), ('MF', 'mf'),
                              ('Dry', 'dry'), ('Alternate', 'alternate'))}


@pytest.mark.parametrize('rim,thermal,load', [
    (False, True, 3000), (True, False, 18000), (True, True, 18000),
])
def test_target_load_with_camber(rim, thermal, load):
    spec = vehicle.tire_spec(vehicle.Setup(rim=rim, thermal=thermal))
    if thermal:
        spec['heat_state'] = (90, 110, 100, 0.4)
    point = tirerig._point(spec, load=load, camber=math.radians(8), kappa=0.1)
    assert point['fz_n'] == pytest.approx(load, abs=1e-7)


def test_off_grid_cursor_tracks_manual_heat_and_reset():
    app = QApplication.instance() or QApplication([])
    widget = _tirebench.TireBench(specs)
    try:
        widget.cursor.setValue(0.017)
        widget.heat_manual.setChecked(True)
        widget.heat_values[0].setValue(90)
        widget.heat_values[2].setValue(100)
        spec = specs(True)['Brush']
        spec['heat_state'] = (90, 40, 100, 0)
        point = tirerig._point(spec, kappa=0.017)
        assert widget.fx_plot.marker('Brush') == pytest.approx(point['fx_n'])
        assert widget.fy_plot.marker('Brush') == pytest.approx(point['fy_n'])
        assert f"Brush: Fx {point['fx_n']:.0f} N" in widget.summary.text()
        widget.heat_reset.click()
        point = tirerig._point(specs(True)['Brush'], kappa=0.017)
        assert widget.fx_plot.marker('Brush') == pytest.approx(point['fx_n'])
        assert widget.fy_plot.marker('Brush') == pytest.approx(point['fy_n'])
        assert f"Brush: Fx {point['fx_n']:.0f} N" in widget.summary.text()
    finally:
        widget.close()
        app.processEvents()


@testing.requires_live_window
def test_heat_controls_and_reload():
    app = QApplication.instance() or QApplication([])
    widget = _tirebench.TireBench(specs)
    try:
        widget.resize(1000, 540)
        widget.show()
        app.processEvents()
        assert widget.width() <= 1000
        assert widget.height() <= 540
        assert widget.heat_box.isVisible()
        assert [v.value() for v in widget.heat_values] == [40, 40, 40, 0]
        assert not widget.heat_values[0].isEnabled()
        assert 'kPa gauge' in widget.summary.text()
        expected = tirerig._point(specs(True)['Brush'])
        assert widget._heat_readings['Brush'] == pytest.approx(
            (expected['tire_kpa'], expected['grip_factor']))
        before = widget.fx_plot.data('Brush')[1].copy()
        widget.heat_manual.setChecked(True)
        widget.heat_values[0].setValue(90)
        widget.heat_values[2].setValue(100)
        xs, fx = widget.fx_plot.data('Brush')
        assert fx[33] != pytest.approx(before[33])
        spec = specs(True)['Brush']
        spec['heat_state'] = (90, 40, 100, 0)
        point = tirerig._point(spec, kappa=xs[33])
        assert fx[33] == pytest.approx(point['fx_n'])
        assert widget._heat_readings['Brush'] == pytest.approx(
            (point['tire_kpa'], point['grip_factor']))
        widget.heat_rig.setCurrentText('MF')
        assert not widget.heat_manual.isChecked()
        widget.heat_rig.setCurrentText('Brush')
        assert widget.heat_values[0].value() == 90
        widget.heat_reset.click()
        assert widget.heat_values[0].value() == 40
        assert widget.fx_plot.data('Brush')[1] == pytest.approx(before)
        widget._specs = lambda front: specs(front, thermal=False)
        widget.reload()
        assert widget.heat_box.isHidden()
        assert widget._form.labelForField(widget.heat_box).isHidden()
        assert 'kPa gauge' not in widget.summary.text()
        widget._specs = specs
        widget.reload()
        assert not widget.heat_box.isHidden()
        assert not widget.heat_values[0].isEnabled()
        widget._specs = lambda front: (_ for _ in ()).throw(
            ValueError('unavailable'))
        widget.reload()
        assert widget.heat_box.isHidden()
        assert 'unavailable' in widget.summary.text()
        assert 'kPa gauge' not in widget.summary.text()
    finally:
        widget.close()
        app.processEvents()


@testing.requires_live_window
@pytest.mark.parametrize('width,height', [(1030, 475), (1048, 490),
                                          (1354, 640)])
def test_compact_heat_layout(width, height):
    app = QApplication.instance() or QApplication([])
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    widget = _tirebench.TireBench(specs)
    scroll.setWidget(widget)
    try:
        scroll.resize(width + 2, height + 2)
        scroll.show()
        app.processEvents()
        assert scroll.viewport().size().width() == width
        assert scroll.viewport().size().height() == height
        assert scroll.horizontalScrollBar().maximum() == 0
        assert scroll.verticalScrollBar().maximum() == 0
        if height == 475:
            assert widget.control_scroll.verticalScrollBar().maximum() > 0
        for plot in (widget.fx_plot, widget.fy_plot):
            rect = plot.rect()
            assert widget.rect().contains(
                rect.translated(plot.mapTo(widget, rect.topLeft())))
            assert plot.height() >= 120
        widget.heat_manual.setChecked(True)
        for spin in widget.heat_values[:3]:
            spin.setValue(-100)
        for spin in widget.heat_values:
            widget.control_scroll.ensureWidgetVisible(spin)
            app.processEvents()
            viewport = widget.control_scroll.viewport()
            assert viewport.rect().contains(spin.rect().translated(
                spin.mapTo(viewport, spin.rect().topLeft())))
            edit = spin.lineEdit()
            assert edit.width() >= edit.fontMetrics().horizontalAdvance(
                edit.text())
    finally:
        scroll.close()
        app.processEvents()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
