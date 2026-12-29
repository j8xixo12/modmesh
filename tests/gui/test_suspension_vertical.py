# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""The embedded synthetic vertical experiment."""

import pytest

from solvcon import pilot, testing
from tracklab import vehicle

if pilot.enable:
    from PySide6.QtWidgets import QApplication, QScrollArea
    from solvcon.apps.suspension import _vertical
else:
    pytest.skip('Pilot unavailable', allow_module_level=True)


@pytest.fixture
def bench():
    app = QApplication.instance() or QApplication([])
    calls = []

    def specs(front):
        calls.append(front)
        return {'Synthetic': dict(radius=0.3, stiffness=200000, damping=500)}

    widget = _vertical.VerticalBench(specs)
    yield widget, calls
    widget.close()
    app.processEvents()


@testing.requires_live_window
def test_controls_reload_and_layout(bench):
    widget, calls = bench
    widget.resize(1000, 540)
    widget.show()
    QApplication.processEvents()
    assert widget.width() <= 1000 and widget.height() <= 540
    assert calls == [True]
    assert widget.force_plot.labels() == [
        '3 stations: raw sum', '3 stations: equivalent', 'Single point']
    _, equal = widget.force_plot.data('3 stations: equivalent')
    _, single = widget.force_plot.data('Single point')
    assert equal == pytest.approx(single)
    widget.case.setCurrentIndex(1)
    _, outer = widget.force_plot.data('3 stations: equivalent')
    assert max(outer) < max(equal)
    widget.bump_height.setValue(20)
    widget.speed.setValue(20)
    widget.step.setValue(1)
    assert max(widget.force_plot.data('Single point')[1]) > max(single)
    widget.axle.setCurrentIndex(1)
    widget.reload()
    assert calls == [True, False, False]
    assert 'synthetic rim radius' in widget.summary.text()


def test_error_clears_curves(bench):
    widget, _ = bench
    widget._specs = lambda front: {'bad': {}}
    widget.reload()
    assert widget.force_plot.labels() == []
    assert 'failed' in widget.summary.text()
    widget.bump_height.setValue(15)
    assert widget.force_plot.labels() == []
    widget._specs = lambda front: {}
    widget.reload()
    assert 'No tire specs' in widget.summary.text()


def test_mode2_inputs_and_radii(bench):
    widget, _ = bench
    assert widget.mode.currentIndex() == 0
    assert all(not control.isEnabled() for control in widget.mode2_inputs)
    assert widget.radius_plot.labels() == [
        '3 stations: loaded', '3 stations: effective rolling',
        'Single point: loaded', 'Single point: effective rolling']
    _, before = widget.force_plot.data('3 stations: equivalent')
    widget.mode.setCurrentIndex(1)
    assert all(control.isEnabled() for control in widget.mode2_inputs)
    assert widget.force_plot.labels() == []
    assert 'unknown inputs' in widget.summary.text()
    for control, value in zip(widget.mode2_inputs, ('2000', '0.1', '0.2',
                                                    '0.5')):
        control.setText(value)
    _, after = widget.force_plot.data('3 stations: equivalent')
    assert after != before
    assert widget.radius_plot.labels()
    widget.mode2_speed.setText('0')
    assert widget.force_plot.labels() == []
    assert widget.radius_plot.labels() == []
    widget.mode.setCurrentIndex(0)
    assert widget.force_plot.labels()


def test_hypothetical_rim_and_sparse_sampling(bench):
    widget, _ = bench
    assert widget.outer_radius_reduction.value() == 0
    assert widget.outer_radius_reduction.maximum() == pytest.approx(75)
    assert 'Rim contribution 0.0 N' in widget.summary.text()
    _, baseline = widget.force_plot.data('Single point')
    widget.bump_height.setValue(50)
    widget.outer_radius_reduction.setValue(75)
    assert 'Rim contribution 0.0 N' not in widget.summary.text()
    _, single = widget.force_plot.data('Single point')
    widget.outer_radius_reduction.setValue(0)
    assert widget.force_plot.data('Single point')[1] == single
    assert baseline != single
    widget.speed.setValue(100)
    widget.step.setValue(20)
    assert 'too coarse to resolve the bump' in widget.summary.text()
    widget.step.setValue(1)
    assert 'too coarse' not in widget.summary.text()


@testing.requires_live_window
@pytest.mark.parametrize('width,height', [(1030, 475), (1048, 490),
                                          (1354, 640)])
def test_compact_layout(bench, width, height):
    widget, _ = bench
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(widget)
    try:
        scroll.resize(width + 2, height + 2)
        scroll.show()
        QApplication.processEvents()
        assert scroll.viewport().width() == width
        assert scroll.viewport().height() == height
        assert scroll.horizontalScrollBar().maximum() == 0
        assert scroll.verticalScrollBar().maximum() == 0
        if height == 475:
            assert widget.control_scroll.verticalScrollBar().maximum() > 0
        for plot in (widget.force_plot, widget.radius_plot):
            rect = plot.rect()
            assert widget.rect().contains(
                rect.translated(plot.mapTo(widget, rect.topLeft())))
            assert plot.height() >= 120
        widget.mode.setCurrentIndex(1)
        for control in widget.mode2_inputs:
            assert control.width() >= 150
            widget.control_scroll.ensureWidgetVisible(control)
            QApplication.processEvents()
            viewport = widget.control_scroll.viewport()
            assert viewport.rect().contains(control.rect().translated(
                control.mapTo(viewport, control.rect().topLeft())))
    finally:
        scroll.takeWidget()
        scroll.close()


def test_tracklab_spec():
    app = QApplication.instance() or QApplication([])
    widget = _vertical.VerticalBench(lambda front: {
        'Research': vehicle.tire_spec(vehicle.Setup(), front=front)})
    assert widget.force_plot.labels()
    assert 'Research' in widget.summary.text()
    widget.close()
    app.processEvents()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
