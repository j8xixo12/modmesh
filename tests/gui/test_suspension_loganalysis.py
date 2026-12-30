# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Synthetic replay tests for the suspension analysis panels."""

from typing import Any

import numpy as np
import pytest

from solvcon import pilot, testing

if pilot.enable:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from solvcon.apps.suspension import _logab, _simresult
    from solvcon.apps.suspension._channels import GRAVITY
    from solvcon.apps.suspension._corner import corner_phases, yaw_response
    from solvcon.apps.suspension._loganalysis import AnalysisPanel, GGPanel
else:
    pytest.skip("Pilot unavailable", allow_module_level=True)


def _result() -> dict[str, Any]:
    time = 0.003 * np.arange(1201, dtype='float64')
    n = len(time)
    raw: dict[str, np.ndarray] = {
        key: np.zeros(n, dtype='float64')
        for key in _simresult._SCALARS.values()
    }
    raw.update({key: np.zeros((n, 4), dtype='float64')
                for key in _simresult._CORNERS.values()})
    steer = 0.4 * ((time >= 0.60) & (time < 1.8))
    steer -= 0.4 * ((time >= 2.10) & (time < 3.3))
    yaw = 0.32 * ((time >= 0.75) & (time < 1.8))
    yaw -= 0.32 * ((time >= 2.25) & (time < 3.3))
    zero = np.zeros(n, dtype='float64')
    lateral = 3 * np.sin(4 * time) * np.sign(steer)
    raw.update(time_s=time, steer_rad=steer, yaw_rate_rad_s=yaw,
               brake=0.5 * ((time >= 0.35) & (time < 0.8)),
               throttle=0.4 * ((time >= 1.3) & (time < 2)),
               position_m=np.column_stack((2 * time, zero, zero)),
               rpy_rad=np.zeros((n, 3), dtype='float64'),
               angular_velocity_rad_s=np.zeros((n, 3), dtype='float64'),
               acceleration_m_s2=np.column_stack((time, lateral, zero)),
               centers_m=np.zeros((n, 4, 3), dtype='float64'),
               fz_n=np.full((n, 4), 2000, dtype='float64'),
               capacity_n=np.full((n, 4), 1800, dtype='float64'))
    return _logab._result(raw)


def _cell(panel, row, column):
    item = panel.stats.item(row, column)
    assert item is not None
    return item.text()


def test_corner_overlap_and_response_validity():
    a = _result()
    phases = corner_phases(a)
    turn, counterturn = [p for p in phases if p.name == "Turn-in"]
    trail, = [p for p in phases if p.name == "Trail braking"]
    assert trail.first == turn.first < trail.last
    assert any(p.name == "Re-acceleration" for p in phases)
    time, steer, yaw = a['time'], a['steer'], a['yaw_rate']
    result = yaw_response(time, steer, yaw, turn.first, 550)
    assert result['delay'] == pytest.approx(0.15, abs=0.045)
    assert result['delay'] <= result['rise'] <= result['settling'] + 0.005
    assert result['overshoot'] == pytest.approx(0)
    negative = yaw_response(time, steer, yaw, counterturn.first, 1050)
    assert negative['delay'] == pytest.approx(result['delay'], abs=0.003)
    ramp = np.maximum(0, time - 0.75)
    assert set(yaw_response(time, steer, ramp, turn.first, 550)) == {'delay'}
    peak = yaw + 0.16 * ((time >= 0.9) & (time < 1.05))
    metrics = yaw_response(time, steer, peak, turn.first, 550)
    assert metrics['overshoot'] == pytest.approx(50)
    assert time[turn.first] + metrics['settling'] >= 1.05
    assert not yaw_response(time, steer, yaw, 0, 550)


@testing.requires_live_window
def test_statistics_pool_edits_and_seek_at_full_sample_rate():
    app = QApplication.instance() or QApplication([])
    panel = AnalysisPanel()
    a, b = _result(), _result()
    a['vehicle_speed'][:] = 2
    b['vehicle_speed'][:] = 2
    b['vehicle_speed'][[141, 555]] = [5, 1]
    measured = {'speed': np.full(len(a['time']), 20, dtype='float64')}
    panel.set_results(a, b, measured, 12_000_000)
    panel.show()
    app.processEvents()
    panel.channel.setCurrentIndex(panel.channel.findData('speed'))
    expected_delta = np.sqrt((10.8**2 + 3.6**2) / len(a['time']))
    assert float(_cell(panel, 3, 2)) == pytest.approx(
        expected_delta, rel=1e-3)
    rms_change = 3.6 * (np.sqrt(4 + 18 / len(a['time'])) - 2)
    assert f"RMS(B) - RMS(A): {rms_change:.4g}" in panel.summary.text()
    assert "Max |B-A|: 10.8 km/h at 0.423 s" in panel.summary.text()
    assert "(0.846, 0.000) m from start" in panel.summary.text()
    requested = []
    panel.seek.connect(requested.append)
    panel.peak.click()
    assert requested == [141]
    panel.set_index(555)
    assert "CAN 13.665000 s" in panel.current.text()
    assert "Log 20" in panel.current.text()

    panel.interval.setCurrentText("Turn-in: all intervals")
    pooled = panel._mask.sum()
    panel.interval.setCurrentText("Turn-in 1")
    detected = panel.start.value()
    panel.start.setValue(detected + 0.03)
    panel.apply.click()
    assert "Detected, then edits" in panel.interval.toolTip()
    panel.interval.setCurrentText("Turn-in: all intervals")
    assert panel._mask.sum() == pooled - 10
    panel.interval.setCurrentText("Turn-in 1")
    panel.reset.click()
    assert panel.start.value() == detected
    panel.interval.setCurrentText("Turn-in: all intervals")
    assert panel._mask.sum() == pooled
    panel.clear()
    assert not panel.peak.isEnabled()
    assert panel.stats.item(3, 2) is None
    panel.close()


@testing.requires_live_window
def test_near_lift_masks_utilization_and_straight_transfer():
    app = QApplication.instance() or QApplication([])
    panel = AnalysisPanel()
    a = _result()
    a['loads'][:, 3] = 10
    a['utilization'][:, 3] = 0.99
    panel.set_results(a, a, None, None)
    panel.resize(650, 650)
    panel.show()
    app.processEvents()
    panel.channel.setCurrentIndex(panel.channel.findData('use_rr'))
    assert _cell(panel, 1, 0) == "--"
    panel.channel.setCurrentIndex(panel.channel.findData('near_lift_rr'))
    assert _cell(panel, 2, 0) == "100"
    panel.interval.setCurrentText("Custom interval")
    panel.end.setValue(0.12)
    panel.apply.click()
    panel.channel.setCurrentIndex(panel.channel.findData('front_share'))
    assert _cell(panel, 2, 0) == "--"
    a['yaw_rate'][:] = 0
    b = _result()
    b['yaw_rate'][0] = 1
    panel.set_results(a, b, None, None)
    assert "Max |B-A|:" in panel.summary.text()
    assert "Change:" not in panel.summary.text()
    panel.close()


@testing.requires_live_window
def test_gg_gravity_overlay_point_and_box_selection():
    app = QApplication.instance() or QApplication([])
    panel = GGPanel()
    a, b = _result(), _result()
    index = 444
    a['roll'][:] = 0.2
    a['pitch'][:] = 0.1
    missing = np.full(len(a['time']), np.nan, dtype='float64')
    x, y = missing.copy(), missing.copy()
    x[index], y[index] = 0.8, 1.2
    panel.set_results(a, b, {'specific_x': x, 'specific_y': y}, 1_000_000)
    panel.resize(600, 500)
    panel.show()
    app.processEvents()
    assert "Log</b> 1.2 / 0.8 / 1.44" in panel.summary.text()
    panel.set_index(index)
    lat = (a['ay'][index] + 9.81 * np.sin(0.2) * np.cos(0.1)) / GRAVITY
    lon = (a['ax'][index] - 9.81 * np.sin(0.1)) / GRAVITY
    assert f"A {lat:+.3g}, {lon:+.3g}" in panel.current.text()
    assert "CAN 2.332000 s" in panel.current.text()
    assert "Log +1.2, +0.8" in panel.current.text()

    scatter = panel._scatter
    location = np.array([1.2, 0.8], dtype='float64')
    point = QPointF(*scatter._screen(location)).toPoint()
    requested = []
    panel.seek.connect(requested.append)
    button = Qt.MouseButton.LeftButton
    QTest.mouseClick(scatter, button, pos=point)
    assert requested == [index]
    offset = QPointF(5, 5).toPoint()
    QTest.mousePress(scatter, button, pos=point - offset)
    QTest.mouseMove(scatter, pos=point + offset)
    QTest.mouseRelease(scatter, button, pos=point + offset)
    assert requested == [index, index]
    assert "1 selected" in panel.selection.text()
    panel._phase.click()
    app.processEvents()
    assert scatter.phase_colors
    panel.clear()
    assert not panel.current.text() and not panel.selection.text()
    panel.close()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
