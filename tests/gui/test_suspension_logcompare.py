# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Live-window tests for the embedded A/B comparison, with synthetic data."""

import numpy as np
import pytest

from solvcon import pilot, testing

if pilot.enable:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import (
        QApplication, QScrollArea, QTabWidget, QWidget,
    )

    from solvcon.apps.suspension import _simresult
    from solvcon.apps.suspension._logcompare import CompareView
else:
    pytest.skip("Pilot unavailable", allow_module_level=True)


def _result(n, *, modified=False, heat=True):
    t = np.arange(n, dtype='float64') * 0.003
    samples = {key: np.zeros(n, dtype='float64')
               for key in _simresult._SCALARS.values()}
    samples.update({key: np.zeros((n, 4), dtype='float64')
                    for key in _simresult._CORNERS.values()})
    samples.update(
        time_s=t, steer_rad=t / 4, throttle=np.full(n, 0.25, dtype='float64'),
        brake=np.minimum(t / 10, 1.0), clutch=np.ones(n, dtype='float64'),
        gear=np.full(n, 2, dtype='int64'), speed_m_s=10 + t + modified,
        engine_rpm=2000 + 100 * t,
        fz_n=np.full((n, 4), 2500.0, dtype='float64'),
        capacity_n=np.full((n, 4), 2000.0, dtype='float64'),
        fx_n=np.full((n, 4), 1000.0, dtype='float64'),
        position_m=np.column_stack(
            (100 + 10 * t, 200 + modified * (0.5 + np.sin(np.pi * t / t[-1])),
             0 * t)),
        rpy_rad=np.column_stack((0.10 + t / 10, 0.05 + t / 10, t / 4)),
        acceleration_m_s2=np.column_stack((2 + t, 3 + t, 0 * t)),
        angular_velocity_rad_s=np.zeros((n, 3), dtype='float64'),
        centers_m=np.zeros((n, 4, 3), dtype='float64'),
    )
    if heat:
        samples.update({key: np.zeros((n, 4), dtype='float64')
                        for key in _simresult._HEAT})
        samples['tread_c'][:] = [41, 42, 43, 44]
    return _simresult.convert(samples)


@pytest.fixture
def comparison_tab():
    app = QApplication.instance() or QApplication([])
    tabs = QTabWidget()
    tabs.addTab(QWidget(), "Log")
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    view = CompareView()
    scroll.setWidget(view)
    tabs.addTab(scroll, "Comparison")
    tabs.resize(1100, 620)
    tabs.show()
    tabs.setCurrentIndex(1)
    app.processEvents()
    yield tabs, view
    tabs.close()
    app.processEvents()


@testing.requires_live_window
def test_paths_inputs_and_shared_scrub(comparison_tab):
    tabs, view = comparison_tab
    a, b = _result(101), _result(101, modified=True)
    for result in (a, b):
        for key in ('steer', 'throttle', 'brake', 'clutch', 'gear'):
            result[key][0] = 0
        result['gear'][25] = 0
    gps = a['position'][:, :2] - a['position'][0, :2] + [0, -1]
    view.set_results(a, b, gps)
    QApplication.processEvents()
    scroll = tabs.currentWidget()
    assert not scroll.horizontalScrollBar().isVisible()
    assert not scroll.verticalScrollBar().isVisible()
    assert "0.500 m" in view.distance.text()
    assert "End 0.500 m  |  Max 1.500 m" in view.distance.text()
    assert view.inputs.text() == (
        "Pre-command launch snapshot (no inputs issued)")
    paths = view.path._paths
    radius = view.path._radius
    assert radius * (paths[1][0] - paths[0][0]) == pytest.approx([0, 0.5])
    assert radius * (paths[2][0] - paths[0][0]) == pytest.approx([0, -1])

    view.slider.setValue(25)
    assert view.index == view.path._index == 25
    assert all(panel.plot.cursor == a['time'][25] for panel in view.panels)
    assert "A and B inputs (preceding interval)" in view.inputs.text()
    assert "Throttle 25%" in view.inputs.text()
    assert "Clutch engagement 100%  |  Gear 0" in view.inputs.text()

    projection = view.path._projection(view.path._frame())
    point = projection.map(QPointF(*paths[2][50]))
    QTest.mouseClick(view.path, Qt.MouseButton.LeftButton, pos=point.toPoint())
    assert view.index == view.slider.value() == 50
    assert "A-B separation: 1.500 m" in view.distance.text()

    plot = view.panels[0].plot
    mouse = plot._mapper(plot._lineplot_rect())(
        a['time'][75], (plot.limits().ymin + plot.limits().ymax) / 2)
    QTest.mouseClick(plot, Qt.MouseButton.LeftButton, pos=mouse.toPoint())
    assert view.index == view.path._index == view.slider.value() == 75
    assert view.panels[1].plot.cursor == a['time'][75]

    view.set_index(999)
    inspected = []
    view.inspect_a.clicked.connect(lambda: inspected.append(("A", view.index)))
    view.inspect_b.clicked.connect(lambda: inspected.append(("B", view.index)))
    QTest.mouseClick(view.inspect_a, Qt.MouseButton.LeftButton)
    QTest.mouseClick(view.inspect_b, Qt.MouseButton.LeftButton)
    assert inspected == [("A", 100), ("B", 100)]


@testing.requires_live_window
def test_jump_to_first_largest_gap_or_absolute_change(comparison_tab):
    _, view = comparison_tab
    a, b = _result(101), _result(101)
    b['position'][[18, 87], 1] += 2
    b['position'][80, 2] += 3
    b['vehicle_speed'][47] -= 4
    b['vehicle_speed'][64] += 2
    gps = 1000 * a['position'][:, :2]
    log = np.zeros(101, dtype='float64')
    log[-1] = 1000
    view.set_results(a, b, gps, {'speed': log}, start_us=12345678)
    top, bottom = view.panels
    assert view.max_gap.isEnabled() and top.peak.isEnabled()
    assert not bottom.peak.isEnabled()
    assert 'CAN 12.345678 s' in view._time_label.text()
    view.play.click()
    view.max_gap.click()
    assert not view.play.isChecked()
    assert view.index == view.path._index == view.slider.value() == 18
    assert '0.054 s' in view.distance.text()
    assert top.plot.cursor == bottom.plot.cursor == 0.054
    top.peak.click()
    assert view.index == view.path._index == 47
    assert 'B-A -14.4' in top.readout.text()
    assert 'CAN 12.486678 s' in view._time_label.text()
    assert bottom.plot.cursor == pytest.approx(0.141)
    bottom.channel.setCurrentIndex(bottom.channel.findData('heave'))
    bottom.delta.setChecked(True)
    bottom.peak.click()
    assert view.index == 80
    assert bottom.plot.labels() == ['B-A']
    assert top.plot.cursor == 0.24
    buttons = (top.peak, bottom.peak, view.max_gap)
    view.clear()
    assert not any(w.isEnabled() for w in buttons)
    assert 'CAN' not in view._time_label.text()
    view.set_results(a, a)
    assert not any(w.isEnabled() for w in buttons)
    assert 'CAN' not in view._time_label.text()


@testing.requires_live_window
def test_body_motion_compares_absolute_peaks_and_aligned_samples(
        comparison_tab):
    _, view = comparison_tab
    a, b = _result(5), _result(5)
    a['roll'][:] = np.radians([0, -2, 0, 1, 0], dtype='float64')
    b['roll'][:] = np.radians([0, 0, 3, -1, 0], dtype='float64')
    a['pitch'][:] = np.radians([0, 0.5, 0, 0, 0], dtype='float64')
    b['pitch'][:] = np.radians([0, 0, 0, -1.25, 0], dtype='float64')
    view.set_results(a, b)
    assert 'Roll 2 / 3' in view.peaks.text()
    assert 'Pitch 0.5 / 1.25' in view.peaks.text()
    view.set_index(1)
    top, bottom = view.panels
    top.delta.setChecked(True)
    view.body_motion.click()
    assert view.index == 1
    for panel, key in zip(view.panels, ('roll', 'pitch')):
        assert panel.channel.currentData() == key
        assert panel.plot.labels() == ['A', 'B']
        for name, car in (('A', a), ('B', b)):
            values = panel.plot.data(name)[1]
            np.testing.assert_allclose(values, np.degrees(car[key]))
    top.peak.click()
    assert view.index == 2
    assert 'B-A +3' in top.readout.text()
    assert top.plot.cursor == bottom.plot.cursor
    view.clear()
    assert not view.peaks.text() and not view.body_motion.isEnabled()


@testing.requires_live_window
def test_channels_specific_force_and_delta(comparison_tab):
    _, view = comparison_tab
    a, b = _result(2), _result(2, modified=True)
    log = dict(speed=[40, 42], specific_x=[0.1, 0.2], specific_y=[0.3, 0.4],
               yaw_rate=[1, 2], rpm=[2010, 2020])
    view.set_results(a, b, measured=log)
    panel = view.panels[0]
    plot = panel.plot
    assert plot.labels() == ["Log", "A", "B"]
    assert plot.dashed("B")
    assert plot.data("Log")[1] == [40, 42]
    panel.delta.setChecked(True)
    assert plot.labels() == ["B-A"]
    assert plot.data("B-A")[1] == pytest.approx([3.6, 3.6])
    view.set_index(1)
    assert "B-A +3.6" in panel.readout.text()
    assert "Log 42" in panel.readout.text()

    panel.delta.setChecked(False)
    for key, expected in (
        ('specific_x', (a['ax'] - 9.81 * np.sin(a['pitch'])) / 9.80665),
        ('specific_y', (a['ay'] + 9.81 * np.sin(a['roll'])
                        * np.cos(a['pitch'])) / 9.80665),
    ):
        panel.channel.setCurrentIndex(panel.channel.findData(key))
        assert plot.data("A")[1] == pytest.approx(expected)
        assert plot.data("Log")[1] == log[key]
        assert plot.cursor == 0.003
    for key, value in (
        ('roll', np.degrees(a['roll'][1])),
        ('pitch', np.degrees(a['pitch'][1])),
        ('yaw', np.degrees(a['rpy'][1, 2])),
        ('load_fr', 2.5), ('fx_fl', 1), ('use_rl', 50), ('sy_rr', 0),
        ('tread_c_rr', 44),
    ):
        panel.channel.setCurrentIndex(panel.channel.findData(key))
        assert plot.labels() == ["A", "B"]
        assert plot.data("A")[1][1] == pytest.approx(value)

    view.set_results(a, _result(2, heat=False))
    assert view.index == 0
    assert panel.channel.findData('tread_c_rr') == -1
    assert plot.labels() == ["A", "B"]
    view.clear()
    view.set_index(1)
    assert plot.labels() == []
    assert plot.cursor is None
    assert view.path._paths == ()
    assert view.index == view.slider.value() == 0
    assert not view.play.isEnabled() and not view.inspect_a.isEnabled()


@testing.requires_live_window
def test_rerun_keeps_plot_choices_and_replaces_curves(comparison_tab):
    _, view = comparison_tab
    a, b = _result(7), _result(7, modified=True)
    view.set_results(a, b)
    top, bottom = view.panels
    for key in ('heave', 'yaw', 'specific_x', 'path_y'):
        assert 0 <= top.channel.findData(key) < top.channel.findData('load_fl')
    top.channel.setCurrentIndex(top.channel.findData('path_y'))
    bottom.channel.setCurrentIndex(bottom.channel.findData('tread_c_rr'))
    top.delta.setChecked(True)
    assert max(top.plot.data('B-A')[1]) > 1
    view.clear()
    assert not top.plot.labels() and not bottom.plot.labels()

    result = _result(3)
    view.set_results(result, result)
    assert top.channel.currentData() == 'path_y'
    assert top.plot.data('B-A')[1] == [0, 0, 0]
    assert bottom.channel.currentData() == 'tread_c_rr'
    assert bottom.plot.data('B')[1] == [44, 44, 44]


@testing.requires_live_window
@pytest.mark.parametrize('direction', [1, -1])
def test_body_yaw_unwraps_on_a_initial_branch(comparison_tab, direction):
    _, view = comparison_tab
    a, b = _result(7), _result(7, modified=True)
    a['rpy'][:, 2] = direction * np.radians(
        [179, -179, -90, 0, 90, 179, -179], dtype='float64')
    b['rpy'][:, 2] = direction * np.radians(
        [-179, -177, -88, 2, 92, -179, -177], dtype='float64')
    raw_a, raw_b = a['rpy'].copy(), b['rpy'].copy()
    view.set_results(a, b)

    panel = view.panels[0]
    panel.channel.setCurrentIndex(panel.channel.findData('yaw'))
    assert panel.channel.currentText() == "Body: unwrapped yaw [deg]"
    expected_a = direction * np.array(
        [179, 181, 270, 360, 450, 539, 541], dtype='float64')
    assert panel.plot.data("A")[1] == pytest.approx(expected_a)
    assert panel.plot.data("B")[1] == pytest.approx(expected_a + 2 * direction)
    panel.delta.setChecked(True)
    assert panel.plot.data("B-A")[1] == pytest.approx([2 * direction] * 7)
    np.testing.assert_array_equal(a['rpy'], raw_a)
    np.testing.assert_array_equal(b['rpy'], raw_b)


@testing.requires_live_window
def test_small_separation_labels_use_millimetres(comparison_tab):
    _, view = comparison_tab
    a, b = _result(4), _result(4)
    a['position'][:, 1] = 0
    b['position'][:, 1] = [0, 0.00025, 0.009, 0.000005]
    view.set_results(a, b)

    assert "A-B separation: 0.000 m" in view.distance.text()
    assert "End 0.005 mm  |  Max 9 mm" in view.distance.text()
    view.set_index(1)
    assert "A-B separation: 0.25 mm" in view.distance.text()
    view.set_index(3)
    assert "A-B separation: 0.005 mm" in view.distance.text()

    b['position'][3, 1] = 0.01
    view.set_results(a, b)
    assert "End 0.010 m  |  Max 0.010 m" in view.distance.text()


@testing.requires_live_window
def test_wheel_speed_stats(comparison_tab):
    _, view = comparison_tab
    a, b = _result(2), _result(2, modified=True)
    log = dict(omega_fl=[90, 91], wheel_speed_fr=[92, 93])
    for key, speed in (('wheel_mean', 36), ('wheel_min', 34),
                       ('wheel_max', 38)):
        a[key] = np.array([speed, speed + 1], dtype='float64')
        b[key] = np.array([speed + 2, speed + 4], dtype='float64')
        log[key] = [speed - 1, speed]
    view.set_results(a, b, measured=log)
    panel, other = view.panels
    assert panel.channel.currentData() == 'speed'
    assert other.channel.currentData() == 'yaw_rate'

    view.slider.setValue(1)
    for key in ('wheel_mean', 'wheel_min', 'wheel_max'):
        panel.channel.setCurrentIndex(panel.channel.findData(key))
        assert "nominal rolling radius" in panel.channel.currentText()
        assert "[km/h]" in panel.channel.currentText()
        assert panel.plot.labels() == ["Log", "A", "B"]
        for label, expected in (("A", a), ("B", b), ("Log", log)):
            np.testing.assert_array_equal(panel.plot.data(label)[1],
                                          expected[key])
        assert panel.plot.cursor == other.plot.cursor == a['time'][1]
        assert f"Log {log[key][1]}" in panel.readout.text()
        panel.delta.setChecked(True)
        assert panel.plot.labels() == ["B-A"]
        assert panel.plot.data("B-A")[1] == [2, 3]
        assert "B-A +3" in panel.readout.text()
        panel.delta.setChecked(False)

    panel.channel.setCurrentIndex(panel.channel.findData('omega_fl'))
    assert panel.plot.labels() == ["A", "B"]
    assert panel.channel.findData('wheel_speed_fr') == -1
    view.set_results(a, {k: v for k, v in b.items() if k != 'wheel_max'})
    assert panel.channel.findData('wheel_max') == -1
    panel.channel.setCurrentIndex(panel.channel.findData('wheel_mean'))
    assert panel.plot.labels() == ["A", "B"]
    np.testing.assert_array_equal(a['wheel_max'], [38, 39])
    np.testing.assert_array_equal(b['wheel_max'], [40, 42])


@testing.requires_live_window
def test_chassis_position_channels(comparison_tab):
    _, view = comparison_tab
    a, b = _result(2), _result(2, modified=True)
    a['position'][:, :2] = [[100, 200], [103, 204]]
    b['position'][:, :2] = [[102, 197], [107, 205]]
    gps = np.array([[0, -1], [2, 4]], dtype='float64')
    view.set_results(a, b, gps, measured=dict(path_x=[9, 9], path_y=[9, 9]))
    view.set_index(1)
    assert len(view.path._paths) == 3
    panel = view.panels[0]
    for key, one, two, delta in (
        ('path_x', [0, 3], [2, 7], [2, 4]),
        ('path_y', [0, 4], [-3, 5], [-3, 1]),
    ):
        panel.channel.setCurrentIndex(panel.channel.findData(key))
        assert panel.plot.labels() == ["A", "B"]
        assert panel.plot.data("A")[1] == one
        assert panel.plot.data("B")[1] == two
        assert panel.plot.cursor == a['time'][1]
        assert panel.readout.text().endswith("[m]")
        panel.delta.setChecked(True)
        assert panel.plot.labels() == ["B-A"]
        assert panel.plot.data("B-A")[1] == delta
        panel.delta.setChecked(False)

    np.testing.assert_array_equal(a['position'][0, :2], [100, 200])
    np.testing.assert_array_equal(b['position'][0, :2], [102, 197])


@testing.requires_live_window
def test_heave_preserves_pre_roll_difference_and_plan_distance(comparison_tab):
    _, view = comparison_tab
    a, b = _result(3), _result(3)
    a['position'][:, 2] = [0.300, 0.303, 0.299]
    b['position'][:, 2] = [0.302, 0.301, 0.298]
    view.set_results(a, b)
    panel = view.panels[0]
    panel.channel.setCurrentIndex(panel.channel.findData('heave'))
    assert "from A start [mm]" in panel.channel.currentText()
    assert panel.plot.data("A")[1] == pytest.approx([0, 3, -1])
    assert panel.plot.data("B")[1] == pytest.approx([2, 1, -2])
    panel.delta.setChecked(True)
    assert panel.plot.data("B-A")[1] == pytest.approx([2, -2, -1])
    assert "Max 0.000 m" in view.distance.text()


@testing.requires_live_window
def test_playback_stops_on_tab_switch_and_at_end(comparison_tab):
    tabs, view = comparison_tab
    result = _result(401)
    view.set_results(result, result)
    QTest.mouseClick(view.play, Qt.MouseButton.LeftButton)
    for _ in range(15):
        if view.index > 0:
            break
        QTest.qWait(16)
    assert 0 < view.index < 400
    assert view.play.isChecked()
    tabs.setCurrentIndex(0)
    index = view.index
    QTest.qWait(40)
    assert view.index == index
    assert not view.play.isChecked()
    tabs.setCurrentIndex(1)
    view.set_index(399)
    QTest.mouseClick(view.play, Qt.MouseButton.LeftButton)
    for _ in range(15):
        if not view.play.isChecked():
            break
        QTest.qWait(16)
    assert not view.play.isChecked()
    assert view.index == view.slider.value() == 400


@testing.requires_live_window
def test_full_minute_can_seek_to_last_sample(comparison_tab):
    _, view = comparison_tab
    a = _result(20001, heat=False)
    b = _result(20001, modified=True, heat=False)
    view.set_results(a, b)
    view.set_index(20000)
    QApplication.processEvents()
    assert view.index == view.slider.maximum() == 20000
    assert view.path._index == 20000
    assert all(panel.plot.cursor == 60.0 for panel in view.panels)
    view.max_gap.click()
    assert view.index == 10000
    assert all(panel.plot.cursor == 30.0 for panel in view.panels)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
