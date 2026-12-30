# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Exercise the suspension app's CSV-to-comparison path in the MDI child."""

import sys
import time

import numpy as np
import pytest

from solvcon import pilot, testing

if pilot.enable:
    from PySide6.QtCore import QEvent, QLocale, QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from solvcon.apps.suspension import _app, _engine
    from tracklab.tests.logsample import samples, wheel_samples, write
    from tracklab.tools import private_replay
else:
    pytest.skip('Pilot unavailable', allow_module_level=True)


@pytest.fixture
def suspension(tmp_path):
    mgr = pilot.RManager.instance.setUp()
    mgr.mainWindow.show()
    feature = _app.SuspensionApp(mgr=mgr, engine=_engine.load())
    feature.background = False
    feature.open()
    QApplication.processEvents()
    assert feature.analysis is not None
    tab = feature.analysis.vehicle
    tab.tasks.setCurrentIndex(1)
    path = write(tmp_path / 'synthetic.csv', wheel_samples())
    assert not tab.log_ab.isEnabled()
    feature.set_log(str(path))
    tab.log_start.setValue(0.15)
    tab.log_length.setValue(0.30)
    QApplication.processEvents()
    yield feature, tab, path
    if feature.view.is_open:
        feature.close()
    QApplication.processEvents()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _wait(panel):
    deadline = time.monotonic() + 90
    while panel.busy and time.monotonic() < deadline:
        QTest.qWait(20)
    assert not panel.busy, panel.status.text()
    QApplication.processEvents()


def _open(feature, tab):
    assert tab.log_ab.isEnabled()
    tab.log_ab.click()
    panel = feature.log_ab
    _wait(panel)
    assert panel.isVisible()
    return panel


@testing.requires_live_window
def test_workspace_reuses_a_and_keeps_one_cursor(
        suspension, tmp_path, monkeypatch):
    from solvcon.config import Config
    monkeypatch.setattr(Config, 'config_home', lambda: str(tmp_path))
    feature, tab, _ = suspension
    panel = _open(feature, tab)
    panel.dock_mode.click()
    panel.workspace.reset_layout()
    page = panel.setup
    page.run.click()
    _wait(panel)
    assert 'A cache: miss' in panel.status.text()
    a, b = panel.results
    np.testing.assert_array_equal(a['fy'], b['fy'])
    assert 'Exit B-A: +0.00 km/h' in page.gps.metrics.text()
    assert page.run.visibleRegion().contains(page.run.rect().center())
    for key in ('steering_wheel', 'throttle', 'pedal', 'gear', 'clutch'):
        assert len(panel.compare._measured[key]) == len(a['time'])
    panel.workspace.show_panel('Setup')
    page.suspension.example.click()
    assert panel.results is None
    assert not panel.gg.current.text()
    panel.workspace.show_panel('Segment')
    page.run.click()
    _wait(panel)
    assert 'A cache: hit' in panel.status.text()
    new_a, new_b = panel.results
    np.testing.assert_array_equal(a['fy'], new_a['fy'])
    assert np.any(new_a['fy'] != new_b['fy'])
    for view in (panel.gg, panel.analysis, page.gps):
        view.seek.emit(47)
        assert panel.compare.index == 47
        assert '0.291000' in panel.gg.current.text()
        panel.compare.set_index(0)
    for name in ('Wheels', 'G-G', 'Analysis', 'GPS', 'Results'):
        panel.workspace.show_panel(name)
        QApplication.processEvents()
    panel.dock_mode.click()
    assert panel.compare.isVisible()
    panel.dock_mode.click()
    assert panel.results[0] is new_a
    page.length.setValue(.24)
    assert panel.results is None
    page.run.click()
    _wait(panel)
    assert 'A cache: miss' in panel.status.text()


@testing.requires_live_window
def test_log_controls_fit_a_small_window(suspension):
    feature, tab, path = suspension
    main = pilot.RManager.instance.mainWindow
    size = main.size()
    name = 'Synthetic braking and turning input for a two-direction slalom.csv'
    other = write(path.with_name(name), wheel_samples())
    feature.set_log(str(other))
    tab.log_start.setValue(0.55)
    tab.log_length.setValue(0.09)
    try:
        main.resize(1024, 603)
        QApplication.processEvents()
        assert main.width() == 1024
        assert tab.log_label.toolTip() == str(other)
        assert tab.log_label.text() != 'Log: ' + other.name
        for button in (tab.log_open, tab.log_ab, tab.log_run):
            assert button.visibleRegion().contains(button.rect().center())

        panel = _open(feature, tab)
        page = panel.setup
        page.suspension.example.click()
        QApplication.processEvents()
        for button in (page.run, page.suspension.example, panel.reload):
            assert button.visibleRegion().contains(button.rect().center())
        page.suspension.edits.setCurrentWidget(page.suspension.alignment)
        QApplication.processEvents()
        for field in page.suspension.alignment.fields.values():
            assert field.visibleRegion().contains(field.rect().center())
        assert page.run.visibleRegion().contains(page.run.rect().center())
        QTest.mouseClick(page.run, Qt.MouseButton.LeftButton)
        _wait(panel)
        assert panel.results is not None, panel.status.text()
        view = panel.compare
        for button in (view.play, view.max_gap, view.inspect_a, view.inspect_b,
                       view.body_motion, view.panels[0].peak,
                       view.panels[1].peak):
            assert button.visibleRegion().contains(button.rect().center())
    finally:
        main.resize(size)


@testing.requires_live_window
def test_compare_and_inspect_in_same_child(suspension):
    feature, tab, path = suspension
    vehicle = tab.vehicle.currentData()
    child = feature.view.subwin
    before = [dock.isHidden() for dock in feature.docks]
    panel = _open(feature, tab)
    assert child is feature.view.subwin
    assert all(dock.isHidden() for dock in feature.docks)
    setup = panel.setup
    assert setup.start.value() == 0.15
    assert setup.length.value() == 0.30
    assert setup.hand.labels() == ['Handwheel']
    assert setup.pedals.labels() == ['Accelerator', 'Brake']
    assert not panel.tabs.isTabEnabled(panel.comparison)
    assert '1702.91' in panel.parameters.text()
    assert '2124.83' in panel.parameters.text()
    assert '205 N/mm' in panel.parameters.text()
    assert '250 N s/m' in panel.parameters.text()
    assert 'uncalibrated' in panel.parameters.text()
    assert panel.bench.fx_plot.labels() == ['Lihpao MX-5']
    assert 'differences vs' not in panel.bench.summary.text()
    assert 'Lihpao MX-5: Fx 0 N, Fy 0 N' in panel.bench.summary.text()
    setup.suspension.example.click()
    assert setup.suspension.rates().rear_bar == 1.25
    assert setup.run.isEnabled(), setup.summary.text()
    setup.run.click()
    assert panel.busy and not panel.back.isEnabled()
    assert not setup.suspension.isEnabled()
    _wait(panel)
    assert panel.results is not None, panel.status.text()
    assert panel.tabs.currentIndex() == panel.comparison
    assert 'rear bar 125%' in panel.status.text()
    a, b = panel.results
    assert len(a['time']) == 101
    for key in ('steer', 'throttle', 'gear', 'brake', 'clutch'):
        np.testing.assert_array_equal(a[key], b[key])
    assert np.any(a['fy'] != b['fy'])
    assert np.any(a['position'] != b['position'])
    view = panel.compare
    assert len(view.path._paths) == 3
    assert view.panels[0].plot.labels() == ['Log', 'A', 'B']
    chart = view.panels[0]
    chart.channel.setCurrentIndex(chart.channel.findData('wheel_mean'))
    assert chart.plot.labels() == ['Log', 'A', 'B']
    np.testing.assert_allclose(chart.plot.data('Log')[1], 72)
    radius = 0.3 / np.cos(np.deg2rad(2))
    for name, result in (('A', a), ('B', b)):
        np.testing.assert_allclose(chart.plot.data(name)[1],
                                   (result['omega'] * radius).mean(1) * 3.6)
    view.slider.setValue(92)
    view.inspect_b.click()
    assert panel.tabs.currentIndex() == panel.inspector
    assert panel.viewer.result is b
    assert panel.viewer.timeline.index == 92
    assert panel.viewer.preset.findText('Tire thermal') >= 0
    panel.viewer.preset.textActivated.emit('Tire thermal')
    plots = [item.plot for item in panel.viewer.plots.panels]
    assert len({plot.MARGINS[0] for plot in plots}) == 1
    for plot in plots:
        limits = plot.limits()
        ticks = plot._yticker.locate(limits.ymin, limits.ymax)
        for label in plot._yticker.labels(ticks):
            width = plot.fontMetrics().horizontalAdvance(label)
            assert width + 4 <= plot.MARGINS[0]
    panel.viewer.bar.slider.setValue(61)
    panel.tabs.setCurrentIndex(panel.comparison)
    assert view.index == 61
    view.inspect_a.click()
    assert panel.viewer.result is a
    assert panel.viewer.timeline.index == 61
    panel.viewer.bar.slider.setValue(42)
    panel.tabs.setCurrentIndex(3)
    panel.tabs.setCurrentIndex(panel.inspector)
    assert panel.viewer.timeline.index == view.index == 42
    panel.tabs.setCurrentIndex(panel.comparison)
    view.slider.setValue(77)
    panel.tabs.setCurrentIndex(3)
    panel.tabs.setCurrentIndex(panel.comparison)
    assert view.index == 77
    panel.tabs.setCurrentIndex(0)
    setup.suspension.reset.click()
    assert panel.results is panel.viewer is None
    assert 'Run A/B again' in panel.status.text()
    assert not panel.tabs.isTabEnabled(panel.comparison)
    panel.back.click()
    QApplication.processEvents()
    assert not panel.isVisible()
    initial_lab = feature.tracklab
    assert initial_lab is None
    assert tab.vehicle.currentData() == vehicle
    assert tab.log_path == str(path)
    assert tab.log_bounds() == (0.15, 0.3)
    assert tab.tasks.currentIndex() == 1
    assert [dock.isHidden() for dock in feature.docks] == before
    tab.mx5.click()
    assert feature.tracklab is not None
    assert feature.tracklab.models.model.thermal is False
    feature.tracklab.back.click()
    assert _open(feature, tab) is panel


@testing.requires_live_window
def test_wide_suspension_edits_reach_the_running_comparison(suspension):
    feature, tab, _ = suspension
    panel = _open(feature, tab)
    page = panel.setup
    edits = page.suspension
    for key, value in (('front_spring', '175.25'), ('rear_spring', '40'),
                       ('front_damper', '0'), ('rear_bar', '0')):
        field = edits.fields[key]
        field.setLocale(QLocale.c())
        field.setFocus()
        field.selectAll()
        QTest.keyClicks(field, value)
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.value() == float(value)
    rates = edits.rates()
    assert rates.front_spring == 1.7525 and rates.rear_spring == 0.4
    assert rates.front_damper == rates.rear_bar == 0
    assert rates.front_bar == rates.rear_damper == 1
    assert edits.fields['front_spring'].minimum() > 0
    page.run.click()
    _wait(panel)
    assert panel.results is not None, panel.status.text()
    assert 'front spring 175.25%' in panel.status.text()
    a, b = panel.results
    np.testing.assert_array_equal(a['fz'][0], b['fz'][0])
    assert np.any(a['travel'] != b['travel'])
    panel.tabs.setCurrentIndex(0)
    edits.reset.click()
    assert panel.results is None
    assert all(field.value() == 100 for field in edits.fields.values())


@testing.requires_live_window
def test_log_alignment_reaches_the_running_comparison(suspension):
    feature, tab, _ = suspension
    panel = _open(feature, tab)
    edits = panel.setup.suspension
    edits.edits.setCurrentWidget(edits.alignment)
    field = edits.alignment.fields['rear_toe']
    field.setLocale(QLocale.c())
    field.setValue(-0.20)
    assert edits.rates().rear_toe == -0.20
    assert 'rear toe -0.20 deg' in edits.description()
    edits.example.click()
    assert edits.rates().rear_toe == 0
    assert edits.rates().rear_bar == 1.25
    field.setValue(-0.20)
    panel.setup.run.click()
    _wait(panel)
    assert panel.results is not None, panel.status.text()
    assert 'rear toe -0.20 deg' in panel.status.text()
    a, b = panel.results
    np.testing.assert_array_equal(a['steer'], b['steer'])
    assert np.any(a['fy'] != b['fy'])
    panel.tabs.setCurrentIndex(0)
    field.setValue(0.10)
    assert panel.results is None
    assert not panel.tabs.isTabEnabled(panel.comparison)
    edits.reset.click()
    assert edits.description() == 'matches A'
    assert all(field.value() == 0 for field in edits.alignment.fields.values())


@testing.requires_live_window
def test_drive_uses_alignment_edits_in_b(suspension, monkeypatch):
    feature, tab, _ = suspension
    tab.mx5.click()
    panel = feature.tracklab
    panel.suspension.setCurrentIndex(1)
    invalidated = []
    monkeypatch.setattr(panel.circuit, 'invalidate',
                        lambda: invalidated.append(panel._drive_setup()[2]))
    field = panel.tune.alignment.fields['front_camber']
    field.setValue(-0.35)
    assert invalidated[-1].front_camber == -0.35
    assert panel._drive_setup()[2].front_camber == -0.35
    panel.tune.preset.activated.emit(panel.tune.preset.findText('Same as A'))
    assert len(invalidated) == 2 and invalidated[-1].front_camber == 0
    panel.suspension.setCurrentIndex(0)
    field.setValue(-0.35)
    assert len(invalidated) == 3
    assert panel._drive_setup()[2].front_camber == 0


@testing.requires_live_window
def test_shift_drag_and_stale_file(suspension):
    feature, tab, path = suspension
    panel = _open(feature, tab)
    page = panel.setup
    page.lap.setCurrentIndex(0)
    QTest.qWait(50)
    plot = page.hand
    rect = plot._lineplot_rect()
    a = QPoint(rect.left() + rect.width() // 5, rect.center().y())
    b = a + QPoint(rect.width() // 4, 0)
    QTest.mousePress(plot, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.ShiftModifier, a)
    QTest.mouseMove(plot, b)
    QTest.mouseRelease(plot, Qt.MouseButton.LeftButton,
                       Qt.KeyboardModifier.ShiftModifier, b)
    assert 0.4 < page.start.value() < 0.7
    assert 0.6 < page.length.value() < 0.9
    assert page.segment.preroll > 0
    assert page.hand.interval == page.pedals.interval
    page.lap.setCurrentIndex(2)
    assert page.start.value() == 2
    assert page.length.value() == 1
    page._select(1.8, 3.2)
    assert page.hand.interval == (2, 3)
    page.restore.click()
    assert page.start.value() == 0.15
    page.length.setValue(5)
    assert not page.run.isEnabled()
    page.length.setValue(0.3)
    assert page.run.isEnabled()
    path.write_text('removed')
    page.run.click()
    _wait(panel)
    assert 'CSV changed' in panel.status.text()
    assert panel.results is None
    assert not page.run.isEnabled()
    assert not page.hand.labels() and page.lap.count() == 0
    rows = list(samples())
    rows[1][12] = 'no_clutch'
    write(path, rows)
    panel.reload.click()
    _wait(panel)
    assert 'clutch_pos' in panel.status.text()
    assert not page.run.isEnabled()
    assert panel.back.isEnabled()
    assert not page.hand.labels()


@testing.requires_live_window
def test_clock_transfer_and_preview_limits(suspension):
    feature, tab, path = suspension
    rows = list(samples())
    rows[19][2] = '12.150400'
    other = write(path.with_name('rounded.csv'), rows)
    feature.set_log(str(other))
    tab.log_start.setValue(0.155)
    tab.log_length.setValue(0.3)
    panel = _open(feature, tab)
    page = panel.setup
    assert page.start.value() == 0.1552
    assert page.length.value() == 0.2998
    assert page.hand.cursor == 0.1504
    assert '5.8 ms' in page.summary.text()
    assert '0.155000' in page.restore.toolTip()
    assert '0.155200' in page.restore.toolTip()

    end = page.hand.data('Handwheel')[0][-1]
    page._select(-1, 3.5)
    assert page.start.value() == 0
    assert page.length.value() == end < 1.99
    page._inspect(3.5)
    assert page.hand.cursor == page.pedals.cursor == end
    page.start.setValue(8)
    page.focus.click()
    assert page.hand.labels() and not page.run.isEnabled()
    page.restore.click()
    assert page.run.isEnabled()
    assert page.segment.start_us == 155200
    assert tab.log_bounds() == (0.155, 0.3)


@testing.requires_live_window
@pytest.mark.skipif(sys.platform != 'linux', reason='Linux process protection')
def test_open_log_keeps_selection_on_failure(suspension, monkeypatch):
    feature, tab, path = suspension
    other = write(path.with_name('other.csv'))
    previous = tab.log_bounds()

    def unavailable():
        raise RuntimeError('dump protection unavailable')

    monkeypatch.setattr(private_replay, 'protect', unavailable)
    feature.background = True
    feature.set_log(str(other))
    assert not feature.vehicle_job_running()
    assert tab.log_path == str(path) and tab.log_bounds() == previous
    assert 'dump protection unavailable' in tab.status.text()


@testing.requires_live_window
def test_dump_protection_failure_and_a_log_without_gps(suspension,
                                                       monkeypatch):
    feature, tab, path = suspension
    rows = list(samples())
    for row in rows[1:]:
        del row[13:]
        del row[3:7]
    other = write(path.with_name('no_gps.csv'), rows)
    feature.set_log(str(other))
    assert tab.log_lap.isHidden()

    def unavailable():
        raise RuntimeError('dump protection unavailable')

    with monkeypatch.context() as patch:
        patch.setattr(private_replay, 'protect', unavailable)
        panel = _open(feature, tab)
        assert 'dump protection unavailable' in panel.status.text()
        assert not panel.cancel.isVisible() and not panel.progress.isVisible()
        assert not panel.setup.run.isEnabled() and panel.back.isEnabled()
        assert panel.setup.log is None
    panel.reload.click()
    _wait(panel)
    page = panel.setup
    page.length.setValue(0.024)
    assert page.lap.count() == 3
    page.run.click()
    _wait(panel)
    assert panel.results is not None, panel.status.text()
    assert len(panel.compare.path._paths) == 2
    assert 'GPS overlay unavailable' in panel.status.text()
    assert panel.compare.panels[0].plot.labels() == ['Log', 'A', 'B']
    assert panel.compare.panels[1].plot.labels() == ['A', 'B']


@testing.requires_live_window
def test_preroll_and_change_during_run(suspension):
    feature, tab, path = suspension
    panel = _open(feature, tab)
    page = panel.setup
    page.start.setValue(0.55)
    page.length.setValue(0.06)
    page.suspension.fields['front_spring'].setValue(125)
    assert page.segment.preroll > 0
    page.run.click()
    _wait(panel)
    assert panel.results is not None, panel.status.text()
    a, b = panel.results
    assert a['time'][0] == b['time'][0] == 0.0
    assert a['start_s'] == pytest.approx(page.segment.preroll)
    assert a['roll0'] == b['roll0'] == a['pitch0'] == b['pitch0'] == 0
    assert not np.array_equal(a['position'][0], b['position'][0])
    view = panel.compare
    assert 'CAN 0.550000 s' in view._time_label.text()
    view.max_gap.click()
    offsets = a['position'][:, :2] - b['position'][:, :2]
    assert view.index == np.linalg.norm(offsets, axis=1).argmax()
    can_time = 0.55 + 0.003 * view.index
    assert f'CAN {can_time:.6f} s' in view._time_label.text()
    view.inspect_b.click()
    assert panel.viewer.timeline.index == view.index
    assert panel.viewer.bar.label.text() == view._time_label.text()
    panel.viewer.bar.slider.setValue(7)
    assert 'CAN 0.571000 s' in panel.viewer.bar.label.text()
    panel.tabs.setCurrentIndex(panel.comparison)
    assert panel.viewer.bar.label.text() == view._time_label.text()
    plot = panel.compare.panels[0]
    plot.channel.setCurrentIndex(plot.channel.findData('path_y'))
    assert plot.plot.data('A')[1][0] == 0.0
    offset = b['position'][0, 1] - a['position'][0, 1]
    assert plot.plot.data('B')[1][0] == offset
    assert 'preceding interval' in panel.compare.inputs.text()
    panel.tabs.setCurrentIndex(0)
    page.run.click()
    assert panel.busy
    path.write_text('replaced')
    _wait(panel)
    assert panel.results is None
    assert 'CSV changed' in panel.status.text()
    assert not page.run.isEnabled()
    write(path)
    panel.reload.click()
    _wait(panel)
    assert page.run.isEnabled()


@testing.requires_live_window
def test_cancel_and_close_during_solve(suspension):
    feature, tab, _ = suspension
    panel = _open(feature, tab)
    panel.setup.run.click()
    deadline = time.monotonic() + 30
    while panel.progress.value() <= 0 and time.monotonic() < deadline:
        assert panel.busy, panel.status.text()
        QTest.qWait(10)
    assert 0 < panel.progress.value() < panel.progress.maximum()
    panel.cancel.click()
    _wait(panel)
    assert 'Cancelled' in panel.status.text()
    assert panel.results is None and panel.setup.run.isEnabled()
    panel.setup.run.click()
    job = panel.job
    assert job is not None
    feature.close()
    assert not job.isRunning()
    assert feature.log_ab is None
    QApplication.processEvents()
    feature.open()
    QApplication.processEvents()
    assert feature.log_ab is None
    assert feature._workspace is None


@testing.requires_live_window
def test_calculate_motion_selection_and_lap(suspension):
    feature, tab, _ = suspension
    tab.log_lap.setCurrentIndex(1)
    assert tab.log_bounds()[1] == pytest.approx(1.99, abs=1e-6)
    tab.log_run.click()
    assert feature.active, tab.status.text()
    feature.on_interval((0.3, 1.2))
    first, last = feature.timeline.interval()
    panel = _open(feature, tab)
    assert panel.setup.start.value() == pytest.approx(first, abs=1e-6)
    assert panel.setup.length.value() == pytest.approx(last - first, abs=1e-6)
    panel.back.click()
    assert feature.timeline.interval() == (first, last)
    tab.log_start.setValue(0.2)
    tab.log_length.setValue(0.5)
    assert feature.results.stale(tab.vehicle.currentData())
    panel = _open(feature, tab)
    assert panel.setup.start.value() == 0.2
    assert panel.setup.length.value() == 0.5


@testing.requires_live_window
def test_replay_clipping_does_not_shorten_requested_can_range(suspension):
    feature, tab, path = suspension
    rows = list(samples())
    for row in rows[4:14]:
        row[15] = ''
    feature.set_log(str(write(path.with_name('shorter.csv'), rows)))
    tab.log_start.setValue(0)
    tab.log_length.setValue(0.6)
    tab.log_run.click()
    result = feature.results.get(tab.vehicle.currentData())
    assert result['start'] == pytest.approx(0.1, abs=1e-6)
    assert feature.timeline.whole()

    panel = _open(feature, tab)
    page = panel.setup
    assert page.bounds == (0, 0.6)
    assert page.run.isEnabled()
    assert 'Log replay range' in page.restore.toolTip()
    panel.back.click()
    feature.on_interval((0.12, 0.32))
    first, last = feature.timeline.interval()
    assert _open(feature, tab) is panel
    assert page.bounds[0] == pytest.approx(0.1 + first, abs=1e-6)
    assert page.bounds[1] == pytest.approx(last - first, abs=1e-6)
    assert 'Replay plot' in page.restore.toolTip()
    assert page.run.isEnabled()


@testing.requires_live_window
@pytest.mark.parametrize('from_plot', [False, True])
def test_replaced_csv_cannot_inherit_lap_or_plot(suspension, from_plot):
    feature, tab, path = suspension
    tab.log_lap.setCurrentIndex(1)
    if from_plot:
        tab.log_run.click()
        assert feature.active, tab.status.text()
        feature.on_interval((0.3, 1.2))
    first = _open(feature, tab)
    assert first.setup.run.isEnabled()
    first.back.click()
    rows = list(samples())
    for row in rows[4:]:
        row[1] = 5
    write(path.with_name('replacement.csv'), rows).replace(path)
    panel = _open(feature, tab)
    page = panel.setup
    assert panel is first
    assert 'CSV changed' in panel.status.text()
    assert page.hand.labels() and page.length.value() == 0
    assert not page.restore.isEnabled() and not page.run.isEnabled()
    assert page.lap.itemText(1) == 'Lap 5'
    page.lap.setCurrentIndex(1)
    assert page.run.isEnabled()
    assert page.length.value() == 3
    panel.back.click()
    assert tab.log_lap.currentText() == 'Lap 1'
    feature.set_log(str(path))
    assert tab.log_lap.itemText(1) == 'Lap 5'
    assert tab.track_plot.replay_window is None
    tab.log_lap.setCurrentIndex(1)
    page = _open(feature, tab).setup
    assert page.bounds == (0, 3)
    assert page.restore.isEnabled() and page.run.isEnabled()


@testing.requires_live_window
def test_reopened_csv_requires_new_lap_or_explicit_custom_range(suspension):
    feature, tab, path = suspension
    tab.log_lap.setCurrentIndex(1)
    rows = wheel_samples()
    rows[4][9] = 38
    write(path.with_name('replacement.csv'), rows).replace(path)
    feature.set_log(str(path))
    assert tab.log_lap.currentText() == 'Custom'
    assert tab.log_bounds() == (0, 1.99)
    panel = _open(feature, tab)
    page = panel.setup
    assert 'CSV changed' in panel.status.text()
    assert not page.run.isEnabled() and not page.restore.isEnabled()
    panel.back.click()
    tab.log_length.setValue(0.3)
    assert _open(feature, tab) is panel
    assert page.bounds == (0, 0.3)
    assert page.run.isEnabled() and page.restore.isEnabled()
    assert page.segment.controls[0]['throttle'] == 0.38
    assert 'Log replay range' in page.restore.toolTip()


@testing.requires_live_window
def test_reopen_same_lap_times_ignores_previous_file_selection(suspension):
    feature, tab, path = suspension
    tab.log_lap.setCurrentIndex(1)
    tab.log_run.click()
    assert feature.active
    feature.on_interval((0.3, 1.2))
    previous = feature.results.get(tab.vehicle.currentData())
    rows = wheel_samples()
    rows[4][9] = 20
    write(path.with_name('replacement.csv'), rows).replace(path)
    feature.set_log(str(path))
    tab.log_lap.setCurrentIndex(1)
    assert tab.track_plot.replay_window is None
    assert feature.results.get(tab.vehicle.currentData()) is previous
    assert 'CSV version' in feature.results.describe(tab.vehicle.currentData())
    page = _open(feature, tab).setup
    assert page.bounds == (0, 1.99)
    assert page.segment.controls[0]['throttle'] == 0.2


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
