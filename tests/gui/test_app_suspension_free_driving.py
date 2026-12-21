# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Exercise the cancellable free driving dialog with synthetic data."""

import time
from contextlib import contextmanager

import pytest

from solvcon import multibody, pilot, testing
from solvcon.multibody.suspension import car, racechrono


pytestmark = pytest.mark.skipif(
    not pilot.enable or not multibody.HAS_MULTIBODY,
    reason="requires pilot and multibody")


@contextmanager
def _dialog(tmp_path, speed=15, brake=0):
    from PySide6.QtWidgets import QApplication

    from solvcon.apps.suspension import _free_driving

    mgr = pilot.RManager.instance
    mgr.setUp()
    path = tmp_path / 'drive.csv'
    path.write_text('time (s),lap_number,speed (m/s),steering (deg),'
                    'latitude (deg),longitude (deg),brake_pos (%),'
                    'wheel_speed_fl (km/h)\n' + ''.join(
                        f'{i / 10},7,{speed},{0 if brake else i},0,'
                        f'{i * .00002},{brake},{50 + i}\n' for i in range(6)))
    vm = car.VehicleModel.load('road_car')
    log = racechrono.read_csv(path)
    dialog = _free_driving.open_free_driving(None, log, 7, 0, vm, mgr)
    try:
        QApplication.processEvents()
        assert not dialog.isModal()
        assert hasattr(dialog, 'run'), dialog.status.text()
        yield dialog
    finally:
        dialog.close()
        QApplication.processEvents()
    assert dialog.job is None


def _wait_until(done):
    from PySide6.QtTest import QTest

    deadline = time.monotonic() + 15
    while not done():
        assert time.monotonic() < deadline
        QTest.qWait(5)


def _run(dialog):
    dialog.run.click()
    assert dialog.timer.isActive(), dialog.status.text()
    _wait_until(lambda: not dialog.timer.isActive())
    assert dialog.pages.currentWidget() is dialog.player, dialog.status.text()
    assert dialog.player.scene.isVisible()


def _at(plot, seconds):
    rect = plot._lineplot_rect()
    point = plot._mapper(rect)(seconds, plot.limits().ymin).toPoint()
    point.setY(round(rect.center().y()))
    return point


def _check_frame(dialog, seconds):
    player = dialog.player
    i = player.slider.value()
    assert i == player.view.index == player.scene.index
    assert player.scene.result['pose_times'][i] == seconds
    assert player.scene.yaw == player.view.motion['yaw'][i]
    assert dialog.path.seconds == seconds
    assert all(plot.cursor == seconds for plot in dialog.traces)
    lap = dialog.start.value() + seconds
    assert f"Lap {lap:.3f} s" in dialog.inspection.text()
    assert f"Log {50 + 10 * lap:.1f} km/h" in player.tires[0].values.text()


@testing.requires_live_window
def test_window_and_motion(tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    left = Qt.MouseButton.LeftButton
    shift = Qt.KeyboardModifier.ShiftModifier
    with _dialog(tmp_path) as dialog:
        preview = dialog.preview[0]
        QTest.mousePress(preview, left, shift, _at(preview, .1))
        QTest.mouseMove(preview, _at(preview, .4))
        QTest.mouseRelease(preview, left, shift, _at(preview, .4))
        assert dialog.start.value() == pytest.approx(.1, abs=.001)
        assert dialog.duration.value() == pytest.approx(.3, abs=.001)
        for plot in dialog.preview:
            assert plot.interval == pytest.approx((.1, .4), abs=.001)

        _run(dialog)
        assert "Endpoint separation" in dialog.status.text()
        player = dialog.player
        path = dialog.path
        assert set(path.labels()) == {"GPS", "MBS"}
        for label, speed in [('GPS', 'Log'), ('MBS', 'MBS')]:
            assert path.clocks[label] == pytest.approx(
                dialog.speed.data(speed)[0])
        _check_frame(dialog, 0)
        player.play.click()
        _wait_until(lambda: player.slider.value() > 0)
        dialog.pages.setCurrentIndex(2)
        assert not player.timer.isActive()
        _check_frame(dialog, player.timeline.times[player.slider.value()])

        speed = dialog.speed
        speed.grab()
        QTest.mouseClick(speed, left, pos=_at(speed, .06))
        _check_frame(dialog, .06)
        path.grab()
        x, y = path.data('GPS')
        end = path._mapper(path._lineplot_rect())(x[-1], y[-1])
        QTest.mouseClick(path, Qt.MouseButton.RightButton, pos=end.toPoint())
        _check_frame(dialog, dialog.duration.value())

        QTest.mousePress(speed, left, pos=_at(speed, .1))
        QTest.mouseMove(speed, _at(speed, .2))
        QTest.mouseRelease(speed, left, pos=_at(speed, .2))
        _check_frame(dialog, .2)
        assert dialog.wheel.marker('Adjusted') == pytest.approx(
            10 * (dialog.start.value() + .2))
        assert dialog.pedals.marker('Brake') == 0

        dialog.pages.setCurrentWidget(player)
        player.slider.setValue(0)
        _check_frame(dialog, 0)
        QTest.keyClick(player.peaks, Qt.Key.Key_End)
        assert player.peaks.currentData() > 0
        _check_frame(dialog, player.peaks.currentData())

        dialog.pages.setCurrentIndex(0)
        dialog.zero.setValue(2)
        assert not path.clocks and path.seconds is None
        assert not any(p.labels() for p in (path, *dialog.traces))
        assert player.scene is not None and player.scene.result is None
        assert player.slider.maximum() == 0
        assert not player.tires[0].values.text()
        dialog.full_lap.click()
        assert (dialog.start.value(), dialog.duration.value()) == (0, .5)
        _run(dialog)
        _check_frame(dialog, 0)
        assert dialog.wheel.marker('Adjusted') == pytest.approx(-2)


@testing.requires_live_window
def test_partial_braking_and_restart(tmp_path):
    with _dialog(tmp_path, speed=2, brake=100) as dialog:
        _run(dialog)
        player = dialog.player
        assert player.view.motion is not None
        end = player.view.motion['time'][-1]
        assert 0 < end < dialog.duration.value()
        assert f"Partial run to {end:.3f} s" in dialog.status.text()
        assert "speed below 1 m/s at" in dialog.status.text()
        assert player.stamp.text() == f"{end:.3f} / {end:.3f} s"
        speed = dialog.speed.marker('MBS')
        assert speed is not None and 1 <= speed < 2
        assert player.slider.value() == player.slider.maximum()
        _check_frame(dialog, end)
        for clock in dialog.path.clocks.values():
            assert clock[-1] == end
        for plot in dialog.traces:
            for label in plot.labels():
                assert plot.data(label)[0][-1] == end

        dialog.pages.setCurrentIndex(0)
        dialog.brake.setValue(0)
        _run(dialog)
        assert "Partial" not in dialog.status.text()
        player.slider.setValue(player.slider.maximum())
        _check_frame(dialog, .5)


@testing.requires_live_window
def test_run_and_cancel(tmp_path):
    with _dialog(tmp_path) as dialog:
        dialog.start.setValue(.1)
        dialog.run.click()
        assert "within the lap" in dialog.status.text()
        dialog.start.setValue(0)
        dialog.run.click()
        assert dialog.timer.isActive()
        dialog.cancel.click()
        assert not dialog.timer.isActive() and dialog.job is None
        assert dialog.status.text() == "Stopped"
        dialog.run.click()
        assert dialog.timer.isActive()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
