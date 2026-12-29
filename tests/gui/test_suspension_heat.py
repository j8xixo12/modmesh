# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Embedded playback and optional thermal readouts."""

from solvcon import pilot
from solvcon import testing
from tracklab import telemetry

if pilot.enable:
    from PySide6.QtCore import QCoreApplication, QEvent, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import (
        QApplication, QDialog, QScrollArea, QStackedWidget, QWidget,
    )
    from solvcon.apps.suspension import _simresult
    from solvcon.apps.suspension import _simview


def replay_result(heat):
    capture = telemetry.Telemetry(2)
    for stamp in (0, telemetry.PERIOD):
        data = {key: 0.0 for _, key in telemetry._SCALARS}
        data.update({key: [0.0] * size
                     for _, key, size in telemetry._VECTORS})
        data.update(time=stamp, gear=1, centers=[[0] * 3 for _ in range(4)])
        data["tires"] = [{key: 0.0 for _, key in telemetry._TIRES}
                         for _ in range(4)]
        if heat:
            data.update({key: [0.5] * 4 for key in telemetry._HEAT})
        capture.append(data)
    return _simresult.convert(capture.arrays())


@testing.requires_live_window
def test_embedded_heat_stops_on_hide():
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    window = _simview.SimulationWindow(replay_result(True), "Heat", parent,
                                       embedded=True)
    try:
        parent.show()
        window.show()
        app.processEvents()
        assert not window.isWindow()
        assert window.preset.findText("Tire thermal") >= 0
        assert window.readings["tread_c"][0].text() == "0.50"
        assert window.readings["tire_wear"][0].text() == "50.00000"
        for name, fields in (
                ("Tire thermal", ("tread_c", "carcass_c", "tire_kpa")),
                ("Gas, wear and grip", ("gas_c", "tire_wear", "grip_factor"))):
            window.preset.setCurrentText(name)
            window.preset.textActivated.emit(name)
            for panel, key in zip(window.plots.panels, fields, strict=True):
                assert len(panel.plot.labels()) == 4
                for wheel in ("fl", "fr", "rl", "rr"):
                    assert panel.boxes[f"{key}_{wheel}"].isChecked()
                assert len(panel.keys()) == 4
        assert not window.plots.panels[0].boxes["tire_kpa_fl"].isEnabled()
        assert all(shortcut.context() == Qt.WidgetWithChildrenShortcut
                   for shortcut in window._shortcuts)
        window.bar.play.setChecked(True)
        assert window.timer.isActive()
        window.hide()
        assert not window.timer.isActive()
        assert not window.bar.play.isChecked()
    finally:
        parent.close()
        parent.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()


@testing.requires_live_window
def test_embedded_heat_fits_and_readouts_scroll():
    app = QApplication.instance() or QApplication([])
    outer = QScrollArea()
    outer.setWidgetResizable(True)
    window = _simview.SimulationWindow(replay_result(True), "Heat", outer,
                                       embedded=True)
    outer.setWidget(window)
    try:
        for width, height in ((1330, 595), (1030, 445)):
            outer.resize(width, height)
            outer.show()
            app.processEvents()
            assert outer.verticalScrollBar().maximum() == 0
            assert outer.horizontalScrollBar().maximum() == 0
            assert window.bar.geometry().bottom() < window.height()
            assert window.chassis.scene.height() >= 150
            assert window.plots.viewport().height() >= 160
            window.preset.setCurrentText("Tire thermal")
            window.preset.textActivated.emit("Tire thermal")
            app.processEvents()
            for panel in window.plots.panels:
                assert panel.legend.isVisible()
                assert panel.legend.height() >= (
                    panel.legend.fontMetrics().height())
            scroll = window.readout_scroll
            if height == 445:
                assert scroll.verticalScrollBar().maximum() > 0
            scroll.verticalScrollBar().setValue(
                scroll.verticalScrollBar().maximum())
            app.processEvents()
            last = window.readings["grip_factor"][-1]
            position = last.mapTo(scroll.viewport(), last.rect().bottomRight())
            assert scroll.viewport().rect().contains(position)
    finally:
        outer.close()
        outer.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()


@testing.requires_pilot
def test_standalone_without_heat():
    app = QApplication.instance() or QApplication([])
    window = _simview.SimulationWindow(replay_result(False), "Legacy")
    try:
        assert isinstance(window, QDialog)
        assert window.isWindow()
        assert window.preset.findText("Tire thermal") == -1
        assert "tread_c" not in window.readings
    finally:
        window.close()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()


@testing.requires_live_window
def test_standalone_shortcuts():
    app = QApplication.instance() or QApplication([])
    window = _simview.SimulationWindow(replay_result(False), "Legacy")
    try:
        window.show()
        app.setActiveWindow(window)
        window.bar.play.setFocus()
        app.processEvents()
        assert window.bar.play.hasFocus()
        QTest.keyClick(window.bar.play, Qt.Key_Right)
        assert window.timeline.index == 1
        QTest.keyClick(window.bar.play, Qt.Key_Left)
        assert window.timeline.index == 0
        QTest.keyClick(window.bar.play, Qt.Key_Space)
        assert window.timer.isActive()
        QTest.keyClick(window.bar.play, Qt.Key_Space)
        assert not window.timer.isActive()
    finally:
        window.close()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()


@testing.requires_live_window
def test_hidden_page_shortcuts_do_not_fire():
    app = QApplication.instance() or QApplication([])
    stack = QStackedWidget()
    first = _simview.SimulationWindow(replay_result(True), "First", stack,
                                      embedded=True)
    second = _simview.SimulationWindow(replay_result(True), "Second", stack,
                                       embedded=True)
    stack.addWidget(first)
    stack.addWidget(second)
    try:
        stack.show()
        stack.setCurrentWidget(second)
        second.show()
        app.setActiveWindow(stack)
        app.processEvents()
        second.bar.play.setFocus()
        app.processEvents()
        assert second.bar.play.isVisible()
        assert second.bar.play.isEnabled()
        assert second.bar.play.hasFocus()
        QTest.keyClick(second.bar.play, Qt.Key_Right)
        app.processEvents()
        assert first.timeline.index == 0
        assert second.timeline.index == 1
        stack.setCurrentWidget(first)
        first.bar.play.setFocus()
        app.processEvents()
        assert first.bar.play.hasFocus()
        QTest.keyClick(first.bar.play, Qt.Key_Right)
        assert first.timeline.index == 1
        QTest.keyClick(first.bar.play, Qt.Key_Space)
        assert first.timer.isActive()
        stack.setCurrentWidget(second)
        assert not first.timer.isActive()
        second.bar.play.setFocus()
        app.processEvents()
        QTest.keyClick(second.bar.play, Qt.Key_Left)
        assert second.timeline.index == 0
        assert first.timeline.index == 1
    finally:
        stack.close()
        stack.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
