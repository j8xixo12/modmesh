# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Exercise the suspension dock workspace with synthetic panels."""

import pytest

from solvcon import pilot, testing

if pilot.enable:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import (
        QApplication, QDockWidget, QLabel, QMainWindow, QTabBar,
    )

    from solvcon.apps.suspension._workspace import Workspace
else:
    pytest.skip("Pilot unavailable", allow_module_level=True)


PANEL_NAMES = ("Segment", "Setup", "Results", "GPS", "G-G", "Wheels",
               "Analysis")
LEFT = Qt.DockWidgetArea.LeftDockWidgetArea
RIGHT = Qt.DockWidgetArea.RightDockWidgetArea
BOTTOM = Qt.DockWidgetArea.BottomDockWidgetArea


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.setenv("SOLVCON_CONFIG_HOME", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = QMainWindow()
    other = QDockWidget("Other Pilot dock", window)
    other.setWidget(QLabel("Other tools"))
    window.addDockWidget(BOTTOM, other)
    window.resize(320, 240)
    window.show()
    app.processEvents()
    yield window, other
    window.close()
    testing.dispose_widget(window)


def _workspace(window):
    workspace = Workspace(window)
    window.setCentralWidget(workspace)
    for name in PANEL_NAMES:
        workspace.add_panel(name, QLabel(name))
    workspace.finish()
    workspace.show()
    QApplication.processEvents()
    docks = {
        dock.windowTitle(): dock for dock in workspace.findChildren(
            QDockWidget, options=Qt.FindChildOption.FindDirectChildrenOnly)
    }
    assert set(docks) == set(PANEL_NAMES)
    return workspace, docks


@testing.requires_live_window
def test_presets_and_reopen_at_narrow_width(host):
    window, other = host
    workspace, docks = _workspace(window)
    assert workspace.width() <= 320
    assert not workspace.isWindow()
    assert workspace.dockWidgetArea(docks["Segment"]) == LEFT
    assert docks["Setup"] in workspace.tabifiedDockWidgets(docks["Segment"])
    assert docks["Analysis"].isHidden()

    setup = docks["Setup"]
    assert setup.close()
    setup.toggleViewAction().trigger()
    assert not setup.isHidden()
    workspace.show_panel("Setup")
    tabs = workspace.findChildren(QTabBar)
    assert any(tab.tabText(tab.currentIndex()) == "Setup" for tab in tabs)
    workspace.show_panel("Analysis")
    assert not docks["Analysis"].isHidden()

    for preset, first, second in (
            ("Telemetry", "Segment", "G-G"),
            ("Suspension", "Setup", "Wheels"),
            ("Tire Analysis", "Wheels", "Analysis")):
        workspace.apply_preset(preset)
        assert workspace.dockWidgetArea(docks[first]) == LEFT
        assert workspace.dockWidgetArea(docks[second]) == RIGHT
        assert not docks[first].isHidden()
        assert not docks[second].isHidden()
    workspace.reset_layout()
    assert docks["Analysis"].isHidden()
    assert other.isVisible()
    assert window.dockWidgetArea(other) == BOTTOM


@testing.requires_live_window
def test_hide_saves_layout_and_next_workspace_restores_it(host):
    window, other = host
    workspace, docks = _workspace(window)
    workspace.apply_preset("Telemetry")
    workspace.addDockWidget(BOTTOM, docks["Results"])
    docks["Results"].close()
    docks["GPS"].setFloating(True)
    workspace.hide()
    assert not docks["GPS"].isVisible()
    workspace.show()
    assert docks["GPS"].isVisible()
    assert docks["Results"].isHidden()
    workspace.hide()
    window.takeCentralWidget()
    testing.dispose_widget(workspace)

    restored, docks = _workspace(window)
    assert restored.dockWidgetArea(docks["Results"]) == BOTTOM
    assert docks["Results"].isHidden()
    assert docks["GPS"].isFloating()
    assert docks["GPS"].isVisible()
    assert docks["Analysis"] in restored.tabifiedDockWidgets(docks["G-G"])
    assert other.isVisible()
    assert window.dockWidgetArea(other) == BOTTOM


@testing.requires_live_window
def test_double_click_maximizes_and_recovers_offscreen_panel(host):
    window, _ = host
    workspace, docks = _workspace(window)
    gps = docks["GPS"]
    QTest.mouseDClick(gps.widget(), Qt.MouseButton.LeftButton)
    assert not gps.isFloating()
    QTest.mouseDClick(gps, Qt.MouseButton.LeftButton, pos=QPoint(10, 8))
    assert gps.isFloating()
    assert gps.isMaximized()
    gps.showNormal()
    screen = QApplication.primaryScreen().availableGeometry()
    gps.move(screen.bottomRight() + QPoint(100, 100))
    assert not screen.contains(gps.frameGeometry().topLeft())
    workspace.recover_floating_panels()
    assert screen.contains(gps.frameGeometry().topLeft())
    assert gps.isFloating()
    workspace.reset_layout()
    assert not gps.isFloating()
    assert workspace.dockWidgetArea(gps) == RIGHT


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
