# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Dock layout shared by the suspension analysis views."""

from os.path import join

from PySide6.QtCore import QByteArray, QEvent, QSettings, Qt
from PySide6.QtWidgets import QApplication, QDockWidget, QMainWindow

from ...config import Config


class _PanelDock(QDockWidget):
    def event(self, event):
        title_click = (
            event.type() == QEvent.Type.NonClientAreaMouseButtonDblClick
        )
        if event.type() == QEvent.Type.MouseButtonDblClick:
            widget = self.widget()
            title_click = (widget is not None
                           and event.position().y() < widget.geometry().top())
        if title_click and event.button() == Qt.MouseButton.LeftButton:
            if not self.isFloating():
                self.setFloating(True)
            if self.isMaximized():
                self.showNormal()
            else:
                self.showMaximized()
            event.accept()
            return True
        return super().event(event)


class Workspace(QMainWindow):
    """An embeddable dock host with its own layout and panel menu.

    Register the panel widgets, then call :meth:`finish` before displaying
    the workspace. The widgets retain ownership of their analysis state.
    """

    _PRESETS = {
        "Overview": (("Segment", "Setup"), ("GPS", "Results")),
        "Telemetry": (("Segment", "GPS"), ("G-G", "Analysis", "Results")),
        "Suspension": (("Setup", "Segment"), ("Wheels", "Results")),
        "Tire Analysis": (("Wheels", "G-G"), ("Analysis", "Results")),
    }
    _STATE_VERSION = 1

    def __init__(self, parent=None):
        super().__init__(parent)
        if parent is not None:
            self.setWindowFlags(Qt.WindowType.Widget)
        self.setDockOptions(
            self.dockOptions() | QMainWindow.DockOption.AllowNestedDocks
        )
        self._docks = {}
        self._finished = False
        self._suspended_floating = set()
        self._settings = QSettings(
            join(Config.config_home(), "suspension-workspace.ini"),
            QSettings.Format.IniFormat,
        )

        bar = self.menuBar()
        bar.setNativeMenuBar(False)
        self._panels = bar.addMenu("Panels")
        layout = bar.addMenu("Layout")
        presets = layout.addMenu("Presets")
        for name in self._PRESETS:
            action = presets.addAction(name)
            action.triggered.connect(
                lambda checked=False, name=name: self.apply_preset(name)
            )
        layout.addAction("Save Layout", self.save_layout)
        layout.addAction("Reset Layout", self.reset_layout)
        layout.addAction("Recover Floating Panels",
                         self.recover_floating_panels)

        QApplication.instance().screenRemoved.connect(
            self.recover_floating_panels, Qt.ConnectionType.QueuedConnection
        )

    def add_panel(self, name, widget):
        """Register a named widget and add its reopen action to Panels."""
        if self._finished:
            raise RuntimeError("Register all workspace panels before finish()")
        if name in self._docks:
            raise ValueError(f"Workspace panel already exists: {name}")
        dock = _PanelDock(name, self)
        dock.setObjectName(f"suspension-workspace-{name}")
        dock.setWidget(widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self._panels.addAction(dock.toggleViewAction())
        self._docks[name] = dock

    def show_panel(self, name):
        """Reopen a closed panel or select it in its tab group."""
        dock = self._docks[name]
        if dock.isFloating() and not self.isVisible():
            self._suspended_floating.add(dock)
            return
        dock.show()
        self.recover_floating_panels()
        dock.raise_()

    def finish(self):
        """Set the default arrangement and restore the saved layout, if any."""
        if self._finished:
            return
        self.reset_layout()
        state = self._settings.value("layout")
        if (isinstance(state, QByteArray)
                and not self.restoreState(state, self._STATE_VERSION)):
            self.reset_layout()
        self._finished = True
        self.recover_floating_panels()
        if not self.isVisible():
            self._hide_floating_panels()

    def apply_preset(self, name):
        """Arrange the registered panels using a named preset."""
        left, right = self._PRESETS[name]
        self._suspended_floating.clear()
        for dock in self._docks.values():
            if dock.isFloating():
                dock.setWindowState(Qt.WindowState.WindowNoState)
                dock.setFloating(False)
            self.removeDockWidget(dock)

        areas = ((Qt.DockWidgetArea.LeftDockWidgetArea, left),
                 (Qt.DockWidgetArea.RightDockWidgetArea, right))
        for area, names in areas:
            docks = [self._docks[key] for key in names if key in self._docks]
            for dock in docks:
                self.addDockWidget(area, dock)
                if dock is not docks[0]:
                    self.tabifyDockWidget(docks[0], dock)
                dock.show()
            if docks:
                docks[0].raise_()
        for key, dock in self._docks.items():
            if key not in left and key not in right:
                self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
                dock.hide()

    def reset_layout(self):
        """Return to the Overview layout."""
        self.apply_preset("Overview")

    def save_layout(self):
        """Persist the arrangement of this workspace's docks."""
        if self._finished and not self._suspended_floating:
            self._settings.setValue("layout",
                                    self.saveState(self._STATE_VERSION))
            self._settings.sync()

    def recover_floating_panels(self):
        """Bring floating panels with inaccessible title bars onto a screen."""
        app = QApplication.instance()
        primary = app.primaryScreen()
        if primary is None:
            return
        screens = app.screens()
        for dock in self._docks.values():
            if not dock.isFloating():
                continue
            origin = dock.frameGeometry().topLeft()
            if any(screen.availableGeometry().contains(origin)
                   for screen in screens):
                continue
            if dock.isVisible() and dock.isMaximized():
                dock.showNormal()
            available = primary.availableGeometry()
            dock.resize(dock.size().boundedTo(available.size()))
            dock.move(available.topLeft())

    def showEvent(self, event):
        super().showEvent(event)
        for dock in self._suspended_floating:
            dock.show()
        self._suspended_floating.clear()
        if self._finished:
            self.recover_floating_panels()

    def hideEvent(self, event):
        self.save_layout()
        self._hide_floating_panels()
        super().hideEvent(event)

    def _hide_floating_panels(self):
        # Floating docks are windows and can outlive the embedded host's hide.
        for dock in self._docks.values():
            if dock.isFloating() and not dock.isHidden():
                self._suspended_floating.add(dock)
                dock.hide()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
