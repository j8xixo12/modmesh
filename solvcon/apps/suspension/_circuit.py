# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Embedded synthetic circuit lap and replay capture."""

import dataclasses
import threading
import time

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton,
    QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from tracklab import circuit
from tracklab import dashboard
from tracklab import telemetry
from tracklab import validation


class _Cancelled(Exception):
    pass


class _Lap:
    def __init__(self, setup, label, suspension=None):
        self.setup = setup
        self.label = label
        self.suspension = suspension
        self.config = None
        self.duration = None
        self.started = time.monotonic()
        self.latest = None
        self.result = None
        self.stop = threading.Event()
        self.telemetry = telemetry.Telemetry(20001)
        self.summary = None
        self.thread = threading.Thread(target=self._run, name="circuit-lap")

    def _snapshot(self, snapshot):
        if self.stop.is_set():
            raise _Cancelled()
        self.telemetry.append(snapshot)
        self.latest = time.monotonic(), snapshot

    def _lap_snapshot(self, snapshot):
        frame = self.telemetry.summary()["captured"]
        validation.check_publication(snapshot, frame, self.setup)
        self._snapshot(snapshot)

    def _run(self):
        try:
            kwargs = {"on_snapshot": self._lap_snapshot}
            if self.suspension is not None:
                kwargs["suspension"] = self.suspension
            summary = circuit.lap(self.setup, **kwargs)
            if self.stop.is_set():
                raise _Cancelled()
            if self.telemetry.summary()["overwritten"]:
                raise RuntimeError("lap exceeds telemetry capacity")
            self.summary = summary
            self.result = (
                "COMPLETE", f"Lap time {summary['lap_time_s']:.3f} s")
        except _Cancelled:
            self.result = ("FAULT", "Lap cancelled")
        except Exception as exc:
            self.result = ("FAULT", str(exc) or type(exc).__name__)


class _Maneuver(_Lap):
    def __init__(self, setup, label, suspension, commands):
        super().__init__(setup, label, suspension)
        self.commands = commands
        self.duration = len(commands) * validation.PERIOD

    def _run(self):
        try:
            trace = validation.run(
                self.setup, self.commands, on_snapshot=self._snapshot,
                suspension=self.suspension)
            if self.stop.is_set():
                raise _Cancelled()
            if self.telemetry.summary()["overwritten"]:
                raise RuntimeError("maneuver exceeds telemetry capacity")
            failures = trace.summary["health_failures"]
            if failures:
                raise RuntimeError("Health check failed: " + ", ".join(
                    failures))
            self.summary = trace.summary
            self.result = ("COMPLETE",
                           f"Duration {self.summary['end']['time']:.3f} s")
        except _Cancelled:
            self.result = ("FAULT", "Maneuver cancelled")
        except Exception as exc:
            self.result = ("FAULT", str(exc) or type(exc).__name__)


class _ManeuverDashboard(QWidget):
    def __init__(self, session, case, overrides):
        super().__init__()
        self.session = session
        layout = QVBoxLayout(self)
        self.applied = QLabel(f"Case: {case}" + overrides)
        self.applied.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setRange(0, len(session.commands))
        self.metrics = QLabel("Waiting for telemetry")
        self.metrics.setWordWrap(True)
        layout.addWidget(self.applied)
        layout.addWidget(self.progress)
        layout.addWidget(self.metrics)
        layout.addStretch()

    def update_metrics(self):
        session = self.session
        if session.latest is not None:
            snapshot = session.latest[1]
            elapsed = snapshot["time"]
            self.progress.setValue(round(elapsed / validation.PERIOD))
            self.metrics.setText(
                f"Time {elapsed:.3f} / {session.duration:.3f} s\n"
                f"Speed {snapshot['speed']:.3f} m/s\n"
                f"Minimum load {min(snapshot['fz']):.1f} N\n"
                f"Maximum travel {max(abs(x) for x in snapshot['travel']):.4f}"
                " m")
        if session.summary is not None:
            summary = session.summary
            self.metrics.setText(
                f"Final duration {summary['end']['time']:.3f} s\n"
                f"Speed range {summary['speed_range'][0]:.3f} - "
                f"{summary['speed_range'][1]:.3f} m/s\n"
                f"Minimum load {summary['min_fz']:.1f} N\n"
                f"Maximum travel {summary['max_travel_m']:.4f} m")


class CircuitPanel(QWidget):
    """Run one synthetic lap and offer its complete capture to the host."""

    replay = Signal(object, str)
    busy_changed = Signal(bool)

    def __init__(self, setup_factory, parent=None, *, maneuvers=False):
        super().__init__(parent)
        self.setup_factory = setup_factory
        self.maneuvers = maneuvers
        self._busy = False
        self.session = None
        self.dashboard = None
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        if maneuvers:
            self.case = QComboBox()
            for name in (*validation.CASES, *validation.STRESS):
                self.case.addItem(name, name)
            controls.addWidget(self.case)
            self.case.currentIndexChanged.connect(self.invalidate)
        self.run_button = QPushButton(
            "Run maneuver" if maneuvers else "Run lap")
        self.cancel_button = QPushButton("Cancel")
        self.replay_button = QPushButton(
            "Inspect run" if maneuvers else "Inspect lap")
        self.save_button = QPushButton(
            "Save run" if maneuvers else "Save lap")
        self.message = QLabel("Ready")
        self.message.setWordWrap(True)
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored,
                                   QSizePolicy.Policy.Preferred)
        for widget in (self.run_button, self.cancel_button,
                       self.replay_button, self.save_button):
            controls.addWidget(widget)
        controls.addWidget(self.message, 1)
        self.cancel_button.setEnabled(False)
        self.replay_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.run_button.clicked.connect(self.start)
        self.cancel_button.clicked.connect(self.cancel)
        self.replay_button.clicked.connect(self._replay)
        self.save_button.clicked.connect(self._save)
        self.heat = QLabel()
        self.heat.setToolTip(
            "Tread temperature and tire gauge pressure. Extra digits show "
            "small simulated changes. The thermal model is uncalibrated.")
        self.heat.setWordWrap(True)
        self.heat.setSizePolicy(QSizePolicy.Policy.Ignored,
                                QSizePolicy.Policy.Preferred)
        self.heat.hide()
        layout.addWidget(self.heat)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        layout.addWidget(self.scroll, 1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)

    def start(self):
        if self._busy:
            return
        self.invalidate()
        try:
            values = self.setup_factory()
            if len(values) == 2:
                setup, label = values
                suspension = None
            else:
                setup, label, suspension = values
            if not isinstance(label, str):
                raise TypeError("setup label must be a string")
            if self.maneuvers:
                name = self.case.currentData()
                scenario, commands = validation.scenario(name)
                options = setup.model_options()
                options.update(substeps=setup.substeps, scalar=setup.scalar,
                               schur=setup.schur)
                overrides = ""
                if name == "lock":
                    options["abs_enabled"] = False
                    overrides = " (ABS forced off)"
                elif name == "kpc":
                    options["kpc"] = True
                    overrides = " (KPC forced on)"
                scenario = dataclasses.replace(scenario, **options)
                label = f"{name}: {label}{overrides}"
                session = _Maneuver(scenario, label, suspension, commands)
                view = _ManeuverDashboard(session, name, overrides)
            else:
                session = _Lap(setup, label, suspension)
                view = dashboard.Dashboard(session)
        except Exception as exc:
            self.message.setText(f"Failed: {exc}")
            self.run_button.setText("Retry")
            return
        self.session = session
        self.dashboard = view
        self.scroll.setWidget(view)
        self.message.setText(f"Running: {label}")
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        if self.maneuvers:
            self.case.setEnabled(False)
        try:
            session.thread.start()
        except Exception as exc:
            self.cancel_button.setEnabled(False)
            self.run_button.setEnabled(True)
            if self.maneuvers:
                self.case.setEnabled(True)
            self.invalidate()
            self.message.setText(f"Failed: {exc}")
            self.run_button.setText("Retry")
            return
        self._busy = True
        self.timer.start(50)
        self.busy_changed.emit(True)

    def invalidate(self):
        """Discard a completed capture when its inputs change."""
        if self._busy:
            return
        self.session = None
        self.run_button.setText("Run maneuver" if self.maneuvers else
                                "Run lap")
        self.replay_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.heat.clear()
        self.heat.hide()
        if self.dashboard is not None:
            if hasattr(self.dashboard, "timer"):
                self.dashboard.timer.stop()
            self.scroll.takeWidget().deleteLater()
            self.dashboard = None
        self.message.setText("Ready")

    def cancel(self):
        if self.session is not None and self.session.thread.is_alive():
            self.session.stop.set()
            self.cancel_button.setEnabled(False)
            self.message.setText("Cancelling...")

    def _poll(self):
        session = self.session
        if session is None:
            return
        if session.latest is not None:
            snapshot = session.latest[1]
            tread = snapshot.get("tread_c")
            pressure = snapshot.get("tire_kpa")
            if tread is not None and pressure is not None:
                text = "  ".join(
                    f"{name} {temp:.2f} C / {kpa:.4f} kPa"
                    for name, temp, kpa in zip(
                        ("FL", "FR", "RL", "RR"), tread, pressure))
                self.heat.setText(text)
                self.heat.show()
            else:
                self.heat.hide()
        if self.maneuvers:
            self.dashboard.update_metrics()
        if session.thread.is_alive():
            return
        if not self._busy:
            return
        session.thread.join()
        self.timer.stop()
        self.cancel_button.setEnabled(False)
        self.run_button.setEnabled(True)
        self.run_button.setText("Run again" if session.summary else "Retry")
        self.message.setText(f"{session.label}: {session.result[1]}")
        self.replay_button.setEnabled(session.summary is not None)
        self.save_button.setEnabled(session.summary is not None)
        if self.maneuvers:
            self.case.setEnabled(True)
        self._busy = False
        self.busy_changed.emit(False)

    def _replay(self):
        if self.session is not None and self.session.summary is not None:
            self.replay.emit(self.session.telemetry.arrays(),
                             self.session.label)

    def _save(self):
        if self.session is None or self.session.summary is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, self.save_button.text(), "", "Telemetry archives (*.npz)")
        if not path:
            return
        if not path.lower().endswith(".npz"):
            path += ".npz"
        try:
            self.session.telemetry.save(path)
        except Exception as exc:
            self.message.setText(f"Save failed: {exc}")
        else:
            self.message.setText(f"Saved: {self.session.label}")

    def shutdown(self):
        """Stop and join the worker before destroying the parent widget."""
        self.timer.stop()
        if self.dashboard is not None:
            if hasattr(self.dashboard, "timer"):
                self.dashboard.timer.stop()
        if self.session is not None:
            self.session.stop.set()
            if self.session.thread.ident is not None:
                self.session.thread.join()
        if self._busy:
            self._poll()

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
