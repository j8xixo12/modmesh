# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""In-process MX-5 experiments inside the suspension MDI workspace."""

import dataclasses
import pathlib

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QScrollArea, QTabWidget, QVBoxLayout, QWidget,
)

from tracklab import circuit
from tracklab import fixed
from tracklab import paired
from tracklab import vehicle
from tracklab.tools import private_replay
from tracklab.tools import tune_window

from ...pilot import visual
from . import _circuit
from . import _models
from . import _simresult
from . import _simview
from . import _tirebench
from . import _vertical
from . import _window


class TrackPanel(QWidget):
    """Own the solver jobs and one read-only replay of an accepted run."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(visual.WORKSPACE_STYLE)
        self.viewer = None
        self._origin = None
        self._closed = False
        self.busy = False
        self.models = _models.ModelControls()
        self.back = QPushButton('Back to setup / log')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        top = QHBoxLayout()
        top.addWidget(self.back)
        top.addWidget(self.models.bar, 1)
        layout.addLayout(top)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self._build_pair()
        self.tabs.addTab(_window.scrollable(self.models), 'Model')
        self.bench = _tirebench.TireBench(self._specs)
        self.vertical = _vertical.VerticalBench(self._vertical_spec)
        self.tabs.addTab(_window.scrollable(self.bench), 'Tire curves')
        self.tabs.addTab(_window.scrollable(self.vertical), 'Vertical rig')
        self._build_drive()
        self._build_replay()
        self.tune.model_changed.connect(self.models.set_model)
        self.models.changed.connect(self._change_model)
        self.tune.results_available.connect(self._pair_available)
        self.tune.busy_changed.connect(self._set_busy)
        self._pair_available(False)
        QApplication.instance().aboutToQuit.connect(self.shutdown)

    def _build_pair(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        row = QHBoxLayout()
        self.local = QPushButton('Load local controls...')
        self.local.setToolTip(
            'Choose a protected frozen input folder containing commands.json '
            'and receipt.json. Keep the input and all results local.')
        self.demo = QPushButton('Synthetic demo')
        self.demo.setEnabled(False)
        self.inspect_a = QPushButton('Inspect A')
        self.inspect_b = QPushButton('Inspect B')
        self.local.clicked.connect(self._load_inputs)
        self.demo.clicked.connect(
            lambda: self._replace_inputs((fixed.demo(),)))
        self.inspect_a.clicked.connect(lambda: self._inspect_pair(0))
        self.inspect_b.clicked.connect(lambda: self._inspect_pair(1))
        row.addWidget(self.local)
        row.addWidget(self.demo)
        note = QLabel('Same pedals, steering and gear for 3.996 s. '
                      'Straight launch on flat dry asphalt.')
        note.setWordWrap(True)
        row.addWidget(note, 1)
        row.addWidget(self.inspect_a)
        row.addWidget(self.inspect_b)
        layout.addLayout(row)
        self.tune = tune_window.TuningWindow(
            (fixed.demo(),), parent=page, validate_model=self.models.validate)
        layout.addWidget(_window.scrollable(self.tune), 1)
        self.tabs.addTab(page, 'Fixed driver A/B')

    def _build_drive(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        row = QHBoxLayout()
        self.suspension = QComboBox()
        self.suspension.addItems(['A: baseline', 'B: current rates'])
        self.step = QComboBox()
        for n in (3, 12, 24):
            self.step.addItem(f'{3 / n:g} ms', n)
        self.wheels = QComboBox()
        self.wheels.addItems(['Scalar spin', 'Explicit bodies'])
        self.solver = QComboBox()
        self.solver.addItems(['Schur', 'Dense'])
        self.drive_controls = (self.suspension, self.step, self.wheels,
                               self.solver)
        for title, field in zip(('Suspension', 'RK4', 'Wheels', 'Solver'),
                                self.drive_controls, strict=True):
            row.addWidget(QLabel(title))
            row.addWidget(field)
            field.currentIndexChanged.connect(self._drive_changed)
        row.addStretch()
        layout.addLayout(row)
        self.runs = QTabWidget()
        layout.addWidget(self.runs, 1)
        self.maneuvers = _circuit.CircuitPanel(
            self._drive_setup, maneuvers=True)
        self.circuit = _circuit.CircuitPanel(self._drive_setup)
        self.runs.addTab(self.maneuvers, 'Maneuvers')
        self.runs.addTab(self.circuit, 'Closed-loop lap')
        for panel in (self.maneuvers, self.circuit):
            panel.replay.connect(self._inspect_drive)
            panel.busy_changed.connect(self._set_busy)
        self.maneuvers.case.currentIndexChanged.connect(self._case_changed)
        for spin in self.tune.fields.values():
            spin.valueChanged.connect(self._rates_changed)
        self.tabs.addTab(_window.scrollable(page), 'Drive')

    def _build_replay(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        row = QHBoxLayout()
        self.open_npz = QPushButton('Open local NPZ...')
        self.open_npz.clicked.connect(self._load_capture)
        self.title = QLabel()
        self.title.setTextFormat(Qt.PlainText)
        self.title.setWordWrap(True)
        row.addWidget(self.open_npz)
        row.addWidget(self.title, 1)
        layout.addLayout(row)
        self.replay = QScrollArea()
        self.replay.setWidgetResizable(True)
        layout.addWidget(self.replay)
        self.replay_index = self.tabs.addTab(page, 'Wheel replay')
        self._clear_replay()

    def _set_busy(self, busy):
        if self._closed:
            return
        if busy and self._origin is self.sender():
            self._clear_replay()
        self.busy = busy
        for widget in (self.back, self.local, self.models.bar,
                       *self.drive_controls):
            widget.setEnabled(not busy)
        self.demo.setEnabled(not busy and bool(self.tune.windows[0].group))
        for tabs in (self.tabs, self.runs):
            for i in range(tabs.count()):
                tabs.setTabEnabled(i, not busy or i == tabs.currentIndex())

    def _load_inputs(self):
        directory = QFileDialog.getExistingDirectory(
            self, 'Choose frozen driver controls (local only)')
        if not directory:
            return
        try:
            private_replay.protect()
            windows = fixed.load(directory)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError,
                OverflowError, AttributeError) as exc:
            QMessageBox.warning(self, 'Cannot load controls',
                                f'Inputs unchanged. {exc}')
            return
        self._replace_inputs(windows)

    def _replace_inputs(self, windows):
        self.tune.set_windows(windows)
        self.demo.setEnabled(bool(windows[0].group))
        self._clear_replay()

    def _specs(self, front):
        model = dataclasses.replace(self.models.model, stations=1)
        spec = vehicle.tire_spec(model, front)
        return {label: dict(spec, **model.with_law(law).model_options())
                for law, label in vehicle.LAWS.items()}

    def _vertical_spec(self, front):
        model = dataclasses.replace(self.models.model, stations=1)
        return {model.profile.title(): vehicle.tire_spec(model, front)}

    def _change_model(self, model):
        self.tune.set_model(model)
        self._drive_changed()
        self.bench.reload()
        self.vertical.reload()

    def _rates_changed(self):
        if self.suspension.currentIndex() == 1:
            self._drive_changed()

    def _case_changed(self):
        if self._origin is self.maneuvers:
            self._clear_replay()

    def _drive_changed(self):
        for panel in (self.circuit, self.maneuvers):
            panel.invalidate()
            if self._origin is panel:
                self._clear_replay()

    def _drive_setup(self):
        model = self.models.model
        setup = dataclasses.replace(
            circuit._ROLLING, **model.model_options(),
            scalar=self.wheels.currentIndex() == 0,
            schur=self.solver.currentIndex() == 0,
            substeps=self.step.currentData())
        b = self.suspension.currentIndex() == 1
        label = (f'{"B" if b else "A"} / {model.model_label()} / '
                 f'{self.step.currentText()} / {self.wheels.currentText()} / '
                 f'{self.solver.currentText()}')
        return setup, label, self.tune.suspension() if b else paired.BASE

    def _pair_available(self, available):
        self.inspect_a.setEnabled(available)
        self.inspect_b.setEnabled(available)
        if not available and self._origin is self.tune:
            self._clear_replay()

    def _inspect_pair(self, index):
        if not self.tune.save.isEnabled():
            return
        capture = self.tune.captures[index]
        name = (f'{self.tune.source.currentText()} / {"AB"[index]} / '
                f'{capture.model.model_label()} / '
                f'{self.tune.method.currentText()}')
        if self.tune.verification is not None:
            passed = self.tune.verification["passed"]
            name += ' / Checks passed' if passed else ' / Checks FAILED'
        self._inspect(capture.telemetry.arrays(), name, self.tune,
                      self.tune.view.slider.value())

    def _inspect_drive(self, arrays, name):
        self._inspect(arrays, name, self.sender())

    def _inspect(self, arrays, name, origin, index=0):
        try:
            result = _simresult.convert(arrays)
        except ValueError as exc:
            QMessageBox.warning(self, 'Invalid simulation', str(exc))
            return
        self._show_capture(result, name, origin, index)

    def _load_capture(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Open local simulation', '', 'Telemetry (*.npz)')
        if not path:
            return
        try:
            result = _simresult.load_local(path)
        except (ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, 'Cannot open simulation', str(exc))
            return
        self._show_capture(result, f'Local capture: {pathlib.Path(path).name}',
                           None, 0)

    def _show_capture(self, result, name, origin, index):
        view = _simview.SimulationWindow(result, name, self, embedded=True)
        view._frame(index)
        self._clear_replay()
        self.title.setText(name)
        self.viewer = view
        self._origin = origin
        self.replay.setWidget(view)
        self.tabs.setCurrentIndex(self.replay_index)
        view.setFocus()

    def _clear_replay(self):
        if self.viewer is not None:
            self.viewer.timer.stop()
            self.replay.takeWidget().deleteLater()
            self.viewer = None
            self._origin = None
        self.title.setText('Inspect either car after a comparison, a '
                           'completed drive or a saved telemetry archive.')

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        self.tune.shutdown()
        self.circuit.shutdown()
        self.maneuvers.shutdown()
        self._clear_replay()

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
