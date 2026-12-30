"""Local suspension controls for the paired telemetry viewer."""

import math
from pathlib import Path
import secrets

from PySide6.QtCore import QSignalBlocker, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QLayout, QPlainTextEdit, QPushButton,
    QScrollArea, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

from tracklab import paired
from tracklab.geometry import vehicle_model
from tracklab.pairview import PairView
from tracklab.tools import tune_settings
from tracklab.tools.alignment_fields import AlignmentFields
from tracklab.tools.driver_plot import DriverPlot
from tracklab.tools.rate_field import RateField
from tracklab.vehicle import Setup, Suspension


_STYLE = """
QWidget { background: #0c1520; color: #edf4fa; font-size: 14px; }
QFrame#panel { background: #152332; border-radius: 9px; }
QLabel { background: transparent; }
QLabel#title { font-size: 23px; font-weight: bold; }
QLabel#caption { color: #a8bdd1; font-size: 13px; }
QLabel#value { font-weight: bold; color: #ffbd75; }
QLabel#status { color: #a8bdd1; font-size: 13px; }
QLabel#status[verdict="pass"] { color: #59d6c0; }
QLabel#status[verdict="fail"] { color: #ff9f80; font-weight: bold; }
QToolTip { color: #edf4fa; background: #203246; border: 1px solid #40556c; }
QComboBox, QDoubleSpinBox, QPushButton {
    padding: 5px 6px; border: 1px solid #40556c;
    background: #203246; border-radius: 4px; }
QPushButton:hover, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: #59d6c0; }
QPushButton#run { background: #59d6c0; color: #0c1520; font-weight: bold; }
QPushButton#statusDetails { padding: 1px 6px; }
QPushButton:disabled, QPushButton#run:disabled {
    background: #203246; color: #8b9cad; }
QCheckBox::indicator:unchecked {
    width: 12px; height: 12px; border: 1px solid #a8bdd1; border-radius: 2px; }
QSlider::groove:horizontal { height: 5px; background: #40556c; }
QSlider::handle:horizontal {
    background: #59d6c0; margin: -4px 0; width: 12px; border-radius: 5px; }
"""
_METRICS = (
    ("Rear R-L, N", "rear_load_rms_n", 1),
    ("Front R-L, N", "front_load_rms_n", 1),
    ("Roll, deg", "roll_rms_deg", 3),
    ("Pitch, deg", "pitch_rms_deg", 3),
    ("Yaw, deg/s", "yaw_rms_dps", 3),
    ("Front, mm", "front_peak_travel_mm", 2),
    ("Rear, mm", "rear_peak_travel_mm", 2),
)
_PRESETS = (("Rear bar +25%", paired.REAR_BAR),
            ("Front spring +20%", paired.FRONT_SPRING),
            ("Same as A", paired.BASE))


def _label(text, role="caption"):
    label = QLabel(text)
    label.setObjectName(role)
    return label


class _Status(QLabel):
    """Keep the complete status even when the available line is narrow."""

    def __init__(self):
        super().__init__()
        self._message = ""
        self.setObjectName("status")
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def setText(self, text):
        self._message = text
        self.setToolTip(text)
        self._update_display()

    def text(self):
        return self._message

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_display()

    def _update_display(self):
        line = " ".join(self._message.split())
        display = self.fontMetrics().elidedText(
            line, Qt.TextElideMode.ElideRight, self.contentsRect().width())
        super().setText(display)


class _Comparison(PairView):
    """Align the shared driver's commands with the two suspension responses."""

    def __init__(self):
        super().__init__()
        self.driver = DriverPlot()
        self.driver.setAccessibleName("Shared driver inputs")
        self.driver.setToolTip("Click or drag to inspect both cars here.")
        self.driver.seek.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.driver.set_index)
        layout = self.layout()
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(2)
        layout.insertWidget(layout.indexOf(self.slider), self.driver)
        self.note.setText("Commands are held over each interval. The cursor "
                          "reads the interval just ended.")
        self.note.setToolTip(self.note.text())
        self.note.hide()

    def set_results(self, a, b):
        super().set_results(a, b)
        self.driver.set_commands(a)

    def clear(self):
        super().clear()
        self.driver.clear()

    def _refresh(self, *args):
        super()._refresh(*args)
        if self._results is None:
            return
        i = self.slider.value()
        if i == 0:
            self.commands.setText("Launch: no driver command applied yet.")
            return
        data = self._results[0]
        self.commands.setText(
            f"Handwheel {data['steer_rad'][i] * 180 / math.pi:+.1f} deg   "
            f"Gas {data['throttle'][i]:.1%}   Brake {data['brake'][i]:.1%}   "
            f"Gear {data['gear'][i]:g}   Clutch {data['clutch'][i]:.0%} "
            "engaged")


class _Solve(QThread):
    """Only the GUI thread owns widgets; each run has a fresh native car."""

    progress = Signal(int)

    def __init__(self, parent, request, cached):
        super().__init__(parent)
        self.request = request
        self.window = parent.windows[request[0]]
        self.model = parent.model
        self.baseline = cached
        self.result = None
        self.error = None
        self.verification = None

    def run(self):
        try:
            _, factors, level = self.request
            cancel = self.isInterruptionRequested
            if level == "verify":
                self.result, self.verification = paired.verified_pair(
                    self.window, factors, cancel=cancel, model=self.model,
                    progress=self.progress.emit)
            else:
                self.result = paired.pair(
                    self.window, factors, level,
                    baseline=self.baseline, cancel=cancel, model=self.model)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class TuningWindow(QWidget):
    """Keep the applied preview separate from pending control changes."""

    model_changed = Signal(object)
    busy_changed = Signal(bool)
    results_available = Signal(bool)
    suspension_changed = Signal()

    def __init__(self, windows, index=0, factors=paired.REAR_BAR, level=3,
                 *, model=Setup(), parent=None, validate_model=None):
        super().__init__(parent)
        self.windows = windows
        self.model = model
        self.validate_model = validate_model
        self.job = self.applied = self.captures = None
        self.verification = None
        self.closing = False
        self.stopping = False
        self.setWindowTitle("TrackLab | Fixed driver | Suspension A/B")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Ignored)
        self.setStyleSheet(_STYLE)
        self.resize(1180, 680)
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QLayout.SetNoConstraint)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(4)
        top = QHBoxLayout()
        top.addWidget(_label("Suspension A/B", "title"))
        top.addStretch()
        self.source = QComboBox()
        self._populate(index)
        self.method = QComboBox()
        self.method.addItem("1 ms | Scalar", 3)
        self.method.addItem("0.125 ms | Explicit", 24)
        self.method.addItem("Verify | 3 step sizes", "verify")
        self.method.setToolTip("Verify checks each car at 1, 0.25 and "
                               "0.125 ms and displays the 0.125 ms runs.")
        self.method.setCurrentIndex(self.method.findData(level))
        self.inputs = QCheckBox("Inputs")
        self.inputs.setChecked(True)
        self.inputs.setToolTip("Show steering and both pedal histories.")
        self.restore = QPushButton("Restore...")
        self.restore.setToolTip("Load settings from a local A/B folder and "
                                "recalculate both cars.")
        self.restore.clicked.connect(self._restore)
        self.save = QPushButton("Save A/B...")
        self.save.clicked.connect(self._save)
        self.save.setEnabled(False)
        self.cancel = QPushButton("Cancel run")
        self.cancel.clicked.connect(self._cancel)
        self.cancel.hide()
        for control in (self.inputs, self.source, self.method, self.restore,
                        self.save, self.cancel):
            top.addWidget(control)
        layout.addLayout(top)
        body = QHBoxLayout()
        self.panel = QFrame()
        self.panel.setObjectName("panel")
        side = QVBoxLayout(self.panel)
        side.setContentsMargins(10, 5, 10, 5)
        side.setSpacing(3)
        self.caption = QLabel()
        self.caption.setWordWrap(True)
        side.addWidget(self.caption)
        self._rates(side, factors)
        self._base_rates()
        self.compare = QPushButton("Run comparison")
        self.compare.setObjectName("run")
        self.compare.clicked.connect(self.start)
        self._measures(side)
        self.side_scroll = QScrollArea()
        self.side_scroll.setWidgetResizable(True)
        self.side_scroll.setFrameShape(QFrame.NoFrame)
        self.side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.side_scroll.setWidget(self.panel)
        self.side_scroll.setMinimumWidth(360)
        controls = QVBoxLayout()
        controls.setSpacing(3)
        controls.addWidget(self.side_scroll, 1)
        controls.addWidget(self.compare)
        body.addLayout(controls)
        self.view = _Comparison()
        self.inputs.toggled.connect(self.view.driver.setVisible)
        self.view.channel.setCurrentText("Rear load R-L (N)")
        body.addWidget(self.view, 1)
        layout.addLayout(body, 1)
        status_row = QHBoxLayout()
        self.status = _Status()
        status_row.addWidget(self.status, 1)
        self.status_details = QPushButton("Status details...")
        self.status_details.setObjectName("statusDetails")
        self.status_details.clicked.connect(self._status_details)
        status_row.addWidget(self.status_details)
        layout.addLayout(status_row)
        self.source.currentIndexChanged.connect(self._changed)
        self.method.currentIndexChanged.connect(self._changed)
        self._changed()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "view"):
            compact = event.size().height() < 600
            self.view.note.setVisible(not compact)
            self.view.driver.setToolTip(
                "Click or drag to inspect both cars here. "
                + self.view.note.text())

    def heightForWidth(self, width):
        return self.minimumSizeHint().height()

    def _populate(self, index):
        self.source.blockSignals(True)
        self.source.clear()
        count = len(self.windows)
        if self.windows[0].group:
            self.source.addItems([f"Local CAN   {i + 1:02} / {count}"
                                  for i in range(count)])
        else:
            self.source.addItem("Synthetic demo")
        self.source.setCurrentIndex(index)
        self.source.blockSignals(False)

    def set_windows(self, windows):
        """Replace the input source, invalidating every cached trajectory."""
        if self.job or not windows:
            raise ValueError("cannot replace inputs")
        self.applied = self.captures = self.verification = None
        self.view.clear()
        self.windows = windows
        self._populate(0)
        self._changed()

    def set_model(self, model):
        if model != self.model:
            self.model = model
            self._base_rates()
            self._changed()
            self.model_changed.emit(model)

    def _base_rates(self):
        model = vehicle_model(self.model.profile)
        self.caption.setText(f"A: {self.model.model_label()}\nB: edits to A")
        self.caption.setToolTip("\n".join(
            f"{k}: {v}" for k, v in self.model.model_options().items()))
        self.base = {}
        for axle in ("front", "rear"):
            corner = getattr(model, axle)
            self.base[axle + "_spring"] = corner.spring_k / 1000, "N/mm"
            self.base[axle + "_damper"] = corner.spring_c / 1000, "N s/mm"
            self.base[axle + "_bar"] = corner.arb["k"], "N m/rad"
        self.alignment.set_baseline(model)

    def _rates(self, side, factors):
        self.preset = QComboBox()
        self.preset.addItems([name for name, _ in _PRESETS] + ["Custom"])
        self.preset.activated.connect(self._preset)
        side.addWidget(self.preset)
        rates = QWidget()
        grid = QGridLayout(rates)
        grid.setContentsMargins(4, 3, 4, 3)
        grid.setVerticalSpacing(2)
        self.fields = {}
        for col, axle in enumerate(("front", "rear"), 1):
            grid.addWidget(_label(axle.title()), 0, col, Qt.AlignCenter)
            for i, name in enumerate(("spring", "damper", "bar"), 1):
                if col == 1:
                    grid.addWidget(QLabel(name.title()), i, 0)
                key = f"{axle}_{name}"
                field = RateField(key, getattr(factors, key))
                field.setButtonSymbols(RateField.ButtonSymbols.PlusMinus)
                field.valueChanged.connect(self._suspension_changed)
                self.fields[key] = field
                grid.addWidget(field, i, col)
        grid.addWidget(_label("Rates are % of A. Only springs must be > 0%."),
                       4, 0, 1, 3)
        self.alignment = AlignmentFields(factors)
        self.alignment.changed.connect(self._suspension_changed)
        self.edits = QTabWidget()
        self.edits.addTab(rates, "Rates")
        self.edits.addTab(self.alignment, "Alignment")
        side.addWidget(self.edits)

    def _measures(self, side):
        side.addStretch()
        side.addWidget(_label("Scores: 0.501 to 3.996 s"))
        grid = QGridLayout()
        grid.setVerticalSpacing(1)
        for i, title in enumerate(("RMS", "A", "B", "B - A")):
            grid.addWidget(_label(title), 0, i,
                           Qt.AlignRight if i else Qt.AlignLeft)
        self.cells = {}
        i = 0
        for title, key, _ in _METRICS:
            i += 1
            if key == "front_peak_travel_mm":
                grid.addWidget(_label("Peak travel relative to launch"),
                               i, 0, 1, 4)
                i += 1
            grid.addWidget(QLabel(title), i, 0)
            self.cells[key] = []
            for col in range(1, 4):
                cell = _label("...", "value" if col == 3 else "")
                cell.setMinimumWidth(cell.fontMetrics().horizontalAdvance(
                    "+000.000"))
                cell.setAlignment(Qt.AlignRight)
                grid.addWidget(cell, i, col)
                self.cells[key].append(cell)
        side.addLayout(grid)
        side.addStretch()
        side.addWidget(_label("R-L = right minus left wheel load"))

    def _values(self):
        return (self.source.currentIndex(), self.suspension(),
                self.method.currentData())

    def suspension(self):
        return Suspension(**{k: v.factor() for k, v in self.fields.items()},
                          **self.alignment.values())

    def _set_suspension(self, factors):
        previous = self.suspension()
        for key, field in self.fields.items():
            with QSignalBlocker(field):
                field.setValue(100 * getattr(factors, key))
        self.alignment.set_suspension(factors)
        self._changed()
        if previous != self.suspension():
            self.suspension_changed.emit()

    def _preset(self, index):
        if 0 <= index < len(_PRESETS):
            self._set_suspension(_PRESETS[index][1])
        else:
            self._changed()

    def _suspension_changed(self):
        self._changed()
        self.suspension_changed.emit()

    def _status(self, message, verdict=""):
        self.status.setProperty("verdict", verdict)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        self.status.setText(message)

    def _status_details(self):
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.setWindowTitle("Status details")
        dialog.resize(650, 300)
        layout = QVBoxLayout(dialog)
        details = QPlainTextEdit()
        details.setReadOnly(True)
        details.setAccessibleName("Full status message")
        details.setPlainText(self.status.text())
        layout.addWidget(details)
        dialog.show()

    def _changed(self):
        pending = self._values()
        factors = pending[1]
        self.preset.setCurrentIndex(next(
            (i for i, (_, v) in enumerate(_PRESETS) if v == factors),
            len(_PRESETS)))
        for key, field in self.fields.items():
            value, unit = self.base[key]
            field.setToolTip(f"A: {value:.5g} {unit}\n"
                             f"B: {value * field.factor():.5g} {unit}")
        if self.job:
            return
        current = (self.applied == pending
                   and self.captures[0].model == self.model)
        self.save.setEnabled(current)
        if current and self.verification:
            if self.verification["passed"]:
                self._status("A and B passed all numerical checks. Showing "
                             "0.125 ms results. Research model on flat dry "
                             "asphalt.", "pass")
            else:
                details = "; ".join(self.verification["failures"])
                self._status("Numerical check failed. Showing 0.125 ms: "
                             + details, "fail")
        elif current:
            self._status("Matched launch and controls. Flat dry asphalt. "
                         "Select Verify to check the numerical accuracy "
                         "of both setups.")
        else:
            self._status(
                "Pending changes. Run comparison to update the results.")
        self._show_results(current)

    def _show_results(self, visible):
        self.results_available.emit(visible)
        self.view.setEnabled(visible)
        self.view.readout.setVisible(visible)
        self.view.commands.setVisible(visible)
        for cells in self.cells.values():
            for cell in cells:
                cell.setVisible(visible)
        self.panel.layout().invalidate()
        self.side_scroll.setMinimumWidth(max(
            360, self.panel.sizeHint().width()
            + self.side_scroll.verticalScrollBar().sizeHint().width() + 4))

    def start(self, *, reuse=True):
        if self.job is not None or self.closing:
            return
        request = self._values()
        index, _, level = request
        cached = None
        if (reuse and level != "verify" and self.applied
                and self.applied[0] == index and self.applied[2] == level
                and self.captures[0].model == self.model):
            cached = self.captures[0]
        self.job = _Solve(self, request, cached)
        self.job.finished.connect(self._complete)
        self.job.progress.connect(self._progress)
        for widget in (self.panel, self.compare, self.source, self.method,
                       self.restore, self.save):
            widget.setEnabled(False)
        self.save.hide()
        self.cancel.setEnabled(True)
        self.cancel.show()
        self._show_results(False)
        self._status("Running fixed controls. Results pending...")
        self.busy_changed.emit(True)
        self.job.start()

    def _cancel(self):
        if self.job and not self.stopping:
            self.stopping = True
            self.cancel.setEnabled(False)
            self.job.requestInterruption()
            self._status("Stopping after the current step...")

    def _progress(self, n):
        if self.job and not self.stopping:
            self._status(f"Checking both cars at {3 / n:g} ms.")

    def _complete(self):
        job, self.job = self.job, None
        if job is None:
            return
        job.wait()
        job.deleteLater()
        self.busy_changed.emit(False)
        if self.closing:
            self.close()
            return
        self.cancel.hide()
        self.save.show()
        for widget in (self.panel, self.compare, self.source, self.method,
                       self.restore):
            widget.setEnabled(True)
        if self.stopping:
            self.stopping = False
            self._changed()
            self.status.setText("Run cancelled. " + self.status.text())
            return
        if job.error:
            self.applied = self.captures = self.verification = None
            self.view.clear()
            self._changed()
            self._status("Comparison failed: " + job.error, "fail")
            return
        a, b = (c.telemetry.arrays() for c in job.result)
        previous = self.view.slider.value() if self.applied else 666
        self.view.set_results(a, b)
        self.view.slider.setValue(previous)
        self.captures = job.result
        self.verification = job.verification
        self.applied = job.request
        x, y = paired.measures(a), paired.measures(b)
        for _, key, digits in _METRICS:
            left, right, delta = self.cells[key]
            left.setText(f"{x[key]:.{digits}f}")
            right.setText(f"{y[key]:.{digits}f}")
            delta.setText(f"{y[key] - x[key]:+.{digits}f}")
        self._changed()

    def _restore(self):
        directory = QFileDialog.getExistingDirectory(
            self, "Select a saved A/B comparison to recalculate")
        if not directory:
            return
        try:
            index, factors, level, model = tune_settings.restore(
                directory, self.windows, with_model=True)
            tune_settings.check_precision(factors)
            if self.validate_model is not None:
                self.validate_model(model)
        except (ValueError, OSError, RuntimeError) as exc:
            self._status(f"Could not restore. Settings unchanged: {exc}",
                         "fail")
            return
        self.set_model(model)
        self.source.setCurrentIndex(index)
        self.method.setCurrentIndex(self.method.findData(level))
        self._set_suspension(factors)
        self.start(reuse=False)

    def _save(self):
        parent = QFileDialog.getExistingDirectory(
            self, "Choose a private parent for a new comparison directory")
        if not parent:
            return
        folder = Path(parent) / ("tracklab-pair-" + secrets.token_hex(4))
        try:
            paired.save_pair(folder, *self.captures,
                             verification=self.verification)
        except (ValueError, OSError) as exc:
            self._status("Could not save pair: " + str(exc), "fail")
        else:
            self._changed()
            self.status.setText(f"Saved {folder.name} locally. "
                                + self.status.text())

    def shutdown(self):
        """A parent can be destroyed without delivering a child close event."""
        self.closing = True
        if self.job is not None:
            job = self.job
            job.requestInterruption()
            job.wait()
            self.job = None
            job.deleteLater()

    def closeEvent(self, event):
        if self.job is not None:
            self.closing = True
            self._cancel()
            event.ignore()
        else:
            super().closeEvent(event)


def show(windows, index, factors, level, *, model=Setup()):
    app = QApplication.instance() or QApplication([])
    if app.platformName() in ("minimal", "offscreen"):
        raise ValueError("viewer needs a display; use --save for headless A/B")
    widget = TuningWindow(windows, index, factors, level, model=model)
    widget.show()
    QTimer.singleShot(0, widget.start)
    try:
        return app.exec()
    finally:
        widget.shutdown()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
