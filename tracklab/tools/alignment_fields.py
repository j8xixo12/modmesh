"""Shared editor for TrackLab's signed design alignment deltas."""

import math

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QDoubleSpinBox, QGridLayout, QLabel, QWidget

from tracklab.vehicle import ALIGNMENT_LIMITS


_ROWS = (
    ("front_camber", "Front camber", "wheel top outward"),
    ("rear_camber", "Rear camber", "wheel top outward"),
    ("caster", "Front caster", "steering axis top rearward"),
    ("front_toe", "Front toe", "toe-in per wheel"),
    ("rear_toe", "Rear toe", "toe-in per wheel"),
)


class _Delta(QDoubleSpinBox):
    def textFromValue(self, value):
        text = super().textFromValue(value)
        return self.locale().positiveSign() + text if value > 0 else text


class AlignmentFields(QWidget):
    changed = Signal()

    def __init__(self, suspension):
        super().__init__()
        self.fields = {}
        self._angles = {}
        self._baseline = {}
        grid = QGridLayout(self)
        grid.setContentsMargins(4, 3, 4, 3)
        grid.setVerticalSpacing(2)
        for col, title in enumerate(("Design [deg]", "A", "B - A", "B")):
            grid.addWidget(QLabel(title), 0, col)
        for row, (key, name, positive) in enumerate(_ROWS, 1):
            delta = _Delta()
            delta.setDecimals(2)
            delta.setRange(*ALIGNMENT_LIMITS[key])
            delta.setSingleStep(0.05)
            delta.setKeyboardTracking(False)
            delta.setAccessibleName(f"B minus A {name.lower()} in degrees")
            delta.setToolTip(f"Positive: {positive}.")
            delta.setValue(getattr(suspension, key))
            delta.valueChanged.connect(self._edited)
            self.fields[key] = delta
            baseline, result = QLabel(), QLabel()
            self._angles[key] = baseline, result
            label = QLabel(name)
            label.setBuddy(delta)
            for col, widget in enumerate((label, baseline, delta, result)):
                grid.addWidget(widget, row, col)
        signs = QLabel("Positive: camber wheel top out, caster axis top "
                       "rearward, toe-in per wheel.")
        signs.setWordWrap(True)
        grid.addWidget(signs, len(_ROWS) + 1, 0, 1, 4)

    def values(self):
        return {key: field.value() for key, field in self.fields.items()}

    def set_suspension(self, suspension):
        for key, field in self.fields.items():
            with QSignalBlocker(field):
                field.setValue(getattr(suspension, key))
        self._update()

    def set_baseline(self, model):
        for axle in ("front", "rear"):
            sx, sy, sz = getattr(model, axle).spin_axis
            self._baseline[f"{axle}_camber"] = math.degrees(
                math.atan2(-sz, math.hypot(sx, sy)))
            self._baseline[f"{axle}_toe"] = math.degrees(math.atan2(sx, sy))
        lower, upper = model.front.kingpin_joints()
        dx, _, dz = model.front.hp[upper] - model.front.hp[lower]
        self._baseline["caster"] = math.degrees(math.atan2(-dx, dz))
        self._update()

    def description(self):
        return [f"{name.lower()} {self.fields[key].value():+.2f} deg"
                for key, name, _ in _ROWS if self.fields[key].value()]

    def _update(self):
        for key, angle in self._baseline.items():
            baseline, result = self._angles[key]
            baseline.setText(f"{angle:+.2f}")
            result.setText(f"{angle + self.fields[key].value():+.2f}")

    def _edited(self):
        self._update()
        self.changed.emit()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
