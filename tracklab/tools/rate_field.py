"""Suspension rate as a percentage of the baseline car."""

import math
import sys

from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox, QToolTip

from tracklab.tools.tune_settings import factor_from_percent


class RateField(QDoubleSpinBox):
    def __init__(self, key, factor=1.0):
        super().__init__()
        self.setDecimals(2)
        self.setRange(0.01 if key.endswith("_spring") else 0,
                      sys.float_info.max)
        self.setKeyboardTracking(False)
        self.setSingleStep(5)
        self.setSuffix(" %")
        self.setAccessibleName(f"B {key.replace('_', ' ')} percent")
        self.setMaximumWidth(self.fontMetrics().horizontalAdvance(
            "000000.00 %") + 42)
        self.setValue(100 * factor)

    def factor(self):
        return factor_from_percent(self.value())

    def validate(self, text, pos):
        state, clean, cursor = super().validate(text, pos)
        if state == QValidator.State.Acceptable:
            number = clean.removesuffix(self.suffix()).strip()
            value, ok = self.locale().toDouble(number)
            if (ok and math.isfinite(value)
                    and round(100 * factor_from_percent(value), 2) == value):
                return state, clean, cursor
        # Reject the whole edit on commit. Dropping '-' would turn -10 into 10.
        return QValidator.State.Intermediate, text, pos

    def fixup(self, text):
        previous = self.textFromValue(self.value()) + self.suffix()
        rule = "positive" if self.minimum() else "nonnegative"
        QToolTip.showText(
            self.mapToGlobal(self.rect().bottomLeft()),
            f"Kept {previous}. Enter a {rule} percentage with up to "
            "two decimal places.", self)
        return previous


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
