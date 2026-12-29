# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Shared dry-asphalt settings for the forward vehicle and tire rigs."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from tracklab import vehicle


def _note(text):
    label = QLabel(text)
    label.setWordWrap(True)
    return label


class ModelControls(QWidget):
    """The host keeps the main selectors visible above all task pages."""

    changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._loading = True
        self.spins = {}
        self.flags = {}
        self.bar = QWidget(self)
        top = QHBoxLayout(self.bar)
        top.setContentsMargins(0, 0, 0, 0)
        self.profile = QComboBox()
        for name in ('hybrid', 'street', 'cup'):
            self.profile.addItem(name.title(), name)
        self.law = QComboBox()
        for key, label in vehicle.LAWS.items():
            self.law.addItem(label, key)
        self.stations = QComboBox()
        for count in (1, 3, 9):
            self.stations.addItem(f'{count} pt', count)
        for label, field in (('MX-5 research', self.profile),
                             ('Tires', self.law), ('Contact', self.stations)):
            top.addWidget(QLabel(label))
            top.addWidget(field)
            field.currentIndexChanged.connect(self._edited)
        self.thermal = self._flag('thermal', 'Tire heat')
        self.thermal.setToolTip(
            'Couple tread, carcass, gas, inflation and wear to each wheel.')
        top.addWidget(self.thermal)
        top.addStretch()

        layout = QVBoxLayout(self)
        layout.addWidget(_note(
            'These settings apply to both suspensions, the maneuvers and the '
            'lap. The research chassis uses synthetic hardpoints. The vehicle '
            'and CSV selected in Setup / Log replay keep their own settings.'))
        grid = QGridLayout()
        layout.addLayout(grid)
        chassis = QGroupBox('Vehicle')
        grid.addWidget(chassis, 0, 0)
        form = QFormLayout(chassis)
        for key, title in (('abs_enabled', 'ABS'), ('kpc', 'KPC'),
                           ('lsd', 'Limited-slip differential'),
                           ('elastic_clutch', 'Elastic driveline')):
            form.addRow(self._flag(key, title))
        self._number(form, 'bias', 'Front brake fraction', 0, 1, 0.01)
        form.addRow(_note(
            'Hybrid: street mass and tires with candidate Cup suspension. '
            'Cup also changes mass and tire properties.'))

        patch = QGroupBox('Rolling contact')
        grid.addWidget(patch, 1, 0)
        form = QFormLayout(patch)
        form.addRow(self._flag('effective_radius', 'Effective rolling radius'))
        form.addRow(self._flag('rim', 'Rim spring'))
        self._number(form, 'length_x', 'Relaxation X', 0.01, 2, 0.01, ' m')
        self._number(form, 'length_y', 'Relaxation Y', 0.01, 2, 0.01, ' m')
        self._number(form, 'rolling', 'Rolling resistance', 0, 0.1, 0.001)
        self._number(form, 'camber', 'Camber gain', 0, 0.5, 0.005)
        self._number(form, 'trail', 'Pneumatic trail', 0, 0.2, 0.001, ' m')
        form.addRow(_note(
            '1 point, 3 across the tread or a 3 x 3 patch. The rim spring '
            'acts below 75% of free radius. The separate vertical rig uses '
            'prescribed road heights and a discrete damper.'))

        self.heat_box = QGroupBox('Tire heat | uncalibrated')
        grid.addWidget(self.heat_box, 0, 1)
        form = QFormLayout(self.heat_box)
        for key, title in (('tire_c', 'Initial temperature'),
                           ('ambient_c', 'Air'), ('road_c', 'Road')):
            self._number(form, key, title, -20, 120, 1, ' C', 2)
        self._number(form, 'cold_kpa', 'Cold gauge', 100, 350, 5, ' kPa', 2)
        form.addRow(_note(
            'Cold pressure is specified at air temperature. Heat from slip '
            'and rolling losses changes pressure, stiffness, grip and wear. '
            'All four tires start at the same temperature with zero wear.'))

        dry = QGroupBox('Dry peak and cross-slip curves')
        grid.addWidget(dry, 1, 1)
        form = QFormLayout(dry)
        for key, title, low, high in (
            ('exponent', 'Rise exponent', 1, 6),
            ('norm_power', 'Combined slip norm', 1, 4),
            ('falloff', 'Post-peak fraction', 0, 1),
            ('brake_gain', 'Braking peak gain', 0.5, 1.5),
            ('load_gain_x', 'Load gain X', -0.9, 0.9),
            ('load_gain_y', 'Load gain Y', -0.9, 0.9),
            ('speed_sensitivity', 'Slip speed sensitivity', 0, 2),
            ('speed_floor', 'High-speed grip floor', 0, 1),
        ):
            self._number(form, key, title, low, high, 0.05)
        form.addRow(_note(
            'These inputs only affect the two dry curves. Both use a '
            'synthetic peak and falloff. Cross-slip adds a loss for '
            'combined braking or driving and cornering.'))
        layout.addStretch()
        row = QHBoxLayout()
        self.reset = QPushButton('Reset vehicle and tires')
        self.reset.clicked.connect(lambda: self.set_model(vehicle.Setup()))
        row.addWidget(self.reset)
        row.addWidget(_note(
            'Research assumptions. No MX-5 measurements or verified '
            'AC EVO thermal coefficients are supplied.'), 1)
        layout.addLayout(row)
        self.set_model(vehicle.Setup())

    def _flag(self, key, title):
        field = QCheckBox(title)
        field.toggled.connect(self._edited)
        self.flags[key] = field
        return field

    def _number(self, form, key, title, low, high, step, unit='', digits=4):
        field = QDoubleSpinBox()
        field.setDecimals(digits)
        field.setRange(low, high)
        field.setSingleStep(step)
        field.setSuffix(unit)
        field.setKeyboardTracking(False)
        field.setAccessibleName(title)
        field.valueChanged.connect(self._edited)
        form.addRow(title, field)
        self.spins[key] = field

    def validate(self, model):
        if (self.profile.findData(model.profile) < 0
                or model != vehicle.Setup(**model.model_options())):
            raise ValueError('Unsupported research vehicle configuration')
        for key, spin in self.spins.items():
            value = getattr(model, key)
            if (not spin.minimum() <= value <= spin.maximum()
                    or round(value, spin.decimals()) != value):
                raise ValueError(f'{key} exceeds the range or precision '
                                 'of the model controls')

    def set_model(self, model):
        self.validate(model)
        self._loading = True
        self.profile.setCurrentIndex(self.profile.findData(model.profile))
        self.law.setCurrentIndex(self.law.findData(model.law))
        self.stations.setCurrentIndex(self.stations.findData(model.stations))
        for key, flag in self.flags.items():
            flag.setChecked(getattr(model, key))
        for key, spin in self.spins.items():
            spin.setValue(getattr(model, key))
        self._loading = False
        self._edited()

    def _edited(self):
        if self._loading:
            return
        self.heat_box.setEnabled(self.thermal.isChecked())
        values = {key: spin.value() for key, spin in self.spins.items()}
        values.update({key: flag.isChecked()
                       for key, flag in self.flags.items()})
        model = vehicle.Setup(profile=self.profile.currentData(),
                              stations=self.stations.currentData(), **values)
        model = model.with_law(self.law.currentData())
        if getattr(self, 'model', None) != model:
            self.model = model
            self.changed.emit(model)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
