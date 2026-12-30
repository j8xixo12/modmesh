# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Edit the B suspension against a read-only calibrated baseline."""

from pathlib import Path

from PySide6.QtCore import QLockFile, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox,
    QHBoxLayout, QInputDialog, QLabel, QMenu, QMessageBox, QPushButton,
    QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from tracklab import calibrated, vehicle
from tracklab.tools.alignment_fields import AlignmentFields
from tracklab.tools.rate_field import RateField

from ...config import Config
from . import _setupfiles as files


class _PhysicalField(QDoubleSpinBox):
    def __init__(self, name, unit, bounds, decimals, rejected):
        super().__init__()
        self.setAccessibleName(f'B {name} in {unit}')
        self.setDecimals(decimals)
        self.setRange(*bounds)
        self.setSingleStep(0.05 if unit == 'deg' else 1)
        self.setKeyboardTracking(False)
        self._rejected = rejected

    def fixup(self, text):
        self._rejected(
            f'{self.accessibleName()}: enter {self.minimum():.5g} to '
            f'{self.maximum():.5g}. Kept the previous B value.')
        return self.textFromValue(self.value())

    def validate(self, text, pos):
        state, clean, cursor = super().validate(text, pos)
        if state != QValidator.State.Acceptable:
            return QValidator.State.Intermediate, text, pos
        return state, clean, cursor


class SuspensionRates(QGroupBox):
    changed = Signal()

    def __init__(self, library_path=None):
        super().__init__('B  |  Suspension')
        layout = QVBoxLayout(self)
        layout.setSpacing(3)
        model = vehicle.vehicle_model(calibrated.MODEL.profile)
        self._base = files.baseline(model)
        self._last = files.MATCH_A
        self.fields = {}
        self.physical = {}
        self.reverts = {}
        self._labels = {}
        self._rate_stacks = []
        self._values = {}

        rates = QWidget()
        grid = QGridLayout(rates)
        grid.setContentsMargins(4, 3, 4, 3)
        grid.setVerticalSpacing(3)
        self.mode = QComboBox()
        self.mode.addItems(('Physical values', 'Percent of A'))
        self.mode.setCurrentIndex(1)
        self.mode.setAccessibleName('B rate input units')
        self.mode.currentIndexChanged.connect(self._rate_mode)
        for col, label in enumerate((QLabel('Rate'), QLabel('A'), self.mode)):
            grid.addWidget(label, 0, col)
        for row, (key, unit) in enumerate(files.RATES.items(), 1):
            source = self._base[key]
            name = key.replace('_', ' ')
            label = QLabel(f'{name.title()} [{unit}]')
            percent = RateField(key)
            percent.setMaximum(files.max_percent(key, source))
            physical = _PhysicalField(
                name, unit, (source * percent.minimum() / 100,
                             source * (percent.maximum() / 100)), 6,
                self._show_error)
            hint = ('Positive spring rate; preload preserves ride height.'
                    if key.endswith('_spring')
                    else 'Set to zero to disable this coefficient.')
            percent.setToolTip(hint)
            physical.setToolTip(
                f'{hint} Rates snap to the nearest 0.01% of A.')
            physical.setMaximumWidth(percent.maximumWidth())
            stack = QStackedWidget()
            stack.addWidget(physical)
            stack.addWidget(percent)
            self._rate_stacks.append(stack)
            self.fields[key] = percent
            self.physical[key] = physical
            self._labels[key] = label
            reset = self._revert_button(key)
            result = QLabel()
            self._values[key] = result
            for col, widget in enumerate(
                    (label, QLabel(f'{source:.4g}'), stack, reset, result)):
                grid.addWidget(widget, row, col)
            percent.valueChanged.connect(self._update)
            physical.valueChanged.connect(
                lambda value, key=key: self._physical_rate(key, value))

        self.alignment = AlignmentFields(files.MATCH_A)
        self.alignment.set_baseline(model)
        grid = self.alignment.layout()
        grid.itemAtPosition(0, 3).widget().setText('B target')
        for row, (key, delta) in enumerate(self.alignment.fields.items(), 1):
            base = round(self._base[key], 2)
            lo, hi = vehicle.ALIGNMENT_LIMITS[key]
            label = grid.itemAtPosition(row, 0).widget()
            absolute = _PhysicalField(
                label.text().lower(), 'deg', (base + lo, base + hi), 2,
                self._show_error)
            absolute.setToolTip(delta.toolTip() + ' Absolute design angle.')
            result = grid.itemAtPosition(row, 3).widget()
            grid.removeWidget(result)
            result.hide()
            grid.addWidget(absolute, row, 3)
            grid.addWidget(self._revert_button(key), row, 4)
            self.physical[key] = absolute
            self._labels[key] = label
            absolute.valueChanged.connect(
                lambda value, d=delta, base=base:
                d.setValue(round(value - base, 2)))
        self.alignment.changed.connect(self._update)

        self.edits = QTabWidget()
        self.edits.addTab(rates, 'Rates')
        self.edits.addTab(self.alignment, 'Alignment')
        layout.addWidget(self.edits)
        self.reset = QPushButton('Match A')
        self.example = QPushButton('Rear bar +25%')
        self.reset.clicked.connect(lambda: self._preset(100))
        self.example.clicked.connect(lambda: self._preset(125))
        buttons = QHBoxLayout()
        buttons.addWidget(self.reset)
        buttons.addWidget(self.example)
        layout.addLayout(buttons)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.library = SetupLibrary(self, library_path)
        layout.addWidget(self.library)
        layout.addWidget(self.message)
        self._rate_mode(self.mode.currentIndex())
        self._update()

    def _show_error(self, text):
        self.message.setText(f'Setup error: {text}')

    def _revert_button(self, key):
        button = QPushButton('Revert')
        button.setAccessibleName(f'Match A: {key.replace("_", " ")}')
        button.clicked.connect(lambda: self._revert(key))
        self.reverts[key] = button
        return button

    def _revert(self, key):
        if key in self.fields:
            self.fields[key].setValue(100)
        else:
            self.alignment.fields[key].setValue(0)

    def _preset(self, bar):
        self.set_rates(vehicle.Suspension(rear_bar=bar / 100))

    def _rate_mode(self, mode):
        for stack, result in zip(self._rate_stacks, self._values.values()):
            stack.setCurrentIndex(mode)
            result.setVisible(bool(mode))

    def _physical_rate(self, key, value):
        self.fields[key].setValue(100 * (value / self._base[key]))
        self._update()

    def _update(self):
        current = self.rates()
        for key, field in self.physical.items():
            base = self._base[key]
            value = getattr(current, key)
            changed = value != getattr(files.MATCH_A, key)
            self.reverts[key].setEnabled(changed)
            label = self._labels[key]
            font = label.font()
            font.setBold(changed)
            label.setFont(font)
            if key in self.fields:
                target = base * value
                self._values[key].setText(f'{target:.5g}')
            else:
                target = round(base, 2) + value
            with QSignalBlocker(field):
                field.setValue(target)
        if current != self._last:
            self._last = current
            self.message.clear()
            self.changed.emit()

    def rates(self):
        return vehicle.Suspension(
            **{key: spin.factor() for key, spin in self.fields.items()},
            **self.alignment.values())

    def set_rates(self, suspension):
        """Apply a complete validated draft and notify observers once."""
        files.validate(suspension)
        for key, field in self.fields.items():
            with QSignalBlocker(field):
                field.setValue(100 * getattr(suspension, key))
        with QSignalBlocker(self.alignment):
            self.alignment.set_suspension(suspension)
        self._update()

    def description(self):
        edits = [f'{key.replace("_", " ")} {field.value():.15g}%'
                 for key, field in self.fields.items() if field.value() != 100]
        edits.extend(self.alignment.description())
        return ', '.join(edits) if edits else 'matches A'

    def difference(self, saved):
        """Describe the draft minus a saved setup in physical units."""
        draft = self.rates()
        changes = []
        for key, base in self._base.items():
            delta = getattr(draft, key) - getattr(saved, key)
            if delta:
                value, unit = (delta * base, files.RATES[key]) if (
                    key in files.RATES) else (delta, 'deg')
                changes.append(f'{key.replace("_", " ")}: {value:+.6g} {unit}')
        return '\n'.join(changes) or 'No differences.'


class SetupLibrary(QWidget):
    """Manage named, file-backed B setups independently of the current lap."""

    def __init__(self, editor, path):
        super().__init__(editor)
        self.editor = editor
        self.path = Path(path) if path is not None else (
            Path(Config.config_home()) / 'suspension-setups.json')
        self.selection = QComboBox()
        self.selection.setAccessibleName('Saved B setups')
        self.selection.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.selection.setMinimumContentsLength(10)
        menu = QMenu(self)
        for label, action in (
            ('Load', self._load), ('New (Match A)', self._new),
            ('Save Draft As...', self._save_as), ('Duplicate...', self._copy),
            ('Rename...', self._rename), ('Delete...', self._delete),
            ('Compare Draft...', self._compare),
            ('Import Setup JSON...', self._import),
            ('Export Draft JSON...', self._export),
            ('Migrate Local Legacy Pair...', self._migrate),
            ('Refresh', self._refresh),
        ):
            menu.addAction(label, lambda action=action: self._run(action))
        self.menu_button = QToolButton()
        self.menu_button.setText('Setup Library')
        popup_mode = QToolButton.ToolButtonPopupMode.InstantPopup
        self.menu_button.setPopupMode(popup_mode)
        self.menu_button.setMenu(menu)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.selection, 1)
        layout.addWidget(self.menu_button)
        self._run(self._refresh)

    def _run(self, action):
        try:
            action()
        except (OSError, ValueError) as exc:
            self.editor._show_error(exc)

    def _refresh(self, selected=None):
        entries = files.read_library(self.path)
        selected = selected or self.selection.currentText()
        self.selection.clear()
        for name in sorted(entries, key=str.casefold):
            self.selection.addItem(name)
        self.selection.setPlaceholderText('No saved setup selected')
        self.selection.setCurrentIndex(self.selection.findText(selected))

    def _selected(self):
        if self.selection.currentIndex() < 0:
            raise ValueError('Select a saved setup first.')
        return self.selection.currentText()

    def _named(self, title, initial=''):
        name, accepted = QInputDialog.getText(
            self, title, 'Setup name:', text=initial)
        return files.setup_name(name) if accepted else None

    def _entry(self):
        name = self._selected()
        entries = files.read_library(self.path)
        if name not in entries:
            raise ValueError('Setup no longer exists. Refresh the library.')
        return entries[name]

    def _change(self, *, name=None, suspension=None, source=None,
                remove=False):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(self.path) + '.lock')
        if not lock.tryLock(0):
            raise OSError('Setup Library is busy. Try again shortly.')
        try:
            entries = files.read_library(self.path)
            if source is not None and source not in entries:
                raise ValueError('Setup has changed. Refresh the library.')
            if name is not None:
                if name in entries:
                    raise ValueError('A setup with this name already exists.')
                entries[name] = entries[source] if source else suspension
            if remove:
                del entries[source]
            files.write_json(self.path, {
                key: files.document(value) for key, value in entries.items()})
        finally:
            lock.unlock()
        self._refresh(name)
        self.editor.message.clear()

    def _load(self):
        self.editor.set_rates(self._entry())
        self.editor.message.setText('Loaded saved B setup.')

    def _new(self):
        name = self._named('New Match A Setup')
        if name:
            self._change(name=name, suspension=files.MATCH_A)

    def _save_as(self):
        name = self._named('Save Draft As')
        if name:
            self._change(name=name, suspension=self.editor.rates())

    def _copy(self):
        source = self._selected()
        name = self._named('Duplicate Setup', f'{source} copy')
        if name:
            self._change(name=name, source=source)

    def _rename(self):
        source = self._selected()
        name = self._named('Rename Setup', source)
        if name and name != source:
            self._change(name=name, source=source, remove=True)

    def _delete(self):
        source = self._selected()
        answer = QMessageBox.question(
            self, 'Delete Setup', f'Delete saved setup "{source}"?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            self._change(source=source, remove=True)

    def _compare(self):
        text = self.editor.difference(self._entry())
        box = QMessageBox(self)
        box.setWindowTitle('Draft B minus saved B')
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(text)
        box.exec()

    def import_file(self, path, *, legacy_pair=False):
        read = files.migrate_pair if legacy_pair else files.import_setup
        suspension, notice = read(path)
        self.editor.set_rates(suspension)
        self.editor.message.setText(notice or 'Imported setup into B draft.')

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Import Setup JSON', '', 'Setup JSON (*.json)')
        if path:
            self.import_file(path)

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, 'Export Draft Setup', '', 'Setup JSON (*.json)')
        if path:
            path = Path(path)
            if not path.suffix:
                path = path.with_suffix('.json')
            if path.resolve() == self.path.resolve():
                raise ValueError('Choose a file outside the setup library.')
            files.export_setup(path, self.editor.rates())
            self.editor.message.setText('Exported draft B settings.')

    def _migrate(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Migrate Local Legacy Pair', '', 'Legacy Pair (pair.json)')
        if path:
            self.import_file(path, legacy_pair=True)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
