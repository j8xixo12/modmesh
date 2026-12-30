# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Exercise the B physical editor and settings-only Setup Library."""

import json

import pytest

from solvcon import pilot, testing

if pilot.enable:
    from PySide6.QtCore import QLockFile, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import (
        QApplication, QFileDialog, QInputDialog, QMessageBox,
    )

    from solvcon.apps.suspension import _logsetup, _setupfiles
    from tracklab import calibrated, vehicle
else:
    pytest.skip('Pilot unavailable', allow_module_level=True)


@pytest.fixture
def editor(tmp_path, monkeypatch):
    monkeypatch.setenv('SOLVCON_CONFIG_HOME', str(tmp_path))
    app = QApplication.instance() or QApplication([])
    widget = _logsetup.SuspensionRates()
    widget.resize(440, 340)
    widget.show()
    app.processEvents()
    yield widget
    widget.close()
    testing.dispose_widget(widget)


def _type(field, text):
    assert field.isVisible()
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, text)
    QTest.keyClick(field, Qt.Key.Key_Return)


def _action(editor, name):
    actions = editor.library.menu_button.menu().actions()
    next(action for action in actions if action.text() == name).trigger()


@testing.requires_live_window
def test_physical_rates_angles_and_reverts(editor):
    changes = []
    editor.changed.connect(lambda: changes.append(editor.rates()))
    editor.mode.setCurrentIndex(0)
    damper = editor.physical['front_damper']
    assert damper.value() == 3.8
    _type(damper, '5.7')
    assert editor.rates().front_damper == 1.5
    _type(damper, '-5.7')
    assert editor.rates().front_damper == 1.5
    assert 'Kept the previous B value' in editor.message.text()
    editor.mode.setCurrentIndex(1)
    _type(editor.fields['rear_bar'], '125')
    editor.mode.setCurrentIndex(0)
    assert editor.physical['rear_bar'].value() == 412.5
    assert editor.description() == 'front damper 150%, rear bar 125%'
    assert len(changes) == 2
    assert editor.reverts['rear_bar'].isEnabled()
    QTest.mouseClick(editor.reverts['rear_bar'], Qt.MouseButton.LeftButton)
    assert editor.physical['rear_bar'].value() == 330

    editor.edits.setCurrentWidget(editor.alignment)
    camber = editor.physical['front_camber']
    assert camber.value() == -2.0
    _type(camber, '-2.50')
    assert editor.rates().front_camber == -0.50
    model = vehicle.vehicle_model(calibrated.MODEL.profile)
    editor.rates().apply(model)
    assert model.front.spring_c == pytest.approx(5700)
    assert _setupfiles.baseline(model)['front_camber'] == pytest.approx(-2.5)
    count = len(changes)
    QTest.mouseClick(editor.reset, Qt.MouseButton.LeftButton)
    assert len(changes) == count + 1
    assert editor.description() == 'matches A'
    assert editor.rates() == vehicle.Suspension()
    assert camber.value() == -2.0


@testing.requires_live_window
def test_library_actions_and_reopen(editor, monkeypatch):
    answers = iter(('Baseline', 'Track B', 'Copy', 'Renamed'))
    monkeypatch.setattr(QInputDialog, 'getText',
                        lambda *args, **kwargs: (next(answers), True))
    _action(editor, 'New (Match A)')
    editor.set_rates(vehicle.Suspension(rear_bar=1.25, rear_toe=0.12))
    desired = editor.rates()
    _action(editor, 'Save Draft As...')
    _action(editor, 'Duplicate...')
    _action(editor, 'Rename...')
    assert editor.library.selection.currentText() == 'Renamed'
    editor.reset.click()
    assert editor.difference(desired) == (
        'rear bar: -82.5 N m/rad\nrear toe: -0.12 deg')

    for answer, count in ((QMessageBox.StandardButton.No, 3),
                          (QMessageBox.StandardButton.Yes, 2)):
        monkeypatch.setattr(QMessageBox, 'question', lambda *args: answer)
        _action(editor, 'Delete...')
        assert editor.library.selection.count() == count

    reopened = _logsetup.SuspensionRates()
    try:
        reopened.library.selection.setCurrentText('Track B')
        _action(reopened, 'Load')
        assert reopened.rates() == desired
        assert reopened.difference(desired) == 'No differences.'
        assert reopened.physical['rear_toe'].value() == pytest.approx(0.21)
    finally:
        testing.dispose_widget(reopened)


@testing.requires_live_window
def test_shareable_roundtrip_and_legacy_migration(editor, tmp_path,
                                                  monkeypatch):
    path = tmp_path / 'settings.json'
    editor.set_rates(vehicle.Suspension(front_damper=0, front_camber=-0.5))
    draft = editor.rates()
    monkeypatch.setattr(QFileDialog, 'getSaveFileName',
                        lambda *args: (str(path), ''))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName',
                        lambda *args: (str(path), ''))
    _action(editor, 'Export Draft JSON...')
    exported = json.loads(path.read_text())
    assert set(exported) == {'format', 'version', 'model', 'units', 'B'}
    assert exported['units']['front_damper'] == 'factor'
    assert exported['units']['front_camber'] == 'deg delta'
    editor.reset.click()
    _action(editor, 'Import Setup JSON...')
    assert editor.rates() == draft

    a = dict.fromkeys(_setupfiles.RATES, 1)
    b = a | {'rear_bar': 1.25}
    path.write_text(json.dumps(b))
    _action(editor, 'Import Setup JSON...')
    assert editor.rates() == vehicle.Suspension(rear_bar=1.25)
    assert 'does not reproduce the old' in editor.message.text()
    pair = tmp_path / 'pair.json'
    pair_data = {
        'setup': {'profile': 'hybrid'}, 'factors': {'A': a, 'B': b},
        'A': {'placeholder': 'synthetic private result'},
    }
    pair.write_text(json.dumps(pair_data))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName',
                        lambda *args: (str(pair), ''))
    editor.reset.click()
    _action(editor, 'Import Setup JSON...')
    assert editor.rates() == vehicle.Suspension()
    _action(editor, 'Migrate Local Legacy Pair...')
    assert editor.rates() == vehicle.Suspension(rear_bar=1.25)
    pair_data['setup']['profile'] = 'street'
    pair.write_text(json.dumps(pair_data))
    _action(editor, 'Migrate Local Legacy Pair...')
    assert 'baseline does not match' in editor.message.text()
    assert editor.rates() == vehicle.Suspension(rear_bar=1.25)
    _action(editor, 'Export Draft JSON...')
    assert 'private result' not in path.read_text()
    assert 'factors' not in path.read_text()
    assert not (tmp_path / 'A.npz').exists()


@testing.requires_live_window
def test_invalid_import_and_failed_write_preserve_draft(editor, tmp_path,
                                                        monkeypatch):
    path = tmp_path / 'incoming.json'
    draft = vehicle.Suspension(front_spring=1.2, front_camber=-0.5)
    editor.set_rates(draft)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName',
                        lambda *args: (str(path), ''))
    good = _setupfiles.document(vehicle.Suspension())
    wrong_units = good['units'] | {'front_damper': 'N s/m'}
    cases = (
        '{', '{"B": {}, "B": {}}', '{"front_spring": NaN}',
        json.dumps(good | {'version': True}),
        json.dumps(good | {'command': [1, 2, 3]}),
        json.dumps(good | {'model': good['model'] | {'revision': 2}}),
        json.dumps(good | {'units': wrong_units}),
        json.dumps(good | {'B': good['B'] | {'front_spring': 0}}),
        json.dumps(good | {'B': good['B'] | {'front_spring': 1.23456}}),
        json.dumps(good | {'B': good['B'] | {'rear_toe': True}}),
        json.dumps(good | {'B': good['B'] | {'rear_toe': -1.01}}),
        json.dumps(good | {'B': good['B'] | {'rear_toe': 1e308}}),
        json.dumps(good | {'B': good['B'] | {'driver': 'unknown'}}),
    )
    for text in cases:
        path.write_text(text)
        _action(editor, 'Import Setup JSON...')
        assert editor.rates() == draft
        assert editor.message.text().startswith('Setup error:')

    monkeypatch.setattr(QInputDialog, 'getText',
                        lambda *args, **kwargs: ('Draft', True))
    _action(editor, 'Save Draft As...')
    original = editor.library.path.read_bytes()
    _action(editor, 'Save Draft As...')
    assert 'already exists' in editor.message.text()
    lock = QLockFile(str(editor.library.path) + '.lock')
    assert lock.tryLock(0)
    try:
        _action(editor, 'Save Draft As...')
        assert 'Library is busy' in editor.message.text()
    finally:
        lock.unlock()
    assert editor.library.path.read_bytes() == original
    assert editor.rates() == draft
    monkeypatch.setattr(QFileDialog, 'getSaveFileName',
                        lambda *args: (str(tmp_path / 'pair.json'), ''))
    _action(editor, 'Export Draft JSON...')
    assert editor.message.text().startswith('Setup error:')
    assert not (tmp_path / 'pair.json').exists()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
