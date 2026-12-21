# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Exercise the virtual test dialog without telemetry."""

import time

import numpy as np
import pytest

from solvcon import multibody, pilot, testing
from solvcon.multibody.suspension import car, virtual_tests


pytestmark = pytest.mark.skipif(
    not pilot.enable or not multibody.HAS_MULTIBODY,
    reason="requires pilot and multibody")


@pytest.fixture
def dialog():
    from PySide6.QtWidgets import QApplication

    from solvcon.apps.suspension import _virtual_tests

    pilot.RManager.instance.setUp()
    vm = car.VehicleModel.load('road_car')
    vm = vm.with_setup(front={'spring_rate': 45})
    dialog = _virtual_tests.open_tests(None, vm)

    try:
        yield dialog
    finally:
        dialog.close()
        QApplication.processEvents()


def _finish(dialog, button, expected='complete'):
    from PySide6.QtWidgets import QApplication

    button.click()
    deadline = time.monotonic() + 30
    while dialog.timer.isActive() and time.monotonic() < deadline:
        QApplication.processEvents()
    assert expected in dialog.status.text(), dialog.status.text()


def _check_layout(dialog):
    from PySide6.QtWidgets import QApplication

    QApplication.processEvents()
    assert dialog.width() <= 1366 and dialog.height() <= 768
    for label in (dialog.peak, dialog.readout):
        assert label.width() >= label.sizeHint().width()
        assert label.height() >= label.sizeHint().height()


@testing.requires_live_window
def test_retain_a_and_edit_b(dialog, monkeypatch):
    assert dialog.isVisible() and not dialog.isModal()
    assert dialog.case.count() == 5
    for case, name in [('Straight braking', 'Speed (m/s)'),
                       ('Road disturbance', 'CG vertical speed (m/s)'),
                       ('Slalom', 'Yaw rate (rad/s)'),
                       ('Step steer', 'Yaw rate (rad/s)')]:
        dialog.case.setCurrentText(case)
        assert dialog.response.currentText() == name
    dialog.run_a.click()
    dialog.stop.click()
    assert not dialog.timer.isActive()
    _finish(dialog, dialog.run_a)
    a = dialog.results['A']
    assert a['front']['spring_rate'] == 45
    dialog.value.setValue(60)
    _finish(dialog, dialog.run_b)
    b = dialog.results['B']
    assert dialog.results['A'] is a
    assert b['front']['spring_rate'] == 60
    assert set(dialog.plot.labels()) == {'A', 'B'}
    for j, wheel in enumerate(('FL', 'FR', 'RL', 'RR')):
        dialog.response.setCurrentText(f'{wheel} normal load (N)')
        np.testing.assert_array_equal(dialog.plot.data('A')[1],
                                      a['loads'][:, j])
        delta = b['loads'][:, j] - a['loads'][:, j]
        i = np.argmax(abs(delta))
        t = a['time'][i]
        assert dialog.peak.text() == (
            f"Peak |B - A|: {abs(delta[i]):.6g} N at {t:g} s")
        dialog.plot.inspected.emit(t - .0002 if i else t + .0002)
        text = dialog.readout.text()
        assert text.startswith(f'{t:g} s ')
        assert f"A: {a['loads'][i, j]:.7g} N" in text
        assert f"B: {b['loads'][i, j]:.7g} N" in text
        assert f"B - A: {delta[i]:+.6g} N" in text
        _check_layout(dialog)
    for t in (0., a['time'][-1] + .0001, None):
        dialog.plot.inspected.emit(t)
        assert dialog.plot.cursor is None
        assert 'B:' not in dialog.readout.text()
    dialog.response.setCurrentText('Roll (deg)')
    np.testing.assert_allclose(dialog.plot.data('B')[1], np.degrees(b['roll']))
    dialog.plot.inspected.emit(1.)
    dialog.value.setValue(55)
    assert dialog.plot.labels() == ['A']
    assert not dialog.peak.text() and 'B:' not in dialog.readout.text()
    _finish(dialog, dialog.run_b)

    def fail(*args):
        raise RuntimeError("solver stopped")

    monkeypatch.setattr(virtual_tests, 'steps', fail)
    dialog.plot.inspected.emit(1.)
    _finish(dialog, dialog.run_b, 'Test failed: solver stopped')
    assert dialog.plot.labels() == ['A']
    assert not dialog.peak.text() and 'B:' not in dialog.readout.text()
    assert 'B:' not in dialog.report.toPlainText()

    def shifted(*args):
        yield 1., dict(b, time=b['time'] + .001)

    monkeypatch.setattr(virtual_tests, 'steps', shifted)
    _finish(dialog, dialog.run_b, 'sample positions differ')
    dialog.plot.inspected.emit(1.)
    assert 'A:' in dialog.readout.text() and 'B:' not in dialog.readout.text()
    assert dialog.plot.labels() == ['A'] and not dialog.peak.text()


@testing.requires_live_window
def test_circle_demand_rows(dialog):
    dialog.case.setCurrentText('Steady circle')
    assert not dialog.results and not dialog.run_b.isEnabled()
    assert not dialog.plot.isVisible() and dialog.response.count() == 5
    _finish(dialog, dialog.run_a)
    dialog.value.setValue(60)
    _finish(dialog, dialog.run_b)
    dialog.response.setCurrentText('FR normal load (N)')
    a, b = dialog.results['A'], dialog.results['B']
    report = dialog.report.toPlainText()
    assert 'FL/FR/RL/RR' in report
    assert a['definition'] in report and b['limits'] in report
    rows = dialog.readout.text().splitlines()
    assert len(rows) == 2
    for i, row in enumerate(rows):
        assert row.startswith(f"{a['ay'][i]:g} m/s^2 ")
        change = b['loads'][i, 1] - a['loads'][i, 1]
        assert f"B - A: {change:+.6g} N" in row
    assert 'm/s^2' in dialog.peak.text()
    _check_layout(dialog)
    dialog.value.setValue(55)
    assert 'B:' not in dialog.readout.text() and not dialog.peak.text()
    dialog.case.setCurrentText('Step steer')
    assert dialog.plot.isVisible() and not dialog.results
    assert not dialog.readout.text() and not dialog.run_b.isEnabled()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
