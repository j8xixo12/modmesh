# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Recorded tire inspection stays independent of the saved replay pair."""

import numpy as np
import pytest

from solvcon import multibody, pilot, testing


@pytest.mark.skipif(not pilot.enable or not multibody.HAS_MULTIBODY,
                    reason="requires pilot and multibody")
@testing.requires_live_window
def test_recorded_tires(tmp_path):
    from PySide6.QtWidgets import (QApplication, QPlainTextEdit, QPushButton,
                                   QTabWidget)
    from solvcon.apps.suspension import ResultStore, _comparison, _engine
    from solvcon.apps.suspension import _session, _tire_analysis
    from solvcon.multibody.suspension import racechrono

    pilot.RManager.instance.setUp()
    saved = tmp_path / 'saved.csv'
    saved.write_text('time (s),lateral_acc (G),longitudinal_acc (G)\n'
                     '0,0,0\n.1,.2,0\n.2,.2,0\n.3,0,0\n')
    session = _session.SuspensionSession(_engine.load())
    store = ResultStore()
    run = session.run_log_replay('road_car', saved, length=.3)
    assert run['completed'], run['message']
    store.put('road_car', run)
    for slot in ('A', 'B'):
        store.pin('road_car', slot)

    path = tmp_path / 'current.csv'
    path.write_text(
        'time (s),wheel_speed_fl (km/h),wheel_speed_fr (km/h),'
        'yaw_rate (rad/s),longitudinal_acc (g),lateral_acc (g),'
        'tyre_pressure_fl (bar),tire_temperature_fr (F),drift_angle (deg)\n'
        '0,36,39.6,-.5,-.3,.4,2,68,-12\n'
        '.1,36,36,,,.4,,86,0\n'
        '3,36,,.5,.2,.3,2.1,,2\n')
    driver = racechrono.driver_channels(racechrono.read_csv(path))
    driving = _comparison.DrivingPage(lambda: None, lambda i: None)
    driving.show_log(dict(completed=True, driver=driver, path=path, gps=None))
    for key, expected in [('tire_temp_fr', 20.), ('tire_pressure_fl', 200.),
                          ('drift_angle', -12.)]:
        driving.channel.setCurrentIndex(driving.channel.findData(key))
        assert driving.channel.currentData() == key
        label = driving.plot.labels()[0]
        assert driving.plot.data(label)[1][0] == pytest.approx(expected)

    dialog = _tire_analysis.open_tires(None, store, 'road_car', driver)
    try:
        QApplication.processEvents()
        assert dialog.isVisible()
        tabs = dialog.findChild(QTabWidget)
        assert tabs is not None
        page = tabs.currentWidget()
        assert isinstance(page, _tire_analysis._Recording)
        assert list(page.cards) == ['FL', 'FR', 'RL', 'RR']
        assert '200.00' in page.cards['FL'].text()
        assert '20.00' in page.cards['FR'].text()
        assert 'Demand  0.50' in page.readout.text()
        assert 'Front residual' not in page.plots['axle'].labels()
        page.yaw.setCurrentIndex(2)
        page.widths[0].setValue(2.)
        residual = page.plots['axle'].data('Front residual')[1]
        np.testing.assert_allclose(residual, [0., np.nan, np.nan, np.nan],
                                   atol=1e-12)
        page.seek.setValue(1)
        assert '30.00' in page.cards['FR'].text()
        assert '200.00' not in page.cards['FL'].text()
        assert all(p.cursor == .1 for p in page.plots.values())
        speed = page.plots['wheel_speed']
        assert np.isnan(speed.data('FL')[1][2])
        speed.inspected.emit(1.5)
        assert 'Log gap' in page.clock.text()
        assert '36.00' not in page.cards['FL'].text()
        speed.inspected.emit(3.)
        assert page.seek.value() == 2
        assert '210.00' in page.cards['FL'].text()
        sources = page.findChild(QPushButton)
        assert sources is not None
        sources.click()
        box = page.findChild(QPlainTextEdit)
        assert box is not None
        text = box.toPlainText()
        assert 'tire_pressure_fl: unspecified [bar]' in text
        assert 'front residual' in text
        assert 'saved.csv' not in text
        tabs.setCurrentIndex(1)
        saved_page = tabs.currentWidget()
        assert isinstance(saved_page, QPlainTextEdit)
        assert 'saved.csv' in saved_page.toPlainText()
        assert 'Ranking reversal' in saved_page.toPlainText()
    finally:
        dialog.close()
        driving.close()
        QApplication.processEvents()


@pytest.mark.skipif(not pilot.enable or not multibody.HAS_MULTIBODY,
                    reason="requires pilot and multibody")
@testing.requires_live_window
def test_sparse_pressure_without_replay(tmp_path):
    from PySide6.QtWidgets import QApplication, QTabWidget
    from solvcon.apps.suspension import ResultStore, _tire_analysis
    from solvcon.multibody.suspension import racechrono

    pilot.RManager.instance.setUp()
    path = tmp_path / 'sparse.csv'
    path.write_text('time (s),tyre_pressure_rl (bar)\n0,\n.1,2.2\n.2,\n')
    driver = racechrono.driver_channels(racechrono.read_csv(path))
    dialog = _tire_analysis.open_tires(None, ResultStore(), None, driver)
    try:
        QApplication.processEvents()
        tabs = dialog.findChild(QTabWidget)
        assert tabs is not None
        page = tabs.currentWidget()
        assert isinstance(page, _tire_analysis._Recording)
        assert list(page.plots) == ['tire_pressure']
        assert page.seek.value() == 1
        assert '220.00' in page.cards['RL'].text()
        assert 'Demand  --' in page.readout.text()
    finally:
        dialog.close()
        QApplication.processEvents()

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
