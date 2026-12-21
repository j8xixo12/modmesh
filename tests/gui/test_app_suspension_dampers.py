# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""A damper inspection uses the replay and the available sensors."""

import numpy as np
import pytest

from solvcon import multibody, pilot, testing


@pytest.mark.skipif(not pilot.enable or not multibody.HAS_MULTIBODY,
                    reason="requires pilot and multibody")
@testing.requires_live_window
def test_damper_dialog(tmp_path):
    from PySide6 import QtCore, QtTest
    from PySide6.QtWidgets import QApplication
    from solvcon.apps.suspension import _dampers, _engine, _session

    pilot.RManager.instance.setUp()
    path = tmp_path / 'sensors.csv'
    path.write_text('time (s),lateral_acc (G),longitudinal_acc (G),'
                    'gyro_x (deg/s),shaft_travel_fl (mm)\n'
                    '0,0,0,0,10\n.1,.2,0,2,9\n.2,.2,0,1,8\n.3,0,0,0,10\n')
    session = _session.SuspensionSession(_engine.load())
    run = session.run_log_replay('road_car', path, length=.3)
    assert run['completed'], run['message']
    dialog = _dampers.open_dampers(None, run)
    try:
        QApplication.processEvents()
        assert dialog.isVisible() and not dialog.isModal()
        travel = dialog.plots['travel']
        np.testing.assert_allclose(travel.data('Measured shaft')[1],
                                   [0., -1., -2., 0.])
        assert 'shaft RMS error' in dialog.summary.text()
        seeks = []
        dialog.seeked.connect(seeks.append)
        time = run['time']
        index = len(time) // 2
        dialog.set_time(float(time[index]) + 1e-8)
        assert dialog.slider.value() == index
        assert not seeks
        assert f"Sample {index + 1}/{len(time)}" in dialog.sample.text()
        assert f"{run['loads'][index, 0]:.1f} N" in dialog.readout.text()
        assert all(plot.cursor == time[index] for key, plot in
                   dialog.plots.items() if key != 'hist')
        assert dialog.plots['hist'].cursor is None
        dialog.corner.setCurrentIndex(1)
        assert dialog.slider.value() == index
        assert f"{run['loads'][index, 1]:.1f} N" in dialog.readout.text()
        assert not seeks
        assert travel.labels() == ['Shaft', 'Wheel']
        np.testing.assert_allclose(travel.data('Wheel')[1],
                                   run['travel'][:, 1] * 1000)
        dialog.tabs.setCurrentIndex(1)
        QApplication.processEvents()
        assert dialog.slider.value() == index
        assert dialog.plots['remaining'].isVisible()
        dialog.tabs.setCurrentIndex(2)
        QApplication.processEvents()
        assert 'Gyro' in dialog.plots['roll_rate'].labels()[1]
        dialog.slider.setValue(0)
        assert seeks == [float(time[0])]
        plot = dialog.plots['roll_rate']
        QtTest.QTest.mouseClick(plot, QtCore.Qt.MouseButton.LeftButton,
                                pos=plot._lineplot_rect().center())
        assert len(seeks) == 2
        assert seeks[-1] == float(time[dialog.slider.value()])
        assert dialog.slider.value() > 0
        dialog.set_time(float(time[0]) - 1)
        assert dialog.slider.value() == 0
        assert len(seeks) == 2
        dialog.resize(800, 600)
        QApplication.processEvents()
        assert dialog.width() <= 800 and dialog.height() <= 600
        assert dialog.slider.isVisible()
        assert dialog.tabs.height() >= 240
    finally:
        dialog.close()
        QApplication.processEvents()

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
