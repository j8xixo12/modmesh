# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Synthetic comparisons retain their samples and source labels."""

import numpy as np
import pytest

from solvcon import pilot, testing

if pilot.enable:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from solvcon.apps.suspension._logchannels import statistics
    from solvcon.apps.suspension._logcompare import CompareView
else:
    pytest.skip('Pilot unavailable', allow_module_level=True)


def _result(offset):
    n = 3
    scalar = np.array([0., 1., 2.], dtype='float64')
    corners = np.tile(scalar[:, None], (1, 4)) + offset
    out = dict(time=scalar, position=np.zeros((n, 3), dtype='float64'),
               rpy=np.zeros((n, 3), dtype='float64'),
               roll=scalar * 0, pitch=scalar * 0, ax=scalar * 0,
               ay=scalar * 0, vehicle_speed=scalar + offset,
               yaw_rate=scalar * 0, loads=corners, travel=corners,
               tire_fx=corners, tire_fy=corners, wheel_rate=corners,
               slip_x=corners, slip_y=corners)
    for key in ('steer', 'throttle', 'brake', 'clutch', 'gear'):
        out[key] = scalar * 0
    return out


def test_statistics_use_only_valid_pairs_and_distinguish_rms():
    stats = statistics([0, 1, 2], [1, 2, np.nan], [2, 4, 5])
    assert stats['max_abs_difference'] == 2
    assert stats['time'] == 1
    assert stats['difference']['rms'] == pytest.approx(np.sqrt(2.5))
    assert stats['rms_difference'] == pytest.approx(np.sqrt(2.5))
    assert statistics([0], [np.nan], [1]) is None
    other = statistics([0, 1], [1, -1], [2, 0])
    assert other['difference']['rms'] != other['rms_difference']


@testing.requires_live_window
def test_manager_wheels_and_cursor():
    app = QApplication.instance() or QApplication([])
    view = CompareView()
    view.resize(1200, 900)
    view.show()
    app.processEvents()
    assert view.isVisible()
    seen = []
    view.sample_changed.connect(seen.append)
    a, b = _result(0), _result(1)
    view.set_results(a, b, measured={'speed': [9., 8., 7.]})
    view.set_index(2)
    assert seen[-1] == 2
    assert 'Log 7' in view.panels[0].readout.text()
    view.wheel_panel.wheel.setCurrentText('RR')
    assert 'load RR' in view.wheel_panel.values.text()
    assert '3' in view.wheel_panel.values.text()
    assert '0.003' in view.wheel_panel.loads['rr', 'B'].format()
    manager = view.channel_manager
    manager.search.setText('load RR')
    item = next(manager.channels.item(i)
                for i in range(manager.channels.count())
                if 'load RR' in manager.channels.item(i).text())
    assert not item.isHidden()
    item.setCheckState(Qt.CheckState.Checked)
    manager.add.click()
    assert len(view.panels) == 3
    assert view.panels[-1].channel.currentData() == 'load_rr'
    manager.layers['A'].setChecked(False)
    assert 'A' not in view.panels[-1].plot.labels()
    view.panels[-1]._select_interval(1, 2)
    assert 'mean 0.0015' in view.panels[-1].stats.toolTip()
    view.panels[-1].reset_interval.click()
    assert 'Full range' in view.panels[-1].stats.text()
    assert view.wheels_button.text() == 'Wheels'
    view.clear()
    assert 'No wheel data' in view.wheel_panel.values.text()
    view.deleteLater()
    app.processEvents()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
