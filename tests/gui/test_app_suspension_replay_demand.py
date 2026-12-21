# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The imposed demand follows the Log replay pose."""

import numpy as np
import pytest

from solvcon import multibody, pilot, testing


@pytest.mark.skipif(not pilot.enable or not multibody.HAS_MULTIBODY,
                    reason="requires pilot and multibody")
@testing.requires_live_window
def test_demand_hud(tmp_path):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication, QToolTip
    from solvcon.apps.suspension import _app, _engine, _view

    mgr = pilot.RManager.instance.setUp()
    main = mgr.mainWindow
    visible = main.isVisible()
    app = _app.SuspensionApp(mgr=mgr, engine=_engine.load())
    app.background = False
    path = tmp_path / 'test.csv'
    path.write_text('time (s),lateral_acc (G),longitudinal_acc (G)\n'
                    '0,0,0\n.1,.2,-.3\n.2,.3,-.2\n.3,0,.1\n')
    try:
        main.show()
        app.open()
        QApplication.processEvents()
        assert app.analysis is not None and app.session is not None
        tab = app.analysis.vehicle
        tab.vehicle.setCurrentIndex(tab.vehicle.findData('road_car'))
        app.set_log(str(path))
        tab.log_run.click()
        QApplication.processEvents()
        assert app.active, tab.status.text()
        view = app.view
        assert view.hud is not None and view.cube is not None
        before = view.hud.text()
        app.on_seek(.1)
        run = app.results.get(app.session.vehicle_stem)
        assert run is not None
        assert 'frame_time' not in run
        i = np.searchsorted(run['time'], .1)
        d = run['tire_demand']
        assert 'Imposed demand' in before and before != view.hud.text()
        rows = view.demand_text.splitlines()[1:]
        for j, wheel in enumerate(('FL', 'FR', 'RL', 'RR')):
            assert rows[j].split() == [
                wheel, f"{d['ratio'][i, j]:.0%}", f"{d['fx'][i, j]:+.0f}",
                f"{d['fy'][i, j]:+.0f}", f"{run['loads'][i, j]:.0f}"]
        pane = view.panes[0].handle
        assert not view.hud.geometry().intersects(view.cube.geometry())
        pos = view.hud.geometry().center()
        QApplication.sendEvent(pane, QHelpEvent(
            QEvent.Type.ToolTip, pos, pane.mapToGlobal(pos)))
        assert 'no proof of grip or slip' in QToolTip.text()
        QToolTip.hideText()
        partial = dict(run, stop_reason='lost support', frame_time=.1)
        assert _view._demand_readout(partial)[0] == view.demand_text
        for change in (dict(completed=False), dict(frame_time=1.),
                       dict(tire_demand=None)):
            assert _view._demand_readout(dict(partial, **change)) == ('', '')
        tab.tasks.setCurrentIndex(0)
        assert 'Imposed demand' not in view.hud.text()
    finally:
        app.close()
        if not visible:
            main.hide()
        QApplication.processEvents()

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
