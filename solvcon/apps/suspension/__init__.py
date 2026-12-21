# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The suspension of a full vehicle: its setup and the replay of a driving
log on the multibody model.

The session holds the vehicle and its analyses without Qt, so a script or a
test runs what the GUI behind the pilot toggle shows.
"""

from ... import pilot

__all__, __getattr__, __dir__ = pilot.lazy_exports(__name__, {
    '_app': ['SuspensionApp'],
    '_engine': ['Engine', 'EngineUnavailable', 'load'],
    '_plots': ['KCPlot'],
    '_results': ['ResultStore'],
    '_scene': ['CornerGeometry', 'vehicle_geometries', 'vehicle_view_pose',
               'vehicle_body_segments'],
    '_view': ['CornerView'],
    '_session': ['SuspensionSession'],
}, ungated=('_engine', '_results', '_scene', '_session'))

if pilot.enable:
    from . import _app
    pilot.register_app("suspension", _app.build_app)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
