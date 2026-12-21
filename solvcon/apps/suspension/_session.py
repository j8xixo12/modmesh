# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The vehicle session of the suspension app: what the app shows, held without
Qt.

A session owns the vehicle files, the picked vehicle with its unsaved
edits, and the analyses run on it.  The GUI, a script, and a test drive it
the same way::

    sess = SuspensionSession(_engine.load())
    sess.set_vehicle('road_car')
    sess.edit(('front', 'spring', 'k'), '30')    # N/mm, kept in the session
    sess.run_log_replay('road_car', 'drive.csv')

A vehicle file names a corner file for each axle, or holds the corner
inline.  The session edits the vehicle data and the two corners alike
(:meth:`SuspensionSession.edit`); :meth:`SuspensionSession.save` writes
each edited part to its file.

A failed analysis returns ``completed`` False and its reason goes to
:attr:`SuspensionSession.warnings`.  The engine works in SI units; the
files hold mm, kg, N/mm, and N.s/mm.
"""

import copy
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from ...multibody.suspension import dampers, driving, racechrono
from . import _channels

__all__ = [
    'AXLES',
    'SuspensionSession',
    'alignment',
    'log_revision',
    'set_alignment',
]

DEG = 180.0 / math.pi
MM = 1.e3
#: The axles of a vehicle file, and their groups in the model tree.
AXLES = ('front', 'rear')
AXLE_GROUPS = {'Front axle': 'front', 'Rear axle': 'rear'}
#: The rack travel (m) at which the wheel angle per rack travel of a
#: linkage is taken for the log replay: the middle of the travel a lap
#: uses.  The ratio changes by 0.5 percent from 5 mm to 20 mm on a 967 kg
#: car with a double wishbone front axle.
STEER_GAIN_RACK = 0.01
#: The distance (m) between the points of a GPS path for the map of the
#: app: the best accuracy a phone GPS reports for a fix is 2 m, and ten
#: laps of a 4 km circuit are then 20000 points.
TRACK_SPACING = 2.0
#: The distance driven (m) the height of the map path is averaged over: a
#: GPS altitude is noisy from fix to fix, and the grade of a circuit
#: changes over a far longer distance.
HEIGHT_WINDOW = 40.0
#: The key of the camber and toe rows in an edit path: they are not values
#: of the corner file but the direction of its ``wheel.spin_axis``.
ALIGNMENT = '__alignment__'


def alignment(corner):
    """The design camber and toe of a corner file (deg): camber negative
    with the top of the wheel toward the car, toe positive for toe-in."""
    spin = np.asarray(corner['wheel']['spin_axis'], dtype='float64')
    spin = spin / np.linalg.norm(spin)
    return {'camber': -math.degrees(math.asin(float(spin[2]))),
            'toe': math.degrees(math.atan2(float(spin[0]), float(spin[1])))}


def set_alignment(corner, key, value):
    """Turn the ``wheel.spin_axis`` of a corner file to the camber or the
    toe ``value`` (deg); the other angle stays.

    :raises ValueError: for an angle past 30 deg
    """
    angles = alignment(corner)
    if key not in angles:
        raise ValueError(f"no alignment angle {key!r}")
    if not abs(float(value)) <= 30.0:
        raise ValueError(f"{key} must be within 30 deg, not {value}")
    angles[key] = float(value)
    camber, toe = (math.radians(angles[k]) for k in ('camber', 'toe'))
    corner['wheel']['spin_axis'] = [math.sin(toe) * math.cos(camber),
                                    math.cos(toe) * math.cos(camber),
                                    -math.sin(camber)]


def smooth_height(along, height, window=None):
    """The height of a path averaged over ``window`` (m) of the distance
    driven, centered on each point (less at the two ends).

    :param along: the distance driven to each point (m, not decreasing)
    :param height: the height at each point (m)
    :param window: the length averaged over (m), :data:`HEIGHT_WINDOW` by
        default
    """
    window = HEIGHT_WINDOW if window is None else float(window)
    along = np.asarray(along, dtype='float64')
    height = np.asarray(height, dtype='float64')
    total = np.concatenate([[0.0], np.cumsum(height)])
    lo = np.searchsorted(along, along - 0.5 * window, side='left')
    hi = np.searchsorted(along, along + 0.5 * window, side='right')
    return (total[hi] - total[lo]) / (hi - lo)


def log_revision(path):
    """Identify a replaced or edited log when its path stays the same."""
    if not path:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
            stat.st_ctime_ns)


def _replay_window(motion, start, length, steer, max_gap):
    """Limit the window to the common support of the solver inputs."""
    end = start + length
    if not math.isfinite(end) or length <= 0.0:
        raise ValueError("a replay needs a finite window of positive length")
    time = motion['time']
    required = ['ax', 'ay']
    if 'speed' in motion:
        required.append('speed')
    if steer:
        required.append('steering_wheel')
    valid = np.logical_and.reduce([np.isfinite(motion[key])
                                   for key in required])
    samples = time[valid]
    if not len(samples):
        raise ValueError("no common valid range for " + ', '.join(required))
    lo, hi = samples[0], samples[-1]
    # Reconstructing start + (last - start) can miss last by one ULP.
    last = min(hi, np.nextafter(end, np.inf))
    inside = (time >= max(start, lo)) & (time <= last)
    span = f"valid range {lo:.3f} to {hi:.3f} s"
    window = time[inside]
    if not valid[inside].all() or racechrono.time_gaps(window, max_gap).any():
        raise ValueError(f"gap in replay inputs within {lo:.3f} to "
                         f"{hi:.3f} s ({', '.join(required)})")
    if inside.sum() < 2:
        raise ValueError(f"no samples or too few from {start:g} to "
                         f"{end:g} s; {span}")
    # Either bound can lie inside a gap with no rows in the CSV.
    gaps = racechrono.time_gaps(samples, max_gap)
    starts = np.r_[lo, samples[1:][gaps]]
    ends = np.nextafter(np.r_[samples[:-1][gaps], hi], np.inf)
    clipped = not np.any((starts <= start) & (ends >= end))
    if clipped:
        motion['notes'].append(f"window clipped to {window[0]:.3f} to "
                               f"{window[-1]:.3f} s; {span}")
    return inside, window - window[0], float(window[0]), clipped


def _curve_text(model):
    """The damper curve of a model in words: the low-speed slopes and the
    force at the fastest table point of each direction."""
    curve = model.damper_curve
    mod = sys.modules[type(model).__module__]
    bump, rebound = (c * 1.e-3 for c in mod.low_speed_slopes(curve))
    return (f"curve: bump {bump:g}, rebound {rebound:g} N.s/mm at low "
            f"speed; {curve[1][0]:.0f} N at {curve[0][0] * MM:g} mm/s to "
            f"{curve[1][-1]:.0f} N at {curve[0][-1] * MM:g} mm/s")


def corner_outline(model):
    """The model tree items of a corner: ``[(item, [(property, text)])]``,
    every number with its unit, the points in the axes of the corner
    file."""

    def point(name):
        x, y, z = np.asarray(model.hp[name], dtype='float64') * MM
        return f"({x:.1f}, {y:.1f}, {z:.1f}) mm"

    def inertia(values):
        return "(" + ", ".join(f"{v:g}" for v in values) + ") kg m^2"

    items = [
        ("axle data", [(key.replace('_', ' '), f"{value:g}")
                       for key, value in sorted(model.vehicle.items())
                       if isinstance(value, (int, float))]),
        ("alignment", [
            ("convention", "at the design pose; camber - with the top "
                           "toward the car, toe + for toe-in")]),
        ("upright", [("mass", f"{model.upright_mass:g} kg"),
                     ("inertia", inertia(model.upright_inertia)),
                     ("wheel center", point('wheel_center')),
                     ("wheel radius", f"{model.wheel_radius * MM:.1f} mm")])]
    if model.has_rocker:
        items.append(("rocker", [
            ("mass", f"{model.rocker_mass:g} kg"),
            ("inertia", inertia(model.rocker_inertia)),
            ("pivot", point('rocker_pivot')),
            ("axis", str(list(model.rocker_axis)))]))
    if model.has_rack:
        items.append(("rack", [("mass", f"{model.rack_mass:g} kg"),
                               ("axis", str(list(model.rack_axis)))]))
    for arm, spec in sorted(model.arms.items()):
        items.append((f"{arm} arm", [("mass", f"{spec['mass']:g} kg"),
                                     ("links", ", ".join(spec['links']))]))
    for name, (kind, inner, outer) in model.links.items():
        items.append((name, [
            ("inner (" + kind + ")", point(inner)),
            ("outer (upright)", point(outer)),
            ("length", f"{model.link_length(name) * MM:.2f} mm")]))
    if model.has_rocker:
        length = np.linalg.norm(model.hp['pushrod_outer']
                                - model.hp['pushrod_inner']) * MM
        items.append((model.rod_kind, [
            (model.rod_body if model.rod_body == 'upright'
             else f"{model.rod_body} arm", point('pushrod_outer')),
            ("rocker", point('pushrod_inner')),
            ("length", f"{length:.2f} mm")]))
    if model.has_strut:
        items.append(("strut", [
            ("upright point", point('strut_outer')),
            ("top mount", point('strut_inner')),
            ("constraint", "the top mount stays on the strut axis")]))
    if model.has_arm:
        items.append(("trailing arm", [
            ("inner pivot", point('arm_inner')),
            ("outer pivot", point('arm_outer')),
            ("constraint", "revolute about the pivot axis")]))
    on = model.spring_body()
    items.append(("spring", [
        ("rate", f"{model.spring_k * 1.e-3:g} N/mm"),
        ("damping", f"{model.spring_c * 1.e-3:g} N.s/mm"
         if model.damper_curve is None else _curve_text(model)),
        (on.replace('arm_', '') + " point",
         point(model.spring_point_name())),
        ("chassis point", point('spring_chassis')),
        ("free length offset", f"{model.spring_free_offset * MM:g} mm")]))
    if model.arb is not None:
        items.append(("anti-roll bar", [
            ("torsion rate", f"{model.arb['k']:g} N m/rad "
                             f"({model.arb['k'] / DEG:.1f} N m/deg)"),
            ("bar pivot", point('arb_pivot')),
            ("arm tip", point('arb_tip')),
            ("mass", f"{model.arb['mass']:g} kg")]))
    items.append(("tire", [
        ("vertical rate", f"{model.tire_k * 1.e-3:g} N/mm"),
        ("damping", f"{model.tire_c * 1.e-3:g} N.s/mm")]))
    if model.stops is not None:
        st = model.stops
        items.append(("travel stops", [
            ("bump stop at", f"{st['bump_travel'] * MM:+.1f} mm"),
            ("droop stop at", f"{st['droop_travel'] * MM:+.1f} mm"),
            ("rate", f"{st['k'] * 1.e-3:g} N/mm + "
                     f"{st['k2'] * 1.e-6:g} N/mm^2 d")]))
    return items


class SuspensionSession(object):
    """The vehicle files, the picked vehicle with its edits, and the
    analyses of a vehicle.

    :ivar engine: The :class:`~._engine.Engine` the analyses run on.
    :ivar vehicle_stem: The vehicle of the model tree (the stem of a
        bundled file or the path of an added one), or None.
    :ivar vehicle_raw: ``{stem: data}`` of the vehicle files with unsaved
        edits.
    :ivar axle_raw: ``{(stem, axle): data}`` of the corners with unsaved
        edits.
    :ivar dirty: ``{(stem, part)}`` of the edited parts (``vehicle``,
        ``front``, ``rear``).
    :ivar extra_vehicles: Vehicle files beside the bundled ones (absolute
        paths; the path is the stem), for example converted Assetto Corsa
        data.
    :ivar warnings: ``dict(level, source, joint, message)`` of the last
        analysis run.
    """

    def __init__(self, engine):
        self.engine = engine
        self.warnings = []
        self.vehicle_stem = None
        self.vehicle_raw = {}
        self.axle_raw = {}
        self.dirty = set()
        self.extra_vehicles = []

    @staticmethod
    def _entry(level, source, joint, message):
        return {'level': level, 'source': source, 'joint': joint,
                'message': message}

    def vehicles(self):
        """``[(stem, name)]`` of the bundled vehicle files and the added
        ones (see :meth:`add_vehicle_file`)."""
        folder = self.engine.car.DATA_DIR
        out = []
        for fname in sorted(os.listdir(folder)):
            if fname.endswith('.json'):
                with open(os.path.join(folder, fname)) as fobj:
                    out.append((fname[:-5], json.load(fobj)['name']))
        for path in self.extra_vehicles:
            name = self.vehicle_data(path).get('name', os.path.basename(path))
            out.append((path, f"{name} ({os.path.basename(path)})"))
        return out

    def add_vehicle_file(self, path):
        """List a vehicle file beside the bundled ones.

        :return: its stem (the absolute path)
        :raises ValueError: when the file does not make a vehicle
        """
        path = os.path.abspath(str(path))
        with open(path) as fobj:
            data = json.load(fobj)
        try:
            self.engine.car.VehicleModel(data, base_dir=os.path.dirname(path))
        except Exception as exc:
            raise ValueError(f"{path} is not a vehicle file: {exc}") from exc
        if path not in self.extra_vehicles:
            self.extra_vehicles.append(path)
        return path

    def import_ac_vehicle(self, folder, target):
        """Convert Assetto Corsa car data (the ``data`` folder of a car:
        ``car.ini``, ``suspensions.ini``, ``tyres.ini``, ...) to a vehicle
        file ``target`` with its two corner files beside it
        (``<name>_front.json``, ``<name>_rear.json``), and list it.

        The conversion is :func:`._ac_vehicle.
        vehicle_data`; its assumptions go into the files.  The brake
        share of ``brakes.ini`` and the drive split of ``drivetrain.ini``
        become the ``brake_bias`` and ``drive_split`` of the vehicle; the
        KN5 model of the car (:func:`._kn5.find_body`),
        when it is there, becomes its ``body`` (the path from the vehicle
        file) for the 3D view.

        :return: the stem of the vehicle (the absolute path of ``target``)
        """
        from . import _ac_vehicle as vehicle_candidate
        from . import _kn5 as kn5

        data = vehicle_candidate.vehicle_data(folder)
        shares = vehicle_candidate.shares(folder)
        target = Path(target)
        if '.json' != target.suffix:
            target = target.with_suffix('.json')

        def plain(value):
            if hasattr(value, 'tolist'):
                return value.tolist()
            raise TypeError(f"not JSON: {type(value).__name__}")

        for axle_name in ("front", "rear"):
            corner = target.parent / f"{target.stem}_{axle_name}.json"
            with open(corner, 'w') as fobj:
                json.dump(data[axle_name], fobj, indent=2, default=plain)
                fobj.write("\n")
            data[axle_name] = corner.name
        data['source'] = (f"{data.get('source', '')}; converted from "
                          f"{os.path.abspath(str(folder))}")
        if 'front_brake_share' in shares:
            data['brake_bias'] = shares['front_brake_share']
        if 'front_drive_share' in shares:
            data['drive_split'] = shares['front_drive_share']
        body = kn5.find_body(folder)
        if body is not None:
            data['body'] = os.path.relpath(body, target.parent)
        with open(target, 'w') as fobj:
            json.dump(data, fobj, indent=2, default=plain)
            fobj.write("\n")
        return self.add_vehicle_file(target)

    def vehicle_design(self, stem, setups=None):
        """The vehicle at its design pose, for the 3D view before any run.

        :return: dict with ``models`` (``{corner: model}``) and ``pose``
            (a :func:`suspension.car.vehicle_pose`)
        """
        car = self.engine.car
        vm = self._vehicle(stem, setups)
        models = car.corner_models(self.engine.mbs, vm)
        s, h = car.build(self.engine.mbs, vm, models=models)
        return {'models': models, 'pose': car.vehicle_pose(s, h)}

    def vehicle_body(self, stem):
        """The body surface of a vehicle file with a ``body`` (a KN5 model,
        the path from the vehicle file), or None.

        :return: None, or the dict of :func:`._kn5.
            body_surface` (m, the origin on the road under the middle of
            the wheels)
        :raises ValueError: when the file is not a KN5 model
        :raises OSError: when the file is not there
        """
        from . import _kn5 as kn5

        ref = self.vehicle_data(stem).get('body')
        if not ref:
            return None
        path = Path(ref)
        if not path.is_absolute():
            path = self._vehicle_file(stem).parent / path
        return kn5.body_surface(path)

    def vehicle_defaults(self, stem):
        """The run inputs and notes a vehicle file gives: ``brake_bias``
        and ``drive_split`` (front shares, None when absent) and
        ``assumptions`` (the list of its data assumptions)."""
        data = self.vehicle_data(stem)
        return {'brake_bias': data.get('brake_bias'),
                'drive_split': data.get('drive_split'),
                'assumptions': list(data.get('assumptions', []))}

    def _setup(self, vm):
        return {axle: self.engine.tuning.baseline(getattr(vm, axle))
                for axle in AXLES}

    def vehicle_setup(self, stem):
        """The adjustable fields of each axle, with any vehicle edits."""
        return self._setup(self._vehicle(stem, None))

    def setup_controls(self, stem):
        """Return the baseline and each damper's measured click range."""
        vm = self._vehicle(stem, None)
        ranges = {axle: self.engine.tuning.click_range(getattr(vm, axle))
                  for axle in AXLES}
        return self._setup(vm), ranges

    def _vehicle_file(self, stem):
        path = Path(stem)
        if not path.exists():
            path = Path(self.engine.car.DATA_DIR) / f"{stem}.json"
        return path

    def _corner_path(self, ref, base_dir):
        """The file of a corner reference of a vehicle file, as
        :class:`suspension.car.VehicleModel` resolves it."""
        path = Path(ref)
        if not path.is_absolute() and (Path(base_dir) / path).exists():
            path = Path(base_dir) / path
        if not path.exists():
            path = Path(self.engine.model.DATA_DIR) / f"{ref}.json"
        return os.path.abspath(str(path))

    def set_vehicle(self, stem):
        """The vehicle of the tree and the Vehicle tab."""
        self.vehicle_stem = stem

    # The vehicle data and its edits.

    def vehicle_data(self, stem):
        """The vehicle file data with the unsaved edits (a copy); an axle
        is as the file has it, a corner file name or the corner inline."""
        if stem in self.vehicle_raw:
            return copy.deepcopy(self.vehicle_raw[stem])
        with open(self._vehicle_file(stem)) as fobj:
            return json.load(fobj)

    def axle_file(self, stem, axle):
        """The corner file of an axle of a vehicle, or None when the
        vehicle file holds the corner inline."""
        ref = self.vehicle_data(stem)[axle]
        if isinstance(ref, dict):
            return None
        return self._corner_path(ref, self._vehicle_file(stem).parent)

    def axle_data(self, stem, axle):
        """The corner data of an axle with the unsaved edits (a copy)."""
        if (stem, axle) in self.axle_raw:
            return copy.deepcopy(self.axle_raw[(stem, axle)])
        path = self.axle_file(stem, axle)
        if path is None:
            return self.vehicle_data(stem)[axle]
        with open(path) as fobj:
            return json.load(fobj)

    def part_file(self, stem, part):
        """The file that holds a part (``vehicle``, ``front``, ``rear``) of
        a vehicle."""
        if part in AXLES and self.axle_file(stem, part) is not None:
            return self.axle_file(stem, part)
        return os.path.abspath(str(self._vehicle_file(stem)))

    def model_data(self, stem):
        """The vehicle and both resolved corners, including unsaved edits."""
        raw = self.vehicle_data(stem)
        for axle in AXLES:
            raw[axle] = self.axle_data(stem, axle)
        return raw

    def _vehicle(self, stem, setups, parts=None):
        raw = self.model_data(stem)
        raw.update(parts or {})
        vm = self.engine.car.VehicleModel(
            raw, base_dir=self._vehicle_file(stem).parent)
        return vm.with_setup(**(setups or {}))

    #: The vehicle file keys the tree edits, with their units.
    VEHICLE_KEYS = ('sprung_mass', 'front_fraction', 'cg_height',
                    'wheelbase', 'sprung_inertia', 'steer_ratio')
    #: The keys a vehicle file may leave out: the tree shows them empty,
    #: and an edit adds them.
    OPTIONAL_KEYS = ('steer_ratio',)
    VEHICLE_UNITS = {
        'wheelbase': "mm", 'sprung_mass': "kg", 'front_fraction': "",
        'cg_height': "mm", 'sprung_inertia': "kg m^2", 'steer_ratio': "",
        'cornering_stiffness': "N/deg", 'mu': "", 'mu_x': "", 'shape': "",
        'curvature': "", 'reference_load': "N", 'load_exponent': "",
        'longitudinal_stiffness': "N", 'relaxation_length': "m",
        'fz0': "N", 'stiffness': "",
    }
    #: The corner file blocks behind each model tree item of an axle.
    EDIT_BLOCKS = {
        'axle data': (('vehicle',),),
        'upright': (('upright',), ('wheel',)),
        'rocker': (('rocker',),),
        'rack': (('rack',),),
        'pushrod': (('pushrod',),),
        'pullrod': (('pushrod',),),
        'strut': (('strut',),),
        'trailing arm': (('arm',),),
        'spring': (('spring',),),
        'anti-roll bar': (('arb',),),
        'tire': (('tire',),),
        'travel stops': (('stops',),),
    }
    #: The unit of a corner file value, by its key (the file stores mm, kg,
    #: N/mm, N.s/mm).
    EDIT_UNITS = {
        'mass': "kg", 'inertia': "kg m^2", 'radius': "mm", 'center': "mm",
        'free_length_offset': "mm", 'bump_travel': "mm",
        'droop_travel': "mm", 'k2': "N/mm^2", 'c': "N.s/mm",
        'knee': "mm/s", 'bump': "N.s/mm", 'rebound': "N.s/mm",
        'clicks': "clicks", 'bump_clicks': "clicks",
        'rebound_clicks': "clicks", 'velocity': "mm/s", 'force': "N",
        'corner_mass': "kg", 'wheelbase': "mm", 'cg_height': "mm",
        'half_track': "mm", 'ride_height': "mm", 'axis': "unit vector",
        'spin_axis': "unit vector",
    }

    @staticmethod
    def _tire_items(block, prefix=()):
        """``(keys, value)`` of the numbers and lists of a tire block, the
        nested ``magic_formula`` block too."""
        out = []
        for key, value in sorted(block.items()):
            if isinstance(value, dict):
                out += SuspensionSession._tire_items(value, prefix + (key,))
            elif isinstance(value, (int, float, list)) \
                    and not isinstance(value, bool):
                out.append((prefix + (key,), value))
        return out

    def outline(self):
        """The model tree of the picked vehicle as ``[(group, [(item,
        [(property, text)])])]``, every number with its unit: the vehicle
        data, then the corner of each axle.  Empty without a vehicle."""
        stem = self.vehicle_stem
        if stem is None:
            return []
        data = self.vehicle_data(stem)
        rows = [("name", data.get('name', stem))]
        for key in self.VEHICLE_KEYS:
            if key in data:
                rows.append((key.replace('_', ' '),
                             f"{data[key]} {self.VEHICLE_UNITS[key]}"
                             .strip()))
        for keys, value in self._tire_items(data.get('tire', {})):
            name = " / ".join(k.replace('_', ' ') for k in keys)
            rows.append((f"tire {name}",
                         f"{value} {self.VEHICLE_UNITS.get(keys[-1], '')}"
                         .strip()))
        rows.append(("file", os.path.basename(self.part_file(stem,
                                                             'vehicle'))))
        if (stem, 'vehicle') in self.dirty:
            rows.append(("state", "unsaved edits"))
        out = [("Vehicle", [("vehicle data", rows)])]
        for group, axle in AXLE_GROUPS.items():
            model = self.engine.model.CornerModel(self.axle_data(stem, axle))
            items = corner_outline(model)
            state = [("file", os.path.basename(self.part_file(stem, axle)))]
            if (stem, axle) in self.dirty:
                state.append(("state", "unsaved edits"))
            items[0] = (items[0][0], items[0][1] + state)
            out.append((group, items))
        return out

    def _unit(self, data, path):
        key = path[-1] if not isinstance(path[-1], int) else path[-2]
        if 'k' == key:
            return {'arb': "N m/rad", 'bushings': "N/mm"}.get(path[0],
                                                              "N/mm")
        if 'k_rot' == key:
            return "N m/rad"
        value = data
        for step in path:
            value = value[step]
        if isinstance(value, list) and 3 == len(value) \
                and key not in self.EDIT_UNITS:
            return "mm"
        return self.EDIT_UNITS.get(key, "")

    def editable(self, group, name):
        """The file values behind a model tree item: ``[(label, path,
        unit, text)]``.  ``path`` is the part (``vehicle``, ``front``,
        ``rear``) and the keys into its data, for :meth:`edit`; the
        numbers are in the units of the file."""
        stem = self.vehicle_stem
        if stem is None:
            return []
        if 'Vehicle' == group:
            data = self.vehicle_data(stem)
            rows = [(key, ('vehicle', key), self.VEHICLE_UNITS[key],
                     json.dumps(data.get(key)))
                    for key in self.VEHICLE_KEYS
                    if key in data or key in self.OPTIONAL_KEYS]
            for keys, value in self._tire_items(data.get('tire', {})):
                rows.append((f"tire / {' / '.join(keys)}",
                             ('vehicle', 'tire') + keys,
                             self.VEHICLE_UNITS.get(keys[-1], ""),
                             json.dumps(value)))
            return rows
        axle = AXLE_GROUPS.get(group)
        if axle is None:
            return []
        data = self.axle_data(stem, axle)
        if 'alignment' == name:
            # + 0.0: no "-0" for a zero angle.
            return [(key, (axle, ALIGNMENT, key), "deg",
                     f"{value + 0.0:.4g}")
                    for key, value in alignment(data).items()]
        if name in data.get('links', {}):
            blocks = (('links', name),)
        elif name.endswith(' arm') and name[:-4] in data.get('arms', {}):
            blocks = (('arms', name[:-4]),)
        else:
            blocks = self.EDIT_BLOCKS.get(name, ())
        rows = []

        def walk(node, path, skip):
            for key, value in node.items():
                if 'note' == key:
                    continue
                here = path + (key,)
                if isinstance(value, dict):
                    walk(value, here, skip)
                elif isinstance(value, (int, float, str, list)) \
                        and not isinstance(value, bool):
                    rows.append((" / ".join(str(k) for k in here[skip:]),
                                 (axle,) + here, self._unit(data, here),
                                 json.dumps(value)))

        for block in blocks:
            node = data
            for key in block:
                node = node.get(key) if isinstance(node, dict) else None
            if isinstance(node, dict):
                walk(node, block, len(block))
        return rows

    def edit(self, path, text):
        """Change a value of the picked vehicle (see :meth:`editable`).
        The change is kept in the session; :meth:`save` writes it.

        :param path: the part and the keys into its data
        :param text: the new value as JSON (a number, a list, a string)
        :raises ValueError: for a value of another type or a vehicle the
            change breaks (the vehicle keeps its last valid state)
        """
        stem = self.vehicle_stem
        part, keys = path[0], tuple(path[1:])
        if 'vehicle' == part:
            data = self.vehicle_data(stem)
        else:
            data = self.axle_data(stem, part)
        try:
            value = json.loads(text)
        except ValueError:
            value = json.loads(f"[{text}]") if ',' in str(text) else text
        where = '/'.join(str(k) for k in path)
        if part in AXLES and ALIGNMENT == keys[0]:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{where} takes a number, not {text!r}")
            set_alignment(data, keys[1], value)
        else:
            node = data
            for key in keys[:-1]:
                node = node[key]
            # A key the file leaves out takes a number.
            old = 0.0 if keys[-1] in self.OPTIONAL_KEYS \
                and node.get(keys[-1]) is None else node[keys[-1]]
            if isinstance(old, (int, float)) and not isinstance(old, bool):
                if isinstance(value, bool) \
                        or not isinstance(value, (int, float)):
                    raise ValueError(f"{where} takes a number, not "
                                     f"{text!r}")
            elif isinstance(old, list):
                if not isinstance(value, list) or len(value) != len(old):
                    raise ValueError(f"{where} takes a list of {len(old)} "
                                     "values")
            node[keys[-1]] = value
        # The vehicle must still build and stand on its wheels.
        if part in AXLES:
            parts = {part: copy.deepcopy(data)}
        else:
            parts = {key: value for key, value in data.items()
                     if key not in AXLES}
        self._settle(self._vehicle(stem, None, parts))
        if part in AXLES:
            self.axle_raw[(stem, part)] = data
        else:
            self.vehicle_raw[stem] = data
        self.dirty.add((stem, part))

    def _settle(self, vm):
        """Put a vehicle at rest on its wheels.

        :raises ValueError: when it finds no static equilibrium
        """
        try:
            system, _ = self.engine.car.build(self.engine.mbs, vm)
            result = system.find_equilibrium(tol=1e-10)
        except RuntimeError as exc:
            raise ValueError(f"the changed vehicle does not assemble: "
                             f"{exc}") from exc
        if not result['converged']:
            raise ValueError("the changed vehicle finds no static "
                             f"equilibrium: {result['message']}")

    def edit_state(self):
        """The unsaved edits, for :meth:`restore_edits` (a cancelled
        change)."""
        return copy.deepcopy((self.vehicle_raw, self.axle_raw, self.dirty))

    def restore_edits(self, state):
        self.vehicle_raw, self.axle_raw, self.dirty = copy.deepcopy(state)

    def save(self, stem=None):
        """Write every edited part of a vehicle (the picked one by default)
        to its file: the vehicle data to the vehicle file, a corner to its
        corner file or, when the vehicle file holds it inline, to the
        vehicle file.

        :return: the paths written
        """
        stem = stem or self.vehicle_stem
        parts = sorted(part for name, part in self.dirty if name == stem)
        written = []
        data = self.vehicle_data(stem)
        inline = False
        for axle in AXLES:
            if axle not in parts:
                continue
            path = self.axle_file(stem, axle)
            if path is None:
                data[axle] = self.axle_data(stem, axle)
                inline = True
                continue
            with open(path, 'w') as fobj:
                json.dump(self.axle_data(stem, axle), fobj, indent=2)
                fobj.write("\n")
            written.append(path)
        if 'vehicle' in parts or inline:
            path = os.path.abspath(str(self._vehicle_file(stem)))
            with open(path, 'w') as fobj:
                json.dump(data, fobj, indent=2)
                fobj.write("\n")
            written.append(path)
        self.vehicle_raw.pop(stem, None)
        for axle in AXLES:
            self.axle_raw.pop((stem, axle), None)
        self.dirty = {(name, part) for name, part in self.dirty
                      if name != stem}
        return written

    def vehicle_readouts(self, stem, setups=None):
        """The ride and roll numbers of each axle of a vehicle: the corner
        readouts of :func:`tuning.readouts` at the corner sprung masses.

        :return: dict with ``completed``, ``message``, ``front``, ``rear``
        """
        self.warnings = []
        try:
            vm = self._vehicle(stem, setups)
            out = {axle_name: self.engine.tuning.readouts(
                self.engine.mbs, model,
                vm.corner_sprung_mass(axle_name == 'front'))
                for axle_name, model in (('front', vm.front),
                                         ('rear', vm.rear))}
        except Exception as exc:
            self.warnings.append(self._entry(
                'error', 'vehicle', None, f"vehicle readouts failed: {exc}"))
            return {'completed': False, 'message': str(exc)}
        out.update({'completed': True, 'message': ''})
        return out

    DEFAULT_BRAKE_BIAS = 0.65
    #: Drive layouts of the Vehicle tab: (label, front share).
    DRIVES = (('rear drive', 0.0), ('front drive', 1.0),
              ('all-wheel drive 40 / 60', 0.4))

    def _tracks(self, log):
        """Return the positions for lap overlays and the reduced 3D map."""
        try:
            track = self.engine.racechrono.gps_track(log)
        except self.engine.racechrono.MissingPosition:
            return None, None
        along = np.concatenate([[0.0], np.cumsum(np.hypot(
            np.diff(track['x']), np.diff(track['y'])))])
        step = np.floor(along / TRACK_SPACING)
        keep = np.concatenate([[True], np.diff(step) > 0.0])
        keep[-1] = True
        out = {key: track[key][keep] for key in ('time', 'x', 'y')}
        out['laps'] = track.get('laps', [])
        out['z'] = None
        if track['z'] is not None:
            height = smooth_height(along[keep], track['z'][keep])
            out['z'] = height - height.min()
        return track, out

    def _read_csv(self, path):
        revision = log_revision(path)
        log = self.engine.racechrono.read_csv(path)
        if revision != log_revision(path):
            raise ValueError("the log changed while being read")
        return log, revision

    def read_log(self, path):
        """Read driver channels and, independently, the optional GPS map.

        A successful read needs neither a selected vehicle nor a replay.
        ``driver`` holds :func:`racechrono.driver_channels`, ``gps`` the
        positions of :func:`racechrono.gps_track` or None, and ``track``
        the map of :meth:`log_track`, including any reason it is absent.
        """
        self.warnings = []
        try:
            log, revision = self._read_csv(path)
            driver = self.engine.racechrono.driver_channels(log)
        except (OSError, ValueError) as exc:
            self.warnings.append(self._entry(
                'error', 'vehicle', None, f"the log is not read: {exc}"))
            return {'completed': False, 'message': str(exc)}
        try:
            gps, track = self._tracks(log)
            message = "the log has no GPS position"
        except ValueError as exc:
            gps, track, message = None, None, str(exc)
            driver['notes'].append(f"No map: {message}")
        if track is None:
            track = {'completed': False, 'message': message,
                     'laps': driver['laps']}
        else:
            track.update(completed=True, message='',
                         path=os.path.abspath(str(path)))
        return {'completed': True, 'message': '', 'driver': driver,
                'revision': revision, 'gps': gps, 'log': log,
                'track': track, 'path': os.path.abspath(str(path))}

    def log_track(self, path):
        """The GPS path of a RaceChrono log on a flat map
        (:func:`suspension.racechrono.gps_track`), a point every
        :data:`TRACK_SPACING`.

        :return: dict with ``completed``, ``message``, ``path``, ``time``
            (s from the first timestamp of the log), ``x`` (east, m),
            ``y`` (north, m), ``z`` (m above the lowest point,
            smoothed over :data:`HEIGHT_WINDOW`; None for a log without
            an altitude), and ``laps`` (a list of ``(number, start, end)``
            spans in seconds from the first timestamp of the log, or an
            empty list if no laps are available)
        """
        out = self.read_log(path)
        return out.get('track', out)

    def run_log_replay(self, stem, path, start=0.0, length=60.0,
                       gyro_axes=('x', 'y', 'z'), gyro_signs=(1, 1, 1),
                       brake_bias=None, drive_split=None, setups=None,
                       rigid_tire=False):
        """Replay the accelerations of a RaceChrono log on a vehicle
        (:func:`suspension.replay.acceleration_replay`) and compare the body
        rates with the gyro of the log.

        :param start: the start of the window (s from the first sample)
        :param length: the length of the window (s)
        :param brake_bias: front brake share (vehicle value or 0.65)
        :param drive_split: front drive share (vehicle value or 0)
        :param setups: setup fields keyed by ``front`` or ``rear``
        :param rigid_tire: multiply tire stiffness and damping by
            :data:`suspension.replay.RIGID_TIRE`
        :return: dict with ``completed`` (also true for a plottable partial
            run with a ``stop_reason``), ``message``, the run, ``start``
            (first replayed sample in seconds from log start), ``log_time``
            (s from the window start), ``measured`` (``{name: rad/s}``),
            ``logged`` (``{name: samples}`` of the ``speed``, m/s, the
            ``yaw_rate`` (rad/s), ``steering_wheel`` (rad), pedal positions
            (%), pressure (Pa), gear and rpm, when present at ``log_time``),
            ``comparison`` (``{name: dict}`` of
            :func:`suspension.replay.compare`), ``notes``, ``speed``,
            ``steered`` (the front wheels follow the steering wheel angle
            of the log by the ``steer_ratio`` of the vehicle),
            ``unsteered`` (None, or why the rack stays), ``steer_ratio``,
            ``wheel_angle`` (rad, + left: the mean front wheel angle asked
            for, at ``time``), and ``track`` (the GPS path of the whole
            log as :meth:`log_track` gives it, or None). ``measured`` and
            ``logged`` retain gaps as NaN and omit channels with fewer
            than two finite samples. ``inputs`` records the resolved model,
            setup, options and requested window. ``clipped`` means the
            window extended beyond the supported input range. ``replay_input``
            retains the driving samples before solver resampling or a stop.
        """
        rc = self.engine.racechrono
        rp = self.engine.replay
        self.warnings = []
        try:
            log, revision = self._read_csv(path)
            motion = rc.vehicle_motion(log, tuple(gyro_axes),
                                       tuple(gyro_signs))
            recorded = rc.driver_channels(log)
            try:
                track = self._tracks(log)[1]
            except ValueError as exc:
                motion['notes'].append(f"No map: {exc}")
                track = None
            vm = self._vehicle(stem, setups)
            steer = 'steering_wheel' in motion and vm.steer_ratio is not None

            def share(key, value, default):
                if value is None:
                    value = vm.raw.get(key)
                return default if value is None else float(value)

            brake_bias = share('brake_bias', brake_bias,
                               self.DEFAULT_BRAKE_BIAS)
            drive_split = share('drive_split', drive_split, self.DRIVES[0][1])
            inputs = {
                'model': vm.raw, 'setups': self._setup(vm),
                'options': {'brake_bias': brake_bias,
                            'drive_split': drive_split,
                            'rigid_tire': bool(rigid_tire)},
                'window': (float(start), float(length)),
                'gyro_axes': tuple(gyro_axes), 'gyro_signs': tuple(gyro_signs),
                'sources': motion['sources'], 'mu': vm.mu,
                'tire_factor': rp.RIGID_TIRE if rigid_tire else 1.,
            }
            inside, tw, start, clipped = _replay_window(
                motion, float(start), float(length), steer, rc.MAX_GAP)
            driver = {'time': tw, 'ax': motion['ax'][inside],
                      'ay': motion['ay'][inside]}
            if 'speed' in motion:
                driver['speed_samples'] = motion['speed'][inside]
                speed = float(np.mean(driver['speed_samples']))
            else:
                speed = 20.0
                motion['notes'].append("no speed: assuming 20 m/s")
            driver['speed'] = speed
            # The front wheels steer as logged when the log has the
            # steering wheel angle and the vehicle its steering ratio.
            rack, gain, steering = None, None, "the log has no steering angle"
            if 'steering_wheel' in motion:
                steering = "the vehicle file has no steer_ratio"
                if steer:
                    # The linkage of the model gives the rack travel of a
                    # wheel angle, with the side the rack moves to (a rack
                    # ahead of or behind the axle).
                    gain = self.engine.car.kinematic_steer(
                        self.engine.mbs, vm, STEER_GAIN_RACK) \
                        / STEER_GAIN_RACK
                    driver['steering_wheel'] = motion['steering_wheel'][inside]
                    wheel = driver['steering_wheel'] / vm.steer_ratio
                    rack = wheel / gain
                    steering = None
            run = rp.acceleration_replay(
                self.engine.mbs, vm, tw, driver['ax'], driver['ay'],
                speed=speed, record_dt=0.01, rack=rack, **inputs['options'])
            yaw_note = None
            if 'yaw_stiffness' in run:
                inputs['yaw_stiffness'] = run['yaw_stiffness']
                if 'yaw_moment' in run and len(run['yaw_moment']):
                    peak = float(np.max(np.abs(run['yaw_moment'])))
                    yaw_note = (
                        "Replay rig restrains yaw: stiffness "
                        f"{run['yaw_stiffness']:.3g} N m/rad, peak absolute "
                        f"fixture reaction moment {peak:.3g} N m "
                        "(not measured).")
            if run.get('grip_warning'):
                self.warnings.append(self._entry(
                    'warning', 'vehicle', None, f"log: {run['grip_warning']}"))
            if len(run['time']) < 2:
                raise ValueError(run.get('stop_reason') or
                                 "too few replay samples to plot")
            if run.get('stop_reason'):
                motion['notes'].append(
                    f"partial replay through {run['time'][-1]:.3f} s: "
                    f"{run['stop_reason']}")
            if run.get('lift_time') is not None:
                motion['notes'].append(
                    f"At {run['lift_time']:.3f} s from replay start, a "
                    "simulated wheel reaches zero normal load, but prescribed "
                    "longitudinal force split and lateral damping remain "
                    "applied. Real wheel lift cannot be inferred.")
            angle = (np.zeros_like(run['time'], dtype='float64')
                     if gain is None else run['rack'] * gain)
            # Subtracting the window start can lose one log-clock ULP.
            last = run['time'][-1]
            end = last + np.spacing(start + last)
            count = np.searchsorted(tw, end, side='right')
            run['measured_travel'] = dampers.measured_travel(
                log, inside, count)
            tw = np.minimum(tw[:count], last)
            measured, logged, comparison = {}, {}, {}
            for key in ('roll_rate', 'pitch_rate', 'speed', 'yaw_rate',
                        'steering_wheel'):
                if key not in motion:
                    continue
                value = motion[key][inside][:count]
                good = np.isfinite(value)
                if good.sum() < 2:
                    continue
                if key in ('roll_rate', 'pitch_rate'):
                    measured[key] = value
                    comparison[key] = rp.compare(
                        run['time'], run[key], tw[good], value[good])
                else:
                    logged[key] = value
            raw = {key: recorded['data'][key][inside][:count]
                   for key in (*_channels.DRIVER_LOGS, 'longitudinal_acc')
                   if key in recorded['data']}
            for key in _channels.DRIVER_LOGS:
                if key in raw and np.isfinite(raw[key]).sum() >= 2:
                    logged[key] = raw[key]
            note = driving.brake_pressure_note(raw)
            if note:
                motion['notes'].append(note)
        except Exception as exc:
            self.warnings.append(self._entry(
                'error', 'vehicle', None, f"log replay failed: {exc}"))
            return {'completed': False, 'message': str(exc)}
        for note in motion['notes']:
            level = getattr(note, 'level', 'warning')
            self.warnings.append(self._entry(level, 'vehicle', None,
                                             f"log: {note}"))
        if yaw_note is not None:
            motion['notes'].append(yaw_note)
            self.warnings.append(self._entry('info', 'vehicle', None,
                                             f"log: {yaw_note}"))
        if steering is not None:
            self.warnings.append(self._entry(
                'warning', 'vehicle', None,
                f"log replay: the wheels are not steered ({steering})"))
        run.update({'completed': True, 'message': '', 'log_time': tw,
                    'inputs': inputs, 'replay_input': driver,
                    'revision': revision, 'clipped': clipped,
                    'steered': steering is None, 'unsteered': steering,
                    'steer_ratio': vm.steer_ratio,
                    'track': track, 'wheel_angle': angle,
                    'rigid_tire': bool(rigid_tire),
                    'measured': measured, 'comparison': comparison,
                    'logged': logged,
                    'notes': [str(note) for note in motion['notes']],
                    'speed': speed,
                    'path': os.path.abspath(str(path)),
                    'start': float(start)})
        return run

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
