# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Settings-only files for the calibrated Log A/B model."""

from dataclasses import asdict
import json
import math
from pathlib import Path
import stat
import sys

from PySide6.QtCore import QSaveFile

from tracklab import calibrated, paired, vehicle
from tracklab.tools.tune_settings import check_precision


RATES = {
    f'{axle}_{part}': unit
    for axle in ('front', 'rear')
    for part, unit in (('spring', 'N/mm'), ('damper', 'N s/mm'),
                       ('bar', 'N m/rad'))
}
UNITS = dict.fromkeys(RATES, 'factor') | dict.fromkeys(
    vehicle.ALIGNMENT_LIMITS, 'deg delta')
MATCH_A = vehicle.Suspension()
_FORMAT = 'solvcon/log-ab-setup'
_VERSION = 1
_MODEL_REVISION = 1
_MAX_JSON = 256 * 1024
_LEGACY_NOTICE = (
    'Legacy rates applied to the current A. Alignment matches current A; '
    'this does not reproduce the old absolute alignment.')


def baseline(model):
    """Return the design quantities in the units used by the editor."""
    values = {}
    for axle in ('front', 'rear'):
        corner = getattr(model, axle)
        sx, sy, sz = corner.spin_axis
        values.update({
            f'{axle}_spring': corner.spring_k / 1000,
            f'{axle}_damper': corner.spring_c / 1000,
            f'{axle}_bar': corner.arb['k'],
            f'{axle}_camber': math.degrees(
                math.atan2(-sz, math.hypot(sx, sy))),
            f'{axle}_toe': math.degrees(math.atan2(sx, sy)),
        })
    lower, upper = model.front.kingpin_joints()
    dx, _, dz = model.front.hp[upper] - model.front.hp[lower]
    values['caster'] = math.degrees(math.atan2(-dx, dz))
    return values


def model_context():
    model = vehicle.vehicle_model(calibrated.MODEL.profile)
    return {
        'id': 'mx5-calibrated-log',
        'revision': _MODEL_REVISION,
        'profile': calibrated.MODEL.profile,
        'baseline': {key: round(float(value), 10)
                     for key, value in baseline(model).items()},
        'baseline_units': RATES | dict.fromkeys(
            vehicle.ALIGNMENT_LIMITS, 'deg'),
    }


def max_percent(key, source):
    # Leave headroom for the UI and model's multiply/divide conversions.
    scale = 1 if key.endswith('_bar') else 1000
    return (sys.float_info.max / 2) / max(1, (source * scale) / 100)


def validate(suspension):
    """Check that the editor and the native model can represent these edits."""
    try:
        check_precision(suspension)
        model = vehicle.vehicle_model(calibrated.MODEL.profile)
        base = baseline(model)
        if any(100 * getattr(suspension, key) > max_percent(key, base[key])
               for key in RATES):
            raise ValueError('Suspension rate is too large.')
        suspension.apply(model)
    except OverflowError as exc:
        raise ValueError('Suspension rate is too large.') from exc
    return suspension


def _suspension(params, fields):
    if type(params) is not dict or params.keys() != fields.keys():
        raise ValueError('Missing or unknown B parameter.')
    return validate(vehicle.Suspension(**params))


def document(suspension):
    return {'format': _FORMAT, 'version': _VERSION,
            'model': model_context(), 'units': UNITS.copy(),
            'B': asdict(validate(suspension))}


def _same_fields(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_fields(actual[key], expected[key]) for key in expected)
    return actual == expected


def _current(data):
    if (type(data) is not dict
            or data.keys() != {'format', 'version', 'model', 'units', 'B'}
            or data['format'] != _FORMAT
            or type(data['version']) is not int
            or data['version'] != _VERSION):
        raise ValueError('Unsupported setup format, version or fields.')
    if not _same_fields(data['model'], model_context()):
        raise ValueError('Setup baseline does not match the current A.')
    if data['units'] != UNITS:
        raise ValueError('Unknown or missing setup units.')
    return _suspension(data['B'], UNITS)


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate JSON field.')
    return result


def _nonfinite(_):
    raise ValueError('Non-finite JSON number.')


def read_json(path):
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError('Choose a regular JSON file.')
    try:
        with path.open('rb') as stream:
            raw = stream.read(_MAX_JSON + 1)
        if len(raw) > _MAX_JSON:
            raise ValueError('JSON file is too large.')
        return json.loads(raw.decode('utf-8'), object_pairs_hook=_unique,
                          parse_constant=_nonfinite)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('Invalid setup JSON.') from exc


def write_json(path, data):
    encoded = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()
    if len(encoded) > _MAX_JSON:
        raise ValueError('Setup storage is full.')
    output = QSaveFile(str(path))
    if not output.open(QSaveFile.OpenModeFlag.WriteOnly):
        raise OSError(output.errorString())
    if output.write(encoded) != len(encoded):
        output.cancelWriting()
        raise OSError(output.errorString())
    if not output.commit():
        raise OSError(output.errorString())


def _share_path(path):
    path = Path(path)
    if (path.suffix.lower() != '.json' or path.name.lower() == 'pair.json'
            or path.is_symlink()):
        raise ValueError('Choose a setup .json file, separate from results.')
    return path


def export_setup(path, suspension):
    write_json(_share_path(path), document(suspension))


def import_setup(path):
    data = read_json(_share_path(path))
    if type(data) is dict and data.keys() == RATES.keys():
        return _suspension(data, RATES), _LEGACY_NOTICE
    return _current(data), ''


def migrate_pair(path):
    """Extract six legacy B multipliers from a local pair's metadata only."""
    path = Path(path)
    if path.name != 'pair.json':
        raise ValueError('Choose the local legacy pair.json.')
    data = read_json(path)
    if (type(data) is not dict
            or data.get('format', paired.FORMAT) != paired.FORMAT
            or type(data.get('setup')) is not dict
            or type(data.get('factors')) is not dict
            or data['factors'].keys() != {'A', 'B'}):
        raise ValueError('Unsupported legacy pair format.')
    profile = data['setup'].get('profile', 'hybrid')
    a, b = (data['factors'][key] for key in ('A', 'B'))
    if type(a) is not dict or type(b) is not dict or a.keys() != b.keys():
        raise ValueError('Missing or inconsistent legacy parameters.')
    fields = UNITS if a.keys() == UNITS.keys() else RATES
    if (profile != calibrated.MODEL.profile
            or _suspension(a, fields) != MATCH_A):
        raise ValueError('Legacy pair baseline does not match A rates.')
    suspension = _suspension(b, fields)
    if any(getattr(suspension, key) for key in vehicle.ALIGNMENT_LIMITS):
        raise ValueError('Cannot migrate angle edits without their baseline.')
    return suspension, _LEGACY_NOTICE


def setup_name(text):
    name = text.strip()
    if not 0 < len(name) <= 80 or not name.isprintable():
        raise ValueError('Use a printable setup name up to 80 characters.')
    return name


def read_library(path):
    try:
        data = read_json(path)
    except FileNotFoundError:
        return {}
    if type(data) is not dict:
        raise ValueError('Invalid setup library.')
    for name in data:
        if setup_name(name) != name:
            raise ValueError('Invalid setup library name.')
    return {name: _current(entry) for name, entry in data.items()}


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
