# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Optional tire sensors in RaceChrono exports."""

import numpy as np

from solvcon.multibody.suspension import racechrono


def test_wheel_aliases_and_units(tmp_path):
    path = tmp_path / 'sensors.csv'
    path.write_text(
        'time,tyre_temp_fl,tire_temperature_fr,rear left tyre temp,'
        'tpms_temperature_rr,tyre_pressure_fl,front right tire pressure,'
        'tire_rl_pressure,rr_tpms_pressure,drift_angle,z_rate\n'
        's,\xb0C,deg F,K,F,bar,kPa,psi,Pa,deg,deg/s\n'
        'Clock,TPMS,CAN,TPMS,TPMS,CAN,CAN,CAN,CAN,Calc,IMU\n'
        '0,12,68,303.15,104,2,210,32,230000,-30,45\n'
        '.1,,32,,,,,,,0,-45\n')
    driver = racechrono.driver_channels(racechrono.read_csv(path))
    data = driver['data']
    wheels = ('fl', 'fr', 'rl', 'rr')
    np.testing.assert_allclose([data[f'tire_temp_{w}'][0] for w in wheels],
                               [12, 20, 30, 40])
    np.testing.assert_allclose(
        [data[f'tire_pressure_{w}'][0] for w in wheels],
        [200000, 210000, 220632.2334, 230000])
    np.testing.assert_allclose(data['drift_angle'], [-np.pi / 6, 0])
    np.testing.assert_allclose(data['z_rate'], [np.pi / 4, -np.pi / 4])
    assert np.isnan(data['tire_temp_fl'][1])
    assert data['tire_temp_fr'][1] == 0
    assert driver['sources']['drift_angle'] == 'Calc'
    assert driver['units']['tire_pressure_rl'] == 'psi'


def test_skip_unknown_scaling_and_unrelated_angles(tmp_path):
    path = tmp_path / 'missing.csv'
    path.write_text(
        'time (s),tyre_temp_fl (bar),tire_pressure_rr (C),tire_temp_rr,'
        'drift_angle (deg/s),bearing (deg),slip_angle (deg),'
        'tire_temperature_fl (C)\n'
        '0,1,2,3,4,5,6,7\n.1,1,2,3,4,5,6,8\n')
    driver = racechrono.driver_channels(racechrono.read_csv(path))
    assert set(driver['data']) == {'tire_temp_fl'}
    np.testing.assert_equal(driver['data']['tire_temp_fl'], [7, 8])
    assert sum('unsupported unit' in s for s in driver['notes']) == 3
    assert any('unknown scaling' in s for s in driver['notes'])

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
