# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Numerical checks for the independent vertical experiment."""

import dataclasses

import pytest

from solvcon.apps.suspension import _footprint


P = _footprint.Parameters(0.3, 200000, 500, 0.2)


@pytest.mark.parametrize('total', [9.99, 10.0, 10.01])
def test_threshold(total):
    d = total / (3 * P.stiffness)
    result = _footprint.stations([d] * 3, [d] * 3, 0.001, P)
    assert result['load'] == pytest.approx(
        total if total <= 10 else total / 3)
    assert (result['weighted_compression'] is None) == (total <= 10)


def test_rim_and_damping_oracles():
    result = _footprint.stations([0.05] * 3, [0.049] * 3, 0.001, P,
                                 radii=[0.24] * 3)
    rim = 400000 * 0.01
    x = 500 * 0.001 / 20
    force = 10000 + rim + 500 * (1 + x) / (1 + x + x * x)
    assert result['load'] == pytest.approx(force)
    assert result['rim_load'] == pytest.approx(rim / 14000 * force)
    assert result['radius_loaded'] == pytest.approx(
        0.3 - (force - result['rim_load']) / 200000)


def test_equal_outer_and_single():
    equal = _footprint.history(P, 0.012, 10, 0.003)
    outer = _footprint.history(P, 0.012, 10, 0.003, outer=True)
    for (_, e, one), (_, o, _) in zip(equal, outer):
        assert e['load'] == pytest.approx(one['load'])
        assert e['total'] == pytest.approx(3 * one['load'])
        assert o['load'] == pytest.approx(
            (one['load'] + 2 * 2400) / 3)
    assert _footprint.single(0.01, 0.01, 0.001, P)['load'] == pytest.approx(
        2000)
    assert all(row[1]['rim_load'] == 0 for row in equal + outer)


def test_hypothetical_outer_radius_and_baseline():
    default = _footprint.history(P, 0.1, 10, 0.003, outer=True)
    reduced = _footprint.history(P, 0.1, 10, 0.003, outer=True,
                                 outer_radius_reduction=0.05)
    assert max(row[1]['rim_load'] for row in reduced) > 0
    assert [row[2] for row in reduced] == [row[2] for row in default]
    for reduction in (-0.001, 0.101, float('nan')):
        with pytest.raises(ValueError):
            _footprint.history(
                P, 0.1, 10, 0.003, outer_radius_reduction=reduction)


@pytest.mark.parametrize('mode', [0, 2])
def test_both_deflections_clamped_for_damping(mode):
    p = dataclasses.replace(P, mode2_load=2000, mode2_shape=0.1,
                            mode2_speed=0.2, mode2_reduction=0.5)
    actual = _footprint.stations(
        [0.2, -1, 0.2], [0.3, -2, -1], 0.01, p, mode=mode)
    expected = _footprint.stations(
        [0.1, 0, 0.1], [0.1, 0, 0], 0.01, p, mode=mode)
    assert actual['forces'] == pytest.approx(expected['forces'])


def test_invalid_inputs():
    with pytest.raises(ValueError):
        _footprint.history(P, 0.01, 0, 0.001)
    with pytest.raises(ValueError):
        _footprint.Parameters(0.3, 0, 500, 0.2)


def test_mode2_centre_and_reduction():
    p = dataclasses.replace(P, mode2_load=2000, mode2_shape=0.1,
                            mode2_speed=0.2, mode2_reduction=0.5)
    dt, d, v = 0.003, 0.01, 0.4
    result = _footprint.stations([d] * 3, [d - v * dt] * 3, dt, p, mode=2)
    c = 500 * (0.5 + 0.1) * 0.5
    x = c * dt / 20
    damp = 3 * c * v * (1 + x) / (1 + x + x * x)
    assert result['forces'] == pytest.approx([2000, 2000 + damp, 2000])
    assert result['reff'] == pytest.approx(
        0.3 - min(result['compression'],
                  0.00436 + 0.09 * result['compression']))
    assert result['radius_loaded'] == pytest.approx(
        0.3 - result['compression'])


def test_mode2_clamps_and_unilateral_release():
    p = dataclasses.replace(P, mode2_load=200, mode2_shape=0.1,
                            mode2_speed=0.1, mode2_reduction=2)
    result = _footprint.stations([0.01] * 3, [0.009] * 3, 0.001, p, mode=2)
    c = 500 * (0.5 + 0.1 * 25) * 0.1
    x = c * 0.001 / 20
    assert result['forces'][1] == pytest.approx(
        2000 + 3 * c * (1 + x) / (1 + x + x * x))
    released = _footprint.stations([-1] * 3, [0.1] * 3, 0.001, p, mode=2)
    assert released['forces'] == [0, 0, 0]
    assert released['reff'] == P.radius


def test_mode2_requires_inputs():
    for p in (P, dataclasses.replace(P, mode2_load=1, mode2_shape=0,
                                     mode2_speed=0, mode2_reduction=0),
              dataclasses.replace(P, mode2_load=1, mode2_shape=float('nan'),
                                  mode2_speed=1, mode2_reduction=0)):
        with pytest.raises(ValueError):
            _footprint.stations([0] * 3, [0] * 3, 0.001, p, mode=2)
    with pytest.raises(ValueError):
        _footprint.stations([0] * 3, [0] * 3, 0.001, P, mode=1)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
