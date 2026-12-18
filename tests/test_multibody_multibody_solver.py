# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
Unit tests for multibody solver Python bindings
"""

import numpy as np
import pytest

from solvcon import multibody


@pytest.fixture(scope="session")
def multibody_solver():
    """Return the engine module or skip.

    :return: engine module
    :rtype: module
    """
    if not multibody.HAS_MULTIBODY:
        pytest.skip("solvcon is built without the multibody engine")
    return multibody


@pytest.fixture
def dynamics_system(multibody_solver):
    """Create a basic dynamics system that holds the ground body.

    :return: dynamics system
    :rtype: solvcon.multibody.DynamicsSystem
    """
    dt = 0.001
    system = multibody_solver.DynamicsSystem(dt)

    # Add ground body
    ground = multibody_solver.create_ground(0)
    system.Add(ground)

    return system


@pytest.fixture
def sample_multibody_system(multibody_solver):
    """Create a sample multibody system with multiple bodies.

    :return: dynamics system
    :rtype: solvcon.multibody.DynamicsSystem
    """
    dt = 0.001
    system = multibody_solver.DynamicsSystem(dt)

    # Add ground body
    ground = multibody_solver.create_ground(0)
    system.Add(ground)

    # Add mobilized body
    pos = [0.0, 0.0, 1.0]
    vel = [0.0, 0.0, 0.0]
    acc = [0.0, 0.0, 0.0]
    ang = [0.0, 0.0, 0.0]
    ang_vel = [0.0, 0.0, 0.0]
    ang_acc = [0.0, 0.0, 0.0]
    mass = 1.0
    inertia = [1.0, 1.0, 1.0]
    force = [0.0, -9.8, 0.0]
    torque = [0.0, 0.0, 0.0]

    body = multibody_solver.create_mobilized_body(1, pos, vel, acc, ang,
                                                  ang_vel, ang_acc,
                                                  mass, inertia, force, torque)
    system.Add(body)

    # Add joint
    pi = [0.0, 0.0, 0.0]
    pj = [0.0, 0.0, 1.0]
    qi = [0.0, 0.0, 0.0]
    qj = [0.0, 0.0, 0.0]
    ai = [0.0, 0.0, 1.0]
    aj = [0.0, 0.0, 1.0]

    joint = multibody_solver.create_joint(0, pi, pj, qi, qj, ai, aj, ground,
                                          body)
    system.Add(joint)

    return system


@pytest.mark.requires_build
class TestMultibodySolver:
    """Test the basic multibody solver functionality"""

    def test_module_import(self, multibody_solver):
        """Test that the multibody_solver module can be imported"""
        assert multibody_solver is not None
        # Check if the module has expected attributes
        assert hasattr(multibody_solver, 'DynamicsSystem')
        assert hasattr(multibody_solver, 'create_ground')
        assert hasattr(multibody_solver, 'create_mobilized_body')
        assert hasattr(multibody_solver, 'create_joint')

    def test_dynamics_system_creation(self, multibody_solver):
        """Test creating a dynamics system"""
        dt = 0.001
        system = multibody_solver.DynamicsSystem(dt)
        assert system is not None

    def test_ground_body_creation(self, multibody_solver):
        """Test creating a ground body"""
        ground = multibody_solver.create_ground(0)
        assert ground is not None

    def test_mobilized_body_creation(self, multibody_solver):
        """Test creating a mobilized body"""
        pos = [0.0, 0.0, 0.0]
        vel = [0.0, 0.0, 0.0]
        acc = [0.0, 0.0, 0.0]
        ang = [0.0, 0.0, 0.0]
        ang_vel = [0.0, 0.0, 0.0]
        ang_acc = [0.0, 0.0, 0.0]
        mass = 1.0
        inertia = [1.0, 1.0, 1.0]
        force = [0.0, -9.8, 0.0]
        torque = [0.0, 0.0, 0.0]

        mobile_body = multibody_solver.create_mobilized_body(
            1, pos, vel, acc, ang, ang_vel, ang_acc,
            mass, inertia, force, torque,
        )
        assert mobile_body is not None


@pytest.mark.requires_build
@pytest.mark.integration
class TestDynamicsSystem:
    """Integration tests for the dynamics system"""

    def test_system_assembly(self, dynamics_system):
        """Test that a system can be assembled"""
        # System should have ground body added
        assert dynamics_system is not None

    def test_complete_system_setup(self, dynamics_system):
        """Test a complete system with ground body"""
        system = dynamics_system
        assert system is not None

        # Test system properties
        num_bodies = system.get_nbody()
        num_joints = system.get_njoint()

        assert num_bodies == 1  # ground body
        assert num_joints == 0  # no joints yet

    def test_simulation_step(self, dynamics_system):
        """Test performing a simulation step"""
        system = dynamics_system

        # Initialize and assemble system
        system.init()
        system.Assembly()

        # Perform one simulation step
        system.solve()

        # Get positions and angles
        positions = np.asarray(system.get_body_positions())
        angles = np.asarray(system.get_body_angles())

        assert len(positions) == 1  # 1 body (ground)
        assert len(angles) == 1     # 1 body (ground)

        # Check that positions are lists of 3 elements (x, y, z)
        for pos in positions:
            assert len(pos) == 3

        # Check that ground body is at origin
        ground_pos = positions[0]
        assert ground_pos.tolist() == [0.0, 0.0, 0.0]

    def test_jointed_system(self, sample_multibody_system):
        assert sample_multibody_system.get_nbody() == 2
        assert sample_multibody_system.get_njoint() == 1


@pytest.mark.parametrize("dt", [0.001, 0.01, 0.1])
def test_different_timesteps(multibody_solver, dt):
    """Test system creation with different time steps"""
    system = multibody_solver.DynamicsSystem(dt)
    assert system is not None


@pytest.mark.parametrize("mass,inertia", [
    (1.0, [1.0, 1.0, 1.0]),
    (2.5, [0.5, 1.0, 1.5]),
    (10.0, [2.0, 2.0, 2.0])
])
def test_different_body_parameters(multibody_solver, mass, inertia):
    """Test creating bodies with different mass and inertia parameters"""
    pos = [0.0, 0.0, 0.0]
    vel = [0.0, 0.0, 0.0]
    acc = [0.0, 0.0, 0.0]
    ang = [0.0, 0.0, 0.0]
    ang_vel = [0.0, 0.0, 0.0]
    ang_acc = [0.0, 0.0, 0.0]
    force = [0.0, -9.8, 0.0]
    torque = [0.0, 0.0, 0.0]

    mobile_body = multibody_solver.create_mobilized_body(1, pos, vel, acc, ang,
                                                         ang_vel, ang_acc,
                                                         mass, inertia, force,
                                                         torque)
    assert mobile_body is not None

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
