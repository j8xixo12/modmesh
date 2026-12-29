#pragma once

/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * Coupled track vehicle simulation and publication types.
 * @ingroup group_numerics
 */

#include <solvcon/multibody/DynamicsSystem.hpp>
#include <solvcon/multibody/track/Brakes.hpp>
#include <solvcon/multibody/track/Contact.hpp>
#include <solvcon/multibody/track/Powertrain.hpp>

#include <array>
#include <cstdint>
#include <string>

namespace solvcon::multibody::track
{

/// Per-wheel values in front-left, front-right, rear-left, rear-right order.
using corners_type = std::array<double, 4>;

/// Integrated work and momentum balance diagnostics.
struct Balance
{
    enum Term : size_t
    {
        engine,
        clutch,
        shaft_damping,
        shaft_elastic,
        gearbox,
        differential,
        brake,
        aerodynamic,
        suspension,
        rack,
        normal,
        slip,
        rolling,
        road,
        count
    };
    std::array<double, count> work{}; ///< Signed work by term [J].
    Vector3 momentum, angular_momentum;
    Vector3 impulse, angular_impulse;
    double energy_change = 0.0, work_error = 0.0;
    double momentum_error = 0.0, angular_error = 0.0, quaternion_error = 0.0;
}; /* end struct Balance */

/// Wheel geometry and tire model for one upright.
struct WheelSpec
{
    uint32_t upright = 0;
    Vector3 axis;
    double rolling_radius = 0.30; ///< Flat-road ABS calibration [m].
    Tread tread;
    MagicFormulaTire curve{2600.0, {}, {}};
}; /* end struct WheelSpec */

/// Configuration for the coupled vehicle and numerical integration.
struct Options
{
    std::string surface = "flat";
    int32_t substeps = 3; ///< Nominal RK4 steps per 3 ms publication.
    bool scalar = false, schur = true, audit = false, abs_enabled = true, kpc = false;
    bool resolve_edges = true, elastic_clutch = true;
    double wheel_mass = 18.0, polar = 1.0, transverse = 0.55; ///< Mass [kg] and moments of inertia [kg m^2].
    double rack_gain = -0.007276, drag_area = 0.62, engine_rpm = 850.0; ///< Rack gain [m/rad], drag area [m^2], engine speed [rpm].
    double slope = 0.0; ///< Gravity inclination, for the parking rig [rad].
    Brakes brakes;
    Powertrain powertrain;
}; /* end struct Options */

/// Driver inputs held for one publication interval.
struct Command
{
    double steer = 0.0; ///< Steering wheel angle [rad], positive left.
    double throttle = 0.0, brake = 0.0, clutch = 0.0; ///< Clutch engagement, 0 disconnected.
    int32_t gear = 0; ///< Reverse (-1), neutral (0) or forward (1 to 6).
    bool direct = false;
    corners_type capacity{}; ///< Per-wheel direct brake override [Nm].

    /**
     * Reject steering outside [-10, 10] rad, pedals outside [0, 1],
     * gears outside [-1, 6], or capacities outside [0, 10000] Nm.
     */
    void validate() const;
}; /* end struct Command */

/// Published vehicle state and diagnostics at an accepted integration endpoint.
struct Snapshot
{
    double time = 0.0, mass = 0.0, engine = 0.0; ///< Time [s], mass [kg], engine speed [rad/s].
    Vector3 position, angles, velocity, angular_velocity, acceleration; ///< Chassis pose and motion [m, rad, m/s, rad/s, m/s^2].
    double rack = 0.0, rack_force = 0.0, steering_torque = 0.0; ///< Rack position [m], force [N], steering torque [Nm].
    double rod_error = 0.0, driver_error = 0.0, joint_error = 0.0;
    double residual = 0.0, solver_difference = 0.0, brake_power = 0.0;
    double max_caliper_power = 0.0, max_lock_projection = 0.0;
    double power_error = 0.0, kinetic = 0.0, gravity = 0.0;
    double drag_power = 0.0, kpc_torque = 0.0;
    corners_type omega{}, pressure{}, brake{}, capacity{}, drive{}, travel{}, heading{};
    corners_type slip_x{}, slip_y{};
    std::array<uint64_t, 4> lifts{}, landings{};
    std::array<Vector3, 4> centers{};
    std::array<Contact, 4> contacts{};
    bool thermal = false;
    BrakeState controller;
    DriveOutput drivetrain;
    Balance balance;
    Command command;
    uint64_t ticks = 0, controls = 0, evaluations = 0, solves = 0, systems = 0;
    uint64_t brake_splits = 0, surface_splits = 0, relaxation_splits = 0;
    double max_relaxation_factor = 0.0;
    uint32_t bodies = 0;
    int32_t dof = 0, order = 0;
}; /* end struct Snapshot */

/// Fixed publication clock with local brake, grip and relaxation refinement.
class Simulation
{
public:
    static constexpr double period = 0.003; ///< Publication interval [s].
    /**
     * Construct a vehicle with its own dynamical state.
     * @param base Initialized 12-body chassis including ground.
     * @param wheels Tire and upright data in FL, FR, RL, RR order.
     * @param options Vehicle, road and solver configuration.
     * @throws std::invalid_argument for an incompatible chassis or configuration.
     */
    Simulation(DynamicsSystem const & base, std::array<WheelSpec, 4> wheels, Options const & options);
    /**
     * Advance one publication interval.
     * An integration failure restores the published state and requires restart.
     * @param command Driver inputs held throughout the interval.
     */
    void advance(Command const & command);
    /// Return the latest published state, valid until the next mutation.
    Snapshot const & snapshot() const { return m_snapshot; }
    /**
     * Copy the mechanical coordinates for solver comparisons.
     * @param include_twist Append shaft twist [rad] when true.
     * @return Contiguous body and wheel states followed by engine speed,
     * rack displacement and rack velocity, then optional twist. Thermal
     * quantities are published separately in the snapshot.
     */
    SimpleArray<double> coordinates(bool include_twist = false) const;

private:
    // Integrate (r, v, p, world omega). The augmented solve and published
    // coordinates retain the MBS (r, v, unit quaternion, p_dot) convention.
    static constexpr size_t width = 3 + 3 + 4 + 3;
    // Each wheel adds axial speed (scalar only), two deflections and pressure.
    static constexpr size_t offset = 16 * width;
    static constexpr size_t engine = offset + 4 * 4;
    static constexpr size_t twist = engine + 1;
    static constexpr size_t work = twist + 1;
    static constexpr size_t impulse = work + Balance::count;
    static constexpr size_t temperatures = impulse + 6;
    using state_type = std::array<double, temperatures + 4 * 4>;
    using array_type = SimpleArray<double>;

    struct Motion
    {
        Vector3 axis, angular, carrier;
        double axial = 0.0, relative = 0.0, shaft = 0.0;
    }; /* end struct Motion */

    struct Stage
    {
        std::array<Motion, 4> motion;
        std::array<Contact, 4> contact;
        DriveOutput power;
        corners_type drive{}, brake{}, capacity{}, pressure{}, free_rate{};
        Vector3 drag;
        double kpc = 0.0;
    }; /* end struct Stage */

    struct Interval
    {
        corners_type start;
        double h;
        bool split = false;
        bool surface = false;
        double relaxation_factor = 0.0;
    }; /* end struct Interval */

    void initialize_wheels(DynamicsSystem const & base);
    void set_rack(double target);
    void load(state_type & state, double time, bool trial);
    void project_lock(state_type & trial, size_t k);
    Motion motion(size_t k, state_type const & state) const;
    Stage forces(state_type const & state, double time, array_type & rhs) const;
    void add_torque(array_type & rhs, size_t i, Vector3 const & torque) const;
    void brake_pair(array_type & rhs, size_t k, Vector3 const & torque) const;
    double relative_rate(size_t k, Stage const & stage, array_type const & solution, bool response) const;
    void check_solution(array_type const & rhs, array_type const & answer);
    array_type solve(array_type const & rhs);
    array_type apply_brakes(Stage & stage, array_type & rhs, Interval & interval, bool endpoint);
    state_type derivative(state_type & state, double time, Interval & interval, bool endpoint);
    void work_rates(state_type & rates, state_type const & state, Stage const & stage, array_type const & answer, double t) const;
    void balance(state_type const & state, Stage const & stage);
    void publish(state_type const & state, Stage const & stage, array_type const & acceleration, double time);
    void integrate(double time, double h, double end);
    double time() const { return static_cast<double>(m_ticks) * m_h; }

    DynamicsSystem m_system;
    std::array<WheelSpec, 4> m_wheels;
    Options m_settings;
    Asphalt m_road;
    Vector3 m_gravity;
    state_type m_state{};
    Snapshot m_snapshot;
    BrakeState m_controller;
    Command m_command;
    std::array<JointPtr, 2> m_racks;
    std::array<size_t, 2> m_driver_rows{};
    std::array<size_t, 4> m_rotors{};
    std::array<Vector3, 4> m_reference{};
    double m_h = 0.0, m_rack = 0.0, m_rack_velocity = 0.0;
    double m_initial_energy = 0.0;
    Vector3 m_initial_momentum, m_initial_angular;
    uint64_t m_ticks = 0, m_frames = 0, m_evaluations = 0, m_solves = 0, m_systems = 0;
    bool m_failed = false;
}; /* end class Simulation */

} /* end namespace solvcon::multibody::track */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
