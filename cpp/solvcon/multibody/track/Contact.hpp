#pragma once

/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * Wheel and road contact interface.
 * @ingroup group_numerics
 */

#include <solvcon/multibody/TireModel.hpp>
#include <solvcon/multibody/kinematics.hpp>
#include <solvcon/multibody/track/Asphalt.hpp>
#include <solvcon/multibody/track/DryCompound.hpp>
#include <solvcon/multibody/track/Thermal.hpp>

#include <array>
#include <cstdint>

namespace solvcon::multibody::track
{

/// Global wheel-center motion and spin axis.
struct WheelMotion
{
    Vector3 center, velocity, angular_velocity;
    Vector3 axis; ///< Unit spin axis, positive toward the left on both sides.
}; /* end struct WheelMotion */

/// Tire contact geometry, compliance and force-model settings.
struct Tread
{
    double radius = 0.313; ///< Unloaded radius [m].
    double stiffness = 205000.0, damping = 250.0; ///< Normal stiffness [N/m] and damping [N s/m].
    double half_width = 0.073, half_length = 0.055; ///< Patch half dimensions [m].
    double length_x = 0.20, length_y = 0.30; ///< Relaxation lengths [m].
    double rolling = 0.012, trail = 0.028, camber = 0.065;
    double low_speed_damping = 8000.0; ///< N s/m, about 45% of a locked quarter-car critical value.
    double low_speed_scale = 0.15; ///< Stationary bristle length / rolling relaxation length.
    std::int32_t stations = 1;
    bool magic_formula = false;
    bool effective_radius = false, rim = false;
    DryCompound dry;
    Thermal thermal;

    /// Throw if contact settings are invalid.
    void validate() const;
}; /* end struct Tread */

/// Normalized longitudinal and lateral elastic deflections.
struct Slip
{
    double x = 0.0, y = 0.0; ///< Elastic deflection / relaxation length.
}; /* end struct Slip */

/// Contact wrench, state rates and diagnostic quantities.
struct Contact
{
    Vector3 force, moment; ///< Global wrench at the wheel center.
    Slip rate;
    double fx = 0.0, fy = 0.0, fz = 0.0;
    double mx = 0.0, my = 0.0, mz = 0.0; ///< Couples at the patch [Nm].
    double vx = 0.0, sx = 0.0, sy = 0.0, radius = 0.0;
    double loaded_radius = 0.0, rim_load = 0.0;
    HeatState heat{};
    double tire_kpa = 0.0, grip_factor = 1.0;
    double rolling_power = 0.0, slip_power = 0.0, normal_power = 0.0, surface_power = 0.0;
    double elastic_power = 0.0; ///< Local rate of shear energy storage [W] for the heat model.
    double normal_energy = 0.0, capacity = 0.0;
    double relaxation_rate = 0.0; ///< Fastest frozen transport decay rate [1/s].
    std::array<double, 9> loads{};
    std::int32_t active = 0, material = 0;
    unsigned low_grip_mask = 0; ///< Geometric side of each station on the sharp split.
    unsigned rim_mask = 0;

    /// Return thermal rates for the given model and translational speed [m/s].
    HeatState heat_rate(Thermal const & model, double speed) const
    {
        return model.rate(heat, slip_power + elastic_power, rolling_power, speed, fz);
    }
}; /* end struct Contact */

/**
 * Evaluate rolling, sliding or stationary contact without writing history.
 * @param tread Tire contact settings.
 * @param tire Reference tire force curves.
 * @param road Road surface scenario.
 * @param wheel Wheel motion in global coordinates.
 * @param slip Normalized elastic deflections.
 * @param time Simulation time [s].
 * @param heat Tire temperatures and wear.
 * @return Contact wrench, rates and diagnostics.
 */
Contact evaluate_contact(Tread const & tread, MagicFormulaTire const & tire, Asphalt const & road, WheelMotion const & wheel, Slip slip, double time, HeatState const & heat);

} /* end namespace solvcon::multibody::track */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
