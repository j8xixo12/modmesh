#pragma once

/**
 * @file
 * Engine, clutch, gearbox, and differential model.
 * @ingroup group_numerics
 */

/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <numbers>
#include <optional>
#include <stdexcept>

namespace solvcon
{

namespace multibody
{

namespace track
{

/**
 * Powertrain rates, torques, and energy quantities.
 * @ingroup group_numerics
 */
struct DriveOutput
{
    double engine_rate = 0.0; ///< Crank acceleration (rad/s^2).
    double left_torque = 0.0; ///< Torque applied to the left wheel (Nm).
    double right_torque = 0.0; ///< Torque applied to the right wheel (Nm).
    double engine_torque = 0.0; ///< Net crank torque before the clutch (Nm).
    double clutch_torque = 0.0; ///< Torque applied to the gearbox input (Nm).
    double lsd_torque = 0.0; ///< Torque transferred from left to right (Nm).
    double clutch_loss = 0.0; ///< Clutch dissipation (W).
    double gearbox_loss = 0.0; ///< Gearbox and final drive dissipation (W).
    double lsd_loss = 0.0; ///< Differential friction dissipation (W).
    double shaft_speed = 0.0; ///< Gearbox input speed implied by the wheels (rad/s).
    double clutch_slip = 0.0; ///< Relative speed across the friction plates (rad/s).
    double twist = 0.0, twist_rate = 0.0; ///< Input-referred torsion (rad, rad/s).
    double shaft_energy = 0.0, shaft_damping_loss = 0.0; ///< Elastic energy (J) and dissipation (W).
}; /* end struct DriveOutput */

/**
 * Engine, six-speed manual, and asymmetric limited-slip differential model.
 * @ingroup group_numerics
 */
struct Powertrain
{
    static constexpr double rpm_to_rad_s = 2.0 * std::numbers::pi / 60.0; ///< Conversion from rpm to rad/s.
    static constexpr std::array forward_ratios{5.087, 2.991, 2.035, 1.594, 1.286, 1.000}; ///< First through sixth gear ratios.
    static constexpr double reverse_ratio = -4.696; ///< Reverse gear ratio.
    static constexpr double limiter_rpm = 7500.0; ///< Fuel-cut speed (rpm).

    bool lsd = true; ///< Enable limited-slip differential friction.
    double final_drive = 2.866; ///< Overseas candidate ratio.

    // Unmeasured effective parameters for this reduced model.
    double engine_inertia = 0.20; ///< Effective crank inertia (kg m^2).
    double drive_efficiency = 0.94; ///< Combined gearbox and final drive efficiency under power.
    double coast_efficiency = 0.94; ///< Combined gearbox and final drive efficiency on overrun.
    double clutch_capacity = 300.0; ///< Full-engagement friction cap (Nm).
    double clutch_stiffness = 8.0; ///< Viscous clutch coupling (Nm s/rad).
    double shaft_stiffness = 1200.0; ///< Input-referred torsional stiffness (Nm/rad).
    double shaft_damping = 6.0; ///< Input-referred torsional damping (Nm s/rad).
    double lsd_stiffness = 12.0; ///< Transfer torque per rad/s of wheel speed difference.
    double efficiency_blend_speed = 0.5; ///< Carrier speed range for the efficiency transition (rad/s).
    double full_load_scale = 1.0; ///< Multiplier on positive full-load crank torque.

    /**
     * Compute the Mazda study limited-slip friction cap from axle torque.
     * @param axle_torque Torque after the final drive (N m).
     * @param drive Select the drive-side cap when true, coast-side otherwise.
     * @return Friction torque cap (N m).
     */
    static double lsd_cap(double axle_torque, bool drive)
    { return (drive ? 0.2593 : 0.3939) * std::abs(axle_torque / 2.0) + 9.6; }

    /**
     * Evaluate powertrain torques and rates.
     * Signed angular speeds are in rad/s, with positive wheel speeds
     * forward. Controls must be in [0, 1], with 1 meaning fully engaged for
     * the clutch. Gears -1 and 0 mean reverse and neutral, respectively.
     *
     * Supply twist for a friction clutch in series with a spring and
     * damper. Omit it for the viscous baseline. The LSD is a capped
     * viscous transfer with the drive-side cap at zero shaft power.
     *
     * @param engine Crank angular speed (rad/s).
     * @param left Left wheel angular speed (rad/s).
     * @param right Right wheel angular speed (rad/s).
     * @param throttle Throttle demand in [0, 1].
     * @param clutch Clutch engagement in [0, 1].
     * @param gear Gear index, from -1 through 6.
     * @param twist Optional input-referred shaft twist (rad).
     * @return Powertrain torques, rates, and loss quantities.
     * @throws std::invalid_argument for invalid inputs or configuration.
     */
    DriveOutput evaluate(double engine, double left, double right, double throttle, double clutch, int gear, std::optional<double> twist = std::nullopt) const;

private:

    double crank_torque(double engine, double throttle) const;
    void couple(DriveOutput & out, double slip, double clutch, double twist) const;
    void validate() const;
}; /* end struct Powertrain */

inline double Powertrain::crank_torque(double engine, double throttle) const
{
    static constexpr double PEAK_RPM = 7000.0;
    static constexpr double PEAK_TORQUE = (184.0 * 735.49875) / (PEAK_RPM * rpm_to_rad_s);
    static constexpr std::array speed{
        0.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 6500.0, PEAK_RPM, limiter_rpm};
    /** Full-load net torque (Nm). The 4000 rpm value is converted from kgf m.
     * The assumed limiter anchor makes power fall from the 184 PS peak.
     */
    static constexpr std::array torque{
        60.0, 146.0, 177.0, 186.0, 195.0, 20.9 * 9.80665, 204.0, 197.0, 193.0, PEAK_TORQUE, 168.0};
    const double rpm = engine / rpm_to_rad_s;
    const double curve_rpm = std::clamp(rpm, speed.front(), speed.back());
    const auto high = std::lower_bound(speed.begin() + 1, speed.end(), curve_rpm) - speed.begin();
    const auto low = high - 1;
    const double fraction = (curve_rpm - speed[low]) / (speed[high] - speed[low]);
    const double full_load = std::lerp(torque[low], torque[high], fraction);

    // Unmeasured idle governor, overrun drag and soft fuel cut.
    const double drag = -(10.0 + 0.035 * std::abs(engine)) * std::clamp(engine / 20.0, -1.0, 1.0);
    const double idle_weight = std::clamp((1000.0 - rpm) / 150.0, 0.0, 1.0);
    const double idle_assist = std::clamp(-drag + 0.35 * (850.0 - rpm), 0.0, 40.0);
    const double fuel = std::clamp((limiter_rpm - rpm) / 200.0, 0.0, 1.0);
    return std::lerp(drag + idle_weight * idle_assist, full_load * full_load_scale, throttle * fuel);
}

inline void Powertrain::validate() const
{
    if (!(full_load_scale >= 0.5 && full_load_scale <= 1.5))
    {
        throw std::invalid_argument("full_load_scale must be in [0.5, 1.5]");
    }
    for (double value : {engine_inertia, final_drive, efficiency_blend_speed, shaft_stiffness, shaft_damping})
    {
        if (!std::isfinite(value) || value <= 0.0)
        {
            throw std::invalid_argument("powertrain inertia, ratios, shaft parameters and blend speed must be positive and finite");
        }
    }
    for (double efficiency : {drive_efficiency, coast_efficiency})
    {
        if (!(efficiency > 0.0 && efficiency <= 1.0))
        {
            throw std::invalid_argument("powertrain efficiencies must be in (0, 1]");
        }
    }
    for (double value : {clutch_capacity, clutch_stiffness, lsd_stiffness})
    {
        if (!std::isfinite(value) || value < 0.0)
        {
            throw std::invalid_argument("powertrain friction settings must be nonnegative and finite");
        }
    }
}

inline void Powertrain::couple(DriveOutput & out, double slip, double clutch, double twist) const
{
    // The massless node transmits one torque. Until the plates slide, all
    // speed mismatch changes twist. At the cap the plates take the excess.
    double const spring = shaft_stiffness * twist;
    double const limit = clutch * clutch_capacity;
    double const trial = spring + shaft_damping * slip;
    out.twist = twist;
    out.clutch_torque = std::clamp(trial, -limit, limit);
    out.twist_rate = out.clutch_torque == trial ? slip : (out.clutch_torque - spring) / shaft_damping;
    out.clutch_slip = (trial - out.clutch_torque) / shaft_damping;
    out.clutch_loss = out.clutch_torque * out.clutch_slip;
    out.shaft_energy = 0.5 * spring * twist;
    out.shaft_damping_loss = shaft_damping * out.twist_rate * out.twist_rate;
}

inline DriveOutput Powertrain::evaluate(double engine, double left, double right, double throttle, double clutch, int gear, std::optional<double> twist) const
{
    validate();
    if (!std::isfinite(engine) || !std::isfinite(left) || !std::isfinite(right) || !std::isfinite(twist.value_or(0.0)) ||
        !(throttle >= 0.0 && throttle <= 1.0) || !(clutch >= 0.0 && clutch <= 1.0) ||
        gear < -1 || gear > static_cast<int>(forward_ratios.size()))
    {
        throw std::invalid_argument("powertrain requires finite speeds, controls in [0, 1], and a gear from -1 to 6");
    }

    DriveOutput out;
    out.engine_torque = crank_torque(engine, throttle);
    const double carrier_speed = 0.5 * left + 0.5 * right;
    double axle_torque = 0.0;
    bool drive = true;
    if (gear == 0)
    {
        if (twist)
        {
            // No input inertia in neutral. An unloaded shaft unwinds
            // through its damper without a torque impulse on either end.
            couple(out, 0.0, 0.0, *twist);
            out.clutch_slip = 0.0;
        }
    }
    else
    {
        const double ratio = final_drive * (gear < 0 ? reverse_ratio : forward_ratios[gear - 1]);
        out.shaft_speed = ratio * carrier_speed;
        const double slip = engine - out.shaft_speed;
        if (twist)
        {
            couple(out, slip, clutch, *twist);
        }
        else
        {
            out.clutch_slip = slip;
            out.clutch_torque = clutch * std::clamp(clutch_stiffness * slip, -clutch_capacity, clutch_capacity);
            out.clutch_loss = out.clutch_torque * slip;
        }

        const double shaft_power = out.clutch_torque * out.shaft_speed;
        drive = shaft_power >= 0.0;
        // Blend toward unity at zero speed so drivetrain torque remains
        // continuous through a launch or reversal, without creating power.
        const double motion = std::min(std::abs(carrier_speed) / efficiency_blend_speed, 1.0);
        const double efficiency_factor = std::lerp(1.0, drive ? drive_efficiency : 1.0 / coast_efficiency, motion);
        axle_torque = ratio * out.clutch_torque * efficiency_factor;
        out.gearbox_loss = shaft_power * (1.0 - efficiency_factor);
    }
    out.engine_rate = (out.engine_torque - out.clutch_torque) / engine_inertia;

    if (lsd)
    {
        const double wheel_slip = left - right;
        const double cap = lsd_cap(axle_torque, drive);
        out.lsd_torque = std::clamp(lsd_stiffness * wheel_slip, -cap, cap);
        out.lsd_loss = out.lsd_torque * wheel_slip;
    }
    out.left_torque = 0.5 * axle_torque - out.lsd_torque;
    out.right_torque = 0.5 * axle_torque + out.lsd_torque;
    return out;
}

} /* end namespace track */

} /* end namespace multibody */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
