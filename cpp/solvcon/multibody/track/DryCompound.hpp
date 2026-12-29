#pragma once

/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * Synthetic dry tire force model.
 * @ingroup group_numerics
 */

#include <solvcon/multibody/TireModel.hpp>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace solvcon::multibody::track
{

/// Longitudinal and lateral tire forces.
struct DryForce
{
    double fx = 0.0, fy = 0.0; ///< N, positive for driving and positive restoring angle.
}; /* end struct DryForce */

/// Synthetic research settings for independent variations; not a measured compound.
struct DryCompoundFactors
{
    double longitudinal_load_gain = 0.0, lateral_load_gain = 0.0;
    double grip_slip = 0.75;
    double camber_loss = 0.10; ///< Quadratic lateral peak loss coefficient (rad^-2).
    double wear_broadening = 0.50; ///< Lateral limit gain at full wear.
    double pressure_gain = 0.002; ///< Stiffness gain per kPa.
    double temperature_gain = 0.25; ///< Lateral stiffness exponent per fractional change from 70 C.
    double speed_floor = 0.90, speed_sensitivity = 0.35;
    double speed_reference = 5.0; ///< Slip speed (m/s) at 70 C.
    double speed_temperature_slope = 0.02; ///< Slip speed reference change (m/s per degree C).
    double longitudinal_cross_scale = 1.0, lateral_cross_scale = 2.0;
    double longitudinal_cross_loss = 0.4, lateral_cross_loss = 1.5;
}; /* end struct DryCompoundFactors */

/// Parameters for the synthetic combined-slip force law.
struct DryCompound
{
    bool enabled = false; ///< Law selection by the caller; force() can be used for diagnostics.
    bool alternate = false;
    double exponent = 3.0, norm_power = 2.0, falloff = 0.8, brake_gain = 1.0;
    DryCompoundFactors factors;

    /// Throw if the contour or variation parameters are invalid.
    void validate() const;
    /**
     * Calculate combined-slip forces [N].
     * @param tire Reference tire curves and nominal load.
     * @param load Normal load [N].
     * @param kappa Longitudinal slip ratio.
     * @param restoring_angle Lateral restoring angle [rad].
     * @param camber Camber angle [rad].
     * @param speed Longitudinal contact speed [m/s].
     * @param grip Dimensionless grip multiplier.
     * @param temperature_c Tire temperature [C].
     * @param pressure_delta_kpa Pressure offset [kPa].
     * @param wear Dimensionless wear fraction.
     * @return Longitudinal and lateral forces [N].
     */
    DryForce force(MagicFormulaTire const & tire, double load, double kappa, double restoring_angle, double camber, double speed, double grip, double temperature_c, double pressure_delta_kpa, double wear) const;

private:

    double radius(double x, double y) const;
    double matched_limit(MagicFormulaTire::Curve const & curve, bool longitudinal) const;
    double contour(double slip, double limit) const;
}; /* end struct DryCompound */

inline void DryCompound::validate() const
{
    auto in_range = [](double value, double low, double high)
    { return value >= low && value <= high; };
    if (!std::isfinite(exponent) || exponent < 1.0 ||
        !std::isfinite(norm_power) || norm_power < 1.0 ||
        !in_range(falloff, 0.0, 1.0) ||
        !std::isfinite(brake_gain) || brake_gain <= 0.0)
    {
        throw std::invalid_argument("invalid dry compound contour or braking gain");
    }
    auto const & f = factors;
    if (!in_range(f.longitudinal_load_gain, -0.9, 0.9) ||
        !in_range(f.lateral_load_gain, -0.9, 0.9) ||
        !in_range(f.grip_slip, 0.0, 1.0) || !in_range(f.speed_floor, 0.0, 1.0) ||
        !in_range(f.pressure_gain, -1.0, 1.0) || !in_range(f.temperature_gain, -10.0, 10.0) ||
        !in_range(f.speed_temperature_slope, -10.0, 10.0) ||
        !in_range(f.speed_reference, 0.0, 1e6) ||
        !in_range(f.longitudinal_cross_scale, 1.0, 1e3) || !in_range(f.lateral_cross_scale, 1.0, 1e3))
    {
        throw std::invalid_argument("invalid dry compound stiffness or projection factors");
    }
    for (double value : {f.camber_loss, f.wear_broadening, f.speed_sensitivity, f.longitudinal_cross_loss, f.lateral_cross_loss})
    {
        if (!in_range(value, 0.0, 1e3))
        {
            throw std::invalid_argument("invalid dry compound loss or broadening factor");
        }
    }
}

inline double DryCompound::radius(double x, double y) const
{
    if (norm_power == 2.0)
    {
        return std::hypot(x, y);
    }
    double const high = std::max(std::abs(x), std::abs(y));
    double const low = std::min(std::abs(x), std::abs(y));
    if (high == 0.0)
    {
        return 0.0;
    }
    return high * std::exp(std::log1p(std::pow(low / high, norm_power)) / norm_power);
}

inline double DryCompound::matched_limit(MagicFormulaTire::Curve const & curve, bool longitudinal) const
{
    double const half_pi = std::numbers::pi / 2.0;
    double const target = curve.shape > 1.0 ? half_pi / curve.shape : half_pi;
    if (target == half_pi || (curve.curvature == 1.0 && target >= std::atan(half_pi)))
    {
        // With no finite Magic Formula peak, match its small-slip slope instead.
        return (exponent / curve.shape) / curve.stiffness;
    }

    double const e = curve.curvature;
    double const tangent = std::tan(target);
    double scaled_peak = tangent;
    if (e == 1.0)
    {
        scaled_peak = std::tan(tangent);
    }
    else if (e != 0.0)
    {
        // Invert (1-E)*x + E*atan(x) = tan(pi/(2*C)), with x = B*sigma.
        double const bound = tangent / (1.0 - e);
        double lo = std::log(std::min(bound, tangent)), hi = std::log(std::max(bound, tangent));
        for (int i = 0; i < 48; ++i)
        {
            double const mid = std::midpoint(lo, hi);
            double const x = std::exp(mid);
            double value = std::fma(1.0 - e, x, e * std::atan(x));
            if (e < 0.0)
            {
                double const x2 = x * x;
                // Expand (x - atan(x))/x at small x to retain the curvature term.
                value = x < 1e-3 ? std::fma(-e * x, x2 * (1.0 / 3.0 - x2 / 5.0), x) : std::fma(-e, x - std::atan(x), x);
            }
            if (value < tangent)
            {
                lo = mid;
            }
            else
            {
                hi = mid;
            }
        }
        scaled_peak = std::exp(std::midpoint(lo, hi));
    }
    // Use the braking conversion for a common longitudinal limit in both directions.
    return longitudinal ? 1.0 / (1.0 + curve.stiffness / scaled_peak) : scaled_peak / curve.stiffness;
}

inline double DryCompound::contour(double slip, double limit) const
{
    if (slip < limit)
    {
        return -std::expm1(exponent * std::log1p(-slip / limit));
    }
    double const postpeak = 8.0 * (slip - limit);
    return falloff + (1.0 - falloff) / (1.0 + postpeak * postpeak);
}

inline DryForce DryCompound::force(MagicFormulaTire const & tire, double load, double kappa, double restoring_angle, double camber, double speed, double grip, double temperature_c, double pressure_delta_kpa, double wear) const
{
    if (load <= 0.0 || grip <= 0.0)
    {
        return {};
    }
    for (double value : {load, kappa, restoring_angle, camber, speed, grip, temperature_c, pressure_delta_kpa, wear})
    {
        if (!std::isfinite(value))
        {
            return {};
        }
    }
    validate();

    // Cap extrapolations outside the synthetic calibration's operating range.
    double const right_angle = std::numbers::pi / 2.0;
    double const angle = std::clamp(restoring_angle, -right_angle, right_angle);
    double const v = std::sin(angle) / std::max(0.2, std::cos(angle));
    double const k = std::clamp(kappa, -1e6, 1e6);
    double const slip = radius(k, v);
    if (slip == 0.0)
    {
        return {};
    }
    grip = std::min(grip, 10.0);
    wear = std::clamp(wear, 0.0, 1.0);
    camber = std::clamp(camber, -right_angle, right_angle);
    double const temperature_offset = std::clamp(temperature_c, -100.0, 300.0) - 70.0;
    double const pressure_offset = std::clamp(pressure_delta_kpa, -200.0, 200.0);
    double const speed_magnitude = std::min(std::abs(speed), 1e6);

    auto const & f = factors;
    double const slip_speed = speed_magnitude * std::hypot(k * std::cos(angle), std::sin(angle));
    double const reference = std::max(1e-4, f.speed_reference + f.speed_temperature_slope * temperature_offset);
    double const z = slip_speed / reference;
    double const sensitivity = f.speed_sensitivity * std::log(z + std::exp(-z));
    double const peak_gain = grip * (f.speed_floor + (1.0 - f.speed_floor) * std::exp(-sensitivity * sensitivity));

    double const load_offset = std::clamp(load / tire.fz0() - 1.0, -1.0, 1.0);
    double const grip_width = std::max(1e-6, std::lerp(1.0, grip, f.grip_slip));
    double const pressure_stiffness = std::clamp(1.0 + f.pressure_gain * pressure_offset, 0.25, 4.0);
    double const temperature_stiffness = std::exp(-f.temperature_gain * temperature_offset / 70.0);
    auto const & x = tire.longitudinal();
    auto const & y = tire.lateral();
    double const width_x = (1.0 + f.longitudinal_load_gain * load_offset) * grip_width / pressure_stiffness;
    double const width_y = (1.0 + f.lateral_load_gain * load_offset) * grip_width *
                           (1.0 + f.wear_broadening * wear) / (pressure_stiffness * temperature_stiffness);
    double const limit_x = std::clamp(matched_limit(x, true) * width_x, 1e-6, 1e6);
    double const limit_y = std::clamp(matched_limit(y, false) * width_y, 1e-6, 1e6);

    double const rx = alternate ? radius(k, f.longitudinal_cross_scale * v) : slip;
    double const ry = alternate ? radius(f.lateral_cross_scale * k, v) : slip;
    double const ax = alternate ? 1.0 - std::min(0.99, f.longitudinal_cross_loss * std::abs(v)) : 1.0;
    double const ay = alternate ? 1.0 - std::min(0.99, f.lateral_cross_loss * std::abs(k)) : 1.0;
    // Contact already puts camber thrust into slip; only reduce the lateral peak here.
    double const gain_y = peak_gain / (1.0 + f.camber_loss * camber * camber);
    double const gain_x = peak_gain * (k < 0.0 ? brake_gain : 1.0);
    DryForce const result{
        k == 0.0 ? 0.0 : tire.peak(x, load) * (contour(slip, limit_x) * ax * (k / rx)) * gain_x,
        v == 0.0 ? 0.0 : tire.peak(y, load) * (contour(slip, limit_y) * ay * (v / ry)) * gain_y};
    return std::isfinite(result.fx) && std::isfinite(result.fy) ? result : DryForce{};
}

} /* end namespace solvcon::multibody::track */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
