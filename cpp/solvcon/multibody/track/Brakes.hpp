/**
 * @file
 * Brake pressure and anti-lock control model.
 * @ingroup group_numerics
 */

#ifndef SOLVCON_MULTIBODY_TRACK_BRAKES_HPP
#define SOLVCON_MULTIBODY_TRACK_BRAKES_HPP

#include <algorithm>
#include <array>
#include <cmath>

namespace solvcon::multibody::track
{

/**
 * Sampled reference speed, wheel slip, and anti-lock modes.
 * @ingroup group_numerics
 */
struct BrakeState
{
    double reference = 0.0; ///< Reference speed (m/s).
    std::array<int, 4> mode{}; ///< Per-wheel mode: -1 release, 0 hold, 1 build.
    std::array<double, 4> slip{}; ///< Per-wheel braking slip, in [0, 1].
}; /* end struct BrakeState */

/**
 * Hydraulic brake and sampled anti-lock control parameters.
 * Default parameters are proxies, not measurements of the research car.
 * @ingroup group_numerics
 */
struct Brakes
{
    double bias = 0.70; ///< Front share of total brake torque.
    double max_total = 5000.0; ///< Total brake torque capacity (N m).
    double master_pressure = 10.0e6; ///< Maximum pressure (Pa).
    double piston_area = 0.004; ///< Effective clamping area (m^2).
    double pad_friction = 0.4; ///< Pad friction coefficient.
    double disc_radius = 0.15; ///< Effective disc radius (m).
    double pressure_time = 0.08; ///< Hydraulic response time (s).
    double dump_rate = 30.0e6; ///< Pressure release rate (Pa/s).
    double reference_decel = 12.0; ///< Reference speed decay rate (m/s^2).
    double exit_speed = 2.0; ///< Speed below which anti-lock control builds pressure (m/s).
    double slip_release = 0.20; ///< Slip threshold for pressure release.
    double slip_build = 0.10; ///< Slip threshold for pressure build.
    double release_time = 0.0; ///< Pedal release response (s); zero uses pressure_time.

    /**
     * Sample wheel speeds and select pressure modes.
     * @param previous Previous sampled brake state.
     * @param rim_speeds Wheel rim speeds (m/s); the first two wheels are front.
     * @param dt Time since the previous sample (s).
     * @param abs_enabled Whether anti-lock control is enabled.
     * @return Updated reference speed, slip, and modes.
     */
    BrakeState sample(BrakeState const & previous,
                      std::array<double, 4> const & rim_speeds,
                      double dt,
                      bool abs_enabled) const;

    /**
     * Compute per-wheel hydraulic pressure rates.
     * @param state Sampled anti-lock modes.
     * @param pressure Per-wheel pressure (Pa), front wheels first.
     * @param pedal Brake demand, clamped to [0, 1].
     * @return Per-wheel pressure rates (Pa/s).
     */
    std::array<double, 4> rate(BrakeState const & state,
                               std::array<double, 4> const & pressure,
                               double pedal) const;

    /**
     * Compute nonnegative brake torque magnitudes.
     * @param pressure Per-wheel pressure (Pa), front wheels first.
     * @return Per-wheel torque magnitudes (N m).
     */
    std::array<double, 4> torque(std::array<double, 4> const & pressure) const;
}; /* end struct Brakes */

inline BrakeState Brakes::sample(BrakeState const & previous,
                                 std::array<double, 4> const & rim_speeds,
                                 double dt,
                                 bool abs_enabled) const
{
    BrakeState next;
    double fastest = 0.0;
    for (double speed : rim_speeds)
    {
        if (std::isfinite(speed))
        {
            fastest = std::max(fastest, std::abs(speed));
        }
    }
    double const old = std::isfinite(previous.reference) ? std::max(0.0, previous.reference) : 0.0;
    double const elapsed = std::isfinite(dt) ? std::max(0.0, dt) : 0.0;
    next.reference = std::max(fastest, old - std::max(0.0, reference_decel) * elapsed);
    for (size_t i = 0; i < 4; ++i)
    {
        double const speed = std::isfinite(rim_speeds[i]) ? std::abs(rim_speeds[i]) : 0.0;
        next.slip[i] = next.reference > 0.0
                           ? std::clamp((next.reference - speed) / next.reference, 0.0, 1.0)
                           : 0.0;
        if (!abs_enabled || next.reference < exit_speed)
        {
            next.mode[i] = 1;
        }
        else if (next.slip[i] >= slip_release)
        {
            next.mode[i] = -1;
        }
        else if (next.slip[i] <= slip_build)
        {
            next.mode[i] = 1;
        }
        else
        {
            next.mode[i] = 0;
        }
    }
    return next;
}

inline std::array<double, 4> Brakes::rate(BrakeState const & state,
                                          std::array<double, 4> const & pressure,
                                          double pedal) const
{
    std::array<double, 4> result{};
    double const demand = std::isfinite(pedal) ? std::clamp(pedal, 0.0, 1.0) : 0.0;
    double const front = std::clamp(bias, 0.0, 1.0);
    double const capacity = std::max(0.0, piston_area * pad_friction * disc_radius);
    double const max_pressure = std::max(0.0, master_pressure);
    double const tau = std::max(0.001, pressure_time);
    for (size_t i = 0; i < 4; ++i)
    {
        double const share = (i < 2 ? front : 1.0 - front) * 0.5;
        double const target = capacity > 0.0
                                  ? std::min(max_pressure, demand * std::max(0.0, max_total) * share / capacity)
                                  : 0.0;
        double const p = std::isfinite(pressure[i]) ? std::max(0.0, pressure[i]) : 0.0;
        double const normal = (target - p) / (target < p && release_time > 0.0 ? release_time : tau);
        if (demand > 0.0 && state.mode[i] < 0)
        {
            result[i] = p > 0.0 ? -std::max(0.0, dump_rate) : 0.0;
        }
        else if (normal <= 0.0 || demand == 0.0 || state.mode[i] > 0)
        {
            result[i] = normal;
        }
        else
        {
            result[i] = 0.0;
        }
    }
    return result;
}

inline std::array<double, 4> Brakes::torque(std::array<double, 4> const & pressure) const
{
    std::array<double, 4> result{};
    double const capacity = std::max(0.0, piston_area * pad_friction * disc_radius);
    for (size_t i = 0; i < 4; ++i)
    {
        result[i] = std::isfinite(pressure[i]) ? std::max(0.0, pressure[i]) * capacity : 0.0;
    }
    return result;
}

} /* end namespace solvcon::multibody::track */

#endif // SOLVCON_MULTIBODY_TRACK_BRAKES_HPP

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
