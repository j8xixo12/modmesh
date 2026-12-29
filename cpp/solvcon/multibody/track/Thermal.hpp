#pragma once

/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * Synthetic tire thermal and wear model.
 * @ingroup group_numerics
 */

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace solvcon::multibody::track
{

/// Tire temperatures [C] and dimensionless wear fraction.
struct HeatState
{
    double tread, carcass, gas, wear;
}; /* end struct HeatState */

/// Thermal configuration and rate model.
struct Thermal
{
    bool enabled = false;
    double initial = 25.0, ambient = 25.0, road = 35.0; ///< Temperatures [C].
    double cold_kpa = 200.0; ///< Cold gauge pressure [kPa].
    static constexpr double reference_kpa = 200.0; ///< Synthetic gauge reference, independent of inflation setting.

    /// Throw if the temperature or cold pressure configuration is invalid.
    void validate() const;
    /// Return the configured initial temperatures and zero wear.
    HeatState start() const;
    /// Return gauge pressure [kPa] for the given thermal state.
    double pressure(HeatState const & state) const;
    /// Return the dimensionless thermal and wear grip multiplier.
    double grip(HeatState const & state) const;
    /**
     * Return temperature rates [C/s] and wear rate [1/s].
     * @param state Current tire temperatures and wear.
     * @param slip_power Signed slip power [W], less recoverable shear work.
     * @param rolling_power Signed rolling power [W].
     * @param speed Translational speed [m/s].
     * @param load Normal load [N].
     */
    HeatState rate(HeatState const & state, double slip_power, double rolling_power, double speed, double load) const;
}; /* end struct Thermal */

namespace detail
{

/** Nominal research proxies, not tire measurements: heat capacities in J/K,
 * conductances in W/K, and forced-air increment in W/(K m/s). */
inline constexpr double tread_capacity = 12000.0, carcass_capacity = 40000.0, gas_capacity = 1000.0;
inline constexpr double tread_carcass = 35.0, carcass_gas = 8.0;
inline constexpr double tread_air = 8.0, carcass_air = 5.0, forced_air = 0.8, road_contact = 20.0;
inline constexpr double atmospheric_kpa = 101.325;

inline void check_state(HeatState const & state)
{
    if (!std::isfinite(state.tread) || !std::isfinite(state.carcass) ||
        !std::isfinite(state.gas) || !std::isfinite(state.wear))
    {
        throw std::invalid_argument("thermal state must be finite");
    }
}

} /* end namespace detail */

inline void Thermal::validate() const
{
    auto temperature_ok = [](double value)
    { return std::isfinite(value) && value >= -20.0 && value <= 120.0; };
    if (!temperature_ok(initial) || !temperature_ok(ambient) || !temperature_ok(road) ||
        !std::isfinite(cold_kpa) || cold_kpa < 100.0 || cold_kpa > 350.0)
    {
        throw std::invalid_argument("invalid thermal configuration");
    }
}

inline HeatState Thermal::start() const
{
    validate();
    return {initial, initial, initial, 0.0};
}

inline double Thermal::pressure(HeatState const & state) const
{
    if (!enabled)
    {
        return cold_kpa;
    }
    validate();
    detail::check_state(state);
    double const kelvin = std::max(0.0, state.gas + 273.15);
    return std::max(0.0, (cold_kpa + detail::atmospheric_kpa) * kelvin / (ambient + 273.15) - detail::atmospheric_kpa);
}

inline double Thermal::grip(HeatState const & state) const
{
    if (!enabled)
    {
        return 1.0;
    }
    detail::check_state(state);
    // Broad illustrative peak at 80 C, with separate cold and hot slopes.
    double const temperature = state.tread < 80.0
                                   ? std::max(0.65, 1.0 - 0.003 * (80.0 - state.tread))
                                   : std::max(0.65, 1.0 - 0.006 * (state.tread - 80.0));
    double const pressure_factor = std::max(0.75, 1.0 - 0.001 * std::abs(pressure(state) - reference_kpa));
    return temperature * pressure_factor * (1.0 - 0.3 * std::clamp(state.wear, 0.0, 1.0));
}

inline HeatState Thermal::rate(HeatState const & state, double slip_power, double rolling_power, double speed, double load) const
{
    if (!enabled)
    {
        return {0.0, 0.0, 0.0, 0.0};
    }
    validate();
    detail::check_state(state);
    if (!std::isfinite(slip_power) || !std::isfinite(rolling_power) ||
        !std::isfinite(speed) || !std::isfinite(load))
    {
        throw std::invalid_argument("thermal inputs must be finite");
    }
    using namespace detail;
    double const slip = std::max(0.0, -slip_power), rolling = std::max(0.0, -rolling_power);
    double const tc = tread_carcass * (state.tread - state.carcass);
    double const cg = carcass_gas * (state.carcass - state.gas);
    double const air = forced_air * std::abs(speed);
    double const road_heat = load > 0.0 ? road_contact * (road - state.tread) : 0.0;
    double const tread_heat = 0.9 * slip + 0.2 * rolling - tc +
                              (tread_air + air) * (ambient - state.tread) + road_heat;
    double const carcass_heat = 0.1 * slip + 0.8 * rolling + tc - cg +
                                (carcass_air + air) * (ambient - state.carcass);
    // 100 MJ of slip dissipation is the nominal wear scale.
    double const wear_rate = slip / 1.0e8 * (1.0 - std::clamp(state.wear, 0.0, 1.0));
    return {tread_heat / tread_capacity, carcass_heat / carcass_capacity, cg / gas_capacity, wear_rate};
}

} /* end namespace solvcon::multibody::track */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
