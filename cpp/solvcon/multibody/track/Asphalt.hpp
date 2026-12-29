#ifndef SOLVCON_MULTIBODY_TRACK_ASPHALT_HPP
#define SOLVCON_MULTIBODY_TRACK_ASPHALT_HPP

/**
 * @file
 * Synthetic road surface scenarios.
 * @ingroup group_numerics
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <string>

namespace solvcon::multibody::track
{

/// Road height, derivatives and local grip at a query point.
struct Surface
{
    double height = 0.0; ///< Height [m].
    double dx = 0.0; ///< Height derivative with respect to x.
    double dy = 0.0; ///< Height derivative with respect to y.
    double dt = 0.0; ///< Height derivative with respect to time [m/s].
    double grip = 1.0; ///< Dimensionless grip multiplier.
    std::int32_t material = 0; ///< Surface material identifier.
}; /* end struct Surface */

/// Named synthetic road scenario.
struct Asphalt
{
    /// Select a scenario by name; throws for an unknown name.
    explicit Asphalt(std::string const & name);
    /**
     * Sample the road at x, y [m] and time [s].
     * @param half_span Contact strip half-width [m] used to average split grip.
     * @return Surface height, derivatives, grip and material.
     */
    Surface query(double x, double y, double time, double half_span = 0.0) const;
    /// Whether the scenario has a sharp grip discontinuity.
    bool has_grip_step() const { return m_scenario == Scenario::split_step; }

private:
    enum class Scenario
    {
        flat,
        bump,
        kerb,
        rumble,
        split,
        split_step,
        hill,
        bank,
        crest,
        lift,
        circuit
    };
    Scenario m_scenario;
}; /* end struct Asphalt */

namespace detail
{

struct Value
{
    double v, dx, dy, dt;
}; /* end struct Value */

inline Value operator+(Value a, Value b) { return {a.v + b.v, a.dx + b.dx, a.dy + b.dy, a.dt + b.dt}; }
inline Value operator-(Value a, Value b) { return {a.v - b.v, a.dx - b.dx, a.dy - b.dy, a.dt - b.dt}; }
inline Value operator*(Value a, Value b)
{
    return {a.v * b.v, a.dx * b.v + a.v * b.dx, a.dy * b.v + a.v * b.dy, a.dt * b.v + a.v * b.dt};
}
inline Value operator*(double a, Value b) { return {a * b.v, a * b.dx, a * b.dy, a * b.dt}; }
inline Value constant(double v) { return {v, 0.0, 0.0, 0.0}; }

inline Value smooth(Value a, double start, double end)
{
    if (a.v <= start)
    {
        return constant(0.0);
    }
    if (a.v >= end)
    {
        return constant(1.0);
    }
    double const u = (a.v - start) / (end - start);
    double const d = 6.0 * u * (1.0 - u) / (end - start);
    return {u * u * (3.0 - 2.0 * u), d * a.dx, d * a.dy, d * a.dt};
}

inline Value pulse(Value a, double start, double peak, double end)
{
    return smooth(a, start, peak) * (constant(1.0) - smooth(a, peak, end));
}

inline Value sine(Value a)
{
    double const d = std::cos(a.v);
    return {std::sin(a.v), d * a.dx, d * a.dy, d * a.dt};
}

inline Value bounded(Value a)
{
    double const v = std::tanh(a.v);
    double const d = 1.0 - v * v;
    return {v, d * a.dx, d * a.dy, d * a.dt};
}

} /* end namespace detail */

inline Asphalt::Asphalt(std::string const & name)
{
    if (name == "flat")
    {
        m_scenario = Scenario::flat;
    }
    else if (name == "bump")
    {
        m_scenario = Scenario::bump;
    }
    else if (name == "kerb")
    {
        m_scenario = Scenario::kerb;
    }
    else if (name == "rumble")
    {
        m_scenario = Scenario::rumble;
    }
    else if (name == "split")
    {
        m_scenario = Scenario::split;
    }
    else if (name == "split_step")
    {
        m_scenario = Scenario::split_step;
    }
    else if (name == "hill")
    {
        m_scenario = Scenario::hill;
    }
    else if (name == "bank")
    {
        m_scenario = Scenario::bank;
    }
    else if (name == "crest")
    {
        m_scenario = Scenario::crest;
    }
    else if (name == "lift")
    {
        m_scenario = Scenario::lift;
    }
    else if (name == "circuit")
    {
        m_scenario = Scenario::circuit;
    }
    else
    {
        throw std::invalid_argument("unknown asphalt scenario: " + name);
    }
}

inline Surface Asphalt::query(double x, double y, double time, double half_span) const
{
    using namespace detail;
    Value const x_value{x, 1.0, 0.0, 0.0}, y_value{y, 0.0, 1.0, 0.0}, time_value{time, 0.0, 0.0, 1.0};
    Value z = constant(0.0);
    Surface result;
    switch (m_scenario)
    {
    case Scenario::flat: break;
    case Scenario::bump:
        z = 0.012 * pulse(x_value, 8.0, 9.0, 10.0);
        break;
    case Scenario::kerb:
        z = 0.025 * pulse(x_value, 8.0, 11.0, 14.0) * smooth(y_value, 0.45, 0.9);
        result.material = z.v > 0.0 ? 1 : 0;
        break;
    case Scenario::rumble:
    {
        Value const envelope = smooth(x_value, 5.0, 7.0) * (constant(1.0) - smooth(x_value, 27.0, 29.0));
        Value const wave = sine(std::numbers::pi * (x_value + 0.5 * y_value));
        z = 0.012 * envelope * wave * wave * smooth(y_value, 0.35, 0.9);
        result.material = z.v > 1e-12 ? 1 : 0;
        break;
    }
    case Scenario::split:
        if (half_span > 0.0)
        {
            // Integral of a parabolic pressure distribution over the part
            // of this strip on y > 0. The road itself remains discontinuous.
            result.grip = std::lerp(1.0, 0.45, smooth(y_value, -half_span, half_span).v);
            break;
        }
        [[fallthrough]];
    case Scenario::split_step:
        result.grip = y > 0.0 ? 0.45 : 1.0;
        break;
    case Scenario::hill:
        z = 1.2 * smooth(x_value, 6.0, 46.0);
        break;
    case Scenario::bank:
        z = 0.125 * bounded(0.2 * y_value) * smooth(x_value, 6.0, 14.0);
        break;
    case Scenario::crest:
        z = 0.8 * pulse(x_value, 6.0, 26.0, 46.0);
        break;
    case Scenario::lift:
    {
        Value const wave = sine(0.5 * std::numbers::pi * time_value);
        z = 0.04 * wave * wave;
        break;
    }
    case Scenario::circuit:
    {
        double const cx = std::clamp(x, 0.0, 80.0);
        double const rx = x - cx, ry = y - 32.0;
        double const radius = std::hypot(rx, ry);
        if (radius > 1.0 && radius < 64.0)
        {
            Value const lateral{32.0 - radius, -rx / radius, -ry / radius, 0.0};
            Value const band = smooth(lateral, -8.0, -4.0) *
                               (constant(1.0) - smooth(lateral, 4.0, 8.0));
            z = 0.015 * lateral * band;
            Value const kerb = 0.018 * pulse(x_value, 24.0, 30.0, 36.0) *
                               pulse(y_value, 0.45, 0.8, 1.15);
            z = z + kerb;
            result.material = kerb.v > 0.0 ? 1 : 0;
        }
        break;
    }
    }
    result.height = z.v;
    result.dx = z.dx;
    result.dy = z.dy;
    result.dt = z.dt;
    return result;
}

} /* end namespace solvcon::multibody::track */

#endif
// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
