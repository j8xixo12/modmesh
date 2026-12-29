/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/multibody/track/Contact.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace solvcon::multibody::track
{

void Tread::validate() const
{
    thermal.validate();
    dry.validate();
    if (dry.enabled && magic_formula)
    {
        throw std::invalid_argument("choose one forward tire law");
    }
    if (stations != 1 && stations != 3 && stations != 9)
    {
        throw std::invalid_argument("contact requires 1, 3 or 9 stations");
    }
    if (!(low_speed_scale > 0.0 && low_speed_scale <= 1.0))
    {
        throw std::invalid_argument("invalid low-speed bristle length ratio");
    }
    for (double value : {radius, stiffness, half_width, half_length, length_x, length_y})
    {
        if (!std::isfinite(value) || value <= 0.0)
        {
            throw std::invalid_argument("invalid tire dimensions or stiffness");
        }
    }
    for (double value : {damping, rolling, trail, camber, low_speed_damping})
    {
        if (!std::isfinite(value) || value < 0.0)
        {
            throw std::invalid_argument("invalid tire damping, rolling resistance, trail or camber gain");
        }
    }
}

namespace
{

struct Station
{
    Vector3 arm, yaw_axis, heading, left, surface_velocity;
    double weight = 0.0;
}; /* end struct Station */

Vector3 road_normal(Surface const & road) { return normalized(Vector3(-road.dx, -road.dy, 1.0)); }

double transition(double velocity)
{
    double const fraction = std::clamp((std::abs(velocity) - 0.5) / 2.0, 0.0, 1.0);
    return fraction * fraction * (3.0 - 2.0 * fraction);
}

// The parabolic brush integrates sticking and sliding regions; both
// branches meet at unit utilization. See tracklab/README.md, Tire choices.
double brush_gain(double utilization)
{
    if (utilization >= 1.0)
    {
        return 1.0 / (3.0 * utilization);
    }
    return 1.0 - utilization + utilization * utilization / 3.0;
}

} /* end namespace */

Contact evaluate_contact(Tread const & tread, MagicFormulaTire const & tire, Asphalt const & road, WheelMotion const & wheel, Slip slip, double time, HeatState const & heat)
{
    Contact out;
    out.heat = heat;
    out.tire_kpa = tread.thermal.pressure(heat);
    out.grip_factor = tread.thermal.grip(heat);
    double stiffness = tread.stiffness;
    if (tread.thermal.enabled)
    {
        // Uncalibrated research gains about the preloaded launch state: 0.1% per kPa
        // of gas pressure rise, -0.05% per K of carcass temperature rise.
        double const rise = out.tire_kpa - tread.thermal.pressure(tread.thermal.start());
        stiffness *= std::clamp(1.0 + 0.001 * rise - 0.0005 * (heat.carcass - tread.thermal.initial), 0.75, 1.25);
    }
    auto const & [center, velocity, angular, axis] = wheel;
    auto const origin = road.query(center[0], center[1], time);
    auto const up = road_normal(origin);
    Vector3 const vertical(0.0, 0.0, 1.0);
    double const horizontal = norm(cross(axis, vertical));
    if (horizontal < 0.25 || norm(cross(axis, up)) < 0.25)
    {
        throw std::domain_error("a rolling tire needs a spin axis nearly tangent to the road");
    }
    auto const heading = normalized(cross(axis, vertical));
    auto const down = cross(axis, heading);
    double const spin = dot(angular, axis);
    Vector3 const carrier = angular - spin * axis;
    /* The free envelope follows the axle but keeps its heading horizontal.
     * Its angular velocity is P*w, P = I + axis*correction^T. The conjugate
     * torque is P^T*(free_arm x force), with no torque about the spin axis. */
    auto const correction = (1.0 / horizontal) * cross(heading, vertical);
    auto const envelope = carrier + dot(carrier, correction) * axis;
    int const length_stations = tread.stations == 9 ? 3 : 1;
    int const width_stations = tread.stations == 1 ? 1 : 3;
    constexpr std::array weights{0.25, 0.50, 0.25};
    std::array<Station, 9> stations;
    double grip_load = 0.0;
    Vector3 normal_moment;

    for (int station_index = 0; station_index < tread.stations; ++station_index)
    {
        int const length_index = station_index / width_stations, width_index = station_index % width_stations;
        double const length_offset = length_stations == 1 ? 0.0 : (length_index - 1) * tread.half_length;
        double const width_offset = width_stations == 1 ? 0.0 : (width_index - 1) * tread.half_width;
        double const weight = (length_stations == 1 ? 1.0 : weights[length_index]) * (width_stations == 1 ? 1.0 : weights[width_index]);
        auto const free_arm = tread.radius * down + length_offset * heading + width_offset * axis;
        auto const point = center + free_arm;
        double const span = (width_stations == 1 ? 1.0 : weights[width_index]) * std::abs(axis[1]) * tread.half_width +
                            (length_stations == 1 ? 1.0 : weights[length_index]) * std::abs(heading[1]) * tread.half_length;

        auto const surface = road.query(point[0], point[1], time, span);
        if (road.has_grip_step() && surface.grip < 1.0)
        {
            out.low_grip_mask |= 1U << station_index;
        }

        auto const normal = road_normal(surface);
        double const compression = surface.height - point[2];
        if (compression <= 0.0)
        {
            continue;
        }
        double const projection = -dot(down, normal);
        if (projection <= 0.2 || compression * normal[2] >= 0.8 * tread.radius * projection)
        {
            throw std::domain_error("contact beyond the tire envelope");
        }

        auto const arm = free_arm - (compression * normal[2] / projection) * down;
        Vector3 const road_velocity(0.0, 0.0, surface.dt);
        // Vertical compression has gradient -normal/normal.z with respect to the free point.
        double const normal_velocity = dot(velocity - road_velocity + cross(envelope, free_arm), normal);
        // Synthetic rim radius: 75% of the free radius, with a 400000 N/m
        // spring. The road rig's discrete damper is outside the continuous ODE.
        double const crush = tread.rim ? std::max(0.0, compression - 0.25 * tread.radius) : 0.0;
        double const rim = 400000.0 * crush;
        if (crush > 0.0)
        {
            out.rim_mask |= 1U << station_index;
        }
        out.normal_energy += 0.5 * weight * (stiffness * compression * compression + rim * crush);
        double const load = weight * (stiffness * compression + rim - tread.damping * normal_velocity / normal[2]) / normal[2];
        if (load <= 0.0)
        {
            continue;
        }

        auto const tangent = cross(axis, normal);
        auto const forward = normalized(tangent);
        auto const lateral = cross(normal, forward);
        // Heading rate about the local normal is dot(yaw_axis, angular).
        // Pure wheel spin cannot turn the heading, even at nonzero camber.
        auto const yaw_axis = (normal - dot(axis, normal) * axis) / dot(tangent, tangent);
        stations[out.active++] = {arm, yaw_axis, forward, lateral, road_velocity, load * surface.grip};
        grip_load += load * surface.grip;
        out.loads[station_index] = load;
        out.rim_load += weight * rim / normal[2];
        out.material = std::max(out.material, surface.material);
        out.fz += load;
        out.force += load * normal;
        auto const torque = cross(free_arm, load * normal);
        normal_moment += torque + dot(torque, axis) * correction;
        out.normal_power += load * normal_velocity;
        out.surface_power += load * dot(road_velocity, normal);
    }
    if (!out.active)
    {
        return out;
    }

    out.moment = normal_moment;
    out.mx = dot(normal_moment, heading);
    double const grip = grip_load / out.fz * out.grip_factor;
    double mu = tire.friction(tire.longitudinal(), out.fz);
    if (tread.dry.enabled)
    {
        mu = std::max(mu * std::max(1.0, tread.dry.brake_gain), tire.friction(tire.lateral(), out.fz));
    }
    out.capacity = grip_load * std::min(1.8, mu) * out.grip_factor;
    double const cx = grip * tire.slip_stiffness(tire.longitudinal(), out.fz);
    double const cy = grip * tire.slip_stiffness(tire.lateral(), out.fz);
    double const utilization = std::hypot(cx * slip.x, cy * slip.y) / (3.0 * out.capacity);
    double const contact_speed = dot(velocity, heading);
    double const rolling_sign = std::tanh(contact_speed / 0.5);
    double const trail = tread.trail * rolling_sign * std::pow(std::max(0.0, 1.0 - utilization), 2);
    double const camber_arm = tread.camber * dot(axis, up) * tread.radius * std::tanh(spin);

    // One carcass for the entire footprint. Use the same weights and
    // moment arms in the power-conjugate velocity and force maps.
    for (int station_index = 0; station_index < out.active; ++station_index)
    {
        auto & station = stations[station_index];
        station.weight /= grip_load;
        auto const base = velocity - station.surface_velocity + cross(carrier, station.arm);
        auto const material = velocity - station.surface_velocity + cross(angular, station.arm);
        out.radius -= station.weight * dot(cross(axis, station.arm), station.heading);
        out.vx += station.weight * dot(base, station.heading);
        out.sx += station.weight * dot(material, station.heading);
        out.sy += station.weight * (dot(material, station.left) - trail * dot(angular, station.yaw_axis) + camber_arm * spin);
    }
    out.loaded_radius = out.radius;
    if (tread.effective_radius)
    {
        double const compression = std::max(0.0, tread.radius - out.loaded_radius);
        // Research relation from tracklab/README.md: R - min(c, 0.00436 + 0.09*c).
        double const extension = std::max(0.0, 0.91 * compression - 0.00436);
        out.radius += extension;
        out.sx -= spin * extension;
    }
    double const moving = transition(out.vx);
    double const rolling = std::max(std::abs(out.vx), 0.5 * std::hypot(out.sx, out.sy));
    // Research assumption: near rest, sliding must not wind a locked brush
    // up to a full relaxation length. Unload excess deflection over 10 ms
    // while leaving sub-yield static deflection unchanged when parked.
    double const sliding = std::hypot(cx * out.sx, cy * out.sy) / (3.0 * out.capacity);
    double const transport = std::lerp(std::max(std::abs(out.vx), sliding), rolling, moving);
    double const unload = utilization > 1.0 ? (1.0 - moving) * (1.0 - 1.0 / utilization) / 0.01 : 0.0;
    // Scale the slip and transport terms together. This changes the distance
    // needed to unload a stuck tread without changing its steady slip law.
    double const scale = std::lerp(tread.low_speed_scale, 1.0, moving);
    out.relaxation_rate = transport / (scale * std::min(tread.length_x, tread.length_y)) + unload;
    out.rate = {(-out.sx - transport * slip.x) / (scale * tread.length_x) - unload * slip.x,
                (-out.sy - transport * slip.y) / (scale * tread.length_y) - unload * slip.y};
    double const gain = brush_gain(utilization);
    out.fx = cx * slip.x * gain;
    out.fy = cy * slip.y * gain;
    if (tread.magic_formula && moving > 0)
    {
        // MagicFormulaTire uses the local direction of travel for kappa.
        double const sign = std::copysign(1.0, out.vx);
        auto const mf = tire.force(out.fz, sign * slip.x, std::atan(-sign * slip.y));
        out.fx = std::lerp(out.fx, grip * sign * mf.fx, moving);
        out.fy = std::lerp(out.fy, grip * sign * mf.fy, moving);
    }
    else if (tread.dry.enabled && moving > 0.0)
    {
        double const sign = std::copysign(1.0, out.vx);
        double const camber = std::asin(std::clamp(dot(axis, up), -1.0, 1.0));
        double const pressure = tread.thermal.enabled ? out.tire_kpa - Thermal::reference_kpa : 0.0;
        auto const dry = tread.dry.force(tire, out.fz, sign * slip.x, std::atan(sign * slip.y), camber, out.vx, grip, tread.thermal.enabled ? heat.tread : 70.0, pressure, heat.wear);
        out.fx = std::lerp(out.fx, sign * dry.fx, moving);
        out.fy = std::lerp(out.fy, sign * dry.fy, moving);
    }
    if (tread.thermal.enabled)
    {
        // At frozen load and relaxation lengths, dU/dt = F_elastic . L * slip_rate
        // for a single axis. Use the same local work estimate in combined slip.
        double const magnitude = std::hypot(out.fx, out.fy);
        double const cap = magnitude > out.capacity ? out.capacity / magnitude : 1.0;
        out.elastic_power = cap * scale * (out.fx * tread.length_x * out.rate.x + out.fy * tread.length_y * out.rate.y);
    }
    double const damping = (1.0 - moving) * tread.low_speed_damping;
    out.fx -= damping * out.sx;
    out.fy -= damping * out.sy;
    double const magnitude = std::hypot(out.fx, out.fy);
    if (magnitude > out.capacity)
    {
        out.fx *= out.capacity / magnitude;
        out.fy *= out.capacity / magnitude;
    }
    out.mz = -trail * out.fy;
    out.my = -tread.rolling * out.radius * out.fz * std::tanh(spin);
    out.rolling_power = out.my * spin;
    out.slip_power = out.fx * out.sx + out.fy * out.sy;
    out.moment += (out.my + camber_arm * out.fy) * axis;
    // Keep the geometric patch lever. This couple is conjugate to the
    // change in longitudinal slip velocity at the effective rolling radius.
    if (tread.effective_radius)
    {
        out.moment -= ((out.radius - out.loaded_radius) * out.fx) * axis;
    }
    for (int station_index = 0; station_index < out.active; ++station_index)
    {
        auto const & station = stations[station_index];
        auto const force = station.weight * (out.fx * station.heading + out.fy * station.left);
        out.force += force;
        out.moment += cross(station.arm, force) + (station.weight * out.mz) * station.yaw_axis;
        out.surface_power += dot(force, station.surface_velocity);
    }
    return out;
}

} /* end namespace solvcon::multibody::track */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
