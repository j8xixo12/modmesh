/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/multibody/pymod/multibody_pymod.hpp> // Must be the first include.

#include <solvcon/buffer/pymod/SimpleArrayCaster.hpp>
#include <solvcon/multibody/Math.hpp>
#include <solvcon/multibody/track/Simulation.hpp>

#include <array>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>

namespace solvcon::python
{

namespace
{

using triple_type = std::array<double, 3>;

triple_type xyz(multibody::Vector3 const & v)
{
    return {v[0], v[1], v[2]};
}

multibody::Vector3 vector(triple_type const & values)
{
    for (double x : values)
    {
        if (!std::isfinite(x))
        {
            throw std::invalid_argument("non-finite motion input");
        }
    }
    return {values[0], values[1], values[2]};
}

multibody::track::Tread tread(pybind11::dict const & config)
{
    multibody::track::Tread t;
    t.radius = config["radius"].cast<double>();
    t.stiffness = config["stiffness"].cast<double>();
    t.damping = config["damping"].cast<double>();
    t.length_x = config["length_x"].cast<double>();
    t.length_y = config["length_y"].cast<double>();
    t.rolling = config["rolling"].cast<double>();
    t.camber = config["camber"].cast<double>();
    t.trail = config["trail"].cast<double>();
    t.low_speed_damping = config["low_speed_damping"].cast<double>();
    t.low_speed_scale = config["low_speed_scale"].cast<double>();
    t.magic_formula = config["magic_formula"].cast<bool>();
    t.stations = config["stations"].cast<int>();
    if (config.contains("dry_compound"))
    {
        t.dry.enabled = config["dry_compound"].cast<bool>();
        t.dry.alternate = config["alternate"].cast<bool>();
        t.dry.exponent = config["exponent"].cast<double>();
        t.dry.norm_power = config["norm_power"].cast<double>();
        t.dry.falloff = config["falloff"].cast<double>();
        t.dry.brake_gain = config["brake_gain"].cast<double>();
        t.dry.factors.longitudinal_load_gain = config["load_gain_x"].cast<double>();
        t.dry.factors.lateral_load_gain = config["load_gain_y"].cast<double>();
        t.dry.factors.speed_sensitivity = config["speed_sensitivity"].cast<double>();
        t.dry.factors.speed_floor = config["speed_floor"].cast<double>();
        t.effective_radius = config["effective_radius"].cast<bool>();
        t.rim = config["rim"].cast<bool>();
        t.thermal.enabled = config["thermal"].cast<bool>();
        t.thermal.initial = config["tire_c"].cast<double>();
        t.thermal.ambient = config["ambient_c"].cast<double>();
        t.thermal.road = config["road_c"].cast<double>();
        t.thermal.cold_kpa = config["cold_kpa"].cast<double>();
    }
    t.validate();
    return t;
}

pybind11::dict contact(multibody::track::Contact const & c)
{
    using namespace pybind11::literals;
    return pybind11::dict(
        "force"_a = xyz(c.force),
        "moment"_a = xyz(c.moment),
        "fx"_a = c.fx,
        "fy"_a = c.fy,
        "fz"_a = c.fz,
        "mx"_a = c.mx,
        "my"_a = c.my,
        "mz"_a = c.mz,
        "vx"_a = c.vx,
        "sx"_a = c.sx,
        "sy"_a = c.sy,
        "radius"_a = c.radius,
        "loaded_radius"_a = c.loaded_radius,
        "rim_load"_a = c.rim_load,
        "loads"_a = c.loads,
        "capacity"_a = c.capacity,
        "active"_a = c.active,
        "rate"_a = std::array{c.rate.x, c.rate.y},
        "relaxation_rate"_a = c.relaxation_rate,
        "slip_power"_a = c.slip_power,
        "normal_power"_a = c.normal_power,
        "rolling_power"_a = c.rolling_power,
        "surface_power"_a = c.surface_power,
        "normal_energy"_a = c.normal_energy,
        "low_grip_mask"_a = c.low_grip_mask,
        "material"_a = c.material);
}

pybind11::dict drive(multibody::track::DriveOutput const & d)
{
    using namespace pybind11::literals;
    return pybind11::dict(
        "engine_torque"_a = d.engine_torque,
        "engine_rate"_a = d.engine_rate,
        "shaft_speed"_a = d.shaft_speed,
        "clutch_torque"_a = d.clutch_torque,
        "lsd_torque"_a = d.lsd_torque,
        "left_torque"_a = d.left_torque,
        "right_torque"_a = d.right_torque,
        "clutch_loss"_a = d.clutch_loss,
        "clutch_slip"_a = d.clutch_slip,
        "twist"_a = d.twist,
        "twist_rate"_a = d.twist_rate,
        "shaft_energy"_a = d.shaft_energy,
        "shaft_damping_loss"_a = d.shaft_damping_loss,
        "gearbox_loss"_a = d.gearbox_loss,
        "lsd_loss"_a = d.lsd_loss);
}

pybind11::dict balance(multibody::track::Balance const & b)
{
    using namespace pybind11::literals;
    constexpr std::array names{"engine", "clutch", "shaft_damping", "shaft_elastic", "gearbox", "differential", "brake", "aerodynamic", "suspension", "rack", "normal", "slip", "rolling", "road"};
    static_assert(names.size() == multibody::track::Balance::count);
    pybind11::dict work;
    for (size_t i = 0; i < names.size(); ++i)
    {
        work[names[i]] = b.work[i];
    }
    return pybind11::dict(
        "work"_a = work,
        "energy_change"_a = b.energy_change,
        "work_error"_a = b.work_error,
        "momentum"_a = xyz(b.momentum),
        "angular_momentum"_a = xyz(b.angular_momentum),
        "impulse"_a = xyz(b.impulse),
        "angular_impulse"_a = xyz(b.angular_impulse),
        "momentum_error"_a = b.momentum_error,
        "angular_error"_a = b.angular_error,
        "quaternion_error"_a = b.quaternion_error);
}

pybind11::dict snapshot(multibody::track::Snapshot const & s)
{
    using namespace pybind11::literals;
    auto const frame = multibody::tbi_from_euler_angles(s.angles[2], s.angles[1], s.angles[0]);
    pybind11::list tires, centers;
    multibody::track::corners_type fx{}, fy{}, fz{};
    for (size_t k = 0; k < 4; ++k)
    {
        auto const & c = s.contacts[k];
        tires.append(contact(c));
        centers.append(xyz(s.centers[k]));
        fx[k] = c.fx;
        fy[k] = c.fy;
        fz[k] = c.fz;
    }
    auto result = pybind11::dict(
        "max_caliper_power"_a = s.max_caliper_power,
        "max_lock_projection"_a = s.max_lock_projection,
        "brake_splits"_a = s.brake_splits,
        "surface_splits"_a = s.surface_splits,
        "relaxation_splits"_a = s.relaxation_splits,
        "max_relaxation_factor"_a = s.max_relaxation_factor,
        "time"_a = s.time,
        "mass"_a = s.mass,
        "position"_a = xyz(s.position),
        "rpy"_a = xyz(s.angles),
        "velocity"_a = xyz(s.velocity),
        "angular_velocity"_a = xyz(s.angular_velocity),
        "acceleration"_a = xyz(s.acceleration),
        "speed"_a = (frame * s.velocity)[0],
        "yaw_rate"_a = (frame * s.angular_velocity)[2],
        "rpm"_a = s.engine / multibody::track::Powertrain::rpm_to_rad_s,
        "powertrain"_a = drive(s.drivetrain),
        "gear"_a = s.command.gear,
        "steer"_a = s.command.steer,
        "throttle"_a = s.command.throttle,
        "brake"_a = s.command.brake,
        "clutch"_a = s.command.clutch,
        "rack"_a = s.rack,
        "rack_force"_a = s.rack_force,
        "steering_torque"_a = s.steering_torque,
        "heading"_a = s.heading,
        "travel"_a = s.travel,
        "centers"_a = centers,
        "omega"_a = s.omega,
        "pressure"_a = s.pressure,
        "brake_torque"_a = s.brake,
        "brake_capacity"_a = s.capacity,
        "drive_torque"_a = s.drive,
        "kpc_torque"_a = s.kpc_torque,
        "abs_mode"_a = s.controller.mode,
        "abs_slip"_a = s.controller.slip,
        "abs_speed"_a = s.controller.reference,
        "brake_power"_a = s.brake_power,
        "tires"_a = tires,
        "fx"_a = fx,
        "fy"_a = fy,
        "fz"_a = fz,
        "slip_x"_a = s.slip_x,
        "slip_y"_a = s.slip_y,
        "kinetic"_a = s.kinetic,
        "gravity"_a = s.gravity,
        "drag_power"_a = s.drag_power,
        "power_error"_a = s.power_error,
        "balance"_a = balance(s.balance),
        "lifts"_a = s.lifts,
        "landings"_a = s.landings,
        "systems"_a = s.systems,
        "rod_error"_a = s.rod_error,
        "driver_error"_a = s.driver_error,
        "joint_error"_a = s.joint_error,
        "residual"_a = s.residual,
        "solver_difference"_a = s.solver_difference,
        "bodies"_a = s.bodies,
        "dof"_a = s.dof,
        "order"_a = s.order,
        "ticks"_a = s.ticks,
        "controls"_a = s.controls,
        "evaluations"_a = s.evaluations,
        "solves"_a = s.solves);
    if (s.thermal)
    {
        multibody::track::corners_type tread_c{}, carcass_c{}, gas_c{}, tire_kpa{}, tire_wear{}, grip_factor{};
        for (size_t k = 0; k < 4; ++k)
        {
            auto const & c = s.contacts[k];
            tread_c[k] = c.heat.tread;
            carcass_c[k] = c.heat.carcass;
            gas_c[k] = c.heat.gas;
            tire_kpa[k] = c.tire_kpa;
            tire_wear[k] = c.heat.wear;
            grip_factor[k] = c.grip_factor;
        }
        result["tread_c"] = tread_c;
        result["carcass_c"] = carcass_c;
        result["gas_c"] = gas_c;
        result["tire_kpa"] = tire_kpa;
        result["tire_wear"] = tire_wear;
        result["grip_factor"] = grip_factor;
    }
    return result;
}

class Runner
{
public:
    Runner(multibody::DynamicsSystem const & base, std::array<pybind11::dict, 4> const & wheels, pybind11::dict const & config);

    pybind11::dict read();

    SimpleArray<double> coordinates(bool include_twist);

    pybind11::dict step(double steer, double throttle, double brake, double clutch, int gear, pybind11::object const & capacity, int frames);

private:
    std::unique_ptr<multibody::track::Simulation> m_simulation;
    std::mutex m_mutex;
}; /* end class Runner */

Runner::Runner(multibody::DynamicsSystem const & base, std::array<pybind11::dict, 4> const & wheels, pybind11::dict const & config)
{
    std::array<multibody::track::WheelSpec, 4> spec;
    for (size_t k = 0; k < 4; ++k)
    {
        auto const & w = wheels[k];
        spec[k].upright = w["upright"].cast<uint32_t>();
        spec[k].axis = vector(w["axis"].cast<triple_type>());
        spec[k].rolling_radius = w["rolling_radius"].cast<double>();
        spec[k].curve = w["curve"].cast<multibody::MagicFormulaTire>();
        spec[k].tread = tread(w);
    }
    multibody::track::Options opt;
    opt.surface = config["road"].cast<std::string>();
    opt.substeps = config["substeps"].cast<int>();
    opt.scalar = config["scalar"].cast<bool>();
    opt.schur = config["schur"].cast<bool>();
    opt.audit = config["audit"].cast<bool>();
    opt.abs_enabled = config["abs_enabled"].cast<bool>();
    opt.kpc = config["kpc"].cast<bool>();
    opt.powertrain.lsd = config["lsd"].cast<bool>();
    opt.resolve_edges = config["resolve_edges"].cast<bool>();
    opt.powertrain.engine_inertia = config["engine_inertia"].cast<double>();
    opt.elastic_clutch = config["elastic_clutch"].cast<bool>();
    opt.powertrain.shaft_stiffness = config["shaft_stiffness"].cast<double>();
    opt.powertrain.shaft_damping = config["shaft_damping"].cast<double>();
    opt.powertrain.clutch_capacity = config["clutch_capacity"].cast<double>();
    opt.rack_gain = config["rack_gain"].cast<double>();
    opt.wheel_mass = config["wheel_mass"].cast<double>();
    opt.polar = config["polar"].cast<double>();
    opt.transverse = config["transverse"].cast<double>();
    opt.drag_area = config["drag_area"].cast<double>();
    opt.slope = config["slope"].cast<double>();
    opt.engine_rpm = config["rpm"].cast<double>();
    opt.brakes.bias = config["bias"].cast<double>();
    opt.brakes.max_total = config["max_brake"].cast<double>();
    bool const has_scale = config.contains("full_load_scale");
    bool const has_pressure = config.contains("pressure_time");
    bool const has_release = config.contains("release_time");
    if (has_scale || has_pressure || has_release)
    {
        if (!(has_scale && has_pressure && has_release))
        {
            throw std::invalid_argument("full_load_scale, pressure_time and release_time must be supplied together");
        }
        auto const read_double = [&](char const * key)
        {
            auto const value = config[key];
            if (pybind11::isinstance<pybind11::bool_>(value))
            {
                throw std::invalid_argument(std::string(key) + " must be numeric");
            }
            try
            {
                return value.cast<double>();
            }
            catch (pybind11::cast_error const &)
            {
                throw std::invalid_argument(std::string(key) + " must be numeric");
            }
        };
        opt.powertrain.full_load_scale = read_double("full_load_scale");
        opt.brakes.pressure_time = read_double("pressure_time");
        opt.brakes.release_time = read_double("release_time");
        if (opt.brakes.release_time == 0.0)
        {
            throw std::invalid_argument("release_time must be in [0.01, 0.5]");
        }
    }
    m_simulation = std::make_unique<multibody::track::Simulation>(base, spec, opt);
}

pybind11::dict Runner::read()
{
    multibody::track::Snapshot copy;
    {
        pybind11::gil_scoped_release const release;
        std::lock_guard guard(m_mutex);
        copy = m_simulation->snapshot();
    }
    return snapshot(copy);
}

SimpleArray<double> Runner::coordinates(bool include_twist)
{
    pybind11::gil_scoped_release const release;
    std::lock_guard guard(m_mutex);
    return m_simulation->coordinates(include_twist);
}

pybind11::dict Runner::step(double steer, double throttle, double brake, double clutch, int gear, pybind11::object const & capacity, int frames)
{
    if (frames <= 0 || frames > 100000)
    {
        throw std::invalid_argument("frames must be in [1,100000]");
    }
    multibody::track::Command command{steer, throttle, brake, clutch, gear};
    if (!capacity.is_none())
    {
        command.direct = true;
        try
        {
            command.capacity = capacity.cast<multibody::track::corners_type>();
        }
        catch (pybind11::cast_error const &)
        {
            throw std::invalid_argument("expected four numeric brake capacities in Nm");
        }
    }
    multibody::track::Snapshot copy;
    {
        pybind11::gil_scoped_release const release;
        std::lock_guard guard(m_mutex);
        for (int i = 0; i < frames; ++i)
        {
            m_simulation->advance(command);
        }
        copy = m_simulation->snapshot();
    }
    return snapshot(copy);
}

} /* end namespace */

void wrap_track(pybind11::module & mod)
{
    using namespace pybind11::literals;
    pybind11::class_<Runner> runner(mod, "Runner");
    runner.def(pybind11::init<multibody::DynamicsSystem const &, std::array<pybind11::dict, 4> const &, pybind11::dict const &>());
    runner.def("snapshot", &Runner::read)
        .def("coordinates", &Runner::coordinates, "include_twist"_a = false, "Copy body, tire, hydraulic, crank and rack coordinates. Optionally append input shaft twist.")
        .def("step", &Runner::step, "steer"_a = 0.0, "throttle"_a = 0.0, "brake"_a = 0.0, "clutch"_a = 0.0, "gear"_a = 0, "capacity"_a = pybind11::none(), "frames"_a = 1);
    mod.attr("PERIOD") = multibody::track::Simulation::period;
    mod.attr("CALIBRATED_DRIVE") = true;
    mod.def("contact", [](pybind11::dict const & spec, std::string const & road, triple_type const & center, triple_type const & velocity, triple_type const & angular, triple_type const & axis, std::array<double, 2> const & slip, double time)
            {
        multibody::track::WheelMotion w{vector(center), vector(velocity), vector(angular), vector(axis)};
        if (std::abs(multibody::norm(w.axis) - 1.0) > 1e-8 || !std::isfinite(time) ||
            !std::isfinite(slip[0]) || !std::isfinite(slip[1]))
        {
            throw std::invalid_argument("invalid wheel axis, slip or time");
        }
        auto const curve = spec["curve"].cast<multibody::MagicFormulaTire>();
        auto const tire = tread(spec);
        auto heat = tire.thermal.start();
        if (spec.contains("heat_state"))
        {
            auto const state = spec["heat_state"].cast<multibody::track::corners_type>();
            if (!tire.thermal.enabled || !(state[3] >= 0.0 && state[3] <= 1.0) ||
                !(state[0] > -273.15 && state[1] > -273.15 && state[2] > -273.15))
            {
                throw std::invalid_argument("invalid thermal probe state");
            }
            heat = {state[0], state[1], state[2], state[3]};
        }
        auto const c = multibody::track::evaluate_contact(tire, curve, multibody::track::Asphalt(road), w, {slip[0], slip[1]}, time, heat);
        auto result = contact(c);
        if (tire.thermal.enabled)
        {
            auto const rate = c.heat_rate(tire.thermal, multibody::norm(w.velocity));
            result["elastic_power"] = c.elastic_power;
            result["heat_rate"] = std::array{rate.tread, rate.carcass, rate.gas, rate.wear};
            result["grip_factor"] = c.grip_factor;
            result["tire_kpa"] = c.tire_kpa;
        }
        return result; });
    mod.def("surface", [](std::string const & name, double x, double y, double t)
            {
        if (!(std::isfinite(x) && std::isfinite(y) && std::isfinite(t)))
        {
            throw std::invalid_argument("non-finite surface coordinates or time");
        }
        auto const q = multibody::track::Asphalt(name).query(x, y, t);
        return std::array{q.height, q.dx, q.dy, q.dt, q.grip, static_cast<double>(q.material)}; });
    mod.def("drive", [](double rpm, double left, double right, double throttle, double clutch, int gear, bool lsd, pybind11::object const & twist)
            {
        multibody::track::Powertrain p;
        p.lsd = lsd;
        auto const angle = twist.is_none() ? std::nullopt : std::optional{twist.cast<double>()};
        return drive(p.evaluate(rpm * multibody::track::Powertrain::rpm_to_rad_s, left, right, throttle, clutch, gear, angle)); },
            "rpm"_a,
            "left"_a,
            "right"_a,
            "throttle"_a,
            "clutch"_a,
            "gear"_a,
            "lsd"_a,
            "twist"_a = pybind11::none());
}

} /* end namespace solvcon::python */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
