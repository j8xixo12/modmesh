/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/multibody/track/Powertrain.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace
{

using solvcon::multibody::track::DriveOutput;
using solvcon::multibody::track::Powertrain;

void require(bool condition, char const * message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected, char const * message, double tolerance = 1.0e-10)
{
    require(std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected)), message);
}

double angular_speed(double rpm)
{
    return rpm * Powertrain::rpm_to_rad_s;
}

void check_engine()
{
    const Powertrain model;
    constexpr std::array rpm{1000, 1500, 2000, 3000, 4000, 5000, 6000, 6500, 7000};
    constexpr std::array torque{146.0, 177.0, 186.0, 195.0, 204.958985, 204.0, 197.0, 193.0, 184.61760131036115};
    for (std::size_t i = 0; i < rpm.size(); ++i)
    {
        const auto out = model.evaluate(angular_speed(rpm[i]), 0, 0, 1, 1, 0);
        near(out.engine_torque, torque[i], "full load torque anchor");
        near(out.engine_rate, torque[i] / model.engine_inertia, "neutral crank acceleration");
        require(out.left_torque == 0 && out.right_torque == 0 && out.clutch_torque == 0 && out.shaft_speed == 0 && out.clutch_loss == 0 && out.gearbox_loss == 0 && out.lsd_loss == 0,
                "neutral at rest disconnects the crank and wheels");
    }
    near(model.evaluate(angular_speed(2500), 0, 0, 1, 1, 0).engine_torque, 190.5, "map interpolation");
    require(model.evaluate(angular_speed(650), 0, 0, 0, 1, 0).engine_rate > 0, "idle recovery");
    near(model.evaluate(angular_speed(850), 0, 0, 0, 1, 0).engine_rate, 0, "idle equilibrium");
    require(model.evaluate(angular_speed(3000), 0, 0, 0, 1, 0).engine_rate < 0, "engine braking");
    const auto taper = model.evaluate(angular_speed(7400), 0, 0, 1, 1, 0);
    require(taper.engine_torque > 0 && taper.engine_torque < torque.back(), "limiter taper");
    const auto cutoff = model.evaluate(angular_speed(7500), 0, 0, 1, 1, 0);
    near(cutoff.engine_torque, model.evaluate(angular_speed(7500), 0, 0, 0, 1, 0).engine_torque, "fuel cut");
}

void check_peak_power()
{
    const Powertrain model;
    constexpr double PUBLISHED_POWER = 184.0 * 735.49875;
    constexpr int PUBLISHED_PEAK_RPM = 7000;
    double peak_power = 0.0;
    int peak_rpm = 0;
    for (int rpm = 0; rpm <= 8000; ++rpm)
    {
        const double engine = rpm * (2.0 * std::numbers::pi / 60.0);
        const double power = model.evaluate(engine, 0, 0, 1, 1, 0).engine_torque * engine;
        require(power <= PUBLISHED_POWER + 1.0e-8, "full load power does not exceed 184 PS");
        if (power > peak_power)
        {
            peak_power = power;
            peak_rpm = rpm;
        }
    }
    near(peak_power, PUBLISHED_POWER, "full load peak is 184 PS");
    require(peak_rpm == PUBLISHED_PEAK_RPM, "full load power peaks at 7000 rpm");
}

void check_gears_and_clutch()
{
    Powertrain model;
    model.drive_efficiency = 0.8;
    model.coast_efficiency = 0.7;
    constexpr std::array ratios{5.087, 2.991, 2.035, 1.594, 1.286, 1.000};
    for (int gear : {-1, 1, 2, 3, 4, 5, 6})
    {
        const double ratio = 2.866 * (gear < 0 ? -4.696 : ratios[gear - 1]);
        const double wheel = gear < 0 ? -30.0 : 30.0;
        const double shaft = ratio * wheel;
        const auto synced = model.evaluate(shaft, wheel, wheel, 0, 1, gear);
        near(synced.shaft_speed, shaft, "gear and final drive speed");
        near(synced.clutch_torque, 0, "clutch at exact synchronization");
        const auto driving = model.evaluate(shaft + 1, wheel, wheel, 1, 1, gear);
        near(driving.clutch_torque, model.clutch_stiffness, "clutch torque near sync");
        near(driving.left_torque, 0.5 * ratio * driving.clutch_torque * 0.8, "driving torque per wheel");
        near(driving.right_torque, driving.left_torque, "equal wheel speeds receive equal torque");
        near(driving.gearbox_loss, 0.2 * driving.clutch_torque * shaft, "drive loss");
        const auto coasting = model.evaluate(shaft - 1, wheel, wheel, 0, 1, gear);
        near(coasting.right_torque, 0.5 * ratio * coasting.clutch_torque / 0.7, "backdriven axle torque");
        near(coasting.gearbox_loss, -coasting.clutch_torque * shaft * (1.0 / 0.7 - 1.0), "coast loss");
    }

    const double engine = angular_speed(2000);
    const auto launch = model.evaluate(engine, 0, 0, 1, 0.25, 1);
    near(launch.clutch_torque, 0.25 * model.clutch_capacity, "partial clutch launch cap");
    near(launch.clutch_loss, launch.clutch_torque * engine, "slipping clutch power at standstill");
    const auto open = model.evaluate(engine, 25, 25, 0, 0, 2);
    require(open.clutch_torque == 0 && open.left_torque == 0 && open.right_torque == 0 && open.clutch_loss == 0 && open.gearbox_loss == 0 && open.shaft_speed > 0, "clutch open on shift");
    const auto shifted = model.evaluate(engine, 25, 25, 1, 1, 3);
    require(shifted.shaft_speed < open.shaft_speed && shifted.left_torque > 0, "power reapplied in next gear");

    const auto backward = model.evaluate(engine, -1.0e-8, -1.0e-8, 1, 0.25, 1);
    const auto forward = model.evaluate(engine, 1.0e-8, 1.0e-8, 1, 0.25, 1);
    near(backward.left_torque, forward.left_torque, "gearbox torque continuous across standstill", 1.0e-7);
}

void check_differential()
{
    Powertrain open;
    open.lsd = false;
    const Powertrain limited;
    near(Powertrain::lsd_cap(200, true), 35.53, "drive friction cap");
    near(Powertrain::lsd_cap(-200, false), 48.99, "coast friction cap");
    near(Powertrain::lsd_cap(0, false), 9.6, "preload cap");

    for (int gear : {-1, 1})
    {
        const double left = gear < 0 ? -40.0 : 40.0;
        const double right = gear < 0 ? -20.0 : 20.0;
        const double shaft = open.evaluate(0, left, right, 0, 0, gear).shaft_speed;
        for (bool drive : {false, true})
        {
            const double engine = shaft + (drive ? 5 : -5);
            const auto unlocked = open.evaluate(engine, left, right, 0.5, 1, gear);
            const auto out = limited.evaluate(engine, left, right, 0.5, 1, gear);
            const double axle = unlocked.left_torque + unlocked.right_torque;
            const double cap = Powertrain::lsd_cap(axle, drive);
            near(out.lsd_torque, std::copysign(cap, left - right), "drive/coast cap in forward and reverse");
            near(out.left_torque + out.right_torque, axle, "LSD conserves axle torque");
            near(out.lsd_loss, cap * std::abs(left - right), "LSD dissipation");
            require(unlocked.lsd_torque == 0 && unlocked.lsd_loss == 0, "open differential switch");
            const auto swapped = limited.evaluate(engine, right, left, 0.5, 1, gear);
            near(out.left_torque, swapped.right_torque, "left-right symmetry");
            near(out.lsd_loss, swapped.lsd_loss, "loss symmetry");
        }
    }

    const auto neutral = limited.evaluate(100, 10, 0, 0, 1, 0);
    near(neutral.lsd_torque, 9.6, "neutral retains differential preload");
    near(neutral.left_torque + neutral.right_torque, 0, "no input torque in neutral");
    const auto small_slip = limited.evaluate(100, 10.01, 10, 0, 1, 0);
    near(small_slip.lsd_torque, limited.lsd_stiffness * 0.01, "finite stiffness near LSD lock");
    const auto low_speed = limited.evaluate(100, 20.2, -20, 1, 0.2, 1);
    near(low_speed.lsd_torque, Powertrain::lsd_cap(low_speed.left_torque + low_speed.right_torque, true), "exact drive cap near stationary carrier");
}

void check_power_balance()
{
    Powertrain model;
    for (bool lsd : {false, true})
    {
        model.lsd = lsd;
        for (int gear = -1; gear <= 6; ++gear)
        {
            for (double engine : {-50.0, 0.0, 90.0, 400.0, 800.0})
            {
                for (double left : {-80.0, -0.2, 0.0, 0.2, 80.0})
                {
                    for (double right : {-80.0, -0.1, 0.0, 0.1, 80.0})
                    {
                        for (double clutch : {0.0, 0.25, 1.0})
                        {
                            const auto out = model.evaluate(engine, left, right, 0.6, clutch, gear);
                            require(out.clutch_loss >= 0 && out.gearbox_loss >= 0 && out.lsd_loss >= 0,
                                    "all modeled friction dissipates power");
                            const double crank = out.engine_torque * engine;
                            const double inertia = model.engine_inertia * out.engine_rate * engine;
                            const double wheels = out.left_torque * left + out.right_torque * right;
                            const double losses = out.clutch_loss + out.gearbox_loss + out.lsd_loss;
                            near(inertia + wheels + losses, crank, "crank-to-wheel power balance", 1.0e-9);
                        }
                    }
                }
            }
        }
    }
}

template <typename Evaluate>
void invalid(Evaluate evaluate)
{
    try
    {
        evaluate();
    }
    catch (std::invalid_argument const &)
    {
        return;
    }
    throw std::runtime_error("invalid powertrain input accepted");
}

void check_validation()
{
    Powertrain model;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    invalid([&]
            { model.evaluate(nan, 0, 0, 0, 0, 1); });
    invalid([&]
            { model.evaluate(0, inf, 0, 0, 0, 1); });
    invalid([&]
            { model.evaluate(0, 0, nan, 0, 0, 1); });
    invalid([&]
            { model.evaluate(0, 0, 0, -0.1, 0, 1); });
    invalid([&]
            { model.evaluate(0, 0, 0, 0, 1.1, 1); });
    invalid([&]
            { model.evaluate(0, 0, 0, 0, nan, 1); });
    invalid([&]
            { model.evaluate(0, 0, 0, 0, 0, -2); });
    invalid([&]
            { model.evaluate(0, 0, 0, 0, 0, 7); });
    model.engine_inertia = 0;
    invalid([&]
            { model.evaluate(0, 0, 0, 0, 0, 1); });
    model = Powertrain{};
    model.coast_efficiency = 1.1;
    invalid([&]
            { model.evaluate(0, 0, 0, 0, 0, 1); });
    model = Powertrain{};
    model.clutch_capacity = -1;
    invalid([&]
            { model.evaluate(0, 0, 0, 0, 0, 1); });
}

struct Speeds
{
    double engine;
    double left;
    double right;

    Speeds advance(Speeds rate, double step) const
    {
        return {engine + step * rate.engine, left + step * rate.left, right + step * rate.right};
    }
}; /* end struct Speeds */

Speeds launch(double step)
{
    const Powertrain model;
    const auto rate = [&](Speeds speed, double time) -> Speeds
    {
        const double clutch = std::min(time / 0.25, 1.0);
        const DriveOutput out = model.evaluate(speed.engine, speed.left, speed.right, 0.65, clutch, 1);
        return {out.engine_rate, (out.left_torque - 0.8 * speed.left) / 1.0, (out.right_torque - 1.2 * speed.right) / 1.2};
    };
    Speeds speed{angular_speed(2100), 0, 0};
    const int steps = static_cast<int>(std::lround(0.6 / step));
    for (int i = 0; i < steps; ++i)
    {
        const double time = i * step;
        const auto k1 = rate(speed, time);
        const auto k2 = rate(speed.advance(k1, step / 2), time + step / 2);
        const auto k3 = rate(speed.advance(k2, step / 2), time + step / 2);
        const auto k4 = rate(speed.advance(k3, step), time + step);
        speed = speed.advance(k1, step / 6).advance(k2, step / 3).advance(k3, step / 3).advance(k4, step / 6);
        require(std::isfinite(speed.engine) && speed.engine > 0 && speed.engine < angular_speed(7500) && std::isfinite(speed.left) && std::isfinite(speed.right), "finite RK4 launch trajectory");
    }
    const auto out = model.evaluate(speed.engine, speed.left, speed.right, 0.65, 1, 1);
    require(speed.left > 15 && speed.right > 15 && out.clutch_torque > 0 && std::abs(speed.engine - out.shaft_speed) < 25, "launch approaches clutch lock");
    return speed;
}

} /* end namespace */

int main()
{
    check_peak_power();
    check_engine();
    check_gears_and_clutch();
    check_differential();
    check_power_balance();
    check_validation();
    const auto fine = launch(0.000125);
    const auto coarse = launch(0.0015);
    near(coarse.engine, fine.engine, "launch engine speed converges", 1.0e-4);
    near(coarse.left, fine.left, "launch left speed converges", 1.0e-4);
    near(coarse.right, fine.right, "launch right speed converges", 1.0e-4);
    std::cout << "Powertrain checks passed (including 6000 power balances and RK4 launch at both step limits).\n";
}

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
