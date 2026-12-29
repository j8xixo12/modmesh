/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/multibody/track/Thermal.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

using solvcon::multibody::track::HeatState;
using solvcon::multibody::track::Thermal;

TEST(TrackThermal, DisabledAndValidation)
{
    Thermal model;
    HeatState const initial = model.start();
    EXPECT_DOUBLE_EQ(initial.tread, 25.0);
    EXPECT_DOUBLE_EQ(initial.wear, 0.0);
    EXPECT_DOUBLE_EQ(model.grip(initial), 1.0);
    EXPECT_DOUBLE_EQ(model.pressure(initial), 200.0);
    HeatState const derivative = model.rate(initial, -1000.0, -100.0, 20.0, 3000.0);
    EXPECT_DOUBLE_EQ(derivative.tread, 0.0);
    EXPECT_DOUBLE_EQ(derivative.carcass, 0.0);
    EXPECT_DOUBLE_EQ(derivative.gas, 0.0);
    EXPECT_DOUBLE_EQ(derivative.wear, 0.0);
    model.initial = -20.0;
    model.ambient = 120.0;
    model.road = -20.0;
    model.cold_kpa = 350.0;
    EXPECT_NO_THROW(model.validate());
    model.initial = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(model.validate(), std::invalid_argument);
}

TEST(TrackThermal, PressureAndGrip)
{
    Thermal model;
    model.enabled = true;
    HeatState state = model.start();
    EXPECT_NEAR(model.pressure(state), model.cold_kpa, 1e-12);
    double const cold_grip = model.grip(state);
    state.tread = 80.0;
    double const optimal_grip = model.grip(state);
    EXPECT_GT(optimal_grip, cold_grip);
    state.tread = 120.0;
    EXPECT_LT(model.grip(state), optimal_grip);
    state.tread = 80.0;
    state.gas = 70.0;
    EXPECT_GT(model.pressure(state), model.cold_kpa);
    EXPECT_LT(model.grip(state), optimal_grip);
    state.gas = 25.0;
    state.wear = 1.0;
    EXPECT_LT(model.grip(state), optimal_grip);
}

TEST(TrackThermal, EnergyAndCooling)
{
    using namespace solvcon::multibody::track::detail;
    Thermal model;
    model.enabled = true;
    HeatState const state{80.0, 60.0, 40.0, 0.0};
    model.ambient = state.tread;
    HeatState const exchange = model.rate(state, 0.0, 0.0, 0.0, 0.0);
    double const air_to_carcass = carcass_air * (model.ambient - state.carcass);
    EXPECT_NEAR(exchange.tread * tread_capacity + exchange.carcass * carcass_capacity +
                    exchange.gas * gas_capacity,
                air_to_carcass,
                1e-10);
    HeatState const heated = model.rate(state, -1000.0, -500.0, 0.0, 0.0);
    EXPECT_NEAR((heated.tread - exchange.tread) * tread_capacity +
                    (heated.carcass - exchange.carcass) * carcass_capacity,
                1500.0,
                1e-10);
    HeatState const positive = model.rate(state, 1000.0, 500.0, 0.0, 0.0);
    EXPECT_DOUBLE_EQ(positive.tread, exchange.tread);
    EXPECT_DOUBLE_EQ(positive.carcass, exchange.carcass);
    EXPECT_DOUBLE_EQ(positive.wear, 0.0);
    model.ambient = 25.0;
    model.road = 25.0;
    HeatState const slow = model.rate(state, 0.0, 0.0, 0.0, 0.0);
    HeatState const fast = model.rate(state, 0.0, 0.0, 30.0, 0.0);
    EXPECT_LT(fast.tread, slow.tread);
    EXPECT_LT(fast.carcass, slow.carcass);
    EXPECT_LT(model.rate(state, 0.0, 0.0, 0.0, 3000.0).tread, slow.tread);
}

TEST(TrackThermal, CoupledProgression)
{
    Thermal model;
    model.enabled = true;
    model.road = model.ambient;
    HeatState state = model.start();
    for (int step = 0; step < 10000; ++step)
    {
        HeatState const derivative = model.rate(state, -2000.0, -200.0, 15.0, 3000.0);
        state.tread += 0.1 * derivative.tread;
        state.carcass += 0.1 * derivative.carcass;
        state.gas += 0.1 * derivative.gas;
        state.wear += 0.1 * derivative.wear;
    }
    EXPECT_TRUE(std::isfinite(state.tread));
    EXPECT_TRUE(std::isfinite(state.carcass));
    EXPECT_TRUE(std::isfinite(state.gas));
    EXPECT_GT(state.tread, 25.0);
    EXPECT_GT(state.carcass, 25.0);
    EXPECT_GT(model.pressure(state), model.cold_kpa);
    EXPECT_GT(state.wear, 0.0);
    EXPECT_LE(state.wear, 1.0);
    state.wear = 1.0;
    EXPECT_DOUBLE_EQ(model.rate(state, -1000.0, 0.0, 0.0, 0.0).wear, 0.0);
}

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
