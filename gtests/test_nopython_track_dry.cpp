/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/multibody/track/DryCompound.hpp>

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#include <gtest/gtest.h>

namespace
{

using solvcon::multibody::MagicFormulaTire;
using solvcon::multibody::track::DryCompound;

MagicFormulaTire test_tire()
{
    // C=4/3 gives tan(pi/(2*C))=1+sqrt(2). The brush limits are 0.1 and 0.2.
    double const tangent = 1.0 + std::numbers::sqrt2;
    return MagicFormulaTire(1000.0, {1.1, 0.5, 9.0 * tangent, 4.0 / 3.0, 0.0}, {1.2, 1.0, 5.0 * tangent, 4.0 / 3.0, 0.0});
}

TEST(TrackDry, MatchedPurePeaksAndFalloff)
{
    auto const tire = test_tire();
    DryCompound dry;
    EXPECT_NO_THROW(dry.validate());

    auto const drive = dry.force(tire, 1000.0, 0.1, 0.0, 0.0, 0.0, 1.0, 70.0, 0.0, 0.0);
    EXPECT_NEAR(drive.fx, 1100.0, 1e-9);
    EXPECT_DOUBLE_EQ(drive.fy, 0.0);

    dry.brake_gain = 1.2;
    auto const brake = dry.force(tire, 1000.0, -0.1, 0.0, 0.0, 0.0, 1.0, 70.0, 0.0, 0.0);
    EXPECT_NEAR(brake.fx, -1320.0, 1e-9);
    EXPECT_DOUBLE_EQ(brake.fy, 0.0);

    auto const turn = dry.force(tire, 1000.0, 0.0, -std::atan(0.2), 0.0, 0.0, 1.0, 70.0, 0.0, 0.0);
    EXPECT_DOUBLE_EQ(turn.fx, 0.0);
    EXPECT_NEAR(turn.fy, -1200.0, 1e-9);

    // At a slip of 0.225 the postpeak factor is halfway to the 0.8 plateau.
    EXPECT_NEAR(dry.force(tire, 4000.0, 0.225, 0.0, 0.0, 0.0, 1.0, 70.0, 0.0, 0.0).fx, 1980.0, 1e-9);
    EXPECT_NEAR(dry.force(tire, 1000.0, 0.05, 0.0, 0.0, 0.0, 1.0, 70.0, 0.0, 0.0).fx, 962.5, 1e-9);
}

TEST(TrackDry, CurvedPeakAndMonotoneFallback)
{
    // At B*sigma=2 and E=1/2 the inner argument is (2+atan(2))/2.
    double const shape = std::numbers::pi / (2.0 * std::atan((2.0 + std::atan(2.0)) / 2.0));
    MagicFormulaTire const tire(1000.0, {1.0, 1.0, 18.0, shape, 0.5}, {1.0, 1.0, 10.0, 1.0, 0.0});
    DryCompound const dry;
    EXPECT_NEAR(dry.force(tire, 1000.0, 0.05, 0.0, 0.0, 0.0, 1.0, 70.0, 0.0, 0.0).fx, 875.0, 1e-9);
    auto const monotone = dry.force(tire, 1000.0, 0.0, std::atan(0.15), 0.0, 0.0, 1.0, 70.0, 0.0, 0.0);
    EXPECT_NEAR(monotone.fy, 875.0, 1e-9);
}

TEST(TrackDry, CombinedNormAndAlternateProjection)
{
    auto const tire = test_tire();
    DryCompound dry;
    auto const mixed = dry.force(tire, 1000.0, -0.06, std::atan(0.08), 0.0, 0.0, 1.0, 70.0, 0.0, 0.0);
    EXPECT_NEAR(mixed.fx, -660.0, 1e-9);
    EXPECT_NEAR(mixed.fy, 840.0, 1e-9);

    dry.alternate = true;
    auto const alternate = dry.force(tire, 1000.0, -0.06, std::atan(0.08), 0.0, 0.0, 1.0, 70.0, 0.0, 0.0);
    EXPECT_NEAR(alternate.fx, -638.88, 1e-9);
    EXPECT_NEAR(alternate.fy, 1911.0 / std::sqrt(13.0), 1e-9);

    dry.alternate = false;
    dry.norm_power = 1.0;
    auto const diamond = dry.force(tire, 1000.0, 0.05, std::atan(0.05), 0.0, 0.0, 1.0, 70.0, 0.0, 0.0);
    EXPECT_NEAR(diamond.fx, 550.0, 1e-9);
    EXPECT_NEAR(diamond.fy, 525.0, 1e-9);
}

TEST(TrackDry, IndependentStateCorrections)
{
    auto const tire = test_tire();
    DryCompound dry;
    double const half_lateral = std::atan(0.1);
    double const full_lateral = std::atan(0.2);
    double const temperature = 70.0 - 280.0 * std::log(1.25);

    auto const cold = dry.force(tire, 1000.0, 0.0, half_lateral, 0.0, 0.0, 1.0, temperature, 0.0, 0.0);
    auto const pressurized = dry.force(tire, 1000.0, 0.0, half_lateral, 0.0, 0.0, 1.0, 70.0, 100.0, 0.0);
    auto const worn = dry.force(tire, 1000.0, 0.0, half_lateral, 0.0, 0.0, 1.0, 70.0, 0.0, 1.0);
    auto const cambered = dry.force(tire, 1000.0, 0.0, full_lateral, 0.5, 0.0, 1.0, 70.0, 0.0, 0.0);
    EXPECT_NEAR(cold.fy, 1136.71875, 1e-9);
    EXPECT_NEAR(pressurized.fy, 1123.2, 1e-9);
    EXPECT_NEAR(worn.fy, 1200.0 * 19.0 / 27.0, 1e-9);
    EXPECT_NEAR(cambered.fy, 1200.0 / 1.025, 1e-9);

    // At 50 m/s and 0.1 longitudinal slip, z is unity at 70 C.
    double const log_term = std::log1p(1.0 / std::numbers::e);
    double const speed_peak = 990.0 + 110.0 * std::exp(-0.1225 * log_term * log_term);
    EXPECT_NEAR(dry.force(tire, 1000.0, 0.1, 0.0, 0.0, -50.0, 1.0, 70.0, 0.0, 0.0).fx, speed_peak, 1e-9);
    EXPECT_NEAR(dry.force(tire, 1000.0, 0.0625, 0.0, 0.0, 0.0, 0.5, 70.0, 0.0, 0.0).fx, 550.0, 1e-9);

    dry.factors.longitudinal_load_gain = 0.5;
    auto const higher_load = dry.force(tire, 2000.0, 0.075, 0.0, 0.0, 0.0, 1.0, 70.0, 0.0, 0.0);
    EXPECT_NEAR(higher_load.fx, 962.5 * std::numbers::sqrt2, 1e-9);
}

TEST(TrackDry, ZeroAndExtremeInputs)
{
    auto const tire = test_tire();
    DryCompound dry;
    double const nan = std::numeric_limits<double>::quiet_NaN();
    double const inf = std::numeric_limits<double>::infinity();
    double const huge = std::numeric_limits<double>::max();

    auto const airborne = dry.force(tire, 0.0, 1.0, 0.1, 0.5, 10.0, 1.0, 70.0, 0.0, 0.0);
    EXPECT_DOUBLE_EQ(airborne.fx, 0.0);
    EXPECT_DOUBLE_EQ(airborne.fy, 0.0);
    auto const camber_only = dry.force(tire, 1000.0, 0.0, 0.0, 0.5, 10.0, 1.0, 70.0, 0.0, 0.0);
    EXPECT_DOUBLE_EQ(camber_only.fx, 0.0);
    EXPECT_DOUBLE_EQ(camber_only.fy, 0.0);
    EXPECT_DOUBLE_EQ(dry.force(tire, 1000.0, nan, 0.1, 0.0, 0.0, 1.0, 70.0, 0.0, 0.0).fy, 0.0);
    EXPECT_DOUBLE_EQ(dry.force(tire, inf, 1.0, 0.0, 0.0, 0.0, 1.0, 70.0, 0.0, 0.0).fx, 0.0);

    dry.norm_power = huge;
    dry.alternate = true;
    auto const extreme = dry.force(tire, 1000.0, -huge, huge, huge, huge, huge, -huge, -huge, huge);
    EXPECT_TRUE(std::isfinite(extreme.fx));
    EXPECT_TRUE(std::isfinite(extreme.fy));
    EXPECT_LT(extreme.fx, 0.0);
    EXPECT_GT(extreme.fy, 0.0);

    dry.norm_power = 0.5;
    EXPECT_THROW(dry.validate(), std::invalid_argument);
    dry.norm_power = 2.0;
    dry.factors.pressure_gain = nan;
    EXPECT_THROW(dry.validate(), std::invalid_argument);
}

} /* end namespace */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
