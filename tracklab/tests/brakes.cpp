#include <solvcon/multibody/track/Brakes.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>

using solvcon::multibody::track::Brakes;
using solvcon::multibody::track::BrakeState;
using Values = std::array<double, 4>;

static Values step(Brakes const & brakes, BrakeState const & state, Values p, double pedal, double dt)
{
    auto const k1 = brakes.rate(state, p, pedal);
    Values q{};
    for (size_t i = 0; i < 4; ++i) { q[i] = p[i] + dt * k1[i] / 2; }
    auto const k2 = brakes.rate(state, q, pedal);
    for (size_t i = 0; i < 4; ++i) { q[i] = p[i] + dt * k2[i] / 2; }
    auto const k3 = brakes.rate(state, q, pedal);
    for (size_t i = 0; i < 4; ++i) { q[i] = p[i] + dt * k3[i]; }
    auto const k4 = brakes.rate(state, q, pedal);
    for (size_t i = 0; i < 4; ++i)
    {
        p[i] = std::max(0.0, p[i] + dt * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6);
    }
    return p;
}

int main()
{
    Brakes brakes;
    BrakeState state;
    Values p{};
    state = brakes.sample(state, {30, 30, 30, 30}, 0.006, true);
    assert(state.reference == 30 && state.mode[0] == 1);
    state = brakes.sample(state, {0, 30, 24, 30}, 0.006, true);
    assert(state.mode[0] == -1 && state.mode[1] == 1);
    assert(state.slip[0] == 1 && state.slip[2] >= 0.20);
    state = brakes.sample(state, {-25.5, -30, -30, -30}, 0.006, true);
    assert(state.mode[0] == 0 && state.mode[1] == 1);
    state = brakes.sample(state, {-30, -30, -30, -30}, 0.006, true);
    assert(state.mode[0] == 1 && state.slip[0] == 0);
    state = brakes.sample(state, {0, 30, 30, 30}, 0.006, false);
    assert(state.mode[0] == 1);
    state = BrakeState{};
    state = brakes.sample(state, {1, 0, 1, 1}, 0.006, true);
    assert(state.mode[1] == 1);
    assert(brakes.rate(state, p, -1)[0] == 0);
    assert(brakes.torque({-1, 0, 0, 0})[0] == 0);
    assert(brakes.sample(state, {-10, -10, -10, -10}, -1, true).reference == 10);

    state = brakes.sample(BrakeState{}, {30, 30, 30, 30}, 0.006, false);
    p = step(brakes, state, p, 1, 0.0015);
    assert(p[0] > 0 && p[0] < 1000000);
    for (int i = 0; i < 1000; ++i) { p = step(brakes, state, p, 1, 0.0015); }
    auto const torques = brakes.torque(p);
    double const front = torques[0] + torques[1];
    double const total = front + torques[2] + torques[3];
    assert(std::abs(total - 5000) < 0.01);
    assert(std::abs(front / total - 0.70) < 1e-6);
    assert(std::abs(brakes.rate(state, p, 2)[0]) < 1);

    state = brakes.sample(state, {0, 30, 30, 30}, 0.006, true);
    auto const r = brakes.rate(state, p, 1);
    assert(r[0] == -brakes.dump_rate && std::abs(r[1]) < 1);
    double const before = p[0];
    p = step(brakes, state, p, 1, 0.0015);
    assert(p[0] < before && p[1] > p[0]);
    assert(brakes.rate(state, p, 0)[0] < 0);
    for (int i = 0; i < 1000; ++i) { p = step(brakes, state, p, 0, 0.0015); }
    assert(p[0] < 1 && p[1] < 1);

    state = brakes.sample(BrakeState{}, {30, 30, 30, 30}, 0.006, true);
    for (int i = 0; i < 500; ++i)
    {
        double const speed = std::max(0.0, 30.0 - i * 0.06);
        state = brakes.sample(state, {speed, speed, speed, speed}, 0.006, true);
        assert(state.reference >= speed && state.reference <= speed + 1e-9);
        assert(state.mode[0] == 1);
    }
}

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
