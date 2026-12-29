#include <solvcon/multibody/track/Asphalt.hpp>

#include <array>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <string>

using solvcon::multibody::track::Asphalt;

int main()
{
    std::array<std::string, 10> const names{
        "flat", "bump", "kerb", "rumble", "split", "hill", "bank", "crest", "lift", "circuit"};
    bool rejected = false;
    try
    {
        Asphalt const invalid("unknown");
    }
    catch (std::invalid_argument const &)
    {
        rejected = true;
    }
    assert(rejected);

    constexpr double h = 1e-5;
    for (auto const & name : names)
    {
        Asphalt const road(name);
        for (double x : {-100.0, 0.0, 5.5, 8.2, 9.1, 12.3, 25.2, 30.2, 45.0, 79.999, 80.001, 100.0})
        {
            for (double y : {-100.0, -1.0, 0.73, 1.02, 32.0, 63.3, 100.0})
            {
                for (double t : {-0.3, 0.0, 0.7})
                {
                    auto const s = road.query(x, y, t);
                    assert(std::isfinite(s.height) && std::isfinite(s.dx) && std::isfinite(s.dy));
                    assert(std::isfinite(s.dt) && std::isfinite(s.grip));
                    assert(std::abs(s.height) <= 1.21 && s.grip > 0.0);
                    double const dx = (road.query(x + h, y, t).height - road.query(x - h, y, t).height) / (2 * h);
                    double const dy = (road.query(x, y + h, t).height - road.query(x, y - h, t).height) / (2 * h);
                    double const dt = (road.query(x, y, t + h).height - road.query(x, y, t - h).height) / (2 * h);
                    assert(std::abs(s.dx - dx) < 2e-6);
                    assert(std::abs(s.dy - dy) < 2e-6);
                    assert(std::abs(s.dt - dt) < 2e-6);
                }
            }
        }
    }

    assert(Asphalt("bump").query(9.0, 0.0, 0.0).height == 0.012);
    assert(Asphalt("kerb").query(11.0, 0.745, 0.0).height > 0.01);
    assert(Asphalt("kerb").query(11.0, -0.745, 0.0).height == 0.0);
    assert(Asphalt("split").query(0.0, 1.0, 0.0).grip == 0.45);
    assert(Asphalt("split").query(0.0, -1.0, 0.0).grip == 1.0);
    assert(Asphalt("lift").query(0.0, 0.0, 0.0).height == 0.0);
    assert(Asphalt("lift").query(0.0, 0.0, 0.0).dt == 0.0);
    Asphalt const circuit("circuit");
    for (double x : {0.0, 80.0})
    {
        for (double y : {0.0, 0.745, 64.0})
        {
            auto const left = circuit.query(x - h, y, 0.0);
            auto const right = circuit.query(x + h, y, 0.0);
            assert(std::abs(left.height - right.height) < 1e-6);
            assert(std::abs(left.dx - right.dx) < 1e-6);
            assert(std::abs(left.dy - right.dy) < 1e-6);
        }
    }
}

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
