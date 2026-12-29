/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/multibody/Math.hpp>
#include <solvcon/multibody/linear.hpp>
#include <solvcon/multibody/track/Schur.hpp>
#include <solvcon/multibody/track/Simulation.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

namespace solvcon::multibody::track
{

namespace
{

constexpr Vector3 forward(1.0, 0.0, 0.0);
constexpr double lock_speed = 1e-6; // Relative rad/s at the trial stage.
constexpr double stop_step = 0.000125;
constexpr double reversal_step = 1e-6;
constexpr double edge_step = 1e-7;
constexpr double max_decay_step = 0.75;
constexpr double max_damping_step = 2.25; // Margin below the RK4 real-axis limit of 2.785.

Quaternion quaternion(double const * p)
{
    return {p[0], p[1], p[2], p[3]};
}

Vector3 vector3(double const * x)
{
    return {x[0], x[1], x[2]};
}

Quaternion attitude(double const * row)
{
    auto const p = quaternion(row + 6);
    double const length = norm(p);
    if (!(length > 0.5 && length < 1.5))
    {
        throw std::runtime_error("invalid trial quaternion");
    }
    return p / length;
}

Quaternion rotation_rate(Quaternion const & p, double const * row)
{
    return 0.5 * transpose_mul(build_E(p), vector3(row + 10));
}

void add_force(SimpleArray<double> & rhs, size_t i, Vector3 const & f)
{
    for (size_t c = 0; c < 3; ++c)
    {
        rhs[7 * i + c] += f[c];
    }
}

double backward_error(SimpleArray<double> const & a, SimpleArray<double> const & x, SimpleArray<double> const & b)
{
    double numerator = 0.0, scale = 0.0;
    for (ssize_t i = 0; i < nrow(a); ++i)
    {
        double residual = -b[i], row = 0.0;
        auto const * entries = a.vptr(i, 0);
        for (ssize_t j = 0; j < ncol(a); ++j)
        {
            row += std::abs(entries[j]);
            residual += entries[j] * x[j];
        }
        numerator = std::max(numerator, std::abs(residual));
        scale = std::max(scale, row);
    }
    return numerator / std::max(1e-30, scale * norm_inf(x) + norm_inf(b));
}

Vector3 spin_momentum(Body const & body)
{
    Quaternion p;
    for (size_t r = 0; r < 4; ++r)
    {
        for (size_t c = 0; c < 4; ++c)
        {
            p[r] += body.rotational_mass()(r, c) * body.p_dot()[c];
        }
    }
    return 0.5 * (build_E(body.quaternion()) * p);
}

} /* end namespace */

void Command::validate() const
{
    if (!(std::abs(steer) <= 10.0 && throttle >= 0.0 && throttle <= 1.0 && brake >= 0.0 && brake <= 1.0 &&
          clutch >= 0.0 && clutch <= 1.0 && gear >= -1 && gear <= 6))
    {
        throw std::invalid_argument("invalid steering angle, pedals or gear");
    }
    for (double value : capacity)
    {
        if (!(value >= 0.0 && value <= 10000.0))
        {
            throw std::invalid_argument("brake override outside [0,10000] Nm");
        }
    }
}

Simulation::Simulation(DynamicsSystem const & base, std::array<WheelSpec, 4> wheels, Options const & options)
    : m_system(period)
    , m_wheels(std::move(wheels))
    , m_settings(options)
    , m_road(options.surface)
    , m_gravity(-9.81 * std::sin(options.slope), 0.0, -9.81 * std::cos(options.slope))
{
    if (base.nbody() != 12 || base.state().size() != base.nbody() * DynamicsSystem::STATE_WIDTH ||
        options.substeps < 1 || options.substeps > 60 ||
        !(options.engine_rpm >= 0 && options.engine_rpm <= 8000 && std::abs(options.slope) < 0.5 &&
          options.wheel_mass > 0 && options.wheel_mass < 100 && options.polar > 0 && options.polar < 10 &&
          options.transverse > 0 && options.transverse < 10 && options.polar <= 2 * options.transverse &&
          std::abs(options.rack_gain) > 1e-6 && std::abs(options.rack_gain) < 0.1 &&
          options.drag_area >= 0 && options.drag_area < 10 && options.brakes.bias >= 0 && options.brakes.bias <= 1 &&
          options.brakes.max_total >= 0 && options.brakes.max_total <= 15000))
    {
        throw std::invalid_argument("invalid track car configuration or uninitialized 12-body chassis");
    }
    auto const & brakes = options.brakes;
    if (!(brakes.pressure_time >= 0.01 && brakes.pressure_time <= 0.5))
    {
        throw std::invalid_argument("pressure_time must be in [0.01, 0.5]");
    }
    if (brakes.release_time != 0.0 && !(brakes.release_time >= 0.01 && brakes.release_time <= 0.5))
    {
        throw std::invalid_argument("release_time must be in [0.01, 0.5]");
    }
    m_h = period / options.substeps;
    if (options.elastic_clutch)
    {
        auto const & drive = options.powertrain;
        // The free shaft relaxes at k/c. With sticking plates, the damper
        // instead couples the crank and both wheels through the gear ratio.
        if (m_h * drive.shaft_stiffness > max_decay_step * drive.shaft_damping)
        {
            throw std::invalid_argument("unresolved clutch shaft decay; increase substeps");
        }
        constexpr double lowest = std::max(Powertrain::forward_ratios.front(), -Powertrain::reverse_ratio);
        double const ratio = drive.final_drive * lowest;
        double const inverse_inertia = 1.0 / drive.engine_inertia + ratio * ratio / (2.0 * options.polar * drive.coast_efficiency);
        if (drive.clutch_capacity > 0.0 && m_h * drive.shaft_damping * inverse_inertia > max_damping_step)
        {
            throw std::invalid_argument("unresolved clutch shaft damping; increase substeps");
        }
    }
    m_system.add(std::make_shared<Ground>(0));
    for (size_t i = 1; i < base.nbody(); ++i)
    {
        auto const & b = *base.bodies()[i];
        if (b.num() != i || !(norm(b.angles()) < 1e-10 && norm(b.angular_velocity()) < 1e-9))
        {
            throw std::invalid_argument("expected the upright design pose with no initial body rotation");
        }
        Vector3 const zero;
        auto body = std::make_shared<MobilizedBody>(
            b.num(), b.position(), b.velocity(), zero, zero, b.angular_velocity(), zero, b.mass(), b.inertia(), zero, zero);
        m_system.add(std::move(body));
    }
    auto rebind = [&](auto const & element)
    {
        auto const & bodies = m_system.bodies();
        return element->rebind(bodies.at(element->body_i()->num()), bodies.at(element->body_j()->num()));
    };
    size_t row = 7, rack = 0;
    for (auto const & original : base.joints())
    {
        auto joint = rebind(original);
        if (joint->is_driver())
        {
            if (joint->type() != 10 || rack >= m_racks.size())
            {
                throw std::invalid_argument("expected two rack drivers");
            }
            m_racks[rack] = joint;
            m_driver_rows[rack++] = row;
        }
        row += joint->nconstraints();
        m_system.add(joint);
    }
    if (rack != 2 || m_racks[0]->body_j()->position()[1] <= m_racks[1]->body_j()->position()[1])
    {
        throw std::invalid_argument("the left and right rack drivers must occur in that order");
    }
    size_t tires = 0;
    for (auto const & fe : base.force_elements())
    {
        if (std::dynamic_pointer_cast<TireForce>(fe))
        {
            ++tires;
            continue;
        }
        m_system.add(rebind(fe));
    }
    if (tires != 4)
    {
        throw std::invalid_argument("expected exactly four legacy tires to replace");
    }
    initialize_wheels(base);
    for (auto const & b : m_system.bodies())
    {
        if (b->num() != 0)
        {
            b->set_applied_load(b->mass() * m_gravity, {});
            m_snapshot.mass += b->mass();
        }
    }
    m_system.init();
    m_snapshot.bodies = m_system.nbody();
    m_snapshot.dof = m_system.dof();
    if (m_snapshot.dof != (options.scalar ? 10 : 14))
    {
        throw std::runtime_error("unexpected vehicle degrees of freedom");
    }
    m_snapshot.order = static_cast<int>(m_system.augmented_rhs().size());
    for (size_t i = 0; i < m_system.nbody(); ++i)
    {
        auto * row = m_state.data() + i * width;
        std::copy_n(m_system.state().data() + i * DynamicsSystem::STATE_WIDTH, 10, row);
        std::copy_n(m_system.bodies()[i]->angular_velocity().data(), 3, row + 10);
    }
    m_state[engine] = options.engine_rpm * Powertrain::rpm_to_rad_s;
    Interval initial{{}, m_h};
    derivative(m_state, 0.0, initial, true);
}

void Simulation::initialize_wheels(DynamicsSystem const & base)
{
    std::array<bool, 12> used{};
    m_snapshot.thermal = m_wheels.front().tread.thermal.enabled;
    for (size_t k = 0; k < 4; ++k)
    {
        auto & spec = m_wheels[k];
        spec.tread.validate();
        if (spec.tread.thermal.enabled != m_snapshot.thermal)
        {
            throw std::invalid_argument("enable thermal states on all four tires together");
        }
        auto const heat = spec.tread.thermal.start();
        auto * temp = m_state.data() + temperatures + k * 4;
        temp[0] = heat.tread;
        temp[1] = heat.carcass;
        temp[2] = heat.gas;
        temp[3] = heat.wear;
        if (spec.upright < 2 || spec.upright >= base.nbody() || used[spec.upright] ||
            !(std::abs(norm(spec.axis) - 1.0) < 1e-8 && spec.axis[1] > 0.5))
        {
            throw std::invalid_argument("invalid upright or wheel axis");
        }
        used[spec.upright] = true;
        auto const body = m_system.bodies()[spec.upright];
        m_reference[k] = body->position() - m_system.bodies()[1]->position();
        auto const & s = spec.axis;
        if (!(spec.rolling_radius > 0.0 && spec.rolling_radius <= spec.tread.radius))
        {
            throw std::invalid_argument("nominal tire radius outside the loaded range");
        }
        WheelMotion const wheel{body->position(), body->velocity(), {}, s};
        auto const patch = evaluate_contact(spec.tread, spec.curve, m_road, wheel, {}, 0.0, heat);
        // Zero mean longitudinal slip on the actual footprint. A raised wheel
        // has no rolling constraint, so seed it at its nominal road speed.
        double const radius = patch.active ? patch.radius : spec.rolling_radius;
        double const speed = patch.active ? patch.vx : dot(body->velocity(), normalized(cross(s, Vector3(0, 0, 1))));
        if (!(radius > 0.0) || !std::isfinite(speed / radius))
        {
            throw std::invalid_argument("invalid initial rolling contact");
        }
        double const omega = speed / radius;
        if (m_settings.scalar)
        {
            m_rotors[k] = spec.upright;
            m_state[offset + k * 4] = omega;
            continue;
        }
        m_rotors[k] = m_system.nbody();
        auto const inertia = m_settings.transverse * Matrix3::identity() + (m_settings.polar - m_settings.transverse) * outer(s, s);
        Vector3 const zero;
        auto rotor = std::make_shared<MobilizedBody>(m_system.nbody(), body->position(), body->velocity(), zero, zero, omega * s, zero, m_settings.wheel_mass, inertia, zero, zero);
        m_system.add(rotor);
        m_system.add(std::make_shared<Joint>(1, zero, zero, zero, zero, s, s, body, rotor));
    }
}

void Simulation::set_rack(double target)
{
    double const setpoint = std::clamp(target * m_settings.rack_gain, -0.043, 0.043);
    double const a = std::clamp(1600.0 * (setpoint - m_rack) - 80.0 * m_rack_velocity, -22.0, 22.0);
    double const t = time();
    double const constant = m_rack - t * m_rack_velocity + 0.5 * a * t * t;
    double const rate = m_rack_velocity - a * t;
    m_racks[0]->drive() = DriveFunction::polynomial({constant, rate, 0.5 * a});
    m_racks[1]->drive() = DriveFunction::polynomial({-constant, -rate, -0.5 * a});
    m_rack += period * (m_rack_velocity + 0.5 * period * a);
    m_rack_velocity += period * a;
}

void Simulation::load(state_type & state, double t, bool trial)
{
    if (!std::all_of(state.begin(), state.end(), [](double x)
                     { return std::isfinite(x); }))
    {
        throw std::runtime_error("non-finite coupled trial state");
    }
    for (size_t i = 1; i < m_system.nbody(); ++i)
    {
        auto const * row = state.data() + width * i;
        auto const p = trial ? attitude(row) : quaternion(row + 6);
        m_system.bodies()[i]->update(vector3(row), vector3(row + 3), p, rotation_rate(p, row));
    }
    if (trial)
    {
        for (size_t k = 0; k < 4; ++k)
        {
            if (m_command.direct ? m_command.capacity[k] > 0 : state[offset + 4 * k + 3] > 0)
            {
                project_lock(state, k);
            }
        }
    }
    m_system.build_stage(t);
    ++m_evaluations;
}

void Simulation::project_lock(state_type & trial, size_t k)
{
    // The wheel axis rotates between RK stages. Remove roundoff and
    // truncation drift from near-locked trial velocities only. The accepted
    // momentum and work still evolve through the equal and opposite torques.
    auto const w = motion(k, trial);
    if (std::abs(w.relative) > lock_speed)
    {
        return;
    }
    m_snapshot.max_lock_projection = std::max(m_snapshot.max_lock_projection, std::abs(w.relative));
    if (m_settings.scalar)
    {
        trial[offset + 4 * k] = dot(w.carrier, w.axis);
        return;
    }
    auto * row = trial.data() + width * m_rotors[k];
    auto & rotor = *m_system.bodies()[m_rotors[k]];
    for (size_t i = 0; i < 3; ++i)
    {
        row[10 + i] -= w.relative * w.axis[i];
    }
    auto const p = rotor.quaternion();
    rotor.update(vector3(row), vector3(row + 3), p, rotation_rate(p, row));
}

Simulation::Motion Simulation::motion(size_t k, state_type const & state) const
{
    auto const & b = m_system.bodies();
    auto const & upright = *b[m_wheels[k].upright];
    Motion w;
    w.axis = normalized(transpose_mul(upright.tbi(), m_wheels[k].axis));
    w.carrier = upright.angular_velocity();
    if (m_settings.scalar)
    {
        w.axial = state[offset + 4 * k];
        w.angular = w.carrier + (w.axial - dot(w.carrier, w.axis)) * w.axis;
    }
    else
    {
        w.angular = b[m_rotors[k]]->angular_velocity();
        w.axial = dot(w.axis, w.angular);
    }
    w.relative = w.axial - dot(w.axis, w.carrier);
    w.shaft = w.axial - dot(w.axis, b[1]->angular_velocity());
    return w;
}

void Simulation::add_torque(array_type & rhs, size_t i, Vector3 const & t) const
{
    auto const torque = 2.0 * transpose_mul(build_E(m_system.bodies()[i]->quaternion()), t);
    for (size_t c = 0; c < 4; ++c)
    {
        rhs[7 * i + 3 + c] += torque[c];
    }
}

void Simulation::brake_pair(array_type & rhs, size_t k, Vector3 const & torque) const
{
    add_torque(rhs, m_wheels[k].upright, -torque);
    if (!m_settings.scalar)
    {
        add_torque(rhs, m_rotors[k], torque);
    }
}

Simulation::Stage Simulation::forces(state_type const & state, double t, array_type & rhs) const
{
    Stage stage;
    auto const & b = m_system.bodies();
    auto const & chassis = *b[1];
    auto const crank = normalized(transpose_mul(chassis.tbi(), forward));
    auto const wc = chassis.angular_velocity();
    for (size_t k = 0; k < 4; ++k)
    {
        auto const & spec = m_wheels[k];
        auto const & rotor = *b[m_rotors[k]];
        auto const & w = stage.motion[k] = motion(k, state);
        auto const * values = state.data() + offset + 4 * k;
        stage.pressure[k] = std::max(0.0, values[3]);
        WheelMotion const wheel{rotor.position(), rotor.velocity(), w.angular, w.axis};
        auto const * temp = state.data() + temperatures + k * 4;
        HeatState const heat{temp[0], temp[1], temp[2], temp[3]};
        stage.contact[k] = evaluate_contact(spec.tread, spec.curve, m_road, wheel, {values[1], values[2]}, t, heat);
    }
    auto const angle = m_settings.elastic_clutch ? std::optional{state[twist]} : std::nullopt;
    stage.power = m_settings.powertrain.evaluate(state[engine] - dot(crank, wc), stage.motion[2].shaft, stage.motion[3].shaft, m_command.throttle, m_command.clutch, m_command.gear, angle);
    stage.drive = {0.0, 0.0, stage.power.left_torque, stage.power.right_torque};
    stage.capacity = m_command.direct ? m_command.capacity : m_settings.brakes.torque(stage.pressure);
    if (m_settings.kpc && !m_command.direct && m_command.brake == 0 && (chassis.tbi() * chassis.velocity())[0] > 5.0)
    {
        // A bounded inner-rear brake experiment, separate from the ABS.
        double const diff = stage.motion[3].relative - stage.motion[2].relative;
        if (diff * m_command.steer > 0.0 && std::abs(m_command.steer) > 0.12)
        {
            stage.kpc = std::clamp(9.0 * (std::abs(diff) - 0.4), 0.0, 30.0);
            stage.capacity[diff > 0 ? 2 : 3] += stage.kpc;
        }
    }
    auto const & v = chassis.velocity();
    stage.drag = (-0.5 * 1.225 * m_settings.drag_area * norm(v)) * v;
    add_force(rhs, 1, stage.drag);
    Vector3 reaction = -m_settings.powertrain.engine_inertia *
                       (stage.power.engine_rate * crank + state[engine] * cross(wc, crank));
    for (size_t k = 0; k < 4; ++k)
    {
        auto const & rotor = *b[m_rotors[k]];
        auto const & w = stage.motion[k];
        auto const & tire = stage.contact[k];
        auto const drive = stage.drive[k] * w.axis;
        reaction -= drive;
        add_force(rhs, m_rotors[k], tire.force);
        add_force(rhs, 0, -tire.force);
        add_torque(rhs, 0, -cross(rotor.position(), tire.force) - tire.moment);
        Vector3 moment = tire.moment + drive;
        if (m_settings.scalar)
        {
            // The carrier omits I*s*s^T. Its missing angular momentum
            // is I*omega*s, whose derivative also includes the moving axis.
            stage.free_rate[k] = dot(moment, w.axis) / m_settings.polar;
            moment -= m_settings.polar * (stage.free_rate[k] * w.axis + w.axial * cross(w.carrier, w.axis));
        }
        add_torque(rhs, m_rotors[k], moment);
    }
    add_torque(rhs, 1, reaction);
    return stage;
}

Simulation::array_type Simulation::solve(array_type const & rhs)
{
    auto const & matrix = m_system.augmented_matrix();
    auto answer = m_settings.schur ? solve_schur(matrix, rhs, m_system.nbody()) : robust_solve(matrix, rhs);
    ++m_systems;
    check_solution(rhs, answer);
    return answer;
}

void Simulation::check_solution(array_type const & rhs, array_type const & answer)
{
    ++m_solves;
    if (!all_finite(answer))
    {
        throw std::runtime_error("non-finite vehicle acceleration or multiplier");
    }
    if (m_settings.audit)
    {
        auto const & matrix = m_system.augmented_matrix();
        auto const other = m_settings.schur ? robust_solve(matrix, rhs) : solve_schur(matrix, rhs, m_system.nbody());
        double delta = 0.0;
        for (size_t i = 0; i < answer.size(); ++i)
        {
            delta = std::max(delta, std::abs(answer[i] - other[i]));
        }
        double const error = std::max(backward_error(matrix, answer, rhs), backward_error(matrix, other, rhs));
        if (!all_finite(other) || !(error < 1e-7))
        {
            throw std::runtime_error("vehicle linear system verification failed");
        }
        m_snapshot.residual = std::max(m_snapshot.residual, error);
        m_snapshot.solver_difference = std::max(m_snapshot.solver_difference, delta / std::max(1.0, norm_inf(other)));
    }
}

double Simulation::relative_rate(size_t k, Stage const & stage, array_type const & solution, bool response) const
{
    auto const & w = stage.motion[k];
    auto alpha = [&](size_t i)
    {
        return 2.0 * (build_E(m_system.bodies()[i]->quaternion()) * quaternion(solution.data() + 7 * i + 3));
    };
    double rate = -dot(w.axis, alpha(m_wheels[k].upright));
    if (m_settings.scalar)
    {
        return response ? rate : rate + stage.free_rate[k];
    }
    rate += dot(w.axis, alpha(m_rotors[k]));
    if (!response)
    {
        rate += dot(cross(w.carrier, w.axis), w.angular - w.carrier);
    }
    return rate;
}

Simulation::array_type Simulation::apply_brakes(Stage & stage, array_type & rhs, Interval & interval, bool endpoint)
{
    std::array<size_t, 4> active{};
    size_t n = 0;
    for (size_t k = 0; k < 4; ++k)
    {
        double const cap = stage.capacity[k];
        if (cap <= 0)
        {
            continue;
        }
        double const bound = cap + std::abs(stage.drive[k]) + std::abs(dot(stage.contact[k].moment, stage.motion[k].axis));
        double const speed = stage.motion[k].relative;
        double const initial = interval.start[k];
        if (!endpoint && speed * initial < 0 && std::min(std::abs(speed), std::abs(initial)) > lock_speed)
        {
            interval.split |= interval.h > reversal_step;
        }
        double const reach = lock_speed + 1.25 * interval.h * bound / m_settings.polar;
        if (std::abs(speed) <= lock_speed || (!endpoint && std::abs(initial) <= reach))
        {
            active[n++] = k;
        }
        else
        {
            stage.brake[k] = -std::copysign(cap, speed);
            brake_pair(rhs, k, stage.brake[k] * stage.motion[k].axis);
        }
    }
    if (n == 0)
    {
        return solve(rhs);
    }
    // At a stop, solve for each caliper's reaction subject to its pressure
    // limit. Column j is the constrained response to a unit torque pair.
    double mobility[4][4]{};
    corners_type demand{}, brake{};
    std::array<array_type, 5> columns, solutions;
    columns[0] = std::move(rhs);
    for (size_t j = 0; j < n; ++j)
    {
        auto const k = active[j];
        columns[j + 1] = zero_vector(nrow(columns[0]));
        brake_pair(columns[j + 1], k, stage.motion[k].axis);
    }
    if (m_settings.schur)
    {
        solve_schur_batch(m_system.augmented_matrix(), {columns.data(), n + 1}, {solutions.data(), n + 1}, m_system.nbody());
        ++m_systems;
        for (size_t j = 0; j <= n; ++j)
        {
            check_solution(columns[j], solutions[j]);
        }
    }
    else
    {
        for (size_t j = 0; j <= n; ++j)
        {
            solutions[j] = solve(columns[j]);
        }
    }
    auto result = std::move(solutions[0]);
    for (size_t j = 0; j < n; ++j)
    {
        auto const k = active[j];
        double const initial = endpoint ? stage.motion[k].relative : interval.start[k];
        demand[j] = -initial / interval.h - relative_rate(k, stage, result, false);
        for (size_t i = 0; i < n; ++i)
        {
            mobility[i][j] = relative_rate(active[i], stage, solutions[j + 1], true);
        }
        if (m_settings.scalar)
        {
            mobility[j][j] += 1.0 / m_settings.polar;
        }
        if (!(mobility[j][j] > 0))
        {
            throw std::runtime_error("non-positive brake mobility");
        }
    }
    std::array<bool, 4> sliding{};
    for (int iteration = 0; iteration < 24; ++iteration)
    {
        double error = 0.0;
        for (size_t i = 0; i < n; ++i)
        {
            if (sliding[i])
            {
                continue;
            }
            double imbalance = demand[i];
            for (size_t j = 0; j < n; ++j)
            {
                imbalance -= mobility[i][j] * brake[j];
            }
            auto const k = active[i];
            double const cap = stage.capacity[k];
            double const next = std::clamp(brake[i] + imbalance / mobility[i][i], -cap, cap);
            error = std::max(error, std::abs(next - brake[i]));
            brake[i] = next;
        }
        if (error < 1e-9)
        {
            bool changed = false;
            for (size_t i = 0; i < n; ++i)
            {
                auto const k = active[i];
                double const speed = stage.motion[k].relative;
                double const cap = stage.capacity[k];
                if (sliding[i])
                {
                    continue;
                }
                // Distinguish a stop that the brake can hold from a
                // reversal driven by another load. In the second case
                // the slipping brake must still oppose the current spin.
                double const start = interval.start[k];
                double const hold = brake[i] + start / (interval.h * mobility[i][i]);
                bool const reversal = !endpoint && std::abs(speed) > lock_speed &&
                                      std::abs(brake[i]) < cap && hold * speed > cap * std::abs(speed);
                if (reversal || brake[i] * speed > 1e-9)
                {
                    interval.split |= !endpoint && interval.h > reversal_step;
                    brake[i] = -std::copysign(cap, speed);
                    sliding[i] = changed = true;
                }
            }
            if (!changed)
            {
                break;
            }
        }
        if (iteration == 23)
        {
            throw std::runtime_error("brake reactions failed to converge");
        }
    }
    for (size_t j = 0; j < n; ++j)
    {
        auto const k = active[j];
        double const cap = stage.capacity[k];
        if (!endpoint && std::abs(interval.start[k]) > lock_speed && std::abs(brake[j]) < cap)
        {
            interval.split |= interval.h > stop_step;
        }
        stage.brake[k] = brake[j];
        for (size_t i = 0; i < result.size(); ++i)
        {
            result[i] += brake[j] * solutions[j + 1][i];
        }
    }
    return result;
}

Simulation::state_type Simulation::derivative(state_type & state, double t, Interval & interval, bool endpoint)
{
    load(state, t, !endpoint);
    array_type rhs(m_system.augmented_rhs());
    auto stage = forces(state, t, rhs);
    if (!endpoint)
    {
        bool const sharp = m_road.has_grip_step() && m_settings.resolve_edges && interval.h > edge_step;
        for (size_t k = 0; k < 4; ++k)
        {
            auto const & c = stage.contact[k];
            interval.surface |= sharp && c.low_grip_mask != m_snapshot.contacts[k].low_grip_mask;
            if (m_settings.resolve_edges && interval.h > edge_step)
            {
                auto const & last = m_snapshot.contacts[k];
                interval.surface |= c.rim_mask != last.rim_mask ||
                                    (c.radius > c.loaded_radius) != (last.radius > last.loaded_radius);
            }
            // Near standstill it is the sliding speed that can make tire
            // relaxation stiff. The frozen scalar RK4 stability limit is 2.785.
            double const factor = interval.h * c.relaxation_rate;
            if (!std::isfinite(factor) || (factor > max_decay_step && interval.h <= edge_step))
            {
                throw std::runtime_error("tire relaxation exceeds the local refinement limit");
            }
            interval.relaxation_factor = std::max(interval.relaxation_factor, factor);
        }
    }
    auto const answer = apply_brakes(stage, rhs, interval, endpoint);
    state_type out{};
    for (size_t i = 1; i < m_system.nbody(); ++i)
    {
        auto const * q = state.data() + i * width;
        auto * d = out.data() + i * width;
        auto const * acc = answer.data() + 7 * i;
        std::copy_n(q + 3, 3, d);
        std::copy_n(acc, 3, d + 3);
        // E is linear: evolve the RK quaternion at its trial length, but
        // recover physical acceleration from the unit pose used in the solve.
        auto const dp = rotation_rate(quaternion(q + 6), q);
        auto const alpha = 2.0 * (build_E(m_system.bodies()[i]->quaternion()) * quaternion(acc + 3));
        std::copy_n(dp.data(), 4, d + 6);
        std::copy_n(alpha.data(), 3, d + 10);
    }
    auto const dp = m_settings.brakes.rate(m_controller, stage.pressure, m_command.brake);
    for (size_t k = 0; k < 4; ++k)
    {
        auto * d = out.data() + offset + 4 * k;
        m_snapshot.max_caliper_power = std::max(m_snapshot.max_caliper_power, stage.brake[k] * stage.motion[k].relative);
        if (m_settings.scalar)
        {
            d[0] = stage.free_rate[k] + stage.brake[k] / m_settings.polar;
        }
        d[1] = stage.contact[k].rate.x;
        d[2] = stage.contact[k].rate.y;
        d[3] = dp[k];
        if (m_snapshot.thermal && !endpoint)
        {
            auto const & contact = stage.contact[k];
            auto const speed = norm(m_system.bodies()[m_rotors[k]]->velocity());
            auto const rate = contact.heat_rate(m_wheels[k].tread.thermal, speed);
            auto * temp = out.data() + temperatures + 4 * k;
            temp[0] = rate.tread;
            temp[1] = rate.carcass;
            temp[2] = rate.gas;
            temp[3] = rate.wear;
        }
    }
    out[engine] = stage.power.engine_rate;
    out[twist] = stage.power.twist_rate;
    if (endpoint)
    {
        publish(state, stage, answer, t);
    }
    else
    {
        work_rates(out, state, stage, answer, t);
    }
    return out;
}

// Integrate external wrench and work on the same four stages as motion.
// The control volume includes crank and rotors, excludes stored spring and
// tire energy. Positive work increases kinetic plus gravitational energy.
void Simulation::work_rates(state_type & rates, state_type const & state, Stage const & stage, array_type const & answer, double t) const
{
    auto const & bodies = m_system.bodies();
    auto const & chassis = *bodies[1];
    auto const & power = stage.power;
    double const crank_rate = state[engine] - dot(transpose_mul(chassis.tbi(), forward), chassis.angular_velocity());
    auto * w = rates.data() + work;
    w[Balance::engine] = crank_rate * power.engine_torque;
    w[Balance::clutch] = -power.clutch_loss;
    w[Balance::shaft_damping] = -power.shaft_damping_loss;
    w[Balance::gearbox] = -power.gearbox_loss;
    w[Balance::differential] = -power.lsd_loss;
    w[Balance::aerodynamic] = dot(stage.drag, chassis.velocity());
    for (auto const & fe : m_system.force_elements())
    {
        auto const & i = *fe->body_i();
        auto const & j = *fe->body_j();
        w[Balance::suspension] += dot(fe->force_i(), i.velocity()) + dot(fe->torque_i(), i.angular_velocity()) +
                                  dot(fe->force_j(), j.velocity()) + dot(fe->torque_j(), j.angular_velocity());
    }
    double rack, rate, acceleration;
    m_racks[0]->drive().eval(t, rack, rate, acceleration);
    auto const * lambda = answer.data() + 7 * bodies.size();
    w[Balance::rack] = -rate * (lambda[m_driver_rows[0]] - lambda[m_driver_rows[1]]);
    Vector3 force = stage.drag + m_snapshot.mass * m_gravity;
    Vector3 moment = cross(chassis.position(), stage.drag);
    for (size_t i = 1; i < bodies.size(); ++i)
    {
        moment += cross(bodies[i]->position(), bodies[i]->mass() * m_gravity);
    }
    for (size_t k = 0; k < 4; ++k)
    {
        auto const & tire = stage.contact[k];
        w[Balance::brake] += stage.brake[k] * stage.motion[k].relative;
        w[Balance::normal] += tire.normal_power;
        w[Balance::slip] += tire.slip_power;
        w[Balance::rolling] += tire.rolling_power;
        w[Balance::road] += tire.surface_power;
        force += tire.force;
        moment += cross(bodies[m_rotors[k]]->position(), tire.force) + tire.moment;
    }
    for (size_t c = 0; c < 3; ++c)
    {
        rates[impulse + c] = force[c];
        rates[impulse + 3 + c] = moment[c];
    }
}

void Simulation::balance(state_type const & state, Stage const & stage)
{
    auto & s = m_snapshot;
    auto & out = s.balance;
    auto const & bodies = m_system.bodies();
    double const crank = m_settings.powertrain.engine_inertia * state[engine];
    s.kinetic = 0.5 * crank * state[engine];
    s.gravity = 0.0;
    out.momentum = {};
    out.angular_momentum = crank * transpose_mul(bodies[1]->tbi(), forward);
    out.quaternion_error = 0.0;
    for (size_t i = 1; i < bodies.size(); ++i)
    {
        auto const & body = *bodies[i];
        auto const linear = body.mass() * body.velocity();
        auto const spin = spin_momentum(body);
        out.momentum += linear;
        out.angular_momentum += cross(body.position(), linear) + spin;
        out.quaternion_error = std::max(out.quaternion_error, std::abs(norm(body.quaternion()) - 1.0));
        s.gravity -= body.mass() * dot(body.position(), m_gravity);
        s.kinetic += 0.5 * (dot(linear, body.velocity()) + dot(spin, body.angular_velocity()));
    }
    if (m_settings.scalar)
    {
        for (auto const & wheel : stage.motion)
        {
            double const spin = m_settings.polar * wheel.axial;
            out.angular_momentum += spin * wheel.axis;
            s.kinetic += 0.5 * spin * wheel.axial;
        }
    }
    if (s.time == 0.0)
    {
        m_initial_energy = s.kinetic + s.gravity;
        m_initial_momentum = out.momentum;
        m_initial_angular = out.angular_momentum;
    }
    std::copy_n(state.data() + work, out.work.size(), out.work.begin());
    // Initially untwisted. Charge actual stored energy, independently of the RK work quadrature.
    out.work[Balance::shaft_elastic] = -stage.power.shaft_energy;
    out.impulse = vector3(state.data() + impulse);
    out.angular_impulse = vector3(state.data() + impulse + 3);
    out.energy_change = (s.kinetic + s.gravity) - m_initial_energy;
    out.work_error = out.energy_change - std::accumulate(out.work.begin(), out.work.end(), 0.0);
    out.momentum_error = norm(out.momentum - m_initial_momentum - out.impulse);
    out.angular_error = norm(out.angular_momentum - m_initial_angular - out.angular_impulse);
}

Simulation::array_type Simulation::coordinates(bool include_twist) const
{
    size_t const body_size = DynamicsSystem::STATE_WIDTH * m_system.nbody();
    auto values = zero_vector(body_size + 19 + include_twist);
    for (size_t i = 0; i < m_system.nbody(); ++i)
    {
        auto const * row = m_state.data() + i * width;
        auto * dest = values.data() + i * DynamicsSystem::STATE_WIDTH;
        std::copy_n(row, 10, dest);
        auto const dp = rotation_rate(quaternion(row + 6), row);
        std::copy_n(dp.data(), 4, dest + 10);
    }
    std::copy_n(m_state.data() + offset, 17, values.data() + body_size);
    values[body_size + 17] = m_rack;
    values[body_size + 18] = m_rack_velocity;
    if (include_twist)
    {
        values[body_size + 19] = m_state[twist];
    }
    return values;
}

void Simulation::publish(state_type const & state, Stage const & stage, array_type const & acceleration, double t)
{
    auto & s = m_snapshot;
    auto const & b = m_system.bodies();
    auto const & chassis = *b[1];
    s.time = t;
    s.command = m_command;
    s.position = chassis.position();
    s.angles = chassis.angles();
    s.velocity = chassis.velocity();
    s.angular_velocity = chassis.angular_velocity();
    s.acceleration = vector3(acceleration.data() + 7);
    s.engine = state[engine] - dot(transpose_mul(chassis.tbi(), forward), s.angular_velocity);
    s.drivetrain = stage.power;
    if (t > 0.0)
    {
        for (size_t i = 0; i < 4; ++i)
        {
            s.lifts[i] += s.contacts[i].active > 0 && !stage.contact[i].active;
            s.landings[i] += !s.contacts[i].active && stage.contact[i].active > 0;
        }
    }
    s.contacts = stage.contact;
    s.brake = stage.brake;
    s.capacity = stage.capacity;
    s.pressure = stage.pressure;
    s.drive = stage.drive;
    s.kpc_torque = stage.kpc;
    s.controller = m_controller;
    s.drag_power = dot(stage.drag, s.velocity);
    double rack_velocity, rack_accel;
    m_racks[0]->drive().eval(t, s.rack, rack_velocity, rack_accel);
    auto const * multipliers = acceleration.data() + 7 * s.bodies;
    s.rack_force = multipliers[m_driver_rows[0]] - multipliers[m_driver_rows[1]];
    double const speed = rack_velocity / m_settings.rack_gain;
    s.steering_torque = 0.28 * s.rack_force * m_settings.rack_gain - 0.035 * speed - 0.11 * std::tanh(speed);
    s.brake_power = s.power_error = 0.0;
    balance(state, stage);
    for (size_t k = 0; k < 4; ++k)
    {
        auto const & w = stage.motion[k];
        auto const & tire = s.contacts[k];
        auto const & body = *b[m_rotors[k]];
        s.centers[k] = body.position();
        s.travel[k] = (chassis.tbi() * (s.centers[k] - s.position) - m_reference[k])[2];
        auto const spin = chassis.tbi() * w.axis;
        s.heading[k] = std::atan2(-spin[0], spin[1]);
        s.omega[k] = w.relative;
        s.slip_x[k] = state[offset + k * 4 + 1];
        s.slip_y[k] = state[offset + k * 4 + 2];
        s.brake_power += stage.brake[k] * w.relative;
        double const wheel_power = dot(tire.force, body.velocity()) + dot(tire.moment, w.angular);
        double const components = tire.slip_power + tire.rolling_power + tire.normal_power + tire.surface_power;
        s.power_error = std::max(s.power_error, std::abs(wheel_power - components));
    }
    s.rod_error = s.driver_error = s.joint_error = 0.0;
    for (auto const & joint : m_system.joints())
    {
        if (joint->type() == 6)
        {
            auto const d = joint->body_i()->position() + joint->arm_i() - joint->body_j()->position() - joint->arm_j();
            double const length = std::sqrt(dot(d, d) - 2.0 * joint->constraint()[0]);
            s.rod_error = std::max(s.rod_error, std::abs(length - norm(d)));
        }
        else if (joint->is_driver())
        {
            s.driver_error = std::max(s.driver_error, norm_inf(joint->constraint()));
        }
        else
        {
            s.joint_error = std::max(s.joint_error, norm_inf(joint->constraint()));
        }
    }
    if (!std::isfinite(s.kinetic + s.gravity + s.steering_torque) || s.rod_error > 0.002 ||
        s.driver_error > 0.002 || s.joint_error > 0.01)
    {
        throw std::runtime_error("invalid energy or excessive vehicle constraint error at " + std::to_string(t));
    }
    s.evaluations = m_evaluations;
    s.solves = m_solves;
    s.systems = m_systems;
}

void Simulation::integrate(double t, double h, double end)
{
    Interval interval{m_snapshot.omega, h};
    std::array<state_type, 4> k;
    state_type trial = m_state;
    constexpr std::array c{0.0, 0.5, 0.5, 1.0};
    for (size_t j = 0; j < 4; ++j)
    {
        if (j != 0)
        {
            for (size_t i = 0; i < trial.size(); ++i)
            {
                trial[i] = m_state[i] + c[j] * h * k[j - 1][i];
            }
        }
        k[j] = derivative(trial, j == 3 ? end : t + c[j] * h, interval, false);
    }
    if (interval.split || interval.surface || interval.relaxation_factor > max_decay_step)
    {
        if (interval.surface)
        {
            ++m_snapshot.surface_splits;
        }
        else if (interval.split)
        {
            ++m_snapshot.brake_splits;
        }
        else
        {
            ++m_snapshot.relaxation_splits;
        }
        double const mid = t + 0.5 * h;
        integrate(t, 0.5 * h, mid);
        integrate(mid, 0.5 * h, end);
        return;
    }
    m_snapshot.max_relaxation_factor = std::max(m_snapshot.max_relaxation_factor, interval.relaxation_factor);
    for (size_t i = 0; i < trial.size(); ++i)
    {
        trial[i] = m_state[i] + (h / 6.0) * (k[0][i] + 2.0 * (k[1][i] + k[2][i]) + k[3][i]);
    }
    for (size_t i = 1; i < m_system.nbody(); ++i)
    {
        auto * row = trial.data() + i * width;
        auto const p = attitude(row);
        std::copy_n(p.data(), 4, row + 6);
    }
    for (size_t i = 0; i < 4; ++i)
    {
        auto & pressure = trial[offset + 4 * i + 3];
        pressure = std::max(0.0, pressure);
        auto & wear = trial[temperatures + 4 * i + 3];
        wear = std::clamp(wear, 0.0, 1.0);
    }
    derivative(trial, end, interval, true);
    for (size_t i = 0; i < 4; ++i)
    {
        if (m_snapshot.contacts[i].active == 0)
        {
            trial[offset + 4 * i + 1] = m_snapshot.slip_x[i] = 0.0;
            trial[offset + 4 * i + 2] = m_snapshot.slip_y[i] = 0.0;
        }
    }
    for (auto const & fe : m_system.force_elements())
    {
        fe->accept();
    }
    m_state = trial;
}

void Simulation::advance(Command const & command)
{
    command.validate();
    if (m_failed)
    {
        throw std::logic_error("a failed simulation must be restarted");
    }
    auto const published = m_snapshot;
    auto const state = m_state;
    double const rack = m_rack, velocity = m_rack_velocity;
    try
    {
        m_command = command;
        set_rack(command.steer);
        if (m_frames % 2 == 0)
        {
            corners_type speeds{};
            for (size_t k = 0; k < 4; ++k)
            {
                speeds[k] = m_snapshot.omega[k] * m_wheels[k].rolling_radius;
            }
            m_controller = m_settings.brakes.sample(m_controller, speeds, 2.0 * period, m_settings.abs_enabled);
            ++m_snapshot.controls;
        }
        for (int i = 0; i < m_settings.substeps; ++i)
        {
            integrate(time(), m_h, (m_ticks + 1) * m_h);
            m_snapshot.ticks = ++m_ticks;
        }
        ++m_frames;
    }
    catch (...)
    {
        m_snapshot = published;
        m_state = state;
        m_rack = rack;
        m_rack_velocity = velocity;
        m_failed = true;
        throw;
    }
}

} /* end namespace solvcon::multibody::track */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
