/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

// Time integrators for the constrained equations of motion.
//
//   rk4        direct integration of the Baumgarte-stabilized ODE (Haug 7.3.3-7.3.4)
//   rk45       adaptive Dormand-Prince 5(4) with error control inside each output step
//              (variable-step integration, Haug 7.4.4)

#include <solvcon/multibody/DynamicsSystem.hpp>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

namespace solvcon
{

namespace multibody
{

void DynamicsSystem::set_integrator(std::string const & name)
{
    if (name == "rk4")
    {
        m_integrator = IntegratorKind::RK4;
    }
    else if (name == "rk45")
    {
        m_integrator = IntegratorKind::RK45;
    }
    else
    {
        throw std::invalid_argument("set_integrator: unknown integrator '" + name + "' (rk4, rk45)");
    }
    reset_integrator_state();
}

std::string DynamicsSystem::integrator() const
{
    switch (m_integrator)
    {
    case IntegratorKind::RK4: return "rk4";
    case IntegratorKind::RK45: return "rk45";
    }
    return "unknown";
}

void DynamicsSystem::reset_integrator_state()
{
    m_rk45_h = 0.0;
}

namespace
{

// Divide the Euler parameters of every body by their norm.
void normalize_quaternions(SimpleArray<double> & q, double floor)
{
    for (ssize_t i = 0; i < q.shape(0); ++i)
    {
        double * p = q.vptr(i, DynamicsSystem::STATE_P);
        double const n = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3]);
        if (n > floor)
        {
            for (ssize_t k = 0; k < 4; ++k)
            {
                p[k] /= n;
            }
        }
    }
}

} /* end namespace */

void DynamicsSystem::finish_dynamic_step(SimpleArray<double> & q, double t, SimpleArray<double> * next_derivative)
{
    /* Endpoint callbacks see the candidate state and clock. Keep the previous
     * state buffer until those callbacks succeed. */
    double const previous_time = m_sim_time;
    m_q.swap(q);
    m_sim_time = t;
    try
    {
        if (next_derivative)
        {
            store_dynamic_solution(dynamic_function(m_q, *next_derivative, t));
        }
        else
        {
            after_step();
        }
    }
    catch (...)
    {
        m_q.swap(q);
        m_sim_time = previous_time;
        throw;
    }
    accept_force_elements();
}

void DynamicsSystem::step_rk4(double t_end)
{
    SimpleArray<double> q_temp(m_q);
    SimpleArray<double> k1(m_q), k2(m_q), k3(m_q), k4(m_q);
    auto const n = static_cast<ssize_t>(m_q.size());
    double const dt = m_dt;

    dynamic_function(q_temp, k1, m_sim_time);
    for (ssize_t e = 0; e < n; ++e)
    {
        q_temp[e] = m_q[e] + 0.5 * dt * k1[e];
    }
    dynamic_function(q_temp, k2, m_sim_time + 0.5 * dt);
    for (ssize_t e = 0; e < n; ++e)
    {
        q_temp[e] = m_q[e] + 0.5 * dt * k2[e];
    }
    dynamic_function(q_temp, k3, m_sim_time + 0.5 * dt);
    for (ssize_t e = 0; e < n; ++e)
    {
        q_temp[e] = m_q[e] + dt * k3[e];
    }
    dynamic_function(q_temp, k4, t_end);
    for (ssize_t e = 0; e < n; ++e)
    {
        double const qd = (1.0 / 6.0) * (k1[e] + 2.0 * k2[e] + 2.0 * k3[e] + k4[e]);
        q_temp[e] = m_q[e] + qd * dt;
    }
    normalize_quaternions(q_temp, 1e-12);
    finish_dynamic_step(q_temp, t_end);
}

// Dormand-Prince 5(4) on the stabilized first-order system, with adaptive
// internal steps that end exactly at sim_time + dt.  The error norm is the
// maximum over the components of |err| / (atol + rtol max(|y_n|, |y_{n+1}|)).
void DynamicsSystem::step_rk45(double t_end)
{
    static constexpr double c2 = 1.0 / 5, c3 = 3.0 / 10, c4 = 4.0 / 5, c5 = 8.0 / 9;
    static constexpr double a21 = 1.0 / 5;
    static constexpr double a31 = 3.0 / 40, a32 = 9.0 / 40;
    static constexpr double a41 = 44.0 / 45, a42 = -56.0 / 15, a43 = 32.0 / 9;
    static constexpr double a51 = 19372.0 / 6561, a52 = -25360.0 / 2187, a53 = 64448.0 / 6561, a54 = -212.0 / 729;
    static constexpr double a61 = 9017.0 / 3168, a62 = -355.0 / 33, a63 = 46732.0 / 5247, a64 = 49.0 / 176, a65 = -5103.0 / 18656;
    static constexpr double b1 = 35.0 / 384, b3 = 500.0 / 1113, b4 = 125.0 / 192, b5 = -2187.0 / 6784, b6 = 11.0 / 84;
    static constexpr double e1 = 71.0 / 57600, e3 = -71.0 / 16695, e4 = 71.0 / 1920, e5 = -17253.0 / 339200, e6 = 22.0 / 525, e7 = -1.0 / 40;

    auto const n = static_cast<ssize_t>(m_q.size());
    auto comb = [&](SimpleArray<double> const & y, double h, std::initializer_list<std::pair<double, SimpleArray<double> const *>> ks)
    {
        SimpleArray<double> out(y);
        for (auto const & kc : ks)
        {
            for (ssize_t e = 0; e < n; ++e)
            {
                out[e] += h * kc.first * (*kc.second)[e];
            }
        }
        return out;
    };
    double h = (m_rk45_h > 0.0) ? std::min(m_rk45_h, m_dt) : m_dt;
    m_rk45_substeps = 0;
    m_rk45_rejected = 0;
    SimpleArray<double> k1(m_q), k2(m_q), k3(m_q), k4(m_q), k5(m_q), k6(m_q), k7(m_q);
    dynamic_function(m_q, k1, m_sim_time);
    while (m_sim_time < t_end)
    {
        bool const last = (m_sim_time + h >= t_end);
        double const hs = last ? t_end - m_sim_time : h;
        double const t = m_sim_time;
        if (t + hs <= t)
        {
            throw std::runtime_error("[MBS] rk45: step size underflow at t=" + std::to_string(t));
        }
        dynamic_function(comb(m_q, hs, {{a21, &k1}}), k2, t + c2 * hs);
        dynamic_function(comb(m_q, hs, {{a31, &k1}, {a32, &k2}}), k3, t + c3 * hs);
        dynamic_function(comb(m_q, hs, {{a41, &k1}, {a42, &k2}, {a43, &k3}}), k4, t + c4 * hs);
        dynamic_function(comb(m_q, hs, {{a51, &k1}, {a52, &k2}, {a53, &k3}, {a54, &k4}}), k5, t + c5 * hs);
        dynamic_function(comb(m_q, hs, {{a61, &k1}, {a62, &k2}, {a63, &k3}, {a64, &k4}, {a65, &k5}}), k6, t + hs);
        SimpleArray<double> y1 = comb(m_q, hs, {{b1, &k1}, {b3, &k3}, {b4, &k4}, {b5, &k5}, {b6, &k6}});
        dynamic_function(y1, k7, t + hs);
        double err = 0.0;
        for (ssize_t e = 0; e < n; ++e)
        {
            double const est = hs * (e1 * k1[e] + e3 * k3[e] + e4 * k4[e] + e5 * k5[e] + e6 * k6[e] + e7 * k7[e]);
            double const sc = m_rk45_atol + m_rk45_rtol * std::max(std::abs(m_q[e]), std::abs(y1[e]));
            double const ratio = std::abs(est) / sc;
            if (!std::isfinite(ratio))
            {
                err = 1e10;
                break;
            }
            err = std::max(err, ratio);
        }
        double const factor = (err == 0.0) ? 5.0 : std::min(5.0, std::max(0.2, 0.9 * std::pow(err, -0.2)));
        if (err <= 1.0)
        {
            normalize_quaternions(y1, 0.0);
            // Reuse the normalized endpoint derivative on the next trial.
            finish_dynamic_step(y1, last ? t_end : t + hs, last ? nullptr : &k1);
            ++m_rk45_substeps;
            if (!last)
            {
                save_force_evaluations();
                h = hs * factor;
            }
            else
            {
                // Keep the controller step for the next call.
                m_rk45_h = std::max(h, hs);
            }
        }
        else
        {
            ++m_rk45_rejected;
            h = hs * factor;
            if (h < 1e-12 * m_dt || t + h <= t)
            {
                throw std::runtime_error("[MBS] rk45: step size underflow at t=" + std::to_string(t));
            }
        }
    }
}

} /* end namespace multibody */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
