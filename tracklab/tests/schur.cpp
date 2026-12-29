#include <solvcon/multibody/track/Schur.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>

#include <solvcon/multibody/linear.hpp>
#include <solvcon/multibody/Math.hpp>

namespace
{

using solvcon::SimpleArray;
using namespace solvcon::multibody;
using track::solve_schur;
using track::solve_schur_batch;

void require(bool passed, char const * message)
{
    if (!passed)
    {
        throw std::runtime_error(message);
    }
}

void constraint(SimpleArray<double> & a, ssize_t row, ssize_t col, double value)
{
    a(row, col) = a(col, row) = value;
}

SimpleArray<double> native_system(ssize_t nb, ssize_t per_body)
{
    ssize_t const ndof = nb * 7, nj = per_body * (nb - 1);
    ssize_t const norm_start = ndof + 7 + nj, n = norm_start + nb - 1;
    auto a = zero_matrix(n, n);
    for (ssize_t k = 0; k < 7; ++k)
    {
        a(k, k) = 0.3 * (k + 1);
        constraint(a, ndof + k, k, 1.0);
    }
    for (ssize_t b = 1; b < nb; ++b)
    {
        ssize_t const base = 7 * b;
        double const mass = b == 1 ? 900.0 : 3.0 + b;
        for (ssize_t k = 0; k < 3; ++k)
        {
            a(base + k, base + k) = mass;
        }
        double const sign = b % 2 == 0 ? 1.0 : -1.0;
        Quaternion const p(b % 3 == 0 ? 0.0 : sign * (0.55 + 0.041 * b), -0.13, 0.31, -0.09 * b);
        Matrix34 const g = build_G(p);
        double const inertia_scale = b == 1 ? 250.0 : (b == 2 ? 1e-5 : 1.0);
        Matrix3 const inertia = Matrix3::diagonal(Vector3(inertia_scale, 1.7 * inertia_scale, 2.1 * inertia_scale));
        Matrix4 const rotational_mass = congruence(g, inertia);
        for (ssize_t i = 0; i < 4; ++i)
        {
            for (ssize_t j = 0; j < 4; ++j)
            {
                a(base + 3 + i, base + 3 + j) = 4.0 * rotational_mass(i, j);
            }
            constraint(a, norm_start + b - 1, base + 3 + i, 2.0 * p[i]);
        }
        for (ssize_t k = 0; k < per_body; ++k)
        {
            ssize_t const row = ndof + 7 + per_body * (b - 1) + k, prev = base - 7;
            if (k < 3)
            {
                constraint(a, row, base + k, 1.0);
                constraint(a, row, prev + k, -0.7);
            }
            for (ssize_t r = 0; r < 4; ++r)
            {
                double const tangent = k >= 3 ? g(k - 3, r) : 0.0;
                constraint(a, row, base + 3 + r, tangent + 0.23 * p[r]);
                constraint(a, row, prev + 3 + r, 0.017 * (k + 1) * (r - 1));
            }
        }
    }
    return a;
}

// Infinity-norm relative backward error, accumulated in extended precision.
double backward_error(SimpleArray<double> const & a, SimpleArray<double> const & x, SimpleArray<double> const & rhs)
{
    long double residual = 0.0, matrix_norm = 0.0, vector_norm = 0.0, rhs_norm = 0.0;
    for (ssize_t i = 0; i < nrow(a); ++i)
    {
        long double sum = 0.0, balance = -rhs[i];
        for (ssize_t j = 0; j < ncol(a); ++j)
        {
            sum += std::abs(a(i, j));
            balance += static_cast<long double>(a(i, j)) * x[j];
        }
        matrix_norm = std::max(matrix_norm, sum);
        residual = std::max(residual, std::abs(balance));
        vector_norm = std::max(vector_norm, static_cast<long double>(std::abs(x[i])));
        rhs_norm = std::max(rhs_norm, static_cast<long double>(std::abs(rhs[i])));
    }
    return static_cast<double>(residual / (matrix_norm * vector_norm + rhs_norm));
}

void compare(SimpleArray<double> const & a, SimpleArray<double> const & rhs, uint32_t nb)
{
    auto const result = solve_schur(a, rhs, nb);
    auto const reference = robust_solve(a, rhs);
    double const schur_error = backward_error(a, result, rhs), dense_error = backward_error(a, reference, rhs);
    std::cout << nb << " bodies, " << nrow(a) << " unknowns: Schur " << schur_error << ", dense " << dense_error << '\n';
    require(schur_error < 5e-14 && schur_error < 30 * dense_error + 5e-15, "Schur backward error too large");
}

void compare_batch(SimpleArray<double> const & a, SimpleArray<double> const & stage_load, uint32_t nb)
{
    std::array rhs{stage_load, zero_vector(nrow(a)), zero_vector(nrow(a)), zero_vector(nrow(a)), zero_vector(nrow(a))};
    ssize_t const norm_start = nrow(a) - (nb - 1);
    for (ssize_t i = 0; i < 4; ++i)
    {
        ssize_t const base = (static_cast<ssize_t>(nb) - 1 - i / 2) * 7;
        double const * const normal = a.vptr(norm_start + base / 7 - 1, base + 3);
        Matrix34 const g = build_G(Quaternion(normal[0] / 2, normal[1] / 2, normal[2] / 2, normal[3] / 2));
        for (ssize_t k = 0; k < 4; ++k)
        {
            rhs[i + 1][base + 3 + k] = 2 * g(i % 2, k);
        }
    }
    std::array<SimpleArray<double>, 5> out;
    out[0] = zero_matrix(2, 3);
    solve_schur_batch(a, rhs, out, nb);
    for (size_t col = 0; col < rhs.size(); ++col)
    {
        auto const single = solve_schur(a, rhs[col], nb);
        auto const dense = robust_solve(a, rhs[col]);
        require(out[col].ndim() == 1 && out[col].size() == rhs[col].size(), "batch output was not replaced");
        require(backward_error(a, out[col], rhs[col]) < 5e-14, "batch backward error too large");
        for (ssize_t i = 0; i < nrow(a); ++i)
        {
            require(out[col][i] == single[i], "batch and single answers differ");
            require(std::abs(out[col][i] - dense[i]) < 5e-8 * (1 + std::abs(dense[i])), "batch coordinate or reaction differs from dense solve");
        }
    }
    std::cout << nb << " bodies: stage and four unit torque columns passed\n";
}

template <class Error>
void require_rejection(SimpleArray<double> const & a, SimpleArray<double> const & rhs, uint32_t nb)
{
    try
    {
        (void)solve_schur(a, rhs, nb);
    }
    catch (Error const &)
    {
        return;
    }
    throw std::runtime_error("invalid or singular system was accepted");
}

template <class Error>
void require_batch_rejection(SimpleArray<double> const & a, std::span<SimpleArray<double> const> rhs, std::span<SimpleArray<double>> out, uint32_t nb)
{
    try
    {
        solve_schur_batch(a, rhs, out, nb);
    }
    catch (Error const &)
    {
        return;
    }
    throw std::runtime_error("invalid or singular batch was accepted");
}

} /* end namespace */

int main()
{
    for (auto const [nb, per_body] : {std::array{1, 0}, std::array{2, 0}, std::array{12, 5}, std::array{16, 6}})
    {
        auto const a = native_system(nb, per_body);
        auto expected = zero_vector(nrow(a));
        auto loads = zero_vector(nrow(a));
        for (ssize_t i = 0; i < nrow(a); ++i)
        {
            expected[i] = 0.4 * std::cos(0.17 * i) + 0.2;
            loads[i] = std::sin(0.63 + 0.39 * i);
        }
        auto const manufactured = matvec(a, expected);
        auto const result = solve_schur(a, manufactured, nb);
        for (ssize_t i = 0; i < nrow(a); ++i)
        {
            require(std::abs(result[i] - expected[i]) < 5e-8, "incorrect coordinate or reaction");
        }
        compare(a, manufactured, nb);
        compare(a, loads, nb);
        if (nb >= 12)
        {
            compare_batch(a, manufactured, nb);
        }
    }

    auto close = native_system(2, 3);
    for (ssize_t col = 0; col < 14; ++col)
    {
        constraint(close, 22, col, close(21, col));
    }
    constraint(close, 22, 8, 1e-8);
    auto sample = zero_vector(nrow(close));
    sample[7] = 1.0;
    sample[8] = 0.125;
    sample[21] = -0.2;
    sample[22] = 0.4;
    sample[23] = 0.7;
    auto const rhs = matvec(close, sample);
    auto const result = solve_schur(close, rhs, 2);
    require(backward_error(close, result, rhs) < 5e-15, "square-root Schur backward error too large");
    require(std::abs(result[8] - sample[8]) < 1e-7, "independent close joint rows did not constrain motion");
    require(std::abs(result[23] - sample[23]) < 1e-7, "pivoted joint reaction in wrong slot");

    auto reversed = rhs;
    for (double & value : reversed)
    {
        value *= -2.0;
    }
    std::array close_batch{rhs, reversed};
    std::array<SimpleArray<double>, 2> close_out;
    solve_schur_batch(close, close_batch, close_out, 2);
    for (size_t col = 0; col < close_out.size(); ++col)
    {
        require(backward_error(close, close_out[col], close_batch[col]) < 5e-15, "batch square-root Schur backward error too large");
        double const scale = col == 0 ? 1.0 : -2.0;
        require(std::abs(close_out[col][8] - scale * sample[8]) < 2e-7, "batch QR motion mismatch");
        require(std::abs(close_out[col][23] - scale * sample[23]) < 2e-7, "batch QR pivoted reaction mismatch");
    }

    auto bad = close;
    constraint(bad, 22, 8, 0.0);
    require_rejection<std::runtime_error>(bad, rhs, 2);
    require_batch_rejection<std::runtime_error>(bad, close_batch, close_out, 2);
    for (ssize_t col = 0; col < 14; ++col)
    {
        constraint(bad, 22, col, bad(24, col));
    }
    require_rejection<std::runtime_error>(bad, rhs, 2);
    bad = close;
    for (ssize_t col = 10; col < 14; ++col)
    {
        constraint(bad, 24, col, 0.0);
    }
    require_rejection<std::runtime_error>(bad, rhs, 2);
    bad = close;
    bad(22, 22) = 1.0;
    require_rejection<std::invalid_argument>(bad, rhs, 2);
    require_batch_rejection<std::invalid_argument>(bad, close_batch, close_out, 2);
    require_rejection<std::invalid_argument>(close, zero_matrix(nrow(close), 1), 2);
    require_rejection<std::invalid_argument>(close, rhs, 17);
    auto invalid_rhs = rhs;
    invalid_rhs[0] = std::numeric_limits<double>::infinity();
    require_rejection<std::invalid_argument>(close, invalid_rhs, 2);
    close_batch[1] = zero_matrix(nrow(close), 1);
    require_batch_rejection<std::invalid_argument>(close, close_batch, close_out, 2);
    close_batch[1] = invalid_rhs;
    require_batch_rejection<std::invalid_argument>(close, close_batch, close_out, 2);
    require(close_out[0][8] == result[8], "invalid second RHS changed the first output");
    require_batch_rejection<std::invalid_argument>(close, close_batch, std::span(close_out).first(1), 2);
    require_batch_rejection<std::invalid_argument>(close, {}, {}, 2);
    std::array<SimpleArray<double>, 6> too_many, too_many_out;
    require_batch_rejection<std::invalid_argument>(close, too_many, too_many_out, 2);
    std::cout << "Near-dependent and invalid batch cases passed\n";
}

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
