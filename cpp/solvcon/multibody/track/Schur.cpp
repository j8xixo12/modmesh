/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/multibody/track/Schur.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

#include <solvcon/multibody/linear.hpp>
#include <solvcon/multibody/Math.hpp>

namespace solvcon::multibody::track
{

namespace
{

constexpr ssize_t NQ = 7, NT = 6, MAX_BODIES = 16, MAX_JOINTS = NT * (MAX_BODIES - 1);
constexpr size_t MAX_RHS = 5;
constexpr double EPS = std::numeric_limits<double>::epsilon();
using tangent_type = std::array<double, NT>;
using joint_vector_type = std::array<double, MAX_JOINTS>;
using answers_type = std::array<std::optional<SimpleArray<double>>, MAX_RHS>;

struct JointBlock
{
    ssize_t m_row;
    tangent_type m_white;
}; /* end struct JointBlock */

struct BodyReduction
{
    Matrix34 m_basis;
    std::array<double, 4> m_normal;
    double m_normal_length;
    std::array<double, NT * NT> m_factor{};
    std::array<JointBlock, MAX_JOINTS> m_joints;
    ssize_t m_count = 0;
}; /* end struct BodyReduction */

bool finite(double value) { return std::isfinite(value); }
bool zero(double value) { return value == 0.0; }

void validate_layout(SimpleArray<double> const & matrix, ssize_t ndof, ssize_t norm_start)
{
    ssize_t const size = nrow(matrix);
    for (ssize_t row = 0; row < size; ++row)
    {
        double const * const entries = matrix.vptr(row, 0);
        ssize_t first = 0, last = ndof;
        if (row < ndof)
        {
            ssize_t const base = row / NQ * NQ, local = row % NQ;
            first = base == 0 ? 0 : (local < 3 ? row : base + 3);
            last = base == 0 || local >= 3 ? base + NQ : row + 1;
        }
        else if (row < ndof + NQ)
        {
            first = row - ndof;
            last = first + 1;
            if (entries[first] != 1.0)
            {
                throw std::invalid_argument("solve_schur: expected the ground identity");
            }
        }
        else if (row >= norm_start)
        {
            first = (row - norm_start + 1) * NQ + 3;
            last = first + 4;
        }
        ssize_t const end = row < ndof ? ndof : size;
        if (!std::all_of(entries, entries + first, zero) || !std::all_of(entries + first, entries + last, finite) ||
            !std::all_of(entries + last, entries + end, zero))
        {
            throw std::invalid_argument("solve_schur: invalid native block layout");
        }
        if (row >= ndof)
        {
            for (ssize_t col = 0; col < ndof; ++col)
            {
                if (entries[col] != matrix(col, row))
                {
                    throw std::invalid_argument("solve_schur: inconsistent constraint blocks");
                }
            }
        }
    }
}

bool cholesky(double * entries, ssize_t size, double tolerance)
{
    for (ssize_t index = 0; index < size; ++index)
    {
        double * const row = entries + index * size;
        for (ssize_t inner = 0; inner < index; ++inner)
        {
            double const * const prev = entries + inner * size;
            row[inner] = (row[inner] - std::inner_product(row, row + inner, prev, 0.0)) / prev[inner];
        }
        double const pivot = row[index] - std::inner_product(row, row + index, row, 0.0);
        if (!(pivot > tolerance) || !finite(pivot))
        {
            return false;
        }
        row[index] = std::sqrt(pivot);
    }
    return true;
}

void forward(double const * factor, ssize_t size, double * solution)
{
    for (ssize_t index = 0; index < size; ++index)
    {
        double const * const row = factor + index * size;
        solution[index] = (solution[index] - std::inner_product(row, row + index, solution, 0.0)) / row[index];
    }
}

void backward(double const * factor, ssize_t size, double * solution)
{
    for (ssize_t index = size; index-- > 0;)
    {
        solution[index] /= factor[index * size + index];
        for (ssize_t inner = 0; inner < index; ++inner)
        {
            solution[inner] -= factor[index * size + inner] * solution[index];
        }
    }
}

void reduce_body(BodyReduction & body, SimpleArray<double> const & matrix, ssize_t base, ssize_t norm_row)
{
    double const * const normal = matrix.vptr(norm_row, base + 3);
    body.m_normal_length = std::hypot(std::hypot(normal[0], normal[1]), std::hypot(normal[2], normal[3]));
    if (!(body.m_normal_length > 0.0) || !finite(body.m_normal_length))
    {
        throw std::runtime_error("solve_schur: singular quaternion constraint");
    }
    for (ssize_t index = 0; index < 4; ++index)
    {
        body.m_normal[index] = normal[index] / body.m_normal_length;
    }

    auto const & unit_normal = body.m_normal;
    // G(u) has orthonormal rows perpendicular to u = unit_normal, even off the unit sphere.
    body.m_basis = build_G(Quaternion(unit_normal[0], unit_normal[1], unit_normal[2], unit_normal[3]));

    for (ssize_t index = 0; index < 3; ++index)
    {
        body.m_factor[index * NT + index] = matrix(base + index, base + index);
    }

    Matrix34 projected_mass;
    double mass_scale = 0.0, asymmetry = 0.0;
    for (ssize_t index = 0; index < 4; ++index)
    {
        double const * const row = matrix.vptr(base + 3 + index, base + 3);
        for (ssize_t inner = 0; inner < 4; ++inner)
        {
            mass_scale = std::max(mass_scale, std::abs(row[inner]));
            asymmetry = std::max(asymmetry, std::abs(row[inner] - matrix(base + 3 + inner, base + 3 + index)));
        }
        for (ssize_t inner = 0; inner < 3; ++inner)
        {
            projected_mass(inner, index) = std::inner_product(row, row + 4, &body.m_basis(inner, 0), 0.0);
        }
    }

    if (asymmetry > 16.0 * EPS * mass_scale)
    {
        throw std::invalid_argument("solve_schur: asymmetric rotational mass");
    }

    for (ssize_t index = 0; index < 3; ++index)
    {
        double const * const tangent = &body.m_basis(index, 0);
        for (ssize_t inner = 0; inner <= index; ++inner)
        {
            body.m_factor[(index + 3) * NT + inner + 3] = std::inner_product(tangent, tangent + 4, &projected_mass(inner, 0), 0.0);
        }
    }

    if (!cholesky(body.m_factor.data(), NT, 0.0))
    {
        throw std::runtime_error("solve_schur: singular or indefinite tangent mass");
    }
}

void whiten_load(BodyReduction const & body, SimpleArray<double> const & matrix, double const * load, double gamma, ssize_t base, double * particular, tangent_type & white_load)
{
    double const radial = gamma / body.m_normal_length;
    std::array<double, 4> residual;
    for (ssize_t index = 0; index < 4; ++index)
    {
        particular[index + 3] = body.m_normal[index] * radial;
    }
    for (ssize_t index = 0; index < 4; ++index)
    {
        double const * const row = matrix.vptr(base + 3 + index, base + 3);
        residual[index] = load[index + 3] - std::inner_product(row, row + 4, particular + 3, 0.0);
    }
    std::copy_n(load, 3, white_load.begin());
    for (ssize_t index = 0; index < 3; ++index)
    {
        double projected = 0.0;
        for (ssize_t inner = 0; inner < 4; ++inner)
        {
            projected += body.m_basis(index, inner) * residual[inner];
        }
        white_load[index + 3] = projected;
    }
    forward(body.m_factor.data(), NT, white_load.data());
}

/**
 * Pivoted QR of W^T reveals dependent joint rows and factors the Schur
 * complement without forming its Gram matrix. The reflectors recover W^T
 * lambda without cancellation between large multipliers.
 */
void solve_square_root(std::span<BodyReduction const> bodies, std::span<tangent_type> white_loads, double const * scales, double * lambda, ssize_t nj)
{
    ssize_t const width = NT * static_cast<ssize_t>(bodies.size());
    auto qr = zero_matrix(nj, width);
    for (size_t body_index = 0; body_index < bodies.size(); ++body_index)
    {
        BodyReduction const & body = bodies[body_index];
        for (ssize_t index = 0; index < body.m_count; ++index)
        {
            JointBlock const & joint = body.m_joints[index];
            std::transform(joint.m_white.begin(), joint.m_white.end(), qr.vptr(joint.m_row, body_index * NT), [scale = scales[joint.m_row]](double value)
                           { return value / scale; });
        }
    }

    joint_vector_type diagonal, reflect;
    std::array<ssize_t, MAX_JOINTS> order;
    std::iota(order.begin(), order.begin() + nj, 0);
    for (ssize_t index = 0; index < nj; ++index)
    {
        ssize_t pivot = index;
        double norm_sq = 0.0;
        for (ssize_t inner = index; inner < nj; ++inner)
        {
            double const * const col = qr.vptr(inner, 0);
            double const candidate = std::inner_product(col + index, col + width, col + index, 0.0);
            if (candidate > norm_sq)
            {
                norm_sq = candidate;
                pivot = inner;
            }
        }
        double const norm = std::sqrt(norm_sq);
        if (!(norm > 8.0 * width * EPS))
        {
            throw std::runtime_error("solve_schur: dependent joint rows");
        }
        double * const reflector = qr.vptr(index, 0);
        if (pivot != index)
        {
            std::swap_ranges(reflector, reflector + width, qr.vptr(pivot, 0));
            std::swap(lambda[index], lambda[pivot]);
            std::swap(order[index], order[pivot]);
        }
        diagonal[index] = -std::copysign(norm, reflector[index]);
        reflector[index] -= diagonal[index];
        reflect[index] = 2.0 / std::inner_product(reflector + index, reflector + width, reflector + index, 0.0);
        for (ssize_t inner = index + 1; inner < nj; ++inner)
        {
            double * const col = qr.vptr(inner, 0);
            double const weight = reflect[index] * std::inner_product(reflector + index, reflector + width, col + index, 0.0);
            for (ssize_t component = index; component < width; ++component)
            {
                col[component] -= weight * reflector[component];
            }
        }
        lambda[index] = (lambda[index] - std::inner_product(reflector, reflector + index, lambda, 0.0)) / diagonal[index];
    }

    std::array<double, MAX_JOINTS> correction{};
    std::copy_n(lambda, nj, correction.begin());
    for (ssize_t index = nj; index-- > 0;)
    {
        lambda[index] /= diagonal[index];
        double const * const reflector = qr.vptr(index, 0);
        for (ssize_t inner = 0; inner < index; ++inner)
        {
            lambda[inner] -= reflector[inner] * lambda[index];
        }
        double const weight = reflect[index] * std::inner_product(reflector + index, reflector + width, correction.data() + index, 0.0);
        for (ssize_t component = index; component < width; ++component)
        {
            correction[component] -= weight * reflector[component];
        }
    }
    for (size_t body_index = 0; body_index < bodies.size(); ++body_index)
    {
        for (ssize_t component = 0; component < NT; ++component)
        {
            white_loads[body_index][component] -= correction[body_index * NT + component];
        }
    }
    std::copy_n(lambda, nj, correction.begin());
    for (ssize_t index = 0; index < nj; ++index)
    {
        lambda[order[index]] = correction[index];
    }
}

bool factor_joints(SimpleArray<double> const & matrix, std::span<BodyReduction> bodies, SimpleArray<double> & schur, joint_vector_type & scales)
{
    ssize_t const joint_start = (static_cast<ssize_t>(bodies.size()) + 2) * NQ;
    ssize_t const nj = nrow(schur), norm_start = joint_start + nj;
    joint_vector_type raw_max{}, tangent_max{};
    for (size_t body_index = 0; body_index < bodies.size(); ++body_index)
    {
        BodyReduction & body = bodies[body_index];
        ssize_t const base = (static_cast<ssize_t>(body_index) + 1) * NQ, norm_row = norm_start + body_index;
        reduce_body(body, matrix, base, norm_row);
        for (ssize_t index = 0; index < nj; ++index)
        {
            double const * const row = matrix.vptr(joint_start + index, base);
            if (std::all_of(row, row + NQ, zero))
            {
                continue;
            }
            JointBlock & joint = body.m_joints[body.m_count++];
            joint.m_row = index;
            std::copy_n(row, 3, joint.m_white.begin());
            for (ssize_t component = 0; component < 3; ++component)
            {
                joint.m_white[component + 3] = std::inner_product(row + 3, row + 7, &body.m_basis(component, 0), 0.0);
            }
            for (double const * entry = row; entry < row + NQ; ++entry)
            {
                raw_max[index] = std::max(raw_max[index], std::abs(*entry));
            }
            for (double entry : joint.m_white)
            {
                tangent_max[index] = std::max(tangent_max[index], std::abs(entry));
            }
            forward(body.m_factor.data(), NT, joint.m_white.data());
            for (ssize_t inner = 0; inner < body.m_count; ++inner)
            {
                JointBlock const & peer = body.m_joints[inner];
                schur(index, peer.m_row) += std::inner_product(joint.m_white.begin(), joint.m_white.end(), peer.m_white.begin(), 0.0);
            }
        }
    }

    for (ssize_t index = 0; index < nj; ++index)
    {
        scales[index] = std::sqrt(schur(index, index));
        if (!(tangent_max[index] > 8.0 * EPS * raw_max[index]) || !(scales[index] > 0.0) || !finite(scales[index]))
        {
            throw std::runtime_error("solve_schur: singular projected joint row");
        }
        for (ssize_t inner = 0; inner < index; ++inner)
        {
            schur(index, inner) = schur(index, inner) / scales[index] / scales[inner];
        }
        schur(index, index) = 1.0;
    }
    // For whitened joint rows W = J Z L^-T, solve W W^T lambda = J v_free - gamma.
    return cholesky(schur.data(), nj, std::sqrt(EPS));
}

SimpleArray<double> solve_reduced(SimpleArray<double> const & matrix, SimpleArray<double> const & rhs, std::span<BodyReduction const> bodies, SimpleArray<double> const & schur, joint_vector_type const & scales, bool have_cholesky)
{
    ssize_t const ndof = (static_cast<ssize_t>(bodies.size()) + 1) * NQ, joint_start = ndof + NQ;
    ssize_t const nj = nrow(schur), norm_start = joint_start + nj;
    auto out = zero_vector(nrow(matrix));
    std::copy_n(rhs.data() + ndof, NQ, out.data());
    double * const lambda = out.data() + joint_start;
    for (ssize_t index = 0; index < nj; ++index)
    {
        double const * const joint = matrix.vptr(joint_start + index, 0);
        lambda[index] = std::inner_product(joint, joint + NQ, out.data(), -rhs[joint_start + index]);
    }

    std::array<tangent_type, MAX_BODIES - 1> white_loads;
    for (size_t body_index = 0; body_index < bodies.size(); ++body_index)
    {
        BodyReduction const & body = bodies[body_index];
        ssize_t const base = (static_cast<ssize_t>(body_index) + 1) * NQ;
        double * const particular = out.data() + base;
        whiten_load(body, matrix, rhs.data() + base, rhs[norm_start + body_index], base, particular, white_loads[body_index]);
        for (ssize_t index = 0; index < body.m_count; ++index)
        {
            JointBlock const & joint = body.m_joints[index];
            double const * const rotation = matrix.vptr(joint_start + joint.m_row, base + 3);
            lambda[joint.m_row] += std::inner_product(rotation, rotation + 4, particular + 3, 0.0) +
                                   std::inner_product(joint.m_white.begin(), joint.m_white.end(), white_loads[body_index].begin(), 0.0);
        }
    }
    for (ssize_t index = 0; index < nj; ++index)
    {
        lambda[index] /= scales[index];
    }
    if (have_cholesky)
    {
        forward(schur.data(), nj, lambda);
        backward(schur.data(), nj, lambda);
        for (size_t body_index = 0; body_index < bodies.size(); ++body_index)
        {
            BodyReduction const & body = bodies[body_index];
            for (ssize_t index = 0; index < body.m_count; ++index)
            {
                JointBlock const & joint = body.m_joints[index];
                double const multiplier = lambda[joint.m_row] / scales[joint.m_row];
                for (ssize_t component = 0; component < NT; ++component)
                {
                    white_loads[body_index][component] -= joint.m_white[component] * multiplier;
                }
            }
        }
    }
    else
    {
        solve_square_root(bodies, std::span(white_loads.data(), bodies.size()), scales.data(), lambda, nj);
    }
    for (ssize_t index = 0; index < nj; ++index)
    {
        lambda[index] /= scales[index];
    }

    for (size_t body_index = 0; body_index < bodies.size(); ++body_index)
    {
        BodyReduction const & body = bodies[body_index];
        tangent_type & white_load = white_loads[body_index];
        ssize_t const base = (static_cast<ssize_t>(body_index) + 1) * NQ;
        double * const motion = out.data() + base;
        backward(body.m_factor.data(), NT, white_load.data());
        std::copy_n(white_load.begin(), 3, motion);
        for (ssize_t index = 0; index < 4; ++index)
        {
            for (ssize_t inner = 0; inner < 3; ++inner)
            {
                motion[index + 3] += body.m_basis(inner, index) * white_load[inner + 3];
            }
        }
        // The radial projection of the uneliminated body equation gives its normalization reaction.
        double reaction = 0.0;
        for (ssize_t index = 0; index < 4; ++index)
        {
            ssize_t const row = base + 3 + index;
            double const * const mass = matrix.vptr(row, base + 3);
            double residual = rhs[row] - std::inner_product(mass, mass + 4, motion + 3, 0.0);
            for (ssize_t inner = 0; inner < body.m_count; ++inner)
            {
                ssize_t const joint = body.m_joints[inner].m_row;
                residual -= matrix(joint_start + joint, row) * lambda[joint];
            }
            reaction += body.m_normal[index] * residual;
        }
        out[norm_start + body_index] = reaction / body.m_normal_length;
    }
    for (ssize_t index = 0; index < NQ; ++index)
    {
        double const * const mass = matrix.vptr(index, 0);
        double reaction = rhs[index] - std::inner_product(mass, mass + NQ, out.data(), 0.0);
        for (ssize_t inner = 0; inner < nj; ++inner)
        {
            reaction -= matrix(joint_start + inner, index) * lambda[inner];
        }
        out[ndof + index] = reaction;
    }
    if (!std::all_of(out.begin(), out.end(), finite))
    {
        throw std::runtime_error("solve_schur: non-finite solution");
    }
    return out;
}

answers_type factor_and_solve(SimpleArray<double> const & matrix, std::span<SimpleArray<double> const> rhs, uint32_t nbody)
{
    if (nbody == 0 || nbody > MAX_BODIES || matrix.ndim() != 2 ||
        matrix.shape(0) != matrix.shape(1) || !matrix.is_c_contiguous() || matrix.nghost() != 0)
    {
        throw std::invalid_argument("solve_schur: invalid KKT shape or body count");
    }
    ssize_t const ndof = nbody * NQ, joint_start = ndof + NQ;
    ssize_t const norm_start = nrow(matrix) - (nbody - 1), nj = norm_start - joint_start;
    for (auto const & column : rhs)
    {
        if (column.ndim() != 1 || matrix.shape(0) != column.shape(0) ||
            !column.is_c_contiguous() || column.nghost() != 0)
        {
            throw std::invalid_argument("solve_schur: invalid KKT shape or body count");
        }
        if (nj < 0 || nj > NT * (nbody - 1) || !std::all_of(column.begin(), column.end(), finite))
        {
            throw std::invalid_argument("solve_schur: invalid KKT constraint count or right-hand side");
        }
    }
    validate_layout(matrix, ndof, norm_start);

    std::array<BodyReduction, MAX_BODIES - 1> workspace;
    std::span bodies(workspace.data(), nbody - 1);
    auto schur = zero_matrix(nj, nj);
    joint_vector_type scales;
    bool const have_cholesky = factor_joints(matrix, bodies, schur, scales);

    answers_type answers;
    for (size_t index = 0; index < rhs.size(); ++index)
    {
        answers[index].emplace(solve_reduced(matrix, rhs[index], bodies, schur, scales, have_cholesky));
    }
    return answers;
}

} /* end namespace */

SimpleArray<double> solve_schur(SimpleArray<double> const & matrix, SimpleArray<double> const & rhs, uint32_t nbody)
{
    auto answers = factor_and_solve(matrix, std::span(&rhs, 1), nbody);
    return std::move(*answers[0]);
}

void solve_schur_batch(SimpleArray<double> const & matrix, std::span<SimpleArray<double> const> rhs, std::span<SimpleArray<double>> out, uint32_t nbody)
{
    if (rhs.empty() || rhs.size() > MAX_RHS || out.size() != rhs.size())
    {
        throw std::invalid_argument("solve_schur_batch: expected 1 to 5 right-hand sides and matching outputs");
    }
    auto answers = factor_and_solve(matrix, rhs, nbody);
    for (size_t index = 0; index < out.size(); ++index)
    {
        out[index] = std::move(*answers[index]);
    }
}

} /* end namespace solvcon::multibody::track */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
