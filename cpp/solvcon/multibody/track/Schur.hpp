#pragma once

/**
 * @file
 * Schur reduction for native multibody dynamics systems.
 * @ingroup group_numerics
 */

/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <cstdint>
#include <span>

#include <solvcon/buffer/buffer.hpp>

namespace solvcon::multibody::track
{

/**
 * Solve the native DynamicsSystem KKT for 1 to 16 bodies, including ground.
 * Moving-body mass must be positive definite on the quaternion tangent space.
 * The result contains all coordinates and multipliers in the input order.
 *
 * @param matrix Square, C-contiguous native KKT matrix without ghost entries.
 * @param rhs Finite, C-contiguous vector without ghosts matching the matrix size.
 * @param nbody Number of bodies, including ground.
 * @return Solution vector in native coordinate and multiplier order.
 * @throws std::invalid_argument for inputs outside the native layout.
 * @throws std::runtime_error for an indefinite mass or numerically singular reduction.
 */
SimpleArray<double> solve_schur(SimpleArray<double> const & matrix, SimpleArray<double> const & rhs, uint32_t nbody);

/**
 * Solve the same native KKT for 1 to 5 right-hand sides with a shared reduction.
 * The equally sized spans must not alias each other or the matrix. Each output
 * is replaced on success with the full result in the solve_schur input order.
 *
 * @param[in] matrix Square, C-contiguous native KKT matrix without ghost entries.
 * @param[in] rhs Right-hand side vectors, each satisfying solve_schur's contract.
 * @param[out] out Output arrays, one per right-hand side.
 * @param[in] nbody Number of bodies, including ground.
 * @throws std::invalid_argument for inputs outside the native layout.
 * @throws std::runtime_error for an indefinite mass or numerically singular reduction.
 */
void solve_schur_batch(SimpleArray<double> const & matrix, std::span<SimpleArray<double> const> rhs, std::span<SimpleArray<double>> out, uint32_t nbody);

} /* end namespace solvcon::multibody::track */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
