#pragma once

/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * Kinematic joints and drivers between two bodies (Haug Ch. 9).
 *
 * @ingroup group_numerics
 */

#include <solvcon/multibody/Body.hpp>
#include <solvcon/multibody/DriveFunction.hpp>
#include <solvcon/multibody/Math.hpp>
#include <solvcon/multibody/kinematics.hpp>

#include <solvcon/buffer/buffer.hpp>

#include <cstdint>
#include <memory>

namespace solvcon
{

namespace multibody
{

/**
 * Constraint rows Phi(q, t) = 0 between body i and body j.
 *
 * Basic joints (number of rows in parentheses): 0 spherical (3), 1 revolute
 * (5), 2 prismatic (5), 6 distance (1).
 *
 * Drivers (Haug Sec. 9.5), one row each, with C(t) from the drive function:
 * - 8 absolute coordinate: u . (r_i^P - r_j^P) - C(t), u = a_i (global, fixed);
 * - 10 relative translation: h_i . (r_j^P - r_i^P) - C(t), h_i = A_i a_i.
 *
 * Composite joints (Haug Sec. 9.4.4-9.4.5) from basic constraint rows: 13
 * revolute-spherical (2), 17 strut (2).  The coupler length is the distance
 * argument, or the construction pose if it is not positive.
 *
 * The constructor throws std::invalid_argument for any other type number.
 *
 * The Jacobian blocks are nc-by-7 on [r, p] of each body.  The velocity form
 * is [Phi_r, 2 Phi_pi E] with the global virtual rotation pi (Haug Sec. 9.6);
 * the position form is the full derivative dPhi/d[r, p] for Newton-Raphson.
 */
class Joint
    : public std::enable_shared_from_this<Joint>
{

public:

    /**
     * @param type  Joint type (see the class description).
     * @param pi, pj  Joint points in the body frames of body i and body j.
     * @param qi, qj  Additional points or directions in the body frames.
     * @param ai, aj  Joint axes in the body frames.
     * @param distance  Length of the distance and composite joints.
     * @param drive  C(t) of the drivers.
     */
    Joint(uint32_t type, Vector3 const & pi, Vector3 const & pj, Vector3 const & qi, Vector3 const & qj, Vector3 const & ai, Vector3 const & aj, BodyPtr body_i, BodyPtr body_j, double distance = 0.0, DriveFunction drive = DriveFunction());
    Joint(Joint const &) = delete;
    Joint(Joint &&) = delete;
    Joint & operator=(Joint const &) = delete;
    Joint & operator=(Joint &&) = delete;
    ~Joint() = default;

    /**
     * Reconstruct the joint in a new assembly at its design pose.
     * @param body_i Replacement for body i.
     * @param body_j Replacement for body j.
     * @return A new joint bound to the replacement bodies.
     */
    std::shared_ptr<Joint> rebind(BodyPtr body_i, BodyPtr body_j) const;

    /// Evaluate the rows at the current body states and time.
    void update();
    void set_time(double t) { m_time = t; }

    uint32_t type() const { return m_type; }
    uint32_t nconstraints() const { return m_nc; }
    bool is_driver() const { return m_type == 8 || m_type == 10; }
    /// dPhi/dC of the drivers 8 and 10 (for sweep sensitivities).  Throws for other types.
    double drive_sensitivity() const;
    DriveFunction & drive() { return m_drive; }
    BodyPtr const & body_i() const { return m_body_i; }
    BodyPtr const & body_j() const { return m_body_j; }

    /// Joint points in the body frames.
    Vector3 const & point_i() const { return m_pi; }
    Vector3 const & point_j() const { return m_pj; }
    /// A_i p_i and A_j p_j: global arms from the centers of mass to the joint points.
    Vector3 const & arm_i() const { return m_arm_i; }
    Vector3 const & arm_j() const { return m_arm_j; }

    /// @name Rows at the last update(); vectors have nc elements.
    ///@{
    SimpleArray<double> const & constraint() const { return m_constraint; }
    SimpleArray<double> const & gamma() const { return m_gamma; }
    /// Explicit time derivative Phi_t.
    SimpleArray<double> const & ct() const { return m_ct; }
    /// Velocity-form Jacobian blocks (nc-by-7).
    SimpleArray<double> const & jacobian_i() const { return m_cq_i; }
    SimpleArray<double> const & jacobian_j() const { return m_cq_j; }
    /// Angular Jacobian blocks in the global virtual rotation (nc-by-3).
    SimpleArray<double> const & jacobian_omega_i() const { return m_cq_omega_i; }
    SimpleArray<double> const & jacobian_omega_j() const { return m_cq_omega_j; }
    /// Position-form Jacobian blocks (nc-by-7), computed by the call.
    SimpleArray<double> const & position_jacobian_i();
    SimpleArray<double> const & position_jacobian_j();
    ///@}

private:

    // One basic constraint row of a composite joint (types 13 and 17).
    struct Prim
    {
        enum class Kind
        {
            Dot2,
            Dist
        };
        Kind kind = Kind::Dot2;
        Vector3 x_l; ///< Body-fixed vector in the frame of body xb.
        int32_t xb = 0; ///< 0 for body i, 1 for body j.
    }; /* end struct Prim */

    void build_constraint();
    void build_jacobian();
    void build_gamma();
    void build_ct();

    void build_composite();
    void composite_init();
    void composite_constraint();
    void composite_jacobian();
    void composite_gamma(Vector3 const & d_dot, Vector3 const & gamma_pos);
    void composite_position(int32_t body, SimpleArray<double> & out) const;

    Vector3 global_i(Vector3 const & local) const { return transpose_mul(m_tbi_i, local); }
    Vector3 global_j(Vector3 const & local) const { return transpose_mul(m_tbi_j, local); }
    Vector3 global_of(int32_t body, Vector3 const & local) const { return (body == 0) ? global_i(local) : global_j(local); }

    uint32_t m_type;
    uint32_t m_nc;
    BodyPtr m_body_i;
    BodyPtr m_body_j;

    // Construction data in the body frames.
    Vector3 m_pi;
    Vector3 m_pj;
    Vector3 m_qi;
    Vector3 m_qj;
    Vector3 m_ai;
    Vector3 m_aj;
    // Unit vectors perpendicular to a_i and a_j; they rotate with their bodies.
    Vector3 m_fi_local;
    Vector3 m_gi_local;
    Vector3 m_fj_local;
    Vector3 m_gj_local;
    // Prismatic rotation lock: g axis of a body-j frame equal to the frame of
    // body i at construction, so f_i . g_lock = 0 at the initial relative rotation.
    Vector3 m_gj_lock_local;

    // Global quantities at the last update().
    Matrix3 m_tbi_i;
    Matrix3 m_tbi_j;
    Vector3 m_ri; ///< Position of body i.
    Vector3 m_rj; ///< Position of body j.
    Vector3 m_wi; ///< Angular velocity of body i.
    Vector3 m_wj; ///< Angular velocity of body j.
    Vector3 m_arm_i;
    Vector3 m_arm_j;
    Vector3 m_d; ///< d = r_i^P - r_j^P.
    Vector3 m_hi; ///< A_i a_i.
    Vector3 m_fi;
    Vector3 m_gi;
    Vector3 m_fj;
    Vector3 m_gj;
    Vector3 m_gj_lock;

    double m_time = 0.0;
    // Distance and coupler length.
    double m_dist_length;
    // C(t) of the drivers 8 and 10, evaluated at m_time in update().
    DriveFunction m_drive;
    double m_drive_c = 0.0;
    double m_drive_cd = 0.0;
    double m_drive_cdd = 0.0;
    Vector3 m_drive_u; ///< Type 8: fixed global direction.

    small_vector<Prim, 5> m_prims;
    bool m_composite_init_pending = false;

    SimpleArray<double> m_constraint;
    SimpleArray<double> m_gamma;
    SimpleArray<double> m_ct;
    SimpleArray<double> m_cq_i;
    SimpleArray<double> m_cq_j;
    SimpleArray<double> m_cq_omega_i;
    SimpleArray<double> m_cq_omega_j;
    SimpleArray<double> m_cq_pos_i;
    SimpleArray<double> m_cq_pos_j;

}; /* end class Joint */

using JointPtr = std::shared_ptr<Joint>;

} /* end namespace multibody */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
