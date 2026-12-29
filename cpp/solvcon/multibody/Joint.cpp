/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/multibody/Joint.hpp>
#include <solvcon/multibody/linear.hpp>

#include <stdexcept>
#include <string>

namespace solvcon
{

namespace multibody
{

namespace
{

void set_row(SimpleArray<double> & a, ssize_t row, ssize_t col, Vector3 const & v)
{
    double * p = a.vptr(row, col);
    p[0] = v[0];
    p[1] = v[1];
    p[2] = v[2];
}

void add_row(SimpleArray<double> & a, ssize_t row, ssize_t col, Vector3 const & v)
{
    double * p = a.vptr(row, col);
    p[0] += v[0];
    p[1] += v[1];
    p[2] += v[2];
}

void set_row(SimpleArray<double> & a, ssize_t row, ssize_t col, Quaternion const & v)
{
    double * p = a.vptr(row, col);
    p[0] = v[0];
    p[1] = v[1];
    p[2] = v[2];
    p[3] = v[3];
}

Vector3 row3(SimpleArray<double> const & a, ssize_t row)
{
    double const * p = a.vptr(row, 0);
    return Vector3(p[0], p[1], p[2]);
}

void set_block(SimpleArray<double> & a, ssize_t row, ssize_t col, Matrix3 const & m)
{
    for (size_t i = 0; i < 3; ++i)
    {
        set_row(a, row + static_cast<ssize_t>(i), col, Vector3(m(i, 0), m(i, 1), m(i, 2)));
    }
}

// Rows 0-2 of the angular columns 3-6 of a position-form block.
void set_block(SimpleArray<double> & a, Matrix34 const & m, double scale)
{
    for (size_t i = 0; i < 3; ++i)
    {
        set_row(a, static_cast<ssize_t>(i), 3, Quaternion(scale * m(i, 0), scale * m(i, 1), scale * m(i, 2), scale * m(i, 3)));
    }
}

// Second-derivative terms of the basic constraints (Haug Table 9.4.1) with
// global vectors.  For a body-fixed vector X with the global angular velocity
// w, X_dot = w x X, and the non-acceleration part of X_ddot is w x (w x X).

// dot-1: Phi = X . Y, X on one body (angular velocity wx), Y on the other (wy).
double gamma_dot1(Vector3 const & x, Vector3 const & wx, Vector3 const & y, Vector3 const & wy)
{
    Vector3 const x_dot = cross(wx, x);
    Vector3 const y_dot = cross(wy, y);
    return -dot(cross(wx, x_dot), y) - 2.0 * dot(x_dot, y_dot) - dot(x, cross(wy, y_dot));
}

// dot-2: Phi = X . d, d = r_i^P - r_j^P.  gamma_pos is the gamma of d itself
// (the spherical rows), so the non-acceleration part of d_ddot is -gamma_pos.
double gamma_dot2(Vector3 const & x, Vector3 const & wx, Vector3 const & d, Vector3 const & d_dot, Vector3 const & gamma_pos)
{
    Vector3 const x_dot = cross(wx, x);
    return -dot(cross(wx, x_dot), d) - 2.0 * dot(x_dot, d_dot) + dot(x, gamma_pos);
}

uint32_t rows_of_type(uint32_t type)
{
    switch (type)
    {
    case 0: return 3;
    case 6:
    case 8:
    case 10: return 1;
    case 13:
    case 17: return 2;
    case 1:
    case 2: return 5;
    default:
        throw std::invalid_argument("Joint: unsupported joint type " + std::to_string(type) +
                                    "; supported types are 0 (spherical), 1 (revolute), 2 (prismatic), 6 (distance), "
                                    "8 (absolute driver), 10 (translational driver), 13 (revolute-spherical), 17 (strut)");
    }
}

} /* end namespace */

Joint::Joint(uint32_t type, Vector3 const & pi, Vector3 const & pj, Vector3 const & qi, Vector3 const & qj, Vector3 const & ai, Vector3 const & aj, BodyPtr body_i, BodyPtr body_j, double distance, DriveFunction drive)
    : m_type(type)
    , m_nc(rows_of_type(type))
    , m_body_i(std::move(body_i))
    , m_body_j(std::move(body_j))
    , m_pi(pi)
    , m_pj(pj)
    , m_qi(qi)
    , m_qj(qj)
    , m_ai(ai)
    , m_aj(aj)
    , m_tbi_i(Matrix3::identity())
    , m_tbi_j(Matrix3::identity())
    , m_dist_length(distance)
    , m_drive(std::move(drive))
{
    auto const nc = static_cast<ssize_t>(m_nc);
    m_constraint = zero_vector(nc);
    m_gamma = zero_vector(nc);
    m_ct = zero_vector(nc);
    m_cq_i = zero_matrix(nc, 7);
    m_cq_j = zero_matrix(nc, 7);
    m_cq_omega_i = zero_matrix(nc, 3);
    m_cq_omega_j = zero_matrix(nc, 3);
    m_cq_pos_i = zero_matrix(nc, 7);
    m_cq_pos_j = zero_matrix(nc, 7);

    perpendicular_frame(normalized(m_ai), m_fi_local, m_gi_local);
    perpendicular_frame(normalized(m_aj), m_fj_local, m_gj_local);
    m_drive_u = normalized(m_ai);
    if (m_type == 13 || m_type == 17)
    {
        build_composite();
    }

    // Prismatic rotation lock: map the f axis of body i into body j at the
    // construction pose and remove its component along a_j.
    if (m_type == 2)
    {
        Vector3 const aj_l = normalized(m_aj);
        Vector3 f_in_j = m_body_j->tbi() * transpose_mul(m_body_i->tbi(), m_fi_local);
        f_in_j -= dot(f_in_j, aj_l) * aj_l;
        if (norm(f_in_j) < 1e-9)
        {
            throw std::invalid_argument("Joint: prismatic axes of body i and body j are not "
                                        "parallel at construction");
        }
        f_in_j = normalized(f_in_j);
        m_gj_lock_local = cross(aj_l, f_in_j);
    }

    update();

    if (m_type == 6 && m_dist_length <= 0.0)
    {
        m_dist_length = norm(m_d);
    }
}

JointPtr Joint::rebind(BodyPtr body_i, BodyPtr body_j) const
{
    return std::make_shared<Joint>(m_type, m_pi, m_pj, m_qi, m_qj, m_ai, m_aj, std::move(body_i), std::move(body_j), m_dist_length, m_drive);
}

void Joint::update()
{
    m_tbi_i = m_body_i->tbi();
    m_tbi_j = m_body_j->tbi();
    m_wi = m_body_i->angular_velocity();
    m_wj = m_body_j->angular_velocity();
    m_arm_i = global_i(m_pi);
    m_arm_j = global_j(m_pj);
    m_ri = m_body_i->position();
    m_rj = m_body_j->position();
    m_d = m_ri + m_arm_i - m_rj - m_arm_j;
    m_hi = global_i(m_ai);
    m_fi = global_i(m_fi_local);
    m_gi = global_i(m_gi_local);
    m_fj = global_j(m_fj_local);
    m_gj = global_j(m_gj_local);
    m_gj_lock = global_j(m_gj_lock_local);

    if (is_driver())
    {
        m_drive.eval(m_time, m_drive_c, m_drive_cd, m_drive_cdd);
    }
    if (m_composite_init_pending)
    {
        composite_init();
    }

    build_constraint();
    build_jacobian();
    build_gamma();
    build_ct();
}

void Joint::build_constraint()
{
    if (!m_prims.empty())
    {
        composite_constraint();
        return;
    }
    Vector3 const & d = m_d;
    SimpleArray<double> & c = m_constraint;
    switch (m_type)
    {
    case 0:
        c[0] = d[0];
        c[1] = d[1];
        c[2] = d[2];
        break;
    case 1:
        c[0] = d[0];
        c[1] = d[1];
        c[2] = d[2];
        c[3] = dot(m_hi, m_fj);
        c[4] = dot(m_hi, m_gj);
        break;
    case 2:
        c[0] = dot(m_fi, d);
        c[1] = dot(m_gi, d);
        c[2] = dot(m_hi, m_fj);
        c[3] = dot(m_hi, m_gj);
        c[4] = dot(m_fi, m_gj_lock); // rotation about the slide axis
        break;
    case 6: c[0] = 0.5 * (dot(d, d) - m_dist_length * m_dist_length); break;
    case 8: c[0] = dot(m_drive_u, d) - m_drive_c; break;
    // d = r_i^P - r_j^P, so h_i . (r_j^P - r_i^P) = -h_i . d.
    case 10: c[0] = -dot(m_hi, d) - m_drive_c; break;
    default: break;
    }
}

void Joint::build_jacobian()
{
    m_cq_i.fill(0.0);
    m_cq_j.fill(0.0);
    m_cq_omega_i.fill(0.0);
    m_cq_omega_j.fill(0.0);

    Vector3 const & d = m_d;
    if (m_type == 0 || m_type == 1)
    {
        set_block(m_cq_i, 0, 0, Matrix3::identity());
        set_block(m_cq_j, 0, 0, -1.0 * Matrix3::identity());
        set_block(m_cq_omega_i, 0, 0, -1.0 * skew(m_arm_i));
        set_block(m_cq_omega_j, 0, 0, skew(m_arm_j));
    }
    switch (m_type)
    {
    case 1:
    {
        Vector3 const hi_x_fj = cross(m_hi, m_fj);
        Vector3 const hi_x_gj = cross(m_hi, m_gj);
        set_row(m_cq_omega_i, 3, 0, hi_x_fj);
        set_row(m_cq_omega_j, 3, 0, -hi_x_fj);
        set_row(m_cq_omega_i, 4, 0, hi_x_gj);
        set_row(m_cq_omega_j, 4, 0, -hi_x_gj);
        break;
    }
    case 2:
    {
        set_row(m_cq_i, 0, 0, m_fi);
        set_row(m_cq_i, 1, 0, m_gi);
        set_row(m_cq_j, 0, 0, -m_fi);
        set_row(m_cq_j, 1, 0, -m_gi);
        set_row(m_cq_omega_i, 0, 0, cross(m_arm_i, m_fi) + cross(m_fi, d));
        set_row(m_cq_omega_j, 0, 0, -cross(m_arm_j, m_fi));
        set_row(m_cq_omega_i, 1, 0, cross(m_arm_i, m_gi) + cross(m_gi, d));
        set_row(m_cq_omega_j, 1, 0, -cross(m_arm_j, m_gi));
        Vector3 const hi_x_fj = cross(m_hi, m_fj);
        Vector3 const hi_x_gj = cross(m_hi, m_gj);
        Vector3 const fi_x_gl = cross(m_fi, m_gj_lock);
        set_row(m_cq_omega_i, 2, 0, hi_x_fj);
        set_row(m_cq_omega_j, 2, 0, -hi_x_fj);
        set_row(m_cq_omega_i, 3, 0, hi_x_gj);
        set_row(m_cq_omega_j, 3, 0, -hi_x_gj);
        set_row(m_cq_omega_i, 4, 0, fi_x_gl);
        set_row(m_cq_omega_j, 4, 0, -fi_x_gl);
        break;
    }
    case 6:
        set_row(m_cq_i, 0, 0, d);
        set_row(m_cq_j, 0, 0, -d);
        set_row(m_cq_omega_i, 0, 0, transpose_mul(skew(m_arm_i), -d));
        set_row(m_cq_omega_j, 0, 0, transpose_mul(skew(m_arm_j), d));
        break;
    case 8:
        set_row(m_cq_i, 0, 0, m_drive_u);
        set_row(m_cq_j, 0, 0, -m_drive_u);
        set_row(m_cq_omega_i, 0, 0, cross(m_arm_i, m_drive_u));
        set_row(m_cq_omega_j, 0, 0, -cross(m_arm_j, m_drive_u));
        break;
    case 10:
        set_row(m_cq_i, 0, 0, -m_hi);
        set_row(m_cq_j, 0, 0, m_hi);
        set_row(m_cq_omega_i, 0, 0, cross(m_hi, m_arm_i - d));
        set_row(m_cq_omega_j, 0, 0, cross(m_arm_j, m_hi));
        break;
    default: break;
    }
    if (!m_prims.empty())
    {
        composite_jacobian();
    }

    // The rows use global virtual rotations, so Phi_p = 2 Phi_pi E (Haug Sec. 9.6).
    Matrix34 const e_i = build_E(m_body_i->quaternion());
    Matrix34 const e_j = build_E(m_body_j->quaternion());
    for (ssize_t k = 0; k < static_cast<ssize_t>(m_nc); ++k)
    {
        set_row(m_cq_i, k, 3, 2.0 * transpose_mul(e_i, row3(m_cq_omega_i, k)));
        set_row(m_cq_j, k, 3, 2.0 * transpose_mul(e_j, row3(m_cq_omega_j, k)));
    }
}

void Joint::build_gamma()
{
    // Gamma in the angular-velocity form first, then the Euler-parameter
    // correction gamma_p = gamma_omega - 2 Phi_pi E(p_dot) p_dot per body.
    m_gamma.fill(0.0);
    SimpleArray<double> & g = m_gamma;

    Vector3 const & wi = m_wi;
    Vector3 const & wj = m_wj;
    Vector3 const wi_x_arm_i = cross(wi, m_arm_i);
    Vector3 const wj_x_arm_j = cross(wj, m_arm_j);
    Vector3 const gamma_pos = -cross(wi, wi_x_arm_i) + cross(wj, wj_x_arm_j);
    Vector3 const & d = m_d;
    Vector3 const d_dot = m_body_i->velocity() + wi_x_arm_i - m_body_j->velocity() - wj_x_arm_j;

    switch (m_type)
    {
    case 0:
        g[0] = gamma_pos[0];
        g[1] = gamma_pos[1];
        g[2] = gamma_pos[2];
        break;
    case 1:
        g[0] = gamma_pos[0];
        g[1] = gamma_pos[1];
        g[2] = gamma_pos[2];
        g[3] = gamma_dot1(m_hi, wi, m_fj, wj);
        g[4] = gamma_dot1(m_hi, wi, m_gj, wj);
        break;
    case 2:
        g[0] = gamma_dot2(m_fi, wi, d, d_dot, gamma_pos);
        g[1] = gamma_dot2(m_gi, wi, d, d_dot, gamma_pos);
        g[2] = gamma_dot1(m_hi, wi, m_fj, wj);
        g[3] = gamma_dot1(m_hi, wi, m_gj, wj);
        g[4] = gamma_dot1(m_fi, wi, m_gj_lock, wj);
        break;
    case 6: g[0] = -dot(d_dot, d_dot) + dot(d, gamma_pos); break;
    case 8: g[0] = dot(m_drive_u, gamma_pos) + m_drive_cdd; break;
    case 10:
    {
        Vector3 const hi_dot = cross(wi, m_hi);
        Vector3 const hi_dd = cross(wi, hi_dot);
        g[0] = dot(hi_dd, d) + 2.0 * dot(hi_dot, d_dot) - dot(m_hi, gamma_pos) + m_drive_cdd;
        break;
    }
    default: break;
    }
    if (!m_prims.empty())
    {
        composite_gamma(d_dot, gamma_pos);
    }

    // E is linear in p, so E_dot = E(p_dot).
    Quaternion const & pdot_i = m_body_i->p_dot();
    Quaternion const & pdot_j = m_body_j->p_dot();
    Matrix34 const edot_i = build_E(pdot_i);
    Matrix34 const edot_j = build_E(pdot_j);
    for (ssize_t k = 0; k < static_cast<ssize_t>(m_nc); ++k)
    {
        g[k] -= 2.0 * dot(transpose_mul(edot_i, row3(m_cq_omega_i, k)), pdot_i);
    }
    for (ssize_t k = 0; k < static_cast<ssize_t>(m_nc); ++k)
    {
        g[k] -= 2.0 * dot(transpose_mul(edot_j, row3(m_cq_omega_j, k)), pdot_j);
    }
}

void Joint::build_ct()
{
    m_ct.fill(0.0);
    if (m_type == 8 || m_type == 10)
    {
        m_ct[0] = -m_drive_cd;
    }
}

double Joint::drive_sensitivity() const
{
    if (m_type == 8 || m_type == 10)
    {
        return -1.0;
    }
    throw std::logic_error("Joint::drive_sensitivity: joint type " + std::to_string(m_type) + " is not a driver");
}

SimpleArray<double> const & Joint::position_jacobian_i()
{
    // The translational columns are the same as the velocity form.
    std::copy(m_cq_i.begin(), m_cq_i.end(), m_cq_pos_i.begin());
    SimpleArray<double> & out = m_cq_pos_i;
    if (!m_prims.empty())
    {
        composite_position(0, out);
        return out;
    }
    for (ssize_t k = 0; k < static_cast<ssize_t>(m_nc); ++k)
    {
        set_row(out, k, 3, Quaternion());
    }

    Quaternion const & p = m_body_i->quaternion();
    Vector3 const & d = m_d;
    switch (m_type)
    {
    case 0: set_block(out, build_Abar(p, m_pi), 1.0); break;
    case 1:
    {
        set_block(out, build_Abar(p, m_pi), 1.0);
        Matrix34 const ab = build_Abar(p, m_ai);
        set_row(out, 3, 3, transpose_mul(ab, m_fj));
        set_row(out, 4, 3, transpose_mul(ab, m_gj));
        break;
    }
    case 2:
    {
        Matrix34 const ab_pi = build_Abar(p, m_pi);
        Matrix34 const ab_fi = build_Abar(p, m_fi_local);
        Matrix34 const ab_gi = build_Abar(p, m_gi_local);
        Matrix34 const ab_ai = build_Abar(p, m_ai);
        set_row(out, 0, 3, transpose_mul(ab_fi, d) + transpose_mul(ab_pi, m_fi));
        set_row(out, 1, 3, transpose_mul(ab_gi, d) + transpose_mul(ab_pi, m_gi));
        set_row(out, 2, 3, transpose_mul(ab_ai, m_fj));
        set_row(out, 3, 3, transpose_mul(ab_ai, m_gj));
        set_row(out, 4, 3, transpose_mul(ab_fi, m_gj_lock));
        break;
    }
    case 6: set_row(out, 0, 3, transpose_mul(build_Abar(p, m_pi), d)); break;
    case 8: set_row(out, 0, 3, transpose_mul(build_Abar(p, m_pi), m_drive_u)); break;
    case 10: set_row(out, 0, 3, -(transpose_mul(build_Abar(p, m_ai), d) + transpose_mul(build_Abar(p, m_pi), m_hi))); break;
    default: break;
    }
    return out;
}

SimpleArray<double> const & Joint::position_jacobian_j()
{
    std::copy(m_cq_j.begin(), m_cq_j.end(), m_cq_pos_j.begin());
    SimpleArray<double> & out = m_cq_pos_j;
    if (!m_prims.empty())
    {
        composite_position(1, out);
        return out;
    }
    for (ssize_t k = 0; k < static_cast<ssize_t>(m_nc); ++k)
    {
        set_row(out, k, 3, Quaternion());
    }

    Quaternion const & p = m_body_j->quaternion();
    Vector3 const & d = m_d;
    switch (m_type)
    {
    case 0: set_block(out, build_Abar(p, m_pj), -1.0); break;
    case 1:
        set_block(out, build_Abar(p, m_pj), -1.0);
        set_row(out, 3, 3, transpose_mul(build_Abar(p, m_fj_local), m_hi));
        set_row(out, 4, 3, transpose_mul(build_Abar(p, m_gj_local), m_hi));
        break;
    case 2:
    {
        Matrix34 const ab_pj = build_Abar(p, m_pj);
        set_row(out, 0, 3, transpose_mul(ab_pj, -m_fi));
        set_row(out, 1, 3, transpose_mul(ab_pj, -m_gi));
        set_row(out, 2, 3, transpose_mul(build_Abar(p, m_fj_local), m_hi));
        set_row(out, 3, 3, transpose_mul(build_Abar(p, m_gj_local), m_hi));
        set_row(out, 4, 3, transpose_mul(build_Abar(p, m_gj_lock_local), m_fi));
        break;
    }
    case 6: set_row(out, 0, 3, transpose_mul(build_Abar(p, m_pj), -d)); break;
    case 8: set_row(out, 0, 3, transpose_mul(build_Abar(p, m_pj), -m_drive_u)); break;
    case 10: set_row(out, 0, 3, transpose_mul(build_Abar(p, m_pj), m_hi)); break;
    default: break;
    }
    return out;
}

void Joint::build_composite()
{
    using Kind = Prim::Kind;
    Vector3 const z;
    Vector3 const a_i = normalized(m_ai);
    auto dot2 = [&](Vector3 const & x, int32_t xb)
    { m_prims.push_back({Kind::Dot2, x, xb}); };
    auto dist = [&]()
    { m_prims.push_back({Kind::Dist, z, 0}); };

    if (m_type == 13)
    {
        // Revolute-spherical (Eq. 9.4.29).
        dist();
        dot2(a_i, 0);
    }
    else if (m_type == 17)
    {
        // Strut (Eq. 9.4.34).
        dot2(m_fi_local, 0);
        dot2(m_gi_local, 0);
    }
    m_composite_init_pending = true;
}

void Joint::composite_init()
{
    m_composite_init_pending = false;
    if (m_type == 13 && m_dist_length <= 0.0)
    {
        m_dist_length = norm(m_d);
    }
}

void Joint::composite_constraint()
{
    Vector3 const & d = m_d;
    for (size_t k = 0; k < m_prims.size(); ++k)
    {
        Prim const & pr = m_prims[k];
        Vector3 const x = global_of(pr.xb, pr.x_l);
        auto const row = static_cast<ssize_t>(k);
        switch (pr.kind)
        {
        case Prim::Kind::Dot2: m_constraint[row] = dot(x, d); break;
        case Prim::Kind::Dist: m_constraint[row] = 0.5 * (dot(d, d) - m_dist_length * m_dist_length); break;
        }
    }
}

void Joint::composite_jacobian()
{
    Vector3 const & d = m_d;
    for (size_t k = 0; k < m_prims.size(); ++k)
    {
        Prim const & pr = m_prims[k];
        Vector3 const x = global_of(pr.xb, pr.x_l);
        auto const row = static_cast<ssize_t>(k);
        auto add_w = [&](int32_t body, Vector3 const & v)
        { add_row((body == 0) ? m_cq_omega_i : m_cq_omega_j, row, 0, v); };
        switch (pr.kind)
        {
        case Prim::Kind::Dot2:
            set_row(m_cq_i, row, 0, x);
            set_row(m_cq_j, row, 0, -x);
            add_w(0, cross(m_arm_i, x));
            add_w(1, -cross(m_arm_j, x));
            add_w(pr.xb, cross(x, d));
            break;
        case Prim::Kind::Dist:
            set_row(m_cq_i, row, 0, d);
            set_row(m_cq_j, row, 0, -d);
            add_w(0, cross(m_arm_i, d));
            add_w(1, -cross(m_arm_j, d));
            break;
        }
    }
}

void Joint::composite_gamma(Vector3 const & d_dot, Vector3 const & gamma_pos)
{
    Vector3 const & d = m_d;
    for (size_t k = 0; k < m_prims.size(); ++k)
    {
        Prim const & pr = m_prims[k];
        Vector3 const x = global_of(pr.xb, pr.x_l);
        Vector3 const & wx = (pr.xb == 0) ? m_wi : m_wj;
        auto const row = static_cast<ssize_t>(k);
        switch (pr.kind)
        {
        case Prim::Kind::Dot2: m_gamma[row] = gamma_dot2(x, wx, d, d_dot, gamma_pos); break;
        case Prim::Kind::Dist: m_gamma[row] = -dot(d_dot, d_dot) + dot(d, gamma_pos); break;
        }
    }
}

void Joint::composite_position(int32_t body, SimpleArray<double> & out) const
{
    Vector3 const & d = m_d;
    Quaternion const & p_b = ((body == 0) ? m_body_i : m_body_j)->quaternion();
    Vector3 const & pt = (body == 0) ? m_pi : m_pj;
    // d = r_i^P - r_j^P.
    double const sign = (body == 0) ? 1.0 : -1.0;
    for (size_t k = 0; k < m_prims.size(); ++k)
    {
        Prim const & pr = m_prims[k];
        Vector3 const x = global_of(pr.xb, pr.x_l);
        Quaternion row;
        switch (pr.kind)
        {
        case Prim::Kind::Dot2:
            row = transpose_mul(build_Abar(p_b, pt), sign * x);
            if (pr.xb == body)
            {
                row += transpose_mul(build_Abar(p_b, pr.x_l), d);
            }
            break;
        case Prim::Kind::Dist: row = transpose_mul(build_Abar(p_b, pt), sign * d); break;
        }
        set_row(out, static_cast<ssize_t>(k), 3, row);
    }
}

} /* end namespace multibody */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
