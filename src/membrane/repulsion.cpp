#include "repulsion.h"
#include <algorithm>
#include <cmath>

namespace softflow {

RepulsionForce::RepulsionForce(const RepulsionParams& params) : params_(params) {
    if (params_.friction_model != 0 && params_.friction_model != 1)
        throw std::invalid_argument("RepulsionParams::friction_model must be 0 (KINETIC) or 1 (CUNDALL_STRACK)");
}

Real RepulsionForce::normalStiffness() const {
    // Slope of the power-law repulsion at r = sigma: |dF/dr| = p eps / sigma.
    return static_cast<Real>(params_.power) * params_.epsilon / std::max(params_.sigma, Real(1e-12));
}

Real RepulsionForce::tangentialStiffness() const {
    return (params_.tangential_stiffness >= 0.0) ? params_.tangential_stiffness
                                                 : (2.0 / 7.0) * normalStiffness();
}

Real RepulsionForce::staticFrictionCoeff() const {
    return (params_.static_friction_coeff >= 0.0) ? params_.static_friction_coeff
                                                  : params_.friction_coeff;
}

size_t RepulsionForce::numActiveContacts() const {
    size_t n = 0;
    for (const auto& h : hist_) n += h.size();
    return n;
}

void RepulsionForce::ensureHistory(int ncaps) {
    if (static_cast<int>(hist_.size()) < ncaps) hist_.resize(ncaps);
}

Real RepulsionForce::normalForce(Real r, Real v_n) const {
    // Shifted, bounded power law: F = eps[(sigma/r)^p - (sigma/r_cut)^p].
    const Real ratio = params_.sigma / std::max(r, 0.25 * params_.sigma);
    Real F = params_.epsilon * (std::pow(ratio, params_.power)
                                - std::pow(params_.sigma / params_.r_cut, params_.power));
    if (params_.damping_normal > 0.0) F -= params_.damping_normal * v_n;
    return std::max(F, Real(0));   // cohesionless contact (adhesion is in AdhesionModel)
}

Vec2d RepulsionForce::tangentialForce(History* hist, uint64_t k, const Vec2d& n,
                                      const Vec2d& v_rel, Real F_n) {
    const Real mu = params_.friction_coeff;
    if (mu <= 0.0 && params_.tangential_damping <= 0.0) return {0.0, 0.0};
    const Vec2d v_t = v_rel - n * v_rel.dot(n);

    if (params_.friction_model == static_cast<int>(FrictionModel::KINETIC) || hist == nullptr) {
        const Real vt = v_t.norm();
        if (vt <= 1e-12 || mu <= 0.0) return {0.0, 0.0};
        return v_t * (-mu * F_n / vt);
    }

    // Cundall-Strack spring (Luding 2008, Sec. 2.3).
    Spring& s = (*hist)[k];
    s.stamp = stamp_;
    // Rotate the stored spring into the current tangent plane, keeping |xi|.
    const Real xi_mag = s.xi.norm();
    Vec2d xi = s.xi - n * s.xi.dot(n);
    const Real xi_t = xi.norm();
    if (xi_t > 1e-15) xi = xi * (xi_mag / xi_t);
    xi += v_t * dt_;

    const Real kt = tangentialStiffness();
    const Real gt = params_.tangential_damping;
    Vec2d Ft = xi * (-kt) - v_t * gt;
    const Real Ft_mag = Ft.norm();
    const Real mu_s = staticFrictionCoeff();
    if (Ft_mag > mu_s * F_n) {
        // Sliding: |F_t| = mu F_n along the trial direction; reset the spring
        // so that it is consistent with the sliding force.
        const Vec2d t_hat = (Ft_mag > 1e-15) ? Ft / Ft_mag : Vec2d{0.0, 0.0};
        Ft = t_hat * (mu * F_n);
        xi = (kt > 0.0) ? (Ft + v_t * gt) * (-1.0 / kt) : Vec2d{0.0, 0.0};
    }
    s.xi = xi;
    return Ft;
}

Vec2d RepulsionForce::pairForce(const Vec2d& pos_a, const Vec2d& vel_a,
                                const Vec2d& pos_b, const Vec2d& vel_b,
                                History* hist, uint64_t k) {
    Vec2d diff = pos_a - pos_b;
    diff.x = minImageDx(diff.x);
    const Real r = diff.norm();
    if (r < 1e-15 || r >= params_.r_cut) return {0.0, 0.0};
    const Vec2d n = diff / r;                   // from b toward a
    const Vec2d v_rel = vel_a - vel_b;
    const Real F_n = normalForce(r, v_rel.dot(n));
    return n * F_n + tangentialForce(hist, k, n, v_rel, F_n);
}

Vec2d RepulsionForce::surfaceForce(Real r, const Vec2d& n, const Vec2d& vel,
                                   History* hist, uint64_t k) {
    if (r >= params_.r_cut) return {0.0, 0.0};
    const Real F_n = normalForce(r, vel.dot(n));
    return n * F_n + tangentialForce(hist, k, n, vel, F_n);
}

void RepulsionForce::computeAll(CapsuleSystem& system, Real y_bottom, Real y_top) {
    const int ncaps = system.numCapsules();
    ensureHistory(ncaps);
    // Expire contacts not touched in the previous step, then open a new step.
    for (auto& h : hist_) {
        for (auto it = h.begin(); it != h.end();) {
            if (it->second.stamp != stamp_) it = h.erase(it); else ++it;
        }
    }
    ++stamp_;
    if (ncaps == 0) return;

    cell_list_.build(system, params_.r_cut, Lx_, y_bottom, y_top);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < ncaps; ++i) {
        auto& cap_i = system[i];
        auto& pos_i = cap_i.positions();
        auto& vel_i = cap_i.velocities();
        History* hist = &hist_[i];
        const int nnodes_i = cap_i.numNodes();

        for (int a = 0; a < nnodes_i; ++a) {
            const int ci = cell_list_.cellIndex(pos_i[a]);
            const int cx = ci % cell_list_.ncx();
            const int cy = ci / cell_list_.ncx();
            int neighbors[9];
            const int nneigh = cell_list_.neighborCells(cx, cy, neighbors);
            for (int nc = 0; nc < nneigh; ++nc) {
                const auto& cell_nodes = cell_list_.cell(neighbors[nc] % cell_list_.ncx(),
                                                         neighbors[nc] / cell_list_.ncx());
                for (const auto& ref : cell_nodes) {
                    if (ref.capsule == i) continue;
                    const Vec2d& pos_b = system[ref.capsule].nodePosition(ref.node);
                    const Vec2d vel_b = system[ref.capsule].nodeVelocity(ref.node);
                    cap_i.addExternalForce(a, pairForce(pos_i[a], vel_i[a], pos_b, vel_b, hist,
                                                        key(a, ref.capsule, ref.node)));
                }
            }
            // Walls (stationary; outward normals +y bottom, -y top).
            cap_i.addExternalForce(a, surfaceForce(pos_i[a].y - y_bottom, Vec2d{0.0, 1.0}, vel_i[a],
                                                   hist, key(a, kWallBottom, 0)));
            cap_i.addExternalForce(a, surfaceForce(y_top - pos_i[a].y, Vec2d{0.0, -1.0}, vel_i[a],
                                                   hist, key(a, kWallTop, 0)));
        }
    }
}

void RepulsionForce::computeObstacleRepulsion(CapsuleSystem& system, const Obstacle& obs,
                                              int obstacle_index) {
    const int ncaps = system.numCapsules();
    ensureHistory(ncaps);
    const Real sigma = params_.sigma;
    const int code = obstacleCode(obstacle_index);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int c = 0; c < ncaps; ++c) {
        auto& pos = system[c].positions();
        auto& vel = system[c].velocities();
        History* hist = &hist_[c];
        for (int i = 0; i < system[c].numNodes(); ++i) {
            const Real sd = obs.signedDistance(pos[i].x, pos[i].y);
            if (sd >= params_.r_cut) continue;
            const Vec2d normal = obs.normalAt(pos[i].x, pos[i].y);
            if (sd < 0.0) {
                // Node inside the obstacle: strong outward push, no friction.
                const Real F_rep = params_.epsilon * (std::pow(4.0, params_.power)
                                   - std::pow(sigma / params_.r_cut, params_.power));
                system[c].addExternalForce(i, normal * (F_rep * 10.0));
                continue;
            }
            system[c].addExternalForce(i, surfaceForce(sd, normal, vel[i], hist, key(i, code, 0)));
        }
    }
}

// ── legacy entry points (no contact history) ─────────────────────────

void RepulsionForce::computeInterCapsule(Capsule& ci, Capsule& cj) {
    for (int a = 0; a < ci.numNodes(); ++a)
        for (int b = 0; b < cj.numNodes(); ++b) {
            const Vec2d F = pairForce(ci.positions()[a], ci.velocities()[a],
                                      cj.positions()[b], cj.velocities()[b], nullptr, 0);
            ci.addExternalForce(a, F);
            cj.addExternalForce(b, F * -1.0);
        }
}

void RepulsionForce::computeWallRepulsion(Capsule& c, Real y_bottom, Real y_top) {
    for (int i = 0; i < c.numNodes(); ++i) {
        c.addExternalForce(i, surfaceForce(c.positions()[i].y - y_bottom, Vec2d{0.0, 1.0},
                                           c.velocities()[i], nullptr, 0));
        c.addExternalForce(i, surfaceForce(y_top - c.positions()[i].y, Vec2d{0.0, -1.0},
                                           c.velocities()[i], nullptr, 0));
    }
}

void RepulsionForce::computeOneSidedRepulsion(Capsule& target, const Capsule& source) {
    for (int a = 0; a < target.numNodes(); ++a)
        for (int b = 0; b < source.numNodes(); ++b)
            target.addExternalForce(a, pairForce(target.positions()[a], target.velocities()[a],
                                                 source.positions()[b], source.velocities()[b], nullptr, 0));
}

} // namespace softflow
