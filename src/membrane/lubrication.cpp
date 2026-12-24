#include "lubrication.h"
#include "capsule_system.h"
#include <cmath>
#include <vector>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace softflow {

LubricationCorrection::LubricationCorrection(const LubricationParams& params,
                                               Real kinematic_viscosity)
    : h_threshold_(params.h_threshold),
      h_min_(params.h_min),
      mu_(kinematic_viscosity),  // rho=1 in lattice units, so mu = nu
      xi_max_(params.xi_max)
{}

// Unresolved part of the 2D (cylinder) squeeze-film friction coefficient F/V.
Real LubricationCorrection::friction(Real a_eff, Real h) const {
    if (h >= h_threshold_ || a_eff <= 0.0) return 0.0;
    const Real hh = std::max(h, h_min_);
    const Real c = 3.0 * std::sqrt(2.0) * PI * mu_;
    Real xi = c * (std::pow(a_eff / hh, 1.5) - std::pow(a_eff / h_threshold_, 1.5));
    if (xi < 0.0) xi = 0.0;
    return std::min(xi, xi_max_);
}

void LubricationCorrection::computeAll(CapsuleSystem& capsules, int ny,
                                        int periodic_nx) {
    computeCapsulePairLubrication(capsules, periodic_nx);
    computeWallLubrication(capsules, ny);
    if (obstacle_lub_ && !obstacles_.empty()) computeObstacleLubrication(capsules);
}

void LubricationCorrection::computeObstacleLubrication(CapsuleSystem& capsules) {
    // Same 2D squeeze-film law as the walls, applied at the node closest to
    // each obstacle surface, along the surface normal (obstacle at rest).
    const int ncaps = capsules.numCapsules();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int ci = 0; ci < ncaps; ++ci) {
        auto& cap = capsules[ci];
        const Real a = cap.effectiveRadius();
        for (const auto& obs : obstacles_) {
            int kb = -1;
            Real hb = h_threshold_;
            for (int k = 0; k < cap.numNodes(); ++k) {
                const Vec2d p = cap.nodePosition(k);
                const Real sd = obs->signedDistance(p.x, p.y);
                if (sd > 0.0 && sd < hb) { hb = sd; kb = k; }
            }
            if (kb < 0) continue;
            const Vec2d p = cap.nodePosition(kb);
            const Vec2d n = obs->normalAt(p.x, p.y);
            const Real v_n = cap.nodeVelocity(kb).dot(n);
            cap.forces()[kb] -= n * (friction(a, hb) * v_n);
        }
    }
}

void LubricationCorrection::computeCapsulePairLubrication(
    CapsuleSystem& capsules, int periodic_nx) {
    const int ncaps = capsules.numCapsules();
    if (ncaps < 2) return;

    const Real Lx = (periodic_nx > 0) ? static_cast<Real>(periodic_nx) : 0.0;
    auto minImage = [Lx](Vec2d d) {
        if (Lx > 0.0) {
            if (d.x >  0.5 * Lx) d.x -= Lx;
            if (d.x < -0.5 * Lx) d.x += Lx;
        }
        return d;
    };

    // Centroid and bounding radius of every capsule (pair pre-filter)
    std::vector<Vec2d> cen(ncaps);
    std::vector<Real> rb(ncaps, 0.0);
    for (int c = 0; c < ncaps; ++c) {
        cen[c] = capsules[c].centroid();
        for (const auto& p : capsules[c].positions()) {
            rb[c] = std::max(rb[c], minImage(p - cen[c]).norm());
        }
    }

    // One force per capsule pair, at the closest pair of membrane nodes.
    for (int ci = 0; ci < ncaps; ++ci) {
        auto& capI = capsules[ci];
        for (int cj = ci + 1; cj < ncaps; ++cj) {
            auto& capJ = capsules[cj];
            if (minImage(cen[cj] - cen[ci]).norm() > rb[ci] + rb[cj] + h_threshold_)
                continue;

            Real h = h_threshold_;
            int bi = -1, bj = -1;
            Vec2d n{0.0, 0.0};
            const auto& pI = capI.positions();
            const auto& pJ = capJ.positions();
            for (int a = 0; a < capI.numNodes(); ++a) {
                for (int b = 0; b < capJ.numNodes(); ++b) {
                    Vec2d d = minImage(pJ[b] - pI[a]);
                    Real dist = d.norm();
                    if (dist < h && dist > 1e-12) {
                        h = dist; bi = a; bj = b; n = d / dist;   // I -> J
                    }
                }
            }
            if (bi < 0) continue;

            const Real rI = capI.effectiveRadius(), rJ = capJ.effectiveRadius();
            const Real xi = friction(rI * rJ / (rI + rJ), h);
            if (xi <= 0.0) continue;

            // Normal relative velocity (< 0 when approaching)
            const Real v_n = (capJ.nodeVelocity(bj) - capI.nodeVelocity(bi)).dot(n);
            const Vec2d F = n * (xi * v_n);     // force on I; -F on J
            capI.forces()[bi] += F;
            capJ.forces()[bj] -= F;
        }
    }
}

void LubricationCorrection::computeWallLubrication(CapsuleSystem& capsules,
                                                     int ny) {
    const int ncaps = capsules.numCapsules();
    // Half-way bounce-back walls
    const Real y_bottom = 0.5;
    const Real y_top = static_cast<Real>(ny) - 1.5;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int ci = 0; ci < ncaps; ++ci) {
        auto& cap = capsules[ci];
        const Real a = cap.effectiveRadius();

        // Closest node to each wall
        int kb = -1, kt = -1;
        Real hb = h_threshold_, ht = h_threshold_;
        for (int k = 0; k < cap.numNodes(); ++k) {
            const Real y = cap.nodePosition(k).y;
            if (y - y_bottom < hb) { hb = y - y_bottom; kb = k; }
            if (y_top - y < ht)    { ht = y_top - y;    kt = k; }
        }
        if (kb >= 0 && hb > 0.0) {
            cap.forces()[kb].y -= friction(a, hb) * cap.nodeVelocity(kb).y;
        }
        if (kt >= 0 && ht > 0.0) {
            cap.forces()[kt].y -= friction(a, ht) * cap.nodeVelocity(kt).y;
        }
    }
}

} // namespace softflow
