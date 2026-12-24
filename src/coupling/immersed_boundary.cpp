#include "immersed_boundary.h"
#include "../lbm/lattice_field.h"
#include "../membrane/capsule_system.h"
#include "../membrane/capsule.h"
#include <cmath>
#include <vector>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace softflow {

// Minimum-image arc length between adjacent nodes.
// When capsule straddles a periodic boundary, raw difference can be ~nx
// instead of ~1 lattice unit. This fixes the ds computation.
static inline Real minImageDs(const Vec2d& a, const Vec2d& b, Real Lx) {
    Vec2d d = a - b;
    if (Lx > 0.0) {
        if (d.x >  0.5 * Lx) d.x -= Lx;
        if (d.x < -0.5 * Lx) d.x += Lx;
    }
    return d.norm();
}

int ImmersedBoundary::buildStencil(const Vec2d& pos, const LatticeField& field,
                                   int* idx, Real* w, bool& renormalized, bool& lost) const {
    renormalized = false;
    lost = false;
    if (!std::isfinite(pos.x) || !std::isfinite(pos.y) ||
        std::abs(pos.x) > 1e8 || std::abs(pos.y) > 1e8) {
        lost = true;
        return 0;
    }
    const int nx = field.getNx();
    const int ny = field.getNy();
    const int ix0 = static_cast<int>(std::floor(pos.x));
    const int iy0 = static_cast<int>(std::floor(pos.y));
    const CellType* flags = field.cellTypeData();
    int n = 0;
    Real w_all = 0.0, w_fluid = 0.0;
    for (int iy = iy0 - PeskinDelta::SUPPORT + 1; iy <= iy0 + PeskinDelta::SUPPORT; ++iy) {
        if (iy < 0 || iy >= ny) continue;
        for (int ix = ix0 - PeskinDelta::SUPPORT + 1; ix <= ix0 + PeskinDelta::SUPPORT; ++ix) {
            const int jx = ((ix % nx) + nx) % nx;
            const Real wk = PeskinDelta::delta2d(pos.x - static_cast<Real>(ix), pos.y - static_cast<Real>(iy));
            if (wk <= 1e-15) continue;
            const int flat = iy * nx + jx;
            w_all += wk;
            const CellType ct = flags[flat];
            const bool fluid = (ct != CellType::SOLID && ct != CellType::EMPTY);
            if (!fluid) { if (!renormalize_) { idx[n] = flat; w[n] = wk; ++n; } continue; }
            w_fluid += wk;
            idx[n] = flat; w[n] = wk; ++n;
        }
    }
    if (renormalize_) {
        if (w_fluid <= 1e-12) { lost = true; return 0; }
        // Peskin weights sum to 1 over the full stencil; rescale the fluid part.
        if (w_fluid < w_all - 1e-12 || w_all < 1.0 - 1e-9) {
            const Real s = 1.0 / w_fluid;
            for (int k = 0; k < n; ++k) w[k] *= s;
            renormalized = true;
        }
    }
    return n;
}

void ImmersedBoundary::spreadForces(const CapsuleSystem& capsules, LatticeField& field) {
    // v1.2: deterministic spreading. Each marker's stencil (indices and
    // weights) is built in parallel into a buffer reused between steps, then
    // the forces are accumulated serially in a fixed (capsule, node) order.
    // The sum therefore no longer depends on the OpenMP thread count or
    // schedule (v1.1 summed per-thread copies of the whole lattice, filled
    // under schedule(dynamic), and allocated them every step).
    balance_ = SpreadBalance{};
    const int ncaps = capsules.numCapsules();
    if (ncaps == 0) return;

    marker_offset_.resize(ncaps + 1);
    marker_offset_[0] = 0;
    for (int c = 0; c < ncaps; ++c) marker_offset_[c + 1] = marker_offset_[c] + capsules[c].numNodes();
    const int M = marker_offset_[ncaps];
    constexpr int S = 4 * PeskinDelta::SUPPORT * PeskinDelta::SUPPORT;  // 16
    stencil_idx_.resize(static_cast<size_t>(M) * S + M);  // last M entries: counts
    stencil_w_.resize(static_cast<size_t>(M) * S);
    int* counts = stencil_idx_.data() + static_cast<size_t>(M) * S;
    std::vector<char> flag_renorm(M, 0), flag_lost(M, 0);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int c = 0; c < ncaps; ++c) {
        const Capsule& cap = capsules[c];
        for (int k = 0; k < cap.numNodes(); ++k) {
            const int m = marker_offset_[c] + k;
            bool rn = false, lost = false;
            Vec2d f = cap.nodeForce(k);
            if (std::isnan(f.x) || std::isnan(f.y) || std::isinf(f.x) || std::isinf(f.y)) {
                counts[m] = 0; flag_lost[m] = 1; continue;
            }
            counts[m] = buildStencil(cap.nodePosition(k), field, &stencil_idx_[static_cast<size_t>(m) * S],
                                     &stencil_w_[static_cast<size_t>(m) * S], rn, lost);
            flag_renorm[m] = rn; flag_lost[m] = lost;
        }
    }

    Real* Fx = field.FxData();
    Real* Fy = field.FyData();
    for (int c = 0; c < ncaps; ++c) {
        const Capsule& cap = capsules[c];
        for (int k = 0; k < cap.numNodes(); ++k) {
            const int m = marker_offset_[c] + k;
            const Vec2d f = cap.nodeForce(k);
            if (!flag_lost[m]) balance_.lagrangian += f;
            if (flag_renorm[m]) ++balance_.renormalized_markers;
            if (flag_lost[m]) ++balance_.lost_markers;
            const int* ix = &stencil_idx_[static_cast<size_t>(m) * S];
            const Real* w = &stencil_w_[static_cast<size_t>(m) * S];
            for (int e = 0; e < counts[m]; ++e) {
                Fx[ix[e]] += f.x * w[e];
                Fy[ix[e]] += f.y * w[e];
                const CellType ct = field.cellTypeData()[ix[e]];
                if (ct != CellType::SOLID && ct != CellType::EMPTY) {
                    balance_.eulerian.x += f.x * w[e];
                    balance_.eulerian.y += f.y * w[e];
                }
            }
        }
    }
}

void ImmersedBoundary::spreadNodeForce(const Vec2d& node_pos, const Vec2d& force,
                                        Real weight, LatticeField& field) {
    if (std::isnan(force.x) || std::isnan(force.y)) return;
    int idx[16]; Real w[16]; bool rn = false, lost = false;
    const int n = buildStencil(node_pos, field, idx, w, rn, lost);
    for (int e = 0; e < n; ++e) {
        field.FxData()[idx[e]] += force.x * w[e] * weight;
        field.FyData()[idx[e]] += force.y * w[e] * weight;
    }
}

void ImmersedBoundary::spreadNodeForceLocal(const Vec2d& node_pos, const Vec2d& force,
                                             Real weight, int nx, int ny,
                                             Real* local_Fx, Real* local_Fy) {
    // Guard against NaN/Inf positions (from blow-up)
    if (std::isnan(node_pos.x) || std::isnan(node_pos.y) ||
        std::isinf(node_pos.x) || std::isinf(node_pos.y)) return;
    if (std::isnan(force.x) || std::isnan(force.y)) return;

    int ix0 = static_cast<int>(std::floor(node_pos.x));
    int iy0 = static_cast<int>(std::floor(node_pos.y));

    // Sanity check: if node is far outside domain, skip
    if (iy0 < -PeskinDelta::SUPPORT || iy0 >= ny + PeskinDelta::SUPPORT) return;

    int N = nx * ny;
    for (int iy = iy0 - PeskinDelta::SUPPORT + 1; iy <= iy0 + PeskinDelta::SUPPORT; ++iy) {
        for (int ix = ix0 - PeskinDelta::SUPPORT + 1; ix <= ix0 + PeskinDelta::SUPPORT; ++ix) {
            int jx = ix;
            if (jx < 0) jx += nx;
            if (jx >= nx) jx -= nx;
            int jy = iy;
            if (jy < 0 || jy >= ny) continue;

            Real rx = node_pos.x - static_cast<Real>(ix);
            Real ry = node_pos.y - static_cast<Real>(iy);
            Real w = PeskinDelta::delta2d(rx, ry);

            if (w > 1e-15) {
                int n = jy * nx + jx;
                if (n >= 0 && n < N) {
                    local_Fx[n] += force.x * w * weight;
                    local_Fy[n] += force.y * w * weight;
                }
            }
        }
    }
}

void ImmersedBoundary::interpolateVelocity(const LatticeField& field,
                                             CapsuleSystem& capsules) {
    int ncaps = capsules.numCapsules();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int c = 0; c < ncaps; ++c) {
        Capsule& cap = capsules[c];
        int N = cap.numNodes();
        for (int k = 0; k < N; ++k) {
            Vec2d pos = cap.nodePosition(k);
            Vec2d u_interp = interpolateAtPoint(pos, field);
            cap.setNodeVelocity(k, u_interp);
        }
    }
}

Vec2d ImmersedBoundary::interpolateAtPoint(const Vec2d& pos,
                                            const LatticeField& field) {
    // Guard against NaN/Inf
    if (!std::isfinite(pos.x) || !std::isfinite(pos.y) ||
        std::abs(pos.x) > 1e8 || std::abs(pos.y) > 1e8)
        return {0.0, 0.0};

    int nx = field.getNx();
    int ny = field.getNy();

    int ix0 = static_cast<int>(std::floor(pos.x));
    int iy0 = static_cast<int>(std::floor(pos.y));

    if (iy0 < -PeskinDelta::SUPPORT || iy0 >= ny + PeskinDelta::SUPPORT)
        return {0.0, 0.0};

    Vec2d u_interp{0.0, 0.0};

    for (int iy = iy0 - PeskinDelta::SUPPORT + 1; iy <= iy0 + PeskinDelta::SUPPORT; ++iy) {
        for (int ix = ix0 - PeskinDelta::SUPPORT + 1; ix <= ix0 + PeskinDelta::SUPPORT; ++ix) {
            const int jx = ((ix % nx) + nx) % nx;
            int jy = iy;
            if (jy < 0 || jy >= ny) continue;

            Real rx = pos.x - static_cast<Real>(ix);
            Real ry = pos.y - static_cast<Real>(iy);
            Real w = PeskinDelta::delta2d(rx, ry);

            if (w > 1e-15) {
                u_interp.x += field.getUx(jx, jy) * w;
                u_interp.y += field.getUy(jx, jy) * w;
            }
        }
    }

    return u_interp;
}

void ImmersedBoundary::multiDirectForcing(CapsuleSystem& capsules,
                                           LatticeField& field,
                                           int iterations) {
    // Membrane / external nodal forces of every capsule.
    spreadForces(capsules, field);

    // Direct forcing is a no-slip constraint and only makes sense for RIGID
    // capsules. Deformable membranes are coupled by the spread elastic force
    // alone (applying a velocity correction to them acts as a spurious drag).
    const int ncaps = capsules.numCapsules();
    bool any_rigid = false;
    for (int c = 0; c < ncaps; ++c) {
        if (capsules[c].isRigid()) { any_rigid = true; break; }
    }
    if (!any_rigid) return;

    // Rigid-body constraint forcing (multi-direct forcing, Luo et al. PRE 2007;
    // Uhlmann, J. Comput. Phys. 2005), for a force- and torque-free body:
    //   1. u_k   = fluid velocity interpolated at the markers (current positions,
    //              including half of the force assembled so far)
    //   2. U_k   = v_cm + omega x r_k   (rigid projection of u_k)
    //   3. dF_k  = 2 rho (U_k - u_k) ds_k,  spread to the lattice
    // The factor 2 accounts for the half-force velocity u = (sum f c + F/2)/rho.
    // sum_k dF_k = 0 and sum_k r_k x dF_k = 0 by construction, so the constraint
    // exerts no net force or torque on the fluid.
    const int passes = std::max(1, iterations);
    const int nx = field.getNx();
    const int ny = field.getNy();
    std::vector<Vec2d> u, r;
    std::vector<Real> ds;

    for (int pass = 0; pass < passes; ++pass) {
        field.computeMacroscopic();

        for (int c = 0; c < ncaps; ++c) {
            Capsule& cap = capsules[c];
            if (!cap.isRigid()) continue;
            const int Nn = cap.numNodes();
            const Real Lx = static_cast<Real>(cap.getPeriodicX()); // 0 = not periodic
            const Vec2d ctr = cap.centroid();

            u.resize(Nn); r.resize(Nn); ds.resize(Nn);
            Vec2d v_cm{0.0, 0.0};
            Real rho_mean = 0.0, w_sum = 0.0;
            for (int k = 0; k < Nn; ++k) {
                const Vec2d pos = cap.nodePosition(k);
                u[k] = interpolateAtPoint(pos, field);

                r[k] = pos - ctr;
                if (Lx > 0.0) {
                    if (r[k].x >  0.5 * Lx) r[k].x -= Lx;
                    if (r[k].x < -0.5 * Lx) r[k].x += Lx;
                }
                const int kp = (k - 1 + Nn) % Nn, kn = (k + 1) % Nn;
                ds[k] = 0.5 * (minImageDs(pos, cap.nodePosition(kp), Lx) +
                               minImageDs(cap.nodePosition(kn), pos, Lx));

                int ix = static_cast<int>(std::floor(pos.x + 0.5));
                int iy = static_cast<int>(std::floor(pos.y + 0.5));
                ix = ((ix % nx) + nx) % nx;
                Real rho_k = (iy >= 0 && iy < ny) ? field.getRho(ix, iy) : 0.0;
                if (rho_k <= 0.0) rho_k = 1.0;   // marker over a solid node
                rho_mean += rho_k;

                v_cm += u[k] * ds[k];
                w_sum += ds[k];
            }
            if (w_sum < 1e-15) continue;
            v_cm = v_cm / w_sum;
            rho_mean /= static_cast<Real>(Nn);

            Real om_num = 0.0, om_den = 0.0;
            for (int k = 0; k < Nn; ++k) {
                om_num += ds[k] * r[k].cross(u[k] - v_cm);
                om_den += ds[k] * r[k].norm2();
            }
            const Real omega = (om_den > 1e-12) ? om_num / om_den : 0.0;

            for (int k = 0; k < Nn; ++k) {
                const Vec2d U{v_cm.x - omega * r[k].y, v_cm.y + omega * r[k].x};
                const Vec2d dF = (U - u[k]) * (2.0 * rho_mean);
                spreadNodeForce(cap.nodePosition(k), dF, ds[k], field);
            }
        }
    }
}

} // namespace softflow
