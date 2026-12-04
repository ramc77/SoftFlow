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

void ImmersedBoundary::spreadForces(const CapsuleSystem& capsules, LatticeField& field) {
    // NOTE: lattice forces must be cleared by caller (Simulation::step) before
    // calling this method.

    int ncaps = capsules.numCapsules();
    if (ncaps == 0) return;

    int nx = field.getNx();
    int ny = field.getNy();

#ifdef _OPENMP
    int N = nx * ny;
    int num_threads = omp_get_max_threads();

    // Allocate thread-local force buffers to avoid atomic writes
    std::vector<std::vector<Real>> local_Fx(num_threads, std::vector<Real>(N, 0.0));
    std::vector<std::vector<Real>> local_Fy(num_threads, std::vector<Real>(N, 0.0));

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        Real* my_Fx = local_Fx[tid].data();
        Real* my_Fy = local_Fy[tid].data();

        #pragma omp for schedule(dynamic)
        for (int c = 0; c < ncaps; ++c) {
            const Capsule& cap = capsules[c];
            int Nn = cap.numNodes();
            for (int k = 0; k < Nn; ++k) {
                // Nodal forces are already integrated quantities (-dE/dX_k),
                // so they are spread with unit weight:
                //   F(x) = sum_k F_k * delta(x - X_k)
                // (Krueger, Varnik & Raabe, Comput. Math. Appl. 61, 2011).
                spreadNodeForceLocal(cap.nodePosition(k), cap.nodeForce(k), 1.0,
                                     nx, ny, my_Fx, my_Fy);
            }
        }

        // Parallel reduction: merge thread-local buffers into field
        #pragma omp for schedule(static)
        for (int n = 0; n < N; ++n) {
            Real sum_fx = 0.0, sum_fy = 0.0;
            for (int t = 0; t < num_threads; ++t) {
                sum_fx += local_Fx[t][n];
                sum_fy += local_Fy[t][n];
            }
            field.FxData()[n] += sum_fx;
            field.FyData()[n] += sum_fy;
        }
    }
#else
    // Serial fallback
    for (int c = 0; c < ncaps; ++c) {
        const Capsule& cap = capsules[c];
        int Nn = cap.numNodes();
        for (int k = 0; k < Nn; ++k) {
            spreadNodeForce(cap.nodePosition(k), cap.nodeForce(k), 1.0, field);
        }
    }
#endif
}

void ImmersedBoundary::spreadNodeForce(const Vec2d& node_pos, const Vec2d& force,
                                        Real weight, LatticeField& field) {
    // Guard against NaN/Inf
    if (std::isnan(node_pos.x) || std::isnan(node_pos.y) ||
        std::isinf(node_pos.x) || std::isinf(node_pos.y)) return;
    if (std::isnan(force.x) || std::isnan(force.y)) return;

    int nx = field.getNx();
    int ny = field.getNy();

    int ix0 = static_cast<int>(std::floor(node_pos.x));
    int iy0 = static_cast<int>(std::floor(node_pos.y));

    if (iy0 < -PeskinDelta::SUPPORT || iy0 >= ny + PeskinDelta::SUPPORT) return;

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
                field.addExternalForce(jx, jy, force.x * w * weight, force.y * w * weight);
            }
        }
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
    #pragma omp parallel for schedule(dynamic)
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
    if (std::isnan(pos.x) || std::isnan(pos.y) ||
        std::isinf(pos.x) || std::isinf(pos.y))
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
            int jx = ix;
            if (jx < 0) jx += nx;
            if (jx >= nx) jx -= nx;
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
