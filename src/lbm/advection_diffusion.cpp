#include "advection_diffusion.h"
#include "lattice.h"
#include "../membrane/capsule_system.h"
#include "../coupling/delta_function.h"
#include <cmath>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace softflow {

namespace {

// Linear (first-order) ADE equilibrium, w_q C (1 + 3 c_q.u).
inline Real scalarEq(int q, Real C, Real ux, Real uy) {
    return D2Q9::w[q] * C * (1.0 + 3.0 * (D2Q9::cx[q] * ux + D2Q9::cy[q] * uy));
}

// BGK collision p = g_eq + a (g - g_eq), a = 1 - 1/tau_s, that never makes a
// population negative.  For tau_s < 1 (D < 1/6) the plain update over-
// relaxes, and at a steep front a population, and then C, can go below
// zero.  Only at nodes where that would happen:
//   1. the non-hydrodynamic part of g - g_eq is dropped and only the flux
//      part is kept, r_q = 3 a w_q c_q.J with J = sum_q c_q (g_q - g_eq_q),
//      so the diffusive flux, and D, are unchanged;
//   2. if a population is still negative, r is scaled by the largest
//      theta <= 1 that keeps every population >= 0 (local extra diffusion).
// Both steps keep sum_q p_q = C, so mass is conserved to round-off and
// nothing is clipped.  Needs g_eq >= 0, i.e. 3 |c_q.u| <= 1.
inline void collideNonNegative(const Real* g, Real* p, Real C, Real ux, Real uy, Real a) {
    Real ge[D2Q9::Q];
    bool negative = false;
    for (int q = 0; q < D2Q9::Q; ++q) {
        ge[q] = scalarEq(q, C, ux, uy);
        p[q] = ge[q] + a * (g[q] - ge[q]);
        negative |= p[q] < 0.0;
    }
    if (!negative || C <= 0.0) return;

    Real Jx = 0.0, Jy = 0.0;
    for (int q = 0; q < D2Q9::Q; ++q) {
        Jx += D2Q9::cx[q] * (g[q] - ge[q]);
        Jy += D2Q9::cy[q] * (g[q] - ge[q]);
    }
    Real r[D2Q9::Q], theta = 1.0;
    for (int q = 0; q < D2Q9::Q; ++q) {
        r[q] = a * 3.0 * D2Q9::w[q] * (D2Q9::cx[q] * Jx + D2Q9::cy[q] * Jy);
        if (ge[q] + r[q] < 0.0) theta = std::min(theta, std::max(Real(0.0), ge[q]) / -r[q]);
    }
    if (theta < 1.0) theta *= 1.0 - 1e-12;   // stay above zero after rounding
    for (int q = 0; q < D2Q9::Q; ++q) p[q] = ge[q] + theta * r[q];
}

}  // namespace

AdvectionDiffusion::AdvectionDiffusion(int nx, int ny,
                                       const ScalarParams& params)
    : nx_(nx), ny_(ny),
      n_species_(params.n_species),
      periodic_y_(params.periodic_y)
{
    diffusivity_.resize(n_species_);
    tau_s_.resize(n_species_);
    inlet_concentration_.resize(n_species_, 0.0);

    for (int s = 0; s < n_species_; ++s) {
        diffusivity_[s] = (s < static_cast<int>(params.diffusivity.size()))
                          ? params.diffusivity[s] : 0.01;
        tau_s_[s] = 3.0 * diffusivity_[s] + 0.5;

        if (s < static_cast<int>(params.inlet_concentration.size())) {
            inlet_concentration_[s] = params.inlet_concentration[s];
        }
    }

    int N = nx * ny;
    g_.resize(n_species_);
    g_tmp_.resize(n_species_);
    C_.resize(n_species_);

    for (int s = 0; s < n_species_; ++s) {
        g_[s].resize(N * D2Q9::Q, 0.0);
        g_tmp_[s].resize(N * D2Q9::Q, 0.0);
        C_[s].resize(N, 0.0);
    }
}

void AdvectionDiffusion::initialize(Real initial_concentration) {
    int N = nx_ * ny_;
    for (int s = 0; s < n_species_; ++s) {
        for (int n = 0; n < N; ++n) {
            C_[s][n] = initial_concentration;
            // Set to equilibrium
            for (int q = 0; q < D2Q9::Q; ++q) {
                g_[s][n * D2Q9::Q + q] = D2Q9::w[q] * initial_concentration;
            }
        }
    }
}

void AdvectionDiffusion::setRegion(int x0, int y0, int x1, int y1,
                                    Real concentration, int species) {
    if (species < 0 || species >= n_species_) return;
    for (int y = std::max(0, y0); y < std::min(ny_, y1); ++y) {
        for (int x = std::max(0, x0); x < std::min(nx_, x1); ++x) {
            int n = idx(x, y);
            C_[species][n] = concentration;
            for (int q = 0; q < D2Q9::Q; ++q) {
                g_[species][n * D2Q9::Q + q] = D2Q9::w[q] * concentration;
            }
        }
    }
}

void AdvectionDiffusion::setPoint(int x, int y, Real concentration,
                                   int species) {
    if (x < 0 || x >= nx_ || y < 0 || y >= ny_) return;
    if (species < 0 || species >= n_species_) return;
    int n = idx(x, y);
    C_[species][n] = concentration;
    for (int q = 0; q < D2Q9::Q; ++q) {
        g_[species][n * D2Q9::Q + q] = D2Q9::w[q] * concentration;
    }
}

void AdvectionDiffusion::step(const LatticeField& fluid_field) {
    for (int s = 0; s < n_species_; ++s) {
        collideAndStream(s, fluid_field);
        computeConcentration(s);
    }
}

void AdvectionDiffusion::collideAndStream(int species,
                                           const LatticeField& fluid_field) {
    const Real a_s = 1.0 - 1.0 / tau_s_[species];
    const Real C_inlet = inlet_concentration_[species];
    Real* post = g_tmp_[species].data();   // post-collision populations
    Real* g    = g_[species].data();

    // ── Pass 1: collision (BGK, linear equilibrium, non-negative) at every
    //    non-solid node ──
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int y = 0; y < ny_; ++y) {
        for (int x = 0; x < nx_; ++x) {
            if (fluid_field.cellType(x, y) == CellType::SOLID) continue;

            Real C = C_[species][idx(x, y)];
            Real ux = fluid_field.ux(x, y);
            Real uy = fluid_field.uy(x, y);

            // Inlet BC: fixed concentration
            if (fluid_field.cellType(x, y) == CellType::INLET) {
                C = C_inlet;
            }

            const int n = idx(x, y) * D2Q9::Q;
            collideNonNegative(g + n, post + n, C, ux, uy, a_s);
        }
    }

    // ── Pass 2: pull streaming ──
    // A population that would arrive from a solid node (or from outside the
    // domain in y) is replaced by the half-way bounce-back of the population
    // that left this node towards that wall:  g_q(x, t+1) = g*_opp(q)(x, t).
    // This is the zero-flux (impermeable wall) condition and conserves the
    // scalar exactly.
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int y = 0; y < ny_; ++y) {
        for (int x = 0; x < nx_; ++x) {
            if (fluid_field.cellType(x, y) == CellType::SOLID) continue;

            const int n = idx(x, y) * D2Q9::Q;
            for (int q = 0; q < D2Q9::Q; ++q) {
                int xs = x - D2Q9::cx[q];
                int ys = y - D2Q9::cy[q];
                xs = (xs + nx_) % nx_;                    // periodic wrap in x
                if (periodic_y_) ys = (ys + ny_) % ny_;

                const bool wall = (ys < 0 || ys >= ny_) ||
                                  fluid_field.cellType(xs, ys) == CellType::SOLID;
                if (wall) {
                    g[n + q] = post[n + D2Q9::opp[q]];
                } else {
                    g[n + q] = post[idx(xs, ys) * D2Q9::Q + q];
                }
            }
        }
    }
}

void AdvectionDiffusion::computeConcentration(int species) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int n = 0; n < nx_ * ny_; ++n) {
        Real C = 0.0;
        for (int q = 0; q < D2Q9::Q; ++q) {
            C += g_[species][n * D2Q9::Q + q];
        }
        C_[species][n] = C;
    }
}

void AdvectionDiffusion::applySourceSink(
    const CapsuleSystem& capsules,
    const LatticeField& fluid_field,
    const std::vector<Real>& release_rates,
    const std::vector<Real>& absorption_rates) {
    int ncaps = capsules.numCapsules();

    // Resize per-capsule tracking arrays if needed
    if (static_cast<int>(capsule_released_.size()) < ncaps) {
        capsule_released_.resize(ncaps, 0.0);
        capsule_absorbed_.resize(ncaps, 0.0);
    }

    // For each capsule, add/remove concentration at its node positions
    for (int c = 0; c < ncaps; ++c) {
        const auto& cap = capsules[c];
        int type = cap.getType();

        Real release = (type < static_cast<int>(release_rates.size()))
                       ? release_rates[type] : 0.0;
        Real absorb = (type < static_cast<int>(absorption_rates.size()))
                      ? absorption_rates[type] : 0.0;

        for (int ni = 0; ni < cap.numNodes(); ++ni) {
            Vec2d pos = cap.nodePosition(ni);
            int ix = static_cast<int>(std::floor(pos.x + 0.5));
            int iy = static_cast<int>(std::floor(pos.y + 0.5));
            ix = ((ix % nx_) + nx_) % nx_;
            iy = std::max(0, std::min(ny_ - 1, iy));
            // Exchange only with fluid: a source inside a wall or obstacle
            // would be trapped there and never transported.
            if (fluid_field.cellType(ix, iy) == CellType::SOLID) continue;

            for (int s = 0; s < n_species_; ++s) {
                int n = idx(ix, iy);

                const Real C_old = C_[s][n];

                // Release
                C_[s][n] += release;
                capsule_released_[c] += release;

                // Absorption (only absorb what's available)
                Real actual_absorb = std::min(absorb, C_[s][n]);
                C_[s][n] -= actual_absorb;
                capsule_absorbed_[c] += actual_absorb;

                // Add the source to the populations (g_q += w_q * dC). This
                // keeps the non-equilibrium part, i.e. the local advective and
                // diffusive fluxes, instead of resetting them to zero.
                const Real dC = C_[s][n] - C_old;
                for (int q = 0; q < D2Q9::Q; ++q) {
                    g_[s][n * D2Q9::Q + q] += D2Q9::w[q] * dC;
                }
            }
        }
    }
}

Real AdvectionDiffusion::getConcentration(int x, int y, int species) const {
    if (x < 0 || x >= nx_ || y < 0 || y >= ny_) return 0.0;
    if (species < 0 || species >= n_species_) return 0.0;
    return C_[species][idx(x, y)];
}

const Real* AdvectionDiffusion::concentrationData(int species) const {
    if (species < 0 || species >= n_species_) return nullptr;
    return C_[species].data();
}

Real* AdvectionDiffusion::concentrationData(int species) {
    if (species < 0 || species >= n_species_) return nullptr;
    return C_[species].data();
}

// ── Physics-based chemistry: leaching + Langmuir adsorption ──────────────────
//
// Per membrane node k with arc length ds_k (all transfers are masses per step):
//
//   leaching   m_L = k_leach (C_in − C_s) ds_k
//              C_in = C_eq                         (infinite reservoir)
//              C_in = C_eq · M_p / M_p0            (finite, well-mixed carrier:
//                                                   first-order release
//                                                   dM_p/dt = −k P C_eq M_p/M_p0)
//   adsorption n_k = Γ_k ds_k (stored amount),  Γ = n_k / ds_k,
//              dΓ = k_a C_s (1 − Γ/Γ_max) − k_d Γ,  0 ≤ n_k ≤ Γ_max ds_k
//
// C_s is the Peskin-interpolated fluid concentration over fluid nodes only, and
// the net mass is spread with the same (renormalised) kernel over fluid nodes
// only. Removal from the fluid is limited to what the kernel support holds, and
// any limitation is fed back to the reservoir/adsorbed amount, so
// fluid + adsorbed + reservoir is conserved to round-off.
void AdvectionDiffusion::applyChemistry(
    const CapsuleSystem& capsules,
    const LatticeField& fluid_field,
    const std::vector<Real>& release_rates,
    const std::vector<Real>& absorption_rates,
    const ScalarParams& sp)
{
    int ncaps = capsules.numCapsules();

    // Lazy-init all per-capsule tracking arrays
    if (static_cast<int>(capsule_released_.size()) < ncaps) {
        capsule_released_.resize(ncaps, 0.0);
        capsule_absorbed_.resize(ncaps, 0.0);
    }
    if (static_cast<int>(capsule_Mp_.size()) < ncaps) {
        int old_sz = static_cast<int>(capsule_Mp_.size());
        capsule_Mp_.resize(ncaps, -1.0);  // -1 = infinite reservoir
        for (int c = old_sz; c < ncaps; ++c) {
            int type = capsules[c].getType();
            if (type < static_cast<int>(sp.M_p_initial.size()) &&
                sp.M_p_initial[type] > 0.0)
                capsule_Mp_[c] = sp.M_p_initial[type];
        }
    }
    if (static_cast<int>(gamma_nodes_.size()) < ncaps) gamma_nodes_.resize(ncaps);
    if (static_cast<int>(node_ds_.size()) < ncaps)     node_ds_.resize(ncaps);

    const int Lx = nx_;  // periodic wrap in x only (same as IBM spreading)

    for (int c = 0; c < ncaps; ++c) {
        const auto& cap = capsules[c];
        int type = cap.getType();
        int Nn   = cap.numNodes();

        auto par = [&](const std::vector<Real>& v, Real def) {
            return (type < static_cast<int>(v.size())) ? v[type] : def;
        };
        const Real k_L  = par(sp.k_leach, 0.0);
        const Real Ceq  = par(sp.C_eq, 0.0);
        const Real Mp0  = par(sp.M_p_initial, 0.0);
        const Real k_a  = par(sp.k_adsorb, 0.0);
        const Real k_d  = par(sp.k_desorb, 0.0);
        const Real Gmax = par(sp.Gamma_max, 1.0);
        const Real const_release = par(release_rates, 0.0);
        const Real const_absorb  = par(absorption_rates, 0.0);

        if (static_cast<int>(gamma_nodes_[c].size()) != Nn) gamma_nodes_[c].assign(Nn, 0.0);
        if (static_cast<int>(node_ds_[c].size()) != Nn)     node_ds_[c].assign(Nn, 0.0);

        // Interior concentration of a finite, well-mixed carrier (fixed during
        // this step so that every node sees the same driving force)
        const bool finite = capsule_Mp_[c] >= 0.0;
        const Real C_in = (finite && Mp0 > 0.0) ? Ceq * capsule_Mp_[c] / Mp0 : Ceq;

        for (int k = 0; k < Nn; ++k) {
            Vec2d pos = cap.nodePosition(k);

            // Arc-length segment ds (average of adjacent half-edges)
            Vec2d pp = cap.nodePosition((k + 1) % Nn);
            Vec2d pm = cap.nodePosition((k - 1 + Nn) % Nn);
            Real dxp = pp.x - pos.x, dyp = pp.y - pos.y;
            Real dxm = pos.x - pm.x, dym = pos.y - pm.y;
            dxp -= Lx * std::round(dxp / Lx);
            dxm -= Lx * std::round(dxm / Lx);
            Real ds = 0.5 * (std::sqrt(dxp*dxp + dyp*dyp) + std::sqrt(dxm*dxm + dym*dym));
            if (ds < 1e-12) ds = 1.0;
            node_ds_[c][k] = ds;

            // ── Kernel support restricted to fluid nodes ───────────────────
            int ix0 = static_cast<int>(std::floor(pos.x));
            int iy0 = static_cast<int>(std::floor(pos.y));
            int  sn[16];
            Real sw[16];
            int  ns = 0;
            Real wsum = 0.0;
            for (int dy = -1; dy <= 2; ++dy) {
                int jy = iy0 + dy;
                if (jy < 0 || jy >= ny_) continue;
                for (int dx = -1; dx <= 2; ++dx) {
                    int jx = ((ix0 + dx) % Lx + Lx) % Lx;
                    if (fluid_field.cellType(jx, jy) == CellType::SOLID) continue;
                    Real w = PeskinDelta::delta2d(pos.x - static_cast<Real>(ix0 + dx),
                                                  pos.y - static_cast<Real>(jy));
                    if (w < 1e-15) continue;
                    sn[ns] = idx(jx, jy); sw[ns] = w; ++ns; wsum += w;
                }
            }
            if (ns == 0 || wsum < 1e-12) continue;
            for (int i = 0; i < ns; ++i) sw[i] /= wsum;

            for (int s = 0; s < n_species_; ++s) {
                Real* Cs = C_[s].data();
                Real C_surf = 0.0;
                for (int i = 0; i < ns; ++i) C_surf += Cs[sn[i]] * sw[i];

                // ── Leaching (mass per step, + = into the fluid) ─────────────
                Real m_leach = 0.0;
                if (k_L > 0.0) {
                    m_leach = k_L * (C_in - C_surf) * ds;
                    if (finite && m_leach > 0.0)
                        m_leach = std::min(m_leach, capsule_Mp_[c]);
                } else if (const_release != 0.0 || const_absorb != 0.0) {
                    // constant-rate fallback; never absorb more than is there
                    m_leach = (const_release - std::min(const_absorb, std::max(Real(0), C_surf))) * ds;
                }

                // ── Langmuir adsorption on the stored amount n_k ─────────────
                Real m_ads = 0.0;   // + = taken from the fluid onto the membrane
                Real& n_k = gamma_nodes_[c][k];
                if (k_a > 0.0 || k_d > 0.0) {
                    const Real Gamma  = n_k / ds;
                    const Real dGamma = k_a * C_surf * (1.0 - Gamma / Gmax) - k_d * Gamma;
                    const Real n_new  = std::max(0.0, std::min(Gmax * ds, n_k + dGamma * ds));
                    m_ads = n_new - n_k;
                }

                // ── Limit net removal to the mass the support holds ──────────
                Real m_net = m_leach - m_ads;
                if (m_net < 0.0) {
                    Real scale = 1.0;
                    for (int i = 0; i < ns; ++i) {
                        const Real need = -m_net * sw[i];
                        const Real avail = std::max(Real(0), Cs[sn[i]]);  // LBM undershoot can give C < 0
                        if (need > avail) scale = std::min(scale, avail / need);
                    }
                    if (scale < 1.0) {
                        // scale back only the components that remove mass
                        if (m_leach < 0.0) m_leach *= scale;
                        if (m_ads   > 0.0) m_ads   *= scale;
                        m_net = m_leach - m_ads;
                    }
                }

                // ── Book-keeping on the membrane side ────────────────────────
                n_k += m_ads;
                if (finite && k_L > 0.0) capsule_Mp_[c] = std::max(0.0, capsule_Mp_[c] - m_leach);
                if (m_net > 0.0) capsule_released_[c] += m_net;
                else             capsule_absorbed_[c] -= m_net;
                if (m_net == 0.0) continue;

                // ── Spread net mass to the fluid (g_q += w_q dC) ─────────────
                for (int i = 0; i < ns; ++i) {
                    const Real dC = m_net * sw[i];
                    Cs[sn[i]] += dC;
                    Real* gn = &g_[s][sn[i] * D2Q9::Q];
                    for (int q = 0; q < D2Q9::Q; ++q) gn[q] += D2Q9::w[q] * dC;
                }
            }
        }
    }
}

// ── Gamma flat-buffer helpers (for checkpoint I/O) ──────────────────────────
int AdvectionDiffusion::totalGammaNodes() const {
    int total = 0;
    for (const auto& g : gamma_nodes_) total += static_cast<int>(g.size());
    return total;
}

const Real* AdvectionDiffusion::gammaData() const {
    // Sync flat buffer from nested vector
    gamma_flat_.clear();
    gamma_flat_.reserve(totalGammaNodes());
    for (const auto& g : gamma_nodes_)
        gamma_flat_.insert(gamma_flat_.end(), g.begin(), g.end());
    return gamma_flat_.data();
}

void AdvectionDiffusion::syncGammaFromFlat(const CapsuleSystem& capsules) {
    int ncaps = capsules.numCapsules();
    gamma_nodes_.resize(ncaps);
    int offset = 0;
    for (int c = 0; c < ncaps; ++c) {
        int nn = capsules[c].numNodes();
        gamma_nodes_[c].resize(nn, 0.0);
        for (int k = 0; k < nn && offset < static_cast<int>(gamma_flat_.size()); ++k)
            gamma_nodes_[c][k] = gamma_flat_[offset++];
    }
}

} // namespace softflow
