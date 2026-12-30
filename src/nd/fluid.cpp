// SoftFlow 3.0 stage 1: three-dimensional lattice Boltzmann fluid.
// See fluid.h for the model. References:
//   Guo, Zheng & Shi, Phys. Rev. E 65, 046308 (2002)   forcing
//   Guo, Zheng & Shi, Chinese Phys. 11, 366 (2002)     non-equilibrium extrapolation
//   Ginzburg, Verhaeghe & d'Humieres, CiCP 3, 427 (2008)  TRT, Lambda = 3/16
//   Latt & Chopard, Math. Comput. Simul. 72, 165 (2006)   regularised BGK
//   Krueger et al., The Lattice Boltzmann Method (Springer 2017), ch. 5-7
#include "checkpoint_io.h"
#include "fluid.h"

#include <softflow/build_info.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace softflow::nd {

namespace {

inline bool periodicAxis(const LBFluidParams& p, int a) {
    return p.faces[2 * a] == LBFace::PERIODIC;
}

}  // namespace

bool builtWithFastMath() {
#if defined(__FAST_MATH__) || defined(__ASSOCIATIVE_MATH__) || defined(__RECIPROCAL_MATH__)
    return true;
#else
    const char* f = build_info::cxx_flags;   // the flags CMake compiled the library with
    return std::strstr(f, "fast-math") != nullptr || std::strstr(f, "fp:fast") != nullptr;
#endif
}

template <class L>
LBFluid<L>::LBFluid(const LBFluidParams& p)
    : p_(p), grid_({{p.nx, p.ny, p.nz}}), N_(grid_.size()) {
    if (!(p.tau > 0.5)) throw std::invalid_argument("LBFluid: tau must be > 0.5");
    if (!(p.rho0 > 0.0)) throw std::invalid_argument("LBFluid: rho0 must be > 0");
    for (int a = 0; a < 3; ++a) {
        const bool lo = p.faces[2 * a] == LBFace::PERIODIC, hi = p.faces[2 * a + 1] == LBFace::PERIODIC;
        if (lo != hi) throw std::invalid_argument("LBFluid: a periodic axis must be periodic on both faces");
        if (a > 0)
            for (int s = 0; s < 2; ++s) {
                const LBFace f = p.faces[2 * a + s];
                if (f == LBFace::VELOCITY || f == LBFace::PRESSURE)
                    throw std::invalid_argument("LBFluid: velocity and pressure planes are on the x faces only");
            }
    }
    if (L::D == 2) {
        if (p.nz != 1) throw std::invalid_argument("LBFluid: a 2D lattice needs nz = 1");
        if (p.faces[4] != LBFace::PERIODIC || p.faces[5] != LBFace::PERIODIC)
            throw std::invalid_argument("LBFluid: a 2D lattice has no z walls");
        if (p.body_force[2] != 0.0 || p.inlet_velocity[2] != 0.0)
            throw std::invalid_argument("LBFluid: a 2D lattice has no z velocity or force");
    }
    if (p.collision == LBCollision::TRT && !(p.trt_lambda > 0.0))
        throw std::invalid_argument("LBFluid: trt_lambda must be > 0");
    if (p.rheology != LBRheology::NEWTONIAN && !(p.nn_tau_min > 0.5 && p.nn_tau_max > p.nn_tau_min))
        throw std::invalid_argument("LBFluid: need 0.5 < nn_tau_min < nn_tau_max");
    f_.assign(static_cast<size_t>(L::Q * N_), 0.0);
    ftmp_.assign(f_.size(), 0.0);
    rho_.assign(N_, p.rho0);
    for (auto& v : u_) v.assign(N_, 0.0);
    shear_.assign(N_, 0.0);
    solid_.assign(N_, 0);
    if (p.rheology != LBRheology::NEWTONIAN) tau_.assign(N_, p.tau);
    has_gravity_ = p.gravity[0] != 0.0 || p.gravity[1] != 0.0 || p.gravity[2] != 0.0;
    if (L::D == 2 && p.gravity[2] != 0.0) throw std::invalid_argument("LBFluid: a 2D lattice has no z gravity");
    if (p.collision == LBCollision::MRT) {
        if (!(p.mrt_lambda > 0.0)) throw std::invalid_argument("LBFluid: mrt_lambda must be > 0");
        if (!(p.mrt_s_bulk > 0.0 && p.mrt_s_bulk < 2.0) || !(p.mrt_s_ghost > 0.0 && p.mrt_s_ghost < 2.0))
            throw std::invalid_argument("LBFluid: MRT rates must be in (0, 2)");
        buildMRT();
    }
    if (!(p.inlet_density > 0.0) || !(p.outlet_density > 0.0))
        throw std::invalid_argument("LBFluid: inlet and outlet densities must be > 0");
    if (p.sc_G != 0.0) {
        if (p.sc_eos != 0 && p.sc_eos != 1) throw std::invalid_argument("LBFluid: sc_eos must be 0 or 1");
        if (!(p.sc_rho0 > 0.0)) throw std::invalid_argument("LBFluid: sc_rho0 must be > 0");
        for (auto& v : scF_) v.assign(N_, 0.0);
    }
    if (p.free_surface) {
        if (!(p.fs_rho_atm > 0.0) || !(p.fs_threshold > 0.0))
            throw std::invalid_argument("LBFluid: fs_rho_atm and fs_threshold must be > 0");
        empty_.assign(N_, 0);
    }
}

template <class L>
void LBFluid<L>::setEmptyMask(const std::vector<std::uint8_t>& mask) {
    if (!p_.free_surface) throw std::invalid_argument("LBFluid: empty nodes need free_surface = true");
    if (static_cast<Index>(mask.size()) != N_) throw std::invalid_argument("LBFluid: empty mask size != nx*ny*nz");
    for (Index n = 0; n < N_; ++n) empty_[n] = (mask[n] && !solid_[n]) ? 1 : 0;
}

template <class L>
Real LBFluid<L>::psi(Real rho) const {
    if (rho < 1e-12) return 0.0;
    if (p_.sc_eos == 1) {
        Real eta = std::min(p_.sc_b * rho / 4.0, 0.95);
        const Real e2 = eta * eta, e3 = e2 * eta, om = 1.0 - eta;
        const Real pcs = rho * p_.sc_R * p_.sc_T * (1.0 + eta + e2 - e3) / (om * om * om) - p_.sc_a * rho * rho;
        const Real arg = 2.0 * (pcs - rho * cs2) / (p_.sc_G * cs2);
        return arg > 0.0 ? std::sqrt(arg) : 0.0;
    }
    return p_.sc_rho0 * (1.0 - std::exp(-rho / p_.sc_rho0));
}

template <class L>
void LBFluid<L>::shanChenForces() {
    const Index n3[3] = {grid_.n[0], grid_.n[1], grid_.n[2]};
    bool per[3];
    for (int a = 0; a < 3; ++a) per[a] = periodicAxis(p_, a);
    const Real G = p_.sc_G;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (Index z = 0; z < n3[2]; ++z)
        for (Index y = 0; y < n3[1]; ++y)
            for (Index x = 0; x < n3[0]; ++x) {
                const Index n = x + n3[0] * (y + n3[1] * z);
                if (solid_[n] || emptyAt(n)) { scF_[0][n] = scF_[1][n] = scF_[2][n] = 0.0; continue; }
                const Real ph = psi(rho_[n]);
                const Index pnt[3] = {x, y, z};
                Real F[3] = {0.0, 0.0, 0.0};
                for (int q = 1; q < L::Q; ++q) {
                    Index s[3];
                    bool out = false;
                    for (int a = 0; a < 3; ++a) {
                        s[a] = pnt[a] + L::c[q][a];
                        if (s[a] < 0 || s[a] >= n3[a]) {
                            if (per[a]) s[a] = (s[a] + n3[a]) % n3[a];
                            else out = true;
                        }
                    }
                    Real pn = ph;   // walls, open planes, solid and empty nodes: local psi (neutral)
                    if (!out) {
                        const Index m = s[0] + n3[0] * (s[1] + n3[1] * s[2]);
                        if (!solid_[m] && !emptyAt(m)) pn = psi(rho_[m]);
                    }
                    for (int a = 0; a < 3; ++a) F[a] += L::w[q] * pn * L::c[q][a];
                }
                for (int a = 0; a < 3; ++a) scF_[a][n] = -G * ph * F[a];
            }
}

template <class L>
std::vector<Real> LBFluid<L>::pressure() const {
    std::vector<Real> p(N_, 0.0);
    for (Index n = 0; n < N_; ++n) {
        if (solid_[n] || emptyAt(n)) continue;
        const Real ps = p_.sc_G != 0.0 ? psi(rho_[n]) : 0.0;
        p[n] = rho_[n] * cs2 + 0.5 * p_.sc_G * cs2 * ps * ps;
    }
    return p;
}

template <class L>
void LBFluid<L>::freeSurfaceStep() {
    const Index n3[3] = {grid_.n[0], grid_.n[1], grid_.n[2]};
    bool per[3];
    for (int a = 0; a < 3; ++a) per[a] = periodicAxis(p_, a);
    // "up" is against gravity along its largest component (+y without gravity, as in 2D)
    int up = 1, sgn = 1;
    {
        Real gm = 0.0;
        for (int a = 0; a < 3; ++a)
            if (std::abs(p_.gravity[a]) > gm) { gm = std::abs(p_.gravity[a]); up = a; sgn = p_.gravity[a] > 0 ? -1 : 1; }
    }
    const Real trig = p_.fs_rho_atm * (1.0 + p_.fs_threshold);
    const Real drain = p_.fs_rho_atm * (1.0 - 5.0 * p_.fs_threshold);
    std::vector<Index> wet, dry;
    auto neighbour = [&](Index x, Index y, Index z, int q, Index& m) {
        const Index pnt[3] = {x, y, z};
        Index s[3];
        for (int a = 0; a < 3; ++a) {
            s[a] = pnt[a] + L::c[q][a];
            if (s[a] < 0 || s[a] >= n3[a]) {
                if (!per[a]) return false;
                s[a] = (s[a] + n3[a]) % n3[a];
            }
        }
        m = s[0] + n3[0] * (s[1] + n3[1] * s[2]);
        return true;
    };
    for (Index z = 0; z < n3[2]; ++z)
        for (Index y = 0; y < n3[1]; ++y)
            for (Index x = 0; x < n3[0]; ++x) {
                const Index n = x + n3[0] * (y + n3[1] * z);
                if (solid_[n]) continue;
                if (empty_[n]) {
                    for (int q = 1; q < L::Q; ++q) {
                        Index m;
                        if (!neighbour(x, y, z, q, m) || solid_[m] || empty_[m]) continue;
                        if (rho_[m] > trig) { wet.push_back(n); break; }
                    }
                } else if (rho_[n] < drain) {
                    for (int q = 1; q < L::Q; ++q) {
                        if (L::c[q][up] * sgn <= 0) continue;   // only neighbours above
                        Index m;
                        if (neighbour(x, y, z, q, m) && empty_[m]) { dry.push_back(n); break; }
                    }
                }
            }
    // wetting keeps the populations streamed in (mass-conserving); emptying refills at rho_atm
    for (Index n : wet) {
        empty_[n] = 0;
        Real r = 0.0, m[3] = {0, 0, 0};
        for (int q = 0; q < L::Q; ++q) {
            const Real fq = f_[q * N_ + n];
            r += fq;
            for (int a = 0; a < 3; ++a) m[a] += fq * L::c[q][a];
        }
        rho_[n] = r;
        Real F[3];
        nodeForce(n, r, F);
        for (int a = 0; a < 3; ++a) u_[a][n] = r > 1e-10 ? (m[a] + 0.5 * F[a]) / r : 0.0;
    }
    for (Index n : dry) {
        empty_[n] = 1;
        rho_[n] = 0.0;
        u_[0][n] = u_[1][n] = u_[2][n] = 0.0;
    }
    wetted_ += static_cast<std::int64_t>(wet.size());
    const Real zero[3] = {0.0, 0.0, 0.0};
    for (Index n = 0; n < N_; ++n)
        if (empty_[n])
            for (int q = 0; q < L::Q; ++q) f_[q * N_ + n] = feq<L>(q, p_.fs_rho_atm, zero);
}

// Orthogonal moments by Gram-Schmidt on the lattice velocities (unweighted
// inner product, as in d'Humieres et al. 2002): 1, c, c^2, the five traceless
// second moments, then the odd and even higher polynomials. For D3Q19 the
// span and classes are those of the paper's basis; D3Q27 adds the remaining
// monomials. Each row keeps the class of the polynomial it came from.
template <class L>
void LBFluid<L>::buildMRT() {
    constexpr int Q = L::Q;
    using Poly = std::function<Real(const int*)>;
    std::vector<std::pair<Poly, int>> cand = {
        {[](const int*) { return 1.0; }, 0},
        {[](const int* c) { return Real(c[0]); }, 0},
        {[](const int* c) { return Real(c[1]); }, 0},
        {[](const int* c) { return Real(c[2]); }, 0},
        {[](const int* c) { return Real(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]); }, 2},
        {[](const int* c) { return Real(2 * c[0] * c[0] - c[1] * c[1] - c[2] * c[2]); }, 1},
        {[](const int* c) { return Real(c[1] * c[1] - c[2] * c[2]); }, 1},
        {[](const int* c) { return Real(c[0] * c[1]); }, 1},
        {[](const int* c) { return Real(c[1] * c[2]); }, 1},
        {[](const int* c) { return Real(c[0] * c[2]); }, 1},
    };
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            for (int d = 0; d < 3; ++d) {
                const int deg = a + b + d;
                if (deg < 2) continue;
                cand.push_back({[a, b, d](const int* c) {
                    return std::pow(Real(c[0]), a) * std::pow(Real(c[1]), b) * std::pow(Real(c[2]), d);
                }, deg % 2 ? 3 : 4});
            }
    std::vector<std::array<Real, Q>> rows;
    mrtClass_.clear();
    for (const auto& [poly, cls] : cand) {
        if (static_cast<int>(rows.size()) == Q) break;
        std::array<Real, Q> v{};
        for (int q = 0; q < Q; ++q) {
            const int c[3] = {L::c[q][0], L::c[q][1], L::c[q][2]};
            v[q] = poly(c);
        }
        for (const auto& r : rows) {
            Real dot = 0.0, rr = 0.0;
            for (int q = 0; q < Q; ++q) { dot += v[q] * r[q]; rr += r[q] * r[q]; }
            for (int q = 0; q < Q; ++q) v[q] -= dot / rr * r[q];
        }
        Real nn = 0.0;
        for (int q = 0; q < Q; ++q) nn += v[q] * v[q];
        if (nn < 1e-9) continue;   // not independent on this lattice
        rows.push_back(v);
        mrtClass_.push_back(cls);
    }
    if (static_cast<int>(rows.size()) != Q) throw std::logic_error("LBFluid: MRT basis is incomplete");
    // M has orthogonal rows: M^-1 = M^T diag(1 / |row|^2)
    mrtM_.assign(static_cast<size_t>(Q * Q), 0.0);
    mrtMinv_.assign(static_cast<size_t>(Q * Q), 0.0);
    for (int k = 0; k < Q; ++k) {
        Real nn = 0.0;
        for (int q = 0; q < Q; ++q) nn += rows[k][q] * rows[k][q];
        for (int q = 0; q < Q; ++q) {
            mrtM_[static_cast<size_t>(k * Q + q)] = rows[k][q];
            mrtMinv_[static_cast<size_t>(q * Q + k)] = rows[k][q] / nn;
        }
    }
}

template <class L>
void LBFluid<L>::setSolid(Index x, Index y, Index z, bool solid) {
    solid_[grid_.index({{x, y, z}})] = solid ? 1 : 0;
}

template <class L>
void LBFluid<L>::setSolidMask(const std::vector<std::uint8_t>& mask) {
    if (static_cast<Index>(mask.size()) != N_) throw std::invalid_argument("LBFluid: mask size != nx*ny*nz");
    solid_ = mask;
}

template <class L>
void LBFluid<L>::setInletProfile(const std::vector<Real>& ux, const std::vector<Real>& uy,
                                 const std::vector<Real>& uz) {
    const size_t m = static_cast<size_t>(grid_.n[1] * grid_.n[2]);
    if (ux.empty() && uy.empty() && uz.empty()) {
        for (auto& v : inlet_profile_) v.clear();
        return;
    }
    if (ux.size() != m || uy.size() != m || uz.size() != m)
        throw std::invalid_argument("LBFluid: inlet profile size != ny*nz");
    inlet_profile_ = {ux, uy, uz};
}

template <class L>
void LBFluid<L>::initialize(const std::array<Real, 3>& u) {
    std::vector<Real> r(N_, p_.rho0), a(N_, u[0]), b(N_, u[1]), c(N_, u[2]);
    initializeFields(r, a, b, c);
}

template <class L>
void LBFluid<L>::initializeFields(const std::vector<Real>& rho, const std::vector<Real>& ux,
                                  const std::vector<Real>& uy, const std::vector<Real>& uz) {
    if (static_cast<Index>(rho.size()) != N_ || static_cast<Index>(ux.size()) != N_ ||
        static_cast<Index>(uy.size()) != N_ || static_cast<Index>(uz.size()) != N_)
        throw std::invalid_argument("LBFluid: field size != nx*ny*nz");
    if (!scF_[0].empty()) {   // the Shan-Chen force of the given densities enters the equilibrium
        for (Index n = 0; n < N_; ++n) rho_[n] = solid_[n] ? 0.0 : rho[n];
        shanChenForces();
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (Index n = 0; n < N_; ++n) {
        if (solid_[n]) {
            for (int q = 0; q < L::Q; ++q) f_[q * N_ + n] = 0.0;
            continue;
        }
        // Equilibrium at u - F/(2 rho), so that the macroscopic velocity
        // (which adds F/2 back, Guo forcing) is exactly the given u.
        const Real r = rho[n];
        if (emptyAt(n)) {
            const Real zero[3] = {0.0, 0.0, 0.0};
            for (int q = 0; q < L::Q; ++q) f_[q * N_ + n] = feq<L>(q, p_.fs_rho_atm, zero);
            continue;
        }
        Real F[3] = {p_.body_force[0], p_.body_force[1], p_.body_force[2]};
        if (has_gravity_)
            for (int a = 0; a < 3; ++a) F[a] += r * p_.gravity[a];
        if (!scF_[0].empty())
            for (int a = 0; a < 3; ++a) F[a] += scF_[a][n];
        const Real v[3] = {ux[n] - F[0] / (2.0 * r), uy[n] - F[1] / (2.0 * r), uz[n] - F[2] / (2.0 * r)};
        for (int q = 0; q < L::Q; ++q) f_[q * N_ + n] = feq<L>(q, r, v);
    }
    if (!tau_.empty()) std::fill(tau_.begin(), tau_.end(), p_.tau);
    step_ = 0;
    macroscopic();
}

template <class L>
void LBFluid<L>::macroscopic() {
    if (!scF_[0].empty() || !empty_.empty()) {
        // Shan-Chen: densities first, then the force from them, then velocities;
        // free surface: empty nodes show rho = 0, then wet/dry and refill
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Index n = 0; n < N_; ++n) {
            if (solid_[n] || emptyAt(n)) { rho_[n] = 0.0; u_[0][n] = u_[1][n] = u_[2][n] = 0.0; continue; }
            Real r = 0.0, m[3] = {0.0, 0.0, 0.0};
            for (int q = 0; q < L::Q; ++q) {
                const Real fq = f_[q * N_ + n];
                r += fq;
                m[0] += fq * L::c[q][0];
                m[1] += fq * L::c[q][1];
                m[2] += fq * L::c[q][2];
            }
            rho_[n] = r;
            for (int a = 0; a < 3; ++a) u_[a][n] = m[a];
        }
        if (!scF_[0].empty()) shanChenForces();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Index n = 0; n < N_; ++n) {
            if (solid_[n] || emptyAt(n)) continue;
            Real F[3];
            nodeForce(n, rho_[n], F);
            for (int a = 0; a < 3; ++a) u_[a][n] = (u_[a][n] + 0.5 * F[a]) / rho_[n];
        }
        if (!empty_.empty()) freeSurfaceStep();
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (Index n = 0; n < N_; ++n) {
        if (solid_[n]) { rho_[n] = 0.0; u_[0][n] = u_[1][n] = u_[2][n] = 0.0; continue; }
        Real r = 0.0, m[3] = {0.0, 0.0, 0.0};
        for (int q = 0; q < L::Q; ++q) {
            const Real fq = f_[q * N_ + n];
            r += fq;
            m[0] += fq * L::c[q][0];
            m[1] += fq * L::c[q][1];
            m[2] += fq * L::c[q][2];
        }
        Real F[3];
        nodeForce(n, r, F);
        rho_[n] = r;
        for (int a = 0; a < 3; ++a) u_[a][n] = (m[a] + 0.5 * F[a]) / r;
    }
}

template <class L>
Real LBFluid<L>::tauFromShear(Real g) const {
    Real nu;
    if (p_.rheology == LBRheology::POWER_LAW) {
        nu = p_.nn_K * std::pow(std::max(g, 1e-14), p_.nn_n - 1.0);
    } else {
        const Real lg = p_.nn_lambda * g;
        nu = p_.nn_nu_inf + (p_.nn_nu_0 - p_.nn_nu_inf) * std::pow(1.0 + lg * lg, 0.5 * (p_.nn_n - 1.0));
    }
    const Real t = 3.0 * nu + 0.5;
    return std::min(std::max(t, p_.nn_tau_min), p_.nn_tau_max);
}

template <class L>
void LBFluid<L>::setViscosityField(std::vector<Real> m) {
    if (m.size() != static_cast<size_t>(N_)) throw std::invalid_argument("setViscosityField: one value per node");
    for (Real v : m)
        if (!(v > 0.0)) throw std::invalid_argument("setViscosityField: multipliers must be > 0");
    visc_ = std::move(m);
}

template <class L>
void LBFluid<L>::collideNode(Index n, Real* out) {
    const bool newtonian = p_.rheology == LBRheology::NEWTONIAN;
    const bool need_pi = !newtonian || p_.collision == LBCollision::REGULARIZED;
    Real F[3];
    nodeForce(n, F);
    const Real r = rho_[n];
    const Real u[3] = {u_[0][n], u_[1][n], u_[2][n]};
    Real tau = newtonian ? p_.tau : tau_[n];
    if (!visc_.empty()) tau = 0.5 + (tau - 0.5) * visc_[n];
    const Real om = 1.0 / tau;
    Real f[L::Q], fe[L::Q], S[L::Q];
    const Real uF = u[0] * F[0] + u[1] * F[1] + u[2] * F[2];
    for (int q = 0; q < L::Q; ++q) {
        f[q] = f_[q * N_ + n];
        fe[q] = feq<L>(q, r, u);
        const Real cu = L::c[q][0] * u[0] + L::c[q][1] * u[1] + L::c[q][2] * u[2];
        const Real cF = L::c[q][0] * F[0] + L::c[q][1] * F[1] + L::c[q][2] * F[2];
        S[q] = L::w[q] * ((cF - uF) / cs2 + cu * cF / cs4);
    }
    Real Pi[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    if (need_pi) {
        for (int q = 0; q < L::Q; ++q) {
            const Real d = f[q] - fe[q];
            for (int a = 0; a < 3; ++a)
                for (int b = a; b < 3; ++b) Pi[a][b] += L::c[q][a] * L::c[q][b] * d;
        }
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < a; ++b) Pi[a][b] = Pi[b][a];
    }
    // Shear rate from the forcing-corrected non-equilibrium stress:
    //   S_ab = -(Pi_ab + (F_a u_b + u_a F_b)/2) / (2 rho cs2 tau)
    if (need_pi) {
        Real ss = 0.0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                const Real s = -(Pi[a][b] + 0.5 * (F[a] * u[b] + u[a] * F[b])) / (2.0 * r * cs2 * tau);
                ss += s * s;
            }
        const Real g = std::sqrt(2.0 * ss);
        shear_[n] = g;
        if (!newtonian) tau_[n] = tauFromShear(g);   // used from the next step on
    }
    switch (p_.collision) {
    case LBCollision::BGK:
        for (int q = 0; q < L::Q; ++q)
            out[q] = f[q] - om * (f[q] - fe[q]) + (1.0 - 0.5 * om) * S[q];
        break;
    case LBCollision::TRT: {
        const Real omm = 1.0 / (p_.trt_lambda / (tau - 0.5) + 0.5);
        for (int q = 0; q < L::Q; ++q) {
            const int o = L::opp[q];
            const Real fp = 0.5 * (f[q] + f[o]), fm = 0.5 * (f[q] - f[o]);
            const Real ep = 0.5 * (fe[q] + fe[o]), em = 0.5 * (fe[q] - fe[o]);
            const Real sp = 0.5 * (S[q] + S[o]), sm = 0.5 * (S[q] - S[o]);
            out[q] = f[q] - om * (fp - ep) - omm * (fm - em)
                             + (1.0 - 0.5 * om) * sp + (1.0 - 0.5 * omm) * sm;
        }
        break;
    }
    case LBCollision::MRT: {
        constexpr int Q = L::Q;
        const Real sq = 1.0 / (p_.mrt_lambda / (tau - 0.5) + 0.5);
        Real dm[Q];
        for (int k = 0; k < Q; ++k) {
            const Real* Mk = &mrtM_[static_cast<size_t>(k * Q)];
            Real mk = 0.0, sk = 0.0;
            for (int q = 0; q < Q; ++q) { mk += Mk[q] * (f[q] - fe[q]); sk += Mk[q] * S[q]; }
            Real rate;
            switch (mrtClass_[static_cast<size_t>(k)]) {
            case 2: rate = p_.mrt_s_bulk; break;
            case 3: rate = sq; break;
            case 4: rate = p_.mrt_s_ghost; break;
            default: rate = om; break;   // conserved (any rate gives the same) and shear
            }
            dm[k] = -rate * mk + (1.0 - 0.5 * rate) * sk;
        }
        for (int q = 0; q < Q; ++q) {
            const Real* Mi = &mrtMinv_[static_cast<size_t>(q * Q)];
            Real d = 0.0;
            for (int k = 0; k < Q; ++k) d += Mi[k] * dm[k];
            out[q] = f[q] + d;
        }
        break;
    }
    case LBCollision::REGULARIZED: {
        // With Guo forcing the physical non-equilibrium part is
        // g = f - feq + S/2 (its second moment Pi + (F u + u F)/2), and
        // BGK reads f* = feq + (1 - om) g + S/2. Regularising projects g
        // onto its second-order Hermite part.
        Real G[3][3];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) G[a][b] = Pi[a][b] + 0.5 * (F[a] * u[b] + u[a] * F[b]);
        for (int q = 0; q < L::Q; ++q) {
            Real QG = 0.0;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    QG += (L::c[q][a] * L::c[q][b] - (a == b ? cs2 : 0.0)) * G[a][b];
            const Real g1 = L::w[q] / (2.0 * cs4) * QG;
            out[q] = fe[q] + (1.0 - om) * g1 + 0.5 * S[q];
        }
        break;
    }
    }
}

template <class L>
void LBFluid<L>::collideBlock(Index n0, Real (*out)[kBlock]) {
    // collideNode() for kBlock consecutive fluid nodes at once, the node
    // index innermost so the compiler can use SIMD lanes. Every lane does
    // exactly the operations of collideNode(), in the same order, so the
    // results are the same bits (tests/v30/test_fused.cpp).
    constexpr int W = kBlock;
    constexpr int Q = L::Q;
    const bool newtonian = p_.rheology == LBRheology::NEWTONIAN;
    const bool need_pi = !newtonian || p_.collision == LBCollision::REGULARIZED;
    Real F[3][W], r[W], u[3][W], tau[W], om[W], uF[W];
    for (int l = 0; l < W; ++l) {
        const Index n = n0 + l;
        Real Fl[3];
        nodeForce(n, Fl);
        for (int a = 0; a < 3; ++a) { F[a][l] = Fl[a]; u[a][l] = u_[a][n]; }
        r[l] = rho_[n];
        Real t = newtonian ? p_.tau : tau_[n];
        if (!visc_.empty()) t = 0.5 + (t - 0.5) * visc_[n];
        tau[l] = t;
        om[l] = 1.0 / t;
        uF[l] = u[0][l] * F[0][l] + u[1][l] * F[1][l] + u[2][l] * F[2][l];
    }
    Real f[Q][W], fe[Q][W], S[Q][W];
    for (int q = 0; q < Q; ++q) {
        const Real* src = &f_[static_cast<size_t>(q * N_ + n0)];
        const Real cq0 = L::c[q][0], cq1 = L::c[q][1], cq2 = L::c[q][2];
#pragma omp simd
        for (int l = 0; l < W; ++l) {
            f[q][l] = src[l];
            // feq<L>(q, r, u)
            Real eu = 0.0, uu = 0.0;
            for (int d = 0; d < L::D; ++d) {
                eu += static_cast<Real>(L::c[q][d]) * u[d][l];
                uu += u[d][l] * u[d][l];
            }
            fe[q][l] = L::w[q] * r[l] * (1.0 + eu / cs2 + (eu * eu) / (2.0 * cs4) - uu / (2.0 * cs2));
            const Real cu = cq0 * u[0][l] + cq1 * u[1][l] + cq2 * u[2][l];
            const Real cF = cq0 * F[0][l] + cq1 * F[1][l] + cq2 * F[2][l];
            S[q][l] = L::w[q] * ((cF - uF[l]) / cs2 + cu * cF / cs4);
        }
    }
    Real Pi[3][3][W];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            for (int l = 0; l < W; ++l) Pi[a][b][l] = 0.0;
    if (need_pi) {
        for (int q = 0; q < Q; ++q)
            for (int a = 0; a < 3; ++a)
                for (int b = a; b < 3; ++b) {
                    const Real cc = L::c[q][a] * L::c[q][b];
#pragma omp simd
                    for (int l = 0; l < W; ++l) Pi[a][b][l] += cc * (f[q][l] - fe[q][l]);
                }
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < a; ++b)
                for (int l = 0; l < W; ++l) Pi[a][b][l] = Pi[b][a][l];
        Real ss[W];
        for (int l = 0; l < W; ++l) ss[l] = 0.0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
#pragma omp simd
                for (int l = 0; l < W; ++l) {
                    const Real sab = -(Pi[a][b][l] + 0.5 * (F[a][l] * u[b][l] + u[a][l] * F[b][l])) / (2.0 * r[l] * cs2 * tau[l]);
                    ss[l] += sab * sab;
                }
        for (int l = 0; l < W; ++l) {
            const Real g = std::sqrt(2.0 * ss[l]);
            shear_[n0 + l] = g;
            if (!newtonian) tau_[n0 + l] = tauFromShear(g);
        }
    }
    switch (p_.collision) {
    case LBCollision::BGK:
        for (int q = 0; q < Q; ++q)
#pragma omp simd
            for (int l = 0; l < W; ++l)
                out[q][l] = f[q][l] - om[l] * (f[q][l] - fe[q][l]) + (1.0 - 0.5 * om[l]) * S[q][l];
        break;
    case LBCollision::TRT: {
        Real omm[W];
        for (int l = 0; l < W; ++l) omm[l] = 1.0 / (p_.trt_lambda / (tau[l] - 0.5) + 0.5);
        for (int q = 0; q < Q; ++q) {
            const int o = L::opp[q];
#pragma omp simd
            for (int l = 0; l < W; ++l) {
                const Real fp = 0.5 * (f[q][l] + f[o][l]), fm = 0.5 * (f[q][l] - f[o][l]);
                const Real ep = 0.5 * (fe[q][l] + fe[o][l]), em = 0.5 * (fe[q][l] - fe[o][l]);
                const Real sp = 0.5 * (S[q][l] + S[o][l]), sm = 0.5 * (S[q][l] - S[o][l]);
                out[q][l] = f[q][l] - om[l] * (fp - ep) - omm[l] * (fm - em) + (1.0 - 0.5 * om[l]) * sp
                            + (1.0 - 0.5 * omm[l]) * sm;
            }
        }
        break;
    }
    case LBCollision::MRT: {
        Real sq[W], dm[Q][W];
        for (int l = 0; l < W; ++l) sq[l] = 1.0 / (p_.mrt_lambda / (tau[l] - 0.5) + 0.5);
        for (int k = 0; k < Q; ++k) {
            const Real* Mk = &mrtM_[static_cast<size_t>(k * Q)];
            Real mk[W], sk[W];
            for (int l = 0; l < W; ++l) { mk[l] = 0.0; sk[l] = 0.0; }
            for (int q = 0; q < Q; ++q) {
                const Real m = Mk[q];
#pragma omp simd
                for (int l = 0; l < W; ++l) { mk[l] += m * (f[q][l] - fe[q][l]); sk[l] += m * S[q][l]; }
            }
            const int cls = mrtClass_[static_cast<size_t>(k)];
#pragma omp simd
            for (int l = 0; l < W; ++l) {
                const Real rate = cls == 2 ? p_.mrt_s_bulk : cls == 3 ? sq[l] : cls == 4 ? p_.mrt_s_ghost : om[l];
                dm[k][l] = -rate * mk[l] + (1.0 - 0.5 * rate) * sk[l];
            }
        }
        for (int q = 0; q < Q; ++q) {
            const Real* Mi = &mrtMinv_[static_cast<size_t>(q * Q)];
            Real d[W];
            for (int l = 0; l < W; ++l) d[l] = 0.0;
            for (int k = 0; k < Q; ++k) {
                const Real m = Mi[k];
#pragma omp simd
                for (int l = 0; l < W; ++l) d[l] += m * dm[k][l];
            }
            for (int l = 0; l < W; ++l) out[q][l] = f[q][l] + d[l];
        }
        break;
    }
    case LBCollision::REGULARIZED: {
        Real G[3][3][W];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                for (int l = 0; l < W; ++l) G[a][b][l] = Pi[a][b][l] + 0.5 * (F[a][l] * u[b][l] + u[a][l] * F[b][l]);
        for (int q = 0; q < Q; ++q) {
            Real QG[W];
            for (int l = 0; l < W; ++l) QG[l] = 0.0;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    const Real h = L::c[q][a] * L::c[q][b] - (a == b ? cs2 : 0.0);
#pragma omp simd
                    for (int l = 0; l < W; ++l) QG[l] += h * G[a][b][l];
                }
#pragma omp simd
            for (int l = 0; l < W; ++l) {
                const Real g1 = L::w[q] / (2.0 * cs4) * QG[l];
                out[q][l] = fe[q][l] + (1.0 - om[l]) * g1 + 0.5 * S[q][l];
            }
        }
        break;
    }
    }
}

template <class L>
void LBFluid<L>::collide() {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (Index n = 0; n < N_; ++n) {
        if (solid_[n] || emptyAt(n)) continue;
        Real out[L::Q];
        collideNode(n, out);
        for (int q = 0; q < L::Q; ++q) f_[q * N_ + n] = out[q];
    }
}

template <class L>
void LBFluid<L>::collideStream() {
    // Collision and streaming in one pass (push): each fluid node collides in
    // registers and sends its post-collision populations to the neighbours'
    // slots in ftmp_. Every slot (q, n) of a fluid node has exactly one
    // writer, so the result is bit for bit that of collide() then stream():
    //   neighbour t = m + c_q fluid      -> ftmp_q(t)   = f*_q(m)
    //   t solid                          -> ftmp_o(m)   = f*_q(m)            (o = opp q)
    //   t past a wall face               -> ftmp_o(m)   = f*_q(m) + 2 w_o rho (c_o . u_w) / cs2
    //   t past an open face (no wall)    -> ftmp_o(m)   = f*_o(m)            (openPlanes() replaces it)
    // Interior nodes, whose 26 neighbours are all in the box, skip the face tests.
    const Index n3[3] = {grid_.n[0], grid_.n[1], grid_.n[2]};
    bool per[3];
    for (int a = 0; a < 3; ++a) per[a] = periodicAxis(p_, a);
    Index off[L::Q];
    for (int q = 0; q < L::Q; ++q) off[q] = L::c[q][0] + n3[0] * (L::c[q][1] + n3[1] * L::c[q][2]);
    const bool flat = L::D == 2;   // a 2D lattice: no z neighbours
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (Index z = 0; z < n3[2]; ++z)
        for (Index y = 0; y < n3[1]; ++y) {
            const bool row_inner = y > 0 && y < n3[1] - 1 && (flat || (z > 0 && z < n3[2] - 1));
            for (Index x = 0; x < n3[0]; ++x) {
                const Index m = x + n3[0] * (y + n3[1] * z);
                if (row_inner && x > 0 && x + kBlock < n3[0]) {   // kBlock interior nodes at once
                    bool plain = true;
                    for (int l = 0; l < kBlock; ++l) plain = plain && !solid_[m + l] && !emptyAt(m + l);
                    if (plain) {
                        Real fb[L::Q][kBlock];
                        collideBlock(m, fb);
                        int near_solid = 0;   // any solid neighbour: per-lane bounce-back
                        for (int q = 0; q < L::Q; ++q)
                            for (int l = 0; l < kBlock; ++l) near_solid |= solid_[m + l + off[q]];
                        if (!near_solid) {
                            for (int q = 0; q < L::Q; ++q) {
                                Real* dst = &ftmp_[static_cast<size_t>(q * N_ + m + off[q])];
#pragma omp simd
                                for (int l = 0; l < kBlock; ++l) dst[l] = fb[q][l];
                            }
                        } else {
                            for (int q = 0; q < L::Q; ++q) {
                                const int o = L::opp[q];
                                for (int l = 0; l < kBlock; ++l) {
                                    const Index t = m + l + off[q];
                                    if (solid_[t]) ftmp_[o * N_ + m + l] = fb[q][l];
                                    else ftmp_[q * N_ + t] = fb[q][l];
                                }
                            }
                        }
                        x += kBlock - 1;
                        continue;
                    }
                }
                if (solid_[m]) {
                    for (int q = 0; q < L::Q; ++q) ftmp_[q * N_ + m] = 0.0;
                    continue;
                }
                Real fp[L::Q];
                if (emptyAt(m)) {
                    for (int q = 0; q < L::Q; ++q) fp[q] = f_[q * N_ + m];
                } else {
                    collideNode(m, fp);
                }
                if (row_inner && x > 0 && x < n3[0] - 1) {
                    for (int q = 0; q < L::Q; ++q) {
                        const Index t = m + off[q];
                        if (solid_[t]) ftmp_[L::opp[q] * N_ + m] = fp[q];
                        else ftmp_[q * N_ + t] = fp[q];
                    }
                    continue;
                }
                const Index pm[3] = {x, y, z};
                for (int q = 0; q < L::Q; ++q) {
                    Index t3[3];
                    int wall_face = -1;
                    bool open = false;
                    for (int a = 0; a < 3; ++a) {
                        t3[a] = pm[a] + L::c[q][a];
                        if (t3[a] < 0 || t3[a] >= n3[a]) {
                            if (per[a]) {
                                t3[a] = (t3[a] + n3[a]) % n3[a];
                            } else {
                                const int face = 2 * a + (t3[a] < 0 ? 0 : 1);
                                if (p_.faces[face] == LBFace::WALL) { if (wall_face < 0) wall_face = face; }
                                else open = true;
                            }
                        }
                    }
                    const int o = L::opp[q];
                    if (wall_face >= 0) {
                        const auto& uw = p_.wall_velocity[wall_face];
                        const Real cu = L::c[o][0] * uw[0] + L::c[o][1] * uw[1] + L::c[o][2] * uw[2];
                        ftmp_[o * N_ + m] = fp[q] + 2.0 * L::w[o] * rho_[m] * cu / cs2;
                    } else if (open) {
                        ftmp_[o * N_ + m] = fp[o];
                    } else {
                        const Index t = t3[0] + n3[0] * (t3[1] + n3[1] * t3[2]);
                        if (solid_[t]) ftmp_[o * N_ + m] = fp[q];
                        else ftmp_[q * N_ + t] = fp[q];
                    }
                }
            }
        }
    f_.swap(ftmp_);
}

template <class L>
void LBFluid<L>::stream() {
    const Index n3[3] = {grid_.n[0], grid_.n[1], grid_.n[2]};
    bool per[3];
    for (int a = 0; a < 3; ++a) per[a] = periodicAxis(p_, a);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (Index z = 0; z < n3[2]; ++z)
        for (Index y = 0; y < n3[1]; ++y)
            for (Index x = 0; x < n3[0]; ++x) {
                const Index n = x + n3[0] * (y + n3[1] * z);
                if (solid_[n]) {
                    for (int q = 0; q < L::Q; ++q) ftmp_[q * N_ + n] = 0.0;
                    continue;
                }
                const Index p[3] = {x, y, z};
                for (int q = 0; q < L::Q; ++q) {
                    Index s[3];
                    int wall_face = -1;
                    bool open = false;
                    for (int a = 0; a < 3; ++a) {
                        s[a] = p[a] - L::c[q][a];
                        if (s[a] < 0 || s[a] >= n3[a]) {
                            if (per[a]) {
                                s[a] = (s[a] + n3[a]) % n3[a];
                            } else {
                                const int face = 2 * a + (s[a] < 0 ? 0 : 1);
                                if (p_.faces[face] == LBFace::WALL) { if (wall_face < 0) wall_face = face; }
                                else open = true;
                            }
                        }
                    }
                    const int o = L::opp[q];
                    if (wall_face >= 0) {
                        // Half-way bounce-back at a domain wall, with wall velocity:
                        // f_q(x) = f*_opp(x) + 2 w_q rho (c_q . u_w) / cs2.
                        const auto& uw = p_.wall_velocity[wall_face];
                        const Real cu = L::c[q][0] * uw[0] + L::c[q][1] * uw[1] + L::c[q][2] * uw[2];
                        ftmp_[q * N_ + n] = f_[o * N_ + n] + 2.0 * L::w[q] * rho_[n] * cu / cs2;
                    } else if (open) {
                        ftmp_[q * N_ + n] = f_[q * N_ + n];   // replaced by openPlanes()
                    } else {
                        const Index sn = s[0] + n3[0] * (s[1] + n3[1] * s[2]);
                        ftmp_[q * N_ + n] = solid_[sn] ? f_[o * N_ + n] : f_[q * N_ + sn];
                    }
                }
            }
    f_.swap(ftmp_);
}

template <class L>
void LBFluid<L>::openPlanes() {
    const Index nx = grid_.n[0], ny = grid_.n[1], nz = grid_.n[2];
    for (int side = 0; side < 2; ++side) {
        const LBFace face = p_.faces[side];
        if (face != LBFace::VELOCITY && face != LBFace::PRESSURE) continue;
        const Index xb = side == 0 ? 0 : nx - 1, xn = side == 0 ? 1 : nx - 2;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
        for (Index z = 0; z < nz; ++z)
            for (Index y = 0; y < ny; ++y) {
                const Index b = xb + nx * (y + ny * z), m = xn + nx * (y + ny * z);
                if (solid_[b] || solid_[m]) continue;
                Real rn = 0.0, mn[3] = {0, 0, 0};
                for (int q = 0; q < L::Q; ++q) {
                    const Real fq = f_[q * N_ + m];
                    rn += fq;
                    for (int a = 0; a < 3; ++a) mn[a] += fq * L::c[q][a];
                }
                Real F[3], Fb[3];
                nodeForce(m, rn, F);
                const Real un[3] = {(mn[0] + 0.5 * F[0]) / rn, (mn[1] + 0.5 * F[1]) / rn,
                                    (mn[2] + 0.5 * F[2]) / rn};
                Real rb, ub[3];
                if (face == LBFace::VELOCITY) {
                    rb = rn;
                    const bool prof = !inlet_profile_[0].empty();
                    for (int a = 0; a < 3; ++a)
                        ub[a] = inlet_scale_ * (prof ? inlet_profile_[a][y + ny * z] : p_.inlet_velocity[a]);
                } else {
                    rb = side == 0 ? p_.inlet_density : p_.outlet_density;
                    for (int a = 0; a < 3; ++a) ub[a] = un[a];
                }
                nodeForce(b, rb, Fb);
                // Store populations whose macroscopic velocity (with +F/2) is ub.
                const Real ubs[3] = {ub[0] - Fb[0] / (2.0 * rb), ub[1] - Fb[1] / (2.0 * rb), ub[2] - Fb[2] / (2.0 * rb)};
                const Real uns[3] = {un[0] - F[0] / (2.0 * rn), un[1] - F[1] / (2.0 * rn), un[2] - F[2] / (2.0 * rn)};
                for (int q = 0; q < L::Q; ++q)
                    f_[q * N_ + b] = feq<L>(q, rb, ubs) + (f_[q * N_ + m] - feq<L>(q, rn, uns));
            }
    }
}

template <class L>
void LBFluid<L>::step() {
    collideAndStream();
    macroscopic();
}

template <class L>
void LBFluid<L>::collideAndStream() {
    if (fused_) {
        collideStream();
    } else {
        collide();
        stream();
    }
    openPlanes();
    ++step_;
}

template <class L>
void LBFluid<L>::useForceField(bool on) {
    for (auto& v : force_) {
        if (on) v.assign(N_, 0.0);
        else v.clear();
    }
}

template <class L>
void LBFluid<L>::clearForceField() {
    for (auto& v : force_) std::fill(v.begin(), v.end(), 0.0);
}

template <class L>
std::vector<Real> LBFluid<L>::relaxationTime() const {
    if (tau_.empty()) return std::vector<Real>(N_, p_.tau);
    return tau_;
}

template <class L>
Real LBFluid<L>::massFluxX(Index i) const {
    Real s = 0.0;
    const Index nx = grid_.n[0], ny = grid_.n[1], nz = grid_.n[2];
    for (Index z = 0; z < nz; ++z)
        for (Index y = 0; y < ny; ++y) {
            const Index n = i + nx * (y + ny * z);
            if (!solid_[n]) s += rho_[n] * u_[0][n];
        }
    return s;
}

template <class L>
Real LBFluid<L>::totalMass() const {
    Real s = 0.0;
    for (Index n = 0; n < N_; ++n)
        if (!solid_[n]) s += rho_[n];
    return s;
}

template <class L>
void LBFluid<L>::save(CheckpointWriter& w) const {
    w.tag("fluid");
    w.pod(static_cast<std::int32_t>(L::Q));
    for (int a = 0; a < 3; ++a) w.pod(grid_.n[a]);
    w.pod(step_);
    w.vec(f_);
    w.vec(rho_);
    for (const auto& v : u_) w.vec(v);
    w.vec(tau_);
    w.vec(shear_);
    w.vec(visc_);
    for (const auto& v : force_) w.vec(v);
    w.vec(solid_);
    for (const auto& v : scF_) w.vec(v);
    w.vec(empty_);
    w.pod(wetted_);
}

template <class L>
void LBFluid<L>::load(CheckpointReader& r) {
    r.tag("fluid");
    r.expectSize(r.pod<std::int32_t>(), L::Q, "lattice velocities");
    for (int a = 0; a < 3; ++a) r.expectSize(r.pod<Index>(), grid_.n[a], "lattice size");
    r.pod(step_);
    r.vec(f_, static_cast<std::int64_t>(f_.size()), "populations");
    r.vec(rho_, N_, "density");
    for (auto& v : u_) r.vec(v, N_, "velocity");
    r.vec(tau_, static_cast<std::int64_t>(tau_.size()), "local relaxation times");
    r.vec(shear_, N_, "shear rate");
    r.vec(visc_);
    for (auto& v : force_) r.vec(v, static_cast<std::int64_t>(v.size()), "force field");
    std::vector<std::uint8_t> solid;
    r.vec(solid, N_, "solid mask");
    if (solid != solid_) throw std::runtime_error("checkpoint: the solid nodes differ from this setup");
    for (auto& v : scF_) r.vec(v, static_cast<std::int64_t>(v.size()), "Shan-Chen force");
    r.vec(empty_, static_cast<std::int64_t>(empty_.size()), "free-surface cells");
    r.pod(wetted_);
}

template class LBFluid<D2Q9Lattice>;
template class LBFluid<D3Q19Lattice>;
template class LBFluid<D3Q27Lattice>;

}  // namespace softflow::nd
