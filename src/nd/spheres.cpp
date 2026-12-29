// SoftFlow 3.0 stage 2: immersed boundary and rigid spheres. See spheres.h.
// References:
//   Peskin, Acta Numerica 11, 479 (2002)                        4-point kernel
//   Wang, Fan & Luo, J. Comput. Phys. 227, 8902 (2008)            multi-direct forcing
//   Uhlmann, J. Comput. Phys. 209, 448 (2005); Breugem, ibid. 231, 4469 (2012)
//                                                                 rigid-body inner fluid, retraction
//   Krueger et al., The Lattice Boltzmann Method (Springer 2017), ch. 11
#include "spheres.h"

#include <cmath>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace softflow::nd {

Real peskin4(Real r) {
    const Real a = std::abs(r);
    if (a < 1.0) return (3.0 - 2.0 * a + std::sqrt(1.0 + 4.0 * a - 4.0 * a * a)) / 8.0;
    if (a < 2.0) return (5.0 - 2.0 * a - std::sqrt(-7.0 + 12.0 * a - 4.0 * a * a)) / 8.0;
    return 0.0;
}

std::vector<std::array<Real, 3>> fibonacciSphere(int n) {
    std::vector<std::array<Real, 3>> p(static_cast<size_t>(n));
    const Real golden = PI * (3.0 - std::sqrt(5.0));
    for (int i = 0; i < n; ++i) {
        const Real z = 1.0 - (2.0 * i + 1.0) / n;
        const Real r = std::sqrt(std::max(0.0, 1.0 - z * z));
        const Real t = golden * i;
        p[static_cast<size_t>(i)] = {r * std::cos(t), r * std::sin(t), z};
    }
    return p;
}

template <class L>
SphereSuspension<L>::SphereSuspension(LBFluid<L>& fluid, const SphereParams& p) : fluid_(fluid), p_(p) {
    if (p.iterations < 1) throw std::invalid_argument("SphereSuspension: iterations must be >= 1");
    if (!(p.marker_spacing > 0.0)) throw std::invalid_argument("SphereSuspension: marker_spacing must be > 0");
    if (!fluid_.hasForceField()) fluid_.useForceField(true);
    const auto& faces = fluid_.params().faces;
    for (int a = 0; a < 3; ++a) periodic_[a] = faces[2 * a] == LBFace::PERIODIC;
    const Index N = fluid_.grid().size();
    for (auto& t : tmp_) t.assign(static_cast<size_t>(N), 0.0);
}

template <class L>
int SphereSuspension<L>::addSphere(const RigidSphere& s) {
    const Real rm = s.radius - (p_.retraction < 0.0 ? defaultRetraction(s.radius) : p_.retraction);
    if (!(rm > 0.5)) throw std::invalid_argument("SphereSuspension: radius - retraction must be > 0.5");
    if (!s.fixed && !(s.density >= 0.3 * fluid_.params().rho0))
        throw std::invalid_argument("SphereSuspension: a free sphere needs density >= 0.3 x the fluid density "
                                    "(the explicit update is unstable for lighter spheres)");
    const Real area = 4.0 * PI * rm * rm;
    const int n = std::max(12, static_cast<int>(std::lround(area / (p_.marker_spacing * p_.marker_spacing))));
    spheres_.push_back(s);
    unit_.push_back(fibonacciSphere(n));
    marker_dv_.push_back(area / n * p_.marker_spacing);
    marker_r_.push_back(rm);
    return static_cast<int>(spheres_.size()) - 1;
}

template <class L>
void SphereSuspension<L>::stencil(const std::array<Real, 3>& x, Stencil& s) const {
    const auto& g = fluid_.grid();
    Index idx[3][4];
    Real w[3][4];
    for (int a = 0; a < 3; ++a) {
        const Index n = g.n[a];
        const Index base = static_cast<Index>(std::floor(x[a])) - 1;
        for (int i = 0; i < 4; ++i) {
            Index j = base + i;
            Real wt = peskin4(x[a] - static_cast<Real>(j));
            if (periodic_[a]) {
                j = ((j % n) + n) % n;
            } else if (j < 0 || j >= n) {
                wt = 0.0;   // past a wall or an open plane: dropped, renormalised below
                j = 0;
            }
            idx[a][i] = j;
            w[a][i] = wt;
        }
    }
    s.count = 0;
    Real sum = 0.0;
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i) {
                const Real wt = w[0][i] * w[1][j] * w[2][k];
                if (wt == 0.0) continue;
                const Index node = idx[0][i] + g.n[0] * (idx[1][j] + g.n[1] * idx[2][k]);
                if (fluid_.solidAt(node)) continue;
                s.node[s.count] = node;
                s.w[s.count] = wt;
                ++s.count;
                sum += wt;
            }
    if (sum > 0.0 && sum != 1.0)
        for (int c = 0; c < s.count; ++c) s.w[c] /= sum;
}

template <class L>
std::array<Real, 3> SphereSuspension<L>::interpolateVelocity(const std::array<Real, 3>& x) const {
    Stencil st;
    stencil(x, st);
    std::array<Real, 3> u{0.0, 0.0, 0.0};
    for (int c = 0; c < st.count; ++c)
        for (int a = 0; a < 3; ++a) u[a] += st.w[c] * fluid_.velocity(a)[static_cast<size_t>(st.node[c])];
    return u;
}

template <class L>
void SphereSuspension<L>::forcing() {
    const size_t N = static_cast<size_t>(fluid_.grid().size());
    std::vector<std::vector<std::array<Real, 3>>> fk(spheres_.size());
    for (size_t s = 0; s < spheres_.size(); ++s)
        fk[s].assign(unit_[s].size(), {0.0, 0.0, 0.0});
    const auto& rho = fluid_.density();
    Stencil st;
    for (int it = 0; it < p_.iterations; ++it) {
        for (auto& t : tmp_) std::fill(t.begin(), t.end(), 0.0);
        for (size_t s = 0; s < spheres_.size(); ++s) {
            const RigidSphere& sp = spheres_[s];
            const Real rm = marker_r_[s];
            const Real dv = marker_dv_[s];
            for (size_t k = 0; k < unit_[s].size(); ++k) {
                const auto& e = unit_[s][k];
                const std::array<Real, 3> r = {rm * e[0], rm * e[1], rm * e[2]};
                const std::array<Real, 3> X = {sp.center[0] + r[0], sp.center[1] + r[1], sp.center[2] + r[2]};
                const std::array<Real, 3> U = {sp.velocity[0] + sp.omega[1] * r[2] - sp.omega[2] * r[1],
                                               sp.velocity[1] + sp.omega[2] * r[0] - sp.omega[0] * r[2],
                                               sp.velocity[2] + sp.omega[0] * r[1] - sp.omega[1] * r[0]};
                stencil(X, st);
                Real u[3] = {0.0, 0.0, 0.0}, rk = 0.0;
                for (int c = 0; c < st.count; ++c) {
                    const size_t n = static_cast<size_t>(st.node[c]);
                    for (int a = 0; a < 3; ++a) u[a] += st.w[c] * fluid_.velocity(a)[n];
                    rk += st.w[c] * rho[n];
                }
                for (int a = 0; a < 3; ++a) {
                    const Real dF = 2.0 * rk * (U[a] - u[a]);   // force density at the marker
                    fk[s][k][a] += dF;
                    for (int c = 0; c < st.count; ++c)
                        tmp_[a][static_cast<size_t>(st.node[c])] += dF * st.w[c] * dv;
                }
            }
        }
        // Add this pass to the force field and correct the velocity it moves.
        for (int a = 0; a < 3; ++a) {
            auto& f = fluid_.forceField(a);
            auto& u = fluid_.velocityRW(a);
            const auto& t = tmp_[a];
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (Index n = 0; n < static_cast<Index>(N); ++n) {
                const Real d = t[static_cast<size_t>(n)];
                if (d == 0.0) continue;
                f[static_cast<size_t>(n)] += d;
                u[static_cast<size_t>(n)] += d / (2.0 * rho[static_cast<size_t>(n)]);
            }
        }
    }
    // Force and torque of the fluid on each sphere.
    for (size_t s = 0; s < spheres_.size(); ++s) {
        RigidSphere& sp = spheres_[s];
        const Real rm = marker_r_[s];
        const Real dv = marker_dv_[s];
        std::array<Real, 3> F{0.0, 0.0, 0.0}, T{0.0, 0.0, 0.0};
        for (size_t k = 0; k < unit_[s].size(); ++k) {
            const auto& e = unit_[s][k];
            const Real r[3] = {rm * e[0], rm * e[1], rm * e[2]};
            const auto& f = fk[s][k];
            for (int a = 0; a < 3; ++a) F[a] -= f[a] * dv;
            T[0] -= (r[1] * f[2] - r[2] * f[1]) * dv;
            T[1] -= (r[2] * f[0] - r[0] * f[2]) * dv;
            T[2] -= (r[0] * f[1] - r[1] * f[0]) * dv;
        }
        sp.force = F;
        sp.torque = T;
    }
}

template <class L>
void SphereSuspension<L>::innerMomentum(const RigidSphere& sp, std::array<Real, 3>& I,
                                        std::array<Real, 3>& J) const {
    const auto& g = fluid_.grid();
    I = {0.0, 0.0, 0.0};
    J = {0.0, 0.0, 0.0};
    Index lo[3], hi[3];
    for (int a = 0; a < 3; ++a) {
        lo[a] = static_cast<Index>(std::floor(sp.center[a] - sp.radius - 1.0));
        hi[a] = static_cast<Index>(std::ceil(sp.center[a] + sp.radius + 1.0));
        if (!periodic_[a]) { lo[a] = std::max<Index>(lo[a], 0); hi[a] = std::min<Index>(hi[a], g.n[a] - 1); }
        if (g.n[a] == 1) { lo[a] = hi[a] = 0; }
    }
    for (Index k = lo[2]; k <= hi[2]; ++k)
        for (Index j = lo[1]; j <= hi[1]; ++j)
            for (Index i = lo[0]; i <= hi[0]; ++i) {
                const Index c[3] = {i, j, k};
                Real r[3], d2 = 0.0;
                Index w[3];
                for (int a = 0; a < 3; ++a) {
                    r[a] = static_cast<Real>(c[a]) - sp.center[a];
                    if (g.n[a] == 1) r[a] = 0.0;
                    d2 += r[a] * r[a];
                    w[a] = periodic_[a] ? ((c[a] % g.n[a]) + g.n[a]) % g.n[a] : c[a];
                }
                const Real phi = std::min(1.0, std::max(0.0, sp.radius + 0.5 - std::sqrt(d2)));
                if (phi == 0.0) continue;
                const Index n = w[0] + g.n[0] * (w[1] + g.n[1] * w[2]);
                if (fluid_.solidAt(n)) continue;
                const Real u[3] = {fluid_.velocity(0)[static_cast<size_t>(n)], fluid_.velocity(1)[static_cast<size_t>(n)],
                                   fluid_.velocity(2)[static_cast<size_t>(n)]};
                for (int a = 0; a < 3; ++a) I[a] += phi * u[a];
                J[0] += phi * (r[1] * u[2] - r[2] * u[1]);
                J[1] += phi * (r[2] * u[0] - r[0] * u[2]);
                J[2] += phi * (r[0] * u[1] - r[1] * u[0]);
            }
}

template <class L>
void SphereSuspension<L>::moveSpheres() {
    const Real rhof = fluid_.params().rho0;
    const auto& g = fluid_.grid();
    for (auto& sp : spheres_) {
        std::array<Real, 3> I, J;
        innerMomentum(sp, I, J);
        if (!sp.inner_known) { sp.inner_momentum = I; sp.inner_angular = J; sp.inner_known = true; }
        if (!sp.fixed) {
            const Real Vp = 4.0 / 3.0 * PI * sp.radius * sp.radius * sp.radius;
            const Real mp = sp.density * Vp;
            const Real Ip = 0.4 * mp * sp.radius * sp.radius;
            for (int a = 0; a < 3; ++a) {
                const Real F = 0.5 * (sp.force[a] + sp.force_prev[a]);
                const Real T = 0.5 * (sp.torque[a] + sp.torque_prev[a]);
                sp.velocity[a] += (F + rhof * (I[a] - sp.inner_momentum[a])
                                   + (sp.density - rhof) * Vp * p_.gravity[a] + sp.external_force[a]) / mp;
                sp.omega[a] += (T + rhof * (J[a] - sp.inner_angular[a]) + sp.external_torque[a]) / Ip;
            }
            if (L::D == 2) { sp.velocity[2] = 0.0; sp.omega[0] = sp.omega[1] = 0.0; }
        }
        sp.inner_momentum = I;
        sp.inner_angular = J;
        sp.force_prev = sp.force;
        sp.torque_prev = sp.torque;
        for (int a = 0; a < 3; ++a) {
            sp.center[a] += sp.velocity[a];
            if (periodic_[a]) {
                const Real n = static_cast<Real>(g.n[a]);
                sp.center[a] = std::fmod(std::fmod(sp.center[a] + 0.5, n) + n, n) - 0.5;
            }
        }
    }
}

template <class L>
void SphereSuspension<L>::step() {
    fluid_.collideAndStream();     // with last step's force field
    fluid_.clearForceField();
    fluid_.updateMacroscopic();    // velocity without the immersed-boundary force
    spreadCapsuleForces();         // membrane forces into the field; velocity corrected
    forcing();                     // sphere forcing on top; velocity corrected to match
    moveCapsules();                // vertices move with the corrected velocity
    moveSpheres();
}

template <class L>
int SphereSuspension<L>::addCapsule(const TriMesh& mesh, const MembraneParams3D& p) {
    if (fluid_.grid().n[2] == 1) throw std::invalid_argument("addCapsule: capsules need a 3D lattice");
    capsules_.emplace_back(mesh, p);
    return static_cast<int>(capsules_.size()) - 1;
}

template <class L>
void SphereSuspension<L>::spreadCapsuleForces() {
    if (capsules_.empty()) return;
    const size_t N = static_cast<size_t>(fluid_.grid().size());
    for (auto& t : tmp_) std::fill(t.begin(), t.end(), 0.0);
    std::vector<V3> F;
    Stencil st;
    for (const auto& c : capsules_) {
        c.forces(F);
        const auto& x = c.positions();
        for (size_t v = 0; v < x.size(); ++v) {
            stencil(x[v], st);
            for (int k = 0; k < st.count; ++k)
                for (int a = 0; a < 3; ++a)
                    tmp_[a][static_cast<size_t>(st.node[k])] += F[v][static_cast<size_t>(a)] * st.w[k];
        }
    }
    const auto& rho = fluid_.density();
    for (int a = 0; a < 3; ++a) {
        auto& f = fluid_.forceField(a);
        auto& u = fluid_.velocityRW(a);
        const auto& t = tmp_[a];
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Index n = 0; n < static_cast<Index>(N); ++n) {
            const Real d = t[static_cast<size_t>(n)];
            if (d == 0.0) continue;
            f[static_cast<size_t>(n)] += d;
            u[static_cast<size_t>(n)] += d / (2.0 * rho[static_cast<size_t>(n)]);
        }
    }
}

template <class L>
void SphereSuspension<L>::moveCapsules() {
    for (auto& c : capsules_) {
        auto& x = c.positions();
        const Index nv = static_cast<Index>(x.size());
        std::vector<V3> u(x.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Index v = 0; v < nv; ++v) u[static_cast<size_t>(v)] = interpolateVelocity(x[static_cast<size_t>(v)]);
        for (size_t v = 0; v < x.size(); ++v)
            for (int a = 0; a < 3; ++a) x[v][static_cast<size_t>(a)] += u[v][static_cast<size_t>(a)];
    }
}

template class SphereSuspension<D2Q9Lattice>;
template class SphereSuspension<D3Q19Lattice>;
template class SphereSuspension<D3Q27Lattice>;

}  // namespace softflow::nd
