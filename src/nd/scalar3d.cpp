#include "scalar3d.h"
#include "checkpoint_io.h"
#include "spheres.h"   // peskin4, SphereSuspension
#include "contact3d.h"  // vertexAreas

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace softflow::nd {

constexpr int Scalar3D::cx[Scalar3D::Q];
constexpr int Scalar3D::cy[Scalar3D::Q];
constexpr int Scalar3D::cz[Scalar3D::Q];
constexpr int Scalar3D::opp[Scalar3D::Q];
constexpr Real Scalar3D::w[Scalar3D::Q];

namespace {
constexpr int Q = Scalar3D::Q;

inline Real geq(int q, Real C, const Real u[3]) {
    return Scalar3D::w[q] * C * (1.0 + 4.0 * (Scalar3D::cx[q] * u[0] + Scalar3D::cy[q] * u[1] + Scalar3D::cz[q] * u[2]));
}

// BGK p = geq + a (g - geq), a = 1 - 1/tau, that never makes a population
// negative (the 2D solver's collision, with c_s^2 = 1/4 for D3Q7)
inline void collideNonNegative(const Real* g, Real* p, Real C, const Real u[3], Real a) {
    Real ge[Q];
    bool negative = false;
    for (int q = 0; q < Q; ++q) {
        ge[q] = geq(q, C, u);
        p[q] = ge[q] + a * (g[q] - ge[q]);
        negative |= p[q] < 0.0;
    }
    if (!negative || C <= 0.0) return;
    Real J[3] = {0, 0, 0};
    for (int q = 0; q < Q; ++q) {
        J[0] += Scalar3D::cx[q] * (g[q] - ge[q]);
        J[1] += Scalar3D::cy[q] * (g[q] - ge[q]);
        J[2] += Scalar3D::cz[q] * (g[q] - ge[q]);
    }
    Real r[Q], theta = 1.0;
    for (int q = 0; q < Q; ++q) {
        r[q] = a * 4.0 * Scalar3D::w[q] * (Scalar3D::cx[q] * J[0] + Scalar3D::cy[q] * J[1] + Scalar3D::cz[q] * J[2]);
        if (ge[q] + r[q] < 0.0) theta = std::min(theta, std::max(Real(0.0), ge[q]) / -r[q]);
    }
    if (theta < 1.0) theta *= 1.0 - 1e-12;
    for (int q = 0; q < Q; ++q) p[q] = ge[q] + theta * r[q];
}
}  // namespace

Scalar3D::Scalar3D(const LBFluidParams& fluid, const ScalarParams3D& p)
    : grid_({{fluid.nx, fluid.ny, fluid.nz}}), faces_(fluid.faces), ns_(p.n_species) {
    if (ns_ < 1) throw std::invalid_argument("scalar: n_species must be >= 1");
    D_.resize(static_cast<size_t>(ns_));
    tau_.resize(static_cast<size_t>(ns_));
    Cin_.assign(static_cast<size_t>(ns_), 0.0);
    for (int s = 0; s < ns_; ++s) {
        const size_t k = static_cast<size_t>(s);
        D_[k] = k < p.diffusivity.size() ? p.diffusivity[k] : (p.diffusivity.empty() ? 0.01 : p.diffusivity.back());
        if (!(D_[k] > 0.0)) throw std::invalid_argument("scalar: diffusivity must be > 0");
        tau_[k] = 4.0 * D_[k] + 0.5;
        if (k < p.inlet_concentration.size()) Cin_[k] = p.inlet_concentration[k];
    }
    const size_t N = static_cast<size_t>(grid_.size());
    g_.assign(static_cast<size_t>(ns_), std::vector<Real>(N * Q, 0.0));
    post_.assign(static_cast<size_t>(ns_), std::vector<Real>(N * Q, 0.0));
    C_.assign(static_cast<size_t>(ns_), std::vector<Real>(N, 0.0));
}

void Scalar3D::initialize(Real C0) {
    for (int s = 0; s < ns_; ++s) {
        auto& g = g_[static_cast<size_t>(s)];
        auto& C = C_[static_cast<size_t>(s)];
        for (size_t n = 0; n < C.size(); ++n) {
            C[n] = C0;
            for (int q = 0; q < Q; ++q) g[n * Q + static_cast<size_t>(q)] = w[q] * C0;
        }
    }
}

void Scalar3D::setRegion(const std::array<Index, 3>& lo, const std::array<Index, 3>& hi, Real Cv, int species) {
    auto& g = g_[static_cast<size_t>(species)];
    auto& C = C_[static_cast<size_t>(species)];
    for (Index z = std::max<Index>(lo[2], 0); z <= std::min(hi[2], grid_.n[2] - 1); ++z)
        for (Index y = std::max<Index>(lo[1], 0); y <= std::min(hi[1], grid_.n[1] - 1); ++y)
            for (Index x = std::max<Index>(lo[0], 0); x <= std::min(hi[0], grid_.n[0] - 1); ++x) {
                const size_t n = static_cast<size_t>(grid_.index({{x, y, z}}));
                C[n] = Cv;
                for (int q = 0; q < Q; ++q) g[n * Q + static_cast<size_t>(q)] = w[q] * Cv;
            }
}

void Scalar3D::syncConcentration() {
    for (int s = 0; s < ns_; ++s) {
        const auto& g = g_[static_cast<size_t>(s)];
        auto& C = C_[static_cast<size_t>(s)];
        for (size_t n = 0; n < C.size(); ++n) {
            Real c = 0.0;
            for (int q = 0; q < Q; ++q) c += g[n * Q + static_cast<size_t>(q)];
            C[n] = c;
        }
    }
}

Real Scalar3D::totalMass(int species) const {
    Real m = 0.0;
    for (Real c : C_[static_cast<size_t>(species)]) m += c;
    return m;
}

template <class L>
void Scalar3D::step(const LBFluid<L>& fluid) {
    const Index nx = grid_.n[0], ny = grid_.n[1], nz = grid_.n[2];
    const Index N = grid_.size();
    const auto& ux = fluid.velocity(0);
    const auto& uy = fluid.velocity(1);
    const auto& uz = fluid.velocity(2);
    const bool inlet = faces_[0] == LBFace::VELOCITY || faces_[0] == LBFace::PRESSURE;
    const bool outlet = faces_[1] == LBFace::VELOCITY || faces_[1] == LBFace::PRESSURE;
    for (int s = 0; s < ns_; ++s) {
        const size_t sk = static_cast<size_t>(s);
        const Real a = 1.0 - 1.0 / tau_[sk];
        Real* g = g_[sk].data();
        Real* p = post_[sk].data();
        Real* C = C_[sk].data();
        const Real Cin = Cin_[sk];
        // 1. collision
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Index n = 0; n < N; ++n) {
            if (fluid.solidAt(n)) continue;
            const Real u[3] = {ux[static_cast<size_t>(n)], uy[static_cast<size_t>(n)], uz[static_cast<size_t>(n)]};
            Real c = C[n];
            if (inlet && n % nx == 0) c = Cin;   // fixed at the inlet's first layer
            collideNonNegative(g + n * Q, p + n * Q, c, u, a);
        }
        // 2. pull streaming
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
        for (Index z = 0; z < nz; ++z)
            for (Index y = 0; y < ny; ++y)
                for (Index x = 0; x < nx; ++x) {
                    const Index n = x + nx * (y + ny * z);
                    if (fluid.solidAt(n)) continue;
                    for (int q = 0; q < Q; ++q) {
                        Index xs = x - cx[q], ys = y - cy[q], zs = z - cz[q];
                        int out = -1;   // the face the source is beyond, or -1
                        const Index src[3] = {xs, ys, zs};
                        const Index lim[3] = {nx, ny, nz};
                        Index wrapped[3] = {xs, ys, zs};
                        for (int ax = 0; ax < 3; ++ax) {
                            if (src[ax] < 0 || src[ax] >= lim[ax]) {
                                const int face = 2 * ax + (src[ax] < 0 ? 0 : 1);
                                if (faces_[static_cast<size_t>(face)] == LBFace::PERIODIC)
                                    wrapped[ax] = (src[ax] + lim[ax]) % lim[ax];
                                else
                                    out = face;
                            }
                        }
                        Real val;
                        if (out >= 0) {
                            if (out == 0 && inlet) {
                                const Real u[3] = {ux[static_cast<size_t>(n)], uy[static_cast<size_t>(n)],
                                                   uz[static_cast<size_t>(n)]};
                                val = geq(q, Cin, u);              // from the inlet reservoir
                            } else if (out == 1 && outlet) {
                                val = p[n * Q + q];                  // zero gradient
                            } else {
                                val = p[n * Q + opp[q]];             // wall: bounce back
                            }
                        } else {
                            const Index m = wrapped[0] + nx * (wrapped[1] + ny * wrapped[2]);
                            val = fluid.solidAt(m) ? p[n * Q + opp[q]] : p[m * Q + q];
                        }
                        g[n * Q + q] = val;
                    }
                }
        // 3. concentration
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Index n = 0; n < N; ++n) {
            if (fluid.solidAt(n)) { C[n] = 0.0; continue; }
            Real c = 0.0;
            for (int q = 0; q < Q; ++q) c += g[n * Q + q];
            C[n] = c;
        }
    }
}

template <class L>
void Scalar3D::kernel(const LBFluid<L>& fluid, const V3& x, Index* node, Real* wt, int& count) const {
    count = 0;
    Real wsum = 0.0;
    const Index b[3] = {static_cast<Index>(std::floor(x[0])), static_cast<Index>(std::floor(x[1])),
                        static_cast<Index>(std::floor(x[2]))};
    for (Index dz = -1; dz <= 2; ++dz)
        for (Index dy = -1; dy <= 2; ++dy)
            for (Index dx = -1; dx <= 2; ++dx) {
                Index i[3] = {b[0] + dx, b[1] + dy, b[2] + dz};
                const Real r[3] = {x[0] - static_cast<Real>(i[0]), x[1] - static_cast<Real>(i[1]),
                                   x[2] - static_cast<Real>(i[2])};
                bool ok = true;
                for (int a = 0; a < 3; ++a) {
                    if (i[a] < 0 || i[a] >= grid_.n[a]) {
                        if (faces_[static_cast<size_t>(2 * a)] == LBFace::PERIODIC)
                            i[a] = (i[a] % grid_.n[a] + grid_.n[a]) % grid_.n[a];
                        else
                            ok = false;
                    }
                }
                if (!ok) continue;
                const Index n = grid_.index({{i[0], i[1], i[2]}});
                if (fluid.solidAt(n)) continue;
                const Real wv = peskin4(r[0]) * peskin4(r[1]) * peskin4(r[2]);
                if (wv < 1e-15) continue;
                node[count] = n;
                wt[count] = wv;
                ++count;
                wsum += wv;
            }
    if (wsum < 1e-12) { count = 0; return; }
    for (int k = 0; k < count; ++k) wt[k] /= wsum;
}

template <class L>
Real Scalar3D::addAt(const LBFluid<L>& fluid, const V3& x, Real amount, int species) {
    Index node[64];
    Real wt[64];
    int count;
    kernel(fluid, x, node, wt, count);
    if (count == 0 || amount == 0.0) return 0.0;
    auto& C = C_[static_cast<size_t>(species)];
    auto& g = g_[static_cast<size_t>(species)];
    if (amount < 0.0) {   // remove at most what the kernel's nodes hold
        Real scale = 1.0;
        for (int k = 0; k < count; ++k) {
            const Real* gn = g.data() + static_cast<size_t>(node[k]) * Q;
            Real have = 0.0;
            for (int q = 0; q < Q; ++q) have += std::max(Real(0), gn[q]);
            const Real need = -amount * wt[k];
            if (need > have) scale = std::min(scale, have / need);
        }
        amount *= scale;
    }
    for (int k = 0; k < count; ++k) {
        const Real dC = amount * wt[k];
        const size_t n = static_cast<size_t>(node[k]);
        Real* gn = g.data() + n * Q;
        if (dC >= 0.0) {
            for (int q = 0; q < Q; ++q) gn[q] += w[q] * dC;
        } else {   // take out of each population in proportion: none turns negative
            Real sum = 0.0;
            for (int q = 0; q < Q; ++q) sum += std::max(Real(0), gn[q]);
            if (sum <= 0.0) continue;
            const Real f = std::max(Real(0), 1.0 + dC / sum);
            for (int q = 0; q < Q; ++q) gn[q] = std::max(Real(0), gn[q]) * f;
        }
        Real c = 0.0;
        for (int q = 0; q < Q; ++q) c += gn[q];
        C[n] = c;
    }
    return amount;
}

template <class L>
Real Scalar3D::sample(const LBFluid<L>& fluid, const V3& x, int species) const {
    Index node[64];
    Real wt[64];
    int count;
    kernel(fluid, x, node, wt, count);
    Real c = 0.0;
    for (int k = 0; k < count; ++k) c += wt[k] * C_[static_cast<size_t>(species)][static_cast<size_t>(node[k])];
    return c;
}

void Scalar3D::save(CheckpointWriter& w) const {
    w.tag("scalar");
    w.pod(static_cast<std::int32_t>(ns_));
    w.pod(grid_.size());
    w.vec2(g_);
    w.vec2(C_);
    w.vec(released_);
    w.vec(absorbed_);
    w.vec(reservoir_);
    w.pod(static_cast<std::uint64_t>(gamma_.size()));
    for (const auto& gp : gamma_) w.vec2(gp);
    w.pod(static_cast<std::uint8_t>(sources_started_));
}

void Scalar3D::load(CheckpointReader& r) {
    r.tag("scalar");
    r.expectSize(r.pod<std::int32_t>(), ns_, "scalar species");
    r.expectSize(r.pod<Index>(), grid_.size(), "scalar lattice size");
    r.vec2(g_);
    r.vec2(C_);
    r.vec(released_);
    r.vec(absorbed_);
    r.vec(reservoir_);
    gamma_.resize(r.pod<std::uint64_t>());
    for (auto& gp : gamma_) r.vec2(gp);
    sources_started_ = r.pod<std::uint8_t>() != 0;
}

std::vector<Real> Scalar3D::adsorbed() const {
    std::vector<Real> out(gamma_.size(), 0.0);
    for (size_t i = 0; i < gamma_.size(); ++i)
        for (const auto& sp : gamma_[i])
            for (Real v : sp) out[i] += v;
    return out;
}

namespace {
// points on a sphere's surface (Fibonacci), about one per unit area
std::vector<V3> spherePoints(Real R) {
    const int n = std::max(12, static_cast<int>(std::lround(4.0 * PI * R * R)));
    std::vector<V3> d(static_cast<size_t>(n));
    const Real ga = PI * (3.0 - std::sqrt(5.0));
    for (int k = 0; k < n; ++k) {
        const Real z = 1.0 - (2.0 * k + 1.0) / n, r = std::sqrt(std::max(Real(0), 1.0 - z * z));
        d[static_cast<size_t>(k)] = {r * std::cos(ga * k), r * std::sin(ga * k), z};
    }
    return d;
}
}  // namespace

template <class L>
void Scalar3D::applySources(const SphereSuspension<L>& sus, const std::vector<int>& cap_type,
                            const std::vector<int>& sphere_type, const std::vector<ScalarSource3D>& src) {
    const LBFluid<L>& fluid = sus.fluid();
    const size_t nc = static_cast<size_t>(sus.numCapsules()), nsph = static_cast<size_t>(sus.numSpheres());
    const size_t np = nc + nsph;
    auto typeOf = [&](size_t i) -> const ScalarSource3D* {
        const int t = i < nc ? (i < cap_type.size() ? cap_type[i] : -1)
                             : (i - nc < sphere_type.size() ? sphere_type[i - nc] : -1);
        return (t >= 0 && static_cast<size_t>(t) < src.size()) ? &src[static_cast<size_t>(t)] : nullptr;
    };
    if (!sources_started_ || released_.size() != np) {
        released_.assign(np, 0.0);
        absorbed_.assign(np, 0.0);
        reservoir_.assign(np, -1.0);
        gamma_.assign(np, {});
        for (size_t i = 0; i < np; ++i)
            if (const auto* t = typeOf(i); t && t->M_p_initial > 0.0) reservoir_[i] = t->M_p_initial;
        sources_started_ = true;
    }
    for (size_t i = 0; i < np; ++i) {
        const ScalarSource3D* t = typeOf(i);
        if (!t) continue;
        // the particle's surface: points and the area each stands for
        std::vector<V3> pts;
        std::vector<Real> area;
        if (i < nc) {
            const auto& m = sus.capsule(static_cast<int>(i));
            pts = m.positions();
            area = vertexAreas(pts, m.faces());
        } else {
            const auto& sp = sus.sphere(static_cast<int>(i - nc));
            const auto d = spherePoints(sp.radius);
            if (isEllipsoid(sp)) {   // the points stretched onto the ellipsoid, each with its own area
                std::vector<V3> body;
                ellipsoidSurface(d, sp.semi_axes, body, area);
                for (const auto& b : body) {
                    const V3 r = qRotate(sp.orientation, b);
                    pts.push_back({sp.center[0] + r[0], sp.center[1] + r[1], sp.center[2] + r[2]});
                }
            } else {
                const Real a = 4.0 * PI * sp.radius * sp.radius / static_cast<Real>(d.size());
                for (const auto& u : d)
                    pts.push_back({sp.center[0] + sp.radius * u[0], sp.center[1] + sp.radius * u[1], sp.center[2] + sp.radius * u[2]});
                area.assign(d.size(), a);
            }
        }
        auto& gam = gamma_[i];
        if (gam.size() != static_cast<size_t>(ns_)) gam.assign(static_cast<size_t>(ns_), std::vector<Real>(pts.size(), 0.0));
        const bool finite = reservoir_[i] >= 0.0;
        const Real Cin = (finite && t->M_p_initial > 0.0) ? t->C_eq * reservoir_[i] / t->M_p_initial : t->C_eq;
        for (int s = 0; s < ns_; ++s) {
            auto& nk = gam[static_cast<size_t>(s)];
            if (nk.size() != pts.size()) nk.assign(pts.size(), 0.0);
            for (size_t k = 0; k < pts.size(); ++k) {
                const Real dA = area[k];
                const Real Cs = sample(fluid, pts[k], s);
                Real m_leach = 0.0;   // + = into the fluid
                if (t->k_leach > 0.0) {
                    m_leach = t->k_leach * (Cin - Cs) * dA;
                    if (finite && m_leach > 0.0) m_leach = std::min(m_leach, reservoir_[i]);
                } else if (t->release_rate != 0.0 || t->absorption_rate != 0.0) {
                    m_leach = (t->release_rate - std::min(t->absorption_rate, std::max(Real(0), Cs))) * dA;
                }
                Real m_ads = 0.0;     // + = taken from the fluid onto the surface
                if (t->k_adsorb > 0.0 || t->k_desorb > 0.0) {
                    const Real G = nk[k] / dA;
                    const Real dG = t->k_adsorb * Cs * (1.0 - G / t->Gamma_max) - t->k_desorb * G;
                    const Real n_new = std::max(Real(0), std::min(t->Gamma_max * dA, nk[k] + dG * dA));
                    m_ads = n_new - nk[k];
                }
                const Real want = m_leach - m_ads;
                if (want == 0.0) continue;
                const Real got = addAt(fluid, pts[k], want, s);
                if (got == 0.0) continue;   // no fluid node in reach
                if (got != want) {          // removal capped by what the fluid holds
                    const Real sc = got / want;
                    if (m_leach < 0.0) m_leach *= sc;
                    if (m_ads > 0.0) m_ads *= sc;
                }
                nk[k] += m_ads;
                if (finite && t->k_leach > 0.0) reservoir_[i] = std::max(Real(0), reservoir_[i] - m_leach);
                if (got > 0.0) released_[i] += got; else absorbed_[i] -= got;
            }
        }
    }
}

#define SF_SCALAR3D(L)                                                                 \
    template void Scalar3D::step<L>(const LBFluid<L>&);                                \
    template Real Scalar3D::addAt<L>(const LBFluid<L>&, const V3&, Real, int);        \
    template Real Scalar3D::sample<L>(const LBFluid<L>&, const V3&, int) const;       \
    template void Scalar3D::kernel<L>(const LBFluid<L>&, const V3&, Index*, Real*, int&) const; \
    template void Scalar3D::applySources<L>(const SphereSuspension<L>&, const std::vector<int>&,            \
                                            const std::vector<int>&, const std::vector<ScalarSource3D>&);
SF_SCALAR3D(D3Q19Lattice)
SF_SCALAR3D(D3Q27Lattice)
#undef SF_SCALAR3D

}  // namespace softflow::nd
